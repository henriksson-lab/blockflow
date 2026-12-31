// SPDX-License-Identifier: MIT
//! Pull-based, output-block-driven rendering of an assembly into a sharded
//! multiscale OME-Zarr, the pyramid built in the same pass.
//!
//! The output is cut into blocks of one shard (`shard` voxels, every channel)
//! at every level. A level-`l` block is the 2x downsample of its (up to) eight
//! level-`l-1` children, so the render is an octree walk: a node first
//! computes its children (in parallel, rayon), assembles their downsampled
//! octants, writes itself and hands its own downsample to its parent. A
//! level-0 leaf is rendered from the sources. Nothing is read back from the
//! output except on resume, and memory is bounded by (threads x tree depth x
//! one block) plus the source chunk cache.
//!
//! **Leaf.** For every piece whose box (clip box and disk gate, see
//! `Manifest`) meets the block: map a lattice of the block's voxel centres to
//! the chosen source level to find the source footprint, gather it (chunks in
//! parallel through the LRU cache), then for each voxel map, sample all
//! channels trilinearly and accumulate with weight 1 (`mean`) or 1 + distance
//! to the piece's boundary in output voxels (`feather`, tile-stitching's
//! `fuse.rs` weighting). A sample with every channel 0 (unacquired) is not
//! counted, as in `ref3h_single.py`. The dominant (highest-weight, first on
//! ties) piece gives the optional piece-index channel / label.
//!
//! **Resume.** Every written (`W`) or computed-but-empty (`E`) node is
//! appended to a journal; on restart a journaled node is not recomputed (a
//! written one is read back once to feed its parent).

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{json, Value};

use crate::intensity::Intensity;
use crate::manifest::Manifest;
use crate::source::{gather, ChunkCache, Gathered};
use crate::zarr::{err, write_group, Dtype, Layout, Result, ZArray};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blend {
    Mean,
    Feather,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub pitch: f64,
    /// directory being written (the final name is given by the caller)
    pub dir: PathBuf,
    pub work: PathBuf,
    pub name: String,
    pub region_um: Option<[[f64; 2]; 3]>,
    pub labels: bool,
    pub source_channel: bool,
    pub blend: Blend,
    pub shard_zyx: [usize; 3],
    pub inner_zyx: [usize; 3],
    pub sharded: bool,
    pub zstd_level: i32,
    pub levels: Option<usize>,
    pub source_level: Option<usize>,
    pub cache_bytes: u64,
    pub min_level_dim: usize,
    /// per-piece, per-channel intensity correction applied to every sample before fusion
    pub intensity: Option<std::sync::Arc<Intensity>>,
}

pub struct Stats {
    pub leaves_total: AtomicU64,
    pub leaves_done: AtomicU64,
    pub leaves_written: AtomicU64,
    pub nodes_written: AtomicU64,
    pub stored_bytes: AtomicU64,
    pub samples: AtomicU64,
    pub footprint_miss: AtomicU64,
    pub footprint_unresolved: AtomicU64,
    pub render_ns: AtomicU64,
    pub gather_ns: AtomicU64,
    pub write_ns: AtomicU64,
}

pub struct Renderer<'a> {
    pub man: &'a Manifest,
    pub cfg: Config,
    pub shapes: Vec<[usize; 3]>, // per level, xyz
    pub grids: Vec<[usize; 3]>,  // blocks per level, xyz
    active: Vec<Vec<bool>>,      // per level, block grid (x fastest)
    boxes: Vec<Option<[[usize; 2]; 3]>>,
    src_level: Vec<usize>,
    pub nch: usize,
    img: Vec<Layout>,
    lab: Vec<Layout>,
    cache: ChunkCache,
    journal: Mutex<std::fs::File>,
    done: HashSet<(usize, [usize; 3])>,
    done_empty: HashSet<(usize, [usize; 3])>,
    pub stats: Stats,
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// Block data: channels x z x y x x of the full shard shape, plus the
/// dominant-piece index (z x y x x) when wanted.
pub struct Block {
    data: Vec<u16>,
    lab: Option<Vec<u16>>,
}

impl<'a> Renderer<'a> {
    pub fn new(man: &'a Manifest, cfg: Config) -> Result<Self> {
        let p = cfg.pitch;
        let s0 = [0, 1, 2].map(|a| ((man.extent_um[a] / p) - 1e-9).ceil().max(1.0) as usize);
        let mut shapes = vec![s0];
        loop {
            let last = *shapes.last().unwrap();
            let more = match cfg.levels {
                Some(n) => shapes.len() < n,
                None => last.iter().copied().max().unwrap() > cfg.min_level_dim,
            };
            if !more {
                break;
            }
            shapes.push(last.map(|v| ceil_div(v, 2)));
        }
        let b = [cfg.shard_zyx[2], cfg.shard_zyx[1], cfg.shard_zyx[0]];
        let grids: Vec<[usize; 3]> = shapes
            .iter()
            .map(|s| [0, 1, 2].map(|a| ceil_div(s[a], b[a])))
            .collect();
        let boxes: Vec<_> = man
            .pieces
            .iter()
            .map(|pc| pc.voxel_box(man.origin_um, p, s0))
            .collect();
        // region (um) -> voxel box
        let region = cfg.region_um.map(|r| {
            [0, 1, 2].map(|a| {
                let lo = ((r[a][0] - man.origin_um[a]) / p).floor().max(0.0) as usize;
                let hi = (((r[a][1] - man.origin_um[a]) / p).ceil().max(0.0) as usize).min(s0[a]);
                [lo, hi]
            })
        });
        // active level-0 blocks: some piece box meets the block (and the region)
        let g0 = grids[0];
        let mut a0 = vec![false; g0[0] * g0[1] * g0[2]];
        for bx in boxes.iter().flatten() {
            let mut r = *bx;
            if let Some(reg) = region {
                for a in 0..3 {
                    r[a] = [r[a][0].max(reg[a][0]), r[a][1].min(reg[a][1])];
                }
                if (0..3).any(|a| r[a][0] >= r[a][1]) {
                    continue;
                }
            }
            for z in r[2][0] / b[2]..=(r[2][1] - 1) / b[2] {
                for y in r[1][0] / b[1]..=(r[1][1] - 1) / b[1] {
                    for x in r[0][0] / b[0]..=(r[0][1] - 1) / b[0] {
                        a0[(z * g0[1] + y) * g0[0] + x] = true;
                    }
                }
            }
        }
        let mut active = vec![a0];
        for l in 1..shapes.len() {
            let (gp, gc) = (grids[l - 1], grids[l]);
            let mut a = vec![false; gc[0] * gc[1] * gc[2]];
            for z in 0..gp[2] {
                for y in 0..gp[1] {
                    for x in 0..gp[0] {
                        if active[l - 1][(z * gp[1] + y) * gp[0] + x] {
                            a[((z / 2) * gc[1] + y / 2) * gc[0] + x / 2] = true;
                        }
                    }
                }
            }
            active.push(a);
        }
        let leaves_total = active[0].iter().filter(|&&v| v).count() as u64;
        let src_level = man
            .pieces
            .iter()
            .map(|pc| {
                cfg.source_level
                    .unwrap_or_else(|| {
                        let mut best = 0;
                        for (l, lv) in pc.levels.iter().enumerate() {
                            if lv.scale_um.iter().cloned().fold(0.0, f64::max) <= p * 1.05 {
                                best = l;
                            }
                        }
                        best
                    })
                    .min(pc.levels.len() - 1)
            })
            .collect();
        let nimg = man.channels.len();
        let nch = nimg + cfg.source_channel as usize;
        let (sh, inn) = (cfg.shard_zyx, cfg.inner_zyx);
        for a in 0..3 {
            if sh[a] % inn[a] != 0 || sh[a] % 2 != 0 {
                return err("shard must be even and a multiple of the inner chunk");
            }
        }
        let img = shapes
            .iter()
            .map(|s| Layout {
                shape: vec![1, nch, s[2], s[1], s[0]],
                chunk: vec![1, nch, sh[0], sh[1], sh[2]],
                inner: vec![1, 1, inn[0], inn[1], inn[2]],
                sharded: cfg.sharded,
                dtype: Dtype::U16,
                zstd_level: cfg.zstd_level,
            })
            .collect();
        let lab = shapes
            .iter()
            .map(|s| Layout {
                shape: vec![1, 1, s[2], s[1], s[0]],
                chunk: vec![1, 1, sh[0], sh[1], sh[2]],
                inner: vec![1, 1, inn[0], inn[1], inn[2]],
                sharded: cfg.sharded,
                dtype: Dtype::U8,
                zstd_level: cfg.zstd_level,
            })
            .collect();
        std::fs::create_dir_all(&cfg.work)?;
        // journal (resume)
        let jpath = cfg.work.join("journal.txt");
        let mut done = HashSet::new();
        let mut done_empty = HashSet::new();
        if let Ok(s) = std::fs::read_to_string(&jpath) {
            for line in s.lines() {
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.len() == 5 {
                    let k = (
                        f[0].parse().unwrap(),
                        [
                            f[1].parse().unwrap(),
                            f[2].parse().unwrap(),
                            f[3].parse().unwrap(),
                        ],
                    );
                    if f[4] == "W" {
                        done.insert(k);
                    } else {
                        done_empty.insert(k);
                    }
                }
            }
        }
        let journal = Mutex::new(OpenOptions::new().create(true).append(true).open(&jpath)?);
        let cache = ChunkCache::new(cfg.cache_bytes);
        Ok(Renderer {
            man,
            cfg,
            shapes,
            grids,
            active,
            boxes,
            src_level,
            nch,
            img,
            lab,
            cache,
            journal,
            done,
            done_empty,
            stats: Stats {
                leaves_total: AtomicU64::new(leaves_total),
                leaves_done: AtomicU64::new(0),
                leaves_written: AtomicU64::new(0),
                nodes_written: AtomicU64::new(0),
                stored_bytes: AtomicU64::new(0),
                samples: AtomicU64::new(0),
                footprint_miss: AtomicU64::new(0),
                footprint_unresolved: AtomicU64::new(0),
                render_ns: AtomicU64::new(0),
                gather_ns: AtomicU64::new(0),
                write_ns: AtomicU64::new(0),
            },
        })
    }

    pub fn resumed(&self) -> usize {
        self.done.len() + self.done_empty.len()
    }

    pub fn params_json(&self) -> Value {
        json!({"manifest": self.man.path, "manifest_sha256": self.man.sha256, "pitch_um": self.cfg.pitch,
               "shapes_xyz": self.shapes, "shard_zyx": self.cfg.shard_zyx, "inner_zyx": self.cfg.inner_zyx, "sharded": self.cfg.sharded,
               "blend": format!("{:?}", self.cfg.blend), "labels": self.cfg.labels, "source_channel": self.cfg.source_channel,
               "source_level": self.src_level, "region_um": self.cfg.region_um, "zstd_level": self.cfg.zstd_level,
               "intensity": self.cfg.intensity.as_ref().map(|i| json!({"file": i.path, "sha256": i.sha256}))})
    }

    fn level_dir(&self, l: usize) -> PathBuf {
        self.cfg.dir.join(l.to_string())
    }
    fn label_dir(&self, l: usize) -> PathBuf {
        self.cfg
            .dir
            .join("labels")
            .join("pieces")
            .join(l.to_string())
    }

    /// Source-index table (0 = no tissue).
    pub fn source_index(&self) -> Value {
        let mut m = serde_json::Map::new();
        m.insert(
            "0".into(),
            json!({"piece": null, "note": "no tissue / not covered"}),
        );
        for p in &self.man.pieces {
            m.insert(
                p.label.to_string(),
                json!({"piece": p.id, "source": p.source_path, "disk": p.disk}),
            );
        }
        Value::Object(m)
    }

    fn datasets(&self) -> Value {
        let p = self.cfg.pitch;
        let o = self.man.origin_um;
        Value::Array(
            (0..self.shapes.len())
                .map(|l| {
                    let f = (1usize << l) as f64;
                    let h = p * (f - 1.0) / 2.0;
                    json!({"path": l.to_string(), "coordinateTransformations": [
                        {"type": "scale", "scale": [1.0, 1.0, p * f, p * f, p * f]},
                        {"type": "translation", "translation": [0.0, 0.0, o[2] + h, o[1] + h, o[0] + h]}]})
                })
                .collect(),
        )
    }

    fn axes() -> Value {
        json!([{"name": "t", "type": "time"}, {"name": "c", "type": "channel"},
               {"name": "z", "type": "space", "unit": "micrometer"}, {"name": "y", "type": "space", "unit": "micrometer"},
               {"name": "x", "type": "space", "unit": "micrometer"}])
    }

    /// Group metadata (OME 0.5, review-layer conventions) and every level's array.
    pub fn write_metadata(&self, extra: Value) -> Result<()> {
        let mut chans: Vec<Value> = self
            .man
            .channels
            .iter()
            .enumerate()
            .map(|(c, l)| json!({"label": l, "color": "FFFFFF", "active": c == 2, "window": {"start": 100, "end": 1500, "min": 0, "max": 65535}}))
            .collect();
        if self.cfg.source_channel {
            let n = self.man.pieces.len();
            chans.push(json!({"label": "source_piece", "color": "FF00FF", "active": false, "window": {"start": 0, "end": n, "min": 0, "max": n}}));
        }
        let p = self.cfg.pitch;
        let wo = &self.man.json["canvas"];
        // disk rows at this pitch: from the exact disk z ranges when the manifest has them (voxel centres in
        // [lo, hi)), else scaled from the 80 um rows
        let rows: serde_json::Map<String, Value> = if let Some(dz) = wo["disk_z_um"].as_object() {
            dz.iter()
                .map(|(d, r)| {
                    let row =
                        |v: f64| ((v - self.man.origin_um[2]) / p - 1e-6).ceil().max(0.0) as i64;
                    (
                        d.clone(),
                        json!([row(r[0].as_f64().unwrap()), row(r[1].as_f64().unwrap())]),
                    )
                })
                .collect()
        } else {
            wo["disk_rows_80um"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(d, r)| {
                    let f = wo["ref_pitch_um"].as_f64().unwrap() / p;
                    (
                        d.clone(),
                        json!([
                            (r[0].as_f64().unwrap() * f).round() as i64,
                            (r[1].as_f64().unwrap() * f).round() as i64
                        ]),
                    )
                })
                .collect()
        };
        let mut attrs = json!({
            "ome": {"version": "0.5", "multiscales": [{"name": self.cfg.name, "axes": Self::axes(), "datasets": self.datasets()}],
                    "omero": {"channels": chans, "rdefs": {"model": "greyscale"}}},
            "whole_organ": {"assembly": self.man.json["provenance"]["assembly"], "pitch_um": p,
                            "origin_mm": [self.man.origin_um[0] / 1000.0, self.man.origin_um[1] / 1000.0],
                            "disk_rows": rows, "note": "disk_rows in rows of this volume's level 0 (pitch_um)",
                            "stacking": wo.get("stacking").cloned().unwrap_or(json!("grid80")),
                            "disk_z_um": wo.get("disk_z_um").cloned().unwrap_or(Value::Null),
                            "z_shift_from_review_frame": wo.get("z_shift_from_review_frame").cloned().unwrap_or(Value::Null)},
            "assembly_render": {"params": self.params_json(), "provenance": self.man.json["provenance"],
                                "pieces": self.man.pieces.iter().map(|p| json!({"id": p.id, "label": p.label, "source": p.source_path})).collect::<Vec<_>>(),
                                "fusion": match self.cfg.blend { Blend::Mean => "mean of covering pieces (all-zero samples excluded)",
                                    Blend::Feather => "weighted mean, weight 1 + distance (output voxels) to the piece's clip/source box in XY" },
                                "pyramid": "2x2x2 mean (image channels), mode (piece-index channel and labels); level shape ceil(n/2)",
                                "intensity": match &self.cfg.intensity {
                                    Some(i) => i.attrs(&self.man.pieces.iter().map(|p| p.id.clone()).collect::<Vec<_>>(), &self.man.channels),
                                    None => Value::Null },
                                "extra": extra},
        });
        if self.cfg.source_channel || self.cfg.labels {
            attrs["source_index"] = self.source_index();
        }
        let fields: Vec<Value> = self
            .man
            .pieces
            .iter()
            .filter_map(|p| {
                p.field
                    .as_ref()
                    .map(|f| json!({"id": p.id, "file": f.file, "mirrored": f.mirrored}))
            })
            .collect();
        if !fields.is_empty() {
            // recorded only when the manifest has fields (field-free outputs keep their attrs)
            attrs["assembly_render"]["fields"] = json!({"pieces": fields,
                "chain": "q = layer_um_to_q_mm (L + D(L), 1), L = out_um_to_layer_um (X, Y, Z, 1), D = bspline_displacement_v1 (pull, all axes)"});
        }
        write_group(&self.cfg.dir, attrs)?;
        for (l, lay) in self.img.iter().enumerate() {
            lay.create(&self.level_dir(l), &["t", "c", "z", "y", "x"])?;
        }
        if self.cfg.labels {
            write_group(
                &self.cfg.dir.join("labels"),
                json!({"ome": {"version": "0.5", "labels": ["pieces"]}}),
            )?;
            let props: Vec<Value> = self
                .man
                .pieces
                .iter()
                .map(|p| json!({"label-value": p.label, "piece": p.id, "source": p.source_path, "disk": p.disk}))
                .collect();
            write_group(
                &self.cfg.dir.join("labels").join("pieces"),
                json!({"ome": {"version": "0.5", "multiscales": [{"name": "pieces", "axes": Self::axes(), "datasets": self.datasets()}],
                               "image-label": {"version": "0.5", "source": {"image": "../../"}, "properties": props}},
                       "source_index": self.source_index()}),
            )?;
            for (l, lay) in self.lab.iter().enumerate() {
                lay.create(&self.label_dir(l), &["t", "c", "z", "y", "x"])?;
            }
        }
        Ok(())
    }

    fn is_active(&self, l: usize, b: [usize; 3]) -> bool {
        let g = self.grids[l];
        b[0] < g[0]
            && b[1] < g[1]
            && b[2] < g[2]
            && self.active[l][(b[2] * g[1] + b[1]) * g[0] + b[0]]
    }

    fn valid(&self, l: usize, b: [usize; 3]) -> [usize; 3] {
        let s = self.shapes[l];
        let sh = [
            self.cfg.shard_zyx[2],
            self.cfg.shard_zyx[1],
            self.cfg.shard_zyx[0],
        ];
        [0, 1, 2].map(|a| sh[a].min(s[a] - b[a] * sh[a]))
    }

    fn journal(&self, l: usize, b: [usize; 3], tag: &str) -> Result<()> {
        let mut f = self.journal.lock().unwrap();
        writeln!(f, "{l} {} {} {} {tag}", b[0], b[1], b[2])?;
        Ok(())
    }

    /// Run the whole octree. Returns when every active node is written.
    pub fn run(&self) -> Result<()> {
        let top = self.shapes.len() - 1;
        let g = self.grids[top];
        let tops: Vec<[usize; 3]> = (0..g[2])
            .flat_map(|z| (0..g[1]).flat_map(move |y| (0..g[0]).map(move |x| [x, y, z])))
            .collect();
        tops.par_iter()
            .map(|&b| self.node(top, b).map(|_| ()))
            .collect::<Result<Vec<_>>>()?;
        Ok(())
    }

    /// Compute node (l, b); returns its 2x downsample (None when empty / not needed).
    fn node(&self, l: usize, b: [usize; 3]) -> Result<Option<Block>> {
        if !self.is_active(l, b) {
            return Ok(None);
        }
        let want_down = l + 1 < self.shapes.len();
        if self.done_empty.contains(&(l, b)) {
            if l == 0 {
                self.stats.leaves_done.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(None);
        }
        if self.done.contains(&(l, b)) {
            if l == 0 {
                self.stats.leaves_done.fetch_add(1, Ordering::Relaxed);
            }
            if !want_down {
                return Ok(None);
            }
            let blk = self.read_back(l, b)?;
            return Ok(Some(self.downsample(&blk, self.valid(l, b))));
        }
        let blk = if l == 0 {
            let r = self.render_leaf(b)?;
            self.stats.leaves_done.fetch_add(1, Ordering::Relaxed);
            r
        } else {
            let kids: Vec<[usize; 3]> = (0..8)
                .map(|i| {
                    [
                        2 * b[0] + (i & 1),
                        2 * b[1] + ((i >> 1) & 1),
                        2 * b[2] + (i >> 2),
                    ]
                })
                .collect();
            let downs: Vec<Option<Block>> = kids
                .par_iter()
                .map(|&k| self.node(l - 1, k))
                .collect::<Result<_>>()?;
            if downs.iter().all(|d| d.is_none()) {
                None
            } else {
                Some(self.assemble(&kids, downs, b))
            }
        };
        let Some(blk) = blk else {
            self.journal(l, b, "E")?;
            return Ok(None);
        };
        let t = Instant::now();
        let idx = [0, 0, b[2], b[1], b[0]];
        let n = self.img[l].write_block(&self.level_dir(l), &idx, &blk.data)?;
        let mut nb = n;
        if self.cfg.labels {
            nb += self.lab[l].write_block(&self.label_dir(l), &idx, blk.lab.as_ref().unwrap())?;
        }
        self.stats
            .write_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stats.stored_bytes.fetch_add(nb, Ordering::Relaxed);
        if n == 0 {
            self.journal(l, b, "E")?;
            return Ok(None);
        }
        self.stats.nodes_written.fetch_add(1, Ordering::Relaxed);
        if l == 0 {
            self.stats.leaves_written.fetch_add(1, Ordering::Relaxed);
        }
        self.journal(l, b, "W")?;
        Ok(if want_down {
            Some(self.downsample(&blk, self.valid(l, b)))
        } else {
            None
        })
    }

    fn block_len(&self) -> usize {
        self.cfg.shard_zyx.iter().product()
    }

    fn want_lab(&self) -> bool {
        self.cfg.labels || self.cfg.source_channel
    }

    /// Place the children's downsamples into a parent block.
    fn assemble(&self, kids: &[[usize; 3]], downs: Vec<Option<Block>>, _b: [usize; 3]) -> Block {
        let [bz, by, bx] = self.cfg.shard_zyx;
        let n = self.block_len();
        let mut data = vec![0u16; self.nch * n];
        let mut lab = if self.want_lab() {
            Some(vec![0u16; n])
        } else {
            None
        };
        let (hz, hy, hx) = (bz / 2, by / 2, bx / 2);
        for (k, d) in kids.iter().zip(downs) {
            let Some(d) = d else { continue };
            let (oz, oy, ox) = ((k[2] & 1) * hz, (k[1] & 1) * hy, (k[0] & 1) * hx);
            // d is laid out at half-block shape (hz, hy, hx)
            for c in 0..self.nch {
                for z in 0..hz {
                    for y in 0..hy {
                        let s = ((c * hz + z) * hy + y) * hx;
                        let t = ((c * bz + oz + z) * by + oy + y) * bx + ox;
                        data[t..t + hx].copy_from_slice(&d.data[s..s + hx]);
                    }
                }
            }
            if let (Some(l), Some(dl)) = (lab.as_mut(), d.lab.as_ref()) {
                for z in 0..hz {
                    for y in 0..hy {
                        let s = (z * hy + y) * hx;
                        let t = ((oz + z) * by + oy + y) * bx + ox;
                        l[t..t + hx].copy_from_slice(&dl[s..s + hx]);
                    }
                }
            }
        }
        Block { data, lab }
    }

    /// 2x downsample of a block's valid region into a half-block-shaped buffer:
    /// mean of the in-bounds voxels per window for image channels, mode for the
    /// piece-index channel and the labels.
    fn downsample(&self, blk: &Block, v: [usize; 3]) -> Block {
        let [bz, by, bx] = self.cfg.shard_zyx;
        let (hz, hy, hx) = (bz / 2, by / 2, bx / 2);
        let nimg = self.man.channels.len();
        let (oz, oy, ox) = (v[2].div_ceil(2), v[1].div_ceil(2), v[0].div_ceil(2));
        let mut data = vec![0u16; self.nch * hz * hy * hx];
        data.par_chunks_mut(hy * hx)
            .enumerate()
            .for_each(|(cz, out)| {
                let (c, z) = (cz / hz, cz % hz);
                if z >= oz {
                    return;
                }
                let src = &blk.data[c * bz * by * bx..(c + 1) * bz * by * bx];
                for y in 0..oy {
                    for x in 0..ox {
                        let mut vals = [0u16; 8];
                        let mut k = 0;
                        for dz in 0..2 {
                            let zz = 2 * z + dz;
                            if zz >= v[2] {
                                continue;
                            }
                            for dy in 0..2 {
                                let yy = 2 * y + dy;
                                if yy >= v[1] {
                                    continue;
                                }
                                for dx in 0..2 {
                                    let xx = 2 * x + dx;
                                    if xx >= v[0] {
                                        continue;
                                    }
                                    vals[k] = src[(zz * by + yy) * bx + xx];
                                    k += 1;
                                }
                            }
                        }
                        out[y * hx + x] = if c < nimg {
                            mean(&vals[..k])
                        } else {
                            mode(&vals[..k])
                        };
                    }
                }
            });
        let lab = blk.lab.as_ref().map(|l| {
            let mut o = vec![0u16; hz * hy * hx];
            o.par_chunks_mut(hy * hx).enumerate().for_each(|(z, out)| {
                if z >= oz {
                    return;
                }
                for y in 0..oy {
                    for x in 0..ox {
                        let mut vals = [0u16; 8];
                        let mut k = 0;
                        for d in 0..8 {
                            let (zz, yy, xx) =
                                (2 * z + (d >> 2), 2 * y + ((d >> 1) & 1), 2 * x + (d & 1));
                            if zz < v[2] && yy < v[1] && xx < v[0] {
                                vals[k] = l[(zz * by + yy) * bx + xx];
                                k += 1;
                            }
                        }
                        out[y * hx + x] = mode(&vals[..k]);
                    }
                }
            });
            o
        });
        Block { data, lab }
    }

    /// Re-read a written node (resume).
    fn read_back(&self, l: usize, b: [usize; 3]) -> Result<Block> {
        let [bz, by, bx] = self.cfg.shard_zyx;
        let v = self.valid(l, b);
        let arr = ZArray::open(self.level_dir(l))?;
        let r = arr.read_region_u16(
            &[0, 0, b[2] * bz, b[1] * by, b[0] * bx],
            &[1, self.nch, v[2], v[1], v[0]],
        )?;
        let n = self.block_len();
        let mut data = vec![0u16; self.nch * n];
        for c in 0..self.nch {
            for z in 0..v[2] {
                for y in 0..v[1] {
                    let s = ((c * v[2] + z) * v[1] + y) * v[0];
                    let t = ((c * bz + z) * by + y) * bx;
                    data[t..t + v[0]].copy_from_slice(&r[s..s + v[0]]);
                }
            }
        }
        let lab = if !self.want_lab() {
            None
        } else if self.cfg.source_channel {
            let nimg = self.man.channels.len();
            Some(data[nimg * n..(nimg + 1) * n].to_vec())
        } else {
            let mut lb = vec![0u16; n];
            let la = ZArray::open(self.label_dir(l))?;
            let rr = la.read_region_u16(
                &[0, 0, b[2] * bz, b[1] * by, b[0] * bx],
                &[1, 1, v[2], v[1], v[0]],
            )?;
            for z in 0..v[2] {
                for y in 0..v[1] {
                    let s = (z * v[1] + y) * v[0];
                    let t = (z * by + y) * bx;
                    lb[t..t + v[0]].copy_from_slice(&rr[s..s + v[0]]);
                }
            }
            Some(lb)
        };
        Ok(Block { data, lab })
    }

    /// Render one level-0 block from the sources.
    fn render_leaf(&self, b: [usize; 3]) -> Result<Option<Block>> {
        let t0 = Instant::now();
        let [bz, by, bx] = self.cfg.shard_zyx;
        let v = self.valid(0, b);
        let lo = [b[0] * bx, b[1] * by, b[2] * bz];
        let hi = [lo[0] + v[0], lo[1] + v[1], lo[2] + v[2]];
        let nimg = self.man.channels.len();
        let stride = nimg + 1;
        let n = self.block_len();
        // accumulators over the valid region only, z-major planes
        let np = v[0] * v[1];
        let mut acc = vec![0f32; stride * np * v[2]];
        let mut best = vec![0f32; np * v[2]];
        let mut lab = vec![0u16; np * v[2]];
        let mut any = false;
        let p = self.cfg.pitch;
        let o = self.man.origin_um;
        for (pi, pc) in self.man.pieces.iter().enumerate() {
            let Some(bx_) = self.boxes[pi] else { continue };
            let r: [[usize; 2]; 3] =
                [0, 1, 2].map(|a| [bx_[a][0].max(lo[a]), bx_[a][1].min(hi[a])]);
            if (0..3).any(|a| r[a][0] >= r[a][1]) {
                continue;
            }
            let sl = self.src_level[pi];
            let lv = &pc.levels[sl];
            // footprint from a 5x5x5 lattice over the sub-box
            let mut fmin = [f64::INFINITY; 3];
            let mut fmax = [f64::NEG_INFINITY; 3];
            for iz in 0..5 {
                for iy in 0..5 {
                    for ix in 0..5 {
                        let f = |a: usize, i: usize| {
                            r[a][0] as f64 + (r[a][1] - 1 - r[a][0]) as f64 * i as f64 / 4.0
                        };
                        let (x, y, z) = (
                            o[0] + f(0, ix) * p,
                            o[1] + f(1, iy) * p,
                            o[2] + f(2, iz) * p,
                        );
                        let idx = pc.index(sl, pc.p(pc.q(x, y, z)));
                        for a in 0..3 {
                            fmin[a] = fmin[a].min(idx[a]);
                            fmax[a] = fmax[a].max(idx[a]);
                        }
                    }
                }
            }
            let ns = lv.shape_xyz;
            if (0..3).any(|a| fmax[a] < 0.0 || fmin[a] > (ns[a] - 1) as f64) {
                continue;
            }
            let margin = 4.0;
            let glo = [0, 1, 2].map(|a| (fmin[a] - margin).floor().max(0.0) as usize);
            let ghi = [0, 1, 2].map(|a| ((fmax[a] + margin).ceil() as usize).min(ns[a] - 1));
            let tg = Instant::now();
            let g = gather(&self.cache, pc, pi as u16, sl, glo, ghi)?;
            self.stats
                .gather_ns
                .fetch_add(tg.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let feather = self.cfg.blend == Blend::Feather;
            let label = pc.label;
            let corr = self.cfg.intensity.as_deref().filter(|i| !i.is_identity(pi));
            let weight = |x: f64, y: f64, pp: [f64; 3]| -> f32 {
                if feather {
                    let dc = (x - pc.clip[0][0])
                        .min(pc.clip[0][1] - x)
                        .min(y - pc.clip[1][0])
                        .min(pc.clip[1][1] - y)
                        / p;
                    let ds = (pp[0] - pc.src_lo[0])
                        .min(pc.src_hi[0] - pp[0])
                        .min(pp[1] - pc.src_lo[1])
                        .min(pc.src_hi[1] - pp[1])
                        * 1000.0
                        / p;
                    1.0 + dc.min(ds).max(0.0) as f32
                } else {
                    1.0
                }
            };
            let counts: Vec<(u64, Vec<[usize; 3]>)> = acc
                .par_chunks_mut(stride * np)
                .zip(best.par_chunks_mut(np))
                .zip(lab.par_chunks_mut(np))
                .enumerate()
                .map(|(zi, ((acc, best), lab))| {
                    let gz = lo[2] + zi;
                    let mut cnt = 0u64;
                    let mut miss = vec![];
                    if gz < r[2][0] || gz >= r[2][1] {
                        return (0, miss);
                    }
                    let z = o[2] + gz as f64 * p;
                    let mut vals = [0f32; 8];
                    for gy in r[1][0]..r[1][1] {
                        let y = o[1] + gy as f64 * p;
                        for gx in r[0][0]..r[0][1] {
                            let x = o[0] + gx as f64 * p;
                            let pp = pc.p(pc.q(x, y, z));
                            let idx = pc.index(sl, pp);
                            match sample(&g, idx, ns, nimg, &mut vals) {
                                Sample::Outside => {}
                                Sample::Miss => miss.push([gx, gy, gz]),
                                Sample::Value => {
                                    if let Some(ic) = corr {
                                        ic.apply(pi, &mut vals[..nimg]);
                                    }
                                    let w = weight(x, y, pp);
                                    let vi = (gy - lo[1]) * v[0] + (gx - lo[0]);
                                    accumulate(
                                        &mut acc[vi * stride..(vi + 1) * stride],
                                        &vals[..nimg],
                                        w,
                                        &mut best[vi],
                                        &mut lab[vi],
                                        label,
                                    );
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    (cnt, miss)
                })
                .collect();
            let mut c: u64 = counts.iter().map(|x| x.0).sum();
            let misses: Vec<[usize; 3]> = counts.into_iter().flat_map(|x| x.1).collect();
            drop(g);
            if !misses.is_empty() {
                // the lattice under-bounded the (nonlinear) footprint: gather the misses' own box and sample them
                self.stats
                    .footprint_miss
                    .fetch_add(misses.len() as u64, Ordering::Relaxed);
                let mut mlo = [usize::MAX; 3];
                let mut mhi = [0usize; 3];
                let idxs: Vec<([usize; 3], [f64; 3], [f64; 3])> = misses
                    .iter()
                    .map(|&[gx, gy, gz]| {
                        let (x, y, z) = (
                            o[0] + gx as f64 * p,
                            o[1] + gy as f64 * p,
                            o[2] + gz as f64 * p,
                        );
                        let pp = pc.p(pc.q(x, y, z));
                        ([gx, gy, gz], pp, pc.index(sl, pp))
                    })
                    .collect();
                for (_, _, idx) in &idxs {
                    for a in 0..3 {
                        mlo[a] = mlo[a].min(idx[a].floor().max(0.0) as usize);
                        mhi[a] = mhi[a].max((idx[a].floor() as usize + 1).min(ns[a] - 1));
                    }
                }
                let g2 = gather(&self.cache, pc, pi as u16, sl, mlo, mhi)?;
                let mut vals = [0f32; 8];
                for ([gx, gy, gz], pp, idx) in idxs {
                    if let Sample::Value = sample(&g2, idx, ns, nimg, &mut vals) {
                        if let Some(ic) = corr {
                            ic.apply(pi, &mut vals[..nimg]);
                        }
                        let (x, y) = (o[0] + gx as f64 * p, o[1] + gy as f64 * p);
                        let w = weight(x, y, pp);
                        let vi = ((gz - lo[2]) * v[1] + (gy - lo[1])) * v[0] + (gx - lo[0]);
                        accumulate(
                            &mut acc[vi * stride..(vi + 1) * stride],
                            &vals[..nimg],
                            w,
                            &mut best[vi],
                            &mut lab[vi],
                            label,
                        );
                        c += 1;
                    } else {
                        self.stats
                            .footprint_unresolved
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            if c > 0 {
                any = true;
            }
            self.stats.samples.fetch_add(c, Ordering::Relaxed);
        }
        self.stats
            .render_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if !any {
            return Ok(None);
        }
        // finalize: weighted means -> u16, planes in parallel
        let want_lab = self.want_lab();
        let src_ch = self.cfg.source_channel;
        let plane = by * bx;
        let mut planes: Vec<(Vec<u16>, Vec<u16>)> = (0..v[2])
            .into_par_iter()
            .map(|z| {
                let mut d = vec![0u16; nimg * plane];
                let mut l = vec![0u16; plane];
                for y in 0..v[1] {
                    for x in 0..v[0] {
                        let vi = (z * v[1] + y) * v[0] + x;
                        let a = &acc[vi * stride..(vi + 1) * stride];
                        if a[nimg] <= 0.0 {
                            continue;
                        }
                        let t = y * bx + x;
                        for c in 0..nimg {
                            d[c * plane + t] = (a[c] / a[nimg]).round().clamp(0.0, 65535.0) as u16;
                        }
                        l[t] = lab[vi];
                    }
                }
                (d, l)
            })
            .collect();
        drop(acc);
        let mut data = vec![0u16; self.nch * n];
        let mut lb = if want_lab { Some(vec![0u16; n]) } else { None };
        for (z, (d, l)) in planes.drain(..).enumerate() {
            for c in 0..nimg {
                data[c * n + z * plane..c * n + (z + 1) * plane]
                    .copy_from_slice(&d[c * plane..(c + 1) * plane]);
            }
            if src_ch {
                data[nimg * n + z * plane..nimg * n + (z + 1) * plane].copy_from_slice(&l);
            }
            if let Some(lb) = lb.as_mut() {
                lb[z * plane..(z + 1) * plane].copy_from_slice(&l);
            }
        }
        Ok(Some(Block { data, lab: lb }))
    }

    pub fn cache(&self) -> &ChunkCache {
        &self.cache
    }
}

enum Sample {
    Outside,
    Miss,
    Value,
}

/// Trilinear sample of every image channel at continuous source index `idx` from a gathered box.
#[inline]
fn sample(g: &Gathered, idx: [f64; 3], ns: [usize; 3], nimg: usize, vals: &mut [f32; 8]) -> Sample {
    if (0..3).any(|a| idx[a] < 0.0 || idx[a] > (ns[a] - 1) as f64) {
        return Sample::Outside;
    }
    let mut i0 = [0usize; 3];
    let mut t = [0f32; 3];
    for a in 0..3 {
        let fl = idx[a].floor();
        let i = fl as usize;
        let gh = g.lo[a] + g.n[a] - 1;
        if i < g.lo[a] || i > gh || (i + 1 > gh && i + 1 < ns[a]) {
            return Sample::Miss;
        }
        i0[a] = i;
        t[a] = (idx[a] - fl) as f32;
    }
    let rel = [i0[0] - g.lo[0], i0[1] - g.lo[1], i0[2] - g.lo[2]];
    let step = [
        if rel[0] + 1 < g.n[0] { 1 } else { 0 },
        if rel[1] + 1 < g.n[1] { g.n[0] } else { 0 },
        if rel[2] + 1 < g.n[2] {
            g.n[0] * g.n[1]
        } else {
            0
        },
    ];
    let cvol = g.n[0] * g.n[1] * g.n[2];
    let base = (rel[2] * g.n[1] + rel[1]) * g.n[0] + rel[0];
    let mut mx = 0f32;
    for c in 0..nimg.min(g.channels) {
        let d = &g.data[c * cvol..];
        let s = |o: usize| d[base + o] as f32;
        let x00 = s(0) + (s(step[0]) - s(0)) * t[0];
        let x10 = s(step[1]) + (s(step[1] + step[0]) - s(step[1])) * t[0];
        let x01 = s(step[2]) + (s(step[2] + step[0]) - s(step[2])) * t[0];
        let x11 =
            s(step[2] + step[1]) + (s(step[2] + step[1] + step[0]) - s(step[2] + step[1])) * t[0];
        let y0 = x00 + (x10 - x00) * t[1];
        let y1 = x01 + (x11 - x01) * t[1];
        let val = y0 + (y1 - y0) * t[2];
        vals[c] = val;
        mx = mx.max(val);
    }
    if mx < 0.5 {
        Sample::Outside
    } else {
        Sample::Value
    }
}

#[inline]
fn accumulate(acc: &mut [f32], vals: &[f32], w: f32, best: &mut f32, lab: &mut u16, label: u16) {
    let n = vals.len();
    for c in 0..n {
        acc[c] += w * vals[c];
    }
    acc[n] += w;
    if w > *best {
        *best = w;
        *lab = label;
    }
}

fn mean(v: &[u16]) -> u16 {
    if v.is_empty() {
        return 0;
    }
    let s: u32 = v.iter().map(|&x| x as u32).sum();
    ((s + v.len() as u32 / 2) / v.len() as u32) as u16
}

/// Most frequent value; ties to the most frequent non-zero value, then the smallest.
fn mode(v: &[u16]) -> u16 {
    let mut best = 0u16;
    let mut bc = 0usize;
    for (i, &a) in v.iter().enumerate() {
        if v[..i].contains(&a) {
            continue;
        }
        let c = v.iter().filter(|&&b| b == a).count();
        if c > bc || (c == bc && (best == 0 || (a != 0 && a < best))) {
            best = a;
            bc = c;
        }
    }
    best
}
