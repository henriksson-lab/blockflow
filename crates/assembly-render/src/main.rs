// SPDX-License-Identifier: MIT
//! `assembly-render render MANIFEST --pitch UM --out X.ome.zarr [options]`
//! `assembly-render probe MANIFEST POINTS.json` (the map at probe points vs expected source positions)
//!
//! Options:
//!   --region x0,y0,z0,x1,y1,z1   render only blocks meeting this box (um, output frame)
//!   --labels                     also write labels/pieces (uint8 piece index)
//!   --source-channel             add a uint16 channel holding the dominant piece index (0 = none)
//!   --blend mean|feather         fusion in overlaps (default feather)
//!   --shard Z,Y,X                shard (= render block) shape, default 64,256,256
//!   --chunk Z,Y,X                inner chunk shape, default 32,128,128
//!   --no-shard                   write unsharded chunks instead
//!   --zstd N                     zstd level (default 3)
//!   --levels N                   pyramid levels (default: halve until <= 128 voxels)
//!   --source-level L             force the source pyramid level (default from pitch)
//!   --threads N                  rayon threads (default 24)
//!   --cache-gb G                 source chunk cache (default 16)
//!   --work DIR                   journal / progress / stats directory
//!   --intensity FILE             per-piece, per-channel intensity correction (assembly_intensity_v1),
//!                                applied to every source sample before fusion
//! Writes `<parent>/.tmp_<name>` and renames it to `<name>` when complete;
//! rerun with the same arguments to resume a killed run.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use assembly_render::intensity::Intensity;
use assembly_render::manifest::Manifest;
use assembly_render::render::{Blend, Config, Renderer};
use assembly_render::zarr::{read_json, write_atomic, Error, Result};
use serde_json::json;

fn usage() -> ! {
    eprintln!("usage: assembly-render render MANIFEST --pitch UM --out X.ome.zarr [--region x0,y0,z0,x1,y1,z1] [--labels] [--source-channel] [--blend mean|feather] [--shard Z,Y,X] [--chunk Z,Y,X] [--no-shard] [--zstd N] [--levels N] [--source-level L] [--threads N] [--cache-gb G] [--work DIR] [--intensity FILE]");
    std::process::exit(2)
}

fn triple(s: &str) -> [usize; 3] {
    let v: Vec<usize> = s
        .split(',')
        .map(|x| x.trim().parse().expect("integer"))
        .collect();
    [v[0], v[1], v[2]]
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// `assembly-render probe MANIFEST POINTS.json`: the renderer's map at given output points, compared with expected
/// source positions. POINTS: `{"pieces": {id: {"x_um": [[X, Y, Z], ...], "source_um": [[x, y, z], ...]}}}` (the
/// imaging exporter's `field_probe.json`, from `PieceChain::source_um`). Prints per piece the largest difference (um).
fn probe(man_path: &Path, pts_path: &Path) -> Result<()> {
    let man = Manifest::load(man_path)?;
    let pts = read_json(pts_path)?;
    let mut out = serde_json::Map::new();
    let mut worst = 0f64;
    for (id, e) in pts["pieces"]
        .as_object()
        .ok_or(Error("probe: no pieces".into()))?
    {
        let pc = man
            .pieces
            .iter()
            .find(|p| &p.id == id)
            .ok_or(Error(format!("probe: piece {id} not in the manifest")))?;
        let xs = e["x_um"].as_array().ok_or(Error("probe: x_um".into()))?;
        let want = e["source_um"]
            .as_array()
            .ok_or(Error("probe: source_um".into()))?;
        let mut m = 0f64;
        for (x, w) in xs.iter().zip(want) {
            let x: Vec<f64> = x
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let p = pc.p(pc.q(x[0], x[1], x[2]));
            for a in 0..3 {
                let s = pc.anchor_um[a] + 1000.0 * p[a];
                m = m.max((s - w[a].as_f64().unwrap()).abs());
            }
        }
        worst = worst.max(m);
        out.insert(
            id.clone(),
            json!({"n": xs.len(), "max_abs_um": m, "field": pc.field.is_some()}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"max_abs_um": worst, "pieces": out}))?
    );
    Ok(())
}

fn run() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() == 3 && a[0] == "probe" {
        return probe(Path::new(&a[1]), Path::new(&a[2]));
    }
    if a.len() < 2 || a[0] != "render" {
        usage();
    }
    let man_path = PathBuf::from(&a[1]);
    let mut pitch = None;
    let mut out = None;
    let mut region = None;
    let (mut labels, mut source_channel, mut sharded) = (false, false, true);
    let mut blend = Blend::Feather;
    let (mut shard, mut inner) = ([64, 256, 256], [32, 128, 128]);
    let (mut zstd_level, mut levels, mut source_level) = (3, None, None);
    let (mut threads, mut cache_gb) = (24usize, 16.0f64);
    let mut work = None;
    let mut dry = false;
    let mut intensity_path: Option<PathBuf> = None;
    let mut i = 2;
    while i < a.len() {
        let next = |i: &mut usize| -> String {
            *i += 1;
            a.get(*i).cloned().unwrap_or_else(|| usage())
        };
        match a[i].as_str() {
            "--pitch" => {
                pitch = Some(
                    next(&mut i)
                        .trim_end_matches("um")
                        .parse::<f64>()
                        .expect("pitch"),
                )
            }
            "--out" => out = Some(PathBuf::from(next(&mut i))),
            "--region" => {
                let v: Vec<f64> = next(&mut i)
                    .split(',')
                    .map(|x| x.parse().expect("region"))
                    .collect();
                assert_eq!(v.len(), 6, "--region x0,y0,z0,x1,y1,z1");
                region = Some([[v[0], v[3]], [v[1], v[4]], [v[2], v[5]]]);
            }
            "--labels" => labels = true,
            "--dry-run" => dry = true,
            "--source-channel" => source_channel = true,
            "--no-shard" => sharded = false,
            "--blend" => {
                blend = match next(&mut i).as_str() {
                    "mean" => Blend::Mean,
                    "feather" => Blend::Feather,
                    _ => usage(),
                }
            }
            "--shard" => shard = triple(&next(&mut i)),
            "--chunk" => inner = triple(&next(&mut i)),
            "--zstd" => zstd_level = next(&mut i).parse().expect("zstd"),
            "--levels" => levels = Some(next(&mut i).parse().expect("levels")),
            "--source-level" => source_level = Some(next(&mut i).parse().expect("level")),
            "--threads" => threads = next(&mut i).parse().expect("threads"),
            "--cache-gb" => cache_gb = next(&mut i).parse().expect("cache"),
            "--work" => work = Some(PathBuf::from(next(&mut i))),
            "--intensity" => intensity_path = Some(PathBuf::from(next(&mut i))),
            _ => usage(),
        }
        i += 1;
    }
    let (Some(pitch), Some(out)) = (pitch, out) else {
        usage()
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .map_err(|e| Error(e.to_string()))?;
    if out.exists() && !dry {
        return Err(Error(format!(
            "{} exists; pick a new name (catalogued volumes are never replaced)",
            out.display()
        )));
    }
    let name = out.file_name().unwrap().to_string_lossy().to_string();
    let parent = out.parent().unwrap_or(Path::new(".")).to_path_buf();
    let tmp = parent.join(format!(".tmp_{name}"));
    let work = work.unwrap_or_else(|| parent.join(format!(".tmp_{name}.work")));
    let t_load = Instant::now();
    let man = Manifest::load(&man_path)?;
    eprintln!(
        "manifest: {} pieces, loaded in {:.1}s",
        man.pieces.len(),
        t_load.elapsed().as_secs_f64()
    );
    let intensity = match &intensity_path {
        Some(ip) => {
            let it = Intensity::load(ip, &man)?;
            eprintln!(
                "intensity: {} ({} pieces corrected, {} identity)",
                ip.display(),
                man.pieces.len() - it.identity_pieces.len(),
                it.identity_pieces.len()
            );
            Some(Arc::new(it))
        }
        None => None,
    };
    let cfg = Config {
        pitch,
        dir: tmp.clone(),
        work: work.clone(),
        name: name.trim_end_matches(".ome.zarr").to_string(),
        region_um: region,
        labels,
        source_channel,
        blend,
        shard_zyx: shard,
        inner_zyx: inner,
        sharded,
        zstd_level,
        levels,
        source_level,
        cache_bytes: (cache_gb * 1e9) as u64,
        min_level_dim: 128,
        intensity,
    };
    let r = Renderer::new(&man, cfg)?;
    if dry {
        println!(
            "{}",
            json!({"shapes_xyz": r.shapes, "leaf_blocks": r.stats.leaves_total.load(Ordering::Relaxed),
            "leaf_voxels": r.stats.leaves_total.load(Ordering::Relaxed) as f64 * shard.iter().product::<usize>() as f64})
        );
        return Ok(());
    }
    let params = r.params_json();
    let pfile = work.join("params.json");
    if pfile.exists() {
        let old = read_json(&pfile)?;
        if old != params {
            return Err(Error(format!(
                "{} holds a different run's parameters; resume needs identical arguments",
                pfile.display()
            )));
        }
        eprintln!("resuming: {} journaled nodes", r.resumed());
    } else {
        write_atomic(&pfile, serde_json::to_string_pretty(&params)?.as_bytes())?;
    }
    r.write_metadata(json!({"status": "rendering"}))?;
    eprintln!(
        "levels {} shapes {:?}  leaf blocks {}  threads {threads}  out {}",
        r.shapes.len(),
        r.shapes,
        r.stats.leaves_total.load(Ordering::Relaxed),
        tmp.display()
    );
    // progress stream (blockflow-progress envelope) + stderr heartbeat
    let header = json!({"type": "run_started", "schema": blockflow_progress::SCHEMA, "version": blockflow_progress::VERSION,
        "level": "summary", "run": name, "t_unix_ms": now_ms(), "strategy": "assembly-render octree",
        "volume": r.shapes[0], "tasks": r.stats.leaves_total.load(Ordering::Relaxed), "phases": []});
    let pw = Arc::new(std::sync::Mutex::new(
        blockflow_progress::StreamWriter::create(work.join("progress.jsonl"), header)?,
    ));
    let t0 = Instant::now();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let result = std::thread::scope(|s| {
        let rr = &r;
        let stop2 = stop.clone();
        let pw2 = pw.clone();
        s.spawn(move || {
            let mut last = Instant::now();
            while !stop2.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if last.elapsed() < Duration::from_secs(20) {
                    continue;
                }
                last = Instant::now();
                let st = &rr.stats;
                let (d, tot) = (st.leaves_done.load(Ordering::Relaxed), st.leaves_total.load(Ordering::Relaxed));
                let el = t0.elapsed().as_secs_f64();
                let c = rr.cache();
                let (h, m) = (c.hits.load(Ordering::Relaxed), c.misses.load(Ordering::Relaxed));
                eprintln!(
                    "[{:>7.0}s] leaves {d}/{tot} ({:.1}%)  written {:.2} GB  samples {:.2e}/s  src read {:.1} GB  cache hit {:.1}%",
                    el,
                    100.0 * d as f64 / tot.max(1) as f64,
                    st.stored_bytes.load(Ordering::Relaxed) as f64 / 1e9,
                    st.samples.load(Ordering::Relaxed) as f64 / el,
                    c.read_bytes.load(Ordering::Relaxed) as f64 / 1e9,
                    100.0 * h as f64 / (h + m).max(1) as f64
                );
                let _ = pw2.lock().unwrap().write(
                    &json!({"type": "heartbeat", "t_unix_ms": now_ms(), "elapsed_ms": (el * 1000.0) as u64, "seq": d,
                            "admitted": [tot], "done": [d], "stored_bytes": st.stored_bytes.load(Ordering::Relaxed)}),
                    false,
                );
            }
        });
        let res = r.run();
        stop.store(true, Ordering::Relaxed);
        res
    });
    let el = t0.elapsed().as_secs_f64();
    let st = &r.stats;
    let c = r.cache();
    let stats = json!({
        "elapsed_s": el, "threads": threads, "leaves_total": st.leaves_total.load(Ordering::Relaxed),
        "leaves_written": st.leaves_written.load(Ordering::Relaxed), "nodes_written": st.nodes_written.load(Ordering::Relaxed),
        "stored_bytes": st.stored_bytes.load(Ordering::Relaxed), "samples": st.samples.load(Ordering::Relaxed),
        "footprint_miss": st.footprint_miss.load(Ordering::Relaxed), "footprint_unresolved": st.footprint_unresolved.load(Ordering::Relaxed),
        "render_thread_s": st.render_ns.load(Ordering::Relaxed) as f64 / 1e9, "gather_thread_s": st.gather_ns.load(Ordering::Relaxed) as f64 / 1e9,
        "write_thread_s": st.write_ns.load(Ordering::Relaxed) as f64 / 1e9,
        "source_read_bytes_decoded": c.read_bytes.load(Ordering::Relaxed), "cache_hits": c.hits.load(Ordering::Relaxed),
        "cache_misses": c.misses.load(Ordering::Relaxed), "resumed_nodes": r.resumed(),
        "output_voxels_level0": r.shapes[0].iter().map(|&v| v as f64).product::<f64>(),
    });
    let ok = result.is_ok();
    let _ = pw.lock().unwrap().write(
        &json!({"type": "run_finished", "t_unix_ms": now_ms(), "elapsed_ms": (el * 1000.0) as u64,
                "outcome": if ok {"ok"} else {"failed"}, "message": result.as_ref().err().map(|e| e.to_string()),
                "tasks": st.leaves_total.load(Ordering::Relaxed), "done": [st.leaves_done.load(Ordering::Relaxed)]}),
        true,
    );
    write_atomic(
        &work.join("stats.json"),
        serde_json::to_string_pretty(&stats)?.as_bytes(),
    )?;
    result?;
    r.write_metadata(json!({"status": "complete", "stats": stats}))?;
    std::fs::rename(&tmp, &out)?;
    println!("{}", serde_json::to_string_pretty(&stats)?);
    eprintln!("wrote {}", out.display());
    Ok(())
}
