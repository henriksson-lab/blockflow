// SPDX-License-Identifier: MIT
//! A `t, c, z, y, x` OME-Zarr 0.5 image pyramid, written one `(t, c)` volume
//! at a time in z-slabs.
//!
//! Level `k + 1` is the mean of complete `factor` windows of level `k`
//! (`floor(n / f)` per axis, as blockflow's own pyramids are). Its first
//! voxel's centre is at `origin + (cumulative - 1) / 2 · voxel` on each axis.
//! Integer outputs are rounded and clamped to the type's range, with
//! non-finite values stored as 0. Each coarser level is averaged from the
//! stored, already rounded, level above. The group's `zarr.json` is written
//! last, so a half-written image is not a valid OME image.
//!
//! Writing and averaging go in z-slabs sized to the memory given to
//! [`Pyramid::create`], down to one plane per slab.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blockflow::zarr_env::Compression;
use blockflow::zarr_layout::StorageLayout;
use blockflow::{AttachedImage, Dtype, Error, Result};
use ndarray::{s, Array3, ArrayView3};
use serde_json::{json, Value};
use zarrs::array::{Array as ZarrArray, ArraySubset};
use zarrs::filesystem::FilesystemStore;

/// The element types the output can be written as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutType {
    U8,
    U16,
    F32,
}

impl OutType {
    pub fn dtype(self) -> Dtype {
        match self {
            Self::U8 => Dtype::U8,
            Self::U16 => Dtype::U16,
            Self::F32 => Dtype::F32,
        }
    }

    /// The input's own type if it is one of these, else `F32`.
    pub fn like(input: Dtype) -> Self {
        match input {
            Dtype::U8 => Self::U8,
            Dtype::U16 => Self::U16,
            _ => Self::F32,
        }
    }
}

/// Where level 0 sits: `z, y, x` voxel size and the centre of voxel 0.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub voxel: [f64; 3],
    pub origin: [f64; 3],
}

pub struct Pyramid {
    root: PathBuf,
    out: OutType,
    /// `[t, c, z, y, x]` per level.
    shapes: Vec<[usize; 5]>,
    /// Per-step `z, y, x` decimation.
    factors: Vec<[usize; 3]>,
    /// Bytes the slabs of [`Pyramid::write_volume`] may hold at once.
    memory: u64,
}

/// Steps while either in-plane side is at least 128: each halves y and x
/// (an in-plane side already down to 1 stays 1, so no level has an empty
/// axis) and z while z is at least 64.
pub fn factors_for(shape: [usize; 3]) -> Vec<[usize; 3]> {
    let mut factors = Vec::new();
    let mut extent = shape;
    while extent[1] >= 128 || extent[2] >= 128 {
        let f = [
            if extent[0] >= 64 { 2 } else { 1 },
            if extent[1] >= 2 { 2 } else { 1 },
            if extent[2] >= 2 { 2 } else { 1 },
        ];
        factors.push(f);
        extent = [0, 1, 2].map(|a| extent[a] / f[a]);
    }
    factors
}

/// Bytes held per output plane of level `k + 1` while it is averaged: its
/// `fz` source planes of level `k` as stored and as f64, and itself as f64
/// and as stored (at most 4 bytes). Level 0's planes (`fz = 1`, `plane` the
/// level's own) are read as f64 and converted once, which this also covers.
fn bytes_per_plane(plane: usize, fz: usize, coarse_plane: usize) -> u64 {
    (fz * plane * (8 + 4) + coarse_plane * (8 + 4)) as u64
}

/// Planes per slab: as many as `memory` holds at `per_plane` bytes each, at
/// least one and at most `depth`, rounded down to whole chunks of `chunk`
/// planes when there is room for one.
fn slab_planes(memory: u64, per_plane: u64, chunk: usize, depth: usize) -> usize {
    let fit = (memory / per_plane.max(1)).min(depth as u64) as usize;
    let fit = fit.max(1);
    if fit >= chunk {
        fit / chunk * chunk
    } else {
        fit
    }
}

fn chunk_of(shape: [usize; 5]) -> Vec<usize> {
    vec![
        1,
        1,
        shape[2].clamp(1, 64),
        shape[3].clamp(1, 128),
        shape[4].clamp(1, 128),
    ]
}

impl Pyramid {
    /// Create every level's array under the new directory `root`. `memory`
    /// bounds the bytes [`Self::write_volume`] holds at once.
    pub fn create(root: &Path, shape: [usize; 5], out: OutType, memory: u64) -> Result<Self> {
        if shape.contains(&0) {
            return Err(Error::invalid(format!(
                "cannot write an empty image of shape {shape:?}"
            )));
        }
        std::fs::create_dir(root).map_err(|e| {
            Error::invalid(format!(
                "cannot create {} (it must be new): {e}",
                root.display()
            ))
        })?;
        let factors = factors_for([shape[2], shape[3], shape[4]]);
        let mut shapes = vec![shape];
        for f in &factors {
            let p = *shapes.last().expect("level 0");
            shapes.push([p[0], p[1], p[2] / f[0], p[3] / f[1], p[4] / f[2]]);
        }
        for (level, s) in shapes.iter().enumerate() {
            let dir = root.join(level.to_string());
            std::fs::create_dir(&dir).map_err(Error::backend)?;
            let metadata =
                StorageLayout::chunked(chunk_of(*s), Compression::for_dtype(out.dtype()))
                    .array_metadata(
                        s,
                        out.dtype(),
                        json!(0),
                        Some(json!(["t", "c", "z", "y", "x"])),
                    )?;
            std::fs::write(
                dir.join("zarr.json"),
                serde_json::to_vec_pretty(&metadata).map_err(Error::backend)?,
            )
            .map_err(Error::backend)?;
        }
        Ok(Self {
            root: root.to_path_buf(),
            out,
            shapes,
            factors,
            memory,
        })
    }

    fn array(&self, level: usize) -> Result<ZarrArray<FilesystemStore>> {
        let store = Arc::new(
            FilesystemStore::new(self.root.join(level.to_string())).map_err(Error::backend)?,
        );
        ZarrArray::open(store, "/").map_err(Error::backend)
    }

    fn store(&self, level: usize, at: [usize; 5], values: ArrayView3<'_, f64>) -> Result<()> {
        let array = self.array(level)?;
        let (nz, ny, nx) = values.dim();
        let subset = ArraySubset::new_with_start_shape(
            at.iter().map(|&v| v as u64).collect(),
            vec![1, 1, nz as u64, ny as u64, nx as u64],
        )
        .map_err(Error::backend)?;
        let values = values.as_standard_layout();
        let round = |v: f64, max: f64| {
            if v.is_finite() {
                v.round().clamp(0.0, max)
            } else {
                0.0
            }
        };
        match self.out {
            OutType::U8 => {
                let data: Vec<u8> = values.iter().map(|&v| round(v, 255.0) as u8).collect();
                array.store_array_subset(&subset, &data)
            }
            OutType::U16 => {
                let data: Vec<u16> = values.iter().map(|&v| round(v, 65535.0) as u16).collect();
                array.store_array_subset(&subset, &data)
            }
            OutType::F32 => {
                let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
                array.store_array_subset(&subset, &data)
            }
        }
        .map_err(Error::backend)
    }

    fn load(&self, level: usize, t: usize, c: usize, z: usize, nz: usize) -> Result<Array3<f64>> {
        let array = self.array(level)?;
        let s = self.shapes[level];
        let subset = ArraySubset::new_with_start_shape(
            vec![t as u64, c as u64, z as u64, 0, 0],
            vec![1, 1, nz as u64, s[3] as u64, s[4] as u64],
        )
        .map_err(Error::backend)?;
        let values: Vec<f64> = match self.out {
            OutType::U8 => array
                .retrieve_array_subset::<Vec<u8>>(&subset)
                .map_err(Error::backend)?
                .into_iter()
                .map(f64::from)
                .collect(),
            OutType::U16 => array
                .retrieve_array_subset::<Vec<u16>>(&subset)
                .map_err(Error::backend)?
                .into_iter()
                .map(f64::from)
                .collect(),
            OutType::F32 => array
                .retrieve_array_subset::<Vec<f32>>(&subset)
                .map_err(Error::backend)?
                .into_iter()
                .map(f64::from)
                .collect(),
        };
        Array3::from_shape_vec((nz, s[3], s[4]), values).map_err(Error::backend)
    }

    /// Write volume `(t, c)` from the f64 image at `source` (level 0, shape
    /// `z, y, x`), then every coarser level of it.
    pub fn write_volume(&self, t: usize, c: usize, source: &Path) -> Result<()> {
        let s0 = self.shapes[0];
        let image = AttachedImage::at(source);
        let plane = s0[3] * s0[4];
        let rows = slab_planes(
            self.memory,
            bytes_per_plane(plane, 1, 0),
            chunk_of(s0)[2],
            s0[2],
        );
        let mut z = 0;
        while z < s0[2] {
            let n = rows.min(s0[2] - z);
            let slab = image.clone().window([z, 0, 0], [n, s0[3], s0[4]]).read()?;
            self.store(0, [t, c, z, 0, 0], slab.view::<f64>()?)?;
            z += n;
        }
        for (k, f) in self.factors.iter().enumerate() {
            let (above, below) = (self.shapes[k], self.shapes[k + 1]);
            let rows = slab_planes(
                self.memory,
                bytes_per_plane(above[3] * above[4], f[0], below[3] * below[4]),
                chunk_of(below)[2],
                below[2],
            );
            let mut z = 0;
            while z < below[2] {
                let n = rows.min(below[2] - z);
                let fine = self.load(k, t, c, z * f[0], n * f[0])?;
                let coarse = Array3::from_shape_fn((n, below[3], below[4]), |(i, j, l)| {
                    fine.slice(s![
                        i * f[0]..(i + 1) * f[0],
                        j * f[1]..(j + 1) * f[1],
                        l * f[2]..(l + 1) * f[2]
                    ])
                    .mean()
                    .unwrap_or(0.0)
                });
                drop(fine);
                self.store(k + 1, [t, c, z, 0, 0], coarse.view())?;
                z += n;
            }
        }
        Ok(())
    }

    /// The group's `zarr.json`: axes `t, c, z, y, x` with `units` for space,
    /// per-level scale and translation, `channels` as `omero` entries, and
    /// `extra` under `blockflow_destripe`.
    pub fn finish(
        &self,
        name: &str,
        frame: Frame,
        units: [Option<String>; 3],
        channels: Vec<Value>,
        extra: Value,
    ) -> Result<()> {
        let mut axes = vec![
            json!({"name":"t","type":"time"}),
            json!({"name":"c","type":"channel"}),
        ];
        for (axis, unit) in ["z", "y", "x"].iter().zip(&units) {
            let mut a = json!({"name": axis, "type": "space"});
            if let Some(u) = unit {
                a["unit"] = json!(u);
            }
            axes.push(a);
        }
        let mut cumulative = [1usize; 3];
        let mut datasets = Vec::new();
        for level in 0..self.shapes.len() {
            if level > 0 {
                for (a, f) in cumulative.iter_mut().zip(self.factors[level - 1]) {
                    *a *= f;
                }
            }
            let scale: Vec<f64> = (0..3)
                .map(|a| frame.voxel[a] * cumulative[a] as f64)
                .collect();
            let offset: Vec<f64> = (0..3)
                .map(|a| frame.origin[a] + (cumulative[a] as f64 - 1.0) / 2.0 * frame.voxel[a])
                .collect();
            datasets.push(json!({
                "path": level.to_string(),
                "coordinateTransformations": [
                    {"type":"scale","scale":[1.0,1.0,scale[0],scale[1],scale[2]]},
                    {"type":"translation","translation":[0.0,0.0,offset[0],offset[1],offset[2]]}
                ]
            }));
        }
        let group = json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "ome": {
                    "version": "0.5",
                    "multiscales": [{"name": name, "axes": axes, "datasets": datasets}],
                    "omero": {"channels": channels}
                },
                "blockflow_destripe": extra
            }
        });
        std::fs::write(
            self.root.join("zarr.json"),
            serde_json::to_vec_pretty(&group).map_err(Error::backend)?,
        )
        .map_err(Error::backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_level_has_an_empty_axis() {
        for shape in [[12, 1000, 1], [1, 1, 600], [100, 3, 900], [1, 128, 128]] {
            let mut extent = shape;
            for f in factors_for(shape) {
                extent = [0, 1, 2].map(|a| extent[a] / f[a]);
                assert!(extent.iter().all(|&n| n >= 1), "{shape:?} -> {extent:?}");
            }
            assert!(
                extent[1] < 128 && extent[2] < 128,
                "{shape:?} -> {extent:?}"
            );
        }
        assert_eq!(factors_for([100, 300, 1]), [[2, 2, 1], [1, 2, 1]]);
    }

    #[test]
    fn slabs_fit_the_memory() {
        // whole chunks when they fit, fewer planes when they do not, never 0
        assert_eq!(slab_planes(1000, 10, 64, 500), 64);
        assert_eq!(slab_planes(1000, 10, 16, 500), 96);
        assert_eq!(slab_planes(1000, 10, 64, 40), 40);
        assert_eq!(slab_planes(250, 10, 64, 500), 25);
        assert_eq!(slab_planes(5, 10, 64, 500), 1);
    }
}
