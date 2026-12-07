//! Reading crops of the EM volumes and writing results next to them.
//!
//! Everything goes through blockflow's own OME-Zarr access
//! (`ome_zarr::OmeVolumePyramid`, `AttachedImage::window`, `ZarrEnvironment`).
//! This module only removes the ceremony that a crop-sized, in-memory
//! development loop does not need.

use std::path::{Path, PathBuf};

use blockflow::ome_zarr::OmeVolumePyramid;
use blockflow::zarr_env::PyramidSpec;
use blockflow::{Dtype, Error, Result, Voxels, ZarrEnvironment};
use ndarray::Array3;

/// A box in level-0 voxel coordinates, `[z, y, x]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Crop {
    pub start: [usize; 3],
    pub shape: [usize; 3],
}

impl Crop {
    pub fn new(start: [usize; 3], shape: [usize; 3]) -> Self {
        Self { start, shape }
    }

    /// Divide by a pyramid level's per-axis factor, rounding the start down
    /// and the end up so the coarse crop covers the fine one.
    pub fn at_level(&self, factor: [usize; 3]) -> Self {
        let mut start = [0; 3];
        let mut shape = [0; 3];
        for axis in 0..3 {
            let end = self.start[axis] + self.shape[axis];
            start[axis] = self.start[axis] / factor[axis];
            shape[axis] = end.div_ceil(factor[axis]) - start[axis];
        }
        Self { start, shape }
    }
}

/// One of the EM volumes, opened.
pub struct EmVolume {
    pub root: PathBuf,
    pub pyramid: OmeVolumePyramid,
}

impl EmVolume {
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        let pyramid = OmeVolumePyramid::open(&root, 0, 0)?;
        Ok(Self { root, pyramid })
    }

    /// Level shapes, `[z, y, x]`.
    pub fn shapes(&self) -> Vec<[usize; 3]> {
        self.pyramid
            .levels()
            .iter()
            .map(|level| level.shape)
            .collect()
    }

    /// Per-axis downsampling factor of `level` against level 0.
    pub fn factor(&self, level: usize) -> [usize; 3] {
        let shapes = self.shapes();
        let mut factor = [1; 3];
        for axis in 0..3 {
            factor[axis] = (shapes[0][axis] as f64 / shapes[level][axis] as f64).round() as usize;
        }
        factor
    }

    /// Read a crop (or the whole level) as `u16`.
    pub fn read_u16(&self, level: usize, crop: Option<Crop>) -> Result<Array3<u16>> {
        let attached = self.pyramid.attached_level(level)?;
        let attached = match crop {
            Some(crop) => attached.window(crop.start, crop.shape),
            None => attached,
        };
        let voxels = attached.read()?;
        if voxels.dtype() != Dtype::U16 {
            return Err(Error::invalid(format!(
                "expected a uint16 EM volume, found {}",
                voxels.dtype().numpy_name()
            )));
        }
        Ok(voxels.view::<u16>()?.to_owned())
    }
}

/// Write an array as a small multiscale Zarr image (`root/0`, `root/1`, ...)
/// for viewing a crop result. Labels are downsampled by blockflow's pyramid
/// code exactly as intensities are, so only level 0 of a label image is
/// meaningful.
pub fn write_multiscale(root: &Path, voxels: &Voxels, levels: usize) -> Result<()> {
    if root.exists() {
        std::fs::remove_dir_all(root).map_err(Error::backend)?;
    }
    // Factors are per extra level, relative to level 0; one extra level is
    // always written because blockflow's pyramid must shrink.
    let factors = (1..levels.max(2))
        .map(|level| {
            let xy = 1usize << level;
            [1usize.max(xy / 2), xy, xy]
        })
        .collect();
    let spec = PyramidSpec::new(factors)?;
    ZarrEnvironment::build_multiscale(root, voxels, &spec)?;
    Ok(())
}

/// Read level 0 of an image written by [`write_multiscale`] (or any plain
/// Zarr array directory) as `T`.
pub fn read_array<T: blockflow::voxels::VoxelElement>(root: &Path) -> Result<Array3<T>> {
    let level0 = if root.join("0").exists() {
        root.join("0")
    } else {
        root.to_path_buf()
    };
    Ok(blockflow::AttachedImage::at(level0)
        .read()?
        .view::<T>()?
        .to_owned())
}

/// Skeletons from a CSV with header `skeleton_id,z,y,x`, nodes in path order
/// per skeleton (ANNOTATION.md). Consecutive nodes of one id are joined.
pub fn read_skeleton_csv(path: &Path) -> Result<blockflow::segmentation_metrics::Skeletons> {
    let text = std::fs::read_to_string(path).map_err(Error::backend)?;
    let mut skeletons = blockflow::segmentation_metrics::Skeletons::default();
    let mut previous: Option<u64> = None;
    for (line_number, line) in text.lines().enumerate().skip(1) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() < 4 {
            return Err(Error::invalid(format!(
                "{}:{}: expected skeleton_id,z,y,x",
                path.display(),
                line_number + 1
            )));
        }
        let parse = |s: &str| {
            s.parse::<f64>()
                .map_err(|e| Error::invalid(format!("{}:{}: {e}", path.display(), line_number + 1)))
        };
        let id = parse(fields[0])? as u64;
        let node = [parse(fields[1])?, parse(fields[2])?, parse(fields[3])?];
        let index = skeletons.nodes.len();
        skeletons.nodes.push(node);
        skeletons.skeleton_ids.push(id);
        if previous == Some(id) {
            skeletons.edges.push([index - 1, index]);
        }
        previous = Some(id);
    }
    Ok(skeletons)
}
