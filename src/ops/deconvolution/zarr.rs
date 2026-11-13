// SPDX-License-Identifier: MIT
//! Bounded region storage for the deconvolution passes. Scratch chunks are
//! uncompressed and block-aligned; codecs operate serially inside each worker.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use zarrs::array::codec::api::CodecOptions;
use zarrs::array::{Array, ArrayBuilder, ArraySubset, FillValue};
use zarrs::filesystem::FilesystemStore;

use super::solver::core_at;
use super::{Box3, Report, Source, StateStore};
use crate::geometry::BlockGrid;
use crate::region::Region;
use crate::zarr_env::{zarr_data_type, AttachedImage, AttachedRegionReader};
use crate::{Dtype, Error, Result};

pub struct ZarrSource {
    reader: AttachedRegionReader,
}

impl ZarrSource {
    /// Accepts channel/time/window selections already carried by AttachedImage.
    /// Opens metadata once; every subsequent read touches only its region.
    pub fn open(image: &AttachedImage) -> Result<Self> {
        Ok(Self {
            reader: image.region_reader()?,
        })
    }
}

impl Source for ZarrSource {
    fn shape(&self) -> [usize; 3] {
        self.reader.shape()
    }
    fn read(&self, region: Box3) -> Result<Vec<f32>> {
        region.check(self.shape())?;
        let pixels = self
            .reader
            .read(&Region::new(&region.start, &region.shape))?;
        // This adapter accepts all numeric source types. f64/u64 observations
        // deliberately become f32; callers needing exact integer counts above
        // 2^24 must rescale or select a different method.
        let widened = pixels.widened();
        Ok(widened.iter().map(|&v| v as f32).collect())
    }
    fn scratch_bytes(&self, shape: [usize; 3]) -> u64 {
        // Returned f32 region is counted by the solver. Additional typed read,
        // widening, codec buffers and one decoded chunk (serial decoding).
        let region = shape.into_iter().map(|d| d as u64).product::<u64>();
        region
            .saturating_mul(self.reader.dtype().size_of() as u64 + 8)
            .saturating_add(self.reader.decoded_chunk_bytes().saturating_mul(4))
    }
}

/// Four chunked scratch arrays, independent of the iteration count. The
/// directory must not exist; previous outputs are never overwritten.
pub struct ZarrState {
    root: PathBuf,
    shape: [usize; 3],
    block: [usize; 3],
    arrays: [Array<FilesystemStore>; 4],
}

fn subset(region: Box3) -> Result<ArraySubset> {
    ArraySubset::new_with_start_shape(
        region.start.map(|d| d as u64).to_vec(),
        region.shape.map(|d| d as u64).to_vec(),
    )
    .map_err(Error::backend)
}

fn serial() -> CodecOptions {
    CodecOptions::default().with_concurrent_target(1)
}

impl ZarrState {
    pub fn create(root: impl AsRef<Path>, shape: [usize; 3], block: [usize; 3]) -> Result<Self> {
        super::fft::checked_voxels(shape)?;
        let grid = super::solver::balanced_grid(shape, block)?;
        let root = root.as_ref().to_path_buf();
        if let Some(parent) = root.parent() {
            std::fs::create_dir_all(parent).map_err(Error::backend)?;
        }
        std::fs::create_dir(&root).map_err(Error::backend)?;
        let store = Arc::new(FilesystemStore::new(&root).map_err(Error::backend)?);
        let mut arrays = Vec::new();
        for name in ["estimate0", "estimate1", "estimate2", "ratio"] {
            let array = ArrayBuilder::new(
                shape.map(|d| d as u64).to_vec(),
                grid.block().map(|d| d as u64).to_vec(),
                zarr_data_type(Dtype::F32)?,
                FillValue::from(f32::NAN),
            )
            .build(store.clone(), &format!("/{name}"))
            .map_err(Error::backend)?;
            array.store_metadata().map_err(Error::backend)?;
            arrays.push(array);
        }
        Ok(Self {
            root,
            shape,
            block: grid.block(),
            arrays: arrays
                .try_into()
                .map_err(|_| Error::invalid("expected four state arrays"))?,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn block(&self) -> [usize; 3] {
        self.block
    }

    /// Export the cropped, offset-corrected result as an f32 Zarr v3 array.
    /// The caller can publish NGFF metadata around this array. Export is
    /// streamed; a failure leaves an incomplete array at the new destination.
    pub fn export(
        &self,
        report: &Report,
        offset: f32,
        output: impl AsRef<Path>,
        budget: &crate::budget::MemoryBudget,
    ) -> Result<()> {
        if report.current_slot >= 3
            || report.latent_shape != self.shape
            || !offset.is_finite()
            || (0..3).any(|a| report.observed_start[a] > (self.shape[a] - 1) / 2)
        {
            return Err(Error::invalid(
                "result report does not describe this deconvolution store",
            ));
        }
        let observed = std::array::from_fn(|a| self.shape[a] - 2 * report.observed_start[a]);
        let grid = BlockGrid::new(observed, self.block)?;
        let export_bytes = grid
            .block()
            .into_iter()
            .map(|d| d as u64)
            .product::<u64>()
            .saturating_mul(32);
        if export_bytes > budget.total() {
            return Err(Error::invalid(
                "deconvolution export block exceeds memory budget",
            ));
        }
        let _lease = budget.acquire(export_bytes);
        let path = output.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(Error::backend)?;
        }
        std::fs::create_dir(path).map_err(Error::backend)?;
        let storage = Arc::new(FilesystemStore::new(path).map_err(Error::backend)?);
        let array = ArrayBuilder::new(
            observed.map(|d| d as u64).to_vec(),
            grid.block().map(|d| d as u64).to_vec(),
            zarr_data_type(Dtype::F32)?,
            FillValue::from(f32::NAN),
        )
        .build(storage, "/")
        .map_err(Error::backend)?;
        array.store_metadata().map_err(Error::backend)?;
        for t in 0..grid.n_blocks() {
            let core = core_at(&grid, t);
            let mut values = self.read(
                report.current_slot,
                Box3 {
                    start: std::array::from_fn(|a| core.start[a] + report.observed_start[a]),
                    shape: core.shape,
                },
            )?;
            for v in &mut values {
                if !v.is_finite() {
                    return Err(Error::invalid(
                        "cannot export nonfinite/unwritten deconvolution state",
                    ));
                }
                *v = (*v - offset).max(0.);
            }
            array
                .store_array_subset_opt(&subset(core)?, values, &serial())
                .map_err(Error::backend)?;
        }
        Ok(())
    }
}

impl StateStore for ZarrState {
    fn shape(&self) -> [usize; 3] {
        self.shape
    }
    fn read(&self, slot: usize, region: Box3) -> Result<Vec<f32>> {
        region.check(self.shape)?;
        self.arrays
            .get(slot)
            .ok_or_else(|| Error::invalid("unknown deconvolution state slot"))?
            .retrieve_array_subset_opt(&subset(region)?, &serial())
            .map_err(Error::backend)
    }
    fn write(&self, slot: usize, region: Box3, data: &[f32]) -> Result<()> {
        region.check(self.shape)?;
        if data.len() != region.len()
            || (0..3).any(|a| {
                region.start[a] % self.block[a] != 0
                    || region.shape[a] != self.block[a].min(self.shape[a] - region.start[a])
            })
        {
            return Err(Error::invalid(
                "deconvolution state writes must own a complete block-aligned core",
            ));
        }
        self.arrays
            .get(slot)
            .ok_or_else(|| Error::invalid("unknown deconvolution state slot"))?
            .store_array_subset_opt(&subset(region)?, data, &serial())
            .map_err(Error::backend)
    }
    fn scratch_bytes(&self, _shape: [usize; 3]) -> u64 {
        // Region output is counted by the solver. Serial uncompressed I/O can
        // additionally hold chunk read/patch/encode buffers at a clipped edge.
        self.block
            .into_iter()
            .map(|d| d as u64)
            .product::<u64>()
            .saturating_mul(16)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{deconvolve, solve, Method, Options, Psf, Stopping};
    use super::*;
    use crate::{budget::MemoryBudget, zarr_env::ZarrEnvironment, Voxels};
    use ndarray::Array3;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "blockflow-deconvolution-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn shared_budget_pressure_reduces_workers_without_overcommitting() {
        struct Constant {
            budget: MemoryBudget,
        }
        impl Source for Constant {
            fn shape(&self) -> [usize; 3] {
                [20, 40, 56]
            }
            fn read(&self, region: Box3) -> Result<Vec<f32>> {
                assert!(
                    self.budget.reserved_in_use() > 28 << 20,
                    "input reads must be admitted"
                );
                Ok(vec![1.; region.len()])
            }
        }
        let directory = Directory::new();
        let budget = MemoryBudget::new(32 << 20);
        let other_work = budget.acquire(28 << 20);
        let source = Constant {
            budget: budget.clone(),
        };
        let psf = Psf::from_vec([3, 3, 5], vec![1.; 45]).unwrap();
        let options = Options {
            block: [16, 32, 48],
            workers: 8,
            stopping: Stopping::Fixed(1),
            ..Default::default()
        };
        let state = ZarrState::create(
            directory.0.join("state"),
            options.latent_shape(source.shape(), &psf).unwrap(),
            options.block,
        )
        .unwrap();
        let report = solve(&source, &state, &psf, &options, &budget).unwrap();
        assert!((1..8).contains(&report.memory.active_workers));
        assert!(budget.high_water() <= budget.total());
        assert_eq!(budget.oversubscribed(), 0);
        assert_eq!(budget.in_use(), 28 << 20);
        drop(other_work);
        assert_eq!(budget.in_use(), 0);
    }

    #[test]
    fn selected_channel_time_accounts_for_full_physical_decode_chunk() {
        let directory = Directory::new();
        let root = directory.0.join("five-dimensional");
        std::fs::create_dir(&root).unwrap();
        let storage = Arc::new(FilesystemStore::new(&root).unwrap());
        let shape = vec![2, 3, 2, 3, 4];
        let array = ArrayBuilder::new(
            shape.clone(),
            shape.clone(),
            zarr_data_type(Dtype::F32).unwrap(),
            FillValue::from(0f32),
        )
        .build(storage, "/")
        .unwrap();
        array.store_metadata().unwrap();
        array
            .store_array_subset_opt(
                &ArraySubset::new_with_shape(shape),
                (0..144).map(|v| v as f32).collect::<Vec<_>>(),
                &serial(),
            )
            .unwrap();
        let source =
            ZarrSource::open(&AttachedImage::at(root).volume([2, 3, 4], vec![(0, 1), (1, 2)]))
                .unwrap();
        assert_eq!(source.shape(), [2, 3, 4]);
        assert_eq!(
            source
                .read(Box3 {
                    start: [0; 3],
                    shape: source.shape()
                })
                .unwrap(),
            (120..144).map(|v| v as f32).collect::<Vec<_>>()
        );
        assert!(source.scratch_bytes([1; 3]) >= 144 * 4 * 4);
    }

    #[test]
    fn disk_state_matches_resident_with_clipped_chunks_and_windowed_u16_source() {
        let directory = Directory::new();
        let input =
            Array3::from_shape_fn([4, 6, 9], |(z, y, x)| (10 + z * 19 + y * 7 + x * 13) as u16);
        ZarrEnvironment::create(
            directory.0.join("input"),
            &Voxels::from(input.clone()),
            [2, 2, 3],
        )
        .unwrap();
        let attached =
            AttachedImage::at(directory.0.join("input/level0")).window([1, 1, 2], [3, 4, 6]);
        let source = ZarrSource::open(&attached).unwrap();
        let reference_input =
            Array3::from_shape_fn([3, 4, 6], |(z, y, x)| input[[z + 1, y + 1, x + 2]] as f32);
        assert_eq!(source.shape(), [3, 4, 6]);
        let psf = Psf::from_vec(
            [3, 3, 5],
            (0..45).map(|i| ((i * 19 + 1) % 23) as f32).collect(),
        )
        .unwrap();
        for (i, method) in [Method::RichardsonLucy, Method::ScaledHeavyBall]
            .into_iter()
            .enumerate()
        {
            let options = Options {
                method,
                stopping: Stopping::Fixed(4),
                offset: 5.,
                block: [2, 3, 4],
                workers: 3,
                ..Default::default()
            };
            let state = ZarrState::create(
                directory.0.join(format!("state{i}")),
                options.latent_shape(source.shape(), &psf).unwrap(),
                options.block,
            )
            .unwrap();
            let report = solve(
                &source,
                &state,
                &psf,
                &options,
                &MemoryBudget::new(64 << 20),
            )
            .unwrap();
            let target = directory.0.join(format!("result{i}"));
            state
                .export(
                    &report,
                    options.offset,
                    &target,
                    &MemoryBudget::new(64 << 20),
                )
                .unwrap();
            let got = AttachedImage::at(&target).read().unwrap();
            let (expected, _) = deconvolve(
                &reference_input,
                &psf,
                &options,
                &MemoryBudget::new(64 << 20),
            )
            .unwrap();
            let deviation = got
                .view::<f32>()
                .unwrap()
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(deviation < 1e-5, "{method:?}: {deviation}");
            assert_eq!(std::fs::read_dir(state.root()).unwrap().count(), 4);
            assert_eq!(report.memory.resident_input_and_state_bytes, 0);
            assert!(state
                .export(&report, 0., &target, &MemoryBudget::new(64 << 20))
                .is_err());
            assert!(ZarrState::create(state.root(), state.shape(), state.block()).is_err());
            assert!(state
                .write(
                    0,
                    Box3 {
                        start: [1, 0, 0],
                        shape: [1; 3]
                    },
                    &[1.]
                )
                .is_err());
        }
    }
}
