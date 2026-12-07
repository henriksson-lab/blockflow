//! The one sample every emseg percentile is taken over: blockflow's
//! linear-index lattice (`ops::threshold::ValueSampling`), about two million
//! voxels of the volume, reduced by its percentile rule. The in-memory
//! pipeline and the out-of-core run draw it alike, so their levels agree.

use blockflow::ops::threshold::{GlobalThreshold, ValueSampling};
use blockflow::Result;
use ndarray::ArrayView3;

/// The lattice for a volume of `volume` voxels.
pub fn lattice(volume: [usize; 3]) -> ValueSampling {
    ValueSampling::LinearIndex {
        every: (volume.iter().product::<usize>() / 2_000_000).max(1),
    }
}

/// The values of a block at `z0` (whole planes) of `volume` that are on the
/// lattice and pass `keep`, in raster order.
pub fn sample_planes(
    values: ArrayView3<'_, f64>,
    z0: usize,
    volume: [usize; 3],
    keep: impl Fn([usize; 3], f64) -> bool,
) -> Vec<f64> {
    let lattice = lattice(volume);
    values
        .indexed_iter()
        .filter_map(|((z, y, x), &v)| {
            let at = [z0 + z, y, x];
            (lattice.takes(at, volume) && keep([z, y, x], v)).then_some(v)
        })
        .collect()
}

/// Percentiles (`0..=100`) of a sample; zeros for an empty one.
pub fn percentiles(sample: Vec<f64>, at: &[f64]) -> Result<Vec<f64>> {
    if sample.iter().all(|v| !v.is_finite()) {
        return Ok(vec![0.0; at.len()]);
    }
    at.iter()
        .map(|&p| GlobalThreshold::percentile(p)?.of(sample.iter().copied()))
        .collect()
}

/// Percentiles of a whole in-memory volume over the voxels `mask` keeps.
pub fn masked_percentiles(
    values: ArrayView3<'_, f64>,
    mask: ArrayView3<'_, bool>,
    at: &[f64],
) -> Result<Vec<f64>> {
    let volume = [values.shape()[0], values.shape()[1], values.shape()[2]];
    percentiles(sample_planes(values, 0, volume, |p, _| mask[p]), at)
}
