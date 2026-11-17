// SPDX-License-Identifier: MIT
//! Known-only gradient moments with explicit composed support weights.
//!
//! Zero padding applies ONLY to weighted numerators/observation weights, meaning
//! absence. It is never an observed zero intensity or an outside gradient.
//! Gaussian arithmetic is the shared ridge kernel; no copied convolution.
use super::StructureTensor;
use crate::{
    error::{Error, Result},
    ops::{
        ridge::{gaussian_smooth_into, gaussian_weights},
        shapes_agree,
    },
};
use ndarray::{s, Array3, ArrayView3};

pub struct SupportWeightedTensor {
    /// INDEX derivative components in ARRAY-axis `[00,11,22,01,02,12]` order.
    /// Apply TensorCalibration before eigendecomposition.
    pub components_index: [Array3<f64>; 6],
    /// Per-centre derivative observation weight before integration.
    pub gradient_weight: Array3<f64>,
    /// G_rho(gradient_weight), including derivative Gaussian and finite-difference
    /// availability. A declared effective observation fraction, not probability.
    pub known_weight_fraction: Array3<f64>,
    /// Known-gradient-weighted fraction of derivative axes using one-sided
    /// differences, averaged by the integration kernel. Unknown => NaN.
    pub one_sided_axis_fraction: Array3<f64>,
}
/// Smooth a weighted numerator/density with absent observations beyond array.
/// Padding by each finite kernel radius prevents the existing clamped kernel
/// from inventing observations in the retained output. Scratch is expanded by
/// 2*radius per axis; caller must budget it. No full-volume adapter is implied.
fn smooth_absent(input: ArrayView3<'_, f64>, kernels: &[Vec<f64>; 3]) -> Result<Array3<f64>> {
    let shape = input.shape();
    let radius = kernels.each_ref().map(|k| k.len() / 2);
    let n: [usize; 3] = std::array::from_fn(|d| shape[d] + 2 * radius[d]);
    let mut padded = Array3::zeros((n[0], n[1], n[2]));
    padded
        .slice_mut(s![
            radius[0]..radius[0] + shape[0],
            radius[1]..radius[1] + shape[1],
            radius[2]..radius[2] + shape[2]
        ])
        .assign(&input);
    let mut smoothed = Array3::zeros(padded.raw_dim());
    gaussian_smooth_into(padded.view(), kernels, smoothed.view_mut())?;
    Ok(smoothed
        .slice(s![
            radius[0]..radius[0] + shape[0],
            radius[1]..radius[1] + shape[1],
            radius[2]..radius[2] + shape[2]
        ])
        .to_owned())
}
/// Construct normalized known-only gradient moments ONCE.
///
/// I_sigma=G_sigma(valid*I)/G_sigma(valid), evaluated only at acquired finite
/// centres. Gradients use two acquired neighbours, or acquired centre+one
/// neighbour at an end; no observation outside valid input is differentiated.
/// Central derivative support is the mean Gaussian weight of its two taps;
/// one-sided support is half the minimum of its two acquired tap weights.
/// The gradient weight is the minimum over the three derivative axes. Finally
/// S=G_rho(q*g*g^T)/G_rho(q). Partial support is retained, never hard rejected.
///
/// Scale/reach units follow StructureTensor (ARRAY voxels). Components remain
/// INDEX derivatives; physical XYZ calibration belongs to the eigensystem API.
/// True tissue/background intensity edges are real observations; this does not
/// classify tissue, cut surfaces, vessels, or camera validity beyond `known`.
pub fn support_weighted_components<T>(
    tensor: &StructureTensor,
    input: ArrayView3<'_, T>,
    known: ArrayView3<'_, bool>,
) -> Result<SupportWeightedTensor>
where
    T: Copy + Into<f64>,
{
    shapes_agree(input.shape(), known.shape(), "support-aware tensor input")?;
    if input.shape().iter().any(|n| *n < 2) {
        return Err(Error::invalid(
            "3D supported gradients need at least two samples on each axis",
        ));
    }
    let dim = input.raw_dim();
    let shape = [input.shape()[0], input.shape()[1], input.shape()[2]];
    let mut observed = Array3::from_elem(dim, false);
    let mut numerator = Array3::zeros(dim);
    let mut weights = Array3::zeros(dim);
    for ((at, &value), valid) in input.indexed_iter().zip(known.iter()) {
        let value = value.into();
        let yes = *valid && value.is_finite();
        observed[at] = yes;
        if yes {
            numerator[at] = value;
            weights[at] = 1.;
        }
    }
    let sigma = tensor.sigma();
    let rho = tensor.rho();
    let trunc = tensor.truncate();
    let derivative = [
        gaussian_weights(sigma[0], trunc)?,
        gaussian_weights(sigma[1], trunc)?,
        gaussian_weights(sigma[2], trunc)?,
    ];
    let mut mean = smooth_absent(numerator.view(), &derivative)?;
    let smooth_weight = smooth_absent(weights.view(), &derivative)?;
    drop(numerator);
    drop(weights);
    for (value, &weight) in mean.iter_mut().zip(smooth_weight.iter()) {
        *value = if weight > 0. { *value / weight } else { 0. };
    }
    let mut products = std::array::from_fn::<_, 6, _>(|_| Array3::zeros(dim));
    let mut q = Array3::zeros(dim);
    let mut sided = Array3::zeros(dim);
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let at = [i, j, k];
                if !observed[at] {
                    continue;
                }
                let mut gradient = [0.; 3];
                let mut quality = 1f64;
                let mut one_sided = 0.;
                let mut available = true;
                for d in 0..3 {
                    let mut lo = at;
                    let mut hi = at;
                    let lower = at[d] > 0 && {
                        lo[d] -= 1;
                        observed[lo]
                    };
                    let upper = at[d] + 1 < shape[d] && {
                        hi[d] += 1;
                        observed[hi]
                    };
                    let (g, w) = match (lower, upper) {
                        (true, true) => (
                            (mean[hi] - mean[lo]) * 0.5,
                            (smooth_weight[hi] + smooth_weight[lo]) * 0.5,
                        ),
                        (true, false) => {
                            one_sided += 1.;
                            (
                                mean[at] - mean[lo],
                                0.5 * smooth_weight[at].min(smooth_weight[lo]),
                            )
                        }
                        (false, true) => {
                            one_sided += 1.;
                            (
                                mean[hi] - mean[at],
                                0.5 * smooth_weight[at].min(smooth_weight[hi]),
                            )
                        }
                        (false, false) => {
                            available = false;
                            break;
                        }
                    };
                    if !g.is_finite() || !w.is_finite() {
                        return Err(Error::invalid("nonfinite supported gradient arithmetic"));
                    }
                    gradient[d] = g;
                    quality = quality.min(w.clamp(0., 1.));
                }
                if !available || quality <= 0. {
                    continue;
                }
                q[at] = quality;
                sided[at] = quality * one_sided / 3.;
                let [x, y, z] = gradient;
                let components = [x * x, y * y, z * z, x * y, x * z, y * z];
                if !components.iter().all(|v| v.is_finite()) {
                    return Err(Error::invalid("gradient moment overflow"));
                }
                for c in 0..6 {
                    products[c][at] = quality * components[c];
                }
            }
        }
    }
    drop(mean);
    drop(smooth_weight);
    drop(observed);
    let integration = [
        gaussian_weights(rho[0], trunc)?,
        gaussian_weights(rho[1], trunc)?,
        gaussian_weights(rho[2], trunc)?,
    ];
    let mut integrated_weight = smooth_absent(q.view(), &integration)?;
    for w in &mut integrated_weight {
        *w = w.clamp(0., 1.);
    }
    let mut one_sided = smooth_absent(sided.view(), &integration)?;
    drop(sided);
    for (v, &w) in one_sided.iter_mut().zip(integrated_weight.iter()) {
        *v = if w > 0. {
            (*v / w).clamp(0., 1.)
        } else {
            f64::NAN
        };
    }
    for component in &mut products {
        let mut integrated = smooth_absent(component.view(), &integration)?;
        for (v, &w) in integrated.iter_mut().zip(integrated_weight.iter()) {
            *v = if w > 0. { *v / w } else { 0. };
        }
        *component = integrated;
    }
    Ok(SupportWeightedTensor {
        components_index: products,
        gradient_weight: q,
        known_weight_fraction: integrated_weight,
        one_sided_axis_fraction: one_sided,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::structure_tensor::{psd_eigensystem, TensorCalibration};
    #[test]
    fn constant_with_holes_has_no_invented_boundary_gradient() {
        let image = Array3::from_elem((11, 12, 13), 7.);
        let mut valid = Array3::from_elem(image.raw_dim(), true);
        valid.slice_mut(s![3..6, 4..7, 5..8]).fill(false);
        let t = StructureTensor::new([0.7; 3], [1.2; 3], 3.).unwrap();
        let field = support_weighted_components(&t, image.view(), valid.view()).unwrap();
        for c in &field.components_index {
            assert!(c.iter().all(|v| v.abs() < 1e-25));
        }
        assert!(
            field.known_weight_fraction[[0, 0, 0]] > 0.
                && field.known_weight_fraction[[0, 0, 0]] < 1.
        );
        assert_eq!(field.gradient_weight[[4, 5, 6]], 0.);
    }
    #[test]
    fn acquisition_ends_keep_correct_axis_and_separate_support() {
        let image = Array3::from_shape_fn((17, 17, 9), |(z, y, _)| {
            (-((z as f64 - 8.).powi(2) + (y as f64 - 8.).powi(2)) / 8.).exp()
        });
        let known = Array3::from_elem(image.raw_dim(), true);
        let t = StructureTensor::new([0.6; 3], [1.2; 3], 3.).unwrap();
        let f = support_weighted_components(&t, image.view(), known.view()).unwrap();
        let at = [8, 8, 0];
        let e = psd_eigensystem(
            std::array::from_fn(|c| f.components_index[c][at]),
            TensorCalibration::index_axes([1.; 3], [2, 1, 0]).unwrap(),
        )
        .unwrap();
        assert!(e.minimum_axis_xyz().unwrap()[0].abs() > 0.999);
        assert!(f.known_weight_fraction[at] > 0. && f.known_weight_fraction[at] < 0.7);
        assert!(f.one_sided_axis_fraction[at] > 0.);
    }
    #[test]
    fn supported_halo_tiles_match_full_and_nonfinite_is_unknown() {
        let mut image = Array3::from_shape_fn((31, 23, 21), |(z, y, x)| {
            (x as f64 * 0.2).sin() + (y as f64 * 0.3).cos() + z as f64 * 0.04
        });
        let mut known = Array3::from_elem(image.raw_dim(), true);
        known[[15, 10, 10]] = false;
        image[[12, 11, 8]] = f64::NAN;
        let t = StructureTensor::new([0.6; 3], [1.2; 3], 2.).unwrap();
        let full = support_weighted_components(&t, image.view(), known.view()).unwrap();
        let h = t.reach(0);
        let tile = image.slice(s![15 - h - 1..15 + h + 2, .., ..]);
        let mask = known.slice(s![15 - h - 1..15 + h + 2, .., ..]);
        let part = support_weighted_components(&t, tile, mask).unwrap();
        for z in 0..3 {
            for y in 8..15 {
                for x in 7..14 {
                    let a = [14 + z, y, x];
                    let b = [h + z, y, x];
                    assert!(
                        (full.known_weight_fraction[a] - part.known_weight_fraction[b]).abs()
                            < 1e-14
                    );
                    for c in 0..6 {
                        assert!(
                            (full.components_index[c][a] - part.components_index[c][b]).abs()
                                < 1e-13
                        );
                    }
                }
            }
        }
        assert_eq!(full.gradient_weight[[12, 11, 8]], 0.);
    }
}
