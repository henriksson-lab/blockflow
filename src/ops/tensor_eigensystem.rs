// SPDX-License-Identifier: MIT
//! Physical 3D PSD tensor eigensystems and dense minimum-axis diagnostics.
//!
//! Components are `[00,11,22,01,02,12]` in ARRAY-axis order. Calibration maps
//! array axes to physical XYZ and, for index derivatives, applies D^-1 S D^-1
//! BEFORE decomposition. Spacing must use one caller-declared physical length
//! unit on all axes; trace then has intensity^2 / length_unit^2. Axes are unitless
//! physical XYZ lines (sign canonicalized), not Hessian minimum-absolute axes.
//!
//! This algebra cannot infer acquisition coverage. Known integration-weight
//! fractions must come from a separately support-aware producer; no input means
//! NaN unknown, never invented full support. Numerical validity is separate.
use crate::{
    error::{Error, Result},
    ops::{ridge::symmetric_eigenvalues, shapes_agree},
};
use ndarray::{ArrayView3, ArrayViewMut3};

/// Validated component-axis mapping and derivative calibration.
#[derive(Clone, Copy, Debug)]
pub struct TensorCalibration {
    axis_to_xyz: [usize; 3],
    inverse_spacing_xyz: [f64; 3],
}
impl TensorCalibration {
    pub fn index_axes(spacing_xyz: [f64; 3], array_axis_to_xyz: [usize; 3]) -> Result<Self> {
        if !spacing_xyz.iter().all(|h| {
            h.is_finite()
                && *h > 0.
                && h.recip().is_finite()
                && (h.recip() * h.recip()).is_finite()
                && h.recip() * h.recip() > 0.
        }) {
            return Err(Error::invalid(
                "tensor spacing XYZ must be positive finite with representable inverse square",
            ));
        }
        let mut result = Self::physical_axes(array_axis_to_xyz)?;
        result.inverse_spacing_xyz = spacing_xyz.map(f64::recip);
        Ok(result)
    }
    pub fn index_xyz(spacing_xyz: [f64; 3]) -> Result<Self> {
        Self::index_axes(spacing_xyz, [0, 1, 2])
    }
    pub fn physical_axes(array_axis_to_xyz: [usize; 3]) -> Result<Self> {
        let mut order = array_axis_to_xyz;
        order.sort_unstable();
        if order != [0, 1, 2] {
            return Err(Error::invalid(
                "array axes must be a permutation of physical XYZ",
            ));
        }
        Ok(Self {
            axis_to_xyz: array_axis_to_xyz,
            inverse_spacing_xyz: [1.; 3],
        })
    }
    /// Components already use physical XYZ derivatives in one common unit.
    pub fn physical_xyz() -> Self {
        Self {
            axis_to_xyz: [0, 1, 2],
            inverse_spacing_xyz: [1.; 3],
        }
    }
    fn physical(self, c: [f64; 6]) -> [f64; 6] {
        let array = [[c[0], c[3], c[4]], [c[3], c[1], c[5]], [c[4], c[5], c[2]]];
        let mut m = [[0.; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let x = self.axis_to_xyz[a];
                let y = self.axis_to_xyz[b];
                m[x][y] = array[a][b] * self.inverse_spacing_xyz[x] * self.inverse_spacing_xyz[y];
            }
        }
        [m[0][0], m[1][1], m[2][2], m[0][1], m[0][2], m[1][2]]
    }
}

/// Ascending algebraic PSD eigenvalues; repeated eigenspaces have no unique
/// eigenvector and are None. No arbitrary basis is presented as a measurement.
#[derive(Clone, Debug)]
pub struct PsdEigensystem {
    pub eigenvalues_ascending: [f64; 3],
    pub eigenvectors_xyz_ascending: [Option<[f64; 3]>; 3],
    pub trace: f64,
    /// (lambda_middle-lambda_min)/lambda_max, zero if minimum axis unresolved.
    /// Geometric uniqueness only: NOT signal strength or vessel probability.
    pub line_axis_uniqueness: f64,
}
impl PsdEigensystem {
    pub fn minimum_axis_xyz(&self) -> Option<[f64; 3]> {
        self.eigenvectors_xyz_ascending[0]
    }
    /// `[xx,yy,zz,xy,xz,yz]` in physical XYZ; sign invariant.
    pub fn minimum_axis_dyad_xyz(&self) -> Option<[f64; 6]> {
        self.minimum_axis_xyz().map(|v| {
            [
                v[0] * v[0],
                v[1] * v[1],
                v[2] * v[2],
                v[0] * v[1],
                v[0] * v[2],
                v[1] * v[2],
            ]
        })
    }
}
// The shared analytic cubic loses O(sqrt(eps)) relative precision at repeated
// roots. This numerical resolution threshold is not a biological confidence
// cutoff. Tiny negative roots within it are PSD roundoff, not a new direction.
const ROOT_RESOLUTION: f64 = 8. * 1.4901161193847656e-8;
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn eigenvector(m: [f64; 6], lambda: f64) -> Option<[f64; 3]> {
    let rows = [
        [m[0] - lambda, m[3], m[4]],
        [m[3], m[1] - lambda, m[5]],
        [m[4], m[5], m[2] - lambda],
    ];
    let mut best = [0.; 3];
    let mut score = 0.;
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let v = cross(rows[a], rows[b]);
        let n = v.iter().map(|x| x * x).sum::<f64>();
        if n > score {
            score = n;
            best = v;
        }
    }
    if score <= 0. || !score.is_finite() {
        return None;
    }
    let norm = score.sqrt();
    let mut v = best.map(|x| x / norm);
    let mut largest = 0;
    for d in 1..3 {
        if v[d].abs() > v[largest].abs() {
            largest = d;
        }
    }
    if v[largest] < 0. {
        v = v.map(|x| -x);
    }
    let residual = [
        m[0] * v[0] + m[3] * v[1] + m[4] * v[2] - lambda * v[0],
        m[3] * v[0] + m[1] * v[1] + m[5] * v[2] - lambda * v[1],
        m[4] * v[0] + m[5] * v[1] + m[2] * v[2] - lambda * v[2],
    ];
    if residual.iter().map(|x| x * x).sum::<f64>().sqrt() > 4. * ROOT_RESOLUTION {
        None
    } else {
        Some(v)
    }
}
/// None for nonfinite, non-PSD beyond the analytic solver's stated roundoff
/// resolution, or unrepresentable trace. Zero tensor is valid, without axes.
pub fn psd_eigensystem(
    components: [f64; 6],
    calibration: TensorCalibration,
) -> Option<PsdEigensystem> {
    let physical = calibration.physical(components);
    if !physical.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale = physical.iter().fold(0f64, |s, v| s.max(v.abs()));
    if scale == 0. {
        return Some(PsdEigensystem {
            eigenvalues_ascending: [0.; 3],
            eigenvectors_xyz_ascending: [None; 3],
            trace: 0.,
            line_axis_uniqueness: 0.,
        });
    }
    let m = physical.map(|x| x / scale);
    let mut raw = symmetric_eigenvalues(m);
    raw.sort_by(f64::total_cmp);
    if raw[0] < -ROOT_RESOLUTION {
        return None;
    }
    let values = raw.map(|x| x.max(0.) * scale);
    let trace = values.iter().sum::<f64>();
    if !trace.is_finite() {
        return None;
    }
    let mut directions = [None; 3];
    for i in 0..3 {
        let gap = (0..3)
            .filter(|&j| j != i)
            .map(|j| (raw[i] - raw[j]).abs())
            .fold(f64::INFINITY, f64::min);
        if gap > ROOT_RESOLUTION {
            directions[i] = eigenvector(m, raw[i]);
        }
    }
    let uniqueness = if directions[0].is_some() && values[2] > 0. {
        ((values[1] - values[0]) / values[2]).clamp(0., 1.)
    } else {
        0.
    };
    Some(PsdEigensystem {
        eigenvalues_ascending: values,
        eigenvectors_xyz_ascending: directions,
        trace,
        line_axis_uniqueness: uniqueness,
    })
}

/// Dense outputs share input shape. Unresolved axes are zero with
/// axis_determined=false. Invalid matrices additionally set tensor_valid=false.
/// known_weight_fraction merely copies explicit supplied coverage (or NaN).
pub struct TensorAxisOutputs<'a> {
    pub eigenvalues_ascending: [ArrayViewMut3<'a, f64>; 3],
    pub minimum_axis_xyz: [ArrayViewMut3<'a, f64>; 3],
    pub line_axis_uniqueness: ArrayViewMut3<'a, f64>,
    pub trace: ArrayViewMut3<'a, f64>,
    pub tensor_valid: ArrayViewMut3<'a, bool>,
    pub axis_determined: ArrayViewMut3<'a, bool>,
    pub known_weight_fraction: ArrayViewMut3<'a, f64>,
}
/// One decomposition per voxel, not separate eigenvalue and eigenvector passes.
/// Component order is ARRAY `[00,11,22,01,02,12]`; outputs are physical XYZ.
/// Coverage, if provided, must describe the producer's COMPOSED integration
/// support; a raw voxel-valid mask is not a substitute. No hard support cutoff.
pub fn tensor_axis_into(
    components: [ArrayView3<'_, f64>; 6],
    calibration: TensorCalibration,
    known_weight_fraction: Option<ArrayView3<'_, f64>>,
    mut out: TensorAxisOutputs<'_>,
) -> Result<()> {
    let shape = components[0].shape();
    for c in &components {
        shapes_agree(shape, c.shape(), "tensor components")?;
    }
    for o in out
        .eigenvalues_ascending
        .iter()
        .chain(out.minimum_axis_xyz.iter())
    {
        shapes_agree(shape, o.shape(), "tensor axis output")?;
    }
    for o in [
        &out.line_axis_uniqueness,
        &out.trace,
        &out.known_weight_fraction,
    ] {
        shapes_agree(shape, o.shape(), "tensor quality output")?;
    }
    shapes_agree(shape, out.tensor_valid.shape(), "tensor validity")?;
    shapes_agree(shape, out.axis_determined.shape(), "axis validity")?;
    if let Some(known) = known_weight_fraction.as_ref() {
        shapes_agree(shape, known.shape(), "known tensor integration fraction")?;
        if !known
            .iter()
            .all(|v| v.is_nan() || (v.is_finite() && (0. ..=1.).contains(v)))
        {
            return Err(Error::invalid(
                "known integration fraction must be [0,1] or NaN unknown",
            ));
        }
    }
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let at = [i, j, k];
                let e = psd_eigensystem(std::array::from_fn(|c| components[c][at]), calibration);
                let axis = e.as_ref().and_then(PsdEigensystem::minimum_axis_xyz);
                for d in 0..3 {
                    out.eigenvalues_ascending[d][at] =
                        e.as_ref().map_or(0., |e| e.eigenvalues_ascending[d]);
                    out.minimum_axis_xyz[d][at] = axis.map_or(0., |v| v[d]);
                }
                out.tensor_valid[at] = e.is_some();
                out.axis_determined[at] = axis.is_some();
                out.trace[at] = e.as_ref().map_or(0., |e| e.trace);
                out.line_axis_uniqueness[at] = e.as_ref().map_or(0., |e| e.line_axis_uniqueness);
                out.known_weight_fraction[at] = known_weight_fraction
                    .as_ref()
                    .map_or(f64::NAN, |known| known[at]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{s, Array3};
    fn components(m: [[f64; 3]; 3]) -> [f64; 6] {
        [m[0][0], m[1][1], m[2][2], m[0][1], m[0][2], m[1][2]]
    }
    fn cylinder() -> ([f64; 6], [f64; 3]) {
        let t = [1. / 3f64.sqrt(); 3];
        (
            components(std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if i == j {
                        1. - t[i] * t[j]
                    } else {
                        -t[i] * t[j]
                    }
                })
            })),
            t,
        )
    }
    #[test]
    fn rotated_cylinder_sorted_axes_and_dyad() {
        let (m, t) = cylinder();
        let e = psd_eigensystem(m, TensorCalibration::physical_xyz()).unwrap();
        let axis = e.minimum_axis_xyz().unwrap();
        assert!((axis.iter().zip(t).map(|(a, b)| a * b).sum::<f64>().abs() - 1.).abs() < 1e-12);
        assert!(e.eigenvalues_ascending[0].abs() < 1e-12);
        assert!((e.line_axis_uniqueness - 1.).abs() < 1e-12);
        assert!(
            e.eigenvectors_xyz_ascending[1].is_none() && e.eigenvectors_xyz_ascending[2].is_none()
        );
        assert!(e
            .minimum_axis_dyad_xyz()
            .unwrap()
            .iter()
            .all(|v| (*v - 1. / 3.).abs() < 1e-12));
    }
    #[test]
    fn anisotropic_spacing_and_zyx_axes_are_explicit() {
        let (m, t) = cylinder();
        let physical = [[m[0], m[3], m[4]], [m[3], m[1], m[5]], [m[4], m[5], m[2]]];
        let h = [1., 2., 4.];
        let index = std::array::from_fn(|i| std::array::from_fn(|j| physical[i][j] * h[i] * h[j]));
        let raw = components(index);
        let proper = psd_eigensystem(raw, TensorCalibration::index_xyz(h).unwrap())
            .unwrap()
            .minimum_axis_xyz()
            .unwrap();
        assert!((proper.iter().zip(t).map(|(a, b)| a * b).sum::<f64>().abs() - 1.).abs() < 1e-12);
        let omitted = psd_eigensystem(raw, TensorCalibration::physical_xyz())
            .unwrap()
            .minimum_axis_xyz()
            .unwrap();
        assert!(omitted.iter().zip(t).map(|(a, b)| a * b).sum::<f64>().abs() < 0.93);
        let zyx = components(std::array::from_fn(|i| {
            std::array::from_fn(|j| index[2 - i][2 - j])
        }));
        let reversed =
            psd_eigensystem(zyx, TensorCalibration::index_axes(h, [2, 1, 0]).unwrap()).unwrap();
        assert!(
            (reversed
                .minimum_axis_xyz()
                .unwrap()
                .iter()
                .zip(proper)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .abs()
                - 1.)
                .abs()
                < 1e-12
        );
    }
    #[test]
    fn planar_isotropic_roundoff_and_invalid_data() {
        for m in [[1., 0., 0., 0., 0., 0.], [1., 1., 1., 0., 0., 0.], [0.; 6]] {
            let e = psd_eigensystem(m, TensorCalibration::physical_xyz()).unwrap();
            assert!(e.minimum_axis_xyz().is_none());
            assert_eq!(e.line_axis_uniqueness, 0.);
        }
        assert!(psd_eigensystem(
            [-1e-15, 1., 2., 0., 0., 0.],
            TensorCalibration::physical_xyz()
        )
        .is_some());
        assert!(psd_eigensystem(
            [-1e-3, 1., 2., 0., 0., 0.],
            TensorCalibration::physical_xyz()
        )
        .is_none());
        assert!(psd_eigensystem(
            [f64::NAN, 1., 2., 0., 0., 0.],
            TensorCalibration::physical_xyz()
        )
        .is_none());
        for h in [[0., 1., 1.], [-1., 1., 1.], [f64::INFINITY, 1., 1.]] {
            assert!(TensorCalibration::index_xyz(h).is_err());
        }
        assert!(TensorCalibration::physical_axes([0, 0, 2]).is_err());
    }
    #[test]
    fn dense_coverage_is_separate_and_not_fabricated() {
        let shape = (2, 2, 2);
        let (c, _) = cylinder();
        let input = c.map(|v| Array3::from_elem(shape, v));
        let mut eigen = std::array::from_fn::<_, 3, _>(|_| Array3::zeros(shape));
        let mut axis = std::array::from_fn::<_, 3, _>(|_| Array3::zeros(shape));
        let mut trace = Array3::zeros(shape);
        let mut uniqueness = Array3::zeros(shape);
        let mut valid = Array3::from_elem(shape, false);
        let mut determined = valid.clone();
        let mut known = Array3::zeros(shape);
        let [e0, e1, e2] = &mut eigen;
        let [a0, a1, a2] = &mut axis;
        tensor_axis_into(
            input.each_ref().map(|a| a.view()),
            TensorCalibration::physical_xyz(),
            None,
            TensorAxisOutputs {
                eigenvalues_ascending: [e0.view_mut(), e1.view_mut(), e2.view_mut()],
                minimum_axis_xyz: [a0.view_mut(), a1.view_mut(), a2.view_mut()],
                line_axis_uniqueness: uniqueness.view_mut(),
                trace: trace.view_mut(),
                tensor_valid: valid.view_mut(),
                axis_determined: determined.view_mut(),
                known_weight_fraction: known.view_mut(),
            },
        )
        .unwrap();
        assert!(known.iter().all(|v| v.is_nan()));
        assert!(determined.iter().all(|v| *v));
        let partial = Array3::from_elem(shape, 0.63);
        tensor_axis_into(
            input.each_ref().map(|a| a.view()),
            TensorCalibration::physical_xyz(),
            Some(partial.view()),
            TensorAxisOutputs {
                eigenvalues_ascending: [e0.view_mut(), e1.view_mut(), e2.view_mut()],
                minimum_axis_xyz: [a0.view_mut(), a1.view_mut(), a2.view_mut()],
                line_axis_uniqueness: uniqueness.view_mut(),
                trace: trace.view_mut(),
                tensor_valid: valid.view_mut(),
                axis_determined: determined.view_mut(),
                known_weight_fraction: known.view_mut(),
            },
        )
        .unwrap();
        assert!(known.iter().all(|v| *v == 0.63));
        assert!(
            determined.iter().all(|v| *v),
            "partial acquisition must not erase measured axes"
        );
        // A tilewise algebra pass equals the corresponding full tensor arrays.
        let mut result = Array3::zeros(shape);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    result[[i, j, k]] = psd_eigensystem(c, TensorCalibration::physical_xyz())
                        .unwrap()
                        .trace;
                }
            }
        }
        assert_eq!(trace, result);
        assert_eq!(input[0].slice(s![0..1, .., ..]).shape(), &[1, 2, 2]);
    }
    fn component_arrays(
        tensor: &super::super::StructureTensor,
        input: ArrayView3<'_, f64>,
    ) -> [Array3<f64>; 6] {
        let dim = input.raw_dim();
        let mut output = std::array::from_fn(|_| Array3::zeros(dim));
        let [a, b, c, d, e, f] = &mut output;
        tensor
            .components_into(
                input,
                [
                    a.view_mut(),
                    b.view_mut(),
                    c.view_mut(),
                    d.view_mut(),
                    e.view_mut(),
                    f.view_mut(),
                ],
            )
            .unwrap();
        output
    }
    #[test]
    fn image_cylinder_and_declared_halo_match_full_components_and_axes() {
        let t = [0.4f64, 0.5, (1f64 - 0.16 - 0.25).sqrt()];
        let image = Array3::from_shape_fn((33, 33, 33), |(x, y, z)| {
            let p = [x as f64 - 16., y as f64 - 16., z as f64 - 16.];
            let along = p.iter().zip(t).map(|(a, b)| a * b).sum::<f64>();
            let radius2 = p.iter().map(|x| x * x).sum::<f64>() - along * along;
            (-radius2 / 8.).exp()
        });
        let tensor = super::super::StructureTensor::new([0.6; 3], [1.2; 3], 2.).unwrap();
        let full = component_arrays(&tensor, image.view());
        let at = [16, 16, 16];
        let e = psd_eigensystem(
            std::array::from_fn(|i| full[i][at]),
            TensorCalibration::physical_xyz(),
        )
        .unwrap();
        let axis = e.minimum_axis_xyz().unwrap();
        assert!(axis.iter().zip(t).map(|(a, b)| a * b).sum::<f64>().abs() > 0.995);
        let halo = tensor.reach(0);
        let tile = image
            .slice(s![16 - halo - 1..16 + halo + 2, .., ..])
            .to_owned();
        let part = component_arrays(&tensor, tile.view());
        for x in 0..3 {
            for y in 10..23 {
                for z in 10..23 {
                    let global = [15 + x, y, z];
                    let local = [halo + x, y, z];
                    for c in 0..6 {
                        assert!(
                            (full[c][global] - part[c][local]).abs() < 1e-13,
                            "component{c}"
                        );
                    }
                    let one = psd_eigensystem(
                        std::array::from_fn(|i| full[i][global]),
                        TensorCalibration::physical_xyz(),
                    )
                    .unwrap();
                    let two = psd_eigensystem(
                        std::array::from_fn(|i| part[i][local]),
                        TensorCalibration::physical_xyz(),
                    )
                    .unwrap();
                    assert_eq!(one.eigenvalues_ascending, two.eigenvalues_ascending);
                    assert_eq!(one.minimum_axis_dyad_xyz(), two.minimum_axis_dyad_xyz());
                }
            }
        }
    }
}
