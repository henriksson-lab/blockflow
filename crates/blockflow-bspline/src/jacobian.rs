// SPDX-License-Identifier: MIT
//! Exact derivatives of a field: the Jacobian `dD/dp` of the displacement and the determinant of
//! the pull-back map `p -> p + D(p)`. Same taps and grid conventions as [`super::evaluate_grid`].

use super::{bspline_weights, BSplineDisplacementV1, ControlGrid};

/// Derivatives (per unit of `t`) of the four weights of [`bspline_weights`]`(t)`, same indices.
pub fn bspline_derivative_weights(t: f64) -> (i64, [f64; 4]) {
    let base = t.floor();
    let f = t - base;
    let f2 = f * f;
    (
        base as i64 - 1,
        [
            -(1.0 - f) * (1.0 - f) / 2.0,
            1.5 * f2 - 2.0 * f,
            -1.5 * f2 + f + 0.5,
            f2 / 2.0,
        ],
    )
}

/// `J[c][d] = dD_c / dp_d` of one grid at `p` (field axes; per micrometre). Rows and columns past
/// `dims` are zero.
fn evaluate_grid_jacobian(
    dims: usize,
    origin: &[f64],
    spacing: &[f64],
    ctrl: &ControlGrid,
    p: [f64; 3],
) -> [[f64; 3]; 3] {
    let counts = ctrl.counts();
    let t = |d: usize| (p[d] - origin[d]) / spacing[d];
    let (j0, wx) = bspline_weights(t(0));
    let (_, dwx) = bspline_derivative_weights(t(0));
    let (i0, wy) = bspline_weights(t(1));
    let (_, dwy) = bspline_derivative_weights(t(1));
    let (k0, wk, dwk, k_taps) = if dims == 3 {
        let (k0, wk) = bspline_weights(t(2));
        (k0, wk, bspline_derivative_weights(t(2)).1, 4)
    } else {
        (0, [1.0, 0.0, 0.0, 0.0], [0.0; 4], 1)
    };
    let mut out = [[0.0; 3]; 3];
    for c_k in 0..k_taps {
        let k = k0 + c_k as i64;
        if !(0..counts[2] as i64).contains(&k) {
            continue;
        }
        for a in 0..4 {
            let i = i0 + a as i64;
            if !(0..counts[1] as i64).contains(&i) {
                continue;
            }
            for b in 0..4 {
                let j = j0 + b as i64;
                if !(0..counts[0] as i64).contains(&j) {
                    continue;
                }
                let g = [
                    wk[c_k] * wy[a] * dwx[b] / spacing[0],
                    wk[c_k] * dwy[a] * wx[b] / spacing[1],
                    if dims == 3 {
                        dwk[c_k] * wy[a] * wx[b] / spacing[2]
                    } else {
                        0.0
                    },
                ];
                for (c, row) in out.iter_mut().enumerate().take(dims) {
                    let v = ctrl.get(c, k as usize, i as usize, j as usize);
                    for d in 0..dims {
                        row[d] += g[d] * v;
                    }
                }
            }
        }
    }
    out
}

impl BSplineDisplacementV1 {
    /// `J[c][d] = dD_c / dp_d` at a point given along the field axes (base grid plus every level).
    pub fn jacobian3(&self, p: [f64; 3]) -> [[f64; 3]; 3] {
        let dims = self.dims();
        let mut out =
            evaluate_grid_jacobian(dims, &self.origin_um, &self.spacing_um, &self.ctrl_um, p);
        for level in &self.levels {
            let j = evaluate_grid_jacobian(
                dims,
                &level.origin_um,
                &level.spacing_um,
                &level.ctrl_um,
                p,
            );
            for c in 0..3 {
                for d in 0..3 {
                    out[c][d] += j[c][d];
                }
            }
        }
        out
    }

    /// Determinant of the in-plane (first two field axes) Jacobian of `p -> p + D(p)` at `p`: the
    /// area change of the content sampled at a fixed third coordinate (2x2, `I + dD_ab/dp_ab`).
    pub fn det_in_plane(&self, p: [f64; 3]) -> f64 {
        let j = self.jacobian3(p);
        (1.0 + j[0][0]) * (1.0 + j[1][1]) - j[0][1] * j[1][0]
    }

    /// Determinant of the full Jacobian of `p -> p + D(p)` (3x3 for three axes, 2x2 for two).
    pub fn det(&self, p: [f64; 3]) -> f64 {
        if self.dims() < 3 {
            return self.det_in_plane(p);
        }
        let j = self.jacobian3(p);
        let m: [[f64; 3]; 3] = std::array::from_fn(|r| {
            std::array::from_fn(|c| j[r][c] + if r == c { 1.0 } else { 0.0 })
        });
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BSplineLevel, BSPLINE_BASIS_UNIFORM_CUBIC, BSPLINE_DISPLACEMENT_V1,
        BSPLINE_FRAME_LAYER_PHYSICAL_UM,
    };

    fn field3() -> BSplineDisplacementV1 {
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut ctrl = ControlGrid::zeros(3, [6, 5, 4]);
        for v in ctrl.values_mut() {
            *v = 30.0 * rnd();
        }
        let mut lc = ControlGrid::zeros(3, [7, 7, 3]);
        for v in lc.values_mut() {
            *v = 10.0 * rnd();
        }
        BSplineDisplacementV1 {
            kind: BSPLINE_DISPLACEMENT_V1.into(),
            frame: BSPLINE_FRAME_LAYER_PHYSICAL_UM.into(),
            axes: vec!["x".into(), "y".into(), "z".into()],
            origin_um: vec![-100.0, 50.0, 10.0],
            spacing_um: vec![200.0, 250.0, 160.0],
            shape: vec![4, 5, 6],
            ctrl_um: ctrl,
            basis: BSPLINE_BASIS_UNIFORM_CUBIC.into(),
            knot_origin_offset: -1,
            levels: vec![BSplineLevel {
                origin_um: vec![0.0, 100.0, 0.0],
                spacing_um: vec![100.0, 100.0, 200.0],
                shape: vec![3, 7, 7],
                ctrl_um: lc,
                extra: Default::default(),
            }],
            min_reader_version: Some(2),
            extra: Default::default(),
        }
    }

    #[test]
    fn jacobian_matches_central_differences() {
        let f = field3();
        let h = 1e-3;
        for p in [
            [123.0, 456.0, 200.0],
            [10.0, 300.0, 333.3],
            [655.5, 701.0, 50.0],
            [-150.0, 40.0, 900.0],
        ] {
            let j = f.jacobian3(p);
            for d in 0..3 {
                let mut a = p;
                let mut b = p;
                a[d] += h;
                b[d] -= h;
                let (da, db) = (f.displacement3(a), f.displacement3(b));
                for c in 0..3 {
                    let fd = (da[c] - db[c]) / (2.0 * h);
                    assert!(
                        (fd - j[c][d]).abs() < 1e-6,
                        "c {c} d {d}: {fd} vs {}",
                        j[c][d]
                    );
                }
            }
        }
    }

    #[test]
    fn derivative_weights_are_the_derivative_of_the_weights() {
        for t in [-3.7, -0.2, 0.0, 0.5, 1.999, 4.25] {
            let (b0, d) = bspline_derivative_weights(t);
            let (b1, wa) = bspline_weights(t + 1e-7);
            let (b2, wb) = bspline_weights(t - 1e-7);
            if b1 != b0 || b2 != b0 {
                continue;
            }
            for e in 0..4 {
                assert!(((wa[e] - wb[e]) / 2e-7 - d[e]).abs() < 1e-6);
            }
        }
    }
}
