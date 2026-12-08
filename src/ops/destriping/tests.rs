// SPDX-License-Identifier: MIT

use super::*;
use ndarray::{s, Array3};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A piecewise-smooth test plane: a few discs and rectangles of different
/// levels on a gentle gradient, plus weak smooth texture, so total variation
/// is a fair prior and the spectrum has no preferred direction.
fn scene(dim: (usize, usize, usize), seed: u64) -> Array3<f64> {
    let mut rng = Rng(seed);
    let (planes, rows, cols) = dim;
    let mut out = Array3::zeros(dim);
    for z in 0..planes {
        let shapes: Vec<(f64, f64, f64, f64)> = (0..12)
            .map(|_| {
                (
                    rng.next() * rows as f64,
                    rng.next() * cols as f64,
                    4.0 + rng.next() * 20.0,
                    20.0 * (rng.next() - 0.3),
                )
            })
            .collect();
        for i in 0..rows {
            for j in 0..cols {
                let mut v = 50.0 + 0.05 * i as f64 + 0.03 * j as f64;
                for &(ci, cj, r, level) in &shapes {
                    if (i as f64 - ci).hypot(j as f64 - cj) < r {
                        v += level;
                    }
                }
                v += 1.5 * ((i as f64) * 0.21 + z as f64).sin() * ((j as f64) * 0.17).cos();
                out[[z, i, j]] = v;
            }
        }
    }
    out
}

fn rms(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// Full-length vertical stripes (constant down each column) of random
/// amplitude in a few percent of the columns, and weak ones everywhere.
fn column_stripes(cols: usize, seed: u64, amplitude: f64) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..cols)
        .map(|_| {
            let strong = if rng.next() < 0.08 { amplitude } else { 0.0 };
            strong * (rng.next() - 0.5) * 2.0 + 0.2 * amplitude * (rng.next() - 0.5)
        })
        .collect()
}

fn run(
    input: &Array3<f64>,
    plane: PlaneAxes,
    domain: StripeDomain,
    method: &DestripeMethod,
) -> Array3<f64> {
    let mut out = Array3::zeros(input.dim());
    destripe_volume_into(input.view(), plane, domain, method, out.view_mut()).unwrap();
    out
}

fn wavelet() -> DestripeMethod {
    DestripeMethod::WaveletFourier(WaveletFourierParams::new(0, 4, 4, 0.004, [16, 16]).unwrap())
}

fn variational(angle: f64, along: f64, iterations: usize) -> DestripeMethod {
    DestripeMethod::Variational(
        VariationalParams::new(
            angle,
            StripeKernel::Gaussian { along, across: 0.5 },
            StripePrior::Gaussian(0.1),
            iterations,
            [16, 16],
        )
        .unwrap(),
    )
}

fn wedge() -> DestripeMethod {
    DestripeMethod::Wedge(
        DestripeParams::new(
            0.0,
            0.5f64.to_radians(),
            1.0f64.to_radians(),
            0.003,
            [16, 16],
        )
        .unwrap(),
    )
}

/// Both new methods remove full-length stripes. The wedge, on the same
/// scene, makes things worse: at angle 0 it removes every column's mean
/// profile, and objects a sixth of the plane across give that profile real
/// content. Measured: wedge 1.73 -> 2.11, and it changes the *unstriped* scene
/// by 2.11 as well.
#[test]
fn the_new_methods_remove_full_length_stripes_where_the_wedge_cannot() {
    let dim = (2, 160, 144);
    let clean = scene(dim, 1);
    let stripes = column_stripes(dim.2, 2, 8.0);
    let striped = Array3::from_shape_fn(dim, |(z, i, j)| clean[[z, i, j]] + stripes[j]);
    let before = rms(&striped, &clean);
    let wedged = rms(
        &run(&striped, PlaneAxes::Yx, StripeDomain::Additive, &wedge()),
        &clean,
    );
    assert!(wedged > before, "wedge: before {before}, after {wedged}");
    for (name, method) in [
        ("wavelet", wavelet()),
        ("variational", variational(0.0, 200.0, 300)),
    ] {
        let out = run(&striped, PlaneAxes::Yx, StripeDomain::Additive, &method);
        let after = rms(&out, &clean);
        assert!(
            after * 3.0 < before,
            "{name}: before {before}, after {after}"
        );
    }
}

#[test]
fn an_unstriped_scene_is_changed_little() {
    let dim = (1, 160, 144);
    let clean = scene(dim, 3);
    let spread = {
        let mean = clean.mean().unwrap();
        (clean.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / clean.len() as f64).sqrt()
    };
    for (name, method) in [
        ("wavelet", wavelet()),
        ("variational", variational(0.0, 200.0, 300)),
    ] {
        let out = run(&clean, PlaneAxes::Yx, StripeDomain::Additive, &method);
        let change = rms(&out, &clean);
        assert!(
            change < 0.1 * spread,
            "{name}: change {change}, spread {spread}"
        );
    }
}

/// Shadows that start at an "absorber" and fade over ~60 pixels, at 30°.
/// They are outside the wedge's and the wavelet's model (infinite and
/// axis-aligned) and inside the variational one's. Measured (rms error, 0.479
/// before): one-sided kernel, sparse prior 0.123; the same kernel pointing
/// the wrong way 0.154; the best symmetric Gaussian kernel 0.232; the wedge
/// worse than all of them.
#[test]
fn the_variational_method_handles_short_angled_shadows() {
    let dim = (1, 192, 192);
    let clean = scene(dim, 5);
    let angle = 30f64.to_radians();
    let (ca, sa) = (angle.cos(), angle.sin());
    let mut rng = Rng(9);
    let sources: Vec<(f64, f64, f64)> = (0..25)
        .map(|_| {
            (
                rng.next() * 192.0,
                rng.next() * 192.0,
                12.0 * (rng.next() - 0.5),
            )
        })
        .collect();
    let field = Array3::from_shape_fn(dim, |(_, i, j)| {
        let mut v = 0.0;
        for &(si, sj, amp) in &sources {
            let (di, dj) = (i as f64 - si, j as f64 - sj);
            let along = di * ca + dj * sa;
            let across = -di * sa + dj * ca;
            if along >= 0.0 {
                v += amp * (-along / 60.0).exp() * (-across * across / 0.8).exp();
            }
        }
        v
    });
    let striped = &clean + &field;
    let before = rms(&striped, &clean);
    let shadow = |angle: f64| {
        DestripeMethod::Variational(
            VariationalParams::new(
                angle,
                StripeKernel::OneSided {
                    length: 60.0,
                    across: 0.5,
                },
                StripePrior::Laplace(0.1),
                300,
                [16, 16],
            )
            .unwrap(),
        )
    };
    let error = |m: &DestripeMethod| {
        rms(
            &run(&striped, PlaneAxes::Yx, StripeDomain::Additive, m),
            &clean,
        )
    };
    let after = error(&shadow(angle));
    assert!(
        after * 3.0 < before,
        "one-sided: before {before}, after {after}"
    );
    let reversed = error(&shadow(angle + std::f64::consts::PI));
    assert!(
        after < reversed,
        "the right direction {after} should beat the reversed {reversed}"
    );
    let symmetric = error(&DestripeMethod::Variational(
        VariationalParams::new(
            angle,
            StripeKernel::Gaussian {
                along: 30.0,
                across: 0.5,
            },
            StripePrior::Laplace(0.1),
            300,
            [16, 16],
        )
        .unwrap(),
    ));
    assert!(
        after < symmetric,
        "one-sided {after} should beat symmetric {symmetric}"
    );
    let wedge_at = DestripeMethod::Wedge(
        DestripeParams::new(
            angle,
            0.5f64.to_radians(),
            1.0f64.to_radians(),
            0.003,
            [16, 16],
        )
        .unwrap(),
    );
    let wedged = error(&wedge_at);
    assert!(
        after < wedged,
        "variational {after} should beat the wedge {wedged}"
    );
}

/// Shadows multiply the signal above a camera offset. In the multiplicative
/// domain the residual is a small fraction of the additive one, and voxels
/// at the offset stay there.
#[test]
fn multiplicative_stripes_are_removed_in_the_log_domain() {
    let dim = (1, 160, 144);
    let offset = 100.0;
    let clean = scene(dim, 7).mapv(|v| offset + 10.0 * v);
    let stripes = column_stripes(dim.2, 8, 0.4);
    let striped = Array3::from_shape_fn(dim, |(z, i, j)| {
        offset + (clean[[z, i, j]] - offset) * (stripes[j]).exp()
    });
    let before = rms(&striped, &clean);
    let domain = StripeDomain::multiplicative(offset, 1e-3).unwrap();
    let logged = rms(&run(&striped, PlaneAxes::Yx, domain, &wavelet()), &clean);
    let additive = rms(
        &run(&striped, PlaneAxes::Yx, StripeDomain::Additive, &wavelet()),
        &clean,
    );
    assert!(
        logged * 3.0 < before,
        "before {before}, log domain {logged}"
    );
    assert!(
        logged < additive,
        "log domain {logged} vs additive {additive}"
    );
    assert!(StripeDomain::multiplicative(0.0, 0.0).is_err());
}

/// Streaks constant through z at fixed (y, x) are stripes along axis 0 of
/// the `z, y` planes, and the op over z-y planes removes them.
#[test]
fn streaks_through_depth_are_stripes_of_the_axial_planes() {
    let dim = (96, 80, 6);
    let base = scene((6, 96, 80), 11);
    // Reuse the scene's planes as z-y planes: clean[z, y, x] = base[x, z, y].
    let clean = Array3::from_shape_fn(dim, |(z, y, x)| base[[x, z, y]]);
    let mut rng = Rng(12);
    let pattern = Array2::from_shape_fn((80, 6), |_| {
        if rng.next() < 0.15 {
            30.0 * (rng.next() - 0.5)
        } else {
            0.0
        }
    });
    let striped = Array3::from_shape_fn(dim, |(z, y, x)| clean[[z, y, x]] + pattern[[y, x]]);
    let method = DestripeMethod::WaveletFourier(
        WaveletFourierParams::new(0, 4, 4, 0.004, [16, 16]).unwrap(),
    );
    let before = rms(&striped, &clean);
    let after = rms(
        &run(&striped, PlaneAxes::Zy, StripeDomain::Additive, &method),
        &clean,
    );
    let floor = rms(
        &run(&clean, PlaneAxes::Zy, StripeDomain::Additive, &method),
        &clean,
    );
    // Small planes: the scene's own column structure costs `floor` with no
    // stripes at all; what is left of the stripes is the rest.
    let residual = (after * after - floor * floor).max(0.0).sqrt();
    assert!(
        residual * 3.0 < before,
        "before {before}, after {after}, unstriped change {floor}"
    );
    // the same method on sections, where these streaks are not stripes, does little
    let sections = rms(
        &run(&striped, PlaneAxes::Yx, StripeDomain::Additive, &method),
        &clean,
    );
    assert!(
        sections > 2.0 * after,
        "sections {sections}, axial planes {after}"
    );
}

#[test]
fn the_op_reaches_whole_planes_and_matches_the_kernel_on_slabs() {
    let volume = [40usize, 36, 5];
    let input = scene((volume[0], volume[1], volume[2]), 13);
    let method = variational(0.0, 20.0, 20);
    let op = DestripingOp::new(
        "destripe",
        PlaneAxes::Zy,
        StripeDomain::Additive,
        method.clone(),
    );
    assert_eq!(op.reach(2, 5), 0);
    assert_eq!(op.reach(0, 40), 40);
    assert_eq!(op.reach(1, 36), 36);
    let voxels: Voxels = input.clone().into();
    let mut out = Voxels::zeros(Dtype::F64, volume).unwrap();
    op.apply(&voxels, &mut out, &Anchor::whole(volume)).unwrap();
    let want = run(&input, PlaneAxes::Zy, StripeDomain::Additive, &method);
    assert_eq!(out.view::<f64>().unwrap(), want.view());
    // an x-slab gives the same planes
    let slab: Voxels = input.slice(s![.., .., 2..5]).to_owned().into();
    let mut part = Voxels::zeros(Dtype::F64, [40, 36, 3]).unwrap();
    op.apply(&slab, &mut part, &Anchor::new([0, 0, 2], volume))
        .unwrap();
    assert_eq!(part.view::<f64>().unwrap(), want.slice(s![.., .., 2..5]));
    // a buffer cut along z is refused
    let cut: Voxels = input.slice(s![0..20, .., ..]).to_owned().into();
    let mut part = Voxels::zeros(Dtype::F64, [20, 36, 5]).unwrap();
    assert!(op
        .apply(&cut, &mut part, &Anchor::new([0, 0, 0], volume))
        .is_err());
}

#[test]
fn parameters_are_checked() {
    assert!(WaveletFourierParams::new(2, 4, 3, 0.01, [0, 0]).is_err());
    assert!(WaveletFourierParams::new(0, 0, 3, 0.01, [0, 0]).is_err());
    assert!(WaveletFourierParams::new(0, 4, 0, 0.01, [0, 0]).is_err());
    assert!(WaveletFourierParams::new(0, 4, 3, 0.0, [0, 0]).is_err());
    let g = |along, across| StripeKernel::Gaussian { along, across };
    assert!(
        VariationalParams::new(0.0, g(0.0, 1.0), StripePrior::Gaussian(1.0), 1, [0, 0]).is_err()
    );
    assert!(
        VariationalParams::new(0.0, g(5.0, -1.0), StripePrior::Gaussian(1.0), 1, [0, 0]).is_err()
    );
    assert!(VariationalParams::new(
        0.0,
        StripeKernel::OneSided {
            length: 0.0,
            across: 1.0
        },
        StripePrior::Gaussian(1.0),
        1,
        [0, 0]
    )
    .is_err());
    assert!(
        VariationalParams::new(0.0, g(5.0, 1.0), StripePrior::Laplace(0.0), 1, [0, 0]).is_err()
    );
    assert!(
        VariationalParams::new(0.0, g(5.0, 1.0), StripePrior::Gaussian(1.0), 0, [0, 0]).is_err()
    );
}
