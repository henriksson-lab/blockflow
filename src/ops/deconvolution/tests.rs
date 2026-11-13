// SPDX-License-Identifier: MIT
// Independent oracle: explicitly construct the observation matrix and perform
// dense likelihood updates in f64. No production convolution/sensitivity code.

use super::*;
use crate::budget::MemoryBudget;
use ndarray::Array3;

fn idx(p: [usize; 3], s: [usize; 3]) -> usize {
    (p[0] * s[1] + p[1]) * s[2] + p[2]
}

fn matrix(shape: [usize; 3], psf: &Psf) -> (Vec<Vec<(usize, f64)>>, [usize; 3]) {
    let pshape = psf.shape();
    let r = pshape.map(|v| v / 2);
    let latent = std::array::from_fn(|a| shape[a] + 2 * r[a]);
    let mut rows = Vec::new();
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let mut row = Vec::new();
                for a in 0..pshape[0] {
                    for b in 0..pshape[1] {
                        for c in 0..pshape[2] {
                            // Observations are at (z,y,x)+r; H reads that point minus
                            // the PSF displacement (a,b,c)-r.
                            let q = [z + 2 * r[0] - a, y + 2 * r[1] - b, x + 2 * r[2] - c];
                            row.push((
                                idx(q, latent),
                                psf.weights()[idx([a, b, c], pshape)] as f64,
                            ));
                        }
                    }
                }
                rows.push(row);
            }
        }
    }
    (rows, latent)
}

fn reference(input: &Array3<f32>, psf: &Psf, options: &Options, iterations: usize) -> Array3<f32> {
    let shape = [input.shape()[0], input.shape()[1], input.shape()[2]];
    let (matrix, latent) = matrix(shape, psf);
    let n = latent.iter().product();
    let r = psf.shape().map(|v| v / 2);
    let observation: Vec<_> = input.iter().map(|&v| (v + options.offset) as f64).collect();
    let mean = observation.iter().sum::<f64>() / observation.len() as f64;
    let floor = options.floor as f64;
    let mut estimate = vec![mean.max(floor); n];
    if options.initialization == Initialization::Identity {
        estimate.fill(floor);
        for z in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    estimate[idx([z + r[0], y + r[1], x + r[2]], latent)] =
                        observation[idx([z, y, x], shape)].max(floor);
                }
            }
        }
    }
    let mut last = estimate.clone();
    let mut sensitivity = vec![0.; n];
    for row in &matrix {
        for &(j, w) in row {
            sensitivity[j] += w;
        }
    }
    for t in 1..=iterations {
        let beta = if options.method == Method::ScaledHeavyBall {
            ((t - 1) as f64 / (t as f64 + 2.)).min(options.alpha_max as f64)
        } else {
            0.
        };
        let prediction: Vec<_> = estimate
            .iter()
            .zip(&last)
            .map(|(&now, &before)| (now + beta * (now - before)).max(0.))
            .collect();
        let mut correction = vec![0.; n];
        for (row, &observed) in matrix.iter().zip(&observation) {
            let blurred = row
                .iter()
                .map(|&(j, w)| prediction[j] * w)
                .sum::<f64>()
                .max(options.epsilon as f64);
            let ratio = observed / blurred;
            for &(j, w) in row {
                correction[j] += w * ratio;
            }
        }
        let next: Vec<_> = (0..n)
            .map(|j| {
                if sensitivity[j] > options.sensitivity_threshold as f64 {
                    (prediction[j] * correction[j] / sensitivity[j]).max(floor)
                } else {
                    floor
                }
            })
            .collect();
        last = estimate;
        estimate = next;
    }
    Array3::from_shape_fn(shape, |(z, y, x)| {
        ((estimate[idx([z + r[0], y + r[1], x + r[2]], latent)] as f32) - options.offset).max(0.)
    })
}

fn spread() -> Psf {
    Psf::from_vec(
        [3, 3, 5],
        (0..45).map(|i| ((i * 23 + 11) % 37) as f32).collect(),
    )
    .unwrap()
}

fn worst(a: &Array3<f32>, b: &Array3<f32>) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0., f32::max)
}

#[test]
fn rl_and_shb_match_independent_matrix_across_grids_and_initializations() {
    let psf = spread();
    for shape in [[2, 3, 4], [4, 5, 7]] {
        let input = Array3::from_shape_fn(shape, |(z, y, x)| {
            1. + ((z * 31 + y * 19 + x * 7) % 29) as f32
        });
        for method in [Method::RichardsonLucy, Method::ScaledHeavyBall] {
            for initialization in [Initialization::Flat, Initialization::Identity] {
                let mut options = Options {
                    method,
                    initialization,
                    offset: 2.,
                    stopping: Stopping::Fixed(6),
                    ..Default::default()
                };
                let expected = reference(&input, &psf, &options, 6);
                for block in [[usize::MAX; 3], [2, 3, 4], [1, 2, 3]] {
                    options.block = block;
                    options.workers = 3;
                    let (got, report) =
                        deconvolve(&input, &psf, &options, &MemoryBudget::new(64 << 20)).unwrap();
                    let deviation = worst(&got, &expected);
                    assert!(
                        deviation < 0.002,
                        "{shape:?} {method:?} {initialization:?} {block:?}: worst={deviation}"
                    );
                    assert_eq!(report.iterations, 6);
                    assert!(!report.converged);
                    assert!(got.iter().all(|v| v.is_finite() && *v >= 0.));
                    assert!(report.memory.admitted_bytes <= 64 << 20);
                    assert_eq!(
                        report.memory.admitted_bytes,
                        report.memory.resident_input_and_state_bytes
                            + report.memory.shared_spectrum_bytes
                            + report.memory.psf_bytes
                            + report.memory.plan_allowance_bytes
                            + report.memory.active_workers as u64 * report.memory.bytes_per_worker
                    );
                }
            }
        }
    }
}

#[test]
fn expanded_grid_avoids_thin_trailing_blocks_for_small_grids() {
    let psf = Psf::from_vec([5, 7, 9], vec![1.; 315]).unwrap();
    let options = Options {
        block: [32, 64, 96],
        ..Default::default()
    };
    let grid = options.grid([64, 128, 192], &psf).unwrap();
    assert_eq!(grid.volume(), [68, 134, 200]);
    assert_eq!(grid.block(), [23, 45, 67]);
    assert_eq!(grid.blocks_per_axis(), [3; 3]);
    for core in grid.cores() {
        assert!((0..3).all(|a| core.core.shape[a] >= grid.block()[a] - 1));
    }
}

#[test]
fn identity_psf_preserves_measurements_and_offset_is_removed_once() {
    let psf = Psf::from_vec([1; 3], vec![1.]).unwrap();
    let input = Array3::from_shape_fn([2, 3, 7], |(z, y, x)| (z * 21 + y * 7 + x) as f32);
    for method in [Method::RichardsonLucy, Method::ScaledHeavyBall] {
        let options = Options {
            method,
            offset: 5.,
            block: [1, 2, 3],
            workers: 2,
            stopping: Stopping::Fixed(5),
            ..Default::default()
        };
        let (got, _) = deconvolve(&input, &psf, &options, &MemoryBudget::new(16 << 20)).unwrap();
        assert!(worst(&got, &input) < 1e-4);
    }
}

#[test]
fn global_relative_stopping_and_iteration_limit_are_distinct() {
    let psf = spread();
    let input = Array3::from_elem([3, 5, 9], 8.);
    for block in [[usize::MAX; 3], [2, 3, 4]] {
        let options = Options {
            block,
            workers: 2,
            stopping: Stopping::Relative {
                tolerance: 0.01,
                minimum: 3,
                maximum: 20,
            },
            ..Default::default()
        };
        let (got, report) =
            deconvolve(&input, &psf, &options, &MemoryBudget::new(32 << 20)).unwrap();
        assert!(report.converged);
        assert_eq!(report.iterations, 3);
        assert!(worst(&got, &input) < 1e-4);
    }
    let input = Array3::from_shape_fn([3, 5, 9], |(z, y, x)| {
        1. + ((z * 61 + y * 11 + x * 13) % 101) as f32
    });
    let options = Options {
        stopping: Stopping::Relative {
            tolerance: 1e-12,
            minimum: 2,
            maximum: 2,
        },
        ..Default::default()
    };
    let (_, report) = deconvolve(&input, &psf, &options, &MemoryBudget::new(32 << 20)).unwrap();
    assert!(!report.converged);
    assert_eq!(report.iterations, 2);
}

#[test]
fn memory_and_invalid_input_fail_before_a_plausible_result() {
    let psf = spread();
    let input = Array3::from_elem([2, 3, 4], 1.);
    assert!(deconvolve(&input, &psf, &Options::default(), &MemoryBudget::new(256)).is_err());
    for value in [-2., f32::NAN, f32::INFINITY] {
        let input = Array3::from_elem([2, 3, 4], value);
        assert!(deconvolve(
            &input,
            &psf,
            &Options::default(),
            &MemoryBudget::new(32 << 20)
        )
        .is_err());
    }
    for stopping in [
        Stopping::Fixed(0),
        Stopping::Relative {
            tolerance: f64::NAN,
            minimum: 2,
            maximum: 3,
        },
        Stopping::Relative {
            tolerance: 0.01,
            minimum: 1,
            maximum: 3,
        },
    ] {
        assert!(Options {
            stopping,
            ..Default::default()
        }
        .validate()
        .is_err());
    }
    assert!(Options {
        workers: 0,
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(Options {
        block: [0, 2, 3],
        ..Default::default()
    }
    .validate()
    .is_err());
}

#[test]
fn row_paths_preserve_strided_sources_and_final_fixed_count_metric() {
    let psf = spread();
    let input = Array3::from_shape_fn([7, 5, 3], |(z, y, x)| {
        2. + ((z * 31 + y * 13 + x * 7) % 41) as f32
    })
    .permuted_axes([2, 1, 0]);
    assert!(input.as_slice().is_none());
    let contiguous = input.as_standard_layout().into_owned();
    for method in [Method::RichardsonLucy, Method::ScaledHeavyBall] {
        for block in [[usize::MAX; 3], [2, 3, 4]] {
            let mut options = Options {
                method,
                block,
                stopping: Stopping::Fixed(4),
                ..Default::default()
            };
            let (fixed, fixed_report) =
                deconvolve(&input, &psf, &options, &MemoryBudget::new(32 << 20)).unwrap();
            let (copied, _) =
                deconvolve(&contiguous, &psf, &options, &MemoryBudget::new(32 << 20)).unwrap();
            assert_eq!(fixed, copied);
            options.stopping = Stopping::Relative {
                tolerance: 1e-12,
                minimum: 4,
                maximum: 4,
            };
            let (relative, relative_report) =
                deconvolve(&input, &psf, &options, &MemoryBudget::new(32 << 20)).unwrap();
            assert_eq!(fixed, relative);
            assert_eq!(
                fixed_report.poisson_divergence,
                relative_report.poisson_divergence
            );
            assert!(fixed_report.poisson_divergence > 0.);
        }
    }
}
