// SPDX-License-Identifier: MIT
// Original work for this crate.

//! Deep vessel filling on masks of a real vasculature crop: a recorded
//! probability, timing, and GPU against CPU. Needs the `deep-fill` feature, the
//! converted weights (`$VESSEL_FILL_WEIGHTS`) and the recorded volumes under
//! `$VESSEL_FILL_REFERENCE` (default
//! `/husky/henriksson/lightsheet-reference/vessel-filling`).

#![cfg(feature = "deep-fill")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use blockflow::npy::{read_array_file, OrderPolicy};
use blockflow::voxels::Voxels;
use blockflow_vessel_graph::segment::{
    deep_fill, DeepFillDevice, DeepFillOutput, DeepFillParams, DeepFillSetup,
};
use ndarray::{Array3, Ix3};

fn reference() -> PathBuf {
    PathBuf::from(
        std::env::var("VESSEL_FILL_REFERENCE").unwrap_or_else(|_| {
            "/husky/henriksson/lightsheet-reference/vessel-filling".to_string()
        }),
    )
}

/// Where the comparisons run the network: `$VESSEL_FILL_DEVICE` (cpu, gpu or
/// auto), default cpu.
fn device() -> DeepFillDevice {
    std::env::var("VESSEL_FILL_DEVICE")
        .map(|text| DeepFillDevice::parse(&text).expect("cpu, gpu or auto"))
        .unwrap_or(DeepFillDevice::Cpu)
}

fn setup() -> DeepFillSetup {
    DeepFillSetup {
        device: device(),
        ..DeepFillSetup::default()
    }
}

fn load<T: Clone + blockflow::npy::NpyElement>(path: &Path) -> Array3<T> {
    let array: ndarray::ArrayD<T> = read_array_file(path, OrderPolicy::Either)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    array.into_dimensionality::<Ix3>().expect("a volume")
}

/// Max absolute difference and Pearson correlation over the voxels where
/// `want` is a number.
fn agreement(got: &Array3<f32>, want: &Array3<f32>) -> (f64, f64, usize) {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab, mut max) =
        (0usize, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0f64);
    for (&a, &b) in got.iter().zip(want) {
        if b.is_nan() {
            continue;
        }
        let (a, b) = (a as f64, b as f64);
        n += 1;
        sa += a;
        sb += b;
        saa += a * a;
        sbb += b * b;
        sab += a * b;
        max = max.max((a - b).abs());
    }
    let n_f = n as f64;
    let cov = sab / n_f - sa / n_f * sb / n_f;
    let var = (saa / n_f - (sa / n_f).powi(2)) * (sbb / n_f - (sb / n_f).powi(2));
    (max, cov / var.sqrt(), n)
}

#[test]
#[ignore = "needs the converted weights ($VESSEL_FILL_WEIGHTS) and dev/small_{mask,prob}.npy \
            under $VESSEL_FILL_REFERENCE, written by the reference's network in evaluation mode"]
fn small_crop_probability_matches_the_reference_network() {
    let dir = reference().join("dev");
    let mask: Array3<bool> = load(&dir.join("small_mask.npy"));
    let want: Array3<f32> = load(&dir.join("small_prob.npy"));
    let shape = [mask.shape()[0], mask.shape()[1], mask.shape()[2]];
    let started = Instant::now();
    let got = deep_fill(
        Voxels::Bool(mask),
        &DeepFillParams::default(),
        &DeepFillSetup {
            block: shape,
            ..setup()
        },
        DeepFillOutput::Probability,
    )
    .unwrap();
    let seconds = started.elapsed().as_secs_f64();
    let got = got.view::<f32>().unwrap().to_owned();
    let (max, r, n) = agreement(&got, &want);
    let flips = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| (**a >= 0.5) != (**b >= 0.5))
        .count();
    println!("{shape:?}: max |diff| {max:.2e}, r {r:.7}, {n} voxels, {flips} threshold flips, {seconds:.2}s");
    assert!(max < 1e-3, "max difference {max}");
}

#[test]
#[ignore = "timing; needs the converted weights ($VESSEL_FILL_WEIGHTS) and the crop's masks under \
            $VESSEL_FILL_REFERENCE/crop/input"]
fn crop_timing() {
    let dir = reference().join("crop").join("input");
    for (label, resample) in [("vessel-vessel-mask", 1usize), ("vessel-artery-mask", 2)] {
        let input: Array3<bool> = load(&dir.join(format!("{label}.npy")));
        for round in 0..2 {
            let started = Instant::now();
            let filled = deep_fill(
                Voxels::Bool(input.clone()),
                &DeepFillParams::resampled(resample),
                &setup(),
                DeepFillOutput::Filled,
            )
            .unwrap();
            let set = filled
                .view::<bool>()
                .unwrap()
                .iter()
                .filter(|s| **s)
                .count();
            println!(
                "{label}, resample {resample}, round {round}: {set} voxels in {:.2}s",
                started.elapsed().as_secs_f64()
            );
        }
    }
}

#[cfg(feature = "deep-fill-gpu")]
fn count(mask: &Array3<bool>) -> usize {
    mask.iter().filter(|set| **set).count()
}

#[cfg(feature = "deep-fill-gpu")]
fn dice(a: &Array3<bool>, b: &Array3<bool>) -> f64 {
    let both = a.iter().zip(b).filter(|(x, y)| **x && **y).count();
    2.0 * both as f64 / (count(a) + count(b)).max(1) as f64
}

#[cfg(feature = "deep-fill-gpu")]
#[test]
#[ignore = "needs a GPU, the converted weights ($VESSEL_FILL_WEIGHTS) and the crop's masks under \
            $VESSEL_FILL_REFERENCE/crop/input"]
fn crop_gpu_against_cpu() {
    let dir = reference().join("crop").join("input");
    for (label, resample) in [("vessel-vessel-mask", 1usize), ("vessel-artery-mask", 2)] {
        let input: Array3<bool> = load(&dir.join(format!("{label}.npy")));
        let params = DeepFillParams::resampled(resample);
        let mut answers = Vec::new();
        for device in [DeepFillDevice::Cpu, DeepFillDevice::Gpu] {
            let setup = DeepFillSetup {
                device,
                ..DeepFillSetup::default()
            };
            let mut seconds = Vec::new();
            let mut last = None;
            for _ in 0..3 {
                let started = Instant::now();
                let p = deep_fill(
                    Voxels::Bool(input.clone()),
                    &params,
                    &setup,
                    DeepFillOutput::Probability,
                )
                .unwrap();
                seconds.push(started.elapsed().as_secs_f64());
                last = Some(p);
            }
            let probability = last.unwrap().view::<f32>().unwrap().to_owned();
            let filled = deep_fill(
                Voxels::Bool(input.clone()),
                &params,
                &setup,
                DeepFillOutput::Filled,
            )
            .unwrap()
            .view::<bool>()
            .unwrap()
            .to_owned();
            println!(
                "{label}, resample {resample}, {device:?}: probability in {:?} s, fills to {}",
                seconds
                    .iter()
                    .map(|s| format!("{s:.2}"))
                    .collect::<Vec<_>>(),
                count(&filled)
            );
            answers.push((probability, filled));
        }
        let ((p_cpu, f_cpu), (p_gpu, f_gpu)) = (&answers[0], &answers[1]);
        let (max, r, n) = agreement(p_gpu, p_cpu);
        let mean = p_gpu
            .iter()
            .zip(p_cpu)
            .map(|(a, b)| (a - b).abs() as f64)
            .sum::<f64>()
            / n as f64;
        let differ = f_gpu.iter().zip(f_cpu).filter(|(a, b)| a != b).count();
        println!(
            "  gpu against cpu: probability max |diff| {max:.2e}, mean {mean:.2e}, r {r:.9}; \
             filled masks differ in {differ} of {n} voxels, Dice {:.7}",
            dice(f_gpu, f_cpu)
        );
        assert!(max < 1e-3, "{label}: {max}");
    }
}
