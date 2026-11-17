// SPDX-License-Identifier: MIT
use blockflow::{
    op::Chain,
    ops::{
        camera::{ApplyCameraKernel, CameraCalibrationKernel, RepeatMomentsKernel},
        mixing::TupleOp,
    },
    zarr_env::AttachedImage,
    Dtype, Error, Result,
};
use blockflow_example_support as support;
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use support::{Frame, Runtime, Selection};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub dark: Vec<Selection>,
    pub flats: Vec<Vec<Selection>>,
    pub sample: Selection,
    #[serde(default)]
    pub runtime: Runtime,
    pub batch_frames: usize,
    pub saturation: Option<f64>,
    pub minimum_repeats: usize,
    pub minimum_signal: f64,
    pub minimum_r2: f64,
}
fn statistics(
    frames: &[Selection],
    out: &Path,
    config: &Config,
    reference: &Frame,
    shape: [usize; 3],
) -> Result<[PathBuf; 3]> {
    support::new_directory(out)?;
    let mut previous: Option<[PathBuf; 3]> = None;
    let mut previous_work = None;
    for (batch, selected) in frames.chunks(config.batch_frames).enumerate() {
        let opened = selected
            .iter()
            .map(support::open)
            .collect::<Result<Vec<_>>>()?;
        let (s, f) = support::colocated(&opened)?;
        if s != shape || &f != reference {
            return Err(Error::invalid(
                "repeat calibration frames are not colocated",
            ));
        }
        let mut images: Vec<_> = opened.into_iter().map(|v| v.0).collect();
        if let Some(prev) = &previous {
            images.extend(prev.iter().map(AttachedImage::at));
        }
        let mut plan = support::plan(&images, &config.runtime)?;
        let ids = support::widen_inputs(&images, &mut plan)?;
        let kernel =
            RepeatMomentsKernel::new(selected.len(), previous.is_some(), config.saturation)?;
        let op = TupleOp::new(
            "repeat moments",
            Box::new(kernel),
            ids[1..].iter().map(|v| v.index()).collect(),
            vec!["variance".into(), "count".into()],
            Dtype::F64,
        )?;
        let phase = plan.pixels(Chain::sequence(vec![
            Chain::source(ids[0], Dtype::F64),
            Chain::op(op),
        ]))?;
        let work = out.join(format!("batch-{batch}"));
        drop(support::execute(plan, &images, &work, &config.runtime)?);
        let next = [
            support::output_path(&work, phase.index()),
            work.join("side/variance"),
            work.join("side/count"),
        ];
        if let Some(old) = previous_work {
            std::fs::remove_dir_all(old).map_err(Error::backend)?;
        }
        previous = Some(next);
        previous_work = Some(work);
    }
    let arrays = previous.ok_or_else(|| Error::invalid("repeat list is empty"))?;
    let names = ["mean", "variance", "count"];
    let mut result = [PathBuf::new(), PathBuf::new(), PathBuf::new()];
    for a in 0..3 {
        let destination = out.join(names[a]);
        support::publish_array(&arrays[a], &destination, reference, names[a])?;
        result[a] = destination.join("0");
    }
    if let Some(work) = previous_work {
        std::fs::remove_dir_all(work).map_err(Error::backend)?;
    }
    Ok(result)
}
pub fn run(config: &Config, out: &Path) -> Result<Value> {
    config.runtime.initialize()?;
    if !(1..=16).contains(&config.batch_frames)
        || config.dark.len() < config.minimum_repeats
        || config
            .flats
            .iter()
            .any(|f| f.len() < config.minimum_repeats)
    {
        return Err(Error::invalid(
            "batch size must be 1..16 and every group needs minimum_repeats frames",
        ));
    }
    CameraCalibrationKernel::new(
        config.flats.len(),
        config.minimum_repeats,
        config.minimum_signal,
        config.minimum_r2,
    )?;
    let sample = support::open(&config.sample)?;
    let (shape, frame) = support::colocated(std::slice::from_ref(&sample))?;
    if shape[0] != 1 {
        return Err(Error::invalid("camera example expects sensor planes with singleton z; repeats are separate time selections"));
    }
    // Validate every frame before creating any outputs.
    for selected in config.dark.iter().chain(config.flats.iter().flatten()) {
        support::colocated(&[sample.clone(), support::open(selected)?])?;
    }
    support::admit(&config.runtime, shape, (config.batch_frames + 3) * 8 + 32)?;
    support::admit(
        &config.runtime,
        shape,
        3 * (config.flats.len() + 1) * 8 + 32,
    )?;
    support::new_directory(out)?;
    let dark = statistics(&config.dark, &out.join("dark"), config, &frame, shape)?;
    support::new_directory(&out.join("flats"))?;
    let mut maps = dark.to_vec();
    for (i, frames) in config.flats.iter().enumerate() {
        maps.extend(statistics(
            frames,
            &out.join("flats").join(format!("level-{i}")),
            config,
            &frame,
            shape,
        )?);
    }
    let images: Vec<_> = maps.iter().map(AttachedImage::at).collect();
    let mut plan = support::plan(&images, &config.runtime)?;
    // All moment arrays already hold f64; image 0 is dark mean.
    let sources = (1..images.len())
        .map(|i| blockflow::assemble::ImageId::supplied(i - 1).index())
        .collect();
    let names = [
        "offset",
        "read-noise-e",
        "variance-intercept",
        "r-squared",
        "usable-levels",
        "valid",
    ];
    let op = TupleOp::new(
        "photon transfer calibration",
        Box::new(CameraCalibrationKernel::new(
            config.flats.len(),
            config.minimum_repeats,
            config.minimum_signal,
            config.minimum_r2,
        )?),
        sources,
        names.map(str::to_owned).to_vec(),
        Dtype::F64,
    )?;
    let phase = plan.pixels(Chain::op(op))?;
    let work = out.join("calibration-work");
    drop(support::execute(plan, &images, &work, &config.runtime)?);
    support::publish_array(
        &support::output_path(&work, phase.index()),
        &out.join("gain-e-per-adu"),
        &frame,
        "gain e/ADU",
    )?;
    for name in names {
        support::publish_array(&work.join("side").join(name), &out.join(name), &frame, name)?;
    }
    let images = vec![
        sample.0,
        AttachedImage::at(out.join("offset/0")),
        AttachedImage::at(out.join("gain-e-per-adu/0")),
        AttachedImage::at(out.join("valid/0")),
    ];
    let mut plan = support::plan(&images, &config.runtime)?;
    let ids = support::widen_inputs(&images, &mut plan)?;
    let op = TupleOp::new(
        "apply camera maps",
        Box::new(ApplyCameraKernel::new(config.saturation)?),
        ids[1..].iter().map(|v| v.index()).collect(),
        vec!["valid".into()],
        Dtype::F64,
    )?;
    let phase = plan.pixels(Chain::sequence(vec![
        Chain::source(ids[0], Dtype::F64),
        Chain::op(op),
    ]))?;
    let work = out.join("correction-work");
    drop(support::execute(plan, &images, &work, &config.runtime)?);
    support::publish_array(
        &support::output_path(&work, phase.index()),
        &out.join("corrected-electrons"),
        &frame,
        "dark-corrected electrons",
    )?;
    support::publish_array(
        &work.join("side/valid"),
        &out.join("corrected-valid"),
        &frame,
        "sample validity",
    )?;
    let report = json!({"config":config,"frame":frame,"shape":shape,"statistics":"per-pixel Welford mean and unbiased sample variance, bounded repeat batches", "gain_units":"electrons/ADU", "read_noise_units":"electrons", "read_noise_assumption":"temporal dark variance; read-noise interpretation assumes negligible dark-current shot noise and other temporal fluctuations", "negative_corrected_values":"preserved", "fit":"variance_ADU2 = intercept + mean_signal_ADU / gain_e_per_ADU", "scope":"same exposure/temperature and stable illumination within each repeat group; no automatic exposure/dark-current separation or illumination-field correction"});
    support::write_json(&out.join("summary.json"), &report)?;
    Ok(report)
}
pub fn prepare(out: &Path) -> Result<()> {
    support::new_directory(out)?;
    let frame = support::fixture_frame();
    let shape = [1, 12, 16];
    let repeats = 8;
    let mut groups = Vec::new();
    for (group, electrons) in [0., 25., 80., 180.].into_iter().enumerate() {
        let mut frames = Vec::new();
        for repeat in 0..repeats {
            let image = Array3::from_shape_fn(shape, |(_, y, x)| {
                if y == 0 && x == 0 {
                    return 4095.;
                }
                let offset = 100. + 0.2 * y as f64 + 0.1 * x as f64;
                let gain_adu = 2. + 0.02 * x as f64;
                let readvar = (1. + 0.02 * y as f64).powi(2);
                let variance = readvar + gain_adu * gain_adu * electrons;
                offset
                    + gain_adu * electrons
                    + if repeat % 2 == 0 { -1. } else { 1. }
                        * (variance * (repeats - 1) as f64 / repeats as f64).sqrt()
            });
            frames.push(support::fixture(
                &out.join(format!("group-{group}-repeat-{repeat}")),
                image,
                &frame,
            )?);
        }
        groups.push(frames);
    }
    let sample = Array3::from_shape_fn(shape, |(_, y, x)| {
        let offset = 100. + 0.2 * y as f64 + 0.1 * x as f64;
        let gain = 2. + 0.02 * x as f64;
        offset
            + gain
                * if x == 1 && y == 0 {
                    -2.
                } else {
                    50. + (x + y) as f64
                }
    });
    let sample = support::fixture(&out.join("sample"), sample, &frame)?;
    let config = Config {
        dark: groups.remove(0),
        flats: groups,
        sample,
        runtime: Runtime::default(),
        batch_frames: 3,
        saturation: Some(4095.),
        minimum_repeats: 4,
        minimum_signal: 5.,
        minimum_r2: 0.95,
    };
    support::write_json(&out.join("config.json"), &json!(config))?;
    support::write_json(
        &out.join("truth.json"),
        &json!({"offset":"100 + 0.2*y + 0.1*x ADU","gain":"1/(2+0.02*x) electrons/ADU","read_noise":"(1+0.02*y)/(2+0.02*x) electrons","fixture":"balanced repeats with exactly controlled sample moments, not random camera data","invalid_pixel":[0,0,0],"negative_sample_pixel":[0,0,1]}),
    )
}
