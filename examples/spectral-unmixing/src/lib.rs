// SPDX-License-Identifier: MIT
use blockflow::{
    fragment::fold_fragments,
    op::Chain,
    ops::{
        mixing::TupleOp,
        unmixing::{calibrate_spectra, NnlsKernel, NnlsModel, SpectrumSummary, SpectrumSummaryOp},
    },
    Dtype, Error, Result,
};
use blockflow_example_support as support;
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;
use support::{Runtime, Selection};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub blank: Vec<Selection>,
    pub controls: Vec<Vec<Selection>>,
    pub sample: Vec<Selection>,
    pub weights: Vec<f64>,
    pub maximum_condition: f64,
    pub minimum_control_signal: f64,
    pub saturation: Option<f64>,
    #[serde(default)]
    pub runtime: Runtime,
}
fn summarize(
    selected: &[Selection],
    background: Vec<f64>,
    minimum_signal: Option<f64>,
    out: &Path,
    cfg: &Config,
) -> Result<SpectrumSummary> {
    let opened = selected
        .iter()
        .map(support::open)
        .collect::<Result<Vec<_>>>()?;
    let (shape, _) = support::colocated(&opened)?;
    support::admit(&cfg.runtime, shape, (selected.len() + 4) * 10)?;
    let images: Vec<_> = opened.into_iter().map(|v| v.0).collect();
    let mut plan = support::plan(&images, &cfg.runtime)?;
    let ids = support::widen_inputs(&images, &mut plan)?;
    // Fragment input must be the first widened detector rather than the last.
    plan.pixels(Chain::source(ids[0], Dtype::F64))?;
    plan.fragments(SpectrumSummaryOp::new(
        ids[1..].to_vec(),
        background,
        minimum_signal,
        cfg.saturation,
        "spectrum",
    )?)?;
    let env = support::execute(plan, &images, out, &cfg.runtime)?;
    let mut summary = SpectrumSummary::new(selected.len());
    fold_fragments(&env, "spectrum", &mut |_, bytes| {
        summary.merge(&serde_json::from_slice(bytes).map_err(Error::backend)?)
    })?;
    Ok(summary)
}
pub fn run(cfg: &Config, out: &Path) -> Result<Value> {
    cfg.runtime.initialize()?;
    let channels = cfg.sample.len();
    let components = cfg.controls.len();
    if channels == 0
        || channels > 64
        || components == 0
        || components > 16
        || components > channels
        || cfg.blank.len() != channels
        || cfg.controls.iter().any(|c| c.len() != channels)
        || cfg.weights.len() != channels
    {
        return Err(Error::invalid("controls must each have the sample detector count; need 1..16 components and components <= detectors <=64"));
    }
    let opened = cfg
        .sample
        .iter()
        .map(support::open)
        .collect::<Result<Vec<_>>>()?;
    let (shape, frame) = support::colocated(&opened)?;
    for group in std::iter::once(&cfg.blank).chain(cfg.controls.iter()) {
        let controls = group
            .iter()
            .map(support::open)
            .collect::<Result<Vec<_>>>()?;
        let (control_shape, _) = support::colocated(&controls)?;
        support::admit(&cfg.runtime, control_shape, (channels + 4) * 10)?;
    }
    support::admit(&cfg.runtime, shape, (channels + components + 4) * 10)?;
    support::new_directory(out)?;
    let blank = summarize(
        &cfg.blank,
        vec![0.; channels],
        None,
        &out.join("blank-work"),
        cfg,
    )?;
    let background = blank.mean()?;
    let mut controls = Vec::new();
    let mut summaries = Vec::new();
    for (i, control) in cfg.controls.iter().enumerate() {
        let s = summarize(
            control,
            background.clone(),
            Some(cfg.minimum_control_signal),
            &out.join(format!("control-{i}-work")),
            cfg,
        )?;
        controls.push(s.mean()?);
        summaries.push(s);
    }
    let a = calibrate_spectra(&background, &controls)?;
    let model = NnlsModel::new(
        channels,
        components,
        a.clone(),
        cfg.weights.clone(),
        cfg.maximum_condition,
    )?;
    let condition = model.triangular_condition_1();
    let images: Vec<_> = opened.into_iter().map(|v| v.0).collect();
    let mut plan = support::plan(&images, &cfg.runtime)?;
    let ids = support::widen_inputs(&images, &mut plan)?;
    let mut side: Vec<_> = (1..components).map(|i| format!("component-{i}")).collect();
    side.extend(["residual", "kkt-violation", "iterations", "valid"].map(str::to_owned));
    let op = TupleOp::new(
        "calibrated NNLS",
        Box::new(NnlsKernel::new(model, background.clone(), cfg.saturation)?),
        ids[1..].iter().map(|v| v.index()).collect(),
        side.clone(),
        Dtype::F64,
    )?;
    let phase = plan.pixels(Chain::sequence(vec![
        Chain::source(ids[0], Dtype::F64),
        Chain::op(op),
    ]))?;
    let work = out.join("unmix-work");
    drop(support::execute(plan, &images, &work, &cfg.runtime)?);
    support::publish_array(
        &support::output_path(&work, phase.index()),
        &out.join("component-0"),
        &frame,
        "component 0",
    )?;
    for name in side {
        support::publish_array(
            &work.join("side").join(&name),
            &out.join(&name),
            &frame,
            &name,
        )?;
    }
    let clipped: Vec<_> = controls
        .iter()
        .map(|c| {
            c.iter()
                .zip(&background)
                .enumerate()
                .filter_map(|(i, (v, b))| (v < b).then_some(i))
                .collect::<Vec<_>>()
        })
        .collect();
    let report = json!({"config":cfg,"frame":frame,"shape":shape,"matrix_detector_by_component":a,"detectors":channels,"components":components,"background":background,"blank_summary":blank,"control_summaries":summaries,"negative_control_channels_projected_to_zero":clipped,
        "triangular_factor_condition_1":condition,"abundance_units":"total detected signal across channels after background subtraction; spectra have unit column sum", "residual":"sqrt(sum detector_weight*(predicted-observed)^2)","scope":"linear fixed spectra from pure controls and constant per-detector blank; not endmember discovery or an absolute concentration calibration"});
    support::write_json(&out.join("calibration.json"), &report)?;
    Ok(report)
}
pub fn prepare(out: &Path) -> Result<()> {
    support::new_directory(out)?;
    let shape = [3, 12, 16];
    let frame = support::fixture_frame();
    let background = [10., 15., 20.];
    let matrix = [[0.8, 0.1], [0.15, 0.3], [0.05, 0.6]];
    let mut blank = Vec::new();
    let mut controls = vec![Vec::new(), Vec::new()];
    let mut sample = Vec::new();
    for channel in 0..3 {
        blank.push(support::fixture(
            &out.join(format!("blank-{channel}")),
            Array3::from_elem(shape, background[channel]),
            &frame,
        )?);
        for (c, control) in controls.iter_mut().enumerate() {
            let data = Array3::from_shape_fn(shape, |(z, y, x)| {
                background[channel] + matrix[channel][c] * (100. + (x + 2 * y + z) as f64)
            });
            control.push(support::fixture(
                &out.join(format!("control-{c}-{channel}")),
                data,
                &frame,
            )?);
        }
        let data = Array3::from_shape_fn(shape, |(z, y, x)| {
            if z == 0 && y == 0 && x == 0 && channel == 0 {
                return 4095.;
            }
            background[channel]
                + matrix[channel][0] * ((x + y + z) % 5) as f64 * 10.
                + matrix[channel][1] * ((2 * x + y + z) % 7) as f64 * 7.
        });
        sample.push(support::fixture(
            &out.join(format!("sample-{channel}")),
            data,
            &frame,
        )?);
    }
    let cfg = Config {
        blank,
        controls,
        sample,
        weights: vec![1.; 3],
        maximum_condition: 1e6,
        minimum_control_signal: 5.,
        saturation: Some(4095.),
        runtime: Runtime::default(),
    };
    support::write_json(&out.join("config.json"), &json!(cfg))?;
    support::write_json(
        &out.join("truth.json"),
        &json!({"matrix":matrix,"background":background,"abundances":["10*((x+y+z)%5)","7*((2*x+y+z)%7)"],"invalid_pixel":[0,0,0]}),
    )
}
