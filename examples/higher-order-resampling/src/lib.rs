// SPDX-License-Identifier: MIT
use blockflow::{
    assemble::PlanBuilder,
    geometry::BlockGrid,
    op::Chain,
    ops::{
        spline::SplineCoefficientsOp,
        transform::{append_warp_phase, TransformBoundary, TransformInterpolation, WarpOp},
        WidenOp,
    },
    strategy::{execute_phases, Hints},
    zarr_env::ZarrEnvironment,
    Error, Result,
};
use blockflow_example_support as support;
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;
use support::{Runtime, Selection};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub input: Selection,
    pub output_shape: [usize; 3],
    #[serde(default)]
    pub runtime: Runtime,
}
pub fn run(cfg: &Config, out: &Path) -> Result<Value> {
    cfg.runtime.initialize()?;
    if cfg.output_shape.contains(&0) {
        return Err(Error::invalid("output dimensions must be positive"));
    }
    let (image, frame) = support::open(&cfg.input)?;
    let (dtype, input_shape) = image.metadata()?;
    let ratio =
        std::array::from_fn::<_, 3, _>(|a| input_shape[a] as f64 / cfg.output_shape[a] as f64);
    let mut output_frame = frame.clone();
    for (a, &scale) in ratio.iter().enumerate() {
        output_frame.spacing[a] *= scale;
        output_frame.origin[a] += 0.5 * (scale - 1.) * frame.spacing[a];
    }
    let matrix =
        std::array::from_fn(|a| std::array::from_fn(|b| if a == b { ratio[a] } else { 0. }));
    let offset = ratio.map(|r| 0.5 * (r - 1.));
    // All plans/footprints are checked before reserving output directories.
    let mut plans = Vec::new();
    for (name, method) in [
        ("linear", TransformInterpolation::Linear),
        ("cubic", TransformInterpolation::Cubic),
        ("lanczos3", TransformInterpolation::Lanczos3),
        ("bspline3", TransformInterpolation::CubicBSpline),
    ] {
        let mut builder = PlanBuilder::new(
            input_shape,
            dtype,
            BlockGrid::new(input_shape, cfg.runtime.block)?,
        );
        builder.pixels(Chain::op(WidenOp::new("float resampling input")))?;
        if method == TransformInterpolation::CubicBSpline {
            for axis in 0..3 {
                let mut strip = std::array::from_fn(|a| cfg.runtime.block[a].min(input_shape[a]));
                strip[axis] = input_shape[axis];
                loop {
                    let bytes = strip
                        .iter()
                        .fold(1u64, |n, &d| n.saturating_mul(d as u64))
                        .saturating_mul(8 * 16)
                        .saturating_add(1 << 20);
                    if bytes <= blockflow::budget::process_budget().total() {
                        break;
                    }
                    let reduce = (0..3)
                        .filter(|&a| a != axis && strip[a] > 1)
                        .max_by_key(|&a| strip[a])
                        .ok_or_else(|| {
                            Error::invalid(
                                "one complete B-spline coefficient line exceeds memory cap",
                            )
                        })?;
                    strip[reduce] = strip[reduce].div_ceil(2);
                }
                builder.regrid(BlockGrid::new(input_shape, strip)?);
                builder.fragments(SplineCoefficientsOp::new(axis)?)?;
            }
        }
        let op = WarpOp::affine(
            "centered intensity resampling",
            matrix,
            offset,
            cfg.output_shape,
            method,
            TransformBoundary::Clamp,
        )?;
        let phase = append_warp_phase(
            &mut builder,
            op,
            input_shape,
            BlockGrid::new(cfg.output_shape, cfg.runtime.block)?,
        )?;
        let assembly = builder.finish()?;
        let bytes = assembly
            .decomposition
            .phases
            .iter()
            .flat_map(|p| p.blocks.iter())
            .map(|b| {
                (b.source.voxels() as u64 + b.core.voxels() as u64)
                    .saturating_mul(8 * 16)
                    .saturating_add(1 << 20)
            })
            .max()
            .unwrap_or(0);
        if bytes > blockflow::budget::process_budget().total() {
            return Err(Error::invalid(
                "resampling footprint exceeds memory cap; reduce output block size",
            ));
        }
        plans.push((name, phase, assembly, bytes));
    }
    support::new_directory(out)?;
    let mut records = Vec::new();
    for (name, phase, assembly, admitted_bound) in plans {
        let work = out.join(format!("{name}-work"));
        let env = ZarrEnvironment::attach(&work, std::slice::from_ref(&image))?
            .with_cache(blockflow::budget::process_budget().total() / 8);
        execute_phases(
            "higher-order-resampling",
            &assembly.workflow,
            &assembly.decomposition,
            &Hints {
                concurrency: cfg.runtime.workers,
                ..Default::default()
            },
            &env,
            &[],
            &assembly.work(),
        )?;
        drop(env);
        support::publish_array(
            &support::output_path(&work, phase.index()),
            &out.join(name),
            &output_frame,
            name,
        )?;
        let last = assembly.decomposition.phases.last().unwrap();
        records.push(json!({"method":name,"blocks":last.blocks.len(),"maximum_source_voxels":last.blocks.iter().map(|b|b.source.voxels()).max(),"working_payload_bound_bytes":admitted_bound}));
    }
    let report = json!({"config":cfg,"input_frame":frame,"output_frame":output_frame,"input_shape":input_shape,"output_shape":cfg.output_shape,"methods":records,"boundary":"clamp at true image boundary", "coordinate_map":"source = (output + 0.5)*input_shape/output_shape - 0.5", "cubic":"Keys a=-0.5, Catmull-Rom", "lanczos3":"normalized sinc(x)*sinc(x/3), radius 3", "dtype":"f64 intensities; no clipping of overshoot", "anti_aliasing":"point resampling; compose an explicit low-pass before minification", "scope":"finite-support intensity evaluation; bspline3 includes three complete-line coefficient solves with replicated coefficients at image boundaries"});
    support::write_json(&out.join("summary.json"), &report)?;
    Ok(report)
}
pub fn analytic(q: [f64; 3]) -> f64 {
    1. + (0.22 * q[0]).sin()
        + 0.5 * (0.17 * q[1]).cos()
        + (0.13 * q[2]).sin()
        + 0.2 * (0.09 * q[2] + 0.11 * q[1]).sin()
}
pub fn prepare(out: &Path) -> Result<()> {
    support::new_directory(out)?;
    let shape = [8, 20, 24];
    let image = Array3::from_shape_fn(shape, |(z, y, x)| analytic([z as f64, y as f64, x as f64]));
    let input = support::fixture(&out.join("input"), image, &support::fixture_frame())?;
    let cfg = Config {
        input,
        output_shape: [12, 30, 36],
        runtime: Runtime {
            block: [4, 11, 13],
            ..Default::default()
        },
    };
    support::write_json(&out.join("config.json"), &json!(cfg))
}
