// SPDX-License-Identifier: MIT
//! Shared I/O scaffolding for runnable examples, not an image-processing API.
use blockflow::{
    assemble::{ImageId, PlanBuilder},
    budget::{self, MemoryCap},
    geometry::BlockGrid,
    ome_zarr::OmeVolumePyramid,
    op::Chain,
    ops::WidenOp,
    strategy::{execute_phases, Hints},
    zarr_env::{AttachedImage, ZarrEnvironment},
    Dtype, Error, Result, Voxels,
};
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Selection {
    pub input: PathBuf,
    #[serde(default)]
    pub channel: usize,
    #[serde(default)]
    pub time: usize,
    #[serde(default)]
    pub level: usize,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub spacing: [f64; 3],
    pub origin: [f64; 3],
    pub axes: Vec<Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Runtime {
    pub block: [usize; 3],
    pub workers: usize,
    pub memory_mb: u64,
}
impl Default for Runtime {
    fn default() -> Self {
        Self {
            block: [8, 32, 32],
            workers: 1,
            memory_mb: 512,
        }
    }
}
impl Runtime {
    pub fn initialize(&self) -> Result<()> {
        if self.workers == 0 || self.block.contains(&0) {
            return Err(Error::invalid(
                "positive workers and block dimensions required",
            ));
        }
        budget::set_process_cap(MemoryCap::resolve(Some(
            self.memory_mb
                .checked_mul(1 << 20)
                .ok_or_else(|| Error::invalid("memory cap overflow"))?,
        )));
        Ok(())
    }
}
pub fn read_json<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    serde_json::from_slice(&std::fs::read(p).map_err(Error::backend)?).map_err(Error::backend)
}
pub fn write_json(p: &Path, v: &Value) -> Result<()> {
    std::fs::write(p, serde_json::to_vec_pretty(v).map_err(Error::backend)?).map_err(Error::backend)
}
pub fn new_directory(p: &Path) -> Result<()> {
    std::fs::create_dir(p).map_err(Error::backend)
}
pub fn open(s: &Selection) -> Result<(AttachedImage, Frame)> {
    let pyramid = OmeVolumePyramid::open(&s.input, s.channel, s.time)?;
    let image = pyramid.attached_level(s.level)?;
    let meta: Value = read_json(&pyramid.image_root().join("zarr.json"))?;
    let m = meta
        .pointer("/attributes/ome/multiscales/0")
        .or_else(|| meta.pointer("/attributes/multiscales/0"))
        .ok_or_else(|| Error::invalid("missing OME multiscale image"))?;
    let axes = m
        .get("axes")
        .or_else(|| m.pointer("/coordinateSystems/0/axes"))
        .and_then(Value::as_array)
        .ok_or_else(|| Error::invalid("missing axes"))?;
    let mut indices = Vec::new();
    let mut selected = Vec::new();
    for name in ["z", "y", "x"] {
        let (index, a) = axes
            .iter()
            .enumerate()
            .find(|(_, a)| {
                a.as_str()
                    .or_else(|| a.get("name").and_then(Value::as_str))
                    .is_some_and(|v| v.eq_ignore_ascii_case(name))
            })
            .ok_or_else(|| Error::invalid("missing spatial axis"))?;
        indices.push(index);
        let mut a = if a.is_string() {
            json!({"type":"space"})
        } else {
            a.clone()
        };
        a["name"] = json!(name);
        selected.push(a);
    }
    let dataset = m
        .get("datasets")
        .and_then(Value::as_array)
        .and_then(|v| v.get(s.level))
        .ok_or_else(|| Error::invalid("missing level"))?;
    let mut f = Frame {
        spacing: [1.; 3],
        origin: [0.; 3],
        axes: selected,
    };
    for owner in [dataset, m] {
        if let Some(ts) = owner.get("coordinateTransformations") {
            for t in ts
                .as_array()
                .ok_or_else(|| Error::invalid("invalid transform list"))?
            {
                let kind = t
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::invalid("missing transform type"))?;
                if !["scale", "translation"].contains(&kind) {
                    return Err(Error::invalid(
                        "examples support scale/translation metadata only",
                    ));
                }
                let v = t
                    .get(kind)
                    .and_then(Value::as_array)
                    .filter(|v| v.len() == axes.len())
                    .ok_or_else(|| Error::invalid("transform rank mismatch"))?;
                for (a, &i) in indices.iter().enumerate() {
                    let x = v[i]
                        .as_f64()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| Error::invalid("invalid spatial transform"))?;
                    if kind == "scale" {
                        if x <= 0. {
                            return Err(Error::invalid("positive voxel spacing required"));
                        }
                        f.spacing[a] *= x;
                        f.origin[a] *= x;
                    } else {
                        f.origin[a] += x;
                    }
                }
            }
        }
    }
    if f.spacing.iter().chain(&f.origin).any(|v| !v.is_finite()) {
        return Err(Error::invalid("spatial transform overflow"));
    }
    Ok((image, f))
}
pub fn colocated(images: &[(AttachedImage, Frame)]) -> Result<([usize; 3], Frame)> {
    let first = images
        .first()
        .ok_or_else(|| Error::invalid("no images supplied"))?;
    let (_, shape) = first.0.metadata()?;
    for (image, frame) in images {
        if image.metadata()?.1 != shape || frame != &first.1 {
            return Err(Error::invalid(
                "input images must have identical shape, spatial transforms and axis units",
            ));
        }
    }
    Ok((shape, first.1.clone()))
}
pub fn metadata(frame: &Frame, name: &str) -> Value {
    json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"version":"0.5","name":name,"axes":frame.axes,"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":frame.spacing},{"type":"translation","translation":frame.origin}]}]}]}}})
}
pub fn publish_array(array: &Path, out: &Path, frame: &Frame, name: &str) -> Result<()> {
    new_directory(out)?;
    std::fs::rename(array, out.join("0")).map_err(Error::backend)?;
    write_json(&out.join("zarr.json"), &metadata(frame, name))
}
pub fn fixture(out: &Path, data: Array3<f64>, frame: &Frame) -> Result<Selection> {
    ZarrEnvironment::create(out, &Voxels::from(data), [1, 8, 8])?;
    let mut meta = metadata(frame, "prepared input");
    meta["attributes"]["ome"]["multiscales"][0]["datasets"][0]["path"] = json!("level0");
    write_json(&out.join("zarr.json"), &meta)?;
    Ok(Selection {
        input: out.canonicalize().map_err(Error::backend)?,
        channel: 0,
        time: 0,
        level: 0,
    })
}
pub fn fixture_frame() -> Frame {
    Frame {
        spacing: [0.6, 0.2, 0.2],
        origin: [2., 3., 4.],
        axes: ["z", "y", "x"]
            .map(|name| json!({"name":name,"type":"space","unit":"micrometer"}))
            .to_vec(),
    }
}
/// Materialize only the current batch's images as f64 through ordinary planned
/// widening. Previous data are disk-backed; the batch bound belongs to callers.
pub fn widen_inputs(images: &[AttachedImage], plan: &mut PlanBuilder) -> Result<Vec<ImageId>> {
    let mut ids = Vec::new();
    for (i, image) in images.iter().enumerate() {
        let source = if i == 0 {
            ImageId::from(0)
        } else {
            ImageId::supplied(i - 1)
        };
        let dtype = image.metadata()?.0;
        let phase = plan.pixels(Chain::sequence(vec![
            Chain::source(source, dtype),
            Chain::op(WidenOp::new("widen acquisition")),
        ]))?;
        ids.push(phase.image()?);
    }
    Ok(ids)
}
pub fn execute(
    plan: PlanBuilder,
    images: &[AttachedImage],
    work: &Path,
    runtime: &Runtime,
) -> Result<ZarrEnvironment> {
    let assembly = plan.finish()?;
    let env =
        ZarrEnvironment::attach(work, images)?.with_cache(budget::process_budget().total() / 8);
    execute_phases(
        "calibration-example",
        &assembly.workflow,
        &assembly.decomposition,
        &Hints {
            concurrency: runtime.workers,
            ..Default::default()
        },
        &env,
        &[],
        &assembly.work(),
    )?;
    Ok(env)
}
pub fn plan(images: &[AttachedImage], runtime: &Runtime) -> Result<PlanBuilder> {
    let (dtype, shape) = images
        .first()
        .ok_or_else(|| Error::invalid("no source"))?
        .metadata()?;
    Ok(PlanBuilder::new(
        shape,
        dtype,
        BlockGrid::new(shape, runtime.block)?,
    ))
}
/// Conservative working-payload guard before filesystem mutation. Frame counts
/// in a batch and channel counts are explicit bounds; runtime admission handles
/// the actual plans. Reject a block that cannot fit rather than oversubscribing.
pub fn admit(runtime: &Runtime, shape: [usize; 3], buffers: usize) -> Result<()> {
    let bytes = (0..3)
        .fold(1u64, |n, a| {
            n.saturating_mul(shape[a].min(runtime.block[a]) as u64)
        })
        .saturating_mul(8)
        .saturating_mul(buffers as u64)
        .saturating_add(1 << 20);
    if bytes > budget::process_budget().total() {
        return Err(Error::invalid(
            "block working set exceeds memory cap; reduce block size",
        ));
    }
    Ok(())
}
// Keep public types used by examples reachable without adding abstraction layers.
pub fn output_path(work: &Path, phase: usize) -> PathBuf {
    work.join(format!("level{}", phase + 1))
}
pub fn f64_dtype() -> Dtype {
    Dtype::F64
}
