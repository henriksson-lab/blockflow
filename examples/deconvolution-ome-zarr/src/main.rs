// SPDX-License-Identifier: MIT
//! Stream one selected OME-Zarr channel/time through finite-PSF RL/SHB.

use blockflow::{
    budget::{self, MemoryCap},
    ome_zarr::OmeVolumePyramid,
    ops::deconvolution::{
        self, Initialization, Method, Options, Psf, Source, Stopping, ZarrSource, ZarrState,
    },
    zarr_env::{AttachedImage, ZarrEnvironment},
    Error, Result, Voxels,
};
use clap::{Parser, Subcommand, ValueEnum};
use ndarray::Array3;
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Independent finite-PSF deconvolution with disk-backed iteration state")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Clone, Copy, ValueEnum)]
enum Algorithm {
    Rl,
    Shb,
}
#[derive(Subcommand)]
enum Command {
    /// Write a small deterministic input image and a finite anisotropic PSF.
    Prepare {
        #[arg(long)]
        out: PathBuf,
    },
    /// Process a single channel and time point; output is a new f32 OME image.
    Run {
        #[arg(long)]
        input: PathBuf,
        /// Path to a 3D PSF Zarr array, sampled on the input level's voxel grid.
        #[arg(long)]
        psf: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// New scratch directory; defaults to <out>/scratch. Four arrays are
        /// reused throughout the run. Retained for inspection on completion.
        #[arg(long)]
        work: Option<PathBuf>,
        #[arg(long, default_value_t = 0)]
        channel: usize,
        #[arg(long, default_value_t = 0)]
        time: usize,
        #[arg(long, default_value_t = 0)]
        level: usize,
        #[arg(long, value_enum, default_value = "shb")]
        method: Algorithm,
        #[arg(long, default_value_t = 20)]
        iterations: usize,
        /// Relative global Poisson-error stopping; iterations is the maximum.
        #[arg(long)]
        relative: Option<f64>,
        #[arg(long)]
        identity_start: bool,
        #[arg(long, default_value_t = 0.01)]
        floor: f32,
        #[arg(long, default_value_t = 0.)]
        offset: f32,
        #[arg(
            long,
            value_delimiter = ',',
            num_args = 1,
            default_value = "64,128,128"
        )]
        block: Vec<usize>,
        #[arg(long, default_value_t = 1)]
        workers: usize,
        #[arg(long)]
        memory_mb: Option<u64>,
    },
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    std::fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(Error::backend)?,
    )
    .map_err(Error::backend)
}

fn fixture(out: &Path) -> Result<()> {
    std::fs::create_dir(out).map_err(Error::backend)?;
    let image = Array3::from_shape_fn([16, 32, 40], |(z, y, x)| {
        let distance = (z as f32 - 8.).powi(2) / 5.
            + (y as f32 - 15.).powi(2) / 14.
            + (x as f32 - 19.).powi(2) / 12.;
        3. + 180. * (-distance / 2.).exp() + ((z * 19 + y * 7 + x * 13) % 17) as f32 * 0.03
    });
    let psf = Array3::from_shape_fn([5, 7, 9], |(z, y, x)| {
        let (a, b, c) = (z as f32 - 2., y as f32 - 3., x as f32 - 4.);
        (-0.5 * (a * a / 1.2 + b * b / 2. + c * c / 3. + 0.18 * a * c)).exp()
    });
    ZarrEnvironment::create(out.join("input-store"), &Voxels::from(image), [8, 16, 20])?;
    ZarrEnvironment::create(out.join("psf-store"), &Voxels::from(psf), [5, 7, 9])?;
    let metadata = json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"version":"0.5","name":"synthetic input","axes":[{"name":"z","type":"space","unit":"micrometer"},{"name":"y","type":"space","unit":"micrometer"},{"name":"x","type":"space","unit":"micrometer"}],"datasets":[{"path":"level0","coordinateTransformations":[{"type":"scale","scale":[0.5,0.2,0.2]},{"type":"translation","translation":[3.,5.,7.]}]}]}]}}});
    write_json(&out.join("input-store/zarr.json"), &metadata)?;
    println!(
        "{}",
        json!({"input":out.join("input-store"),"psf":out.join("psf-store/level0")})
    );
    Ok(())
}

fn output_metadata(pyramid: &OmeVolumePyramid, level: usize, options: &Options) -> Result<Value> {
    let original: Value = serde_json::from_slice(
        &std::fs::read(pyramid.image_root().join("zarr.json")).map_err(Error::backend)?,
    )
    .map_err(Error::backend)?;
    let multiscale = original
        .pointer("/attributes/ome/multiscales/0")
        .or_else(|| original.pointer("/attributes/multiscales/0"))
        .ok_or_else(|| Error::invalid("input has no multiscale metadata"))?;
    let axes = multiscale
        .get("axes")
        .and_then(Value::as_array)
        .or_else(|| {
            multiscale
                .pointer("/coordinateSystems/0/axes")
                .and_then(Value::as_array)
        })
        .ok_or_else(|| Error::invalid("input has no axes"))?;
    let mut selected = Vec::new();
    let mut positions = Vec::new();
    for name in ["z", "y", "x"] {
        let (i, axis) = axes
            .iter()
            .enumerate()
            .find(|(_, a)| {
                a.as_str()
                    .or_else(|| a.get("name").and_then(Value::as_str))
                    .is_some_and(|v| v.eq_ignore_ascii_case(name))
            })
            .ok_or_else(|| Error::invalid(format!("input has no {name} axis")))?;
        positions.push(i);
        selected.push(if axis.is_string() {
            json!({"name":name,"type":"space"})
        } else {
            let mut axis = axis.clone();
            axis["name"] = json!(name);
            axis
        });
    }
    let mut result = json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"version":"0.5","name":"deconvolved","axes":selected,"datasets":[{"path":"0","coordinateTransformations":pyramid.levels()[level].coordinate_transformations}]}]},"blockflow_deconvolution":{"options":options}}});
    if let Some(transforms) = multiscale
        .get("coordinateTransformations")
        .and_then(Value::as_array)
    {
        let mut projected = Vec::new();
        for transform in transforms {
            let kind = transform
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::invalid("invalid input global transform"))?;
            if !["scale", "translation"].contains(&kind) {
                return Err(Error::invalid(
                    "only scale/translation global input transforms are supported",
                ));
            }
            let values = transform
                .get(kind)
                .and_then(Value::as_array)
                .ok_or_else(|| Error::invalid("invalid input global transform vector"))?;
            let coordinates: Vec<_> = positions
                .iter()
                .map(|&i| {
                    values
                        .get(i)
                        .cloned()
                        .ok_or_else(|| Error::invalid("input global transform rank mismatch"))
                })
                .collect::<Result<_>>()?;
            let mut item = serde_json::Map::new();
            item.insert("type".into(), json!(kind));
            item.insert(kind.into(), json!(coordinates));
            projected.push(Value::Object(item));
        }
        result["attributes"]["ome"]["multiscales"][0]["coordinateTransformations"] =
            json!(projected);
    }
    Ok(result)
}

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("run this example with cargo run --release"));
    }
    match Cli::parse().command {
        Command::Prepare { out } => fixture(&out),
        Command::Run {
            input,
            psf,
            out,
            work,
            channel,
            time,
            level,
            method,
            iterations,
            relative,
            identity_start,
            floor,
            offset,
            block,
            workers,
            memory_mb,
        } => {
            let options = Options {
                method: match method {
                    Algorithm::Rl => Method::RichardsonLucy,
                    Algorithm::Shb => Method::ScaledHeavyBall,
                },
                initialization: if identity_start {
                    Initialization::Identity
                } else {
                    Initialization::Flat
                },
                stopping: match relative {
                    Some(tolerance) => Stopping::Relative {
                        tolerance,
                        minimum: 2,
                        maximum: iterations,
                    },
                    None => Stopping::Fixed(iterations),
                },
                floor,
                offset,
                block: block
                    .try_into()
                    .map_err(|_| Error::invalid("block requires z,y,x"))?,
                workers,
                ..Default::default()
            };
            options.validate()?;
            let provenance =
                json!({"input":input,"psf":psf,"channel":channel,"time":time,"level":level});
            budget::set_process_cap(MemoryCap::resolve(
                memory_mb.map(|m| m.saturating_mul(1 << 20)),
            ));
            let budget = budget::process_budget();
            let pyramid = OmeVolumePyramid::open(input, channel, time)?;
            let image = pyramid.attached_level(level)?;
            // Validate metadata projection before allocating state or running
            // iterations, so an unsupported transform fails before image I/O.
            let mut metadata = output_metadata(&pyramid, level, &options)?;
            metadata["attributes"]["blockflow_deconvolution"]["source"] = provenance.clone();
            let source = ZarrSource::open(&image)?;
            let psf_image = AttachedImage::at(psf);
            let (_, psf_shape) = psf_image.metadata()?;
            let psf_bytes = psf_shape
                .into_iter()
                .try_fold(24u64, |n, d| n.checked_mul(d as u64))
                .ok_or_else(|| Error::invalid("PSF extent overflow"))?;
            if psf_bytes > budget.total() / 4 {
                return Err(Error::invalid("PSF is too large for the memory cap"));
            }
            let psf = Psf::new(psf_image.read()?.widened().mapv(|v| v as f32))?;
            // Reserve the destination without overwriting an existing image.
            std::fs::create_dir(&out).map_err(Error::backend)?;
            let work = work.unwrap_or_else(|| out.join("scratch"));
            let state = ZarrState::create(
                &work,
                options.latent_shape(source.shape(), &psf)?,
                options.block,
            )?;
            let started = Instant::now();
            let report = deconvolution::solve(&source, &state, &psf, &options, &budget)?;
            let solve_seconds = started.elapsed().as_secs_f64();
            let timer = Instant::now();
            state.export(&report, options.offset, out.join("0"), &budget)?;
            let export_seconds = timer.elapsed().as_secs_f64();
            metadata["attributes"]["blockflow_deconvolution"]["report"] = json!(report);
            write_json(&out.join("zarr.json"), &metadata)?;
            let summary = json!({"output":out,"scratch":work,"source":provenance,"options":options,"solve_seconds":solve_seconds,"export_seconds":export_seconds,"report":report});
            write_json(&out.join("deconvolution.json"), &summary)?;
            println!("{summary}");
            Ok(())
        }
    }
}
