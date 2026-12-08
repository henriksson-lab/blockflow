// SPDX-License-Identifier: MIT
//! Stream one selected OME-Zarr channel/time through finite-PSF RL/SHB.

use blockflow::{
    budget::{self, MemoryCap},
    ome_zarr::{micrometres_per_unit, OmeImage, OmeVolumePyramid},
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
// Parsed once from the command line; boxing the larger variant buys nothing.
#[allow(clippy::large_enum_variant)]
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
        /// Path to a 3D PSF: an OME-Zarr image (level 0 is used), or a Zarr
        /// array that is a level of one (as psf-fit-ome-zarr writes), or a bare
        /// array together with --psf-voxel-size. Its voxel size must match the
        /// input level's; it is not resampled.
        #[arg(long)]
        psf: PathBuf,
        /// The PSF's z,y,x voxel size in the input's units, for a PSF array
        /// without OME metadata.
        #[arg(long, value_delimiter = ',', num_args = 1)]
        psf_voxel_size: Option<Vec<f64>>,
        #[arg(long)]
        out: PathBuf,
        /// New scratch directory; defaults to `.<out name>.scratch` beside the
        /// output, removed after a successful export. Four arrays are reused
        /// throughout the run. An explicit --work is retained for inspection.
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
    let mut psf_metadata = metadata.clone();
    psf_metadata["attributes"]["ome"]["multiscales"][0]["name"] = json!("synthetic PSF");
    psf_metadata["attributes"]["ome"]["multiscales"][0]["datasets"][0]
        ["coordinateTransformations"] = json!([{"type":"scale","scale":[0.5,0.2,0.2]}]);
    write_json(&out.join("psf-store/zarr.json"), &psf_metadata)?;
    println!(
        "{}",
        json!({"input":out.join("input-store"),"psf":out.join("psf-store/level0")})
    );
    Ok(())
}

/// Output group metadata: the selected level's spatial axes (lower-case names,
/// declared types and units) and its composed frame (dataset then multiscale
/// transforms, from the shared reader) as the only dataset transform.
fn output_metadata(pyramid: &OmeVolumePyramid, level: usize, options: &Options) -> Result<Value> {
    let selected = pyramid
        .levels()
        .get(level)
        .ok_or_else(|| Error::invalid(format!("input has no level {level}")))?;
    let axes: Vec<Value> = pyramid
        .spatial_axes()
        .iter()
        .map(|axis| axis.to_json(&axis.name))
        .collect();
    Ok(
        json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"version":"0.5","name":"deconvolved","axes":axes,"datasets":[{"path":"0","coordinateTransformations":selected.coordinate_transformations}]}]},"blockflow_deconvolution":{"options":options}}}),
    )
}

/// The PSF's voxel size and unit: from its own OME metadata when `psf` is an
/// OME image or one of its levels, else from `--psf-voxel-size` (in the
/// input's unit). A PSF of unknown sampling is refused.
fn psf_sampling(psf: &Path, given: Option<&[f64]>) -> Result<([f64; 3], Option<String>)> {
    let from_group =
        |group: &Path, path: Option<&str>| -> Option<Result<([f64; 3], Option<String>)>> {
            let image = OmeImage::open(group).ok()?;
            let level = match path {
                None => 0,
                Some(path) => image.datasets().iter().position(|d| d.path == path)?,
            };
            Some((|| {
                let pyramid = OmeVolumePyramid::open(group, 0, 0)?;
                let level = &pyramid.levels()[level];
                Ok((level.scale, level.units[2].clone()))
            })())
        };
    let found = from_group(psf, None).or_else(|| {
        let name = psf.file_name()?.to_str()?;
        from_group(psf.parent()?, Some(name))
    });
    match (found, given) {
        (Some(found), None) => found,
        (_, Some(values)) => {
            let values: [f64; 3] = values
                .try_into()
                .map_err(|_| Error::invalid("--psf-voxel-size wants z,y,x"))?;
            if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(Error::invalid("--psf-voxel-size must be positive"));
            }
            Ok((values, None))
        }
        (None, None) => Err(Error::invalid(format!(
            "{} has no OME metadata, so its voxel size is unknown; pass --psf-voxel-size \
             z,y,x (in the input's units) or a PSF written as an OME-Zarr image",
            psf.display()
        ))),
    }
}

/// Refuse a PSF sampled differently from the input level: the solver applies
/// it voxel for voxel, so a mismatch silently deconvolves with the wrong PSF.
fn check_psf_sampling(
    level: &blockflow::ome_zarr::OmeVolumeLevel,
    psf: ([f64; 3], Option<String>),
) -> Result<()> {
    let (psf_scale, psf_unit) = psf;
    let level_scale = level.scale;
    let (a, b) = match (level.units[2].as_deref(), psf_unit.as_deref()) {
        (Some(unit), Some(other)) if unit != other => {
            let (Some(f), Some(g)) = (micrometres_per_unit(unit), micrometres_per_unit(other))
            else {
                return Err(Error::invalid(format!(
                    "the input is in {unit:?} and the PSF in {other:?}; they cannot be compared"
                )));
            };
            (level_scale.map(|v| v * f), psf_scale.map(|v| v * g))
        }
        _ => (level_scale, psf_scale),
    };
    let tolerance = 1e-3;
    if (0..3).any(|axis| (a[axis] - b[axis]).abs() > tolerance * a[axis].abs().max(b[axis].abs())) {
        return Err(Error::invalid(format!(
            "the PSF voxel size {psf_scale:?} does not match the input level's {level_scale:?}; \
             resample the PSF onto the level's grid or choose the matching --level"
        )));
    }
    Ok(())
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
            psf_voxel_size,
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
            check_psf_sampling(
                &pyramid.levels()[level],
                psf_sampling(&psf, psf_voxel_size.as_deref())?,
            )?;
            let psf_image = AttachedImage::at(&psf);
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
            // Scratch beside the output, never inside the published image.
            let keep_work = work.is_some();
            let work = match work {
                Some(work) => work,
                None => {
                    let name = out
                        .file_name()
                        .ok_or_else(|| Error::invalid("--out has no file name"))?
                        .to_string_lossy();
                    out.with_file_name(format!(".{name}.scratch"))
                }
            };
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
            drop(state);
            if !keep_work {
                std::fs::remove_dir_all(&work).map_err(Error::backend)?;
            }
            println!("{summary}");
            Ok(())
        }
    }
}
