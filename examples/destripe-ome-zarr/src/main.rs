// SPDX-License-Identifier: MIT
//! Destripe the channels and time points of an OME-Zarr image with
//! `blockflow::ops::destriping`, and write them as one new `t, c, z, y, x`
//! OME-Zarr 0.5 pyramid.
//!
//! Each selected `(t, c)` volume is its own one-phase plan. Its blocks span
//! whole planes, so the grid cuts only the plane normal, in slabs of `--slab`
//! planes. The f64 result is written into the output and its scratch removed
//! before the next volume starts, so scratch holds one volume at a time. The
//! output keeps the source level's voxel size, origin, spatial units and
//! `omero` channel entries (labels, colours, windows). An image without a z
//! axis is one plane deep. A run that fails removes its output and scratch.

mod output;

use std::path::{Path, PathBuf};
use std::time::Instant;

use blockflow::assemble::PlanBuilder;
use blockflow::budget::{self, MemoryCap};
use blockflow::geometry::BlockGrid;
use blockflow::ome_zarr::OmeVolumePyramid;
use blockflow::op::Chain;
use blockflow::ops::destripe::DestripeParams;
use blockflow::ops::destriping::{
    DestripeMethod, DestripingOp, PlaneAxes, StripeDomain, StripeKernel, StripePrior,
    VariationalParams, WaveletFourierParams,
};
use blockflow::strategy::{execute_phases, Hints};
use blockflow::zarr_env::ZarrEnvironment;
use blockflow::{Error, Result};
use clap::{Parser, ValueEnum};
use output::{Frame, OutType, Pyramid};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Plane {
    Yx,
    Zx,
    Zy,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Method {
    Wedge,
    Wavelet,
    Variational,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Kernel {
    Gaussian,
    OneSided,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Prior {
    Gaussian,
    Laplace,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OutDtype {
    /// The input's type if it is uint8 or uint16, else float32.
    Input,
    U8,
    U16,
    F32,
}

/// Every angle is in degrees, measured in the plane from its first axis
/// towards its second (for `zy` planes: from z towards y). Every length is in
/// pixels of the selected level.
#[derive(Parser, Debug)]
#[command(
    about = "Destripe OME-Zarr channels and time points (wedge, wavelet-Fourier or variational)"
)]
struct Cli {
    /// OME-Zarr image (or collection) root.
    #[arg(long)]
    input: PathBuf,
    /// New output directory: a `t, c, z, y, x` OME-Zarr pyramid.
    #[arg(long)]
    out: PathBuf,
    /// New scratch directory; defaults to `<out>.work`. Removed on success.
    #[arg(long)]
    work: Option<PathBuf>,
    /// Channels to process, e.g. `0,2`; default all.
    #[arg(long, value_delimiter = ',')]
    channels: Vec<usize>,
    /// Time points to process, e.g. `0,1,5`; default all.
    #[arg(long, value_delimiter = ',')]
    times: Vec<usize>,
    #[arg(long, default_value_t = 0)]
    level: usize,
    /// Output element type. Integers are rounded and clamped.
    #[arg(long, value_enum, default_value = "input")]
    dtype: OutDtype,
    #[arg(long, value_enum)]
    plane: Plane,
    #[arg(long, value_enum)]
    method: Method,
    /// Stripe direction (wedge, variational).
    #[arg(long, default_value_t = 0.0)]
    angle_deg: f64,
    /// Wedge half-width.
    #[arg(long, default_value_t = 0.5)]
    half_width_deg: f64,
    /// Wedge Gaussian taper.
    #[arg(long, default_value_t = 1.0)]
    taper_deg: f64,
    /// Wedge: frequencies below this (cycles per pixel) are kept.
    #[arg(long, default_value_t = 0.003)]
    min_frequency: f64,
    /// Wavelet: the plane axis (0 or 1) the stripes run along.
    #[arg(long, default_value_t = 0)]
    along: usize,
    /// Wavelet: Daubechies order.
    #[arg(long, default_value_t = 4)]
    order: usize,
    /// Wavelet: decomposition levels.
    #[arg(long, default_value_t = 4)]
    levels: usize,
    /// Wavelet: damping width, cycles per pixel.
    #[arg(long, default_value_t = 0.004)]
    sigma: f64,
    /// Variational: kernel shape.
    #[arg(long, value_enum, default_value = "gaussian")]
    kernel: Kernel,
    /// Variational: kernel extent along the stripes (Gaussian sigma, or
    /// one-sided decay length).
    #[arg(long, default_value_t = 100.0)]
    length: f64,
    /// Variational: kernel Gaussian width across the stripes.
    #[arg(long, default_value_t = 0.5)]
    across: f64,
    #[arg(long, value_enum, default_value = "laplace")]
    prior: Prior,
    /// Variational: prior weight, dimensionless. Each plane is divided by its
    /// standard deviation before the solve, so the same `alpha` acts alike at
    /// any intensity scale and in the multiplicative (log) domain. Larger
    /// removes less.
    #[arg(long, default_value_t = 0.1)]
    alpha: f64,
    #[arg(long, default_value_t = 300)]
    iterations: usize,
    /// Mirror margin per plane axis.
    #[arg(long, default_value_t = 32)]
    margin: usize,
    /// Stripes multiply `value - offset` (light-sheet shadows) rather than add.
    #[arg(long)]
    multiplicative: bool,
    /// Camera dark level for the multiplicative model.
    #[arg(long, default_value_t = 0.0)]
    offset: f64,
    /// Lower bound of `value - offset` inside the logarithm.
    #[arg(long, default_value_t = 1.0)]
    floor: f64,
    /// Planes per block.
    #[arg(long, default_value_t = 8)]
    slab: usize,
    #[arg(long, default_value_t = 8)]
    workers: usize,
    #[arg(long)]
    memory_mb: Option<u64>,
}

fn method(cli: &Cli) -> Result<DestripeMethod> {
    let margin = [cli.margin, cli.margin];
    let angle = cli.angle_deg.to_radians();
    Ok(match cli.method {
        Method::Wedge => DestripeMethod::Wedge(DestripeParams::new(
            angle,
            cli.half_width_deg.to_radians(),
            cli.taper_deg.to_radians(),
            cli.min_frequency,
            margin,
        )?),
        Method::Wavelet => DestripeMethod::WaveletFourier(WaveletFourierParams::new(
            cli.along, cli.order, cli.levels, cli.sigma, margin,
        )?),
        Method::Variational => DestripeMethod::Variational(VariationalParams::new(
            angle,
            match cli.kernel {
                Kernel::Gaussian => StripeKernel::Gaussian {
                    along: cli.length,
                    across: cli.across,
                },
                Kernel::OneSided => StripeKernel::OneSided {
                    length: cli.length,
                    across: cli.across,
                },
            },
            match cli.prior {
                Prior::Gaussian => StripePrior::Gaussian(cli.alpha),
                Prior::Laplace => StripePrior::Laplace(cli.alpha),
            },
            cli.iterations,
            margin,
        )?),
    })
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&std::fs::read(path).map_err(Error::backend)?).map_err(Error::backend)
}

/// What the output needs to know about the source image at `level`.
struct Source {
    times: usize,
    channels: usize,
    frame: Frame,
    units: [Option<String>; 3],
    /// The source's `omero` channel entries, if any.
    omero: Vec<Value>,
    name: String,
}

fn describe(pyramid: &OmeVolumePyramid, level: usize) -> Result<Source> {
    let group = read_json(&pyramid.image_root().join("zarr.json"))?;
    let attributes = &group["attributes"];
    let ome = if attributes.get("ome").is_some() {
        &attributes["ome"]
    } else {
        attributes
    };
    let multiscale = &ome["multiscales"][0];
    let axes = multiscale["axes"]
        .as_array()
        .ok_or_else(|| Error::invalid("the image's multiscale metadata has no axes"))?;
    let names: Vec<String> = axes
        .iter()
        .map(|a| {
            a.as_str()
                .or_else(|| a["name"].as_str())
                .unwrap_or("")
                .to_ascii_lowercase()
        })
        .collect();
    let dataset = &multiscale["datasets"][level];
    let path = dataset["path"]
        .as_str()
        .ok_or_else(|| Error::invalid(format!("the image has no level {level}")))?;
    let shape: Vec<usize> = read_json(&pyramid.image_root().join(path).join("zarr.json"))?["shape"]
        .as_array()
        .ok_or_else(|| Error::invalid("the level's array has no shape"))?
        .iter()
        .filter_map(Value::as_u64)
        .map(|v| v as usize)
        .collect();
    let count = |axis: &str| {
        names
            .iter()
            .position(|n| n == axis)
            .and_then(|i| shape.get(i).copied())
            .unwrap_or(1)
    };
    // The image's axis index for z, y, x; `None` for a missing z, which
    // `OmeVolumePyramid` reads as one plane.
    let spatial: [Option<usize>; 3] = ["z", "y", "x"].map(|a| names.iter().position(|n| n == a));
    for (a, index) in ["y", "x"].iter().zip(&spatial[1..]) {
        if index.is_none() {
            return Err(Error::invalid(format!("the image has no {a} axis")));
        }
    }
    // TODO(review A8): read the transforms through the shared metadata reader
    // in `blockflow::ome_zarr`, which also applies the multiscale-level
    // `coordinateTransformations` and refuses a missing scale instead of
    // taking 1.0.
    let pick = |kind: &str, absent: f64| -> Option<[f64; 3]> {
        let row = dataset["coordinateTransformations"]
            .as_array()?
            .iter()
            .find(|t| t["type"].as_str() == Some(kind))?;
        let v = row[kind].as_array()?;
        let at = |i: usize| match spatial[i] {
            Some(index) => v.get(index).and_then(Value::as_f64),
            None => Some(absent),
        };
        Some([at(0)?, at(1)?, at(2)?])
    };
    let units = spatial.map(|index| {
        axes[index?]
            .get("unit")
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    Ok(Source {
        times: count("t"),
        channels: count("c"),
        frame: Frame {
            voxel: pick("scale", 1.0).unwrap_or([1.0; 3]),
            origin: pick("translation", 0.0).unwrap_or([0.0; 3]),
        },
        units,
        omero: ome["omero"]["channels"]
            .as_array()
            .or_else(|| attributes["omero"]["channels"].as_array())
            .cloned()
            .unwrap_or_default(),
        name: multiscale["name"].as_str().unwrap_or("image").to_string(),
    })
}

/// Directories this run created, removed on drop unless [`Self::keep`] was
/// called: a failed run (an error or a panic) leaves neither a half-written
/// output, which would block a rerun, nor its scratch.
struct Created(Vec<PathBuf>);

impl Created {
    fn keep(mut self) {
        self.0.clear();
    }
}

impl Drop for Created {
    fn drop(&mut self) {
        for path in &self.0 {
            if let Err(e) = std::fs::remove_dir_all(path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    eprintln!("could not remove {}: {e}", path.display());
                }
            }
        }
    }
}

/// Indices to process: `chosen`, checked against `count`, or all of them.
fn selection(chosen: &[usize], count: usize, what: &str) -> Result<Vec<usize>> {
    if chosen.is_empty() {
        return Ok((0..count).collect());
    }
    if let Some(bad) = chosen.iter().find(|&&i| i >= count) {
        return Err(Error::invalid(format!(
            "{what} {bad} does not exist; the image has {count}"
        )));
    }
    Ok(chosen.to_vec())
}

/// Destripe one `(t, c)` volume into `work/level1` (f64, `z, y, x`).
fn destripe_one(
    cli: &Cli,
    pyramid: &OmeVolumePyramid,
    work: &Path,
    plane: PlaneAxes,
    domain: StripeDomain,
    method: &DestripeMethod,
) -> Result<[usize; 3]> {
    let source = pyramid.attached_level(cli.level)?;
    let (dtype, volume) = source.metadata()?;
    let normal = plane.normal();
    let mut block = volume;
    block[normal] = cli.slab.clamp(1, volume[normal]);
    let mut builder = PlanBuilder::new(volume, dtype, BlockGrid::new(volume, block)?);
    builder.pixels(Chain::op(DestripingOp::new(
        "destripe",
        plane,
        domain,
        method.clone(),
    )))?;
    let assembly = builder.finish()?;
    let env = ZarrEnvironment::attach(work, std::slice::from_ref(&source))?;
    execute_phases(
        "destripe OME-Zarr",
        &assembly.workflow,
        &assembly.decomposition,
        &Hints {
            concurrency: cli.workers.max(1),
            ..Hints::default()
        },
        &env,
        &[],
        &assembly.work(),
    )?;
    Ok(volume)
}

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("run this example with cargo run --release"));
    }
    let cli = Cli::parse();
    budget::set_process_cap(MemoryCap::resolve(
        cli.memory_mb.map(|m| m.saturating_mul(1 << 20)),
    ));
    let method = method(&cli)?;
    let plane = match cli.plane {
        Plane::Yx => PlaneAxes::Yx,
        Plane::Zx => PlaneAxes::Zx,
        Plane::Zy => PlaneAxes::Zy,
    };
    let domain = if cli.multiplicative {
        StripeDomain::multiplicative(cli.offset, cli.floor)?
    } else {
        StripeDomain::Additive
    };
    let first = OmeVolumePyramid::open(&cli.input, 0, 0)?;
    let source = describe(&first, cli.level)?;
    let channels = selection(&cli.channels, source.channels, "channel")?;
    let times = selection(&cli.times, source.times, "time point")?;
    let (input_dtype, volume) = first.attached_level(cli.level)?.metadata()?;
    let out_type = match cli.dtype {
        OutDtype::Input => OutType::like(input_dtype),
        OutDtype::U8 => OutType::U8,
        OutDtype::U16 => OutType::U16,
        OutDtype::F32 => OutType::F32,
    };
    // Refuse parameters the planes cannot take (too many wavelet levels, say)
    // before anything is created.
    let [a, b] = plane.in_plane();
    drop(method.planner([volume[a], volume[b]])?);
    let work_root = cli
        .work
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{}.work", cli.out.display())));
    if work_root.exists() {
        return Err(Error::invalid(format!(
            "{} exists; give a new scratch path",
            work_root.display()
        )));
    }
    if cli.out.exists() {
        return Err(Error::invalid(format!(
            "{} exists; give a new output path",
            cli.out.display()
        )));
    }
    // The destriping plans have finished, and their caches are gone, by the
    // time a volume is written; half the cap leaves room for the allocator.
    let write_memory = budget::process_cap().usable_bytes() / 2;
    // `out` did not exist a moment ago, so whatever is there now is this run's.
    let mut created = Created(vec![cli.out.clone()]);
    let pyramid_out = Pyramid::create(
        &cli.out,
        [times.len(), channels.len(), volume[0], volume[1], volume[2]],
        out_type,
        write_memory,
    )?;
    created.0.push(work_root.clone());
    std::fs::create_dir_all(&work_root).map_err(Error::backend)?;

    let mut runs = Vec::new();
    for (ti, &t) in times.iter().enumerate() {
        for (ci, &c) in channels.iter().enumerate() {
            let pyramid = OmeVolumePyramid::open(&cli.input, c, t)?;
            let work = work_root.join(format!("t{t}_c{c}"));
            let started = Instant::now();
            let shape = destripe_one(&cli, &pyramid, &work, plane, domain, &method)?;
            if shape != volume {
                return Err(Error::invalid(format!(
                    "channel {c}, time {t} has shape {shape:?}, not {volume:?}"
                )));
            }
            let run_seconds = started.elapsed().as_secs_f64();
            let started = Instant::now();
            pyramid_out.write_volume(ti, ci, &work.join("level1"))?;
            let write_seconds = started.elapsed().as_secs_f64();
            std::fs::remove_dir_all(&work).map_err(Error::backend)?;
            let run = json!({"time": t, "channel": c, "run_seconds": run_seconds, "write_seconds": write_seconds});
            eprintln!("{run}");
            runs.push(run);
        }
    }
    std::fs::remove_dir(&work_root).map_err(Error::backend)?;
    created.0.pop();

    let omero: Vec<Value> = channels
        .iter()
        .map(|&c| {
            source
                .omero
                .get(c)
                .cloned()
                .unwrap_or_else(|| json!({"label": format!("C{c}")}))
        })
        .collect();
    let report = json!({
        "input": cli.input, "level": cli.level, "channels": channels, "times": times,
        "volume": volume, "dtype": format!("{out_type:?}"),
        "plane": format!("{:?}", cli.plane), "domain": format!("{domain:?}"),
        "method": format!("{method:?}"), "slab": cli.slab, "workers": cli.workers,
        "runs": runs,
    });
    pyramid_out.finish(
        &format!("{} destriped", source.name),
        source.frame,
        source.units,
        omero,
        report.clone(),
    )?;
    created.keep();
    println!("{report}");
    Ok(())
}
