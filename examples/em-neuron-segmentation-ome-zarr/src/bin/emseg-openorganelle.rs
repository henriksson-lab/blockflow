//! Fetch a crop of an OpenOrganelle (Janelia COSEM) FIB-SEM volume and write it
//! as an OME-Zarr image the emseg pipeline and the viewers read.
//!
//! The source arrays are Zarr v3 on the public `janelia-cosem-datasets` S3
//! bucket, sharded (`sharding_indexed`, zstd inner chunks). Only the shards
//! the crop touches are downloaded, whole, with `curl` into a local mirror of
//! the array (`<mirror>/<dataset>/<array>/<level>/`, reused when present), and
//! the mirror is read with blockflow like any local Zarr array. Shards that
//! were not fetched read as the array's fill value, so only the crop is valid.
//!
//! `--z-step 1.5` resamples z (linear, blockflow) so isotropic data gets the
//! Devendra anisotropy (z = 1.5 xy): 8 nm becomes 8 x 8 x 12 nm.

use std::path::{Path, PathBuf};

use blockflow::{AttachedImage, Error, Result, Voxels};
use clap::Parser;
use emseg::fetch::curl;
use emseg::io::write_multiscale;
use emseg::qc;
use ndarray::Array3;
use rayon::prelude::*;
use serde_json::{json, Value};

const BUCKET: &str = "https://janelia-cosem-datasets.s3.amazonaws.com";

#[derive(Parser, Debug)]
#[command(about = "Fetch an OpenOrganelle FIB-SEM crop and write it as OME-Zarr")]
struct Args {
    /// Dataset, e.g. jrc_mus-cortex-4.
    #[arg(long)]
    dataset: String,
    /// Array group inside `<dataset>.zarr`.
    #[arg(long, default_value = "recon-1/em/fibsem-uint16")]
    array: String,
    /// Pyramid level (s0 = full resolution).
    #[arg(long, default_value = "s0")]
    level: String,
    /// Crop start z,y,x in voxels of `--level`; default: the whole level.
    #[arg(long, value_delimiter = ',', requires = "shape")]
    offset: Option<Vec<usize>>,
    #[arg(long, value_delimiter = ',', requires = "offset")]
    shape: Option<Vec<usize>>,
    /// Source z slices per output slice (e.g. 1.5); a ratio with a denominator
    /// of at most 16.
    #[arg(long)]
    z_step: Option<f64>,
    /// Output OME-Zarr image.
    #[arg(long)]
    out: PathBuf,
    /// Pyramid levels to write (at least 2).
    #[arg(long, default_value_t = 4)]
    levels: usize,
    #[arg(long, default_value = "out/openorganelle-cache")]
    mirror: PathBuf,
    /// Parallel shard downloads.
    #[arg(long, default_value_t = 4)]
    jobs: usize,
    /// Overwrite `--out`.
    #[arg(long, default_value_t = false)]
    overwrite: bool,
}

fn err(msg: impl Into<String>) -> Error {
    Error::invalid(msg.into())
}

fn safe_component(text: &str) -> Result<()> {
    let bad = text.is_empty()
        || text
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
        || !text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c));
    if bad {
        return Err(err(format!("bad name {text:?}")));
    }
    Ok(())
}

fn usizes(v: &Value, pointer: &str) -> Result<Vec<usize>> {
    v.pointer(pointer)
        .and_then(Value::as_array)
        .ok_or_else(|| err(format!("zarr.json has no {pointer}")))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| err(format!("bad {pointer}")))
        })
        .collect()
}

fn triple(v: &[usize], what: &str) -> Result<[usize; 3]> {
    <[usize; 3]>::try_from(v).map_err(|_| err(format!("{what} takes z,y,x")))
}

/// Download the shards of the level array under `url` that overlap
/// `[start, start + shape)` into `dir`, after its `zarr.json`.
fn mirror(url: &str, dir: &Path, start: [usize; 3], shape: [usize; 3], jobs: usize) -> Result<()> {
    let meta: Value = serde_json::from_slice(&curl(
        &format!("{url}/zarr.json"),
        None,
        &dir.join("zarr.json"),
    )?)
    .map_err(Error::backend)?;
    if meta.get("zarr_format").and_then(Value::as_u64) != Some(3) {
        return Err(err("expected a Zarr v3 array"));
    }
    if meta
        .pointer("/chunk_key_encoding/name")
        .and_then(Value::as_str)
        != Some("default")
    {
        return Err(err("expected the default chunk key encoding"));
    }
    let full = triple(&usizes(&meta, "/shape")?, "shape")?;
    let shard = triple(
        &usizes(&meta, "/chunk_grid/configuration/chunk_shape")?,
        "chunk shape",
    )?;
    for a in 0..3 {
        if shard[a] == 0 || start[a] + shape[a] > full[a] || shape[a] == 0 {
            return Err(err(format!(
                "crop {start:?}+{shape:?} outside the array {full:?}"
            )));
        }
    }
    let range = |a: usize| (start[a] / shard[a])..=((start[a] + shape[a] - 1) / shard[a]);
    let mut keys = Vec::new();
    for z in range(0) {
        for y in range(1) {
            for x in range(2) {
                keys.push(format!("c/{z}/{y}/{x}"));
            }
        }
    }
    eprintln!("{} shard(s) of {shard:?} for the crop", keys.len());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(jobs.max(1))
        .build()
        .map_err(Error::backend)?;
    pool.install(|| {
        keys.par_iter().try_for_each(|key| {
            let path = dir.join(key);
            match curl(&format!("{url}/{key}"), None, &path) {
                Ok(_) => Ok(()),
                // A missing shard is all fill value; curl -f fails on 404.
                Err(e) if e.to_string().contains("(exit status: 22)") => Ok(()),
                Err(e) => Err(e),
            }
            .map(|()| eprintln!("  {key}"))
        })
    })
}

fn resample_z(raw: &Array3<u16>, step: f64) -> Result<Array3<u16>> {
    use blockflow::op::Anchor;
    use blockflow::ops::resample::{resample_linear_into, Interpolation, Ratio, Resample};
    let (down, up) = (1..=16usize)
        .map(|d| ((step * d as f64).round() as usize, d))
        .find(|&(n, d)| (n as f64 / d as f64 - step).abs() < 1e-9)
        .ok_or_else(|| err("--z-step must be a ratio with a denominator of at most 16"))?;
    let ratios = [Ratio::new(up, down)?, Ratio::new(1, 1)?, Ratio::new(1, 1)?];
    let (nz, ny, nx) = raw.dim();
    let shape = Resample::new(ratios, Interpolation::Linear).output_volume([nz, ny, nx])?;
    let mut out = Array3::<u16>::zeros((shape[0], shape[1], shape[2]));
    resample_linear_into(
        raw.view(),
        &Anchor::whole([nz, ny, nx]),
        &ratios,
        out.view_mut(),
    )?;
    Ok(out)
}

fn main() -> Result<()> {
    let args = Args::parse();
    safe_component(&args.dataset)?;
    safe_component(&args.array)?;
    safe_component(&args.level)?;
    if args.out.exists() && !args.overwrite {
        return Err(err(format!(
            "{} exists (use --overwrite)",
            args.out.display()
        )));
    }
    let key = format!("{0}/{0}.zarr/{1}/{2}", args.dataset, args.array, args.level);
    let url = format!("{BUCKET}/{key}");
    let dir = args
        .mirror
        .join(&args.dataset)
        .join(&args.array)
        .join(&args.level);
    let meta: Value = serde_json::from_slice(&curl(
        &format!("{url}/zarr.json"),
        None,
        &dir.join("zarr.json"),
    )?)
    .map_err(Error::backend)?;
    let full = triple(&usizes(&meta, "/shape")?, "shape")?;
    let (start, shape) = match (&args.offset, &args.shape) {
        (Some(o), Some(s)) => (triple(o, "--offset")?, triple(s, "--shape")?),
        _ => ([0; 3], full),
    };
    if shape.iter().product::<usize>() > 3 << 30 {
        return Err(err("crop too large (more than 3 Gi voxels)"));
    }
    mirror(&url, &dir, start, shape, args.jobs)?;

    let raw = AttachedImage::at(&dir).window(start, shape).read()?;
    let raw: Array3<u16> = match raw {
        Voxels::U16(a) => a,
        other => other
            .view::<u16>()
            .map(|v| v.to_owned())
            .map_err(|_| err("expected a uint16 array"))?,
    };
    let raw = match args.z_step {
        Some(step) => resample_z(&raw, step)?,
        None => raw,
    };
    let (nz, ny, nx) = raw.dim();
    eprintln!("writing {nz}x{ny}x{nx} to {}", args.out.display());
    write_multiscale(&args.out, &Voxels::from(raw.clone()), args.levels)?;

    let values = raw.mapv(f64::from);
    let p = emseg::sample::masked_percentiles(
        values.view(),
        emseg::baseline::valid_mask(raw.view()).view(),
        &[0.5, 5.0, 50.0, 95.0, 99.5],
    )?;
    eprintln!("percentiles 0.5/5/50/95/99.5: {p:?}");
    let z_stretch = args.z_step.map_or(1, |s| s.round().max(1.0) as u32);
    qc::save(
        &qc::sheet(values.view(), None, z_stretch, (p[0], p[4])),
        &args.out.with_extension("png"),
    )?;
    let info = json!({
        "source": format!("{url}"),
        "dataset": args.dataset,
        "array": args.array,
        "level": args.level,
        "offset_zyx": start,
        "shape_zyx": shape,
        "z_step": args.z_step,
        "percentiles_0.5_5_50_95_99.5": p,
        "output_shape_zyx": [nz, ny, nx],
        "licence": "CC BY 4.0 (AWS Registry of Open Data, janelia-cosem)",
        "citation": [
            format!("Image data: OpenOrganelle / CellMap Project Team, Janelia Research Campus, dataset {0} (s3://janelia-cosem-datasets/{0}), CC BY 4.0.", args.dataset),
            "Xu, C.S., Pang, S., Shtengel, G. et al. An open-access volume electron microscopy atlas of whole cells and tissues. Nature 599, 147-151 (2021). https://doi.org/10.1038/s41586-021-03992-4",
            "Xu, C.S., Pang, S., Hayworth, K.J., Hess, H.F. Transforming FIB-SEM systems for large-volume connectomics and cell biology. In Volume Microscopy, Neuromethods 155, Springer (2020). https://doi.org/10.1007/978-1-0716-0691-9_12",
        ],
    });
    std::fs::write(
        args.out.with_extension("json"),
        serde_json::to_string_pretty(&info).unwrap(),
    )
    .map_err(Error::backend)?;
    Ok(())
}
