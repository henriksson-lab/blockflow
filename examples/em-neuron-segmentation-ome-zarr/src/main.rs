//! Full-volume, out-of-core run of the emseg pipeline (`emseg::full`), written
//! as an OME-Zarr label layer, or (with a crop and `--validate`) compared with
//! the in-memory `emseg::pipeline::run_pipeline` on the same crop.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use blockflow::ome_zarr::{publish_label, LabelPublication, OmeVolumePyramid};
use blockflow::segmentation_metrics::{
    score_segmentation, ContingencyOptions, ProducedZero, SegmentationOptions,
};
use blockflow::{AttachedImage, Error, Result};
use clap::Parser;
use emseg::full::{run_full, FullOptions};
use emseg::pipeline::{run_pipeline, PipelineParams};
use ndarray::{Array3, ArrayView3};

#[derive(Debug, Parser)]
#[command(about = "Out-of-core emseg pipeline over a whole OME-Zarr volume")]
struct Args {
    /// Volume short name (8847, RE, apical) or OME-Zarr path.
    #[arg(long, visible_alias = "zarr")]
    volume: String,
    /// Channel index in the OME-Zarr image.
    #[arg(long, default_value_t = 0)]
    channel: usize,
    /// Time index in the OME-Zarr image.
    #[arg(long, default_value_t = 0)]
    time: usize,
    /// PipelineParams JSON; defaults to PipelineParams::em_start.
    #[arg(long)]
    params: Option<PathBuf>,
    #[arg(long, value_parser = parse_zyx, requires = "crop_shape")]
    crop_start: Option<[usize; 3]>,
    #[arg(long, value_parser = parse_zyx, requires = "crop_start")]
    crop_shape: Option<[usize; 3]>,
    /// Label layer name (labels/<layer>).
    #[arg(long, default_value = "emseg-full-v1")]
    layer: String,
    /// Output directory. Holds the work tree and, for a whole volume, an
    /// OME-Zarr image root that links the source's levels and carries the
    /// label layer.
    #[arg(long)]
    out: PathBuf,
    /// Write labels/<layer> into the source OME-Zarr itself instead.
    #[arg(long, default_value_t = false)]
    in_place: bool,
    #[arg(long, default_value_t = false)]
    overwrite: bool,
    #[arg(long, default_value_t = 40)]
    workers: usize,
    #[arg(long, value_parser = parse_zyx, default_value = "32,256,256")]
    block: [usize; 3],
    #[arg(long, default_value_t = 16 * 1024 * 1024)]
    exact_max_bbox: usize,
    #[arg(long, value_parser = parse_zyx, default_value = "64,256,256")]
    watershed_block: [usize; 3],
    /// Work tree for the intermediate arrays (default <out>/work). A fast
    /// local store (e.g. /dev/shm) matters: the run moves tens of GB through it.
    #[arg(long)]
    work: Option<PathBuf>,
    /// Keep the work tree (intermediate arrays) after the run.
    #[arg(long, default_value_t = false)]
    keep_work: bool,
    /// With a crop: also run the in-memory pipeline and compare.
    #[arg(long, default_value_t = false)]
    validate: bool,
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn parse_zyx(value: &str) -> std::result::Result<[usize; 3], String> {
    let axes = value
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    axes.try_into().map_err(|_| "expected z,y,x".to_owned())
}

fn run() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("build with --release"));
    }
    let args = Args::parse();
    let started = Instant::now();
    let params: PipelineParams = match &args.params {
        Some(path) => serde_json::from_str(&fs::read_to_string(path).map_err(Error::backend)?)
            .map_err(Error::backend)?,
        None => PipelineParams::em_start(),
    };
    let root = emseg::volume_path(&args.volume);
    let pyramid = OmeVolumePyramid::open(&root, args.channel, args.time)?;
    let crop = args.crop_start.zip(args.crop_shape);
    let source = match crop {
        Some((start, shape)) => pyramid.attached_level(0)?.window(start, shape),
        None => pyramid.attached_level(0)?,
    };
    fs::create_dir_all(&args.out).map_err(Error::backend)?;
    let work = args.work.clone().unwrap_or_else(|| args.out.join("work"));
    let options = FullOptions {
        block: args.block,
        workers: args.workers,
        exact_max_bbox: args.exact_max_bbox,
        watershed_block: args.watershed_block,
        ..FullOptions::default()
    };
    fs::write(
        args.out.join("params.json"),
        serde_json::to_string_pretty(&params).map_err(Error::backend)?,
    )
    .map_err(Error::backend)?;
    let output = run_full(&source, &params, &options, &work)?;
    println!(
        "volume={:?} sheet_scale={:.5} max_distance={:.3} rag_nodes={} rag_edges={} clusters={}",
        output.volume,
        output.sheet_scale,
        output.max_distance,
        output.rag_nodes,
        output.rag_edges,
        output.clusters
    );
    let mut report = String::new();
    for (stage, seconds) in &output.timings {
        report.push_str(&format!("{stage}\t{seconds:.2}\n"));
    }
    print!("{report}");
    fs::write(args.out.join("timings.tsv"), &report).map_err(Error::backend)?;

    if crop.is_some() {
        if args.validate {
            validate(&source, &params, &output)?;
        }
    } else {
        let target = if args.in_place {
            pyramid
        } else {
            let input = pyramid.image_root();
            let root = mirror_image(input, &args.out.join(image_name(input)))?;
            OmeVolumePyramid::open(&root, args.channel, args.time)?
        };
        write_layer(&target, &output.labels, &args.layer, &args, &work)?;
        write_supervoxels(&target, &output, &args, &work)?;
    }
    if !args.keep_work {
        fs::remove_dir_all(&work).map_err(Error::backend)?;
    }
    println!("elapsed_seconds={:.1}", started.elapsed().as_secs_f64());
    Ok(())
}

/// The label layer, next to an image: a pyramid of nearest-neighbour levels
/// matching the image's, with OME label metadata (as the
/// classical-3d-centers example writes it).
fn write_layer(
    target: &OmeVolumePyramid,
    labels: &Path,
    name: &str,
    args: &Args,
    work: &Path,
) -> Result<()> {
    let clock = Instant::now();
    let level0 = emseg::full::cast_labels_u64(labels, work, args.block, args.workers)?;
    publish_label(
        target,
        LabelPublication {
            name,
            level0: &level0,
            image_label: None,
            table: None,
            replace: args.overwrite,
            pyramid_blocks: vec![args.block],
        },
        args.workers,
    )?;
    println!(
        "label_layer={} pyramid_seconds={:.1}",
        target.image_root().join("labels").join(name).display(),
        clock.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `labels/<layer>-supervoxels`: the supervoxels the segmentation was built
/// from, with the editable supervoxel -> segment map (`ngff-label-map`; its
/// segment ids are the ids of `labels/<layer>`) and the region graph a split
/// cuts (`region-graph.bin`, blockflow `Rag::to_bytes`). Together they are
/// what proofreading edits instead of voxels.
fn write_supervoxels(
    target: &OmeVolumePyramid,
    output: &emseg::full::FullOutput,
    args: &Args,
    work: &Path,
) -> Result<()> {
    let (Some((fragments, segments)), Some(graph)) = (&output.partition, &output.region_graph)
    else {
        return Ok(());
    };
    let name = format!("{}-supervoxels", args.layer);
    write_layer(target, &output.supervoxels, &name, args, work)?;
    let dir = target.image_root().join("labels").join(&name);
    let map = ngff_label_map::SegmentMap::from_pairs(
        fragments
            .iter()
            .zip(segments)
            .map(|(&f, &s)| (u64::from(f), u64::from(s))),
    )
    .map_err(|e| Error::invalid(format!("segment map: {e}")))?;
    ngff_label_map::store::create_for_label(&dir, &map)
        .map_err(|e| Error::invalid(format!("segment map: {e}")))?;
    fs::copy(graph, dir.join("region-graph.bin")).map_err(Error::backend)?;
    let meta_path = dir.join("zarr.json");
    let mut meta: serde_json::Value =
        serde_json::from_slice(&fs::read(&meta_path).map_err(Error::backend)?)
            .map_err(Error::backend)?;
    meta["attributes"]["region_graph"] = serde_json::json!({
        "version": 1,
        "path": "region-graph.bin",
        "format": "blockflow-rag",
        "value": "boundary probability",
    });
    fs::write(
        &meta_path,
        serde_json::to_vec_pretty(&meta).map_err(Error::backend)?,
    )
    .map_err(Error::backend)?;
    println!(
        "supervoxels={} fragments={} segment_map+region_graph",
        dir.display(),
        fragments.len()
    );
    Ok(())
}

fn image_name(root: &Path) -> String {
    root.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "image.ome.zarr".into())
}

/// An OME-Zarr image root under `target` whose levels are symlinks to the
/// source's, so the label layer can be written next to the image without
/// writing into the source.
fn mirror_image(source: &Path, target: &Path) -> Result<PathBuf> {
    let source = fs::canonicalize(source).map_err(Error::backend)?;
    fs::create_dir_all(target).map_err(Error::backend)?;
    if source == fs::canonicalize(target).map_err(Error::backend)? {
        return Err(Error::invalid(
            "the mirror would overwrite the input image; use --in-place or another --out",
        ));
    }
    for entry in fs::read_dir(source).map_err(Error::backend)? {
        let entry = entry.map_err(Error::backend)?;
        let name = entry.file_name();
        if name == "labels" {
            continue;
        }
        let to = target.join(&name);
        if to.exists() || to.symlink_metadata().is_ok() {
            continue;
        }
        if name == "zarr.json" {
            fs::copy(entry.path(), &to).map_err(Error::backend)?;
        } else {
            std::os::unix::fs::symlink(entry.path(), &to).map_err(Error::backend)?;
        }
    }
    Ok(target.to_path_buf())
}

fn voi(truth: ArrayView3<'_, u32>, produced: ArrayView3<'_, u32>) -> Result<String> {
    let s = score_segmentation(
        truth,
        produced,
        &SegmentationOptions {
            contingency: ContingencyOptions {
                ignore_truth_zero: false,
                produced_zero: ProducedZero::Object,
            },
            min_overlap_voxels: 50,
            min_overlap_fraction: 0.2,
            boundary_tolerance: None,
        },
    )?;
    let same = truth
        .iter()
        .zip(produced.iter())
        .filter(|(a, b)| a == b)
        .count();
    Ok(format!(
        "voi_split={:.4} voi_merge={:.4} arand={:.4} splits={} merges={} identical_voxels={:.4} objects_mem={} objects_full={}",
        s.voi.split,
        s.voi.merge,
        s.rand.error,
        s.edits.splits,
        s.edits.merges,
        same as f64 / truth.len() as f64,
        distinct(truth),
        distinct(produced)
    ))
}

fn distinct(a: ArrayView3<'_, u32>) -> usize {
    a.iter().collect::<std::collections::HashSet<_>>().len()
}

fn validate(
    source: &AttachedImage,
    params: &PipelineParams,
    output: &emseg::full::FullOutput,
) -> Result<()> {
    let raw = source.read()?;
    let clock = Instant::now();
    let memory = run_pipeline(raw.view::<u16>()?, params)?;
    println!("in_memory_seconds={:.1}", clock.elapsed().as_secs_f64());
    let read = |dir: &Path| -> Result<Array3<u32>> { emseg::io::read_array::<u32>(dir) };
    let membrane = emseg::io::read_array::<f64>(&output.membrane)?;
    let max_diff = membrane
        .iter()
        .zip(memory.membrane.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("membrane max_abs_diff={max_diff:.3e}");
    let supervoxels = read(&output.supervoxels)?;
    println!(
        "supervoxels {}",
        voi(memory.supervoxels.view(), supervoxels.view())?
    );
    if let (Some(dir), Some(mem)) = (&output.agglomerated, &memory.agglomerated) {
        println!("agglomerated {}", voi(mem.view(), read(dir)?.view())?);
    }
    println!(
        "labels {}",
        voi(memory.labels.view(), read(&output.labels)?.view())?
    );
    Ok(())
}
