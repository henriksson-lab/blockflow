use std::path::PathBuf;
use std::time::Instant;

use blockflow::{Error, Result, Voxels};
use clap::{Parser, Subcommand};
use emseg::baseline::{run_baseline, BaselineParams};
use emseg::io::{write_multiscale, Crop, EmVolume};
use emseg::pipeline::{run_pipeline, PipelineOutput, PipelineParams};
use emseg::qc;

#[derive(Debug, Parser)]
#[command(about = "EM dense cell segmentation on blockflow")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, clap::Args)]
struct CropArgs {
    /// Volume short name (8847, RE, apical) or OME-Zarr path.
    #[arg(long)]
    volume: String,
    #[arg(long, default_value_t = 0)]
    level: usize,
    /// Level-0 crop start z,y,x.
    #[arg(long, value_delimiter = ',', required = true)]
    start: Vec<usize>,
    /// Level-0 crop shape z,y,x.
    #[arg(long, value_delimiter = ',', required = true)]
    shape: Vec<usize>,
    /// Output directory.
    #[arg(long)]
    out: PathBuf,
}

impl CropArgs {
    fn crop(&self) -> Crop {
        Crop::new(
            self.start.clone().try_into().expect("z,y,x"),
            self.shape.clone().try_into().expect("z,y,x"),
        )
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Read a crop, write it as Zarr plus a QC sheet.
    CropQc(CropArgs),
    /// Run the classical baseline on a crop.
    Baseline {
        #[command(flatten)]
        crop: CropArgs,
        /// JSON file with BaselineParams; defaults to BaselineParams::em_start.
        #[arg(long)]
        params: Option<PathBuf>,
    },
    /// Over-segment with the baseline, then agglomerate on the region graph.
    Segment {
        #[command(flatten)]
        crop: CropArgs,
        /// JSON with {"baseline": BaselineParams, "agglo": AggloParams}.
        #[arg(long)]
        params: Option<PathBuf>,
    },
    /// Generate a synthetic volume with exact ground truth.
    Synth {
        #[arg(long, default_value = "neuropil")]
        preset: String,
        #[arg(long, value_delimiter = ',', default_value = "64,256,256")]
        shape: Vec<usize>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run the pipeline on synthetic volumes and score every stage.
    EvalSynth {
        #[arg(long, default_value = "neuropil")]
        preset: String,
        #[arg(long, value_delimiter = ',', default_value = "64,256,256")]
        shape: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_value = "1")]
        seeds: Vec<u64>,
        #[arg(long)]
        params: Option<PathBuf>,
        /// Directory for QC images of the first seed.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Grid over parameter overrides on synthetic volumes. Each `--set` is
    /// `json/pointer=v1|v2|...` (values as JSON); the grid is their product.
    Sweep {
        #[arg(long, default_value = "neuropil")]
        preset: String,
        #[arg(long, value_delimiter = ',', default_value = "64,256,256")]
        shape: Vec<usize>,
        #[arg(long, value_delimiter = ',', default_value = "1")]
        seeds: Vec<u64>,
        #[arg(long)]
        params: Option<PathBuf>,
        #[arg(long = "set")]
        sets: Vec<String>,
        /// Use these raw.zarr + truth.zarr directories instead of synthetic
        /// volumes (no skeleton scores).
        #[arg(long, value_delimiter = ',')]
        dirs: Vec<PathBuf>,
        /// Which stage to score: supervoxels, agglomerated, final, or
        /// `baseline` (then `--params`/`--set` address BaselineParams).
        #[arg(long, default_value = "final")]
        stage: String,
    },
    /// Train the membrane pixel forest on synthetic volumes.
    TrainForest {
        #[arg(long, value_delimiter = ',', default_value = "neuropil,fibres")]
        presets: Vec<String>,
        #[arg(long, value_delimiter = ',', default_value = "101,102")]
        seeds: Vec<u64>,
        #[arg(long, value_delimiter = ',', default_value = "64,256,256")]
        shape: Vec<usize>,
        /// Pipeline params whose `preprocess` section is applied first.
        #[arg(long)]
        params: Option<PathBuf>,
        /// Train on raw.zarr + truth.zarr directories instead of synthetic.
        #[arg(long, value_delimiter = ',')]
        dirs: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Train the RAG edge forest on synthetic volumes (stops the pipeline at
    /// the supervoxels and learns which edges join one true cell).
    TrainEdges {
        #[arg(long, value_delimiter = ',', default_value = "neuropil,fibres")]
        presets: Vec<String>,
        #[arg(long, value_delimiter = ',', default_value = "201,202,203")]
        seeds: Vec<u64>,
        #[arg(long, value_delimiter = ',', default_value = "64,256,256")]
        shape: Vec<usize>,
        #[arg(long)]
        params: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        trees: usize,
        /// Train on raw.zarr + truth.zarr directories instead of synthetic.
        #[arg(long, value_delimiter = ',')]
        dirs: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run the pipeline (and the classical baseline) on directories holding
    /// raw.zarr + truth.zarr (e.g. out/public/*) and score every stage.
    EvalDir {
        #[arg(long, value_delimiter = ',')]
        dirs: Vec<PathBuf>,
        #[arg(long)]
        params: Option<PathBuf>,
        #[arg(long)]
        baseline_params: Option<PathBuf>,
        /// Write QC sheets and labels into <dir>/result-<tag>.
        #[arg(long)]
        tag: Option<String>,
    },
    /// Print the default PipelineParams (or BaselineParams) as JSON.
    Defaults {
        #[arg(long)]
        baseline: bool,
    },
    /// QC sheet of a crop of a stored label layer over the raw volume.
    QcLabels {
        #[command(flatten)]
        crop: CropArgs,
        /// Label array directory (level 0), e.g. .../labels/<layer>/0.
        #[arg(long)]
        labels: PathBuf,
    },
    /// Score a produced label image against a truth label image (both Zarr).
    Score {
        #[arg(long)]
        truth: PathBuf,
        #[arg(long)]
        produced: PathBuf,
        /// Ignore voxels where truth is 0 (unannotated).
        #[arg(long, default_value_t = true)]
        ignore_truth_zero: bool,
        #[arg(long, default_value_t = 20)]
        min_overlap_voxels: u64,
        #[arg(long)]
        boundary_tolerance: Option<f64>,
        /// Skeleton CSV (skeleton_id,z,y,x) for skeleton recall / ERL.
        #[arg(long)]
        skeletons: Option<PathBuf>,
        /// Voxel spacing z,y,x for skeleton lengths.
        #[arg(long, value_delimiter = ',', default_value = "1.5,1,1")]
        spacing: Vec<f64>,
    },
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn read_crop(args: &CropArgs) -> Result<ndarray::Array3<u16>> {
    let volume = EmVolume::open(emseg::volume_path(&args.volume))?;
    let crop = args.crop().at_level(volume.factor(args.level));
    volume.read_u16(args.level, Some(crop))
}

fn run() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("build with --release"));
    }
    match Args::parse().command {
        Command::CropQc(args) => {
            let started = Instant::now();
            let raw = read_crop(&args)?;
            std::fs::create_dir_all(&args.out).map_err(Error::backend)?;
            write_multiscale(&args.out.join("raw.zarr"), &Voxels::from(raw.clone()), 1)?;
            let values = raw.mapv(f64::from);
            let p = emseg::sample::masked_percentiles(
                values.view(),
                emseg::baseline::valid_mask(raw.view()).view(),
                &[0.5, 99.5],
            )?;
            qc::save(
                &qc::sheet(values.view(), None, 2, (p[0], p[1])),
                &args.out.join("raw.png"),
            )?;
            println!(
                "shape={:?} elapsed_seconds={:.2}",
                raw.shape(),
                started.elapsed().as_secs_f64()
            );
        }
        Command::Baseline { crop, params } => {
            let params: BaselineParams = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => BaselineParams::em_start(),
            };
            let raw = read_crop(&crop)?;
            let started = Instant::now();
            let output = run_baseline(raw.view(), &params)?;
            let elapsed = started.elapsed().as_secs_f64();
            let objects = output.labels.iter().copied().max().unwrap_or(0);
            std::fs::create_dir_all(&crop.out).map_err(Error::backend)?;
            write_multiscale(
                &crop.out.join("labels.zarr"),
                &Voxels::from(output.labels.clone()),
                1,
            )?;
            write_multiscale(
                &crop.out.join("membrane.zarr"),
                &Voxels::from(output.membrane.mapv(|v| v as f32)),
                1,
            )?;
            let values = raw.mapv(f64::from);
            let p = emseg::sample::masked_percentiles(
                values.view(),
                emseg::baseline::valid_mask(raw.view()).view(),
                &[0.5, 99.5],
            )?;
            qc::save(
                &qc::sheet(values.view(), Some(output.labels.view()), 2, (p[0], p[1])),
                &crop.out.join("baseline.png"),
            )?;
            qc::save(
                &qc::sheet(output.membrane.view(), None, 2, (0.0, 1.0)),
                &crop.out.join("membrane.png"),
            )?;
            std::fs::write(
                crop.out.join("baseline_params.json"),
                serde_json::to_string_pretty(&params).map_err(Error::backend)?,
            )
            .map_err(Error::backend)?;
            println!("objects={objects} elapsed_seconds={elapsed:.2}");
        }
        Command::Segment { crop, params } => {
            let params: PipelineParams = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => PipelineParams::em_start(),
            };
            let raw = read_crop(&crop)?;
            let out = run_pipeline(raw.view(), &params)?;
            write_segment_outputs(&crop.out, &out, &params)?;
        }
        Command::Synth {
            preset,
            shape,
            seed,
            out,
        } => {
            let preset: emseg::synth::Preset = preset.parse()?;
            let shape: [usize; 3] = shape
                .try_into()
                .map_err(|_| Error::invalid("shape z,y,x"))?;
            let started = Instant::now();
            let volume = emseg::synth::generate(preset, shape, seed, true)?;
            std::fs::create_dir_all(&out).map_err(Error::backend)?;
            write_multiscale(&out.join("raw.zarr"), &Voxels::from(volume.raw.clone()), 1)?;
            write_multiscale(
                &out.join("truth.zarr"),
                &Voxels::from(volume.truth.labels.clone()),
                1,
            )?;
            std::fs::write(
                out.join("skeletons.json"),
                emseg::synth::skeletons_to_json(&emseg::synth::metric_skeletons(&volume.truth)),
            )
            .map_err(Error::backend)?;
            let values = volume.raw.mapv(f64::from);
            let p = emseg::sample::masked_percentiles(
                values.view(),
                emseg::baseline::valid_mask(volume.raw.view()).view(),
                &[0.5, 99.5],
            )?;
            qc::save(
                &qc::sheet(values.view(), None, 2, (p[0], p[1])),
                &out.join("raw.png"),
            )?;
            qc::save(
                &qc::sheet(
                    values.view(),
                    Some(volume.truth.labels.view()),
                    2,
                    (p[0], p[1]),
                ),
                &out.join("truth.png"),
            )?;
            println!(
                "labels={} skeletons={} elapsed_seconds={:.1}",
                volume.truth.label_count(),
                volume.truth.skeletons.len(),
                started.elapsed().as_secs_f64()
            );
        }
        Command::EvalSynth {
            preset,
            shape,
            seeds,
            params,
            out,
        } => {
            let preset: emseg::synth::Preset = preset.parse()?;
            let shape: [usize; 3] = shape
                .try_into()
                .map_err(|_| Error::invalid("shape z,y,x"))?;
            let params: PipelineParams = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => PipelineParams::em_start(),
            };
            for (i, &seed) in seeds.iter().enumerate() {
                let volume = emseg::synth::generate(preset, shape, seed, false)?;
                let result = run_pipeline(volume.raw.view(), &params)?;
                let skeletons = emseg::synth::metric_skeletons(&volume.truth);
                let mut stages = vec![
                    ("truth", &volume.truth.labels),
                    ("supervoxels", &result.supervoxels),
                ];
                if let Some(a) = &result.agglomerated {
                    stages.push(("agglomerated", a));
                }
                stages.push(("final", &result.labels));
                for (name, labels) in stages {
                    let line = emseg::eval::score_line(
                        volume.truth.labels.view(),
                        labels.view(),
                        &skeletons,
                    )?;
                    println!("seed={seed} stage={name} {line}");
                }
                if i == 0 {
                    if let Some(dir) = &out {
                        write_segment_outputs(dir, &result, &params)?;
                        qc::save(
                            &qc::sheet(
                                result.values.view(),
                                Some(volume.truth.labels.view()),
                                2,
                                (0.0, 1.0),
                            ),
                            &dir.join("truth.png"),
                        )?;
                        write_multiscale(
                            &dir.join("truth.zarr"),
                            &Voxels::from(volume.truth.labels.clone()),
                            1,
                        )?;
                        std::fs::write(
                            dir.join("skeletons.json"),
                            emseg::synth::skeletons_to_json(&skeletons),
                        )
                        .map_err(Error::backend)?;
                    }
                }
            }
        }
        Command::Sweep {
            preset,
            shape,
            seeds,
            params,
            sets,
            stage,
            dirs,
        } => {
            let preset: emseg::synth::Preset = preset.parse()?;
            let shape: [usize; 3] = shape
                .try_into()
                .map_err(|_| Error::invalid("shape z,y,x"))?;
            let base: serde_json::Value = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None if stage == "baseline" => {
                    serde_json::to_value(BaselineParams::em_start()).map_err(Error::backend)?
                }
                None => serde_json::to_value(PipelineParams::em_start()).map_err(Error::backend)?,
            };
            let axes: Vec<(String, Vec<serde_json::Value>)> = sets
                .iter()
                .map(|set| {
                    let (pointer, values) = set
                        .split_once('=')
                        .ok_or_else(|| Error::invalid("--set pointer=v1|v2"))?;
                    let values = values
                        .split('|')
                        .map(|v| serde_json::from_str(v).map_err(Error::backend))
                        .collect::<Result<Vec<_>>>()?;
                    Ok((pointer.to_string(), values))
                })
                .collect::<Result<_>>()?;
            // (name, raw, truth, skeletons)
            let mut volumes: Vec<(
                String,
                ndarray::Array3<u16>,
                ndarray::Array3<u32>,
                Option<blockflow::segmentation_metrics::Skeletons>,
            )> = Vec::new();
            if dirs.is_empty() {
                for &seed in &seeds {
                    let v = emseg::synth::generate(preset, shape, seed, false)?;
                    let skeletons = emseg::synth::metric_skeletons(&v.truth);
                    volumes.push((
                        format!("seed={seed}"),
                        v.raw,
                        v.truth.labels,
                        Some(skeletons),
                    ));
                }
            } else {
                for dir in &dirs {
                    let raw = emseg::io::read_array::<u16>(&dir.join("raw.zarr"))?;
                    let truth = emseg::io::read_array::<u32>(&dir.join("truth.zarr"))?;
                    let name = dir
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("?")
                        .to_string();
                    volumes.push((name, raw, truth, None));
                }
            }
            let line_for = |truth: &ndarray::Array3<u32>,
                            labels: &ndarray::Array3<u32>,
                            skeletons: &Option<blockflow::segmentation_metrics::Skeletons>|
             -> Result<String> {
                match skeletons {
                    Some(sk) => emseg::eval::score_line(truth.view(), labels.view(), sk),
                    None => Ok(emseg::eval::summary(&emseg::eval::score(
                        truth.view(),
                        labels.view(),
                        None,
                    )?)),
                }
            };
            let combinations: usize = axes.iter().map(|(_, v)| v.len()).product();
            for index in 0..combinations {
                let mut value = base.clone();
                let mut rest = index;
                let mut label = Vec::new();
                for (pointer, values) in &axes {
                    let choice = &values[rest % values.len()];
                    rest /= values.len();
                    *value
                        .pointer_mut(pointer)
                        .ok_or_else(|| Error::invalid(format!("no {pointer}")))? = choice.clone();
                    label.push(format!("{pointer}={choice}"));
                }
                if stage == "baseline" {
                    let params: BaselineParams =
                        serde_json::from_value(value).map_err(Error::backend)?;
                    for (name, raw, truth, skeletons) in &volumes {
                        let result = run_baseline(raw.view(), &params)?;
                        let line = line_for(truth, &result.labels, skeletons)?;
                        println!("{} {name} {line}", label.join(" "));
                    }
                    continue;
                }
                let params: PipelineParams =
                    serde_json::from_value(value).map_err(Error::backend)?;
                for (name, raw, truth, skeletons) in &volumes {
                    let result = run_pipeline(raw.view(), &params)?;
                    let labels = match stage.as_str() {
                        "supervoxels" => &result.supervoxels,
                        "agglomerated" => result.agglomerated.as_ref().unwrap_or(&result.labels),
                        _ => &result.labels,
                    };
                    let line = line_for(truth, labels, skeletons)?;
                    println!("{} {name} {line}", label.join(" "));
                }
            }
        }
        Command::TrainForest {
            presets,
            seeds,
            shape,
            params,
            dirs,
            out,
        } => {
            let shape: [usize; 3] = shape
                .try_into()
                .map_err(|_| Error::invalid("shape z,y,x"))?;
            let params: PipelineParams = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => PipelineParams::em_start(),
            };
            let started = Instant::now();
            let mut volumes = Vec::new();
            for (raw, truth) in training_volumes(&presets, &seeds, shape, &dirs)? {
                let mut pre = params.preprocess.clone();
                pre.align_max_shift = None;
                let (values, _) = emseg::membrane::preprocess(raw.view(), &pre)?;
                volumes.push((values, truth));
            }
            let mut training = emseg::pixel_rf::ForestTraining::em_start();
            training.zero_is_unlabelled = !dirs.is_empty();
            let forest = emseg::pixel_rf::train(&volumes, &training)?;
            emseg::pixel_rf::save(&out, &forest, &training)?;
            println!(
                "trees={} depth={} elapsed_seconds={:.1}",
                forest.trees(),
                forest.depth(),
                started.elapsed().as_secs_f64()
            );
        }
        Command::TrainEdges {
            presets,
            seeds,
            shape,
            params,
            trees,
            dirs,
            out,
        } => {
            let shape: [usize; 3] = shape
                .try_into()
                .map_err(|_| Error::invalid("shape z,y,x"))?;
            let mut params: PipelineParams = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => PipelineParams::em_start(),
            };
            let agglo = params
                .agglo
                .take()
                .unwrap_or_else(emseg::agglo::AggloParams::em_start);
            params.refine = None;
            let started = Instant::now();
            let (mut features, mut labels) = (Vec::new(), Vec::new());
            for (raw, truth) in training_volumes(&presets, &seeds, shape, &dirs)? {
                let result = run_pipeline(raw.view(), &params)?;
                let rag = emseg::agglo::build_rag(
                    result.supervoxels.view(),
                    result.membrane.view(),
                    Some(result.values.view()),
                    &agglo,
                    agglo.bins,
                )?;
                emseg::edge_rf::training_rows(
                    &rag,
                    result.supervoxels.view(),
                    truth.view(),
                    &mut features,
                    &mut labels,
                    !dirs.is_empty(),
                )?;
            }
            let positives = labels.iter().filter(|&&l| l == 1).count();
            let rows = labels.len();
            let forest = emseg::edge_rf::train(features, labels, trees, 11)?;
            emseg::edge_rf::save(&out, &forest)?;
            println!(
                "rows={rows} same_cell={positives} trees={} elapsed_seconds={:.1}",
                forest.trees(),
                started.elapsed().as_secs_f64()
            );
        }
        Command::EvalDir {
            dirs,
            params,
            baseline_params,
            tag,
        } => {
            let params: PipelineParams = match params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => PipelineParams::em_start(),
            };
            let baseline: BaselineParams = match baseline_params {
                Some(path) => {
                    serde_json::from_str(&std::fs::read_to_string(path).map_err(Error::backend)?)
                        .map_err(Error::backend)?
                }
                None => BaselineParams::em_start(),
            };
            for dir in &dirs {
                let raw = emseg::io::read_array::<u16>(&dir.join("raw.zarr"))?;
                let truth = emseg::io::read_array::<u32>(&dir.join("truth.zarr"))?;
                let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("?");
                let base = run_baseline(raw.view(), &baseline)?;
                let s = emseg::eval::score(truth.view(), base.labels.view(), None)?;
                println!("{name} stage=baseline {}", emseg::eval::summary(&s));
                let result = run_pipeline(raw.view(), &params)?;
                let mut stages = vec![("supervoxels", &result.supervoxels)];
                if let Some(a) = &result.agglomerated {
                    stages.push(("agglomerated", a));
                }
                stages.push(("final", &result.labels));
                for (stage, labels) in stages {
                    let s = emseg::eval::score(truth.view(), labels.view(), None)?;
                    println!("{name} stage={stage} {}", emseg::eval::summary(&s));
                }
                if let Some(tag) = &tag {
                    let out = dir.join(format!("result-{tag}"));
                    write_segment_outputs(&out, &result, &params)?;
                    qc::save(
                        &qc::sheet(result.values.view(), Some(truth.view()), 2, (0.0, 1.0)),
                        &out.join("truth.png"),
                    )?;
                }
            }
        }
        Command::Defaults { baseline } => {
            let value = if baseline {
                serde_json::to_string_pretty(&BaselineParams::em_start())
            } else {
                serde_json::to_string_pretty(&PipelineParams::em_start())
            };
            println!("{}", value.map_err(Error::backend)?);
        }
        Command::QcLabels { crop, labels } => {
            let raw = read_crop(&crop)?;
            let c = crop.crop();
            let work = crop.out.join(".qc-work");
            if work.exists() {
                std::fs::remove_dir_all(&work).map_err(Error::backend)?;
            }
            let env = blockflow::ZarrEnvironment::attach(
                &work,
                &[blockflow::AttachedImage::at(&labels).window(c.start, c.shape)],
            )?;
            let voxels = env.image(0)?;
            let ids: ndarray::Array3<u32> = match voxels.dtype() {
                blockflow::Dtype::U64 => voxels.view::<u64>()?.mapv(|v| v as u32),
                _ => voxels.view::<u32>()?.to_owned(),
            };
            drop(env);
            std::fs::remove_dir_all(&work).map_err(Error::backend)?;
            let values = raw.mapv(f64::from);
            let p = emseg::sample::masked_percentiles(
                values.view(),
                emseg::baseline::valid_mask(raw.view()).view(),
                &[0.5, 99.5],
            )?;
            qc::save(
                &qc::sheet(values.view(), Some(ids.view()), 2, (p[0], p[1])),
                &crop.out.join("labels.png"),
            )?;
            let zeros = ids.iter().filter(|&&v| v == 0).count();
            println!(
                "objects_in_crop={} zero_fraction={:.4}",
                ids.iter().collect::<std::collections::HashSet<_>>().len(),
                zeros as f64 / ids.len() as f64
            );
        }
        Command::Score {
            truth,
            produced,
            ignore_truth_zero,
            min_overlap_voxels,
            boundary_tolerance,
            skeletons,
            spacing,
        } => score(
            &truth,
            &produced,
            ignore_truth_zero,
            min_overlap_voxels,
            boundary_tolerance,
            skeletons.as_deref(),
            spacing
                .try_into()
                .map_err(|_| Error::invalid("--spacing needs z,y,x"))?,
        )?,
    }
    Ok(())
}

fn score(
    truth: &std::path::Path,
    produced: &std::path::Path,
    ignore_truth_zero: bool,
    min_overlap_voxels: u64,
    boundary_tolerance: Option<f64>,
    skeletons: Option<&std::path::Path>,
    spacing: [f64; 3],
) -> Result<()> {
    use blockflow::segmentation_metrics::{
        score_segmentation, ContingencyOptions, ProducedZero, SegmentationOptions,
    };
    let truth = emseg::io::read_array::<u32>(truth)?;
    let produced = emseg::io::read_array::<u32>(produced)?;
    let scores = score_segmentation(
        truth.view(),
        produced.view(),
        &SegmentationOptions {
            contingency: ContingencyOptions {
                ignore_truth_zero,
                produced_zero: ProducedZero::Singletons,
            },
            min_overlap_voxels,
            min_overlap_fraction: 0.2,
            boundary_tolerance,
        },
    )?;
    println!("{scores}");
    if let Some(path) = skeletons {
        let skeletons = emseg::io::read_skeleton_csv(path)?;
        let s =
            blockflow::segmentation_metrics::score_skeletons(&skeletons, produced.view(), spacing)?;
        println!(
            "skeletons: recall {:.4} | ERL {:.1} / {:.1} (NERL {:.4}) | {} mergers, {} split edges",
            s.recall,
            s.erl,
            s.max_erl,
            s.nerl,
            s.merger_labels.len(),
            s.split_edges
        );
    }
    Ok(())
}

fn write_segment_outputs(
    dir: &std::path::Path,
    out: &PipelineOutput,
    params: &PipelineParams,
) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(Error::backend)?;
    write_multiscale(
        &dir.join("labels.zarr"),
        &Voxels::from(out.labels.clone()),
        1,
    )?;
    write_multiscale(
        &dir.join("supervoxels.zarr"),
        &Voxels::from(out.supervoxels.clone()),
        1,
    )?;
    if let Some(agglomerated) = &out.agglomerated {
        write_multiscale(
            &dir.join("agglomerated.zarr"),
            &Voxels::from(agglomerated.clone()),
            1,
        )?;
    }
    write_multiscale(
        &dir.join("membrane.zarr"),
        &Voxels::from(out.membrane.mapv(|v| v as f32)),
        1,
    )?;
    qc::save(
        &qc::sheet(out.values.view(), Some(out.labels.view()), 2, (0.0, 1.0)),
        &dir.join("segment.png"),
    )?;
    qc::save(
        &qc::sheet(out.membrane.view(), None, 2, (0.0, 1.0)),
        &dir.join("membrane.png"),
    )?;
    qc::save(
        &qc::sheet(
            out.values.view(),
            Some(out.supervoxels.view()),
            2,
            (0.0, 1.0),
        ),
        &dir.join("supervoxels.png"),
    )?;
    if let Some(agglomerated) = &out.agglomerated {
        qc::save(
            &qc::sheet(out.values.view(), Some(agglomerated.view()), 2, (0.0, 1.0)),
            &dir.join("agglomerated.png"),
        )?;
    }
    std::fs::write(
        dir.join("params.json"),
        serde_json::to_string_pretty(params).map_err(Error::backend)?,
    )
    .map_err(Error::backend)?;
    let count = |a: &ndarray::Array3<u32>| a.iter().copied().max().unwrap_or(0);
    let timings: Vec<String> = out
        .timings
        .iter()
        .map(|(k, t)| format!("{k}={t:.1}s"))
        .collect();
    println!(
        "supervoxels={} agglomerated={} labels={} {}",
        count(&out.supervoxels),
        out.agglomerated.as_ref().map(count).unwrap_or(0),
        count(&out.labels),
        timings.join(" ")
    );
    Ok(())
}

/// Synthetic volumes, or raw.zarr + truth.zarr directories when `dirs` is
/// non-empty.
fn training_volumes(
    presets: &[String],
    seeds: &[u64],
    shape: [usize; 3],
    dirs: &[PathBuf],
) -> Result<Vec<(ndarray::Array3<u16>, ndarray::Array3<u32>)>> {
    let mut out = Vec::new();
    if dirs.is_empty() {
        for preset in presets {
            let preset: emseg::synth::Preset = preset.parse()?;
            for &seed in seeds {
                let volume = emseg::synth::generate(preset, shape, seed, false)?;
                out.push((volume.raw, volume.truth.labels));
            }
        }
    } else {
        for dir in dirs {
            out.push((
                emseg::io::read_array::<u16>(&dir.join("raw.zarr"))?,
                emseg::io::read_array::<u32>(&dir.join("truth.zarr"))?,
            ));
        }
    }
    Ok(out)
}
