//! Class-wise standalone image distillation, following pinned optimize_image.py.
//! Real features remain in device memory; this is not a Blockflow integration.
use crate::{
    amp::GradScaler,
    augmentation::{self, AugmentationOptions},
    checkpoint,
    dataset::ImageFolder,
    drifting::{self, Feature, Features},
    extractors::{EncoderManifest, FeatureExtractor, ResNet18Extractor, TorchScriptExtractor},
    initialization::{self, RdedOptions},
    inputs::{PatchFolder, TrainingImages},
    native,
    pixels::PixelParameterization,
    pyramid::{ImagePyramid, InitMode, PyramidConfig, SyntheticImages},
    UPSTREAM_COMMIT,
};
use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use tch::{autocast, no_grad, Cuda, Device, Kind, Tensor};

#[derive(Clone, Copy, Debug, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum EncoderKind {
    NativeResnet18,
    Torchscript,
}
#[derive(Clone, Copy, Debug, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Parameterization {
    Pyramid,
    Pixel,
}
#[derive(Clone, Copy, Debug, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Initialization {
    Noise,
    Rded,
}
#[derive(Clone, Copy, Debug, Serialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum InputFormat {
    ImageFolder,
    Patches,
    Blockflow,
}
#[derive(Clone, Debug, Args, Serialize)]
pub struct TrainArgs {
    /// image-folder: ordinary photos; patches: exported float dataset; blockflow: live OME-Zarr spec.
    #[arg(long, value_enum, default_value = "image-folder")]
    pub input_format: InputFormat,
    #[arg(long)]
    pub data_dir: PathBuf,
    #[arg(long)]
    pub out_dir: PathBuf,
    #[arg(long, value_enum, default_value = "native-resnet18")]
    pub encoder: EncoderKind,
    #[arg(long)]
    pub encoder_artifact: PathBuf,
    /// Defaults to the artifact path with `.json` appended.
    #[arg(long)]
    pub encoder_manifest: Option<PathBuf>,
    /// Sorted ImageFolder class indices. Omit to process every class.
    #[arg(long, value_delimiter = ',', num_args = 1..)]
    pub classes: Vec<usize>,
    #[arg(long, default_value_t = 10)]
    pub num_images: i64,
    #[arg(long, default_value_t = 10000)]
    pub steps: u64,
    #[arg(long, default_value_t = 0.001)]
    pub lr: f64,
    #[arg(long, value_delimiter = ',', num_args = 1.., default_value = "0.5")]
    pub temps: Vec<f64>,
    #[arg(long, default_value_t = 10)]
    pub augs_per_batch: i64,
    #[arg(long, default_value = "standard")]
    pub aug_syn: String,
    #[arg(long, default_value_t = 0.1)]
    pub noise_std: f64,
    #[arg(long, default_value_t = 0.08)]
    pub min_crop: f64,
    #[arg(long, default_value_t = 1.)]
    pub max_crop: f64,
    #[arg(long, default_value_t = 0.75)]
    pub min_ratio: f64,
    #[arg(long, default_value_t = 4. / 3.)]
    pub max_ratio: f64,
    #[arg(long, default_value_t = 256)]
    pub res: i64,
    #[arg(long, default_value_t = 224)]
    pub crop_res: i64,
    #[arg(long, default_value_t = 256)]
    pub syn_res: i64,
    #[arg(long, default_value_t = 8)]
    pub start_res: i64,
    #[arg(long, value_enum, default_value = "pyramid")]
    pub parameterization: Parameterization,
    #[arg(long, value_enum, default_value = "noise")]
    pub init: Initialization,
    /// Native ResNet teacher safetensors. Defaults to a native feature encoder.
    /// Teacher output classes must follow the input dataset's sorted folders.
    #[arg(long)]
    pub rded_teacher_artifact: Option<PathBuf>,
    #[arg(long)]
    pub rded_teacher_manifest: Option<PathBuf>,
    #[arg(long, default_value_t = 300)]
    pub rded_mipc: i64,
    #[arg(long, default_value_t = 5)]
    pub rded_num_crop: i64,
    #[arg(long, default_value_t = 300)]
    pub rded_batch_size: i64,
    #[arg(long, default_value_t = 300)]
    pub init_fit_steps: usize,
    #[arg(long, default_value_t = 0.05)]
    pub init_fit_lr: f64,
    #[arg(long, default_value_t = 200)]
    pub extend_every: u64,
    /// Disable the fixed upstream color decorrelation matrix.
    #[arg(long)]
    pub no_decorrelate_color: bool,
    #[arg(long)]
    pub tileable: bool,
    /// Class index seeds each class unless an explicit seed is supplied.
    #[arg(long)]
    pub seed: Option<i64>,
    #[arg(long, default_value = "cpu")]
    pub device: String,
    /// CUDA fp16 autocast and dynamic loss scaling. Disabled by default.
    #[arg(long)]
    pub amp: bool,
    #[arg(long)]
    pub tf32: bool,
    #[arg(long, default_value_t = 100)]
    pub pos_batch: usize,
    #[arg(long, default_value_t = 100)]
    pub log_every: u64,
    #[arg(long, default_value_t = 1000)]
    pub checkpoint_every: u64,
    /// Restore image/Adam state. Sampling RNG continuity is not restored.
    #[arg(long)]
    pub resume: bool,
    /// Set LibTorch CPU threads; 0 keeps LibTorch's default.
    #[arg(long, default_value_t = 0)]
    pub threads: i32,
    /// Exclude this many initial steps from steady timing statistics.
    #[arg(long, default_value_t = 0)]
    pub benchmark_warmup: usize,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct ClassReport {
    pub class_index: usize,
    pub class_name: String,
    pub real_images: usize,
    pub cached_feature_bytes: usize,
    pub resumed_from_step: u64,
    pub completed_steps: u64,
    pub skipped_optimizer_steps: u64,
    pub last_loss: Option<f64>,
    pub feature_precompute_seconds: f64,
    pub initialization_seconds: f64,
    pub initialization_fit_mse: Option<f64>,
    pub optimization_seconds: f64,
    pub step_seconds: Vec<f64>,
    pub benchmark_warmup_steps: usize,
    pub steady_step_seconds: Option<f64>,
    pub output_seconds: f64,
    pub optimization_steps_per_second: Option<f64>,
    /// Peak during optimization, reset after real features and initialization.
    pub peak_cuda_memory: Option<native::GpuMemory>,
    #[serde(default)]
    pub feature_precompute_peak_cuda_memory: Option<native::GpuMemory>,
    pub rng_continuity_restored: bool,
}
#[derive(Debug, Serialize)]
pub struct TrainReport {
    pub arguments: TrainArgs,
    pub actual_cpu_threads: i32,
    pub torch_version: String,
    pub tf32: bool,
    pub upstream_commit: String,
    pub blockflow_build_revision: String,
    pub blockflow_build_dirty: bool,
    pub cpu_peak_rss_kib: Option<u64>,
    pub precision: String,
    pub device: String,
    pub encoder: EncoderManifest,
    pub classes: Vec<ClassReport>,
    pub total_seconds: f64,
}

pub fn parse_device(text: &str) -> Result<Device> {
    if text == "cpu" {
        return Ok(Device::Cpu);
    }
    let index = if text == "cuda" {
        0
    } else {
        text.strip_prefix("cuda:")
            .context("device must be cpu, cuda or cuda:N")?
            .parse::<usize>()
            .context("invalid CUDA device index")?
    };
    ensure!(
        Cuda::is_available() && index < Cuda::device_count() as usize,
        "requested CUDA device is unavailable"
    );
    Ok(Device::Cuda(index))
}
fn sync(device: Device) {
    if let Device::Cuda(index) = device {
        Cuda::synchronize(index as i64);
    }
}
fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let temporary = path.with_extension("json.tmp");
    fs::write(&temporary, serde_json::to_vec_pretty(value)?)?;
    fs::rename(temporary, path)?;
    Ok(())
}
fn cache_real(
    dataset: &dyn TrainingImages,
    class: usize,
    args: &TrainArgs,
    device: Device,
    encoder: &dyn FeatureExtractor,
) -> Result<Features> {
    let count = dataset.image_count(class)?;
    ensure!(count > 0, "class {class} contains no supported images");
    no_grad(|| -> Result<Features> {
        let mut groups: Vec<(String, Vec<Tensor>)> = Vec::new();
        for start in (0..count).step_by(args.pos_batch) {
            let batch = (start..(start + args.pos_batch).min(count))
                .map(|index| dataset.load_class_image(class, index, args.res))
                .collect::<Result<Vec<_>>>()?;
            let images = Tensor::stack(&batch, 0).to_device(device);
            let images = augmentation::center_crop(&images, args.crop_res)?;
            let features = autocast(args.amp, || encoder.extract(&images))?;
            if groups.is_empty() {
                groups = features
                    .iter()
                    .map(|f| (f.name.clone(), Vec::new()))
                    .collect();
            }
            ensure!(
                features.len() == groups.len(),
                "encoder changed feature count between batches"
            );
            for ((name, values), feature) in groups.iter_mut().zip(features) {
                ensure!(
                    *name == feature.name,
                    "encoder changed feature order between batches"
                );
                values.push(feature.values.detach());
            }
        }
        Ok(groups
            .into_iter()
            .map(|(name, values)| Feature {
                name,
                values: Tensor::cat(&values, 0),
            })
            .collect())
    })
}
fn identity(
    dataset: &dyn TrainingImages,
    class: usize,
    args: &TrainArgs,
    manifest: &EncoderManifest,
) -> Result<Value> {
    // Output location, total requested steps and logging frequency can change on
    // resume; every setting affecting the objective/parameters remains fixed.
    let mut options = serde_json::to_value(args)?;
    for key in [
        "out_dir",
        "steps",
        "log_every",
        "checkpoint_every",
        "resume",
        "encoder_artifact",
        "encoder_manifest",
        "rded_teacher_artifact",
        "rded_teacher_manifest",
        "data_dir",
        "classes",
        "threads",
        "benchmark_warmup",
    ] {
        options.as_object_mut().unwrap().remove(key);
    }
    // Preserve existing ImageFolder checkpoint identities; new adapters carry
    // their explicit format discriminator and frozen selection metadata.
    if matches!(args.input_format, InputFormat::ImageFolder) {
        options.as_object_mut().unwrap().remove("input_format");
    }
    Ok(
        json!({"upstream_commit":UPSTREAM_COMMIT,"class_index":class,"class_name":dataset.class_names()[class],"class_names":dataset.class_names(),"dataset_content_sha256":dataset.content_identity(class)?,"encoder":manifest,"options":options,"rng_state_saved":false}),
    )
}
fn save_state(
    dir: &Path,
    images: &mut SyntheticImages,
    step: u64,
    identity: &Value,
    scaler: Option<&GradScaler>,
) -> Result<()> {
    let state = scaler.map(GradScaler::state);
    checkpoint::save_checkpoint_with_scaler(
        &dir.join("checkpoint"),
        images,
        step,
        identity,
        state.as_ref(),
    )
}
fn write_images(dir: &Path, images: &Tensor) -> Result<()> {
    let images = images.detach().to_device(Device::Cpu).clamp(0., 1.);
    let shape = images.size();
    for index in 0..shape[0] {
        let bytes = Vec::<u8>::try_from(
            (images.get(index).permute([1, 2, 0]).contiguous() * 255. + 0.5)
                .to_kind(Kind::Uint8)
                .reshape([-1]),
        )?;
        image::RgbImage::from_raw(shape[3] as u32, shape[2] as u32, bytes)
            .context("invalid PNG image shape")?
            .save(dir.join(format!("{index:04}.png")))?;
    }
    Tensor::write_safetensors(
        &[("images", images.contiguous())],
        dir.join("images.safetensors"),
    )?;
    Ok(())
}

pub fn run(args: &TrainArgs) -> Result<TrainReport> {
    let started = Instant::now();
    ensure!(
        args.steps > 0 && args.pos_batch > 0 && args.augs_per_batch > 0,
        "steps and batch counts must be positive"
    );
    ensure!(
        args.log_every > 0 && args.checkpoint_every > 0 && args.extend_every > 0,
        "logging/checkpoint/growth intervals must be positive"
    );
    ensure!(args.threads >= 0, "thread count cannot be negative");
    ensure!(
        !args.temps.is_empty() && args.temps.iter().all(|t| t.is_finite() && *t > 0.),
        "temperatures must be finite and positive"
    );
    ensure!(
        args.res >= args.crop_res && args.crop_res > 0,
        "real resolution must be >= positive crop resolution"
    );
    ensure!(
        matches!(args.aug_syn.as_str(), "standard" | "resize" | "none"),
        "choose standard, resize or none augmentation"
    );
    if args.aug_syn == "none" {
        ensure!(
            args.syn_res >= args.crop_res,
            "unresized synthetic center crop exceeds synthetic image"
        );
    }
    if args.threads > 0 {
        tch::set_num_threads(args.threads);
    }
    let device = parse_device(&args.device)?;
    ensure!(
        !args.amp || matches!(device, Device::Cuda(_)),
        "--amp requires CUDA"
    );
    let _precision_guard = native::PRECISION_LOCK
        .lock()
        .map_err(|_| anyhow::anyhow!("precision configuration mutex poisoned"))?;
    native::set_tf32(args.tf32);
    let manifest_path = args
        .encoder_manifest
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{}.json", args.encoder_artifact.display())));
    let manifest: EncoderManifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
    ensure!(
        manifest.input_size == args.crop_res,
        "encoder manifest input_size differs from --crop-res"
    );
    let encoder: Box<dyn FeatureExtractor> = match args.encoder {
        EncoderKind::NativeResnet18 => Box::new(ResNet18Extractor::load_verified(
            &args.encoder_artifact,
            &manifest_path,
            device,
        )?),
        EncoderKind::Torchscript => Box::new(TorchScriptExtractor::load(
            &args.encoder_artifact,
            &manifest_path,
            device,
        )?),
    };
    let (teacher, teacher_manifest) = if matches!(args.init, Initialization::Rded) {
        ensure!(
            matches!(args.parameterization, Parameterization::Pyramid),
            "RDED initialization requires pyramid parameterization, matching upstream"
        );
        ensure!(
            args.init_fit_steps > 0 && args.init_fit_lr.is_finite() && args.init_fit_lr > 0.,
            "RDED fit steps and learning rate must be positive"
        );
        ensure!(
            args.rded_mipc > 0 && args.rded_num_crop > 0 && args.rded_batch_size > 0,
            "RDED counts must be positive"
        );
        let path = match &args.rded_teacher_artifact {
            Some(path) => path,
            None => {
                ensure!(matches!(args.encoder, EncoderKind::NativeResnet18), "TorchScript feature encoding requires an explicit --rded-teacher-artifact for RDED");
                &args.encoder_artifact
            }
        };
        let sidecar = args
            .rded_teacher_manifest
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("{}.json", path.display())));
        let manifest: EncoderManifest = serde_json::from_slice(&fs::read(&sidecar)?)?;
        (
            Some(ResNet18Extractor::load_verified(path, &sidecar, device)?),
            Some(manifest),
        )
    } else {
        (None, None)
    };
    let config = PyramidConfig {
        num_images: args.num_images,
        syn_res: args.syn_res,
        start_res: args.start_res,
        lr: args.lr,
        init_mode: if matches!(args.init, Initialization::Rded) {
            InitMode::Zero
        } else {
            InitMode::Noise
        },
        tileable: args.tileable,
        decorrelate_color: !args.no_decorrelate_color,
    };
    config.validate()?;
    let aug = AugmentationOptions {
        crop_res: args.crop_res,
        noise_std: args.noise_std,
        min_crop: args.min_crop,
        max_crop: args.max_crop,
        min_ratio: args.min_ratio,
        max_ratio: args.max_ratio,
    };
    aug.validate()?;
    let dataset: Box<dyn TrainingImages> = match args.input_format {
        InputFormat::ImageFolder => Box::new(ImageFolder::open(&args.data_dir)?),
        InputFormat::Patches => Box::new(PatchFolder::open(&args.data_dir)?),
        InputFormat::Blockflow => {
            #[cfg(feature = "blockflow")]
            {
                Box::new(crate::inputs::BlockflowImages::open(&args.data_dir)?)
            }
            #[cfg(not(feature = "blockflow"))]
            {
                anyhow::bail!("live Blockflow input requires --features blockflow; exported --input-format patches works without it")
            }
        }
    };
    let classes = if args.classes.is_empty() {
        (0..dataset.class_count()).collect::<Vec<_>>()
    } else {
        args.classes.clone()
    };
    ensure!(!classes.is_empty(), "dataset has no selected classes");
    let unique: std::collections::HashSet<_> = classes.iter().collect();
    ensure!(
        unique.len() == classes.len(),
        "class list contains duplicates"
    );
    for &class in &classes {
        dataset.image_count(class)?;
    }
    fs::create_dir_all(&args.out_dir)?;
    atomic_json(
        &args.out_dir.join("class_names.json"),
        &dataset.class_names(),
    )?;
    let mut reports = Vec::new();
    for class in classes {
        tch::manual_seed(args.seed.unwrap_or(class as i64));
        let dir = args.out_dir.join(format!("{class:04}"));
        fs::create_dir_all(&dir)?;
        let mut identity = identity(dataset.as_ref(), class, args, &manifest)?;
        identity["rded_teacher"] = serde_json::to_value(&teacher_manifest)?;
        if dir.join("done.json").exists() {
            let done: Value = serde_json::from_slice(&fs::read(dir.join("done.json"))?)?;
            ensure!(
                done["identity"] == identity,
                "finished output identity differs; choose another --out-dir"
            );
            if done["completed_steps"].as_u64().unwrap_or(0) >= args.steps {
                println!("class {class}: already completed; skipping");
                let report: ClassReport =
                    serde_json::from_slice(&fs::read(dir.join("timing.json"))?)?;
                reports.push(report);
                continue;
            }
        }
        let has_checkpoint = dir.join("checkpoint/CURRENT").exists();
        ensure!(
            !has_checkpoint || args.resume,
            "class {class} has a checkpoint; pass --resume or choose another --out-dir"
        );
        if let Device::Cuda(index) = device {
            native::gpu_memory(index, true)?;
        }
        sync(device);
        let cache_start = Instant::now();
        // Match DataLoader iterator base-seed consumption in optimize_image.
        let _loader_seed = Tensor::empty([], (Kind::Int64, Device::Cpu)).random_();
        let real = cache_real(dataset.as_ref(), class, args, device, encoder.as_ref())?;
        sync(device);
        let cache_seconds = cache_start.elapsed().as_secs_f64();
        let feature_memory = if let Device::Cuda(index) = device {
            Some(native::gpu_memory(index, false)?)
        } else {
            None
        };
        let feature_bytes = real
            .iter()
            .map(|f| f.values.numel() * if f.values.kind() == Kind::Half { 2 } else { 4 })
            .sum();
        let initialization_start = Instant::now();
        let mut images = match args.parameterization {
            Parameterization::Pyramid => {
                SyntheticImages::Pyramid(ImagePyramid::new(config.clone(), device)?)
            }
            Parameterization::Pixel => {
                SyntheticImages::Pixels(PixelParameterization::new(config.clone(), device)?)
            }
        };
        let mut scaler = if args.amp {
            Some(GradScaler::new(device)?)
        } else {
            None
        };
        let start_step = if has_checkpoint {
            let (step, scale_state) = checkpoint::load_checkpoint_with_scaler(
                &dir.join("checkpoint"),
                &mut images,
                &identity,
            )?;
            ensure!(
                scale_state.is_some() == args.amp,
                "checkpoint AMP state differs from requested precision"
            );
            if let (Some(scaler), Some(state)) = (&mut scaler, scale_state) {
                scaler.restore(&state)?;
            }
            eprintln!("class {class}: resumed image/Adam state at {step}; sampling RNG continuity is not restored");
            step
        } else {
            0
        };
        let mut initialization_fit_mse = None;
        if !has_checkpoint {
            if let Some(teacher) = &teacher {
                let selected = initialization::rded_select(
                    dataset.as_ref(),
                    class,
                    &RdedOptions {
                        ipc: args.num_images,
                        mipc: args.rded_mipc,
                        num_crop: args.rded_num_crop,
                        size: 224,
                        batch_size: args.rded_batch_size,
                        seed: args.seed.unwrap_or(class as i64) as u64,
                    },
                    device,
                    |images| teacher.classify(images),
                )?;
                ensure!(selected.size()[0] == args.num_images, "RDED selected fewer images than --num-images; increase available real images/--rded-mipc or reduce --num-images");
                let target = augmentation::resize(&selected, args.syn_res)?.clamp(0., 1.);
                let mse =
                    images.init_from_images(&target, args.init_fit_steps, args.init_fit_lr)?;
                println!("class {class}: fitted RDED initialization, MSE {mse:.6}");
                initialization_fit_mse = Some(mse);
            }
        }
        sync(device);
        let initialization_seconds = initialization_start.elapsed().as_secs_f64();
        ensure!(
            start_step <= args.steps,
            "checkpoint is ahead of requested --steps"
        );
        sync(device);
        if let Device::Cuda(index) = device {
            native::gpu_memory(index, true)?;
        }
        let optimize_start = Instant::now();
        let mut skipped = 0;
        let mut last_loss = None;
        let mut step_seconds = Vec::new();
        for step in start_step..args.steps {
            sync(device);
            let step_start = Instant::now();
            let synthetic = images.get_data()?.repeat([args.augs_per_batch, 1, 1, 1]);
            let augmented = augmentation::build_aug(&args.aug_syn, &synthetic, &aug)?;
            let stats = autocast(args.amp, || {
                drifting::drifting_loss(&augmented, &real, &args.temps, |batch| {
                    encoder.extract(batch)
                })
            })?;
            images.optimizer_mut().zero_grad();
            if let Some(scaler) = &mut scaler {
                scaler.backward(&stats.loss);
                if !scaler.step(images.optimizer_mut())? {
                    skipped += 1;
                }
            } else {
                stats.loss.backward();
                images.optimizer_mut().step()?;
            }
            if (step + 1) % args.extend_every == 0 {
                images.extend_pyramid()?;
            }
            sync(device);
            step_seconds.push(step_start.elapsed().as_secs_f64());
            if step % args.log_every == 0 || step + 1 == args.steps {
                let loss = stats.loss.double_value(&[]);
                ensure!(loss.is_finite(), "nonfinite drifting loss at step {step}");
                last_loss = Some(loss);
                println!(
                    "class {class} step {}/{} loss {loss:.6} pos {:.4} neg {:.4} levels {}",
                    step + 1,
                    args.steps,
                    stats.positive_magnitude.double_value(&[]),
                    stats.negative_magnitude.double_value(&[]),
                    images.num_levels()
                );
            }
            if (step + 1) % args.checkpoint_every == 0 && step + 1 < args.steps {
                save_state(&dir, &mut images, step + 1, &identity, scaler.as_ref())?;
            }
        }
        sync(device);
        let optimize_seconds = optimize_start.elapsed().as_secs_f64();
        let training_memory = if let Device::Cuda(index) = device {
            Some(native::gpu_memory(index, false)?)
        } else {
            None
        };
        let output_start = Instant::now();
        save_state(&dir, &mut images, args.steps, &identity, scaler.as_ref())?;
        let final_images = no_grad(|| images.get_data())?;
        write_images(&dir, &final_images)?;
        sync(device);
        let report = ClassReport {
            class_index: class,
            class_name: dataset.class_names()[class].clone(),
            real_images: dataset.image_count(class)?,
            cached_feature_bytes: feature_bytes,
            resumed_from_step: start_step,
            completed_steps: args.steps,
            skipped_optimizer_steps: skipped,
            last_loss,
            feature_precompute_seconds: cache_seconds,
            initialization_seconds,
            initialization_fit_mse,
            optimization_seconds: optimize_seconds,
            benchmark_warmup_steps: args.benchmark_warmup.min(step_seconds.len()),
            steady_step_seconds: if step_seconds.len() > args.benchmark_warmup {
                Some(
                    step_seconds[args.benchmark_warmup..].iter().sum::<f64>()
                        / (step_seconds.len() - args.benchmark_warmup) as f64,
                )
            } else {
                None
            },
            step_seconds,
            output_seconds: output_start.elapsed().as_secs_f64(),
            optimization_steps_per_second: if args.steps > start_step {
                Some((args.steps - start_step) as f64 / optimize_seconds)
            } else {
                None
            },
            peak_cuda_memory: training_memory,
            feature_precompute_peak_cuda_memory: feature_memory,
            rng_continuity_restored: false,
        };
        atomic_json(&dir.join("timing.json"), &report)?;
        atomic_json(
            &dir.join("done.json"),
            &json!({"identity":identity,"completed_steps":args.steps}),
        )?;
        reports.push(report);
    }
    let report = TrainReport {
        arguments: args.clone(),
        actual_cpu_threads: tch::get_num_threads(),
        torch_version: env!("DRIFTING_TORCH_VERSION").into(),
        tf32: native::tf32_enabled(),
        upstream_commit: UPSTREAM_COMMIT.into(),
        blockflow_build_revision: env!("BLOCKFLOW_BUILD_REVISION").into(),
        blockflow_build_dirty: env!("BLOCKFLOW_BUILD_DIRTY") == "true",
        cpu_peak_rss_kib: std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|n| n.parse().ok())
            }),
        precision: if args.amp {
            "cuda-fp16-autocast-gradscaler".into()
        } else {
            "float32".into()
        },
        device: args.device.clone(),
        encoder: manifest,
        classes: reports,
        total_seconds: started.elapsed().as_secs_f64(),
    };
    atomic_json(&args.out_dir.join("run.json"), &report)?;
    Ok(report)
}
