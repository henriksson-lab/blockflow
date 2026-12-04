//! RDED factor-1 crop selection from upstream src/distillation/rded_init.py,
//! commit 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT; LICENSE-UPSTREAM).
//! The callback receives raw [0,1] RGB; it owns teacher normalization.
use crate::{inputs::TrainingImages, native};
use anyhow::{ensure, Result};
use std::sync::Mutex;
use tch::{no_grad, Device, Kind, Reduction, Tensor};

/// Serializes this module's isolated use of the process-global CPU generator.
/// Other random tensor calls must not run concurrently with selection. The CLI
/// selects initialization synchronously before its training loop.
static SELECTION_RNG: Mutex<()> = Mutex::new(());
struct CpuRngGuard(Tensor);
impl Drop for CpuRngGuard {
    fn drop(&mut self) {
        let _ = native::set_cpu_rng_state(&self.0);
    }
}
#[derive(Clone, Debug)]
pub struct RdedOptions {
    pub ipc: i64,
    pub mipc: i64,
    pub num_crop: i64,
    pub size: i64,
    pub batch_size: i64,
    pub seed: u64,
}
impl Default for RdedOptions {
    fn default() -> Self {
        Self {
            ipc: 10,
            mipc: 300,
            num_crop: 5,
            size: 224,
            batch_size: 300,
            seed: 0,
        }
    }
}
/// torchvision RandomResizedCrop's square-ratio integer crop, including both
/// uniform draws per attempt, ten attempts, and the central-square fallback.
fn square_crop(image: &Tensor, size: i64) -> Tensor {
    let shape = image.size();
    let (height, width) = (shape[1], shape[2]);
    let mut top = (height - height.min(width)) / 2;
    let mut left = (width - height.min(width)) / 2;
    let mut side = height.min(width);
    for _ in 0..10 {
        let area_fraction = Tensor::empty([1], (Kind::Float, Device::Cpu))
            .uniform_(0.08, 1.)
            .double_value(&[0]);
        // ratio=(1,1), but torchvision still consumes this uniform RNG draw.
        let aspect = Tensor::empty([1], (Kind::Float, Device::Cpu))
            .uniform_(0., 0.)
            .exp()
            .double_value(&[0]);
        let area = (height * width) as f64 * area_fraction;
        let w = (area * aspect).sqrt().round_ties_even() as i64;
        let h = (area / aspect).sqrt().round_ties_even() as i64;
        if w > 0 && w <= width && h > 0 && h <= height {
            top =
                Tensor::randint(height - h + 1, [1], (Kind::Int64, Device::Cpu)).int64_value(&[0]);
            left =
                Tensor::randint(width - w + 1, [1], (Kind::Int64, Device::Cpu)).int64_value(&[0]);
            side = h;
            break;
        }
    }
    image
        .narrow(1, top, side)
        .narrow(2, left, side)
        .unsqueeze(0)
        .internal_upsample_bilinear2d_aa([size, size], false, None, None)
        .squeeze_dim(0)
}

/// Select best teacher-cross-entropy crop per sampled image, then best `ipc`
/// images. Returns CPU [min(ipc,min(mipc,class_count)),3,size,size].
///
/// Like upstream, selection leaves the CPU RNG stream unchanged. Unlike its
/// torch.manual_seed call, CPU-only seeding also leaves CUDA generators alone.
/// `teacher` must accept [0,1] images on `device` and return raw class logits;
/// native ResNet18Extractor::classify supplies the required normalization.
pub fn rded_select<F>(
    dataset: &dyn TrainingImages,
    class_idx: usize,
    options: &RdedOptions,
    device: Device,
    teacher: F,
) -> Result<Tensor>
where
    F: Fn(&Tensor) -> Result<Tensor>,
{
    ensure!(
        options.ipc > 0
            && options.mipc > 0
            && options.num_crop > 0
            && options.size > 0
            && options.batch_size > 0,
        "RDED counts/resolution must be positive"
    );
    let count = dataset.image_count(class_idx)?;
    ensure!(count > 0, "RDED class contains no images");
    no_grad(|| -> Result<Tensor> {
        let crops = {
            let _lock = SELECTION_RNG
                .lock()
                .map_err(|_| anyhow::anyhow!("RDED RNG lock poisoned"))?;
            let _rng = CpuRngGuard(native::cpu_rng_state()?);
            // Equivalent to a separate seeded torch.Generator for randperm.
            native::seed_cpu(options.seed)?;
            let order = Tensor::randperm(count as i64, (Kind::Int64, Device::Cpu));
            native::seed_cpu(options.seed)?;
            let count = options.mipc.min(count as i64);
            let mut crops = Vec::new();
            for position in 0..count {
                let image =
                    dataset.raw_image(class_idx, order.int64_value(&[position]) as usize)?;
                for _ in 0..options.num_crop {
                    crops.push(square_crop(&image, options.size));
                }
            }
            Tensor::stack(&crops, 0)
        };
        let mut losses = Vec::new();
        for start in (0..crops.size()[0]).step_by(options.batch_size as usize) {
            let count = options.batch_size.min(crops.size()[0] - start);
            let input = crops.narrow(0, start, count).to_device(device);
            let logits = teacher(&input)?;
            ensure!(
                logits.dim() == 2
                    && logits.size()[0] == count
                    && logits.size()[1] > class_idx as i64,
                "RDED teacher logits have incorrect batch/class shape"
            );
            let targets = Tensor::full([count], class_idx as i64, (Kind::Int64, device));
            losses.push(
                logits
                    .to_kind(Kind::Float)
                    .f_cross_entropy_loss(
                        &targets,
                        Option::<&Tensor>::None,
                        Reduction::None,
                        -100,
                        0.,
                    )?
                    .to_device(Device::Cpu),
            );
        }
        let ce = Tensor::cat(&losses, 0).reshape([-1, options.num_crop]);
        let best = ce.argmin(1, false);
        let best_ce = ce.gather(1, &best.unsqueeze(1), false).squeeze_dim(1);
        let keep = best_ce
            .argsort(0, false)
            .narrow(0, 0, options.ipc.min(ce.size()[0]));
        let indices = &keep * options.num_crop + best.index_select(0, &keep);
        Ok(crops.index_select(0, &indices))
    })
}
