//! Translation of upstream src/augmentation/{__init__,ops}.py at
//! 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT; LICENSE-UPSTREAM).
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use tch::{no_grad, Kind, Tensor};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AugmentationOptions {
    pub crop_res: i64,
    pub noise_std: f64,
    pub min_crop: f64,
    pub max_crop: f64,
    pub min_ratio: f64,
    pub max_ratio: f64,
}
impl Default for AugmentationOptions {
    fn default() -> Self {
        Self {
            crop_res: 224,
            noise_std: 0.1,
            min_crop: 0.08,
            max_crop: 1.,
            min_ratio: 0.75,
            max_ratio: 4. / 3.,
        }
    }
}
impl AugmentationOptions {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.crop_res > 0 && self.noise_std.is_finite() && self.noise_std >= 0.,
            "invalid crop size/noise"
        );
        ensure!(
            self.min_crop.is_finite()
                && self.max_crop.is_finite()
                && self.min_crop > 0.
                && self.max_crop >= self.min_crop,
            "invalid crop area interval"
        );
        ensure!(
            self.min_ratio.is_finite()
                && self.max_ratio.is_finite()
                && self.min_ratio > 0.
                && self.max_ratio >= self.min_ratio,
            "invalid aspect-ratio interval"
        );
        Ok(())
    }
}

pub fn center_crop(images: &Tensor, size: i64) -> Result<Tensor> {
    ensure!(
        images.dim() == 4 && size > 0,
        "center crop expects BCHW and positive size"
    );
    let shape = images.size();
    let h = shape[2];
    let w = shape[3];
    ensure!(
        size <= h && size <= w,
        "real center crop exceeds the input; set res >= crop_res"
    );
    Ok(images
        .narrow(2, (h - size) / 2, size)
        .narrow(3, (w - size) / 2, size))
}

pub fn resize(images: &Tensor, size: i64) -> Result<Tensor> {
    ensure!(
        images.dim() == 4 && size > 0,
        "resize expects BCHW and positive size"
    );
    Ok(images.internal_upsample_bilinear2d_aa([size, size], false, None, None))
}

/// Deterministic replay shares exact upstream random draws with the oracle.
pub struct AugmentationDraws {
    pub flip: Tensor,
    pub crop_random: Tensor,
    pub apply_noise: Tensor,
    pub noise: Option<Tensor>,
}

pub fn replay_standard(
    images: &Tensor,
    options: &AugmentationOptions,
    draws: &AugmentationDraws,
) -> Result<Tensor> {
    options.validate()?;
    ensure!(images.dim() == 4, "augmentation expects BCHW");
    let b = images.size()[0];
    let c = images.size()[1];
    ensure!(
        draws.flip.size() == [b]
            && draws.crop_random.size() == [b, 4]
            && draws.apply_noise.size() == [b],
        "augmentation draw shape differs"
    );
    let flipped = images
        .flip([-1])
        .where_self(&draws.flip.reshape([b, 1, 1, 1]), images);
    let theta = no_grad(|| {
        let r = &draws.crop_random;
        let scales = r.select(1, 0) * (options.max_crop - options.min_crop) + options.min_crop;
        let ratios = (r.select(1, 1) * (options.max_ratio.ln() - options.min_ratio.ln())
            + options.min_ratio.ln())
        .exp();
        let scale_w = (&scales * &ratios).sqrt();
        let scale_h = (&scales / &ratios).sqrt();
        let x1 = r.select(1, 2) * (1. - &scale_w);
        let y1 = r.select(1, 3) * (1. - &scale_h);
        let offset_x = (x1 + &scale_w / 2. - 0.5) * 2.;
        let offset_y = (y1 + &scale_h / 2. - 0.5) * 2.;
        let zero = scale_w.zeros_like();
        Tensor::stack(
            &[
                Tensor::stack(&[scale_w, zero.shallow_clone(), offset_x], -1),
                Tensor::stack(&[zero, scale_h, offset_y], -1),
            ],
            1,
        )
        .to_kind(images.kind())
    });
    let grid =
        Tensor::affine_grid_generator(&theta, [b, c, options.crop_res, options.crop_res], false);
    let result = flipped.grid_sampler(&grid, 0, 0, false);
    match &draws.noise {
        Some(noise) => {
            ensure!(
                noise.size() == result.size(),
                "noise shape differs from augmented images"
            );
            Ok(result + draws.apply_noise.reshape([b, 1, 1, 1]).to_kind(Kind::Float) * noise)
        }
        None => Ok(result),
    }
}

/// Draw in the same order as upstream: flip, crop, noise gate, optional noise.
pub fn standard(images: &Tensor, options: &AugmentationOptions) -> Result<Tensor> {
    options.validate()?;
    ensure!(
        images.dim() == 4 && images.size()[0] > 0,
        "augmentation expects a nonempty BCHW batch"
    );
    let b = images.size()[0];
    let flip = Tensor::rand([b], (Kind::Float, images.device())).lt(0.5);
    // Upstream branches on any(), including the device synchronization. Keep RNG
    // order, but apply replay's differentiable where rather than indexed mutation.
    let _any_flip = flip.any().int64_value(&[]) != 0;
    let crop_random = Tensor::rand([b, 4], (Kind::Float, images.device()));
    let apply_noise = Tensor::rand([b], (Kind::Float, images.device())).lt(0.5);
    let noise = if apply_noise.any().int64_value(&[]) != 0 {
        Some(
            Tensor::randn(
                [b, images.size()[1], options.crop_res, options.crop_res],
                (images.kind(), images.device()),
            ) * options.noise_std,
        )
    } else {
        None
    };
    replay_standard(
        images,
        options,
        &AugmentationDraws {
            flip,
            crop_random,
            apply_noise,
            noise,
        },
    )
}

pub fn build_aug(name: &str, images: &Tensor, options: &AugmentationOptions) -> Result<Tensor> {
    match name {
        "none" => center_crop(images, options.crop_res),
        "resize" => resize(images, options.crop_res),
        "standard" => standard(images, options),
        _ => anyhow::bail!("unknown image augmentation {name:?}; choose standard, resize or none"),
    }
}
