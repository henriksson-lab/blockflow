//! Translation of src/pyramid/pixel_parameterization.py at upstream
//! 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT; LICENSE-UPSTREAM).
use crate::{
    optimizer::Adam,
    pyramid::{linear_decorrelate_color, InitMode, PyramidConfig},
};
use anyhow::{ensure, Result};
use tch::{Device, Kind, Tensor};

pub struct PixelParameterization {
    pub config: PyramidConfig,
    pub device: Device,
    pub pixels: Tensor,
    pub optimizer: Adam,
}
impl PixelParameterization {
    /// Match optimize_image.py's pixel initialization standard deviation using
    /// the number of levels of the equivalent initial pyramid.
    pub fn new(config: PyramidConfig, device: Device) -> Result<Self> {
        config.validate()?;
        let std = ((config.start_res.ilog2() + 1) as f64).powf(-0.5);
        Self::with_init_std(config, device, std)
    }
    /// Direct upstream PixelParameterization constructor exposes init_std.
    pub fn with_init_std(config: PyramidConfig, device: Device, init_std: f64) -> Result<Self> {
        config.validate()?;
        ensure!(
            init_std.is_finite() && init_std >= 0.,
            "pixel initialization scale must be finite and nonnegative"
        );
        let mut pixels = Tensor::randn(
            [config.num_images, 3, config.syn_res, config.syn_res],
            (Kind::Float, device),
        ) * init_std;
        if config.init_mode == InitMode::Zero {
            pixels = &pixels * 0.;
        }
        let pixels = pixels.set_requires_grad(true);
        let optimizer = Adam::new(&[pixels.shallow_clone()], config.lr)?;
        Ok(Self {
            config,
            device,
            pixels,
            optimizer,
        })
    }
    pub fn decode_pyramid(&self) -> Result<Tensor> {
        let image = if self.config.decorrelate_color {
            linear_decorrelate_color(&self.pixels)?
        } else {
            self.pixels.shallow_clone()
        };
        Ok((image * 2.).sigmoid())
    }
    pub fn get_data(&self) -> Result<Tensor> {
        self.decode_pyramid()
    }
    pub fn num_levels(&self) -> usize {
        1
    }
    pub fn extend_pyramid(&mut self) -> bool {
        false
    }
    pub fn init_from_images(
        &mut self,
        target_images: &Tensor,
        fit_steps: usize,
        fit_lr: f64,
    ) -> Result<f64> {
        let target = target_images
            .to_device(self.device)
            .detach()
            .clamp(1e-4, 1. - 1e-4);
        ensure!(
            target.size() == self.pixels.size(),
            "initial image bank has incorrect shape"
        );
        let mut fit = Adam::new(&[self.pixels.shallow_clone()], fit_lr)?;
        let mut final_loss = 0.;
        for _ in 0..fit_steps {
            fit.zero_grad();
            let loss = self
                .decode_pyramid()?
                .mse_loss(&target, tch::Reduction::Mean);
            loss.backward();
            fit.step()?;
            final_loss = loss.double_value(&[]);
        }
        self.pixels = self.pixels.detach().set_requires_grad(true);
        self.optimizer = Adam::new(&[self.pixels.shallow_clone()], self.config.lr)?;
        Ok(final_loss)
    }
}
