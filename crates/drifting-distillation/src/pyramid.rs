//! Translation of src/pyramid/image_pyramid.py at upstream
//! 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT; LICENSE-UPSTREAM).
use crate::{native, optimizer::Adam, pixels::PixelParameterization};
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tch::{no_grad, Device, Kind, Tensor};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InitMode {
    Noise,
    Zero,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PyramidConfig {
    pub num_images: i64,
    pub syn_res: i64,
    pub start_res: i64,
    pub lr: f64,
    pub init_mode: InitMode,
    pub tileable: bool,
    pub decorrelate_color: bool,
}
impl Default for PyramidConfig {
    fn default() -> Self {
        Self {
            num_images: 10,
            syn_res: 256,
            start_res: 8,
            lr: 0.001,
            init_mode: InitMode::Noise,
            tileable: false,
            decorrelate_color: true,
        }
    }
}
impl PyramidConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.num_images > 0 && self.syn_res > 0,
            "image count and resolution must be positive"
        );
        ensure!(
            self.start_res > 0 && (self.start_res as u64).is_power_of_two(),
            "start resolution must be a positive power of two"
        );
        ensure!(
            self.start_res <= self.syn_res,
            "start resolution must not exceed final resolution"
        );
        ensure!(
            self.lr.is_finite() && self.lr > 0.,
            "learning rate must be finite and positive"
        );
        Ok(())
    }
}

pub fn linear_decorrelate_color(im: &Tensor) -> Result<Tensor> {
    let shape = im.size();
    ensure!(
        shape.len() == 4 && shape[1] == 3,
        "color decorrelation expects N,3,H,W"
    );
    // The upstream constant is first constructed in f32 before conversion to
    // the image dtype, which matters for double-precision reference fixtures.
    let svd = Tensor::from_slice(&[0.26f32, 0.09, 0.02, 0.27, 0., -0.05, 0.27, -0.09, 0.03])
        .reshape([3, 3])
        .to_device(im.device())
        .to_kind(im.kind());
    let norm = svd.linalg_norm(2., [0i64].as_slice(), false, None).max();
    let corr = svd / norm;
    Ok(im
        .permute([0, 2, 3, 1])
        .reshape([-1, 3])
        .matmul(&corr.transpose(0, 1))
        .reshape([shape[0], shape[2], shape[3], 3])
        .permute([0, 3, 1, 2]))
}

pub struct ImagePyramid {
    pub config: PyramidConfig,
    pub device: Device,
    pub pyramid: Vec<Tensor>,
    pub optimizer: Adam,
    matrices: BTreeMap<i64, Tensor>,
}
impl ImagePyramid {
    pub fn new(config: PyramidConfig, device: Device) -> Result<Self> {
        config.validate()?;
        let mut pyramid = Vec::new();
        let mut res = 1;
        while res <= config.start_res {
            let mut level = Tensor::randn([config.num_images, 3, res, res], (Kind::Float, device));
            if config.init_mode == InitMode::Zero {
                level = &level * 0.;
            }
            pyramid.insert(0, level);
            res *= 2;
        }
        let n = pyramid.len() as f64;
        let pyramid: Vec<_> = pyramid
            .into_iter()
            .map(|p| (p / n).set_requires_grad(true))
            .collect();
        let optimizer = Adam::new(&pyramid, config.lr)?;
        Ok(Self {
            config,
            device,
            pyramid,
            optimizer,
            matrices: BTreeMap::new(),
        })
    }
    /// Build the same fixed bicubic basis matrix as PyTorch, including its
    /// half-pixel placement and circular-context special case for resolution 2.
    pub fn build_matrix(&self, h: i64) -> Result<Tensor> {
        ensure!(
            h > 0 && h <= self.config.syn_res,
            "invalid pyramid level resolution"
        );
        let target = self.config.syn_res;
        let col = Tensor::eye(h, (Kind::Float, self.device)).reshape([h, 1, h, 1]);
        if !self.config.tileable || h == 1 {
            return Ok(col
                .upsample_bicubic2d([target, 1], false, None, None)
                .reshape([h, target])
                .transpose(0, 1));
        }
        let k = target / h;
        let col = if h == 2 {
            Tensor::cat(&[&col, &col, &col], -2)
        } else {
            col.pad([0, 0, 2, 2], "circular", None)
        };
        let extent = col.size()[2] * k;
        let up = col.upsample_bicubic2d([extent, 1], false, Some(k as f64), Some(1.));
        ensure!(
            2 * k + target <= extent,
            "tileable pyramid resolution requires enough circular context"
        );
        Ok(up
            .narrow(2, 2 * k, target)
            .reshape([h, target])
            .transpose(0, 1))
    }
    pub fn decode_pyramid(&mut self) -> Result<Tensor> {
        ensure!(!self.pyramid.is_empty(), "pyramid has no levels");
        let mut levels = Vec::with_capacity(self.pyramid.len());
        for i in 0..self.pyramid.len() {
            let h = self.pyramid[i].size()[3];
            if h == self.config.syn_res {
                levels.push(self.pyramid[i].shallow_clone());
            } else {
                if !self.matrices.contains_key(&h) {
                    let a = self.build_matrix(h)?;
                    self.matrices.insert(h, a);
                }
                levels.push(native::upsample2d(&self.pyramid[i], &self.matrices[&h])?);
            }
        }
        let mut image =
            Tensor::stack(&levels, 0).sum_dim_intlist([0i64].as_slice(), false, levels[0].kind());
        if self.config.decorrelate_color {
            image = linear_decorrelate_color(&image)?;
        }
        Ok((image * 2.).sigmoid())
    }
    pub fn get_data(&mut self) -> Result<Tensor> {
        self.decode_pyramid()
    }
    pub fn num_levels(&self) -> usize {
        self.pyramid.len()
    }
    pub fn extend_pyramid(&mut self) -> Result<bool> {
        let old_len = self.pyramid.len();
        let old_res = self.pyramid[0].size()[3];
        if old_res == self.config.syn_res {
            return Ok(false);
        }
        let new_len = old_len + 1;
        let new_res = (old_res * 2).min(self.config.syn_res);
        self.pyramid = self
            .pyramid
            .iter()
            .map(|p| p.detach().copy() * (old_len as f64) / (new_len as f64))
            .collect();
        let new_layer = if self.config.init_mode == InitMode::Zero {
            let expanded: Vec<_> = self
                .pyramid
                .iter()
                .map(|p| p.upsample_bicubic2d([new_res, new_res], false, None, None))
                .collect();
            Tensor::stack(&expanded, 0).sum_dim_intlist(
                [0i64].as_slice(),
                false,
                expanded[0].kind(),
            ) / (old_len as f64)
        } else {
            Tensor::randn(
                [self.config.num_images, 3, new_res, new_res],
                (Kind::Float, self.device),
            ) / (new_len as f64)
        };
        self.pyramid.insert(0, new_layer);
        self.pyramid = self
            .pyramid
            .iter()
            .map(|p| p.set_requires_grad(true))
            .collect();
        self.optimizer = Adam::new(&self.pyramid, self.config.lr)?;
        Ok(true)
    }
    pub fn init_from_images(
        &mut self,
        target_images: &Tensor,
        fit_steps: usize,
        fit_lr: f64,
    ) -> Result<f64> {
        while self.pyramid[0].size()[3] < self.config.syn_res {
            self.extend_pyramid()?;
        }
        let target = target_images
            .to_device(self.device)
            .detach()
            .clamp(1e-4, 1. - 1e-4);
        ensure!(
            target.size()
                == [
                    self.config.num_images,
                    3,
                    self.config.syn_res,
                    self.config.syn_res
                ],
            "initial image bank has incorrect shape"
        );
        let mut fit = Adam::new(&self.pyramid, fit_lr)?;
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
        self.pyramid = self
            .pyramid
            .iter()
            .map(|p| p.detach().set_requires_grad(true))
            .collect();
        self.optimizer = Adam::new(&self.pyramid, self.config.lr)?;
        Ok(final_loss)
    }
    /// Restore tensors without consuming random numbers; checkpoint callers
    /// restore optimizer moments/counter separately after this operation.
    pub fn restore_parameters(&mut self, levels: Vec<Tensor>) -> Result<()> {
        ensure!(!levels.is_empty(), "checkpoint pyramid has no levels");
        let mut previous = self.config.syn_res + 1;
        for p in &levels {
            let s = p.size();
            ensure!(
                s.len() == 4
                    && s[0] == self.config.num_images
                    && s[1] == 3
                    && s[2] == s[3]
                    && s[2] > 0
                    && s[2] <= self.config.syn_res
                    && s[2] < previous,
                "invalid checkpoint pyramid shape/order"
            );
            previous = s[2];
        }
        ensure!(
            previous == 1,
            "checkpoint pyramid must include resolution one"
        );
        self.pyramid = levels
            .into_iter()
            .map(|p| p.to_device(self.device).detach().set_requires_grad(true))
            .collect();
        self.optimizer = Adam::new(&self.pyramid, self.config.lr)?;
        Ok(())
    }
}

pub enum SyntheticImages {
    Pyramid(ImagePyramid),
    Pixels(PixelParameterization),
}
impl SyntheticImages {
    pub fn get_data(&mut self) -> Result<Tensor> {
        match self {
            Self::Pyramid(p) => p.get_data(),
            Self::Pixels(p) => p.get_data(),
        }
    }
    pub fn extend_pyramid(&mut self) -> Result<bool> {
        match self {
            Self::Pyramid(p) => p.extend_pyramid(),
            Self::Pixels(_) => Ok(false),
        }
    }
    pub fn num_levels(&self) -> usize {
        match self {
            Self::Pyramid(p) => p.num_levels(),
            Self::Pixels(_) => 1,
        }
    }
    pub fn optimizer_mut(&mut self) -> &mut Adam {
        match self {
            Self::Pyramid(p) => &mut p.optimizer,
            Self::Pixels(p) => &mut p.optimizer,
        }
    }
    pub fn parameter_tensors(&self) -> Vec<Tensor> {
        match self {
            Self::Pyramid(p) => p.pyramid.iter().map(Tensor::shallow_clone).collect(),
            Self::Pixels(p) => vec![p.pixels.shallow_clone()],
        }
    }
    pub fn init_from_images(&mut self, target: &Tensor, steps: usize, lr: f64) -> Result<f64> {
        match self {
            Self::Pyramid(p) => p.init_from_images(target, steps, lr),
            Self::Pixels(p) => p.init_from_images(target, steps, lr),
        }
    }
    pub fn restore_parameters(&mut self, parameters: Vec<Tensor>) -> Result<()> {
        match self {
            Self::Pyramid(p) => p.restore_parameters(parameters),
            Self::Pixels(p) => {
                ensure!(
                    parameters.len() == 1,
                    "pixel checkpoint must have one parameter"
                );
                let value = parameters.into_iter().next().unwrap();
                ensure!(
                    value.size() == p.pixels.size(),
                    "pixel checkpoint shape differs"
                );
                p.pixels = no_grad(|| value.to_device(p.device).detach().set_requires_grad(true));
                p.optimizer = Adam::new(&[p.pixels.shallow_clone()], p.config.lr)?;
                Ok(())
            }
        }
    }
}
