//! CUDA fp16 dynamic loss scaling with PyTorch GradScaler defaults.
use crate::optimizer::Adam;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use tch::{Device, Kind, Tensor};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaleState {
    pub scale: f64,
    pub growth_tracker: i64,
}

impl ScaleState {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.scale.is_finite()
                && (self.scale as f32).is_finite()
                && (self.scale as f32) > 0.
                && (0..2000).contains(&self.growth_tracker),
            "invalid gradient scaler state"
        );
        Ok(())
    }
}

pub struct GradScaler {
    scale: Tensor,
    tracker: Tensor,
}
impl GradScaler {
    pub fn new(device: Device) -> Result<Self> {
        ensure!(
            matches!(device, Device::Cuda(_)),
            "fp16 scaling requires CUDA"
        );
        Ok(Self {
            scale: Tensor::full([], 65536., (Kind::Float, device)),
            tracker: Tensor::zeros([], (Kind::Int, device)),
        })
    }
    pub fn backward(&self, loss: &Tensor) {
        (loss * &self.scale).backward();
    }
    /// Returns false when an overflow causes GradScaler to skip this update.
    pub fn step(&mut self, optimizer: &mut Adam) -> Result<bool> {
        let gradients: Vec<_> = optimizer.parameters.iter().map(Tensor::grad).collect();
        ensure!(
            gradients.iter().all(Tensor::defined),
            "image parameter has no gradient"
        );
        let found_inf = Tensor::zeros([], (Kind::Float, self.scale.device()));
        // GradScaler computes the reciprocal in f64, then casts to f32.
        let inverse = self
            .scale
            .to_kind(Kind::Double)
            .reciprocal()
            .to_kind(Kind::Float);
        crate::native::amp_unscale(&gradients, &found_inf, &inverse)?;
        let finite = found_inf.double_value(&[]) == 0.;
        if finite {
            optimizer.step()?;
        }
        let _ =
            self.scale
                .f_internal_amp_update_scale_(&self.tracker, &found_inf, 2., 0.5, 2000)?;
        Ok(finite)
    }
    pub fn state(&self) -> ScaleState {
        ScaleState {
            scale: self.scale.double_value(&[]),
            growth_tracker: self.tracker.int64_value(&[]),
        }
    }
    pub fn restore(&mut self, state: &ScaleState) -> Result<()> {
        state.validate()?;
        let _ = self.scale.fill_(state.scale);
        let _ = self.tracker.fill_(state.growth_tracker);
        Ok(())
    }
}
