//! Adam state for the image parameters, preserving upstream defaults.
//!
//! Translated from the Adam use in upstream pyramid modules at
//! 9615f037562c2ea57cf163381d7103bd01a778a2 (MIT; LICENSE-UPSTREAM).
use anyhow::{ensure, Result};
use tch::Tensor;

pub struct Adam {
    pub parameters: Vec<Tensor>,
    pub first: Vec<Tensor>,
    pub second: Vec<Tensor>,
    pub step_count: u64,
    pub lr: f64,
}
impl Adam {
    pub fn new(parameters: &[Tensor], lr: f64) -> Result<Self> {
        ensure!(!parameters.is_empty(), "Adam needs parameters");
        ensure!(
            lr.is_finite() && lr > 0.,
            "learning rate must be finite and positive"
        );
        Ok(Self {
            parameters: parameters.iter().map(Tensor::shallow_clone).collect(),
            first: parameters.iter().map(Tensor::zeros_like).collect(),
            second: parameters.iter().map(Tensor::zeros_like).collect(),
            step_count: 0,
            lr,
        })
    }
    pub fn zero_grad(&mut self) {
        for p in &mut self.parameters {
            p.zero_grad();
        }
    }
    pub fn step(&mut self) -> Result<()> {
        // Every image parameter participates in decoding. Refuse a missing
        // gradient rather than advancing a shared counter for only some levels.
        ensure!(
            self.parameters.iter().all(|p| p.grad().defined()),
            "image parameter has no gradient"
        );
        let next = self
            .step_count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Adam step counter overflow"))?;
        for ((p, m), v) in self.parameters.iter().zip(&self.first).zip(&self.second) {
            crate::native::adam_step(p, m, v, next, self.lr)?;
        }
        self.step_count = next;
        Ok(())
    }
}
