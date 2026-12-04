//! LibTorch operations absent from the public Rust wrapper.
use anyhow::{bail, Result};
use std::{
    ffi::{c_char, c_void, CStr},
    sync::Mutex,
};
use tch::Tensor;
unsafe extern "C" {
    fn dd_upsample2d(x: *const c_void, a: *const c_void) -> *mut c_void;
    fn dd_last_error() -> *const c_char;
    fn dd_set_tf32(enabled: i32);
    fn dd_get_tf32() -> i32;
    fn dd_seed_cpu(seed: u64) -> i32;
    fn dd_cpu_rng_state() -> *mut c_void;
    fn dd_set_cpu_rng_state(state: *const c_void) -> i32;
    fn dd_gpu_memory(device: i32, reset: i32, allocated: *mut u64, reserved: *mut u64) -> i32;
    fn dd_adam_step(
        parameter: *const c_void,
        first: *const c_void,
        second: *const c_void,
        step: u64,
        lr: f64,
    ) -> i32;
    fn dd_amp_unscale(
        gradients: *const *const c_void,
        count: i64,
        found: *const c_void,
        inverse_scale: *const c_void,
    ) -> i32;
}
/// LibTorch's TF32 configuration is process-wide. Serialize policy changes.
pub static PRECISION_LOCK: Mutex<()> = Mutex::new(());
/// Select the policy before a run. Pyramid forward/backward always override TF32.
pub fn set_tf32(enabled: bool) {
    unsafe { dd_set_tf32(i32::from(enabled)) }
}
pub fn tf32_enabled() -> bool {
    unsafe { dd_get_tf32() != 0 }
}
/// A @ x @ A^T with an explicit full-f32 backward, matching the upstream custom op.
pub fn upsample2d(x: &Tensor, a: &Tensor) -> Result<Tensor> {
    let ptr = unsafe { dd_upsample2d(x.as_ptr().cast(), a.as_ptr().cast()) };
    if ptr.is_null() {
        bail!(
            "LibTorch pyramid upsample: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    // The bridge allocates exactly one at::Tensor; tch owns and frees it.
    Ok(unsafe { Tensor::from_ptr(ptr.cast()) })
}

/// ATen operations and scalar coefficients used by PyTorch Adam's single-tensor path.
pub fn adam_step(
    parameter: &Tensor,
    first: &Tensor,
    second: &Tensor,
    step: u64,
    lr: f64,
) -> Result<()> {
    anyhow::ensure!(
        step > 0 && lr.is_finite() && lr > 0.,
        "Adam requires a positive step and learning rate"
    );
    let result = unsafe {
        dd_adam_step(
            parameter.as_ptr().cast(),
            first.as_ptr().cast(),
            second.as_ptr().cast(),
            step,
            lr,
        )
    };
    if result != 0 {
        bail!(
            "LibTorch Adam: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    Ok(())
}
/// Unscale all gradients and detect nonfinite values without one reduction per parameter.
pub fn amp_unscale(gradients: &[Tensor], found_inf: &Tensor, inverse_scale: &Tensor) -> Result<()> {
    if gradients.is_empty() {
        return Ok(());
    }
    let pointers: Vec<*const c_void> = gradients.iter().map(|g| g.as_ptr().cast()).collect();
    let result = unsafe {
        dd_amp_unscale(
            pointers.as_ptr(),
            pointers.len() as i64,
            found_inf.as_ptr().cast(),
            inverse_scale.as_ptr().cast(),
        )
    };
    if result != 0 {
        bail!(
            "LibTorch gradient unscale: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    Ok(())
}

/// CPU RNG state for isolated CPU sampling that restores the caller's stream.
pub fn cpu_rng_state() -> Result<Tensor> {
    let ptr = unsafe { dd_cpu_rng_state() };
    if ptr.is_null() {
        bail!(
            "CPU RNG state: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    Ok(unsafe { Tensor::from_ptr(ptr.cast()) })
}
pub fn set_cpu_rng_state(state: &Tensor) -> Result<()> {
    if unsafe { dd_set_cpu_rng_state(state.as_ptr().cast()) } != 0 {
        bail!(
            "CPU RNG restore: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    Ok(())
}
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GpuMemory {
    pub peak_allocated_bytes: u64,
    pub peak_reserved_bytes: u64,
}
pub fn gpu_memory(device: usize, reset: bool) -> Result<GpuMemory> {
    let (mut allocated, mut reserved) = (0, 0);
    if unsafe {
        dd_gpu_memory(
            device as i32,
            i32::from(reset),
            &mut allocated,
            &mut reserved,
        )
    } != 0
    {
        bail!(
            "CUDA memory statistics: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    Ok(GpuMemory {
        peak_allocated_bytes: allocated,
        peak_reserved_bytes: reserved,
    })
}

/// Seed only the CPU generator, preserving CUDA random streams.
pub fn seed_cpu(seed: u64) -> Result<()> {
    if unsafe { dd_seed_cpu(seed) } != 0 {
        bail!(
            "CPU RNG seed: {}",
            unsafe { CStr::from_ptr(dd_last_error()) }.to_string_lossy()
        );
    }
    Ok(())
}
