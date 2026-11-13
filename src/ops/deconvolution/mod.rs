// SPDX-License-Identifier: MIT
//! Independently written finite-PSF Richardson–Lucy and SHB deconvolution.
//!
//! Convolutions exchange bounded halos between passes; iterations keep their
//! estimates in a [`StateStore`], with no whole-volume iterative-executor
//! buffers. [`deconvolve`] is the resident convenience helper. With feature
//! `zarr`, `ZarrSource` and `ZarrState` stream selected image regions and
//! reuse four chunked scratch arrays. See the `deconvolution-ome-zarr` example
//! for a runnable pipeline, numerical semantics and benchmark commands.

mod fft;
mod psf;
mod solver;
#[cfg(feature = "zarr")]
mod zarr;

pub use psf::Psf;
pub use solver::{
    deconvolve, solve, Box3, Initialization, MemoryUse, Method, Options, Report, Source,
    StateStore, Stopping,
};
#[cfg(feature = "zarr")]
pub use zarr::{ZarrSource, ZarrState};

#[cfg(test)]
mod tests;
