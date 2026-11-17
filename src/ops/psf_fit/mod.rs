// SPDX-License-Identifier: MIT
//! Bounded local bead fitting and empirical PSF calibration.
//! Fits are independent pixel-integrated Gaussian Poisson fits, with z,y,x
//! coordinates and independent axis widths. A planned op detects isolated local
//! response maxima, fits raw image windows, emits diagnostic rows, and reduces
//! accepted beads into small model/empirical PSF accumulators. No Deconwolf code
//! or implementation is used here.
mod fit;
mod model;
mod planned;
pub use fit::{fit_gaussian, FitOptions, FitStatus, GaussianFit};
pub use model::gaussian_patch;
pub use planned::{bead_schema, BeadFitOp, BeadOptions, PsfAccumulator, Rejection};
#[cfg(test)]
mod tests;
