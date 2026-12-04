//! Rust translation of Dataset Distillation via Drifting.
//!
//! Upstream: GeorgeCazenavette/drifting-distillation at
//! 9615f037562c2ea57cf163381d7103bd01a778a2. See LICENSE-UPSTREAM and UPSTREAM.json.
pub const UPSTREAM_COMMIT: &str = "9615f037562c2ea57cf163381d7103bd01a778a2";
pub const UPSTREAM_REPOSITORY: &str = "https://github.com/GeorgeCazenavette/drifting-distillation";

pub mod drifting;
pub mod native;

pub mod dataset;
pub mod optimizer;
pub mod pixels;
pub mod pyramid;

pub mod augmentation;

pub mod extractors;

pub mod checkpoint;
pub mod evaluation;
pub mod initialization;

pub mod amp;

pub mod train;

pub mod inputs;
