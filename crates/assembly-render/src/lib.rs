// SPDX-License-Identifier: MIT
//! Render a piece assembly (rigid pose + disk stacking + vertical-only
//! flattening per piece, described by an `assembly_render_manifest_v1`) as one
//! sharded multiscale OME-Zarr 0.5, output-block driven and fully parallel.
//! Standalone: not a blockflow op/pipeline. See `render` for the algorithm.

pub mod field;
pub mod intensity;
pub mod manifest;
pub mod render;
pub mod source;
pub mod zarr;
