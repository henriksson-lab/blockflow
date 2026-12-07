//! EM-specific composition of blockflow ops for dense cell segmentation of the
//! Devendra volume-EM stacks. See `PLAN.md`.
//!
//! General image processing does not live here: anything reusable is a
//! blockflow op (`BLOCKFLOW_GAPS.md`). This crate holds the order the ops run
//! in, the parameters, and the glue to the data.

pub mod agglo;
pub mod baseline;
pub mod edge_rf;
pub mod eval;
pub mod fetch;
pub mod full;
pub mod io;
pub mod membrane;
pub mod pipeline;
pub mod pixel_rf;
pub mod qc;
pub mod refine;
pub mod sample;
pub mod synth;

/// Voxel size of the Devendra volumes: 10 x 10 x 15 nm (x, y, z), given by
/// the data owners on 2026-10-16. As `[z, y, x]` relative to the in-plane
/// pixel, which is the unit every length in this crate is expressed in.
pub const SPACING: [f64; 3] = [1.5, 1.0, 1.0];
/// Physical voxel size in nm, `[z, y, x]`.
pub const VOXEL_NM: [f64; 3] = [15.0, 10.0, 10.0];

/// The three volumes, as `(short name, OME-Zarr path)`.
pub const VOLUMES: [(&str, &str); 3] = [
    (
        "8847",
        "/husky/otherdataset/teresa/devendra/8847_1_3_1320-1450.ome.zarr",
    ),
    (
        "RE",
        "/husky/otherdataset/teresa/devendra/RE_substack_720-870.ome.zarr",
    ),
    (
        "apical",
        "/husky/otherdataset/teresa/devendra/apical_9504_1_4_1.ome.zarr",
    ),
];

/// Resolve a short volume name or a path.
pub fn volume_path(name: &str) -> String {
    VOLUMES
        .iter()
        .find(|(short, _)| *short == name)
        .map(|(_, path)| path.to_string())
        .unwrap_or_else(|| name.to_string())
}
