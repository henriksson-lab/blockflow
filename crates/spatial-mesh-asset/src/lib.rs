//! Storage-neutral polygon meshes for scientific image datasets.
//!
//! Geometry is an immutable, content-addressed GLB.  A small JSON object record
//! gives it dataset coordinates, identity and scientific properties.  Render
//! styles, selection and review history deliberately belong to viewers rather
//! than this interchange crate.

mod glb;
mod model;
mod storage;

pub use glb::{decode_single_mesh_glb, encode_single_mesh_glb, DecodedIndexedMesh, GlbMeshError};
pub use model::{
    normal_relative_glb_path, MeshAssetRef, MeshObject, MeshPlacement, DEFAULT_MAX_ASSET_BYTES,
    DEFAULT_MAX_OBJECT_BYTES, DEFAULT_MAX_TRIANGLES, DEFAULT_MAX_VERTICES, FORMAT_NAME,
    FORMAT_VERSION,
};
pub use storage::{
    content_sha256, load_mesh, load_object, mesh_asset_path, mesh_object_path, publish_mesh,
    publish_object, LocalMeshStore, MeshReadStore, MeshWriteStore, PublishedMesh, StorageError,
};
