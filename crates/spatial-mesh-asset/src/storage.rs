use crate::{
    decode_single_mesh_glb, encode_single_mesh_glb, DecodedIndexedMesh, GlbMeshError, MeshAssetRef,
    MeshObject, MeshPlacement, DEFAULT_MAX_ASSET_BYTES, DEFAULT_MAX_OBJECT_BYTES,
    DEFAULT_MAX_TRIANGLES, DEFAULT_MAX_VERTICES,
};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub enum StorageError {
    Invalid(String),
    Io(std::io::Error),
    Json(serde_json::Error),
    Glb(GlbMeshError),
}

impl fmt::Display for StorageError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => out.write_str(message),
            Self::Io(error) => error.fmt(out),
            Self::Json(error) => error.fmt(out),
            Self::Glb(error) => error.fmt(out),
        }
    }
}

impl std::error::Error for StorageError {}
impl From<std::io::Error> for StorageError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<serde_json::Error> for StorageError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}
impl From<GlbMeshError> for StorageError {
    fn from(value: GlbMeshError) -> Self {
        Self::Glb(value)
    }
}

pub type Result<T> = std::result::Result<T, StorageError>;

pub trait MeshReadStore {
    fn read_bounded(&self, relative_path: &str, max_bytes: u64) -> Result<Vec<u8>>;
}

pub trait MeshWriteStore: MeshReadStore {
    /// Publish immutable bytes. Repeating an identical write must succeed;
    /// replacing different bytes at the same path must fail.
    fn put_immutable(&self, relative_path: &str, bytes: &[u8]) -> Result<()>;
    /// Atomically replace a small mutable object record.
    fn replace_object(&self, relative_path: &str, bytes: &[u8]) -> Result<()>;
}

#[derive(Clone, Debug)]
pub struct LocalMeshStore {
    root: PathBuf,
}

impl LocalMeshStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn resolve(&self, relative_path: &str) -> Result<PathBuf> {
        if relative_path.is_empty()
            || relative_path.starts_with('/')
            || relative_path.contains('\\')
            || relative_path
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
        {
            return Err(StorageError::Invalid(
                "store path must be normal and relative".into(),
            ));
        }
        Ok(self.root.join(relative_path))
    }
}

impl MeshReadStore for LocalMeshStore {
    fn read_bounded(&self, relative_path: &str, max_bytes: u64) -> Result<Vec<u8>> {
        let path = self.resolve(relative_path)?;
        let file = fs::File::open(path)?;
        if file.metadata()?.len() > max_bytes {
            return Err(StorageError::Invalid(
                "mesh object exceeds read budget".into(),
            ));
        }
        let mut bytes = Vec::new();
        file.take(max_bytes.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > max_bytes {
            return Err(StorageError::Invalid(
                "mesh object exceeds read budget".into(),
            ));
        }
        Ok(bytes)
    }
}

impl MeshWriteStore for LocalMeshStore {
    fn put_immutable(&self, relative_path: &str, bytes: &[u8]) -> Result<()> {
        let path = self.resolve(relative_path)?;
        if path.exists() {
            let existing = self.read_bounded(relative_path, bytes.len() as u64 + 1)?;
            return if existing == bytes {
                Ok(())
            } else {
                Err(StorageError::Invalid(
                    "immutable mesh path already has different bytes".into(),
                ))
            };
        }
        atomic_write(&path, bytes, false)
    }

    fn replace_object(&self, relative_path: &str, bytes: &[u8]) -> Result<()> {
        atomic_write(&self.resolve(relative_path)?, bytes, true)
    }
}

fn atomic_write(path: &Path, bytes: &[u8], replace: bool) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| StorageError::Invalid("path has no parent".into()))?;
    fs::create_dir_all(parent)?;
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| StorageError::Invalid("non-UTF8 filename".into()))?;
    let temporary = parent.join(format!(".{name}.{}.{}.tmp", std::process::id(), sequence));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        if replace {
            fs::rename(&temporary, path)?;
        } else {
            match fs::hard_link(&temporary, path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if fs::read(path)? != bytes {
                        return Err(StorageError::Invalid(
                            "immutable mesh path raced with different bytes".into(),
                        ));
                    }
                }
                Err(error) => return Err(StorageError::Io(error)),
            }
            fs::remove_file(&temporary)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub fn content_sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn mesh_asset_path(hash: &str) -> String {
    format!("annotations/meshes/assets/{hash}.glb")
}

pub fn mesh_object_path(id: &str) -> String {
    format!("annotations/meshes/objects/{id}.json")
}

#[derive(Clone, Debug, PartialEq)]
pub struct PublishedMesh {
    pub asset: MeshAssetRef,
    pub encoded_bytes: usize,
}

pub fn publish_mesh(
    store: &impl MeshWriteStore,
    mesh: &DecodedIndexedMesh,
    physical_units_per_asset_unit: f64,
    placement: MeshPlacement,
) -> Result<PublishedMesh> {
    let bytes = encode_single_mesh_glb(mesh)?;
    if bytes.len() as u64 > DEFAULT_MAX_ASSET_BYTES {
        return Err(StorageError::Invalid(
            "encoded mesh exceeds asset budget".into(),
        ));
    }
    let hash = content_sha256(&bytes);
    let path = mesh_asset_path(&hash);
    store.put_immutable(&path, &bytes)?;
    let asset = MeshAssetRef {
        path,
        content_sha256: hash,
        physical_units_per_asset_unit,
        placement,
    };
    asset.validate().map_err(StorageError::Invalid)?;
    Ok(PublishedMesh {
        asset,
        encoded_bytes: bytes.len(),
    })
}

pub fn load_mesh(store: &impl MeshReadStore, asset: &MeshAssetRef) -> Result<DecodedIndexedMesh> {
    asset.validate().map_err(StorageError::Invalid)?;
    let bytes = store.read_bounded(&asset.path, DEFAULT_MAX_ASSET_BYTES)?;
    if content_sha256(&bytes) != asset.content_sha256 {
        return Err(StorageError::Invalid(
            "mesh content hash does not match its reference".into(),
        ));
    }
    Ok(decode_single_mesh_glb(
        &bytes,
        DEFAULT_MAX_VERTICES,
        DEFAULT_MAX_TRIANGLES,
    )?)
}

pub fn publish_object(store: &impl MeshWriteStore, object: &MeshObject) -> Result<String> {
    object.validate().map_err(StorageError::Invalid)?;
    let path = mesh_object_path(&object.id);
    let mut bytes = serde_json::to_vec_pretty(object)?;
    bytes.push(b'\n');
    if bytes.len() as u64 > DEFAULT_MAX_OBJECT_BYTES {
        return Err(StorageError::Invalid(
            "mesh object record exceeds metadata budget".into(),
        ));
    }
    store.replace_object(&path, &bytes)?;
    Ok(path)
}

pub fn load_object(store: &impl MeshReadStore, id: &str) -> Result<MeshObject> {
    let path = mesh_object_path(id);
    let bytes = store.read_bounded(&path, DEFAULT_MAX_OBJECT_BYTES)?;
    let object: MeshObject = serde_json::from_slice(&bytes)?;
    if object.id != id {
        return Err(StorageError::Invalid(
            "mesh object ID does not match its storage key".into(),
        ));
    }
    object.validate().map_err(StorageError::Invalid)?;
    Ok(object)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> DecodedIndexedMesh {
        DecodedIndexedMesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            triangles: vec![[0, 1, 2]],
        }
    }

    #[test]
    fn local_publication_is_content_addressed_and_round_trips() {
        let temp = tempfile::tempdir().unwrap();
        let store = LocalMeshStore::new(temp.path());
        let published = publish_mesh(&store, &triangle(), 0.25, MeshPlacement::IDENTITY).unwrap();
        assert!(published
            .asset
            .path
            .ends_with(&format!("{}.glb", published.asset.content_sha256)));
        assert_eq!(load_mesh(&store, &published.asset).unwrap(), triangle());
        assert_eq!(
            publish_mesh(&store, &triangle(), 0.25, MeshPlacement::IDENTITY).unwrap(),
            published
        );
        let object = MeshObject::new("cell-1", "image-physical", published.asset);
        publish_object(&store, &object).unwrap();
        let decoded = load_object(&store, "cell-1").unwrap();
        assert_eq!(decoded, object);
    }
}
