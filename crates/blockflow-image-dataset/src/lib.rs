//! Versioned lossless RGB float patch interchange between independent runtimes.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read, Write},
    path::{Component, Path},
};
pub const FILE_NAME: &str = "blockflow-dataset.json";
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema_version: u32,
    pub layout: String,
    pub value_range: [f32; 2],
    pub classes: Vec<Class>,
    pub provenance: serde_json::Value,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Class {
    pub name: String,
    pub images: Vec<Image>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub path: String,
    pub shape_chw: [usize; 3],
    pub sha256: String,
    pub provenance: serde_json::Value,
}
fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
impl Manifest {
    pub fn validate(&self) -> io::Result<()> {
        if self.schema_version != 1
            || self.layout != "rgb_chw_f32_le_npy"
            || self.value_range != [0., 1.]
            || self.classes.is_empty()
        {
            return Err(invalid("unsupported/empty image dataset manifest"));
        }
        let mut names = HashSet::new();
        let mut paths = HashSet::new();
        for class in &self.classes {
            if class.name.trim().is_empty() || !names.insert(&class.name) || class.images.is_empty()
            {
                return Err(invalid(
                    "class names must be nonempty/unique and classes populated",
                ));
            }
            for image in &class.images {
                if image.shape_chw[0] != 3
                    || image.shape_chw.contains(&0)
                    || image
                        .shape_chw
                        .iter()
                        .try_fold(1usize, |n, d| n.checked_mul(*d))
                        .is_none()
                {
                    return Err(invalid("invalid RGB patch shape"));
                }
                if !safe_relative_path(&image.path)
                    || !paths.insert(&image.path)
                    || image.sha256.len() != 64
                    || !image
                        .sha256
                        .bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                {
                    return Err(invalid("invalid/duplicate patch path or SHA256"));
                }
            }
        }
        Ok(())
    }
}
pub fn safe_relative_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains('\\')
        && Path::new(path)
            .components()
            .all(|p| matches!(p, Component::Normal(_)))
}
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut h = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        h.update(&buffer[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
/// Write NumPy v1, little-endian f32, C-order CHW without quantizing intensities.
pub fn write_npy(path: &Path, shape: [usize; 3], values: &[f32]) -> io::Result<()> {
    let count = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| invalid("patch size overflow"))?;
    if shape[0] != 3
        || shape.contains(&0)
        || count != values.len()
        || values
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err(invalid("expected finite RGB CHW values in [0,1]"));
    }
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, {}), }}",
        shape[0], shape[1], shape[2]
    );
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    let mut file = io::BufWriter::new(File::create(path)?);
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header.len() as u16).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    file.get_ref().sync_all()
}
/// Read the canonical bounded NumPy payload emitted by `write_npy`. Validate
/// header/length before allocation; do not trust dimensions embedded in a file.
pub fn read_npy(path: &Path, shape: [usize; 3]) -> io::Result<Vec<f32>> {
    read_patch_file(path, shape, None)
}
/// Verify the bytes actually decoded, in the same buffered pass.
pub fn read_verified_npy(path: &Path, shape: [usize; 3], sha256: &str) -> io::Result<Vec<f32>> {
    read_patch_file(path, shape, Some(sha256))
}
fn read_patch_file(path: &Path, shape: [usize; 3], sha256: Option<&str>) -> io::Result<Vec<f32>> {
    if shape[0] != 3 || shape.contains(&0) {
        return Err(invalid("expected a positive RGB patch shape"));
    }
    let count = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| invalid("patch size overflow"))?;
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let mut file = io::BufReader::with_capacity(65536, file);
    let mut digest = Sha256::new();
    let mut prefix = [0u8; 10];
    file.read_exact(&mut prefix)?;
    digest.update(prefix);
    if &prefix[..8] != b"\x93NUMPY\x01\x00" {
        return Err(invalid("expected canonical NumPy v1 patch"));
    }
    let header_len = u16::from_le_bytes([prefix[8], prefix[9]]) as usize;
    if header_len > 1024
        || count
            .checked_mul(4)
            .and_then(|n| n.checked_add(10 + header_len))
            .is_none_or(|n| n as u64 != file_bytes)
    {
        return Err(invalid("patch file length/header differs from manifest"));
    }
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    digest.update(&header);
    let expected = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, {}), }}",
        shape[0], shape[1], shape[2]
    );
    if std::str::from_utf8(&header).map(|s| s.trim_end()) != Ok(expected.as_str()) {
        return Err(invalid("patch dtype/order/shape differs from manifest"));
    }
    let mut values = Vec::with_capacity(count);
    let mut bytes = [0u8; 4];
    for _ in 0..count {
        file.read_exact(&mut bytes)?;
        digest.update(bytes);
        let v = f32::from_le_bytes(bytes);
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(invalid("patch values must be finite [0,1]"));
        }
        values.push(v);
    }
    let mut end = [0u8; 1];
    if file.read(&mut end)? != 0 {
        return Err(invalid("patch grew while being read"));
    }
    if sha256.is_some_and(|expected| expected != format!("{:x}", digest.finalize())) {
        return Err(invalid("patch content SHA256 differs from frozen manifest"));
    }
    Ok(values)
}
