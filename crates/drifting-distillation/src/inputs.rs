//! ImageFolder, exported float patches, and live Blockflow input adapters.
use crate::dataset::{load_raw_image, ImageFolder};
use anyhow::{ensure, Context, Result};
use blockflow_image_dataset::{read_verified_npy, sha256_file, Manifest, FILE_NAME};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tch::Tensor;
fn json_identity(value: impl serde::Serialize) -> Result<String> {
    fn canonical(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                for value in map.values_mut() {
                    canonical(value);
                }
                map.sort_keys();
            }
            serde_json::Value::Array(values) => {
                for value in values {
                    canonical(value);
                }
            }
            _ => {}
        }
    }
    let mut value = serde_json::to_value(value)?;
    canonical(&mut value);
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(&value)?)))
}
/// The same class-wise trainer accepts ordinary photographs or selected
/// microscopy patches. Implementations must preserve order and content identity.
pub trait TrainingImages {
    fn class_names(&self) -> &[String];
    fn image_count(&self, class: usize) -> Result<usize>;
    fn raw_image(&self, class: usize, image: usize) -> Result<Tensor>;
    fn content_identity(&self, class: usize) -> Result<String>;
    fn class_count(&self) -> usize {
        self.class_names().len()
    }
    fn load_class_image(&self, class: usize, image: usize, res: i64) -> Result<Tensor> {
        preprocess_float(&self.raw_image(class, image)?, res)
    }
}
impl TrainingImages for ImageFolder {
    fn class_names(&self) -> &[String] {
        self.class_names()
    }
    fn image_count(&self, class: usize) -> Result<usize> {
        Ok(self.image_paths(class)?.len())
    }
    fn raw_image(&self, class: usize, image: usize) -> Result<Tensor> {
        load_raw_image(
            self.image_paths(class)?
                .get(image)
                .context("image index out of range")?,
        )
    }
    fn load_class_image(&self, class: usize, image: usize, res: i64) -> Result<Tensor> {
        self.load_class_image(class, image, res)
    }
    fn content_identity(&self, class: usize) -> Result<String> {
        let mut hash = Sha256::new();
        for path in self.image_paths(class)? {
            let relative = path.strip_prefix(self.root())?.to_string_lossy();
            hash.update((relative.len() as u64).to_le_bytes());
            hash.update(relative.as_bytes());
            hash.update(sha256_file(path)?.as_bytes());
        }
        Ok(format!("{:x}", hash.finalize()))
    }
}
/// Float patches keep their precision: tensor bilinear antialiased resize of
/// shortest side, then centre crop. They do not pass through an 8-bit PNG/PIL path.
pub fn preprocess_float(raw: &Tensor, res: i64) -> Result<Tensor> {
    ensure!(
        raw.dim() == 3 && raw.size()[0] == 3 && raw.size()[1] > 0 && raw.size()[2] > 0 && res > 0,
        "expected positive RGB CHW image and resolution"
    );
    let (h, w) = (raw.size()[1], raw.size()[2]);
    let (height, width) = if h <= w {
        (res, w.checked_mul(res).context("resize overflow")? / h)
    } else {
        (h.checked_mul(res).context("resize overflow")? / w, res)
    };
    let resized = if (h, w) == (height, width) {
        raw.shallow_clone()
    } else {
        raw.unsqueeze(0)
            .internal_upsample_bilinear2d_aa([height, width], false, None, None)
            .squeeze_dim(0)
    };
    Ok(resized
        .narrow(
            1,
            ((height - res) as f64 / 2.).round_ties_even() as i64,
            res,
        )
        .narrow(2, ((width - res) as f64 / 2.).round_ties_even() as i64, res)
        .contiguous())
}
pub struct PatchFolder {
    root: PathBuf,
    manifest: Manifest,
    names: Vec<String>,
}
impl PatchFolder {
    pub fn open(root: &Path) -> Result<Self> {
        let root = root.canonicalize()?;
        let manifest: Manifest = serde_json::from_slice(&fs::read(root.join(FILE_NAME))?)?;
        manifest.validate()?;
        let names = manifest.classes.iter().map(|c| c.name.clone()).collect();
        Ok(Self {
            root,
            manifest,
            names,
        })
    }
}
impl TrainingImages for PatchFolder {
    fn class_names(&self) -> &[String] {
        &self.names
    }
    fn image_count(&self, class: usize) -> Result<usize> {
        Ok(self
            .manifest
            .classes
            .get(class)
            .context("patch class out of range")?
            .images
            .len())
    }
    fn raw_image(&self, class: usize, image: usize) -> Result<Tensor> {
        let image = self
            .manifest
            .classes
            .get(class)
            .context("patch class out of range")?
            .images
            .get(image)
            .context("patch index out of range")?;
        let path = self.root.join(&image.path).canonicalize()?;
        ensure!(
            path.starts_with(&self.root),
            "patch symlink escapes dataset directory"
        );
        let values = read_verified_npy(&path, image.shape_chw, &image.sha256)?;
        Ok(Tensor::from_slice(&values).reshape(image.shape_chw.map(|d| d as i64)))
    }
    fn content_identity(&self, class: usize) -> Result<String> {
        let c = self
            .manifest
            .classes
            .get(class)
            .context("patch class out of range")?;
        // Verify bytes even when a finished output might otherwise be skipped.
        for (i, _) in c.images.iter().enumerate() {
            let _ = self.raw_image(class, i)?;
        }
        json_identity(&self.manifest)
    }
}
#[cfg(feature = "blockflow")]
fn patch_identity(rgb: &blockflow::drifting_adapter::RgbPatch) -> Result<String> {
    json_identity((&rgb.sha256, &rgb.provenance))
}
#[cfg(feature = "blockflow")]
pub struct BlockflowImages {
    spec: blockflow::drifting_adapter::DatasetSpec,
    names: Vec<String>,
    hashes: Vec<Vec<String>>,
}
#[cfg(feature = "blockflow")]
impl BlockflowImages {
    pub fn open(path: &Path) -> Result<Self> {
        let spec = blockflow::drifting_adapter::DatasetSpec::open(&path.canonicalize()?)?;
        let names = spec.classes.iter().map(|c| c.name.clone()).collect();
        let mut hashes = Vec::new();
        // One bounded patch at a time. Freeze observed normalized content, not
        // paths alone, and verify it on subsequent reads; no image tensor cache.
        for class in &spec.classes {
            let mut current = Vec::new();
            for patch in &class.patches {
                current.push(patch_identity(&blockflow::drifting_adapter::read_patch(
                    patch,
                    spec.limits,
                )?)?);
            }
            hashes.push(current);
        }
        Ok(Self {
            spec,
            names,
            hashes,
        })
    }
}
#[cfg(feature = "blockflow")]
impl TrainingImages for BlockflowImages {
    fn class_names(&self) -> &[String] {
        &self.names
    }
    fn image_count(&self, class: usize) -> Result<usize> {
        Ok(self
            .spec
            .classes
            .get(class)
            .context("Blockflow class out of range")?
            .patches
            .len())
    }
    fn raw_image(&self, class: usize, image: usize) -> Result<Tensor> {
        let patch = self
            .spec
            .classes
            .get(class)
            .context("Blockflow class out of range")?
            .patches
            .get(image)
            .context("Blockflow patch out of range")?;
        let rgb = blockflow::drifting_adapter::read_patch(patch, self.spec.limits)?;
        ensure!(patch_identity(&rgb)?==self.hashes[class][image],"Blockflow patch changed after dataset content was frozen; use an immutable acquisition revision");
        Ok(Tensor::from_slice(&rgb.values).reshape(rgb.shape_chw.map(|d| d as i64)))
    }
    fn content_identity(&self, class: usize) -> Result<String> {
        ensure!(class < self.hashes.len(), "Blockflow class out of range");
        json_identity((&self.spec, &self.hashes))
    }
}
