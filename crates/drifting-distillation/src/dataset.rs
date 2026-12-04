//! ImageFolder input and PIL-compatible real-image preprocessing.
//!
//! Translates `src/datasets/__init__.py` at upstream
//! `9615f037562c2ea57cf163381d7103bd01a778a2` (see LICENSE-UPSTREAM).
//! The separable bilinear implementation below is independently expressed from
//! its sampling/filter definition and checked against Pillow 11.3.0 fixtures.
use anyhow::{bail, ensure, Context, Result};
use image::{DynamicImage, RgbImage};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tch::{Kind, Tensor};

/// Extensions accepted by torchvision's `IMG_EXTENSIONS` at the pinned revision.
pub const IMAGE_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "ppm", "bmp", "pgm", "tif", "tiff", "webp",
];

/// Stable class order is sorted directory-name order, matching upstream.
#[derive(Debug, Clone)]
pub struct ImageFolder {
    root: PathBuf,
    classes: Vec<String>,
    paths: Vec<Vec<PathBuf>>,
}
impl ImageFolder {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let mut classes = Vec::new();
        for entry in
            fs::read_dir(&root).with_context(|| format!("read image root {}", root.display()))?
        {
            let entry = entry?;
            // Path::is_dir follows directory symlinks, like os.scandir.is_dir.
            if entry.path().is_dir() {
                classes.push(
                    entry
                        .file_name()
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("class name is not UTF-8"))?,
                );
            }
        }
        classes.sort();
        let mut paths = Vec::with_capacity(classes.len());
        for class in &classes {
            let mut images = Vec::new();
            for entry in fs::read_dir(root.join(class))? {
                let path = entry?.path();
                if path
                    .extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|extension| {
                        IMAGE_EXTENSIONS
                            .iter()
                            .any(|allowed| extension.eq_ignore_ascii_case(allowed))
                    })
                {
                    // Upstream filters directory entries by suffix, not is_file;
                    // an invalid entry reports a decoder error when selected.
                    images.push(path);
                }
            }
            images.sort();
            paths.push(images);
        }
        Ok(Self {
            root,
            classes,
            paths,
        })
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn class_names(&self) -> &[String] {
        &self.classes
    }
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }
    pub fn image_paths(&self, class_idx: usize) -> Result<&[PathBuf]> {
        self.paths
            .get(class_idx)
            .map(Vec::as_slice)
            .with_context(|| {
                format!(
                    "class index {class_idx} outside {} classes",
                    self.classes.len()
                )
            })
    }
    pub fn load_class_image(&self, class_idx: usize, image_idx: usize, res: i64) -> Result<Tensor> {
        let path = self
            .image_paths(class_idx)?
            .get(image_idx)
            .with_context(|| format!("image index {image_idx} outside class {class_idx}"))?;
        load_image(path, res)
    }
}

/// Read RGB, resize the shorter side to `res`, center-crop, and return CPU f32
/// `[3,res,res]` in `[0,1]`, matching the pinned ClassFolder preprocessing.
///
/// PNG pixels and resize/crop arithmetic are compared exactly with Pillow.
/// JPEG entropy/IDCT implementations may differ by small decoded pixel values;
/// use shared decoded/canonical PNG inputs for strict cross-runtime fixtures.
pub fn load_image(path: impl AsRef<Path>, res: i64) -> Result<Tensor> {
    ensure!(
        res > 0 && res <= i64::from(u32::MAX),
        "image resolution must be a positive u32"
    );
    let path = path.as_ref();
    let decoded = image::ImageReader::open(path)
        .with_context(|| format!("open image {}", path.display()))?
        .with_guessed_format()?
        .decode()
        .with_context(|| format!("decode image {}", path.display()))?;
    let rgb = pil_rgb(decoded)?;
    let resized = resize_shorter(&rgb, res as u32)?;
    let crop = center_crop(&resized, res as u32)?;
    let result = Tensor::from_slice(crop.as_raw())
        .reshape([res, res, 3])
        .permute([2, 0, 1])
        .contiguous()
        .to_kind(Kind::Float)
        / 255.;
    Ok(result)
}

/// Decode PIL-compatible RGB without resize/crop, for RDED patch selection.
pub fn load_raw_image(path: impl AsRef<Path>) -> Result<Tensor> {
    let path = path.as_ref();
    let decoded = image::ImageReader::open(path)
        .with_context(|| format!("open image {}", path.display()))?
        .with_guessed_format()?
        .decode()
        .with_context(|| format!("decode image {}", path.display()))?;
    let rgb = pil_rgb(decoded)?;
    ensure!(rgb.width() > 0 && rgb.height() > 0, "empty image");
    Ok(Tensor::from_slice(rgb.as_raw())
        .reshape([i64::from(rgb.height()), i64::from(rgb.width()), 3])
        .permute([2, 0, 1])
        .contiguous()
        .to_kind(Kind::Float)
        / 255.)
}

fn pil_rgb(image: DynamicImage) -> Result<RgbImage> {
    match image {
        // PIL opens 16-bit grayscale PNG as an integer grayscale image and
        // converts to RGB by saturation, rather than rescaling the range.
        DynamicImage::ImageLuma16(gray) => {
            Ok(RgbImage::from_fn(gray.width(), gray.height(), |x, y| {
                let v = gray.get_pixel(x, y)[0].min(255) as u8;
                image::Rgb([v, v, v])
            }))
        }
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => {
            bail!(
                "floating-point RGB images need an explicit conversion before ImageFolder loading"
            )
        }
        other => Ok(other.to_rgb8()),
    }
}

/// Pillow's bilinear filter is antialiased when reducing. Coefficients are
/// normalized, rounded to signed fixed point with 22 fractional bits, and each
/// horizontal/vertical pass rounds its u8 result independently.
const FILTER_BITS: u32 = 22;
const FILTER_ONE: i64 = 1 << FILTER_BITS;
#[derive(Debug)]
struct Weights {
    start: u32,
    coefficients: Vec<i64>,
}

fn bilinear_weights(input: u32, output: u32) -> Vec<Weights> {
    let scale = f64::from(input) / f64::from(output);
    let width = scale.max(1.);
    (0..output)
        .map(|index| {
            let center = (f64::from(index) + 0.5) * scale;
            // Conversion truncates toward zero, matching the boundary calculation.
            let begin = ((center - width + 0.5) as i64).max(0) as u32;
            let end = ((center + width + 0.5) as i64).clamp(0, i64::from(input)) as u32;
            let mut coefficients: Vec<f64> = (begin..end)
                .map(|position| (1. - ((f64::from(position) - center + 0.5) / width).abs()).max(0.))
                .collect();
            let sum: f64 = coefficients.iter().sum();
            for value in &mut coefficients {
                *value /= sum;
            }
            Weights {
                start: begin,
                coefficients: coefficients
                    .into_iter()
                    .map(|value| (value * FILTER_ONE as f64 + 0.5) as i64)
                    .collect(),
            }
        })
        .collect()
}

fn resized(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage> {
    ensure!(width > 0 && height > 0, "empty resize extent");
    let horizontal = if width == image.width() {
        image.clone()
    } else {
        let weights = bilinear_weights(image.width(), width);
        let mut output = RgbImage::new(width, image.height());
        for (x, weights) in weights.iter().enumerate() {
            for y in 0..image.height() {
                let mut rgb = [0u8; 3];
                for (c, result) in rgb.iter_mut().enumerate() {
                    let mut value = FILTER_ONE / 2;
                    for (offset, &weight) in weights.coefficients.iter().enumerate() {
                        value += i64::from(image.get_pixel(weights.start + offset as u32, y)[c])
                            * weight;
                    }
                    *result = (value >> FILTER_BITS).clamp(0, 255) as u8;
                }
                output.put_pixel(x as u32, y, image::Rgb(rgb));
            }
        }
        output
    };
    if height == horizontal.height() {
        return Ok(horizontal);
    }
    let weights = bilinear_weights(horizontal.height(), height);
    let mut output = RgbImage::new(width, height);
    for (y, weights) in weights.iter().enumerate() {
        for x in 0..width {
            let mut rgb = [0u8; 3];
            for (c, result) in rgb.iter_mut().enumerate() {
                let mut value = FILTER_ONE / 2;
                for (offset, &weight) in weights.coefficients.iter().enumerate() {
                    value += i64::from(horizontal.get_pixel(x, weights.start + offset as u32)[c])
                        * weight;
                }
                *result = (value >> FILTER_BITS).clamp(0, 255) as u8;
            }
            output.put_pixel(x, y as u32, image::Rgb(rgb));
        }
    }
    Ok(output)
}

fn resize_shorter(image: &RgbImage, res: u32) -> Result<RgbImage> {
    let (width, height) = image.dimensions();
    ensure!(width > 0 && height > 0, "empty input image");
    let (out_width, out_height) = if width <= height {
        (
            res,
            u32::try_from(u64::from(res) * u64::from(height) / u64::from(width))?,
        )
    } else {
        (
            u32::try_from(u64::from(res) * u64::from(width) / u64::from(height))?,
            res,
        )
    };
    resized(image, out_width, out_height)
}

/// `round(difference / 2)` with Python's ties-to-even convention.
fn crop_offset(difference: u32) -> u32 {
    difference / 2 + u32::from(difference % 4 == 3)
}
fn center_crop(image: &RgbImage, res: u32) -> Result<RgbImage> {
    ensure!(
        image.width() >= res && image.height() >= res,
        "center crop exceeds resized image"
    );
    Ok(image::imageops::crop_imm(
        image,
        crop_offset(image.width() - res),
        crop_offset(image.height() - res),
        res,
        res,
    )
    .to_image())
}
