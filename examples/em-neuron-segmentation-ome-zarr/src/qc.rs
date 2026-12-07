//! Quality-control images: orthogonal sections of a volume, optionally with a
//! label overlay, written as PNG for quick inspection.

use std::path::Path;

use blockflow::{Error, Result};
use image::{Rgb, RgbImage};
use ndarray::{ArrayView2, ArrayView3, Axis};

/// A plane of a volume: `Axis(0)` = xy at a z, `Axis(1)` = xz at a y,
/// `Axis(2)` = yz at an x (transposed so z runs vertically in all of them).
pub fn section<T: Copy>(volume: ArrayView3<'_, T>, axis: usize, index: usize) -> ArrayView2<'_, T> {
    volume.index_axis_move(Axis(axis), index)
}

/// A deterministic, saturated colour per label id; 0 is black. The hue comes
/// from a hash of the id and saturation and value stay high, so no label is
/// drawn in a grey that could be mistaken for unlabelled.
pub fn label_colour(label: u32) -> [u8; 3] {
    if label == 0 {
        return [0, 0, 0];
    }
    let mut x = label.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    let hue = (x as f64 / u32::MAX as f64 * 6.0) % 6.0;
    let saturation = 0.65 + 0.35 * ((x >> 8) & 0xff) as f64 / 255.0;
    let value = 0.75 + 0.25 * ((x >> 16) & 0xff) as f64 / 255.0;
    let c = value * saturation;
    let h = hue % 2.0 - 1.0;
    let xx = c * (1.0 - h.abs());
    let (r, g, b) = match hue as u32 {
        0 => (c, xx, 0.0),
        1 => (xx, c, 0.0),
        2 => (0.0, c, xx),
        3 => (0.0, xx, c),
        4 => (xx, 0.0, c),
        _ => (c, 0.0, xx),
    };
    let m = value - c;
    [
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
    ]
}

/// Grey image from f64 values mapped linearly through `[low, high]`.
pub fn grey(plane: ArrayView2<'_, f64>, low: f64, high: f64) -> RgbImage {
    let (rows, cols) = plane.dim();
    let span = (high - low).max(1e-12);
    RgbImage::from_fn(cols as u32, rows as u32, |x, y| {
        let v = ((plane[[y as usize, x as usize]] - low) / span).clamp(0.0, 1.0);
        let g = (v * 255.0) as u8;
        Rgb([g, g, g])
    })
}

/// Blend label colours over a grey image; label boundaries are drawn opaque.
pub fn overlay(base: &mut RgbImage, labels: ArrayView2<'_, u32>, alpha: f64) {
    let (rows, cols) = labels.dim();
    for y in 0..rows {
        for x in 0..cols {
            let label = labels[[y, x]];
            if label == 0 {
                continue;
            }
            let edge = (x + 1 < cols && labels[[y, x + 1]] != label)
                || (y + 1 < rows && labels[[y + 1, x]] != label);
            let colour = label_colour(label);
            let pixel = base.get_pixel_mut(x as u32, y as u32);
            let a = if edge { 1.0 } else { alpha };
            for c in 0..3 {
                pixel.0[c] = ((1.0 - a) * pixel.0[c] as f64 + a * colour[c] as f64) as u8;
            }
        }
    }
}

/// Nearest-neighbour vertical stretch, so an xz section with z spacing `s`
/// shows true proportions.
pub fn stretch_rows(image: &RgbImage, factor: u32) -> RgbImage {
    if factor <= 1 {
        return image.clone();
    }
    RgbImage::from_fn(image.width(), image.height() * factor, |x, y| {
        *image.get_pixel(x, y / factor)
    })
}

/// Stack images vertically with a separator.
pub fn stack(images: &[RgbImage]) -> RgbImage {
    let width = images.iter().map(|i| i.width()).max().unwrap_or(1);
    let height: u32 = images.iter().map(|i| i.height() + 4).sum();
    let mut out = RgbImage::from_pixel(width, height.max(1), Rgb([255, 0, 255]));
    let mut top = 0;
    for image in images {
        image::imageops::overlay(&mut out, image, 0, top as i64);
        top += image.height() + 4;
    }
    out
}

pub fn save(image: &RgbImage, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(Error::backend)?;
    }
    image.save(path).map_err(Error::backend)
}

/// xy at mid-z, plus xz at mid-y stretched by the z spacing, with an optional
/// label overlay — the standard sheet for every crop result.
pub fn sheet(
    values: ArrayView3<'_, f64>,
    labels: Option<ArrayView3<'_, u32>>,
    z_stretch: u32,
    range: (f64, f64),
) -> RgbImage {
    let [z, y, _] = [values.shape()[0], values.shape()[1], values.shape()[2]];
    let mut xy = grey(section(values, 0, z / 2), range.0, range.1);
    let mut xz = grey(section(values, 1, y / 2), range.0, range.1);
    if let Some(labels) = labels {
        overlay(&mut xy, section(labels, 0, z / 2), 0.35);
        overlay(&mut xz, section(labels, 1, y / 2), 0.35);
    }
    stack(&[xy, stretch_rows(&xz, z_stretch)])
}
