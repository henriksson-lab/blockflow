// SPDX-License-Identifier: MIT
use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tiff::decoder::{Decoder, DecodingResult};
use tiff::encoder::{colortype::Gray16, Compression, TiffEncoder};

use crate::run::InputFiles;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Grid {
    pub(crate) tile_size_xy: [usize; 2],
    pub(crate) tiles_xy: [usize; 2],
    pub(crate) cycles: Vec<Cycle>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Cycle {
    pub(crate) signals: Vec<PathBuf>,
    pub(crate) dapi: Option<PathBuf>,
}

pub(crate) fn read_plane(path: &Path, inputs: &mut InputFiles) -> Result<([usize; 2], Vec<u16>)> {
    let bytes = inputs.read(path)?;
    let mut image =
        Decoder::new(Cursor::new(bytes)).with_context(|| format!("opening {}", path.display()))?;
    let (width, height) = image.dimensions()?;
    ensure!(
        !image.more_images(),
        "{} must be a single projected TIFF plane",
        path.display()
    );
    let pixels = match image.read_image()? {
        DecodingResult::U16(values) => values,
        DecodingResult::U8(values) => values
            .into_iter()
            .map(|value| u16::from(value) * 257)
            .collect(),
        _ => bail!("{} must contain unsigned grayscale pixels", path.display()),
    };
    let shape = [width as usize, height as usize];
    ensure!(
        matches!(image.colortype()?, tiff::ColorType::Gray(8 | 16))
            && shape[0] > 0
            && shape[1] > 0
            && shape[0].checked_mul(shape[1]) == Some(pixels.len()),
        "{} must contain one nonempty grayscale plane",
        path.display()
    );
    Ok((shape, pixels))
}

struct Tile {
    name: String,
    origin: [usize; 2],
    primary: Vec<Value>,
    nuclei: Vec<Value>,
}

pub(crate) fn prepare(
    grid: &Grid,
    source: &Path,
    dir: &Path,
    channels: usize,
    register: bool,
    fields: &[String],
    inputs: &mut InputFiles,
) -> Result<()> {
    let [tw, th] = grid.tile_size_xy;
    let [columns, rows] = grid.tiles_xy;
    ensure!(
        tw > 0 && th > 0 && columns > 0 && rows > 0,
        "tile size and grid must be positive"
    );
    let canvas = [
        tw.checked_mul(columns).context("grid width overflow")?,
        th.checked_mul(rows).context("grid height overflow")?,
    ];
    let tile_len = tw.checked_mul(th).context("tile size overflow")?;
    let total_tiles = rows.checked_mul(columns).context("tile count overflow")?;
    let width = u32::try_from(tw)?;
    let height = u32::try_from(th)?;
    ensure!(
        !grid.cycles.is_empty()
            && grid
                .cycles
                .iter()
                .all(|cycle| cycle.signals.len() == channels),
        "provide one TIFF per declared color in each cycle"
    );
    let mut tiles = (0..total_tiles)
        .filter_map(|index| {
            let name = format!("fov_{index:03}");
            (fields.is_empty() || fields.contains(&name)).then_some(Tile {
                name,
                origin: [(index % columns) * tw, (index / columns) * th],
                primary: Vec::new(),
                nuclei: Vec::new(),
            })
        })
        .collect::<Vec<_>>();
    for field in fields {
        ensure!(
            tiles.iter().any(|tile| &tile.name == field),
            "unknown grid field {field}"
        );
    }
    let mut padded = vec![0_u16; tile_len];
    for (r, cycle) in grid.cycles.iter().enumerate() {
        let dapi = if register {
            Some(
                cycle
                    .dapi
                    .as_ref()
                    .with_context(|| format!("cycle {} needs a DAPI TIFF", r + 1))?,
            )
        } else {
            None
        };
        let signals = cycle
            .signals
            .iter()
            .enumerate()
            .map(|(c, path)| ("primary", c, path));
        let nuclei = dapi.into_iter().map(|path| ("nuclei", 0, path));
        for (kind, c, path) in signals.chain(nuclei) {
            let ([sw, sh], pixels) = read_plane(&source.join(path), inputs)?;
            ensure!(
                sw <= canvas[0] && sh <= canvas[1],
                "{} is larger than the declared input grid",
                path.display()
            );
            for tile in &mut tiles {
                let [x, y] = tile.origin;
                padded.fill(0);
                let copy_width = sw.saturating_sub(x).min(tw);
                let copy_height = sh.saturating_sub(y).min(th);
                if copy_width > 0 {
                    for dy in 0..copy_height {
                        let offset = (y + dy) * sw + x;
                        padded[dy * tw..dy * tw + copy_width]
                            .copy_from_slice(&pixels[offset..offset + copy_width]);
                    }
                }
                let filename = format!("{kind}-{}-r{r}-c{c}.tif", tile.name);
                TiffEncoder::new(File::create(dir.join(&filename))?)?
                    .with_compression(Compression::Lzw)
                    .write_image::<Gray16>(width, height, &padded)?;
                let plane = json!({
                    "file": filename,
                    "indices": {"c":c,"r":r,"z":0},
                    "coordinates": {"xc":[x,x+tw],"yc":[y,y+th]}
                });
                match kind {
                    "primary" => tile.primary.push(plane),
                    _ => tile.nuclei.push(plane),
                }
            }
        }
    }
    let mut write_manifest = |kind, colors| -> Result<()> {
        let mut contents = serde_json::Map::new();
        for tile in &mut tiles {
            let filename = format!("{kind}-{}.json", tile.name);
            let records = if kind == "primary" {
                &tile.primary
            } else {
                &tile.nuclei
            };
            fs::write(
                dir.join(&filename),
                serde_json::to_vec(&json!({
                    "shape": {"c":colors,"r":grid.cycles.len(),"z":1},
                    "tiles": records
                }))?,
            )?;
            contents.insert(tile.name.clone(), json!(filename));
        }
        fs::write(
            dir.join(format!("{kind}.json")),
            serde_json::to_vec(&json!({"contents": contents}))?,
        )?;
        Ok(())
    };
    write_manifest("primary", channels)?;
    if register {
        write_manifest("nuclei", 1)?;
    }
    fs::write(
        dir.join("experiment.json"),
        serde_json::to_vec(&json!({
            "images": {"primary":"primary.json","nuclei":"nuclei.json"}
        }))?,
    )?;
    Ok(())
}
