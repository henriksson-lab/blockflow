// SPDX-License-Identifier: MIT
//
// A ladder of small .ims files for checking Imaris compatibility one feature
// at a time (see the README.txt the ladder directory gets):
//
//     cargo run --release --example ims_ladder -- OUT_DIR [RUNG ...] [--zarr IN.ome.zarr]
//
// Rungs (all of them when none is named):
//   L1  64^3 u8, 1 channel, 1 time point, 1 level, no compression
//   L2  as L1 with gzip 2
//   L3  256^3 u8, full pyramid (3 levels), gzip 2
//   L4  128^3 u16, 2 channels, pyramid, gzip 2
//   L5  a 256^3 crop of --zarr (all channels, level 0), pyramid, gzip 2
//   L7  64^3 u8, 3 time points 60 s apart, gzip 2
//   L8  64^3 f32, gzip 2
//   L9  64^3 u32, gzip 2
//   bisect  L1's content once per object-header style, into OUT_DIR/bisect:
//           B0 none of the libhdf5-style options, B1-B6 one option each,
//           X1-X6 all but one, BZ all (the default)
// The synthetic volumes are the same function of (z, y, x) everywhere: a
// bright ball, a dimmer shell, a ramp in x and a 8-voxel grid in y/z, so
// orientation and scaling are visible in Imaris.

use std::path::{Path, PathBuf};

use blockflow::error::{Error, Result};
use blockflow::region::{Region, RegionSource};
use blockflow_ims::{
    write_ims_series, ArraySource, HeaderStyle, ImsElement, ImsMetadata, ImsOptions,
    OmeZarrChannel, OmeZarrExport,
};
use ndarray::{Array3, ArrayD};

/// Phantom value in 0..=1 at voxel (z, y, x) of an n^3 cube, channel c, time t.
fn phantom(z: usize, y: usize, x: usize, n: usize, c: usize, t: usize) -> f64 {
    let h = n as f64 / 2.0;
    // The ball moves +x by n/8 per time point; channel 1 is the shell only.
    let cx = h + (t as f64) * n as f64 / 8.0 - if t > 0 { n as f64 / 8.0 } else { 0.0 };
    let (dz, dy, dx) = (z as f64 - h, y as f64 - h * 0.8, x as f64 - cx);
    let r = (dz * dz + dy * dy + dx * dx).sqrt() / n as f64;
    let ball = if r < 0.2 { 1.0 } else { 0.0 };
    let shell = if (0.28..0.33).contains(&r) { 0.6 } else { 0.0 };
    let ramp = 0.25 * x as f64 / n as f64;
    let grid = if y % 8 == 0 && z % 8 == 0 { 0.15 } else { 0.0 };
    let v: f64 = if c == 0 {
        ball + ramp + grid
    } else {
        shell + 0.5 * ramp
    };
    v.min(1.0)
}

fn volume<T: ImsElement>(n: usize, c: usize, t: usize, to: impl Fn(f64) -> T) -> Array3<T> {
    Array3::from_shape_fn((n, n, n), |(z, y, x)| to(phantom(z, y, x, n, c, t)))
}

struct Rung<'a> {
    name: &'a str,
    file: &'a str,
    options: ImsOptions,
    out: &'a Path,
}

fn options(gzip: u32, max_levels: Option<usize>) -> ImsOptions {
    ImsOptions {
        gzip_level: gzip,
        max_levels,
        ..ImsOptions::default()
    }
}

fn metadata(name: &str, channels: usize) -> ImsMetadata {
    let mut m = ImsMetadata::plain(channels);
    m.name = name.to_string();
    m.voxel_size_um = [2.0, 1.0, 1.0];
    m.recording_date = Some("2026-12-10 12:00:00.000".into());
    m
}

/// Write `volumes[t][c]` and report the file.
fn write<T: ImsElement + Clone + Send + Sync>(
    rung: &Rung,
    volumes: &[Vec<ArrayD<T>>],
    metadata: &ImsMetadata,
) -> Result<()> {
    let arrays: Vec<Vec<ArraySource<T>>> = volumes
        .iter()
        .map(|row| row.iter().map(|a| ArraySource::new(a.view())).collect())
        .collect();
    let sources: Vec<Vec<&dyn RegionSource<T>>> = arrays
        .iter()
        .map(|row| row.iter().map(|s| s as &dyn RegionSource<T>).collect())
        .collect();
    let path = rung.out.join(rung.file);
    let report = write_ims_series(&path, &sources, metadata, &rung.options)?;
    println!(
        "{} {}: levels {:?}, chunks {:?}, {} bytes",
        rung.name,
        path.display(),
        report.level_sizes,
        report.chunk_shapes,
        report.file_bytes
    );
    Ok(())
}

/// A box of another source.
struct Crop<'a, T> {
    inner: &'a OmeZarrChannel<T>,
    start: [usize; 3],
    shape: Vec<usize>,
}

impl<T: Clone + Send + Sync + blockflow::voxels::VoxelElement> RegionSource<T> for Crop<'_, T>
where
    OmeZarrChannel<T>: RegionSource<T>,
{
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn read_region(&self, region: &Region) -> Result<ArrayD<T>> {
        let start: Vec<usize> = (0..3).map(|a| region.start[a] + self.start[a]).collect();
        self.inner.read_region(&Region::new(&start, &region.shape))
    }
}

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err(Error::invalid("build with --release"));
    }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut zarr: Option<PathBuf> = None;
    if let Some(i) = args.iter().position(|a| a == "--zarr") {
        zarr = Some(PathBuf::from(
            args.get(i + 1)
                .ok_or_else(|| Error::invalid("--zarr PATH"))?,
        ));
        args.drain(i..i + 2);
    }
    let out = PathBuf::from(
        args.first()
            .ok_or_else(|| Error::invalid("usage: ims_ladder OUT_DIR [RUNG ...] [--zarr IN]"))?,
    );
    std::fs::create_dir_all(&out).map_err(|e| Error::invalid(format!("{}: {e}", out.display())))?;
    let wanted: Vec<String> = args[1..].to_vec();
    let want = |r: &str| wanted.is_empty() || wanted.iter().any(|w| w == r);
    let u8v = |v: f64| (v * 255.0).round() as u8;
    let u16v = |v: f64| (v * 4000.0).round() as u16;

    if wanted.iter().any(|w| w == "bisect") {
        let dir = out.join("bisect");
        std::fs::create_dir_all(&dir)
            .map_err(|e| Error::invalid(format!("{}: {e}", dir.display())))?;
        let all = HeaderStyle::libhdf5();
        let none = HeaderStyle::default();
        type Toggle = fn(&mut HeaderStyle, bool);
        let options_list: [(&str, Toggle); 6] = [
            ("timestamps", |s, on| s.timestamps = on),
            ("attrinfo", |s, on| s.attr_info = on),
            ("constflags", |s, on| s.constant_flags = on),
            ("chunk0", |s, on| {
                s.group_chunk0_reserve = if on { 1024 } else { 0 }
            }),
            ("compoundv3", |s, on| s.compound_v3 = on),
            ("maxdims", |s, on| s.max_dims = on),
        ];
        let mut variants: Vec<(String, HeaderStyle)> = vec![("B0_none".into(), none)];
        for (i, (label, toggle)) in options_list.iter().enumerate() {
            let mut style = none;
            toggle(&mut style, true);
            variants.push((format!("B{}_only_{label}", i + 1), style));
        }
        for (i, (label, toggle)) in options_list.iter().enumerate() {
            let mut style = all;
            toggle(&mut style, false);
            variants.push((format!("X{}_all_but_{label}", i + 1), style));
        }
        variants.push(("BZ_all".into(), all));
        let volume = volume(64, 0, 0, u8v).into_dyn();
        for (label, style) in variants {
            let file = format!("{label}.ims");
            let rung = Rung {
                name: &label,
                file: &file,
                options: ImsOptions {
                    header_style: style,
                    ..options(0, Some(1))
                },
                out: &dir,
            };
            write(&rung, &[vec![volume.clone()]], &metadata("L1", 1))?;
        }
    }
    if want("L1") {
        let rung = Rung {
            name: "L1",
            file: "L1_64cube_u8_raw.ims",
            options: options(0, Some(1)),
            out: &out,
        };
        write(
            &rung,
            &[vec![volume(64, 0, 0, u8v).into_dyn()]],
            &metadata("L1", 1),
        )?;
    }
    if want("L2") {
        let rung = Rung {
            name: "L2",
            file: "L2_64cube_u8_gzip.ims",
            options: options(2, Some(1)),
            out: &out,
        };
        write(
            &rung,
            &[vec![volume(64, 0, 0, u8v).into_dyn()]],
            &metadata("L2", 1),
        )?;
    }
    if want("L3") {
        let rung = Rung {
            name: "L3",
            file: "L3_256cube_u8_pyramid.ims",
            options: options(2, None),
            out: &out,
        };
        write(
            &rung,
            &[vec![volume(256, 0, 0, u8v).into_dyn()]],
            &metadata("L3", 1),
        )?;
    }
    if want("L4") {
        let rung = Rung {
            name: "L4",
            file: "L4_128cube_u16_2ch.ims",
            options: options(2, None),
            out: &out,
        };
        let row = vec![
            volume(128, 0, 0, u16v).into_dyn(),
            volume(128, 1, 0, u16v).into_dyn(),
        ];
        write(&rung, &[row], &metadata("L4", 2))?;
    }
    if want("L5") {
        let zarr = zarr
            .as_ref()
            .ok_or_else(|| Error::invalid("L5 needs --zarr"))?;
        let export = OmeZarrExport::open(zarr, 0)?;
        let channels: Vec<OmeZarrChannel<u16>> = export.channels::<u16>(0);
        let full = channels[0].shape().to_vec();
        let n = 256usize;
        let start = [0, 1, 2].map(|a| full[a].saturating_sub(n) / 2);
        let shape: Vec<usize> = (0..3).map(|a| n.min(full[a])).collect();
        let crops: Vec<Crop<u16>> = channels
            .iter()
            .map(|c| Crop {
                inner: c,
                start,
                shape: shape.clone(),
            })
            .collect();
        let row: Vec<&dyn RegionSource<u16>> =
            crops.iter().map(|c| c as &dyn RegionSource<u16>).collect();
        let mut meta = export.metadata.clone();
        meta.name = format!("{} crop {start:?}+{shape:?}", meta.name);
        for a in 0..3 {
            meta.origin_um[a] += start[a] as f64 * meta.voxel_size_um[a];
        }
        let path = out.join("L5_H2457_10_crop256_u16_2ch.ims");
        let report = write_ims_series(&path, &[row], &meta, &options(2, None))?;
        println!(
            "L5 {}: levels {:?}, {} bytes",
            path.display(),
            report.level_sizes,
            report.file_bytes
        );
    }
    if want("L7") {
        let rung = Rung {
            name: "L7",
            file: "L7_64cube_u8_3timepoints.ims",
            options: options(2, None),
            out: &out,
        };
        let rows: Vec<Vec<ArrayD<u8>>> = (0..3)
            .map(|t| vec![volume(64, 0, t, u8v).into_dyn()])
            .collect();
        let mut meta = metadata("L7", 1);
        meta.time_interval_s = 60.0;
        write(&rung, &rows, &meta)?;
    }
    if want("L8") {
        let rung = Rung {
            name: "L8",
            file: "L8_64cube_f32.ims",
            options: options(2, None),
            out: &out,
        };
        write(
            &rung,
            &[vec![volume(64, 0, 0, |v| (v * 1000.0) as f32).into_dyn()]],
            &metadata("L8", 1),
        )?;
    }
    if want("L9") {
        let rung = Rung {
            name: "L9",
            file: "L9_64cube_u32.ims",
            options: options(2, None),
            out: &out,
        };
        write(
            &rung,
            &[vec![
                volume(64, 0, 0, |v| (v * 100000.0).round() as u32).into_dyn()
            ]],
            &metadata("L9", 1),
        )?;
    }
    Ok(())
}
