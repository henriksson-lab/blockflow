// SPDX-License-Identifier: MIT
//! End-to-end runs of the example on synthetic uint16 fixtures.
//!
//! * A two-time, three-channel image with the same column stripes in every
//!   volume, destriped for a reordered channel subset: the `t, c, z, y, x`
//!   layout, channel metadata, that each volume lands in its own `(t, c)` slot,
//!   that the stripes are removed and that scratch is cleaned up.
//! * A 72-plane image with streaks through depth that multiply the signal,
//!   destriped on z-y planes in the multiplicative domain: z is halved for
//!   level 1.
//! * A 2-D `y, x` image, read as one plane.
//! * A run that fails part-way, which must leave neither output nor scratch.
//!
//! Every output is checked for each level's transforms and for each coarse
//! level being the rounded window means of the level above.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use blockflow::zarr_env::Compression;
use blockflow::zarr_layout::StorageLayout;
use blockflow::Dtype;
use serde_json::{json, Value};
use zarrs::array::{Array as ZarrArray, ArraySubset};
use zarrs::filesystem::FilesystemStore;

const SHAPE: [usize; 5] = [2, 3, 12, 144, 130];
/// The fixtures' level-0 voxel size and origin, `z, y, x`.
const VOXEL: [f64; 3] = [2.0, 0.5, 0.5];
const ORIGIN: [f64; 3] = [1.0, 0.25, 0.25];

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "blockflow-destripe-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn stripe(x: usize) -> f64 {
    if (x * 7919).is_multiple_of(11) {
        40.0 * if x.is_multiple_of(2) { 1.0 } else { -1.0 }
    } else {
        0.0
    }
}

/// Volume `(t, c)` without stripes: a level that identifies it, plus texture.
fn clean(t: usize, c: usize, z: usize, y: usize, x: usize) -> f64 {
    let _ = z;
    300.0
        + 100.0 * c as f64
        + 37.0 * t as f64
        + 15.0 * ((y as f64) / 6.0 + c as f64).sin() * ((x as f64) / 5.0 + t as f64).cos()
}

/// Write a uint16 OME-Zarr image with `axes` (names, the spatial ones in
/// `z, y, x` order) of `shape`, the value at each index from `value`, and the
/// fixtures' voxel size and origin.
fn write_image(root: &Path, axes: &[&str], shape: &[usize], value: impl Fn(&[usize]) -> f64) {
    let level = root.join("0");
    std::fs::create_dir_all(&level).unwrap();
    let chunk: Vec<usize> = axes
        .iter()
        .zip(shape)
        .map(|(&a, &n)| match a {
            "t" | "c" => 1,
            "z" => n.min(6),
            _ => n.min(64),
        })
        .collect();
    let metadata = StorageLayout::chunked(chunk, Compression::for_dtype(Dtype::U16))
        .array_metadata(shape, Dtype::U16, json!(0), Some(json!(axes)))
        .unwrap();
    std::fs::write(
        level.join("zarr.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    let count: usize = shape.iter().product();
    let mut index = vec![0; shape.len()];
    let mut data = Vec::with_capacity(count);
    for flat in 0..count {
        let mut rest = flat;
        for (slot, &n) in index.iter_mut().zip(shape).rev() {
            *slot = rest % n;
            rest /= n;
        }
        data.push(value(&index).round() as u16);
    }
    let array = ZarrArray::open(Arc::new(FilesystemStore::new(&level).unwrap()), "/").unwrap();
    let subset = ArraySubset::new_with_start_shape(
        vec![0; shape.len()],
        shape.iter().map(|&v| v as u64).collect(),
    )
    .unwrap();
    array.store_array_subset(&subset, &data).unwrap();
    let spatial = axes.iter().filter(|a| ["z", "y", "x"].contains(a)).count();
    let pick = |v: [f64; 3], other: f64| -> Vec<f64> {
        axes.iter()
            .map(|&a| match a {
                "z" => v[0],
                "y" => v[1],
                "x" => v[2],
                _ => other,
            })
            .collect()
    };
    assert!(spatial >= 2);
    let axes: Vec<Value> = axes
        .iter()
        .map(|&a| match a {
            "t" => json!({"name": "t", "type": "time"}),
            "c" => json!({"name": "c", "type": "channel"}),
            _ => json!({"name": a, "type": "space", "unit": "micrometer"}),
        })
        .collect();
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "version": "0.5",
        "multiscales": [{"name": "fixture", "axes": axes,
            "datasets": [{"path": "0", "coordinateTransformations": [
                {"type": "scale", "scale": pick(VOXEL, 1.0)},
                {"type": "translation", "translation": pick(ORIGIN, 0.0)}]}]}],
        "omero": {"channels": [{"label": "A"}, {"label": "B"}, {"label": "C"}]}}}});
    std::fs::write(root.join("zarr.json"), serde_json::to_vec(&group).unwrap()).unwrap();
}

fn write_fixture(root: &Path) {
    write_image(root, &["t", "c", "z", "y", "x"], &SHAPE, |i| {
        clean(i[0], i[1], i[2], i[3], i[4]) + stripe(i[4])
    });
}

fn read_level(root: &Path, level: usize) -> (Vec<u64>, Vec<u16>) {
    let array = ZarrArray::open(
        Arc::new(FilesystemStore::new(root.join(level.to_string())).unwrap()),
        "/",
    )
    .unwrap();
    let shape = array.shape().to_vec();
    let subset = ArraySubset::new_with_start_shape(vec![0; 5], shape.clone()).unwrap();
    (
        shape,
        array.retrieve_array_subset::<Vec<u16>>(&subset).unwrap(),
    )
}

fn run(input: &Path, out: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_blockflow-destripe-ome-zarr"))
        .args([
            "--input",
            input.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .args(args)
        .output()
        .unwrap()
}

fn succeeded(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn scratch(out: &Path) -> PathBuf {
    PathBuf::from(format!("{}.work", out.display()))
}

/// The output's levels: each one's shape is level 0's divided by `factors`
/// (cumulative per level, `z, y, x`), its scale is the fixture's voxel size
/// times them and its translation puts its first voxel's centre at the
/// centre of the window it averages; and each coarse level holds the rounded
/// means of complete windows of the stored level above.
fn check_levels(out: &Path, factors: &[[usize; 3]], voxel: [f64; 3], origin: [f64; 3]) {
    let group: Value =
        serde_json::from_slice(&std::fs::read(out.join("zarr.json")).unwrap()).unwrap();
    let datasets = group["attributes"]["ome"]["multiscales"][0]["datasets"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(datasets.len(), factors.len() + 1, "{datasets:?}");
    let mut cumulative = [1usize; 3];
    let (mut shape, mut values) = read_level(out, 0);
    for (level, dataset) in datasets.iter().enumerate() {
        assert_eq!(dataset["path"], json!(level.to_string()));
        if level > 0 {
            let f = factors[level - 1];
            for a in 0..3 {
                cumulative[a] *= f[a];
            }
            let (coarse_shape, coarse) = read_level(out, level);
            let want_shape: Vec<u64> = (0..5)
                .map(|a| {
                    if a < 2 {
                        shape[a]
                    } else {
                        shape[a] / f[a - 2] as u64
                    }
                })
                .collect();
            assert_eq!(coarse_shape, want_shape, "level {level}");
            let [n0, n1, n2, n3, n4] = [0, 1, 2, 3, 4].map(|a| shape[a] as usize);
            let [_, _, m2, m3, m4] = [0, 1, 2, 3, 4].map(|a| coarse_shape[a] as usize);
            for t in 0..n0 {
                for c in 0..n1 {
                    for z in 0..m2 {
                        for y in 0..m3 {
                            for x in 0..m4 {
                                let mut sum = 0.0;
                                for dz in 0..f[0] {
                                    for dy in 0..f[1] {
                                        for dx in 0..f[2] {
                                            let (zz, yy, xx) =
                                                (z * f[0] + dz, y * f[1] + dy, x * f[2] + dx);
                                            sum += values
                                                [(((t * n1 + c) * n2 + zz) * n3 + yy) * n4 + xx]
                                                as f64;
                                        }
                                    }
                                }
                                let mean = sum / (f[0] * f[1] * f[2]) as f64;
                                let got =
                                    coarse[(((t * n1 + c) * m2 + z) * m3 + y) * m4 + x] as f64;
                                assert!(
                                    (got - mean).abs() <= 0.5 + 1e-9,
                                    "level {level} at {:?}: {got}, window mean {mean}",
                                    [t, c, z, y, x]
                                );
                            }
                        }
                    }
                }
            }
            (shape, values) = (coarse_shape, coarse);
        }
        let scale: Vec<f64> = (0..3).map(|a| voxel[a] * cumulative[a] as f64).collect();
        let offset: Vec<f64> = (0..3)
            .map(|a| origin[a] + (cumulative[a] as f64 - 1.0) / 2.0 * voxel[a])
            .collect();
        assert_eq!(
            dataset["coordinateTransformations"],
            json!([{"type":"scale","scale":[1.0,1.0,scale[0],scale[1],scale[2]]},
                   {"type":"translation","translation":[0.0,0.0,offset[0],offset[1],offset[2]]}]),
            "level {level}"
        );
    }
}

#[test]
fn channels_and_time_points_are_destriped_into_one_5d_pyramid() {
    let dir = Directory::new();
    let input = dir.0.join("in.ome.zarr");
    let out = dir.0.join("out.ome.zarr");
    write_fixture(&input);
    let output = run(
        &input,
        &out,
        &[
            "--channels",
            "2,0",
            "--plane",
            "yx",
            "--method",
            "wavelet",
            "--along",
            "0",
            "--levels",
            "4",
            "--workers",
            "2",
        ],
    );
    succeeded(&output);
    assert!(!scratch(&out).exists(), "scratch is removed");

    let group: Value =
        serde_json::from_slice(&std::fs::read(out.join("zarr.json")).unwrap()).unwrap();
    let ome = &group["attributes"]["ome"];
    let axes: Vec<&str> = ome["multiscales"][0]["axes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["name"].as_str().unwrap())
        .collect();
    assert_eq!(axes, ["t", "c", "z", "y", "x"]);
    let labels: Vec<&str> = ome["omero"]["channels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["label"].as_str().unwrap())
        .collect();
    assert_eq!(labels, ["C", "A"]);
    // 144 x 130 halves once in-plane; 12 planes are too few to halve z
    check_levels(&out, &[[1, 2, 2]], VOXEL, ORIGIN);

    let (shape, values) = read_level(&out, 0);
    assert_eq!(shape, [2, 2, 12, 144, 130]);
    let [_, _, nz, ny, nx] = SHAPE;
    let volume = nz * ny * nx;
    for t in 0..2 {
        for (slot, c) in [2usize, 0].into_iter().enumerate() {
            let start = (t * 2 + slot) * volume;
            let got = &values[start..start + volume];
            let mut before = 0.0;
            let mut after = 0.0;
            let mut mean = 0.0;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let want = clean(t, c, z, y, x);
                        let v = got[(z * ny + y) * nx + x] as f64;
                        before += stripe(x).powi(2);
                        after += (v - want).powi(2);
                        mean += v - want;
                    }
                }
            }
            let n = volume as f64;
            let (before, after) = ((before / n).sqrt(), (after / n).sqrt());
            assert!(
                (mean / n).abs() < 2.0,
                "t{t} c{c}: level shifted by {}",
                mean / n
            );
            assert!(
                after * 3.0 < before,
                "t{t} c{c}: rms before {before}, after {after}"
            );
        }
    }
}

/// Streaks that persist through depth and multiply `v - offset` (light-sheet
/// shadows seen in z-y planes) on a deep enough volume that level 1 halves z.
#[test]
fn deep_multiplicative_streaks_on_axial_planes() {
    const DEEP: [usize; 3] = [72, 136, 132];
    const OFFSET: f64 = 100.0;
    let dir = Directory::new();
    let input = dir.0.join("in.ome.zarr");
    let out = dir.0.join("out.ome.zarr");
    let base = |z: usize, y: usize, x: usize| {
        800.0
            + 4.0 * y as f64
            + 300.0 * ((z as f64) / 9.0).sin() * ((y as f64) / 13.0 + (x as f64) / 17.0).cos()
    };
    // a transmission per (y, x): 15 % of columns dimmed or brightened by up to 30 %
    let transmission = |y: usize, x: usize| {
        let h = (y * 7919 + x * 104_729) % 1000;
        if h < 150 {
            0.7 + 0.6 * (h as f64 / 150.0)
        } else {
            1.0
        }
    };
    write_image(&input, &["z", "y", "x"], &DEEP, |i| {
        OFFSET + (base(i[0], i[1], i[2]) - OFFSET) * transmission(i[1], i[2])
    });
    let output = run(
        &input,
        &out,
        &[
            "--plane",
            "zy",
            "--method",
            "wavelet",
            "--along",
            "0",
            "--levels",
            "3",
            "--multiplicative",
            "--offset",
            "100",
            "--workers",
            "2",
            "--slab",
            "16",
        ],
    );
    succeeded(&output);
    assert!(!scratch(&out).exists(), "scratch is removed");
    // 72 planes halve to 36; 136 x 132 halves to 68 x 66
    check_levels(&out, &[[2, 2, 2]], VOXEL, ORIGIN);

    let (shape, values) = read_level(&out, 0);
    assert_eq!(shape, [1, 1, 72, 136, 132]);
    let (mut before, mut after) = (0.0, 0.0);
    for z in 0..DEEP[0] {
        for y in 0..DEEP[1] {
            for x in 0..DEEP[2] {
                let want = base(z, y, x);
                let striped = OFFSET + (want - OFFSET) * transmission(y, x);
                let got = values[(z * DEEP[1] + y) * DEEP[2] + x] as f64;
                before += (striped - want).powi(2);
                after += (got - want).powi(2);
            }
        }
    }
    let n = DEEP.iter().product::<usize>() as f64;
    let (before, after) = ((before / n).sqrt(), (after / n).sqrt());
    assert!(after * 3.0 < before, "rms before {before}, after {after}");
}

/// An image without z is one plane deep: z gets voxel size 1, origin 0 and
/// no unit.
#[test]
fn an_image_without_z_is_one_plane() {
    let dir = Directory::new();
    let input = dir.0.join("in.ome.zarr");
    let out = dir.0.join("out.ome.zarr");
    write_image(&input, &["y", "x"], &[144, 130], |i| {
        clean(0, 0, 0, i[0], i[1]) + stripe(i[1])
    });
    let output = run(
        &input,
        &out,
        &["--plane", "yx", "--method", "wavelet", "--along", "0"],
    );
    succeeded(&output);
    let group: Value =
        serde_json::from_slice(&std::fs::read(out.join("zarr.json")).unwrap()).unwrap();
    let z = &group["attributes"]["ome"]["multiscales"][0]["axes"][2];
    assert_eq!(z, &json!({"name": "z", "type": "space"}));
    check_levels(
        &out,
        &[[1, 2, 2]],
        [1.0, VOXEL[1], VOXEL[2]],
        [0.0, ORIGIN[1], ORIGIN[2]],
    );
    let (shape, values) = read_level(&out, 0);
    assert_eq!(shape, [1, 1, 1, 144, 130]);
    let (mut before, mut after) = (0.0, 0.0);
    for y in 0..144 {
        for x in 0..130 {
            before += stripe(x).powi(2);
            after += (values[y * 130 + x] as f64 - clean(0, 0, 0, y, x)).powi(2);
        }
    }
    assert!(after * 3.0 < before, "sum of squares {before} -> {after}");
}

/// The voxel size and origin declared at the multiscale level (not on the
/// dataset) carry over to every output level.
#[test]
fn multiscale_level_transforms_are_applied() {
    let dir = Directory::new();
    let input = dir.0.join("in.ome.zarr");
    let out = dir.0.join("out.ome.zarr");
    write_image(&input, &["z", "y", "x"], &[12, 144, 130], |i| {
        clean(0, 0, i[0], i[1], i[2]) + stripe(i[2])
    });
    let path = input.join("zarr.json");
    let mut group: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let multiscale = &mut group["attributes"]["ome"]["multiscales"][0];
    multiscale["datasets"][0]["coordinateTransformations"] =
        json!([{"type": "scale", "scale": [1.0, 1.0, 1.0]}]);
    multiscale["coordinateTransformations"] = json!([
        {"type": "scale", "scale": VOXEL},
        {"type": "translation", "translation": ORIGIN}]);
    std::fs::write(&path, serde_json::to_vec(&group).unwrap()).unwrap();
    let output = run(
        &input,
        &out,
        &["--plane", "yx", "--method", "wavelet", "--along", "0"],
    );
    succeeded(&output);
    check_levels(&out, &[[1, 2, 2]], VOXEL, ORIGIN);
}

/// A run that fails after it has written part of its output removes the
/// output and the scratch, so that the same command can be rerun.
#[test]
fn a_failed_run_leaves_nothing_behind() {
    let dir = Directory::new();
    let input = dir.0.join("in.ome.zarr");
    let out = dir.0.join("out.ome.zarr");
    write_fixture(&input);
    // the first chunk of time point 1 is unreadable: time point 0 is written
    // before the run reaches it
    std::fs::write(input.join("0/c/1/0/0/0/0"), b"not a chunk").unwrap();
    let args = [
        "--channels",
        "0",
        "--plane",
        "yx",
        "--method",
        "wavelet",
        "--workers",
        "2",
    ];
    let output = run(&input, &out, &args);
    assert!(!output.status.success(), "the corrupt chunk is an error");
    assert!(!out.exists(), "the partial output is removed");
    assert!(!scratch(&out).exists(), "the scratch is removed");
    // an existing output is refused and left alone
    std::fs::create_dir(&out).unwrap();
    std::fs::write(out.join("keep"), b"mine").unwrap();
    let output = run(&input, &out, &args);
    assert!(!output.status.success());
    assert_eq!(std::fs::read(out.join("keep")).unwrap(), b"mine");
}
