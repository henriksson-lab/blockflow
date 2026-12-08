// SPDX-License-Identifier: MIT
//! A two-time, three-channel uint16 image with the same column stripes in
//! every volume, destriped for a reordered channel subset. Checks the
//! `t, c, z, y, x` layout, channel metadata, physical placement of every
//! level, that each volume lands in its own `(t, c)` slot, that the stripes
//! are removed, and that scratch is cleaned up.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use blockflow::zarr_env::Compression;
use blockflow::zarr_layout::StorageLayout;
use blockflow::Dtype;
use serde_json::{json, Value};
use zarrs::array::{Array as ZarrArray, ArraySubset};
use zarrs::filesystem::FilesystemStore;

const SHAPE: [usize; 5] = [2, 3, 12, 144, 130];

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

fn write_fixture(root: &Path) {
    let level = root.join("0");
    std::fs::create_dir_all(&level).unwrap();
    let metadata =
        StorageLayout::chunked(vec![1, 1, 6, 64, 64], Compression::for_dtype(Dtype::U16))
            .array_metadata(
                &SHAPE,
                Dtype::U16,
                json!(0),
                Some(json!(["t", "c", "z", "y", "x"])),
            )
            .unwrap();
    std::fs::write(
        level.join("zarr.json"),
        serde_json::to_vec(&metadata).unwrap(),
    )
    .unwrap();
    let [nt, nc, nz, ny, nx] = SHAPE;
    let mut data = Vec::with_capacity(SHAPE.iter().product());
    for t in 0..nt {
        for c in 0..nc {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        data.push((clean(t, c, z, y, x) + stripe(x)).round() as u16);
                    }
                }
            }
        }
    }
    let array = ZarrArray::open(Arc::new(FilesystemStore::new(&level).unwrap()), "/").unwrap();
    let subset =
        ArraySubset::new_with_start_shape(vec![0; 5], SHAPE.iter().map(|&v| v as u64).collect())
            .unwrap();
    array.store_array_subset(&subset, &data).unwrap();
    let space = |n: &str| json!({"name": n, "type": "space", "unit": "micrometer"});
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
        "version": "0.5",
        "multiscales": [{"name": "fixture",
            "axes": [{"name":"t","type":"time"}, {"name":"c","type":"channel"}, space("z"), space("y"), space("x")],
            "datasets": [{"path": "0", "coordinateTransformations": [
                {"type": "scale", "scale": [1.0, 1.0, 2.0, 0.5, 0.5]},
                {"type": "translation", "translation": [0.0, 0.0, 1.0, 0.25, 0.25]}]}]}],
        "omero": {"channels": [{"label": "A"}, {"label": "B"}, {"label": "C"}]}}}});
    std::fs::write(root.join("zarr.json"), serde_json::to_vec(&group).unwrap()).unwrap();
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

#[test]
fn channels_and_time_points_are_destriped_into_one_5d_pyramid() {
    let dir = Directory::new();
    let input = dir.0.join("in.ome.zarr");
    let out = dir.0.join("out.ome.zarr");
    write_fixture(&input);
    let output = Command::new(env!("CARGO_BIN_EXE_blockflow-destripe-ome-zarr"))
        .args([
            "--input",
            input.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .args(["--channels", "2,0", "--plane", "yx", "--method", "wavelet"])
        .args(["--along", "0", "--levels", "4", "--workers", "2"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !PathBuf::from(format!("{}.work", out.display())).exists(),
        "scratch is removed"
    );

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
    let datasets = ome["multiscales"][0]["datasets"].as_array().unwrap();
    assert!(datasets.len() >= 2);
    assert_eq!(
        datasets[1]["coordinateTransformations"],
        json!([{"type":"scale","scale":[1.0,1.0,2.0,1.0,1.0]},
               {"type":"translation","translation":[0.0,0.0,1.0,0.5,0.5]}])
    );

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
    let (shape1, _) = read_level(&out, 1);
    assert_eq!(shape1, [2, 2, 12, 72, 65]);
}
