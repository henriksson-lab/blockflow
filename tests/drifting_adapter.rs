#![cfg(feature = "zarr")]
use blockflow::drifting_adapter::{self, ChannelMap, DatasetSpec, Patch, PatchClass, ReadLimits};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use zarrs::{
    array::{data_type, ArrayBuilder, ArraySubset, FillValue},
    filesystem::FilesystemStore,
};
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "bf-drifting-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn fixture(root: &Path, masked: bool) {
    std::fs::create_dir_all(root).unwrap();
    for (level, h, w) in [(0, 12u64, 14u64), (1, 6, 7)] {
        let shape = vec![2, 4, 3, h, w];
        let store = Arc::new(FilesystemStore::new(root.join(level.to_string())).unwrap());
        let a = ArrayBuilder::new(
            shape.clone(),
            vec![1, 2, 1, 4, 5],
            data_type::uint16(),
            FillValue::from(0u16),
        )
        .build(store, "/")
        .unwrap();
        a.store_metadata().unwrap();
        let mut values = Vec::new();
        for t in 0..2 {
            for c in 0..4 {
                for z in 0..3 {
                    for y in 0..h {
                        for x in 0..w {
                            values.push(if c == 3 {
                                u16::from(!masked || (x, y) != (2, 1))
                            } else {
                                (level * 500 + t * 1000 + c * 200 + z * 40 + y * 3 + x) as u16
                            });
                        }
                    }
                }
            }
        }
        a.store_array_subset(&ArraySubset::new_with_shape(shape), values)
            .unwrap();
    }
    std::fs::write(root.join("zarr.json"),serde_json::to_vec(&json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"multiscales":[{"axes":[{"name":"t"},{"name":"c"},{"name":"z"},{"name":"y","unit":"micrometer"},{"name":"x","unit":"micrometer"}],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,1,2,1,1]}]},{"path":"1","coordinateTransformations":[{"type":"scale","scale":[1,1,2,2,2]}]}]}]}}})).unwrap()).unwrap();
}
fn patch(root: &Path) -> Patch {
    Patch {
        source: root.into(),
        source_revision: "immutable-demo-v1".into(),
        time: 1,
        level: 1,
        z: 2,
        start_yx: [1, 2],
        shape_yx: [3, 4],
        channels: [2, 0, 1].map(|index| ChannelMap {
            index,
            low: 0.,
            high: 2200.,
        }),
        mask_channel: Some(3),
    }
}
fn limits() -> ReadLimits {
    ReadLimits {
        max_working_bytes: 1024 * 1024,
        max_source_chunk_bytes: 65536,
    }
}
#[test]
fn tczyx_multiscale_selection_and_lossless_export_preserve_float_values_and_provenance() {
    let temp = Temp::new();
    let source = temp.0.join("source");
    fixture(&source, false);
    let p = patch(&source);
    let rgb = drifting_adapter::read_patch(&p, limits()).unwrap();
    assert_eq!(rgb.shape_chw, [3, 3, 4]);
    for (c, channel) in [2, 0, 1].into_iter().enumerate() {
        for y in 0..3 {
            for x in 0..4 {
                let expected =
                    (500 + 1000 + channel * 200 + 80 + (y + 1) * 3 + x + 2) as f32 / 2200.;
                assert!((rgb.values[c * 12 + y * 4 + x] - expected).abs() < 1e-7);
            }
        }
    }
    let spec = DatasetSpec {
        schema_version: 1,
        limits: limits(),
        classes: vec![
            PatchClass {
                name: "explicit-first".into(),
                patches: vec![p.clone()],
            },
            PatchClass {
                name: "another".into(),
                patches: vec![p],
            },
        ],
    };
    let out = temp.0.join("dataset");
    let manifest = drifting_adapter::export_dataset(&spec, &out).unwrap();
    assert_eq!(manifest.classes[0].name, "explicit-first");
    let image = &manifest.classes[0].images[0];
    let values =
        blockflow_image_dataset::read_npy(&out.join(&image.path), image.shape_chw).unwrap();
    assert_eq!(values, rgb.values);
    assert_eq!(
        image.sha256,
        blockflow_image_dataset::sha256_file(&out.join(&image.path)).unwrap()
    );
    assert_eq!(image.provenance["selection"]["level"], 1);
    assert_eq!(
        image.provenance["selection"]["source_revision"],
        "immutable-demo-v1"
    );
    assert!(drifting_adapter::export_dataset(&spec, &out).is_err());
}
#[test]
fn masks_bounds_ranges_and_budgets_fail_without_publishing_a_partial_dataset() {
    let temp = Temp::new();
    let source = temp.0.join("source");
    fixture(&source, true);
    let p = patch(&source);
    assert!(drifting_adapter::read_patch(&p, limits())
        .unwrap_err()
        .to_string()
        .contains("masked"));
    let mut p = p;
    p.mask_channel = None;
    let ok = drifting_adapter::read_patch(&p, limits()).unwrap();
    assert_eq!(ok.values.len(), 36);
    let mut clipped = p.clone();
    clipped.channels = std::array::from_fn(|_| ChannelMap {
        index: 0,
        low: 0.,
        high: 1.,
    });
    let clipped = drifting_adapter::read_patch(&clipped, limits()).unwrap();
    assert!(clipped.values.iter().all(|v| *v == 1.));
    assert_eq!(
        clipped.provenance["clipped_low_high_rgb"][2],
        json!([0, 12])
    );
    let mut tiny = limits();
    tiny.max_working_bytes = 16;
    assert!(drifting_adapter::read_patch(&p, tiny).is_err());
    tiny = limits();
    tiny.max_source_chunk_bytes = 1;
    assert!(drifting_adapter::read_patch(&p, tiny).is_err());
    let mut bad = p.clone();
    bad.start_yx = [100, 0];
    assert!(drifting_adapter::read_patch(&bad, limits()).is_err());
    let spec = DatasetSpec {
        schema_version: 1,
        limits: limits(),
        classes: vec![PatchClass {
            name: "class".into(),
            patches: vec![p.clone(), bad],
        }],
    };
    let out = temp.0.join("failed");
    assert!(drifting_adapter::export_dataset(&spec, &out).is_err());
    assert!(!out.exists());
    let mut bad = p;
    bad.channels[0].high = bad.channels[0].low;
    assert!(drifting_adapter::read_patch(&bad, limits()).is_err());
}

#[test]
fn two_dimensional_ome_pixels_use_a_virtual_z_zero() {
    let temp = Temp::new();
    let source = temp.0.join("2d");
    std::fs::create_dir(&source).unwrap();
    let a = ArrayBuilder::new(
        vec![6, 7],
        vec![3, 4],
        data_type::float32(),
        FillValue::from(0f32),
    )
    .build(
        Arc::new(FilesystemStore::new(source.join("0")).unwrap()),
        "/",
    )
    .unwrap();
    a.store_metadata().unwrap();
    let values: Vec<f32> = (0..42).map(|n| n as f32 + 0.125).collect();
    a.store_array_subset(&ArraySubset::new_with_shape(vec![6, 7]), values)
        .unwrap();
    std::fs::write(source.join("zarr.json"),serde_json::to_vec(&json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"multiscales":[{"axes":[{"name":"y"},{"name":"x"}],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1.0,1.0]}]}]}]}}})).unwrap()).unwrap();
    let mut p = patch(&source);
    p.level = 0;
    p.time = 0;
    p.z = 0;
    p.mask_channel = None;
    p.channels = std::array::from_fn(|_| ChannelMap {
        index: 0,
        low: 0.,
        high: 100.,
    });
    let rgb = drifting_adapter::read_patch(&p, limits()).unwrap();
    assert_eq!(rgb.values[0], 9.125 / 100.);
    assert_eq!(rgb.values[12], rgb.values[0]);
    p.z = 1;
    assert!(drifting_adapter::read_patch(&p, limits()).is_err());
}
