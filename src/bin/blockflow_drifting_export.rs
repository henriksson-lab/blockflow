//! Export explicit OME-Zarr patches without requiring LibTorch.
use blockflow::drifting_adapter::{export_dataset, DatasetSpec};
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) {
        return Err("use a release build".into());
    }
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: blockflow-drifting-export PATCH_SPEC.json OUTPUT_DIRECTORY | prepare-demo DIRECTORY".into());
    }
    if args[0] == "prepare-demo" {
        prepare_demo(Path::new(&args[1]))?;
        return Ok(());
    }
    let spec = DatasetSpec::open(Path::new(&args[0]))?;
    let manifest = export_dataset(&spec, Path::new(&args[1]))?;
    println!(
        "{}",
        serde_json::json!({"dataset":Path::new(&args[1]).join(blockflow_image_dataset::FILE_NAME),"classes":manifest.classes.len(),"images":manifest.classes.iter().map(|c|c.images.len()).sum::<usize>()})
    );
    Ok(())
}

// Analytic fixture preparation only: production export reads selected ROIs.
fn prepare_demo(out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use blockflow::drifting_adapter::{ChannelMap, Patch, PatchClass, ReadLimits};
    use zarrs::{
        array::{data_type, ArrayBuilder, ArraySubset, FillValue},
        filesystem::FilesystemStore,
    };
    if out.exists() {
        return Err("demo directory exists; choose another path".into());
    }
    std::fs::create_dir_all(out)?;
    let source = out.join("source.ome.zarr");
    std::fs::create_dir(&source)?;
    let shape = vec![2, 3, 2, 32, 40];
    let store = std::sync::Arc::new(FilesystemStore::new(source.join("0"))?);
    let a = ArrayBuilder::new(
        shape.clone(),
        vec![1, 1, 1, 8, 8],
        data_type::float32(),
        FillValue::from(0f32),
    )
    .build(store, "/")?;
    a.store_metadata()?;
    let mut values = Vec::new();
    for t in 0..2 {
        for c in 0..3 {
            for z in 0..2 {
                for y in 0..32 {
                    for x in 0..40 {
                        values
                            .push((((x + 2 * y + 7 * z + 3 * c + 5 * t) % 97) * 8) as f32 + 0.125);
                    }
                }
            }
        }
    }
    a.store_array_subset(&ArraySubset::new_with_shape(shape), values)?;
    std::fs::write(
        source.join("zarr.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"multiscales":[{"axes":[{"name":"t","type":"time"},{"name":"c","type":"channel"},{"name":"z","type":"space","unit":"micrometer"},{"name":"y","type":"space","unit":"micrometer"},{"name":"x","type":"space","unit":"micrometer"}],"datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1,1,2,0.5,0.5]}]}]}]}}}),
        )?,
    )?;
    let classes = (0..2)
        .map(|z| PatchClass {
            name: format!("plane-{z}"),
            patches: (0..2)
                .map(|time| Patch {
                    source: "source.ome.zarr".into(),
                    source_revision: "analytic-v1".into(),
                    time,
                    level: 0,
                    z,
                    start_yx: [3, 5],
                    shape_yx: [16, 18],
                    channels: std::array::from_fn(|index| ChannelMap {
                        index,
                        low: 0.,
                        high: 1024.,
                    }),
                    mask_channel: None,
                })
                .collect(),
        })
        .collect();
    let spec = DatasetSpec {
        schema_version: 1,
        limits: ReadLimits {
            max_working_bytes: 16 * 1024 * 1024,
            max_source_chunk_bytes: 4 * 1024 * 1024,
        },
        classes,
    };
    let config = out.join("patches.json");
    std::fs::write(&config, serde_json::to_vec_pretty(&spec)?)?;
    println!(
        "{}",
        serde_json::json!({"config":config,"fixture":"analytic TCZYX image; software demonstration only"})
    );
    Ok(())
}
