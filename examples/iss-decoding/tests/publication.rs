// SPDX-License-Identifier: MIT
use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, Output};

use anyhow::Result;
use serde_json::{json, Value};
use tiff::encoder::{colortype::Gray8, TiffEncoder};

fn write_json(path: &Path, value: Value) -> Result<()> {
    fs::write(path, serde_json::to_vec(&value)?)?;
    Ok(())
}

fn make_fixture(root: &Path) -> Result<()> {
    fs::create_dir(root.join("tiles"))?;
    fs::create_dir_all(root.join("ref.zarr/0"))?;
    write_json(
        &root.join("ref.zarr/.zattrs"),
        json!({
            "multiscales": [{
                "axes": ["y", "x"],
                "datasets": [{
                    "path": "0",
                    "coordinateTransformations": [{"type":"scale","scale":[1,1]}]
                }]
            }]
        }),
    )?;
    write_json(&root.join("ref.zarr/0/.zarray"), json!({"shape":[48,80]}))?;
    write_json(
        &root.join("tiles/experiment.json"),
        json!({"images":{"primary":"primary.json"}}),
    )?;
    write_json(
        &root.join("tiles/primary.json"),
        json!({"contents":{"left":"left.json","right":"right.json"}}),
    )?;
    for (field, ox) in [("left", 0), ("right", 32)] {
        let mut tiles = Vec::new();
        for r in 0..2 {
            for c in 0..2 {
                let file = format!("{field}-{r}-{c}.tif");
                let mut pixels = vec![0_u8; 32 * 32];
                if r == c {
                    pixels[16 * 32 + 8] = 255;
                }
                if field == "right" && c == 0 {
                    pixels[16 * 32 + 24] = 255;
                }
                if field == "left" && r == 0 && c == 1 {
                    pixels[16 * 32 + 24] = 255;
                }
                TiffEncoder::new(File::create(root.join("tiles").join(&file))?)?
                    .write_image::<Gray8>(32, 32, &pixels)?;
                tiles.push(json!({
                    "file": file,
                    "indices": {"r":r,"c":c,"z":0},
                    "coordinates": {"xc":[ox,ox+32],"yc":[0,32]}
                }));
            }
        }
        write_json(
            &root.join("tiles").join(format!("{field}.json")),
            json!({"shape":{"r":2,"c":2,"z":1},"tiles":tiles}),
        )?;
    }
    fs::write(root.join("codebook.csv"), "AC,Gene1,display-style\n")?;
    Ok(())
}

fn run(root: &Path, placement: &str, layer: &str) -> Result<Output> {
    let path = root.join("run.toml");
    fs::write(
        &path,
        format!(
            r#"schema_version = 1

[input]
format = "spacetx"
path = "tiles/experiment.json"
colors = "AC"

[registration]
mode = "already_aligned"

[assignment]
codebook = "codebook.csv"

[output]
image = "ref.zarr"
layer = "{layer}"

[placement]
{placement}
"#
        ),
    )?;
    Ok(Command::new(env!("CARGO_BIN_EXE_blockflow-iss"))
        .current_dir(root.join("tiles"))
        .arg("--run-manifest")
        .arg(path)
        .output()?)
}

#[test]
fn publishes_assigned_spots_in_reference_pixels() -> Result<()> {
    let root = tempfile::tempdir()?;
    make_fixture(root.path())?;
    let placement = r#"mode = "field_origins"
origins = { left = [5, 6], right = [37, 6] }"#;
    let output = run(root.path(), placement, "iss_spots")?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let layer = root.path().join("ref.zarr/tables/iss_spots");
    let mut reader = csv::Reader::from_path(layer.join("table.csv"))?;
    let rows = reader.records().collect::<Result<Vec<_>, _>>()?;
    let pos = |row: &csv::StringRecord| {
        (
            row[1].parse::<usize>().unwrap(),
            row[2].parse::<usize>().unwrap(),
        )
    };
    assert_eq!(rows.len(), 4);
    for expected in [
        ((13, 22), "AC", "assigned", "Gene1"),
        ((29, 22), "C?", "incomplete", "Unassigned"),
        ((45, 22), "AC", "assigned", "Gene1"),
        ((61, 22), "AA", "unlisted", "Unassigned"),
    ] {
        let row = rows.iter().find(|row| pos(row) == expected.0).unwrap();
        assert_eq!(
            (&row[5], &row[6], &row[4]),
            (expected.1, expected.2, expected.3)
        );
    }

    let report: Value = serde_json::from_slice(&fs::read(layer.join("run.json"))?)?;
    assert_eq!(report["written"], 4);
    assert_eq!(report["fields"]["right"]["origin_xy"], json!([37, 6]));
    assert_eq!(report["fields"]["left"]["incomplete"], 1);
    assert_eq!(report["fields"]["right"]["unlisted"], 1);
    assert_eq!(report["input_sha256"].as_object().unwrap().len(), 16);

    let retry = run(root.path(), placement, "iss_spots")?;
    assert!(!retry.status.success());
    assert_eq!(
        fs::read_dir(root.path().join("ref.zarr/tables"))?.count(),
        1
    );

    let pixels = run(
        root.path(),
        r#"mode = "spacetx_pixel_bounds""#,
        "pixel_bounds",
    )?;
    assert!(
        pixels.status.success(),
        "{}",
        String::from_utf8_lossy(&pixels.stderr)
    );
    let mut reader =
        csv::Reader::from_path(root.path().join("ref.zarr/tables/pixel_bounds/table.csv"))?;
    let rows = reader.records().collect::<Result<Vec<_>, _>>()?;
    assert!(rows
        .iter()
        .any(|row| pos(row) == (40, 16) && &row[5] == "AC"));

    let anchors = run(
        root.path(),
        r#"mode = "spacetx_pixel_bounds"

[detection.anchors]
left = "tiles/left-0-0.tif"
right = "tiles/right-0-0.tif"
"#,
        "field_anchors",
    )?;
    assert!(
        anchors.status.success(),
        "{}",
        String::from_utf8_lossy(&anchors.stderr)
    );
    let report: Value = serde_json::from_slice(&fs::read(
        root.path().join("ref.zarr/tables/field_anchors/run.json"),
    )?)?;
    assert_eq!(report["fields"]["left"]["detected"], 1);
    assert_eq!(report["fields"]["right"]["detected"], 2);
    Ok(())
}

#[test]
fn invalid_late_field_does_not_publish_partial_table() -> Result<()> {
    let root = tempfile::tempdir()?;
    make_fixture(root.path())?;
    let output = run(
        root.path(),
        r#"mode = "field_origins"
origins = { left = [0, 0], right = [64, 0] }"#,
        "iss_spots",
    )?;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("exceeds the reference image"));
    assert!(!root.path().join("ref.zarr/tables/iss_spots").exists());
    assert!(
        fs::read_dir(root.path().join("ref.zarr"))?.all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".iss-staging-"))
    );
    Ok(())
}

#[test]
fn stitched_tiffs_publish_image_and_table_in_one_run() -> Result<()> {
    let root = tempfile::tempdir()?;
    make_fixture(root.path())?;
    let path = root.path().join("native.toml");
    fs::write(
        &path,
        r#"schema_version = 1

[input]
format = "stitched_tiffs"
path = "tiles"
colors = "AC"

[input.grid]
tile_size_xy = [32, 32]
tiles_xy = [1, 1]
cycles = [
  { signals = ["right-0-0.tif", "right-0-1.tif"] },
  { signals = ["right-1-0.tif", "right-1-1.tif"] },
]

[registration]
mode = "already_aligned"

[placement]
mode = "spacetx_pixel_bounds"

[assignment]
codebook = "codebook.csv"

[output]
image = "native.ome.zarr"
reference_tiff = "tiles/right-0-0.tif"
layer = "iss_spots"
"#,
    )?;
    let output = Command::new(env!("CARGO_BIN_EXE_blockflow-iss"))
        .arg("--run-manifest")
        .arg(&path)
        .output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let image = root.path().join("native.ome.zarr");
    assert!(image.join("0/zarr.json").is_file());
    let layer = image.join("tables/iss_spots");
    let mut reader = csv::Reader::from_path(layer.join("table.csv"))?;
    let rows = reader.records().collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 2);
    assert!(rows
        .iter()
        .any(|row| &row[1] == "8" && &row[2] == "16" && &row[5] == "AC"));
    let report: Value = serde_json::from_slice(&fs::read(layer.join("run.json"))?)?;
    assert_eq!(report["reference_image"], json!(image));
    let hashes = report["input_sha256"].as_object().unwrap();
    assert_eq!(hashes.len(), 6);
    assert!(hashes.keys().any(|path| path.ends_with("right-0-0.tif")));
    Ok(())
}
