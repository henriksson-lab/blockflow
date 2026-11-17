use blockflow_bead_layer_distance::distribution::{collect, plot, quantile, Distance, PlotConfig};
use ngff_object_table::{
    ColumnRole, ColumnSpec, CoordinateColumn, DType, SpatialIndexSpec, TableSpec, TableWriter,
};
use std::{fs, path::Path};

fn csv(root: &Path, name: &str, rows: &str) {
    let dir = root.join(name).join("bjorn-report");
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("beads.csv"),
        format!("kept,surface_dist_um,surface_status\n{rows}"),
    )
    .unwrap();
}
fn native(root: &Path) {
    let columns = vec![
        ColumnSpec::new("label_id", DType::U64, ColumnRole::Identity),
        ColumnSpec::new("z", DType::F32, ColumnRole::Coordinate),
        ColumnSpec::new("deleted", DType::U8, ColumnRole::Category),
        ColumnSpec::new("surface_dist_um", DType::F32, ColumnRole::Measurement),
        ColumnSpec::new("surface_status", DType::U8, ColumnRole::Category),
    ];
    let spec = TableSpec::new(
        5,
        5,
        "../../",
        "label_id",
        columns,
        SpatialIndexSpec {
            coordinates: vec![CoordinateColumn {
                axis: "z".into(),
                column: "z".into(),
            }],
            tile_shape: vec![1],
            grid_shape: vec![1],
            tile_order: "row_major".into(),
            within_tile_order: "lexicographic_coordinates_then_identity".into(),
            downsample: None,
        },
    );
    let writer = TableWriter::create(root.join("tables/bjorn-beads"), spec).unwrap();
    writer.write_u64("label_id", 0, &[1, 2, 3, 4, 5]).unwrap();
    writer.write_f32("z", 0, &[0.; 5]).unwrap();
    writer
        .write_identity_index(0, &[1, 2, 3, 4, 5], &[0, 1, 2, 3, 4])
        .unwrap();
    writer.write_spatial_index(&[0], &[5]).unwrap();
    writer.write_u8("deleted", 0, &[0, 1, 0, 0, 0]).unwrap();
    writer
        .write_f32("surface_dist_um", 0, &[-5., 999., 10., 20., f32::NAN])
        .unwrap();
    writer
        .write_u8("surface_status", 0, &[0, 0, 1, 0, 0])
        .unwrap();
    writer.finish().unwrap();
}

#[test]
fn combines_native_and_csv_once_and_filters_rejected_inexact_nonfinite() {
    let root = tempfile::tempdir().unwrap();
    csv(
        root.path(),
        "a.ome.zarr",
        "1,-2,exact\n1,12,exact\n0,,none\n1,200,capped\n1,NaN,exact\n",
    );
    native(&root.path().join("b.ome.zarr"));
    csv(
        root.path(),
        "b.ome.zarr",
        "this file deliberately invalid; prefer native table\n",
    );
    let groups = collect(root.path(), Distance::Surface).unwrap();
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].name, "a");
    assert_eq!(groups[0].values, [-2., 12.]);
    assert_eq!(
        (
            groups[0].candidates,
            groups[0].rejected,
            groups[0].inexact,
            groups[0].nonfinite
        ),
        (5, 1, 1, 1)
    );
    assert_eq!(groups[1].values, [-5., 20.]);
    assert_eq!(
        (
            groups[1].candidates,
            groups[1].rejected,
            groups[1].inexact,
            groups[1].nonfinite
        ),
        (5, 1, 1, 1)
    );
    assert!(collect(root.path(), Distance::Epithelium).is_err());
    assert_eq!(quantile(&[0., 10., 20., 30.], 0.25), 7.5);
}

#[test]
fn writes_svg_and_summary_with_constant_and_empty_groups_and_quoted_names() {
    let root = tempfile::tempdir().unwrap();
    csv(root.path(), "one,sample.ome.zarr", "1,3,exact\n1,3,exact\n");
    csv(
        root.path(),
        "spread.ome.zarr",
        "1,-10,exact\n1,10,exact\n1,30,exact\n",
    );
    csv(root.path(), "empty.ome.zarr", "0,,none\n");
    let config = PlotConfig {
        root: root.path().into(),
        out: root.path().join("comparison.svg"),
        distance: Distance::Surface,
        bandwidth_um: Some(2.),
        title: "Test comparison".into(),
        require_matching_provenance: false,
    };
    assert_eq!(plot(&config).unwrap(), 3);
    let svg = fs::read_to_string(&config.out).unwrap();
    assert!(svg.contains("<svg"));
    assert!(svg.contains("one,sample"));
    assert!(!svg.contains("NaN"));
    let mut reader = csv::Reader::from_path(config.out.with_extension("csv")).unwrap();
    let rows = reader.records().map(|r| r.unwrap()).collect::<Vec<_>>();
    assert_eq!(rows.len(), 3);
    assert_eq!(&rows[0][6], "0");
    assert_eq!(&rows[1][0], "one,sample");
    assert_eq!(&rows[1][9], "3.000000");
}

#[test]
fn refuses_empty_input_and_invalid_bandwidth() {
    let root = tempfile::tempdir().unwrap();
    assert!(collect(root.path(), Distance::Surface).is_err());
    csv(root.path(), "empty.ome.zarr", "0,,none\n");
    assert!(collect(root.path(), Distance::Surface).is_err());
    let config = PlotConfig {
        root: root.path().into(),
        out: root.path().join("bad.svg"),
        distance: Distance::Surface,
        bandwidth_um: Some(0.),
        title: "Bad".into(),
        require_matching_provenance: false,
    };
    assert!(plot(&config).is_err());
    assert!(!config.out.exists());
}

#[test]
fn matching_provenance_refuses_missing_and_different_processing() {
    use blockflow_bead_layer_distance::distribution::verify_matching_provenance;
    let root = tempfile::tempdir().unwrap();
    for name in ["a.ome.zarr", "b.ome.zarr"] {
        csv(root.path(), name, "1,5,exact\n");
    }
    let groups = collect(root.path(), Distance::Surface).unwrap();
    assert!(verify_matching_provenance(&groups).is_err());
    let mut provenance = serde_json::json!({"provenance":{"implementation":{"sha256":"a".repeat(64)},"parameters":{"distanceCapUm":600},"resources":{"cpusPerNode":8}}});
    for name in ["a.ome.zarr", "b.ome.zarr"] {
        fs::write(
            root.path()
                .join(name)
                .join("bjorn-report/job-provenance.json"),
            provenance.to_string(),
        )
        .unwrap();
    }
    verify_matching_provenance(&groups).unwrap();
    provenance["provenance"]["parameters"]["distanceCapUm"] = serde_json::json!(100);
    fs::write(
        root.path()
            .join("b.ome.zarr/bjorn-report/job-provenance.json"),
        provenance.to_string(),
    )
    .unwrap();
    assert!(verify_matching_provenance(&groups).is_err());
}
