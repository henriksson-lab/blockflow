use drifting_distillation::{
    dataset::{load_image, ImageFolder},
    UPSTREAM_COMMIT,
};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use tch::{Device, Kind, Tensor};

#[derive(Deserialize)]
struct Case {
    filename: String,
    res: i64,
    shape: Vec<i64>,
    values: Vec<u8>,
    label: i64,
}
#[derive(Deserialize)]
struct Reference {
    upstream_commit: String,
    class_names: Vec<String>,
    cases: Vec<Case>,
}
fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dataset")
}

#[test]
fn png_rgb_gray_alpha_u16_and_resize_crop_match_pinned_pillow_exactly() {
    tch::set_num_threads(1);
    let root = fixture_root();
    let reference: Reference =
        serde_json::from_str(&std::fs::read_to_string(root.join("reference.json")).unwrap())
            .unwrap();
    assert_eq!(reference.upstream_commit, UPSTREAM_COMMIT);
    let folder = ImageFolder::open(root.join("images")).unwrap();
    assert_eq!(folder.class_names(), reference.class_names);
    assert_eq!(folder.class_count(), 2);
    assert_eq!(folder.image_paths(0).unwrap().len(), 8);
    for case in reference.cases {
        assert_eq!(case.label, 0);
        let actual = load_image(
            root.join("images/a_patterns").join(&case.filename),
            case.res,
        )
        .unwrap();
        assert_eq!(actual.size(), case.shape);
        assert_eq!(actual.device(), Device::Cpu);
        assert_eq!(actual.kind(), Kind::Float);
        assert!(actual.is_contiguous());
        let expected = Tensor::from_slice(&case.values)
            .to_kind(Kind::Float)
            .reshape(&case.shape)
            / 255.;
        let error = (&actual - expected).abs().max().double_value(&[]);
        assert_eq!(
            error, 0.,
            "{} at resolution {} differs from Pillow by {error}",
            case.filename, case.res
        );
    }
}

#[test]
fn discovery_and_loading_fail_explicitly_and_preserve_class_image_order() {
    let folder = ImageFolder::open(fixture_root().join("images")).unwrap();
    let names: Vec<_> = folder
        .image_paths(0)
        .unwrap()
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "01_landscape.png",
            "02_portrait.PNG",
            "03_tiny.png",
            "04_square.png",
            "05_gray.png",
            "06_alpha.png",
            "07_wide.png",
            "08_u16.png"
        ]
    );
    assert!(folder.image_paths(2).is_err());
    assert!(folder.load_class_image(0, 99, 8).is_err());
    assert!(folder.load_class_image(0, 0, 0).is_err());
    assert!(load_image(fixture_root().join("missing.png"), 8).is_err());
    let last = folder.load_class_image(1, 0, 5).unwrap();
    assert_eq!(last.size(), [3, 5, 5]);
    assert_eq!(last.double_value(&[0, 0, 0]), f64::from(9f32 / 255.));
    let temp = tempfile::tempdir().unwrap();
    assert_eq!(ImageFolder::open(temp.path()).unwrap().class_count(), 0);
    assert!(ImageFolder::open(temp.path().join("absent")).is_err());
}
