use blockflow_image_dataset::{
    read_npy, read_verified_npy, safe_relative_path, sha256_file, write_npy,
};
#[test]
fn canonical_float_bits_and_header_validation() {
    let dir = std::env::temp_dir().join(format!("bf-image-format-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("image.npy");
    let values = vec![0., 0.12345679, 1., 0.25, 0.5, 0.75];
    write_npy(&file, [3, 1, 2], &values).unwrap();
    assert_eq!(read_npy(&file, [3, 1, 2]).unwrap(), values);
    assert_eq!(
        read_verified_npy(&file, [3, 1, 2], &sha256_file(&file).unwrap()).unwrap(),
        values
    );
    assert!(read_verified_npy(&file, [3, 1, 2], &"0".repeat(64)).is_err());
    assert!(read_npy(&file, [3, 2, 2]).is_err());
    let mut bytes = std::fs::read(&file).unwrap();
    let pos = bytes.iter().position(|b| *b == b'<').unwrap();
    bytes[pos] = b'>';
    std::fs::write(&file, &bytes).unwrap();
    assert!(read_npy(&file, [3, 1, 2]).is_err());
    assert!(!safe_relative_path("../../escape.npy"));
    assert!(!safe_relative_path("/absolute.npy"));
    assert!(!safe_relative_path("a\\b.npy"));
    assert!(safe_relative_path("0000/000000.npy"));
    let _ = std::fs::remove_dir_all(dir);
}
