// SPDX-License-Identifier: MIT
//! `write_ims` round trips: in-memory sources of odd sizes, several
//! channels, u8 / u16 / f32, read back with hdf5-pure-rust and, when python3
//! with h5py is present, checked by `validate_ims.py`.

use blockflow::region::RegionSource;
use blockflow_ims::{write_ims, ArraySource, ImsLayout, ImsMetadata, ImsOptions};
use hdf5_pure_rust::File;
use ndarray::{Array3, ArrayD};

fn char_attr(file: &File, group: &str, name: &str) -> String {
    let attr = file.group(group).unwrap().attr(name).unwrap();
    String::from_utf8(attr.raw_data().to_vec()).unwrap()
}

fn volume<T>(
    shape: [usize; 3],
    f: impl Fn(usize, usize, usize, usize) -> T,
    c: usize,
) -> ArrayD<T> {
    Array3::from_shape_fn(shape, |(z, y, x)| f(c, z, y, x)).into_dyn()
}

fn run<T>(
    shape: [usize; 3],
    channels: usize,
    f: impl Fn(usize, usize, usize, usize) -> T,
    name: &str,
    unit_bytes: usize,
) where
    T: blockflow_ims::ImsElement + hdf5_pure_rust::H5Type + PartialEq,
{
    let dir =
        std::env::temp_dir().join(format!("blockflow-ims-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.ims"));
    let arrays: Vec<ArrayD<T>> = (0..channels).map(|c| volume(shape, &f, c)).collect();
    let sources: Vec<ArraySource<'_, T>> =
        arrays.iter().map(|a| ArraySource::new(a.view())).collect();
    let dyn_sources: Vec<&dyn RegionSource<T>> =
        sources.iter().map(|s| s as &dyn RegionSource<T>).collect();
    let mut metadata = ImsMetadata::plain(channels);
    metadata.voxel_size_um = [2.0, 0.5, 0.25];
    metadata.origin_um = [10.0, 20.0, 30.0];
    let options = ImsOptions {
        read_unit_bytes: unit_bytes,
        ..ImsOptions::default()
    };
    let report = write_ims(&path, &dyn_sources, &metadata, &options).unwrap();
    let layout = ImsLayout::new(shape, std::mem::size_of::<T>(), None);
    assert_eq!(report.level_sizes, layout.sizes);
    assert!(
        layout.levels() > 1,
        "{name}: test volume should have a pyramid"
    );

    let file = File::open(&path).unwrap();
    assert_eq!(char_attr(&file, "/", "ImarisVersion"), "5.5.0");
    assert_eq!(
        char_attr(&file, "/DataSetInfo/Image", "X"),
        shape[2].to_string()
    );
    // ExtMin0 is the outer edge of voxel 0 along x: 30 - 0.25 / 2.
    assert_eq!(
        char_attr(&file, "/DataSetInfo/Image", "ExtMin0"),
        "29.875000000"
    );
    for c in 0..channels {
        let data = file
            .dataset(&format!(
                "/DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}/Data"
            ))
            .unwrap();
        let padded = layout.padded(0);
        assert_eq!(data.space().unwrap().shape(), padded.map(|v| v as u64));
        let stored: Vec<T> = data.read().unwrap();
        for z in 0..padded[0] {
            for y in 0..padded[1] {
                for x in 0..padded[2] {
                    let got = stored[(z * padded[1] + y) * padded[2] + x];
                    let want = if z < shape[0] && y < shape[1] && x < shape[2] {
                        f(c, z, y, x)
                    } else {
                        T::default()
                    };
                    assert!(
                        got == want,
                        "{name}: channel {c} at {z},{y},{x}: {got:?} != {want:?}"
                    );
                }
            }
        }
    }
    drop(file);

    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/validate_ims.py");
    if let Ok(out) = std::process::Command::new("python3")
        .arg(script)
        .arg(&path)
        .output()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.contains("No module named 'h5py'") {
            assert!(
                out.status.success(),
                "{name}: validate_ims.py failed:\n{stdout}\n{stderr}"
            );
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn u16_two_channels_odd_sizes_small_units() {
    // 37 x 301 x 259 u16 (5.5 MiB a channel): three levels; 2 MiB units force
    // several read units and the cross-unit pyramid path.
    run(
        [37, 301, 259],
        2,
        |c, z, y, x| ((c * 7919 + z * 1013 + y * 37 + x * 11) % 60000) as u16,
        "u16",
        2 << 20,
    );
}

#[test]
fn u8_one_channel_whole_volume_unit() {
    run(
        [65, 129, 255],
        1,
        |_, z, y, x| ((z * 3 + y + x * 7) % 251) as u8,
        "u8",
        1 << 30,
    );
}

#[test]
fn f32_flat_and_negative_values() {
    run(
        [33, 200, 90],
        1,
        |_, z, y, x| {
            if z < 3 {
                -2.5
            } else {
                (z as f32).sin() * 100.0 + y as f32 * 0.25 - x as f32
            }
        },
        "f32",
        1 << 20,
    );
}
