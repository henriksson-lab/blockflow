// SPDX-License-Identifier: MIT
//! Round trips of `write_ims_series`: synthetic time series of odd sizes,
//! several channels, u8 / u16 / u32 / f32. Every (level, time point, channel)
//! is read back with hdf5-pure-rust and compared exactly with a pyramid and
//! histograms recomputed here from the input; TimeInfo and DataSetTimes are
//! checked against the requested times. When python3 with h5py is present,
//! `validate_ims.py` checks the same file independently (and, in its venv,
//! the `imaris_ims_file_reader` package).

#![allow(clippy::needless_range_loop)]

use blockflow::region::RegionSource;
use blockflow_ims::{
    histogram_bin, write_ims_series, ArraySource, ImsElement, ImsLayout, ImsMetadata, ImsOptions,
};
use hdf5_pure_rust::File;
use ndarray::{Array3, ArrayD};

fn char_attr(file: &File, group: &str, name: &str) -> String {
    let attr = file.group(group).unwrap().attr(name).unwrap();
    String::from_utf8(attr.raw_data().to_vec()).unwrap()
}

/// Mean-downsample a `[z, y, x]` level by `step`: f64 mean, cast like the
/// exporter (truncation for integers); window i covers 2i, 2i + 1.
fn reference_downsample<T: ImsElement>(
    src: &[T],
    shape: [usize; 3],
    step: [usize; 3],
    out: [usize; 3],
) -> Vec<T> {
    let mut v = Vec::with_capacity(out.iter().product());
    for z in 0..out[0] {
        for y in 0..out[1] {
            for x in 0..out[2] {
                let mut sum = 0.0f64;
                for dz in 0..step[0] {
                    for dy in 0..step[1] {
                        for dx in 0..step[2] {
                            let (sz, sy, sx) =
                                (z * step[0] + dz, y * step[1] + dy, x * step[2] + dx);
                            sum += src[(sz * shape[1] + sy) * shape[2] + sx].to_f64();
                        }
                    }
                }
                v.push(T::from_mean(sum / (step[0] * step[1] * step[2]) as f64));
            }
        }
    }
    v
}

fn histogram<T: ImsElement>(data: &[T], lo: f64, hi: f64, bins: usize) -> Vec<u64> {
    let mut out = vec![0u64; bins];
    for v in data {
        let v = v.to_f64();
        if v.is_finite() {
            out[histogram_bin(v, lo, hi, bins, T::INTEGER)] += 1;
        }
    }
    out
}

fn finite_range<T: ImsElement>(data: &[T]) -> (f64, f64) {
    data.iter()
        .map(|v| v.to_f64())
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
            (a.min(v), b.max(v))
        })
}

#[allow(clippy::too_many_arguments)]
fn run<T>(
    shape: [usize; 3],
    channels: usize,
    times: usize,
    f: impl Fn(usize, usize, usize, usize, usize) -> T,
    name: &str,
    unit_bytes: usize,
) where
    T: ImsElement + hdf5_pure_rust::H5Type + PartialEq,
{
    let dir =
        std::env::temp_dir().join(format!("blockflow-ims-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.ims"));
    let arrays: Vec<Vec<ArrayD<T>>> = (0..times)
        .map(|t| {
            (0..channels)
                .map(|c| Array3::from_shape_fn(shape, |(z, y, x)| f(t, c, z, y, x)).into_dyn())
                .collect()
        })
        .collect();
    let sources: Vec<Vec<ArraySource<'_, T>>> = arrays
        .iter()
        .map(|row| row.iter().map(|a| ArraySource::new(a.view())).collect())
        .collect();
    let dyn_sources: Vec<Vec<&dyn RegionSource<T>>> = sources
        .iter()
        .map(|row| row.iter().map(|s| s as &dyn RegionSource<T>).collect())
        .collect();
    let mut metadata = ImsMetadata::plain(channels);
    metadata.voxel_size_um = [2.0, 0.5, 0.25];
    metadata.origin_um = [10.0, 20.0, 30.0];
    metadata.recording_date = Some("2026-12-10 08:00:00.000".into());
    // Uneven spacing, to see the offsets used as given.
    metadata.time_offsets_s = Some(
        (0..times)
            .map(|t| (t * t) as f64 * 1.5 + t as f64 * 0.25)
            .collect(),
    );
    let options = ImsOptions {
        read_unit_bytes: unit_bytes,
        ..ImsOptions::default()
    };
    let report = write_ims_series(&path, &dyn_sources, &metadata, &options).unwrap();
    let layout = ImsLayout::new(shape, std::mem::size_of::<T>(), None);
    assert_eq!(report.level_sizes, layout.sizes);
    assert_eq!(report.time_points, times);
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
    assert_eq!(
        char_attr(&file, "/DataSetInfo/TimeInfo", "DatasetTimePoints"),
        times.to_string()
    );
    assert_eq!(
        char_attr(&file, "/DataSetInfo/TimeInfo", "FileTimePoints"),
        times.to_string()
    );
    let offsets = metadata.time_offsets_s.clone().unwrap();
    let begin = blockflow_ims::parse_datetime("2026-12-10 08:00:00.000").unwrap();
    for t in 0..times {
        let birth = (offsets[t] * 1e9).round() as i64;
        assert_eq!(
            char_attr(
                &file,
                "/DataSetInfo/TimeInfo",
                &format!("TimePoint{}", t + 1)
            ),
            blockflow_ims::format_datetime(begin + birth, 3)
        );
    }
    // DataSetTimes/Time: {ID, Birth, Death, IDTimeBegin} i64 rows.
    let raw = file
        .dataset("/DataSetTimes/Time")
        .unwrap()
        .read_raw()
        .unwrap();
    assert_eq!(raw.len(), 32 * times);
    let field = |t: usize, k: usize| {
        i64::from_le_bytes(raw[t * 32 + k * 8..t * 32 + k * 8 + 8].try_into().unwrap())
    };
    for t in 0..times {
        let birth = (offsets[t] * 1e9).round() as i64;
        assert_eq!(
            (field(t, 0), field(t, 1), field(t, 3)),
            (t as i64, birth, 0)
        );
        if t + 1 < times {
            assert_eq!(field(t, 2), (offsets[t + 1] * 1e9).round() as i64);
        }
        assert!(field(t, 2) > field(t, 1));
    }
    let begin_raw = file
        .dataset("/DataSetTimes/TimeBegin")
        .unwrap()
        .read_raw()
        .unwrap();
    assert_eq!(&begin_raw[8..8 + 29], b"2026-12-10 08:00:00.000000000");

    let steps: Vec<[usize; 3]> = (0..layout.levels())
        .map(|r| {
            if r == 0 {
                [1; 3]
            } else {
                [0, 1, 2].map(|a| {
                    if layout.sizes[r][a] == layout.sizes[r - 1][a] {
                        1
                    } else {
                        2
                    }
                })
            }
        })
        .collect();
    for t in 0..times {
        for c in 0..channels {
            // The expected pyramid, level by level from the input.
            let mut level: Vec<T> = arrays[t][c].iter().copied().collect();
            let level0_range = finite_range(&level);
            for r in 0..layout.levels() {
                if r > 0 {
                    level = reference_downsample(
                        &level,
                        layout.sizes[r - 1],
                        steps[r],
                        layout.sizes[r],
                    );
                }
                let group = format!("/DataSet/ResolutionLevel {r}/TimePoint {t}/Channel {c}");
                let data = file.dataset(&format!("{group}/Data")).unwrap();
                let padded = layout.padded(r);
                assert_eq!(data.space().unwrap().shape(), padded.map(|v| v as u64));
                let stored: Vec<T> = data.read().unwrap();
                let s = layout.sizes[r];
                for z in 0..padded[0] {
                    for y in 0..padded[1] {
                        for x in 0..padded[2] {
                            let got = stored[(z * padded[1] + y) * padded[2] + x];
                            let want = if z < s[0] && y < s[1] && x < s[2] {
                                level[(z * s[1] + y) * s[2] + x]
                            } else {
                                T::default()
                            };
                            assert!(
                                got == want || (got.to_f64().is_nan() && want.to_f64().is_nan()),
                                "{name}: L{r} T{t} C{c} at {z},{y},{x}: {got:?} != {want:?}"
                            );
                        }
                    }
                }
                // Histograms: u8/u16 over the level's own range, u32/f32
                // over the time point's level-0 range.
                let (lo, hi) = if T::DISTINCT.is_some() {
                    finite_range(&level)
                } else {
                    level0_range
                };
                let read = |n: &str| -> Vec<u64> {
                    file.dataset(&format!("{group}/{n}"))
                        .unwrap()
                        .read()
                        .unwrap()
                };
                assert_eq!(
                    read("Histogram"),
                    histogram(&level, lo, hi, 256),
                    "{name}: L{r} T{t} C{c} Histogram"
                );
                assert_eq!(char_attr(&file, &group, "HistogramMin"), format!("{lo:.3}"));
                assert_eq!(char_attr(&file, &group, "HistogramMax"), format!("{hi:.3}"));
                if std::mem::size_of::<T>() > 1 {
                    assert_eq!(
                        read("Histogram1024"),
                        histogram(&level, lo, hi, 1024),
                        "{name}: L{r} T{t} C{c} Histogram1024"
                    );
                }
                assert_eq!(char_attr(&file, &group, "ImageSizeX"), s[2].to_string());
            }
        }
    }
    drop(file);

    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/validate_ims.py");
    // Prefer a venv that also has imaris_ims_file_reader.
    let python = std::env::var("IMS_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut command = std::process::Command::new(&python);
    command.arg(script).arg(&path);
    if std::env::var("IMS_TEST_PYTHON").is_ok() {
        command.arg("--reader");
    }
    if let Ok(out) = command.output() {
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stderr.contains("No module named 'h5py'") {
            assert!(
                out.status.success(),
                "{name}: validate_ims.py failed:\n{stdout}\n{stderr}"
            );
        }
    }
    if let Ok(keep) = std::env::var("IMS_TEST_KEEP") {
        std::fs::create_dir_all(&keep).unwrap();
        std::fs::copy(
            &path,
            std::path::Path::new(&keep).join(format!("{name}.ims")),
        )
        .unwrap();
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
        1,
        |_, c, z, y, x| ((c * 7919 + z * 1013 + y * 37 + x * 11) % 60000) as u16,
        "u16",
        2 << 20,
    );
}

#[test]
fn u8_one_channel_whole_volume_unit() {
    run(
        [65, 129, 255],
        1,
        1,
        |_, _, z, y, x| ((z * 3 + y + x * 7) % 251) as u8,
        "u8",
        1 << 30,
    );
}

#[test]
fn f32_flat_and_negative_values() {
    run(
        [33, 200, 90],
        1,
        1,
        |_, _, z, y, x| {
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

#[test]
fn u32_full_range_two_channels() {
    // Values across the whole u32 range (the mean of a window of values near
    // 4e9 is exact only when summed wider than f32), and one channel that is
    // constant at time point 1.
    run(
        [21, 97, 131],
        2,
        2,
        |t, c, z, y, x| {
            if c == 1 && t == 1 {
                7
            } else {
                ((z as u64 * 2_654_435_761
                    + y as u64 * 40_503
                    + x as u64 * 97
                    + (t * 13 + c) as u64 * 1_000_003)
                    % 4_294_967_291) as u32
            }
        },
        "u32",
        1 << 20,
    );
}

#[test]
fn u16_time_series_three_points() {
    // Each time point shifted and scaled, so they are told apart.
    run(
        [23, 150, 170],
        2,
        3,
        |t, c, z, y, x| {
            (((z + 2 * t) * 401 + (y + 5 * t) * 13 + x * 3 + c * 999) % (20000 + 10000 * t)) as u16
        },
        "u16_series",
        1 << 20,
    );
}

#[test]
fn f32_time_series_two_points() {
    run(
        [12, 150, 170],
        1,
        2,
        |t, _, z, y, x| (z as f32 - 6.0) * (t as f32 + 1.0) + (y * x) as f32 * 0.01,
        "f32_series",
        1 << 30,
    );
}

/// Every object (group or dataset) reachable from `path` in `file`, with its
/// object-header address.
fn objects(file: &File, path: &str, out: &mut Vec<(String, u64)>) {
    let group = file.group(path).unwrap();
    out.push((path.to_string(), group.addr()));
    for name in group.member_names().unwrap() {
        let child = if path == "/" {
            format!("/{name}")
        } else {
            format!("{path}/{name}")
        };
        if let Ok(dataset) = file.dataset(&child) {
            out.push((child, dataset.addr()));
        } else {
            objects(file, &child, out);
        }
    }
}

/// Regression (2026-12-10): Imaris 11 does not open a file in which an
/// object with attributes lacks an attribute-info message, so every such
/// object must carry one, even when the header style asks for none.
#[test]
fn every_object_with_attributes_has_attribute_info() {
    use hdf5_pure_rust::format::object_header::{ObjectHeader, MSG_ATTRIBUTE, MSG_ATTR_INFO};
    use hdf5_pure_rust::io::reader::HdfReader;
    use hdf5_pure_rust::HeaderStyle;

    let dir = std::env::temp_dir().join(format!(
        "blockflow-ims-test-{}-attrinfo",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let shape = (40, 33, 35);
    let data: Vec<Array3<u16>> = (0..2)
        .map(|c| Array3::from_shape_fn(shape, |(z, y, x)| (z * 31 + y * 7 + x + c * 100) as u16))
        .collect();
    let arrays: Vec<ArrayD<u16>> = data.iter().map(|a| a.clone().into_dyn()).collect();
    let sources: Vec<ArraySource<u16>> =
        arrays.iter().map(|a| ArraySource::new(a.view())).collect();
    let row: Vec<&dyn RegionSource<u16>> = sources
        .iter()
        .map(|s| s as &dyn RegionSource<u16>)
        .collect();
    for (label, style) in [
        ("default", HeaderStyle::libhdf5()),
        ("bare", HeaderStyle::default()),
    ] {
        let path = dir.join(format!("{label}.ims"));
        let options = ImsOptions {
            header_style: style,
            ..ImsOptions::default()
        };
        write_ims_series(
            &path,
            &[row.clone(), row.clone()],
            &ImsMetadata::plain(2),
            &options,
        )
        .unwrap();
        let file = File::open(&path).unwrap();
        let mut found = Vec::new();
        objects(&file, "/", &mut found);
        let mut reader = HdfReader::new(std::fs::File::open(&path).unwrap());
        let mut with_attrs = 0;
        for (name, addr) in &found {
            let header = ObjectHeader::read_at(&mut reader, *addr).unwrap();
            let has = |t: u16| header.messages.iter().any(|m| m.msg_type == t);
            // Dense attribute storage (more than 8, e.g. DataSetInfo/Image)
            // has only the attribute-info message, pointing at its heap.
            if has(MSG_ATTRIBUTE) || has(MSG_ATTR_INFO) {
                with_attrs += 1;
            }
            if has(MSG_ATTRIBUTE) {
                assert!(
                    has(MSG_ATTR_INFO),
                    "{label}: {name} has attributes but no attribute-info message"
                );
            }
        }
        // Root, the six DataSetInfo sections, 2 time points x 2 channel groups
        // (the volume is small enough for one resolution level).
        assert!(
            with_attrs == 1 + 6 + 4,
            "{label}: only {with_attrs} objects with attributes"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
