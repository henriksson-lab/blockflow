// SPDX-License-Identifier: MIT
//! End-to-end on a synthetic assembly: two disks stacked contiguously (thickness
//! not a multiple of the pitch) must leave no empty output row and no doubly
//! covered row at the junction, at several pitches; the intensity correction
//! must reach exactly the pieces it names, before fusion, and leave the
//! piece-index channel alone.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use assembly_render::intensity::Intensity;
use assembly_render::manifest::Manifest;
use assembly_render::render::{Blend, Config, Renderer};
use assembly_render::zarr::{write_group, Dtype, Layout, ZArray};
use serde_json::json;

const N: [usize; 3] = [32, 32, 40]; // source x, y, z (10 um voxels)

fn write_npy_zeros(path: &Path, shape: [usize; 3]) {
    let mut h = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, {}), }}",
        shape[0], shape[1], shape[2]
    );
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(h.len() as u16).to_le_bytes());
    b.extend_from_slice(h.as_bytes());
    b.resize(b.len() + 4 * shape.iter().product::<usize>(), 0);
    std::fs::write(path, b).unwrap();
}

/// One source pyramid level: C0 = 1000, C1 = 400 everywhere (10 um isotropic, origin 0).
fn write_source(dir: &Path) {
    write_group(dir, json!({})).unwrap();
    let lay = Layout {
        shape: vec![1, 2, N[2], N[1], N[0]],
        chunk: vec![1, 1, N[2], N[1], N[0]],
        inner: vec![1, 1, N[2], N[1], N[0]],
        sharded: false,
        dtype: Dtype::U16,
        zstd_level: 1,
    };
    lay.create(&dir.join("0"), &["t", "c", "z", "y", "x"])
        .unwrap();
    for (c, v) in [1000u16, 400].into_iter().enumerate() {
        lay.write_block(
            &dir.join("0"),
            &[0, c, 0, 0, 0],
            &vec![v; N.iter().product()],
        )
        .unwrap();
    }
}

fn piece(
    id: &str,
    label: u64,
    disk: u64,
    src: &Path,
    base_um: f64,
    t_um: f64,
) -> serde_json::Value {
    let ext = [(N[0] as f64 - 1.0) * 10.0, (N[1] as f64 - 1.0) * 10.0];
    json!({
        "id": id, "label": label, "disk": disk,
        "source": {"path": src, "anchor_um_xyz": [0.0, 0.0, 0.0],
                   "levels": [{"path": "0", "shape_tczyx": [1, 2, N[2], N[1], N[0]], "scale_zyx_um": [10.0, 10.0, 10.0], "translation_zyx_um": [0.0, 0.0, 0.0]}]},
        "flatten": {"off": {"file": "off.npy", "origin_mm_xyz": [-1.0, -1.0, -1.0], "spacing_mm_xyz": [5.0, 5.0, 5.0], "shape_zyx": [2, 2, 2]}},
        // q = (X, Y, Z - base) / 1000 (top face hi, identity flattening)
        "out_um_to_q_mm": [[0.001, 0.0, 0.0, 0.0], [0.0, 0.001, 0.0, 0.0], [0.0, 0.0, 0.001, -base_um / 1000.0]],
        "gate": {"z_base_um": base_um, "thickness_um": t_um, "top_face": "hi"},
        "clip_um": {"x": [-5.0, ext[0] + 5.0], "y": [-5.0, ext[1] + 5.0], "z": [base_um, base_um + t_um]},
        "source_box_mm_xyz": {"lo": [0.0, 0.0, 0.0], "hi": [ext[0] / 1000.0, ext[1] / 1000.0, (N[2] as f64 - 1.0) / 100.0]},
    })
}

/// Two disks, thickness 193 and 157 um, contiguous (disk 2 base = 193 um).
fn setup(root: &Path) -> PathBuf {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root).unwrap();
    let src = root.join("src.ome.zarr");
    write_source(&src);
    write_npy_zeros(&root.join("off.npy"), [2, 2, 2]);
    let (t1, t2) = (193.0, 157.0);
    let man = json!({
        "schema": "assembly_render_manifest_v1",
        "canvas": {"origin_um_xyz": [0.0, 0.0, 0.0], "extent_um_xyz": [N[0] as f64 * 10.0, N[1] as f64 * 10.0, t1 + t2],
                   "ref_pitch_um": 80.0, "disk_rows_80um": {"1": [0, 3], "2": [3, 5]}, "stacking": "contiguous",
                   "disk_z_um": {"1": [0.0, t1], "2": [t1, t1 + t2]}},
        "channels": [{"label": "C0"}, {"label": "C1"}],
        "pieces": [piece("a", 1, 1, &src, 0.0, t1), piece("b", 2, 2, &src, t1, t2)],
        "provenance": {"assembly": "synthetic"},
    });
    let p = root.join("manifest.json");
    std::fs::write(&p, serde_json::to_string_pretty(&man).unwrap()).unwrap();
    p
}

fn render(
    man: &Manifest,
    out: &Path,
    pitch: f64,
    intensity: Option<Arc<Intensity>>,
) -> (Vec<u16>, [usize; 3]) {
    let _ = std::fs::remove_dir_all(out);
    let cfg = Config {
        pitch,
        dir: out.to_path_buf(),
        work: out.with_extension("work"),
        name: "t".into(),
        region_um: None,
        labels: false,
        source_channel: true,
        blend: Blend::Mean,
        shard_zyx: [16, 32, 32],
        inner_zyx: [8, 16, 16],
        sharded: true,
        zstd_level: 1,
        levels: Some(2),
        source_level: None,
        cache_bytes: 1 << 26,
        min_level_dim: 8,
        intensity,
    };
    let _ = std::fs::remove_dir_all(&cfg.work);
    let r = Renderer::new(man, cfg).unwrap();
    r.write_metadata(json!({})).unwrap();
    r.run().unwrap();
    let s = r.shapes[0];
    let a = ZArray::open(out.join("0")).unwrap();
    (
        a.read_region_u16(&[0, 0, 0, 0, 0], &[1, 3, s[2], s[1], s[0]])
            .unwrap(),
        s,
    )
}

#[test]
fn contiguous_junction_and_intensity() {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("assembly_render_stacking");
    let mp = setup(&root);
    let man = Manifest::load(&mp).unwrap();
    // b: C0 x2 about 0, C1 x0.5 about 100; a untouched
    let iv = json!({"schema": "assembly_intensity_v1", "model": "affine_about_offset", "channels": ["C0", "C1"],
                    "pieces": {"b": {"C0": {"gain": 2.0, "offset": 0.0}, "C1": {"gain": 0.5, "offset": 100.0}}}});
    let ids: Vec<String> = man.pieces.iter().map(|p| p.id.clone()).collect();
    let it = Arc::new(Intensity::from_json(&iv, &ids, &man.channels).unwrap());
    for pitch in [10.0, 7.0, 13.0, 80.0] {
        for corr in [false, true] {
            let (d, s) = render(
                &man,
                &root.join(format!("out_{pitch}_{corr}.ome.zarr")),
                pitch,
                corr.then(|| it.clone()),
            );
            let plane = s[0] * s[1];
            let vol = plane * s[2];
            // tissue rows: every voxel centre inside the source xy box, z in [0, 350)
            let nx = ((N[0] as f64 - 1.0) * 10.0 / pitch).floor() as usize + 1;
            let ny = ((N[1] as f64 - 1.0) * 10.0 / pitch).floor() as usize + 1;
            let junction = (193.0f64 / pitch - 1e-6).ceil() as usize; // first row of disk 2
            let top = (350.0f64 / pitch - 1e-6).ceil() as usize;
            for z in 0..s[2] {
                let zc = z as f64 * pitch;
                // the upper disk's source has 40 z voxels (to 390 um): rows past 157 um of it are outside its gate
                let want = if z < junction {
                    1
                } else if z < top {
                    2
                } else {
                    0
                };
                for y in 0..ny.min(s[1]) {
                    for x in 0..nx.min(s[0]) {
                        let i = z * plane + y * s[0] + x;
                        let (c0, c1, lab) = (d[i], d[vol + i], d[2 * vol + i]);
                        assert_eq!(lab as usize, want, "pitch {pitch} corr {corr}: row {z} (Z {zc} um) x {x} y {y}: piece {lab}, want {want}");
                        let (e0, e1) = match (want, corr) {
                            (0, _) => (0, 0),
                            (1, _) | (2, false) => (1000, 400),
                            (2, true) => (2000, 250),
                            _ => unreachable!(),
                        };
                        // a doubly covered voxel would be the mean of 1000 and 2000 (or 400 and 250)
                        assert_eq!(
                            (c0, c1),
                            (e0, e1),
                            "pitch {pitch} corr {corr}: row {z} x {x} y {y}"
                        );
                    }
                }
            }
            // the attrs carry the correction (or say there was none) and the disk rows at this pitch
            let attrs: serde_json::Value = serde_json::from_slice(
                &std::fs::read(root.join(format!("out_{pitch}_{corr}.ome.zarr/zarr.json")))
                    .unwrap(),
            )
            .unwrap();
            let ia = &attrs["attributes"]["assembly_render"]["intensity"];
            assert_eq!(ia.is_null(), !corr);
            if corr {
                assert_eq!(ia["applied"]["b"]["C0"]["gain"], 2.0);
                assert_eq!(ia["identity_pieces"], json!(["a"]));
            }
            assert_eq!(
                attrs["attributes"]["whole_organ"]["disk_rows"]["2"],
                json!([junction, top])
            );
        }
    }
}
