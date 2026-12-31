// SPDX-License-Identifier: MIT
//! The field evaluation pinned to the imaging repository's reference: `ulf_core::manifest` test `field_eval_pinned`
//! evaluates the same synthetic document (three axes, one level) through the shared evaluator and asserts these numbers.
//! Real manifests are checked with `assembly-render probe MANIFEST field_probe.json` against
//! `PieceChain::source_um`.

use assembly_render::field::Bspline;
use serde_json::{json, Value};

fn pin_doc() -> Value {
    let base: Vec<f64> = (0..72)
        .map(|i| (((i * 37) % 23) as f64 - 11.0) * 9.5)
        .collect();
    let lev: Vec<f64> = (0..81)
        .map(|i| (((i * 53) % 29) as f64 - 14.0) * 3.25)
        .collect();
    let nest = |v: &[f64], nz: usize, ny: usize, nx: usize| -> Value {
        json!((0..3)
            .map(|c| (0..nz)
                .map(|k| (0..ny)
                    .map(|i| (0..nx)
                        .map(|j| v[((c * nz + k) * ny + i) * nx + j])
                        .collect::<Vec<_>>())
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>())
    };
    json!({"type": "bspline_displacement_v1", "frame": "layer_physical_um", "axes": ["x", "y", "z"],
           "origin_um": [-1000.0, 500.0, 0.0], "spacing_um": [700.0, 900.0, 2400.0], "shape": [2, 3, 4],
           "ctrl_um": nest(&base, 2, 3, 4), "basis": "uniform_cubic_bspline", "knot_origin_offset": -1,
           "min_reader_version": 2,
           "levels": [{"origin_um": [-500.0, 800.0, 1200.0], "spacing_um": [350.0, 450.0, 1200.0], "shape": [3, 3, 3],
                       "ctrl_um": nest(&lev, 3, 3, 3)}]})
}

const PIN_POINTS: [[f64; 3]; 5] = [
    [-800.0, 1300.0, 600.0],
    [0.0, 1900.0, 2500.0],
    [1200.0, 600.0, -300.0],
    [-1700.0, 2600.0, 5000.0],
    [333.3, 1111.1, 1800.0],
];
const PIN_D_UM: [[f64; 3]; 5] = [
    [
        -1.29659750666816755e1,
        -8.79744956834110070e0,
        8.52096517327543346e0,
    ],
    [
        6.26934320234649167e0,
        -1.82383441857163797e0,
        -9.22509859867399129e0,
    ],
    [
        1.15587037206811267e1,
        9.33036686918252656e0,
        -2.53599499212297665e1,
    ],
    [
        -7.56584987282806876e-1,
        7.86697822597545393e-1,
        -1.22960744201849242e-1,
    ],
    [
        1.72125672221288752e1,
        2.65958728397982469e0,
        4.08999702808503596e0,
    ],
];

#[test]
fn field_eval_pinned() {
    let b = Bspline::from_json(&pin_doc()).unwrap();
    for (p, want) in PIN_POINTS.iter().zip(PIN_D_UM) {
        let d = b.displacement(*p);
        for a in 0..3 {
            assert!((d[a] - want[a]).abs() < 1e-9, "{p:?}: {d:?} vs {want:?}");
        }
    }
}

#[test]
fn field_axes_map_both_coordinates_and_vectors() {
    // At knot zero each axis contributes 4/6. The unused Y axis must have no effect.
    let mut doc = json!({
        "type": "bspline_displacement_v1", "axes": ["z", "x"],
        "origin_um": [70.0, 10.0], "spacing_um": [2.0, 3.0],
        "shape": [1, 1], "ctrl_um": [[[9.0]], [[-18.0]]]
    });
    let field = Bspline::from_json(&doc).unwrap();
    assert_eq!(field.displacement([10.0, 200.0, 70.0]), [-8.0, 0.0, 4.0]);
    assert_eq!(field.displacement([10.0, 200.0, 74.0]), [0.0; 3]);
    doc["axes"] = json!(["x", "x"]);
    assert!(Bspline::from_json(&doc).is_err());
}
