// SPDX-License-Identifier: MIT
//! Uniform cubic B-spline displacement of one image layer (`bspline_displacement_v1`).
//!
//! The single implementation of the field document and its evaluation, shared by ROZT
//! (`newvolim-protocol` re-exports it) and the stitching pipeline (fit, export, renders).
//!
//! The interchange document is deliberately snake_case and independent of ROZT's camelCase wire
//! conventions so that the same JSON is written by the stitching pipeline, stored beside a
//! dataset, carried in layer summaries, saved in shared views and read back by Python.
//!
//! Semantics (see `ROZT docs/design/BSPLINE_TRANSFORM_LAYERS.md`): the content shown at layer-physical point `p`
//! is sampled from the layer at `p + D(p)`, where
//!
//! ```text
//! t_a = (p_a - origin_um[0]) / spacing_um[0]          (a = axes[0], normally x)
//! t_b = (p_b - origin_um[1]) / spacing_um[1]          (b = axes[1], normally y)
//! D(p) = sum_{i<ny, j<nx} B3(t_a - j) B3(t_b - i) ctrl_um[:, i, j]
//! ```
//!
//! `B3` is the centred uniform cubic B-spline. Control points outside the stored grid are zero.
//! The layer-physical frame is the layer's own NGFF physical coordinate system (level-0 voxel
//! `i` centre at `translation + i * scale`) before ROZT's rigid instance placement.

#[cfg(feature = "schema")]
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

mod jacobian;
pub use jacobian::bspline_derivative_weights;

pub const BSPLINE_DISPLACEMENT_V1: &str = "bspline_displacement_v1";
pub const BSPLINE_FRAME_LAYER_PHYSICAL_UM: &str = "layer_physical_um";
pub const BSPLINE_BASIS_UNIFORM_CUBIC: &str = "uniform_cubic_bspline";
/// Upper bound on the control points of one grid (base or level).
pub const BSPLINE_MAX_CONTROL_POINTS: usize = 512 * 512;
/// Upper bound on the knots along any one axis of a grid. Renderers hold a grid as one 3D float
/// texture (WebGL2 guarantees only 256 texels per axis; desktop GPUs offer 2048 or more, and the
/// viewer checks the real limit before uploading), and the least-squares refits factor one
/// `n x n` normal matrix per axis.
pub const BSPLINE_MAX_KNOTS_PER_AXIS: usize = 1024;
/// Upper bound on the control points of a whole field (base plus every level). At three
/// components of 8 incompressible bytes the encoded document stays below 17 MB (base64 of
/// `3 * 8 * 2^19` bytes), inside the 32 MiB deformation and snapshot request limits.
pub const BSPLINE_MAX_TOTAL_CONTROL_POINTS: usize = 1 << 19;
/// Fold limit for edited fields (`L_ENTRY`): every neighbour coefficient difference, divided by
/// the knot spacing along that neighbour direction, must be at most this. It bounds every
/// Jacobian entry `|dD_i/dx_j|` (the derivative of a cubic B-spline is a quadratic B-spline of
/// coefficient differences, whose weights sum to at most one), so `||J||_2 <= ||J||_F <= 0.5` and
/// `x -> x + D(x)` is injective with margin. Control points outside the grid count as zero.
pub const BSPLINE_MAX_JACOBIAN_ENTRY: f64 = 0.25;
/// Highest `min_reader_version` this implementation renders (2: summed `levels`; 3: `ctrl_um`
/// may be an encoded binary grid, see [`ControlGrid`]).
pub const BSPLINE_READER_VERSION: u32 = 3;
/// `min_reader_version` of a document whose only newer feature is `levels`.
pub const BSPLINE_LEVELS_READER_VERSION: u32 = 2;
/// `min_reader_version` of a document with an encoded `ctrl_um` grid.
pub const BSPLINE_ENCODED_GRID_READER_VERSION: u32 = 3;
/// `ctrl_um` encoding: little-endian f64 values in `[component][(z)][y][x]` order, byte-shuffled
/// (all first bytes, then all second bytes, ...), zlib-compressed (RFC 1950), standard base64.
/// Lossless; written for grids of at least [`BSPLINE_ENCODED_GRID_MIN_VALUES`] values.
pub const BSPLINE_GRID_ENCODING_F64: &str = "f64le_shuffle_zlib_base64";
/// As [`BSPLINE_GRID_ENCODING_F64`] with little-endian f32 values (read only; for producers that
/// quantise).
pub const BSPLINE_GRID_ENCODING_F32: &str = "f32le_shuffle_zlib_base64";
/// Smaller grids stay nested JSON arrays (readable, and older readers still open the document).
pub const BSPLINE_ENCODED_GRID_MIN_VALUES: usize = 64;
/// Largest number of grids (base plus `levels`) in one field; renderers evaluate at most this many.
pub const BSPLINE_MAX_GRIDS: usize = 8;

/// One neighbour pair of a control grid that exceeds [`BSPLINE_MAX_JACOBIAN_ENTRY`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BSplineFoldViolation {
    pub component: usize,
    /// `[j, i, k]` knots; one may lie just outside the grid (its coefficient is zero).
    pub knots: [[i64; 3]; 2],
    /// `|c_a - c_b| / spacing` along the pair's direction.
    pub ratio: f64,
}

fn within_fold_limit(difference: f64, spacing: f64, entry_limit: f64) -> bool {
    let limit = entry_limit * spacing;
    difference.abs() <= limit + 1e-9 * limit.max(1.0)
}

fn default_frame() -> String {
    BSPLINE_FRAME_LAYER_PHYSICAL_UM.into()
}
fn default_axes() -> Vec<String> {
    vec!["x".into(), "y".into()]
}
fn default_basis() -> String {
    BSPLINE_BASIS_UNIFORM_CUBIC.into()
}
fn default_knot_origin_offset() -> i32 {
    -1
}

/// Displacements below this (micrometres, everywhere) are treated as no deformation.
pub const IDENTITY_DISPLACEMENT_UM: f64 = 1e-6;

/// The interchange document. Unknown keys are preserved verbatim so that a producer may extend
/// the format additively (provenance, fit scores, ...) and still receive them back.
///
/// A field has two or three axes (`axes`, e.g. `["x","y"]` or `["x","y","z"]`), one displacement
/// component per axis. `origin_um` and `spacing_um` follow `axes`; `shape` and the nesting of
/// `ctrl_um` list the last axis first (`[ny, nx]` / `[nz, ny, nx]`).
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(remote = "Self")]
pub struct BSplineDisplacementV1 {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default = "default_frame")]
    pub frame: String,
    #[serde(default = "default_axes")]
    pub axes: Vec<String>,
    /// Physical position of knot 0 along each field axis.
    pub origin_um: Vec<f64>,
    /// Knot spacing along each field axis.
    pub spacing_um: Vec<f64>,
    /// Knot counts, last axis first: `[ny, nx]` or `[nz, ny, nx]`.
    pub shape: Vec<u32>,
    /// `[component][(nz)][ny][nx]`: one displacement component per field axis, micrometres.
    pub ctrl_um: ControlGrid,
    #[serde(default = "default_basis")]
    pub basis: String,
    #[serde(default = "default_knot_origin_offset")]
    pub knot_origin_offset: i32,
    /// Further control grids over the same axes, summed with this one (a hierarchical B-spline:
    /// `D = D_base + sum D_level`). Writers set `min_reader_version` to 2 when levels are present
    /// so that readers that only evaluate the base grid reject the document.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<BSplineLevel>,
    /// Lowest reader version that renders this document correctly (absent: 1). In memory this is
    /// the requirement of the content (2 with `levels`); writing adds the requirement of the grid
    /// encoding (3 when a `ctrl_um` is encoded), and reading drops it again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_reader_version: Option<u32>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One further grid of a [`BSplineDisplacementV1`] (same axes and basis), e.g. a finer grid over
/// a region.
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct BSplineLevel {
    pub origin_um: Vec<f64>,
    pub spacing_um: Vec<f64>,
    /// Knot counts, last axis first.
    pub shape: Vec<u32>,
    pub ctrl_um: ControlGrid,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl BSplineDisplacementV1 {
    /// Whether writing this document encodes at least one control grid.
    fn writes_encoded_grid(&self) -> bool {
        self.ctrl_um.writes_encoded()
            || self
                .levels
                .iter()
                .any(|level| level.ctrl_um.writes_encoded())
    }
}

impl Serialize for BSplineDisplacementV1 {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.writes_encoded_grid()
            && self.min_reader_version.unwrap_or(1) < BSPLINE_ENCODED_GRID_READER_VERSION
        {
            let mut wire = self.clone();
            wire.min_reader_version = Some(BSPLINE_ENCODED_GRID_READER_VERSION);
            BSplineDisplacementV1::serialize(&wire, serializer)
        } else {
            BSplineDisplacementV1::serialize(self, serializer)
        }
    }
}

impl<'de> Deserialize<'de> for BSplineDisplacementV1 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut field = BSplineDisplacementV1::deserialize(deserializer)?;
        // Version 3 only announces the grid encoding, which is gone once decoded.
        if field.min_reader_version == Some(BSPLINE_ENCODED_GRID_READER_VERSION) {
            field.min_reader_version =
                (!field.levels.is_empty()).then_some(BSPLINE_LEVELS_READER_VERSION);
        }
        Ok(field)
    }
}

/// Displacement of one grid at a point along the field axes.
///
/// Sums `w * ctrl` over the cubic taps in the order k (third axis), i (second), j (first), with
/// `w = (w_k * w_i) * w_j`; taps outside the grid contribute nothing (they are skipped, not added
/// as zeros). Two- and three-axis grids take a specialised path that visits exactly the in-grid
/// taps in the same order with the same products, so its results are bit-identical to the plain
/// per-tap form (`evaluate_grid_generic`, kept for any other axis count; test
/// `fast_evaluate_grid_is_bit_identical`).
fn evaluate_grid(
    dims: usize,
    origin: &[f64],
    spacing: &[f64],
    ctrl: &ControlGrid,
    p: [f64; 3],
) -> [f64; 3] {
    match dims {
        2 => evaluate_grid_d::<2>(origin, spacing, ctrl, p),
        3 => evaluate_grid_d::<3>(origin, spacing, ctrl, p),
        _ => evaluate_grid_generic(dims, origin, spacing, ctrl, p),
    }
}

/// The tap positions `t` in `0..taps` whose index `start + t` lies in `0..n` (a contiguous range).
#[inline(always)]
fn tap_range(start: i64, taps: usize, n: usize) -> std::ops::Range<usize> {
    let lo = start.saturating_neg().clamp(0, taps as i64) as usize;
    let hi = (n as i64).saturating_sub(start).clamp(0, taps as i64) as usize;
    lo..hi.max(lo)
}

#[inline(always)]
fn evaluate_grid_d<const D: usize>(
    origin: &[f64],
    spacing: &[f64],
    ctrl: &ControlGrid,
    p: [f64; 3],
) -> [f64; 3] {
    let [nx, ny, nz] = ctrl.counts();
    let (j0, wx) = bspline_weights((p[0] - origin[0]) / spacing[0]);
    let (i0, wy) = bspline_weights((p[1] - origin[1]) / spacing[1]);
    let (k0, wk, k_taps) = if D == 3 {
        let (k0, wk) = bspline_weights((p[2] - origin[2]) / spacing[2]);
        (k0, wk, 4)
    } else {
        (0, [1.0, 0.0, 0.0, 0.0], 1)
    };
    let mut out = [0.0; 3];
    let (kr, ir, jr) = (
        tap_range(k0, k_taps, nz),
        tap_range(i0, 4, ny),
        tap_range(j0, 4, nx),
    );
    if kr.is_empty() || ir.is_empty() || jr.is_empty() {
        return out;
    }
    let cstride = nz * ny * nx;
    let values = ctrl.values();
    // one slice per component: [component][k][i][j]
    let comp: [&[f64]; D] = std::array::from_fn(|c| &values[c * cstride..(c + 1) * cstride]);
    let wxs = &wx[jr.clone()];
    let jstart = (j0 + jr.start as i64) as usize;
    let mut acc = [0.0f64; D];
    for ck in kr {
        let k = (k0 + ck as i64) as usize;
        let weight_k = wk[ck];
        for a in ir.clone() {
            let i = (i0 + a as i64) as usize;
            let wki = weight_k * wy[a];
            let row = (k * ny + i) * nx + jstart;
            for c in 0..D {
                let src = &comp[c][row..row + wxs.len()];
                let mut s = acc[c];
                for (weight_x, v) in wxs.iter().zip(src) {
                    s += (wki * weight_x) * v;
                }
                acc[c] = s;
            }
        }
    }
    out[..D].copy_from_slice(&acc);
    out
}

/// Points evaluated together by [`BSplineDisplacementV1::displacement3_many`].
pub const EVAL_LANES: usize = 4;

/// [`evaluate_grid_d`] at `EVAL_LANES` points at once. Every point visits its in-grid taps in the
/// single-point order with the same products, so each lane's result has the single-point bits;
/// the lanes only interleave, which lets the independent addition chains overlap.
#[inline(always)]
fn evaluate_grid_lanes<const D: usize, const C: usize>(
    origin: &[f64],
    spacing: &[f64],
    ctrl: &ControlGrid,
    ps: &[[f64; 3]; EVAL_LANES],
) -> [[f64; 3]; EVAL_LANES] {
    const L: usize = EVAL_LANES;
    let [nx, ny, nz] = ctrl.counts();
    let k_taps = if D == 3 { 4 } else { 1 };
    let mut j0 = [0i64; L];
    let mut i0 = [0i64; L];
    let mut k0 = [0i64; L];
    let mut wx = [[0.0; 4]; L];
    let mut wy = [[0.0; 4]; L];
    let mut wk = [[1.0, 0.0, 0.0, 0.0]; L];
    // per lane and axis: bit t set = tap t inside the grid
    let mut ok = [[0u8; 3]; L];
    for l in 0..L {
        let p = ps[l];
        (j0[l], wx[l]) = bspline_weights((p[0] - origin[0]) / spacing[0]);
        (i0[l], wy[l]) = bspline_weights((p[1] - origin[1]) / spacing[1]);
        if D == 3 {
            (k0[l], wk[l]) = bspline_weights((p[2] - origin[2]) / spacing[2]);
        }
        let bits = |r: std::ops::Range<usize>| r.fold(0u8, |m, t| m | (1 << t));
        ok[l] = [
            bits(tap_range(j0[l], 4, nx)),
            bits(tap_range(i0[l], 4, ny)),
            bits(tap_range(k0[l], k_taps, nz)),
        ];
    }
    let cstride = nz * ny * nx;
    let values = ctrl.values();
    let mut acc = [[0.0f64; C]; L];
    if cstride == 0 {
        return [[0.0; 3]; L];
    }
    let comp: [&[f64]; C] = std::array::from_fn(|c| &values[c * cstride..(c + 1) * cstride]);
    if ok.iter().all(|o| *o == ok[0]) {
        // the same in-grid taps in every lane (the usual case): one set of ranges, no tests in the loop
        let range = |m: u8| (m.trailing_zeros() as usize)..(8 - m.leading_zeros() as usize);
        let (jr, ir, kr) = (range(ok[0][0]), range(ok[0][1]), range(ok[0][2]));
        if jr.is_empty() || ir.is_empty() || kr.is_empty() {
            return [[0.0; 3]; L];
        }
        // index of tap (0, 0, 0); tap (ck, a, b) is at base + (ck ny + a) nx + b (taps in range only)
        let base: [i64; L] =
            std::array::from_fn(|l| (k0[l] * ny as i64 + i0[l]) * nx as i64 + j0[l]);
        for ck in kr {
            for a in ir.clone() {
                let wki: [f64; L] = std::array::from_fn(|l| wk[l][ck] * wy[l][a]);
                let row = ((ck * ny + a) * nx) as i64;
                for b in jr.clone() {
                    for l in 0..L {
                        let w = wki[l] * wx[l][b];
                        let at = (base[l] + row + b as i64) as usize;
                        for c in 0..C {
                            acc[l][c] += w * comp[c][at];
                        }
                    }
                }
            }
        }
        let mut out = [[0.0; 3]; L];
        for l in 0..L {
            out[l][..C].copy_from_slice(&acc[l]);
        }
        return out;
    }
    for ck in 0..k_taps {
        for a in 0..4 {
            for b in 0..4 {
                for l in 0..L {
                    if ok[l][2] >> ck & ok[l][1] >> a & ok[l][0] >> b & 1 == 0 {
                        continue;
                    }
                    let (k, i, j) = (
                        (k0[l] + ck as i64) as usize,
                        (i0[l] + a as i64) as usize,
                        (j0[l] + b as i64) as usize,
                    );
                    let at = (k * ny + i) * nx + j;
                    let w = (wk[l][ck] * wy[l][a]) * wx[l][b];
                    for c in 0..C {
                        acc[l][c] += w * comp[c][at];
                    }
                }
            }
        }
    }
    let mut out = [[0.0; 3]; L];
    for l in 0..L {
        out[l][..C].copy_from_slice(&acc[l]);
    }
    out
}

/// [`evaluate_grid`] for any axis count, one tap at a time.
fn evaluate_grid_generic(
    dims: usize,
    origin: &[f64],
    spacing: &[f64],
    ctrl: &ControlGrid,
    p: [f64; 3],
) -> [f64; 3] {
    let counts = ctrl.counts();
    let tap = |d: usize| bspline_weights((p[d] - origin[d]) / spacing[d]);
    let taps = [
        tap(0),
        tap(1),
        if dims == 3 {
            tap(2)
        } else {
            (0, [1.0, 0.0, 0.0, 0.0])
        },
    ];
    let (k_taps, k0, wk) = if dims == 3 {
        (4, taps[2].0, taps[2].1)
    } else {
        (1, 0, [1.0, 0.0, 0.0, 0.0])
    };
    let (j0, wx) = taps[0];
    let (i0, wy) = taps[1];
    let mut out = [0.0; 3];
    for (c_k, weight_k) in wk.iter().enumerate().take(k_taps) {
        let k = k0 + c_k as i64;
        if !(0..counts[2] as i64).contains(&k) {
            continue;
        }
        for (a, weight_y) in wy.iter().enumerate() {
            let i = i0 + a as i64;
            if !(0..counts[1] as i64).contains(&i) {
                continue;
            }
            for (b, weight_x) in wx.iter().enumerate() {
                let j = j0 + b as i64;
                if !(0..counts[0] as i64).contains(&j) {
                    continue;
                }
                let w = weight_k * weight_y * weight_x;
                for (c, value) in out.iter_mut().enumerate().take(dims) {
                    *value += w * ctrl.get(c, k as usize, i as usize, j as usize);
                }
            }
        }
    }
    out
}

/// Control coefficients of a 2- or 3-axis grid, stored flat as `[component][k][i][j]`
/// (`k` along the third axis, `i` the second, `j` the first). On the wire it is either the nested
/// array `[component][i][j]` (two axes) or `[component][k][i][j]` (three axes), or (reader
/// version 3) an encoded object
/// `{"encoding": "f64le_shuffle_zlib_base64", "shape": [component, (k,) i, j], "data": "..."}`
/// holding the same values in the same order (see [`BSPLINE_GRID_ENCODING_F64`]). Writers encode
/// grids of at least [`BSPLINE_ENCODED_GRID_MIN_VALUES`] values; readers accept both forms.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControlGrid {
    components: usize,
    /// `[n_first, n_second, n_third]`; `n_third` is 1 for two axes.
    counts: [usize; 3],
    values: Vec<f64>,
}

impl ControlGrid {
    pub fn zeros(components: usize, counts: [usize; 3]) -> Self {
        Self {
            components,
            counts,
            values: vec![0.0; components * counts[0] * counts[1] * counts[2]],
        }
    }

    pub fn components(&self) -> usize {
        self.components
    }

    pub fn counts(&self) -> [usize; 3] {
        self.counts
    }

    fn index(&self, component: usize, k: usize, i: usize, j: usize) -> usize {
        ((component * self.counts[2] + k) * self.counts[1] + i) * self.counts[0] + j
    }

    pub fn get(&self, component: usize, k: usize, i: usize, j: usize) -> f64 {
        self.values[self.index(component, k, i, j)]
    }

    pub fn set(&mut self, component: usize, k: usize, i: usize, j: usize, value: f64) {
        let at = self.index(component, k, i, j);
        self.values[at] = value;
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }
}

/// The encoded wire form of a [`ControlGrid`].
#[derive(Deserialize, Serialize)]
struct EncodedControlGrid {
    encoding: String,
    /// `[component, i, j]` (two axes) or `[component, k, i, j]` (three axes).
    shape: Vec<u64>,
    data: String,
}

impl ControlGrid {
    /// The nesting depth of the wire form: 4 for three components, 3 otherwise.
    fn wire_shape(&self) -> Vec<u64> {
        let [nx, ny, nz] = self.counts.map(|n| n as u64);
        if self.components == 3 {
            vec![3, nz, ny, nx]
        } else {
            vec![self.components as u64, ny, nx]
        }
    }

    fn writes_encoded(&self) -> bool {
        self.values.len() >= BSPLINE_ENCODED_GRID_MIN_VALUES
    }

    fn encode(&self) -> EncodedControlGrid {
        use base64::Engine as _;
        let count = self.values.len();
        let mut shuffled = vec![0u8; count * 8];
        for (index, value) in self.values.iter().enumerate() {
            for (byte, b) in value.to_le_bytes().into_iter().enumerate() {
                shuffled[byte * count + index] = b;
            }
        }
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&shuffled, 9);
        EncodedControlGrid {
            encoding: BSPLINE_GRID_ENCODING_F64.into(),
            shape: self.wire_shape(),
            data: base64::engine::general_purpose::STANDARD.encode(packed),
        }
    }

    fn decode(encoded: &EncodedControlGrid) -> Result<Self, String> {
        use base64::Engine as _;
        let width = match encoded.encoding.as_str() {
            BSPLINE_GRID_ENCODING_F64 => 8,
            BSPLINE_GRID_ENCODING_F32 => 4,
            other => return Err(format!("unsupported ctrl_um encoding {other:?}")),
        };
        // Bound the inflated size before inflating (no decompression bombs): at most three
        // components of the largest admitted grid.
        let count = encoded
            .shape
            .iter()
            .try_fold(1u64, |acc, n| acc.checked_mul(*n))
            .filter(|count| *count <= 3 * BSPLINE_MAX_CONTROL_POINTS as u64)
            .ok_or("an encoded ctrl_um is larger than the largest admitted grid")?
            as usize;
        let shape: Vec<usize> = encoded.shape.iter().map(|n| *n as usize).collect();
        let (components, counts) = match shape[..] {
            [c, ny, nx] => (c, [nx, ny, 1]),
            [c, nz, ny, nx] => (c, [nx, ny, nz]),
            _ => return Err("an encoded ctrl_um needs shape [component, (z,) y, x]".into()),
        };
        let packed = base64::engine::general_purpose::STANDARD
            .decode(encoded.data.as_bytes())
            .map_err(|error| format!("ctrl_um data is not base64: {error}"))?;
        let shuffled =
            miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&packed, count * width)
                .map_err(|error| {
                    format!("ctrl_um data is not a zlib stream of the declared size: {error:?}")
                })?;
        if shuffled.len() != count * width {
            return Err(format!(
                "ctrl_um data holds {} bytes, shape needs {}",
                shuffled.len(),
                count * width
            ));
        }
        let values = (0..count)
            .map(|index| {
                if width == 8 {
                    f64::from_le_bytes(std::array::from_fn(|byte| shuffled[byte * count + index]))
                } else {
                    f32::from_le_bytes(std::array::from_fn(|byte| shuffled[byte * count + index]))
                        as f64
                }
            })
            .collect();
        Ok(Self {
            components,
            counts,
            values,
        })
    }
}

impl Serialize for ControlGrid {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.writes_encoded() {
            self.encode().serialize(serializer)
        } else {
            self.serialize_nested(serializer)
        }
    }
}

impl ControlGrid {
    /// The nested-array wire form (version 1/2 readers).
    fn serialize_nested<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let [nx, ny, nz] = self.counts;
        let row = |c: usize, k: usize, i: usize| -> Vec<f64> {
            (0..nx).map(|j| self.get(c, k, i, j)).collect()
        };
        let plane =
            |c: usize, k: usize| -> Vec<Vec<f64>> { (0..ny).map(|i| row(c, k, i)).collect() };
        if self.components == 3 {
            let value: Vec<Vec<Vec<Vec<f64>>>> = (0..3)
                .map(|c| (0..nz).map(|k| plane(c, k)).collect())
                .collect();
            value.serialize(serializer)
        } else {
            let value: Vec<Vec<Vec<f64>>> = (0..self.components).map(|c| plane(c, 0)).collect();
            value.serialize(serializer)
        }
    }

    /// The nested-array form as JSON, whatever the size (what older writers produce).
    pub fn to_nested_json(&self) -> serde_json::Value {
        self.serialize_nested(serde_json::value::Serializer)
            .expect("a control grid serializes")
    }
}

impl<'de> Deserialize<'de> for ControlGrid {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.is_object() {
            let encoded: EncodedControlGrid =
                serde_json::from_value(value).map_err(D::Error::custom)?;
            return ControlGrid::decode(&encoded).map_err(D::Error::custom);
        }
        let depth = {
            let mut depth = 0;
            let mut at = &value;
            while let Some(first) = at.as_array().and_then(|items| items.first()) {
                depth += 1;
                at = first;
            }
            depth
        };
        let cube: Vec<Vec<Vec<Vec<f64>>>> = match depth {
            3 => serde_json::from_value::<Vec<Vec<Vec<f64>>>>(value)
                .map_err(D::Error::custom)?
                .into_iter()
                .map(|plane| vec![plane])
                .collect(),
            4 => serde_json::from_value(value).map_err(D::Error::custom)?,
            _ => {
                return Err(D::Error::custom(
                    "ctrl_um must be a [component][(z)][y][x] array",
                ))
            }
        };
        let components = cube.len();
        let nz = cube.first().map_or(0, Vec::len);
        let ny = cube.first().and_then(|c| c.first()).map_or(0, Vec::len);
        let nx = cube
            .first()
            .and_then(|c| c.first())
            .and_then(|p| p.first())
            .map_or(0, Vec::len);
        if cube.iter().any(|c| {
            c.len() != nz
                || c.iter()
                    .any(|p| p.len() != ny || p.iter().any(|r| r.len() != nx))
        }) {
            return Err(D::Error::custom("ctrl_um must be a rectangular array"));
        }
        let values = cube.into_iter().flatten().flatten().flatten().collect();
        Ok(Self {
            components,
            counts: [nx, ny, nz],
            values,
        })
    }
}

#[cfg(feature = "schema")]
impl JsonSchema for ControlGrid {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "BSplineControlGrid".into()
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "oneOf": [
                { "type": "array", "description": "nested [component][(z)][y][x] micrometres" },
                {
                    "type": "object",
                    "required": ["encoding", "shape", "data"],
                    "properties": {
                        "encoding": { "enum": [BSPLINE_GRID_ENCODING_F64, BSPLINE_GRID_ENCODING_F32] },
                        "shape": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                        "data": { "type": "string", "contentEncoding": "base64" }
                    }
                }
            ]
        })
    }
}

/// Cubic B-spline weights for control indices `floor(t)-1 ..= floor(t)+2`.
pub fn bspline_weights(t: f64) -> (i64, [f64; 4]) {
    let base = t.floor();
    let f = t - base;
    let f2 = f * f;
    let f3 = f2 * f;
    (
        base as i64 - 1,
        [
            (1.0 - f).powi(3) / 6.0,
            (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
            (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0,
            f3 / 6.0,
        ],
    )
}

/// Centred uniform cubic B-spline basis with support `[-2, 2]`.
pub fn bspline_basis(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0 {
        2.0 / 3.0 - a * a + 0.5 * a * a * a
    } else if a < 2.0 {
        (2.0 - a).powi(3) / 6.0
    } else {
        0.0
    }
}

fn axis_index(name: &str) -> Option<usize> {
    match name {
        "x" => Some(0),
        "y" => Some(1),
        "z" => Some(2),
        _ => None,
    }
}

/// A knot index `[j, i, k]` (along the first, second and third field axis).
pub type KnotIndex = [usize; 3];

impl BSplineDisplacementV1 {
    /// A zero field covering `[min, max]` (physical, along the two axes) with one spare knot
    /// outside each edge so the full cubic support is editable.
    pub fn zero_covering(
        axes: [usize; 2],
        min: [f64; 2],
        max: [f64; 2],
        spacing: [f64; 2],
    ) -> Self {
        let names = ["x", "y", "z"];
        let count = |d: usize| (((max[d] - min[d]) / spacing[d]).ceil().max(0.0) as usize) + 3;
        let (nx, ny) = (count(0), count(1));
        Self {
            kind: BSPLINE_DISPLACEMENT_V1.into(),
            frame: default_frame(),
            axes: vec![names[axes[0]].into(), names[axes[1]].into()],
            origin_um: vec![min[0] - spacing[0], min[1] - spacing[1]],
            spacing_um: spacing.to_vec(),
            shape: vec![ny as u32, nx as u32],
            ctrl_um: ControlGrid::zeros(2, [nx, ny, 1]),
            basis: default_basis(),
            knot_origin_offset: -1,
            levels: Vec::new(),
            min_reader_version: None,
            extra: Default::default(),
        }
    }

    /// Whether the field moves no point by more than [`IDENTITY_DISPLACEMENT_UM`]. Cubic B-spline
    /// weights are non-negative and sum to one, so the displacement is bounded by the sum over
    /// grids of the largest control magnitude. Renderers draw such a layer as undeformed (plain
    /// tiles and pyramid levels) while the field stays available for editing.
    pub fn is_identity(&self) -> bool {
        let max_abs = |values: &[f64]| {
            values
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()))
        };
        let bound = max_abs(self.ctrl_um.values())
            + self
                .levels
                .iter()
                .map(|level| max_abs(level.ctrl_um.values()))
                .sum::<f64>();
        bound < IDENTITY_DISPLACEMENT_UM
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.kind != BSPLINE_DISPLACEMENT_V1 {
            return Err(format!(
                "deformation type must be {BSPLINE_DISPLACEMENT_V1}"
            ));
        }
        if self.frame != BSPLINE_FRAME_LAYER_PHYSICAL_UM {
            return Err(format!("unsupported deformation frame {:?}", self.frame));
        }
        if self.basis != BSPLINE_BASIS_UNIFORM_CUBIC {
            return Err(format!("unsupported deformation basis {:?}", self.basis));
        }
        if self.knot_origin_offset != -1 {
            return Err("only knot_origin_offset -1 is supported".into());
        }
        let axes = self.field_axes()?;
        let dims = axes.len();
        if self.origin_um.len() != dims || self.spacing_um.len() != dims || self.shape.len() != dims
        {
            return Err("origin_um, spacing_um and shape need one entry per field axis".into());
        }
        if self
            .origin_um
            .iter()
            .chain(&self.spacing_um)
            .any(|value| !value.is_finite())
            || self.spacing_um.iter().any(|value| *value <= 0.0)
        {
            return Err("origin_um must be finite and spacing_um positive".into());
        }
        let counts = self.counts();
        let total = counts.iter().product::<usize>();
        if counts.iter().any(|n| *n == 0) || total > BSPLINE_MAX_CONTROL_POINTS {
            return Err(format!(
                "control grid shape must be nonempty with at most {BSPLINE_MAX_CONTROL_POINTS} points"
            ));
        }
        if counts.iter().any(|n| *n > BSPLINE_MAX_KNOTS_PER_AXIS) {
            return Err(format!(
                "a control grid has at most {BSPLINE_MAX_KNOTS_PER_AXIS} knots along each axis"
            ));
        }
        if self.ctrl_um.components() != dims
            || self.ctrl_um.counts() != counts
            || self.ctrl_um.values().iter().any(|v| !v.is_finite())
        {
            return Err("ctrl_um must be a finite [component][(z)][y][x] array matching shape, one component per axis".into());
        }
        if self
            .min_reader_version
            .is_some_and(|version| version > BSPLINE_READER_VERSION)
        {
            return Err(format!(
                "this deformation needs reader version {} (supported: {BSPLINE_READER_VERSION})",
                self.min_reader_version.unwrap_or_default()
            ));
        }
        if 1 + self.levels.len() > BSPLINE_MAX_GRIDS {
            return Err(format!(
                "a deformation has at most {BSPLINE_MAX_GRIDS} grids (base plus levels)"
            ));
        }
        if self.total_control_points() > BSPLINE_MAX_TOTAL_CONTROL_POINTS {
            return Err(format!(
                "a deformation has at most {BSPLINE_MAX_TOTAL_CONTROL_POINTS} control points over all its grids"
            ));
        }
        for index in 0..self.levels.len() {
            let level = self.level_only(index).ok_or("missing level")?;
            level
                .validate()
                .map_err(|error| format!("level {}: {error}", index + 1))?;
        }
        Ok(())
    }

    /// Control points (knots) of the base grid and every level.
    pub fn total_control_points(&self) -> usize {
        let knots = |shape: &[u32]| shape.iter().map(|n| *n as usize).product::<usize>();
        knots(&self.shape)
            + self
                .levels
                .iter()
                .map(|level| knots(&level.shape))
                .sum::<usize>()
    }

    /// Scene axis indices (`x` = 0, `y` = 1, `z` = 2) of the field's two or three axes.
    pub fn field_axes(&self) -> Result<Vec<usize>, String> {
        let axes: Vec<usize> = self
            .axes
            .iter()
            .map(|name| axis_index(name))
            .collect::<Option<_>>()
            .ok_or("deformation axes must name x, y or z")?;
        if !(2..=3).contains(&axes.len())
            || (0..axes.len()).any(|a| axes[a + 1..].contains(&axes[a]))
        {
            return Err("deformation axes must name two or three distinct axes".into());
        }
        Ok(axes)
    }

    /// The two axes of a two-axis field. Tools that only handle in-plane fields use this; it
    /// fails for a three-axis field.
    pub fn axis_indices(&self) -> Result<[usize; 2], String> {
        match self.field_axes()?.as_slice() {
            [a, b] => Ok([*a, *b]),
            _ => Err("this operation needs a two-axis field".into()),
        }
    }

    /// Number of field axes (2 or 3).
    pub fn dims(&self) -> usize {
        self.axes.len()
    }

    /// `[nx, ny, nz]` knot counts along the first, second and third axis (`nz` = 1 for two axes).
    pub fn counts(&self) -> [usize; 3] {
        let n = |axis: usize| -> usize {
            let d = self.shape.len();
            if axis < d {
                self.shape[d - 1 - axis] as usize
            } else {
                1
            }
        };
        [n(0), n(1), n(2)]
    }

    pub fn ny(&self) -> usize {
        self.counts()[1]
    }

    pub fn nx(&self) -> usize {
        self.counts()[0]
    }

    pub fn nz(&self) -> usize {
        self.counts()[2]
    }

    /// Control of knot `(i, j)` of a two-axis field (layer `k = 0`).
    pub fn control(&self, i: usize, j: usize) -> [f64; 2] {
        [self.ctrl_um.get(0, 0, i, j), self.ctrl_um.get(1, 0, i, j)]
    }

    pub fn set_control(&mut self, i: usize, j: usize, value: [f64; 2]) {
        self.ctrl_um.set(0, 0, i, j, value[0]);
        self.ctrl_um.set(1, 0, i, j, value[1]);
    }

    /// Control of knot `[j, i, k]`, one value per field axis (the third is 0 for two axes).
    pub fn control3(&self, knot: KnotIndex) -> [f64; 3] {
        std::array::from_fn(|c| {
            if c < self.dims() {
                self.ctrl_um.get(c, knot[2], knot[1], knot[0])
            } else {
                0.0
            }
        })
    }

    pub fn set_control3(&mut self, knot: KnotIndex, value: [f64; 3]) {
        for (c, v) in value.iter().enumerate().take(self.dims()) {
            self.ctrl_um.set(c, knot[2], knot[1], knot[0], *v);
        }
    }

    /// Physical position of knot `(i, j)` along `(axes[0], axes[1])`.
    pub fn knot_position(&self, i: usize, j: usize) -> [f64; 2] {
        [
            self.origin_um[0] + j as f64 * self.spacing_um[0],
            self.origin_um[1] + i as f64 * self.spacing_um[1],
        ]
    }

    /// Physical position of knot `[j, i, k]` along the field axes (third 0 for two axes).
    pub fn knot_position3(&self, knot: KnotIndex) -> [f64; 3] {
        std::array::from_fn(|d| {
            if d < self.dims() {
                self.origin_um[d] + knot[d] as f64 * self.spacing_um[d]
            } else {
                0.0
            }
        })
    }

    /// Displacement of a two-axis field at physical `(p_a, p_b)`, micrometres.
    pub fn displacement(&self, p: [f64; 2]) -> [f64; 2] {
        let d = self.displacement3([p[0], p[1], 0.0]);
        [d[0], d[1]]
    }

    /// Displacement at a physical point given along the field axes (the third coordinate is
    /// ignored for two axes); one component per field axis, the third 0 for two axes. The sum
    /// over the base grid and every level.
    pub fn displacement3(&self, p: [f64; 3]) -> [f64; 3] {
        let mut out = evaluate_grid(
            self.dims(),
            &self.origin_um,
            &self.spacing_um,
            &self.ctrl_um,
            p,
        );
        let extra = self.levels_displacement3(p);
        for c in 0..3 {
            out[c] += extra[c];
        }
        out
    }

    /// [`Self::displacement3`] at many points: `out[n] = displacement3(points[n])`, bit for bit.
    /// Points are evaluated [`EVAL_LANES`] at a time with their sums interleaved: each point's
    /// sums keep exactly the order of the single-point evaluation, but the independent chains of
    /// several points overlap instead of waiting on one addition after another.
    pub fn displacement3_many(&self, points: &[[f64; 3]], out: &mut [[f64; 3]]) {
        assert_eq!(
            points.len(),
            out.len(),
            "displacement3_many: points and out differ in length"
        );
        self.many_impl(points, out, false);
    }

    /// The first two components of [`Self::displacement3`] at many points (`out[n]` =
    /// `displacement3(points[n])[..2]`, bit for bit), without summing the third axis' component of
    /// a three-axis field (in-plane renders); otherwise as [`Self::displacement3_many`].
    pub fn displacement_xy_many(&self, points: &[[f64; 3]], out: &mut [[f64; 2]]) {
        assert_eq!(
            points.len(),
            out.len(),
            "displacement_xy_many: points and out differ in length"
        );
        const B: usize = 256;
        let mut tmp = [[0.0; 3]; B];
        for (ps, os) in points.chunks(B).zip(out.chunks_mut(B)) {
            let t = &mut tmp[..ps.len()];
            self.many_impl(ps, t, true);
            for (o, v) in os.iter_mut().zip(t.iter()) {
                *o = [v[0], v[1]];
            }
        }
    }

    /// `xy`: components 0 and 1 only (the third may be left unsummed for three-axis fields)
    fn many_impl(&self, points: &[[f64; 3]], out: &mut [[f64; 3]], xy: bool) {
        let dims = self.dims();
        if dims != 2 && dims != 3 {
            for (o, p) in out.iter_mut().zip(points) {
                *o = self.displacement3(*p);
            }
            return;
        }
        let mut pc = points.chunks_exact(EVAL_LANES);
        let mut oc = out.chunks_exact_mut(EVAL_LANES);
        for (ps, os) in (&mut pc).zip(&mut oc) {
            let ps: &[[f64; 3]; EVAL_LANES] = ps.try_into().unwrap();
            let grid = |o: &[f64], s: &[f64], c: &ControlGrid| {
                if dims == 3 && xy {
                    evaluate_grid_lanes::<3, 2>(o, s, c, ps)
                } else if dims == 3 {
                    evaluate_grid_lanes::<3, 3>(o, s, c, ps)
                } else {
                    evaluate_grid_lanes::<2, 2>(o, s, c, ps)
                }
            };
            let mut v = grid(&self.origin_um, &self.spacing_um, &self.ctrl_um);
            let mut extra = [[0.0; 3]; EVAL_LANES];
            for level in &self.levels {
                let d = grid(&level.origin_um, &level.spacing_um, &level.ctrl_um);
                for l in 0..EVAL_LANES {
                    for c in 0..3 {
                        extra[l][c] += d[l][c];
                    }
                }
            }
            for l in 0..EVAL_LANES {
                for c in 0..3 {
                    v[l][c] += extra[l][c];
                }
            }
            os.copy_from_slice(&v);
        }
        for (o, p) in oc.into_remainder().iter_mut().zip(pc.remainder()) {
            *o = self.displacement3(*p);
        }
    }

    /// Displacement of the levels alone (without the base grid).
    pub fn levels_displacement3(&self, p: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for level in &self.levels {
            let d = evaluate_grid(
                self.dims(),
                &level.origin_um,
                &level.spacing_um,
                &level.ctrl_um,
                p,
            );
            for c in 0..3 {
                out[c] += d[c];
            }
        }
        out
    }

    /// The base grid alone as a field (no levels).
    pub fn base_only(&self) -> Self {
        let mut out = self.clone();
        out.levels.clear();
        out.min_reader_version = None;
        out
    }

    /// Level `index` alone as a field (its grid as the base, no further levels).
    pub fn level_only(&self, index: usize) -> Option<Self> {
        let level = self.levels.get(index)?;
        let mut out = self.base_only();
        out.origin_um = level.origin_um.clone();
        out.spacing_um = level.spacing_um.clone();
        out.shape = level.shape.clone();
        out.ctrl_um = level.ctrl_um.clone();
        Some(out)
    }

    /// The same field with the base grid and level `index` swapped (the sum is unchanged). The
    /// editing tools act on the base grid, so this makes a level the edited one.
    pub fn with_base_swapped(&self, index: usize) -> Option<Self> {
        let mut out = self.clone();
        let level = out.levels.get_mut(index)?;
        std::mem::swap(&mut out.origin_um, &mut level.origin_um);
        std::mem::swap(&mut out.spacing_um, &mut level.spacing_um);
        std::mem::swap(&mut out.shape, &mut level.shape);
        std::mem::swap(&mut out.ctrl_um, &mut level.ctrl_um);
        Some(out)
    }

    fn set_levels(&mut self, levels: Vec<BSplineLevel>) {
        self.min_reader_version = (!levels.is_empty()).then_some(BSPLINE_LEVELS_READER_VERSION);
        self.levels = levels;
    }

    /// A field with a further zero grid at half the base spacing covering `[low, high]` along the
    /// field axes (plus the cubic margin), for finer local editing; exact (the new grid is zero).
    pub fn with_region_level(&self, low: &[f64], high: &[f64]) -> Result<Self, String> {
        let dims = self.dims();
        if self.levels.len() + 1 >= BSPLINE_MAX_GRIDS {
            return Err(format!("a field has at most {BSPLINE_MAX_GRIDS} grids"));
        }
        if low.len() != dims || high.len() != dims || (0..dims).any(|d| !(high[d] >= low[d])) {
            return Err("the region needs a low and high corner per field axis".into());
        }
        let spacing: Vec<f64> = self.spacing_um.iter().map(|s| 0.5 * s).collect();
        let counts: Vec<usize> = (0..dims)
            .map(|d| ((high[d] - low[d]) / spacing[d]).ceil().max(0.0) as usize + 3)
            .collect();
        let mut grid_counts = [1usize; 3];
        grid_counts[..dims].copy_from_slice(&counts);
        let level = BSplineLevel {
            origin_um: (0..dims).map(|d| low[d] - spacing[d]).collect(),
            spacing_um: spacing,
            shape: counts.iter().rev().map(|n| *n as u32).collect(),
            ctrl_um: ControlGrid::zeros(dims, grid_counts),
            extra: Default::default(),
        };
        let mut out = self.clone();
        let mut levels = out.levels.clone();
        levels.push(level);
        out.set_levels(levels);
        out.validate()?;
        Ok(out)
    }

    /// The field without level `index`, and the largest change this causes (`max |D_level|`).
    pub fn without_level(&self, index: usize) -> Option<(Self, f64)> {
        let removed = self.level_only(index)?;
        let error = removed.max_difference(&removed.zeroed());
        let mut out = self.clone();
        let mut levels = out.levels.clone();
        levels.remove(index);
        out.set_levels(levels);
        Some((out, error))
    }

    /// Merge level `index` down into the base grid: the base is refitted (least squares) to base
    /// plus that level and the level is removed; returns the field and its largest change.
    pub fn with_level_merged(&self, index: usize) -> Option<(Self, f64)> {
        let level = self.level_only(index)?;
        let base = self.base_only();
        let samples = base.shared_samples(&level, if self.dims() == 3 { 3.0 } else { 4.0 });
        let mut merged = base.fit_onto(&samples, |p| {
            let (a, b) = (base.displacement3(p), level.displacement3(p));
            [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
        });
        let mut levels = self.levels.clone();
        levels.remove(index);
        merged.set_levels(levels);
        merged.clamp_to_fold_limit();
        let error = self.max_difference(&merged);
        Some((merged, error))
    }

    fn zeroed(&self) -> Self {
        let mut out = self.clone();
        out.ctrl_um.values_mut().fill(0.0);
        out
    }

    /// Bound on `|D|` along the first two components; the cubic weights are a partition of unity.
    pub fn max_abs_control(&self) -> [f64; 2] {
        let [a, b, _] = self.max_abs_control3();
        [a, b]
    }

    /// Bound on `|D|` per component (third 0 for two axes), summed over the base and the levels.
    pub fn max_abs_control3(&self) -> [f64; 3] {
        let dims = self.dims().max(1);
        let grid_max = |ctrl: &ControlGrid, c: usize| {
            let per = ctrl.values().len() / dims;
            ctrl.values()[c * per..(c + 1) * per]
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs()))
        };
        std::array::from_fn(|c| {
            if c < self.dims() {
                grid_max(&self.ctrl_um, c)
                    + self
                        .levels
                        .iter()
                        .map(|level| grid_max(&level.ctrl_um, c))
                        .sum::<f64>()
            } else {
                0.0
            }
        })
    }

    /// Coefficient `component` at knot `[j, i, k]` (signed indices), zero outside the grid.
    pub fn coefficient_at(&self, component: usize, knot: [i64; 3]) -> f64 {
        let counts = self.counts();
        if (0..3).all(|d| (0..counts[d] as i64).contains(&knot[d])) {
            self.ctrl_um.get(
                component,
                knot[2] as usize,
                knot[1] as usize,
                knot[0] as usize,
            )
        } else {
            0.0
        }
    }

    /// Coefficient `component` at `(i, j)` of a two-axis field, zero outside the stored grid.
    pub fn coefficient_or_zero(&self, component: usize, i: i64, j: i64) -> f64 {
        self.coefficient_at(component, [j, i, 0])
    }

    /// Every neighbour pair `(knot, knot + e_axis, spacing)` along each field axis, including
    /// pairs with the implicit zero knot just outside the grid.
    fn neighbour_pairs(&self) -> Vec<([i64; 3], [i64; 3], f64)> {
        let counts = self.counts();
        let mut pairs = Vec::new();
        for axis in 0..self.dims() {
            let mut low = [0_i64; 3];
            let mut high = counts.map(|n| n as i64);
            low[axis] = -1;
            high[axis] = counts[axis] as i64;
            for k in low[2]..high[2] {
                for i in low[1]..high[1] {
                    for j in low[0]..high[0] {
                        let a = [j, i, k];
                        let mut b = a;
                        b[axis] += 1;
                        pairs.push((a, b, self.spacing_um[axis]));
                    }
                }
            }
        }
        pairs
    }

    /// Bound on every Jacobian entry of `D`: the largest `|c_k+1 - c_k| / spacing` of the base
    /// grid plus that of every level (the sum of the levels' bounds bounds the sum's).
    pub fn max_jacobian_entry(&self) -> f64 {
        self.base_jacobian_entry() + self.levels_jacobian_entry()
    }

    /// The levels' share of [`max_jacobian_entry`](Self::max_jacobian_entry).
    fn levels_jacobian_entry(&self) -> f64 {
        (0..self.levels.len())
            .filter_map(|index| self.level_only(index))
            .map(|level| level.base_jacobian_entry())
            .sum()
    }

    /// Fold limit available to the base grid's neighbour differences: the global limit minus the
    /// levels' bound (the edited grid is the base; see [`with_base_swapped`](Self::with_base_swapped)).
    pub fn base_fold_limit(&self) -> f64 {
        (BSPLINE_MAX_JACOBIAN_ENTRY - self.levels_jacobian_entry()).max(0.0)
    }

    /// Largest `|c_k+1 - c_k| / spacing` of the base grid.
    fn base_jacobian_entry(&self) -> f64 {
        let mut max = 0.0_f64;
        self.for_each_difference(|difference, spacing| {
            max = max.max(difference.abs() / spacing);
            true
        });
        max
    }

    /// Visit `(c_a - c_b, spacing)` of every neighbour pair and component of the base grid
    /// (including the implicit zero knots outside it) without allocating; stop when `visit`
    /// returns false.
    fn for_each_difference(&self, mut visit: impl FnMut(f64, f64) -> bool) {
        let counts = self.counts();
        let values = self.ctrl_um.values();
        let n = [counts[0], counts[1], counts[2]];
        let at =
            |c: usize, k: usize, i: usize, j: usize| values[((c * n[2] + k) * n[1] + i) * n[0] + j];
        for c in 0..self.dims() {
            for axis in 0..self.dims() {
                let spacing = self.spacing_um[axis];
                for k in 0..n[2] {
                    for i in 0..n[1] {
                        for j in 0..n[0] {
                            let here = at(c, k, i, j);
                            let index = [j, i, k];
                            // Pair with the next knot along `axis` (zero past the end); the first
                            // knot also pairs with the zero before the grid.
                            let next = if index[axis] + 1 < n[axis] {
                                let mut m = index;
                                m[axis] += 1;
                                at(c, m[2], m[1], m[0])
                            } else {
                                0.0
                            };
                            if !visit(here - next, spacing) {
                                return;
                            }
                            if index[axis] == 0 && !visit(here, spacing) {
                                return;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Whether the grid exceeds [`BSPLINE_MAX_JACOBIAN_ENTRY`] anywhere.
    pub fn exceeds_fold_limit(&self) -> bool {
        let limit = self.base_fold_limit();
        let mut exceeds = false;
        self.for_each_difference(|difference, spacing| {
            exceeds = !within_fold_limit(difference, spacing, limit);
            !exceeds
        });
        exceeds
    }

    /// Every neighbour pair of the base grid that exceeds its fold limit
    /// ([`base_fold_limit`](Self::base_fold_limit); [`BSPLINE_MAX_JACOBIAN_ENTRY`] without levels).
    pub fn fold_violations(&self) -> Vec<BSplineFoldViolation> {
        let limit = self.base_fold_limit();
        let mut out = Vec::new();
        for (a, b, spacing) in self.neighbour_pairs() {
            for component in 0..self.dims() {
                let difference =
                    self.coefficient_at(component, a) - self.coefficient_at(component, b);
                if !within_fold_limit(difference, spacing, limit) {
                    out.push(BSplineFoldViolation {
                        component,
                        knots: [a, b],
                        ratio: difference.abs() / spacing,
                    });
                }
            }
        }
        out
    }

    /// The interval of values for coefficient `component` at knot `[j, i, k]` that keeps its
    /// neighbour differences within the fold limit, holding the neighbours fixed. When the
    /// neighbours already exceed the limit among themselves the interval is empty; the midpoint of
    /// the violated bounds (the value that minimises the largest violation) is returned as a
    /// degenerate interval.
    pub fn fold_safe_interval3(&self, component: usize, knot: KnotIndex) -> [f64; 2] {
        let at = knot.map(|v| v as i64);
        let entry_limit = self.base_fold_limit();
        let mut low = f64::NEG_INFINITY;
        let mut high = f64::INFINITY;
        for axis in 0..self.dims() {
            for step in [-1_i64, 1] {
                let mut neighbour = at;
                neighbour[axis] += step;
                let value = self.coefficient_at(component, neighbour);
                let limit = entry_limit * self.spacing_um[axis];
                low = low.max(value - limit);
                high = high.min(value + limit);
            }
        }
        if low <= high {
            [low, high]
        } else {
            let middle = 0.5 * (low + high);
            [middle, middle]
        }
    }

    /// [`fold_safe_interval3`](Self::fold_safe_interval3) for knot `(i, j)` of a two-axis field.
    pub fn fold_safe_interval(&self, component: usize, i: usize, j: usize) -> [f64; 2] {
        self.fold_safe_interval3(component, [j, i, 0])
    }

    /// Clamp a proposed control value for knot `[j, i, k]` (every component) into its fold-safe
    /// interval. Returns the value and whether it was changed.
    pub fn clamp_control_fold_safe3(&self, knot: KnotIndex, value: [f64; 3]) -> ([f64; 3], bool) {
        let clamped: [f64; 3] = std::array::from_fn(|component| {
            if component >= self.dims() {
                return value[component];
            }
            let [low, high] = self.fold_safe_interval3(component, knot);
            value[component].clamp(low, high)
        });
        (clamped, clamped != value)
    }

    /// Clamp a proposed control value for knot `(i, j)` of a two-axis field.
    pub fn clamp_control_fold_safe(&self, i: usize, j: usize, value: [f64; 2]) -> ([f64; 2], bool) {
        let (clamped, changed) =
            self.clamp_control_fold_safe3([j, i, 0], [value[0], value[1], 0.0]);
        ([clamped[0], clamped[1]], changed)
    }

    /// Every knot index of the grid.
    pub fn knots(&self) -> impl Iterator<Item = KnotIndex> {
        let [nx, ny, nz] = self.counts();
        (0..nz).flat_map(move |k| (0..ny).flat_map(move |i| (0..nx).map(move |j| [j, i, k])))
    }

    /// A copy with a new control grid of `counts` knots along the field axes, origin and spacing.
    fn reshaped(&self, origin: Vec<f64>, spacing: Vec<f64>, counts: [usize; 3]) -> Self {
        let mut out = self.clone();
        out.shape = (0..self.dims()).rev().map(|d| counts[d] as u32).collect();
        out.origin_um = origin;
        out.spacing_um = spacing;
        out.ctrl_um = ControlGrid::zeros(self.dims(), counts);
        out
    }

    /// Apply a 1D operator `f(values along axis) -> new values` along one axis of every component.
    fn map_axis(
        &self,
        axis: usize,
        new_count: usize,
        origin: f64,
        spacing: f64,
        f: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Self {
        let mut counts = self.counts();
        counts[axis] = new_count;
        let mut origins = self.origin_um.clone();
        let mut spacings = self.spacing_um.clone();
        origins[axis] = origin;
        spacings[axis] = spacing;
        let mut out = self.reshaped(origins, spacings, counts);
        let old = self.counts();
        let mut lines = old;
        lines[axis] = 1;
        for c in 0..self.dims() {
            for k in 0..lines[2] {
                for i in 0..lines[1] {
                    for j in 0..lines[0] {
                        let line: Vec<f64> = (0..old[axis])
                            .map(|n| {
                                let mut at = [j, i, k];
                                at[axis] = n;
                                self.ctrl_um.get(c, at[2], at[1], at[0])
                            })
                            .collect();
                        for (n, value) in f(&line).into_iter().enumerate() {
                            let mut at = [j, i, k];
                            at[axis] = n;
                            out.ctrl_um.set(c, at[2], at[1], at[0], value);
                        }
                    }
                }
            }
        }
        out
    }

    /// The same field on a grid with half the knot spacing (exact). Uniform cubic B-spline
    /// subdivision: `B3(t) = sum_k w_k B3(2t - k)` with `w = [1, 4, 6, 4, 1] / 8`, so fine
    /// coefficient `m` is `sum_j c_j w_(m - 2j)`. The fine grid starts one coarse spacing earlier
    /// and has `2n + 3` knots per axis, which covers the whole support.
    pub fn refined(&self) -> Self {
        const MASK: [f64; 5] = [0.125, 0.5, 0.75, 0.5, 0.125];
        let refine = |values: &[f64]| -> Vec<f64> {
            let n = values.len();
            (0..2 * n + 3)
                .map(|fine| {
                    let m = fine as i64 - 2;
                    values
                        .iter()
                        .enumerate()
                        .filter_map(|(j, value)| {
                            let k = m - 2 * j as i64;
                            (-2..=2)
                                .contains(&k)
                                .then(|| value * MASK[(k + 2) as usize])
                        })
                        .sum()
                })
                .collect()
        };
        let mut out = self.clone();
        for axis in 0..self.dims() {
            let n = out.counts()[axis];
            out = out.map_axis(
                axis,
                2 * n + 3,
                out.origin_um[axis] - out.spacing_um[axis],
                0.5 * out.spacing_um[axis],
                &refine,
            );
        }
        out
    }

    /// Add `margin` zero knots on every side (exact: knots outside the grid are zero anyway).
    pub fn extended(&self, margin: usize) -> Self {
        let mut out = self.clone();
        for axis in 0..self.dims() {
            let n = out.counts()[axis];
            out = out.map_axis(
                axis,
                n + 2 * margin,
                out.origin_um[axis] - margin as f64 * out.spacing_um[axis],
                out.spacing_um[axis],
                |values| {
                    let mut line = vec![0.0; margin];
                    line.extend_from_slice(values);
                    line.extend(std::iter::repeat_n(0.0, margin));
                    line
                },
            );
        }
        out
    }

    /// Remove `margin` knots from every side; `None` if nothing would remain. Exact only when the
    /// removed knots are zero: compare with [`max_difference`](Self::max_difference).
    pub fn cropped(&self, margin: usize) -> Option<Self> {
        let mut out = self.clone();
        for axis in 0..self.dims() {
            let n = out.counts()[axis]
                .checked_sub(2 * margin)
                .filter(|n| *n > 0)?;
            out = out.map_axis(
                axis,
                n,
                out.origin_um[axis] + margin as f64 * out.spacing_um[axis],
                out.spacing_um[axis],
                |values| values[margin..margin + n].to_vec(),
            );
        }
        Some(out)
    }

    /// Physical extent `[min, max]` per field axis where this field can be nonzero (knots
    /// outside the grid are zero; the cubic support reaches two spacings beyond the outer knots).
    pub fn support(&self) -> Vec<[f64; 2]> {
        let counts = self.counts();
        (0..self.dims())
            .map(|d| {
                [
                    self.origin_um[d] - 2.0 * self.spacing_um[d],
                    self.origin_um[d] + (counts[d] as f64 + 1.0) * self.spacing_um[d],
                ]
            })
            .collect()
    }

    /// Sample positions per field axis covering both fields' supports, `per_spacing` per finest
    /// spacing.
    fn shared_samples(&self, other: &Self, per_spacing: f64) -> Vec<Vec<f64>> {
        let (a, b) = (self.support(), other.support());
        (0..self.dims())
            .map(|d| {
                let low = a[d][0].min(b[d][0]);
                let high = a[d][1].max(b[d][1]);
                let step = self.spacing_um[d].min(other.spacing_um[d]) / per_spacing;
                let count = ((high - low) / step).ceil() as usize + 1;
                (0..count).map(|k| low + k as f64 * step).collect()
            })
            .collect()
    }

    /// Every point of a tensor sample grid (third coordinate 0 for two axes).
    fn sample_points(samples: &[Vec<f64>]) -> Vec<[f64; 3]> {
        let zs: Vec<f64> = samples.get(2).cloned().unwrap_or_else(|| vec![0.0]);
        let mut out = Vec::with_capacity(samples[0].len() * samples[1].len() * zs.len());
        for &z in &zs {
            for &y in &samples[1] {
                for &x in &samples[0] {
                    out.push([x, y, z]);
                }
            }
        }
        out
    }

    /// Largest `|D_self - D_other|` (micrometres, per component) on a dense sample grid over both
    /// supports.
    pub fn max_difference(&self, other: &Self) -> f64 {
        let per = if self.dims() == 3 { 2.0 } else { 4.0 };
        let samples = self.shared_samples(other, per);
        Self::sample_points(&samples)
            .into_iter()
            .fold(0.0_f64, |max, p| {
                let (a, b) = (self.displacement3(p), other.displacement3(p));
                (0..3).fold(max, |max, c| max.max((a[c] - b[c]).abs()))
            })
    }

    /// Least-squares fit of this field onto a grid with twice the knot spacing (tensor-product
    /// fit on a dense sample grid, solved separably per axis), then clamped into the fold limit
    /// knot by knot. Returns the coarse field and its largest deviation `max |delta D|`.
    pub fn coarsened(&self) -> (Self, f64) {
        let counts = self.counts();
        let dims = self.dims();
        let mut new_counts = [1usize; 3];
        for d in 0..dims {
            new_counts[d] = ((counts[d] + 3) as f64 / 2.0).ceil() as usize + 1;
        }
        let origin: Vec<f64> = (0..dims)
            .map(|d| self.origin_um[d] - 2.0 * self.spacing_um[d])
            .collect();
        let spacing: Vec<f64> = self.spacing_um.iter().map(|s| 2.0 * s).collect();
        let template = self.reshaped(origin, spacing, new_counts);
        let samples = self.shared_samples(&template, if dims == 3 { 3.0 } else { 4.0 });
        // The levels are kept; only the base grid is refitted.
        let base = self.base_only();
        let mut out = template.fit_onto(&samples, |p| base.displacement3(p));
        out.clamp_to_fold_limit();
        let error = self.max_difference(&out);
        (out, error)
    }

    /// A field on this grid's geometry fitted by least squares to `target` on the tensor sample
    /// grid `samples` (separable: along the first axis for every sample line, then the second,
    /// then the third).
    fn fit_onto(&self, samples: &[Vec<f64>], target: impl Fn([f64; 3]) -> [f64; 3]) -> Self {
        let dims = self.dims();
        let counts = self.counts();
        let basis = |d: usize| -> Vec<Vec<f64>> {
            samples[d]
                .iter()
                .map(|x| {
                    (0..counts[d])
                        .map(|j| {
                            bspline_basis((x - self.origin_um[d]) / self.spacing_um[d] - j as f64)
                        })
                        .collect()
                })
                .collect()
        };
        let bases: Vec<Vec<Vec<f64>>> = (0..dims).map(basis).collect();
        let sizes: [usize; 3] = std::array::from_fn(|d| samples.get(d).map_or(1, Vec::len));
        let points = Self::sample_points(samples);
        let mut out = self.clone();
        for component in 0..dims {
            // values[z][y][x] -> reduce x to knots, then y, then z.
            let mut data: Vec<f64> = points.iter().map(|p| target(*p)[component]).collect();
            let mut shape = sizes;
            for axis in 0..dims {
                let mut new_shape = shape;
                new_shape[axis] = counts[axis];
                let mut next = vec![0.0; new_shape.iter().product()];
                let index = |s: [usize; 3], at: [usize; 3]| (at[2] * s[1] + at[1]) * s[0] + at[0];
                let mut lines = shape;
                lines[axis] = 1;
                let starts: Vec<[usize; 3]> = (0..lines[2])
                    .flat_map(|k| {
                        (0..lines[1]).flat_map(move |i| (0..lines[0]).map(move |j| [j, i, k]))
                    })
                    .collect();
                let values: Vec<Vec<f64>> = starts
                    .iter()
                    .map(|start| {
                        (0..shape[axis])
                            .map(|n| {
                                let mut at = *start;
                                at[axis] = n;
                                data[index(shape, at)]
                            })
                            .collect()
                    })
                    .collect();
                for (start, solved) in starts.iter().zip(least_squares_many(&bases[axis], &values))
                {
                    for (n, value) in solved.into_iter().enumerate() {
                        let mut at = *start;
                        at[axis] = n;
                        next[index(new_shape, at)] = value;
                    }
                }
                data = next;
                shape = new_shape;
            }
            for knot in self.knots() {
                let value = data[(knot[2] * counts[1] + knot[1]) * counts[0] + knot[0]];
                out.ctrl_um.set(component, knot[2], knot[1], knot[0], value);
            }
        }
        out
    }

    /// Weighted least-squares rigid motion `A(x) = R x + t` (in the first two field axes) of the
    /// displayed mapping `x -> x + D(x)` at the knots of a two-axis field. Only interior knots
    /// count (the outer ring is pulled towards zero by the implicit zero knots outside the grid),
    /// unless fewer than three remain. Returns `(R, t)`.
    pub fn rigid_fit(&self) -> ([[f64; 2]; 2], [f64; 2]) {
        let (ny, nx) = (self.ny(), self.nx());
        let interior = ny > 2 && nx > 2 && (ny - 2) * (nx - 2) >= 3;
        let knots: Vec<(usize, usize)> = (0..ny)
            .flat_map(|i| (0..nx).map(move |j| (i, j)))
            .filter(|&(i, j)| !interior || (i > 0 && j > 0 && i + 1 < ny && j + 1 < nx))
            .collect();
        let pairs: Vec<([f64; 2], [f64; 2])> = knots
            .iter()
            .map(|&(i, j)| {
                let x = self.knot_position(i, j);
                let d = self.displacement(x);
                (x, [x[0] + d[0], x[1] + d[1]])
            })
            .collect();
        let n = pairs.len().max(1) as f64;
        let cx = [
            pairs.iter().map(|p| p.0[0]).sum::<f64>() / n,
            pairs.iter().map(|p| p.0[1]).sum::<f64>() / n,
        ];
        let cy = [
            pairs.iter().map(|p| p.1[0]).sum::<f64>() / n,
            pairs.iter().map(|p| p.1[1]).sum::<f64>() / n,
        ];
        let (mut sxx, mut sxy, mut syx, mut syy) = (0.0, 0.0, 0.0, 0.0);
        for (x, y) in &pairs {
            let (a, b) = ([x[0] - cx[0], x[1] - cx[1]], [y[0] - cy[0], y[1] - cy[1]]);
            sxx += a[0] * b[0];
            sxy += a[0] * b[1];
            syx += a[1] * b[0];
            syy += a[1] * b[1];
        }
        let angle = (sxy - syx).atan2(sxx + syy);
        let (sin, cos) = angle.sin_cos();
        let rotation = [[cos, -sin], [sin, cos]];
        let t = [
            cy[0] - (rotation[0][0] * cx[0] + rotation[0][1] * cx[1]),
            cy[1] - (rotation[1][0] * cx[0] + rotation[1][1] * cx[1]),
        ];
        (rotation, t)
    }

    /// Move the rigid part of the displayed mapping of a two-axis field out of the field: with
    /// `A = rigid_fit()` the layer's placement becomes `P A^-1` (applied by the caller) and the
    /// field becomes `D'(x') = x + D(x) - x'` with `x = A^-1(x')`, fitted onto this grid and
    /// fold-clamped. The mapping is preserved (in the least-squares sense) over `region`
    /// (`[[x0, x1], [y0, y1]]` along the field's axes, normally the image's extent); outside it,
    /// it may change. Returns `(D', R, t, max change)`, the max change being the largest change
    /// of the displayed mapping over `region`.
    pub fn refit_rigid(&self, region: [[f64; 2]; 2]) -> (Self, [[f64; 2]; 2], [f64; 2], f64) {
        let (rotation, t) = self.rigid_fit();
        let inverse = |p: [f64; 2]| {
            let q = [p[0] - t[0], p[1] - t[1]];
            [
                rotation[0][0] * q[0] + rotation[1][0] * q[1],
                rotation[0][1] * q[0] + rotation[1][1] * q[1],
            ]
        };
        let target = |p: [f64; 3]| {
            let x = inverse([p[0], p[1]]);
            let d = self.displacement(x);
            [x[0] + d[0] - p[0], x[1] + d[1] - p[1], 0.0]
        };
        let samples: Vec<Vec<f64>> = (0..2)
            .map(|d| {
                let step = self.spacing_um[d] / 4.0;
                let count = ((region[d][1] - region[d][0]) / step).ceil().max(1.0) as usize + 1;
                (0..count)
                    .map(|k| (region[d][0] + k as f64 * step).min(region[d][1]))
                    .collect()
            })
            .collect();
        // The levels are kept: the base grid takes the residual minus their contribution.
        let mut residual = self.fit_onto(&samples, |p| {
            let (wanted, levels) = (target(p), self.levels_displacement3(p));
            [wanted[0] - levels[0], wanted[1] - levels[1], 0.0]
        });
        residual.clamp_to_fold_limit();
        let mut change = 0.0_f64;
        for p in Self::sample_points(&samples) {
            let (fitted, wanted) = (residual.displacement3(p), target(p));
            change = change.max((fitted[0] - wanted[0]).hypot(fitted[1] - wanted[1]));
        }
        (residual, rotation, t, change)
    }

    /// Weighted least-squares rigid motion `A(x) = R x + t` of the displayed mapping
    /// `x -> x + D(x)` at the knots, for two- or three-axis fields (Horn's quaternion method; the
    /// rotation is about the third axis only for two-axis fields). Only interior knots count when
    /// at least three remain (the outer layers are pulled towards zero by the implicit zero knots).
    /// Returns `(R, t, q)` with R in field-axis order and `q` its unit quaternion `[x, y, z, w]`
    /// in the same order.
    pub fn rigid_fit3(&self) -> ([[f64; 3]; 3], [f64; 3], [f64; 4]) {
        let dims = self.dims();
        let counts = self.counts();
        let interior_ok = (0..dims).all(|d| counts[d] > 2);
        let interior: Vec<KnotIndex> = self
            .knots()
            .filter(|knot| (0..dims).all(|d| knot[d] > 0 && knot[d] + 1 < counts[d]))
            .collect();
        let knots: Vec<KnotIndex> = if interior_ok && interior.len() >= 3 {
            interior
        } else {
            self.knots().collect()
        };
        let pairs: Vec<([f64; 3], [f64; 3])> = knots
            .iter()
            .map(|knot| {
                let x = self.knot_position3(*knot);
                let d = self.displacement3(x);
                (x, std::array::from_fn(|c| x[c] + d[c]))
            })
            .collect();
        let n = pairs.len().max(1) as f64;
        let cx: [f64; 3] = std::array::from_fn(|c| pairs.iter().map(|p| p.0[c]).sum::<f64>() / n);
        let cy: [f64; 3] = std::array::from_fn(|c| pairs.iter().map(|p| p.1[c]).sum::<f64>() / n);
        let mut cov = [[0.0_f64; 3]; 3];
        for (x, y) in &pairs {
            for a in 0..3 {
                for b in 0..3 {
                    cov[a][b] += (x[a] - cx[a]) * (y[b] - cy[b]);
                }
            }
        }
        if dims == 2 {
            // Rotation about the (absent) third axis only.
            for a in 0..3 {
                cov[2][a] = 0.0;
                cov[a][2] = 0.0;
            }
        }
        let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = cov;
        let mut m = [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ];
        // Jacobi eigen-decomposition of the symmetric 4x4 matrix.
        let mut v = [[0.0_f64; 4]; 4];
        for (i, row) in v.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for _ in 0..64 {
            let (mut p, mut q, mut largest) = (0, 1, 0.0_f64);
            for i in 0..4 {
                for j in i + 1..4 {
                    if m[i][j].abs() > largest {
                        (p, q, largest) = (i, j, m[i][j].abs());
                    }
                }
            }
            if largest
                < 1e-18
                    * (1.0
                        + m.iter()
                            .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
                            .sum::<f64>())
            {
                break;
            }
            let theta = 0.5 * (2.0 * m[p][q]).atan2(m[q][q] - m[p][p]);
            let (sin, cos) = theta.sin_cos();
            for k in 0..4 {
                let (mkp, mkq) = (m[k][p], m[k][q]);
                m[k][p] = cos * mkp - sin * mkq;
                m[k][q] = sin * mkp + cos * mkq;
            }
            for k in 0..4 {
                let (mpk, mqk) = (m[p][k], m[q][k]);
                m[p][k] = cos * mpk - sin * mqk;
                m[q][k] = sin * mpk + cos * mqk;
            }
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = cos * vp - sin * vq;
                row[q] = sin * vp + cos * vq;
            }
        }
        let best = (0..4)
            .max_by(|a, b| m[*a][*a].total_cmp(&m[*b][*b]))
            .unwrap_or(0);
        let (w, x, y, z) = (v[0][best], v[1][best], v[2][best], v[3][best]);
        let norm = (w * w + x * x + y * y + z * z).sqrt().max(1e-300);
        let (w, x, y, z) = (w / norm, x / norm, y / norm, z / norm);
        let rotation = [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ];
        let t: [f64; 3] =
            std::array::from_fn(|a| cy[a] - (0..3).map(|b| rotation[a][b] * cx[b]).sum::<f64>());
        (rotation, t, [x, y, z, w])
    }

    /// [`refit_rigid`](Self::refit_rigid) for two- or three-axis fields: `region` gives
    /// `[low, high]` per field axis. Returns `(D', R, t, q, max change)`.
    pub fn refit_rigid3(
        &self,
        region: &[[f64; 2]],
    ) -> (Self, [[f64; 3]; 3], [f64; 3], [f64; 4], f64) {
        let (rotation, t, q) = self.rigid_fit3();
        let dims = self.dims();
        let inverse = |p: [f64; 3]| -> [f64; 3] {
            let d: [f64; 3] = std::array::from_fn(|a| p[a] - t[a]);
            std::array::from_fn(|b| (0..3).map(|a| rotation[a][b] * d[a]).sum::<f64>())
        };
        let target = |p: [f64; 3]| -> [f64; 3] {
            let x = inverse(p);
            let d = self.displacement3(x);
            std::array::from_fn(|c| if c < dims { x[c] + d[c] - p[c] } else { 0.0 })
        };
        let samples: Vec<Vec<f64>> = (0..dims)
            .map(|d| {
                let per = if dims == 3 { 2.0 } else { 4.0 };
                let step = self.spacing_um[d] / per;
                let count = ((region[d][1] - region[d][0]) / step).ceil().max(1.0) as usize + 1;
                (0..count)
                    .map(|k| (region[d][0] + k as f64 * step).min(region[d][1]))
                    .collect()
            })
            .collect();
        let mut residual = self.fit_onto(&samples, |p| {
            let (wanted, levels) = (target(p), self.levels_displacement3(p));
            std::array::from_fn(|c| wanted[c] - levels[c])
        });
        residual.clamp_to_fold_limit();
        let mut change = 0.0_f64;
        for p in Self::sample_points(&samples) {
            let (fitted, wanted) = (residual.displacement3(p), target(p));
            change = change.max(
                (0..3)
                    .map(|c| (fitted[c] - wanted[c]).powi(2))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
        (residual, rotation, t, q, change)
    }

    /// A three-axis field equal to this two-axis field over `[min, max]` along a new third axis
    /// `axis`: the grid is copied to every knot layer (exact where the third axis's four taps are
    /// inside the grid, which covers `[min, max]` by construction) and the new component is zero.
    pub fn with_added_axis(
        &self,
        axis: usize,
        min: f64,
        max: f64,
        spacing: f64,
    ) -> Result<Self, String> {
        let axes = self.axis_indices()?;
        if !self.levels.is_empty() {
            return Err("merge or remove the grid levels before adding an axis".into());
        }
        if axes.contains(&axis) || axis > 2 || !(spacing > 0.0) || !(max >= min) {
            return Err(
                "the new axis must be a different spatial axis with a positive spacing".into(),
            );
        }
        let nz = ((max - min) / spacing).ceil().max(0.0) as usize + 3;
        let [nx, ny, _] = self.counts();
        let mut out = self.clone();
        out.axes.push(["x", "y", "z"][axis].into());
        out.origin_um.push(min - spacing);
        out.spacing_um.push(spacing);
        out.shape = vec![nz as u32, ny as u32, nx as u32];
        out.ctrl_um = ControlGrid::zeros(3, [nx, ny, nz]);
        for k in 0..nz {
            for i in 0..ny {
                for j in 0..nx {
                    for c in 0..2 {
                        out.ctrl_um.set(c, k, i, j, self.ctrl_um.get(c, 0, i, j));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Clamp knots one at a time into their fold-safe intervals until no neighbour pair exceeds
    /// the fold limit (a few sweeps; each sweep only moves violating knots).
    pub fn clamp_to_fold_limit(&mut self) {
        let counts = self.counts();
        for _ in 0..64 {
            let violating: std::collections::BTreeSet<KnotIndex> = self
                .fold_violations()
                .into_iter()
                .flat_map(|violation| violation.knots)
                .filter(|knot| (0..3).all(|d| (0..counts[d] as i64).contains(&knot[d])))
                .map(|knot| knot.map(|v| v as usize))
                .collect();
            if violating.is_empty() {
                return;
            }
            for knot in violating {
                let (value, _) = self.clamp_control_fold_safe3(knot, self.control3(knot));
                self.set_control3(knot, value);
            }
        }
    }

    /// Row-major `(ny, nx)` interleaved `[d_a, d_b]` float32 control values (two-axis fields).
    pub fn interleaved_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.ny() * self.nx() * 2);
        for i in 0..self.ny() {
            for j in 0..self.nx() {
                out.push(self.ctrl_um.get(0, 0, i, j) as f32);
                out.push(self.ctrl_um.get(1, 0, i, j) as f32);
            }
        }
        out
    }

    /// `(nz, ny, nx)` row-major float32 control values with three interleaved components per
    /// knot (the third 0 for two axes), for 3D GPU textures and storage buffers.
    pub fn interleaved_xyz_f32(&self) -> Vec<f32> {
        let [nx, ny, nz] = self.counts();
        let mut out = Vec::with_capacity(nx * ny * nz * 3);
        for k in 0..nz {
            for i in 0..ny {
                for j in 0..nx {
                    for c in 0..3 {
                        out.push(if c < self.dims() {
                            self.ctrl_um.get(c, k, i, j) as f32
                        } else {
                            0.0
                        });
                    }
                }
            }
        }
        out
    }
}

/// Least-squares solution of `basis * x = values` (rows are samples) by the normal equations
/// with Gaussian elimination; the B-spline normal matrix is symmetric positive definite.
#[cfg(test)]
fn least_squares(basis: &[Vec<f64>], values: &[f64]) -> Vec<f64> {
    least_squares_many(basis, std::slice::from_ref(&values.to_vec()))
        .pop()
        .unwrap_or_default()
}

/// [`least_squares`] for many right-hand sides at once: the normal matrix is formed and
/// eliminated once (`O(n^3)`), each right-hand side costs `O(n^2)`. Pivots depend only on the
/// matrix, and every right-hand side sees the same operations in the same order as when solved
/// alone, so the results are bit-identical to one solve per line.
fn least_squares_many(basis: &[Vec<f64>], lines: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = basis.first().map_or(0, Vec::len);
    let m = lines.len();
    let mut a = vec![vec![0.0; n]; n];
    // b[p][line]: one row of right-hand sides per unknown, swapped and reduced with `a`.
    let mut b = vec![vec![0.0; m]; n];
    for (s, row) in basis.iter().enumerate() {
        // B-spline basis values are non-negative, so a zero entry only ever adds +0.0 to a
        // non-negative sum: skipping it changes no bit (a row has at most four nonzeros).
        let nonzero: Vec<usize> = (0..n).filter(|&q| row[q] != 0.0).collect();
        for &p in &nonzero {
            for &q in &nonzero {
                a[p][q] += row[p] * row[q];
            }
            for (line, values) in lines.iter().enumerate() {
                b[p][line] += row[p] * values[s];
            }
        }
    }
    for p in 0..n {
        a[p][p] += 1e-12;
    }
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .unwrap_or(col);
        a.swap(col, pivot);
        b.swap(col, pivot);
        let diagonal = a[col][col];
        if diagonal.abs() < 1e-300 {
            continue;
        }
        for row in 0..n {
            if row != col {
                let factor = a[row][col] / diagonal;
                if factor != 0.0 {
                    for k in col..n {
                        a[row][k] -= factor * a[col][k];
                    }
                    let (pivot_row, target) = if row < col {
                        let (head, tail) = b.split_at_mut(col);
                        (&tail[0], &mut head[row])
                    } else {
                        let (head, tail) = b.split_at_mut(row);
                        (&head[col], &mut tail[0])
                    };
                    for (t, v) in target.iter_mut().zip(pivot_row) {
                        *t -= factor * v;
                    }
                }
            }
        }
    }
    (0..m)
        .map(|line| {
            (0..n)
                .map(|p| {
                    if a[p][p].abs() < 1e-300 {
                        0.0
                    } else {
                        b[p][line] / a[p][p]
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-tap evaluation as it was before the specialised paths (reference only).
    fn evaluate_grid_reference(
        dims: usize,
        origin: &[f64],
        spacing: &[f64],
        ctrl: &ControlGrid,
        p: [f64; 3],
    ) -> [f64; 3] {
        let counts = ctrl.counts();
        let tap = |d: usize| bspline_weights((p[d] - origin[d]) / spacing[d]);
        let taps = [
            tap(0),
            tap(1),
            if dims == 3 {
                tap(2)
            } else {
                (0, [1.0, 0.0, 0.0, 0.0])
            },
        ];
        let (k_taps, k0, wk) = if dims == 3 {
            (4, taps[2].0, taps[2].1)
        } else {
            (1, 0, [1.0, 0.0, 0.0, 0.0])
        };
        let (j0, wx) = taps[0];
        let (i0, wy) = taps[1];
        let mut out = [0.0; 3];
        for (c_k, weight_k) in wk.iter().enumerate().take(k_taps) {
            let k = k0 + c_k as i64;
            if !(0..counts[2] as i64).contains(&k) {
                continue;
            }
            for (a, weight_y) in wy.iter().enumerate() {
                let i = i0 + a as i64;
                if !(0..counts[1] as i64).contains(&i) {
                    continue;
                }
                for (b, weight_x) in wx.iter().enumerate() {
                    let j = j0 + b as i64;
                    if !(0..counts[0] as i64).contains(&j) {
                        continue;
                    }
                    let w = weight_k * weight_y * weight_x;
                    for (c, value) in out.iter_mut().enumerate().take(dims) {
                        *value += w * ctrl.get(c, k as usize, i as usize, j as usize);
                    }
                }
            }
        }
        out
    }

    /// The specialised two- / three-axis evaluation gives the reference's bits: random grids (1..7 knots per axis,
    /// 2 or 3 components, signed zeros, non-finite controls), points inside, on and far outside the grid, NaN
    /// coordinates; also whole fields with levels through `displacement3`.
    #[test]
    fn fast_evaluate_grid_is_bit_identical() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let bits = |v: [f64; 3]| v.map(f64::to_bits);
        let mut checked = 0usize;
        for case in 0..400 {
            let dims = 2 + case % 2;
            let comps = if case % 3 == 0 { 3 } else { dims };
            let counts = [
                1 + (rnd() * 7.0) as usize,
                1 + (rnd() * 7.0) as usize,
                if dims == 3 {
                    1 + (rnd() * 6.0) as usize
                } else {
                    1
                },
            ];
            let mut ctrl = ControlGrid::zeros(comps, counts);
            for v in ctrl.values_mut() {
                let u = rnd();
                *v = if u < 0.05 {
                    -0.0
                } else if u < 0.1 {
                    0.0
                } else {
                    (rnd() - 0.5) * 400.0
                };
            }
            if case % 50 == 7 {
                ctrl.values_mut()[0] = f64::NAN;
            }
            if case % 50 == 9 {
                let n = ctrl.values().len();
                ctrl.values_mut()[n - 1] = f64::INFINITY;
            }
            let origin = [
                (rnd() - 0.5) * 1000.0,
                (rnd() - 0.5) * 1000.0,
                (rnd() - 0.5) * 500.0,
            ];
            let spacing = [
                50.0 + rnd() * 400.0,
                50.0 + rnd() * 400.0,
                50.0 + rnd() * 300.0,
            ];
            let mut pts = Vec::new();
            let mut wants = Vec::new();
            for q in 0..(200 + case % 7) {
                let mut p = [0.0; 3];
                for d in 0..3 {
                    let ext = spacing[d] * counts[d] as f64;
                    p[d] = match q % 10 {
                        // far outside, on knots, inside / around
                        0 => origin[d] + (rnd() - 0.5) * 1e7,
                        1 => {
                            origin[d]
                                + spacing[d] * ((rnd() * (counts[d] as f64 + 4.0)).floor() - 2.0)
                        }
                        _ => origin[d] + (rnd() * 1.6 - 0.3) * ext,
                    };
                }
                if q == 199 && case % 20 == 0 {
                    p[case % 3] = f64::NAN;
                }
                let want = evaluate_grid_reference(dims, &origin, &spacing, &ctrl, p);
                let got = evaluate_grid(dims, &origin, &spacing, &ctrl, p);
                assert_eq!(
                    bits(got),
                    bits(want),
                    "case {case} dims {dims} comps {comps} counts {counts:?} p {p:?}"
                );
                pts.push(p);
                wants.push(want);
                checked += 1;
            }
            // the batched form on the same grid as a one-grid field (lanes of 4 plus a remainder)
            let names = ["x", "y", "z"];
            let field = BSplineDisplacementV1 {
                kind: BSPLINE_DISPLACEMENT_V1.into(),
                frame: default_frame(),
                axes: names[..dims].iter().map(|s| s.to_string()).collect(),
                origin_um: origin[..dims].to_vec(),
                spacing_um: spacing[..dims].to_vec(),
                shape: (0..dims).rev().map(|d| counts[d] as u32).collect(),
                ctrl_um: ctrl.clone(),
                basis: BSPLINE_BASIS_UNIFORM_CUBIC.into(),
                knot_origin_offset: -1,
                levels: Vec::new(),
                min_reader_version: None,
                extra: Default::default(),
            };
            let mut many = vec![[0.0; 3]; pts.len()];
            field.displacement3_many(&pts, &mut many);
            for (n, (m, w)) in many.iter().zip(&wants).enumerate() {
                // a one-grid field adds the (empty) levels' +0.0: the reference's out[c] += 0.0
                let w = [w[0] + 0.0, w[1] + 0.0, w[2] + 0.0];
                assert_eq!(
                    bits(*m),
                    bits(w),
                    "many: case {case} point {n} {:?}",
                    pts[n]
                );
            }
        }
        assert!(checked >= 400 * 200);
        // whole fields: base + levels, through displacement3
        for dims in [2usize, 3] {
            let names = ["x", "y", "z"];
            let grid = |rnd: &mut dyn FnMut() -> f64, n: [usize; 3]| {
                let mut c = ControlGrid::zeros(dims, n);
                for v in c.values_mut() {
                    *v = (rnd() - 0.5) * 300.0;
                }
                c
            };
            let shape = |n: [usize; 3]| (0..dims).rev().map(|d| n[d] as u32).collect::<Vec<_>>();
            let (nb, nl) = ([6, 5, 4], [9, 8, 5]);
            let field = BSplineDisplacementV1 {
                kind: BSPLINE_DISPLACEMENT_V1.into(),
                frame: default_frame(),
                axes: names[..dims].iter().map(|s| s.to_string()).collect(),
                origin_um: vec![-500.0, -400.0, -300.0][..dims].to_vec(),
                spacing_um: vec![250.0, 260.0, 200.0][..dims].to_vec(),
                shape: shape(nb),
                ctrl_um: grid(&mut rnd, if dims == 3 { nb } else { [nb[0], nb[1], 1] }),
                basis: BSPLINE_BASIS_UNIFORM_CUBIC.into(),
                knot_origin_offset: -1,
                levels: vec![BSplineLevel {
                    origin_um: vec![-450.0, -380.0, -250.0][..dims].to_vec(),
                    spacing_um: vec![130.0, 125.0, 110.0][..dims].to_vec(),
                    shape: shape(nl),
                    ctrl_um: grid(&mut rnd, if dims == 3 { nl } else { [nl[0], nl[1], 1] }),
                    extra: Default::default(),
                }],
                min_reader_version: Some(2),
                extra: Default::default(),
            };
            for _ in 0..2000 {
                let p = [
                    (rnd() - 0.3) * 1500.0,
                    (rnd() - 0.3) * 1400.0,
                    (rnd() - 0.3) * 900.0,
                ];
                let mut want = evaluate_grid_reference(
                    dims,
                    &field.origin_um,
                    &field.spacing_um,
                    &field.ctrl_um,
                    p,
                );
                let mut extra = [0.0; 3];
                for l in &field.levels {
                    let d =
                        evaluate_grid_reference(dims, &l.origin_um, &l.spacing_um, &l.ctrl_um, p);
                    for c in 0..3 {
                        extra[c] += d[c];
                    }
                }
                for c in 0..3 {
                    want[c] += extra[c];
                }
                assert_eq!(
                    bits(field.displacement3(p)),
                    bits(want),
                    "dims {dims} p {p:?}"
                );
            }
            let pts: Vec<[f64; 3]> = (0..2003)
                .map(|_| {
                    [
                        (rnd() - 0.3) * 1500.0,
                        (rnd() - 0.3) * 1400.0,
                        (rnd() - 0.3) * 900.0,
                    ]
                })
                .collect();
            let mut many = vec![[0.0; 3]; pts.len()];
            field.displacement3_many(&pts, &mut many);
            for (m, p) in many.iter().zip(&pts) {
                assert_eq!(
                    bits(*m),
                    bits(field.displacement3(*p)),
                    "many: dims {dims} p {p:?}"
                );
            }
            let mut xy = vec![[0.0; 2]; pts.len()];
            field.displacement_xy_many(&pts, &mut xy);
            for (m, p) in xy.iter().zip(&pts) {
                let d = field.displacement3(*p);
                assert_eq!(
                    [m[0].to_bits(), m[1].to_bits()],
                    [d[0].to_bits(), d[1].to_bits()],
                    "xy: dims {dims} p {p:?}"
                );
            }
        }
    }

    /// timing of the three evaluations on a scoring-sized three-axis field (base + one level, 20 x 25 x 4 knots
    /// each), one thread: `cargo test --release -p blockflow-bspline eval_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn eval_speed() {
        let mut s = 12345u64;
        let mut rnd = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let n = [20usize, 25, 4];
        let mut grid = || {
            let mut c = ControlGrid::zeros(3, n);
            for v in c.values_mut() {
                *v = (rnd() - 0.5) * 300.0;
            }
            c
        };
        let (g0, g1) = (grid(), grid());
        let field = BSplineDisplacementV1 {
            kind: BSPLINE_DISPLACEMENT_V1.into(),
            frame: default_frame(),
            axes: vec!["x".into(), "y".into(), "z".into()],
            origin_um: vec![-1000.0, -1000.0, -300.0],
            spacing_um: vec![1000.0, 1000.0, 400.0],
            shape: vec![4, 25, 20],
            ctrl_um: g0.clone(),
            basis: BSPLINE_BASIS_UNIFORM_CUBIC.into(),
            knot_origin_offset: -1,
            levels: vec![BSplineLevel {
                origin_um: vec![-900.0, -900.0, -300.0],
                spacing_um: vec![1000.0, 1000.0, 400.0],
                shape: vec![4, 25, 20],
                ctrl_um: g1.clone(),
                extra: Default::default(),
            }],
            min_reader_version: Some(2),
            extra: Default::default(),
        };
        let pts: Vec<[f64; 3]> = (0..1_000_000)
            .map(|i| [(i % 1000) as f64 * 16.0, (i / 1000) as f64 * 20.0, 500.0])
            .collect();
        let time = |name: &str, f: &dyn Fn() -> f64| {
            let t = std::time::Instant::now();
            let x = f();
            println!(
                "{name}: {:.1} ns/point (checksum {x})",
                t.elapsed().as_nanos() as f64 / pts.len() as f64
            );
        };
        time("reference", &|| {
            pts.iter()
                .map(|&p| {
                    let a = evaluate_grid_reference(3, &field.origin_um, &field.spacing_um, &g0, p);
                    let b = evaluate_grid_reference(
                        3,
                        &field.levels[0].origin_um,
                        &field.levels[0].spacing_um,
                        &g1,
                        p,
                    );
                    a[0] + b[0] + a[1] + b[1]
                })
                .sum()
        });
        time("displacement3", &|| {
            pts.iter()
                .map(|&p| field.displacement3(p))
                .map(|d| d[0] + d[1])
                .sum()
        });
        time("displacement3_many", &|| {
            let mut out = vec![[0.0; 3]; pts.len()];
            field.displacement3_many(&pts, &mut out);
            out.iter().map(|d| d[0] + d[1]).sum()
        });
        time("displacement_xy_many", &|| {
            let mut out = vec![[0.0; 2]; pts.len()];
            field.displacement_xy_many(&pts, &mut out);
            out.iter().map(|d| d[0] + d[1]).sum()
        });
    }

    #[test]
    fn an_all_zero_field_is_the_identity_and_any_control_breaks_it() {
        let mut field =
            BSplineDisplacementV1::zero_covering([0, 1], [0.0, 0.0], [100.0, 80.0], [20.0, 20.0]);
        assert!(field.is_identity());
        field.set_control(2, 3, [0.0, 1e-7]);
        assert!(field.is_identity(), "below the epsilon");
        field.set_control(2, 3, [0.0, -0.01]);
        assert!(!field.is_identity());
    }

    fn example() -> BSplineDisplacementV1 {
        let mut field = BSplineDisplacementV1 {
            kind: BSPLINE_DISPLACEMENT_V1.into(),
            frame: default_frame(),
            axes: default_axes(),
            origin_um: vec![1000.0, 2000.0],
            spacing_um: vec![500.0, 400.0],
            shape: vec![3, 4],
            ctrl_um: ControlGrid::zeros(2, [4, 3, 1]),
            basis: default_basis(),
            knot_origin_offset: -1,
            levels: Vec::new(),
            min_reader_version: None,
            extra: Default::default(),
        };
        field.ctrl_um.set(0, 0, 1, 2, 100.0);
        field.ctrl_um.set(1, 0, 1, 1, -60.0);
        field
    }

    #[test]
    fn worked_example_matches_design_note() {
        let field = example();
        field.validate().unwrap();
        // On knot (i=1, j=2): x picks the centre weight squared; y sees the neighbour knot.
        let d = field.displacement([2000.0, 2400.0]);
        assert!((d[0] - 100.0 * (2.0_f64 / 3.0).powi(2)).abs() < 1e-9);
        assert!((d[1] + 60.0 * (1.0 / 6.0) * (2.0 / 3.0)).abs() < 1e-9);
        // Between knots, t = (1.75, 1.25); same value as the numpy reference.
        let d = field.displacement([1875.0, 2500.0]);
        assert!((d[0] - 37.451_850_04).abs() < 1e-6, "{d:?}");
        assert!((d[1] + 11.570_231_12).abs() < 1e-6, "{d:?}");
    }

    #[test]
    fn four_tap_weights_equal_the_centred_basis() {
        for step in 0..200 {
            let t = -3.0 + step as f64 * 0.047;
            let (j0, w) = bspline_weights(t);
            for (k, weight) in w.iter().enumerate() {
                let expected = bspline_basis(t - (j0 + k as i64) as f64);
                assert!((weight - expected).abs() < 1e-12);
            }
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn json_round_trip_preserves_extensions_and_rejects_bad_shapes() {
        let text = r#"{"type":"bspline_displacement_v1","frame":"layer_physical_um","axes":["x","y"],
          "origin_um":[0,0],"spacing_um":[8000,8000],"shape":[1,2],
          "ctrl_um":[[[1,2]],[[3,4]]],"basis":"uniform_cubic_bspline","knot_origin_offset":-1,
          "provenance":{"fit":"v3"}}"#;
        let field: BSplineDisplacementV1 = serde_json::from_str(text).unwrap();
        field.validate().unwrap();
        assert_eq!(field.extra["provenance"]["fit"], "v3");
        let again: serde_json::Value = serde_json::to_value(&field).unwrap();
        assert_eq!(again["provenance"]["fit"], "v3");
        assert_eq!(again["type"], "bspline_displacement_v1");
        let mut bad = field.clone();
        bad.shape = vec![2, 2];
        assert!(bad.validate().is_err());
        let mut bad = field;
        bad.spacing_um = vec![0.0, 1.0];
        assert!(bad.validate().is_err());
    }

    fn pseudo_random(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn random_field(seed: &mut u64, amplitude: f64) -> BSplineDisplacementV1 {
        let mut field = example();
        for value in field.ctrl_um.values_mut() {
            *value = amplitude * pseudo_random(seed);
        }
        field
    }

    fn random_field_3d(seed: &mut u64, amplitude: f64) -> BSplineDisplacementV1 {
        let mut field = example().with_added_axis(2, 0.0, 900.0, 300.0).unwrap();
        for value in field.ctrl_um.values_mut() {
            *value = amplitude * pseudo_random(seed);
        }
        field
    }

    #[test]
    fn max_jacobian_entry_bounds_the_numerical_jacobian() {
        let mut seed = 7;
        for _ in 0..20 {
            let field = random_field(&mut seed, 150.0);
            let bound = field.max_jacobian_entry();
            let h = 0.01;
            for step in 0..400 {
                // Sample beyond the grid edges too, where the implicit zero knots apply.
                let p = [
                    -500.0 + 3500.0 * (step % 20) as f64 / 19.0,
                    1000.0 + 2400.0 * (step / 20) as f64 / 19.0,
                ];
                for axis in 0..2 {
                    let mut a = p;
                    let mut b = p;
                    a[axis] -= h;
                    b[axis] += h;
                    let (da, db) = (field.displacement(a), field.displacement(b));
                    for component in 0..2 {
                        let derivative = (db[component] - da[component]) / (2.0 * h);
                        assert!(
                            derivative.abs() <= bound * (1.0 + 1e-6) + 1e-9,
                            "{derivative} > {bound}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fold_safe_clamp_keeps_every_neighbour_difference_within_the_limit() {
        let mut seed = 11;
        for _ in 0..50 {
            let mut field = random_field(&mut seed, 40.0);
            assert!(!field.exceeds_fold_limit());
            let (i, j) = (1, 2);
            let proposed = [
                20_000.0 * pseudo_random(&mut seed),
                20_000.0 * pseudo_random(&mut seed),
            ];
            let (value, clamped) = field.clamp_control_fold_safe(i, j, proposed);
            assert!(clamped);
            field.set_control(i, j, value);
            assert!(
                !field.exceeds_fold_limit(),
                "{:?}",
                field.fold_violations().first()
            );
            assert!(field.max_jacobian_entry() <= BSPLINE_MAX_JACOBIAN_ENTRY * (1.0 + 1e-9));
            // A value already inside the interval is left alone.
            let small = [value[0] * 0.5 + field.control(1, 1)[0] * 0.5, value[1]];
            let (same, clamped) = field.clamp_control_fold_safe(i, j, small);
            assert_eq!((same, clamped), (small, false));
        }
    }

    #[test]
    fn refine_is_exact_and_keeps_the_fold_bound() {
        let mut seed = 5;
        for _ in 0..10 {
            let field = random_field(&mut seed, 60.0);
            let fine = field.refined();
            fine.validate().unwrap();
            assert_eq!(fine.shape, vec![2 * 3 + 3, 2 * 4 + 3]);
            assert!(
                field.max_difference(&fine) < 1e-9,
                "{}",
                field.max_difference(&fine)
            );
            assert!(fine.max_jacobian_entry() <= field.max_jacobian_entry() * (1.0 + 1e-12));
        }
    }

    #[test]
    fn extend_is_exact_and_crop_reports_its_error() {
        let mut seed = 9;
        let field = random_field(&mut seed, 60.0);
        let wide = field.extended(2);
        assert_eq!(wide.shape, vec![7, 8]);
        assert!(field.max_difference(&wide) < 1e-12);
        let back = wide.cropped(2).unwrap();
        assert_eq!(back, field);
        let small = field.cropped(1).unwrap();
        assert_eq!(small.shape, vec![1, 2]);
        assert!(field.max_difference(&small) > 1.0);
        assert!(field.cropped(2).is_none());
    }

    #[test]
    fn coarsen_of_a_refined_field_recovers_it() {
        let mut seed = 13;
        let field = random_field(&mut seed, 60.0);
        let (coarse, error) = field.refined().coarsened();
        assert!(error < 1e-6, "{error}");
        assert!(field.max_difference(&coarse) < 1e-6);
        // A field with detail finer than the coarse grid is approximated, and the error says so.
        let (approximate, error) = field.coarsened();
        assert!(error > 1.0, "{error}");
        assert!((field.max_difference(&approximate) - error).abs() < 1e-9);
        assert!(!approximate.exceeds_fold_limit());
    }

    #[test]
    fn refit_rigid_moves_a_rigid_displacement_out_of_the_field() {
        // A field whose interior displays a rigid motion: x + D(x) = R x + t at interior knots.
        let mut field = BSplineDisplacementV1::zero_covering(
            [0, 1],
            [0.0, 0.0],
            [20_000.0, 16_000.0],
            [2_000.0, 2_000.0],
        );
        let (sin, cos) = 0.03_f64.sin_cos();
        let t = [150.0, -90.0];
        let centre = [10_000.0, 8_000.0];
        for i in 0..field.ny() {
            for j in 0..field.nx() {
                let x = field.knot_position(i, j);
                let q = [x[0] - centre[0], x[1] - centre[1]];
                let moved = [
                    centre[0] + cos * q[0] - sin * q[1] + t[0],
                    centre[1] + sin * q[0] + cos * q[1] + t[1],
                ];
                field.set_control(i, j, [moved[0] - x[0], moved[1] - x[1]]);
            }
        }
        let (rotation, _) = field.rigid_fit();
        assert!((rotation[1][0] - sin).abs() < 1e-3, "{rotation:?}");
        // Preserve the mapping over the interior-knot box (the "image" of this test grid).
        let lo = field.knot_position(1, 1);
        let hi = field.knot_position(field.ny() - 2, field.nx() - 2);
        let region = [[lo[0], hi[0]], [lo[1], hi[1]]];
        let (residual, _, _, change) = field.refit_rigid(region);
        // Inside the region the residual is small and the displayed mapping is kept.
        let mut inside = 0.0_f64;
        for k in 0..=20 {
            for l in 0..=20 {
                let p = [
                    lo[0] + (hi[0] - lo[0]) * k as f64 / 20.0,
                    lo[1] + (hi[1] - lo[1]) * l as f64 / 20.0,
                ];
                let d = residual.displacement(p);
                inside = inside.max(d[0].hypot(d[1]));
            }
        }
        let [orig_a, orig_b] = field.max_abs_control();
        assert!(
            inside < 0.05 * orig_a.max(orig_b),
            "{inside} vs {orig_a} {orig_b}"
        );
        assert!(change < 0.05 * orig_a.max(orig_b), "{change}");
        // A field without a rigid part is left (almost) alone.
        let mut seed = 21;
        let wiggle = random_field(&mut seed, 20.0);
        let support = wiggle.support();
        let (again, _, t_again, change) = wiggle.refit_rigid([support[0], support[1]]);
        assert!(
            t_again[0].hypot(t_again[1]) < 50.0 && change < 20.0,
            "{t_again:?} {change}"
        );
        assert!(!again.exceeds_fold_limit());
    }

    #[test]
    fn three_axis_fields_round_trip_and_reject_bad_component_counts() {
        let field = example().with_added_axis(2, 0.0, 900.0, 300.0).unwrap();
        field.validate().unwrap();
        assert_eq!(
            (field.dims(), field.shape.clone(), field.counts()),
            (3, vec![6, 3, 4], [4, 3, 6])
        );
        let mut wire = serde_json::to_value(&field).unwrap();
        assert_eq!(wire["ctrl_um"]["shape"], serde_json::json!([3, 6, 3, 4]));
        assert_eq!(wire["min_reader_version"], 3);
        let back: BSplineDisplacementV1 = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(back, field);
        // The nested form (older writers) reads the same.
        wire["ctrl_um"] = field.ctrl_um.to_nested_json();
        wire.as_object_mut().unwrap().remove("min_reader_version");
        assert_eq!(wire["ctrl_um"].as_array().unwrap().len(), 3);
        assert_eq!(wire["ctrl_um"][0].as_array().unwrap().len(), 6);
        assert_eq!(wire["axes"], serde_json::json!(["x", "y", "z"]));
        let back: BSplineDisplacementV1 = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(back, field);
        assert!(field.axis_indices().is_err());
        assert_eq!(field.field_axes().unwrap(), vec![0, 1, 2]);
        // Two components with three axes is invalid.
        let mut bad = wire;
        bad["ctrl_um"].as_array_mut().unwrap().pop();
        let bad: BSplineDisplacementV1 = serde_json::from_value(bad).unwrap();
        assert!(bad.validate().is_err());
        // A two-axis document is unchanged on the wire.
        let flat = serde_json::to_value(example()).unwrap();
        assert_eq!(flat["ctrl_um"][0][1][2], 100.0);
        assert_eq!(flat["shape"], serde_json::json!([3, 4]));
    }

    #[test]
    fn adding_an_axis_is_exact_over_its_range() {
        let mut seed = 31;
        let flat = random_field(&mut seed, 80.0);
        let deep = flat.with_added_axis(2, -500.0, 1700.0, 600.0).unwrap();
        for step in 0..300 {
            let p = [
                500.0 + 13.0 * step as f64,
                1500.0 + 7.0 * step as f64,
                -500.0 + 2200.0 * ((step % 17) as f64 / 16.0),
            ];
            let (a, b) = (flat.displacement([p[0], p[1]]), deep.displacement3(p));
            assert!(
                (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9 && b[2] == 0.0,
                "{p:?}"
            );
        }
        assert!((deep.max_jacobian_entry() - flat.max_jacobian_entry()).abs() < 1e-12);
    }

    #[test]
    fn three_axis_bound_clamp_and_refine() {
        let mut seed = 41;
        let field = random_field_3d(&mut seed, 40.0);
        let bound = field.max_jacobian_entry();
        let h = 0.01;
        for step in 0..200 {
            let p = [
                600.0 + 11.0 * step as f64,
                1700.0 + 9.0 * step as f64,
                -400.0 + 9.0 * step as f64,
            ];
            for axis in 0..3 {
                let (mut a, mut b) = (p, p);
                a[axis] -= h;
                b[axis] += h;
                let (da, db) = (field.displacement3(a), field.displacement3(b));
                for c in 0..3 {
                    assert!(((db[c] - da[c]) / (2.0 * h)).abs() <= bound * (1.0 + 1e-6) + 1e-9);
                }
            }
        }
        let fine = field.refined();
        assert_eq!(fine.counts(), [11, 9, 15]);
        assert!(field.max_difference(&fine) < 1e-9);
        let mut moved = field.clone();
        let knot = [2, 1, 3];
        let (value, clamped) = moved.clamp_control_fold_safe3(knot, [9_000.0, -9_000.0, 9_000.0]);
        assert!(clamped);
        moved.set_control3(knot, value);
        assert!(!moved.exceeds_fold_limit());
    }

    /// `numpy.arange(80) * 0.5 - 3` as `[2][5][8]`, encoded by Python (`zlib.compress` of the
    /// byte-shuffled little-endian values, `base64.b64encode`) at f64 and at f32.
    const PYTHON_F64_GRID: &str = "eJxjYBgFQxA0EIAODQcgmIOF4ceHBwwPPvxgYOHgERASEZOQkpFTUFRSVlFVU9fQ1NLW0dXTNzAwNDQyMjY2MTE1NTMzN7ewsLS0srK2trGxtbWzs7d3AAJHIHByOnDgwP79+xnsIWKUAwC19DRX";
    const PYTHON_F32_GRID: &str = "eJxjYBjcwEGB4UADkG44wKDgkNAwYcGGAxcefGDgEJBQ0DCwcPAIiEjIKKhoaOnomTBlxpwFS1as2bBlx54DR06cuXDlxp0HT168+fDlxx8GJhY2Di4ePgGhAwcO7N+/n8He3t4BCTiSCJzgAAAW7zw5";

    #[test]
    fn encoded_grids_round_trip_exactly_and_are_smaller() {
        let mut seed = 3;
        for field in [random_field_3d(&mut seed, 150.0), {
            // Whole-micrometre fields like the stitching exports.
            let mut f = random_field_3d(&mut seed, 300.0);
            f.ctrl_um
                .values_mut()
                .iter_mut()
                .for_each(|v| *v = v.round());
            f
        }] {
            let text = serde_json::to_string(&field).unwrap();
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            assert_eq!(value["ctrl_um"]["encoding"], BSPLINE_GRID_ENCODING_F64);
            let back: BSplineDisplacementV1 = serde_json::from_str(&text).unwrap();
            assert_eq!(back, field, "f64 values survive bit for bit");
            assert_eq!(
                back.min_reader_version, None,
                "the encoding is not a content requirement"
            );
            back.validate().unwrap();
            let mut nested = value.clone();
            nested["ctrl_um"] = field.ctrl_um.to_nested_json();
            let nested_text = serde_json::to_string(&nested).unwrap();
            assert!(
                text.len() < nested_text.len(),
                "{} vs {}",
                text.len(),
                nested_text.len()
            );
            // msgpack carries the same document.
            let packed = rmp_serde::to_vec_named(&field).unwrap();
            assert_eq!(
                rmp_serde::from_slice::<BSplineDisplacementV1>(&packed).unwrap(),
                field
            );
        }
        // Small grids stay nested arrays without a version bump.
        let small = serde_json::to_value(example()).unwrap();
        assert!(small["ctrl_um"].is_array() && small.get("min_reader_version").is_none());
    }

    #[test]
    fn python_encoded_grids_decode_at_f64_and_f32() {
        for (data, encoding) in [
            (PYTHON_F64_GRID, BSPLINE_GRID_ENCODING_F64),
            (PYTHON_F32_GRID, BSPLINE_GRID_ENCODING_F32),
        ] {
            let grid: ControlGrid = serde_json::from_value(serde_json::json!({
                "encoding": encoding, "shape": [2, 5, 8], "data": data,
            }))
            .unwrap();
            assert_eq!((grid.components(), grid.counts()), (2, [8, 5, 1]));
            for (index, value) in grid.values().iter().enumerate() {
                assert_eq!(*value, index as f64 * 0.5 - 3.0);
            }
            assert_eq!(grid.get(1, 0, 4, 7), 79.0 * 0.5 - 3.0);
            // Rust's encoding of the same grid decodes to the same values.
            let again: ControlGrid =
                serde_json::from_value(serde_json::to_value(&grid).unwrap()).unwrap();
            assert_eq!(again, grid);
        }
    }

    #[test]
    fn malformed_encoded_grids_are_rejected() {
        let grid = |encoding: &str, shape: serde_json::Value, data: &str| {
            serde_json::from_value::<ControlGrid>(
                serde_json::json!({"encoding": encoding, "shape": shape, "data": data}),
            )
        };
        let f64 = BSPLINE_GRID_ENCODING_F64;
        assert!(grid(f64, serde_json::json!([2, 5, 8]), PYTHON_F64_GRID).is_ok());
        assert!(
            grid(f64, serde_json::json!([2, 5, 7]), PYTHON_F64_GRID).is_err(),
            "too much data"
        );
        assert!(
            grid(f64, serde_json::json!([2, 5, 9]), PYTHON_F64_GRID).is_err(),
            "too little data"
        );
        assert!(
            grid(f64, serde_json::json!([80]), PYTHON_F64_GRID).is_err(),
            "rank"
        );
        assert!(
            grid(
                "f64le_base64",
                serde_json::json!([2, 5, 8]),
                PYTHON_F64_GRID
            )
            .is_err(),
            "encoding"
        );
        assert!(grid(f64, serde_json::json!([2, 5, 8]), "not base64!").is_err());
        assert!(
            grid(f64, serde_json::json!([2, 5, 8]), &PYTHON_F64_GRID[..40]).is_err(),
            "truncated"
        );
        assert!(
            grid(
                f64,
                serde_json::json!([3, 1000, 1000, 1000]),
                PYTHON_F64_GRID
            )
            .is_err(),
            "too large"
        );
        assert!(
            grid(
                f64,
                serde_json::json!([3, usize::MAX, 2, 2]),
                PYTHON_F64_GRID
            )
            .is_err(),
            "overflow"
        );
        // A zlib bomb: a small stream inflating far beyond the declared shape stops at the shape.
        let bomb = miniz_oxide::deflate::compress_to_vec_zlib(&vec![0u8; 64 << 20], 9);
        use base64::Engine as _;
        let bomb = base64::engine::general_purpose::STANDARD.encode(bomb);
        assert!(grid(f64, serde_json::json!([2, 5, 8]), &bomb).is_err());
    }

    #[test]
    fn version_two_nested_documents_still_read_and_rewrite_encoded() {
        // A whole-micrometre three-axis field with a level, as the stitching pipeline writes it.
        let mut seed = 9;
        let mut field = random_field_3d(&mut seed, 200.0)
            .with_region_level(&[1500.0, 2200.0, 0.0], &[2300.0, 2700.0, 900.0])
            .unwrap();
        field
            .ctrl_um
            .values_mut()
            .iter_mut()
            .for_each(|v| *v = v.round());
        field
            .extra
            .insert("provenance".into(), serde_json::json!("test"));
        let mut old = serde_json::to_value(&field).unwrap();
        old["ctrl_um"] = field.ctrl_um.to_nested_json();
        old["levels"][0]["ctrl_um"] = field.levels[0].ctrl_um.to_nested_json();
        old["min_reader_version"] = serde_json::json!(2);
        let read: BSplineDisplacementV1 = serde_json::from_value(old).unwrap();
        assert_eq!(read, field);
        assert_eq!(read.min_reader_version, Some(BSPLINE_LEVELS_READER_VERSION));
        let rewritten = serde_json::to_value(&read).unwrap();
        assert_eq!(rewritten["min_reader_version"], 3);
        assert_eq!(rewritten["provenance"], "test");
        assert_eq!(
            rewritten["levels"][0]["ctrl_um"]["encoding"],
            BSPLINE_GRID_ENCODING_F64
        );
        assert_eq!(
            serde_json::from_value::<BSplineDisplacementV1>(rewritten).unwrap(),
            field
        );
    }

    #[test]
    fn levels_sum_round_trip_and_share_the_fold_limit() {
        let mut seed = 51;
        let field = random_field(&mut seed, 30.0);
        let region = field
            .with_region_level(&[1500.0, 2200.0], &[2300.0, 2700.0])
            .unwrap();
        assert_eq!(
            region.min_reader_version,
            Some(BSPLINE_LEVELS_READER_VERSION)
        );
        assert!(field.max_difference(&region) < 1e-12, "a new level is zero");
        let wire = serde_json::to_value(&region).unwrap();
        assert_eq!(wire["levels"].as_array().unwrap().len(), 1);
        assert_eq!(
            wire["min_reader_version"], 3,
            "the level grid is written encoded"
        );
        let back: BSplineDisplacementV1 = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(back, region);
        let mut nested = wire.clone();
        nested["ctrl_um"] = region.ctrl_um.to_nested_json();
        nested["levels"][0]["ctrl_um"] = region.levels[0].ctrl_um.to_nested_json();
        nested["min_reader_version"] = serde_json::json!(2);
        assert_eq!(
            serde_json::from_value::<BSplineDisplacementV1>(nested).unwrap(),
            region
        );
        let mut future = wire;
        future["min_reader_version"] = serde_json::json!(BSPLINE_READER_VERSION + 1);
        assert!(serde_json::from_value::<BSplineDisplacementV1>(future)
            .unwrap()
            .validate()
            .is_err());
        // Edit the level through the base position; the sum is the base plus the level.
        let mut swapped = region.with_base_swapped(0).unwrap();
        let knot = [3, 2, 0];
        let (value, _) = swapped.clamp_control_fold_safe3(knot, [40.0, -25.0, 0.0]);
        swapped.set_control3(knot, value);
        let edited = swapped.with_base_swapped(0).unwrap();
        let p = [
            edited.levels[0].origin_um[0] + 3.0 * edited.levels[0].spacing_um[0],
            edited.levels[0].origin_um[1] + 2.0 * edited.levels[0].spacing_um[1],
            0.0,
        ];
        let (sum, base, level) = (
            edited.displacement3(p),
            edited.base_only().displacement3(p),
            edited.level_only(0).unwrap().displacement3(p),
        );
        assert!(
            (sum[0] - base[0] - level[0]).abs() < 1e-12
                && (sum[1] - base[1] - level[1]).abs() < 1e-12
        );
        // The base's limit leaves room for the level: the total bound stays within the limit.
        let mut pushed = edited.clone();
        pushed.clamp_to_fold_limit();
        let (big, _) = pushed.clamp_control_fold_safe3([2, 1, 0], [9_000.0, 0.0, 0.0]);
        pushed.set_control3([2, 1, 0], big);
        assert!(pushed.max_jacobian_entry() <= BSPLINE_MAX_JACOBIAN_ENTRY * (1.0 + 1e-9));
        // Remove reports the level's size; merge keeps the sum closely.
        let (without, removed) = edited.without_level(0).unwrap();
        assert!(without.levels.is_empty() && without.min_reader_version.is_none());
        let bound = edited.level_only(0).unwrap().max_abs_control3();
        assert!(
            removed > 0.0 && removed <= bound[0].max(bound[1]) + 1e-9,
            "{removed} vs {bound:?}"
        );
        let (merged, error) = edited.with_level_merged(0).unwrap();
        assert!(merged.levels.is_empty());
        assert!((edited.max_difference(&merged) - error).abs() < 1e-9);
        // Coarsen and refine act on the base grid only and keep the level.
        let fine = edited.refined();
        assert_eq!(fine.levels, edited.levels);
        assert!(edited.max_difference(&fine) < 1e-9);
    }

    #[test]
    fn three_axis_refit_rigid_recovers_a_rotation_about_a_tilted_axis() {
        let flat = BSplineDisplacementV1::zero_covering(
            [0, 1],
            [0.0, 0.0],
            [16_000.0, 16_000.0],
            [2_000.0, 2_000.0],
        );
        let mut field = flat.with_added_axis(2, 0.0, 8_000.0, 2_000.0).unwrap();
        // x + D(x) = R x + t with R a small rotation about (1, 1, 2)/|.| at every knot.
        let axis = [1.0_f64, 1.0, 2.0];
        let length = (axis.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let half = 0.5 * 0.02_f64;
        let q = [
            axis[0] / length * half.sin(),
            axis[1] / length * half.sin(),
            axis[2] / length * half.sin(),
            half.cos(),
        ];
        let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
        let r = [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ];
        let t = [80.0, -60.0, 40.0];
        let centre = [8_000.0, 8_000.0, 4_000.0];
        for knot in field.knots().collect::<Vec<_>>() {
            let p = field.knot_position3(knot);
            let c: [f64; 3] = std::array::from_fn(|a| p[a] - centre[a]);
            let moved: [f64; 3] = std::array::from_fn(|a| {
                centre[a] + (0..3).map(|b| r[a][b] * c[b]).sum::<f64>() + t[a]
            });
            field.set_control3(knot, std::array::from_fn(|a| moved[a] - p[a]));
        }
        let (fitted, _, fitted_q) = field.rigid_fit3();
        for a in 0..3 {
            for b in 0..3 {
                assert!((fitted[a][b] - r[a][b]).abs() < 2e-3, "{fitted:?} vs {r:?}");
            }
        }
        let dot = (0..4).map(|k| fitted_q[k] * q[k]).sum::<f64>().abs();
        assert!(dot > 0.999_99, "{fitted_q:?} vs {q:?}");
        let lo = field.knot_position3([1, 1, 1]);
        let hi = field.knot_position3([field.nx() - 2, field.ny() - 2, field.nz() - 2]);
        let region: Vec<[f64; 2]> = (0..3).map(|d| [lo[d], hi[d]]).collect();
        let (residual, _, _, _, change) = field.refit_rigid3(&region);
        let [a, b, c] = residual.max_abs_control3();
        let [oa, ob, oc] = field.max_abs_control3();
        assert!(change < 0.05 * oa.max(ob).max(oc), "change {change}");
        assert!(a.max(b).max(c) < oa.max(ob).max(oc), "residual {a} {b} {c}");
    }

    #[test]
    fn outside_grid_is_zero() {
        let field = example();
        assert_eq!(field.displacement([-1.0e6, 2400.0]), [0.0, 0.0]);
        assert_eq!(field.displacement([2000.0, 1.0e6]), [0.0, 0.0]);
    }

    /// The original one-line solver, kept to check that the batched one is bit-identical.
    fn least_squares_reference(basis: &[Vec<f64>], values: &[f64]) -> Vec<f64> {
        let n = basis.first().map_or(0, Vec::len);
        let mut a = vec![vec![0.0; n + 1]; n];
        for (row, value) in basis.iter().zip(values) {
            for p in 0..n {
                if row[p] == 0.0 {
                    continue;
                }
                for q in 0..n {
                    a[p][q] += row[p] * row[q];
                }
                a[p][n] += row[p] * value;
            }
        }
        for p in 0..n {
            a[p][p] += 1e-12;
        }
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
                .unwrap_or(col);
            a.swap(col, pivot);
            let diagonal = a[col][col];
            if diagonal.abs() < 1e-300 {
                continue;
            }
            for row in 0..n {
                if row != col {
                    let factor = a[row][col] / diagonal;
                    if factor != 0.0 {
                        for k in col..=n {
                            a[row][k] -= factor * a[col][k];
                        }
                    }
                }
            }
        }
        (0..n)
            .map(|p| {
                if a[p][p].abs() < 1e-300 {
                    0.0
                } else {
                    a[p][n] / a[p][p]
                }
            })
            .collect()
    }

    #[test]
    fn batched_least_squares_is_bit_identical_to_one_solve_per_line() {
        let mut seed = 21;
        for (samples, knots) in [(40usize, 9usize), (13, 13), (200, 60)] {
            let basis: Vec<Vec<f64>> = (0..samples)
                .map(|s| {
                    (0..knots)
                        .map(|j| {
                            bspline_basis(
                                s as f64 * (knots - 3) as f64 / samples as f64 - j as f64 + 1.0,
                            )
                        })
                        .collect()
                })
                .collect();
            let lines: Vec<Vec<f64>> = (0..17)
                .map(|_| {
                    (0..samples)
                        .map(|_| 100.0 * pseudo_random(&mut seed))
                        .collect()
                })
                .collect();
            let batched = least_squares_many(&basis, &lines);
            for (line, solved) in lines.iter().zip(&batched) {
                let alone = least_squares_reference(&basis, line);
                assert_eq!(
                    solved.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    alone.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
            assert_eq!(
                least_squares(&basis, &lines[3]),
                least_squares_reference(&basis, &lines[3])
            );
        }
    }

    /// A three-axis field of `grids` grids, each `[nz, ny, nx]` knots, random f64 controls.
    fn many_grids(seed: &mut u64, grids: usize, shape: [u32; 3]) -> BSplineDisplacementV1 {
        let counts = [shape[2] as usize, shape[1] as usize, shape[0] as usize];
        let grid = |seed: &mut u64| {
            let mut ctrl = ControlGrid::zeros(3, counts);
            ctrl.values_mut()
                .iter_mut()
                .for_each(|v| *v = 40.0 * pseudo_random(seed));
            ctrl
        };
        let mut field = random_field_3d(seed, 10.0);
        field.origin_um = vec![0.0, 0.0, 0.0];
        field.spacing_um = vec![50.0, 50.0, 100.0];
        field.shape = shape.to_vec();
        field.ctrl_um = grid(seed);
        let levels = (1..grids)
            .map(|l| BSplineLevel {
                origin_um: vec![10.0 * l as f64, 20.0, 0.0],
                spacing_um: vec![25.0, 25.0, 50.0],
                shape: shape.to_vec(),
                ctrl_um: grid(seed),
                extra: Default::default(),
            })
            .collect();
        field.set_levels(levels);
        field
    }

    #[test]
    fn grid_and_control_point_limits() {
        let mut seed = 5;
        let ok = many_grids(&mut seed, BSPLINE_MAX_GRIDS, [4, 20, 20]);
        ok.validate().unwrap();
        assert!(many_grids(&mut seed, BSPLINE_MAX_GRIDS + 1, [4, 20, 20])
            .validate()
            .is_err());
        // An eighth grid can be added through the editor, a ninth not.
        let seven = many_grids(&mut seed, BSPLINE_MAX_GRIDS - 1, [4, 20, 20]);
        let eight = seven
            .with_region_level(&[100.0, 100.0, 0.0], &[300.0, 300.0, 200.0])
            .unwrap();
        assert_eq!(eight.levels.len() + 1, BSPLINE_MAX_GRIDS);
        assert!(eight
            .with_region_level(&[100.0, 100.0, 0.0], &[300.0, 300.0, 200.0])
            .is_err());
        // Per grid: at most BSPLINE_MAX_CONTROL_POINTS, at most BSPLINE_MAX_KNOTS_PER_AXIS per axis.
        let n = BSPLINE_MAX_KNOTS_PER_AXIS as u32;
        many_grids(&mut seed, 1, [1, 256, n]).validate().unwrap();
        assert!(
            many_grids(&mut seed, 1, [1, 2, n + 1]).validate().is_err(),
            "axis cap"
        );
        assert!(
            many_grids(&mut seed, 1, [2, 512, 257]).validate().is_err(),
            "grid cap"
        );
        // Over all grids: at most BSPLINE_MAX_TOTAL_CONTROL_POINTS.
        let full = many_grids(&mut seed, 8, [4, 128, 128]);
        assert_eq!(
            full.total_control_points(),
            BSPLINE_MAX_TOTAL_CONTROL_POINTS
        );
        full.validate().unwrap();
        assert!(
            many_grids(&mut seed, 8, [4, 128, 129]).validate().is_err(),
            "total cap"
        );
    }

    /// The largest admitted field with incompressible random f64 controls: the encoded document
    /// (what the viewer PUTs and snapshots carry) stays inside the 32 MiB request limits and
    /// decodes bit for bit; decoding refuses a grid larger than the per-grid cap.
    #[test]
    fn largest_field_payload_fits_the_request_limits() {
        let mut seed = 77;
        let full = many_grids(&mut seed, 8, [4, 128, 128]);
        full.validate().unwrap();
        let started = std::time::Instant::now();
        let text = serde_json::to_string(&full).unwrap();
        let encode_s = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let back: BSplineDisplacementV1 = serde_json::from_str(&text).unwrap();
        let decode_s = started.elapsed().as_secs_f64();
        assert_eq!(back, full);
        let worst = (4 * (3 * 8 * BSPLINE_MAX_TOTAL_CONTROL_POINTS)).div_ceil(3);
        eprintln!(
            "largest field: {} bytes encoded (bound {worst}), nested {} bytes; encode {encode_s:.2} s, decode {decode_s:.2} s",
            text.len(),
            {
                let mut nested: serde_json::Value = serde_json::from_str(&text).unwrap();
                nested["ctrl_um"] = full.ctrl_um.to_nested_json();
                for (l, level) in full.levels.iter().enumerate() {
                    nested["levels"][l]["ctrl_um"] = level.ctrl_um.to_nested_json();
                }
                serde_json::to_string(&nested).unwrap().len()
            }
        );
        assert!(text.len() < worst + 64 * 1024, "{} bytes", text.len());
        assert!(text.len() < 32 * 1024 * 1024);
        let too_big = serde_json::json!({
            "encoding": BSPLINE_GRID_ENCODING_F64,
            "shape": [3, 1, 513, 512],
            "data": "",
        });
        assert!(serde_json::from_value::<ControlGrid>(too_big).is_err());
    }

    /// Refits (coarsen, rigid refit) on a grid with the most knots along one axis stay fast: one
    /// factorisation per axis, not one per line.
    #[test]
    fn refits_of_long_axes_stay_fast() {
        let mut seed = 31;
        let n = BSPLINE_MAX_KNOTS_PER_AXIS as u32;
        let mut field = many_grids(&mut seed, 1, [1, 16, n]);
        field
            .ctrl_um
            .values_mut()
            .iter_mut()
            .for_each(|v| *v *= 0.01);
        let started = std::time::Instant::now();
        let (coarse, error) = field.coarsened();
        let seconds = started.elapsed().as_secs_f64();
        eprintln!("coarsen of a {n} x 16 x 1 grid: {seconds:.2} s, error {error:.3}");
        coarse.validate().unwrap();
        assert!(seconds < 60.0, "{seconds} s");
    }
}
