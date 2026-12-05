// SPDX-License-Identifier: MIT
//! Physical model-view geometry shared by volumetric and planar consumers.
//!
//! This module plans coordinates and validates descriptors only. It does not
//! resample pixels, run models, cache tensors, or alter the worker protocol.
//! Integer indices denote SAMPLE CENTRES. Physical vectors are XYZ; array axes
//! are named explicitly. Source sampling remains positive-diagonal only.
use crate::{
    model_training::ImageSourceRevision,
    model_worker::{WorkerArray, WorkerArrayDtype},
    sampling::SourceLayout,
    Error, Result,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
type V = [f64; 3];
fn fail(s: &str) -> Error {
    Error::invalid(s)
}
fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
fn dot(a: V, b: V) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}
fn mul(a: V, s: f64) -> V {
    a.map(|v| v * s)
}
fn norm(a: V) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}
fn nonempty(s: &str) -> Result<()> {
    if s.trim().is_empty() {
        Err(fail("nonempty identity/unit required"))
    } else {
        Ok(())
    }
}
fn count(shape: &[usize]) -> Result<usize> {
    if shape.is_empty()
        || shape.contains(&0)
        || shape.iter().any(|n| *n as u128 > 9_007_199_254_740_992u128)
    {
        return Err(fail("positive exactly-indexable dimensions required"));
    }
    shape.iter().try_fold(1usize, |n, v| {
        n.checked_mul(*v)
            .ok_or_else(|| fail("shape product overflow"))
    })
}
fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 64. * f64::EPSILON * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnit {
    Meter,
    Millimeter,
    Micrometer,
    Nanometer,
}
impl LengthUnit {
    fn metres(self) -> f64 {
        match self {
            Self::Meter => 1.,
            Self::Millimeter => 1e-3,
            Self::Micrometer => 1e-6,
            Self::Nanometer => 1e-9,
        }
    }
    pub fn convert(self, value: f64, to: Self) -> Result<f64> {
        let v = value * (self.metres() / to.metres());
        if value.is_finite() && v.is_finite() && (value == 0. || v != 0.) {
            Ok(v)
        } else {
            Err(fail("nonfinite/overflowing physical unit conversion"))
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateSystem {
    pub id: String,
    pub unit: LengthUnit,
}
impl CoordinateSystem {
    pub fn validate(&self) -> Result<()> {
        nonempty(&self.id)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalPoint {
    pub space: CoordinateSystem,
    pub xyz: V,
}
impl PhysicalPoint {
    pub fn in_space(&self, space: &CoordinateSystem) -> Result<V> {
        self.space.validate()?;
        space.validate()?;
        if self.space.id != space.id {
            return Err(fail(
                "physical coordinate spaces differ; explicit registration required",
            ));
        }
        let mut p = [0.; 3];
        for i in 0..3 {
            p[i] = self.space.unit.convert(self.xyz[i], space.unit)?;
        }
        Ok(p)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeGrid {
    pub space: CoordinateSystem,
    pub shape_xyz: [usize; 3],
    pub origin_xyz: V,
    /// Columns: physical step for increasing X,Y,Z indices; either handedness allowed.
    pub steps_xyz: [V; 3],
}
fn inverse(columns: [V; 3]) -> Result<[V; 3]> {
    let scale = columns.iter().flatten().fold(0f64, |a, b| a.max(b.abs()));
    if !scale.is_finite() || scale == 0. {
        return Err(fail("finite invertible grid basis required"));
    }
    let c = columns.map(|v| v.map(|x| x / scale));
    let determinant = dot(c[0], cross(c[1], c[2]));
    if !determinant.is_finite() || determinant.abs() <= 64. * f64::EPSILON {
        return Err(fail("singular or numerically ill-conditioned grid basis"));
    }
    let inv = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])]
        .map(|v| v.map(|x| (x / determinant) / scale));
    if !inv.iter().flatten().all(|x| x.is_finite()) {
        return Err(fail("grid inverse overflow"));
    }
    Ok(inv)
}
impl VolumeGrid {
    pub fn validate(&self) -> Result<()> {
        self.space.validate()?;
        count(&self.shape_xyz)?;
        if !finite(&self.origin_xyz) || !self.steps_xyz.iter().all(|v| finite(v)) {
            return Err(fail("finite grid coordinates required"));
        }
        inverse(self.steps_xyz)?;
        for mask in 0..8 {
            let mut p = self.origin_xyz;
            for d in 0..3 {
                p = add(
                    p,
                    mul(
                        self.steps_xyz[d],
                        if mask & (1 << d) == 0 {
                            0.
                        } else {
                            (self.shape_xyz[d] - 1) as f64
                        },
                    ),
                );
            }
            if !finite(&p) {
                return Err(fail("grid physical extent overflow"));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlaneGrid {
    pub space: CoordinateSystem,
    pub shape_uv: [usize; 2],
    pub origin_xyz: V,
    pub column_step_xyz: V,
    pub row_step_xyz: V,
    pub normal_xyz: V,
}
impl PlaneGrid {
    pub fn validate(&self) -> Result<()> {
        self.space.validate()?;
        count(&self.shape_uv)?;
        let a = norm(self.column_step_xyz);
        let b = norm(self.row_step_xyz);
        if !finite(&self.origin_xyz)
            || !finite(&self.column_step_xyz)
            || !finite(&self.row_step_xyz)
            || !finite(&self.normal_xyz)
            || !a.is_finite()
            || !b.is_finite()
            || a == 0.
            || b == 0.
            || (norm(self.normal_xyz) - 1.).abs() > 1e-10
        {
            return Err(fail(
                "finite plane with positive steps and unit normal required",
            ));
        }
        let u = self.column_step_xyz.map(|x| x / a);
        let v = self.row_step_xyz.map(|x| x / b);
        if dot(u, v).abs() > 1e-10
            || dot(u, self.normal_xyz).abs() > 1e-10
            || dot(v, self.normal_xyz).abs() > 1e-10
        {
            return Err(fail(
                "plane row/column/normal must be orthogonal; no silent reorientation",
            ));
        }
        for mask in 0..4 {
            let p = add(
                add(
                    self.origin_xyz,
                    mul(
                        self.column_step_xyz,
                        if mask & 1 == 0 {
                            0.
                        } else {
                            (self.shape_uv[0] - 1) as f64
                        },
                    ),
                ),
                mul(
                    self.row_step_xyz,
                    if mask & 2 == 0 {
                        0.
                    } else {
                        (self.shape_uv[1] - 1) as f64
                    },
                ),
            );
            if !finite(&p) {
                return Err(fail("plane extent overflow"));
            }
        }

        Ok(())
    }
    /// Adapter ONLY: the existing plane sampler uses ZYX physical vectors and a
    /// centre-of-plane origin, unlike this descriptor's XYZ first-sample origin.
    pub fn sampling_plane(&self) -> Result<crate::ops::plane_sample::PlaneGrid> {
        self.validate()?;
        let a = norm(self.column_step_xyz);
        let b = norm(self.row_step_xyz);
        let center = add(
            add(
                self.origin_xyz,
                mul(self.column_step_xyz, (self.shape_uv[0] - 1) as f64 / 2.),
            ),
            mul(self.row_step_xyz, (self.shape_uv[1] - 1) as f64 / 2.),
        );
        let rev = |v: V| [v[2], v[1], v[0]];
        crate::ops::plane_sample::PlaneGrid::new(
            rev(center),
            rev(self.row_step_xyz.map(|x| x / b)),
            rev(self.column_step_xyz.map(|x| x / a)),
            rev(self.normal_xyz),
            [self.shape_uv[1], self.shape_uv[0]],
            [b, a],
        )
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Grid {
    Volume(VolumeGrid),
    Plane(PlaneGrid),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialKind {
    Volume,
    Plane,
}
#[derive(Clone, Debug, PartialEq)]
pub struct LinearCoordinates {
    pub indices: Vec<f64>,
    pub lower: Vec<usize>,
    pub fraction: Vec<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum QueryLocation {
    Inside(LinearCoordinates),
    OutsideSampleCentres,
    OffPlane {
        signed_distance: f64,
        unit: LengthUnit,
    },
}
impl Grid {
    pub fn kind(&self) -> SpatialKind {
        match self {
            Self::Volume(_) => SpatialKind::Volume,
            Self::Plane(_) => SpatialKind::Plane,
        }
    }
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Volume(v) => v.validate(),
            Self::Plane(v) => v.validate(),
        }
    }
    pub fn space(&self) -> &CoordinateSystem {
        match self {
            Self::Volume(v) => &v.space,
            Self::Plane(v) => &v.space,
        }
    }
    pub fn shape(&self) -> Vec<usize> {
        match self {
            Self::Volume(v) => v.shape_xyz.to_vec(),
            Self::Plane(v) => v.shape_uv.to_vec(),
        }
    }
    pub fn world_at(&self, index: &[f64]) -> Result<PhysicalPoint> {
        self.validate()?;
        if index.len() != self.shape().len() || !finite(index) {
            return Err(fail("finite index with grid rank required"));
        }
        let p = match self {
            Self::Volume(v) => {
                let mut p = v.origin_xyz;
                for (d, q) in index.iter().enumerate() {
                    p = add(p, mul(v.steps_xyz[d], *q));
                }
                p
            }
            Self::Plane(v) => add(
                add(v.origin_xyz, mul(v.column_step_xyz, index[0])),
                mul(v.row_step_xyz, index[1]),
            ),
        };
        if !finite(&p) {
            return Err(fail("physical point overflow"));
        }
        Ok(PhysicalPoint {
            space: self.space().clone(),
            xyz: p,
        })
    }
    /// Reference/planning coordinate API; validates and prepares maps per query.
    /// Dense consumers should prepare maps once and batch their value gathers.
    /// Linear interpolation COORDINATES, not a second value-resampling kernel.
    /// No half-cell extrapolation. At upper centres the inward cell is returned,
    /// matching sampling::sample_points. Coverage is independent of geometry.
    pub fn locate(&self, point: &PhysicalPoint, plane_tolerance: f64) -> Result<QueryLocation> {
        self.validate()?;
        if !plane_tolerance.is_finite() || plane_tolerance < 0. {
            return Err(fail(
                "finite nonnegative plane tolerance in grid units required",
            ));
        }
        let p = point.in_space(self.space())?;
        let (origin, rows) = match self {
            Self::Volume(v) => (v.origin_xyz, inverse(v.steps_xyz)?.to_vec()),
            Self::Plane(v) => {
                let distance = dot(sub(p, v.origin_xyz), v.normal_xyz);
                if distance.abs() > plane_tolerance {
                    return Ok(QueryLocation::OffPlane {
                        signed_distance: distance,
                        unit: v.space.unit,
                    });
                }
                let row = |a: V| {
                    let n = norm(a);
                    a.map(|x| (x / n) / n)
                };
                (
                    v.origin_xyz,
                    vec![row(v.column_step_xyz), row(v.row_step_xyz)],
                )
            }
        };
        let delta = sub(p, origin);
        let q = rows
            .into_iter()
            .map(|row| {
                let operand_scale = (0..3)
                    .map(|d| row[d].abs() * (p[d].abs() + origin[d].abs()))
                    .sum();
                crate::sampling::snap_sample_index(dot(row, delta), operand_scale)
            })
            .collect::<Result<Vec<_>>>()?;
        let shape = self.shape();
        if q.iter()
            .enumerate()
            .any(|(d, q)| !q.is_finite() || *q < 0. || *q > (shape[d] - 1) as f64)
        {
            return Ok(QueryLocation::OutsideSampleCentres);
        }
        let lower = q
            .iter()
            .enumerate()
            .map(|(d, v)| (*v as usize).min(shape[d].saturating_sub(2)))
            .collect::<Vec<_>>();
        let fraction = q.iter().zip(&lower).map(|(q, l)| q - *l as f64).collect();
        Ok(QueryLocation::Inside(LinearCoordinates {
            indices: q,
            lower,
            fraction,
        }))
    }
    fn remap(&self, shape: &[usize], stride: &[usize], offset: &[f64]) -> Result<Self> {
        let rank = self.shape().len();
        if shape.len() != rank
            || stride.len() != rank
            || offset.len() != rank
            || stride.contains(&0)
            || !finite(offset)
        {
            return Err(fail("matching finite grid/stride/offset ranks required"));
        }
        count(shape)?;
        let origin = self.world_at(offset)?.xyz;
        let result = match self {
            Self::Volume(v) => Self::Volume(VolumeGrid {
                space: v.space.clone(),
                shape_xyz: shape.try_into().unwrap(),
                origin_xyz: origin,
                steps_xyz: std::array::from_fn(|i| mul(v.steps_xyz[i], stride[i] as f64)),
            }),
            Self::Plane(v) => Self::Plane(PlaneGrid {
                space: v.space.clone(),
                shape_uv: shape.try_into().unwrap(),
                origin_xyz: origin,
                column_step_xyz: mul(v.column_step_xyz, stride[0] as f64),
                row_step_xyz: mul(v.row_step_xyz, stride[1] as f64),
                normal_xyz: v.normal_xyz,
            }),
        };
        result.validate()?;
        Ok(result)
    }
}
/// Existing SampleSource still has a positive diagonal source layout. Only the
/// view is oriented. Pass this returned physical XYZ to sample_points unchanged.
pub fn source_sample_position(
    point: &PhysicalPoint,
    layout: &SourceLayout,
    source_space: &CoordinateSystem,
) -> Result<V> {
    layout.validate()?;
    point.in_space(source_space)
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvolutionGeometry {
    pub kernel: Vec<usize>,
    pub stride: Vec<usize>,
    pub dilation: Vec<usize>,
    pub padding_before: Vec<usize>,
    pub padding_after: Vec<usize>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureGrid {
    pub input: Grid,
    pub convolution: ConvolutionGeometry,
}
impl FeatureGrid {
    pub fn grid(&self) -> Result<Grid> {
        self.input.validate()?;
        let c = &self.convolution;
        let n = self.input.shape();
        let rank = n.len();
        if [
            &c.kernel,
            &c.stride,
            &c.dilation,
            &c.padding_before,
            &c.padding_after,
        ]
        .iter()
        .any(|v| v.len() != rank)
            || c.kernel.contains(&0)
            || c.stride.contains(&0)
            || c.dilation.contains(&0)
        {
            return Err(fail(
                "positive convolution kernel/stride/dilation with matching rank required",
            ));
        }
        let mut shape = vec![];
        let mut offset = vec![];
        for (d, len) in n.iter().enumerate() {
            let effective = c.dilation[d]
                .checked_mul(c.kernel[d] - 1)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| fail("effective kernel overflow"))?;
            let padded = len
                .checked_add(c.padding_before[d])
                .and_then(|v| v.checked_add(c.padding_after[d]))
                .ok_or_else(|| fail("convolution padding overflow"))?;
            if padded < effective {
                return Err(fail("empty convolution output"));
            }
            shape.push((padded - effective) / c.stride[d] + 1);
            offset.push((effective - 1) as f64 / 2. - c.padding_before[d] as f64);
        }
        self.input.remap(&shape, &c.stride, &offset)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocatedArray {
    pub array: WorkerArray,
    pub grid: Grid,
}
impl LocatedArray {
    pub fn validate(&self) -> Result<()> {
        self.array.validate()?;
        self.grid.validate()?;
        validate_layout(&self.array, &self.grid, false)?;
        Ok(())
    }
}
fn validate_layout(array: &WorkerArray, grid: &Grid, spatial_only: bool) -> Result<usize> {
    array.validate()?;
    let names: Vec<&str> = match grid {
        Grid::Volume(_) => vec!["x", "y", "z"],
        Grid::Plane(_) => vec!["u", "v"],
    };
    let shape = grid.shape();
    for (d, name) in names.iter().enumerate() {
        let axis = array
            .axes
            .iter()
            .position(|a| a == name)
            .ok_or_else(|| fail("missing named spatial array axis"))?;
        if array.shape[axis] != shape[d] as u64 {
            return Err(fail("array dimensions do not match physical grid"));
        }
    }
    let mut channels = 1;
    for (i, name) in array.axes.iter().enumerate() {
        if names.contains(&name.as_str()) {
            continue;
        }
        match name.as_str() {
            "c" if !spatial_only => {
                channels =
                    usize::try_from(array.shape[i]).map_err(|_| fail("channel count overflow"))?;
            }
            "n" if !spatial_only && array.shape[i] == 1 => {}
            _ => {
                return Err(fail(
                    "unsupported axis; one located array describes one physical frame",
                ))
            }
        }
    }
    Ok(channels)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoverageState {
    Acquired,
    OutsideAcquisition,
    Unexported,
    Unknown,
}
impl CoverageState {
    pub fn code(self) -> u8 {
        match self {
            Self::Unknown => 0,
            Self::Acquired => 1,
            Self::OutsideAcquisition => 2,
            Self::Unexported => 3,
        }
    }
    pub fn from_code(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Unknown),
            1 => Ok(Self::Acquired),
            2 => Ok(Self::OutsideAcquisition),
            3 => Ok(Self::Unexported),
            _ => Err(fail("unknown coverage state byte")),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageSample {
    pub state: CoverageState,
    pub acquired_fraction: Option<f64>,
}
impl CoverageSample {
    pub fn validate(&self) -> Result<()> {
        match (self.state, self.acquired_fraction) {
            (CoverageState::Acquired, Some(f)) if f.is_finite() && f > 0. && f <= 1. => Ok(()),
            (CoverageState::Acquired, _) => Err(fail("acquired coverage needs fraction in (0,1]")),
            (_, None) => Ok(()),
            _ => Err(fail(
                "unknown/outside/unexported coverage must not claim an observed fraction",
            )),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
/// Descriptor-only validation: payload bytes, hashes, codes and fractions
/// must be checked by the consumer when reading arrays.
#[allow(clippy::large_enum_variant)] // one value per view; boxing would only add an indirection
pub enum Coverage {
    Constant {
        sample: CoverageSample,
    },
    PerSample {
        states: WorkerArray,
        acquired_fraction: Option<WorkerArray>,
    },
}
impl Coverage {
    pub fn validate(&self, grid: &Grid) -> Result<()> {
        grid.validate()?;
        match self {
            Self::Constant { sample } => sample.validate(),
            Self::PerSample {
                states,
                acquired_fraction,
            } => {
                if states.dtype != WorkerArrayDtype::U8 {
                    return Err(fail("coverage state array must be u8"));
                }
                validate_layout(states, grid, true)?;
                if let Some(f) = acquired_fraction {
                    if f.dtype != WorkerArrayDtype::F32 {
                        return Err(fail("acquired-fraction array must be f32"));
                    }
                    validate_layout(f, grid, true)?;
                }
                Ok(())
            }
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScaleRequest {
    StoredLevel { id: String },
    PhysicalPitch { pitch_xyz: V, unit: LengthUnit },
}
impl ScaleRequest {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::StoredLevel { id } => nonempty(id),
            Self::PhysicalPitch { pitch_xyz, .. } => {
                if finite(pitch_xyz) && pitch_xyz.iter().all(|v| *v > 0.) {
                    Ok(())
                } else {
                    Err(fail("positive requested physical pitches required"))
                }
            }
        }
    }
    fn matches(&self, other: &Self) -> Result<bool> {
        Ok(match (self, other) {
            (Self::StoredLevel { id: a }, Self::StoredLevel { id: b }) => a == b,
            (
                Self::PhysicalPitch {
                    pitch_xyz: a,
                    unit: ua,
                },
                Self::PhysicalPitch {
                    pitch_xyz: b,
                    unit: ub,
                },
            ) => {
                let mut ok = true;
                for i in 0..3 {
                    ok &= near(ua.convert(a[i], *ub)?, b[i]);
                }
                ok
            }
            _ => false,
        })
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResamplingRecord {
    pub operator: String,
    pub recipe_revision: String,
}
impl ResamplingRecord {
    fn validate(&self) -> Result<()> {
        nonempty(&self.operator)?;
        nonempty(&self.recipe_revision)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedScale {
    pub request: ScaleRequest,
    pub stored_level_id: String,
    pub stored_grid: VolumeGrid,
    pub actual_grid: VolumeGrid,
    pub resampling: Option<ResamplingRecord>,
}
impl ResolvedScale {
    pub fn validate(&self) -> Result<()> {
        self.request.validate()?;
        nonempty(&self.stored_level_id)?;
        self.stored_grid.validate()?;
        self.actual_grid.validate()?;
        if self.stored_grid.space.id != self.actual_grid.space.id {
            return Err(fail("resolved scale coordinate-space mismatch"));
        }
        if let ScaleRequest::StoredLevel { id } = &self.request {
            if id != &self.stored_level_id || self.stored_grid != self.actual_grid {
                return Err(fail("stored level differs from explicit caller request"));
            }
        }
        if self.stored_grid != self.actual_grid && self.resampling.is_none() {
            return Err(fail(
                "changed resolved grid needs an explicit resampling record",
            ));
        }
        if let Some(r) = &self.resampling {
            r.validate()?;
        }
        if let ScaleRequest::PhysicalPitch { pitch_xyz, unit } = &self.request {
            for d in 0..3 {
                if !near(
                    self.actual_grid
                        .space
                        .unit
                        .convert(norm(self.actual_grid.steps_xyz[d]), *unit)?,
                    pitch_xyz[d],
                ) {
                    return Err(fail("actual resolved pitch differs from caller request"));
                }
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelView {
    pub name: String,
    /// Immutable normalization/channel/orientation/extent policy identifier, not a dataset ID.
    pub input_schema_revision: String,
    pub source: ImageSourceRevision,
    pub scale: ResolvedScale,
    pub grid: Grid,
    pub extraction: ResamplingRecord,
    pub coverage: Coverage,
}
impl ModelView {
    pub fn validate(&self) -> Result<()> {
        nonempty(&self.name)?;
        nonempty(&self.input_schema_revision)?;
        nonempty(&self.source.dataset_id)?;
        nonempty(&self.source.dataset_revision_id)?;
        if self.source.channel_indices.is_empty()
            || self
                .source
                .channel_indices
                .iter()
                .collect::<HashSet<_>>()
                .len()
                != self.source.channel_indices.len()
        {
            return Err(fail("explicit unique source channel indices required"));
        }
        self.scale.validate()?;
        self.grid.validate()?;
        if self.grid.space().id != self.scale.actual_grid.space.id {
            return Err(fail("view and resolved source coordinate spaces differ"));
        }
        self.extraction.validate()?;
        self.coverage.validate(&self.grid)
    }
}
/// Caller-selected arbitrary ORDERED named list. No scale/role defaults or heuristics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewSet {
    pub views: Vec<ModelView>,
}
impl ViewSet {
    pub fn validate(&self) -> Result<()> {
        let mut names = HashSet::new();
        for v in &self.views {
            v.validate()?;
            if self
                .views
                .first()
                .is_some_and(|a| a.grid.space().id != v.grid.space().id)
            {
                return Err(fail(
                    "views need a common physical coordinate-space identity",
                ));
            }
            if !names.insert(&v.name) {
                return Err(fail("duplicate view name"));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ViewSlot {
    pub spatial_kind: SpatialKind,
    pub name: String,
    pub input_schema_revision: String,
    pub scale_request: ScaleRequest,
    pub optional: bool,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainedMissingViews {
    pub training_revision: String,
    pub missing_mask_input: String,
    pub scale_aware_fusion_revision: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointViews {
    pub inputs: Vec<ViewSlot>,
    pub trained_missing_views: Option<TrainedMissingViews>,
}
impl CheckpointViews {
    pub fn validate(&self) -> Result<()> {
        if self.inputs.is_empty() {
            return Err(fail("checkpoint needs declared input slots"));
        }
        let mut names = HashSet::new();
        for v in &self.inputs {
            nonempty(&v.name)?;
            nonempty(&v.input_schema_revision)?;
            v.scale_request.validate()?;
            if !names.insert(&v.name) {
                return Err(fail("duplicate checkpoint input name"));
            }
            if v.optional && self.trained_missing_views.is_none() {
                return Err(fail("optional views require trained missing-mask and scale-aware-fusion declaration"));
            }
        }
        if let Some(m) = &self.trained_missing_views {
            nonempty(&m.training_revision)?;
            nonempty(&m.missing_mask_input)?;
            nonempty(&m.scale_aware_fusion_revision)?;
        }
        Ok(())
    }
    /// Return checkpoint-slot -> provided-view index. Never silently add, reorder or
    /// drop views. Optional inference subsets require checkpoint training metadata.
    pub fn bind(&self, set: &ViewSet) -> Result<Vec<Option<usize>>> {
        self.validate()?;
        set.validate()?;
        let mut next = 0;
        let mut bindings = vec![];
        for slot in &self.inputs {
            if next < set.views.len() && set.views[next].name == slot.name {
                let v = &set.views[next];
                if v.grid.kind() != slot.spatial_kind
                    || v.input_schema_revision != slot.input_schema_revision
                    || !v.scale.request.matches(&slot.scale_request)?
                {
                    return Err(fail(
                        "provided view differs from trained input schema/scale",
                    ));
                }
                bindings.push(Some(next));
                next += 1;
            } else if slot.optional {
                bindings.push(None);
            } else {
                return Err(fail("missing or reordered required checkpoint view"));
            }
        }
        if next != set.views.len() {
            return Err(fail("unexpected or reordered model view"));
        }
        Ok(bindings)
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OutputSemantics {
    Logits {
        classes: Vec<String>,
    },
    Probabilities {
        classes: Vec<String>,
        categorical: bool,
    },
    Scalar {
        unit: String,
        signed: bool,
    },
    VectorXyz {
        unit: String,
    },
    /// Six channels ordered [xx, xy, xz, yy, yz, zz], in physical XYZ.
    SymmetricTensorXyz {
        unit: String,
    },
}
impl OutputSemantics {
    pub fn channels(&self) -> Result<usize> {
        match self {
            Self::Logits { classes } | Self::Probabilities { classes, .. } => {
                if classes.is_empty()
                    || classes.iter().any(|v| v.trim().is_empty())
                    || classes.iter().collect::<HashSet<_>>().len() != classes.len()
                {
                    return Err(fail("unique named output classes required"));
                }
                Ok(classes.len())
            }
            Self::Scalar { unit, .. } => {
                nonempty(unit)?;
                Ok(1)
            }
            Self::VectorXyz { unit } => {
                nonempty(unit)?;
                Ok(3)
            }
            Self::SymmetricTensorXyz { unit } => {
                nonempty(unit)?;
                Ok(6)
            }
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputCore {
    pub domain: Grid,
    pub start: Vec<usize>,
    pub shape: Vec<usize>,
    pub semantics: OutputSemantics,
}
impl OutputCore {
    pub fn validate(&self) -> Result<()> {
        self.domain.validate()?;
        let n = self.domain.shape();
        if self.start.len() != n.len() || self.shape.len() != n.len() {
            return Err(fail("core rank mismatch"));
        }
        count(&self.shape)?;
        for (d, len) in n.iter().enumerate() {
            if self.start[d]
                .checked_add(self.shape[d])
                .is_none_or(|e| e > *len)
            {
                return Err(fail("output core outside domain or overflowing"));
            }
        }
        self.semantics.channels()?;
        Ok(())
    }
    pub fn grid(&self) -> Result<Grid> {
        self.validate()?;
        self.domain.remap(
            &self.shape,
            &vec![1; self.shape.len()],
            &self.start.iter().map(|v| *v as f64).collect::<Vec<_>>(),
        )
    }
    pub fn owns(&self, index: &[usize]) -> Result<bool> {
        self.validate()?;
        Ok(index.len() == self.start.len()
            && index
                .iter()
                .enumerate()
                .all(|(d, v)| *v >= self.start[d] && *v - self.start[d] < self.shape[d]))
    }
    pub fn validate_array(&self, array: &WorkerArray) -> Result<()> {
        let grid = self.grid()?;
        if validate_layout(array, &grid, false)? != self.semantics.channels()? {
            return Err(fail("output channels differ from declared field semantics"));
        }
        Ok(())
    }
}
