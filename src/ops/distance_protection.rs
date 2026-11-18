//! Conservative, physically calibrated growth of an already selected protection mask.
//!
//! The input's `true` voxels are protected seeds (opposite the ordinary EDT mask
//! polarity). Keep ALL upstream large components before this operation. This
//! module does not erode, thin, select one component, infer tissue, or fill gaps.
//! Use `cleanup` and `envelope` for those independent decisions.
use super::{distance_transform, seed, sweep_grid, DistanceParams, DistanceSweepOp, Unbounded};
use crate::ops::voxelwise::{VoxelwiseMaskOp, WidenOp};
use crate::{
    assemble::{ImageId, Phase, PlanBuilder},
    dtype::Dtype,
    error::{ensure, Result},
    geometry::BlockGrid,
    op::{Anchor, BlockOp, Chain, SourceInput, SourceInputs},
    reach::Reach,
    voxels::Voxels,
};
use ndarray::{Array3, ArrayView3};
use serde::{Deserialize, Serialize};

/// What the numerical field measures BEFORE optional voxel-box correction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtectionNorm {
    /// Existing exact separable EDT (ordinary f64 rounding), physical L2.
    Euclidean,
    /// Exact weighted L1 divided by sqrt(3). LOWER bound to L2, not a chamfer
    /// approximation to L2. Thresholding it conservatively over-retains.
    WeightedL1EuclideanLowerBound,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtectionGeometry {
    VoxelCenters,
    /// Minimum separation between occupied source/query voxel BOXES. We subtract
    /// both half-diagonals from centre distance, giving a conservative LOWER
    /// bound, not exact box distance. Grid pitches apply to both boxes.
    WholeVoxelBoxes,
}
/// Caller-selected physical radii, in the same unit as voxel spacing.
/// Local prediction context need not be the entire global network receptive field.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProtectionMargin {
    pub local_context_radius: f64,
    pub segmentation_uncertainty_radius: f64,
    pub resampling_uncertainty_radius: f64,
}
impl ProtectionMargin {
    pub fn total(self) -> Result<f64> {
        let values = [
            self.local_context_radius,
            self.segmentation_uncertainty_radius,
            self.resampling_uncertainty_radius,
        ];
        ensure!(
            values.iter().all(|v| v.is_finite() && *v >= 0.),
            "protection: margin radii must be finite and nonnegative"
        );
        let sum = values.iter().sum::<f64>();
        ensure!(sum.is_finite(), "protection: margin sum overflow");
        Ok(sum)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ProtectionConfig {
    sampling_zyx: [f64; 3],
    norm: ProtectionNorm,
    geometry: ProtectionGeometry,
    margin: ProtectionMargin,
}
#[derive(Clone, Debug, Serialize)]
pub struct ProtectionMetadata {
    pub array_axis_order: &'static str,
    pub spacing_zyx: [f64; 3],
    pub spacing_xyz: [f64; 3],
    pub norm: ProtectionNorm,
    pub geometry: ProtectionGeometry,
    pub distance_guarantee: &'static str,
    pub voxel_box_distance_subtraction: f64,
    pub conservative_roundoff_relative_guard: f64,
    pub margin: ProtectionMargin,
    pub total_margin: f64,
    pub no_seed_policy: &'static str,
    pub acquisition_policy: &'static str,
    pub threshold_rule: &'static str,
}
impl ProtectionConfig {
    /// ndarray arrays and Blockflow volumes use Z,Y,X order.
    pub fn new_zyx(
        sampling_zyx: [f64; 3],
        norm: ProtectionNorm,
        geometry: ProtectionGeometry,
        margin: ProtectionMargin,
    ) -> Result<Self> {
        let c = Self {
            sampling_zyx,
            norm,
            geometry,
            margin,
        };
        c.validate()?;
        Ok(c)
    }
    /// Explicit conversion for image metadata whose spacing is X,Y,Z.
    pub fn new_xyz(
        spacing_xyz: [f64; 3],
        norm: ProtectionNorm,
        geometry: ProtectionGeometry,
        margin: ProtectionMargin,
    ) -> Result<Self> {
        Self::new_zyx(
            [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]],
            norm,
            geometry,
            margin,
        )
    }
    pub fn sampling_zyx(self) -> [f64; 3] {
        self.sampling_zyx
    }
    pub fn norm(self) -> ProtectionNorm {
        self.norm
    }
    fn validate(self) -> Result<()> {
        ensure!(
            self.sampling_zyx
                .iter()
                .all(|v| v.is_finite() && *v > 0. && (*v * *v).is_finite() && *v * *v > 0.),
            "protection: spacing and squared spacing must be finite and positive"
        );
        self.margin.total()?;
        Ok(())
    }
    fn box_subtraction(self) -> f64 {
        match self.geometry {
            ProtectionGeometry::VoxelCenters => 0.,
            ProtectionGeometry::WholeVoxelBoxes => {
                self.sampling_zyx[0]
                    .hypot(self.sampling_zyx[1])
                    .hypot(self.sampling_zyx[2])
                    * (1. + 16. * f64::EPSILON)
            }
        }
    }
    pub fn metadata(self, has_acquisition_mask: bool) -> ProtectionMetadata {
        ProtectionMetadata{array_axis_order:"ZYX",spacing_zyx:self.sampling_zyx,spacing_xyz:[self.sampling_zyx[2],self.sampling_zyx[1],self.sampling_zyx[0]],norm:self.norm,geometry:self.geometry,distance_guarantee:if self.norm==ProtectionNorm::Euclidean&&self.geometry==ProtectionGeometry::VoxelCenters{"exact Euclidean centre distance, up to f64 arithmetic"}else{"lower bound to stated Euclidean geometry, up to f64 arithmetic; may over-retain"},voxel_box_distance_subtraction:self.box_subtraction(),conservative_roundoff_relative_guard:if self.norm==ProtectionNorm::WeightedL1EuclideanLowerBound||self.geometry==ProtectionGeometry::WholeVoxelBoxes{16.*f64::EPSILON}else{0.},margin:self.margin,total_margin:self.margin.total().expect("validated config"),no_seed_policy:"infinite/undefined distance retains voxel; absent seeds therefore retain ALL (zeroable mask empty)",acquisition_policy:if has_acquisition_mask{"false acquisition is UNKNOWN and always retained; unknown is not an artificial distance seed; distance is ambient, not geodesic"}else{"caller explicitly supplies no acquisition mask: all array voxels treated as acquired; outside-array data never invented"},threshold_rule:"retain if unknown OR nonfinite distance OR distance <= total margin; zeroable is only the complement"}
    }
    fn finish_distance(self, raw: f64) -> f64 {
        if !raw.is_finite() {
            return raw;
        }
        let d = match self.norm {
            ProtectionNorm::Euclidean => raw,
            ProtectionNorm::WeightedL1EuclideanLowerBound => {
                raw / 3f64.sqrt() * (1. - 16. * f64::EPSILON)
            }
        };
        (d - self.box_subtraction()).max(0.)
    }
}

/// O(N) weighted Manhattan min-plus passes; no stencil/chamfer approximation.
/// Source coordinates are tracked within each lane to avoid repeated additions
/// of pitch along long lanes. Axis scaling is physical, not voxel count.
pub fn sweep_weighted_l1(data: &mut Array3<f64>, axis: usize, pitch: f64) -> Result<()> {
    ensure!(
        axis < 3 && pitch.is_finite() && pitch > 0.,
        "protection: invalid L1 sweep axis/pitch"
    );
    for mut lane in data.lanes_mut(ndarray::Axis(axis)) {
        let n = lane.len();
        let (mut root, mut base) = (0usize, f64::INFINITY);
        for i in 0..n {
            let propagated = base + pitch * (i - root) as f64;
            if lane[i] <= propagated {
                root = i;
                base = lane[i]
            } else {
                lane[i] = propagated;
            }
        }
        let (mut root, mut base) = (n.saturating_sub(1), f64::INFINITY);
        for i in (0..n).rev() {
            let propagated = base + pitch * (root - i) as f64;
            if lane[i] <= propagated {
                root = i;
                base = lane[i]
            } else {
                lane[i] = propagated;
            }
        }
    }
    Ok(())
}

pub struct ProtectionResult {
    /// Centre distance or conservative voxel-box distance LOWER bound, as metadata states.
    pub distance: Array3<f64>,
    /// `true` means retain. A missing body does not make a blank/delete-all image.
    pub retain: Array3<bool>,
    pub metadata: ProtectionMetadata,
    pub protected_seed_count: usize,
    pub unknown_acquisition_count: usize,
}
/// Resident coarse-array helper. O(N) whole-array intermediates. Use the planned
/// helper for large volumes. Acquisition unknown is explicit and never zeroable.
pub fn conservative_growth(
    protected: ArrayView3<'_, bool>,
    acquired: Option<ArrayView3<'_, bool>>,
    config: ProtectionConfig,
) -> Result<ProtectionResult> {
    config.validate()?;
    if let Some(a) = acquired {
        ensure!(
            a.shape() == protected.shape(),
            "protection: acquisition shape mismatch"
        );
    }
    let mask = protected.mapv(|p| !p);
    let raw = match config.norm {
        ProtectionNorm::Euclidean => distance_transform(
            mask.view(),
            &DistanceParams::default()
                .with_sampling(config.sampling_zyx)
                .with_unbounded(Unbounded::Infinite),
        )?,
        ProtectionNorm::WeightedL1EuclideanLowerBound => {
            let mut d = seed(mask.view());
            for axis in 0..3 {
                sweep_weighted_l1(&mut d, axis, config.sampling_zyx[axis])?;
            }
            d
        }
    };
    let distance = raw.mapv(|v| config.finish_distance(v));
    let radius = config.margin.total()?;
    let retain = Array3::from_shape_fn(distance.raw_dim(), |i| {
        acquired.is_some_and(|a| !a[i]) || !distance[i].is_finite() || distance[i] <= radius
    });
    Ok(ProtectionResult {
        distance,
        retain,
        metadata: config.metadata(acquired.is_some()),
        protected_seed_count: protected.iter().filter(|&&p| p).count(),
        unknown_acquisition_count: acquired.map_or(0, |a| a.iter().filter(|&&v| !v).count()),
    })
}

/// Whole-axis L1 pass reuses the existing distance sweep's reach/type contract.
#[derive(Clone, Copy, Debug)]
struct WeightedL1SweepOp {
    base: DistanceSweepOp,
    pitch: f64,
}
impl BlockOp for WeightedL1SweepOp {
    fn name(&self) -> &'static str {
        "protection-weighted-l1-sweep"
    }
    fn reach(&self, axis: usize, len: usize) -> usize {
        self.base.reach(axis, len)
    }
    fn reach_spec(&self, volume: [usize; 3]) -> Reach {
        self.base.reach_spec(volume)
    }
    fn accepts(&self, dtype: Dtype) -> bool {
        self.base.accepts(dtype)
    }
    fn produces(&self, _: Dtype) -> Dtype {
        Dtype::F64
    }
    fn cost_per_voxel(&self) -> f64 {
        self.base.cost_per_voxel()
    }
    fn apply(&self, input: &Voxels, out: &mut Voxels, at: &Anchor) -> Result<()> {
        ensure!(
            at.offset[self.base.axis] == 0
                && input.shape()[self.base.axis] == at.volume[self.base.axis],
            "protection: L1 sweep requires whole axis"
        );
        let mut d = if self.base.seeds {
            seed(input.view::<bool>()?)
        } else {
            input.view::<f64>()?.to_owned()
        };
        sweep_weighted_l1(&mut d, self.base.axis, self.pitch)?;
        out.view_mut::<f64>()?.assign(&d);
        Ok(())
    }
}
#[derive(Clone, Copy, Debug)]
struct ProtectionFinishOp {
    config: ProtectionConfig,
    acquired: Option<ImageId>,
}
impl BlockOp for ProtectionFinishOp {
    fn name(&self) -> &'static str {
        "conservative-protection-growth"
    }
    fn reach(&self, _: usize, _: usize) -> usize {
        0
    }
    fn accepts(&self, dtype: Dtype) -> bool {
        dtype == Dtype::F64
    }
    fn produces(&self, _: Dtype) -> Dtype {
        Dtype::Bool
    }
    fn source_inputs(&self, _: [usize; 3]) -> Vec<SourceInput> {
        self.acquired
            .into_iter()
            .map(|i| SourceInput::voxelwise(i).holding(Dtype::Bool))
            .collect()
    }
    fn apply(&self, input: &Voxels, out: &mut Voxels, _: &Anchor) -> Result<()> {
        ensure!(
            self.acquired.is_none(),
            "protection: declared acquisition must be supplied"
        );
        self.paint(input, None, out)
    }
    fn apply_with(
        &self,
        input: &Voxels,
        sources: SourceInputs<'_>,
        out: &mut Voxels,
        _: &Anchor,
    ) -> Result<()> {
        let a = self
            .acquired
            .map(|i| sources.get(i)?.view::<bool>())
            .transpose()?;
        self.paint(input, a, out)
    }
}
impl ProtectionFinishOp {
    fn paint(
        &self,
        input: &Voxels,
        acquired: Option<ArrayView3<'_, bool>>,
        out: &mut Voxels,
    ) -> Result<()> {
        let raw = input.view::<f64>()?;
        let mut target = out.view_mut::<bool>()?;
        ensure!(
            raw.shape() == target.shape() && acquired.is_none_or(|a| a.shape() == raw.shape()),
            "protection: finish shapes mismatch"
        );
        let radius = self.config.margin.total()?;
        for (i, v) in target.indexed_iter_mut() {
            let d = raw[i];
            *v = acquired.is_some_and(|a| !a[i]) || !d.is_finite() || d <= radius;
        }
        Ok(())
    }
}
/// Append seed-polarity conversion, existing global EDT or global weighted-L1
/// passes, then growth. No whole-volume pooling or block-local distance error.
/// Missing seed distance is Infinite, never PhantomOrigin. Input Bool, output
/// physical F64 exact-centre distance or explicitly selected lower bound.
/// Use the growth helper to obtain fail-closed retention rather than blindly
/// thresholding an infinite empty-seed field.
pub fn append_protection_distance_phases(
    plan: &mut PlanBuilder,
    config: ProtectionConfig,
    block: usize,
) -> Result<Phase> {
    config.validate()?;
    ensure!(
        plan.reads() == Dtype::Bool && block > 0,
        "protection: Bool input and positive block required"
    );
    plan.pixels(Chain::sequence(vec![
        Chain::op(WidenOp::new("protection seed widen")),
        Chain::op(VoxelwiseMaskOp::new("protection seed complement", |v| {
            v == 0.
        })),
    ]))?;
    let volume = plan.grid().volume();
    for axis in 0..3 {
        plan.regrid(sweep_grid(volume, axis, block)?);
        let base = DistanceSweepOp::along(axis, config.sampling_zyx[axis], axis == 0)?;
        match config.norm {
            ProtectionNorm::Euclidean => {
                plan.pixels(Chain::op(base))?;
            }
            ProtectionNorm::WeightedL1EuclideanLowerBound => {
                plan.pixels(Chain::op(WeightedL1SweepOp {
                    base,
                    pitch: config.sampling_zyx[axis],
                }))?;
            }
        }
    }
    plan.regrid(BlockGrid::new(volume, [block; 3])?);
    plan.pixels(Chain::op(ProtectionDistanceFinishOp { config }))
}

#[derive(Clone, Copy, Debug)]
struct ProtectionDistanceFinishOp {
    config: ProtectionConfig,
}
impl BlockOp for ProtectionDistanceFinishOp {
    fn name(&self) -> &'static str {
        "protection-distance-bound"
    }
    fn reach(&self, _: usize, _: usize) -> usize {
        0
    }
    fn accepts(&self, dtype: Dtype) -> bool {
        dtype == Dtype::F64
    }
    fn produces(&self, _: Dtype) -> Dtype {
        Dtype::F64
    }
    fn apply(&self, input: &Voxels, out: &mut Voxels, _: &Anchor) -> Result<()> {
        let a = input.view::<f64>()?;
        let mut b = out.view_mut::<f64>()?;
        ensure!(
            a.shape() == b.shape(),
            "protection: distance finish shape mismatch"
        );
        for (i, v) in b.indexed_iter_mut() {
            // Euclidean sweeps emit squared distance; fuse sqrt and the box
            // bound here instead of writing another whole-volume intermediate.
            let raw = if self.config.norm == ProtectionNorm::Euclidean {
                a[i].sqrt()
            } else {
                a[i]
            };
            *v = self.config.finish_distance(raw);
        }
        Ok(())
    }
}
/// Global distance followed by fail-closed growth. Unknown acquisition always
/// retained. Input/output Bool; intermediate distance field is separately reusable.
pub fn append_conservative_growth_phases(
    plan: &mut PlanBuilder,
    config: ProtectionConfig,
    block: usize,
    acquired: Option<ImageId>,
) -> Result<(Phase, ProtectionMetadata)> {
    append_protection_distance_phases(plan, config, block)?;
    let phase = plan.pixels(Chain::op(ProtectionFinishOp { config, acquired }))?;
    Ok((phase, config.metadata(acquired.is_some())))
}

/// Generic resident coarse-mask recipe. Thresholding itself remains the caller's
/// decision. All large 3-D components survive, including their thin branches.
#[derive(Clone, Copy, Debug)]
pub struct BodyProtectionConfig {
    pub minimum_component_voxels: u64,
    pub foreground_connectivity: crate::ops::components::Connectivity,
    pub envelope: crate::ops::envelope::RollingBallEnvelope,
    pub growth: ProtectionConfig,
}
pub struct BodyProtectionResult {
    /// Known/acquired foreground after retaining ALL sufficiently large components.
    pub retained_components: Array3<bool>,
    /// Known portion of conservative envelope; unknown is not a fabricated seed.
    pub envelope: Array3<bool>,
    pub protection: ProtectionResult,
    pub retained_component_sizes: Vec<u64>,
    pub body_seed_present: bool,
    pub envelope_policy: &'static str,
}
/// No erosion or thinning. Acquisition-unknown voxels act as barriers to exterior
/// rolling-ball access, NOT known air. They are removed from distance seeds and
/// always retained in the final result. If no large body survives, skip envelope
/// construction and fail closed; unknown barriers cannot invent a body.
/// Radius zero fills enclosed holes, not an open lumen with known exterior access.
/// A positive rolling-ball radius can fill/bridge narrow entrances, or the later
/// physical margin can protect their interior. This is not tissue ground truth.
pub fn protect_large_components(
    mask: ArrayView3<'_, bool>,
    acquired: Option<ArrayView3<'_, bool>>,
    config: BodyProtectionConfig,
) -> Result<BodyProtectionResult> {
    config.growth.validate()?;
    ensure!(
        config.minimum_component_voxels > 0,
        "protection: component threshold must be positive"
    );
    ensure!(
        config.envelope.sampling() == config.growth.sampling_zyx(),
        "protection: envelope/growth spacing must match"
    );
    if let Some(a) = acquired {
        ensure!(
            a.shape() == mask.shape(),
            "protection: acquisition shape mismatch"
        );
    }
    let observed =
        Array3::from_shape_fn(mask.raw_dim(), |i| mask[i] && acquired.is_none_or(|a| a[i]));
    let mut retained = Array3::from_elem(mask.raw_dim(), false);
    crate::ops::cleanup::remove_small_objects_into(
        observed.view(),
        config.foreground_connectivity,
        config.minimum_component_voxels,
        retained.view_mut(),
    )?;
    let moments =
        crate::ops::detect::region_moments_with(retained.view(), config.foreground_connectivity)?;
    let mut sizes: Vec<u64> = moments.iter().map(|m| m.count).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let body_seed_present = !sizes.is_empty();
    let envelope = if body_seed_present {
        let barriers = Array3::from_shape_fn(mask.raw_dim(), |i| {
            retained[i] || acquired.is_some_and(|a| !a[i])
        });
        let filled = crate::ops::envelope::rolling_ball_envelope(barriers.view(), config.envelope)?;
        Array3::from_shape_fn(mask.raw_dim(), |i| {
            filled[i] && acquired.is_none_or(|a| a[i])
        })
    } else {
        Array3::from_elem(mask.raw_dim(), false)
    };
    let protection = conservative_growth(envelope.view(), acquired, config.growth)?;
    Ok(BodyProtectionResult{retained_components:retained,envelope,protection,retained_component_sizes:sizes,body_seed_present,envelope_policy:"unknown blocks exterior accessibility, never treated as known air or artificial distance seed; empty retained-body fails closed before envelope; all large components kept; no erosion/thinning"})
}
