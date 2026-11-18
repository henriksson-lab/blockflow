# Conservative physical protection masks

Use `blockflow::ops::distance::protection` for a protection mask whose `true`
means **retain**. This is a geometric guard around a caller-selected body, not a
segmentation model or proof that the selected components are tissue.

Existing building blocks remain in use:

- `cleanup::append_remove_small_objects_phases` keeps **all** components at least
  the chosen size, with global seam merging. `Connectivity::FacesEdgesAndCorners`
  connects diagonal thin branches. There is no largest-component-only selection.
- `envelope::RollingBallEnvelope` and `rolling_ball_envelope` fill enclosed voids
  at radius zero. Positive radius can bridge narrow entrances or gaps while
  retaining the input. Open lumens with known exterior access are not filled by
  ordinary radius-zero hole filling.
- `distance::{distance_transform, append_to}` already provide exact separable
  Euclidean distance, including anisotropic physical sampling. Existing defaults
  retain SciPy parity; protection always explicitly uses `Unbounded::Infinite`,
  never phantom background seeds.

## APIs and memory

`protect_large_components(mask, acquired, BodyProtectionConfig)` is the resident
coarse-array composition: keep every sufficiently large 3D component, construct
an envelope, then grow protection. The config selects minimum component size,
connectivity, envelope radius and the growth config. Its result retains the
component mask, envelope, per-component sizes, body-present flag and complete
`ProtectionResult`. No erosion or thinning is applied.

`conservative_growth(protected, acquired, ProtectionConfig)` handles an already
chosen protection mask. It returns physical distance, final retain mask, seed and
unknown counts, and typed policy metadata. Resident operations allocate O(N)
whole-array intermediates; use them on explicitly budgeted coarse arrays.

`append_protection_distance_phases(plan, config, block)` produces a reusable F64
physical distance/bound field. `append_conservative_growth_phases(plan, config,
block, acquired_image_id)` appends the distance phases and a Bool retain output.
Both use existing whole-axis planning/sweep grids; each block cannot independently
pretend that no seed exists outside its halo. Extra acquisition arrays are explicit
Bool `ImageId` operands. The component/envelope phases likewise have existing
planned forms; the high-level convenience composition is resident only.

## Physical meaning

`ProtectionConfig::new_zyx` takes array pitches in **Z,Y,X** order.
`new_xyz` explicitly converts image metadata in **X,Y,Z** order. All spacing and
margin lengths must share the caller's unit. Returned metadata records both
orders, the norm and the distance guarantee.

`ProtectionNorm::Euclidean` reuses the exact Euclidean transform on voxel
centres. `WeightedL1EuclideanLowerBound` computes exact separable weighted L1 and
divides by sqrt(3): for any physical displacement, L1/sqrt(3) <= L2. Minimizing
over seed centres preserves that inequality. It is **not** an upper chamfer
approximation labelled as Euclidean distance. Its threshold can retain more
voxels; it cannot be used as an unbiased Euclidean distance estimate. Arithmetic
uses ordinary f64, not certified interval bounds. A recorded16-epsilon relative
guard rounds the L1 lower bound downward and the voxel-box subtraction upward,
so an equality such as L1/sqrt(3) at a diagonal margin is not lost to one-ulp
rounding. This remains an ordinary numerical guard, not an interval proof.

`ProtectionGeometry::WholeVoxelBoxes` subtracts the source and query cell
half-diagonals (one full cell diagonal for this shared grid), then clamps at zero.
The result is a **lower bound** to box-to-box separation, not exact box distance.
This accounts conservatively for coarse-grid voxel extent. `VoxelCenters` uses
no box correction. `ProtectionMargin` separately records local prediction-context
radius, segmentation uncertainty and later resampling uncertainty; these are
added in physical units. For example a 1.98mm local context can be combined with
caller-justified segmentation and interpolation radii. No specific CNN size or
biological scale is hardcoded in this library, and global whole-image context need
not be treated as local receptive-field radius.

The retain rule is distance <= total margin, with acquisition-unknown or
nonfinite distance always retained. A caller can zero only the complement.
Never directly threshold an empty-seed infinite field to decide what is safe to
zero: absent retained-body seeds fail closed, protecting the whole array.
No explicit blank-image deletion policy is provided by this conservative API.

## Acquisition and envelope boundaries

`acquired=false` is UNKNOWN, never known air. The high-level recipe excludes
unknown voxels from body-component evidence. During envelope construction they
block exterior rolling-ball access, so cropped/unknown faces do not invent an
exterior route into tissue. They are then removed from growth seeds and remain
unconditionally retained. If no large body exists, fail closed **before** the
envelope; unknown barriers cannot invent body evidence.

This can retain substantial uncertain background, including all of an enclosed
acquisition domain. That is the intended conservative behavior. Passing `None`
for acquisition explicitly treats the array as observed; callers must not use
that convenience to relabel genuinely missing/censored data. The distance is
ambient physical distance, not an obstacle-constrained geodesic.

## Verification and CPU benchmark

Release tests use independent anisotropic nearest-seed Euclidean/L1/voxel-box
oracles, explicit X/Y/Z conversion, invalid pitches, empty-body fail-closed masks,
unknown acquisition, whole-axis planned-versus-resident seam parity, two retained
large components including a diagonal thin branch, and open versus censored
lumen/envelope cases. These test the geometric guard, not tissue classification.

Run the small resident benchmark with:

```
cargo run --release -p blockflow --no-default-features --example protection_distance_cpu
```

It measures the same distance-plus-growth task for both norms on 64×96×128
anisotropic voxels, one warm-up and three timed repeats, reporting retained
counts as well as timings. Different counts are expected because the lower bound
over-retains. Actual measurements belong in the task's result report; the source
contains no presumed speedup. Existing operator cost hints reused for the new
linear pass are advisory, not a calibrated performance claim.

Measured on2026-11-18 with release Rust1.98.1, Intel Xeon Gold6138@2GHz,
OMP/OPENBLAS/RAYON threads1 (one warm-up, three repeats):

| Norm | Median time | Retained voxels |
|---|---:|---:|
| Exact Euclidean |51.929ms|503475|
| Weighted L1/sqrt(3) lower bound |35.503ms|593697|

Times were [51.454,51.929,65.925]ms and [34.824,35.503,36.371]ms,
respectively. The lower bound is about1.46× faster for this resident fixture but
retains about18% more voxels. Exact Euclidean is already inexpensive at this
scale; these measurements do not establish large-image I/O or GPU performance.
The planned exact path fuses square-root and voxel-box bound in one finish after
the existing three whole-axis sweeps, avoiding a redundant global F64 write.

Verification: seven new protection tests pass, including strict floating diagonal
equality; six existing rolling-ball envelope regressions pass. Final planned-path
fusion was rechecked with all seven protection tests, including seam parity.
