# Physical model-view contract

`blockflow::model_views` is a data and geometry contract for caller-selected
multipyramid inputs and physically located outputs. It serves both volumetric
models and 2.5D plane consumers. It does not implement a model, worker protocol,
resampler, tensor cache, scheduler, training loop, or dense inference backend.
Existing `sampling::SampleSource`, `WorkerArray`, `ImageSourceRevision`, and
`ops::plane_sample::PlaneGrid` remain the corresponding execution interfaces.

## Caller-selected inputs

A `ViewSet` contains an ordered, uniquely named list of arbitrary length. There
are no fixed fine/coarse roles, mandatory number of pyramid branches, or physical
scale defaults. Each `ModelView` binds source revision, channels and time, an
explicit scale request, a resolved source grid, an extraction recipe, a final
view grid, and coverage descriptors.

`ScaleRequest::StoredLevel` selects exactly the named level and its native grid;
it cannot silently change its pitch through a resampling record.
`PhysicalPitch` instead records the caller's requested physical pitches and the
actual resolved grid. A changed resolved grid requires an explicit resampling
operator and recipe revision. Selection does not prescribe the physical extent
of a view: final extraction may orient, crop or resample a separate arbitrary
view grid, with its own recipe recorded. No heuristic adds or drops scales.

A `CheckpointViews` schema binds the ordered names, input schema revisions,
spatial kinds (volume versus plane), and scale requests. It deliberately does
not bind a training dataset identity, so another correctly located source may
be inferred. Runtime omissions require declared optional slots and explicit
trained missing-mask and scale-aware fusion revisions. Without those declarations,
missing, added, reordered, or incompatible inputs produce validation errors.

## Coordinates and arrays

Integer indices denote sample centres. All physical vectors use XYZ, and a
coordinate-system identity plus an explicit calibrated SI length unit is
required. Voxel counts or uncalibrated pseudo-units are not accepted. Volume
basis columns give the physical displacement for one X, Y or Z index step.
Stable invertible affine grids may rotate, shear or reflect; these transformations
do not imply a mirror operation on source data. Plane column/row axes must be
orthogonal and the explicit normal perpendicular; either handedness is allowed.
All volume corners and all four plane corners are checked for finite extent.

`WorkerArray` layouts remain explicitly named: x/y/z for volumes, u/v for planes,
and optional channel and singleton batch axes. `LocatedArray` checks the
metadata against the grid. This does not read or verify payload bytes, hashes,
value ranges or statistical calibration. Consumers must validate these when
opening data. Existing plane sampling uses ZYX physical vectors and a centre
origin; `sampling_plane` performs that explicit bridge from first-sample XYZ.

The existing `sampling::SourceLayout` supports only positive diagonal origin and
spacing, not an arbitrary affine source. `source_sample_position` converts a
physical query into the source's units and leaves actual value sampling to the
existing sampler. Arbitrary orientation lives in the explicit view/grid map.
Neither API extrapolates a half voxel beyond acquired sample centres. Exact
integer centres snap using a shared estimate based on physical operand and
inverse-map magnitudes. `sampling::MAX_SAMPLE_INDEX_ROUNDOFF` (1e-6 voxel) is a
supported numerical precision policy, not a physical tolerance or proof that
other numerical representations could not resolve the coordinates. Queries
whose estimated arithmetic uncertainty exceeds that policy fail explicitly.

`Grid::locate` is a reference/planning coordinate API. It validates, prepares
inverse maps, and allocates coordinate vectors per query; it is not the intended
hot path for dense 2.5D gathering. A future backend should prepare affine maps
once and batch gathers, reusing existing sampling, mapped dependency and cache
facilities rather than introducing a competing value interpolator.

## Features, coverage and outputs

`FeatureGrid` derives output shape, stride and first-centre offset from explicit
kernel, dilation, stride and asymmetric padding. Offsets are not assumed to be
zero or to coincide with source voxels. Layers can chain through the resulting
physical grid. `locate` returns interpolation coordinates and inward cells at
upper boundaries; it does not evaluate feature values.

Coverage distinguishes acquired observations, outside-acquisition support,
unexported regions, and unknown data. Acquired numerical zero remains an
observation. `CoverageSample` checks a supplied scalar fraction. Per-sample
`Coverage::validate` validates only array descriptors and layout: it cannot prove
payload status bytes, fractions, hashes or consistency without reading them.
Consumers must preserve those distinctions instead of filling unknowns as dark.

`OutputCore` is an explicitly owned half-open subregion of a physical output
lattice, with shape/bounds/overflow and channel validation. It can describe named
logits or probabilities, signed or unsigned scalars, XYZ vectors, or symmetric
XYZ tensors. Tensor channels are ordered **xx, xy, xz, yy, yz, zz**. Semantics
describe the output; they do not certify probability calibration, payload values,
physical validity, or task-specific constraints.

## Validation

`cargo test --release --locked -p blockflow --test model_views` exercises
anisotropic nonzero-origin and reflected frames, unit conversion, source-sampler
value bridging, upper-centre roundoff, meaningful outside points, orthogonal
planes and XYZ/ZYX conversion, feature stride/padding/dilation, coverage states,
caller-selected lists and checkpoint compatibility, and output ownership.
`cargo test --release --locked -p blockflow --test sampling` checks existing
sampler policies, budgets and value/gradient behavior alongside the shared
roundoff fix. No worker ABI or GPU dependency changes are included.

## Bounded materialization

`model_view_sampling::materialize` samples one explicitly selected channel and
 time point through the existing `SampleSource`/`sample_points` path. Callers
assemble multiple declared channels by looping selections. `SelectedSource`
asserts dataset revision, channel, time, stored level and coordinate units;
identities are checked against the view, not independently discovered from a
`SampleSource`, whose interface exposes only calibrated layout and pixels.

This first primitive requires a genuine selected stored grid: `actual_grid`
must equal `stored_grid`. A physical-pitch request is supported when it resolves
to that same genuine grid. A changed resolved grid fails explicitly until an
actual resampled-source adapter exists. It does not replace two resamplings with
one. Final `ModelView.grid` centres may be oblique, reflected, planar or cropped;
they are sampled directly using an explicit `linear` extraction record.

`FullAcquisition` declares a rectangular acquisition cell domain.
`ExportedCrop` instead proves an integer crop of that full selected level, with
unchanged calibration. Coverage distinguishes outside those half-open acquisition
cells, inside cells but unsupported centre interpolation, unexported crop
context, source-masked unknown values, and acquired values (including zero).
Invalid values are NaN with explicit statuses. Per-view coverage descriptors are
not opened or used to override source validity; the result records
`declared_view_coverage_consumed=false`. This is not a physical tissue mask.

An optional `ViewRegion` owns a bounded output core. The memory budget includes
owned output values/statuses, batch coordinates/results, and existing sampler
workspace including declared source cache/decoder scratch. Small descriptors,
allocator overhead, and unrelated caller memory are excluded. Chunk-read and
decoded-byte limits apply cumulatively across batches. No partial output is
returned after an IO or budget error. Changing batch size preserves values and
coverage but may change source read counts; no extra cache is introduced.

Run `cargo test --release --locked -p blockflow --test model_view_sampling` for
analytic ramp, physical alignment, coverage and cumulative-budget regressions.
