//! Out-of-core nearest-neighbour pyramids for stored label images.
//!
//! Label IDs cannot be averaged. Each level is therefore sampled with nearest
//! interpolation from the preceding level and written through the normal
//! planner, executor, and Zarr environment. This is separate from
//! [`crate::zarr_env::ZarrEnvironment::build_multiscale`], whose numeric levels
//! use averaging and whose level-0 input is resident.
//!
//! # Where a coarse voxel samples
//!
//! A label level is published with its image level's coordinate
//! transformations, so coarse voxel `o` must hold the label found at the
//! physical position those transforms give it. With per-axis `scale` `s` and
//! `translation` `t`, that is source position `x(o) = (t_k + s_k * o -
//! t_{k-1}) / s_{k-1}` in the level below, and the voxel read is the one
//! nearest `x(o)`, ties going down, clamped to the level below.
//! [`build_label_pyramid_for_levels`] takes the transforms from the levels it
//! is given. For an image pyramid written by
//! [`crate::intensity_pyramid`] (factor `f`, extent `ceil(n / f)`, translation
//! moved by `(f - 1) / 2` previous voxels) that is `in[o * f + (f - 1) / 2]`
//! (integer division), clamped on the last voxel of an odd extent.
//!
//! The shape-only entry points ([`build_nearest_label_pyramid`],
//! [`build_nearest_label_pyramid_with_blocks`], [`downsample_label_plane`]) have
//! no transforms, so they assume that convention and infer the integer factor
//! from the two extents: `n / out` when it divides or when `floor(n / f) == out`,
//! else `ceil(n / out)` when `ceil(n / f) == out`; extents that no integer
//! factor relates fall back to the centred map `x(o) = (o + 0.5) * n / out -
//! 0.5`. A caller holding the image's levels should pass them instead.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::decomposition::{Constraints, Decomposition, PhaseDecomposition};
use crate::fragment::PhaseWork;
use crate::geometry::BlockGrid;
use crate::ome_zarr::OmeVolumeLevel;
use crate::op::{Anchor, BlockOp, Chain, Geometry, InputMap, Placement};
use crate::reach::{Reach, Space};
use crate::region::Region;
use crate::strategy::{execute, predicted_phase_prices, Hints, Workflow};
use crate::voxels::Voxels;
use crate::zarr_env::ZarrEnvironment;
use crate::{AttachedImage, Dtype, Error, Result};
use serde_json::{json, Value as Json};

static METADATA_TEMP: AtomicU64 = AtomicU64::new(0);

/// Build levels `1..` beside an existing `label_root/0` Zarr label array.
///
/// `level_shapes` includes level 0. A completed destination is retained, so an
/// interrupted pyramid build can resume at the first missing level. Every new
/// level reads its immediate predecessor; no downsample rereads level 0.
pub fn build_nearest_label_pyramid(
    label_root: &Path,
    work: &Path,
    level_shapes: &[[usize; 3]],
    block_candidates: &[usize],
    workers: usize,
) -> Result<()> {
    let candidates = block_candidates
        .iter()
        .map(|&edge| [edge, edge, edge])
        .collect::<Vec<_>>();
    build_nearest_label_pyramid_with_blocks(label_root, work, level_shapes, &candidates, workers)
}

/// [`build_nearest_label_pyramid`] with independent `[z, y, x]` block shapes.
/// Volumetric model outputs normally need a much shallower z block than their
/// y/x edge, so forcing one scalar edge can exceed memory by orders of
/// magnitude.
///
/// The levels carry no transforms, so each coarse voxel's position is inferred
/// from the two extents (see the module docs). Prefer
/// [`build_label_pyramid_for_levels`] when the image's levels are at hand.
pub fn build_nearest_label_pyramid_with_blocks(
    label_root: &Path,
    work: &Path,
    level_shapes: &[[usize; 3]],
    block_candidates: &[[usize; 3]],
    workers: usize,
) -> Result<()> {
    build_levels(
        label_root,
        work,
        level_shapes,
        block_candidates,
        workers,
        |_, input, output| LevelSampling::from_shapes(input, output),
    )
}

/// Build levels `1..` beside `label_root/0` for an image whose levels are
/// `levels` (shapes and coordinate transformations, as
/// [`crate::ome_zarr::OmeVolumePyramid::levels`] gives them).
///
/// Each coarse voxel samples the position its level's transforms declare,
/// relative to the level below, so the pyramid agrees with the metadata
/// [`crate::ome_zarr::write_label_metadata`] writes from the same levels,
/// whatever the factor and on odd extents. A pair of levels without a usable
/// `scale` falls back to the shape rule of
/// [`build_nearest_label_pyramid_with_blocks`].
pub fn build_label_pyramid_for_levels(
    label_root: &Path,
    work: &Path,
    levels: &[OmeVolumeLevel],
    block_candidates: &[[usize; 3]],
    workers: usize,
) -> Result<()> {
    let shapes = levels.iter().map(|level| level.shape).collect::<Vec<_>>();
    build_levels(
        label_root,
        work,
        &shapes,
        block_candidates,
        workers,
        |index, input, output| sampling_between(&levels[index - 1], &levels[index], input, output),
    )
}

/// How level `coarser` samples level `finer`: by their transforms, or by the
/// shape rule when either has no usable `scale`.
fn sampling_between(
    finer: &OmeVolumeLevel,
    coarser: &OmeVolumeLevel,
    input: [usize; 3],
    output: [usize; 3],
) -> Result<LevelSampling> {
    match (
        level_transform(&finer.coordinate_transformations),
        level_transform(&coarser.coordinate_transformations),
    ) {
        (Some(finer), Some(coarser)) => {
            LevelSampling::from_transforms(input, output, finer, coarser)
        }
        _ => LevelSampling::from_shapes(input, output),
    }
}

/// For every level of `levels`, per axis, the level-0 index each voxel holds
/// once [`build_label_pyramid_for_levels`] has built the pyramid: the level
/// samplings composed down to level 0. Writers that paint coarse levels
/// directly use this to agree voxel for voxel with a rebuilt pyramid.
pub(crate) fn level_zero_sources(levels: &[OmeVolumeLevel]) -> Result<Vec<[Vec<usize>; 3]>> {
    let mut maps: Vec<[Vec<usize>; 3]> = Vec::with_capacity(levels.len());
    for (index, level) in levels.iter().enumerate() {
        if index == 0 {
            maps.push(level.shape.map(|extent| (0..extent).collect()));
            continue;
        }
        let below = &levels[index - 1];
        let sampling = sampling_between(below, level, below.shape, level.shape)?;
        let previous = &maps[index - 1];
        let map: [Vec<usize>; 3] = std::array::from_fn(|axis| {
            (0..level.shape[axis])
                .map(|o| previous[axis][sampling.index(axis, o)])
                .collect()
        });
        maps.push(map);
    }
    Ok(maps)
}

fn build_levels(
    label_root: &Path,
    work: &Path,
    level_shapes: &[[usize; 3]],
    block_candidates: &[[usize; 3]],
    workers: usize,
    sampling: impl Fn(usize, [usize; 3], [usize; 3]) -> Result<LevelSampling>,
) -> Result<()> {
    if level_shapes.is_empty() {
        return Err(Error::invalid("a label pyramid needs level 0"));
    }
    if block_candidates.is_empty()
        || block_candidates
            .iter()
            .any(|candidate| candidate.contains(&0))
    {
        return Err(Error::invalid(
            "label-pyramid block candidates must be positive",
        ));
    }

    let concurrency = workers.max(1);
    for (index, &output_shape) in level_shapes.iter().enumerate().skip(1) {
        let destination = label_root.join(index.to_string());
        if destination.is_dir() {
            continue;
        }

        let input = AttachedImage::at(label_root.join((index - 1).to_string()));
        let (_, input_shape) = input.metadata()?;
        let sampling = sampling(index, input_shape, output_shape)?;
        let chain = Chain::op(LabelLevelOp::new(sampling));
        let workflow = Workflow::new(chain, input_shape, Dtype::U64);
        let constraints = Constraints {
            expected_concurrency: concurrency,
            block_candidates: block_candidates.iter().map(|block| block[1]).collect(),
            split_axes: if output_shape[0] == 1 {
                vec![1, 2]
            } else {
                vec![0, 1, 2]
            },
            ..Constraints::default()
        };
        let mut decomposition =
            planned_resample(&workflow, &sampling, &constraints, block_candidates)?;
        // Labels are mostly background: stored with 0 as fill, a level writes
        // only chunks that hold an object, and a block of the level below whose
        // chunks are all absent is skipped unread.
        for phase in &mut decomposition.phases {
            phase.background = Some(crate::decomposition::Background(0.0));
        }
        let level_work = work.join(format!("pyramid-{index}"));
        let env = ZarrEnvironment::attach(&level_work, &[input])?;
        execute(
            "label pyramid",
            &workflow,
            &decomposition,
            &Hints {
                concurrency,
                ..Hints::default()
            },
            &env,
        )?;
        move_path(&level_work.join("level1"), &destination)?;
    }
    Ok(())
}

/// Per-axis `scale` and `translation` of one level, composed in order, from
/// projected `[z, y, x]` coordinate transformations. `None` without a scale.
fn level_transform(transforms: &Json) -> Option<([f64; 3], [f64; 3])> {
    let mut scale = [1.0; 3];
    let mut translation = [0.0; 3];
    let mut scaled = false;
    for transform in transforms.as_array()? {
        let values = |key: &str| -> Option<[f64; 3]> {
            let values = transform.get(key)?.as_array()?;
            if values.len() != 3 {
                return None;
            }
            let mut out = [0.0; 3];
            for (slot, value) in out.iter_mut().zip(values) {
                *slot = value.as_f64().filter(|v| v.is_finite())?;
            }
            Some(out)
        };
        match transform.get("type").and_then(Json::as_str) {
            Some("scale") => {
                let factor = values("scale")?;
                for axis in 0..3 {
                    scale[axis] *= factor[axis];
                    translation[axis] *= factor[axis];
                }
                scaled = true;
            }
            Some("translation") => {
                let shift = values("translation")?;
                for axis in 0..3 {
                    translation[axis] += shift[axis];
                }
            }
            _ => {}
        }
    }
    scaled.then_some((scale, translation))
}

/// Where each voxel of one label level samples the level below it: per axis,
/// source position `offset + step * o`, read at the nearest voxel with ties
/// going down and clamped to the input. See the module docs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LevelSampling {
    input: [usize; 3],
    output: [usize; 3],
    offset: [f64; 3],
    step: [f64; 3],
}

impl LevelSampling {
    /// The convention of [`crate::intensity_pyramid`], with the integer factor
    /// inferred from the extents.
    fn from_shapes(input: [usize; 3], output: [usize; 3]) -> Result<Self> {
        let mut offset = [0.0; 3];
        let mut step = [1.0; 3];
        for axis in 0..3 {
            let (n, out) = (input[axis], output[axis]);
            if n == 0 || out == 0 {
                return Err(Error::invalid(format!(
                    "label pyramid axis {axis}: {n} voxels to {out} has no scale"
                )));
            }
            let floor = n / out;
            let ceil = n.div_ceil(out);
            let factor = if floor >= 1 && n / floor == out {
                Some(floor)
            } else if n.div_ceil(ceil) == out {
                Some(ceil)
            } else {
                None
            };
            (offset[axis], step[axis]) = match factor {
                Some(f) => ((f as f64 - 1.0) / 2.0, f as f64),
                None => {
                    let ratio = n as f64 / out as f64;
                    ((ratio - 1.0) / 2.0, ratio)
                }
            };
        }
        Self::checked(input, output, offset, step)
    }

    /// Coarse voxel `o` sits at `coarser.1 + coarser.0 * o`, which is
    /// `(coarser.1 - finer.1 + coarser.0 * o) / finer.0` voxels into the level
    /// below.
    fn from_transforms(
        input: [usize; 3],
        output: [usize; 3],
        finer: ([f64; 3], [f64; 3]),
        coarser: ([f64; 3], [f64; 3]),
    ) -> Result<Self> {
        let mut offset = [0.0; 3];
        let mut step = [1.0; 3];
        for axis in 0..3 {
            let (fine_scale, fine_shift) = (finer.0[axis], finer.1[axis]);
            let (coarse_scale, coarse_shift) = (coarser.0[axis], coarser.1[axis]);
            if fine_scale <= 0.0 || coarse_scale <= 0.0 {
                return Err(Error::invalid(format!(
                    "label pyramid axis {axis}: scales {fine_scale} and {coarse_scale} must be \
                     positive"
                )));
            }
            step[axis] = coarse_scale / fine_scale;
            offset[axis] = (coarse_shift - fine_shift) / fine_scale;
        }
        Self::checked(input, output, offset, step)
    }

    /// Refuse a map that puts a coarse voxel's window outside the level below:
    /// transforms and shapes that disagree that much describe another image.
    fn checked(
        input: [usize; 3],
        output: [usize; 3],
        offset: [f64; 3],
        step: [f64; 3],
    ) -> Result<Self> {
        let sampling = Self {
            input,
            output,
            offset,
            step,
        };
        for axis in 0..3 {
            if input[axis] == 0 || output[axis] == 0 {
                return Err(Error::invalid(format!(
                    "label pyramid axis {axis}: {} voxels to {} has no scale",
                    input[axis], output[axis]
                )));
            }
            // Coarse voxel `o` stands for source positions within `step / 2`
            // of `position(o)`; the first and last such windows must reach
            // into the level below, whose voxels span `-0.5..n - 0.5`.
            let first = sampling.position(axis, 0);
            let last = sampling.position(axis, output[axis] - 1);
            let half = step[axis] / 2.0;
            let tolerance = 1e-6;
            if !step[axis].is_finite()
                || step[axis] <= 0.0
                || first + half < -0.5 - tolerance
                || last - half > input[axis] as f64 - 0.5 + tolerance
            {
                return Err(Error::invalid(format!(
                    "label pyramid axis {axis}: the declared transforms place coarse voxels \
                     0..{} at {first}..{last} of a level of {} voxels",
                    output[axis], input[axis]
                )));
            }
        }
        Ok(sampling)
    }

    fn position(&self, axis: usize, o: usize) -> f64 {
        self.offset[axis] + self.step[axis] * o as f64
    }

    /// The source voxel coarse voxel `o` reads on `axis`.
    fn index(&self, axis: usize, o: usize) -> usize {
        // Nearest with ties down; the epsilon keeps an exact tie computed with
        // rounding error a tie.
        let nearest = (self.position(axis, o) - 0.5 - 1e-9).ceil();
        nearest.clamp(0.0, (self.input[axis] - 1) as f64) as usize
    }

    /// The source voxels outputs `start..start + len` read on `axis`,
    /// half-open. `index` is monotone, so the ends bound it.
    fn span(&self, axis: usize, start: usize, len: usize) -> (usize, usize) {
        if len == 0 {
            return (0, 0);
        }
        (
            self.index(axis, start),
            self.index(axis, start + len - 1) + 1,
        )
    }

    fn source_region(&self, read: &Region) -> Region {
        let mut start = [0usize; 3];
        let mut shape = [0usize; 3];
        for axis in 0..3 {
            let (low, high) = self.span(axis, read.start[axis], read.shape[axis]);
            start[axis] = low;
            shape[axis] = high - low;
        }
        Region::new(&start, &shape)
    }
}

/// Nearest sampling of one label level from the level below by a
/// [`LevelSampling`]. Cross-grid like `ResampleOp` under a stated extent: the
/// phase is cut from the output volume, each block fetches its own tight
/// source span, and the write extent comes from the plan.
struct LabelLevelOp {
    sampling: LevelSampling,
}

impl LabelLevelOp {
    fn new(sampling: LevelSampling) -> Self {
        Self { sampling }
    }

    fn sample(
        &self,
        input: &Voxels,
        out: &mut Voxels,
        source: [usize; 3],
        origin: [usize; 3],
    ) -> Result<()> {
        let held = input.shape();
        let written = out.shape();
        let mut maps: [Vec<usize>; 3] = Default::default();
        for axis in 0..3 {
            maps[axis] = (0..written[axis])
                .map(|o| {
                    let index = self.sampling.index(axis, origin[axis] + o);
                    index
                        .checked_sub(source[axis])
                        .filter(|local| *local < held[axis])
                        .ok_or_else(|| {
                            Error::invalid(format!(
                                "label pyramid: output voxel {} of axis {axis} reads source {index}, \
                                 and the block holds {}..{}",
                                origin[axis] + o,
                                source[axis],
                                source[axis] + held[axis]
                            ))
                        })
                })
                .collect::<Result<_>>()?;
        }
        let view = input.view::<u64>()?;
        let mut target = out.view_mut::<u64>()?;
        for (z, &sz) in maps[0].iter().enumerate() {
            for (y, &sy) in maps[1].iter().enumerate() {
                for (x, &sx) in maps[2].iter().enumerate() {
                    target[[z, y, x]] = view[[sz, sy, sx]];
                }
            }
        }
        Ok(())
    }
}

impl BlockOp for LabelLevelOp {
    fn name(&self) -> &'static str {
        "label-pyramid-nearest"
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    /// A marked zero: the dependency is a source region stated per block.
    fn reach_spec(&self, _volume: [usize; 3]) -> Reach {
        Reach::none().in_space(Space::source_index())
    }

    fn accepts(&self, dtype: Dtype) -> bool {
        dtype == Dtype::U64
    }

    fn geometry(&self, _input_volume: [usize; 3]) -> Geometry {
        Geometry::new(
            self.sampling.output,
            vec![InputMap::Stencil(
                Reach::none().in_space(Space::source_index()),
            )],
        )
    }

    /// Known only for the whole volume; anything else answers the input shape,
    /// which the executor refuses, as `ResampleOp` does.
    fn output_shape(&self, input: [usize; 3]) -> [usize; 3] {
        if input == self.sampling.input {
            self.sampling.output
        } else {
            input
        }
    }

    /// The whole volume only: a block needs [`Self::apply_placed`].
    fn apply(&self, input: &Voxels, out: &mut Voxels, at: &Anchor) -> Result<()> {
        if at.offset != [0, 0, 0] || input.shape() != self.sampling.input {
            return Err(Error::invalid(
                "label pyramid: a block of a level is sampled through its placement",
            ));
        }
        self.sample(input, out, [0, 0, 0], [0, 0, 0])
    }

    fn takes_extent_from_placement(&self) -> bool {
        true
    }

    fn placed_output_shape(&self, input: [usize; 3], at: &Placement) -> [usize; 3] {
        if at.output.volume == self.sampling.output {
            if let Some(extent) = at.writes() {
                return extent;
            }
        }
        self.output_shape(input)
    }

    fn apply_placed(
        &self,
        input: &Voxels,
        sources: crate::op::SourceInputs<'_>,
        out: &mut Voxels,
        at: &Placement,
    ) -> Result<()> {
        if at.output.volume != self.sampling.output {
            return self.apply_with(input, sources, out, &at.input);
        }
        if at.input.volume != self.sampling.input {
            return Err(Error::invalid(format!(
                "label pyramid: this level samples an input of {:?}, and the placement reads {:?}",
                self.sampling.input, at.input.volume
            )));
        }
        self.sample(input, out, at.input.offset, at.output.offset)
    }

    /// Nearest writes a value it read.
    fn constant_maps_to(&self, value: f64) -> Option<f64> {
        Some(value)
    }

    fn cost_per_voxel(&self) -> f64 {
        // `ResampleOp`'s measured nearest cost per output voxel.
        0.76
    }
}

/// Nearest-neighbour downsample one label plane into another, through the
/// planner and executor, writing straight into `target`.
///
/// `input` is plane `t` of level `k - 1` and `target` plane `t` of level `k`
/// of a [`crate::time_series::LabelStack`] — so a time-bearing label pyramid
/// is built frame by frame with only spatial axes downsampled and no copy
/// step. Block candidates are `[z, y, x]`, clipped to the output extent; each
/// must be a whole number of `target`'s chunks (or cover an axis entirely),
/// which `prepare` checks and refuses by name. `work` is private scratch for
/// this one plane.
///
/// Without transforms the factor is inferred from the extents (see the module
/// docs); [`downsample_label_plane_with_transforms`] places each voxel by the
/// levels' transforms instead.
pub fn downsample_label_plane(
    input: AttachedImage,
    target: AttachedImage,
    work: &Path,
    block_candidates: &[[usize; 3]],
    workers: usize,
) -> Result<()> {
    downsample_plane(input, target, work, block_candidates, workers, None)
}

/// [`downsample_label_plane`] with each target voxel placed where the levels'
/// spatial transforms say: `finer` and `coarser` are `(scale, translation)`
/// in `[z, y, x]` order for the input's and the target's level (as
/// [`crate::time_series::TimeSeriesImage::spacing`] and
/// [`crate::time_series::TimeSeriesImage::origin`] give them).
pub fn downsample_label_plane_with_transforms(
    input: AttachedImage,
    target: AttachedImage,
    work: &Path,
    block_candidates: &[[usize; 3]],
    workers: usize,
    finer: ([f64; 3], [f64; 3]),
    coarser: ([f64; 3], [f64; 3]),
) -> Result<()> {
    downsample_plane(
        input,
        target,
        work,
        block_candidates,
        workers,
        Some((finer, coarser)),
    )
}

type LevelTransforms = (([f64; 3], [f64; 3]), ([f64; 3], [f64; 3]));

fn downsample_plane(
    input: AttachedImage,
    target: AttachedImage,
    work: &Path,
    block_candidates: &[[usize; 3]],
    workers: usize,
    transforms: Option<LevelTransforms>,
) -> Result<()> {
    let (_, input_shape) = input.metadata()?;
    let (_, output_shape) = target.metadata()?;
    let sampling = match transforms {
        Some((finer, coarser)) => {
            LevelSampling::from_transforms(input_shape, output_shape, finer, coarser)?
        }
        None => LevelSampling::from_shapes(input_shape, output_shape)?,
    };
    let chain = Chain::op(LabelLevelOp::new(sampling));
    let workflow = Workflow::new(chain, input_shape, Dtype::U64);
    let env = ZarrEnvironment::attach(work, &[input])?.with_output_target(target)?;
    let concurrency = workers.max(1);
    let candidates: Vec<[usize; 3]> = block_candidates
        .iter()
        .map(|block| {
            let mut block = *block;
            for axis in 0..3 {
                block[axis] = block[axis].min(output_shape[axis]).max(1);
            }
            block
        })
        .collect();
    let constraints = Constraints {
        expected_concurrency: concurrency,
        block_candidates: candidates.iter().map(|block| block[1]).collect(),
        split_axes: if output_shape[0] == 1 {
            vec![1, 2]
        } else {
            vec![0, 1, 2]
        },
        ..Constraints::default()
    };
    let decomposition = planned_resample(&workflow, &sampling, &constraints, &candidates)?;
    execute(
        "label plane pyramid",
        &workflow,
        &decomposition,
        &Hints {
            concurrency,
            ..Hints::default()
        },
        &env,
    )?;
    Ok(())
}

/// Rebuild the OME-Zarr label-container registry from published label images.
///
/// A label image is an immediate child group with both `image-label` and
/// `ome.multiscales` metadata. Hidden staging directories and unrelated groups
/// are ignored. Existing unrelated container attributes are retained. The new
/// metadata is installed by rename only after the complete file has been
/// written and synced.
pub fn refresh_label_registry(labels_root: &Path) -> Result<()> {
    fs::create_dir_all(labels_root).map_err(Error::backend)?;
    let mut labels = Vec::new();
    let mut version: Option<String> = None;
    for entry in fs::read_dir(labels_root).map_err(Error::backend)? {
        let entry = entry.map_err(Error::backend)?;
        let file_type = entry.file_type().map_err(Error::backend)?;
        if !file_type.is_dir() {
            continue;
        }
        let name = entry.file_name().into_string().map_err(|_| {
            Error::invalid(format!(
                "label path below {} is not UTF-8",
                labels_root.display()
            ))
        })?;
        if name.starts_with('.') {
            continue;
        }
        let metadata_path = entry.path().join("zarr.json");
        let Ok(bytes) = fs::read(&metadata_path) else {
            continue;
        };
        let metadata: Json = serde_json::from_slice(&bytes).map_err(|error| {
            Error::backend(format!("reading {}: {error}", metadata_path.display()))
        })?;
        if metadata.pointer("/attributes/image-label").is_none()
            || metadata.pointer("/attributes/ome/multiscales").is_none()
        {
            continue;
        }
        let child_version = metadata
            .pointer("/attributes/ome/version")
            .and_then(Json::as_str)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "published label {} has no OME version",
                    entry.path().display()
                ))
            })?;
        if let Some(expected) = version.as_deref() {
            if child_version != expected {
                return Err(Error::invalid(format!(
                    "published labels below {} mix OME versions {expected} and {child_version}",
                    labels_root.display()
                )));
            }
        } else {
            version = Some(child_version.to_owned());
        }
        labels.push(name);
    }
    labels.sort_unstable();
    labels.dedup();
    let version = version.ok_or_else(|| {
        Error::invalid(format!(
            "{} contains no published OME-Zarr label images",
            labels_root.display()
        ))
    })?;

    let path = labels_root.join("zarr.json");
    let mut metadata = if path.is_file() {
        serde_json::from_slice::<Json>(&fs::read(&path).map_err(Error::backend)?)
            .map_err(|error| Error::backend(format!("reading {}: {error}", path.display())))?
    } else {
        json!({"zarr_format": 3, "node_type": "group", "attributes": {}})
    };
    if metadata.get("zarr_format").and_then(Json::as_u64) != Some(3)
        || metadata.get("node_type").and_then(Json::as_str) != Some("group")
    {
        return Err(Error::invalid(format!(
            "{} is not a Zarr v3 group",
            path.display()
        )));
    }
    let attributes = metadata
        .get_mut("attributes")
        .and_then(Json::as_object_mut)
        .ok_or_else(|| {
            Error::invalid(format!("{} attributes are not an object", path.display()))
        })?;
    let ome = attributes
        .entry("ome")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| {
            Error::invalid(format!("{} OME metadata is not an object", path.display()))
        })?;
    if let Some(existing) = ome.get("version").and_then(Json::as_str) {
        if existing != version {
            return Err(Error::invalid(format!(
                "{} declares OME version {existing}, but its labels use {version}",
                path.display()
            )));
        }
    }
    ome.insert("version".to_owned(), Json::String(version));
    ome.insert(
        "labels".to_owned(),
        Json::Array(labels.into_iter().map(Json::String).collect()),
    );

    let serial = METADATA_TEMP.fetch_add(1, Ordering::Relaxed);
    let temporary = labels_root.join(format!(
        ".zarr.json.blockflow-{}-{serial}.tmp",
        std::process::id()
    ));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(Error::backend)?;
    let bytes = serde_json::to_vec_pretty(&metadata).map_err(Error::backend)?;
    file.write_all(&bytes).map_err(Error::backend)?;
    file.sync_all().map_err(Error::backend)?;
    drop(file);
    fs::rename(&temporary, &path).map_err(|error| {
        Error::backend(format!(
            "installing label registry {}: {error}",
            path.display()
        ))
    })
}

fn planned_resample(
    workflow: &Workflow,
    sampling: &LevelSampling,
    constraints: &Constraints,
    block_candidates: &[[usize; 3]],
) -> Result<Decomposition> {
    let (input, output) = (sampling.input, sampling.output);
    let mut best: Option<(f64, usize, Decomposition)> = None;
    for &block in block_candidates {
        let grid = BlockGrid::new(output, block)?;
        let phase = PhaseDecomposition::derive(
            vec![0],
            vec!["label-pyramid-nearest".to_owned()],
            Reach::none().in_space(Space::source_index()),
            Reach::none(),
            grid,
        )
        .with_sources(|block| sampling.source_region(&block.read));
        let decomposition = Decomposition {
            volume: input,
            dtype: Dtype::U64,
            phases: vec![phase],
            chain_reach: workflow.chain.reach3(&input),
        };
        decomposition.check()?;
        let prices = predicted_phase_prices(
            &workflow.chain,
            &decomposition,
            &[PhaseWork::Pixels],
            &constraints.model,
            constraints.expected_concurrency,
        )?;
        let (cost, makespan) = &prices[0];
        if !constraints.affords_working_set(cost) {
            continue;
        }
        let block_size = block.iter().product();
        if best.as_ref().is_none_or(|(old, old_size, _)| {
            (*makespan, std::cmp::Reverse(block_size)) < (*old, std::cmp::Reverse(*old_size))
        }) {
            best = Some((*makespan, block_size, decomposition));
        }
    }
    best.map(|(_, _, decomposition)| decomposition)
        .ok_or_else(|| Error::invalid("no label-pyramid block candidate fits the constraints"))
}

fn move_path(from: &Path, to: &Path) -> Result<()> {
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(Error::backend)?;
    }
    fs::rename(from, to).map_err(|error| {
        Error::backend(format!(
            "move {} to {}: {error}",
            from.display(),
            to.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarrs::array::{data_type, ArrayBuilder, ArraySubset, FillValue};
    use zarrs::filesystem::FilesystemStore;

    struct Scratch(std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(tag: &str) -> Scratch {
        let root = std::env::temp_dir().join(format!(
            "blockflow-label-pyramid-{tag}-{}-{}",
            std::process::id(),
            METADATA_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Scratch(root)
    }

    /// A value naming its own `[z, y, x]` position.
    fn ramp(z: usize, y: usize, x: usize) -> u64 {
        1 + x as u64 + 100 * y as u64 + 10_000 * z as u64
    }

    fn write_level0(label_root: &Path, shape: [usize; 3]) {
        let store = std::sync::Arc::new(FilesystemStore::new(label_root).unwrap());
        let array = ArrayBuilder::new(
            shape.map(|v| v as u64).to_vec(),
            vec![1, 4, 4],
            data_type::uint64(),
            FillValue::from(0u64),
        )
        .build(store, "/0")
        .unwrap();
        array.store_metadata().unwrap();
        let mut values = Vec::new();
        for z in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    values.push(ramp(z, y, x));
                }
            }
        }
        array
            .store_array_subset(
                &ArraySubset::new_with_start_shape(vec![0, 0, 0], shape.map(|v| v as u64).to_vec())
                    .unwrap(),
                &values,
            )
            .unwrap();
    }

    fn read_level(label_root: &Path, level: usize, shape: [usize; 3]) -> Vec<u64> {
        let store = std::sync::Arc::new(FilesystemStore::new(label_root).unwrap());
        let array = zarrs::array::Array::open(store, &format!("/{level}")).unwrap();
        assert_eq!(array.shape(), shape.map(|v| v as u64));
        array
            .retrieve_array_subset(
                &ArraySubset::new_with_start_shape(vec![0, 0, 0], shape.map(|v| v as u64).to_vec())
                    .unwrap(),
            )
            .unwrap()
    }

    /// The voxel of the level below nearest a coarse voxel's declared centre,
    /// ties down, computed here from the two levels' transforms.
    fn declared_source(finer: (f64, f64), coarser: (f64, f64), o: usize, extent: usize) -> usize {
        let centre = (coarser.1 + coarser.0 * o as f64 - finer.1) / finer.0;
        ((centre - 0.5).ceil().max(0.0) as usize).min(extent - 1)
    }

    fn level(
        path: &str,
        shape: [usize; 3],
        scale: [f64; 3],
        translation: [f64; 3],
    ) -> OmeVolumeLevel {
        OmeVolumeLevel {
            path: path.to_owned(),
            shape,
            coordinate_transformations: json!([
                {"type": "scale", "scale": scale},
                {"type": "translation", "translation": translation}
            ]),
            scale,
            translation,
            units: [const { None }; 3],
        }
    }

    /// The intensity-pyramid convention with factors 1, 3 and 2 on z, y, x and
    /// odd extents: level `k` voxel `o` is centred at `f^k * o + (f^k - 1) / 2`
    /// level-0 voxels. Every coarse label must be the label of the level below
    /// nearest the centre its transforms declare. (The centred extent map
    /// used before put level 1, y = 1 at source 3 rather than 4.)
    #[test]
    fn label_levels_sample_where_their_transforms_place_them() {
        let root = scratch("transforms");
        let labels = root.0.join("label");
        write_level0(&labels, [3, 7, 5]);
        let levels = [
            level("0", [3, 7, 5], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
            level("1", [3, 3, 3], [1.0, 3.0, 2.0], [0.0, 1.0, 0.5]),
            level("2", [3, 1, 2], [1.0, 9.0, 4.0], [0.0, 4.0, 1.5]),
        ];
        build_label_pyramid_for_levels(&labels, &root.0.join("work"), &levels, &[[1, 4, 4]], 2)
            .unwrap();
        for index in 1..levels.len() {
            let (below, level) = (&levels[index - 1], &levels[index]);
            let finer = level_transform(&below.coordinate_transformations).unwrap();
            let coarser = level_transform(&level.coordinate_transformations).unwrap();
            let source = read_level(&labels, index - 1, below.shape);
            let values = read_level(&labels, index, level.shape);
            let mut at = 0;
            for z in 0..level.shape[0] {
                for y in 0..level.shape[1] {
                    for x in 0..level.shape[2] {
                        let pick = |axis: usize, o: usize| {
                            declared_source(
                                (finer.0[axis], finer.1[axis]),
                                (coarser.0[axis], coarser.1[axis]),
                                o,
                                below.shape[axis],
                            )
                        };
                        let [sz, sy, sx] = [pick(0, z), pick(1, y), pick(2, x)];
                        let expected = source[(sz * below.shape[1] + sy) * below.shape[2] + sx];
                        assert_eq!(values[at], expected, "level {index} voxel {:?}", [z, y, x]);
                        at += 1;
                    }
                }
            }
        }
        // Level 1, y = 1 is centred on level-0 row 4.
        assert_eq!(read_level(&labels, 1, [3, 3, 3])[3], ramp(0, 4, 0));
    }

    /// Without transforms, the intensity-pyramid convention (`ceil(n / 2)`,
    /// window-centre placement) is assumed: `in[2 * o]`, the last voxel of an
    /// odd extent included.
    #[test]
    fn shape_only_levels_follow_the_image_pyramid_convention() {
        let root = scratch("shapes");
        let labels = root.0.join("label");
        write_level0(&labels, [1, 5, 9]);
        build_nearest_label_pyramid_with_blocks(
            &labels,
            &root.0.join("work"),
            &[[1, 5, 9], [1, 3, 5], [1, 2, 3]],
            &[[1, 4, 4]],
            1,
        )
        .unwrap();
        let level1 = read_level(&labels, 1, [1, 3, 5]);
        let level2 = read_level(&labels, 2, [1, 2, 3]);
        for y in 0..3 {
            for x in 0..5 {
                assert_eq!(level1[y * 5 + x], ramp(0, 2 * y, 2 * x));
            }
        }
        for y in 0..2 {
            for x in 0..3 {
                assert_eq!(level2[y * 3 + x], ramp(0, 4 * y, 4 * x));
            }
        }
    }

    #[test]
    fn sampling_maps_factor_four_on_an_odd_extent_into_its_window() {
        // 5 voxels at factor 4: ceil(5 / 4) = 2 coarse voxels, centred at 1.5
        // and 5.5. The second window holds only voxel 4.
        let sampling = LevelSampling::from_transforms(
            [1, 1, 5],
            [1, 1, 2],
            ([1.0; 3], [0.0; 3]),
            ([1.0, 1.0, 4.0], [0.0, 0.0, 1.5]),
        )
        .unwrap();
        assert_eq!(sampling.index(2, 0), 1);
        assert_eq!(sampling.index(2, 1), 4);
        // Transforms that put coarse voxels far outside the level are refused.
        assert!(LevelSampling::from_transforms(
            [1, 1, 5],
            [1, 1, 2],
            ([1.0; 3], [0.0; 3]),
            ([1.0, 1.0, 40.0], [0.0, 0.0, 0.0]),
        )
        .is_err());
    }
}
