// SPDX-License-Identifier: MIT
//
// Original work for this crate.

//! Whole-volume label and mask cleanup rules.
//!
//! These are the data-level definitions. Distributed forms should reuse these
//! rules after their component facts have been merged, rather than defining a
//! second idea of which labels touch a border or which component is small.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use ndarray::{Array3, ArrayView3, ArrayViewMut3};

use crate::assemble::{ImageId, Phase, PlanBuilder};
use crate::dtype::Dtype;
use crate::env::BlockBuf;
use crate::error::{Error, Result};
use crate::fragment::{
    BlockOutput, BlockView, Coverage, FragmentInput, FragmentOp, FragmentOutput, PhaseView,
    SeamFold, SidecarSize, SourceBlocks,
};
use crate::op::{Anchor, BlockOp, Chain, Slicing, SourceInput};
use crate::reach::Reach;
use crate::sidecar::Lifecycle;
use crate::voxels::Voxels;

use super::components::{
    decode_block_flags_for, encode_block_flags, walk_seams_with, Connectivity, LabelIndex, Union,
};
use super::detect::{label_regions_into_with, moments_of_labels, LabelRegionsOp, RegionMoments};
use super::fill::{as_mask, label_background_into_with, outside_flags};
use super::shapes_agree;

/// Remove every foreground component that touches a volume face.
pub fn clear_border_into(
    mask: ArrayView3<'_, bool>,
    connectivity: Connectivity,
    out: ArrayViewMut3<'_, bool>,
) -> Result<()> {
    clear_border_on_axes_into(mask, connectivity, [true, true, true], out)
}

/// Remove foreground components that touch a selected set of volume faces.
///
/// This is useful for 2-D images carried in a `z=1` volume: callers can clear
/// the image-plane border with `[false, true, true]` without treating the
/// singleton z faces as border contact.
pub fn clear_border_on_axes_into(
    mask: ArrayView3<'_, bool>,
    connectivity: Connectivity,
    axes: [bool; 3],
    out: ArrayViewMut3<'_, bool>,
) -> Result<()> {
    shapes_agree(mask.shape(), out.shape(), "clear_border_into")?;
    let mut labels = Array3::<u32>::zeros(mask.raw_dim());
    let count = label_regions_into_with(mask, connectivity, labels.view_mut())?;
    let touching = labels_touching_border_on_axes(labels.view(), count, axes)?;
    let keep: Vec<bool> = touching.into_iter().map(|touches| !touches).collect();
    rewrite_labels_by_keep(labels.view(), &keep, out)
}

/// Remove foreground components with fewer than `minimum_size` voxels.
pub fn remove_small_objects_into(
    mask: ArrayView3<'_, bool>,
    connectivity: Connectivity,
    minimum_size: u64,
    out: ArrayViewMut3<'_, bool>,
) -> Result<()> {
    shapes_agree(mask.shape(), out.shape(), "remove_small_objects_into")?;
    let mut labels = Array3::<u32>::zeros(mask.raw_dim());
    let count = label_regions_into_with(mask, connectivity, labels.view_mut())?;
    let moments = moments_of_labels(labels.view(), count, [0, 0, 0])?;
    let keep: Vec<bool> = moments
        .iter()
        .map(|moment| moment.count >= minimum_size)
        .collect();
    rewrite_labels_by_keep(labels.view(), &keep, out)
}

/// Remove non-zero labels that touch any selected volume face.
///
/// Unlike [`clear_border_on_axes_into`], this operates on an already-labelled
/// image. That distinction matters for watershed-style object identification:
/// a foreground component can touch the image border before declumping, while
/// the final split objects inside it do not.
pub fn filter_labels_touching_border_on_axes_into(
    labels: ArrayView3<'_, u32>,
    axes: [bool; 3],
    mut out: ArrayViewMut3<'_, u32>,
) -> Result<()> {
    shapes_agree(
        labels.shape(),
        out.shape(),
        "filter_labels_touching_border_on_axes_into",
    )?;
    let border = label_set_touching_border_on_axes(labels, axes);
    for (slot, &label) in out.iter_mut().zip(labels.iter()) {
        *slot = if label == 0 || border.contains(&label) {
            0
        } else {
            label
        };
    }
    Ok(())
}

/// Fill zero-valued holes enclosed by a single label, in a 2-D label image.
///
/// This is a label-preserving rule for post-watershed cleanup, and different
/// from binary hole filling. **A hole of label `L` is a 4-connected background
/// (0) region that does not touch the image border and whose every non-zero
/// 4-neighbour is `L`**: background enclosed by `L` itself. It is filled with
/// `L`; nothing non-zero is ever overwritten.
///
/// Background that touches two labels is no label's hole and stays 0: the gap
/// between a ring and a smaller ring nested inside it, or the background
/// around an object sitting inside another object's hole. The rule depends on
/// no label order, so a nested object's hole goes to the nested object and
/// never to the one enclosing it.
pub fn fill_label_holes_2d_by_label_into(
    labels: ArrayView3<'_, u32>,
    mut out: ArrayViewMut3<'_, u32>,
) -> Result<()> {
    shapes_agree(
        labels.shape(),
        out.shape(),
        "fill_label_holes_2d_by_label_into",
    )?;
    if labels.shape()[0] != 1 {
        return Err(Error::invalid(
            "fill_label_holes_2d_by_label_into currently supports 2-D label images",
        ));
    }
    out.assign(&labels);
    let volume = [labels.shape()[0], labels.shape()[1], labels.shape()[2]];
    let facts = label_hole_facts(labels, [0, 0, 0], volume, [0, 0, 0])?;
    let fill: Vec<u32> = facts
        .moments
        .iter()
        .zip(&facts.neighbours)
        .map(|(moments, &neighbours)| hole_fill_label(moments, neighbours, volume))
        .collect();
    paint_label_holes(facts.background.view(), &fill, out)
}

/// What the non-zero 4-neighbours of a background region are: none, exactly
/// one label (`label + 1`), or more than one ([`HOLE_NEIGHBOURS_MANY`]).
const HOLE_NEIGHBOURS_NONE: u64 = 0;
const HOLE_NEIGHBOURS_MANY: u64 = u64::MAX;

fn merge_hole_neighbours(a: u64, b: u64) -> u64 {
    match (a, b) {
        (HOLE_NEIGHBOURS_NONE, other) | (other, HOLE_NEIGHBOURS_NONE) => other,
        (a, b) if a == b => a,
        _ => HOLE_NEIGHBOURS_MANY,
    }
}

/// The label a background region is filled with, 0 for none: the single
/// label it touches, if it touches one and does not reach the image border in
/// the plane (axes 1 and 2).
fn hole_fill_label(moments: &super::detect::Moments, neighbours: u64, volume: [usize; 3]) -> u32 {
    let Some((low, high)) = moments.bounds() else {
        return 0;
    };
    let touches_border = (1..3).any(|axis| low[axis] == 0 || high[axis] + 1 == volume[axis]);
    if touches_border || neighbours == HOLE_NEIGHBOURS_NONE || neighbours == HOLE_NEIGHBOURS_MANY {
        return 0;
    }
    (neighbours - 1) as u32
}

/// A block's background regions and, per region, its non-zero neighbours.
struct LabelHoleFacts {
    /// Background regions of the core, one-based, 0 on labelled voxels.
    background: Array3<u32>,
    count: u32,
    /// Per region, in global coordinates.
    moments: Vec<super::detect::Moments>,
    /// Per region, a `HOLE_NEIGHBOURS_*` code or `label + 1`.
    neighbours: Vec<u64>,
}

/// Label the background of the core of `read` (the core starts `core_offset`
/// into it and is `core_extent` wide; `core_start` is its global origin) by
/// 4-connectivity in the plane, and record each region's non-zero in-plane
/// neighbours, reading them from `read` where they lie outside the core.
fn label_hole_facts(
    read: ArrayView3<'_, u32>,
    core_offset: [usize; 3],
    core_extent: [usize; 3],
    core_start: [usize; 3],
) -> Result<LabelHoleFacts> {
    let core = read.slice(ndarray::s![
        core_offset[0]..core_offset[0] + core_extent[0],
        core_offset[1]..core_offset[1] + core_extent[1],
        core_offset[2]..core_offset[2] + core_extent[2]
    ]);
    let mask = core.mapv(|label| label != 0);
    let mut background = Array3::<u32>::zeros(mask.raw_dim());
    let count =
        label_background_into_with(mask.view(), Connectivity::Faces, background.view_mut())?;
    let moments = moments_of_labels(background.view(), count, core_start)?;
    let mut neighbours = vec![HOLE_NEIGHBOURS_NONE; count as usize];
    let shape = read.shape();
    for ((z, y, x), &region) in background.indexed_iter() {
        if region == 0 {
            continue;
        }
        let at = [z + core_offset[0], y + core_offset[1], x + core_offset[2]];
        for (axis, step) in [(1usize, -1isize), (1, 1), (2, -1), (2, 1)] {
            let Some(coordinate) = at[axis].checked_add_signed(step) else {
                continue;
            };
            if coordinate >= shape[axis] {
                continue;
            }
            let mut neighbour = at;
            neighbour[axis] = coordinate;
            let label = read[neighbour];
            if label != 0 {
                let slot = &mut neighbours[region as usize - 1];
                *slot = merge_hole_neighbours(*slot, u64::from(label) + 1);
            }
        }
    }
    Ok(LabelHoleFacts {
        background,
        count,
        moments,
        neighbours,
    })
}

/// Write `fill[region - 1]` over every voxel of a background region that has
/// one; leave everything else as it is in `out`.
fn paint_label_holes(
    background: ArrayView3<'_, u32>,
    fill: &[u32],
    mut out: ArrayViewMut3<'_, u32>,
) -> Result<()> {
    for (slot, &region) in out.iter_mut().zip(background.iter()) {
        if region == 0 {
            continue;
        }
        let label = *fill.get(region as usize - 1).ok_or_else(|| {
            Error::invalid(format!(
                "label-hole filling: background region {region} has no entry in a {}-region \
                 fill map",
                fill.len()
            ))
        })?;
        if label != 0 {
            *slot = label;
        }
    }
    Ok(())
}

const COMPONENT_MASK_MAGIC: u32 = 0x4d43_4d52;
const COMPONENT_MASK_NOUN: &str = "a component-mask reduction";
const LABEL_SIZE_COUNTS_MAGIC: u64 = 0x4c53_434e_5453_0001;
const LABEL_SIZE_KEEP_MAGIC: u64 = 0x4c53_4b45_4550_0001;

#[derive(Debug, Clone, Copy)]
enum ComponentMaskRule {
    MinimumSize { minimum_size: u64 },
    ClearBorder { volume: [usize; 3], axes: [bool; 3] },
}

impl ComponentMaskRule {
    fn keep(&self, moments: &super::detect::Moments) -> Result<bool> {
        match *self {
            Self::MinimumSize { minimum_size } => Ok(moments.count >= minimum_size),
            Self::ClearBorder { volume, axes } => {
                let Some((low, high)) = moments.bounds() else {
                    return Ok(false);
                };
                Ok((0..3)
                    .all(|axis| !axes[axis] || (low[axis] != 0 && high[axis] + 1 != volume[axis])))
            }
        }
    }
}

pub struct ApplyComponentMaskOp {
    name: &'static str,
    stream: String,
    phase: usize,
    rule: ComponentMaskRule,
    lattice: [usize; 3],
    connectivity: Connectivity,
    mask: ImageId,
    mask_dtype: Dtype,
}

impl ApplyComponentMaskOp {
    fn new(
        name: &'static str,
        stream: impl Into<String>,
        phase: impl Into<Phase>,
        rule: ComponentMaskRule,
        lattice: [usize; 3],
        mask: impl Into<ImageId>,
        mask_dtype: Dtype,
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            phase: phase.into().index(),
            rule,
            lattice,
            connectivity: Connectivity::Faces,
            mask: mask.into(),
            mask_dtype,
        }
    }

    pub fn connecting(mut self, connectivity: Connectivity) -> Self {
        self.connectivity = connectivity;
        self
    }
}

impl FragmentOp for ApplyComponentMaskOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        false
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::Bool
    }

    fn barrier(&self) -> bool {
        true
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(self.stream.clone(), self.phase).with_reach([0, 0, 0])]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.mask).holding(self.mask_dtype)]
    }

    fn gathers(&self) -> bool {
        false
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let mut reports = BTreeMap::new();
        for (key, bytes) in at.fragments(&self.stream)? {
            reports.insert(key.block, RegionMoments::decode(&bytes)?);
        }
        let index = LabelIndex::build(&reports, at.grid.blocks_per_axis(), |report| report.labels)?;
        let gathered = index.gather(
            &reports,
            |report| &report.moments,
            super::detect::Moments::EMPTY,
        );
        let mut sets = Union::new(index.total());
        walk_seams_with(
            &reports,
            at.grid.blocks_per_axis(),
            &index,
            self.connectivity,
            |report| &report.faces,
            |a, b| sets.union(a, b),
        )?;
        let mut root_moments = vec![super::detect::Moments::EMPTY; index.total()];
        for (node, moments) in gathered.iter().enumerate() {
            let root = sets.find(node);
            root_moments[root].merge(moments)?;
        }
        let root_keep: Vec<bool> = root_moments
            .iter()
            .map(|moments| self.rule.keep(moments))
            .collect::<Result<_>>()?;
        let keep = index.per_block(&mut sets, &root_keep);
        encode_block_flags(&keep, at.grid.blocks_per_axis(), COMPONENT_MASK_MAGIC)
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "component-mask cleanup rewrites a declared mask source and is applied through \
             `apply_with`."
                .to_string(),
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = sources.get(self.mask.index())? else {
            return Ok(BlockOutput::nothing());
        };
        let mask = as_mask(pixels)?;
        let mut labels = Array3::<u32>::zeros(mask.raw_dim());
        label_regions_into_with(mask.view(), self.connectivity, labels.view_mut())?;
        let keep = decode_block_flags_for(
            at.reduced,
            self.lattice,
            at.index,
            COMPONENT_MASK_MAGIC,
            COMPONENT_MASK_NOUN,
        )?;
        let mut out = Voxels::zeros(
            Dtype::Bool,
            [labels.shape()[0], labels.shape()[1], labels.shape()[2]],
        )?;
        rewrite_labels_by_keep(labels.view(), &keep, out.view_mut::<bool>()?)?;
        Ok(BlockOutput::nothing().with_pixels(BlockBuf::Array(out)))
    }
}

pub fn append_remove_small_objects_phases(
    plan: &mut PlanBuilder,
    stream: impl Into<String>,
    lifecycle: Lifecycle,
    connectivity: Connectivity,
    minimum_size: u64,
) -> Result<Phase> {
    let stream = stream.into();
    let mask = ImageId::from(plan.n_phases());
    let mask_dtype = plan.reads();
    let labels = plan.fragments(
        LabelRegionsOp::new(
            "remove-small-objects component labelling",
            stream.clone(),
            lifecycle,
        )
        .connecting(connectivity),
    )?;
    let lattice = plan.grid().blocks_per_axis();
    plan.fragments(
        ApplyComponentMaskOp::new(
            "remove-small-objects rewrite",
            stream,
            labels,
            ComponentMaskRule::MinimumSize { minimum_size },
            lattice,
            mask,
            mask_dtype,
        )
        .connecting(connectivity),
    )
}

pub fn append_clear_border_phases(
    plan: &mut PlanBuilder,
    stream: impl Into<String>,
    lifecycle: Lifecycle,
    connectivity: Connectivity,
) -> Result<Phase> {
    append_clear_border_on_axes_phases(plan, stream, lifecycle, connectivity, [true, true, true])
}

pub fn append_clear_border_on_axes_phases(
    plan: &mut PlanBuilder,
    stream: impl Into<String>,
    lifecycle: Lifecycle,
    connectivity: Connectivity,
    axes: [bool; 3],
) -> Result<Phase> {
    let stream = stream.into();
    let mask = ImageId::from(plan.n_phases());
    let mask_dtype = plan.reads();
    let labels = plan.fragments(
        LabelRegionsOp::new(
            "clear-border component labelling",
            stream.clone(),
            lifecycle,
        )
        .connecting(connectivity),
    )?;
    let lattice = plan.grid().blocks_per_axis();
    let volume = plan.grid().volume();
    plan.fragments(
        ApplyComponentMaskOp::new(
            "clear-border rewrite",
            stream,
            labels,
            ComponentMaskRule::ClearBorder { volume, axes },
            lattice,
            mask,
            mask_dtype,
        )
        .connecting(connectivity),
    )
}

/// Count non-zero labels in every block and emit one sorted label/count table.
pub struct LabelSizeCountsOp {
    name: &'static str,
    stream: String,
    lifecycle: Lifecycle,
}

impl LabelSizeCountsOp {
    pub fn new(name: &'static str, stream: impl Into<String>, lifecycle: Lifecycle) -> Self {
        Self {
            name,
            stream: stream.into(),
            lifecycle,
        }
    }
}

impl FragmentOp for LabelSizeCountsOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        true
    }

    fn outputs(&self) -> Vec<FragmentOutput> {
        vec![
            FragmentOutput::new(self.stream.clone(), self.lifecycle, Coverage::EveryBlock)
                .sized(SidecarSize::per_read_voxel(16, 16)),
        ]
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = at.pixels()? else {
            return Ok(BlockOutput::fragment(
                self.stream.clone(),
                encode_label_counts(&BTreeMap::new()),
            ));
        };
        let labels = pixels.view::<u32>()?;
        let mut counts = BTreeMap::<u32, u64>::new();
        for &label in labels.iter() {
            if label == 0 {
                continue;
            }
            let count = counts.entry(label).or_default();
            *count = count.checked_add(1).ok_or_else(|| {
                Error::invalid("label-size filter: per-block label count overflowed")
            })?;
        }
        Ok(BlockOutput::fragment(
            self.stream.clone(),
            encode_label_counts(&counts),
        ))
    }
}

/// Rewrite labels by a global size rule derived from block-local label counts.
pub struct ApplyLabelSizeFilterOp {
    name: &'static str,
    stream: String,
    phase: usize,
    min_size: u64,
    max_size: Option<u64>,
    labels: ImageId,
}

impl ApplyLabelSizeFilterOp {
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        phase: impl Into<Phase>,
        labels: impl Into<ImageId>,
        min_size: u64,
        max_size: Option<u64>,
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            phase: phase.into().index(),
            min_size,
            max_size,
            labels: labels.into(),
        }
    }

    fn keep_label(&self, count: u64) -> bool {
        count >= self.min_size && self.max_size.is_none_or(|limit| count <= limit)
    }
}

impl FragmentOp for ApplyLabelSizeFilterOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::U32
    }

    fn barrier(&self) -> bool {
        true
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(self.stream.clone(), self.phase).with_reach([0, 0, 0])]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.labels).holding(Dtype::U32)]
    }

    fn gathers(&self) -> bool {
        false
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let mut totals = BTreeMap::<u32, u64>::new();
        for (_key, bytes) in at.fragments(&self.stream)? {
            for (label, count) in decode_label_counts(&bytes)? {
                let total = totals.entry(label).or_default();
                *total = total.checked_add(count).ok_or_else(|| {
                    Error::invalid("label-size filter: global label count overflowed")
                })?;
            }
        }
        let keep = totals
            .into_iter()
            .filter_map(|(label, count)| self.keep_label(count).then_some(label))
            .collect::<Vec<_>>();
        Ok(encode_label_keep_set(&keep))
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "label-size filter rewrites a declared label source and is applied through \
             `apply_with`."
                .to_string(),
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = sources.get(self.labels.index())? else {
            return Ok(BlockOutput::nothing());
        };
        let labels = pixels.view::<u32>()?;
        let keep = decode_label_keep_set(at.reduced)?;
        let mut out = Voxels::zeros(
            Dtype::U32,
            [labels.shape()[0], labels.shape()[1], labels.shape()[2]],
        )?;
        {
            let mut out = out.view_mut::<u32>()?;
            for ((z, y, x), slot) in out.indexed_iter_mut() {
                let label = labels[[z, y, x]];
                if label != 0 && keep.contains(&label) {
                    *slot = label;
                }
            }
        }
        Ok(BlockOutput::nothing().with_pixels(BlockBuf::Array(out)))
    }
}

pub fn append_filter_labels_by_size_phases(
    plan: &mut PlanBuilder,
    stream: impl Into<String>,
    lifecycle: Lifecycle,
    min_size: u64,
    max_size: Option<u64>,
) -> Result<Phase> {
    let stream = stream.into();
    let labels = ImageId::from(plan.n_phases());
    let counts = plan.fragments(LabelSizeCountsOp::new(
        "label-size-filter count labels",
        stream.clone(),
        lifecycle,
    ))?;
    plan.fragments(ApplyLabelSizeFilterOp::new(
        "label-size-filter rewrite",
        stream,
        counts,
        labels,
        min_size,
        max_size,
    ))
}

const BORDER_LABELS_MAGIC: u64 = 0x4c42_4f52_4445_0001;
const BORDER_LABELS_SET_MAGIC: u64 = 0x4c42_4f52_5345_0001;
const LABEL_HOLE_FACTS_MAGIC: u64 = 0x4c48_4f4c_4546_0001;
const LABEL_HOLE_FILL_MAGIC: u32 = 0x4c48_4649;
const LABEL_HOLE_FILL_VERSION: u32 = 1;

/// Every non-zero label whose voxels in this block's core lie on a selected
/// volume face, as one sorted label set per block.
///
/// The first half of [`append_filter_labels_touching_border_on_axes_phase`];
/// [`FilterLabelsTouchingBorderOnAxesOp`] reduces the sets once.
pub struct LabelsTouchingBorderOp {
    name: &'static str,
    stream: String,
    lifecycle: Lifecycle,
    axes: [bool; 3],
}

impl LabelsTouchingBorderOp {
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        lifecycle: Lifecycle,
        axes: [bool; 3],
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            lifecycle,
            axes,
        }
    }
}

impl FragmentOp for LabelsTouchingBorderOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        true
    }

    fn outputs(&self) -> Vec<FragmentOutput> {
        vec![
            FragmentOutput::new(self.stream.clone(), self.lifecycle, Coverage::EveryBlock)
                .sized(SidecarSize::per_read_voxel(16, 8)),
        ]
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = at.pixels()? else {
            return Ok(BlockOutput::fragment(
                self.stream.clone(),
                encode_label_set(BORDER_LABELS_MAGIC, &[]),
            ));
        };
        let labels = pixels.view::<u32>()?;
        let volume = at.volume();
        let mut touching = BTreeSet::new();
        for ((z, y, x), &label) in labels.indexed_iter() {
            if label == 0 {
                continue;
            }
            let global = [
                at.read.start[0] + z,
                at.read.start[1] + y,
                at.read.start[2] + x,
            ];
            let in_core = (0..3).all(|axis| {
                global[axis] >= at.core.start[axis]
                    && global[axis] < at.core.start[axis] + at.core.shape[axis]
            });
            if !in_core {
                continue;
            }
            if (0..3).any(|axis| {
                self.axes[axis] && (global[axis] == 0 || global[axis] + 1 == volume[axis])
            }) {
                touching.insert(label);
            }
        }
        let touching: Vec<u32> = touching.into_iter().collect();
        Ok(BlockOutput::fragment(
            self.stream.clone(),
            encode_label_set(BORDER_LABELS_MAGIC, &touching),
        ))
    }
}

/// Planned label-image border cleanup after object splitting: a barrier that
/// reduces [`LabelsTouchingBorderOp`]'s per-block sets once and zeroes those
/// labels block by block.
pub struct FilterLabelsTouchingBorderOnAxesOp {
    name: &'static str,
    stream: String,
    phase: usize,
    labels: ImageId,
}

impl FilterLabelsTouchingBorderOnAxesOp {
    /// `stream` is the one `phase` (a [`LabelsTouchingBorderOp`]) wrote, and
    /// `labels` the image it read; the faces are the ones that op was given.
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        phase: impl Into<Phase>,
        labels: impl Into<ImageId>,
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            phase: phase.into().index(),
            labels: labels.into(),
        }
    }
}

impl FragmentOp for FilterLabelsTouchingBorderOnAxesOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn cost_per_voxel(&self) -> f64 {
        2.0
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::U32
    }

    fn barrier(&self) -> bool {
        true
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(self.stream.clone(), self.phase).with_reach([0, 0, 0])]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.labels).holding(Dtype::U32)]
    }

    fn gathers(&self) -> bool {
        false
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let mut border = BTreeSet::new();
        for (_key, bytes) in at.fragments(&self.stream)? {
            border.extend(decode_label_set(BORDER_LABELS_MAGIC, &bytes)?);
        }
        let border: Vec<u32> = border.into_iter().collect();
        Ok(encode_label_set(BORDER_LABELS_SET_MAGIC, &border))
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "label-border filtering rewrites a declared label source and is applied through \
             `apply_with`."
                .to_string(),
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = sources.get(self.labels.index())? else {
            return Ok(BlockOutput::nothing());
        };
        let labels = pixels.view::<u32>()?;
        let border: HashSet<u32> = decode_label_set(BORDER_LABELS_SET_MAGIC, at.reduced)?
            .into_iter()
            .collect();
        let mut out = Voxels::zeros(
            Dtype::U32,
            [labels.shape()[0], labels.shape()[1], labels.shape()[2]],
        )?;
        {
            let mut out = out.view_mut::<u32>()?;
            for (slot, &label) in out.iter_mut().zip(labels.iter()) {
                *slot = if label == 0 || border.contains(&label) {
                    0
                } else {
                    label
                };
            }
        }
        Ok(BlockOutput::nothing().with_pixels(BlockBuf::Array(out)))
    }
}

/// Zero every non-zero label of the phase input that touches a selected volume
/// face: two phases, a per-block scan of the faces and a barrier that reduces
/// the label set once and rewrites each block. No block reads more than its
/// own core.
pub fn append_filter_labels_touching_border_on_axes_phase(
    plan: &mut PlanBuilder,
    axes: [bool; 3],
) -> Result<Phase> {
    let labels = ImageId::from(plan.n_phases());
    let stream = format!("filter-labels-touching-border.{}", plan.n_phases());
    let scan = plan.fragments(LabelsTouchingBorderOp::new(
        "filter-labels-touching-border scan",
        stream.clone(),
        Lifecycle::DeleteOnExit,
        axes,
    ))?;
    plan.fragments(FilterLabelsTouchingBorderOnAxesOp::new(
        "filter-labels-touching-border",
        stream,
        scan,
        labels,
    ))
}

/// Per block, the background regions of a 2-D label image's core with their
/// seam faces, bounds and non-zero in-plane neighbours: the facts
/// [`FillLabelHoles2dByLabelOp`] merges into [`fill_label_holes_2d_by_label_into`]'s
/// holes. Reads a one-voxel in-plane halo for the neighbours across a seam.
pub struct LabelHoleFactsOp {
    name: &'static str,
    stream: String,
    lifecycle: Lifecycle,
}

impl LabelHoleFactsOp {
    pub fn new(name: &'static str, stream: impl Into<String>, lifecycle: Lifecycle) -> Self {
        Self {
            name,
            stream: stream.into(),
            lifecycle,
        }
    }
}

impl FragmentOp for LabelHoleFactsOp {
    fn name(&self) -> &'static str {
        self.name
    }

    /// One voxel in the plane, none across it: a 2-D image has one plane.
    fn reach(&self, axis: usize, _volume_len: usize) -> usize {
        usize::from(axis != 0)
    }

    fn reads_pixels(&self) -> bool {
        true
    }

    fn outputs(&self) -> Vec<FragmentOutput> {
        vec![
            FragmentOutput::new(self.stream.clone(), self.lifecycle, Coverage::EveryBlock).sized(
                SidecarSize::Terms {
                    fixed: (3 + 12) * 4 + 16,
                    per_core_voxel: 0.0,
                    // The component report's twenty words a region plus two for
                    // its neighbour code; `regions <= read voxels`.
                    per_read_voxel: 22.0 * 4.0,
                    per_face_voxel: 4.0,
                    tight: true,
                },
            ),
        ]
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        if at.volume()[0] != 1 {
            return Err(Error::invalid(format!(
                "{} fills holes in 2-D label images (one plane); the volume is {:?}",
                self.name,
                at.volume()
            )));
        }
        let BlockBuf::Array(pixels) = at.pixels()? else {
            return Ok(BlockOutput::fragment(
                self.stream.clone(),
                encode_hole_facts(&RegionMoments::empty(), &[]),
            ));
        };
        let labels = pixels.view::<u32>()?;
        let (offset, extent) = super::components::core_within_read(at)?;
        let facts = label_hole_facts(labels, offset, extent, core_start(at.core))?;
        let report = RegionMoments::of(facts.background.view(), facts.count, facts.moments)?;
        Ok(BlockOutput::fragment(
            self.stream.clone(),
            encode_hole_facts(&report, &facts.neighbours),
        ))
    }
}

/// Planned 2-D per-label hole filling over a label image: a barrier that
/// merges [`LabelHoleFactsOp`]'s per-block background regions across seams
/// once, decides each region's fill label by
/// [`fill_label_holes_2d_by_label_into`]'s rule, and paints block by block.
pub struct FillLabelHoles2dByLabelOp {
    name: &'static str,
    stream: String,
    phase: usize,
    labels: ImageId,
}

impl FillLabelHoles2dByLabelOp {
    /// `stream` is the one `phase` (a [`LabelHoleFactsOp`]) wrote, and
    /// `labels` the image it read.
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        phase: impl Into<Phase>,
        labels: impl Into<ImageId>,
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            phase: phase.into().index(),
            labels: labels.into(),
        }
    }
}

impl FragmentOp for FillLabelHoles2dByLabelOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn cost_per_voxel(&self) -> f64 {
        4.0
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::U32
    }

    fn barrier(&self) -> bool {
        true
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(self.stream.clone(), self.phase).with_reach([0, 0, 0])]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.labels).holding(Dtype::U32)]
    }

    fn gathers(&self) -> bool {
        false
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let mut reports = BTreeMap::new();
        for (key, bytes) in at.fragments(&self.stream)? {
            reports.insert(key.block, decode_hole_facts(&bytes)?);
        }
        let counts = at.grid.blocks_per_axis();
        let index = LabelIndex::build(&reports, counts, |(report, _)| report.labels)?;
        let moments = index.gather(
            &reports,
            |(report, _)| &report.moments,
            super::detect::Moments::EMPTY,
        );
        let neighbours = index.gather(
            &reports,
            |(_, neighbours)| neighbours.as_slice(),
            HOLE_NEIGHBOURS_NONE,
        );
        let mut sets = Union::new(index.total());
        walk_seams_with(
            &reports,
            counts,
            &index,
            Connectivity::Faces,
            |(report, _)| &report.faces,
            |a, b| sets.union(a, b),
        )?;
        let mut root_moments = vec![super::detect::Moments::EMPTY; index.total()];
        let mut root_neighbours = vec![HOLE_NEIGHBOURS_NONE; index.total()];
        for node in 0..index.total() {
            let root = sets.find(node);
            root_moments[root].merge(&moments[node])?;
            root_neighbours[root] = merge_hole_neighbours(root_neighbours[root], neighbours[node]);
        }
        let volume = at.grid.volume();
        let root_fill: Vec<u32> = root_moments
            .iter()
            .zip(&root_neighbours)
            .map(|(moments, &neighbours)| hole_fill_label(moments, neighbours, volume))
            .collect();
        let fill = index.per_block_of(&mut sets, &root_fill);
        Ok(encode_hole_fill(&fill, counts))
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "label-hole filling rewrites a declared label source and is applied through \
             `apply_with`."
                .to_string(),
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = sources.get(self.labels.index())? else {
            return Ok(BlockOutput::nothing());
        };
        let labels = pixels.view::<u32>()?;
        let shape = [labels.shape()[0], labels.shape()[1], labels.shape()[2]];
        // The same core and the same labelling as `LabelHoleFactsOp`, so the
        // region numbers are the ones the reduction answered for.
        let facts = label_hole_facts(labels, [0, 0, 0], shape, core_start(at.core))?;
        let fill = decode_hole_fill_for(at.reduced, at.grid.blocks_per_axis(), at.index)?;
        let mut out = Voxels::zeros(Dtype::U32, shape)?;
        {
            let mut out = out.view_mut::<u32>()?;
            out.assign(&labels);
            paint_label_holes(facts.background.view(), &fill, out)?;
        }
        Ok(BlockOutput::nothing().with_pixels(BlockBuf::Array(out)))
    }
}

/// Fill each 2-D label's enclosed holes ([`fill_label_holes_2d_by_label_into`])
/// in the phase input: a per-block scan of background regions, then a barrier
/// that merges them across seams once and paints each block. No block reads
/// more than its core and a one-voxel in-plane halo.
pub fn append_fill_label_holes_2d_by_label_phase(plan: &mut PlanBuilder) -> Result<Phase> {
    let labels = ImageId::from(plan.n_phases());
    let stream = format!("fill-label-holes-2d-by-label.{}", plan.n_phases());
    let facts = plan.fragments(LabelHoleFactsOp::new(
        "fill-label-holes-2d-by-label scan",
        stream.clone(),
        Lifecycle::DeleteOnExit,
    ))?;
    plan.fragments(FillLabelHoles2dByLabelOp::new(
        "fill-label-holes-2d-by-label",
        stream,
        facts,
        labels,
    ))
}

fn core_start(core: &crate::region::Region) -> [usize; 3] {
    [core.start[0], core.start[1], core.start[2]]
}

fn encode_label_set(magic: u64, labels: &[u32]) -> Vec<u8> {
    let mut words = Vec::with_capacity(2 + labels.len());
    words.push(magic);
    words.push(labels.len() as u64);
    words.extend(labels.iter().map(|&label| u64::from(label)));
    encode_words(&words)
}

fn decode_label_set(magic: u64, bytes: &[u8]) -> Result<Vec<u32>> {
    let words = decode_words(bytes, "label set")?;
    if words.len() < 2 || words[0] != magic {
        return Err(Error::invalid(
            "label set: missing header or wrong magic".to_string(),
        ));
    }
    if words[1] != (words.len() - 2) as u64 {
        return Err(Error::invalid(format!(
            "label set: declares {} labels but holds {}",
            words[1],
            words.len() - 2
        )));
    }
    words[2..]
        .iter()
        .map(|&word| {
            u32::try_from(word)
                .ok()
                .filter(|&label| label != 0)
                .ok_or_else(|| Error::invalid(format!("label set: {word} is not a uint32 label")))
        })
        .collect()
}

fn encode_hole_facts(report: &RegionMoments, neighbours: &[u64]) -> Vec<u8> {
    let region = report.encode();
    let mut bytes = Vec::with_capacity(16 + region.len() + 8 * neighbours.len());
    bytes.extend_from_slice(&LABEL_HOLE_FACTS_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&(region.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&region);
    for &code in neighbours {
        bytes.extend_from_slice(&code.to_le_bytes());
    }
    bytes
}

fn decode_hole_facts(bytes: &[u8]) -> Result<(RegionMoments, Vec<u64>)> {
    let word = |at: usize| -> Option<u64> {
        let slice = bytes.get(at..at + 8)?;
        Some(u64::from_le_bytes(slice.try_into().expect("eight bytes")))
    };
    if word(0) != Some(LABEL_HOLE_FACTS_MAGIC) {
        return Err(Error::invalid(
            "label-hole facts: missing header or wrong magic",
        ));
    }
    let region_len = word(8)
        .and_then(|len| usize::try_from(len).ok())
        .ok_or_else(|| Error::invalid("label-hole facts: truncated header"))?;
    let region_end = 16usize
        .checked_add(region_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| Error::invalid("label-hole facts: region report runs past the end"))?;
    let report = RegionMoments::decode(&bytes[16..region_end])?;
    let rest = &bytes[region_end..];
    if rest.len() != 8 * report.labels as usize {
        return Err(Error::invalid(format!(
            "label-hole facts: {} regions but {} bytes of neighbour codes",
            report.labels,
            rest.len()
        )));
    }
    let neighbours = rest
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("eight bytes")))
        .collect();
    Ok((report, neighbours))
}

/// `[magic, version, lattice x 3, region count per block..., fill labels...]`,
/// little-endian `u32`, blocks in row-major order.
fn encode_hole_fill(fill: &BTreeMap<[usize; 3], Vec<u32>>, counts: [usize; 3]) -> Vec<u8> {
    let mut words = vec![
        LABEL_HOLE_FILL_MAGIC,
        LABEL_HOLE_FILL_VERSION,
        counts[0] as u32,
        counts[1] as u32,
        counts[2] as u32,
    ];
    words.extend(fill.values().map(|row| row.len() as u32));
    for row in fill.values() {
        words.extend_from_slice(row);
    }
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn decode_hole_fill_for(bytes: &[u8], counts: [usize; 3], block: [usize; 3]) -> Result<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::invalid("label-hole fill map: not whole words"));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("four bytes")))
        .collect();
    const HEAD: usize = 5;
    if words.len() < HEAD
        || words[0] != LABEL_HOLE_FILL_MAGIC
        || words[1] != LABEL_HOLE_FILL_VERSION
    {
        return Err(Error::invalid(
            "label-hole fill map: missing header, wrong magic or version",
        ));
    }
    let recorded = [words[2] as usize, words[3] as usize, words[4] as usize];
    if recorded != counts {
        return Err(Error::invalid(format!(
            "label-hole fill map was reduced over a {recorded:?} lattice and is read by a block \
             of a {counts:?} one"
        )));
    }
    let blocks = counts[0] * counts[1] * counts[2];
    if (0..3).any(|axis| block[axis] >= counts[axis]) || words.len() < HEAD + blocks {
        return Err(Error::invalid(format!(
            "label-hole fill map has no row for block {block:?}"
        )));
    }
    let position = (block[0] * counts[1] + block[1]) * counts[2] + block[2];
    let lengths = &words[HEAD..HEAD + blocks];
    let start = HEAD
        + blocks
        + lengths[..position]
            .iter()
            .map(|&n| n as usize)
            .sum::<usize>();
    let end = start + lengths[position] as usize;
    words
        .get(start..end)
        .map(<[u32]>::to_vec)
        .ok_or_else(|| Error::invalid("label-hole fill map: truncated"))
}

fn encode_words(words: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(words));
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn decode_words(bytes: &[u8], noun: &'static str) -> Result<Vec<u64>> {
    if !bytes.len().is_multiple_of(std::mem::size_of::<u64>()) {
        return Err(Error::invalid(format!(
            "label-size filter: {noun} byte length {} is not a whole number of words",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(std::mem::size_of::<u64>())
        .map(|chunk| {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            u64::from_le_bytes(word)
        })
        .collect())
}

fn encode_label_counts(counts: &BTreeMap<u32, u64>) -> Vec<u8> {
    let mut words = Vec::with_capacity(2 + counts.len() * 2);
    words.push(LABEL_SIZE_COUNTS_MAGIC);
    words.push(counts.len() as u64);
    for (&label, &count) in counts {
        words.push(u64::from(label));
        words.push(count);
    }
    encode_words(&words)
}

fn decode_label_counts(bytes: &[u8]) -> Result<Vec<(u32, u64)>> {
    let words = decode_words(bytes, "count fragment")?;
    if words.len() < 2 || words[0] != LABEL_SIZE_COUNTS_MAGIC {
        return Err(Error::invalid(
            "label-size filter: count fragment has the wrong magic",
        ));
    }
    let rows = usize::try_from(words[1]).map_err(|_| {
        Error::invalid("label-size filter: count fragment row count does not fit usize")
    })?;
    if words.len() != 2 + rows * 2 {
        return Err(Error::invalid(format!(
            "label-size filter: count fragment declares {rows} rows but has {} words",
            words.len()
        )));
    }
    let mut out = Vec::with_capacity(rows);
    for pair in words[2..].chunks_exact(2) {
        let label = u32::try_from(pair[0])
            .map_err(|_| Error::invalid("label-size filter: label id does not fit uint32"))?;
        if label == 0 {
            return Err(Error::invalid(
                "label-size filter: count fragment contains background label 0",
            ));
        }
        out.push((label, pair[1]));
    }
    Ok(out)
}

fn encode_label_keep_set(labels: &[u32]) -> Vec<u8> {
    let mut words = Vec::with_capacity(2 + labels.len());
    words.push(LABEL_SIZE_KEEP_MAGIC);
    words.push(labels.len() as u64);
    words.extend(labels.iter().map(|&label| u64::from(label)));
    encode_words(&words)
}

fn decode_label_keep_set(bytes: &[u8]) -> Result<HashSet<u32>> {
    let words = decode_words(bytes, "keep-set reduction")?;
    if words.len() < 2 || words[0] != LABEL_SIZE_KEEP_MAGIC {
        return Err(Error::invalid(
            "label-size filter: keep-set reduction has the wrong magic",
        ));
    }
    let labels = usize::try_from(words[1]).map_err(|_| {
        Error::invalid("label-size filter: keep-set label count does not fit usize")
    })?;
    if words.len() != 2 + labels {
        return Err(Error::invalid(format!(
            "label-size filter: keep-set declares {labels} labels but has {} words",
            words.len()
        )));
    }
    let mut keep = HashSet::with_capacity(labels);
    for &word in &words[2..] {
        let label = u32::try_from(word).map_err(|_| {
            Error::invalid("label-size filter: keep-set label id does not fit uint32")
        })?;
        if label == 0 {
            return Err(Error::invalid(
                "label-size filter: keep-set contains background label 0",
            ));
        }
        keep.insert(label);
    }
    Ok(keep)
}

pub struct LabelBackgroundRegionsOp {
    name: &'static str,
    stream: String,
    lifecycle: Lifecycle,
    connectivity: Connectivity,
}

impl LabelBackgroundRegionsOp {
    pub fn new(name: &'static str, stream: impl Into<String>, lifecycle: Lifecycle) -> Self {
        Self {
            name,
            stream: stream.into(),
            lifecycle,
            connectivity: Connectivity::Faces,
        }
    }

    pub fn connecting(mut self, connectivity: Connectivity) -> Self {
        self.connectivity = connectivity;
        self
    }
}

impl FragmentOp for LabelBackgroundRegionsOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        true
    }

    fn writes_pixels(&self) -> bool {
        false
    }

    fn outputs(&self) -> Vec<crate::fragment::FragmentOutput> {
        vec![crate::fragment::FragmentOutput::new(
            self.stream.clone(),
            self.lifecycle,
            crate::fragment::Coverage::EveryBlock,
        )
        .sized(crate::fragment::SidecarSize::component_report())]
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = at.pixels()? else {
            return Ok(BlockOutput::fragment(
                self.stream.clone(),
                RegionMoments::empty().encode(),
            ));
        };
        let mask = as_mask(pixels)?;
        let mut labels = Array3::<u32>::zeros(mask.raw_dim());
        let count = label_background_into_with(mask.view(), self.connectivity, labels.view_mut())?;
        let moments = moments_of_labels(labels.view(), count, at.at.offset)?;
        let report = RegionMoments::of(labels.view(), count, moments)?;
        Ok(BlockOutput::fragment(self.stream.clone(), report.encode()))
    }
}

pub struct ApplyRemoveSmallHolesOp {
    name: &'static str,
    stream: String,
    phase: usize,
    area_threshold: u64,
    lattice: [usize; 3],
    volume: [usize; 3],
    connectivity: Connectivity,
    mask: ImageId,
    mask_dtype: Dtype,
}

impl ApplyRemoveSmallHolesOp {
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        phase: impl Into<Phase>,
        area_threshold: u64,
        lattice: [usize; 3],
        volume: [usize; 3],
        mask: impl Into<ImageId>,
        mask_dtype: Dtype,
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            phase: phase.into().index(),
            area_threshold,
            lattice,
            volume,
            connectivity: Connectivity::Faces,
            mask: mask.into(),
            mask_dtype,
        }
    }

    pub fn connecting(mut self, connectivity: Connectivity) -> Self {
        self.connectivity = connectivity;
        self
    }
}

impl FragmentOp for ApplyRemoveSmallHolesOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        false
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::Bool
    }

    fn barrier(&self) -> bool {
        true
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(self.stream.clone(), self.phase).with_reach([0, 0, 0])]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.mask).holding(self.mask_dtype)]
    }

    fn gathers(&self) -> bool {
        false
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let mut reports = BTreeMap::new();
        for (key, bytes) in at.fragments(&self.stream)? {
            reports.insert(key.block, RegionMoments::decode(&bytes)?);
        }
        let index = LabelIndex::build(&reports, at.grid.blocks_per_axis(), |report| report.labels)?;
        let gathered = index.gather(
            &reports,
            |report| &report.moments,
            super::detect::Moments::EMPTY,
        );
        let mut sets = Union::new(index.total());
        walk_seams_with(
            &reports,
            at.grid.blocks_per_axis(),
            &index,
            self.connectivity,
            |report| &report.faces,
            |a, b| sets.union(a, b),
        )?;
        let mut root_moments = vec![super::detect::Moments::EMPTY; index.total()];
        for (node, moments) in gathered.iter().enumerate() {
            let root = sets.find(node);
            root_moments[root].merge(moments)?;
        }
        let root_fill: Vec<bool> = root_moments
            .iter()
            .map(|moments| {
                let Some((low, high)) = moments.bounds() else {
                    return false;
                };
                let touches_border =
                    (0..3).any(|axis| low[axis] == 0 || high[axis] + 1 == self.volume[axis]);
                !touches_border && moments.count < self.area_threshold
            })
            .collect();
        let fill = index.per_block(&mut sets, &root_fill);
        encode_block_flags(&fill, at.grid.blocks_per_axis(), COMPONENT_MASK_MAGIC)
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "small-hole cleanup rewrites a declared mask source and is applied through \
             `apply_with`."
                .to_string(),
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = sources.get(self.mask.index())? else {
            return Ok(BlockOutput::nothing());
        };
        let mask = as_mask(pixels)?;
        let mut labels = Array3::<u32>::zeros(mask.raw_dim());
        label_background_into_with(mask.view(), self.connectivity, labels.view_mut())?;
        let fill = decode_block_flags_for(
            at.reduced,
            self.lattice,
            at.index,
            COMPONENT_MASK_MAGIC,
            COMPONENT_MASK_NOUN,
        )?;
        let mut out = Voxels::zeros(
            Dtype::Bool,
            [labels.shape()[0], labels.shape()[1], labels.shape()[2]],
        )?;
        fill_small_holes_from_labels(labels.view(), &fill, out.view_mut::<bool>()?)?;
        Ok(BlockOutput::nothing().with_pixels(BlockBuf::Array(out)))
    }
}

/// Fill background components with fewer than `area_threshold` voxels.
///
/// Components that reach the volume outside are never holes and are not filled.
pub fn remove_small_holes_into(
    mask: ArrayView3<'_, bool>,
    connectivity: Connectivity,
    area_threshold: u64,
    out: ArrayViewMut3<'_, bool>,
) -> Result<()> {
    shapes_agree(mask.shape(), out.shape(), "remove_small_holes_into")?;
    let volume = [mask.shape()[0], mask.shape()[1], mask.shape()[2]];
    let mut labels = Array3::<u32>::zeros(mask.raw_dim());
    let count = label_background_into_with(mask, connectivity, labels.view_mut())?;
    let outside = outside_flags(labels.view(), count, [0, 0, 0], volume, volume);
    let sizes = label_sizes(labels.view(), count)?;
    let fill: Vec<bool> = outside
        .iter()
        .zip(sizes)
        .map(|(&touches_outside, size)| !touches_outside && size < area_threshold)
        .collect();
    fill_small_holes_from_labels(labels.view(), &fill, out)
}

pub fn append_remove_small_holes_phases(
    plan: &mut PlanBuilder,
    stream: impl Into<String>,
    lifecycle: Lifecycle,
    connectivity: Connectivity,
    area_threshold: u64,
) -> Result<Phase> {
    let stream = stream.into();
    let mask = ImageId::from(plan.n_phases());
    let mask_dtype = plan.reads();
    let labels = plan.fragments(
        LabelBackgroundRegionsOp::new(
            "remove-small-holes background labelling",
            stream.clone(),
            lifecycle,
        )
        .connecting(connectivity),
    )?;
    let lattice = plan.grid().blocks_per_axis();
    let volume = plan.grid().volume();
    plan.fragments(
        ApplyRemoveSmallHolesOp::new(
            "remove-small-holes rewrite",
            stream,
            labels,
            area_threshold,
            lattice,
            volume,
            mask,
            mask_dtype,
        )
        .connecting(connectivity),
    )
}

/// Expand non-zero labels into nearby zero-valued voxels by Euclidean distance.
///
/// A tie is resolved by the smaller label value, then lexicographic source
/// coordinate. Existing labels are copied unchanged.
pub fn expand_labels_into<T>(
    labels: ArrayView3<'_, T>,
    distance: f64,
    mut out: ArrayViewMut3<'_, T>,
) -> Result<()>
where
    T: Copy + Default + PartialEq + Ord,
{
    shapes_agree(labels.shape(), out.shape(), "expand_labels_into")?;
    if !distance.is_finite() || distance < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "expand_labels_into needs a finite non-negative distance, got {distance}"
        )));
    }
    let zero = T::default();
    let radius = distance.floor() as isize;
    let limit2 = distance * distance;
    let shape = [labels.shape()[0], labels.shape()[1], labels.shape()[2]];
    let sources: Vec<([usize; 3], T)> = labels
        .indexed_iter()
        .filter_map(|((i, j, k), &label)| (label != zero).then_some(([i, j, k], label)))
        .collect();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let current = labels[[i, j, k]];
                if current != zero {
                    out[[i, j, k]] = current;
                    continue;
                }
                let mut best: Option<(f64, T, [usize; 3])> = None;
                for &(source, label) in &sources {
                    if (source[0] as isize - i as isize).abs() > radius
                        || (source[1] as isize - j as isize).abs() > radius
                        || (source[2] as isize - k as isize).abs() > radius
                    {
                        continue;
                    }
                    let d0 = source[0] as f64 - i as f64;
                    let d1 = source[1] as f64 - j as f64;
                    let d2 = source[2] as f64 - k as f64;
                    let distance2 = d0 * d0 + d1 * d1 + d2 * d2;
                    if distance2 > limit2 {
                        continue;
                    }
                    let candidate = (distance2, label, source);
                    if best.map(|held| candidate < held).unwrap_or(true) {
                        best = Some(candidate);
                    }
                }
                out[[i, j, k]] = best.map(|(_, label, _)| label).unwrap_or(zero);
            }
        }
    }
    Ok(())
}

pub struct ExpandLabelsOp {
    name: &'static str,
    distance: f64,
    cost: f64,
}

impl ExpandLabelsOp {
    pub fn new(name: &'static str, distance: f64) -> Result<Self> {
        validate_expand_distance(distance)?;
        Ok(Self {
            name,
            distance,
            cost: expand_labels_cost(distance),
        })
    }

    pub fn distance(&self) -> f64 {
        self.distance
    }

    pub fn with_cost(mut self, cost: f64) -> Self {
        self.cost = cost;
        self
    }

    fn radius(&self) -> usize {
        self.distance.floor() as usize
    }
}

impl BlockOp for ExpandLabelsOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        self.radius()
    }

    fn reach_spec(&self, _volume: [usize; 3]) -> Reach {
        Reach::symmetric([self.radius(); 3])
    }

    fn slicing(&self) -> Slicing {
        Slicing::Stencil
    }

    fn accepts(&self, dtype: Dtype) -> bool {
        matches!(
            dtype,
            Dtype::U8
                | Dtype::U16
                | Dtype::U32
                | Dtype::U64
                | Dtype::I8
                | Dtype::I16
                | Dtype::I32
                | Dtype::I64
        )
    }

    fn produces(&self, input: Dtype) -> Dtype {
        input
    }

    fn apply(&self, input: &Voxels, out: &mut Voxels, _at: &Anchor) -> Result<()> {
        macro_rules! run {
            ($ty:ty) => {
                expand_labels_into(input.view::<$ty>()?, self.distance, out.view_mut::<$ty>()?)
            };
        }
        match input.dtype() {
            Dtype::U8 => run!(u8),
            Dtype::U16 => run!(u16),
            Dtype::U32 => run!(u32),
            Dtype::U64 => run!(u64),
            Dtype::I8 => run!(i8),
            Dtype::I16 => run!(i16),
            Dtype::I32 => run!(i32),
            Dtype::I64 => run!(i64),
            dtype => Err(Error::InvalidArgument(format!(
                "{} accepts integer label images, not {}",
                self.name,
                dtype.numpy_name()
            ))),
        }
    }

    fn cost_per_voxel(&self) -> f64 {
        self.cost
    }
}

pub fn append_expand_labels_phase(plan: &mut PlanBuilder, distance: f64) -> Result<Phase> {
    plan.pixels(Chain::op(ExpandLabelsOp::new("expand labels", distance)?))
}

fn validate_expand_distance(distance: f64) -> Result<()> {
    if !distance.is_finite() || distance < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "expand labels needs a finite non-negative distance, got {distance}"
        )));
    }
    Ok(())
}

fn expand_labels_cost(distance: f64) -> f64 {
    let width = 2.0 * distance.floor() + 1.0;
    width * width * width * EXPAND_LABELS_COST_PER_CANDIDATE
}

const EXPAND_LABELS_COST_PER_CANDIDATE: f64 = 2.0;

/// A ring of background voxels around each label: local background and cytoplasmic rings.
///
/// Every zero voxel whose nearest label voxel lies at Euclidean distance `d` with
/// `inner < d <= outer` (voxel units) takes that label; every other voxel, labelled ones
/// included, is zero. Ties are resolved like [`expand_labels_into`]: smaller label, then
/// lexicographic source coordinate. Ring voxels keep the object's label, so a measurement of
/// the ring image joins its object's row by label.
///
/// - Local background: `inner` a few voxels (a gap clear of the object's blurred edge),
///   `outer` a few more. Because a voxel takes its *nearest* label, the gap also keeps every
///   ring voxel more than `inner` from every other object.
/// - Cytoplasmic ring around a nucleus label (translocation reporters): `inner = 0`,
///   `outer` = ring width.
pub fn ring_labels_into<T>(
    labels: ArrayView3<'_, T>,
    inner: f64,
    outer: f64,
    mut out: ArrayViewMut3<'_, T>,
) -> Result<()>
where
    T: Copy + Default + PartialEq + Ord,
{
    shapes_agree(labels.shape(), out.shape(), "ring_labels_into")?;
    validate_ring(inner, outer)?;
    let zero = T::default();
    let radius = outer.floor() as isize;
    let (inner2, outer2) = (inner * inner, outer * outer);
    let shape = [
        labels.shape()[0] as isize,
        labels.shape()[1] as isize,
        labels.shape()[2] as isize,
    ];
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let here = [i as usize, j as usize, k as usize];
                if labels[here] != zero {
                    out[here] = zero;
                    continue;
                }
                // Nearest label voxel in the window, by (distance², label, source).
                let mut best: Option<(isize, T, [isize; 3])> = None;
                for a in (i - radius).max(0)..=(i + radius).min(shape[0] - 1) {
                    for b in (j - radius).max(0)..=(j + radius).min(shape[1] - 1) {
                        for c in (k - radius).max(0)..=(k + radius).min(shape[2] - 1) {
                            let label = labels[[a as usize, b as usize, c as usize]];
                            if label == zero {
                                continue;
                            }
                            let distance2 =
                                (a - i) * (a - i) + (b - j) * (b - j) + (c - k) * (c - k);
                            if distance2 as f64 > outer2 {
                                continue;
                            }
                            let candidate = (distance2, label, [a, b, c]);
                            if best.map(|held| candidate < held).unwrap_or(true) {
                                best = Some(candidate);
                            }
                        }
                    }
                }
                out[here] = match best {
                    Some((distance2, label, _)) if distance2 as f64 > inner2 => label,
                    _ => zero,
                };
            }
        }
    }
    Ok(())
}

/// [`ring_labels_into`] as a stencil op over an integer label image.
pub struct RingLabelsOp {
    name: &'static str,
    inner: f64,
    outer: f64,
    cost: f64,
}

impl RingLabelsOp {
    pub fn new(name: &'static str, inner: f64, outer: f64) -> Result<Self> {
        validate_ring(inner, outer)?;
        Ok(Self {
            name,
            inner,
            outer,
            cost: expand_labels_cost(outer),
        })
    }

    pub fn inner(&self) -> f64 {
        self.inner
    }

    pub fn outer(&self) -> f64 {
        self.outer
    }

    fn radius(&self) -> usize {
        self.outer.floor() as usize
    }
}

impl BlockOp for RingLabelsOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        self.radius()
    }

    fn reach_spec(&self, _volume: [usize; 3]) -> Reach {
        Reach::symmetric([self.radius(); 3])
    }

    fn slicing(&self) -> Slicing {
        Slicing::Stencil
    }

    fn accepts(&self, dtype: Dtype) -> bool {
        matches!(
            dtype,
            Dtype::U8
                | Dtype::U16
                | Dtype::U32
                | Dtype::U64
                | Dtype::I8
                | Dtype::I16
                | Dtype::I32
                | Dtype::I64
        )
    }

    fn produces(&self, input: Dtype) -> Dtype {
        input
    }

    fn apply(&self, input: &Voxels, out: &mut Voxels, _at: &Anchor) -> Result<()> {
        macro_rules! run {
            ($ty:ty) => {
                ring_labels_into(
                    input.view::<$ty>()?,
                    self.inner,
                    self.outer,
                    out.view_mut::<$ty>()?,
                )
            };
        }
        match input.dtype() {
            Dtype::U8 => run!(u8),
            Dtype::U16 => run!(u16),
            Dtype::U32 => run!(u32),
            Dtype::U64 => run!(u64),
            Dtype::I8 => run!(i8),
            Dtype::I16 => run!(i16),
            Dtype::I32 => run!(i32),
            Dtype::I64 => run!(i64),
            dtype => Err(Error::InvalidArgument(format!(
                "{} accepts integer label images, not {}",
                self.name,
                dtype.numpy_name()
            ))),
        }
    }

    fn cost_per_voxel(&self) -> f64 {
        self.cost
    }
}

pub fn append_ring_labels_phase(plan: &mut PlanBuilder, inner: f64, outer: f64) -> Result<Phase> {
    plan.pixels(Chain::op(RingLabelsOp::new("ring labels", inner, outer)?))
}

fn validate_ring(inner: f64, outer: f64) -> Result<()> {
    if !inner.is_finite() || !outer.is_finite() || inner < 0.0 || outer <= inner {
        return Err(Error::InvalidArgument(format!(
            "ring labels needs finite distances with 0 <= inner < outer, got inner {inner} \
             and outer {outer}"
        )));
    }
    Ok(())
}

const OBJECT_DISTANCE_SAMPLES_MAGIC: u64 = 0x4f44_5052_5341_4d50;
const OBJECT_DISTANCE_REMOVE_MAGIC: u64 = 0x4f44_5052_524d_4f56;
const OBJECT_DISTANCE_NOUN: &str = "an object-distance pruning reduction";

pub struct ObjectDistanceSamplesOp {
    name: &'static str,
    stream: String,
    lifecycle: Lifecycle,
}

impl ObjectDistanceSamplesOp {
    pub fn new(name: &'static str, stream: impl Into<String>, lifecycle: Lifecycle) -> Self {
        Self {
            name,
            stream: stream.into(),
            lifecycle,
        }
    }
}

impl FragmentOp for ObjectDistanceSamplesOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        true
    }

    fn writes_pixels(&self) -> bool {
        false
    }

    fn outputs(&self) -> Vec<crate::fragment::FragmentOutput> {
        vec![crate::fragment::FragmentOutput::new(
            self.stream.clone(),
            self.lifecycle,
            crate::fragment::Coverage::EveryBlock,
        )
        .sized(crate::fragment::SidecarSize::per_read_voxel(16, 40))]
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        let BlockBuf::Array(pixels) = at.pixels()? else {
            return Ok(BlockOutput::fragment(
                self.stream.clone(),
                encode_object_distance_samples(&[]),
            ));
        };
        let samples = object_distance_samples_from_voxels(pixels, at.at.offset)?;
        Ok(BlockOutput::fragment(
            self.stream.clone(),
            encode_object_distance_samples(&samples),
        ))
    }
}

pub struct ApplyObjectDistancePruneOp {
    name: &'static str,
    stream: String,
    phase: usize,
    distance: f64,
    labels: ImageId,
    labels_dtype: Dtype,
}

impl ApplyObjectDistancePruneOp {
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        phase: impl Into<Phase>,
        distance: f64,
        labels: impl Into<ImageId>,
        labels_dtype: Dtype,
    ) -> Result<Self> {
        validate_expand_distance(distance)?;
        Ok(Self {
            name,
            stream: stream.into(),
            phase: phase.into().index(),
            distance,
            labels: labels.into(),
            labels_dtype,
        })
    }
}

impl FragmentOp for ApplyObjectDistancePruneOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn reads_pixels(&self) -> bool {
        false
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, input: Dtype) -> Dtype {
        input
    }

    fn barrier(&self) -> bool {
        true
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(self.stream.clone(), self.phase).with_reach([0, 0, 0])]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.labels).holding(self.labels_dtype)]
    }

    fn gathers(&self) -> bool {
        false
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let mut by_label: HashMap<i128, Vec<[usize; 3]>> = HashMap::new();
        at.stream_fragments(&self.stream, &mut |_key, bytes| {
            for (label, position) in decode_object_distance_samples(bytes)? {
                by_label.entry(label).or_default().push(position);
            }
            Ok(())
        })?;
        let radius = self.distance.floor() as isize;
        let limit2 = self.distance * self.distance;
        let mut labels: Vec<i128> = by_label.keys().copied().collect();
        labels.sort_unstable();
        let mut remove = HashSet::new();
        for (left_index, &left) in labels.iter().enumerate() {
            for &right in &labels[left_index + 1..] {
                if remove.contains(&left) || remove.contains(&right) {
                    continue;
                }
                if labels_are_close(&by_label[&left], &by_label[&right], radius, limit2) {
                    remove.insert(right);
                }
            }
        }
        let mut remove: Vec<i128> = remove.into_iter().collect();
        remove.sort_unstable();
        encode_object_distance_remove(&remove)
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "object-distance pruning rewrites a declared label source and is applied through \
             `apply_with`."
                .to_string(),
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let labels = sources.get(self.labels.index())?.as_array()?;
        let remove = decode_object_distance_remove(at.reduced)?;
        let shape = labels.shape();
        let mut out = Voxels::zeros(self.labels_dtype, [shape[0], shape[1], shape[2]])?;
        prune_labels_by_encoded_set(labels, &remove, &mut out)?;
        Ok(BlockOutput::nothing().with_pixels(BlockBuf::Array(out)))
    }
}

pub fn append_object_distance_prune_phases(
    plan: &mut PlanBuilder,
    stream: impl Into<String>,
    lifecycle: Lifecycle,
    distance: f64,
) -> Result<Phase> {
    let stream = stream.into();
    let labels = ImageId::from(plan.n_phases());
    let labels_dtype = plan.reads();
    let samples = plan.fragments(ObjectDistanceSamplesOp::new(
        "object-distance label samples",
        stream.clone(),
        lifecycle,
    ))?;
    plan.fragments(ApplyObjectDistancePruneOp::new(
        "object-distance prune rewrite",
        stream,
        samples,
        distance,
        labels,
        labels_dtype,
    )?)
}

fn object_distance_samples_from_voxels(
    pixels: &Voxels,
    offset: [usize; 3],
) -> Result<Vec<(i128, [usize; 3])>> {
    macro_rules! run_signed {
        ($ty:ty) => {{
            let labels = pixels.view::<$ty>()?;
            let mut samples = Vec::new();
            for ((i, j, k), &label) in labels.indexed_iter() {
                if label != 0 {
                    samples.push((label as i128, [offset[0] + i, offset[1] + j, offset[2] + k]));
                }
            }
            Ok(samples)
        }};
    }
    macro_rules! run_unsigned {
        ($ty:ty) => {{
            let labels = pixels.view::<$ty>()?;
            let mut samples = Vec::new();
            for ((i, j, k), &label) in labels.indexed_iter() {
                if label != 0 {
                    let label = i128::try_from(label).map_err(|_| {
                        Error::InvalidArgument(format!(
                            "object-distance pruning cannot encode label value {label}"
                        ))
                    })?;
                    samples.push((label, [offset[0] + i, offset[1] + j, offset[2] + k]));
                }
            }
            Ok(samples)
        }};
    }
    match pixels.dtype() {
        Dtype::U8 => run_unsigned!(u8),
        Dtype::U16 => run_unsigned!(u16),
        Dtype::U32 => run_unsigned!(u32),
        Dtype::U64 => run_unsigned!(u64),
        Dtype::I8 => run_signed!(i8),
        Dtype::I16 => run_signed!(i16),
        Dtype::I32 => run_signed!(i32),
        Dtype::I64 => run_signed!(i64),
        dtype => Err(Error::InvalidArgument(format!(
            "object-distance pruning accepts integer label images, not {}",
            dtype.numpy_name()
        ))),
    }
}

fn prune_labels_by_encoded_set(
    labels: &Voxels,
    remove: &HashSet<i128>,
    out: &mut Voxels,
) -> Result<()> {
    macro_rules! run_signed {
        ($ty:ty) => {{
            let labels = labels.view::<$ty>()?;
            let mut out = out.view_mut::<$ty>()?;
            for (slot, &label) in out.iter_mut().zip(labels.iter()) {
                *slot = if label != 0 && remove.contains(&(label as i128)) {
                    0
                } else {
                    label
                };
            }
            Ok(())
        }};
    }
    macro_rules! run_unsigned {
        ($ty:ty) => {{
            let labels = labels.view::<$ty>()?;
            let mut out = out.view_mut::<$ty>()?;
            for (slot, &label) in out.iter_mut().zip(labels.iter()) {
                let encoded = i128::try_from(label).ok();
                *slot = if encoded
                    .map(|value| remove.contains(&value))
                    .unwrap_or(false)
                {
                    0
                } else {
                    label
                };
            }
            Ok(())
        }};
    }
    match labels.dtype() {
        Dtype::U8 => run_unsigned!(u8),
        Dtype::U16 => run_unsigned!(u16),
        Dtype::U32 => run_unsigned!(u32),
        Dtype::U64 => run_unsigned!(u64),
        Dtype::I8 => run_signed!(i8),
        Dtype::I16 => run_signed!(i16),
        Dtype::I32 => run_signed!(i32),
        Dtype::I64 => run_signed!(i64),
        dtype => Err(Error::InvalidArgument(format!(
            "object-distance pruning accepts integer label images, not {}",
            dtype.numpy_name()
        ))),
    }
}

fn encode_object_distance_samples(samples: &[(i128, [usize; 3])]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(16 + samples.len() * 40);
    bytes.extend_from_slice(&OBJECT_DISTANCE_SAMPLES_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&(samples.len() as u64).to_le_bytes());
    for &(label, at) in samples {
        bytes.extend_from_slice(&label.to_le_bytes());
        for coordinate in at {
            bytes.extend_from_slice(&(coordinate as u64).to_le_bytes());
        }
    }
    bytes
}

fn decode_object_distance_samples(bytes: &[u8]) -> Result<Vec<(i128, [usize; 3])>> {
    let mut cursor = ObjectDistanceCursor::new(bytes, "object-distance label samples");
    cursor.expect_magic(OBJECT_DISTANCE_SAMPLES_MAGIC)?;
    let count = cursor.take_u64()? as usize;
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let label = cursor.take_i128()?;
        let at = [
            cursor.take_u64()? as usize,
            cursor.take_u64()? as usize,
            cursor.take_u64()? as usize,
        ];
        samples.push((label, at));
    }
    cursor.expect_end()?;
    Ok(samples)
}

fn encode_object_distance_remove(labels: &[i128]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(16 + labels.len() * 16);
    bytes.extend_from_slice(&OBJECT_DISTANCE_REMOVE_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&(labels.len() as u64).to_le_bytes());
    for &label in labels {
        bytes.extend_from_slice(&label.to_le_bytes());
    }
    Ok(bytes)
}

fn decode_object_distance_remove(bytes: &[u8]) -> Result<HashSet<i128>> {
    let mut cursor = ObjectDistanceCursor::new(bytes, OBJECT_DISTANCE_NOUN);
    cursor.expect_magic(OBJECT_DISTANCE_REMOVE_MAGIC)?;
    let count = cursor.take_u64()? as usize;
    let mut labels = HashSet::with_capacity(count);
    for _ in 0..count {
        labels.insert(cursor.take_i128()?);
    }
    cursor.expect_end()?;
    Ok(labels)
}

struct ObjectDistanceCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
    noun: &'static str,
}

impl<'a> ObjectDistanceCursor<'a> {
    fn new(bytes: &'a [u8], noun: &'static str) -> Self {
        Self {
            bytes,
            offset: 0,
            noun,
        }
    }

    fn expect_magic(&mut self, expected: u64) -> Result<()> {
        let found = self.take_u64()?;
        if found != expected {
            return Err(Error::InvalidArgument(format!(
                "{} has magic {found:#x}, expected {expected:#x}",
                self.noun
            )));
        }
        Ok(())
    }

    fn take_u64(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().expect("eight bytes")))
    }

    fn take_i128(&mut self) -> Result<i128> {
        let bytes = self.take(16)?;
        Ok(i128::from_le_bytes(
            bytes.try_into().expect("sixteen bytes"),
        ))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or_else(|| Error::InvalidArgument(format!("{} cursor overflowed", self.noun)))?;
        if end > self.bytes.len() {
            return Err(Error::InvalidArgument(format!(
                "{} ended early at byte {}, needed {} more byte(s)",
                self.noun, self.offset, len
            )));
        }
        let out = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(out)
    }

    fn expect_end(&self) -> Result<()> {
        if self.offset != self.bytes.len() {
            return Err(Error::InvalidArgument(format!(
                "{} has {} trailing byte(s)",
                self.noun,
                self.bytes.len() - self.offset
            )));
        }
        Ok(())
    }
}

fn labels_touching_border_on_axes(
    labels: ArrayView3<'_, u32>,
    count: u32,
    axes: [bool; 3],
) -> Result<Vec<bool>> {
    let mut touching = vec![false; count as usize];
    let shape = labels.shape();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let touches_selected_axis = (axes[0] && (i == 0 || i + 1 == shape[0]))
                    || (axes[1] && (j == 0 || j + 1 == shape[1]))
                    || (axes[2] && (k == 0 || k + 1 == shape[2]));
                if !touches_selected_axis {
                    continue;
                }
                let label = labels[[i, j, k]];
                if label == 0 {
                    continue;
                }
                *touching.get_mut(label as usize - 1).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "label {label} is outside the {count} label(s) this array was said to hold"
                    ))
                })? = true;
            }
        }
    }
    Ok(touching)
}

fn label_set_touching_border_on_axes(labels: ArrayView3<'_, u32>, axes: [bool; 3]) -> HashSet<u32> {
    let mut touching = HashSet::<u32>::new();
    let shape = labels.shape();
    for z in 0..shape[0] {
        for y in 0..shape[1] {
            for x in 0..shape[2] {
                let touches_selected_axis = (axes[0] && (z == 0 || z + 1 == shape[0]))
                    || (axes[1] && (y == 0 || y + 1 == shape[1]))
                    || (axes[2] && (x == 0 || x + 1 == shape[2]));
                if !touches_selected_axis {
                    continue;
                }
                let label = labels[[z, y, x]];
                if label != 0 {
                    touching.insert(label);
                }
            }
        }
    }
    touching
}

fn label_sizes(labels: ArrayView3<'_, u32>, count: u32) -> Result<Vec<u64>> {
    let mut sizes = vec![0u64; count as usize];
    for &label in labels {
        if label == 0 {
            continue;
        }
        *sizes.get_mut(label as usize - 1).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "label {label} is outside the {count} label(s) this array was said to hold"
            ))
        })? += 1;
    }
    Ok(sizes)
}

fn rewrite_labels_by_keep(
    labels: ArrayView3<'_, u32>,
    keep: &[bool],
    mut out: ArrayViewMut3<'_, bool>,
) -> Result<()> {
    for (slot, &label) in out.iter_mut().zip(labels.iter()) {
        *slot = if label == 0 {
            false
        } else {
            *keep.get(label as usize - 1).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "label {label} has no entry in a {}-label keep map",
                    keep.len()
                ))
            })?
        };
    }
    Ok(())
}

fn fill_small_holes_from_labels(
    labels: ArrayView3<'_, u32>,
    fill: &[bool],
    mut out: ArrayViewMut3<'_, bool>,
) -> Result<()> {
    for (slot, &label) in out.iter_mut().zip(labels.iter()) {
        *slot = if label == 0 {
            true
        } else {
            *fill.get(label as usize - 1).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "label {label} has no entry in a {}-label fill map",
                    fill.len()
                ))
            })?
        };
    }
    Ok(())
}

/// Labels whose distance to another object is below `distance`, grouped by
/// victim label.
///
/// This is the data-level priority rule for object-distance pruning: when two
/// labelled objects are too close, the larger label is the victim, so the answer
/// is deterministic and independent of pair enumeration order.
pub fn object_distance_prune_set<T>(labels: ArrayView3<'_, T>, distance: f64) -> Result<HashSet<T>>
where
    T: Copy + Default + Eq + Ord + std::hash::Hash,
{
    if !distance.is_finite() || distance < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "object distance pruning needs a finite non-negative distance, got {distance}"
        )));
    }
    let zero = T::default();
    let radius = distance.floor() as isize;
    let limit2 = distance * distance;
    let mut by_label: HashMap<T, Vec<[usize; 3]>> = HashMap::new();
    for ((i, j, k), &label) in labels.indexed_iter() {
        if label != zero {
            by_label.entry(label).or_default().push([i, j, k]);
        }
    }
    let mut labels_sorted: Vec<T> = by_label.keys().copied().collect();
    labels_sorted.sort();
    let mut remove = HashSet::new();
    for (left_index, &left) in labels_sorted.iter().enumerate() {
        for &right in &labels_sorted[left_index + 1..] {
            if remove.contains(&left) || remove.contains(&right) {
                continue;
            }
            if labels_are_close(&by_label[&left], &by_label[&right], radius, limit2) {
                remove.insert(right);
            }
        }
    }
    Ok(remove)
}

/// Remove labels selected by [`object_distance_prune_set`].
pub fn prune_by_object_distance_into<T>(
    labels: ArrayView3<'_, T>,
    distance: f64,
    mut out: ArrayViewMut3<'_, T>,
) -> Result<()>
where
    T: Copy + Default + Eq + Ord + std::hash::Hash,
{
    shapes_agree(labels.shape(), out.shape(), "prune_by_object_distance_into")?;
    let remove = object_distance_prune_set(labels, distance)?;
    let zero = T::default();
    for (slot, &label) in out.iter_mut().zip(labels.iter()) {
        *slot = if remove.contains(&label) { zero } else { label };
    }
    Ok(())
}

fn labels_are_close(left: &[[usize; 3]], right: &[[usize; 3]], radius: isize, limit2: f64) -> bool {
    left.iter().any(|a| {
        right.iter().any(|b| {
            if (a[0] as isize - b[0] as isize).abs() > radius
                || (a[1] as isize - b[1] as isize).abs() > radius
                || (a[2] as isize - b[2] as isize).abs() > radius
            {
                return false;
            }
            let d0 = a[0] as f64 - b[0] as f64;
            let d1 = a[1] as f64 - b[1] as f64;
            let d2 = a[2] as f64 - b[2] as f64;
            d0 * d0 + d1 * d1 + d2 * d2 <= limit2
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_border_removes_only_components_touching_a_face() {
        let mut mask = Array3::from_elem((5, 5, 3), false);
        mask[[0, 2, 1]] = true;
        mask[[1, 2, 1]] = true;
        mask[[3, 3, 1]] = true;
        let mut out = Array3::from_elem(mask.raw_dim(), true);
        clear_border_into(mask.view(), Connectivity::Faces, out.view_mut()).unwrap();
        assert!(!out[[0, 2, 1]]);
        assert!(!out[[1, 2, 1]]);
        assert!(out[[3, 3, 1]]);
    }

    #[test]
    fn small_objects_and_small_holes_use_connected_component_sizes() {
        let mut mask = Array3::from_elem((5, 5, 3), false);
        mask[[1, 1, 1]] = true;
        mask[[3, 2, 1]] = true;
        mask[[3, 3, 1]] = true;
        let mut out = Array3::from_elem(mask.raw_dim(), true);
        remove_small_objects_into(mask.view(), Connectivity::Faces, 2, out.view_mut()).unwrap();
        assert!(!out[[1, 1, 1]]);
        assert!(out[[3, 2, 1]]);
        assert!(out[[3, 3, 1]]);

        let mut solid = Array3::from_elem((5, 5, 3), true);
        solid[[2, 2, 1]] = false;
        solid[[0, 0, 1]] = false;
        let mut filled = Array3::from_elem(solid.raw_dim(), false);
        remove_small_holes_into(solid.view(), Connectivity::Faces, 2, filled.view_mut()).unwrap();
        assert!(filled[[2, 2, 1]], "the enclosed one-voxel hole is filled");
        assert!(!filled[[0, 0, 1]], "outside background is not a hole");
    }

    #[test]
    fn expand_labels_uses_distance_and_deterministic_ties() {
        let mut labels = Array3::from_elem((5, 1, 1), 0u16);
        labels[[1, 0, 0]] = 2;
        labels[[3, 0, 0]] = 1;
        let mut out = Array3::from_elem(labels.raw_dim(), 0u16);
        expand_labels_into(labels.view(), 1.0, out.view_mut()).unwrap();
        assert_eq!(
            out.iter().copied().collect::<Vec<_>>(),
            vec![2, 2, 1, 1, 1],
            "the middle voxel is equally close to both labels and takes the smaller label"
        );
    }

    #[test]
    fn ring_labels_keep_a_gap_take_the_nearest_label_and_clear_the_objects() {
        // Two single-voxel objects on a row: 3 at x=2 and 5 at x=9.
        let mut labels = Array3::from_elem((1, 1, 12), 0u16);
        labels[[0, 0, 2]] = 3;
        labels[[0, 0, 9]] = 5;
        let mut out = Array3::from_elem(labels.raw_dim(), 9u16);
        ring_labels_into(labels.view(), 1.0, 3.0, out.view_mut()).unwrap();
        assert_eq!(
            out.iter().copied().collect::<Vec<_>>(),
            // x:  0  1  2  3  4  5  6  7  8  9 10 11
            vec![3, 0, 0, 0, 3, 3, 5, 5, 0, 0, 0, 5],
            "distance 1 is the gap, (1, 3] the ring, objects cleared, nearest label wins"
        );

        // inner = 0: a ring that starts at the object's edge (a cytoplasmic ring).
        let mut disc = Array3::from_elem((1, 9, 9), 0u32);
        disc[[0, 4, 4]] = 7;
        let mut ring = Array3::from_elem(disc.raw_dim(), 0u32);
        ring_labels_into(disc.view(), 0.0, 1.5, ring.view_mut()).unwrap();
        assert_eq!(
            ring.iter().filter(|&&v| v == 7).count(),
            8,
            "the 8-neighbourhood"
        );
        assert_eq!(ring[[0, 4, 4]], 0);

        // The stencil op gives the same answer as the function.
        let op = RingLabelsOp::new("ring labels", 0.0, 1.5).unwrap();
        assert_eq!(op.reach(1, 9), 1);
        let input: Voxels = disc.clone().into();
        let mut planned = Voxels::zeros(Dtype::U32, input.shape()).unwrap();
        op.apply(&input, &mut planned, &Anchor::whole(input.shape()))
            .unwrap();
        assert_eq!(planned.view::<u32>().unwrap(), ring.view());

        for (inner, outer) in [(-1.0, 2.0), (2.0, 2.0), (0.0, f64::NAN)] {
            assert!(RingLabelsOp::new("ring labels", inner, outer).is_err());
        }
    }

    /// A ring of `outer` (Chebyshev radius 4) around a ring of `inner`
    /// (radius 2) with a one-pixel hole at the centre, plus a second object
    /// touching the image border.
    fn nested_rings(outer: u32, inner: u32) -> Array3<u32> {
        let n = 11;
        let mut labels = Array3::<u32>::zeros((1, n, n + 2));
        for y in 0..n {
            for x in 0..n {
                let d = (y as i32 - 5).abs().max((x as i32 - 5).abs());
                if d == 4 {
                    labels[[0, y, x]] = outer;
                }
                if d == 2 {
                    labels[[0, y, x]] = inner;
                }
            }
        }
        // A "C" open to the right image border: its inside is not a hole.
        for y in 3..8 {
            labels[[0, y, n]] = 9;
        }
        labels[[0, 3, n + 1]] = 9;
        labels[[0, 7, n + 1]] = 9;
        labels
    }

    fn fill_holes(labels: &Array3<u32>) -> Array3<u32> {
        let mut out = Array3::<u32>::zeros(labels.raw_dim());
        fill_label_holes_2d_by_label_into(labels.view(), out.view_mut()).unwrap();
        out
    }

    /// A5: the hole of a nested label goes to the nested label, whatever the
    /// label ids, and background between two labels is nobody's hole.
    #[test]
    fn a_nested_labels_hole_is_its_own_whatever_the_ids() {
        for (outer, inner) in [(2u32, 1u32), (1, 2)] {
            let labels = nested_rings(outer, inner);
            let out = fill_holes(&labels);
            assert_eq!(out[[0, 5, 5]], inner, "outer {outer} inner {inner}");
            // Between the rings: touches both, stays background.
            assert_eq!(out[[0, 5, 2]], 0);
            assert_eq!(out[[0, 2, 2]], 0);
            // Outside everything.
            assert_eq!(out[[0, 0, 0]], 0);
            // Inside the open "C": reaches the border.
            assert_eq!(out[[0, 5, 12]], 0);
            // Nothing non-zero changes.
            for (index, &label) in labels.indexed_iter() {
                if label != 0 {
                    assert_eq!(out[index], label);
                }
            }
        }
        // A plain ring's hole is filled.
        let mut ring = Array3::<u32>::zeros((1, 5, 5));
        for y in 1..4 {
            for x in 1..4 {
                ring[[0, y, x]] = 3;
            }
        }
        ring[[0, 2, 2]] = 0;
        assert_eq!(fill_holes(&ring)[[0, 2, 2]], 3);
    }

    fn run_planned(
        labels: &Array3<u32>,
        block: [usize; 3],
        append: impl FnOnce(&mut PlanBuilder) -> Result<Phase>,
    ) -> Array3<u32> {
        use crate::env::ArrayEnvironment;
        use crate::geometry::BlockGrid;
        use crate::strategy::{execute_phases, Hints};
        let volume = [labels.shape()[0], labels.shape()[1], labels.shape()[2]];
        let mut plan = PlanBuilder::new(volume, Dtype::U32, BlockGrid::new(volume, block).unwrap());
        append(&mut plan).unwrap();
        let assembly = plan.finish().unwrap();
        let env = ArrayEnvironment::for_decomposition(
            labels.clone().into(),
            &assembly.decomposition,
            [1, 4, 4],
        )
        .unwrap();
        execute_phases(
            "cleanup",
            &assembly.workflow,
            &assembly.decomposition,
            &Hints::default(),
            &env,
            &[],
            &assembly.work(),
        )
        .unwrap();
        env.output().view::<u32>().unwrap().to_owned()
    }

    /// B8: the planned border filter and hole fill read only each block's
    /// core (plus a one-voxel halo for the hole scan) and agree with the
    /// whole-image functions on every lattice, holes cut by seams included.
    #[test]
    fn planned_border_filter_and_hole_fill_are_blockwise_and_match() {
        let mut labels = nested_rings(2, 1);
        // A label on the top border, to be filtered.
        labels[[0, 0, 4]] = 5;
        labels[[0, 0, 5]] = 5;
        let shape = labels.raw_dim();
        let mut want_filtered = Array3::<u32>::zeros(shape);
        filter_labels_touching_border_on_axes_into(
            labels.view(),
            [false, true, true],
            want_filtered.view_mut(),
        )
        .unwrap();
        assert_eq!(want_filtered[[0, 0, 4]], 0);
        assert_eq!(want_filtered[[0, 5, 11]], 0);
        assert_eq!(want_filtered[[0, 1, 5]], 2);
        let want_filled = fill_holes(&labels);
        for block in [[1usize, 11, 13], [1, 4, 5], [1, 3, 2], [1, 5, 6]] {
            let filtered = run_planned(&labels, block, |plan| {
                append_filter_labels_touching_border_on_axes_phase(plan, [false, true, true])
            });
            assert_eq!(filtered, want_filtered, "border filter, block {block:?}");
            let filled = run_planned(&labels, block, append_fill_label_holes_2d_by_label_phase);
            assert_eq!(filled, want_filled, "hole fill, block {block:?}");
        }
        // Neither op asks for the whole volume any more.
        let volume = [1, 11, 13];
        let scan = LabelHoleFactsOp::new("scan", "s", Lifecycle::DeleteOnExit);
        assert_eq!(
            (0..3)
                .map(|axis| scan.reach(axis, volume[axis]))
                .collect::<Vec<_>>(),
            vec![0, 1, 1]
        );
        let mut plan = PlanBuilder::new(
            volume,
            Dtype::U32,
            crate::geometry::BlockGrid::new(volume, [1, 4, 5]).unwrap(),
        );
        let scan = plan
            .fragments(LabelHoleFactsOp::new("scan", "s", Lifecycle::DeleteOnExit))
            .unwrap();
        let fill = FillLabelHoles2dByLabelOp::new("fill", "s", scan, 0);
        let filter = FilterLabelsTouchingBorderOnAxesOp::new("filter", "s", scan, 0);
        for sources in [fill.source_inputs(volume), filter.source_inputs(volume)] {
            assert_eq!(sources.len(), 1);
            assert!(sources[0].reach.is_none());
        }
    }

    #[test]
    fn object_distance_pruning_removes_the_larger_label_in_close_pairs() {
        let mut labels = Array3::from_elem((6, 1, 1), 0u16);
        labels[[0, 0, 0]] = 4;
        labels[[2, 0, 0]] = 7;
        labels[[5, 0, 0]] = 9;
        let remove = object_distance_prune_set(labels.view(), 2.0).unwrap();
        assert!(remove.contains(&7));
        assert!(!remove.contains(&4));
        assert!(!remove.contains(&9));

        let mut pruned = Array3::from_elem(labels.raw_dim(), 0u16);
        prune_by_object_distance_into(labels.view(), 2.0, pruned.view_mut()).unwrap();
        assert_eq!(
            pruned.iter().copied().collect::<Vec<_>>(),
            vec![4, 0, 0, 0, 0, 9]
        );
        assert!(object_distance_prune_set(labels.view(), f64::NAN).is_err());
    }
}
