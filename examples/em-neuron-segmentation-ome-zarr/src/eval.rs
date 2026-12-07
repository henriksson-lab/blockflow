//! Scoring a labelling against ground truth with blockflow's
//! `segmentation_metrics`, as one comparable line.

use blockflow::segmentation_metrics::{
    score_segmentation, score_skeletons, ContingencyOptions, ProducedZero, SegmentationOptions,
    SegmentationScores, SkeletonScores, Skeletons,
};
use blockflow::Result;
use ndarray::ArrayView3;

pub struct Scores {
    pub segmentation: SegmentationScores,
    pub skeletons: Option<SkeletonScores>,
    pub objects: u32,
}

/// Truth 0 (extracellular space / unannotated) is ignored; produced 0 counts
/// as unassigned singletons.
pub fn score(
    truth: ArrayView3<'_, u32>,
    produced: ArrayView3<'_, u32>,
    skeletons: Option<&Skeletons>,
) -> Result<Scores> {
    let segmentation = score_segmentation(
        truth,
        produced,
        &SegmentationOptions {
            contingency: ContingencyOptions {
                ignore_truth_zero: true,
                produced_zero: ProducedZero::Singletons,
            },
            min_overlap_voxels: 50,
            min_overlap_fraction: 0.2,
            boundary_tolerance: None,
        },
    )?;
    let skeletons = match skeletons {
        Some(s) => Some(score_skeletons(s, produced, crate::SPACING)?),
        None => None,
    };
    let objects = produced.iter().copied().max().unwrap_or(0);
    Ok(Scores {
        segmentation,
        skeletons,
        objects,
    })
}

pub fn score_line(
    truth: ArrayView3<'_, u32>,
    produced: ArrayView3<'_, u32>,
    skeletons: &Skeletons,
) -> Result<String> {
    let s = score(truth, produced, Some(skeletons))?;
    let k = s.skeletons.as_ref().expect("skeletons given");
    Ok(format!(
        "objects={} voi_split={:.3} voi_merge={:.3} arand={:.3} splits={} merges={} skel_recall={:.3} nerl={:.3} mergers={}",
        s.objects,
        s.segmentation.voi.split,
        s.segmentation.voi.merge,
        s.segmentation.rand.error,
        s.segmentation.edits.splits,
        s.segmentation.edits.merges,
        k.recall,
        k.nerl,
        k.merger_labels.len()
    ))
}

/// One line for scores without skeletons.
pub fn summary(s: &Scores) -> String {
    format!(
        "objects={} voi_split={:.3} voi_merge={:.3} voi={:.3} arand={:.3} splits={} merges={}",
        s.objects,
        s.segmentation.voi.split,
        s.segmentation.voi.merge,
        s.segmentation.voi.total(),
        s.segmentation.rand.error,
        s.segmentation.edits.splits,
        s.segmentation.edits.merges
    )
}
