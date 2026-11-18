//! Small resident CPU benchmark; run only with --release. No performance claim is built in.
use blockflow::ops::distance::protection::{
    conservative_growth, ProtectionConfig, ProtectionGeometry, ProtectionMargin, ProtectionNorm,
};
use ndarray::Array3;
use std::time::Instant;
fn main() {
    let shape = [64, 96, 128];
    let mask = Array3::from_shape_fn(shape, |(z, y, x)| {
        ((z as f64 - 32.) / 12.).powi(2)
            + ((y as f64 - 48.) / 22.).powi(2)
            + ((x as f64 - 64.) / 30.).powi(2)
            <= 1.
    });
    for norm in [
        ProtectionNorm::Euclidean,
        ProtectionNorm::WeightedL1EuclideanLowerBound,
    ] {
        let cfg = ProtectionConfig::new_zyx(
            [0.16, 0.08, 0.04],
            norm,
            ProtectionGeometry::WholeVoxelBoxes,
            ProtectionMargin {
                local_context_radius: 1.98,
                segmentation_uncertainty_radius: 0.32,
                resampling_uncertainty_radius: 0.08,
            },
        )
        .unwrap();
        let mut timings = vec![];
        let mut kept = 0;
        for i in 0..4 {
            let start = Instant::now();
            let r = conservative_growth(mask.view(), None, cfg).unwrap();
            kept = r.retain.iter().filter(|&&x| x).count();
            std::hint::black_box(&r);
            if i > 0 {
                timings.push(start.elapsed().as_secs_f64());
            }
        }
        timings.sort_by(f64::total_cmp);
        println!("norm={norm:?} shape={shape:?} median_seconds={:.6} retain_voxels={kept} samples_seconds={timings:?}",timings[1]);
    }
}
