use blockflow::{
    assemble::{ImageId, PlanBuilder},
    dtype::Dtype,
    env::ArrayEnvironment,
    geometry::BlockGrid,
    ops::distance::protection::{
        append_conservative_growth_phases, conservative_growth, ProtectionConfig,
        ProtectionGeometry, ProtectionMargin, ProtectionNorm,
    },
    strategy::{execute_phases, Hints},
    voxels::Voxels,
};
use ndarray::Array3;
fn margin(r: f64) -> ProtectionMargin {
    ProtectionMargin {
        local_context_radius: r,
        segmentation_uncertainty_radius: 0.,
        resampling_uncertainty_radius: 0.,
    }
}
fn config(norm: ProtectionNorm, geometry: ProtectionGeometry, r: f64) -> ProtectionConfig {
    ProtectionConfig::new_zyx([2., 0.7, 0.3], norm, geometry, margin(r)).unwrap()
}
#[test]
fn anisotropic_exact_and_lower_bound_match_independent_nearest_seed_oracles() {
    let mask = Array3::from_shape_fn([7, 8, 9], |(z, y, x)| (z * 17 + y * 7 + x * 11) % 47 == 0);
    let seeds: Vec<_> = mask
        .indexed_iter()
        .filter_map(|(i, &v)| v.then_some([i.0, i.1, i.2]))
        .collect();
    let spacing = [2., 0.7, 0.3];
    for geometry in [
        ProtectionGeometry::VoxelCenters,
        ProtectionGeometry::WholeVoxelBoxes,
    ] {
        let exact = conservative_growth(
            mask.view(),
            None,
            config(ProtectionNorm::Euclidean, geometry, 1.4),
        )
        .unwrap();
        let lower = conservative_growth(
            mask.view(),
            None,
            config(ProtectionNorm::WeightedL1EuclideanLowerBound, geometry, 1.4),
        )
        .unwrap();
        for ((z, y, x), &d) in lower.distance.indexed_iter() {
            let p = [z, y, x];
            let euclid = seeds
                .iter()
                .map(|s| {
                    (0..3)
                        .map(|i| ((p[i] as f64 - s[i] as f64) * spacing[i]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let l1 = seeds
                .iter()
                .map(|s| {
                    (0..3)
                        .map(|i| (p[i] as f64 - s[i] as f64).abs() * spacing[i])
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            let boxes = seeds
                .iter()
                .map(|s| {
                    (0..3)
                        .map(|i| {
                            (((p[i] as f64 - s[i] as f64).abs() * spacing[i]) - spacing[i])
                                .max(0.)
                                .powi(2)
                        })
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let guard = if geometry == ProtectionGeometry::WholeVoxelBoxes {
                spacing.iter().map(|s| s * s).sum::<f64>().sqrt()
            } else {
                0.
            };
            assert!((d - (l1 / 3f64.sqrt() - guard).max(0.)).abs() < 1e-12);
            assert!((exact.distance[[z, y, x]] - (euclid - guard).max(0.)).abs() < 1e-11);
            assert!(
                d <= if geometry == ProtectionGeometry::WholeVoxelBoxes {
                    boxes + 1e-11
                } else {
                    euclid + 1e-11
                }
            );
            assert!(!exact.retain[[z, y, x]] || lower.retain[[z, y, x]]);
        }
    }
}
#[test]
fn empty_body_and_acquisition_unknown_fail_closed_and_never_use_phantom_origin() {
    for norm in [
        ProtectionNorm::Euclidean,
        ProtectionNorm::WeightedL1EuclideanLowerBound,
    ] {
        let mut mask = Array3::from_elem([5, 6, 7], false);
        let mut acquired = Array3::from_elem([5, 6, 7], true);
        acquired[[4, 5, 6]] = false;
        let empty = conservative_growth(
            mask.view(),
            Some(acquired.view()),
            config(norm, ProtectionGeometry::WholeVoxelBoxes, 0.),
        )
        .unwrap();
        assert_eq!(empty.protected_seed_count, 0);
        assert!(empty.distance.iter().all(|v| v.is_infinite()));
        assert!(empty.retain.iter().all(|v| *v));
        mask[[0, 0, 0]] = true;
        let r = conservative_growth(
            mask.view(),
            Some(acquired.view()),
            config(norm, ProtectionGeometry::VoxelCenters, 0.),
        )
        .unwrap();
        assert!(r.retain[[0, 0, 0]]);
        assert!(r.retain[[4, 5, 6]]);
        assert!(!r.retain[[3, 5, 6]]);
        assert!(r.distance[[4, 5, 6]] > 1.);
        assert_eq!(r.unknown_acquisition_count, 1);
    }
}
#[test]
fn axes_margin_validation_and_voxel_box_guard_are_explicit() {
    let c = ProtectionConfig::new_xyz(
        [0.3, 0.7, 2.],
        ProtectionNorm::Euclidean,
        ProtectionGeometry::WholeVoxelBoxes,
        ProtectionMargin {
            local_context_radius: 1.98,
            segmentation_uncertainty_radius: 0.4,
            resampling_uncertainty_radius: 0.2,
        },
    )
    .unwrap();
    assert_eq!(c.sampling_zyx(), [2., 0.7, 0.3]);
    let m = c.metadata(true);
    assert!((m.total_margin - 2.58).abs() < 1e-14);
    assert!((m.voxel_box_distance_subtraction - (4f64 + 0.49 + 0.09).sqrt()).abs() < 1e-14);
    for p in [0., -1., f64::NAN, f64::INFINITY, 1e300, 1e-300] {
        assert!(ProtectionConfig::new_zyx(
            [p, 1., 1.],
            ProtectionNorm::Euclidean,
            ProtectionGeometry::VoxelCenters,
            margin(0.)
        )
        .is_err());
    }
    assert!(ProtectionConfig::new_zyx(
        [1.; 3],
        ProtectionNorm::Euclidean,
        ProtectionGeometry::VoxelCenters,
        margin(-1.)
    )
    .is_err());
}
#[test]
fn planned_global_sweeps_match_resident_across_seams_and_keep_unknown() {
    let shape = [7, 9, 11];
    let mask = Array3::from_shape_fn(shape, |(z, y, x)| (z == 3 && x == 4) || (y == 5 && x == 8));
    let acquired = Array3::from_shape_fn(shape, |(z, y, x)| !(z == 6 && y > 6 && x > 8));
    for norm in [
        ProtectionNorm::Euclidean,
        ProtectionNorm::WeightedL1EuclideanLowerBound,
    ] {
        for block in [3, 5] {
            let cfg = config(norm, ProtectionGeometry::WholeVoxelBoxes, 0.4);
            let want = conservative_growth(mask.view(), Some(acquired.view()), cfg).unwrap();
            let mut plan = PlanBuilder::new(
                shape,
                Dtype::Bool,
                BlockGrid::new(shape, [block; 3]).unwrap(),
            );
            let (phase, metadata) = append_conservative_growth_phases(
                &mut plan,
                cfg,
                block,
                Some(ImageId::supplied(0)),
            )
            .unwrap();
            assert_eq!(metadata.norm, norm);
            let a = plan.finish().unwrap();
            let env = ArrayEnvironment::with_inputs(
                Voxels::from(mask.clone()),
                vec![Voxels::from(acquired.clone())],
                &a.decomposition,
                [3; 3],
            )
            .unwrap();
            execute_phases(
                "protect",
                &a.workflow,
                &a.decomposition,
                &Hints::default(),
                &env,
                &[],
                &a.work(),
            )
            .unwrap();
            assert_eq!(
                env.image(phase.image().unwrap().index())
                    .view::<bool>()
                    .unwrap(),
                want.retain.view()
            );
        }
    }
}

#[test]
fn all_large_components_and_connected_thin_branches_survive_recipe() {
    use blockflow::ops::{
        components::Connectivity,
        distance::protection::{protect_large_components, BodyProtectionConfig},
        envelope::RollingBallEnvelope,
    };
    let mut mask = Array3::from_elem([15, 30, 35], false);
    for z in 3..8 {
        for y in 3..8 {
            for x in 3..8 {
                mask[[z, y, x]] = true;
            }
        }
    }
    for z in 3..7 {
        for y in 18..22 {
            for x in 20..24 {
                mask[[z, y, x]] = true;
            }
        }
    }
    for i in 0..6 {
        mask[[7 + i, 7 + i, 7 + i]] = true;
    }
    mask[[1, 28, 33]] = true;
    let cfg = BodyProtectionConfig {
        minimum_component_voxels: 20,
        foreground_connectivity: Connectivity::FacesEdgesAndCorners,
        envelope: RollingBallEnvelope::new(0., [2., 0.7, 0.3]).unwrap(),
        growth: config(
            ProtectionNorm::Euclidean,
            ProtectionGeometry::VoxelCenters,
            0.,
        ),
    };
    let r = protect_large_components(mask.view(), None, cfg).unwrap();
    assert!(r.body_seed_present);
    assert_eq!(r.retained_component_sizes.len(), 2);
    assert!(r.retained_components[[12, 12, 12]]);
    assert!(r.retained_components[[4, 19, 21]]);
    assert!(!r.retained_components[[1, 28, 33]]);
    assert!(r.protection.retain[[12, 12, 12]]);
    assert!(!r.protection.retain[[1, 28, 33]]);
    let missing =
        protect_large_components(Array3::from_elem([5, 5, 5], false).view(), None, cfg).unwrap();
    assert!(!missing.body_seed_present);
    assert!(missing.protection.retain.iter().all(|&v| v));
}
#[test]
fn open_lumen_and_unknown_acquisition_are_not_false_known_air() {
    use blockflow::ops::{
        components::Connectivity,
        distance::protection::{protect_large_components, BodyProtectionConfig},
        envelope::RollingBallEnvelope,
    };
    let mask = Array3::from_shape_fn([11, 25, 25], |(_, y, x)| {
        (4..21).contains(&y)
            && (4..21).contains(&x)
            && !((11..14).contains(&y) && (11..14).contains(&x))
    });
    let growth = ProtectionConfig::new_zyx(
        [1.; 3],
        ProtectionNorm::Euclidean,
        ProtectionGeometry::VoxelCenters,
        margin(0.),
    )
    .unwrap();
    let cfg = BodyProtectionConfig {
        minimum_component_voxels: 50,
        foreground_connectivity: Connectivity::FacesEdgesAndCorners,
        envelope: RollingBallEnvelope::new(0., [1.; 3]).unwrap(),
        growth,
    };
    let ordinary = protect_large_components(mask.view(), None, cfg).unwrap();
    assert!(
        !ordinary.envelope[[5, 12, 12]],
        "radius zero does not fill an exterior-connected open lumen"
    );
    let rolled = protect_large_components(
        mask.view(),
        None,
        BodyProtectionConfig {
            envelope: RollingBallEnvelope::new(2., [1.; 3]).unwrap(),
            ..cfg
        },
    )
    .unwrap();
    assert!(
        rolled.envelope[[5, 12, 12]],
        "larger ball cannot enter narrow lumen"
    );
    let acquired = Array3::from_shape_fn([11, 25, 25], |(z, _, _)| z != 0 && z != 10);
    let censored = protect_large_components(mask.view(), Some(acquired.view()), cfg).unwrap();
    assert!(
        censored.envelope[[5, 12, 12]],
        "unknown faces block false exterior access"
    );
    assert!(censored.protection.retain[[0, 12, 12]]);
    assert!(
        !censored.envelope[[0, 12, 12]],
        "unknown is not an artificial growth seed"
    );
}
#[test]
fn equality_at_diagonal_boundary_remains_conservative_in_f64() {
    let mut mask = Array3::from_elem([3, 3, 3], false);
    mask[[0, 0, 0]] = true;
    let r = 3f64.sqrt();
    let exact = ProtectionConfig::new_zyx(
        [1.; 3],
        ProtectionNorm::Euclidean,
        ProtectionGeometry::VoxelCenters,
        margin(r),
    )
    .unwrap();
    let lower = ProtectionConfig::new_zyx(
        [1.; 3],
        ProtectionNorm::WeightedL1EuclideanLowerBound,
        ProtectionGeometry::VoxelCenters,
        margin(r),
    )
    .unwrap();
    let a = conservative_growth(mask.view(), None, exact).unwrap();
    let b = conservative_growth(mask.view(), None, lower).unwrap();
    assert!(a.retain[[1, 1, 1]]);
    assert!(b.retain[[1, 1, 1]]);
    assert!(b.distance[[1, 1, 1]] <= a.distance[[1, 1, 1]]);
    assert!(b.metadata.conservative_roundoff_relative_guard > 0.);
}
