use blockflow::{
    dtype::Dtype,
    error::Result,
    model_training::ImageSourceRevision,
    model_views::*,
    model_worker::{WorkerArray, WorkerArrayDtype, WorkerArtifact},
    sampling::{self, Sample, SampleChunk, SampleSource, SamplingBudget, SourceLayout},
    voxels::Voxels,
};
use ndarray::Array3;
fn space(unit: LengthUnit) -> CoordinateSystem {
    CoordinateSystem {
        id: "native-A".into(),
        unit,
    }
}
fn volume() -> VolumeGrid {
    VolumeGrid {
        space: space(LengthUnit::Millimeter),
        shape_xyz: [7, 9, 5],
        origin_xyz: [10., -3., 4.],
        steps_xyz: [[0.02, 0., 0.], [0., 0.03, 0.], [0., 0., 0.04]],
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}
#[test]
fn rotated_left_handed_volume_units_and_upper_centres() -> Result<()> {
    let g = Grid::Volume(VolumeGrid {
        space: space(LengthUnit::Millimeter),
        shape_xyz: [5, 6, 7],
        origin_xyz: [10., -3., 4.],
        steps_xyz: [[0., 0.02, 0.], [-0.03, 0., 0.], [0., 0., -0.04]],
    });
    let p = g.world_at(&[1.25, 2.5, 3.5])?;
    for (a, b) in p.xyz.into_iter().zip([9.925, -2.975, 3.86]) {
        close(a, b);
    }
    let um = PhysicalPoint {
        space: space(LengthUnit::Micrometer),
        xyz: p.xyz.map(|v| v * 1000.),
    };
    let QueryLocation::Inside(q) = g.locate(&um, 0.)? else {
        panic!("same point must locate")
    };
    for (a, b) in q.indices.into_iter().zip([1.25, 2.5, 3.5]) {
        close(a, b);
    }
    assert_eq!(q.lower, [1, 2, 3]);
    let upper = g.world_at(&[4., 5., 6.])?;
    let QueryLocation::Inside(q) = g.locate(&upper, 0.)? else {
        panic!()
    };
    assert_eq!(q.lower, [3, 4, 5]);
    for f in q.fraction {
        close(f, 1.);
    }
    let outside = g.world_at(&[-0.1, 0., 0.])?;
    assert_eq!(g.locate(&outside, 0.)?, QueryLocation::OutsideSampleCentres);
    let wrong = PhysicalPoint {
        space: CoordinateSystem {
            id: "different-native".into(),
            unit: LengthUnit::Millimeter,
        },
        xyz: p.xyz,
    };
    assert!(g.locate(&wrong, 0.).is_err());
    Ok(())
}
struct Ramp {
    layout: SourceLayout,
    unknown: bool,
}
impl SampleSource for Ramp {
    fn layout(&self) -> &SourceLayout {
        &self.layout
    }
    fn read_chunk(&mut self, start: [usize; 3], shape: [usize; 3]) -> Result<SampleChunk> {
        Ok(SampleChunk {
            values: Voxels::from(Array3::from_shape_fn(shape, |(z, y, x)| {
                1000.
                    + (start[2] + x) as f64
                    + 2. * (start[1] + y) as f64
                    + 3. * (start[0] + z) as f64
            })),
            valid: self.unknown.then(|| vec![false; shape.iter().product()]),
        })
    }
}
#[test]
fn oriented_view_delegates_values_to_existing_positive_diagonal_sampler() -> Result<()> {
    let mut s = Ramp {
        layout: SourceLayout {
            shape_zyx: [5, 8, 9],
            chunk_zyx: [2, 3, 4],
            dtype: Dtype::F64,
            origin_xyz: [1000., 2000., 3000.],
            spacing_xyz: [20., 30., 40.],
            additional_workspace_bytes: 0,
        },
        unknown: false,
    };
    let g = Grid::Volume(VolumeGrid {
        space: space(LengthUnit::Millimeter),
        shape_xyz: [4, 4, 5],
        origin_xyz: [1., 2., 3.16],
        steps_xyz: [[0., 0.03, 0.], [0.02, 0., 0.], [0., 0., -0.04]],
    });
    let p = g.world_at(&[1.5, 2.25, 1.5])?;
    let source = source_sample_position(&p, &s.layout, &space(LengthUnit::Micrometer))?;
    for (a, b) in source.into_iter().zip([1045., 2045., 3100.]) {
        close(a, b);
    }
    let budget = SamplingBudget {
        max_working_bytes: 100000,
        max_chunk_reads: 100,
        max_decoded_bytes: 100000,
    };
    let mut result = [Sample::default()];
    sampling::sample_points(&mut s, &[source], &mut result, budget)?;
    assert!(result[0].valid);
    close(result[0].value, 1012.75);
    s.unknown = true;
    sampling::sample_points(&mut s, &[source], &mut result, budget)?;
    assert!(!result[0].valid, "missing data never becomes observed dark");
    Ok(())
}
#[test]
fn three_orthoplanes_share_one_physical_query_and_reuse_existing_plane_map() -> Result<()> {
    let point = PhysicalPoint {
        space: space(LengthUnit::Millimeter),
        xyz: [2., 3., 4.],
    };
    let planes = [
        PlaneGrid {
            space: space(LengthUnit::Millimeter),
            shape_uv: [5, 9],
            origin_xyz: [1., 2., 4.],
            column_step_xyz: [0.5, 0., 0.],
            row_step_xyz: [0., 0.25, 0.],
            normal_xyz: [0., 0., 1.],
        },
        PlaneGrid {
            space: space(LengthUnit::Millimeter),
            shape_uv: [5, 5],
            origin_xyz: [1., 3., 2.],
            column_step_xyz: [0.5, 0., 0.],
            row_step_xyz: [0., 0., 0.5],
            normal_xyz: [0., -1., 0.],
        },
        PlaneGrid {
            space: space(LengthUnit::Millimeter),
            shape_uv: [9, 5],
            origin_xyz: [2., 2., 2.],
            column_step_xyz: [0., 0.25, 0.],
            row_step_xyz: [0., 0., 0.5],
            normal_xyz: [1., 0., 0.],
        },
    ];
    for (p, expected) in planes.into_iter().zip([[2., 4.], [2., 4.], [4., 4.]]) {
        let g = Grid::Plane(p.clone());
        let QueryLocation::Inside(q) = g.locate(&point, 1e-12)? else {
            panic!()
        };
        for (a, b) in q.indices.into_iter().zip(expected) {
            close(a, b);
        }
        let old = p.sampling_plane()?;
        let source = blockflow::ops::plane_sample::PhysicalGrid::new([0.; 3], [1.; 3])?;
        let zyx = old.coordinate(&source, expected[1] as usize, expected[0] as usize, 0.);
        for (a, b) in zyx.into_iter().zip([4., 3., 2.]) {
            close(a, b);
        }
        let off = PhysicalPoint {
            space: point.space.clone(),
            xyz: std::array::from_fn(|i| point.xyz[i] + 0.1 * p.normal_xyz[i]),
        };
        assert!(matches!(
            g.locate(&off, 1e-9)?,
            QueryLocation::OffPlane { .. }
        ));
    }
    Ok(())
}
#[test]
fn feature_stride_dilation_padding_maps_actual_sample_centres() -> Result<()> {
    let input = Grid::Volume(volume());
    let f = FeatureGrid {
        input: input.clone(),
        convolution: ConvolutionGeometry {
            kernel: vec![3, 2, 3],
            stride: vec![2, 3, 2],
            dilation: vec![1, 1, 2],
            padding_before: vec![1, 0, 2],
            padding_after: vec![1, 1, 2],
        },
    };
    let grid = f.grid()?;
    assert_eq!(grid.shape(), [4, 3, 3]);
    let p = grid.world_at(&[1.25, 1., 1.])?;
    let expected = input.world_at(&[2.5, 3.5, 2.])?;
    for (a, b) in p.xyz.into_iter().zip(expected.xyz) {
        close(a, b);
    }
    let mut overflow = f.clone();
    overflow.convolution.padding_before[0] = usize::MAX;
    assert!(overflow.grid().is_err());
    overflow = f;
    overflow.convolution.dilation[0] = usize::MAX;
    assert!(overflow.grid().is_err());
    Ok(())
}
fn array(dtype: WorkerArrayDtype, shape: Vec<u64>, axes: &[&str]) -> WorkerArray {
    let bytes = match dtype {
        WorkerArrayDtype::U8 => 1,
        WorkerArrayDtype::U16 | WorkerArrayDtype::F16 => 2,
        _ => 4,
    };
    WorkerArray {
        artifact: WorkerArtifact {
            relative_path: "field.bin".into(),
            sha256: "a".repeat(64),
            size_bytes: shape.iter().product::<u64>() * bytes,
            media_type: "application/octet-stream".into(),
            role: "test".into(),
        },
        dtype,
        shape,
        axes: axes.iter().map(|v| v.to_string()).collect(),
    }
}
#[test]
fn coverage_and_layout_distinguish_unknown_unexported_acquired_zero() -> Result<()> {
    let g = Grid::Volume(volume());
    let intensity = 0.;
    assert_eq!(intensity, 0.);
    let acquired = CoverageSample {
        state: CoverageState::Acquired,
        acquired_fraction: Some(1.),
    };
    acquired.validate()?;
    for state in [
        CoverageState::Unknown,
        CoverageState::OutsideAcquisition,
        CoverageState::Unexported,
    ] {
        let v = CoverageSample {
            state,
            acquired_fraction: None,
        };
        v.validate()?;
        assert_ne!(v, acquired);
        assert_eq!(CoverageState::from_code(state.code())?, state);
    }
    assert!(CoverageState::from_code(4).is_err());
    assert!(CoverageSample {
        state: CoverageState::Acquired,
        acquired_fraction: Some(0.)
    }
    .validate()
    .is_err());
    assert!(CoverageSample {
        state: CoverageState::Unknown,
        acquired_fraction: Some(0.)
    }
    .validate()
    .is_err());
    let states = array(WorkerArrayDtype::U8, vec![5, 9, 7], &["z", "y", "x"]);
    Coverage::PerSample {
        states: states.clone(),
        acquired_fraction: Some(array(
            WorkerArrayDtype::F32,
            vec![5, 9, 7],
            &["z", "y", "x"],
        )),
    }
    .validate(&g)?;
    let mut wrong = states;
    wrong.shape[0] += 1;
    assert!(Coverage::PerSample {
        states: wrong,
        acquired_fraction: None
    }
    .validate(&g)
    .is_err());
    Ok(())
}
fn view(name: &str, id: &str) -> ModelView {
    let grid = volume();
    ModelView {
        name: name.into(),
        input_schema_revision: "channels-normalization-extent-v1".into(),
        source: ImageSourceRevision {
            dataset_id: "image".into(),
            dataset_revision_id: "pixels-v1".into(),
            timepoint: 2,
            channel_indices: vec![2],
        },
        scale: ResolvedScale {
            request: ScaleRequest::StoredLevel { id: id.into() },
            stored_level_id: id.into(),
            stored_grid: grid.clone(),
            actual_grid: grid.clone(),
            resampling: None,
        },
        grid: Grid::Volume(grid),
        extraction: ResamplingRecord {
            operator: "native-window".into(),
            recipe_revision: "window-v1".into(),
        },
        coverage: Coverage::Constant {
            sample: CoverageSample {
                state: CoverageState::Unknown,
                acquired_fraction: None,
            },
        },
    }
}
fn checkpoint(views: &[ModelView]) -> CheckpointViews {
    CheckpointViews {
        inputs: views
            .iter()
            .map(|v| ViewSlot {
                name: v.name.clone(),
                input_schema_revision: v.input_schema_revision.clone(),
                scale_request: v.scale.request.clone(),
                optional: false,
                spatial_kind: v.grid.kind(),
            })
            .collect(),
        trained_missing_views: None,
    }
}
#[test]
fn caller_selects_arbitrary_ordered_named_scales_and_checkpoint_controls_subsets() -> Result<()> {
    for n in [1, 3, 5] {
        let set = ViewSet {
            views: (0..n)
                .map(|i| view(&format!("caller-view-{i}"), &format!("stored-{i}")))
                .collect(),
        };
        set.validate()?;
        let c = checkpoint(&set.views);
        assert_eq!(c.bind(&set)?, (0..n).map(Some).collect::<Vec<_>>());
        let encoded = serde_json::to_vec(&set).unwrap();
        let decoded: ViewSet = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(set, decoded);
    }
    let all = ViewSet {
        views: vec![view("first", "A"), view("second", "B"), view("third", "C")],
    };
    let subset = ViewSet {
        views: vec![all.views[0].clone(), all.views[2].clone()],
    };
    let mut c = checkpoint(&all.views);
    assert!(c.bind(&subset).is_err());
    c.inputs[1].optional = true;
    assert!(c.bind(&subset).is_err());
    c.trained_missing_views = Some(TrainedMissingViews {
        training_revision: "trained-subsets-v1".into(),
        missing_mask_input: "missing-view-mask".into(),
        scale_aware_fusion_revision: "fusion-v1".into(),
    });
    assert_eq!(c.bind(&subset)?, vec![Some(0), None, Some(1)]);
    let reordered = ViewSet {
        views: all.views.iter().rev().cloned().collect(),
    };
    assert!(c.bind(&reordered).is_err());
    let mut wrong_kind = all.clone();
    wrong_kind.views[0].grid = Grid::Plane(PlaneGrid {
        space: space(LengthUnit::Millimeter),
        shape_uv: [7, 9],
        origin_xyz: [10., -3., 4.],
        column_step_xyz: [0.02, 0., 0.],
        row_step_xyz: [0., 0.03, 0.],
        normal_xyz: [0., 0., 1.],
    });
    assert!(c.bind(&wrong_kind).is_err());
    let mut unexpected = subset;
    unexpected.views.push(view("not-trained", "D"));
    assert!(c.bind(&unexpected).is_err());
    Ok(())
}
#[test]
fn requested_pitch_is_separate_from_view_extent_and_resolution_is_recorded() -> Result<()> {
    let mut v = view("caller", "source-level");
    v.scale.request = ScaleRequest::PhysicalPitch {
        pitch_xyz: [40., 60., 80.],
        unit: LengthUnit::Micrometer,
    };
    v.scale.actual_grid.steps_xyz = v.scale.actual_grid.steps_xyz.map(|v| v.map(|x| x * 2.));
    assert!(v.validate().is_err());
    v.scale.resampling = Some(ResamplingRecord {
        operator: "block-mean".into(),
        recipe_revision: "pool-v1".into(),
    });
    v.validate()?;
    let mut c = checkpoint(&[v.clone()]);
    c.inputs[0].scale_request = ScaleRequest::PhysicalPitch {
        pitch_xyz: [0.04, 0.06, 0.08],
        unit: LengthUnit::Millimeter,
    };
    assert_eq!(
        c.bind(&ViewSet {
            views: vec![v.clone()]
        })?,
        vec![Some(0)]
    );
    v.scale.actual_grid.steps_xyz[0][0] += 0.001;
    assert!(v.validate().is_err());
    Ok(())
}
#[test]
fn output_core_owns_half_open_indices_and_typed_fields() -> Result<()> {
    let c = OutputCore {
        domain: Grid::Volume(volume()),
        start: vec![1, 2, 1],
        shape: vec![3, 2, 2],
        semantics: OutputSemantics::VectorXyz { unit: "mm".into() },
    };
    let grid = c.grid()?;
    let a = grid.world_at(&[0., 0., 0.])?;
    let b = c.domain.world_at(&[1., 2., 1.])?;
    assert_eq!(a, b);
    assert!(c.owns(&[1, 2, 1])?);
    assert!(!c.owns(&[4, 2, 1])?);
    c.validate_array(&array(
        WorkerArrayDtype::F32,
        vec![3, 2, 2, 3],
        &["c", "z", "y", "x"],
    ))?;
    assert!(c
        .validate_array(&array(
            WorkerArrayDtype::F32,
            vec![2, 2, 3],
            &["z", "y", "x"]
        ))
        .is_err());
    let mut bad = c;
    bad.start[0] = usize::MAX;
    assert!(bad.validate().is_err());
    assert!(OutputSemantics::Logits {
        classes: vec!["same".into(), "same".into()]
    }
    .channels()
    .is_err());
    Ok(())
}
#[test]
fn invalid_frames_units_and_overflow_fail_before_sampling() {
    let mut g = volume();
    g.steps_xyz[1] = g.steps_xyz[0];
    assert!(g.validate().is_err());
    g = volume();
    g.origin_xyz[0] = f64::NAN;
    assert!(g.validate().is_err());
    g = volume();
    g.shape_xyz = [usize::MAX, 2, 2];
    assert!(g.validate().is_err());
    let point = PhysicalPoint {
        space: space(LengthUnit::Millimeter),
        xyz: [f64::INFINITY, 0., 0.],
    };
    assert!(point.in_space(&space(LengthUnit::Micrometer)).is_err());
    assert!(serde_json::from_str::<LengthUnit>("\"voxel\"").is_err());
}

#[test]
fn all_plane_corners_checked_even_if_far_corner_cancels() {
    let p = PlaneGrid {
        space: space(LengthUnit::Meter),
        shape_uv: [2, 2],
        origin_xyz: [1.2e308, -8e307, 0.],
        column_step_xyz: [-8e307, 8e307, 0.],
        row_step_xyz: [8e307, 8e307, 0.],
        normal_xyz: [0., 0., 1.],
    };
    assert!(p.validate().is_err());
}

#[test]
fn sampler_and_view_agree_at_nonbinary_upper_centres() -> Result<()> {
    let mut s = Ramp {
        layout: SourceLayout {
            shape_zyx: [5, 8, 9],
            chunk_zyx: [2, 3, 4],
            dtype: Dtype::F64,
            origin_xyz: [9.88788, 11.31769, -3.1297],
            spacing_xyz: [0.0199973, 0.0200317, 0.0398831],
            additional_workspace_bytes: 0,
        },
        unknown: false,
    };
    let grid = Grid::Volume(VolumeGrid {
        space: space(LengthUnit::Millimeter),
        shape_xyz: [9, 8, 5],
        origin_xyz: s.layout.origin_xyz,
        steps_xyz: [
            [s.layout.spacing_xyz[0], 0., 0.],
            [0., s.layout.spacing_xyz[1], 0.],
            [0., 0., s.layout.spacing_xyz[2]],
        ],
    });
    let budget = SamplingBudget {
        max_working_bytes: 100000,
        max_chunk_reads: 100,
        max_decoded_bytes: 100000,
    };
    for index in [[8., 7., 4.], [0., 0., 0.], [8., 0., 4.]] {
        let point = grid.world_at(&index)?;
        assert!(matches!(grid.locate(&point, 0.)?, QueryLocation::Inside(_)));
        let mut out = [Sample::default()];
        sampling::sample_points(&mut s, &[point.xyz], &mut out, budget)?;
        assert!(out[0].valid);
        close(
            out[0].value,
            1000. + index[0] + 2. * index[1] + 3. * index[2],
        );
    }
    for x in [-0.1, 8.1] {
        let point = grid.world_at(&[x, 3., 2.])?;
        assert!(matches!(
            grid.locate(&point, 0.)?,
            QueryLocation::OutsideSampleCentres
        ));
        let mut out = [Sample::default()];
        sampling::sample_points(&mut s, &[point.xyz], &mut out, budget)?;
        assert!(!out[0].valid);
    }
    let mut out = [Sample::default(); 2];
    let stats = sampling::sample_points(
        &mut s,
        &[[f64::MAX, 0., 0.], [f64::NAN, 0., 0.]],
        &mut out,
        budget,
    )?;
    assert_eq!(stats.outside_points, 2);
    assert!(out.iter().all(|x| !x.valid));
    s.layout.origin_xyz = [1e12; 3];
    s.layout.spacing_xyz = [1e-6; 3];
    let p = s.layout.origin_xyz;
    assert!(sampling::sample_points(&mut s, &[p], &mut [Sample::default()], budget).is_err());
    Ok(())
}
#[test]
fn stored_level_cannot_silently_change_native_resolution() {
    let mut s = view("a", "0").scale;
    s.actual_grid.steps_xyz[0][0] *= 2.;
    s.resampling = Some(ResamplingRecord {
        operator: "linear".into(),
        recipe_revision: "v1".into(),
    });
    assert!(s.validate().is_err());
}
