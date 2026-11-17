use blockflow::{
    dtype::Dtype,
    error::Result,
    model_training::ImageSourceRevision,
    model_view_sampling::*,
    model_views::*,
    sampling::{SampleChunk, SampleSource, SourceLayout},
    voxels::Voxels,
};
use ndarray::Array3;
struct Ramp {
    layout: SourceLayout,
    mask: bool,
    zero: bool,
    fail: bool,
    reads: usize,
}
impl SampleSource for Ramp {
    fn layout(&self) -> &SourceLayout {
        &self.layout
    }
    fn read_chunk(&mut self, start: [usize; 3], shape: [usize; 3]) -> Result<SampleChunk> {
        self.reads += 1;
        if self.fail {
            return Err(blockflow::Error::invalid("intentional IO failure"));
        }
        let values = Array3::from_shape_fn(shape, |(z, y, x)| {
            let i = [start[2] + x, start[1] + y, start[0] + z];
            let p: [f64; 3] = std::array::from_fn(|d| {
                self.layout.origin_xyz[d] + i[d] as f64 * self.layout.spacing_xyz[d]
            });
            if self.zero {
                0.
            } else {
                2. * p[0] - 3. * p[1] + 0.5 * p[2]
            }
        });
        Ok(SampleChunk {
            values: Voxels::from(values),
            valid: self.mask.then(|| vec![false; shape.iter().product()]),
        })
    }
}
fn space() -> CoordinateSystem {
    CoordinateSystem {
        id: "specimen-native".into(),
        unit: LengthUnit::Millimeter,
    }
}
fn setup() -> (Ramp, ModelView, SelectedSource) {
    let grid = VolumeGrid {
        space: space(),
        shape_xyz: [7, 6, 5],
        origin_xyz: [9.88788, 11.31769, -3.1297],
        steps_xyz: [[0.02, 0., 0.], [0., 0.03, 0.], [0., 0., 0.04]],
    };
    let source = ImageSourceRevision {
        dataset_id: "sample".into(),
        dataset_revision_id: "sha256:pixels".into(),
        timepoint: 3,
        channel_indices: vec![1, 4],
    };
    let view = ModelView {
        name: "caller-level".into(),
        input_schema_revision: "v1".into(),
        source: source.clone(),
        scale: ResolvedScale {
            request: ScaleRequest::StoredLevel { id: "2".into() },
            stored_level_id: "2".into(),
            stored_grid: grid.clone(),
            actual_grid: grid.clone(),
            resampling: None,
        },
        grid: Grid::Volume(grid.clone()),
        extraction: ResamplingRecord {
            operator: "linear".into(),
            recipe_revision: "direct-v1".into(),
        },
        coverage: Coverage::Constant {
            sample: CoverageSample {
                state: CoverageState::Unknown,
                acquired_fraction: None,
            },
        },
    };
    let src = Ramp {
        layout: SourceLayout {
            shape_zyx: [5, 6, 7],
            chunk_zyx: [2, 3, 3],
            dtype: Dtype::F64,
            origin_xyz: grid.origin_xyz,
            spacing_xyz: [0.02, 0.03, 0.04],
            additional_workspace_bytes: 128,
        },
        mask: false,
        zero: false,
        fail: false,
        reads: 0,
    };
    let selected = SelectedSource {
        revision: source,
        channel_index: 4,
        layout_space: space(),
        stored_level_id: "2".into(),
        support: SourceSupport::FullAcquisition,
    };
    (src, view, selected)
}
fn budget(batch: usize) -> MaterializationBudget {
    MaterializationBudget {
        max_working_bytes: 1_000_000,
        batch_points: batch,
        max_chunk_reads: 10000,
        max_decoded_bytes: 10_000_000,
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}
#[test]
fn ramp_volume_chunking_owned_core_and_budget_account_for_caller_buffers() -> Result<()> {
    let (mut src, view, selected) = setup();
    let a = materialize(&mut src, &view, selected.clone(), None, budget(7))?;
    let b = materialize(&mut src, &view, selected.clone(), None, budget(1000))?;
    assert_eq!(a.values, b.values);
    assert_eq!(a.coverage, b.coverage);
    assert!(a
        .coverage
        .iter()
        .all(|c| *c == MaterializedCoverage::Acquired));
    for z in 0..5 {
        for y in 0..6 {
            for x in 0..7 {
                let p = view.grid.world_at(&[x as f64, y as f64, z as f64])?;
                close(
                    a.values[x + 7 * (y + 6 * z)],
                    2. * p.xyz[0] - 3. * p.xyz[1] + 0.5 * p.xyz[2],
                );
            }
        }
    }
    let c = materialize(
        &mut src,
        &view,
        selected.clone(),
        Some(ViewRegion {
            start: vec![2, 1, 1],
            shape: vec![3, 2, 2],
        }),
        budget(3),
    )?;
    assert_eq!(c.values.len(), 12);
    close(c.values[0], a.values[2 + 7 * (1 + 6)]);
    let before = src.reads;
    let mut limit = budget(7);
    limit.max_working_bytes = a.peak_planned_working_bytes - 1;
    assert!(materialize(&mut src, &view, selected.clone(), None, limit).is_err());
    assert_eq!(before, src.reads);
    let mut limit = budget(7);
    limit.max_working_bytes = a.peak_planned_working_bytes;
    assert!(materialize(&mut src, &view, selected.clone(), None, limit).is_ok());
    let before = src.reads;
    let mut limit = budget(7);
    limit.max_chunk_reads = a.sampling.chunk_reads - 1;
    assert!(materialize(&mut src, &view, selected.clone(), None, limit).is_err());
    assert!(src.reads - before <= limit.max_chunk_reads);
    let mut limit = budget(7);
    limit.max_decoded_bytes = a.sampling.decoded_bytes - 1;
    assert!(materialize(&mut src, &view, selected.clone(), None, limit).is_err());
    let mut limit = budget(7);
    limit.max_chunk_reads = 0;
    assert!(materialize(&mut src, &view, selected, None, limit).is_err());
    Ok(())
}
#[test]
fn reflected_oblique_volume_planes_and_units_preserve_physical_ramp() -> Result<()> {
    let (mut src, mut view, selected) = setup();
    let o = view.scale.stored_grid.origin_xyz;
    view.grid = Grid::Volume(VolumeGrid {
        space: CoordinateSystem {
            unit: LengthUnit::Micrometer,
            ..space()
        },
        shape_xyz: [3, 3, 3],
        origin_xyz: [
            (o[0] + 0.08) * 1000.,
            (o[1] + 0.03) * 1000.,
            (o[2] + 0.12) * 1000.,
        ],
        steps_xyz: [[-10., 5., 0.], [2., 10., 0.], [0., 0., -20.]],
    });
    let a = materialize(&mut src, &view, selected.clone(), None, budget(4))?;
    assert!(a
        .coverage
        .iter()
        .all(|c| *c == MaterializedCoverage::Acquired));
    let mut i = 0;
    for z in 0..3 {
        for y in 0..3 {
            for x in 0..3 {
                let p = view
                    .grid
                    .world_at(&[x as f64, y as f64, z as f64])?
                    .in_space(&space())?;
                close(a.values[i], 2. * p[0] - 3. * p[1] + 0.5 * p[2]);
                i += 1;
            }
        }
    }
    let r = 0.5f64.sqrt();
    view.grid = Grid::Plane(PlaneGrid {
        space: space(),
        shape_uv: [3, 3],
        origin_xyz: [o[0] + 0.03, o[1] + 0.04, o[2] + 0.03],
        column_step_xyz: [0.01 * r, 0.01 * r, 0.],
        row_step_xyz: [0., 0., 0.02],
        normal_xyz: [r, -r, 0.],
    });
    let p = materialize(&mut src, &view, selected, None, budget(2))?;
    assert_eq!(p.values.len(), 9);
    assert!(p
        .coverage
        .iter()
        .all(|c| *c == MaterializedCoverage::Acquired));
    Ok(())
}
#[test]
fn caller_physical_pitch_must_resolve_to_genuine_selected_level() -> Result<()> {
    let (mut src, mut view, selected) = setup();
    view.scale.request = ScaleRequest::PhysicalPitch {
        pitch_xyz: [0.04, 0.06, 0.08],
        unit: LengthUnit::Millimeter,
    };
    view.scale.actual_grid.shape_xyz = [4, 3, 3];
    view.scale.actual_grid.steps_xyz = [[0.04, 0., 0.], [0., 0.06, 0.], [0., 0., 0.08]];
    view.scale.resampling = Some(ResamplingRecord {
        operator: "linear".into(),
        recipe_revision: "direct-grid-v1".into(),
    });
    view.grid = Grid::Volume(view.scale.actual_grid.clone());
    assert!(materialize(&mut src, &view, selected.clone(), None, budget(3)).is_err());
    view.scale.actual_grid = view.scale.stored_grid.clone();
    view.scale.request = ScaleRequest::PhysicalPitch {
        pitch_xyz: [0.02, 0.03, 0.04],
        unit: LengthUnit::Millimeter,
    };
    view.scale.resampling = None;
    view.grid = Grid::Volume(view.scale.stored_grid.clone());
    let a = materialize(&mut src, &view, selected.clone(), None, budget(3))?;
    assert_eq!(a.values.len(), 210);
    assert!(a
        .coverage
        .iter()
        .all(|c| *c == MaterializedCoverage::Acquired));
    let mut wrong = selected.clone();
    wrong.channel_index = 7;
    assert!(materialize(&mut src, &view, wrong, None, budget(3)).is_err());
    let mut wrong = selected;
    wrong.revision.timepoint = 4;
    assert!(materialize(&mut src, &view, wrong, None, budget(3)).is_err());
    view.extraction.operator = "nearest".into();
    let (_, _, selected) = setup();
    assert!(materialize(&mut src, &view, selected, None, budget(3)).is_err());
    Ok(())
}
#[test]
fn acquisition_cells_unsupported_centres_unknown_zero_and_unexported_are_distinct() -> Result<()> {
    let (mut src, mut view, mut selected) = setup();
    let o = view.scale.stored_grid.origin_xyz;
    view.grid = Grid::Plane(PlaneGrid {
        space: space(),
        shape_uv: [4, 1],
        origin_xyz: [o[0] - 0.015, o[1], o[2]],
        column_step_xyz: [0.01, 0., 0.],
        row_step_xyz: [0., 0.03, 0.],
        normal_xyz: [0., 0., 1.],
    });
    let a = materialize(&mut src, &view, selected.clone(), None, budget(2))?;
    assert_eq!(
        a.coverage,
        [
            MaterializedCoverage::OutsideAcquisitionCells,
            MaterializedCoverage::UnsupportedInterpolationCentres,
            MaterializedCoverage::Acquired,
            MaterializedCoverage::Acquired
        ]
    );
    assert!(a.values[..2].iter().all(|v| v.is_nan()));
    src.zero = true;
    let zero = materialize(&mut src, &view, selected.clone(), None, budget(2))?;
    assert_eq!(zero.values[2], 0.);
    assert_eq!(zero.coverage[2], MaterializedCoverage::Acquired);
    src.zero = false;
    src.mask = true;
    let a = materialize(&mut src, &view, selected.clone(), None, budget(2))?;
    assert_eq!(a.coverage[2], MaterializedCoverage::MaskedUnknown);
    src.mask = false;
    src.layout.origin_xyz[0] = o[0] + 0.02;
    src.layout.shape_zyx[2] = 5;
    selected.support = SourceSupport::ExportedCrop {
        start_xyz: [1, 0, 0],
    };
    view.grid = Grid::Plane(PlaneGrid {
        space: space(),
        shape_uv: [3, 1],
        origin_xyz: o,
        column_step_xyz: [0.02, 0., 0.],
        row_step_xyz: [0., 0.03, 0.],
        normal_xyz: [0., 0., 1.],
    });
    let a = materialize(&mut src, &view, selected.clone(), None, budget(2))?;
    assert_eq!(a.coverage[0], MaterializedCoverage::UnexportedCrop);
    assert_eq!(a.coverage[1], MaterializedCoverage::Acquired);
    src.fail = true;
    assert!(materialize(&mut src, &view, selected, None, budget(2)).is_err());
    Ok(())
}
