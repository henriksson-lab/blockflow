// SPDX-License-Identifier: MIT
//! Planned bead calibration over one selected OME-Zarr channel and time point.
use blockflow::{
    assemble::{ImageId, PlanBuilder},
    budget::{self, MemoryCap},
    fragment::{fold_fragments, FragmentOp},
    geometry::BlockGrid,
    ome_zarr::OmeVolumePyramid,
    op::Chain,
    ops::{
        interest::BlobResponseOp,
        psf_fit::{BeadFitOp, BeadOptions, PsfAccumulator},
        ridge::Boundary,
    },
    region::Region,
    strategy::{execute_phases, Hints},
    table::{Table, Value},
    zarr_env::ZarrEnvironment,
    Error, Result, Voxels,
};
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value as Json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub input: PathBuf,
    pub channel: usize,
    pub time: usize,
    pub level: usize,
    pub options: BeadOptions,
    pub block: [usize; 3],
    pub workers: usize,
    pub memory_mb: u64,
    pub minimum_beads: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Frame {
    pub spacing: [f64; 3],
    pub origin: [f64; 3],
    pub axes: Vec<Json>,
}
fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(Error::backend)
}
pub fn write_json(path: &Path, value: &Json) -> Result<()> {
    io(std::fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(Error::backend)?,
    ))
}

/// Compose dataset transforms followed by global transforms, including the
/// selected level's scale. PSF coordinates later use displacements, not origin.
pub fn frame(pyramid: &OmeVolumePyramid, level: usize) -> Result<Frame> {
    let metadata: Json =
        serde_json::from_slice(&io(std::fs::read(pyramid.image_root().join("zarr.json")))?)
            .map_err(Error::backend)?;
    let multi = metadata
        .pointer("/attributes/ome/multiscales/0")
        .or_else(|| metadata.pointer("/attributes/multiscales/0"))
        .ok_or_else(|| Error::invalid("missing multiscale metadata"))?;
    let axes = multi
        .get("axes")
        .or_else(|| multi.pointer("/coordinateSystems/0/axes"))
        .and_then(Json::as_array)
        .ok_or_else(|| Error::invalid("missing OME axes"))?;
    let mut positions = Vec::new();
    let mut selected = Vec::new();
    for name in ["z", "y", "x"] {
        let (index, axis) = axes
            .iter()
            .enumerate()
            .find(|(_, a)| {
                a.as_str()
                    .or_else(|| a.get("name").and_then(Json::as_str))
                    .is_some_and(|n| n.eq_ignore_ascii_case(name))
            })
            .ok_or_else(|| Error::invalid("missing spatial axis"))?;
        positions.push(index);
        let mut axis = if axis.is_string() {
            json!({"type":"space"})
        } else {
            axis.clone()
        };
        axis["name"] = json!(name);
        selected.push(axis);
    }
    let dataset = multi
        .get("datasets")
        .and_then(Json::as_array)
        .and_then(|v| v.get(level))
        .ok_or_else(|| Error::invalid("missing requested pyramid level"))?;
    let mut result = Frame {
        spacing: [1.; 3],
        origin: [0.; 3],
        axes: selected,
    };
    for owner in [dataset, multi] {
        if let Some(transforms) = owner.get("coordinateTransformations") {
            for t in transforms
                .as_array()
                .ok_or_else(|| Error::invalid("transform list must be an array"))?
            {
                let kind = t
                    .get("type")
                    .and_then(Json::as_str)
                    .ok_or_else(|| Error::invalid("missing transform type"))?;
                if kind != "scale" && kind != "translation" {
                    return Err(Error::invalid(
                        "PSF example supports scale/translation transforms only",
                    ));
                }
                let values = t
                    .get(kind)
                    .and_then(Json::as_array)
                    .filter(|v| v.len() == axes.len())
                    .ok_or_else(|| Error::invalid("spatial transform rank mismatch"))?;
                for (a, &index) in positions.iter().enumerate() {
                    let v = values[index]
                        .as_f64()
                        .filter(|v| v.is_finite())
                        .ok_or_else(|| Error::invalid("nonfinite spatial transform"))?;
                    if kind == "scale" {
                        if v <= 0. {
                            return Err(Error::invalid(
                                "PSF calibration requires positive voxel spacing",
                            ));
                        }
                        result.spacing[a] *= v;
                        result.origin[a] *= v;
                    } else {
                        result.origin[a] += v;
                    }
                }
            }
        }
    }
    if result
        .spacing
        .iter()
        .chain(&result.origin)
        .any(|v| !v.is_finite())
    {
        return Err(Error::invalid("spatial transform overflow"));
    }
    Ok(result)
}
fn psf_metadata(frame: &Frame, shape: [usize; 3], kind: &str) -> Json {
    let translation: Vec<f64> = (0..3)
        .map(|a| -((shape[a] / 2) as f64) * frame.spacing[a])
        .collect();
    json!({"zarr_format":3,"node_type":"group","attributes":{"ome":{"version":"0.5","multiscales":[{"version":"0.5","name":kind,"axes":frame.axes,"datasets":[{"path":"level0","coordinateTransformations":[{"type":"scale","scale":frame.spacing},{"type":"translation","translation":translation}]}]}]},"blockflow_psf":{"kind":kind,"center_index_zyx":shape.map(|d|d/2),"normalization":"unit sum","units":"relative voxel-integrated response"}}})
}

pub fn calibrate(config: &Config, out: &Path) -> Result<Json> {
    config.options.validate()?;
    if config.workers == 0 || config.minimum_beads == 0 {
        return Err(Error::invalid("workers and minimum beads must be positive"));
    }
    budget::set_process_cap(MemoryCap::resolve(Some(
        config
            .memory_mb
            .checked_mul(1 << 20)
            .ok_or_else(|| Error::invalid("memory cap overflow"))?,
    )));
    let budget = budget::process_budget();
    let pyramid = OmeVolumePyramid::open(&config.input, config.channel, config.time)?;
    let source = pyramid.attached_level(config.level)?;
    let (dtype, shape) = source.metadata()?;
    if shape.iter().any(|&d| d < 5) {
        return Err(Error::invalid(
            "PSF calibration requires a 3D bead stack with at least five pixels per axis",
        ));
    }
    let spatial = frame(&pyramid, config.level)?;
    let grid = BlockGrid::new(shape, config.block)?;
    let mut plan = PlanBuilder::new(shape, dtype, grid);
    plan.pixels(Chain::op(BlobResponseOp::laplacian_of_gaussian(
        "bead LoG response",
        config.options.fit.initial_sigma,
        3.,
        Boundary::Clamp,
    )?))?;
    let op = BeadFitOp::new(
        ImageId::from(0),
        dtype,
        config.options.clone(),
        "beads",
        "psf.partials",
    )?;
    let schema = op.schema().clone();
    let max_read = std::array::from_fn(|a| {
        config.block[a]
            .saturating_add(2 * config.options.halo()[a])
            .min(shape[a])
    });
    // Final export holds one decoded row fragment plus the small accumulator.
    let export_bytes = op
        .scratch_bytes(max_read)
        .saturating_add(config.options.psf_shape()?.iter().product::<usize>() as u64 * 128);
    if export_bytes > budget.total() {
        return Err(Error::invalid(
            "calibration block/PSF exceeds memory cap; reduce --block or fitting windows",
        ));
    }
    plan.fragments(op)?;
    let assembly = plan.finish()?;
    io(std::fs::create_dir(out))?;
    let env = ZarrEnvironment::attach(out.join("work"), &[source])?.with_cache(budget.total() / 8);
    let start = Instant::now();
    execute_phases(
        "bead-psf-calibration",
        &assembly.workflow,
        &assembly.decomposition,
        &Hints {
            concurrency: config.workers,
            ..Default::default()
        },
        &env,
        &[],
        &assembly.work(),
    )?;
    let seconds = start.elapsed().as_secs_f64();
    let _export_lease = budget
        .try_acquire_reclaiming(export_bytes)
        .ok_or_else(|| Error::invalid("calibration export cannot acquire its memory lease"))?;
    let mut accumulator = PsfAccumulator::new(config.options.psf_shape()?)?;
    fold_fragments(&env, "psf.partials", &mut |_, bytes| {
        let partial: PsfAccumulator = serde_json::from_slice(bytes).map_err(Error::backend)?;
        accumulator.merge(&partial)
    })?;
    let mut csv = BufWriter::new(io(File::create(out.join("beads.csv")))?);
    let mut names = vec!["anchor_z".to_string(), "anchor_y".into(), "anchor_x".into()];
    names.extend(schema.columns().iter().map(|c| c.name().to_owned()));
    names.extend(
        [
            "physical_z",
            "physical_y",
            "physical_x",
            "fwhm_z",
            "fwhm_y",
            "fwhm_x",
        ]
        .map(str::to_owned),
    );
    io(writeln!(csv, "{}", names.join(",")))?;
    fold_fragments(&env, "beads", &mut |_, bytes| {
        let mut table = Table::new(shape, schema.clone())?;
        table.write([0; 3], bytes)?;
        table.seal()?;
        for row in table.scan(&Region::whole(&shape))? {
            let mut cells: Vec<String> = row.at().iter().map(ToString::to_string).collect();
            for c in 0..schema.columns().len() {
                cells.push(match row.value(c)? {
                    Value::U64(v) => v.to_string(),
                    Value::F64(v) => v.to_string(),
                });
            }
            for a in 0..3 {
                cells.push((spatial.origin[a] + row.f64(5 + a)? * spatial.spacing[a]).to_string());
            }
            for a in 0..3 {
                cells.push(
                    (2. * (2. * std::f64::consts::LN_2).sqrt()
                        * row.f64(8 + a)?
                        * spatial.spacing[a])
                        .to_string(),
                );
            }
            io(writeln!(csv, "{}", cells.join(",")))?;
        }
        Ok(())
    })?;
    io(csv.flush())?;
    let success = accumulator.counts[0] >= config.minimum_beads;
    let captured_mass = accumulator
        .mean_sigma()
        .map(|sigma| {
            blockflow::ops::psf_fit::gaussian_patch(
                accumulator.shape,
                accumulator.shape.map(|d| (d / 2) as f64),
                sigma,
                1.,
                0.,
            )
            .map(|v| v.iter().sum::<f64>())
        })
        .transpose()?;
    let summary = json!({"status":if success {"ok"} else {"insufficient_beads"},"config":config,"frame":spatial,"candidates":accumulator.candidates,"accepted":accumulator.counts[0],
        "rejection_counts":{"accepted":accumulator.counts[0],"edge":accumulator.counts[1],"crowded":accumulator.counts[2],"saturated":accumulator.counts[3],"invalid_data":accumulator.counts[4],"fit_failed":accumulator.counts[5],"quality":accumulator.counts[6]},
        "mean_sigma_pixels_zyx":accumulator.mean_sigma(),"gaussian_mass_inside_crop_at_mean_widths":captured_mass,"psf_shape_zyx":accumulator.shape,"planned_seconds":seconds,"blocks":assembly.decomposition.phases.last().unwrap().blocks.len(),
        "maximum_read_voxels":max_read.iter().product::<usize>(),"export_admitted_bytes":export_bytes,"working_budget_bytes":budget.total(),
        "empirical_psf":out.join("psf/level0"),"gaussian_psf":out.join("gaussian-psf/level0"),
        "scope":"isolated subresolution beads, one spatially invariant PSF; Poisson count-like intensity model; no camera calibration or finite bead correction"});
    write_json(&out.join("summary.json"), &summary)?;
    if !success {
        return Err(Error::invalid(
            "too few accepted beads; inspect beads.csv and summary.json",
        ));
    }
    let (empirical, model) = accumulator.psfs()?;
    for (name, psf) in [("psf", empirical), ("gaussian-psf", model)] {
        let image =
            Array3::from_shape_vec(psf.shape(), psf.weights().to_vec()).map_err(Error::backend)?;
        ZarrEnvironment::create(out.join(name), &Voxels::from(image), psf.shape())?;
        write_json(
            &out.join(name).join("zarr.json"),
            &psf_metadata(&spatial, psf.shape(), name),
        )?;
    }
    Ok(summary)
}

fn uniform(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (((*seed >> 11) as f64) + 0.5) / (1u64 << 53) as f64
}
fn poisson(mean: f64, seed: &mut u64) -> f64 {
    let mut remaining = mean;
    let mut result = 0u64;
    while remaining > 0. {
        let chunk = remaining.min(20.);
        remaining -= chunk;
        let limit = (-chunk).exp();
        let mut product = 1.;
        let mut count = 0;
        loop {
            product *= uniform(seed);
            if product <= limit {
                break;
            }
            count += 1;
        }
        result += count;
    }
    result as f64
}
pub fn prepare(out: &Path) -> Result<()> {
    io(std::fs::create_dir(out))?;
    let shape = [40, 88, 104];
    let sigma = [1.8, 1.15, 1.4];
    let centers = [
        [12.3, 20.2, 20.3],
        [12.2, 20.3, 52.1],
        [24.15, 52.3, 20.2],
        [24.3, 52.1, 52.3],
        [12.2, 72.2, 78.1],
        [12.2, 72.3, 86.2],
        [2.2, 32.2, 82.3],
        [28.2, 20.1, 82.2],
    ];
    let mut data = vec![4.; shape.iter().product()];
    for center in centers {
        let values = blockflow::ops::psf_fit::gaussian_patch(shape, center, sigma, 20000., 0.)?;
        for (a, b) in data.iter_mut().zip(values) {
            *a += b;
        }
    }
    let mut seed = 0x99a1faeae391b113;
    let mut data: Vec<f32> = data
        .into_iter()
        .map(|v| poisson(v, &mut seed) as f32)
        .collect();
    data[(28 * shape[1] + 20) * shape[2] + 82] = 10000.;
    let image = Array3::from_shape_vec(shape, data).map_err(Error::backend)?;
    ZarrEnvironment::create(out.join("beads"), &Voxels::from(image), [10, 22, 26])?;
    let frame = Frame {
        spacing: [0.4, 0.1, 0.1],
        origin: [2., 3., 4.],
        axes: ["z", "y", "x"]
            .map(|name| json!({"name":name,"type":"space","unit":"micrometer"}))
            .to_vec(),
    };
    let mut metadata = psf_metadata(&frame, shape, "synthetic calibration beads");
    metadata["attributes"]["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"] = json!([{"type":"scale","scale":frame.spacing},{"type":"translation","translation":frame.origin}]);
    write_json(&out.join("beads/zarr.json"), &metadata)?;
    write_json(
        &out.join("truth.json"),
        &json!({"sigma_pixels_zyx":sigma,"centers_zyx":centers,"isolated_beads":4,"crowded_beads":2,"edge_beads":1,"saturated_beads":1,"flux":20000.,"background":4.,"noise":"seeded Poisson, plus one saturated pixel"}),
    )?;
    Ok(())
}
