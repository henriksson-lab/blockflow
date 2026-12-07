//! Synthetic EM volumes with exact ground truth, for tuning and ablations
//! (PLAN.md section 2A). The generator and the image formation model are
//! blockflow's `synthetic_tissue`; this file holds presets calibrated by eye
//! against the Devendra volumes (z spacing 1.5 xy, membranes 2-3 px, dark
//! organelles, scan-line noise, slice jitter and brightness drift).

use blockflow::segmentation_metrics::Skeletons;
use blockflow::synthetic_tissue::{
    generate_tissue, render_tissue, CurtainSpec, DriftSpec, EcsSpec, FibreSpec, FillSpec,
    JitterSpec, MembranePolarity, MitochondriaSpec, MyelinSpec, NeuriteSpec, OutputSpec,
    ProcessShape, RenderSpec, ScanlineSpec, ShotNoiseSpec, SomaSpec, TissueSpec, TissueTruth,
    VesicleSpec,
};
use blockflow::{Error, Result};
use ndarray::Array3;

/// What kind of tissue a preset imitates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// `8847`: a fascicle of long, partly myelinated fibres plus a soma.
    Fibres,
    /// `apical` / neuropil: many thin branching neurites, somata, glia fill.
    Neuropil,
}

impl std::str::FromStr for Preset {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "fibres" => Ok(Preset::Fibres),
            "neuropil" => Ok(Preset::Neuropil),
            other => Err(Error::invalid(format!(
                "unknown preset {other}; fibres|neuropil"
            ))),
        }
    }
}

fn process(radius: [f64; 2]) -> ProcessShape {
    ProcessShape {
        radius,
        min_radius: 2.0,
        radius_variation: 0.3,
        radius_wavelength: 20.0,
        persistence: 60.0,
        max_turn: 0.15,
        length: [80.0, 400.0],
        branch_rate: 0.01,
        max_branches: 4,
        branch_radius_factor: 0.7,
        branch_spread: [0.6, 1.4],
        neck_rate: 0.01,
        neck_factor: 0.6,
        neck_length: 6.0,
        varicosity_rate: 0.01,
        varicosity_factor: 1.6,
        varicosity_length: 8.0,
    }
}

pub fn tissue_spec(preset: Preset, shape: [usize; 3], seed: u64) -> TissueSpec {
    let base = TissueSpec::empty(shape, seed, crate::SPACING);
    let fill = FillSpec {
        object_growth: 1.0,
        seeds: (shape[1] * shape[2]) / 1500,
        min_seed_distance: 3.0,
        seed_spacing: 12.0,
        texture: 3.0,
        texture_scale: 6.0,
    };
    match preset {
        Preset::Fibres => TissueSpec {
            fibres: Some(FibreSpec {
                bundles: 2,
                direction: Some([0.1, 0.3, 1.0]),
                bundle_radius: [shape[1] as f64 * 0.3, shape[1] as f64 * 0.45],
                fibre_radius: [3.0, 12.0],
                gap: 1.0,
                attempts: 3000,
                wiggle_amplitude: 4.0,
                wiggle_wavelength: 120.0,
                own_wiggle: 0.4,
                radius_variation: 0.2,
            }),
            somata: Some(SomaSpec {
                count: 1,
                radius: [30.0, 45.0],
                elongation: 1.3,
                irregularity: 0.2,
                irregularity_scale: 0.5,
                neurites: [1, 2],
                shape: process([3.0, 6.0]),
            }),
            neurites: Some(NeuriteSpec {
                count: 30,
                enter_from_face: 0.8,
                shape: process([2.5, 5.0]),
            }),
            fill,
            ecs: Some(EcsSpec {
                width: 1.0,
                fraction: 0.1,
            }),
            collision_tolerance: 0.1,
            min_fragment_voxels: 20,
            ..base
        },
        Preset::Neuropil => TissueSpec {
            somata: Some(SomaSpec {
                count: 2,
                radius: [20.0, 30.0],
                elongation: 1.4,
                irregularity: 0.25,
                irregularity_scale: 0.5,
                neurites: [3, 5],
                shape: process([2.5, 5.0]),
            }),
            neurites: Some(NeuriteSpec {
                count: (shape[1] * shape[2]) / 400,
                enter_from_face: 0.6,
                shape: process([2.5, 6.0]),
            }),
            fill,
            ecs: Some(EcsSpec {
                width: 1.0,
                fraction: 0.1,
            }),
            collision_tolerance: 0.1,
            min_fragment_voxels: 20,
            ..base
        },
    }
}

pub fn render_spec(preset: Preset, seed: u64) -> RenderSpec {
    RenderSpec {
        seed,
        polarity: MembranePolarity::AsConfigured,
        membrane_thickness: 2.5,
        membrane_intensity: 0.08,
        cytoplasm: [0.45, 0.85],
        texture: 0.08,
        texture_scale: 4.0,
        extracellular: 0.35,
        mitochondria: Some(MitochondriaSpec {
            density: 2e-4,
            length: [6.0, 20.0],
            radius: [1.0, 3.0],
            intensity: 0.25,
        }),
        vesicles: Some(VesicleSpec {
            density: 1e-3,
            radius: [0.7, 1.5],
            intensity: 0.3,
        }),
        myelin: match preset {
            Preset::Fibres => Some(MyelinSpec {
                fraction: 0.2,
                thickness: 2.0,
                intensity: 0.15,
            }),
            Preset::Neuropil => None,
        },
        psf_sigma: [0.5, 0.8, 0.8],
        jitter: Some(JitterSpec {
            sigma: 0.7,
            subpixel: true,
        }),
        drift: Some(DriftSpec {
            gain_step: 0.01,
            offset_step: 0.005,
        }),
        curtaining: Some(CurtainSpec {
            amplitude: 0.02,
            column_fraction: 0.05,
            run: [5, 20],
        }),
        shot_noise: Some(ShotNoiseSpec {
            photons_per_unit: 250.0,
            read_noise: 0.02,
        }),
        scanline: Some(ScanlineSpec {
            sigma: 0.02,
            correlation: 0.7,
        }),
        output: OutputSpec {
            offset: 4000.0,
            scale: 40000.0,
            range: [1, 65535],
        },
    }
}

pub struct SyntheticVolume {
    pub raw: Array3<u16>,
    pub truth: TissueTruth,
    /// The renderer translates slices by `shifts`; the truth is not
    /// translated. Scoring against the truth therefore needs the pipeline to
    /// undo the jitter (slice alignment), which is part of what is tested.
    pub shifts: Vec<[f64; 2]>,
}

/// `jitter = false` renders without slice translation, so the truth is
/// registered with the image (scoring); `true` tests alignment as well.
pub fn generate(
    preset: Preset,
    shape: [usize; 3],
    seed: u64,
    jitter: bool,
) -> Result<SyntheticVolume> {
    let truth = generate_tissue(&tissue_spec(preset, shape, seed))?;
    let mut render = render_spec(preset, seed ^ 0x5eed);
    if !jitter {
        render.jitter = None;
    }
    let formed = render_tissue(truth.labels.view(), truth.spacing, truth.hints(), &render)?;
    Ok(SyntheticVolume {
        raw: formed.image,
        shifts: formed.shifts,
        truth,
    })
}

/// Skeletons in the metrics' convention: node at voxel centre `round(node)`,
/// whereas the generator's node lies in voxel `floor(node)`.
pub fn metric_skeletons(truth: &TissueTruth) -> Skeletons {
    let mut out = Skeletons::default();
    for skeleton in &truth.skeletons {
        let base = out.nodes.len();
        for node in &skeleton.nodes {
            out.nodes
                .push([node[0] - 0.5, node[1] - 0.5, node[2] - 0.5]);
            out.skeleton_ids.push(skeleton.label as u64);
        }
        for edge in &skeleton.edges {
            out.edges
                .push([base + edge[0] as usize, base + edge[1] as usize]);
        }
    }
    out
}

/// Write skeletons as JSON `{nodes, edges, skeleton_ids}`.
pub fn skeletons_to_json(skeletons: &Skeletons) -> String {
    serde_json::json!({
        "nodes": skeletons.nodes,
        "edges": skeletons.edges,
        "skeleton_ids": skeletons.skeleton_ids,
    })
    .to_string()
}

pub fn skeletons_from_json(text: &str) -> Result<Skeletons> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(Error::backend)?;
    let get = |key: &str| {
        value
            .get(key)
            .cloned()
            .ok_or_else(|| Error::invalid(format!("missing {key}")))
    };
    Ok(Skeletons {
        nodes: serde_json::from_value(get("nodes")?).map_err(Error::backend)?,
        edges: serde_json::from_value(get("edges")?).map_err(Error::backend)?,
        skeleton_ids: serde_json::from_value(get("skeleton_ids")?).map_err(Error::backend)?,
    })
}
