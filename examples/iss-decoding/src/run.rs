// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use blockflow::ome_zarr::resolve_ome_image_group;
use blockflow::zarr_env::{PyramidSpec, ZarrEnvironment};
use blockflow::Voxels;
use ndarray::Array3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::grid::{self, Grid};
use crate::{Args, Coordinates, Spot, DEFAULT_ANCHOR_MINIMUM, DEFAULT_THRESHOLD};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Manifest {
    schema_version: u32,
    input: Input,
    registration: Registration,
    placement: Placement,
    assignment: Assignment,
    output: Output,
    #[serde(default)]
    detection: Detection,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Input {
    format: InputFormat,
    path: PathBuf,
    colors: String,
    grid: Option<Grid>,
    #[serde(default)]
    fields: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum InputFormat {
    Spacetx,
    StitchedTiffs,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    mode: RegistrationMode,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum RegistrationMode {
    AlreadyAligned,
    DapiTranslation,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum Placement {
    SpacetxPixelBounds {
        #[serde(default)]
        clip_padding: bool,
    },
    FieldOrigins {
        origins: BTreeMap<String, [usize; 2]>,
        #[serde(default)]
        clip_padding: bool,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Assignment {
    codebook: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Output {
    image: PathBuf,
    reference_tiff: Option<PathBuf>,
    layer: String,
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Detection {
    threshold: f64,
    peak_calls: bool,
    anchors: BTreeMap<String, PathBuf>,
    anchor_minimum: f64,
}

impl Default for Detection {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            peak_calls: false,
            anchors: BTreeMap::new(),
            anchor_minimum: DEFAULT_ANCHOR_MINIMUM,
        }
    }
}

impl Manifest {
    fn excluded_grid_field(&self, field: &str) -> bool {
        matches!(self.input.format, InputFormat::StitchedTiffs)
            && !self.input.fields.is_empty()
            && !self.input.fields.iter().any(|name| name == field)
    }

    pub(crate) fn load(
        path: &Path,
        inputs: &mut InputFiles,
    ) -> Result<(Self, Args, Option<tempfile::TempDir>)> {
        let path = path
            .canonicalize()
            .with_context(|| format!("locating {}", path.display()))?;
        let bytes = inputs.read(&path)?;
        let mut manifest: Self = toml::from_str(std::str::from_utf8(&bytes)?)
            .with_context(|| format!("parsing {}", path.display()))?;
        ensure!(
            manifest.schema_version == 1,
            "unsupported ISS manifest schema version"
        );
        let base = path
            .parent()
            .context("manifest must have a parent directory")?;
        manifest.input.path = base.join(&manifest.input.path);
        manifest.assignment.codebook = base.join(&manifest.assignment.codebook);
        manifest.output.image = base.join(&manifest.output.image);
        if let Some(reference) = &mut manifest.output.reference_tiff {
            *reference = base.join(&*reference);
        }
        for anchor in manifest.detection.anchors.values_mut() {
            *anchor = base.join(&*anchor);
        }
        let register = matches!(
            manifest.registration.mode,
            RegistrationMode::DapiTranslation
        );
        let mut prepared = None;
        let experiment = match manifest.input.format {
            InputFormat::Spacetx => {
                ensure!(
                    manifest.input.grid.is_none(),
                    "input.grid applies only to stitched_tiffs"
                );
                ensure!(
                    manifest
                        .input
                        .path
                        .file_name()
                        .and_then(|name| name.to_str())
                        == Some("experiment.json"),
                    "SpaceTX input.path must name experiment.json"
                );
                manifest
                    .input
                    .path
                    .parent()
                    .context("experiment directory is missing")?
                    .to_owned()
            }
            InputFormat::StitchedTiffs => {
                let grid = manifest
                    .input
                    .grid
                    .as_ref()
                    .context("stitched_tiffs requires input.grid")?;
                let temp = tempfile::Builder::new()
                    .prefix("blockflow-iss-tiles-")
                    .tempdir()?;
                grid::prepare(
                    grid,
                    &manifest.input.path,
                    temp.path(),
                    manifest.input.colors.chars().count(),
                    register,
                    &manifest.input.fields,
                    inputs,
                )?;
                let path = temp.path().canonicalize()?;
                inputs.generated.push(path.clone());
                prepared = Some(temp);
                path
            }
        };
        let args = Args {
            run_manifest: None,
            experiment: Some(experiment),
            output: PathBuf::from("-"),
            fov: manifest.input.fields.clone(),
            colors: manifest.input.colors.clone(),
            threshold: manifest.detection.threshold,
            register,
            anchor: None,
            anchor_minimum: manifest.detection.anchor_minimum,
            peak_calls: manifest.detection.peak_calls,
            reference: None,
            match_radius: crate::DEFAULT_MATCH_RADIUS,
        };
        Ok((manifest, args, prepared))
    }
}

#[derive(Default)]
pub(crate) struct InputFiles {
    pub(crate) capture: bool,
    hashes: BTreeMap<PathBuf, String>,
    generated: Vec<PathBuf>,
}

impl InputFiles {
    pub(crate) fn read(&mut self, path: &Path) -> Result<Vec<u8>> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        if self.capture {
            let path = path.canonicalize()?;
            if self.generated.iter().any(|root| path.starts_with(root)) {
                return Ok(bytes);
            }
            let hash = format!("{:x}", Sha256::digest(&bytes));
            if let Some(previous) = self.hashes.insert(path.clone(), hash.clone()) {
                ensure!(
                    previous == hash,
                    "input changed during the run: {}",
                    path.display()
                );
            }
        }
        Ok(bytes)
    }
}

struct Codebook {
    rounds: usize,
    by_barcode: BTreeMap<String, String>,
    gene_ids: BTreeMap<String, usize>,
}

impl Codebook {
    fn read(path: &Path, colors: &str, inputs: &mut InputFiles) -> Result<Self> {
        let bytes = inputs.read(path)?;
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(bytes.as_slice());
        let mut by_barcode = BTreeMap::new();
        let mut rounds = None;
        for (index, record) in reader.records().enumerate() {
            let line = index + 1;
            let record = record.with_context(|| format!("reading codebook row {line}"))?;
            ensure!(
                record.len() >= 2,
                "codebook row {line} must start with barcode and gene"
            );
            let barcode = record[0].trim();
            let gene = record[1].trim();
            ensure!(
                !barcode.is_empty() && barcode.chars().all(|color| colors.contains(color)),
                "invalid barcode at codebook row {line}"
            );
            ensure!(!gene.is_empty(), "missing gene at codebook row {line}");
            let length = barcode.chars().count();
            ensure!(
                *rounds.get_or_insert(length) == length,
                "inconsistent barcode length at row {line}"
            );
            if let Some(previous) = by_barcode.insert(barcode.to_owned(), gene.to_owned()) {
                ensure!(previous == gene, "barcode {barcode} maps to multiple genes");
            }
        }
        let gene_ids = by_barcode
            .values()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
            .map(|(index, gene)| (gene.clone(), index + 1))
            .collect();
        Ok(Self {
            rounds: rounds.context("empty codebook")?,
            by_barcode,
            gene_ids,
        })
    }

    fn assign(&self, barcode: &str) -> (usize, &str, &'static str) {
        if barcode.contains('?') {
            return (0, "Unassigned", "incomplete");
        }
        match self.by_barcode.get(barcode) {
            Some(gene) => (self.gene_ids[gene], gene, "assigned"),
            None => (0, "Unassigned", "unlisted"),
        }
    }
}

#[derive(Serialize)]
struct FieldReport {
    origin_xy: [usize; 2],
    source_shape_yx: [usize; 2],
    cycle_offsets_dy_dx: Vec<[f64; 2]>,
    detected: usize,
    assigned: usize,
    unlisted: usize,
    incomplete: usize,
    outside_reference: usize,
}

pub(crate) struct FieldGeometry {
    pub(crate) shape: [usize; 2],
    pub(crate) bounds: Coordinates,
    pub(crate) rounds: usize,
    pub(crate) cycle_offsets: Vec<[f64; 2]>,
}

pub(crate) struct Publication {
    manifest: Manifest,
    codebook: Codebook,
    shape_xy: [usize; 2],
    reference_root: PathBuf,
    staged_reference: Option<tempfile::TempDir>,
    destination: PathBuf,
    staging: tempfile::TempDir,
    writer: csv::Writer<File>,
    reports: BTreeMap<String, FieldReport>,
    written: usize,
}

impl Publication {
    pub(crate) fn begin(
        manifest: Manifest,
        fields: &BTreeMap<String, PathBuf>,
        inputs: &mut InputFiles,
    ) -> Result<Self> {
        if let Placement::FieldOrigins { origins, .. } = &manifest.placement {
            for field in origins.keys() {
                ensure!(
                    fields.contains_key(field) || manifest.excluded_grid_field(field),
                    "placement names unknown field {field}"
                );
            }
        }
        for field in manifest.detection.anchors.keys() {
            ensure!(
                fields.contains_key(field) || manifest.excluded_grid_field(field),
                "anchor names unknown field {field}"
            );
        }
        let codebook = Codebook::read(
            &manifest.assignment.codebook,
            &manifest.input.colors,
            inputs,
        )?;
        let layer = &manifest.output.layer;
        ensure!(
            !layer.is_empty() && !layer.starts_with('.') && !layer.contains(['/', '\\']),
            "output.layer must be a non-hidden directory name"
        );
        let staged_reference = if let Some(source) = &manifest.output.reference_tiff {
            Some(create_reference(source, &manifest.output.image, inputs)?)
        } else {
            None
        };
        let open_path = staged_reference
            .as_ref()
            .map(tempfile::TempDir::path)
            .unwrap_or(&manifest.output.image);
        let (reference_root, shape_xy) = reference_geometry(open_path, inputs)?;
        let destination = reference_root.join("tables").join(layer);
        ensure_available(&destination)?;
        // RoZT discovers children of tables/, so stage elsewhere on the image filesystem.
        let staging = tempfile::Builder::new()
            .prefix(".iss-staging-")
            .tempdir_in(&reference_root)?;
        let mut writer = csv::Writer::from_path(staging.path().join("table.csv"))?;
        writer.write_record([
            "detection_id",
            "x",
            "y",
            "gene_id",
            "gene",
            "barcode",
            "assignment",
            "confidence",
            "response",
            "tile",
            "quality_all_cycles",
        ])?;
        Ok(Self {
            manifest,
            codebook,
            shape_xy,
            reference_root,
            staged_reference,
            destination,
            staging,
            writer,
            reports: BTreeMap::new(),
            written: 0,
        })
    }

    pub(crate) fn anchor_for(&self, field: &str) -> Option<&Path> {
        self.manifest
            .detection
            .anchors
            .get(field)
            .map(PathBuf::as_path)
    }

    pub(crate) fn write_field(
        &mut self,
        field: &str,
        geometry: FieldGeometry,
        spots: &[Spot],
    ) -> Result<()> {
        ensure!(
            geometry.rounds == self.codebook.rounds,
            "field {field} has {} rounds but codebook barcodes have length {}",
            geometry.rounds,
            self.codebook.rounds
        );
        let [height, width] = geometry.shape;
        let (origin, clip_padding) = match &self.manifest.placement {
            Placement::SpacetxPixelBounds { clip_padding } => (
                [
                    pixel_origin(geometry.bounds.xc, width, field, "x")?,
                    pixel_origin(geometry.bounds.yc, height, field, "y")?,
                ],
                *clip_padding,
            ),
            Placement::FieldOrigins {
                origins,
                clip_padding,
            } => (
                *origins
                    .get(field)
                    .with_context(|| format!("missing placement for field {field}"))?,
                *clip_padding,
            ),
        };
        let [ox, oy] = origin;
        let [reference_width, reference_height] = self.shape_xy;
        ensure!(
            ox < reference_width && oy < reference_height,
            "field {field} starts outside reference image"
        );
        ensure!(
            clip_padding || (width <= reference_width - ox && height <= reference_height - oy),
            "field {field} exceeds the reference image; check placement or explicitly enable clipping of trailing padding"
        );
        let mut report = FieldReport {
            origin_xy: origin,
            source_shape_yx: geometry.shape,
            cycle_offsets_dy_dx: geometry.cycle_offsets,
            detected: spots.len(),
            assigned: 0,
            unlisted: 0,
            incomplete: 0,
            outside_reference: 0,
        };
        for spot in spots {
            if spot.x >= reference_width - ox || spot.y >= reference_height - oy {
                report.outside_reference += 1;
                continue;
            }
            let (gene_id, gene, status) = self.codebook.assign(&spot.target);
            match status {
                "assigned" => report.assigned += 1,
                "incomplete" => report.incomplete += 1,
                _ => report.unlisted += 1,
            }
            self.written += 1;
            self.writer.serialize((
                self.written,
                ox + spot.x,
                oy + spot.y,
                gene_id,
                gene,
                &spot.target,
                status,
                spot.quality_minimum,
                spot.response,
                field,
                &spot.quality_all_cycles,
            ))?;
        }
        self.reports.insert(field.to_owned(), report);
        Ok(())
    }

    pub(crate) fn finish(self, inputs: &InputFiles) -> Result<()> {
        let Self {
            manifest,
            shape_xy,
            reference_root,
            staged_reference,
            destination,
            staging,
            mut writer,
            reports,
            written,
            ..
        } = self;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        let mut record = BufWriter::new(File::create(staging.path().join("run.json"))?);
        serde_json::to_writer_pretty(
            &mut record,
            &serde_json::json!({
                "schema_version": 1,
                "blockflow_iss_version": env!("CARGO_PKG_VERSION"),
                "coordinate_system": "zero-based reference level-zero pixel centers",
                "reference_image": if staged_reference.is_some() { &manifest.output.image } else { &reference_root },
                "reference_shape_xy": shape_xy,
                "settings": manifest,
                "input_sha256": inputs.hashes,
                "written": written,
                "fields": reports,
            }),
        )?;
        record.write_all(b"\n")?;
        record.flush()?;
        record.get_ref().sync_all()?;
        drop(record);
        fs::create_dir_all(destination.parent().context("missing tables directory")?)?;
        ensure_available(&destination)?;
        // A concurrent successful publisher creates a nonempty directory. Rename cannot replace it.
        fs::rename(staging.path(), &destination)
            .with_context(|| format!("publishing {}", destination.display()))?;
        if let Some(reference) = staged_reference {
            ensure_available(&manifest.output.image)?;
            fs::rename(reference.path(), &manifest.output.image)
                .with_context(|| format!("publishing {}", manifest.output.image.display()))?;
            println!(
                "Published {written} spots to {}",
                manifest
                    .output
                    .image
                    .join("tables")
                    .join(&manifest.output.layer)
                    .display()
            );
        } else {
            println!("Published {written} spots to {}", destination.display());
        }
        Ok(())
    }
}

fn create_reference(
    source: &Path,
    image: &Path,
    inputs: &mut InputFiles,
) -> Result<tempfile::TempDir> {
    ensure_available(image)?;
    let parent = image
        .parent()
        .context("output image needs a parent directory")?;
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".iss-reference-")
        .tempdir_in(parent)?;
    let ([width, height], pixels) = grid::read_plane(source, inputs)?;
    let mut smallest = width.min(height);
    let mut levels = Vec::new();
    while smallest > 256 {
        levels.push([1, 2, 2]);
        smallest /= 2;
    }
    let spec = PyramidSpec::new(levels)?.with_chunk([1, 256, 256]);
    let input = Voxels::U16(Array3::from_shape_vec((1, height, width), pixels)?);
    ZarrEnvironment::build_multiscale(stage.path(), &input, &spec)?;
    inputs.generated.push(stage.path().canonicalize()?);
    Ok(stage)
}

// A projected reference can omit z, so read the level-zero x and y axes.
fn reference_geometry(path: &Path, inputs: &mut InputFiles) -> Result<(PathBuf, [usize; 2])> {
    let root = resolve_ome_image_group(path)
        .context("opening registered reference image")?
        .canonicalize()?;
    let (group_file, array_file) = if root.join("zarr.json").is_file() {
        ("zarr.json", "zarr.json")
    } else {
        (".zattrs", ".zarray")
    };
    let metadata: serde_json::Value =
        serde_json::from_slice(&inputs.read(&root.join(group_file))?)?;
    let attrs = metadata.get("attributes").unwrap_or(&metadata);
    let scale = attrs
        .pointer("/ome/multiscales/0")
        .or_else(|| attrs.pointer("/multiscales/0"))
        .context("reference image has no multiscales")?;
    let axes = scale
        .get("axes")
        .or_else(|| scale.pointer("/coordinateSystems/0/axes"))
        .and_then(serde_json::Value::as_array)
        .context("reference image has no axes")?;
    let level = scale
        .pointer("/datasets/0/path")
        .and_then(serde_json::Value::as_str)
        .context("reference image has no level zero")?;
    let path = Path::new(level);
    ensure!(
        !level.is_empty()
            && path
                .components()
                .all(|part| matches!(part, std::path::Component::Normal(_))),
        "reference level zero requires a relative dataset path"
    );
    let array: serde_json::Value =
        serde_json::from_slice(&inputs.read(&root.join(path).join(array_file))?)?;
    let shape = array
        .get("shape")
        .and_then(serde_json::Value::as_array)
        .context("reference array has no shape")?;
    ensure!(
        shape.len() == axes.len(),
        "reference array rank differs from axis count"
    );
    let axis_size = |name| -> Result<usize> {
        let mut matches = axes.iter().enumerate().filter(|(_, axis)| {
            axis.as_str()
                .or_else(|| axis.get("name").and_then(serde_json::Value::as_str))
                .is_some_and(|axis_name| axis_name.eq_ignore_ascii_case(name))
        });
        let (index, _) = matches
            .next()
            .with_context(|| format!("reference image has no {name} axis"))?;
        ensure!(
            matches.next().is_none(),
            "reference image has duplicate {name} axes"
        );
        let length = shape[index]
            .as_u64()
            .and_then(|size| usize::try_from(size).ok())
            .with_context(|| format!("invalid {name} axis length"))?;
        ensure!(length > 0, "reference {name} axis is empty");
        Ok(length)
    };
    Ok((root, [axis_size("x")?, axis_size("y")?]))
}

fn ensure_available(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(_) => anyhow::bail!("destination already exists: {}", path.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("checking {}", path.display())),
    }
}

fn pixel_origin(bounds: [f64; 2], extent: usize, field: &str, axis: &str) -> Result<usize> {
    let [start, end] = bounds;
    ensure!(
        start.is_finite() && start >= 0.0 && start.fract() == 0.0
            && start < usize::MAX as f64 && end - start == extent as f64,
        "field {field} {axis} bounds must be [integer pixel origin, origin + plane size]; use explicit origins for other coordinate conventions"
    );
    Ok(start as usize)
}
