//! Axis-aware access to one scalar `[z, y, x]` volume in an OME-Zarr pyramid.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::{AttachedImage, Error, Result};

/// Ensure `root` is a Zarr v3 group without replacing existing metadata.
pub fn ensure_zarr_group(root: &Path) -> Result<()> {
    fs::create_dir_all(root).map_err(Error::backend)?;
    let metadata_path = root.join("zarr.json");
    if metadata_path.is_file() {
        let metadata = read_json(&metadata_path)?;
        if metadata.get("zarr_format").and_then(Value::as_u64) != Some(3)
            || metadata.get("node_type").and_then(Value::as_str) != Some("group")
        {
            return Err(Error::invalid(format!(
                "{} is not a Zarr v3 group",
                metadata_path.display()
            )));
        }
        return Ok(());
    }
    let metadata = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {}
    });
    fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).map_err(Error::backend)?,
    )
    .map_err(Error::backend)
}

/// One axis of an OME multiscale image, as declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OmeAxis {
    /// The name as written (compare with [`OmeAxis::is`], which ignores case).
    pub name: String,
    /// The axis `type` (`space`, `time`, `channel`, ...), when declared.
    pub kind: Option<String>,
    /// The axis `unit` as written (`micrometer`, `nanometer`, `second`, ...),
    /// when declared. Convert lengths with [`micrometres_per_unit`].
    pub unit: Option<String>,
}

impl OmeAxis {
    /// Whether this axis is called `name`, ignoring ASCII case.
    pub fn is(&self, name: &str) -> bool {
        self.name.eq_ignore_ascii_case(name)
    }

    /// NGFF axis JSON for this axis under `name`, keeping its type and unit.
    pub fn to_json(&self, name: &str) -> Value {
        let mut axis = Map::new();
        axis.insert("name".into(), Value::String(name.into()));
        if let Some(kind) = &self.kind {
            axis.insert("type".into(), Value::String(kind.clone()));
        }
        if let Some(unit) = &self.unit {
            axis.insert("unit".into(), Value::String(unit.clone()));
        }
        Value::Object(axis)
    }
}

/// Micrometres in one `unit`, for the NGFF (UDUNITS-2) length units and their
/// common abbreviations; `None` for anything else, including time units.
pub fn micrometres_per_unit(unit: &str) -> Option<f64> {
    Some(match unit.trim() {
        "angstrom" | "Å" => 1e-4,
        "picometer" | "picometre" | "pm" => 1e-6,
        "nanometer" | "nanometre" | "nm" => 1e-3,
        "micrometer" | "micrometre" | "micron" | "µm" | "μm" | "um" => 1.0,
        "millimeter" | "millimetre" | "mm" => 1e3,
        "centimeter" | "centimetre" | "cm" => 1e4,
        "decimeter" | "decimetre" | "dm" => 1e5,
        "meter" | "metre" | "m" => 1e6,
        "kilometer" | "kilometre" | "km" => 1e9,
        "inch" | "in" => 25_400.0,
        "foot" | "ft" => 304_800.0,
        "yard" => 914_400.0,
        "mile" => 1_609_344_000.0,
        _ => return None,
    })
}

/// One level (dataset) of an OME multiscale image.
///
/// `scale` and `translation` are the *composed* physical frame of the level,
/// one entry per source axis: the dataset's own transforms followed by the
/// multiscale-wide ones, with `sequence`s flattened, so that
/// `physical = index * scale + translation`.
#[derive(Clone, Debug, PartialEq)]
pub struct OmeDataset {
    pub path: String,
    /// The stored array's shape, in source axis order.
    pub shape: Vec<usize>,
    pub scale: Vec<f64>,
    pub translation: Vec<f64>,
    /// Whether any translation was declared (on the dataset or the
    /// multiscale); `translation` is zero when none was.
    pub has_translation: bool,
}

/// The metadata of one OME-Zarr multiscale image: the one shared reader.
///
/// Opens Zarr v3 (`zarr.json`, OME-Zarr 0.5 and the 0.6 coordinate-system
/// form) and Zarr v2 (`.zattrs`/`.zarray`, OME-Zarr 0.4), either as the image
/// group itself or as the first series of a `bioformats2raw` collection.
/// Axes are found by name ignoring case ([`Self::axis`]). Each level's frame is
/// composed from dataset-level and multiscale-level `coordinateTransformations`
/// looked up by type, never by position. A level without a scale, or with a
/// scale or translation shorter than the axes, is refused rather than defaulted.
#[derive(Clone, Debug)]
pub struct OmeImage {
    root: PathBuf,
    zarr_format: u8,
    version: Option<String>,
    multiscale: Value,
    axes: Vec<OmeAxis>,
    datasets: Vec<OmeDataset>,
}

impl OmeImage {
    /// Read the first multiscale image at `container`.
    pub fn open(container: impl AsRef<Path>) -> Result<Self> {
        let container = container.as_ref();
        let root = resolve_ome_image_group(container)?;
        let (zarr_format, attributes) = if root.join("zarr.json").is_file() {
            let metadata = read_json(&root.join("zarr.json"))?;
            let attributes = metadata.get("attributes").cloned().unwrap_or(Value::Null);
            (3, attributes)
        } else {
            (2, read_json(&root.join(".zattrs"))?)
        };
        let multiscale = attributes
            .pointer("/ome/multiscales/0")
            .or_else(|| attributes.pointer("/multiscales/0"))
            .cloned()
            .ok_or_else(|| {
                Error::invalid(format!("{} has no OME multiscales entry", root.display()))
            })?;
        let version = attributes
            .pointer("/ome/version")
            .or_else(|| multiscale.get("version"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let axes = multiscale
            .get("axes")
            .and_then(Value::as_array)
            .or_else(|| {
                multiscale
                    .pointer("/coordinateSystems/0/axes")
                    .and_then(Value::as_array)
            })
            .ok_or_else(|| {
                Error::invalid("OME multiscales entry has no axes or coordinate system")
            })?
            .iter()
            .map(parse_axis)
            .collect::<Result<Vec<_>>>()?;
        for (index, axis) in axes.iter().enumerate() {
            if axes[..index].iter().any(|other| other.is(&axis.name)) {
                return Err(Error::invalid(format!(
                    "OME axis {:?} is declared twice (names are compared ignoring case)",
                    axis.name
                )));
            }
        }
        let rank = axes.len();
        let global = flatten_transforms(multiscale.get("coordinateTransformations"))
            .map_err(|error| Error::invalid(format!("multiscale {error}")))?;
        let mut datasets = Vec::new();
        for dataset in multiscale
            .get("datasets")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::invalid("OME multiscales entry has no datasets"))?
        {
            let path = dataset
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::invalid("multiscale dataset has no path"))?
                .to_owned();
            let shape = array_shape(&root.join(&path))
                .map_err(|error| Error::invalid(format!("OME level {path}: {error}")))?;
            if shape.len() != rank {
                return Err(Error::invalid(format!(
                    "OME level {path} has rank {}, but {rank} axes are declared",
                    shape.len()
                )));
            }
            let own = flatten_transforms(dataset.get("coordinateTransformations"))
                .map_err(|error| Error::invalid(format!("OME level {path}: {error}")))?;
            let frame = compose_level(&own, &global, rank)
                .map_err(|error| Error::invalid(format!("OME level {path}: {error}")))?;
            datasets.push(OmeDataset {
                path,
                shape,
                scale: frame.0,
                translation: frame.1,
                has_translation: frame.2,
            });
        }
        if datasets.is_empty() {
            return Err(Error::invalid("OME multiscales entry lists no datasets"));
        }
        Ok(Self {
            root,
            zarr_format,
            version,
            multiscale,
            axes,
            datasets,
        })
    }

    /// The image group (the collection's series when a collection was given).
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// 2 for `.zattrs`/`.zarray` (OME-Zarr 0.4), 3 for `zarr.json`.
    pub fn zarr_format(&self) -> u8 {
        self.zarr_format
    }

    /// The OME-Zarr version, when declared.
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// The raw `multiscales[0]` entry, for keys this reader does not interpret.
    pub fn multiscale(&self) -> &Value {
        &self.multiscale
    }

    pub fn axes(&self) -> &[OmeAxis] {
        &self.axes
    }

    /// The index of the axis called `name`, ignoring ASCII case.
    pub fn axis(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|axis| axis.is(name))
    }

    pub fn datasets(&self) -> &[OmeDataset] {
        &self.datasets
    }

    pub fn dataset(&self, level: usize) -> Result<&OmeDataset> {
        self.datasets.get(level).ok_or_else(|| {
            Error::invalid(format!(
                "OME image has {} levels; level {level} was asked for",
                self.datasets.len()
            ))
        })
    }
}

fn parse_axis(axis: &Value) -> Result<OmeAxis> {
    if let Some(name) = axis.as_str() {
        // OME-Zarr 0.3 named axes only.
        return Ok(OmeAxis {
            name: name.to_owned(),
            kind: None,
            unit: None,
        });
    }
    let text = |key: &str| axis.get(key).and_then(Value::as_str).map(str::to_owned);
    Ok(OmeAxis {
        name: text("name").ok_or_else(|| Error::invalid("OME axis has no name"))?,
        kind: text("type"),
        unit: text("unit"),
    })
}

/// The shape of the Zarr array in `dir`, from `zarr.json` or `.zarray`.
fn array_shape(dir: &Path) -> Result<Vec<usize>> {
    let metadata = if dir.join("zarr.json").is_file() {
        read_json(&dir.join("zarr.json"))?
    } else if dir.join(".zarray").is_file() {
        read_json(&dir.join(".zarray"))?
    } else {
        return Err(Error::invalid(format!(
            "{} holds neither zarr.json nor .zarray",
            dir.display()
        )));
    };
    metadata
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| Error::invalid("array metadata has no shape"))?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| Error::invalid("array metadata has an invalid shape"))
        })
        .collect()
}

/// One affine step of a level's frame, after flattening `sequence`s:
/// a `scale` (`scale == true`) or a `translation` over the axes listed, or
/// over every axis when `axes` is `None`.
#[derive(Clone, Debug)]
struct Step {
    scale: bool,
    values: Vec<f64>,
    axes: Option<Vec<usize>>,
}

/// The steps of a `coordinateTransformations` list in application order.
///
/// `identity` contributes nothing. An NGFF 0.6 `byDimension` applies its
/// scale/translation/identity parts to their output axes and skips a
/// `coordinates` part (a lookup, e.g. acquired time stamps, which callers
/// read separately). Any other type is refused.
fn flatten_transforms(transforms: Option<&Value>) -> std::result::Result<Vec<Step>, String> {
    fn numbers(values: &Value, kind: &str) -> std::result::Result<Vec<f64>, String> {
        values
            .as_array()
            .ok_or_else(|| {
                format!("{kind} transform has no {kind} array (a path is not supported)")
            })?
            .iter()
            .map(|value| {
                value
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| format!("{kind} transform has a non-finite entry {value}"))
            })
            .collect()
    }
    fn walk(
        transform: &Value,
        axes: Option<Vec<usize>>,
        out: &mut Vec<Step>,
    ) -> std::result::Result<(), String> {
        let kind = transform
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("coordinate transform has no type: {transform}"))?;
        match kind {
            "scale" | "translation" => {
                let values = numbers(
                    transform
                        .get(kind)
                        .ok_or_else(|| format!("{kind} transform has no {kind} array"))?,
                    kind,
                )?;
                out.push(Step {
                    scale: kind == "scale",
                    values,
                    axes,
                });
            }
            "identity" => {}
            "sequence" => {
                for nested in transform
                    .get("transformations")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "sequence transform has no transformations".to_string())?
                {
                    walk(nested, axes.clone(), out)?;
                }
            }
            "byDimension" if axes.is_none() => {
                for part in transform
                    .get("transformations")
                    .and_then(Value::as_array)
                    .ok_or_else(|| "byDimension transform has no transformations".to_string())?
                {
                    let indices = |key: &str| -> std::result::Result<Vec<usize>, String> {
                        part.get(key)
                            .and_then(Value::as_array)
                            .ok_or_else(|| format!("byDimension part has no {key}"))?
                            .iter()
                            .map(|v| {
                                v.as_u64().map(|v| v as usize).ok_or_else(|| {
                                    format!("byDimension {key} entry {v} is not an index")
                                })
                            })
                            .collect()
                    };
                    let inputs = indices("inputAxes")?;
                    let outputs = indices("outputAxes")?;
                    let inner = part
                        .get("transformation")
                        .ok_or_else(|| "byDimension part has no transformation".to_string())?;
                    if inner.get("type").and_then(Value::as_str) == Some("coordinates") {
                        continue;
                    }
                    if inputs != outputs {
                        return Err("byDimension parts that reorder axes are not supported".into());
                    }
                    walk(inner, Some(outputs), out)?;
                }
            }
            other => {
                return Err(format!(
                    "coordinate transform type {other:?} is not supported \
                     (scale, translation, identity, sequence and byDimension are)"
                ))
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    let Some(transforms) = transforms else {
        return Ok(out);
    };
    for transform in transforms
        .as_array()
        .ok_or_else(|| "coordinateTransformations is not a list".to_string())?
    {
        walk(transform, None, &mut out)?;
    }
    Ok(out)
}

/// Compose a dataset's steps then the multiscale's into `(scale, translation,
/// any translation declared)` over `rank` axes. The dataset must declare a
/// scale; every vector must cover its axes exactly.
fn compose_level(
    own: &[Step],
    global: &[Step],
    rank: usize,
) -> std::result::Result<(Vec<f64>, Vec<f64>, bool), String> {
    if !own.iter().any(|step| step.scale && step.axes.is_none()) {
        return Err("no scale transform; OME-Zarr requires one per dataset, \
                    and a voxel size is not guessed"
            .into());
    }
    let mut scale = vec![1.0; rank];
    let mut translation = vec![0.0; rank];
    let mut translated = false;
    for Step {
        scale: is_scale,
        values,
        axes,
    } in own.iter().chain(global)
    {
        let kind = if *is_scale { "scale" } else { "translation" };
        let targets: Vec<usize> = match axes {
            Some(axes) => axes.clone(),
            None => (0..rank).collect(),
        };
        if values.len() != targets.len() || targets.iter().any(|&axis| axis >= rank) {
            return Err(format!(
                "{kind} has {} entries for {} axes",
                values.len(),
                targets.len()
            ));
        }
        for (&axis, &value) in targets.iter().zip(values) {
            if *is_scale {
                if value <= 0.0 {
                    return Err(format!("scale entry {value} is not positive"));
                }
                scale[axis] *= value;
                translation[axis] *= value;
            } else {
                translation[axis] += value;
                translated = true;
            }
        }
    }
    Ok((scale, translation, translated))
}

/// One level of an [`OmeVolumePyramid`], projected onto `[z, y, x]`.
#[derive(Clone, Debug)]
pub struct OmeVolumeLevel {
    pub path: String,
    pub shape: [usize; 3],
    /// `[{"type":"scale",..},{"type":"translation",..}]` over `[z, y, x]`:
    /// the level's composed frame (dataset then multiscale transforms), so a
    /// label or derived image can carry it as its only dataset transform.
    pub coordinate_transformations: Value,
    /// The composed physical voxel size, `[z, y, x]`.
    pub scale: [f64; 3],
    /// The composed physical position of voxel 0, `[z, y, x]`.
    pub translation: [f64; 3],
    /// The spatial axes' units as declared, `[z, y, x]`. An absent z axis
    /// (a 2-D image exposed as one plane) takes the y unit, its scale being 1.
    pub units: [Option<String>; 3],
}

impl OmeVolumeLevel {
    /// [`Self::scale`] in micrometres, converted by each axis' unit. Refuses an
    /// axis whose unit is missing or not a length, rather than assuming µm.
    pub fn scale_um(&self) -> Result<[f64; 3]> {
        let mut out = [0.0; 3];
        for (axis, name) in ["z", "y", "x"].into_iter().enumerate() {
            let unit = self.units[axis].as_deref().ok_or_else(|| {
                Error::invalid(format!(
                    "OME axis {name} declares no unit, so its spacing {} cannot be read \
                     as micrometres; add a unit to the image's axes or give the spacing explicitly",
                    self.scale[axis]
                ))
            })?;
            let factor = micrometres_per_unit(unit).ok_or_else(|| {
                Error::invalid(format!(
                    "OME axis {name} has unit {unit:?}, which is not a known length unit"
                ))
            })?;
            out[axis] = self.scale[axis] * factor;
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct OmeVolumePyramid {
    image: OmeImage,
    // usize::MAX denotes an absent z axis exposed as a singleton.
    spatial_axes: [usize; 3],
    fixed: Vec<(usize, usize)>,
    levels: Vec<OmeVolumeLevel>,
}

impl OmeVolumePyramid {
    /// Select one channel and time point from the first OME multiscale image
    /// (Zarr v3 or v2; see [`OmeImage`]). Axes are matched by name ignoring
    /// case. Missing `c` or `t` axes are accepted only for index zero. Any
    /// other non-spatial axis must have length one. A missing z axis is a
    /// singleton plane; y and x remain required.
    pub fn open(root: impl Into<PathBuf>, channel: usize, time: usize) -> Result<Self> {
        let image = OmeImage::open(root.into())?;
        let axes: Vec<String> = image
            .axes()
            .iter()
            .map(|axis| axis.name.to_ascii_lowercase())
            .collect();
        let axis = |name: &str| {
            axes.iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| Error::invalid(format!("OME image has no {name} axis")))
        };
        let spatial_axes = [
            axes.iter()
                .position(|name| name == "z")
                .unwrap_or(usize::MAX),
            axis("y")?,
            axis("x")?,
        ];
        if !(spatial_axes[1] < spatial_axes[2]
            && (spatial_axes[0] == usize::MAX || spatial_axes[0] < spatial_axes[1]))
        {
            return Err(Error::invalid(format!(
                "OME spatial axes must occur in z,y,x order; got {spatial_axes:?} in {axes:?}"
            )));
        }
        let unit = |axis: usize| image.axes()[axis].unit.clone();
        let units = [
            if spatial_axes[0] == usize::MAX {
                unit(spatial_axes[1])
            } else {
                unit(spatial_axes[0])
            },
            unit(spatial_axes[1]),
            unit(spatial_axes[2]),
        ];
        let mut levels = Vec::with_capacity(image.datasets().len());
        let mut fixed = None;
        for dataset in image.datasets() {
            let selected = fixed_indices(&axes, &dataset.shape, spatial_axes, channel, time)?;
            if let Some(expected) = &fixed {
                if expected != &selected {
                    return Err(Error::invalid(
                        "OME pyramid changes non-spatial axes between levels",
                    ));
                }
            } else {
                fixed = Some(selected);
            }
            let pick = |values: &[f64], absent: f64| {
                spatial_axes.map(|axis| {
                    if axis == usize::MAX {
                        absent
                    } else {
                        values[axis]
                    }
                })
            };
            let scale = pick(&dataset.scale, 1.0);
            let translation = pick(&dataset.translation, 0.0);
            levels.push(OmeVolumeLevel {
                path: dataset.path.clone(),
                shape: spatial_axes.map(|axis| {
                    if axis == usize::MAX {
                        1
                    } else {
                        dataset.shape[axis]
                    }
                }),
                coordinate_transformations: json!([
                    {"type": "scale", "scale": scale},
                    {"type": "translation", "translation": translation}
                ]),
                scale,
                translation,
                units: units.clone(),
            });
        }
        Ok(Self {
            image,
            spatial_axes,
            fixed: fixed.unwrap_or_default(),
            levels,
        })
    }

    pub fn levels(&self) -> &[OmeVolumeLevel] {
        &self.levels
    }

    /// The whole image's metadata, all axes included.
    pub fn image(&self) -> &OmeImage {
        &self.image
    }

    /// Zarr group that owns the multiscale image.
    ///
    /// Derived labels and tables belong below this group. It can differ from
    /// the path passed to [`Self::open`] when that path is an image collection.
    pub fn image_root(&self) -> &Path {
        self.image.root()
    }

    /// The `[z, y, x]` axes, named in lower case, with their declared type
    /// and unit. An absent z axis is reported as a `space` axis with the y unit.
    pub fn spatial_axes(&self) -> [OmeAxis; 3] {
        let names = ["z", "y", "x"];
        std::array::from_fn(|slot| {
            let axis = self.spatial_axes[slot];
            if axis == usize::MAX {
                OmeAxis {
                    name: names[slot].into(),
                    kind: Some("space".into()),
                    unit: self.levels.first().and_then(|level| level.units[0].clone()),
                }
            } else {
                let declared = &self.image.axes()[axis];
                OmeAxis {
                    name: names[slot].into(),
                    kind: declared.kind.clone(),
                    unit: declared.unit.clone(),
                }
            }
        })
    }

    /// Whether the image has a real z axis (otherwise z is a singleton).
    pub fn has_z(&self) -> bool {
        self.spatial_axes[0] != usize::MAX
    }

    /// Relative NGFF image path from a sibling `labels/<name>` group.
    pub fn label_source(&self) -> &str {
        "../../"
    }

    pub fn attached_level(&self, level: usize) -> Result<AttachedImage> {
        let level = self
            .levels
            .get(level)
            .ok_or_else(|| Error::invalid(format!("OME pyramid has no level {level}")))?;
        Ok(
            AttachedImage::at(self.image_root().join(&level.path)).selected(
                self.spatial_axes.map(|axis| {
                    if axis == usize::MAX {
                        crate::zarr_env::SpatialAxis::Singleton
                    } else {
                        crate::zarr_env::SpatialAxis::Source(axis)
                    }
                }),
                self.fixed.clone(),
            ),
        )
    }

    /// The level-0 voxel volume in the image's units (cubed).
    pub fn voxel_volume(&self) -> f64 {
        self.voxel_size().iter().product()
    }

    /// Level-0 physical spacing in `[z, y, x]` order, in the axes' units
    /// (composed from dataset and multiscale transforms; never defaulted —
    /// [`Self::open`] refuses a level without a scale). An absent z axis has
    /// spacing one.
    pub fn voxel_size(&self) -> [f64; 3] {
        self.levels[0].scale
    }

    /// [`Self::voxel_size`] in micrometres, for parameters given in µm.
    /// Refuses missing or non-length units; see [`OmeVolumeLevel::scale_um`].
    pub fn voxel_size_um(&self) -> Result<[f64; 3]> {
        self.levels[0].scale_um()
    }
}

/// Write OME-Zarr 0.5 metadata for a label pyramid whose numbered levels have
/// the same shapes and transforms as `levels`; the axes carry the levels'
/// units (none when the image declares none).
pub fn write_label_metadata(root: &Path, levels: &[OmeVolumeLevel], source: &str) -> Result<()> {
    let units = levels
        .first()
        .map(|level| level.units.clone())
        .unwrap_or_default();
    let axes = ["z", "y", "x"]
        .into_iter()
        .zip(units)
        .map(|(name, unit)| {
            OmeAxis {
                name: name.into(),
                kind: Some("space".into()),
                unit,
            }
            .to_json(name)
        })
        .collect::<Vec<_>>();
    let datasets = levels
        .iter()
        .enumerate()
        .map(|(index, level)| {
            json!({
                "path": index.to_string(),
                "coordinateTransformations": level.coordinate_transformations
            })
        })
        .collect::<Vec<_>>();
    let metadata = json!({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "ome": {
                "version": "0.5",
                "multiscales": [{
                    "version": "0.5",
                    "axes": axes,
                    "datasets": datasets
                }]
            },
            "image-label": {"version":"0.5", "source":{"image":source}}
        }
    });
    fs::write(
        root.join("zarr.json"),
        serde_json::to_vec_pretty(&metadata).map_err(Error::backend)?,
    )
    .map_err(Error::backend)
}

/// Return the image group for either a direct multiscale image or the first
/// series in the transitional OME-Zarr image-collection layout
/// (`OME/zarr.json`).
pub fn resolve_ome_image_group(container: impl AsRef<Path>) -> Result<PathBuf> {
    let container = container.as_ref();
    if container.join("zarr.json").is_file() {
        return locate_image_group(container).map(|(root, _)| root);
    }
    let metadata = read_json(&container.join(".zattrs"))?;
    if multiscale(&metadata).is_some() {
        return Ok(container.to_owned());
    }
    let ome_path = container.join("OME").join(".zattrs");
    let ome = read_json(&ome_path).map_err(|_| {
        Error::invalid(format!(
            "{} has no OME multiscales entry and {} is unavailable",
            container.display(),
            ome_path.display()
        ))
    })?;
    let series = ome
        .pointer("/ome/series")
        .or_else(|| ome.get("series"))
        .and_then(Value::as_array)
        .and_then(|series| series.first())
        .and_then(|series| {
            series
                .as_str()
                .or_else(|| series.get("path").and_then(Value::as_str))
        })
        .ok_or_else(|| Error::invalid("OME metadata has no image series"))?;
    let image_root = container.join(series);
    let image_metadata = read_json(&image_root.join(".zattrs"))?;
    if multiscale(&image_metadata).is_none() {
        return Err(Error::invalid(format!(
            "OME series {series} has no multiscales entry"
        )));
    }
    Ok(image_root)
}

pub(crate) fn locate_image_group(container: &Path) -> Result<(PathBuf, Value)> {
    let metadata = read_json(&container.join("zarr.json"))?;
    if multiscale(&metadata).is_some() {
        return Ok((container.to_owned(), metadata));
    }

    let ome_metadata_path = container.join("OME").join("zarr.json");
    let ome_metadata = read_json(&ome_metadata_path).map_err(|_| {
        Error::invalid(format!(
            "{} has no OME multiscales entry and {} is unavailable",
            container.display(),
            ome_metadata_path.display()
        ))
    })?;
    let series = ome_metadata
        .pointer("/attributes/ome/series")
        .and_then(Value::as_array)
        .and_then(|series| series.first())
        .and_then(|series| {
            series
                .as_str()
                .or_else(|| series.get("path").and_then(Value::as_str))
        })
        .ok_or_else(|| Error::invalid("OME metadata has no image series"))?;
    let image_root = container.join(series);
    let image_metadata = read_json(&image_root.join("zarr.json"))?;
    if multiscale(&image_metadata).is_none() {
        return Err(Error::invalid(format!(
            "OME series {series} has no multiscales entry"
        )));
    }
    Ok((image_root, image_metadata))
}

/// A label image, and optionally its object table, to install in an OME-Zarr
/// image with [`publish_label`].
pub struct LabelPublication<'a> {
    /// `labels/<name>` and `tables/<name>`.
    pub name: &'a str,
    /// A finished level-0 `uint64` label array — typically a run's
    /// `work/level{N}`, pinned with `Hints::keep_images`. It is moved, or
    /// copied when it lives on another filesystem.
    pub level0: &'a Path,
    /// Extra `image-label` attributes, e.g. `colors` and `properties`.
    pub image_label: Option<Map<String, Value>>,
    /// A finished object table directory (e.g. from
    /// `object_table::finalize_object_table`), moved to `tables/<name>`. Its
    /// spec's `region` should be `../../labels/<name>`.
    pub table: Option<&'a Path>,
    /// Replace an existing `labels/<name>` or `tables/<name>`; when `false`
    /// either existing is refused (checked again just before the swap, so one
    /// that appeared during the run is refused too).
    pub replace: bool,
    /// Block shapes tried for the label pyramid; empty means `[32, 256, 256]`.
    pub pyramid_blocks: Vec<[usize; 3]>,
}

/// Install a label image (and its table) in `pyramid`'s image: build the
/// nearest-neighbour label pyramid matching the image's levels, write the
/// label metadata, replace any previous `labels/<name>` and `tables/<name>`,
/// and refresh the `labels` registry. Everything is staged next to the
/// destination first, so a failure leaves the previous output in place.
pub fn publish_label(
    pyramid: &OmeVolumePyramid,
    publication: LabelPublication<'_>,
    workers: usize,
) -> Result<()> {
    publish_label_to(pyramid, pyramid.image_root(), publication, workers)
}

/// Install a label image and optional object table below `image_root`, while
/// deriving spatial metadata and pyramid shapes from the read-only source.
/// This lets workflows publish a compact derived overlay without cloning the
/// source image.
pub fn publish_label_to(
    pyramid: &OmeVolumePyramid,
    image_root: &Path,
    publication: LabelPublication<'_>,
    workers: usize,
) -> Result<()> {
    let name = publication.name;
    if name.is_empty() || name.contains('/') || name.starts_with('.') {
        return Err(Error::invalid(format!(
            "label name {name:?} must be one plain path component"
        )));
    }
    let level0 = read_json(&publication.level0.join("zarr.json"))?;
    if level0.get("data_type").and_then(Value::as_str) != Some("uint64") {
        return Err(Error::invalid(format!(
            "{} is not a uint64 array; label pyramids here are uint64 — widen it first \
             (ops::WidenLabelsOp)",
            publication.level0.display()
        )));
    }
    let labels_dir = image_root.join("labels");
    let tables_dir = image_root.join("tables");
    let refuse_existing = || -> Result<()> {
        for existing in [labels_dir.join(name), tables_dir.join(name)] {
            if !publication.replace && existing.exists() {
                return Err(Error::invalid(format!(
                    "{} already exists and replacing it was not asked for",
                    existing.display()
                )));
            }
        }
        Ok(())
    };
    refuse_existing()?;
    ensure_zarr_group(&labels_dir)?;
    let staging = labels_dir.join(format!(".{name}-publish"));
    if staging.exists() {
        fs::remove_dir_all(&staging).map_err(Error::backend)?;
    }
    let layer = staging.join("layer");
    fs::create_dir_all(&layer).map_err(Error::backend)?;
    let staged_level0 = layer.join("0");
    move_path(publication.level0, &staged_level0)?;
    let staged_table = staging.join("table");
    let label_destination = labels_dir.join(name);
    let table_destination = tables_dir.join(name);
    let label_previous = labels_dir.join(format!(".{name}-replaced"));
    let table_previous = tables_dir.join(format!(".{name}-replaced"));
    // What the swap has done so far, so a failure anywhere in it can be
    // undone in reverse: the label and its table are installed together or
    // not at all.
    let mut label_aside = false;
    let mut label_installed = false;
    let mut table_aside = false;
    let mut table_installed = false;
    let outcome = (|| {
        crate::label_pyramid::build_label_pyramid_for_levels(
            &layer,
            &staging.join("pyramid-work"),
            pyramid.levels(),
            if publication.pyramid_blocks.is_empty() {
                &[[32, 256, 256]]
            } else {
                &publication.pyramid_blocks
            },
            workers,
        )?;
        write_label_metadata(&layer, pyramid.levels(), pyramid.label_source())?;
        if let Some(extra) = publication.image_label {
            let path = layer.join("zarr.json");
            let mut metadata = read_json(&path)?;
            if let Some(Value::Object(label)) = metadata.pointer_mut("/attributes/image-label") {
                label.extend(extra);
            }
            fs::write(
                &path,
                serde_json::to_vec_pretty(&metadata).map_err(Error::backend)?,
            )
            .map_err(Error::backend)?;
        }
        if let Some(table) = publication.table {
            move_path(table, &staged_table)?;
        }
        refuse_existing()?;
        for previous in [&label_previous, &table_previous] {
            if previous.exists() {
                fs::remove_dir_all(previous).map_err(Error::backend)?;
            }
        }
        if label_destination.exists() {
            fs::rename(&label_destination, &label_previous).map_err(Error::backend)?;
            label_aside = true;
        }
        fs::rename(&layer, &label_destination).map_err(Error::backend)?;
        label_installed = true;
        if publication.table.is_some() {
            ensure_zarr_group(&tables_dir)?;
            if table_destination.exists() {
                fs::rename(&table_destination, &table_previous).map_err(Error::backend)?;
                table_aside = true;
            }
            fs::rename(&staged_table, &table_destination).map_err(Error::backend)?;
            table_installed = true;
        }
        crate::label_pyramid::refresh_label_registry(&labels_dir)
    })();
    if let Err(error) = outcome {
        // Undo the swap in reverse, putting back what was published before.
        let mut restored = true;
        let mut undo = |done: bool, from: &Path, to: &Path| {
            if done {
                restored &= fs::rename(from, to).is_ok();
            }
        };
        undo(table_installed, &table_destination, &staged_table);
        undo(table_aside, &table_previous, &table_destination);
        undo(label_installed, &label_destination, &layer);
        undo(label_aside, &label_previous, &label_destination);
        // Hand the caller's inputs back rather than strand them in the hidden
        // staging directory, which the next attempt deletes.
        if staged_level0.exists() && !publication.level0.exists() {
            restored &= move_path(&staged_level0, publication.level0).is_ok();
        }
        if let Some(table) = publication.table {
            if staged_table.exists() && !table.exists() {
                restored &= move_path(&staged_table, table).is_ok();
            }
        }
        if !restored {
            return Err(Error::backend(format!(
                "{error}; rolling back failed: check {} and {}, and the inputs in {}",
                label_destination.display(),
                table_destination.display(),
                staging.display()
            )));
        }
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    for previous in [&label_previous, &table_previous] {
        if previous.exists() {
            let _ = fs::remove_dir_all(previous);
        }
    }
    fs::remove_dir_all(&staging).map_err(Error::backend)
}

/// Rename, or copy and delete when `from` and `to` are on different
/// filesystems.
pub fn move_path(from: &Path, to: &Path) -> Result<()> {
    if let Some(parent) = to.parent() {
        fs::create_dir_all(parent).map_err(Error::backend)?;
    }
    if fs::rename(from, to).is_ok() {
        return Ok(());
    }
    copy_tree(from, to)?;
    fs::remove_dir_all(from).map_err(Error::backend)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    if from.is_dir() {
        fs::create_dir_all(to).map_err(Error::backend)?;
        for entry in fs::read_dir(from).map_err(Error::backend)? {
            let entry = entry.map_err(Error::backend)?;
            copy_tree(&entry.path(), &to.join(entry.file_name()))?;
        }
        Ok(())
    } else {
        fs::copy(from, to).map(|_| ()).map_err(|error| {
            Error::backend(format!(
                "copy {} to {}: {error}",
                from.display(),
                to.display()
            ))
        })
    }
}

fn multiscale(metadata: &Value) -> Option<&Value> {
    metadata
        .pointer("/attributes/ome/multiscales/0")
        .or_else(|| metadata.pointer("/attributes/multiscales/0"))
        .or_else(|| metadata.pointer("/ome/multiscales/0"))
        .or_else(|| metadata.pointer("/multiscales/0"))
}

fn fixed_indices(
    axes: &[String],
    shape: &[usize],
    spatial: [usize; 3],
    channel: usize,
    time: usize,
) -> Result<Vec<(usize, usize)>> {
    let mut fixed = Vec::new();
    for (axis, (name, &length)) in axes.iter().zip(shape).enumerate() {
        if spatial.contains(&axis) {
            continue;
        }
        let index = match name.as_str() {
            "c" => channel,
            "t" => time,
            _ if length == 1 => 0,
            _ => return Err(Error::invalid(format!(
                "OME axis {name} has length {length}; only z, y, x, c, t and singleton axes can be selected"
            ))),
        };
        if index >= length {
            return Err(Error::invalid(format!(
                "selected {name} index {index} is outside axis length {length}"
            )));
        }
        fixed.push((axis, index));
    }
    if !axes.iter().any(|axis| axis == "c") && channel != 0 {
        return Err(Error::invalid(
            "--channel is nonzero but the OME image has no c axis",
        ));
    }
    if !axes.iter().any(|axis| axis == "t") && time != 0 {
        return Err(Error::invalid(
            "--time is nonzero but the OME image has no t axis",
        ));
    }
    Ok(fixed)
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).map_err(Error::backend)?).map_err(Error::backend)
}

#[cfg(test)]
mod publish_tests {
    use super::*;
    use zarrs::array::{data_type, ArrayBuilder, ArraySubset, FillValue};
    use zarrs::filesystem::FilesystemStore;

    struct TestRoot(PathBuf);

    impl Drop for TestRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn array(
        dir: &Path,
        dtype: zarrs::array::DataType,
        fill: FillValue,
    ) -> zarrs::array::Array<FilesystemStore> {
        let store = std::sync::Arc::new(FilesystemStore::new(dir).unwrap());
        let a = ArrayBuilder::new(vec![4, 8, 8], vec![2, 8, 8], dtype, fill)
            .build(store, "/")
            .unwrap();
        a.store_metadata().unwrap();
        a
    }

    #[test]
    fn image_group_resolution_does_not_require_a_z_axis() {
        let root = TestRoot(
            std::env::temp_dir().join(format!("blockflow-resolve-2d-{}", std::process::id())),
        );
        let image = root.0.join("image.ome.zarr");
        fs::create_dir_all(&image).unwrap();
        fs::write(
            image.join("zarr.json"),
            serde_json::to_vec(&json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {"ome": {"multiscales": [{
                    "axes": [{"name":"y","type":"space"},{"name":"x","type":"space"}],
                    "datasets": [{"path":"0","coordinateTransformations":[
                        {"type":"scale","scale":[1.0,1.0]}]}]
                }]}}
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(resolve_ome_image_group(&image).unwrap(), image);
        let store = std::sync::Arc::new(FilesystemStore::new(image.join("0")).unwrap());
        let level = ArrayBuilder::new(
            vec![8, 8],
            vec![4, 4],
            data_type::float32(),
            FillValue::from(0f32),
        )
        .build(store, "/")
        .unwrap();
        level.store_metadata().unwrap();
        let pyramid = OmeVolumePyramid::open(&image, 0, 0).unwrap();
        assert_eq!(pyramid.levels()[0].shape, [1, 8, 8]);
        assert_eq!(
            pyramid.attached_level(0).unwrap().metadata().unwrap().1,
            [1, 8, 8]
        );
        let image_v2 = root.0.join("image-v2.ome.zarr");
        fs::create_dir_all(&image_v2).unwrap();
        fs::write(
            image_v2.join(".zattrs"),
            serde_json::to_vec(&json!({
                "multiscales": [{
                    "axes": [{"name":"y","type":"space"},{"name":"x","type":"space"}],
                    "datasets": [{"path":"0"}]
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(resolve_ome_image_group(&image_v2).unwrap(), image_v2);
    }

    fn write(path: &Path, value: &Value) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    }

    fn v3_array(path: &Path, shape: &[usize]) {
        write(
            &path.join("zarr.json"),
            &json!({"zarr_format": 3, "node_type": "array", "shape": shape}),
        );
    }

    /// Multiscale-level transforms, a dataset `sequence`, transforms not in
    /// scale-then-translation position, uppercase axis names and nanometres.
    #[test]
    fn the_reader_composes_dataset_then_multiscale_transforms() {
        let root = TestRoot(
            std::env::temp_dir().join(format!("blockflow-ome-compose-{}", std::process::id())),
        );
        let image = root.0.join("image.ome.zarr");
        write(
            &image.join("zarr.json"),
            &json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
                "version": "0.5",
                "multiscales": [{
                    "axes": [
                        {"name": "C", "type": "channel"},
                        {"name": "Z", "type": "space", "unit": "nanometer"},
                        {"name": "Y", "type": "space", "unit": "nanometer"},
                        {"name": "X", "type": "space", "unit": "nanometer"}
                    ],
                    "coordinateTransformations": [
                        {"type": "translation", "translation": [0, 1, 1, 1]},
                        {"type": "scale", "scale": [1, 2, 2, 2]}
                    ],
                    "datasets": [
                        {"path": "0", "coordinateTransformations": [{"type": "sequence",
                            "transformations": [
                                {"type": "scale", "scale": [1, 300, 100, 100]},
                                {"type": "translation", "translation": [0, 10, 20, 30]}
                            ]}]},
                        {"path": "1", "coordinateTransformations": [
                            {"type": "scale", "scale": [1, 300, 200, 200]}
                        ]}
                    ]
                }]
            }}}),
        );
        v3_array(&image.join("0"), &[2, 4, 8, 8]);
        v3_array(&image.join("1"), &[2, 4, 4, 4]);
        let metadata = OmeImage::open(&image).unwrap();
        assert_eq!(metadata.zarr_format(), 3);
        assert_eq!(metadata.axis("z"), Some(1));
        assert_eq!(metadata.axes()[3].unit.as_deref(), Some("nanometer"));
        // p = 2 * ((s * i + t) + 1)
        let level0 = metadata.dataset(0).unwrap();
        assert_eq!(level0.scale, vec![1.0, 600.0, 200.0, 200.0]);
        assert_eq!(level0.translation, vec![0.0, 22.0, 42.0, 62.0]);
        assert!(level0.has_translation);
        let level1 = metadata.dataset(1).unwrap();
        assert_eq!(level1.scale, vec![1.0, 600.0, 400.0, 400.0]);
        assert_eq!(level1.translation, vec![0.0, 2.0, 2.0, 2.0]);

        let pyramid = OmeVolumePyramid::open(&image, 1, 0).unwrap();
        assert_eq!(pyramid.voxel_size(), [600.0, 200.0, 200.0]);
        let um = pyramid.voxel_size_um().unwrap();
        assert!((0..3).all(|a| (um[a] - [0.6, 0.2, 0.2][a]).abs() < 1e-12));
        assert_eq!(pyramid.levels()[1].translation, [2.0, 2.0, 2.0]);
        assert_eq!(
            pyramid.levels()[1].coordinate_transformations,
            json!([
                {"type": "scale", "scale": [600.0, 400.0, 400.0]},
                {"type": "translation", "translation": [2.0, 2.0, 2.0]}
            ])
        );
        assert_eq!(pyramid.spatial_axes()[0].name, "z");
        assert!(OmeVolumePyramid::open(&image, 2, 0).is_err());

        // The label carries the image's units and the composed frame.
        let label = root.0.join("label");
        fs::create_dir_all(&label).unwrap();
        write_label_metadata(&label, pyramid.levels(), pyramid.label_source()).unwrap();
        let written = OmeVolumePyramid::open(&label, 0, 0);
        // The label group has no arrays; read its metadata directly.
        assert!(written.is_err());
        let label_meta = read_json(&label.join("zarr.json")).unwrap();
        let multiscale = &label_meta["attributes"]["ome"]["multiscales"][0];
        assert_eq!(multiscale["axes"][0]["unit"], "nanometer");
        assert_eq!(multiscale["axes"][2]["unit"], "nanometer");
        assert_eq!(
            multiscale["datasets"][0]["coordinateTransformations"][1]["translation"],
            json!([22.0, 42.0, 62.0])
        );
    }

    #[test]
    fn a_missing_short_or_unsupported_scale_is_refused() {
        let root = TestRoot(
            std::env::temp_dir().join(format!("blockflow-ome-refuse-{}", std::process::id())),
        );
        let axes = json!([
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"}
        ]);
        let cases = [
            (
                "missing",
                json!([{"type": "translation", "translation": [1, 2]}]),
            ),
            ("absent", Value::Null),
            ("short", json!([{"type": "scale", "scale": [0.5]}])),
            ("zero", json!([{"type": "scale", "scale": [0.0, 1.0]}])),
            (
                "affine",
                json!([{"type": "affine", "affine": [[1, 0, 0], [0, 1, 0]]}]),
            ),
        ];
        for (name, transforms) in cases {
            let image = root.0.join(name);
            let mut dataset = json!({"path": "0"});
            if !transforms.is_null() {
                dataset["coordinateTransformations"] = transforms;
            }
            write(
                &image.join("zarr.json"),
                &json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
                    "multiscales": [{"axes": axes, "datasets": [dataset]}]}}}),
            );
            v3_array(&image.join("0"), &[8, 8]);
            assert!(OmeImage::open(&image).is_err(), "{name} was accepted");
            assert!(OmeVolumePyramid::open(&image, 0, 0).is_err(), "{name}");
        }
        // A unitless image still opens, but refuses a µm conversion.
        let image = root.0.join("unitless");
        write(
            &image.join("zarr.json"),
            &json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
            "multiscales": [{"axes": [{"name": "y"}, {"name": "x"}], "datasets": [
                {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [2, 2]}]}
            ]}]}}}),
        );
        v3_array(&image.join("0"), &[8, 8]);
        let pyramid = OmeVolumePyramid::open(&image, 0, 0).unwrap();
        assert_eq!(pyramid.voxel_size(), [1.0, 2.0, 2.0]);
        assert!(pyramid.voxel_size_um().is_err());
        assert_eq!(micrometres_per_unit("second"), None);
        assert_eq!(micrometres_per_unit("millimeter"), Some(1e3));
    }

    /// A 2-D image whose channel axis is last (and named in upper case) is
    /// selected by name, not by assuming `[c, y, x]` (the 2-D StarDist and
    /// Cellpose examples open their input this way).
    #[test]
    fn a_channel_last_plane_is_selected_by_axis_name() {
        let root = TestRoot(
            std::env::temp_dir().join(format!("blockflow-ome-yxc-{}", std::process::id())),
        );
        let image = root.0.join("image.ome.zarr");
        write(
            &image.join("zarr.json"),
            &json!({"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
            "multiscales": [{"axes": [
                {"name": "Y", "type": "space", "unit": "micrometer"},
                {"name": "X", "type": "space", "unit": "micrometer"},
                {"name": "C", "type": "channel"}
            ], "datasets": [{"path": "0", "coordinateTransformations": [
                {"type": "scale", "scale": [0.5, 0.25, 1.0]}
            ]}]}]}}}),
        );
        v3_array(&image.join("0"), &[4, 6, 3]);
        let pyramid = OmeVolumePyramid::open(&image, 2, 0).unwrap();
        assert_eq!(pyramid.levels()[0].shape, [1, 4, 6]);
        assert_eq!(pyramid.voxel_size(), [1.0, 0.5, 0.25]);
        assert!(!pyramid.has_z());
        assert!(OmeVolumePyramid::open(&image, 3, 0).is_err());
    }

    /// OME-Zarr 0.4 on Zarr v2: `.zattrs` and `.zarray`, read through to voxels.
    #[test]
    fn zarr_v2_ome_0_4_images_open() {
        let root =
            TestRoot(std::env::temp_dir().join(format!("blockflow-ome-v2-{}", std::process::id())));
        let image = root.0.join("image.ome.zarr");
        write(&image.join(".zgroup"), &json!({"zarr_format": 2}));
        write(
            &image.join(".zattrs"),
            &json!({"multiscales": [{
                "version": "0.4",
                "axes": [
                    {"name": "c", "type": "channel"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"}
                ],
                "datasets": [{"path": "0", "coordinateTransformations": [
                    {"type": "scale", "scale": [1.0, 0.25, 0.5]}
                ]}],
                "coordinateTransformations": [
                    {"type": "translation", "translation": [0.0, 3.0, 4.0]}
                ]
            }]}),
        );
        write(
            &image.join("0/.zarray"),
            &json!({"zarr_format": 2, "shape": [2, 2, 3], "chunks": [2, 2, 3],
                "dtype": "<u2", "compressor": null, "fill_value": 0, "order": "C",
                "filters": null, "dimension_separator": "."}),
        );
        let values: Vec<u8> = (0u16..12).flat_map(|v| v.to_le_bytes()).collect();
        fs::write(image.join("0/0.0.0"), values).unwrap();

        assert_eq!(resolve_ome_image_group(&image).unwrap(), image);
        let metadata = OmeImage::open(&image).unwrap();
        assert_eq!(metadata.zarr_format(), 2);
        assert_eq!(metadata.version(), Some("0.4"));
        let pyramid = OmeVolumePyramid::open(&image, 1, 0).unwrap();
        assert_eq!(pyramid.levels()[0].shape, [1, 2, 3]);
        assert_eq!(pyramid.voxel_size(), [1.0, 0.25, 0.5]);
        assert_eq!(pyramid.levels()[0].translation, [0.0, 3.0, 4.0]);
        let voxels = pyramid.attached_level(0).unwrap().read().unwrap();
        let voxels = voxels.view::<u16>().unwrap();
        assert_eq!(
            voxels.iter().copied().collect::<Vec<_>>(),
            (6..12).collect::<Vec<u16>>()
        );
    }

    #[test]
    fn publish_installs_and_replaces_a_label_and_its_table() {
        let root = TestRoot(
            std::env::temp_dir().join(format!("blockflow-publish-{}", std::process::id())),
        );
        let image = root.0.join("image.ome.zarr");
        fs::create_dir_all(&image).unwrap();
        fs::write(
            image.join("zarr.json"),
            serde_json::to_vec_pretty(&json!({
                "zarr_format":3,"node_type":"group","attributes":{"ome":{
                    "version":"0.5","multiscales":[{"version":"0.5",
                    "axes":[{"name":"z","type":"space","unit":"micrometer"},
                            {"name":"y","type":"space","unit":"micrometer"},
                            {"name":"x","type":"space","unit":"micrometer"}],
                    "datasets":[{"path":"0","coordinateTransformations":[{
                        "type":"scale","scale":[2.0,0.5,0.5]}]}]}]}}
            }))
            .unwrap(),
        )
        .unwrap();
        fs::create_dir_all(image.join("0")).unwrap();
        array(&image.join("0"), data_type::uint8(), FillValue::from(0u8));
        let pyramid = OmeVolumePyramid::open(&image, 0, 0).unwrap();

        for value in [7u64, 9] {
            let level0 = root.0.join("work/level3");
            fs::create_dir_all(&level0).unwrap();
            let a = array(&level0, data_type::uint64(), FillValue::from(0u64));
            a.store_array_subset(
                &ArraySubset::new_with_shape(vec![4, 8, 8]),
                vec![value; 256],
            )
            .unwrap();
            let table = root.0.join("work/table");
            ensure_zarr_group(&table).unwrap();
            let mut style = Map::new();
            style.insert(
                "colors".into(),
                json!([{"label-value": value, "rgba": [1, 2, 3, 4]}]),
            );
            publish_label(
                &pyramid,
                LabelPublication {
                    name: "cells",
                    level0: &level0,
                    image_label: Some(style),
                    table: Some(&table),
                    replace: true,
                    pyramid_blocks: Vec::new(),
                },
                2,
            )
            .unwrap();
            assert!(!level0.exists() && !table.exists(), "inputs are moved");
            let meta = read_json(&image.join("labels/cells/zarr.json")).unwrap();
            assert_eq!(
                meta.pointer("/attributes/image-label/colors/0/label-value"),
                Some(&json!(value))
            );
            let registry = read_json(&image.join("labels/zarr.json")).unwrap();
            assert_eq!(
                registry.pointer("/attributes/ome/labels"),
                Some(&json!(["cells"]))
            );
            assert!(image.join("tables/cells/zarr.json").is_file());
            let store =
                std::sync::Arc::new(FilesystemStore::new(image.join("labels/cells")).unwrap());
            let written = zarrs::array::Array::open(store, "/0").unwrap();
            let got: Vec<u64> = written
                .retrieve_array_subset(&ArraySubset::new_with_shape(vec![4, 8, 8]))
                .unwrap();
            assert!(
                got.iter().all(|&v| v == value),
                "the second run replaces the first"
            );
        }
        // a u32 label array is refused by name
        let narrow = root.0.join("work/narrow");
        fs::create_dir_all(&narrow).unwrap();
        array(&narrow, data_type::uint32(), FillValue::from(0u32));
        let refused = publish_label(
            &pyramid,
            LabelPublication {
                name: "cells",
                level0: &narrow,
                image_label: None,
                table: None,
                replace: true,
                pyramid_blocks: Vec::new(),
            },
            1,
        );
        assert!(refused.unwrap_err().to_string().contains("WidenLabelsOp"));
        // an existing label is refused unless replacing was asked for
        let level0 = root.0.join("work/level4");
        fs::create_dir_all(&level0).unwrap();
        array(&level0, data_type::uint64(), FillValue::from(0u64));
        let kept = publish_label(
            &pyramid,
            LabelPublication {
                name: "cells",
                level0: &level0,
                image_label: None,
                table: None,
                replace: false,
                pyramid_blocks: Vec::new(),
            },
            1,
        );
        assert!(kept.unwrap_err().to_string().contains("already exists"));
    }
}
