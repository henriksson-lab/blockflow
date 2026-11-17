//! Compare published bead measurements without reading image pixels or rerunning segmentation.
use clap::{Parser, ValueEnum};
use ngff_object_table::{DType, TableReader};
use plotters::prelude::*;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum Distance {
    #[default]
    Surface,
    Vertical,
    Euclidean,
    Epithelium,
}
impl Distance {
    pub fn column(self) -> &'static str {
        match self {
            Self::Surface => "surface_dist_um",
            Self::Vertical => "vertical_dist_um",
            Self::Euclidean => "euclidean_dist_um",
            Self::Epithelium => "epithelium_dist_um",
        }
    }
    fn status(self) -> Option<&'static str> {
        match self {
            Self::Surface => Some("surface_status"),
            Self::Epithelium => Some("epithelium_status"),
            _ => None,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Surface => "Signed closest distance to fitted epithelium (µm)",
            Self::Vertical => "Vertical distance to fitted epithelium (µm)",
            Self::Euclidean => "Closest distance to epithelium height map (µm)",
            Self::Epithelium => "Signed closest distance to stained epithelium (µm)",
        }
    }
}

#[derive(Debug, Parser)]
#[command(about = "Compare bead-distance distributions across datasets as one violin plot")]
pub struct PlotConfig {
    /// Recursively search this directory for published tables or bead CSV reports.
    #[arg(long)]
    pub root: PathBuf,
    /// SVG plot; a summary CSV with the same stem is written alongside it.
    #[arg(long, default_value = "bead_distance_violins.svg")]
    pub out: PathBuf,
    #[arg(long, value_enum, default_value_t = Distance::Surface)]
    pub distance: Distance,
    /// Common Gaussian KDE bandwidth in µm (default: pooled Silverman estimate).
    #[arg(long)]
    pub bandwidth_um: Option<f64>,
    #[arg(long, default_value = "Bead-to-epithelium distance")]
    pub title: String,
    /// Refuse missing provenance or differences in workflow hash, parameters or resources.
    #[arg(long)]
    pub require_matching_provenance: bool,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Debug)]
pub struct Group {
    pub name: String,
    pub source: PathBuf,
    pub values: Vec<f64>,
    pub candidates: usize,
    pub rejected: usize,
    pub inexact: usize,
    pub nonfinite: usize,
}
impl Group {
    fn new(name: String, source: PathBuf) -> Self {
        Self {
            name,
            source,
            values: vec![],
            candidates: 0,
            rejected: 0,
            inexact: 0,
            nonfinite: 0,
        }
    }
    fn add(&mut self, retained: bool, exact: bool, value: f64) {
        self.candidates += 1;
        if !retained {
            self.rejected += 1;
        } else if !exact {
            self.inexact += 1;
        } else if !value.is_finite() {
            self.nonfinite += 1;
        } else {
            self.values.push(value);
        }
    }
}

// Stop at dataset roots: never traverse image chunks, labels or individual table columns.
fn discover(at: &Path, found: &mut Vec<PathBuf>) -> Result<()> {
    if at.join("tables/bjorn-beads/zarr.json").is_file()
        || at.join("bjorn-report/beads.csv").is_file()
        || at.join("beads.csv").is_file()
    {
        found.push(at.to_owned());
        return Ok(());
    }
    if at.extension().is_some_and(|e| e == "zarr") {
        eprintln!("Skipping {}: no bead results", at.display());
        return Ok(());
    }
    let mut entries = fs::read_dir(at)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        if entry.file_type()?.is_dir() && !entry.file_name().to_string_lossy().starts_with('.') {
            discover(&entry.path(), found)?;
        }
    }
    Ok(())
}

pub fn collect(root: &Path, distance: Distance) -> Result<Vec<Group>> {
    if !root.is_dir() {
        return Err(format!("{} is not a directory", root.display()).into());
    }
    let mut paths = vec![];
    discover(root, &mut paths)?;
    let mut groups = vec![];
    for path in paths {
        let relative = path.strip_prefix(root)?;
        let name = if relative.as_os_str().is_empty() {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        } else {
            relative.to_string_lossy().into_owned()
        };
        let name = name
            .strip_suffix(".ome.zarr")
            .or_else(|| name.strip_suffix(".zarr"))
            .unwrap_or(&name)
            .to_owned();
        let table = path.join("tables/bjorn-beads");
        let mut group = if table.join("zarr.json").is_file() {
            read_table(name, table, distance)?
        } else {
            let csv = if path.join("bjorn-report/beads.csv").is_file() {
                path.join("bjorn-report/beads.csv")
            } else {
                path.join("beads.csv")
            };
            read_csv(name, csv, distance)?
        };
        group.values.sort_by(f64::total_cmp);
        eprintln!(
            "{}: {} plotted, {} rejected, {} inexact, {} nonfinite",
            group.name,
            group.values.len(),
            group.rejected,
            group.inexact,
            group.nonfinite
        );
        groups.push(group);
    }
    groups.sort_by(|a, b| a.name.cmp(&b.name));
    if groups.iter().all(|g| g.values.is_empty()) {
        return Err(
            "No finite, exact distances for retained beads were found under the root".into(),
        );
    }
    Ok(groups)
}

fn read_table(name: String, source: PathBuf, distance: Distance) -> Result<Group> {
    let reader = TableReader::open(&source)?;
    let column = reader
        .spec()
        .columns
        .iter()
        .find(|c| c.name == distance.column())
        .ok_or_else(|| format!("{} has no {} column", source.display(), distance.column()))?;
    if !reader
        .spec()
        .columns
        .iter()
        .any(|c| c.name == "deleted" && c.dtype == DType::U8)
    {
        return Err(format!("{} has no u8 deleted column", source.display()).into());
    }
    if let Some(status) = distance.status() {
        if !reader
            .spec()
            .columns
            .iter()
            .any(|c| c.name == status && c.dtype == DType::U8)
        {
            return Err(format!(
                "{} has no u8 {status} column; exact distances cannot be identified",
                source.display()
            )
            .into());
        }
    }
    let mut group = Group::new(name, source);
    for start in (0..reader.spec().row_count).step_by(4096) {
        let range = start..(start + 4096).min(reader.spec().row_count);
        let values = match column.dtype {
            DType::F32 => reader
                .read_f32(distance.column(), range.clone())?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>(),
            DType::F64 => reader.read_f64(distance.column(), range.clone())?,
            _ => {
                return Err(
                    format!("{} is not a floating-point measurement", distance.column()).into(),
                )
            }
        };
        let deleted = reader.read_u8("deleted", range.clone())?;
        let status = distance
            .status()
            .map(|c| reader.read_u8(c, range))
            .transpose()?;
        for (i, value) in values.into_iter().enumerate() {
            group.add(
                deleted[i] == 0,
                status.as_ref().is_none_or(|s| s[i] == 0),
                value,
            );
        }
    }
    Ok(group)
}

fn read_csv(name: String, source: PathBuf, distance: Distance) -> Result<Group> {
    let mut reader = csv::Reader::from_path(&source)?;
    let headers = reader.headers()?.clone();
    let index = |name: &str| {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("{} has no {name} column", source.display()))
    };
    let value_column = index(distance.column())?;
    let kept = index("kept")?;
    let status = distance.status().map(index).transpose()?;
    let mut group = Group::new(name, source);
    for row in reader.records() {
        let row = row?;
        let retained = match &row[kept] {
            "1" => true,
            "0" => false,
            value => return Err(format!("invalid kept value {value:?}").into()),
        };
        let exact = match status.map(|i| &row[i]) {
            None | Some("exact") => true,
            Some("capped" | "none") => false,
            Some(value) => return Err(format!("invalid distance status {value:?}").into()),
        };
        // Ignore rejected/inexact numerical fields, which can be empty in exported reports.
        let value = if retained && exact {
            row[value_column].parse::<f64>()?
        } else {
            f64::NAN
        };
        group.add(retained, exact, value);
    }
    Ok(group)
}

/// Linear interpolation between adjacent order statistics (R's type 7 convention).
pub fn quantile(sorted: &[f64], p: f64) -> f64 {
    let at = p * (sorted.len() - 1) as f64;
    let lower = at.floor() as usize;
    sorted[lower] + (sorted[at.ceil() as usize] - sorted[lower]) * at.fract()
}

fn bandwidth(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 1.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sd =
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt();
    let iqr_scale = (quantile(values, 0.75) - quantile(values, 0.25)) / 1.34;
    let scale = if iqr_scale > 0.0 {
        sd.min(iqr_scale)
    } else {
        sd
    };
    (0.9 * scale * (values.len() as f64).powf(-0.2)).max(0.1)
}

fn density(values: &[f64], x: f64, h: f64) -> f64 {
    values
        .iter()
        .map(|v| (-0.5 * ((x - v) / h).powi(2)).exp())
        .sum::<f64>()
        / (values.len() as f64 * h * (2.0 * std::f64::consts::PI).sqrt())
}

/// Require reproducible processing rather than silently comparing undocumented runs.
pub fn verify_matching_provenance(groups: &[Group]) -> Result<()> {
    let mut reference = None;
    for group in groups {
        let path = if group
            .source
            .file_name()
            .is_some_and(|name| name == "bjorn-beads")
        {
            group
                .source
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("bjorn-report/job-provenance.json")
        } else {
            group.source.parent().unwrap().join("job-provenance.json")
        };
        let value: serde_json::Value = serde_json::from_slice(
            &fs::read(&path)
                .map_err(|e| format!("{}: matching provenance required: {e}", path.display()))?,
        )?;
        let provenance = value.get("provenance").ok_or("missing provenance object")?;
        let hash = provenance
            .pointer("/implementation/sha256")
            .and_then(|v| v.as_str())
            .filter(|s| s.len() == 64)
            .ok_or("missing executable SHA-256")?;
        let parameters = provenance
            .get("parameters")
            .filter(|p| p.is_object())
            .ok_or("missing workflow parameters")?;
        let resources = provenance
            .get("resources")
            .filter(|p| p.is_object())
            .ok_or("missing workflow resource settings")?;
        let identity =
            serde_json::json!({"sha256":hash,"parameters":parameters,"resources":resources});
        if let Some(expected) = &reference {
            if expected != &identity {
                return Err(format!(
                    "{}: processing provenance differs from the first dataset",
                    group.name
                )
                .into());
            }
        } else {
            reference = Some(identity);
        }
    }
    Ok(())
}

pub fn plot(config: &PlotConfig) -> Result<usize> {
    if config.out.extension().is_none_or(|e| e != "svg") {
        return Err("--out must end in .svg".into());
    }
    if config
        .bandwidth_um
        .is_some_and(|v| !v.is_finite() || v <= 0.0)
    {
        return Err("--bandwidth-um must be finite and positive".into());
    }
    let groups = collect(&config.root, config.distance)?;
    if config.require_matching_provenance {
        verify_matching_provenance(&groups)?;
    }
    let mut pooled = groups
        .iter()
        .flat_map(|g| g.values.iter().copied())
        .collect::<Vec<_>>();
    pooled.sort_by(f64::total_cmp);
    let h = config.bandwidth_um.unwrap_or_else(|| bandwidth(&pooled));
    let minimum = pooled[0].min(0.0);
    let maximum = pooled.last().unwrap().max(0.0);
    let pad = ((maximum - minimum) * 0.05).max(h);
    let xrange = minimum - pad..maximum + pad;
    let height = 210u32 + 90 * u32::try_from(groups.len())?;
    if let Some(parent) = config.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let drawing = SVGBackend::new(&config.out, (1400, height)).into_drawing_area();
    drawing.fill(&WHITE)?;
    let mut chart = ChartBuilder::on(&drawing)
        .caption(&config.title, ("sans-serif", 26))
        .margin_top(25)
        .margin_right(35)
        .margin_bottom(55)
        .x_label_area_size(55)
        .y_label_area_size(380)
        .build_cartesian_2d(xrange.clone(), -0.65f64..groups.len() as f64 - 0.35)?;
    chart
        .configure_mesh()
        .disable_y_mesh()
        .max_light_lines(0)
        .y_labels(groups.len() + 2)
        .y_label_formatter(&|v| {
            let i = v.round();
            if (v - i).abs() > 1e-5 || i < 0.0 || i >= groups.len() as f64 {
                return String::new();
            }
            let g = &groups[groups.len() - 1 - i as usize];
            format!("{}   n={}", g.name, g.values.len())
        })
        .x_desc(config.distance.label())
        .axis_desc_style(("sans-serif", 20))
        .label_style(("sans-serif", 17))
        .light_line_style(RGBColor(232, 232, 232))
        .draw()?;
    chart.draw_series(std::iter::once(PathElement::new(
        vec![(0.0, -0.65), (0.0, groups.len() as f64 - 0.35)],
        RGBColor(160, 160, 160),
    )))?;
    for (i, g) in groups.iter().enumerate() {
        let y = (groups.len() - 1 - i) as f64;
        if g.values.is_empty() {
            continue;
        }
        let lo = g.values[0];
        let hi = *g.values.last().unwrap();
        if hi > lo {
            let samples = (0..256)
                .map(|k| {
                    let x = lo + (hi - lo) * k as f64 / 255.0;
                    (x, density(&g.values, x, h))
                })
                .collect::<Vec<_>>();
            let peak = samples.iter().map(|(_, d)| *d).fold(0.0, f64::max);
            let shape = samples
                .iter()
                .map(|(x, d)| (*x, y + 0.34 * d / peak))
                .chain(samples.iter().rev().map(|(x, d)| (*x, y - 0.34 * d / peak)))
                .collect::<Vec<_>>();
            chart.draw_series(std::iter::once(Polygon::new(
                shape,
                Palette99::pick(i).mix(0.65).filled(),
            )))?;
        }
        chart.draw_series(std::iter::once(PathElement::new(
            vec![
                (quantile(&g.values, 0.25), y),
                (quantile(&g.values, 0.75), y),
            ],
            BLACK.stroke_width(4),
        )))?;
        chart.draw_series(std::iter::once(Circle::new(
            (quantile(&g.values, 0.5), y),
            5,
            BLACK.filled(),
        )))?;
        chart.draw_series(std::iter::once(Circle::new(
            (quantile(&g.values, 0.5), y),
            3,
            WHITE.filled(),
        )))?;
    }
    drop(chart);
    drawing.draw(&Text::new(format!("Retained beads; finite exact distances only. White dot: median; black bar: IQR. Gaussian KDE h={h:.2} µm; equal peak widths."), (30,height as i32-28), ("sans-serif",14)))?;
    drawing.present()?;
    let mut csv = csv::Writer::from_path(config.out.with_extension("csv"))?;
    csv.write_record([
        "dataset",
        "column",
        "candidates",
        "rejected",
        "inexact",
        "nonfinite",
        "n",
        "min_um",
        "q25_um",
        "median_um",
        "q75_um",
        "max_um",
        "mean_um",
        "source",
    ])?;
    for g in &groups {
        let mut row = vec![
            g.name.clone(),
            config.distance.column().into(),
            g.candidates.to_string(),
            g.rejected.to_string(),
            g.inexact.to_string(),
            g.nonfinite.to_string(),
            g.values.len().to_string(),
        ];
        row.extend(if g.values.is_empty() {
            vec![String::new(); 6]
        } else {
            [
                g.values[0],
                quantile(&g.values, 0.25),
                quantile(&g.values, 0.5),
                quantile(&g.values, 0.75),
                *g.values.last().unwrap(),
                g.values.iter().sum::<f64>() / g.values.len() as f64,
            ]
            .map(|v| format!("{v:.6}"))
            .to_vec()
        });
        row.push(g.source.display().to_string());
        csv.write_record(row)?;
    }
    csv.flush()?;
    Ok(groups.len())
}
