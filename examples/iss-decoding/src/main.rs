// SPDX-License-Identifier: MIT
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use blockflow::ops::components::Connectivity;
use blockflow::ops::interest::{laplacian_of_gaussian_response_into, response_peak_points};
use blockflow::ops::morphology::{dilate_placed_grey_into, erode_grey_into};
use blockflow::ops::ridge::Boundary;
use blockflow::ops::transform::{affine_transform_into, TransformBoundary, TransformInterpolation};
use blockflow::ops::StructuringElement;
use blockflow::track::drift::phase_correlation;
use clap::Parser;
use ndarray::{Array2, Array3, Axis, Zip};
use serde::{Deserialize, Serialize};
use tiff::decoder::{Decoder, DecodingResult};

mod grid;
mod run;

use run::{FieldGeometry, InputFiles, Manifest, Publication};

const DEFAULT_THRESHOLD: f64 = 0.0015;
const DEFAULT_ANCHOR_MINIMUM: f64 = 0.045;
const DEFAULT_MATCH_RADIUS: i32 = 2;

#[derive(Parser)]
struct Args {
    /// Run a configured ISS workflow and publish a reviewable table.
    #[arg(long, exclusive = true)]
    run_manifest: Option<PathBuf>,
    /// Directory containing the SpaceTX experiment.json.
    #[arg(required_unless_present = "run_manifest")]
    experiment: Option<PathBuf>,
    /// Output spot CSV, or - for standard output.
    #[arg(short, long, default_value = "-")]
    output: PathBuf,
    /// Decode only these FOVs. Repeat to select several.
    #[arg(long)]
    fov: Vec<String>,
    /// Channel symbols, in SpaceTX channel index order.
    #[arg(long, default_value = "ABCDE")]
    colors: String,
    /// Minimum scale-normalized bright-blob response (unit-range input).
    #[arg(long, default_value_t = DEFAULT_THRESHOLD)]
    threshold: f64,
    /// Apply optional per-FOV translation estimated from the nuclei channel.
    #[arg(long)]
    register: bool,
    /// Dedicated spot-stain TIFF in the first cycle's frame (a single selected FOV).
    #[arg(long)]
    anchor: Option<PathBuf>,
    /// Minimum local top-hat support for a dedicated anchor, in normalized TIFF units.
    #[arg(long, default_value_t = DEFAULT_ANCHOR_MINIMUM)]
    anchor_minimum: f64,
    /// Call from local background-corrected peaks and rank by strength and color purity.
    #[arg(long)]
    peak_calls: bool,
    /// Compare to Moldia's merged spot CSV in tile-local pixel coordinates.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Maximum match distance in pixels.
    #[arg(long, default_value_t = DEFAULT_MATCH_RADIUS)]
    match_radius: i32,
}

#[derive(Deserialize)]
struct Experiment {
    images: Images,
}

#[derive(Deserialize)]
struct Images {
    primary: PathBuf,
    nuclei: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Fovs {
    contents: BTreeMap<String, PathBuf>,
}

#[derive(Deserialize)]
struct TileSet {
    shape: Shape,
    tiles: Vec<Plane>,
}

#[derive(Deserialize)]
struct Shape {
    r: usize,
    c: usize,
    z: usize,
}

#[derive(Deserialize)]
struct Plane {
    file: PathBuf,
    indices: Shape,
    coordinates: Coordinates,
}

#[derive(Clone, Copy, Deserialize)]
struct Coordinates {
    xc: [f64; 2],
    yc: [f64; 2],
}

#[derive(Serialize)]
struct Spot {
    tile: String,
    x: usize,
    y: usize,
    xc: f64,
    yc: f64,
    target: String,
    response: f64,
    quality_minimum: f64,
    quality_all_cycles: String,
}

#[derive(Deserialize)]
struct ReferenceSpot {
    tile: String,
    x: f64,
    y: f64,
    target: String,
}

fn json<T: serde::de::DeserializeOwned>(path: &Path, inputs: &mut InputFiles) -> Result<T> {
    serde_json::from_slice(&inputs.read(path)?)
        .with_context(|| format!("reading {}", path.display()))
}

fn tiff(path: &Path, inputs: &mut InputFiles) -> Result<Array2<f32>> {
    if inputs.capture {
        read_tiff(Cursor::new(inputs.read(path)?))
    } else {
        read_tiff(BufReader::new(File::open(path)?))
    }
}

fn read_tiff(reader: impl Read + Seek) -> Result<Array2<f32>> {
    let mut decoder = Decoder::new(reader)?;
    let (width, height) = decoder.dimensions()?;
    let pixels = match decoder.read_image()? {
        DecodingResult::U16(data) => data.into_iter().map(|p| f32::from(p) / 65535.0).collect(),
        DecodingResult::U8(data) => data.into_iter().map(|p| f32::from(p) / 255.0).collect(),
        _ => bail!("expected an unsigned 8- or 16-bit grayscale TIFF"),
    };
    Ok(Array2::from_shape_vec(
        (height as usize, width as usize),
        pixels,
    )?)
}

fn decode(
    tile: &str,
    path: &Path,
    nuclei: Option<&Path>,
    anchor: Option<&Path>,
    colors: &[char],
    args: &Args,
    inputs: &mut InputFiles,
) -> Result<(Vec<Spot>, FieldGeometry)> {
    let set: TileSet = json(path, inputs)?;
    let Shape { r, c, z } = set.shape;
    ensure!(
        r > 0 && c == colors.len() && z == 1,
        "expected {0} channels and one projected z plane per cycle",
        colors.len()
    );
    let mut planes = vec![None; r * c];
    for plane in &set.tiles {
        let Shape {
            r: round,
            c: channel,
            z,
        } = plane.indices;
        ensure!(round < r && channel < c && z == 0, "invalid plane indices");
        ensure!(
            planes[round * c + channel].replace(plane).is_none(),
            "duplicate plane"
        );
    }
    let origin = planes[0].context("missing first plane")?.coordinates;
    let mut images = Vec::with_capacity(planes.len());
    for plane in planes {
        let plane = plane.context("missing cycle/channel plane")?;
        ensure!(
            plane.coordinates.xc == origin.xc && plane.coordinates.yc == origin.yc,
            "planes must be registered on the same grid"
        );
        let file = path.with_file_name(&plane.file);
        images.push(tiff(&file, inputs).with_context(|| format!("reading {}", file.display()))?);
    }

    let (height, width) = images[0].dim();
    let cycle_offsets = if let Some(nuclei) = nuclei {
        register_cycles(tile, nuclei, &mut images, r, c, inputs)?
    } else {
        Vec::new()
    };
    ensure!(
        images.iter().all(|plane| plane.dim() == (height, width)),
        "plane sizes differ"
    );
    let dedicated_anchor = anchor
        .map(|path| {
            let image =
                tiff(path, inputs).with_context(|| format!("reading {}", path.display()))?;
            ensure!(
                image.dim() == (height, width),
                "anchor and primary plane sizes differ"
            );
            top_hat(image)
        })
        .transpose()?;
    let mut projection = Array2::<f32>::zeros((height, width));
    let anchor = match &dedicated_anchor {
        Some(image) => image.view(),
        None => {
            for image in &images {
                Zip::from(&mut projection)
                    .and(image)
                    .for_each(|a, &p| *a = a.max(p));
            }
            projection.view()
        }
    };
    let anchor = anchor.insert_axis(Axis(0));
    let mut best = Array3::<f64>::zeros((1, height, width));
    let mut response = best.clone();
    let scales: &[f64] = if dedicated_anchor.is_some() {
        &[1.0, 1.6, 2.5, 3.5]
    } else {
        &[1.0, 1.6, 2.5, 4.0, 6.0, 9.0]
    };
    for &sigma in scales {
        laplacian_of_gaussian_response_into(
            anchor,
            [0.0, sigma, sigma],
            3.0,
            Boundary::Clamp,
            response.view_mut(),
        )?;
        Zip::from(&mut best)
            .and(&response)
            .for_each(|a, &p| *a = a.max(p * sigma * sigma));
    }
    let mut points = response_peak_points(
        best.view(),
        Connectivity::FacesEdgesAndCorners,
        args.threshold,
    )?;
    if let Some(image) = &dedicated_anchor {
        // A local average checks support over several pixels, suppressing sensor defects.
        points.retain(|p| {
            let [_, y, x] = p.at;
            y > 0
                && x > 0
                && y + 1 < height
                && x + 1 < width
                && anchor_support(image, y, x) >= args.anchor_minimum
        });
    }

    // Collect foreground minus local background in every round/channel once.
    let offsets = (-6_i32..=6)
        .flat_map(|dy| (-6_i32..=6).map(move |dx| (dy, dx)))
        .filter_map(|(dy, dx)| {
            let d2 = dy * dy + dx * dx;
            (d2 <= 4 || (16..=36).contains(&d2)).then_some((dy, dx, d2 <= 4))
        })
        .collect::<Vec<_>>();
    let signals = images
        .iter()
        .map(|image| {
            points
                .iter()
                .map(|p| {
                    let [_, y, x] = p.at;
                    contrast(image, y, x, &offsets, args.peak_calls)
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let scales = signals
        .iter()
        .map(|column| {
            if args.peak_calls {
                return 1.0;
            }
            let mut positive = column
                .iter()
                .copied()
                .filter(|&v| v > 0.0)
                .collect::<Vec<_>>();
            if positive.len() < 20 {
                return 0.001;
            }
            let index = positive.len() * 9 / 10;
            let (_, value, _) = positive.select_nth_unstable_by(index, f64::total_cmp);
            (*value).max(0.001)
        })
        .collect::<Vec<_>>();

    let mut spots = Vec::with_capacity(points.len());
    for (index, point) in points.iter().enumerate() {
        let [_, y, x] = point.at;
        let mut target = String::with_capacity(r);
        let mut quality = Vec::with_capacity(r);
        for round in 0..r {
            let mut ranked = (0..c)
                .map(|channel| {
                    let plane = round * c + channel;
                    (channel, signals[plane][index] / scales[plane])
                })
                .collect::<Vec<_>>();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let (winner, first) = ranked[0];
            let second = ranked[1].1;
            target.push(if first > 0.0 { colors[winner] } else { '?' });
            quality.push(if first > 0.0 && args.peak_calls {
                let purity = first / ranked.iter().map(|(_, signal)| signal).sum::<f64>();
                // Use intensity as a soft penalty so tiny single-channel fluctuations
                // cannot outrank a bright spot with modest bleed-through.
                purity * first / (first + 0.015)
            } else if first > 0.0 {
                1.0 - second / first
            } else {
                0.0
            });
        }
        let coordinate = |pixel: usize, extent: usize, bounds: [f64; 2]| {
            bounds[0]
                + (bounds[1] - bounds[0]) * pixel as f64 / extent.saturating_sub(1).max(1) as f64
        };
        spots.push(Spot {
            tile: tile.to_owned(),
            x,
            y,
            xc: coordinate(x, width, origin.xc),
            yc: coordinate(y, height, origin.yc),
            target,
            response: point.weight,
            quality_minimum: quality.iter().copied().fold(1.0, f64::min),
            quality_all_cycles: serde_json::to_string(&quality)?,
        });
    }
    Ok((
        spots,
        FieldGeometry {
            shape: [height, width],
            bounds: origin,
            rounds: r,
            cycle_offsets,
        },
    ))
}

fn top_hat(image: Array2<f32>) -> Result<Array2<f32>> {
    let input = image.mapv(f64::from).insert_axis(Axis(0));
    let mut eroded = Array3::zeros(input.raw_dim());
    let mut opened = Array3::zeros(input.raw_dim());
    let element = StructuringElement::from_offsets((-7isize..=7).flat_map(|dy| {
        (-7isize..=7).filter_map(move |dx| (dy * dy + dx * dx <= 49).then_some([0, dy, dx]))
    }))?;
    erode_grey_into(input.view(), &element, eroded.view_mut())?;
    dilate_placed_grey_into(eroded.view(), &element, opened.view_mut())?;
    Ok((&input - &opened)
        .index_axis_move(Axis(0), 0)
        .mapv(|v| v.max(0.0) as f32))
}

fn anchor_support(image: &Array2<f32>, y: usize, x: usize) -> f64 {
    let mut sum = 0.0;
    for row in y - 1..=y + 1 {
        for col in x - 1..=x + 1 {
            sum += f64::from(image[[row, col]]);
        }
    }
    sum / 9.0
}

fn register_cycles(
    tile: &str,
    path: &Path,
    images: &mut [Array2<f32>],
    rounds: usize,
    channels: usize,
    inputs: &mut InputFiles,
) -> Result<Vec<[f64; 2]>> {
    let set: TileSet = json(path, inputs)?;
    ensure!(
        set.shape.r == rounds && set.shape.c == 1 && set.shape.z == 1,
        "expected one nuclei plane per cycle"
    );
    let mut paths = vec![None; rounds];
    for plane in &set.tiles {
        let Shape { r, c, z } = plane.indices;
        ensure!(
            r < rounds && c == 0 && z == 0,
            "invalid nuclei plane indices"
        );
        ensure!(
            paths[r].replace(&plane.file).is_none(),
            "duplicate nuclei plane"
        );
    }
    let mut load = |round: usize| {
        let file = paths[round].context("missing nuclei plane")?;
        Ok::<_, anyhow::Error>(tiff(&path.with_file_name(file), inputs)?.mapv(f64::from))
    };
    let reference = load(0)?;
    let shape = images[0].dim();
    ensure!(
        reference.dim() == shape,
        "nuclei and color plane sizes differ"
    );
    let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let mut offsets = vec![[0.0, 0.0]];
    for (index, cycle) in images.chunks_exact_mut(channels).enumerate().skip(1) {
        let moving = load(index)?;
        let [dy, dx] = phase_correlation(reference.view(), moving.view())?;
        ensure!(
            dy.is_finite() && dx.is_finite(),
            "non-finite registration offset for {tile}"
        );
        offsets.push([dy, dx]);
        eprintln!(
            "{tile} cycle {} nuclei offset (dy, dx): ({dy:.3}, {dx:.3})",
            index + 1
        );
        for image in cycle {
            ensure!(image.dim() == shape, "plane sizes differ");
            let mut aligned = Array2::zeros(shape);
            affine_transform_into(
                image.view().insert_axis(Axis(0)),
                identity,
                [0., dy, dx],
                TransformInterpolation::Linear,
                TransformBoundary::Constant(0.),
                aligned.view_mut().insert_axis(Axis(0)),
            )?;
            *image = aligned;
        }
    }
    Ok(offsets)
}

fn contrast(
    image: &Array2<f32>,
    y: usize,
    x: usize,
    offsets: &[(i32, i32, bool)],
    use_peak: bool,
) -> f64 {
    let (height, width) = image.dim();
    let mut sum = [0.0; 2];
    let mut count = [0; 2];
    let mut peak: f64 = 0.0;
    for &(dy, dx, center) in offsets {
        let py = y as i64 + i64::from(dy);
        let px = x as i64 + i64::from(dx);
        if py >= 0 && py < height as i64 && px >= 0 && px < width as i64 {
            let group = usize::from(center);
            let sample = f64::from(image[[py as usize, px as usize]]);
            sum[group] += sample;
            if center {
                peak = peak.max(sample);
            }
            count[group] += 1;
        }
    }
    if count[0] == 0 {
        return 0.0;
    }
    let foreground = if use_peak {
        peak
    } else {
        sum[1] / f64::from(count[1])
    };
    (foreground - sum[0] / f64::from(count[0])).max(0.0)
}

#[derive(Default)]
struct Score {
    calls: usize,
    reference: usize,
    matched: usize,
    same_word: usize,
    same_cycle: usize,
    cycles: usize,
}

impl Score {
    fn add(&mut self, calls: &[Spot], reference: &[ReferenceSpot], radius: i32) {
        let cell = |x: f64, y: f64| {
            (
                (x / f64::from(radius)).floor() as i64,
                (y / f64::from(radius)).floor() as i64,
            )
        };
        let mut buckets = HashMap::<_, Vec<usize>>::new();
        for (j, spot) in reference.iter().enumerate() {
            buckets.entry(cell(spot.x, spot.y)).or_default().push(j);
        }
        let mut pairs = Vec::new();
        for (i, call) in calls.iter().enumerate() {
            let (cx, cy) = cell(call.x as f64, call.y as f64);
            for a in cx - 1..=cx + 1 {
                for b in cy - 1..=cy + 1 {
                    for &j in buckets.get(&(a, b)).into_iter().flatten() {
                        let spot = &reference[j];
                        let d2 =
                            (call.x as f64 - spot.x).powi(2) + (call.y as f64 - spot.y).powi(2);
                        if d2 <= f64::from(radius).powi(2) {
                            pairs.push((d2, i, j));
                        }
                    }
                }
            }
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let mut used_calls = vec![false; calls.len()];
        let mut used_reference = vec![false; reference.len()];
        self.calls += calls.len();
        self.reference += reference.len();
        for (_, i, j) in pairs {
            if used_calls[i] || used_reference[j] {
                continue;
            }
            used_calls[i] = true;
            used_reference[j] = true;
            self.matched += 1;
            self.same_word += usize::from(calls[i].target == reference[j].target);
            self.cycles += calls[i].target.chars().count();
            self.same_cycle += calls[i]
                .target
                .chars()
                .zip(reference[j].target.chars())
                .filter(|(a, b)| a == b)
                .count();
        }
    }

    fn report(&self) {
        let ratio = |n, d| format!("{n}/{d} ({:.1}%)", 100.0 * n as f64 / (d as f64).max(1.0));
        eprintln!("Spatial precision: {}", ratio(self.matched, self.calls));
        eprintln!("Spatial recall: {}", ratio(self.matched, self.reference));
        eprintln!(
            "Exact color word among matches: {}",
            ratio(self.same_word, self.matched)
        );
        eprintln!(
            "Per-cycle color among matches: {}",
            ratio(self.same_cycle, self.cycles)
        );
    }
}

fn main() -> Result<()> {
    let parsed = Args::parse();
    ensure!(!cfg!(debug_assertions), "run the example with --release");
    let mut inputs = InputFiles::default();
    let (manifest, args, _prepared) = if let Some(path) = &parsed.run_manifest {
        inputs.capture = true;
        let (manifest, args, prepared) = Manifest::load(path, &mut inputs)?;
        (Some(manifest), args, prepared)
    } else {
        (None, parsed, None)
    };
    ensure!(
        args.threshold.is_finite() && args.threshold > 0.0,
        "threshold must be positive and finite"
    );
    ensure!(args.match_radius > 0, "match radius must be positive");
    let colors = args.colors.chars().collect::<Vec<_>>();
    let unique = colors.iter().collect::<std::collections::BTreeSet<_>>();
    ensure!(
        colors.len() >= 2 && unique.len() == colors.len() && !colors.contains(&'?'),
        "provide at least two distinct color symbols, excluding '?'"
    );
    let experiment_dir = args
        .experiment
        .as_ref()
        .context("missing SpaceTX experiment directory")?;
    let experiment: Experiment = json(&experiment_dir.join("experiment.json"), &mut inputs)?;
    let primary = experiment_dir.join(experiment.images.primary);
    let nuclei = if args.register {
        let path = experiment_dir.join(
            experiment
                .images
                .nuclei
                .context("missing nuclei manifest")?,
        );
        let manifest: Fovs = json(&path, &mut inputs)?;
        Some((path, manifest.contents))
    } else {
        None
    };
    let manifest_fovs: Fovs = json(&primary, &mut inputs)?;
    let selected_count = if args.fov.is_empty() {
        manifest_fovs.contents.len()
    } else {
        args.fov
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };
    ensure!(
        args.anchor.is_none() || selected_count == 1,
        "an anchor TIFF requires exactly one selected FOV"
    );
    ensure!(
        args.anchor_minimum.is_finite() && args.anchor_minimum >= 0.0,
        "anchor minimum must be finite and nonnegative"
    );
    for name in &args.fov {
        ensure!(
            manifest_fovs.contents.contains_key(name),
            "unknown FOV {name}"
        );
    }
    let mut references = BTreeMap::<String, Vec<ReferenceSpot>>::new();
    if let Some(path) = &args.reference {
        for row in csv::Reader::from_path(path)?.deserialize::<ReferenceSpot>() {
            let row = row?;
            references.entry(row.tile.clone()).or_default().push(row);
        }
    }

    let mut publication = manifest
        .map(|config| {
            ensure!(selected_count > 0, "no fields in this run");
            Publication::begin(config, &manifest_fovs.contents, &mut inputs)
        })
        .transpose()?;
    let mut writer = if publication.is_none() {
        Some(legacy_writer(&args.output)?)
    } else {
        None
    };
    let mut score = Score::default();
    for (tile, path) in &manifest_fovs.contents {
        if !args.fov.is_empty() && !args.fov.contains(tile) {
            continue;
        }
        let nuclei_path = nuclei
            .as_ref()
            .map(|(path, fovs)| {
                fovs.get(tile)
                    .map(|entry| path.with_file_name(entry))
                    .context("missing nuclei FOV")
            })
            .transpose()?;
        let anchor = publication
            .as_ref()
            .and_then(|run| run.anchor_for(tile))
            .or(args.anchor.as_deref());
        let (spots, geometry) = decode(
            tile,
            &primary.with_file_name(path),
            nuclei_path.as_deref(),
            anchor,
            &colors,
            &args,
            &mut inputs,
        )
        .with_context(|| format!("decoding {tile}"))?;
        eprintln!("{tile}: {} spots", spots.len());
        if args.reference.is_some() {
            let reference = references.get(tile).map_or(&[][..], Vec::as_slice);
            score.add(&spots, reference, args.match_radius);
        }
        if let Some(publication) = &mut publication {
            publication.write_field(tile, geometry, &spots)?;
        }
        if let Some(writer) = &mut writer {
            for spot in spots {
                writer.serialize(spot)?;
            }
        }
    }
    if let Some(publication) = publication {
        publication.finish(&inputs)?;
    }
    if let Some(mut writer) = writer {
        writer.flush()?;
    }
    if args.reference.is_some() {
        score.report();
    }
    Ok(())
}

fn legacy_writer(path: &Path) -> Result<csv::Writer<Box<dyn std::io::Write>>> {
    let output: Box<dyn std::io::Write> = if path == Path::new("-") {
        Box::new(std::io::stdout().lock())
    } else {
        Box::new(BufWriter::new(File::create(path)?))
    };
    let mut writer = csv::WriterBuilder::new()
        .has_headers(false)
        .from_writer(output);
    writer.write_record([
        "tile",
        "x",
        "y",
        "xc",
        "yc",
        "target",
        "response",
        "quality_minimum",
        "quality_all_cycles",
    ])?;
    Ok(writer)
}
