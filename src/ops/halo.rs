// SPDX-License-Identifier: MIT
//
// Original work for this crate. Written from the definition of the method
// (imaging_ulf_stitch `source_canonical.py`, the OPT front end): tile-local
// intensity profiles across a mask boundary, an edge level per tile, a
// measured exponential halo tail per tile, and the smooth fields they spread to.
//
//! Tile-local edge levels and halo tails across a mask boundary.
//!
//! Optical projection tomography leaves an uneven glow ("halo") around tissue.
//! A global intensity threshold then follows the glow, not the tissue. This
//! module measures both things the boundary needs, **per tile** of a fixed
//! lattice anchored at the volume origin:
//!
//! - **edge level**: the mean intensity profile `I(d)` over the signed distance
//!   `d` to a starting mask (negative inside), within `|d| <= limit`. After a
//!   3-tap mean, the level is `I` at the steepest outward descent (the edge's
//!   mid-level). Its weight is `min(contrast / min_contrast, 1)^2`, where
//!   contrast is that slope over a reference level (the tissue median).
//! - **halo tail**: the profile outside the edge, `0 < d <= limit`, fitted
//!   by `A exp(-d / lambda)` (log-linear least squares on 12 bins). A fit is
//!   kept only when `lambda` is in range, `R^2` is high enough, and subtracting
//!   it drives at most a fraction of the tile's voxels below `-A / 4` (the
//!   "negative band" test, a second pass over the voxels).
//!
//! Tile values become a smooth **field**. On the tile lattice a normalised
//! Gaussian (`num / den`, scipy's `gaussian_filter` definition: radius
//! `int(4 sigma + 0.5)`, `mode = "nearest"`) spreads them, tiles with no
//! weight in reach take the nearest valid tile's value, and the field is read
//! at voxel resolution by trilinear interpolation between tile centres
//! (clamped at the ends). The model is monotone, so a subtracted tail cannot
//! ring.
//!
//! Shapes:
//! - resident kernels: [`tile_profiles`], [`edge_level_field`],
//!   [`tail_candidates`], [`negative_band_counts`], [`tail_fields`],
//!   [`TileField::sample_into`], [`tail_into`]: whole arrays, for small
//!   analysis levels and as the reference;
//! - planned: [`append_edge_level_phases`] (a profile phase and a barrier that
//!   writes the level field) and [`append_halo_tail_phases`] (a profile phase,
//!   a barrier that fits candidates and counts negative bands, and a barrier
//!   that writes the tail image). Barriers merge block fragments in block
//!   order, so a run is deterministic. Sums of a tile split across blocks are
//!   added in a different order than in the resident C-order pass, so planned
//!   and resident answers agree to round-off, not bit for bit.
//!
//! Distances are `f32` and band limits are compared in `f32`, as the method
//! defines them (numpy compares a float32 array with a Python float in
//! float32). Profiles accumulate `f32` values in `f64`.

use ndarray::{ArrayView3, ArrayViewMut3};

use crate::assemble::{Phase, PlanBuilder};
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::fragment::{
    BlockOutput, BlockView, Coverage, FragmentInput, FragmentOp, FragmentOutput, PhaseView,
    SeamFold, SidecarSize, SourceBlocks,
};
use crate::op::SourceInput;
use crate::sidecar::Lifecycle;
use crate::voxels::Voxels;

// ------------------------------------------------------------------ lattice

/// A tile lattice anchored at the volume origin: tile `k` of an axis covers
/// voxels `k * tile .. (k + 1) * tile`; the last tile may be partial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileLattice {
    pub tile: [usize; 3],
    pub counts: [usize; 3],
}

impl TileLattice {
    pub fn new(volume: [usize; 3], tile: [usize; 3]) -> Result<Self> {
        if tile.contains(&0) {
            return Err(Error::invalid("a tile lattice needs a positive tile edge"));
        }
        Ok(Self {
            tile,
            counts: [0, 1, 2].map(|a| volume[a].div_ceil(tile[a])),
        })
    }

    /// Tiles of `tile_mm` at a voxel pitch in micrometres (z, y, x):
    /// `max(2, round(tile_mm * 1000 / pitch))` voxels per axis, rounding half to even (Python's `round`).
    pub fn from_pitch(volume: [usize; 3], pitch_um: [f64; 3], tile_mm: f64) -> Result<Self> {
        let tile = pitch_um.map(|s| ((tile_mm * 1000.0 / s).round_ties_even() as usize).max(2));
        Self::new(volume, tile)
    }

    pub fn len(&self) -> usize {
        self.counts[0] * self.counts[1] * self.counts[2]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn index_of(&self, at: [usize; 3]) -> usize {
        let k = [
            at[0] / self.tile[0],
            at[1] / self.tile[1],
            at[2] / self.tile[2],
        ];
        (k[0] * self.counts[1] + k[1]) * self.counts[2] + k[2]
    }

    #[inline]
    pub fn coords(&self, k: usize) -> [usize; 3] {
        let (kz, rem) = (
            k / (self.counts[1] * self.counts[2]),
            k % (self.counts[1] * self.counts[2]),
        );
        [kz, rem / self.counts[2], rem % self.counts[2]]
    }
}

// ------------------------------------------------------------------ bins

/// Which voxels a profile takes, by their signed distance (`f32`, limit
/// compared in `f32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Band {
    /// `|d| <= limit`: across the edge.
    Across { limit: f64 },
    /// `0 < d <= limit`: outside only.
    Outside { limit: f64 },
}

impl Band {
    #[inline]
    pub fn takes(self, d: f32) -> bool {
        match self {
            Band::Across { limit } => d.abs() <= limit as f32,
            Band::Outside { limit } => d > 0.0 && d <= limit as f32,
        }
    }
}

/// Distance bins by their left edges, `numpy.digitize(d, edges) - 1`; `clip`
/// clamps to the first / last bin (the edge profile), otherwise a distance
/// left of the first edge or at / past the last edge + 1 is not binned.
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceBins {
    pub edges: Vec<f64>,
    pub clip: bool,
}

impl DistanceBins {
    /// `numpy.arange(-limit, limit + 1e-9, step)`, clipped: the edge profile.
    pub fn across(limit: f64, step: f64) -> Result<Self> {
        if !(step > 0.0 && limit > 0.0) {
            return Err(Error::invalid(
                "edge profile bins need a positive limit and step",
            ));
        }
        let (start, stop) = (-limit, limit + 1e-9);
        let n = ((stop - start) / step).ceil() as usize;
        // numpy's float arange: a[0] = start, a[1] = start + step, then start + i * (a[1] - a[0])
        let delta = (start + step) - start;
        let edges = (0..n)
            .map(|i| {
                if i == 0 {
                    start
                } else if i == 1 {
                    start + step
                } else {
                    start + i as f64 * delta
                }
            })
            .collect();
        Ok(Self { edges, clip: true })
    }

    /// `numpy.linspace(0, limit, n)`: the tail profile.
    pub fn outside(limit: f64, n: usize) -> Result<Self> {
        if !(limit > 0.0 && n >= 2) {
            return Err(Error::invalid(
                "tail bins need a positive limit and two edges",
            ));
        }
        let step = limit / (n - 1) as f64;
        let mut edges: Vec<f64> = (0..n).map(|i| i as f64 * step + 0.0).collect();
        edges[n - 1] = limit;
        Ok(Self { edges, clip: false })
    }

    pub fn len(&self) -> usize {
        self.edges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    #[inline]
    pub fn index(&self, d: f32) -> Option<usize> {
        let d = d as f64;
        let i = self.edges.partition_point(|&e| e <= d) as isize - 1;
        let n = self.edges.len() as isize;
        if self.clip {
            Some(i.clamp(0, n - 1) as usize)
        } else if i < 0 || i >= n {
            None
        } else {
            Some(i as usize)
        }
    }
}

// ------------------------------------------------------------------ profiles

/// Per tile and bin: the sum (f64) and count of the values taken.
#[derive(Debug, Clone, PartialEq)]
pub struct TileProfiles {
    pub bins: usize,
    pub sum: Vec<f64>,
    pub count: Vec<u64>,
}

const PROFILE_MAGIC: &[u8; 8] = b"BFHALOP1";

impl TileProfiles {
    pub fn new(tiles: usize, bins: usize) -> Self {
        Self {
            bins,
            sum: vec![0.0; tiles * bins],
            count: vec![0; tiles * bins],
        }
    }

    pub fn tiles(&self) -> usize {
        self.sum.len() / self.bins.max(1)
    }

    pub fn tile_total(&self, k: usize) -> u64 {
        self.count[k * self.bins..(k + 1) * self.bins].iter().sum()
    }

    /// Add another set (same lattice and bins).
    pub fn merge(&mut self, other: &TileProfiles) -> Result<()> {
        if other.bins != self.bins || other.sum.len() != self.sum.len() {
            return Err(Error::invalid(
                "halo profiles: fragments disagree on lattice or bins",
            ));
        }
        for (a, b) in self.sum.iter_mut().zip(&other.sum) {
            *a += b;
        }
        for (a, b) in self.count.iter_mut().zip(&other.count) {
            *a += b;
        }
        Ok(())
    }

    /// Sparse encoding: only tiles with a value.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = PROFILE_MAGIC.to_vec();
        out.extend((self.tiles() as u64).to_le_bytes());
        out.extend((self.bins as u64).to_le_bytes());
        for k in 0..self.tiles() {
            if self.tile_total(k) == 0 {
                continue;
            }
            out.extend((k as u64).to_le_bytes());
            for b in 0..self.bins {
                out.extend(self.sum[k * self.bins + b].to_le_bytes());
                out.extend(self.count[k * self.bins + b].to_le_bytes());
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let bad = || Error::invalid("halo profiles: malformed fragment");
        if bytes.len() < 24 || &bytes[..8] != PROFILE_MAGIC {
            return Err(bad());
        }
        let u = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let (tiles, bins) = (u(8) as usize, u(16) as usize);
        let mut p = TileProfiles::new(tiles, bins);
        let rec = 8 + 16 * bins;
        if (bytes.len() - 24) % rec != 0 {
            return Err(bad());
        }
        for r in 0..(bytes.len() - 24) / rec {
            let o = 24 + r * rec;
            let k = u(o) as usize;
            if k >= tiles {
                return Err(bad());
            }
            for b in 0..bins {
                p.sum[k * bins + b] =
                    f64::from_le_bytes(bytes[o + 8 + 16 * b..o + 16 + 16 * b].try_into().unwrap());
                p.count[k * bins + b] = u(o + 16 + 16 * b);
            }
        }
        Ok(p)
    }
}

/// Accumulate the profiles of a region whose first voxel sits at `origin` of
/// the volume, in C order. `offset` is subtracted from each value in `f32`
/// (the tail's far background).
pub fn accumulate_profiles(
    values: ArrayView3<'_, f32>,
    distance: ArrayView3<'_, f32>,
    origin: [usize; 3],
    lattice: &TileLattice,
    bins: &DistanceBins,
    band: Band,
    offset: f32,
    profiles: &mut TileProfiles,
) -> Result<()> {
    if values.shape() != distance.shape() {
        return Err(Error::invalid(
            "halo profiles: values and distances differ in shape",
        ));
    }
    let nb = bins.len();
    for ((z, y, x), &v) in values.indexed_iter() {
        let d = distance[[z, y, x]];
        if !band.takes(d) {
            continue;
        }
        if let Some(b) = bins.index(d) {
            let k = lattice.index_of([origin[0] + z, origin[1] + y, origin[2] + x]);
            profiles.sum[k * nb + b] += (v - offset) as f64;
            profiles.count[k * nb + b] += 1;
        }
    }
    Ok(())
}

/// The profiles of a whole volume.
pub fn tile_profiles(
    values: ArrayView3<'_, f32>,
    distance: ArrayView3<'_, f32>,
    lattice: &TileLattice,
    bins: &DistanceBins,
    band: Band,
    offset: f32,
) -> Result<TileProfiles> {
    let mut p = TileProfiles::new(lattice.len(), bins.len());
    accumulate_profiles(
        values,
        distance,
        [0, 0, 0],
        lattice,
        bins,
        band,
        offset,
        &mut p,
    )?;
    Ok(p)
}

// ------------------------------------------------------------------ 1-D helpers (numpy / scipy definitions)

/// `scipy.ndimage.uniform_filter1d(p, 3, mode="nearest")`: scipy's running
/// sum (the first window summed, then `+= (in[j + 2] - in[j - 1]) / 3`).
fn uniform3_nearest(p: &[f64]) -> Vec<f64> {
    let n = p.len();
    let ext = |i: isize| p[i.clamp(0, n as isize - 1) as usize];
    let mut out = Vec::with_capacity(n);
    let mut tmp = ext(-1) + ext(0) + ext(1);
    tmp /= 3.0;
    out.push(tmp);
    for j in 1..n as isize {
        tmp += (ext(j + 1) - ext(j - 2)) / 3.0;
        out.push(tmp);
    }
    out
}

/// `numpy.gradient(f, x)` (edge_order 1), with numpy's shortcut to the
/// scalar spacing when every step of `x` is equal.
fn gradient(f: &[f64], x: &[f64]) -> Vec<f64> {
    let n = f.len();
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let mut g = vec![0.0; n];
    if dx.iter().all(|&d| d == dx[0]) {
        let h = dx[0];
        for i in 1..n - 1 {
            g[i] = (f[i + 1] - f[i - 1]) / (2.0 * h);
        }
        g[0] = (f[1] - f[0]) / h;
        g[n - 1] = (f[n - 1] - f[n - 2]) / h;
    } else {
        for i in 1..n - 1 {
            let (d1, d2) = (dx[i - 1], dx[i]);
            let a = -(d2) / (d1 * (d1 + d2));
            let b = (d2 - d1) / (d1 * d2);
            let c = d1 / (d2 * (d1 + d2));
            g[i] = a * f[i - 1] + b * f[i] + c * f[i + 1];
        }
        g[0] = (f[1] - f[0]) / dx[0];
        g[n - 1] = (f[n - 1] - f[n - 2]) / dx[n - 2];
    }
    g
}

// ------------------------------------------------------------------ edge levels

/// Edge-level parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeParams {
    /// The reference level contrast is measured against (the tissue median).
    pub reference: f64,
    /// Slope (per mm, relative to `reference`) at which a tile has full weight.
    pub min_contrast: f64,
    /// Gaussian spread of the tile values, in tiles per axis.
    pub spread_tiles: [f64; 3],
}

/// One tile's edge level and weight, `None` when the tile has too few voxels
/// (`<= 20`), fewer than six bins with `>= 3` voxels, or no descent.
pub fn edge_level(
    sum: &[f64],
    count: &[u64],
    bins: &DistanceBins,
    step: f64,
    p: &EdgeParams,
) -> Option<(f64, f64)> {
    if count.iter().sum::<u64>() <= 20 {
        return None;
    }
    let ok: Vec<usize> = (0..count.len()).filter(|&b| count[b] >= 3).collect();
    if ok.len() < 6 {
        return None;
    }
    let x: Vec<f64> = ok.iter().map(|&b| bins.edges[b] + step / 2.0).collect();
    let prof: Vec<f64> = ok
        .iter()
        .map(|&b| sum[b] / count[b].max(1) as f64)
        .collect();
    let pr = uniform3_nearest(&prof);
    let g: Vec<f64> = gradient(&pr, &x).iter().map(|v| -v).collect();
    let j = (0..g.len()).fold(0, |bj, i| if g[i] > g[bj] { i } else { bj });
    let contrast = g[j] / p.reference.max(1e-6);
    if contrast <= 0.0 || contrast.is_nan() {
        return None;
    }
    Some((pr[j], (contrast / p.min_contrast).min(1.0).powi(2)))
}

/// Statistics of an edge-level pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EdgeStats {
    pub tiles: usize,
    pub weak_tiles: usize,
}

/// The smooth edge-level field of a set of profiles (`None` when no tile has a
/// level).
pub fn edge_level_field(
    profiles: &TileProfiles,
    lattice: &TileLattice,
    bins: &DistanceBins,
    step: f64,
    p: &EdgeParams,
) -> (Option<TileField>, EdgeStats) {
    let nb = profiles.bins;
    let mut entries = Vec::new();
    let mut st = EdgeStats::default();
    for k in 0..lattice.len() {
        if let Some((v, w)) = edge_level(
            &profiles.sum[k * nb..(k + 1) * nb],
            &profiles.count[k * nb..(k + 1) * nb],
            bins,
            step,
            p,
        ) {
            st.tiles += 1;
            st.weak_tiles += usize::from(w < 1.0);
            entries.push((k, v, w));
        }
    }
    (TileField::smooth(lattice, &entries, p.spread_tiles), st)
}

// ------------------------------------------------------------------ tails

/// Tail-fit parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TailParams {
    pub lambda_min_mm: f64,
    pub lambda_max_mm: f64,
    pub r2_min: f64,
    /// Largest share of a tile's voxels the subtraction may push below `-A / 4`.
    pub negative_max: f64,
    /// Fewest voxels a tile needs to be fitted (fewer: not counted at all).
    pub min_voxels: u64,
    pub spread_tiles: [f64; 3],
}

/// `A exp(-d / lambda)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TailFit {
    pub amplitude: f64,
    pub lambda_mm: f64,
}

/// Why a tile's tail was not kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TailReject {
    TooFewPositiveBins,
    LambdaOutOfRange,
    PoorFit,
    NegativeBand,
}

impl TailReject {
    pub fn reason(self) -> &'static str {
        match self {
            TailReject::TooFewPositiveBins => "too few positive bins",
            TailReject::LambdaOutOfRange => "lambda out of range",
            TailReject::PoorFit => "poor fit",
            TailReject::NegativeBand => "negative band",
        }
    }
}

/// One tile's tail fit before the negative-band test.
pub fn fit_tail(
    sum: &[f64],
    count: &[u64],
    bins: &DistanceBins,
    p: &TailParams,
) -> std::result::Result<TailFit, TailReject> {
    let half = (bins.edges[1] - bins.edges[0]) / 2.0;
    let mut xs = Vec::new();
    let mut ms = Vec::new();
    for b in 0..count.len() {
        let mean = sum[b] / count[b].max(1) as f64;
        if count[b] >= 3 && mean > 0.5 {
            xs.push(bins.edges[b] + half);
            ms.push(mean);
        }
    }
    if xs.len() < 4 {
        return Err(TailReject::TooFewPositiveBins);
    }
    let ly: Vec<f64> = ms.iter().map(|m| m.ln()).collect();
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ly.iter().sum::<f64>() / n);
    let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    let sxy: f64 = xs.iter().zip(&ly).map(|(x, y)| (x - mx) * (y - my)).sum();
    let slope = sxy / sxx;
    let icpt = my - slope * mx;
    let lam = if slope < 0.0 {
        -1.0 / slope
    } else {
        f64::INFINITY
    };
    let a = icpt.exp();
    let pred: Vec<f64> = xs
        .iter()
        .map(|x| {
            if lam.is_finite() {
                a * (-x / lam).exp()
            } else {
                a
            }
        })
        .collect();
    let ss: f64 = ms.iter().zip(&pred).map(|(m, q)| (m - q) * (m - q)).sum();
    let mm = ms.iter().sum::<f64>() / n;
    let stt: f64 = ms.iter().map(|m| (m - mm) * (m - mm)).sum::<f64>() + 1e-9;
    let r2 = 1.0 - ss / stt;
    if !(p.lambda_min_mm <= lam && lam <= p.lambda_max_mm) {
        return Err(TailReject::LambdaOutOfRange);
    }
    if r2 < p.r2_min {
        return Err(TailReject::PoorFit);
    }
    Ok(TailFit {
        amplitude: a,
        lambda_mm: lam,
    })
}

/// Candidate fits of every tile with at least `min_voxels` voxels, by tile.
pub fn tail_candidates(
    profiles: &TileProfiles,
    bins: &DistanceBins,
    p: &TailParams,
) -> Vec<(usize, std::result::Result<TailFit, TailReject>)> {
    let nb = profiles.bins;
    (0..profiles.tiles())
        .filter(|&k| profiles.tile_total(k) >= p.min_voxels)
        .map(|k| {
            (
                k,
                fit_tail(
                    &profiles.sum[k * nb..(k + 1) * nb],
                    &profiles.count[k * nb..(k + 1) * nb],
                    bins,
                    p,
                ),
            )
        })
        .collect()
}

/// Per candidate tile (dense over the lattice): voxels in the band, and those
/// whose residual `(v - offset) - A exp(-d / lambda)` is below `-A / 4`.
pub fn negative_band_counts(
    values: ArrayView3<'_, f32>,
    distance: ArrayView3<'_, f32>,
    origin: [usize; 3],
    lattice: &TileLattice,
    fits: &[Option<TailFit>],
    band: Band,
    offset: f32,
    counts: &mut [(u64, u64)],
) {
    for ((z, y, x), &v) in values.indexed_iter() {
        let d = distance[[z, y, x]];
        if !band.takes(d) {
            continue;
        }
        let k = lattice.index_of([origin[0] + z, origin[1] + y, origin[2] + x]);
        if let Some(f) = fits[k] {
            let resid = (v - offset) as f64 - f.amplitude * (-(d as f64) / f.lambda_mm).exp();
            counts[k].0 += 1;
            counts[k].1 += u64::from(resid < -0.25 * f.amplitude);
        }
    }
}

/// Statistics of a tail pass.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TailStats {
    pub kept: usize,
    pub rejected: usize,
    pub reasons: Vec<(TailReject, usize)>,
    pub amplitude_median: f64,
    pub lambda_median_mm: f64,
}

/// Kept fits after the negative-band test, their amplitude and lambda fields
/// (`None` when no tile is kept), and the statistics.
pub fn tail_fields(
    lattice: &TileLattice,
    candidates: &[(usize, std::result::Result<TailFit, TailReject>)],
    negatives: &[(u64, u64)],
    p: &TailParams,
) -> (Option<(TileField, TileField)>, TailStats) {
    let mut st = TailStats::default();
    let mut reasons = std::collections::BTreeMap::new();
    let (mut ae, mut le) = (Vec::new(), Vec::new());
    for &(k, r) in candidates {
        let r = r.and_then(|f| {
            let (n, neg) = negatives[k];
            if n > 0 && neg as f64 / n as f64 > p.negative_max {
                Err(TailReject::NegativeBand)
            } else {
                Ok(f)
            }
        });
        match r {
            Ok(f) => {
                st.kept += 1;
                ae.push((k, f.amplitude, 1.0));
                le.push((k, f.lambda_mm, 1.0));
            }
            Err(why) => {
                st.rejected += 1;
                *reasons.entry(why).or_insert(0usize) += 1;
            }
        }
    }
    st.reasons = reasons.into_iter().collect();
    if st.kept == 0 {
        return (None, st);
    }
    st.amplitude_median = median(ae.iter().map(|e| e.1).collect());
    st.lambda_median_mm = median(le.iter().map(|e| e.1).collect());
    let a = TileField::smooth(lattice, &ae, p.spread_tiles);
    let l = TileField::smooth(lattice, &le, p.spread_tiles);
    (a.zip(l), st)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// Write `w * A(x) * exp(-|d| / max(lambda(x), 1e-3))` in `f32` for a region at
/// `origin`, where `w` is 1 outside the edge (`d > 0`) and `inside_weight`
/// inside.
pub fn tail_into(
    distance: ArrayView3<'_, f32>,
    amplitude: &TileField,
    lambda: &TileField,
    inside_weight: f32,
    origin: [usize; 3],
    mut out: ArrayViewMut3<'_, f32>,
) {
    for ((z, y, x), o) in out.indexed_iter_mut() {
        let at = [origin[0] + z, origin[1] + y, origin[2] + x];
        let d = distance[[z, y, x]];
        let w = if d > 0.0 { 1.0f32 } else { inside_weight };
        let a = amplitude.at(at) as f32;
        let l = (lambda.at(at) as f32).max(1e-3);
        *o = w * a * (-d.abs() / l).exp();
    }
}

// ------------------------------------------------------------------ fields

/// Tile values spread to a smooth, hole-free field on the tile lattice, read
/// at voxel resolution by [`Self::at`].
#[derive(Debug, Clone, PartialEq)]
pub struct TileField {
    pub lattice: TileLattice,
    pub values: Vec<f64>,
}

const FIELD_MAGIC: &[u8; 8] = b"BFHALOF1";

impl TileField {
    /// `(tile, value, weight)` entries -> normalised Gaussian on the lattice,
    /// holes from the nearest valid tile (Euclidean in tile units; ties to the
    /// lowest tile index). `None` when no entry has weight.
    pub fn smooth(
        lattice: &TileLattice,
        entries: &[(usize, f64, f64)],
        sigma: [f64; 3],
    ) -> Option<TileField> {
        let n = lattice.len();
        let mut num = vec![0.0; n];
        let mut den = vec![0.0; n];
        for &(k, v, w) in entries {
            if w > 0.0 && v.is_finite() {
                num[k] += v * w;
                den[k] += w;
            }
        }
        let c = lattice.counts;
        gaussian_nearest(&mut num, c, sigma);
        gaussian_nearest(&mut den, c, sigma);
        let dmax = den
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(1e-12);
        let ok: Vec<bool> = den.iter().map(|&d| d > 1e-6 * dmax).collect();
        if !ok.iter().any(|&o| o) {
            return None;
        }
        let f: Vec<f64> = (0..n)
            .map(|k| if ok[k] { num[k] / den[k] } else { f64::NAN })
            .collect();
        let valid: Vec<usize> = (0..n).filter(|&k| ok[k]).collect();
        let values = (0..n)
            .map(|k| {
                if ok[k] {
                    return f[k];
                }
                let a = lattice.coords(k);
                let mut best = (u64::MAX, usize::MAX);
                for &j in &valid {
                    let b = lattice.coords(j);
                    let d2: u64 = (0..3)
                        .map(|i| (a[i] as i64 - b[i] as i64).pow(2) as u64)
                        .sum();
                    if d2 < best.0 {
                        best = (d2, j);
                    }
                }
                f[best.1]
            })
            .collect();
        Some(TileField {
            lattice: *lattice,
            values,
        })
    }

    /// The field at voxel `at`: trilinear between tile centres, which sit at
    /// voxel `(k + 0.5) * tile - 0.5`; clamped past the first / last centre.
    pub fn at(&self, at: [usize; 3]) -> f64 {
        let c = self.lattice.counts;
        let mut lo = [0usize; 3];
        let mut t = [0.0f64; 3];
        for a in 0..3 {
            let u = (at[a] as f64 + 0.5) / self.lattice.tile[a] as f64 - 0.5;
            let u = u.clamp(0.0, (c[a] - 1) as f64);
            let f = u.floor();
            lo[a] = (f as usize).min(c[a] - 1);
            t[a] = u - f;
        }
        let v = |z: usize, y: usize, x: usize| {
            self.values[(z.min(c[0] - 1) * c[1] + y.min(c[1] - 1)) * c[2] + x.min(c[2] - 1)]
        };
        let mut s = 0.0;
        for dz in 0..2 {
            let wz = if dz == 0 { 1.0 - t[0] } else { t[0] };
            if wz == 0.0 {
                continue;
            }
            for dy in 0..2 {
                let wy = if dy == 0 { 1.0 - t[1] } else { t[1] };
                if wy == 0.0 {
                    continue;
                }
                for dx in 0..2 {
                    let wx = if dx == 0 { 1.0 - t[2] } else { t[2] };
                    if wx == 0.0 {
                        continue;
                    }
                    s += wz * wy * wx * v(lo[0] + dz, lo[1] + dy, lo[2] + dx);
                }
            }
        }
        s
    }

    /// The field over a region at `origin`, in `f32`.
    pub fn sample_into(&self, origin: [usize; 3], mut out: ArrayViewMut3<'_, f32>) {
        for ((z, y, x), o) in out.indexed_iter_mut() {
            *o = self.at([origin[0] + z, origin[1] + y, origin[2] + x]) as f32;
        }
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend(FIELD_MAGIC);
        for a in 0..3 {
            out.extend((self.lattice.tile[a] as u64).to_le_bytes());
            out.extend((self.lattice.counts[a] as u64).to_le_bytes());
        }
        for v in &self.values {
            out.extend(v.to_le_bytes());
        }
    }

    fn decode_from(bytes: &[u8]) -> Result<(TileField, usize)> {
        let bad = || Error::invalid("halo field: malformed reduce result");
        if bytes.len() < 56 || &bytes[..8] != FIELD_MAGIC {
            return Err(bad());
        }
        let u = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()) as usize;
        let lattice = TileLattice {
            tile: [u(8), u(24), u(40)],
            counts: [u(16), u(32), u(48)],
        };
        let n = lattice.len();
        let end = 56 + 8 * n;
        if bytes.len() < end {
            return Err(bad());
        }
        let values = (0..n)
            .map(|k| f64::from_le_bytes(bytes[56 + 8 * k..64 + 8 * k].try_into().unwrap()))
            .collect();
        Ok((TileField { lattice, values }, end))
    }
}

/// scipy's `gaussian_filter(mode="nearest", truncate=4)` on a small dense
/// array, axes in order: radius `int(4 sigma + 0.5)`, weights normalised, a
/// symmetric kernel summed as `w0 x0 + sum_j wj (x-j + xj)`.
fn gaussian_nearest(a: &mut [f64], c: [usize; 3], sigma: [f64; 3]) {
    for axis in 0..3 {
        let s = sigma[axis];
        let r = (4.0 * s + 0.5) as usize;
        if s <= 0.0 || r == 0 {
            continue;
        }
        let mut w: Vec<f64> = (0..=r)
            .map(|j| (-0.5 * (j * j) as f64 / (s * s)).exp())
            .collect();
        let tot = w[0] + 2.0 * w[1..].iter().sum::<f64>();
        for v in &mut w {
            *v /= tot;
        }
        let stride = [c[1] * c[2], c[2], 1][axis];
        let len = c[axis];
        let mut line = vec![0.0; len];
        let outer: Vec<usize> = (0..c[0] * c[1] * c[2])
            .filter(|&i| (i / stride) % len == 0)
            .collect();
        for base in outer {
            for (i, l) in line.iter_mut().enumerate() {
                *l = a[base + i * stride];
            }
            let ext = |i: isize| line[i.clamp(0, len as isize - 1) as usize];
            for i in 0..len {
                let mut t = ext(i as isize) * w[0];
                for (j, wj) in w.iter().enumerate().skip(1) {
                    t += (ext(i as isize - j as isize) + ext(i as isize + j as isize)) * wj;
                }
                a[base + i * stride] = t;
            }
        }
    }
}

// ------------------------------------------------------------------ planned shells

/// Phase op: per block, the profiles of its core voxels as one fragment.
#[derive(Debug, Clone, PartialEq)]
pub struct TileProfileOp {
    name: &'static str,
    stream: String,
    values: usize,
    distance: usize,
    lattice: TileLattice,
    bins: DistanceBins,
    band: Band,
    offset: f32,
}

impl TileProfileOp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &'static str,
        stream: impl Into<String>,
        values: usize,
        distance: usize,
        lattice: TileLattice,
        bins: DistanceBins,
        band: Band,
        offset: f32,
    ) -> Self {
        Self {
            name,
            stream: stream.into(),
            values,
            distance,
            lattice,
            bins,
            band,
            offset,
        }
    }
}

fn f32_view(buf: &Voxels) -> Result<ndarray::Array3<f32>> {
    Ok(match buf {
        Voxels::F32(a) => a.clone(),
        other => other.widened().mapv(|v| v as f32),
    })
}

impl FragmentOp for TileProfileOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn outputs(&self) -> Vec<FragmentOutput> {
        vec![
            FragmentOutput::new(&self.stream, Lifecycle::DeleteOnExit, Coverage::EveryBlock).sized(
                SidecarSize::fixed(
                    24 + (self.lattice.len() as u64) * (8 + 16 * self.bins.len() as u64),
                ),
            ),
        ]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![
            SourceInput::voxelwise(self.values).holding(Dtype::F32),
            SourceInput::voxelwise(self.distance).holding(Dtype::F32),
        ]
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "halo profiles read their images through `apply_with`",
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let v = f32_view(sources.get(self.values)?.as_array()?)?;
        let d = f32_view(sources.get(self.distance)?.as_array()?)?;
        let origin = [at.core.start[0], at.core.start[1], at.core.start[2]];
        let mut p = TileProfiles::new(self.lattice.len(), self.bins.len());
        accumulate_profiles(
            v.view(),
            d.view(),
            origin,
            &self.lattice,
            &self.bins,
            self.band,
            self.offset,
            &mut p,
        )?;
        Ok(BlockOutput::fragment(&self.stream, p.encode()))
    }
}

/// Merge every profile fragment of `stream`, in block order (so a reduce is
/// the same however the blocks are walked).
fn merged_profiles(
    at: &PhaseView<'_>,
    stream: &str,
    tiles: usize,
    bins: usize,
) -> Result<TileProfiles> {
    let mut parts: Vec<([usize; 3], TileProfiles)> = Vec::new();
    at.stream_fragments(stream, &mut |key, bytes| {
        parts.push((key.block, TileProfiles::decode(bytes)?));
        Ok(())
    })?;
    parts.sort_by_key(|p| p.0);
    let mut total = TileProfiles::new(tiles, bins);
    for (_, p) in &parts {
        total.merge(p)?;
    }
    Ok(total)
}

/// Barrier: merges the profiles, computes the edge-level field, and writes it
/// (f32) for every block. A level-free volume is refused.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeLevelFieldOp {
    name: &'static str,
    stream: String,
    profiles_phase: usize,
    lattice: TileLattice,
    bins: DistanceBins,
    step: f64,
    params: EdgeParams,
}

impl FragmentOp for EdgeLevelFieldOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::F32
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(&self.stream, self.profiles_phase)]
    }

    fn barrier(&self) -> bool {
        true
    }

    fn gathers(&self) -> bool {
        false
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let p = merged_profiles(at, &self.stream, self.lattice.len(), self.bins.len())?;
        let (field, _) = edge_level_field(&p, &self.lattice, &self.bins, self.step, &self.params);
        let field = field.ok_or_else(|| Error::invalid("edge levels: no tile has an edge"))?;
        let mut out = Vec::new();
        field.encode_into(&mut out);
        Ok(out)
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn apply(&self, at: &BlockView<'_>) -> Result<BlockOutput> {
        let (field, _) = TileField::decode_from(at.reduced)?;
        let mut buffer = at.output_buffer(0.0)?;
        let origin = [at.core.start[0], at.core.start[1], at.core.start[2]];
        if let Some(Voxels::F32(out)) = buffer.as_array_mut() {
            field.sample_into(origin, out.view_mut());
        }
        Ok(BlockOutput::nothing().with_pixels(buffer))
    }
}

/// Barrier: merges the profiles, fits candidate tails; each block then counts
/// its negative-band voxels per candidate tile.
#[derive(Debug, Clone, PartialEq)]
pub struct TailCandidatesOp {
    name: &'static str,
    profiles: String,
    profiles_phase: usize,
    negatives: String,
    values: usize,
    distance: usize,
    lattice: TileLattice,
    bins: DistanceBins,
    band: Band,
    offset: f32,
    params: TailParams,
}

const FITS_MAGIC: &[u8; 8] = b"BFHALOC1";
const NEG_MAGIC: &[u8; 8] = b"BFHALON1";

fn encode_fits(fits: &[Option<TailFit>]) -> Vec<u8> {
    let mut out = FITS_MAGIC.to_vec();
    out.extend((fits.len() as u64).to_le_bytes());
    for (k, f) in fits.iter().enumerate() {
        if let Some(f) = f {
            out.extend((k as u64).to_le_bytes());
            out.extend(f.amplitude.to_le_bytes());
            out.extend(f.lambda_mm.to_le_bytes());
        }
    }
    out
}

fn decode_fits(bytes: &[u8]) -> Result<Vec<Option<TailFit>>> {
    let bad = || Error::invalid("halo tail: malformed candidate fits");
    if bytes.len() < 16 || &bytes[..8] != FITS_MAGIC || (bytes.len() - 16) % 24 != 0 {
        return Err(bad());
    }
    let f = |o: usize| f64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
    let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut fits = vec![None; n];
    for r in 0..(bytes.len() - 16) / 24 {
        let o = 16 + 24 * r;
        let k = u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap()) as usize;
        *fits.get_mut(k).ok_or_else(bad)? = Some(TailFit {
            amplitude: f(o + 8),
            lambda_mm: f(o + 16),
        });
    }
    Ok(fits)
}

impl FragmentOp for TailCandidatesOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![FragmentInput::own(&self.profiles, self.profiles_phase)]
    }

    fn outputs(&self) -> Vec<FragmentOutput> {
        vec![FragmentOutput::new(
            &self.negatives,
            Lifecycle::DeleteOnExit,
            Coverage::EveryBlock,
        )
        .sized(SidecarSize::fixed(16 + 24 * self.lattice.len() as u64))]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![
            SourceInput::voxelwise(self.values).holding(Dtype::F32),
            SourceInput::voxelwise(self.distance).holding(Dtype::F32),
        ]
    }

    fn barrier(&self) -> bool {
        true
    }

    fn gathers(&self) -> bool {
        false
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let p = merged_profiles(at, &self.profiles, self.lattice.len(), self.bins.len())?;
        let mut fits = vec![None; self.lattice.len()];
        for (k, r) in tail_candidates(&p, &self.bins, &self.params) {
            fits[k] = r.ok();
        }
        Ok(encode_fits(&fits))
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::PerBlock)
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "halo tail candidates read their images through `apply_with`",
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let fits = decode_fits(at.reduced)?;
        let v = f32_view(sources.get(self.values)?.as_array()?)?;
        let d = f32_view(sources.get(self.distance)?.as_array()?)?;
        let origin = [at.core.start[0], at.core.start[1], at.core.start[2]];
        let mut counts = vec![(0u64, 0u64); self.lattice.len()];
        negative_band_counts(
            v.view(),
            d.view(),
            origin,
            &self.lattice,
            &fits,
            self.band,
            self.offset,
            &mut counts,
        );
        let mut out = NEG_MAGIC.to_vec();
        out.extend((counts.len() as u64).to_le_bytes());
        for (k, &(n, neg)) in counts.iter().enumerate() {
            if n > 0 {
                out.extend((k as u64).to_le_bytes());
                out.extend(n.to_le_bytes());
                out.extend(neg.to_le_bytes());
            }
        }
        Ok(BlockOutput::fragment(&self.negatives, out))
    }
}

/// Barrier: kept fits from the profiles and the negative-band counts; writes
/// the tail image (f32) for every block (zero where no tile was kept).
#[derive(Debug, Clone, PartialEq)]
pub struct TailFieldOp {
    name: &'static str,
    profiles: String,
    profiles_phase: usize,
    negatives: String,
    negatives_phase: usize,
    distance: usize,
    lattice: TileLattice,
    bins: DistanceBins,
    inside_weight: f32,
    params: TailParams,
}

impl FragmentOp for TailFieldOp {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reach(&self, _axis: usize, _volume_len: usize) -> usize {
        0
    }

    fn writes_pixels(&self) -> bool {
        true
    }

    fn produces(&self, _input: Dtype) -> Dtype {
        Dtype::F32
    }

    fn inputs(&self) -> Vec<FragmentInput> {
        vec![
            FragmentInput::own(&self.profiles, self.profiles_phase),
            FragmentInput::own(&self.negatives, self.negatives_phase),
        ]
    }

    fn source_inputs(&self, _volume: [usize; 3]) -> Vec<SourceInput> {
        vec![SourceInput::voxelwise(self.distance).holding(Dtype::F32)]
    }

    fn barrier(&self) -> bool {
        true
    }

    fn gathers(&self) -> bool {
        false
    }

    fn reduce(&self, at: &PhaseView<'_>) -> Result<Vec<u8>> {
        let p = merged_profiles(at, &self.profiles, self.lattice.len(), self.bins.len())?;
        let cands = tail_candidates(&p, &self.bins, &self.params);
        let mut neg = vec![(0u64, 0u64); self.lattice.len()];
        at.stream_fragments(&self.negatives, &mut |_key, bytes| {
            if bytes.len() < 16 || &bytes[..8] != NEG_MAGIC || (bytes.len() - 16) % 24 != 0 {
                return Err(Error::invalid("halo tail: malformed negative-band counts"));
            }
            let u = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
            for r in 0..(bytes.len() - 16) / 24 {
                let o = 16 + 24 * r;
                let k = u(o) as usize;
                let e = neg
                    .get_mut(k)
                    .ok_or_else(|| Error::invalid("halo tail: tile out of range"))?;
                e.0 += u(o + 8);
                e.1 += u(o + 16);
            }
            Ok(())
        })?;
        let (fields, _) = tail_fields(&self.lattice, &cands, &neg, &self.params);
        let mut out = Vec::new();
        if let Some((a, l)) = fields {
            a.encode_into(&mut out);
            l.encode_into(&mut out);
        }
        Ok(out)
    }

    fn seam_fold(&self) -> Option<SeamFold> {
        Some(SeamFold::Unordered)
    }

    fn apply(&self, _at: &BlockView<'_>) -> Result<BlockOutput> {
        Err(Error::invalid(
            "the halo tail reads its distances through `apply_with`",
        ))
    }

    fn apply_with(&self, at: &BlockView<'_>, sources: SourceBlocks<'_>) -> Result<BlockOutput> {
        let mut buffer = at.output_buffer(0.0)?;
        if !at.reduced.is_empty() {
            let (a, used) = TileField::decode_from(at.reduced)?;
            let (l, _) = TileField::decode_from(&at.reduced[used..])?;
            let d = f32_view(sources.get(self.distance)?.as_array()?)?;
            let origin = [at.core.start[0], at.core.start[1], at.core.start[2]];
            if let Some(Voxels::F32(out)) = buffer.as_array_mut() {
                tail_into(d.view(), &a, &l, self.inside_weight, origin, out.view_mut());
            }
        }
        Ok(BlockOutput::nothing().with_pixels(buffer))
    }
}

/// Edge-level configuration for [`append_edge_level_phases`].
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeLevelPlan {
    pub stream: String,
    pub lattice: TileLattice,
    /// Half-width of the profile (mm) and its bin step (mm).
    pub limit_mm: f64,
    pub step_mm: f64,
    pub params: EdgeParams,
}

/// Two phases: profiles of `values` across the edge given by `distance`
/// (signed, mm, f32), then the edge-level field (f32). Returns the field phase.
pub fn append_edge_level_phases(
    plan: &mut PlanBuilder,
    values: usize,
    distance: usize,
    cfg: &EdgeLevelPlan,
) -> Result<Phase> {
    let bins = DistanceBins::across(cfg.limit_mm, cfg.step_mm)?;
    let prof = plan.fragments(TileProfileOp::new(
        "halo edge profiles",
        cfg.stream.clone(),
        values,
        distance,
        cfg.lattice,
        bins.clone(),
        Band::Across {
            limit: cfg.limit_mm,
        },
        0.0,
    ))?;
    plan.fragments(EdgeLevelFieldOp {
        name: "halo edge level field",
        stream: cfg.stream.clone(),
        profiles_phase: prof.index(),
        lattice: cfg.lattice,
        bins,
        step: cfg.step_mm,
        params: cfg.params,
    })
}

/// Tail configuration for [`append_halo_tail_phases`].
#[derive(Debug, Clone, PartialEq)]
pub struct HaloTailPlan {
    pub stream: String,
    pub lattice: TileLattice,
    /// Outside range of the fit (mm); 12 bins.
    pub limit_mm: f64,
    /// Far background subtracted from the values before the fit.
    pub offset: f32,
    pub inside_weight: f32,
    pub params: TailParams,
}

/// Three phases: profiles outside the edge, candidate fits with per-block
/// negative-band counts, then the tail image (f32). Returns the tail phase.
pub fn append_halo_tail_phases(
    plan: &mut PlanBuilder,
    values: usize,
    distance: usize,
    cfg: &HaloTailPlan,
) -> Result<Phase> {
    let bins = DistanceBins::outside(cfg.limit_mm, 12)?;
    let band = Band::Outside {
        limit: cfg.limit_mm,
    };
    let profiles = format!("{}-profiles", cfg.stream);
    let negatives = format!("{}-negatives", cfg.stream);
    let prof = plan.fragments(TileProfileOp::new(
        "halo tail profiles",
        profiles.clone(),
        values,
        distance,
        cfg.lattice,
        bins.clone(),
        band,
        cfg.offset,
    ))?;
    let cand = plan.fragments(TailCandidatesOp {
        name: "halo tail candidates",
        profiles: profiles.clone(),
        profiles_phase: prof.index(),
        negatives: negatives.clone(),
        values,
        distance,
        lattice: cfg.lattice,
        bins: bins.clone(),
        band,
        offset: cfg.offset,
        params: cfg.params,
    })?;
    plan.fragments(TailFieldOp {
        name: "halo tail field",
        profiles,
        profiles_phase: prof.index(),
        negatives,
        negatives_phase: cand.index(),
        distance,
        lattice: cfg.lattice,
        bins,
        inside_weight: cfg.inside_weight,
        params: cfg.params,
    })
}

/// The resident tail of a whole volume: fits, negative-band test, fields and
/// the tail image. `None` image when no tile is kept.
pub fn halo_tail(
    values: ArrayView3<'_, f32>,
    distance: ArrayView3<'_, f32>,
    lattice: &TileLattice,
    limit_mm: f64,
    offset: f32,
    inside_weight: f32,
    p: &TailParams,
) -> Result<(Option<ndarray::Array3<f32>>, TailStats)> {
    let bins = DistanceBins::outside(limit_mm, 12)?;
    let band = Band::Outside { limit: limit_mm };
    let prof = tile_profiles(values, distance, lattice, &bins, band, offset)?;
    let cands = tail_candidates(&prof, &bins, p);
    let mut fits = vec![None; lattice.len()];
    for &(k, r) in &cands {
        fits[k] = r.ok();
    }
    let mut neg = vec![(0u64, 0u64); lattice.len()];
    negative_band_counts(
        values,
        distance,
        [0, 0, 0],
        lattice,
        &fits,
        band,
        offset,
        &mut neg,
    );
    let (fields, st) = tail_fields(lattice, &cands, &neg, p);
    let Some((a, l)) = fields else {
        return Ok((None, st));
    };
    let mut out = ndarray::Array3::<f32>::zeros(values.raw_dim());
    tail_into(distance, &a, &l, inside_weight, [0, 0, 0], out.view_mut());
    Ok((Some(out), st))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::ArrayEnvironment;
    use crate::geometry::BlockGrid;
    use crate::strategy::{execute_phases, Hints};
    use ndarray::Array3;

    #[test]
    fn numpy_definitions() {
        // numpy.arange(-0.6, 0.6 + 1e-9, 0.084): 15 edges
        let b = DistanceBins::across(0.6, 0.084).unwrap();
        assert_eq!(b.len(), 15);
        assert_eq!(b.edges[0], -0.6);
        // numpy.digitize(-0.7, edges) - 1 = -1, clipped to 0; beyond the last edge -> the last bin
        assert_eq!(b.index(-0.7), Some(0));
        assert_eq!(b.index(0.6), Some(14));
        let t = DistanceBins::outside(0.8, 12).unwrap();
        assert_eq!(t.edges[11], 0.8);
        assert_eq!(t.index(0.8), Some(11));
        assert_eq!(t.index(0.0), Some(0));
        // uniform_filter1d([1, 2, 4, 8], 3, mode="nearest") = [4/3, 7/3, 14/3, 20/3]
        let u = uniform3_nearest(&[1.0, 2.0, 4.0, 8.0]);
        for (a, e) in u.iter().zip([4.0 / 3.0, 7.0 / 3.0, 14.0 / 3.0, 20.0 / 3.0]) {
            assert!((a - e).abs() < 1e-12);
        }
        // numpy.gradient([1, 2, 4, 8], [0, 1, 3, 4]) = [1, 1, 3, 4]
        let g = gradient(&[1.0, 2.0, 4.0, 8.0], &[0.0, 1.0, 3.0, 4.0]);
        for (a, e) in g.iter().zip([1.0, 1.0, 3.0, 4.0]) {
            assert!((a - e).abs() < 1e-12, "{g:?}");
        }
    }

    /// The oracle's fixture: tissue (100) for z < 24 of a 48 x 20 x 20 volume at
    /// 40 um, outside it `A(y) exp(-d / 0.2)` with `A = 15 + 10 y / 20`; `d` is
    /// the signed distance scipy's EDT gives (mm, f32), the values f32 as numpy
    /// computes them (f32 exp).
    fn slab(volume: [usize; 3], pitch_mm: f64) -> (Array3<f32>, Array3<f32>) {
        let d = Array3::from_shape_fn(volume, |(z, _, _)| {
            if z < 24 {
                -(((24 - z) as f64 * pitch_mm).powi(2).sqrt() as f32)
            } else {
                ((z - 23) as f64 * pitch_mm).powi(2).sqrt() as f32
            }
        });
        let v = Array3::from_shape_fn(volume, |(z, y, x)| {
            let dd = d[[z, y, x]];
            if dd < 0.0 {
                100.0
            } else {
                ((15.0 + 10.0 * y as f64 / 20.0) * (-dd / 0.2f32).exp() as f64) as f32
            }
        });
        (v, d)
    }

    fn tail_params() -> TailParams {
        TailParams {
            lambda_min_mm: 0.02,
            lambda_max_mm: 1.0,
            r2_min: 0.5,
            negative_max: 0.05,
            min_voxels: 30,
            spread_tiles: [1.0; 3],
        }
    }

    fn close(got: f64, want: f64, rel: f64) -> bool {
        (got - want).abs() <= rel * want.abs().max(1.0)
    }

    /// `source_canonical.halo_fit` on the fixture (tile_mm 0.48 = 12 voxels,
    /// spread_mm 0.48 = 1 tile): 6 kept, 2 rejected (too few positive bins),
    /// medians and tail values below.
    #[test]
    fn tail_matches_the_oracle() {
        let volume = [48, 20, 20];
        let (v, d) = slab(volume, 0.04);
        let lat = TileLattice::new(volume, [12, 12, 12]).unwrap();
        let (tail, st) =
            halo_tail(v.view(), d.view(), &lat, 0.8, 0.0, 0.0, &tail_params()).unwrap();
        assert_eq!((st.kept, st.rejected), (6, 2), "{st:?}");
        assert_eq!(st.reasons, vec![(TailReject::TooFewPositiveBins, 2)]);
        assert!(
            close(st.amplitude_median, 22.61420240998254, 1e-7),
            "{st:?}"
        );
        assert!(
            close(st.lambda_median_mm, 0.20171985529797273, 1e-7),
            "{st:?}"
        );
        let tail = tail.unwrap();
        for (at, want) in [
            ([24, 0, 0], 16.254291534423828),
            ([25, 7, 3], 13.530118942260742),
            ([30, 19, 19], 5.487034797668457),
            ([40, 10, 10], 0.7213884592056274),
            ([23, 5, 5], 0.0),
        ] {
            assert!(
                close(tail[at] as f64, want, 1e-6),
                "{at:?}: {} vs {want}",
                tail[at]
            );
        }
        let sum: f64 = tail.iter().map(|&t| t as f64).sum();
        assert!(close(sum, 37561.42972052097, 1e-6), "{sum}");
    }

    /// The edge loop of `source_canonical.edge_mask` on the fixture (median
    /// 100, tile_mm 0.64 = 16 voxels, spread 1 tile, step 0.04 mm): 8 tiles,
    /// field values below.
    #[test]
    fn edge_level_matches_the_oracle() {
        let volume = [48, 20, 20];
        let (v, d) = slab(volume, 0.04);
        let lat = TileLattice::new(volume, [16, 16, 16]).unwrap();
        let bins = DistanceBins::across(0.6, 0.04).unwrap();
        assert_eq!(bins.len(), 31);
        let prof = tile_profiles(
            v.view(),
            d.view(),
            &lat,
            &bins,
            Band::Across { limit: 0.6 },
            0.0,
        )
        .unwrap();
        let p = EdgeParams {
            reference: 100.0,
            min_contrast: 0.15,
            spread_tiles: [1.0; 3],
        };
        let (f, st) = edge_level_field(&prof, &lat, &bins, 0.04, &p);
        assert_eq!(st.tiles, 8);
        let f = f.unwrap();
        for (at, want) in [
            ([24, 0, 0], 27.391843795776367),
            ([25, 7, 3], 26.572511672973633),
            ([30, 19, 19], 22.127443313598633),
            ([40, 10, 10], 14.610403060913086),
            ([23, 5, 5], 28.07728385925293),
            ([0, 0, 0], 36.62623596191406),
        ] {
            assert!(
                close(f.at(at) as f32 as f64, want, 1e-6),
                "{at:?}: {} vs {want}",
                f.at(at)
            );
        }
        let mut t = Array3::<f32>::zeros(volume);
        f.sample_into([0, 0, 0], t.view_mut());
        let sum: f64 = t.iter().map(|&x| x as f64).sum();
        assert!(close(sum, 505194.39085006714, 1e-6), "{sum}");
    }

    #[test]
    fn planned_equals_resident() {
        let volume = [48, 20, 20];
        let (v, d) = slab(volume, 0.04);
        let lat = TileLattice::new(volume, [12, 12, 12]).unwrap();
        let (resident, _) =
            halo_tail(v.view(), d.view(), &lat, 0.8, 0.0, 0.0, &tail_params()).unwrap();
        let resident = resident.unwrap();
        for block in [[48, 20, 20], [16, 8, 7], [10, 20, 20]] {
            let mut plan =
                PlanBuilder::new(volume, Dtype::F32, BlockGrid::new(volume, block).unwrap());
            let cfg = HaloTailPlan {
                stream: "h".into(),
                lattice: lat,
                limit_mm: 0.8,
                offset: 0.0,
                inside_weight: 0.0,
                params: tail_params(),
            };
            let phase = append_halo_tail_phases(
                &mut plan,
                0,
                usize::from(crate::assemble::ImageId::supplied(0)),
                &cfg,
            )
            .unwrap();
            let assembly = plan.finish().unwrap();
            let env = ArrayEnvironment::with_inputs(
                Voxels::F32(v.clone()),
                vec![Voxels::F32(d.clone())],
                &assembly.decomposition,
                [8, 8, 8],
            )
            .unwrap();
            execute_phases(
                "h",
                &assembly.workflow,
                &assembly.decomposition,
                &Hints::default(),
                &env,
                &[],
                &assembly.work(),
            )
            .unwrap();
            let got = env.image(phase.image().unwrap().index());
            let Voxels::F32(got) = got else {
                panic!("tail image is not f32")
            };
            let worst = got
                .iter()
                .zip(resident.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst <= 1e-4, "block {block:?}: {worst}");
        }
    }
}
