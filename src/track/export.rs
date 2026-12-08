// SPDX-License-Identifier: MIT
//
// Original work for this crate.

//! Interchange formats for a track graph.
//!
//! * **Cell Tracking Challenge** `res_track.txt` — `L B E P` per track — so
//!   the official TRA/DET tools can score a result. CTC masks carry one label
//!   per *track* across frames; [`ctc_tracks_split`] returns the per-detection
//!   label a caller uses to relabel its planes. CTC has one parent per track,
//!   so merges are refused rather than written wrongly.
//!
//!   **A CTC track has no gaps**: its label must be present in every frame
//!   from `B` to `E` (the CTC validator, `py-ctcmetrics`'s `valid()`, rejects
//!   a label missing from a mask inside its span). A gap-closed track — a link
//!   with `dt >= 2` — is therefore written as one CTC track per gap-free
//!   segment, each later segment taking the one before it as parent, which is
//!   how CTC encodes an object that disappears and reappears.
//! * **napari-style CSV** — `track_id,t,z,y,x` — plus the parent map napari's
//!   `Tracks` layer takes as `graph`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::{Map, Value};

use super::{DetectionSet, Track};
use crate::error::{Error, Result};

/// CTC `res_track.txt` and the `track_id -> CTC label` map, for tracks with
/// no gap. Labels are `1..=N` in `track_id` order.
///
/// **A track with a gap is refused**, because one track cannot be one CTC
/// label across a gap (see the module header) and this signature has no
/// detection times to split it by. A track is gap-free exactly when it holds
/// one detection per frame index from `t_start` to `t_end`. Use
/// [`ctc_tracks_split`], which splits gap-closed tracks into CTC segments.
pub fn ctc_tracks(tracks: &[Track]) -> Result<(String, BTreeMap<u64, u64>)> {
    if let Some(track) = tracks
        .iter()
        .find(|t| t.detections.len() as u64 != t.t_end - t.t_start + 1)
    {
        return Err(Error::invalid(format!(
            "track {} spans frames {}..={} with {} detections: it has a gap, which one CTC \
             label cannot hold; use `ctc_tracks_split`",
            track.track_id,
            track.t_start,
            track.t_end,
            track.detections.len()
        )));
    }
    let labels: BTreeMap<u64, u64> = tracks
        .iter()
        .enumerate()
        .map(|(index, track)| (track.track_id, index as u64 + 1))
        .collect();
    let mut text = String::new();
    for track in tracks {
        let parent = match single_parent(track)? {
            None => 0,
            Some(parent) => *labels
                .get(&parent)
                .ok_or_else(|| unknown_parent(track, parent))?,
        };
        writeln!(
            text,
            "{} {} {} {}",
            labels[&track.track_id], track.t_start, track.t_end, parent
        )
        .expect("writing to a String");
    }
    Ok((text, labels))
}

/// One CTC track: a gap-free piece of a [`Track`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtcSegment {
    /// The CTC label (`L`), `1..=N`.
    pub label: u64,
    /// The track this segment is a piece of.
    pub track_id: u64,
    /// `B` and `E`: first and last frame index.
    pub t_start: u64,
    pub t_end: u64,
    /// `P`: the parent's CTC label, 0 for none.
    pub parent: u64,
}

/// A CTC export of a set of tracks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CtcTracks {
    /// `res_track.txt`.
    pub text: String,
    /// The tracks written, in label order.
    pub segments: Vec<CtcSegment>,
    /// `detection id -> CTC label`: what to paint each detection's mask with.
    pub labels: BTreeMap<u64, u64>,
}

/// CTC `res_track.txt` for `tracks`, **splitting every track at its gaps**.
///
/// A link spanning `dt >= 2` frames ends one CTC track and starts another
/// whose parent is the first, so every label is present in each frame of its
/// `B..=E` (the module header). A track's first segment takes the *last*
/// segment of its parent track as parent. Labels are `1..=N` in `track_id`
/// order and then in time order within a track; a gap-free input gets the
/// same labels and text as [`ctc_tracks`].
pub fn ctc_tracks_split(detections: &DetectionSet, tracks: &[Track]) -> Result<CtcTracks> {
    let mut segments = Vec::new();
    let mut labels = BTreeMap::new();
    // track_id -> (first segment index, last segment index)
    let mut span = BTreeMap::<u64, (usize, usize)>::new();
    for track in tracks {
        let first = segments.len();
        let mut previous: Option<u64> = None;
        for &id in &track.detections {
            let t = detections
                .get(id)
                .ok_or_else(|| Error::invalid(format!("track names unknown detection {id}")))?
                .t_index;
            match previous {
                Some(before) if t <= before => {
                    return Err(Error::invalid(format!(
                        "track {} is not in time order at detection {id}",
                        track.track_id
                    )))
                }
                Some(before) if t == before + 1 => {
                    let segment: &mut CtcSegment = segments.last_mut().expect("open segment");
                    segment.t_end = t;
                }
                _ => {
                    let label = segments.len() as u64 + 1;
                    let parent = if previous.is_some() { label - 1 } else { 0 };
                    segments.push(CtcSegment {
                        label,
                        track_id: track.track_id,
                        t_start: t,
                        t_end: t,
                        parent,
                    });
                }
            }
            labels.insert(id, segments.len() as u64);
            previous = Some(t);
        }
        if segments.len() == first {
            return Err(Error::invalid(format!(
                "track {} has no detections",
                track.track_id
            )));
        }
        span.insert(track.track_id, (first, segments.len() - 1));
    }
    for track in tracks {
        if let Some(parent) = single_parent(track)? {
            let (_, last) = *span
                .get(&parent)
                .ok_or_else(|| unknown_parent(track, parent))?;
            let parent_label = segments[last].label;
            let (first, _) = span[&track.track_id];
            segments[first].parent = parent_label;
        }
    }
    let mut text = String::new();
    for segment in &segments {
        writeln!(
            text,
            "{} {} {} {}",
            segment.label, segment.t_start, segment.t_end, segment.parent
        )
        .expect("writing to a String");
    }
    Ok(CtcTracks {
        text,
        segments,
        labels,
    })
}

fn single_parent(track: &Track) -> Result<Option<u64>> {
    match track.parents.as_slice() {
        [] => Ok(None),
        [parent] => Ok(Some(*parent)),
        _ => Err(Error::invalid(format!(
            "track {} has {} parents; the CTC format allows one",
            track.track_id,
            track.parents.len()
        ))),
    }
}

fn unknown_parent(track: &Track, parent: u64) -> Error {
    Error::invalid(format!(
        "track {} names parent track {parent}, which is not among the tracks exported",
        track.track_id
    ))
}

/// `track_id,t,z,y,x` rows in `(track_id, t)` order, native coordinates.
pub fn napari_tracks_csv(detections: &DetectionSet, tracks: &[Track]) -> Result<String> {
    let mut text = String::from("track_id,t,z,y,x\n");
    for track in tracks {
        for id in &track.detections {
            let d = detections
                .get(*id)
                .ok_or_else(|| Error::invalid(format!("track names unknown detection {id}")))?;
            writeln!(
                text,
                "{},{},{},{},{}",
                track.track_id, d.t_index, d.native[0], d.native[1], d.native[2]
            )
            .expect("writing to a String");
        }
    }
    Ok(text)
}

/// napari's `graph`: `{child track_id: [parent track_ids]}` for tracks that
/// have parents.
pub fn napari_graph(tracks: &[Track]) -> Value {
    let mut graph = Map::new();
    for track in tracks.iter().filter(|t| !t.parents.is_empty()) {
        graph.insert(
            track.track_id.to_string(),
            Value::from(track.parents.clone()),
        );
    }
    Value::Object(graph)
}
