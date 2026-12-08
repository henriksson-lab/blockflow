# Review fixes, December 2026

Findings from a ten-reviewer read of the whole workspace (2026-12-08). Each item
names where, what goes wrong, how it was established, and the intended fix.
"Confirmed" means a reviewer reproduced it by running code; "reading" means it
was established from the code alone. Work is split into six groups that touch
disjoint files as far as possible, each done on its own branch and merged into
`review-fixes`.

Status markers: `[ ]` open, `[x]` done (with commit), `[-]` dropped (with reason).

## Group core: execution core and cache

- [x] **A1. In-flight read re-caches stale data.** (6de257d) `src/cache.rs:1577`
  (`invalidate`), `:1259` (`retain`); triggered by `ZarrEnvironment::write`
  (`zarr_env.rs:3458/3465`) racing the prefetcher (`strategy.rs:1353`), which
  admits phase p's reads while phase p-1 may still write that image.
  Confirmed (slow fetch, invalidate, write, invalidate: cache served 0s, store
  held 7s). Fix: per-key generation; `invalidate` bumps it; a fetch only
  retains if the generation it started under is still current.
- [x] **A4. u64/i64 values above 2^53 corrupted by the uniform-block
  shortcut.** (b9c7d2b) `src/voxels.rs:246` (`uniform` via `into_f64`), filled back via
  `Voxels::filled` in `write_uniform_block` (`strategy.rs:2472`), paths
  `strategy.rs:2327`, `:2287`. Confirmed (2^60+1 written back as 2^60).
  Fix: `uniform()` returns `None` unless the value round-trips through f64
  exactly.
- [x] **A6. `build_multiscale` truncates integer means.** (b9c7d2b; new nearest_from_f64, from_f64 unchanged)
  `src/zarr_env/multiscale.rs:664` via `VoxelElement::from_f64`
  (`voxels.rs:799`, `value as Self`, documented as nearest). Confirmed by
  reading. Fix: round (and clamp) for integer types; make the doc true;
  agree with `intensity_pyramid`.
- [x] **B6. Slab split drops op-declared source images.** (86666bc) `src/slab.rs:424`
  passes `SourceInputs::none()`; `plan_cut` (~:478) only refuses `Chain::Source`
  leaves. `GeodesicLevelSetStepOp` fails with more workers than blocks.
  Confirmed. Fix: decline the cut when `chain.source_inputs(..)` is non-empty
  (or slice the sources).
- [x] **B7. Tile-aligned reach discount applied to non-final transform ops.** (80449e0)
  `src/reach.rs:493-514` (`AxisReach::add`), `fold_specs` in `src/op.rs:3710`;
  also `transform_bank.rs:285`. `Sequence[TransformConvolve, Convolve r=3]`
  differs from whole-volume by ~1e-15 on aligned grids, breaking the
  "agree to the bit" claim. Confirmed. Fix: keep the aligned answer only when
  every downstream reach is a multiple of the stride.
- [x] **B10a. Slab threads oversubscribe across pipelined phases.** (a7313b3)
  `src/strategy.rs:1410-1431`. Reading. Fix: bound slab workers by a global
  budget, or correct the comment if bounding is not worth it.

## Group ops: filtering, cleanup, measurement, tracking

- [x] **A3. Reflect boundary with an asymmetric kernel under-declares reach.** (be98c01)
  `src/ops/convolve.rs:414` (`Kernel::reach_spec`), `ConvolveOp::reach_spec`
  (:735), side computation in `TransformConvolveOp::new` (~:1180). Confirmed
  (blocked 1.21 vs whole −5.08). Fix: under Reflect declare `max(lo, hi)`
  both sides (or `lo' = max(lo, hi-1)`, `hi' = max(hi, lo-1)`); correct the
  "reflection changes no reach" claims in `ridge::Boundary` docs and the
  `smooth.rs` preamble; add a blocked-vs-whole test.
- [x] **A5. Hole fill gives a nested label's hole to the enclosing label.** (cae12b1)
  `src/ops/cleanup.rs:114-195`. Confirmed (result depends on id order).
  Fix: a hole of label L is a background (0) region enclosed by L itself;
  never overwrite non-zero output.
- [x] **A12. Border faces omitted from boundary measurements.** (9110f09)
  `src/ops/measure.rs:37300-37340` (`boundary_faces_at`); inconsistent with
  `object_boundary_points` (:20731). Reading. Decision: count image-border
  faces (the closed surface of the visible part, as `object_boundary_points`
  and skimage do); document the convention.
- [x] **B8. Two cleanup ops read the whole volume in every block.** (cae12b1)
  `FilterLabelsTouchingBorderOnAxesOp` (`cleanup.rs` ~709),
  `FillLabelHoles2dByLabelOp` (~806). Reading. Fix: a barrier reduce computing
  the global answer once (as `ApplyLabelSizeFilterOp` does), then a per-block
  apply.
- [x] **B9. CTC export writes gap-closed tracks as one continuous track.** (93f9218)
  `src/track/export.rs:25-50` with `graph.rs` `tracks()`. Reading. Fix: per the
  CTC format, split at links with dt ≥ 2 and give the later segment the
  earlier one as parent; same in the returned label map.
- [x] **B10b. FFT tile spreads a NaN over the whole tile** (be98c01), so tile size
  changes results on non-finite input (`TransformConvolveOp`). Fix: document,
  or mask non-finite voxels so the result matches the spatial op.

## Group ome: OME-Zarr metadata and the examples that read it

- [x] **A7. Label metadata hard-codes micrometre.** (ba68ff8, 4b3b7ee) `src/ome_zarr.rs:251-255`;
  stardist-ome-zarr `main.rs:459-480`, cellpose-ome-zarr `:594`. Confirmed by
  reading. Fix: copy the image's units.
- [x] **A8. Multiscale-level `coordinateTransformations` ignored.** (ba68ff8, 4b3b7ee)
  `src/ome_zarr.rs:158`, `:572`, `voxel_size()` (:210); `src/time_series.rs`
  `scale()`/`translation()` (~287-325); examples atlas-registration
  (`volume.rs:147`, `atlas_space.rs:126`), cell-density (`table.rs:603`),
  classical-3d-centers (`main.rs:95`), lewis-synapse-spots (`main.rs:260`),
  yolo-3d-ome-zarr (`bin/train.rs:205`), shell-objects-3d (`main.rs:220`).
  Already right: example-support `lib.rs:116`, psf-fit, tile-stitching
  `tile_dir.rs:177`, deconvolution `main.rs:155`. Reading. Fix: one shared
  reader in `ome_zarr.rs` that composes dataset and multiscale transforms
  (flattening `sequence`), returns units, refuses missing/short scales
  instead of defaulting to 1; migrate the examples to it. Also open
  OME-Zarr 0.4 (Zarr v2) in `OmeVolumePyramid::open`, as
  `resolve_ome_image_group` already does.
- [x] **A9. µm parameters divided by spacing without checking the unit.** (4b3b7ee)
  classical-3d-centers `main.rs:96`, lewis-synapse-spots, yolo-3d. Fix:
  convert via the unit from A8's reader, or refuse non-length/unknown units.
- [x] **A10. stardist-ome-zarr / cellpose-ome-zarr assume `[c, y, x]`.** (4b3b7ee)
  stardist `main.rs:99,130`; cellpose `main.rs:123,140`. Fix: find axes by
  name.
- [x] **A8b. tile-stitching mixes frames.** (4b3b7ee, f61d8eb) `examples/tile-stitching/src/io.rs:248-263`
  (level-only scale, multiscale-aware translation; `tile_frame(..).ok()`
  swallows errors); `tile_dir.rs:147` case-sensitive axis names. Fix: use the
  shared reader; propagate errors.
- [x] **A8c. ome-tiff-writer layout assumptions.** (1dd6e14; local parser, the crate does not depend on blockflow)
  `crates/ome-tiff-writer/src/lib.rs:65-86,147-150,334,436`: transforms[0]
  assumed scale and [1] translation, missing → 0.0, unit fixed to µm, pixel
  type fixed to u16, level k assumed to halve z. Fix: look transforms up by
  type, carry units and dtype, use the real per-level z factor.
- [x] **A8d. deconvolution example.** (4b3b7ee) Scratch defaults to inside the
  published image (`main.rs:262`); the PSF's sampling is not checked against
  the chosen level. Fix: scratch beside the output and removed on success;
  refuse (or resample) a PSF whose voxel size does not match the level.

## Group labels: label publishing and pyramids

- [x] **A2. Label edit writes through hard links into the live label.** (9fa5af8)
  `src/label_publish.rs:198-212, 270-298, 300-352, 420-467`. Confirmed (live
  inode modified). Fix: copy-on-write any chunk before it is written
  (including whole-level sweeps when bounds are unknown), or compute bounds
  first; a test that the live label is untouched until commit.
- [x] **A11. Label pyramid sampling drifts from declared transforms on odd
  extents.** (105f103) `src/label_pyramid.rs:78` (`Resample::to_extent`). Reading. Fix:
  sample at the ×factor mapping the metadata declares
  (`out[o] = in[o·f + (f-1)/2]` style), matching the image pyramid.
- [x] **B10c. A failed `publish_label_to` strands its input** (9fa5af8) in
  `labels/.<name>-publish/layer/0` (`src/ome_zarr.rs:418`). Fix: move it back
  on failure (or copy instead of move).
- [x] **B10d. Sidecar `put` renames without fsync** (66a5a1a) (`src/sidecar.rs:866`).
  Fix: fsync the file before the rename.
- [x] **A11b. Sparse-mask writers place coarse voxels by shape ratio.** (b8e0120, 22f7e48) `label_publish.rs` `write_level`, `edit_level`. Found while fixing A11. Fix: place by the level transforms.
- [x] **B10e. `publish_label_to` table swap failing after the label is installed leaves it half-published.** (b8e0120) Found while fixing B10c. Fix: all-or-nothing.

## Group cluster: distributed execution

- [x] **B1. Reissue after lease expiry / worker loss has no attempt limit.** (8ced120)
  `crates/blockflow-cluster/src/tasks/mod.rs:437` (`reissue_where`), `:332`
  (`take_for`); `max_attempts` only checked in `fail()` (:420). Confirmed
  (7 handouts with max 3, never failed). Fix: count handouts; fail the task
  once attempts reach the limit, whatever the cause.
- [x] **B2. A lost pull reply costs every held lease.** (8ced120) `tasks/mod.rs:544`
  (replay skips `renew`), `client.rs:140` (30 s timeout = default lease),
  `tasks/worker.rs:258/287`. Reading. Fix: renew held leases on replay; drop
  reissued tasks from a replayed reply; keep the client timeout well under
  lease/3.
- [x] **B3. Multi-node coordinator unauthenticated.** (06acd0d)
  `src/distributed/server.rs:263, 285, 335`; a `COMPLETED` without `task`
  defaults to task 0. Reading. Fix: the cluster crate's token scheme; require
  the task field; bound job shape.
- [x] **B4. Coordinator accepts results from non-holders; failures retry
  forever.** (06acd0d) `src/distributed/coordinator.rs:834, 873`;
  `src/distributed/worker.rs` ~700. Reading. Fix: port the lease-holder check
  from 4a1e3eb; an attempt limit that fails the job.
- [x] **B5. HTTP server unbounded.** (8ced120) `crates/blockflow-cluster/src/http.rs:114,
  394, 429`. Reading. Fix: cap concurrent connections, idle/read timeout,
  check the token after headers before reading the body; add 401 to
  `reason()`.
- [x] **B5b. Minor:** (8ced120) `complete()` ignores the attempt number; `Instant +
  lease` overflow on absurd values.

## Group destripe: the new destriping code

- [x] **D1. Margin 0 makes the result worse than the input.** (7dd2a45)
  `src/ops/destriping/mod.rs:165-176`, `wavelet.rs:29-30`. Confirmed (RMS
  4.14 vs input 3.41). Fix: enforce a minimum margin (≈ filter support ×
  2^levels for wavelet; kernel extent for variational) or a periodic-symmetric
  extension; correct the comment.
- [x] **D2. α guidance wrong for the Laplace prior; convergence depends on
  intensity scale.** (7dd2a45) `variational.rs:59-64, 350`; example help
  `main.rs:138-139`. Confirmed. Fix: normalise the plane to unit scale
  internally; document α as dimensionless for Laplace and in units of
  1/intensity-scale (after normalisation: dimensionless) for Gaussian.
- [x] **D3. `levels` up to 16 can allocate tens of GiB.** (7dd2a45)
  `wavelet_fourier.rs:88, 112-117`. Fix: refuse levels beyond
  `floor(log2(min padded side))`.
- [x] **D4. One-sided kernel vs mirror padding** (7dd2a45) (`variational.rs:341`): ψ
  wraps over the padded plane. Fix: pad the stripe axis enough that the
  kernel decays before wrapping (≥ several `length`), documented.
- [x] **D5. Example gaps.** (5f57689; shared reader in the commit after the fix/ome merge) Inputs without z refused (`main.rs:255-263`);
  multiscale-level transforms ignored and missing scale → 1.0
  (`main.rs:264-272`, use A8's reader once merged); failed runs leave a
  half-written output that blocks reruns (`main.rs:387-416`); zero-size
  pyramid levels (`output.rs:69-78`); downsampling slab memory ignores
  `--memory-mb` (`output.rs:206-220`).
- [x] **D6. Test claims.** (5f57689) `tests/end_to_end.rs` checks only level 1's
  transforms, never the z-halving path, never coarse values. Add a case with
  z ≥ 64, check coarse values and every level's transforms.
- [x] **D7. "minimum-phase" comment wrong** (7dd2a45) (`wavelet.rs:10-18`); the db2 test
  accepts both orderings.

## Order and checkpoints

1. Commit this plan and the destriping baseline on `review-fixes`.
2. Groups core, ops, ome, labels, cluster and destripe run in parallel, each
   in its own worktree and branch, each committing when its tests, `cargo fmt
   --check` and `cargo clippy` pass (release builds).
3. Merge each group branch into `review-fixes`; run the full workspace tests
   after each merge.
4. D5's metadata-reader part follows the ome group's merge.
