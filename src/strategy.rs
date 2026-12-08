// SPDX-License-Identifier: MIT
//
// Original work for this crate.
//
// `docs/design/BLOCK_OPS.md` §"Workflow -> Planner -> Executor, with the
// contract in the types". One trait, two methods — deliberately **not** a
// `Planner` trait and an `Executor` trait, because the dynamic half *is*
// planning: a greedy scheduler adapting to observed emptiness and compression
// makes planning decisions continuously, and a trait boundary between them
// would be crossed constantly or force the scheduler to re-derive what the
// planner already knew.
//
// The contract survives the merge because it lives in the *method* contracts
// and in the `Decomposition`/`Hints` split, not in the trait count:
//
// * `decompose` is **binding**. Deterministic, hashable, data-blind. Everything
//   parity-visible — block sizes, halos, valid regions, the phase partition —
//   is decided here and recorded. `run` must honour it exactly.
// * `run` is **dynamic**. It may choose visit order, concurrency, placement,
//   prefetch depth and whether a boundary lands in memory or in storage, and
//   may short-circuit a block only where an op declared `constant_maps_to`. It
//   must not alter block boundaries, halos or valid regions, skip an op absent
//   a declared algebraic property, or reorder the chain.
//
// Everything NP-hard is on the `run` side, and it is the safe side: wrong means
// slow, not wrong. Everything that must be deterministic is on the `decompose`
// side, and that part is easy — pick a block size under the budget, derive
// halos from reach, record both.
//
// One executor, many policies
// ---------------------------
// `execute` is the only thing in this crate that moves a block. Every strategy
// calls it with a different `Hints`, so the loop-nest question ("fuse or
// materialise") is a *priority over the task DAG* rather than a second code
// path: `BlockMajor` advances a block through phases (fusion), `PhaseMajor`
// finishes a phase across blocks (materialisation). Neither can change a voxel,
// because neither touches the decomposition.
//
// That also means a strategy cannot accidentally make its `run` depend on its
// own `decompose` — `execute` takes the decomposition as data, and the
// conformance suite runs `Greedy::run` against `Trivial::decompose` to prove
// it.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use rayon::prelude::*;

use crate::assemble::ImageId;
use crate::dtype::Dtype;
use crate::error::{Error, Result};
use crate::lock::MutexExt;
use crate::region::Region;
use crate::tiling::boxes_tile_exactly;
use crate::voxels::Voxels;

use super::decomposition::{
    check_block_constraints, check_dtypes, check_output_shapes, check_source_images,
    compute_charge_per_voxel, constraint_for_with, cuttable_axes, groups_for, images_read_by_with,
    is_planning_barrier, price_phase, region_to_ranges, summarise_slots_with, write_charge,
    Constraints, Decomposition, PhaseDecomposition, SlabPolicy, StorageSettings,
};
use super::env::{block_shape, BlockBuf, Environment};
use super::fragment::{
    check_phase_work, neighbourhood, BlockOutput, BlockView, Coverage, PhaseWork, SeamFold,
    SourceBlocks,
};
use super::geometry::{chunks_touched, BlockGrid};
use super::graph::{Task, TaskGraph};
use super::iterate::{IterativeOp, IterativeReduceOp, Operand, Partial, ReduceBlock};
use super::listener::{Dispatch, EventListener};
use super::log::{Event, Stats};
use super::op::{place_parts, Anchor, Chain, Output, Placement, SourceInputs};
use super::reach::Reach;

/// Names an array the injected `Environment` resolves.
///
/// Deliberately not `io::SourceSpec`: the point of injection is that a workflow
/// carries no IO handles, so the same workflow can be run against real storage
/// and against a loader that only counts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArrayRef(pub String);

impl ArrayRef {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

/// Declarative. Contains **no** execution decisions.
pub struct Workflow {
    pub chain: Chain,
    pub input: ArrayRef,
    pub output: ArrayRef,
    pub shape: [usize; 3],
    pub dtype: Dtype,
}

impl Workflow {
    pub fn new(chain: Chain, shape: [usize; 3], dtype: Dtype) -> Self {
        Self {
            chain,
            input: ArrayRef::new("input"),
            output: ArrayRef::new("output"),
            shape,
            dtype,
        }
    }

    /// Every array this workflow writes: the primary output first, then the
    /// side outputs its ops declare.
    ///
    /// **Derived, not stored**, and for the reason `op` states about reach: a
    /// list on the `Workflow` beside a declaration on the op is two places to
    /// say the same thing, and the one the executor does not walk is the one
    /// that goes stale.
    ///
    /// The primary's shape is **image 0's**, which is the output's too unless a
    /// phase changes it; `Decomposition::output_volume` is the authority there,
    /// and it is the plan the executor allocates from rather than this.
    pub fn outputs(&self) -> Vec<Output> {
        let mut outputs = vec![Output::new(self.output.0.clone(), self.dtype, &self.shape)];
        outputs.extend(self.chain.side_outputs(self.shape));
        outputs
    }
}

/// Which way to walk the task DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulePriority {
    /// Every block through phase 1, then phase 2. Phase-major materialisation.
    ///
    /// **The default, and simulation says it should stay the default.** See
    /// [`Self::BlockMajor`], whose advertised advantage measures backwards.
    PhaseMajor,
    /// Advance one block as far through the phases as its dependencies allow.
    ///
    /// **This said "Fusion, and the smaller working set". Neither half holds in
    /// this executor**, according to the scheduler measurements that motivated
    /// this correction:
    ///
    /// * *The working set.* Advancing one block through every phase means
    ///   **every phase's image is live at once from early in the run**, where
    ///   [`Self::PhaseMajor`] finishes a phase — and frees what dies with it —
    ///   before starting the next. At one worker on a three-phase chain that is
    ///   `8.48 MiB` against `6.38`: a third **more**, not less.
    /// * *The fusion.* There is none to have. This enum reorders a heap; the
    ///   environment allocates an image per phase either way. The claim
    ///   described an execution model this crate does not implement.
    ///
    /// It is also slower — across a sweep of two cuts, four worker counts and
    /// four cache sizes it loses in twelve of the sixteen configurations that
    /// can tell the two apart, by up to **41%** — and wins by 1-2% only at forty
    /// workers, where ordering barely moves anything at all.
    ///
    /// Kept, because it is a caller-visible option and removing it is a
    /// separate decision from correcting what it claims. A caller reproducing a
    /// recorded run needs to be able to name it.
    BlockMajor,
}

/// **Advisory.** Performance-only: any strategy may ignore, override or
/// recompute all of it and still be correct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hints {
    /// Axes slowest- to fastest-varying, as the chain's ops prefer to be
    /// traversed. Ranks block visits and, later, prefetch. A wrong answer costs
    /// locality, never correctness, for the same reason a wrong halo costs
    /// reads: what is fetched is determined by what is asked for, not by the
    /// order it is asked in.
    pub visit_order: Option<[usize; 3]>,
    pub priority: SchedulePriority,
    pub concurrency: usize,
    /// Bytes reserved for the runtime cache. Advisory for execution, but copied
    /// from `Constraints` so a planned run carries the same memory contract the
    /// admission check used.
    pub cache_bytes: u64,
    /// Reserved for `MULTISLAB_IO.md` §4's hint-driven prefetcher. Copied from
    /// `Constraints` by `Strategy::plan` for caller-stated plans.
    pub prefetch_depth: usize,
    /// Bytes reserved per prefetched chunk.
    pub prefetch_chunk_bytes: u64,
    /// Planner-visible storage settings copied from `Constraints`.
    pub storage: StorageSettings,
    /// Internal images to keep rather than free when their reader finishes.
    ///
    /// **Advisory, and it belongs here rather than in the plan for one reason:
    /// keeping an intermediate cannot change a voxel.** It changes what is on
    /// disk when the run ends, which is a debugging decision, so it sits with
    /// every other value a strategy may get wrong at no cost to the answer.
    ///
    /// Empty means "free every internal image as soon as its reader is done",
    /// which is the behaviour worth having by default: an `N`-phase chain then
    /// holds three images at once instead of `N + 1`. Naming an image here is how
    /// a caller says "I want to look at that one" — the same choice the sidecar
    /// store spells `Lifecycle::Persistent`.
    ///
    /// Naming image 0 or the output image is harmless and does nothing; neither
    /// is ever freed.
    pub keep_images: BTreeSet<ImageId>,
    /// Images the caller will **not** read back, so the executor may free them
    /// at their last reader even though the plan calls them
    /// [`Visibility::Published`](crate::decomposition::Visibility::Published).
    ///
    /// # Why this exists, and why it is not just a wider `Visibility`
    ///
    /// [`Visibility`](crate::decomposition::Visibility) is *derived from
    /// position*: image 0 is the run's input and
    /// the last image is its output, so both are `Published` and neither is ever
    /// discarded. That is the right default and it is not a statement about
    /// whether anybody wants them. A caller that hands its volume to the run and
    /// never looks at it again holds the input for the whole run for nothing —
    /// and at one block, where an image is a whole volume, that is the largest
    /// single thing the executor holds.
    ///
    /// The plan cannot know this. Whether the input is wanted afterwards is a
    /// property of the *caller*, not of the workflow, which is exactly what
    /// makes it a hint. So it is stated the way [`Self::keep_images`] states its
    /// mirror image: a named set, empty by default, and empty means today's
    /// behaviour to the byte.
    ///
    /// # It is safe in the direction that matters
    ///
    /// Naming an image here cannot move a voxel. Every phase that *reads* it
    /// still reads it — the freeing is at its last reader, by the same
    /// [`Decomposition::images_dead_after`] walk everything else uses — so the
    /// only thing that changes is whether it is still there when the run ends.
    /// A caller that names an image and then reads it gets
    /// [`crate::env::ArrayEnvironment::try_image`]'s named refusal, which says
    /// which image, which phase freed it, and how to keep it. That is the good
    /// failure: loud, immediate and self-describing, rather than a silent wrong
    /// answer.
    ///
    /// [`Self::keep_images`] wins where both name the same image, because a
    /// caller that has said both things has contradicted itself and the
    /// conservative reading is the one that cannot lose data.
    ///
    /// Freeing image 0 gives bytes back only if the environment's copy is the
    /// *only* copy, so this is worth having only for a stage that takes its
    /// volume by value: a stage that clones its input leaves the caller's array
    /// live and frees nothing.
    pub release_images: BTreeSet<ImageId>,
    /// Whether a block may be cut into slabs and run on several threads, and by
    /// what rule. See [`SlabPolicy`].
    ///
    /// **Advisory, and it belongs here for a stronger reason than the rest of
    /// this struct has.** Everything in `Hints` may be ignored at no cost to the
    /// answer; a slab count is the one where that is not a convention but a
    /// property somebody checks. `slab::apply_sliced`'s acceptance bar is
    /// bit-identity against the uncut block at every slab count, held by
    /// `tests/intra_block_slicing.rs`, so an executor that ignored this field
    /// entirely would produce the same bytes more slowly — which is exactly what
    /// "advisory" is supposed to mean and rarely gets to mean this literally.
    ///
    /// **What it is not: a second statement of the block count.** The rule reads
    /// `concurrency` above and the plan's own block count and answers `1`
    /// whenever the lattice already has work for every worker, which is the
    /// common case and the case this feature must not touch. See
    /// [`SlabPolicy::slabs_for`].
    ///
    /// [`Strategy::plan`] is what copies a caller's
    /// [`Constraints::slab_policy`] here; [`Strategy::run`] holds no
    /// constraints and gets whatever the strategy's own [`Strategy::hints`]
    /// advises.
    pub slab_policy: SlabPolicy,
    /// **The memory budget blocks in flight are admitted against**, or `None`
    /// for no admission (up to `concurrency` blocks in flight, as before
    /// admission existed).
    ///
    /// The default is [`crate::budget::process_budget`]: the process's memory
    /// cap, shared with every chunk cache. Blocks are admitted **as room
    /// frees**, not in waves: each leases its phase's [`active_bytes_per_block`]
    /// charge when it starts and returns it when it finishes, and the next
    /// ready block starts as soon as its charge fits beside the blocks in
    /// flight (after the caches have been asked to give bytes back). A block
    /// with nothing else in flight is always admitted, so a plan whose one
    /// block exceeds the budget runs one block at a time rather than not at
    /// all. With room to spare `concurrency` blocks are always in flight,
    /// exactly as without it.
    ///
    /// Near the budget (a full set of the plan's widest phase charged at more
    /// than half of it) the executor also **measures**: the resident set
    /// outside the budget's leases is leased as such, re-measured whenever
    /// nothing is in flight and raised whenever the resident set exceeds what
    /// is leased; and a phase's charge becomes what its blocks were seen to
    /// hold, learned only while blocks of that phase alone are in flight
    /// (see `Admission`). So a prediction that runs low lowers the blocks in
    /// flight instead of breaking the cap.
    ///
    /// Advisory like the rest of this struct: it changes how many blocks run
    /// at once, never which voxels they write.
    pub memory: Option<crate::budget::MemoryBudget>,
}

impl Default for Hints {
    fn default() -> Self {
        Self {
            visit_order: None,
            priority: SchedulePriority::PhaseMajor,
            concurrency: 1,
            cache_bytes: 0,
            prefetch_depth: 0,
            prefetch_chunk_bytes: 0,
            storage: StorageSettings::default(),
            keep_images: BTreeSet::new(),
            release_images: BTreeSet::new(),
            slab_policy: SlabPolicy::default(),
            memory: Some(crate::budget::process_budget()),
        }
    }
}

/// The binding half and the advisory half, kept apart by type.
///
/// Ignoring `hints` is legitimate. Ignoring `decomposition` is a misuse, and
/// `execute` re-derives nothing from it — it reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub decomposition: Decomposition,
    pub hints: Hints,
}

/// One trait, two methods.
pub trait Strategy: Sync {
    fn name(&self) -> &'static str;

    /// BINDING: deterministic, hashable, data-blind.
    fn decompose(&self, workflow: &Workflow, constraints: &Constraints) -> Result<Decomposition>;

    /// What this strategy would advise. Advisory throughout.
    fn hints(&self, _workflow: &Workflow, _decomposition: &Decomposition) -> Hints {
        Hints::default()
    }

    /// DYNAMIC: must honour `decomposition` exactly; may otherwise adapt.
    fn run(
        &self,
        workflow: &Workflow,
        decomposition: &Decomposition,
        env: &dyn Environment,
    ) -> Result<Stats> {
        let hints = self.hints(workflow, decomposition);
        execute(self.name(), workflow, decomposition, &hints, env)
    }

    /// As `run`, with observers attached. Listeners are advisory throughout:
    /// see `listener::EventListener` for why one cannot change the result.
    fn run_observed(
        &self,
        workflow: &Workflow,
        decomposition: &Decomposition,
        env: &dyn Environment,
        listeners: &[Arc<dyn EventListener>],
    ) -> Result<Stats> {
        let hints = self.hints(workflow, decomposition);
        execute_observed(self.name(), workflow, decomposition, &hints, env, listeners)
    }

    /// The plan: the binding half and the advisory half, built together.
    ///
    /// **The one line that carries [`Constraints::slab_policy`] into the run**,
    /// and it is here rather than in [`Self::hints`] because this is the only
    /// method that holds a `Constraints` and a `Hints` at the same time. A
    /// strategy advises a slab policy the way it advises a concurrency — from
    /// its own fields — and a caller who has stated one overrides that advice,
    /// which is the same direction every other constraint travels.
    fn plan(&self, workflow: &Workflow, constraints: &Constraints) -> Result<Plan> {
        let decomposition = self.decompose(workflow, constraints)?;
        let hints = Hints {
            slab_policy: constraints.slab_policy,
            concurrency: constraints.expected_concurrency.max(1),
            cache_bytes: constraints.cache_bytes,
            prefetch_depth: constraints.prefetch_depth,
            prefetch_chunk_bytes: constraints.prefetch_chunk_bytes,
            storage: constraints.storage,
            ..self.hints(workflow, &decomposition)
        };
        Ok(Plan {
            decomposition,
            hints,
        })
    }
}

// -------------------------------------------------------------- executor --

/// Walk the task DAG. The only code in this crate that moves a block.
pub fn execute(
    strategy: &'static str,
    workflow: &Workflow,
    decomposition: &Decomposition,
    hints: &Hints,
    env: &dyn Environment,
) -> Result<Stats> {
    execute_observed(strategy, workflow, decomposition, hints, env, &[])
}

/// The fraction added to a measured per-block figure (`1 / SEEN_MARGIN`, a
/// quarter): the resident set is sampled every
/// [`crate::budget::SAMPLE_INTERVAL`], and a block can allocate and free
/// between two samples.
const SEEN_MARGIN: u64 = 4;

/// What a phase's first blocks — its probe, admitted from a quiet moment
/// before anything is known of what they hold, and any block that joins it
/// before it has been measured — are charged, as a multiple of
/// the plan's charge: so that a probe takes at most half the budget at the
/// plan's figure, the same headroom a phase never probed has (it is probed
/// only when a full set of its blocks would be over half). A figure under what
/// the blocks hold by up to this factor (over the op margin already in the
/// plan's charge) is measured rather than breaking the cap.
const PROBE_HEADROOM: u64 = 2;

/// The share of the budget (`1 / RESIDENT_SLACK`) the resident set may be over
/// everything leased before admission stops admitting blocks: a block between
/// two samples, the heap the allocator has not handed back.
const RESIDENT_SLACK: u64 = 16;

/// Whether `BLOCKFLOW_ADMISSION_LOG` is set: one line on standard error per
/// measurement admission takes (a phase's first figure, a raised figure, a
/// resident set over what is leased). Diagnostics only.
fn admission_log() -> bool {
    static LOG: OnceLock<bool> = OnceLock::new();
    *LOG.get_or_init(|| std::env::var_os("BLOCKFLOW_ADMISSION_LOG").is_some())
}

/// The executor's memory admission: whether the next block fits the budget
/// beside the blocks already in flight. See [`Hints::memory`].
///
/// **Blocks are admitted one at a time as room frees**, not in waves: a block
/// that finishes returns its lease and the next ready block is admitted at
/// once if its charge fits. What waves gave the measurement — a moment with
/// nothing in flight, at which the resident set is exactly what no block
/// holds — is kept by an **epoch**: it starts at such a quiet moment, and while
/// every block admitted since is of one phase, the resident set's peak over
/// the quiet figure is what that phase's blocks held.
struct Admission {
    budget: crate::budget::MemoryBudget,
    /// Per phase: what the plan charges one block ([`active_bytes_per_block`]).
    planned: Vec<u64>,
    /// Per phase: the least a block is charged once measured
    /// ([`expected_bytes_per_block`]).
    floor: Vec<u64>,
    /// Per phase: the most one block was seen to hold, when measuring.
    seen: Vec<Option<u64>>,
    /// Per phase: whether a full set of its blocks at the plan's charge is
    /// near the budget, so that what a block holds decides how many run. Only
    /// such a phase waits for a quiet moment to be measured; any other runs at
    /// the plan's charge (which carries the op margin) from the start.
    gated: Vec<bool>,
    /// Present when the run is near its budget: the resident set's peak.
    sampler: Option<crate::budget::ResidentSampler>,
    /// The blocks in flight: their phase and their lease.
    flight: BTreeMap<usize, (usize, crate::budget::Lease)>,
    /// When measuring: the resident set no lease accounts for (the binary, the
    /// heap the allocator kept, anything a plan does not see), leased so that
    /// the blocks admitted are what the cap leaves. Measured at each quiet
    /// moment and raised, never lowered, between them.
    unaccounted: Option<crate::budget::Lease>,
    /// The unaccounted lease could not be had: one block at a time until the
    /// next quiet moment.
    over: bool,
    /// The measurement since the last quiet moment.
    epoch: Option<Epoch>,
}

/// What admission measures between two quiet moments; see [`Admission`].
struct Epoch {
    /// The phase of every block admitted since the quiet moment, while `pure`.
    phase: usize,
    /// A block of another phase was admitted since: nothing more is learned.
    pure: bool,
    /// The resident set and the caches' leases at the quiet moment.
    resident: u64,
    cached: u64,
    /// The blocks admitted at the quiet moment while the phase had no figure
    /// yet — its first measurement, taken when the last of them finishes — and
    /// how many they were.
    probe: BTreeSet<usize>,
    probe_len: usize,
    /// A block admitted in this epoch has finished, so the probe is formed.
    finished_any: bool,
    /// The most blocks of the phase in flight at once since the quiet moment.
    most: usize,
}

impl Admission {
    fn new(
        budget: crate::budget::MemoryBudget,
        chain: &Chain,
        decomposition: &Decomposition,
        work: &[PhaseWork<'_>],
        concurrency: usize,
    ) -> Self {
        let planned = active_bytes_per_block_with(chain, decomposition, work);
        let floor = expected_bytes_per_block_with(chain, decomposition, work);
        // A phase is near the budget when a full set of its blocks at the
        // plan's charge is more than half of it, and the run is near when any
        // phase is.
        let near_phase: Vec<bool> = planned
            .iter()
            .zip(&decomposition.phases)
            .map(|(&bytes, phase)| {
                bytes
                    .saturating_mul(concurrency.min(phase.grid.n_blocks()) as u64)
                    .saturating_mul(2)
                    > budget.total()
            })
            .collect();
        let near = near_phase.iter().any(|&near| near);
        Self {
            seen: vec![None; planned.len()],
            gated: near_phase,
            planned,
            floor,
            sampler: near.then(crate::budget::ResidentSampler::start).flatten(),
            budget,
            flight: BTreeMap::new(),
            unaccounted: None,
            over: false,
            epoch: None,
        }
    }

    /// What one block of `phase` is charged: the plan's figure until the phase
    /// has been measured, then the most a block of it was seen to hold plus
    /// [`SEEN_MARGIN`] — **lower** than the plan's figure as often as higher,
    /// since that figure carries a margin for op scratch nothing declares
    /// (measured at 1.3x to 5.5x what the vessel pipeline's phases hold), and a
    /// cap is no reason to run a phase at a third of the blocks it can afford.
    fn charge(&self, phase: usize) -> u64 {
        match self.seen.get(phase).copied().flatten() {
            Some(seen) => seen
                .saturating_add(seen / SEEN_MARGIN)
                .max(self.floor.get(phase).copied().unwrap_or(0))
                .max(1),
            None => self.planned.get(phase).copied().unwrap_or(0),
        }
    }

    /// A quiet moment: nothing in flight. Re-measure what no lease accounts
    /// for and start an epoch for `phase`.
    fn quiet(&mut self, phase: usize) {
        let Some(sampler) = &self.sampler else {
            return;
        };
        drop(self.unaccounted.take());
        // glibc keeps freed block buffers; without handing them back the
        // resident set would be the last blocks' high-water mark.
        crate::budget::release_freed_heap();
        let resident = crate::budget::resident_bytes().unwrap_or(0);
        let unaccounted = resident.saturating_sub(self.budget.in_use());
        match self.budget.try_acquire_reclaiming(unaccounted) {
            Some(lease) => {
                self.unaccounted = Some(lease);
                self.over = false;
            }
            // Already over: one block at a time until the resident set comes
            // back under.
            None => {
                self.over = true;
                if admission_log() {
                    eprintln!(
                        "admission: quiet at {} MiB resident, {unaccounted_mib} MiB unleased does \
                         not fit: one block at a time",
                        resident >> 20,
                        unaccounted_mib = unaccounted >> 20
                    );
                }
            }
        }
        sampler.reset(resident);
        self.epoch = Some(Epoch {
            phase,
            pure: true,
            resident,
            cached: self.budget.opportunistic_in_use(),
            probe: BTreeSet::new(),
            probe_len: 0,
            finished_any: false,
            most: 0,
        });
    }

    /// Admit block `id` of `phase`, leasing `charge` (or the phase's charge),
    /// or answer `false`: wait for a block in flight to finish. A block with nothing else in flight is always admitted,
    /// whatever it costs, so a plan whose one block exceeds the budget runs one
    /// block at a time rather than not at all.
    ///
    /// When measuring, **a phase with no figure yet is admitted only from a
    /// quiet moment**, and nothing of another phase joins it until the blocks
    /// admitted then have finished: its first figure is the epoch's peak over
    /// the quiet resident set divided by those blocks, the measurement a wave
    /// of one phase gave. More blocks of the same phase may join it as room
    /// frees, at the plan's charge; what they hold lands on the same peak and
    /// is divided among fewer blocks, which errs high. **No figure is learned
    /// from blocks of two phases in flight together**: the blocks of the two
    /// do not peak together, so no division of one peak between them is safe
    /// (an even share, or one in proportion to the plan's charges, taught the
    /// dearer phase a figure under what its blocks held — measured on the
    /// vessel pipeline at a third under for the tubeness phase and a fifth
    /// under for the equalisation, and the next wave broke the cap both times).
    fn admit(&mut self, id: usize, phase: usize, charge: Option<u64>) -> bool {
        let idle = self.flight.is_empty();
        let mut probe = false;
        let mut unmeasured = false;
        if self.sampler.is_some() {
            if idle {
                self.quiet(phase);
            } else if self.over {
                return self.wait(phase, "over the budget until nothing is in flight");
            } else if self.resident_over() {
                return self.wait(phase, "the resident set is over what is leased");
            }
            unmeasured = self.needs_probe(phase);
            let probing = self
                .epoch
                .as_ref()
                .is_some_and(|epoch| self.needs_probe(epoch.phase));
            if let Some(epoch) = self.epoch.as_mut() {
                if epoch.phase != phase {
                    if probing {
                        return self.wait(phase, "another phase's first blocks are measured");
                    }
                    if unmeasured {
                        return self
                            .wait(phase, "a phase with no figure starts from a quiet moment");
                    }
                    epoch.pure = false;
                } else if unmeasured && !epoch.finished_any {
                    probe = true;
                }
            }
        }
        let mut charge = charge.unwrap_or_else(|| self.charge(phase)).max(1);
        // The probe, and any block that joins it before it has finished.
        if unmeasured {
            charge = charge.saturating_mul(PROBE_HEADROOM);
        }
        let lease = match self.budget.try_acquire_reclaiming(charge) {
            Some(lease) => lease,
            None if idle => crate::budget::Lease::unbudgeted(),
            None => return self.wait(phase, "its charge does not fit"),
        };
        self.flight.insert(id, (phase, lease));
        if let Some(epoch) = self.epoch.as_mut() {
            if probe {
                epoch.probe.insert(id);
                epoch.probe_len = epoch.probe.len();
            }
            if epoch.pure {
                let of_phase = self
                    .flight
                    .values()
                    .filter(|(p, _)| *p == epoch.phase)
                    .count();
                epoch.most = epoch.most.max(of_phase);
            }
        }
        true
    }

    /// Whether the resident set, as last sampled, is over everything leased by
    /// more than a [`RESIDENT_SLACK`] share of the budget: a block holds more
    /// than it was charged. The blocks in flight cannot be stopped, but no more
    /// are admitted until one finishes ([`Self::done`] then leases what is
    /// missing), and the phase the epoch is measuring is charged at least what
    /// its blocks are holding now — which catches a phase whose figure is
    /// under what its blocks hold although it was never near the budget at
    /// that figure, so was never probed.
    fn resident_over(&mut self) -> bool {
        let Some(sampler) = &self.sampler else {
            return false;
        };
        let resident = sampler.latest();
        let leased = self.budget.in_use();
        if resident <= leased.saturating_add(self.budget.total() / RESIDENT_SLACK) {
            return false;
        }
        if let Some(epoch) = self.epoch.as_ref().filter(|epoch| epoch.pure) {
            let phase = epoch.phase;
            let of_phase = self.flight.values().filter(|(p, _)| *p == phase).count();
            let grown_cache = self
                .budget
                .opportunistic_in_use()
                .saturating_sub(epoch.cached);
            let held = resident
                .saturating_sub(epoch.resident)
                .saturating_sub(grown_cache);
            if of_phase > 0 {
                self.raise(phase, held / of_phase as u64, "holding");
            }
        }
        if admission_log() {
            eprintln!(
                "admission: resident {} MiB, {} MiB leased: over what is leased; {} in flight",
                resident >> 20,
                leased >> 20,
                self.flight.len()
            );
        }
        true
    }

    /// Raise `phase`'s figure to `per_block` if that is more, **never lowering
    /// it**: a phase with no figure yet takes one only above what the plan
    /// charges it, since a figure replaces the plan's charge.
    fn raise(&mut self, phase: usize, per_block: u64, how: &str) {
        let planned = self.planned.get(phase).copied().unwrap_or(0);
        let Some(seen) = self.seen.get_mut(phase) else {
            return;
        };
        let before = *seen;
        match *seen {
            Some(old) => *seen = Some(old.max(per_block)),
            None if per_block > planned => *seen = Some(per_block),
            None => {}
        }
        if admission_log() && before != *seen {
            eprintln!(
                "admission: phase {phase} raised to {} MiB a block ({how})",
                per_block >> 20
            );
        }
    }

    /// Whether `phase` must be measured from a quiet moment before more of
    /// its blocks run: it is near the budget and has no figure yet.
    fn needs_probe(&self, phase: usize) -> bool {
        self.gated.get(phase).copied().unwrap_or(false)
            && self.seen.get(phase).is_some_and(Option::is_none)
    }

    /// Refuse a block of `phase` for `why` (logged when asked).
    fn wait(&self, phase: usize, why: &str) -> bool {
        if admission_log() {
            eprintln!(
                "admission: a block of phase {phase} waits: {why} ({} in flight, {} MiB of {} \
                 MiB leased, charge {} MiB)",
                self.flight.len(),
                self.budget.in_use() >> 20,
                self.budget.total() >> 20,
                self.charge(phase) >> 20
            );
        }
        false
    }

    /// Block `id` finished: return its lease, and when measuring learn what
    /// its epoch says and check the resident set against what is leased.
    fn done(&mut self, id: usize) {
        let Some((phase, lease)) = self.flight.remove(&id) else {
            return;
        };
        drop(lease);
        let Some(sampler) = &self.sampler else {
            return;
        };
        if let Some(epoch) = self.epoch.as_mut() {
            epoch.finished_any = true;
            if epoch.pure && epoch.phase == phase {
                let grown_cache = self
                    .budget
                    .opportunistic_in_use()
                    .saturating_sub(epoch.cached);
                let held = sampler
                    .peak()
                    .saturating_sub(epoch.resident)
                    .saturating_sub(grown_cache);
                let seen = &mut self.seen[phase];
                let learned = if epoch.probe.remove(&id) {
                    // The phase's first figure, once every block of its probe
                    // has finished; a block's peak is anywhere in its life.
                    (epoch.probe.is_empty() && seen.is_none())
                        .then(|| held / epoch.probe_len.max(1) as u64)
                } else if seen.is_none() && !self.gated[phase] {
                    // A phase never probed, because it was not near the budget
                    // at the plan's charge: what its blocks held raises the
                    // figure when it is over that charge (`raise`), and is
                    // otherwise not taken.
                    let per_block = held / epoch.most.max(1) as u64;
                    (per_block > self.planned[phase]).then_some(per_block)
                } else {
                    // Later blocks of a pure epoch can only raise the figure:
                    // a block still running when the peak is read may not
                    // have reached its own.
                    seen.map(|_| held / epoch.most.max(1) as u64)
                };
                if let Some(per_block) = learned {
                    let before = *seen;
                    *seen = Some(seen.map_or(per_block, |old| old.max(per_block)));
                    if admission_log() && before != *seen {
                        eprintln!(
                            "admission: phase {phase} seen at {} MiB a block (held {} MiB over \
                             {} MiB at the quiet moment, {} in flight at most)",
                            per_block >> 20,
                            held >> 20,
                            epoch.resident >> 20,
                            epoch.most
                        );
                    }
                }
            }
        }
        // Between quiet moments: a resident set over everything leased is
        // memory no lease accounts for — a block over its charge, or the heap
        // grown — and is leased as such until the next quiet moment.
        let resident = crate::budget::resident_bytes().unwrap_or(0);
        if resident > self.budget.in_use() {
            crate::budget::release_freed_heap();
            let resident = crate::budget::resident_bytes().unwrap_or(0);
            let missing = resident.saturating_sub(self.budget.in_use());
            if missing > 0 && !self.flight.is_empty() {
                let raised = self
                    .unaccounted
                    .as_ref()
                    .map_or(0, crate::budget::Lease::bytes)
                    .saturating_add(missing);
                drop(self.unaccounted.take());
                match self.budget.try_acquire_reclaiming(raised) {
                    Some(lease) => self.unaccounted = Some(lease),
                    None => self.over = true,
                }
                if admission_log() {
                    eprintln!(
                        "admission: resident {} MiB, {} MiB over what is leased; {} in flight",
                        resident >> 20,
                        missing >> 20,
                        self.flight.len()
                    );
                }
            }
        }
    }
}

/// [`execute`], with the run's **CPU-seconds against its wall-seconds**.
///
/// **The question wall time cannot answer.** A run that takes ten seconds on a
/// pool of forty tells a caller nothing about whether it used the forty;
/// `CpuLedger::mean_cores_busy` is the mean number of cores actually kept busy,
/// and against `Hints::concurrency` it is the acceptance bar for every threading
/// change this crate makes — including whether a block is worth cutting into
/// slabs at all, which is only ever worth it when this figure is *below* the
/// pool.
///
/// **A wrapper rather than a change to `execute`, and the two readings are at
/// the run boundary rather than per phase.** Two reasons, both about not
/// perturbing the thing being measured. The instrument costs one small file read
/// and two integer parses — nothing at a boundary, far too much on a block — and
/// `crate::cpu`'s header records what happened the last time this project
/// allocated inside a timed region. And a per-phase figure needs a phase
/// *finish*, which this executor's task graph does not have a single point for;
/// inventing one to hang an instrument on would be changing the schedule to
/// measure it. Per-phase is the natural next step and it needs that boundary
/// first.
///
/// The ledger reads zero ticks where `/proc` is absent, which
/// [`crate::cpu::CpuTime::now`] reports as `None` and this folds to a recorded
/// zero — so a caller on such a machine sees `mean_cores_busy` of zero rather
/// than a plausible wrong number.
pub fn execute_accounted(
    strategy: &'static str,
    workflow: &Workflow,
    decomposition: &Decomposition,
    hints: &Hints,
    env: &dyn Environment,
) -> Result<(Stats, crate::cpu::CpuLedger)> {
    let before = crate::cpu::CpuTime::now();
    let started = std::time::Instant::now();
    let stats = execute_observed(strategy, workflow, decomposition, hints, env, &[])?;
    // **Both readings taken before anything is formatted or allocated.** The
    // ledger's `record` is two atomic adds.
    let elapsed = started.elapsed();
    let after = crate::cpu::CpuTime::now();
    let ledger = crate::cpu::CpuLedger::new();
    let ticks = match (before, after) {
        (Some(before), Some(after)) => after.since(before),
        _ => 0,
    };
    ledger.record(ticks, elapsed.as_nanos().min(u128::from(u64::MAX)) as u64);
    Ok((stats, ledger))
}

/// `execute`, with observers attached.
///
/// The listener set is **fixed for the run**: it is a slice, not a registry, so
/// there is nothing to lock on the event path and a listener cannot be added
/// half way through a run and then disagree with the log about what happened.
/// A listener that panics is disabled and counted in `Stats::listener_faults`;
/// a listener can never fail the run. See `listener` for the argument.
pub fn execute_observed(
    strategy: &'static str,
    workflow: &Workflow,
    decomposition: &Decomposition,
    hints: &Hints,
    env: &dyn Environment,
    listeners: &[Arc<dyn EventListener>],
) -> Result<Stats> {
    let work = vec![PhaseWork::Pixels; decomposition.n_phases()];
    execute_phases(
        strategy,
        workflow,
        decomposition,
        hints,
        env,
        listeners,
        &work,
    )
}

/// `execute_observed`, with each phase saying what it runs.
///
/// The one executor, over both kinds of phase. A phase that runs a
/// [`crate::fragment::FragmentOp`] is scheduled by the same ready heap, admitted
/// by the same priority key, ordered by the same task DAG and reported on the
/// same event stream — the only thing that differs is what one task does with
/// its block, which is the whole reason a fragment op is a separate trait rather
/// than a wider `BlockOp`.
///
/// `work` has one entry per phase and there is no default: a plan whose phases
/// do not all say what they run is a plan somebody has not finished writing.
pub fn execute_phases(
    strategy: &'static str,
    workflow: &Workflow,
    decomposition: &Decomposition,
    hints: &Hints,
    env: &dyn Environment,
    listeners: &[Arc<dyn EventListener>],
    work: &[PhaseWork<'_>],
) -> Result<Stats> {
    // The guard, on a decomposition this executor may not have chosen.
    decomposition.check()?;
    check_phase_work(decomposition, work)?;

    let slots = workflow.chain.slots();
    let order = decomposition.slot_order();
    if order != (0..slots.len()).collect::<Vec<_>>() {
        return Err(Error::InvalidArgument(format!(
            "decomposition partitions the chain into slot order {order:?}, which is not the \
             chain's own order 0..{}. A decomposition may partition; it may never reorder or \
             drop an op.",
            slots.len()
        )));
    }
    // Image 0 only. What the *later* images are shaped like is the phases' own
    // business now, and an environment that cannot host a phase which changes
    // shape says so from `prepare` — where it knows what it allocated — rather
    // than here, where the old whole-plan equality made every such plan
    // unrunnable for every environment.
    if decomposition.volume != workflow.shape || decomposition.volume != env.volume() {
        return Err(Error::InvalidArgument(format!(
            "volume disagreement: workflow {:?}, decomposition {:?}, environment {:?}",
            workflow.shape,
            decomposition.volume,
            env.volume()
        )));
    }
    // The ops' own guard on the plan. It is here rather than in
    // `Decomposition::check` because this is the first place that holds both the
    // plan and the implementations; see `check_block_constraints`.
    check_block_constraints(&workflow.chain, decomposition)?;
    // The same arrangement for the element type: declared by the op, folded by
    // the chain, and re-checked here because a plan whose images are the wrong
    // width would otherwise be discovered one block at a time.
    check_dtypes(&workflow.chain, decomposition, work)?;
    // And the same arrangement for the extent. It is not the per-block
    // comparison `run_task` makes — that one an op may answer out of the plan,
    // by taking `Placement::writes` — it is the same question at whole-volume
    // scale with the plan's answer withheld, which is the one form of it no op
    // can answer from the plan. See `check_output_shapes`.
    check_output_shapes(&workflow.chain, decomposition, work)?;
    // And the same arrangement for the images a phase reads besides its own
    // input. **Before `prepare` and before the graph**: a forward reference is
    // a plan that is not a plan, and it is refused by name here rather than
    // becoming a missing dependency edge or a block asking for an image nothing
    // has written.
    check_source_images(&workflow.chain, decomposition)?;
    env.prepare(decomposition)?;
    // Once, before any task, and by the executor rather than by each op: a
    // stream must exist before a block writes to it, and a declaration inside
    // `apply` would be a declaration repeated once per block on the hot path.
    // The *lifecycle* is still the op's, which is the part that is a decision.
    for entry in work {
        if let PhaseWork::Fragments(op) = entry {
            for output in op.outputs() {
                env.declare_sidecar(&output.stream, output.lifecycle)?;
            }
        } else if let PhaseWork::IterateReduce(op) = entry {
            env.declare_sidecar(op.state_stream(), op.state_lifecycle())?;
        }
    }
    // The same arrangement for the arrays an op writes beside its result: the
    // array exists before the first block writes into it, and it is declared
    // once rather than once per block.
    let side_outputs = side_outputs_per_phase(decomposition, &slots, work)?;
    for phase in &side_outputs {
        for output in phase {
            env.declare_side_output(output)?;
        }
    }
    let declared_side = distinct_side_outputs(&side_outputs)?;

    let graph = TaskGraph::build(decomposition);
    graph
        .dependencies_cover_reads(decomposition)
        .map_err(Error::InvalidArgument)?;

    let events = Dispatch::new(listeners);
    let n_phases = decomposition.n_phases();
    let concurrency = hints.concurrency.max(1);
    // Serial when one worker is asked for, and a *shared* pool otherwise.
    // Building a `rayon::ThreadPool` spawns and joins that many OS threads, and
    // `execute` is called thousands of times by the conformance sweep, so a
    // fresh pool per call was the dominant cost of the suite.
    let pool = (concurrency > 1)
        .then(|| worker_pool(concurrency))
        .transpose()?;

    let mut admission = hints.memory.as_ref().map(|budget| {
        Admission::new(
            budget.clone(),
            &workflow.chain,
            decomposition,
            work,
            concurrency,
        )
    });

    let mut indegree: Vec<usize> = graph.tasks.iter().map(Task::n_dependencies).collect();
    let dependents = graph.dependents();
    // An iterative phase runs as a whole, so its tasks never enter the ready
    // heap: every block of substage `k+1` reads cores its neighbours wrote at
    // `k`, so the blocks advance in lockstep and there is nothing to interleave.
    // What is tracked instead is how many of the phase's tasks have become ready,
    // and the phase runs when all of them have.
    //
    // **This cannot deadlock.** A task of phase `p` waits only on phase `p-1`, so
    // holding phase `p`'s tasks back blocks nothing that phase `p`'s tasks need;
    // phase 0's tasks are ready from the start, and the property carries forward.
    let iterative: Vec<bool> = work.iter().map(|entry| entry.is_iterative()).collect();
    let mut iterative_ready: Vec<usize> = vec![0; n_phases];
    let mut iterative_run: Vec<bool> = vec![false; n_phases];
    // A **barrier** phase is held back by the same mechanism, and this gate is
    // **the only thing enforcing a barrier in this executor** — the
    // `blocks x blocks` edges that once enforced it too are gone, and
    // `TaskGraph::barriers` has the measurement that removed them.
    //
    // A barrier phase's own `deps` are the ordinary region-derived ones — its
    // blocks fetch their own cores — so they go to zero long before the phase
    // below has finished. The condition below is therefore **stated rather than
    // derived**: every earlier phase's remaining count is zero.
    //
    // **Earlier phases and not only `p-1`, and the difference is unobservable.**
    // A `FragmentInput` may name a stream written further back. In any plan that
    // passed `Decomposition::check` the two conditions are the same moment,
    // because every task has a non-empty valid region and those regions tile, so
    // all of `p-1` done implies all of `p-2` done — mutating this to `p-1` alone
    // was tried against a three-phase plan whose barrier reduces over phase 0's
    // stream and **nothing failed**. It is written broadly anyway, at one
    // comparison per phase per wave, so that the line says the property rather
    // than depending on a proof in another file.
    //
    // It cannot deadlock, on the argument written above for an iterative phase:
    // a task of phase `p` waits only on earlier phases.
    let barrier: Vec<bool> = decomposition
        .phases
        .iter()
        .map(|phase| phase.barrier)
        .collect();
    let mut barrier_held: Vec<Vec<usize>> = vec![Vec::new(); n_phases];
    let mut barrier_released: Vec<bool> = vec![false; n_phases];
    // One blob per phase, empty for every phase whose op takes the default
    // `reduce` and for every phase that is not a barrier.
    let mut reduced: Vec<Arc<[u8]>> = vec![Arc::from(Vec::new()); n_phases];
    // A heap rather than a sorted vector: the ready set is re-ranked on every
    // wave, and re-sorting it was O(waves x ready x log ready) — around 3 x 10^8
    // comparisons at full scale, which would have made the *scheduler* the
    // bottleneck of a simulation whose whole point is to be free.
    let mut ready: BinaryHeap<Reverse<([usize; 5], usize)>> = BinaryHeap::new();
    for id in 0..graph.len() {
        if indegree[id] == 0 {
            admit(
                &graph.tasks[id],
                hints,
                &iterative,
                &barrier,
                &mut ready,
                &mut iterative_ready,
                &mut barrier_held,
                &barrier_released,
            );
        }
    }
    // How many substages each phase ran. Zero for every phase that is not an
    // iteration, which is what a phase with no loop in it took.
    let mut substages: Vec<usize> = vec![0; n_phases];
    // And how much each of them changed. Empty for the same phases, and for a
    // phase whose environment holds no values to difference; see `Stats`.
    let mut substage_changes: Vec<Vec<u64>> = vec![Vec::new(); n_phases];
    let mut phase_remaining: Vec<usize> = (0..n_phases)
        .map(|phase| graph.tasks_in_phase(phase).len())
        .collect();
    let mut phase_started = vec![false; n_phases];
    let mut written: Vec<Vec<Vec<(usize, usize)>>> = vec![Vec::new(); n_phases];
    // Beside `written`, and checked the same way: what a block contributed to
    // each side output. Keyed by name because a side output is addressed by
    // name and may be written by more than one phase.
    let mut side_written: BTreeMap<String, Vec<Vec<(usize, usize)>>> = declared_side
        .iter()
        .map(|output| (output.name.clone(), Vec::new()))
        .collect();
    let mut phase_bytes: Vec<u64> = vec![0; n_phases];
    let mut done = 0usize;
    let mut short_circuited = 0usize;

    let mut prepared_tasks = BTreeMap::new();
    // Images whose last reader has finished but whose writer has not, with the
    // reader that freed them.
    let mut deferred_discards: Vec<(usize, usize)> = Vec::new();
    // The blocks in flight report here when they finish. With one worker there
    // is no pool, and a block runs where it is admitted.
    let serial = pool.is_none();
    let serial_pool;
    let scope_pool: &rayon::ThreadPool = match pool.as_deref() {
        Some(pool) => pool,
        None => {
            serial_pool = worker_pool(1)?;
            &serial_pool
        }
    };
    let (sender, receiver) = std::sync::mpsc::channel::<Finished>();
    let mut finished_here: std::collections::VecDeque<Finished> = Default::default();
    let mut in_flight = 0usize;
    // Threads the tasks in flight run beyond their own one: `slabs - 1` each,
    // by task. See the note at the slab allotment below.
    let mut slab_extra = 0usize;
    let mut slab_extra_of: std::collections::HashMap<usize, usize> = Default::default();
    let limits = max_in_flight_per_phase(&workflow.chain, decomposition);
    let mut phase_in_flight = vec![0usize; n_phases];
    let mut admitted_so_far = 0usize;
    let mut failure: Option<(usize, Error)> = None;
    let mut panicked: Option<Box<dyn std::any::Any + Send>> = None;
    let (graph_ref, slots_ref, events_ref) = (&graph, &slots, &events);
    scope_pool.in_place_scope(|scope| -> Result<()> {
        while done < graph.len() {
            if (failure.is_some() || panicked.is_some()) && in_flight == 0 {
                break;
            }
            // **The gate, and the one thing that goes in the gap it creates.**
            // Every earlier phase has finished and no block of this phase has
            // started. That is the only moment at which the fragment set is complete
            // and untouched, so it is where `FragmentOp::reduce` runs: once, for the
            // phase, rather than once per block from inside `apply` where the op
            // would have nowhere to put the answer and would re-derive it `blocks`
            // times.
            //
            // Then the held tasks join the ready heap like any others. They are
            // ranked by the same priority key, popped in the same waves and run
            // concurrently with each other and with whatever else is ready: a
            // barrier constrains when a phase may *start*, not how it runs. Anything
            // admitted after this point goes straight to the heap, because `admit`
            // consults `barrier_released`.
            for phase in 0..n_phases {
                if !barrier[phase]
                    || barrier_released[phase]
                    || (0..phase).any(|earlier| phase_remaining[earlier] > 0)
                {
                    continue;
                }
                reduced[phase] = Arc::from(reduce_phase(decomposition, phase, work, env)?);
                barrier_released[phase] = true;
                for id in std::mem::take(&mut barrier_held[phase]) {
                    ready.push(Reverse((priority_key(&graph.tasks[id], hints), id)));
                }
            }
            // An iterative phase whose every task is ready runs now, as a whole,
            // before anything is popped: it is a barrier by construction and there is
            // no benefit to interleaving other work around it in a serial executor.
            let pending = (0..n_phases).find(|&phase| {
                iterative[phase]
                    && !iterative_run[phase]
                    && iterative_ready[phase] == graph.tasks_in_phase(phase).len()
            });
            let completed: Vec<(usize, TaskOutcome)> = match pending {
                Some(phase) if in_flight == 0 => {
                    iterative_run[phase] = true;
                    if !phase_started[phase] {
                        phase_started[phase] = true;
                        events.emit(Event::PhaseStarted { phase });
                    }
                    for task in graph.tasks_in_phase(phase) {
                        events.emit(Event::TaskAdmitted {
                            phase,
                            index: task.index,
                        });
                    }
                    let (ran, changes, outcomes) = match &work[phase] {
                        PhaseWork::Iterate(op) => run_iterative_phase(
                            &graph,
                            phase,
                            decomposition,
                            *op,
                            env,
                            &events,
                            n_phases,
                            pool.as_deref(),
                        )?,
                        PhaseWork::IterateReduce(op) => run_iterative_reduce_phase(
                            &graph,
                            phase,
                            decomposition,
                            *op,
                            env,
                            &events,
                            pool.as_deref(),
                        )?,
                        _ => unreachable!("`iterative` is derived from `work`"),
                    };
                    substages[phase] = ran;
                    substage_changes[phase] = changes;
                    graph
                        .tasks_in_phase(phase)
                        .iter()
                        .map(|task| task.id)
                        .zip(outcomes)
                        .collect()
                }
                _ => {
                    // **Blocks stream.** As many ready blocks are admitted as there
                    // are free workers and room under the budget; then the loop
                    // waits for one to finish, and the next round admits into the
                    // room it left. Nothing waits for the slowest block of a wave.
                    //
                    // Nothing is admitted while an iterative phase is pending (it
                    // runs as a whole once the blocks in flight have finished) or
                    // after a block has failed (the run stops once they have).
                    let admitting = pending.is_none() && failure.is_none() && panicked.is_none();
                    if admitting && in_flight == 0 && ready.is_empty() {
                        return Err(Error::InvalidArgument(format!(
                        "task graph stalled after {done} of {} tasks; this is a dependency cycle, \
                         which a phase-layered DAG cannot have unless the graph was built wrongly",
                        graph.len()
                    )));
                    }
                    let mut admitted = Vec::new();
                    if admitting {
                        let free = concurrency.saturating_sub(in_flight);
                        // Ready means all declared metadata dependencies are
                        // durable. Bound lookahead to the free workers; cache
                        // decisions until the task is admitted.
                        if free > 0
                            && work
                                .iter()
                                .any(|w| matches!(w, PhaseWork::Fragments(op) if op.prepares()))
                        {
                            let mut candidates = Vec::new();
                            for _ in 0..free.min(ready.len()) {
                                candidates.push(ready.pop().unwrap());
                            }
                            prepared_tasks
                                .retain(|id, _| candidates.iter().any(|key| key.0 .1 == *id));
                            for key in &candidates {
                                let id = key.0 .1;
                                if let PhaseWork::Fragments(op) = &work[graph.tasks[id].phase] {
                                    if op.prepares() && !prepared_tasks.contains_key(&id) {
                                        let task = &graph.tasks[id];
                                        let prepared = prepare_fragment_task(
                                            task,
                                            decomposition,
                                            *op,
                                            env,
                                            &events,
                                            &reduced[task.phase],
                                        )?;
                                        prepared_tasks.insert(id, prepared);
                                    }
                                }
                            }
                            ready.extend(candidates);
                        }
                        while in_flight + admitted.len() + slab_extra < concurrency {
                            let Some(&Reverse((_, id))) = ready.peek() else {
                                break;
                            };
                            // An op that says how many of its blocks can usefully run at
                            // once (one device) is held to it.
                            if limits[graph.tasks[id].phase].is_some_and(|limit| {
                                phase_in_flight[graph.tasks[id].phase] >= limit
                            }) {
                                break;
                            }
                            if let Some(admission) = admission.as_mut() {
                                // Only completed tasks may shed their compute/scratch
                                // reservation. Active tasks retain the conservative
                                // phase charge even with small reads.
                                let phase = graph.tasks[id].phase;
                                let charge = prepared_tasks.get(&id).map(|p| {
                                    p.completion_charge.unwrap_or_else(|| {
                                        admission
                                            .charge(phase)
                                            .saturating_sub(p.saved_source_bytes)
                                            .max(1)
                                    })
                                });
                                if !admission.admit(id, phase, charge) {
                                    break;
                                }
                            }
                            ready.pop();
                            phase_in_flight[graph.tasks[id].phase] += 1;
                            admitted.push(id);
                        }
                    }

                    for &id in &admitted {
                        let phase = graph.tasks[id].phase;
                        if !phase_started[phase] {
                            phase_started[phase] = true;
                            events.emit(Event::PhaseStarted { phase });
                            // **Declare the phase's reads, once, in plan order.**
                            //
                            // Here rather than per admission because the rank *is*
                            // the plan's order and does not change as blocks are
                            // dispatched — re-submitting each round would re-rank on
                            // what has just run, which is recency, and
                            // `Environment::prefetch` documents why that is the one
                            // thing the rank must not be. The environment truncates
                            // to its own lookahead; nothing is predicted, since
                            // these are the reads the plan will make.
                            //
                            // Advisory in the strongest sense: the default
                            // implementation does nothing, an error here would be
                            // an error about a fetch nobody has waited for, and a
                            // demand read serves every one of these anyway. So it
                            // is not allowed to fail the run.
                            //
                            // **Image `phase` only, which is a stated limitation.**
                            // The images a source leaf reads
                            // (`PhaseDecomposition::source_images`) are not declared
                            // here: a source arm's regions are that leaf's, not this
                            // phase's, so declaring them means asking each leaf what
                            // it will read — worth doing, with a measurement rather
                            // than a guess.
                            if hints.prefetch_depth > 0
                                && !matches!(&work[phase],
                            PhaseWork::Fragments(op) if op.prepares())
                            {
                                let regions: Vec<Region> = graph
                                    .tasks_in_phase(phase)
                                    .iter()
                                    .map(|task| task.geometry.source.clone())
                                    .collect();
                                let _ = env.prefetch(phase, &regions);
                            }
                        }
                        events.emit(Event::TaskAdmitted {
                            phase,
                            index: graph.tasks[id].index,
                        });
                    }

                    if hints.prefetch_depth > 0 {
                        let mut requests = BTreeMap::<usize, Vec<(u32, Region)>>::new();
                        for &id in &admitted {
                            let Some(p) = prepared_tasks.get(&id) else {
                                continue;
                            };
                            use crate::fragment::BlockPreparation;
                            if matches!(&p.decision, BlockPreparation::Complete { .. }) {
                                continue;
                            }
                            let task = &graph.tasks[id];
                            let phase = &decomposition.phases[task.phase];
                            let rank = id.min(u32::MAX as usize) as u32;
                            if phase.reads_input_image {
                                requests
                                    .entry(task.phase)
                                    .or_default()
                                    .push((rank, task.geometry.source.clone()));
                            }
                            match &p.decision {
                                BlockPreparation::ReadWindows(windows) => {
                                    for w in windows {
                                        requests
                                            .entry(w.image)
                                            .or_default()
                                            .push((rank, w.region.clone()));
                                    }
                                }
                                BlockPreparation::Run => {
                                    for &image in &phase.source_images {
                                        requests
                                            .entry(image)
                                            .or_default()
                                            .push((rank, task.geometry.source.clone()));
                                    }
                                }
                                BlockPreparation::Complete { .. } => unreachable!(),
                            }
                        }
                        for (image, regions) in requests {
                            let _ = env.prefetch_prepared(image, &regions);
                        }
                    }

                    // Admitted tasks not yet started, this one included: each
                    // will need its own thread, so none of them may be spent as
                    // another's slab.
                    let mut admitted_left = admitted.len();
                    for id in admitted {
                        let phase = graph.tasks[id].phase;
                        // **The planner's rule, evaluated per phase and nowhere
                        // else.** `n_blocks` is the phase's own lattice, from the
                        // plan rather than from how many tasks happen to be ready:
                        // the question the rule answers is "does this lattice leave
                        // workers parked", which is a property of the plan and must
                        // give the same answer whatever order the heap emptied in.
                        // On a plan with work for every worker this is `1` and the
                        // block runs exactly as it did before slabs existed.
                        //
                        // **One budget, not two, and it is a clamp.** The design
                        // note's §10 flags that threads spawned inside a task are
                        // not the pool's, so `n_blocks x slabs` could exceed the
                        // machine with nothing noticing. One phase's blocks spend
                        // at most `concurrency` threads (`floor(concurrency / n)`
                        // slabs for each of at most `n`), but pipelined phases do
                        // not add up that way: the tail of a four-block phase at
                        // two slabs each and the head of a two-block phase at four
                        // run together and ask for more than the pool. So the
                        // threads in flight — one per task plus `slab_extra` — are
                        // held to `concurrency`: a task gets the slabs it is
                        // offered only as far as they fit beside every task
                        // already running and every one admitted with it, and
                        // admission above counts the extra threads too. Slicing is
                        // bit-identical, so this changes speed and never values.
                        let offered = hints
                            .slab_policy
                            .slabs_for(concurrency, decomposition.phases[phase].blocks.len());
                        let slabs = slab_allotment(
                            offered,
                            concurrency,
                            in_flight + admitted_left,
                            slab_extra,
                        );
                        slab_extra += slabs - 1;
                        slab_extra_of.insert(id, slabs - 1);
                        admitted_left -= 1;
                        let prepared = prepared_tasks.remove(&id);
                        let reduced_here = Arc::clone(&reduced[phase]);
                        let order = admitted_so_far;
                        admitted_so_far += 1;
                        in_flight += 1;
                        let run = move || {
                            run_task(
                                &graph_ref.tasks[id],
                                decomposition,
                                slots_ref,
                                &work[phase],
                                env,
                                events_ref,
                                n_phases,
                                &reduced_here,
                                slabs,
                                prepared.as_ref(),
                            )
                        };
                        if serial {
                            // One worker: the block runs here, now, as it always
                            // has, and a panic unwinds straight through.
                            finished_here.push_back((id, order, Ok(run())));
                        } else {
                            let sender = sender.clone();
                            scope.spawn(move |_| {
                                let outcome =
                                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
                                // The receiver outlives the scope.
                                let _ = sender.send((id, order, outcome));
                            });
                        }
                    }

                    let mut gathered = Vec::new();
                    if in_flight > 0 {
                        let mut finished = Vec::new();
                        if serial {
                            finished.extend(finished_here.drain(..));
                        } else {
                            finished.push(next_finished(&receiver));
                            finished.extend(receiver.try_iter());
                        }
                        for (id, order, outcome) in finished {
                            in_flight -= 1;
                            slab_extra -= slab_extra_of.remove(&id).unwrap_or(0);
                            phase_in_flight[graph.tasks[id].phase] -= 1;
                            if let Some(admission) = admission.as_mut() {
                                admission.done(id);
                            }
                            match outcome {
                                Ok(Ok(outcome)) => gathered.push((id, outcome)),
                                // The first block admitted among those that failed
                                // decides the error, as the first of a wave did.
                                Ok(Err(error)) => {
                                    if failure.as_ref().is_none_or(|(first, _)| order < *first) {
                                        failure = Some((order, error));
                                    }
                                }
                                Err(payload) => {
                                    panicked.get_or_insert(payload);
                                }
                            }
                        }
                    }
                    if failure.is_some() || panicked.is_some() {
                        // Stop: no completion is recorded once a block has failed.
                        gathered.clear();
                    }
                    gathered
                }
            };

            for (id, outcome) in completed {
                let phase = graph.tasks[id].phase;
                for (name, region) in &outcome.side_written {
                    side_written
                        .get_mut(name)
                        .expect("every side output a task writes was declared")
                        .push(region.ranges());
                }
                written[phase].push(region_to_ranges(&outcome.valid));
                phase_bytes[phase] += outcome.valid.voxels() as u64
                    * decomposition.dtype_at(phase + 1).size_of() as u64;
                if outcome.short_circuited {
                    short_circuited += 1;
                }
                phase_remaining[phase] -= 1;
                if phase_remaining[phase] == 0 {
                    // Every image whose **last** reader is this phase is now dead.
                    //
                    // The last reader rather than "the image `phase` reads": a
                    // source leaf gives an image a second reader further on, and
                    // freeing it here would free something still wanted.
                    // `images_dead_after` answers `[phase]` for every plan without
                    // one, so nothing else changes.
                    //
                    // The saving is the whole point of `Visibility`: without this an
                    // `N`-phase chain holds `N + 1` full images for the length of
                    // the run, and only ever two of them are live.
                    //
                    // `Internal` **or** released, with `keep_images` winning over
                    // both, is `Decomposition::image_freeable`, and it is asked
                    // there rather than here so that the residency walks that
                    // predict this moment cannot answer it differently. The phase
                    // goes with the image, so that a reader who wanted it back is
                    // told which `keep_images` entry they needed rather than only
                    // that it is gone.
                    //
                    // **And only once the phase that writes it has finished too.**
                    // A reader depends on the writer's blocks it reads, not on all
                    // of them: a phase that reads part of its input (a crop) can
                    // finish while a block writing the rest is still in flight, and
                    // freeing the image under that block fails its write.
                    deferred_discards.extend(
                        decomposition
                            .images_freed_after(phase, &hints.release_images, &hints.keep_images)
                            .into_iter()
                            .map(|image| (image, phase)),
                    );
                    let mut still_deferred = Vec::new();
                    for (image, reader) in std::mem::take(&mut deferred_discards) {
                        let writer = image.checked_sub(1).filter(|&writer| writer < n_phases);
                        if writer.is_some_and(|writer| phase_remaining[writer] > 0) {
                            still_deferred.push((image, reader));
                        } else {
                            env.discard_image_after(image, reader)?;
                        }
                    }
                    deferred_discards = still_deferred;
                    if work[phase].writes_an_image() {
                        // A phase that wrote no image has nothing to flush and
                        // nothing to materialise, and saying otherwise would put a
                        // byte count on the stream for bytes never written.
                        env.finish(phase + 1)?;
                        events.emit(Event::Materialised {
                            phase,
                            image: phase + 1,
                            bytes: phase_bytes[phase],
                            intermediate: phase + 1 < n_phases,
                        });
                    }
                    if let PhaseWork::Fragments(op) = &work[phase] {
                        // The guard on the side this phase's output is actually on.
                        // The tiling check below runs over valid regions, which for
                        // a fragment phase are the cores and therefore tile
                        // whatever happened; this is the check that can fail.
                        //
                        // A later barrier that reduces over this phase's stream runs
                        // the same check again from `reduce_phase`, and that
                        // repetition is deliberate — see `reduce_phase`'s own doc
                        // for what it costs and why the alternatives are worse. This
                        // is the copy that runs for a phase *no* barrier reads, and
                        // the copy that fails at the phase which made the hole
                        // rather than at whatever comes after it.
                        super::fragment::check_fragment_coverage(env, decomposition, phase, *op)?;
                    }
                }
                for &next in &dependents[id] {
                    indegree[next] -= 1;
                    if indegree[next] == 0 {
                        admit(
                            &graph.tasks[next],
                            hints,
                            &iterative,
                            &barrier,
                            &mut ready,
                            &mut iterative_ready,
                            &mut barrier_held,
                            &barrier_released,
                        );
                    }
                }
                done += 1;
            }
        }
        Ok(())
    })?;
    if let Some(payload) = panicked {
        std::panic::resume_unwind(payload);
    }
    if let Some((_, error)) = failure {
        return Err(error);
    }

    // The guard again, on what was *actually* written rather than on what the
    // decomposition promised. A decomposition that tiles and an executor that
    // wrote something else would otherwise agree. Against **each phase's own**
    // volume, which is the image it wrote.
    for (phase, boxes) in written.iter().enumerate() {
        boxes_tile_exactly(boxes, &decomposition.phases[phase].volume()).map_err(|err| {
            Error::InvalidArgument(format!(
                "phase {phase}: the regions the executor actually wrote do not tile the \
                 volume: {err}"
            ))
        })?;
    }

    // And the same guard on the side outputs, which is what makes
    // `BlockOp::side_region` safe to default: a mapping of the wrong rank, one
    // that leaves a hole, or one that lands two blocks on top of each other
    // fails the run rather than half-filling an array nobody looks at until
    // later. The predicate is rank-generic, so a rank-2 table is checked exactly
    // as a rank-3 volume is.
    for output in &declared_side {
        let boxes = &side_written[&output.name];
        boxes_tile_exactly(boxes, &output.shape).map_err(|err| {
            Error::InvalidArgument(format!(
                "side output {:?} ({:?}, {}): the regions the executor actually wrote do not \
                 tile it: {err}",
                output.name,
                output.shape,
                output.dtype.numpy_name()
            ))
        })?;
    }

    let (reads, writes, read_voxels, write_voxels, chunks_read, estimated_work, peak) =
        env.counters().snapshot();
    let (side_writes, _, side_bytes_written) = env.counters().side_snapshot();
    let (sidecar_writes, sidecar_reads, sidecar_bytes_written, sidecar_bytes_read) =
        env.counters().sidecar_snapshot();
    let (sidecar_listings, sidecar_keys_listed) = env.counters().listing_snapshot();
    let blocks_visited = events.log().op_sequence_per_block().len();
    let blocks_admitted = events.log().blocks_admitted().len();
    let listener_faults = events.faults();
    let log = events.into_log();
    Ok(Stats {
        strategy,
        decomposition_fingerprint: decomposition.fingerprint(),
        phases: n_phases,
        tasks: graph.len(),
        tasks_short_circuited: short_circuited,
        ops_applied: env
            .counters()
            .ops_applied
            .load(std::sync::atomic::Ordering::SeqCst) as usize,
        blocks_visited,
        blocks_admitted,
        fragment_applications: env
            .counters()
            .fragment_applications
            .load(std::sync::atomic::Ordering::SeqCst),
        materialisations: written
            .iter()
            .take(n_phases.saturating_sub(1))
            .map(|boxes| boxes.len())
            .sum(),
        substages,
        substage_changes,
        reads,
        writes,
        read_voxels,
        write_voxels,
        chunks_read,
        side_writes,
        side_bytes_written,
        slabs_run: env
            .counters()
            .slabs_run
            .load(std::sync::atomic::Ordering::SeqCst),
        blocks_sliced: env
            .counters()
            .blocks_sliced
            .load(std::sync::atomic::Ordering::SeqCst),
        sidecar_reads,
        sidecar_writes,
        sidecar_bytes_read,
        sidecar_bytes_written,
        sidecar_listings,
        sidecar_keys_listed,
        peak_resident_bytes: peak,
        estimated_work,
        listener_faults,
        log,
    })
}

/// A barrier phase's reduction: computed **once for the phase**, in the gap the
/// barrier creates.
///
/// Public because two schedulers need it and there must not be two copies.
/// `execute_phases` calls it when its gate opens; a distributed worker calls it
/// on the first task it is handed of a barrier phase. Both reach the same moment
/// — every earlier phase complete, no block of this one started — and both must
/// therefore reach the same bytes.
///
/// # Every node computes this, and nothing transports it
///
/// A distributed run does **not** ship the blob. It does not need to: the blob
/// is *derived* from the fragment set rather than observed, the fragment set is
/// already on storage every node can read, and
/// [`PhaseView`](crate::fragment::PhaseView) walks the lattice in an order that
/// is a function of the plan. So every worker that runs this over the same
/// complete set gets byte-identical bytes with no agreement protocol, no
/// election, and nothing added to a coordinator whose whole design is that it
/// holds no data. `docs/design/barriers.md` §9 has the measurement and the two
/// arms it was decided between.
///
/// What that costs is `nodes` reads of the fragment set and `nodes` folds
/// instead of one of each — and the count is the point: **`nodes` is set by the
/// machines a caller has, not by how finely they cut the volume.** The whole
/// case against re-deriving per block was that the multiplier was `blocks`,
/// which a caller raises to make a stage fit in memory. This multiplier does not
/// move when they do.
///
/// # The set is checked before it is reduced
///
/// A reduction over a partial fragment set is the plausible-wrong-answer shape
/// this feature exists to remove, so the completeness the barrier promises is
/// **verified** rather than assumed, for every declared input stream whose
/// producer said [`Coverage::EveryBlock`](crate::fragment::Coverage). In-process
/// that guard has always run at the end of the producing phase; in a distributed
/// run nothing ran it, because `execute_task_of` is per task and there is no
/// end-of-phase moment on a worker. Running it here closes that gap and catches
/// the one failure mode this design has: a sidecar store that is not in fact
/// shared between nodes, where each worker would otherwise reduce over its own
/// fragments and answer plausibly and differently on every machine.
///
/// In a single-node run that check is the *second* one on the same stream —
/// `execute_phases` already ran it when the producing phase's last task
/// completed — and **the duplication is kept deliberately**, at one extra
/// listing per producing phase returning one key per block. The check cannot
/// simply move here: `execute_phases` checks *every* fragment phase, including
/// those no barrier reduces over, and it checks at the phase that made the hole
/// rather than at whatever runs next. Nor can it be conditionally skipped on a
/// caller-supplied "already verified" set, which would turn a guard against a
/// plausible wrong answer into something a caller switches off by getting one
/// argument wrong, on the path where nothing else runs it at all.
///
/// The extra listing is `O(blocks)` keys against a phase that irreducibly
/// writes `blocks` fragments and reads at least `blocks` more, so the ratio is
/// fixed as a caller cuts more finely. `Stats::sidecar_listings` and
/// `sidecar_keys_listed` report both figures so callers can inspect the
/// listing count against the block count.
///
/// Refuses a phase the plan does not mark as a barrier: without one there is no
/// moment at which the fragment set is complete, so there is nothing well
/// defined to compute.
pub fn reduce_phase(
    decomposition: &Decomposition,
    phase: usize,
    work: &[PhaseWork<'_>],
    env: &dyn Environment,
) -> Result<Vec<u8>> {
    if !decomposition
        .phases
        .get(phase)
        .map(|entry| entry.barrier)
        .unwrap_or(false)
    {
        return Err(Error::InvalidArgument(format!(
            "phase {phase} is not a barrier, so there is no moment at which its fragment \
             set is complete and nothing well defined for `FragmentOp::reduce` to be \
             computed over. A reduction taken at any other moment is taken over whatever \
             fragments happened to exist."
        )));
    }
    let PhaseWork::Fragments(op) = &work[phase] else {
        return Ok(Vec::new());
    };
    let inputs = op.inputs();
    // The completeness the barrier promises, verified. Only for a stream whose
    // producer declared every-block coverage: where a hole is legitimate there
    // is nothing to compare against, and the op decides what absence means.
    //
    // **Grouped by producing phase, and checked once per phase rather than once
    // per input.** `check_fragment_coverage` lists *every* output stream of the
    // op it is handed, so one call already covers each of that producer's
    // streams whichever input brought us here. Run per input it repeated the
    // whole check — and every listing in it — once for each stream this barrier
    // reads from that phase, and a listing returns one key per block. So the
    // duplicated cost was the product of two figures the caller sets: how many
    // streams the op joins and how finely the volume is cut. Grouping removes
    // the first factor outright.
    let mut by_producer: BTreeMap<usize, Vec<&str>> = BTreeMap::new();
    for input in &inputs {
        let Some(PhaseWork::Fragments(producer)) = work.get(input.phase) else {
            continue;
        };
        let declares_every_block = producer
            .outputs()
            .iter()
            .any(|out| out.stream == input.stream && out.coverage == Coverage::EveryBlock);
        if !declares_every_block {
            continue;
        }
        by_producer
            .entry(input.phase)
            .or_default()
            .push(&input.stream);
    }
    for (from, streams) in &by_producer {
        let Some(PhaseWork::Fragments(producer)) = work.get(*from) else {
            continue;
        };
        super::fragment::check_fragment_coverage(env, decomposition, *from, *producer).map_err(
            |err| {
                Error::InvalidArgument(format!(
                    "phase {phase}: fragment op {:?} declares a barrier and is about to \
                     reduce over stream(s) {streams:?} from phase {from}, and that phase's \
                     fragment set is not complete: {err} A barrier is the statement that \
                     every block of the phase below has finished, so a hole here is either a \
                     scheduler that released this phase early or — in a distributed run — a \
                     sidecar store that is not actually shared between nodes, in which case \
                     every worker would reduce over its own fragments and answer plausibly \
                     and differently on each machine.",
                    op.name(),
                ))
            },
        )?;
    }
    let streams: BTreeMap<String, usize> = inputs
        .into_iter()
        .map(|input| (input.stream, input.phase))
        .collect();
    let view =
        super::fragment::PhaseView::new(phase, &decomposition.phases[phase].grid, env, streams);
    let answer = op.reduce(&view)?;
    // **`SeamFold::Unordered` is checked here too, and for the same reason it is
    // checked per block** — see `run_fragment_task`. The lattice is walked
    // row-major, which is one order out of many, and two different lattices walk
    // two different ones. Skipped for a one-block lattice, which has no order.
    //
    // It is *not* what makes two nodes agree — they walk the same lattice, so
    // they see the same order and agree for any deterministic op, associative or
    // not. This is about two *lattices*, which is decomposition invariance.
    if op.seam_fold() == Some(SeamFold::Unordered) && view.blocks().len() > 1 {
        let again = op.reduce(&view.reversed())?;
        if again != answer {
            return Err(Error::InvalidArgument(format!(
                "fragment op {:?} declares `SeamFold::Unordered` — that its answer is a \
                 function of the set of fragments it is handed and not of their order — and \
                 its `reduce` over phase {phase}'s {} block(s) produced {} byte(s) walking \
                 the lattice forwards and {} byte(s) walking it backwards. A reduction is \
                 folded in the lattice's own order, and two lattices are two orders, so a \
                 fold that does not associate makes the phase's answer a property of how the \
                 volume was cut. Accumulate in a type where the combine associates — an \
                 integer or a fixed-point sum — or declare `SeamFold::OrderDependent` and \
                 give up decomposition invariance for this phase.",
                op.name(),
                view.blocks().len(),
                answer.len(),
                again.len(),
            )));
        }
    }
    Ok(answer)
}

/// The slabs a task is given: what it is `offered`, as far as they fit in
/// `concurrency` threads beside `tasks` tasks that each hold one (this one
/// included) and `extra` threads other tasks' slabs already hold. Never zero.
fn slab_allotment(offered: usize, concurrency: usize, tasks: usize, extra: usize) -> usize {
    let room = concurrency.saturating_sub(tasks + extra);
    offered.clamp(1, 1 + room)
}

/// A task whose dependencies are all done joins the ready heap — unless its
/// phase is an iteration, in which case it is counted instead, or a barrier
/// whose reduction has not run, in which case it is held until it has.
///
/// One function rather than the same three lines at the two places a task
/// becomes ready, because the two are exactly the same decision and a scheduler
/// that admitted an iterative task in one of them would run one block of a
/// lockstep phase on its own.
fn admit(
    task: &super::graph::Task,
    hints: &Hints,
    iterative: &[bool],
    barrier: &[bool],
    ready: &mut BinaryHeap<Reverse<([usize; 5], usize)>>,
    iterative_ready: &mut [usize],
    barrier_held: &mut [Vec<usize>],
    barrier_released: &[bool],
) {
    if iterative[task.phase] {
        iterative_ready[task.phase] += 1;
    } else if barrier[task.phase] && !barrier_released[task.phase] {
        barrier_held[task.phase].push(task.id);
    } else {
        ready.push(Reverse((priority_key(task, hints), task.id)));
    }
}

/// Worker pools, shared per thread count.
fn worker_pool(threads: usize) -> Result<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut pools = pools
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = pools.get(&threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|err| Error::InvalidArgument(err.to_string()))?,
    );
    pools.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

/// A block that finished: its task, its place in the admission order, and
/// what running it produced (or the panic it raised).
type Finished = (usize, usize, std::thread::Result<Result<TaskOutcome>>);

/// Wait for the next block in flight to finish. On a thread of a pool (an
/// executor run from inside a block of another) the wait runs that pool's
/// queued work rather than parking a thread the blocks may need.
fn next_finished(receiver: &std::sync::mpsc::Receiver<Finished>) -> Finished {
    loop {
        if let Ok(finished) = receiver.try_recv() {
            return finished;
        }
        match rayon::yield_now() {
            Some(rayon::Yield::Executed) => {}
            Some(rayon::Yield::Idle) => {
                if let Ok(finished) = receiver.recv_timeout(std::time::Duration::from_micros(100)) {
                    return finished;
                }
            }
            None => {
                return receiver
                    .recv()
                    .expect("the sender outlives every block in flight")
            }
        }
    }
}

/// What running one `(block, phase)` task produced.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskOutcome {
    pub valid: Region,
    pub short_circuited: bool,
    /// `(side output name, region)` for every side output this task wrote.
    ///
    /// Reported rather than re-derived, on the same argument the `valid` region
    /// is: the post-run coverage guard has to run over what the executor
    /// *actually* wrote, or a plan that tiles and an executor that wrote
    /// something else would agree.
    pub side_written: Vec<(String, Region)>,
    /// Registered listeners that panicked during this task and were disabled.
    pub listener_faults: usize,
}

/// Run exactly one task of a decomposition, through the executor's own code.
///
/// The distributed worker's entry point, and it is a *thin* one on purpose.
/// `execute` above is a scheduler wrapped around a loop over `run_task`; a
/// worker that is handed its tasks one at a time by a coordinator needs the
/// loop body and none of the scheduler, so this exposes exactly that and
/// nothing else. Everything that makes a task correct — the read extent, the
/// short-circuit predicate over the halo, the op sequence, where the valid
/// region is written — is the same function either way, so a distributed run
/// cannot drift from a single-node one by having a second implementation.
///
/// **What this does not do**, and what therefore has to be done by whoever is
/// handing out tasks:
///
/// * `Decomposition::check` and `dependencies_cover_reads` — whole-plan guards,
///   and running them per task would be running them thousands of times over.
/// * `Environment::prepare` — once per environment, not once per task.
/// * the post-run check that the written regions tile the volume. A worker
///   writes a *subset* of the volume by construction, so the check is only
///   meaningful over the merged output of every worker, and the merged event
///   stream is where it belongs.
/// * scheduling: dependency order is the caller's to respect. A task whose
///   dependencies have not been written will read an intermediate that does not
///   hold what it should.
pub fn execute_task(
    chain: &Chain,
    decomposition: &Decomposition,
    task: &super::graph::Task,
    env: &dyn Environment,
    listeners: &[Arc<dyn EventListener>],
) -> Result<TaskOutcome> {
    execute_task_of(
        chain,
        decomposition,
        task,
        &PhaseWork::Pixels,
        env,
        listeners,
    )
}

/// `execute_task`, for a task whose phase may run a fragment op.
///
/// Same contract, same omissions. A distributed worker rebuilds the phase's
/// work locally from the job spec exactly as it rebuilds the chain, and hands
/// the entry for *this* task's phase.
pub fn execute_task_of(
    chain: &Chain,
    decomposition: &Decomposition,
    task: &super::graph::Task,
    work: &PhaseWork<'_>,
    env: &dyn Environment,
    listeners: &[Arc<dyn EventListener>],
) -> Result<TaskOutcome> {
    let slots = chain.slots();
    let order = decomposition.slot_order();
    if order != (0..slots.len()).collect::<Vec<_>>() {
        return Err(Error::InvalidArgument(format!(
            "decomposition partitions the chain into slot order {order:?}, which is not the \
             chain's own order 0..{}. A decomposition may partition; it may never reorder or \
             drop an op.",
            slots.len()
        )));
    }
    if task.phase >= decomposition.n_phases() {
        return Err(Error::InvalidArgument(format!(
            "task names phase {} of a decomposition with {} phases",
            task.phase,
            decomposition.n_phases()
        )));
    }
    // **A hoisted reduction is refused on this entry point rather than handed
    // nothing.** `FragmentOp::reduce` is computed once for the phase and reaches
    // the blocks through `BlockView::reduced`; nothing in a single task's
    // arguments carries it, so running one block here would hand the op an empty
    // slice and get a plausible answer from an empty table in every block —
    // which `barriers.md` §7.7 says no guard could catch afterwards.
    //
    // **It is not refused because the blob cannot be had.** A caller with a
    // barrier phase computes it with [`reduce_phase`] and passes it to
    // [`execute_task_with_reduction`], which is exactly what
    // `distributed::worker` does — once per phase, from the same fragment set,
    // with no transport. This entry point is the one that has no blob, so it
    // refuses to pretend it does.
    if let PhaseWork::Fragments(op) = work {
        if op.barrier() {
            let probe = crate::fragment::PhaseView::at_plan_time(
                task.phase,
                &decomposition.phases[task.phase].grid,
            );
            let answered = op.reduce(&probe);
            if answered
                .as_ref()
                .map(|bytes| !bytes.is_empty())
                .unwrap_or(true)
            {
                return Err(Error::InvalidArgument(format!(
                    "task (phase {}, block {:?}) belongs to fragment op {:?}, which computes a \
                     phase reduction with `reduce`. That blob is computed once for the whole \
                     phase and handed to every block as `BlockView::reduced`, and this entry \
                     point takes no blob — so running one block through it would hand the op \
                     an empty reduction and get a plausible answer from an empty table. \
                     Compute it with `strategy::reduce_phase` once the barrier has opened and \
                     pass it to `strategy::execute_task_with_reduction`; nothing has to travel \
                     to do that, because the fragment set the reduction is derived from is \
                     already on storage every node reads.",
                    task.phase,
                    task.index,
                    op.name()
                )));
            }
        }
    }
    // **One slab**, which is what makes this the convenience layer: a caller
    // wanting threads inside a block is stating a machine's resources, and wants
    // the entry point that takes them.
    execute_task_with_reduction(chain, decomposition, task, work, &[], env, listeners, 1)
}

/// [`execute_task_of`], with the phase's reduction supplied and the threads the
/// caller will let one block have.
///
/// The entry point a distributed worker uses for a barrier phase whose op hoists
/// a reduction. `reduced` is what [`reduce_phase`] returned for `task.phase`,
/// computed once by that worker rather than shipped to it — see `reduce_phase`
/// for why the blob is derived rather than transported.
///
/// Pass `&[]` for any phase that is not a barrier, or whose op takes the default
/// `reduce`; that is what [`execute_task_of`] does, and it is the whole
/// difference between the two.
///
/// # `slabs`, and why it is a parameter here and nowhere else in this family
///
/// **`1` is today's behaviour exactly**: one block, on this thread, uncut. Above
/// one it is the most the block may be cut into, and it is an *offer* — a chain
/// that has not declared itself sliceable declines it and runs uncut, which is
/// every chain this crate shipped before the declarations existed. See
/// [`crate::slab::apply_at_most`].
///
/// **It is the regime the whole feature is for, and the only one in which this
/// crate has no other parallelism to offer.** `execute_phases` runs a wave of
/// blocks, and slabs are what it does with the workers a block lattice left
/// parked; a distributed worker's main loop computes **one task at a time**, so
/// on a node with cores to spare every one of them is parked and there is no
/// block-level alternative competing for them. `docs/design/intra-block.md` §7
/// measured that row at 4.6-5.4x, and §13.7 is the note that this was the last
/// place it had not reached.
///
/// **A parameter rather than a fourth entry point**, because this function is
/// called for a real run and never as a convenience: somebody has to decide how
/// many threads a node spends on one block, and that decision should not be
/// inheritable from a default. The two wrappers above are the convenience layer
/// and keep their arity, where `1` is the answer that changes nothing.
///
/// **It cannot disturb a hoisted reduction, and that is structural rather than
/// careful.** [`reduce_phase`] is computed by the caller before this is entered
/// and reads the fragment set; slabs are offered inside `run_task` only after it
/// has dispatched a [`PhaseWork::Fragments`] phase elsewhere, so a fragment
/// phase — the only kind that has a reduction — never reaches the offer at all.
/// `tests/intra_block_slicing.rs` asserts that rather than restating it.
#[allow(clippy::too_many_arguments)]
pub fn execute_task_with_reduction(
    chain: &Chain,
    decomposition: &Decomposition,
    task: &super::graph::Task,
    work: &PhaseWork<'_>,
    reduced: &[u8],
    env: &dyn Environment,
    listeners: &[Arc<dyn EventListener>],
    slabs: usize,
) -> Result<TaskOutcome> {
    let slots = chain.slots();
    let events = Dispatch::new(listeners);
    let mut outcome = run_task(
        task,
        decomposition,
        &slots,
        work,
        env,
        &events,
        decomposition.n_phases(),
        reduced,
        slabs,
        None,
    )?;
    outcome.listener_faults = events.faults();
    Ok(outcome)
}

#[allow(clippy::too_many_arguments)]
fn run_task(
    task: &super::graph::Task,
    decomposition: &Decomposition,
    slots: &[&Chain],
    work: &PhaseWork<'_>,
    env: &dyn Environment,
    events: &Dispatch,
    n_phases: usize,
    reduced: &[u8],
    slabs: usize,
    prepared: Option<&PreparedFragment>,
) -> Result<TaskOutcome> {
    if let PhaseWork::Fragments(op) = work {
        return run_fragment_task(
            task,
            decomposition,
            *op,
            env,
            events,
            n_phases,
            reduced,
            prepared,
        );
    }
    if let PhaseWork::Iterate(op) = work {
        // Refused rather than fallen through. An iterative phase owns no chain
        // slot, so the `Pixels` path below would apply nothing and copy the input
        // to the output — a complete, well-formed volume that is not the fixed
        // point. The scheduler keeps such a task out of the ready heap so that
        // the whole phase runs in lockstep; this is the guard that says so if
        // some other caller hands one over anyway.
        return Err(Error::InvalidArgument(format!(
            "task (phase {}, block {:?}) belongs to iterative op {:?}, which cannot be run one \
             block at a time: every block of substage k+1 reads cores its neighbours wrote at \
             substage k, so the phase advances in lockstep and `execute_phases` runs all of it \
             at once.",
            task.phase,
            task.index,
            op.name()
        )));
    }
    if let PhaseWork::IterateReduce(op) = work {
        return Err(Error::InvalidArgument(format!(
            "task (phase {}, block {:?}) belongs to iterative reduce op {:?}, which cannot be \
             run one block at a time: every block must see the same state, then the whole \
             partial set is reduced before the next state exists. `execute_phases` runs the \
             whole phase at once.",
            task.phase,
            task.index,
            op.name()
        )));
    }
    let phase = &decomposition.phases[task.phase];
    // Two regions, in two coordinate spaces: `fetch` is asked of image
    // `task.phase` and is in that image's space; `read` is this phase's own read
    // extent, is what `valid` was derived from, and is the space the output goes
    // back in. They are the same region for every phase whose output grid is its
    // input grid.
    let fetch = &task.geometry.source;
    let read = &task.geometry.read;
    // What the phase's ops say they turn the fetched extent into, against the
    // read extent the plan derived. Those two must agree, because
    // `valid_within_read` slices the result at offsets measured in `read`.
    //
    // Where this block sits in **every** space the phase touches: `fetch` is in
    // the image that was read, `read` is in the image being written. One anchor
    // sufficed until a lattice phase needed both. See `op::Placement`.
    //
    // The buffer holds `fetch`, so that is where the ops read from, and the
    // volume is the one `fetch` is a region of — the image that was read. An op
    // is handed the *volume* it belongs to, not the block, which is what keeps a
    // globally-anchored sample grid from moving with the block.
    //
    // `place_parts` then derives one placement **per slot** rather than handing
    // every slot the phase's own: a slot whose output grid is not its input grid
    // moves the space the slots after it are anchored in, and passing one anchor
    // to all of them was right only while no slot did that.
    let placement = Placement::new(
        Anchor::of_region(fetch, decomposition.volume_at(task.phase))?,
        Anchor::of_region(read, decomposition.volume_at(task.phase + 1))?,
    )
    .writing(block_shape(read)?);
    let places = place_parts(
        &phase
            .slots
            .iter()
            .map(|&slot| slots[slot])
            .collect::<Vec<_>>(),
        &placement,
        block_shape(fetch)?,
    );
    // The same fold `place_parts` above feeds, through the one derivation both
    // this and `check_output_shapes` use. **This comparison is the one an op may
    // answer out of the plan**: `placement` carries the read extent, so a slot
    // taking `Placement::writes` makes the two sides one number. That is what
    // the whole-volume guard is there to make non-silent; see
    // `decomposition::check_output_shapes`.
    let produced = crate::op::parts_output_shape(
        &phase
            .slots
            .iter()
            .map(|&slot| slots[slot])
            .collect::<Vec<_>>(),
        &placement,
        block_shape(fetch)?,
    )?;
    if produced != block_shape(read)? {
        return Err(Error::InvalidArgument(format!(
            "phase {} block {:?} fetches {:?}, its ops turn that into {produced:?}, and the \
             plan derived a read extent of {:?}. The valid region is measured inside the read \
             extent, so a result of any other shape has nowhere to land. Either the ops' \
             declared output shape or the phase's grid is wrong; they are the two things this \
             compares.",
            task.phase, task.index, fetch.shape, read.shape
        )));
    }
    let read_bytes_per_voxel = decomposition.dtype_at(task.phase).size_of() as u64;
    let write_bytes_per_voxel = decomposition.dtype_at(task.phase + 1).size_of() as u64;
    // The IO layer's own event is emitted here, around the environment call,
    // because `Environment` is the narrow waist every byte this executor moves
    // goes through — one seam rather than emission scattered through `io/`.
    // **The short circuit without a read.** Storage may know the fetch region
    // is one value without decoding it — no chunk there, and the image's fill
    // value is a background (`Environment::known_uniform`). Then the block is
    // skipped before a byte is read, on the same licence as below.
    if let Some(value) = env.known_uniform(task.phase, fetch) {
        if let Some(constant) = fold_constant(phase, slots, value) {
            events.emit(Event::BlockShortCircuited {
                phase: task.phase,
                index: task.index,
                from: value,
                to: constant,
                slots: phase.slots.clone(),
                names: phase.names.clone(),
            });
            return write_uniform_block(task, decomposition, env, events, n_phases, read, constant);
        }
    }
    let started = Instant::now();
    let mut buf = env.read(task.phase, fetch)?;
    let read_ns = started.elapsed().as_nanos() as u64;
    let read_chunks = chunks_touched(fetch, &env.chunk_shape());
    events.emit(Event::RegionRead {
        source: format!("level {}", task.phase),
        image: task.phase,
        index: Some(task.index),
        region: fetch.clone(),
        voxels: fetch.voxels(),
        bytes: fetch.voxels() as u64 * read_bytes_per_voxel,
        chunks: read_chunks,
        duration_ns: read_ns,
    });
    events.emit(Event::BlockRead {
        phase: task.phase,
        index: task.index,
        region: fetch.clone(),
        voxels: fetch.voxels(),
        chunks: read_chunks,
    });

    // The short circuit. It fires only when the block **and its halo** are
    // uniformly `value` — `read`, not `core` — and every op in the phase has
    // *declared* what that value maps to. A block whose core is empty but whose
    // halo is not can still produce non-empty output, which is why the
    // predicate is over the read extent.
    if let Some(value) = env.uniform(&buf) {
        if let Some(constant) = fold_constant(phase, slots, value) {
            env.release(&buf);
            events.emit(Event::BlockShortCircuited {
                phase: task.phase,
                index: task.index,
                from: value,
                to: constant,
                slots: phase.slots.clone(),
                names: phase.names.clone(),
            });
            return write_uniform_block(task, decomposition, env, events, n_phases, read, constant);
        }
    }

    let mut side_written: Vec<(String, Region)> = Vec::new();
    // The images this phase's source leaves read, at **the same region**:
    // a source leaf has reach 0, so what it reads is what the block already
    // fetches, and `check_source_images` is what makes those the same
    // integers by requiring the two images to be on one lattice.
    //
    // Read here rather than beside the input read for one reason: a block
    // that short circuits has not looked at its input, and reading a second
    // array for it would be paying for an arm nothing consumed. (Today a
    // phase with a source leaf never short circuits — `Chain::Source`
    // declines `constant_maps_to` — so this is a property of the code
    // rather than of the plan, and worth keeping true by construction.)
    // Priced exactly like the input read, through the same event, so a run
    // that reads two arrays per block reports two arrays' worth of bytes. A
    // second arm that cost nothing in the counters would make every
    // measurement of this feature a measurement of the wrong plan.
    let sources =
        read_declared_source_images(phase, decomposition, env, events, task.index, fetch)?;
    for (&slot, place) in phase.slots.iter().zip(&places) {
        let started = Instant::now();
        // **The offer, not a demand.** `slabs` is what the policy allots
        // from the pool and the lattice; whether it is taken is the chain's
        // to say, and a chain that has not declared itself sliceable runs
        // uncut on this thread exactly as it always has. See
        // `slab::apply_at_most`, and `EnvCounters::blocks_sliced` for what
        // says afterwards which way it went.
        let (next, _ran) = env.apply_sliced(slots[slot], &buf, &sources, place, slabs)?;
        let duration_ns = started.elapsed().as_nanos() as u64;
        // Side outputs, before the input buffer is released, because the op
        // is handed both what it read and what it produced. The regions come
        // from the *valid* region rather than the read extent: a side output
        // is written once per output voxel, and the halo is read twice.
        let declared = slots[slot].side_outputs(phase.volume());
        if !declared.is_empty() {
            let regions = declared
                .iter()
                .enumerate()
                .map(|(which, _)| {
                    slots[slot].side_region(which, &task.geometry.valid, phase.volume())
                })
                .collect::<Result<Vec<Region>>>()?;
            let within = task.geometry.valid_within_read();
            let block = super::op::SideBlock {
                at: &place.input,
                within: &within,
                regions: &regions,
            };
            let produced = env.apply_side(slots[slot], &buf, &sources, &next, &block)?;
            for ((output, region), extra) in declared.iter().zip(&regions).zip(produced.iter()) {
                env.write_side(output, task.phase, region, extra)?;
                env.release_side(extra);
                events.emit(Event::SideOutputWritten {
                    phase: task.phase,
                    index: task.index,
                    output: output.name.clone(),
                    region: region.clone(),
                    bytes: region.voxels() as u64 * output.dtype.size_of() as u64,
                });
                side_written.push((output.name.clone(), region.clone()));
            }
        }
        env.release(&buf);
        buf = next;
        events.emit(Event::OpApplied {
            phase: task.phase,
            index: task.index,
            slot,
            op: slots[slot].display_name(),
            over: read.clone(),
            duration_ns,
        });
    }
    // After the last slot, not after the first: a phase may fuse several
    // slots and any of them may hold a source leaf naming the same image.
    for (_, stored) in &sources {
        env.release(stored);
    }

    let within = task.geometry.valid_within_read();
    let valid = &task.geometry.valid;
    let started = Instant::now();
    env.write(task.phase + 1, &within, valid, &buf)?;
    let write_ns = started.elapsed().as_nanos() as u64;
    env.release(&buf);
    events.emit(Event::RegionWritten {
        sink: format!("level {}", task.phase + 1),
        image: task.phase + 1,
        index: Some(task.index),
        region: valid.clone(),
        voxels: valid.voxels(),
        bytes: valid.voxels() as u64 * write_bytes_per_voxel,
        chunks: chunks_touched(valid, &env.chunk_shape()),
        duration_ns: write_ns,
    });
    events.emit(Event::BlockWritten {
        phase: task.phase,
        index: task.index,
        valid: task.geometry.valid.clone(),
        materialised: task.phase + 1 < n_phases,
    });

    Ok(TaskOutcome {
        valid: task.geometry.valid.clone(),
        short_circuited: false,
        side_written,
        listener_faults: 0,
    })
}

/// The output of a short-circuited block: every voxel `constant`.
///
/// Shaped and typed as the phase's *output*, not its input: a skipped block
/// must still produce the block the work would have produced. When the output
/// image's background is `constant`, nothing is written at all — a region never
/// written reads back as its background — and the block is reported written,
/// because as far as any reader can tell it was.
fn write_uniform_block(
    task: &super::graph::Task,
    decomposition: &Decomposition,
    env: &dyn Environment,
    events: &Dispatch,
    n_phases: usize,
    read: &Region,
    constant: f64,
) -> Result<TaskOutcome> {
    let valid = &task.geometry.valid;
    if env
        .background(task.phase + 1)
        .is_none_or(|b| b.to_bits() != constant.to_bits())
    {
        let buf = env.constant(decomposition.dtype_at(task.phase + 1), read, constant)?;
        let within = task.geometry.valid_within_read();
        let started = Instant::now();
        env.write(task.phase + 1, &within, valid, &buf)?;
        let write_ns = started.elapsed().as_nanos() as u64;
        env.release(&buf);
        let write_bytes_per_voxel = decomposition.dtype_at(task.phase + 1).size_of() as u64;
        events.emit(Event::RegionWritten {
            sink: format!("level {}", task.phase + 1),
            image: task.phase + 1,
            index: Some(task.index),
            region: valid.clone(),
            voxels: valid.voxels(),
            bytes: valid.voxels() as u64 * write_bytes_per_voxel,
            chunks: chunks_touched(valid, &env.chunk_shape()),
            duration_ns: write_ns,
        });
    }
    events.emit(Event::BlockWritten {
        phase: task.phase,
        index: task.index,
        valid: valid.clone(),
        materialised: task.phase + 1 < n_phases,
    });
    Ok(TaskOutcome {
        valid: valid.clone(),
        short_circuited: true,
        side_written: Vec::new(),
        listener_faults: 0,
    })
}

fn read_declared_source_images(
    phase: &PhaseDecomposition,
    decomposition: &Decomposition,
    env: &dyn Environment,
    events: &Dispatch,
    index: [usize; 3],
    fetch: &Region,
) -> Result<Vec<(usize, BlockBuf)>> {
    let mut sources: Vec<(usize, BlockBuf)> = Vec::with_capacity(phase.source_images.len());
    for &image in &phase.source_images {
        let started = Instant::now();
        let stored = env.read(image, fetch)?;
        let read_ns = started.elapsed().as_nanos() as u64;
        events.emit(Event::RegionRead {
            source: format!("level {image}"),
            image,
            index: Some(index),
            region: fetch.clone(),
            voxels: fetch.voxels(),
            bytes: fetch.voxels() as u64 * decomposition.dtype_at(image).size_of() as u64,
            chunks: chunks_touched(fetch, &env.chunk_shape()),
            duration_ns: read_ns,
        });
        sources.push((image, stored));
    }
    Ok(sources)
}

/// What differs between two applications of one block, or `None` if nothing
/// does.
///
/// Compares what the executor would go on to *store*: the fragments, stream by
/// stream and byte for byte, and the pixel block when the run holds one. A
/// simulated run holds no array, so the pixel comparison is skipped there rather
/// than passing vacuously; the fragments are where a partial accumulator lives
/// and they are compared in both kinds of run.
/// Pixels are compared over `within`, the part of the buffer the executor
/// writes: everything else is discarded whichever order produced it, and a
/// buffer shaped like a wide read extent (a fragment reach of whole blocks) is
/// many times the region that matters.
fn order_disagreement(
    first: &BlockOutput,
    second: &BlockOutput,
    within: &Region,
) -> Option<String> {
    if first.fragments.len() != second.fragments.len() {
        return Some(format!(
            "{} fragment(s) rather than {}",
            second.fragments.len(),
            first.fragments.len()
        ));
    }
    for ((stream, bytes), (other, other_bytes)) in first.fragments.iter().zip(&second.fragments) {
        if stream != other {
            return Some(format!("stream {other:?} rather than {stream:?}"));
        }
        if bytes != other_bytes {
            return Some(format!("different bytes for stream {stream:?}"));
        }
    }
    match (&first.pixels, &second.pixels) {
        (Some(BlockBuf::Array(one)), Some(BlockBuf::Array(two))) => {
            match (one.slice_region(within), two.slice_region(within)) {
                (Ok(one), Ok(two)) if one == two => None,
                (Ok(_), Ok(_)) => Some("a different pixel block".to_string()),
                _ => (one != two).then(|| "a different pixel block".to_string()),
            }
        }
        _ => None,
    }
}

type WantedFragments = BTreeMap<String, (usize, Vec<[usize; 3]>)>;
type GatheredFragments = BTreeMap<String, Vec<(crate::sidecar::FragmentKey, Vec<u8>)>>;
struct PreparedFragment {
    wanted: WantedFragments,
    gathered: GatheredFragments,
    decision: crate::fragment::BlockPreparation,
    completion_charge: Option<u64>,
    saved_source_bytes: u64,
}

fn gather_fragment_metadata(
    task: &super::graph::Task,
    phase: &PhaseDecomposition,
    op: &dyn super::fragment::FragmentOp,
    env: &dyn Environment,
) -> Result<(WantedFragments, GatheredFragments)> {
    let counts = phase.grid.blocks_per_axis();
    let mut wanted = BTreeMap::new();
    let mut gathered = BTreeMap::new();
    for input in op.inputs() {
        let blocks = neighbourhood(task.index, input.reach, counts);
        if op.gathers() {
            let mut found = Vec::with_capacity(blocks.len());
            for &block in &blocks {
                if let Some(bytes) = env.read_sidecar(&input.stream, input.phase, block)? {
                    found.push((
                        crate::sidecar::FragmentKey::new(&input.stream, input.phase, block),
                        bytes,
                    ));
                }
            }
            gathered.insert(input.stream.clone(), found);
        }
        wanted.insert(input.stream.clone(), (input.phase, blocks));
    }
    Ok((wanted, gathered))
}

fn prepare_fragment_task(
    task: &super::graph::Task,
    decomposition: &Decomposition,
    op: &dyn super::fragment::FragmentOp,
    env: &dyn Environment,
    events: &Dispatch,
    reduced: &[u8],
) -> Result<PreparedFragment> {
    use crate::fragment::{BlockPreparation, PreparationView};
    let started = Instant::now();
    let phase = &decomposition.phases[task.phase];
    let (wanted, gathered) = gather_fragment_metadata(task, phase, op, env)?;
    let make_decision = |wanted, gathered| -> Result<BlockPreparation> {
        let view = BlockView::new(
            task.phase,
            task.index,
            &phase.grid,
            &task.geometry.core,
            &task.geometry.read,
            &task.geometry.valid,
            Anchor::of_region(&task.geometry.source, decomposition.volume_at(task.phase))?,
            decomposition.dtype_at(task.phase + 1),
            env,
            None,
            wanted,
            gathered,
        )
        .with_reduced(reduced);
        let mut decision = op.prepare(&PreparationView::new(&view, &phase.source_images))?;
        if let BlockPreparation::ReadWindows(windows) = &mut decision {
            for window in windows.iter() {
                if !phase.source_images.contains(&window.image)
                    || window.region.start.len() != 3
                    || window.region.shape.len() != 3
                    || window.region.shape.contains(&0)
                    || window
                        .region
                        .start
                        .iter()
                        .zip(&window.region.shape)
                        .any(|(a, b)| a.checked_add(*b).is_none())
                    || window.region.intersect(&task.geometry.source).as_ref()
                        != Some(&window.region)
                {
                    return Err(Error::invalid(format!(
                        "runtime source window {:?} exceeds the declared source footprint",
                        window
                    )));
                }
            }
            *windows = crate::fragment::coalesce_read_windows_for_chunks(
                std::mem::take(windows),
                env.chunk_shape(),
            );
        }
        Ok(decision)
    };
    let decision = make_decision(wanted.clone(), gathered.clone())?;
    if op.seam_fold() == Some(SeamFold::Unordered) {
        let mut reversed_wanted = wanted.clone();
        let mut reversed_gathered = gathered.clone();
        for (_, blocks) in reversed_wanted.values_mut() {
            blocks.reverse();
        }
        for found in reversed_gathered.values_mut() {
            found.reverse();
        }
        if decision != make_decision(reversed_wanted, reversed_gathered)? {
            return Err(Error::invalid(
                "metadata preparation depends on unordered fragment iteration order",
            ));
        }
    }
    let completion_charge = if let BlockPreparation::Complete {
        fragments,
        constant,
    } = &decision
    {
        if op.writes_pixels() != constant.is_some() || constant.is_some_and(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "completed task must declare a finite constant exactly when it writes pixels",
            ));
        }
        let declared = op.outputs();
        for output in &declared {
            if output.coverage == crate::fragment::Coverage::EveryBlock
                && !fragments.iter().any(|(stream, _)| stream == &output.stream)
            {
                return Err(Error::invalid(
                    "completed task omitted an every-block fragment",
                ));
            }
        }
        let metadata: u64 = gathered
            .values()
            .flatten()
            .map(|(_, b)| b.len() as u64)
            .sum();
        let encoded: u64 = fragments.iter().map(|(_, b)| b.len() as u64).sum();
        let pixels = constant
            .filter(|v| {
                env.background(task.phase + 1)
                    .is_none_or(|b| b.to_bits() != v.to_bits())
            })
            .map_or(0, |_| {
                task.geometry.read.voxels() as u64
                    * decomposition.dtype_at(task.phase + 1).size_of() as u64
            });
        Some(
            metadata
                .saturating_add(encoded)
                .saturating_mul(2)
                .saturating_add(pixels)
                .max(1),
        )
    } else {
        None
    };
    let default_voxels = task.geometry.source.voxels() as u64
        * (phase.source_images.len() as u64 + u64::from(op.reads_pixels()));
    let read_voxels = match &decision {
        BlockPreparation::Run => default_voxels,
        BlockPreparation::Complete { .. } => 0,
        BlockPreparation::ReadWindows(w) => {
            w.iter().map(|w| w.region.voxels() as u64).sum::<u64>()
                + u64::from(op.reads_pixels()) * task.geometry.source.voxels() as u64
        }
    };
    events.emit(Event::TaskPrepared {
        phase: task.phase,
        index: task.index,
        skipped: matches!(&decision, BlockPreparation::Complete { .. }),
        default_voxels,
        read_voxels,
        duration_ns: started.elapsed().as_nanos() as u64,
    });
    let saved_source_bytes = if let BlockPreparation::ReadWindows(windows) = &decision {
        let dense: u64 = phase
            .source_images
            .iter()
            .map(|&image| {
                task.geometry.source.voxels() as u64
                    * decomposition.dtype_at(image).size_of() as u64
            })
            .sum();
        let actual: u64 = windows
            .iter()
            .map(|w| w.region.voxels() as u64 * decomposition.dtype_at(w.image).size_of() as u64)
            .sum();
        dense.saturating_sub(actual)
    } else {
        0
    };
    Ok(PreparedFragment {
        wanted,
        gathered,
        decision,
        completion_charge,
        saved_source_bytes,
    })
}

/// One fragment task uses the same DAG and output guards as a dense task.
/// Opted-in operations prepare from ready metadata before pixel I/O; all other
/// operations retain the original read/apply/write path.
#[allow(clippy::too_many_arguments)]
fn run_fragment_task(
    task: &super::graph::Task,
    decomposition: &Decomposition,
    op: &dyn super::fragment::FragmentOp,
    env: &dyn Environment,
    events: &Dispatch,
    n_phases: usize,
    reduced: &[u8],
    prepared: Option<&PreparedFragment>,
) -> Result<TaskOutcome> {
    let phase = &decomposition.phases[task.phase];
    // As in `run_task`: `fetch` is in the read image's space, `read` in this
    // phase's own.
    let fetch = &task.geometry.source;
    let read = &task.geometry.read;
    let read_bytes_per_voxel = decomposition.dtype_at(task.phase).size_of() as u64;
    let write_bytes_per_voxel = decomposition.dtype_at(task.phase + 1).size_of() as u64;

    use crate::fragment::BlockPreparation;
    // Standalone/distributed execution uses exactly the same preparation path.
    let local;
    let prepared = if let Some(p) = prepared {
        Some(p)
    } else if op.prepares() {
        local = prepare_fragment_task(task, decomposition, op, env, events, reduced)?;
        Some(&local)
    } else {
        None
    };
    let completed = prepared.and_then(|p| match &p.decision {
        BlockPreparation::Complete {
            fragments,
            constant,
        } => Some((fragments, *constant)),
        _ => None,
    });
    let pixels = if completed.is_none() && op.reads_pixels() {
        let started = Instant::now();
        let buf = env.read(task.phase, fetch)?;
        let read_ns = started.elapsed().as_nanos() as u64;
        let read_chunks = chunks_touched(fetch, &env.chunk_shape());
        events.emit(Event::RegionRead {
            source: format!("level {}", task.phase),
            image: task.phase,
            index: Some(task.index),
            region: fetch.clone(),
            voxels: fetch.voxels(),
            bytes: fetch.voxels() as u64 * read_bytes_per_voxel,
            chunks: read_chunks,
            duration_ns: read_ns,
        });
        events.emit(Event::BlockRead {
            phase: task.phase,
            index: task.index,
            region: fetch.clone(),
            voxels: fetch.voxels(),
            chunks: read_chunks,
        });
        Some(buf)
    } else {
        None
    };

    // The images this op declared besides the one it is handed, at the block's
    // **own fetch region** — the same arrangement `run_task` has for a chain's
    // source leaves, through the same event, so a fragment phase that reads two
    // arrays reports two arrays' worth of bytes. A second arm that cost nothing
    // in the counters would make every measurement of this feature a measurement
    // of the wrong plan.
    //
    // Read whether or not the op reads its own image: `reads_pixels` is about
    // image `p` and `source_inputs` is about every other image, so an op that
    // consults a stored array without wanting its own input pays for one array
    // rather than two.
    let windows = prepared.and_then(|p| match &p.decision {
        BlockPreparation::ReadWindows(w) => Some(w.as_slice()),
        _ => None,
    });
    let mut source_regions = Vec::new();
    let sources = if completed.is_some() {
        Vec::new()
    } else if let Some(windows) = windows {
        let mut sources = Vec::new();
        for w in windows {
            let started = Instant::now();
            let buf = env.read(w.image, &w.region)?;
            events.emit(Event::RegionRead {
                source: format!("level {}", w.image),
                image: w.image,
                index: Some(task.index),
                region: w.region.clone(),
                voxels: w.region.voxels(),
                bytes: w.region.voxels() as u64 * decomposition.dtype_at(w.image).size_of() as u64,
                chunks: chunks_touched(&w.region, &env.chunk_shape()),
                duration_ns: started.elapsed().as_nanos() as u64,
            });
            sources.push((w.image, buf));
            source_regions.push(w.region.clone());
        }
        sources
    } else {
        let sources =
            read_declared_source_images(phase, decomposition, env, events, task.index, fetch)?;
        source_regions.resize(sources.len(), fetch.clone());
        sources
    };
    let borrowed: Vec<(usize, &BlockBuf)> = sources.iter().map(|(i, b)| (*i, b)).collect();
    let (wanted, gathered) = match prepared {
        Some(p) => (p.wanted.clone(), p.gathered.clone()),
        None => gather_fragment_metadata(task, phase, op, env)?,
    };

    // **`SeamFold::Unordered` is checked, not believed.** The claim is that this
    // block's output is a function of the *set* of fragments it was handed and
    // not of their order, so the way to test it is to hand them over twice in
    // opposite orders and compare the bytes. An `f64` accumulation over three or
    // more fragments fails it, which is the hazard the variant exists to catch;
    // an integer one cannot.
    //
    // Skipped when the neighbourhood holds at most one fragment, because a
    // one-element sequence has no order and the second application would cost a
    // block's work to assert nothing.
    //
    // The reversal is applied to `wanted` as well as to `gathered`, so it
    // reaches an op that declared `gathers() == false` and pulls with
    // `BlockView::stream_fragments` — that op pays a second pass of sidecar
    // reads, and the counters show it.
    let ordered: usize = wanted.values().map(|(_, blocks)| blocks.len()).sum();
    let verify_order =
        completed.is_none() && op.seam_fold() == Some(SeamFold::Unordered) && ordered > 1;
    let (reversed_wanted, reversed_gathered) = if verify_order {
        (
            wanted
                .iter()
                .map(|(stream, (phase, blocks))| {
                    let mut blocks = blocks.clone();
                    blocks.reverse();
                    (stream.clone(), (*phase, blocks))
                })
                .collect::<BTreeMap<_, _>>(),
            gathered
                .iter()
                .map(|(stream, found)| {
                    let mut found = found.clone();
                    found.reverse();
                    (stream.clone(), found)
                })
                .collect::<BTreeMap<_, _>>(),
        )
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };

    let at = Anchor::of_region(fetch, decomposition.volume_at(task.phase))?;
    let compute_started = Instant::now();
    let produced = if let Some((fragments, _)) = completed {
        BlockOutput {
            fragments: fragments.clone(),
            pixels: None,
        }
    } else {
        let view = BlockView::new(
            task.phase,
            task.index,
            &phase.grid,
            &task.geometry.core,
            read,
            &task.geometry.valid,
            at.clone(),
            decomposition.dtype_at(task.phase + 1),
            env,
            pixels.as_ref(),
            wanted,
            gathered,
        )
        .with_reduced(reduced);
        // One atomic add per application, and nothing else: the counter must not
        // become part of what it measures. Nothing is formatted, nothing is
        // allocated, and the block's buffers are untouched.
        env.counters()
            .fragment_applications
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        op.apply_with(
            &view,
            SourceBlocks::with_regions(&borrowed, &source_regions),
        )?
    };
    if verify_order {
        let again = {
            let view = BlockView::new(
                task.phase,
                task.index,
                &phase.grid,
                &task.geometry.core,
                read,
                &task.geometry.valid,
                at,
                decomposition.dtype_at(task.phase + 1),
                env,
                pixels.as_ref(),
                reversed_wanted,
                reversed_gathered,
            )
            .with_reduced(reduced);
            // Counted, because it happened. The order check applies the op a
            // second time to the same block, and a `fragment_applications` that
            // quietly excluded it would report a cost the run did not have.
            env.counters()
                .fragment_applications
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            op.apply_with(
                &view,
                SourceBlocks::with_regions(&borrowed, &source_regions),
            )?
        };
        let disagreement =
            order_disagreement(&produced, &again, &task.geometry.valid_within_read());
        // Everything the second application allocated, and everything this block
        // holds, released before the refusal rather than after it: a run that
        // ends here still has to leave the residency counters meaning what they
        // say.
        if let Some(buf) = &again.pixels {
            env.release(buf);
        }
        if disagreement.is_some() {
            for (_, stored) in &sources {
                env.release(stored);
            }
            if let Some(buf) = &pixels {
                env.release(buf);
            }
            if let Some(buf) = &produced.pixels {
                env.release(buf);
            }
        }
        if let Some(what) = disagreement {
            return Err(Error::InvalidArgument(format!(
                "fragment op {:?} declares `SeamFold::Unordered` — that its output is a \
                 function of the set of fragments it is handed and not of their order — and \
                 block {:?} of phase {} produced {what} when the same {ordered} fragment(s) \
                 were handed over in the opposite order. That is a non-associative \
                 accumulator, and `f64` addition is the one that exists: a region straddling \
                 a seam would then be summed differently depending on how the volume was cut, \
                 so the answer is a property of the plan rather than of the data. Accumulate \
                 in a type where the combine associates — an integer or a fixed-point sum — \
                 or declare `SeamFold::OrderDependent` and give up decomposition invariance \
                 out loud.",
                op.name(),
                task.index,
                task.phase
            )));
        }
    }
    if completed.is_none() {
        events.emit(Event::FragmentApplied {
            phase: task.phase,
            index: task.index,
            duration_ns: compute_started.elapsed().as_nanos() as u64,
        });
    }
    for (_, stored) in &sources {
        env.release(stored);
    }
    if let Some(buf) = &pixels {
        env.release(buf);
    }

    let declared = op.outputs();
    for (stream, bytes) in &produced.fragments {
        let Some(output) = declared.iter().find(|output| &output.stream == stream) else {
            let names: Vec<&str> = declared.iter().map(|o| o.stream.as_str()).collect();
            return Err(Error::InvalidArgument(format!(
                "fragment op {:?} wrote to stream {stream:?}, which it did not declare. \
                 Declared: {names:?}. The declaration is what says a stream exists and \
                 what becomes of it, so an undeclared write has no lifecycle behind it.",
                op.name()
            )));
        };
        // **The declared size, checked where the bytes are.**
        //
        // Here rather than in `check_fragment_coverage`, which is the walk that
        // looks like the right place and is not: that walk enumerates keys, and
        // reading each fragment back to measure it would make the guard a
        // *reader* — `sidecar_reads` counts those, and three tests that measure
        // fetch counts would then be measuring the checker. Here the bytes are
        // already in hand, the check is free, and it names the block that broke
        // the bound at the moment it breaks it rather than after the phase.
        //
        // Only where the bound is tight: `SidecarSize::PerItem`'s ceiling is one
        // item per core voxel, which is true and refuses nothing.
        if output.size.is_tight() {
            if let Some(bound) = output
                .size
                .bytes_at_most(task.geometry.core.shape3(), task.geometry.read.shape3())
            {
                if bytes.len() as u64 > bound {
                    return Err(Error::InvalidArgument(format!(
                        "fragment op {:?} declares at most {bound} byte(s) per block on stream \
                         {stream:?} and block {:?} wrote {}. The bound is what a budget refuses \
                         on, so an op that exceeds it has made every residency figure \
                         downstream of it wrong rather than merely optimistic.",
                        op.name(),
                        task.index,
                        bytes.len()
                    )));
                }
            }
        }
        env.write_sidecar(stream, task.phase, task.index, bytes)?;
    }

    if let Some((_, constant)) = completed {
        if let Some(value) = constant {
            return write_uniform_block(task, decomposition, env, events, n_phases, read, value);
        }
        return Ok(TaskOutcome {
            valid: task.geometry.valid.clone(),
            short_circuited: true,
            side_written: Vec::new(),
            listener_faults: 0,
        });
    }

    if op.writes_pixels() {
        let Some(buf) = &produced.pixels else {
            return Err(Error::InvalidArgument(format!(
                "fragment op {:?} declares `writes_pixels` and returned no buffer, so image \
                 {} would have a hole where this block's core is. Use \
                 `BlockView::output_buffer`, which works under a simulated environment too.",
                op.name(),
                task.phase + 1
            )));
        };
        let within = task.geometry.valid_within_read();
        let valid = &task.geometry.valid;
        let started = Instant::now();
        env.write(task.phase + 1, &within, valid, buf)?;
        let write_ns = started.elapsed().as_nanos() as u64;
        env.release(buf);
        events.emit(Event::RegionWritten {
            sink: format!("level {}", task.phase + 1),
            image: task.phase + 1,
            index: Some(task.index),
            region: valid.clone(),
            voxels: valid.voxels(),
            bytes: valid.voxels() as u64 * write_bytes_per_voxel,
            chunks: chunks_touched(valid, &env.chunk_shape()),
            duration_ns: write_ns,
        });
        events.emit(Event::BlockWritten {
            phase: task.phase,
            index: task.index,
            valid: valid.clone(),
            materialised: task.phase + 1 < n_phases,
        });
    } else if let Some(buf) = &produced.pixels {
        // An op that produced pixels it never declared would have them silently
        // dropped, which is the kind of quiet wrongness this crate is about.
        env.release(buf);
        return Err(Error::InvalidArgument(format!(
            "fragment op {:?} returned a pixel buffer but declares `writes_pixels() == \
             false`, so there is nowhere for it to go.",
            op.name()
        )));
    }

    Ok(TaskOutcome {
        valid: task.geometry.valid.clone(),
        short_circuited: false,
        // A fragment phase applies no slot of the chain, so it writes no side
        // output; a phase whose slots declare one is refused before any task
        // runs. See `side_outputs_per_phase`.
        side_written: Vec::new(),
        listener_faults: 0,
    })
}

/// One iterative phase: every block, every substage, until nothing changes.
///
/// Returns the substage count and one outcome per block, in the phase's block
/// order, so the caller's bookkeeping — the tiling guard, the byte counts, the
/// image lifetime, the dependents — is the same code that runs for every other
/// kind of phase.
///
/// **The trivial form, by default.** Every block runs every substage, and the
/// convergence test is "did any block's core come out different from what it went
/// in as". A trivial executor is correct by design, which is what makes it the
/// oracle the per-block skip below is tested against.
///
/// **The dirty set, for an op that declares [`IterativeOp::stationary`].** Such
/// an op's substage is one function of its operands' windows at every index, so
/// a block none of whose readable neighbours — the blocks whose cores meet its
/// fetch, itself included — changed at substage `k - 1` would compute at `k`
/// exactly what it computed at `k - 1`, and is not run. Its core is already right
/// in the buffer being written: that buffer holds substage `k - 2`'s output, and
/// the block did not change at `k - 1`. The one exception is substage 1, whose
/// buffer has never been written, where the core is copied over instead. The
/// convergence test is unchanged — a skipped block did not change — so the
/// substage count, and every voxel, are those of the trivial form;
/// `tests/iterative_dirty_set.rs` holds the two against each other. Most of an
/// iteration's work is usually done in its first few substages, and the long
/// tail after that touches a few blocks: this is what keeps the tail from costing
/// a full sweep per substage.
///
/// **The blocks of one substage run together.** They are independent — each reads
/// `current`, which nothing writes during the substage, and writes its own core of
/// `next`, and the cores are disjoint by construction — so the wave is the same
/// shape as the ready wave the rest of the executor runs, through the same pool at
/// the same `Hints::concurrency`. What is *not* parallel is the substage boundary,
/// and it must not be: every block of substage `k+1` reads cores its neighbours
/// wrote at `k`, so the swap below is a barrier and the loop is serial in the
/// substage index. That is the whole reason the depth is paid in private round
/// trips rather than in halo.
///
/// `next` is behind a lock rather than split into disjoint views because the
/// placement is a copy of a core and the substage around it is the arithmetic:
/// blocks contend for the length of a `memcpy` each, once per block per substage.
/// Splitting it would buy that back and needs an indexing scheme the private
/// buffer does not otherwise have.
///
/// **What a distributed run would need, and does not have here.** The two private
/// buffers shared across workers rather than owned by this function, and the
/// barrier below made explicit rather than implied by the end of a loop body.
#[allow(clippy::too_many_arguments)]
fn run_iterative_phase(
    graph: &TaskGraph,
    phase_index: usize,
    decomposition: &Decomposition,
    op: &dyn IterativeOp,
    env: &dyn Environment,
    events: &Dispatch,
    n_phases: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(usize, Vec<u64>, Vec<TaskOutcome>)> {
    let phase = &decomposition.phases[phase_index];
    let tasks = graph.tasks_in_phase(phase_index);
    let volume = phase.volume();
    let dtype = decomposition.dtype_at(phase_index);
    let bytes_per_voxel = dtype.size_of() as u64;
    let whole = Region::whole(&volume);
    let operands = op.operands();
    let running_at = operands
        .iter()
        .position(|operand| operand.operand == Operand::Running)
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "iterative op {:?} declares no running operand; `check_iterative` refuses such \
                 an op when the plan is built and again when it is run",
                op.name()
            ))
        })?;

    // **Two private buffers, whatever the substage count turns out to be.** The
    // buffer written at substage `k` already holds substage `k-2`'s output, which
    // nothing will read again, so live storage is `O(1)` in the substage count —
    // and a forty-substage phase costs exactly what a two-substage one costs. They
    // are allocated through the environment so that residency is booked the way it
    // books it, and owned here rather than by the environment because nothing
    // outside this phase can see them: the plan allocates no image for them and
    // `Visibility` has nothing to say about them.
    //
    // The fill value is never read. Every block writes its core at substage 0 and
    // the cores tile the volume, so the whole buffer is real data from the first
    // substage onwards.
    let mut current = env.constant(dtype, &whole, f64::NAN)?;
    let mut next = env.constant(dtype, &whole, f64::NAN)?;

    // The dirty set's two halves: which blocks each block reads (empty where
    // the op does not declare itself stationary, so nothing is skipped), and
    // which blocks changed at the previous substage. Every block runs substage
    // 0, which is what "all changed" says.
    let readers = match op.stationary() {
        true => read_neighbours(tasks, &phase.grid),
        false => Vec::new(),
    };
    let mut changed_before = vec![true; tasks.len()];

    // Everything that can fail runs inside here, so the two buffers are released
    // on the way out however it ends. A failed run's residency counters are not
    // load-bearing, but a partial release would be a number that quietly means
    // nothing.
    let produced = (|| -> Result<(usize, Vec<u64>, Vec<TaskOutcome>)> {
        let limit = op.limit().substages();
        let mut ran = 0usize;
        let mut changes: Vec<u64> = Vec::new();
        loop {
            if ran == limit {
                return Err(Error::InvalidArgument(format!(
                    "iterative op {:?} did not converge in {limit} substage(s) over a {volume:?} \
                     volume. Either the limit is below what this data needs — raise it, from \
                     whatever bound the op's own behaviour gives — or the iteration does not \
                     converge at all, which would be a defect in the step rather than in the \
                     data. The partially converged volume is deliberately not written: it is a \
                     plausible, well-formed, wrong answer.",
                    op.name()
                )));
            }
            // The three things the wave shares. `next` is written by every block
            // and read by none of them until the swap below, so a lock over it is
            // the whole of the coordination a substage needs; the two counters are
            // a reduction over the blocks and are folded atomically for the same
            // reason the ready wave's outcomes are gathered rather than merged.
            let changed = AtomicBool::new(false);
            let changed_voxels = AtomicU64::new(0);
            let changed_now: Vec<AtomicBool> =
                (0..tasks.len()).map(|_| AtomicBool::new(false)).collect();
            {
                let sink = Mutex::new(&mut next);
                let one_block = |(position, task): (usize, &Task)| -> Result<()> {
                    let fetch = &task.geometry.source;
                    let read = &task.geometry.read;
                    if !readers.is_empty()
                        && !readers[position].iter().any(|&other| changed_before[other])
                    {
                        // Nothing this block reads changed, so neither does its
                        // core. Substage 1 writes a buffer nothing has written
                        // yet, so the core is carried into it; after that the
                        // buffer already holds it (see this function's header).
                        if ran == 1 {
                            let valid = &task.geometry.valid;
                            let core = env.slice(&current, &whole, valid)?;
                            {
                                let mut held = sink.lock_unpoisoned();
                                env.place(&mut held, &whole, valid, &core)?;
                            }
                            env.release(&core);
                        }
                        return Ok(());
                    }
                    let at = Anchor::of_region(fetch, decomposition.volume_at(phase_index))?;
                    // One buffer per declared operand, every one of them over the
                    // block's read extent — see `iterate::Substage` for why they share
                    // an extent rather than each getting its own.
                    let mut buffers = Vec::with_capacity(operands.len());
                    for operand in &operands {
                        // The running operand comes off the image only at substage 0;
                        // after that it is what the previous substage wrote, and it is
                        // the neighbours' *cores* of that which make the reach stay at
                        // one substage's worth. A fixed operand comes off the image
                        // every time, which is the whole point of declaring it.
                        match operand.operand {
                            Operand::Running if ran > 0 => {
                                // A private buffer is not an image: no `RegionRead`, because
                                // nothing was fetched from storage. The residency is still
                                // booked, because the block is still resident.
                                buffers.push(env.slice(&current, &whole, fetch)?);
                            }
                            Operand::Running | Operand::Fixed => {
                                let started = Instant::now();
                                let buf = env.read(phase_index, fetch)?;
                                let read_ns = started.elapsed().as_nanos() as u64;
                                let chunks = chunks_touched(fetch, &env.chunk_shape());
                                events.emit(Event::RegionRead {
                                    source: format!("level {phase_index}"),
                                    image: phase_index,
                                    index: Some(task.index),
                                    region: fetch.clone(),
                                    voxels: fetch.voxels(),
                                    bytes: fetch.voxels() as u64 * bytes_per_voxel,
                                    chunks,
                                    duration_ns: read_ns,
                                });
                                events.emit(Event::BlockRead {
                                    phase: phase_index,
                                    index: task.index,
                                    region: fetch.clone(),
                                    voxels: fetch.voxels(),
                                    chunks,
                                });
                                buffers.push(buf);
                            }
                            Operand::Source(image) => {
                                let image = image.index();
                                let started = Instant::now();
                                let buf = env.read(image, fetch)?;
                                let read_ns = started.elapsed().as_nanos() as u64;
                                let chunks = chunks_touched(fetch, &env.chunk_shape());
                                events.emit(Event::RegionRead {
                                    source: format!("level {image}"),
                                    image,
                                    index: Some(task.index),
                                    region: fetch.clone(),
                                    voxels: fetch.voxels(),
                                    bytes: fetch.voxels() as u64
                                        * decomposition.dtype_at(image).size_of() as u64,
                                    chunks,
                                    duration_ns: read_ns,
                                });
                                events.emit(Event::BlockRead {
                                    phase: image,
                                    index: task.index,
                                    region: fetch.clone(),
                                    voxels: fetch.voxels(),
                                    chunks,
                                });
                                buffers.push(buf);
                            }
                        }
                    }

                    let result = env.apply_substage(op, ran, &buffers, &at)?;
                    let valid = &task.geometry.valid;
                    let core = env.slice(&result, read, valid)?;
                    // The convergence test, and it is the whole predicate: did this
                    // block's core come out different from what it went in as. Against
                    // the *running* operand, because that is what the next substage
                    // will be handed.
                    let before = env.slice(&buffers[running_at], fetch, valid)?;
                    match env.same(&core, &before) {
                        Some(false) => {
                            changed.store(true, Ordering::SeqCst);
                            changed_now[position].store(true, Ordering::SeqCst);
                            // Beside the decision and never in place of it: `same` is
                            // the environment's own override point and stays the sole
                            // thing that ends an iteration. This is the size of a
                            // difference it has already reported, and it can only be
                            // taken where `same` could answer at all.
                            changed_voxels.fetch_add(
                                differing_block_voxels(&core, &before)?.unwrap_or(0),
                                Ordering::SeqCst,
                            );
                        }
                        Some(true) => {}
                        None => {
                            return Err(Error::InvalidArgument(format!(
                            "iterative op {:?} cannot be run under an environment that holds no \
                             data: an iteration runs to convergence, and whether anything \
                             changed is a question about values. Simulating one needs a stated \
                             substage count, which is a different thing from the count a real \
                             run discovers and is deliberately not invented here.",
                            op.name()
                        )));
                        }
                    }
                    {
                        let mut held = sink.lock_unpoisoned();
                        env.place(&mut held, &whole, valid, &core)?;
                    }

                    env.release(&before);
                    env.release(&core);
                    env.release(&result);
                    for buf in &buffers {
                        env.release(buf);
                    }
                    Ok(())
                };
                match pool {
                    None => tasks.iter().enumerate().try_for_each(&one_block)?,
                    Some(pool) => {
                        pool.install(|| tasks.par_iter().enumerate().try_for_each(one_block))?
                    }
                }
            }
            // The exchange point. Everything below reads `current`, so the swap is
            // the barrier; see this function's header for the distributed shape.
            std::mem::swap(&mut current, &mut next);
            for (before, now) in changed_before.iter_mut().zip(&changed_now) {
                *before = now.load(Ordering::SeqCst);
            }
            ran += 1;
            changes.push(changed_voxels.load(Ordering::SeqCst));
            if !changed.load(Ordering::SeqCst) {
                break;
            }
        }

        // The fixed point, written out block by block. This is the only write the
        // phase makes to an image, which is what makes the substage count invisible
        // to everything downstream.
        let mut outcomes = Vec::with_capacity(tasks.len());
        let write_bytes_per_voxel = decomposition.dtype_at(phase_index + 1).size_of() as u64;
        for task in tasks {
            let valid = &task.geometry.valid;
            let piece = env.slice(&current, &whole, valid)?;
            let within = Region::new(&[0, 0, 0], &valid.shape);
            let started = Instant::now();
            env.write(phase_index + 1, &within, valid, &piece)?;
            let write_ns = started.elapsed().as_nanos() as u64;
            env.release(&piece);
            events.emit(Event::RegionWritten {
                sink: format!("level {}", phase_index + 1),
                image: phase_index + 1,
                index: Some(task.index),
                region: valid.clone(),
                voxels: valid.voxels(),
                bytes: valid.voxels() as u64 * write_bytes_per_voxel,
                chunks: chunks_touched(valid, &env.chunk_shape()),
                duration_ns: write_ns,
            });
            events.emit(Event::BlockWritten {
                phase: phase_index,
                index: task.index,
                valid: valid.clone(),
                materialised: phase_index + 1 < n_phases,
            });
            outcomes.push(TaskOutcome {
                valid: valid.clone(),
                short_circuited: false,
                // An iterative phase applies no slot of the chain, so it writes no
                // side output — the same position a fragment phase is in.
                side_written: Vec::new(),
                listener_faults: 0,
            });
        }
        Ok((ran, changes, outcomes))
    })();

    env.release(&current);
    env.release(&next);
    produced
}

/// For each task of a phase, the positions (in `tasks`) of the tasks whose valid
/// region meets its fetch, itself included: the blocks whose change can reach it
/// at the next substage.
///
/// Found through the grid rather than by testing every pair, so it stays linear
/// in the block count for a reach of a few blocks: a fetch can meet only the
/// cores of the blocks its own extent spans.
fn read_neighbours(tasks: &[Task], grid: &BlockGrid) -> Vec<Vec<usize>> {
    let edge = grid.block();
    let by_index: BTreeMap<[usize; 3], usize> = tasks
        .iter()
        .enumerate()
        .map(|(position, task)| (task.index, position))
        .collect();
    tasks
        .iter()
        .map(|task| {
            let fetch = &task.geometry.source;
            let ranges = fetch.ranges();
            let mut span = [(0usize, 0usize); 3];
            for axis in 0..3 {
                let (start, end) = ranges[axis];
                span[axis] = (start / edge[axis], end.saturating_sub(1) / edge[axis]);
            }
            let mut found = Vec::new();
            for i in span[0].0..=span[0].1 {
                for j in span[1].0..=span[1].1 {
                    for k in span[2].0..=span[2].1 {
                        if let Some(&other) = by_index.get(&[i, j, k]) {
                            if tasks[other].geometry.valid.intersect(fetch).is_some() {
                                found.push(other);
                            }
                        }
                    }
                }
            }
            found
        })
        .collect()
}

/// One iterative map-reduce phase: broadcast state, map every block, reduce once,
/// update state, repeat.
///
/// This is the small-state sibling of [`run_iterative_phase`]. The carried value
/// is a byte blob, not a private image buffer, and the exchange point is the
/// deterministic reduction of every block's partial. Blocks never mutate the
/// state directly; the op sees `state[k]` in every `map_block` call and
/// `state[k + 1]` only after `update` returns it.
#[allow(clippy::too_many_arguments)]
fn run_iterative_reduce_phase(
    graph: &TaskGraph,
    phase_index: usize,
    decomposition: &Decomposition,
    op: &dyn IterativeReduceOp,
    env: &dyn Environment,
    events: &Dispatch,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(usize, Vec<u64>, Vec<TaskOutcome>)> {
    let phase = &decomposition.phases[phase_index];
    let tasks = graph.tasks_in_phase(phase_index);
    let volume = phase.volume();
    let dtype = decomposition.dtype_at(phase_index);
    let bytes_per_voxel = dtype.size_of() as u64;
    let mut state = op.initial_state(volume)?;
    let mut ran = 0usize;
    let mut changes = Vec::new();

    loop {
        if ran == op.limit().substages() {
            return Err(Error::InvalidArgument(format!(
                "iterative reduce op {:?} did not converge in {} substage(s) over a {volume:?} \
                 volume. The partially updated state is deliberately not written: it is a \
                 plausible, well-formed, wrong answer.",
                op.name(),
                op.limit().substages()
            )));
        }

        let one_block = |task: &Task| -> Result<Partial> {
            let fetch = &task.geometry.source;
            let read = &task.geometry.read;
            let pixels = if op.reads_pixels() {
                let started = Instant::now();
                let buf = env.read(phase_index, fetch)?;
                let read_ns = started.elapsed().as_nanos() as u64;
                let chunks = chunks_touched(fetch, &env.chunk_shape());
                events.emit(Event::RegionRead {
                    source: format!("level {phase_index}"),
                    image: phase_index,
                    index: Some(task.index),
                    region: fetch.clone(),
                    voxels: fetch.voxels(),
                    bytes: fetch.voxels() as u64 * bytes_per_voxel,
                    chunks,
                    duration_ns: read_ns,
                });
                events.emit(Event::BlockRead {
                    phase: phase_index,
                    index: task.index,
                    region: fetch.clone(),
                    voxels: fetch.voxels(),
                    chunks,
                });
                Some(buf)
            } else {
                None
            };
            let sources =
                read_declared_source_images(phase, decomposition, env, events, task.index, fetch)?;
            let borrowed: Vec<(ImageId, &Voxels)> = sources
                .iter()
                .map(|(image, buf)| Ok((ImageId::from(*image), buf.as_array()?)))
                .collect::<Result<_>>()?;
            let at = Anchor::of_region(fetch, decomposition.volume_at(phase_index))?;
            let view = ReduceBlock::new(
                phase_index,
                task.index,
                &phase.grid,
                &task.geometry.core,
                read,
                &task.geometry.valid,
                at,
                pixels.as_ref(),
                SourceInputs::new(&borrowed),
            );
            let bytes = op.map_block(ran, &state, &view)?;
            for (_, stored) in &sources {
                env.release(stored);
            }
            if let Some(buf) = &pixels {
                env.release(buf);
            }
            Ok(Partial {
                index: task.index,
                bytes,
            })
        };

        let mut partials: Vec<Partial> = match pool {
            None => tasks.iter().map(one_block).collect::<Result<_>>()?,
            Some(pool) => {
                pool.install(|| tasks.par_iter().map(one_block).collect::<Result<_>>())?
            }
        };
        partials.sort_by_key(|partial| partial.index);
        let update = op.update(ran, &state, &partials)?;
        let changed = update.state != state;
        state = update.state;
        ran += 1;
        changes.push(u64::from(changed));
        if update.converged {
            break;
        }
    }

    env.write_sidecar(op.state_stream(), phase_index, [0, 0, 0], &state)?;

    let outcomes = tasks
        .iter()
        .map(|task| TaskOutcome {
            valid: task.geometry.valid.clone(),
            short_circuited: false,
            side_written: Vec::new(),
            listener_faults: 0,
        })
        .collect();
    Ok((ran, changes, outcomes))
}

/// How many voxels two buffers of one extent differ in, or `None` where there
/// are no values to difference.
///
/// **Derived beside [`Environment::same`] and never in place of it.** That method
/// is the environment's override point and stays the sole thing that decides an
/// iteration has converged; this is the *size* of a difference it has already
/// reported, which is what turns a substage count into a sequence a caller can
/// read a rate off. It answers exactly where `same` answers — both need real
/// arrays — so a run that can decide can also count, and one that cannot does
/// neither.
///
/// A free function rather than a method for the same reason: an environment has
/// nothing to say about it that it does not already say through `same`.
///
/// **`pub`, over [`Voxels`], and fallible — and each of those three was a
/// defect.** It was private, so thirteen consumer test files re-derived it in
/// three incompatible shapes; it took the executor's `BlockBuf`, which is not
/// what a consumer holds; and it answered `None` for mismatched extents, which
/// the one call site turned into **zero** with `unwrap_or(0)`. Ten of the
/// thirteen copies used a bare `zip`, which truncates, so two volumes of
/// *different* extents were reported as differing in a few voxels — in a parity
/// suite, the failure reading as a pass.
///
/// So the extent and element-type mismatches are **refused by name** rather than
/// folded into an absence. The one thing that is legitimately absent — a
/// half-precision buffer, which no [`Voxels`] variant holds — is refused by name
/// too, for the same reason: `same` cannot answer there either, and saying so is
/// not the same as answering zero.
pub fn differing_voxels(left: &Voxels, right: &Voxels) -> Result<u64> {
    fn count<T: crate::voxels::VoxelElement>(left: &Voxels, right: &Voxels) -> Result<u64> {
        let left = left.view::<T>()?;
        let right = right.view::<T>()?;
        // Two flat slices where both are in standard layout, which a block
        // buffer is: the same count, without the strided iterator.
        if let (Some(left), Some(right)) = (left.as_slice(), right.as_slice()) {
            return Ok(left
                .iter()
                .zip(right)
                .filter(|(one, other)| one != other)
                .count() as u64);
        }
        Ok(left
            .iter()
            .zip(right.iter())
            .filter(|(one, other)| one != other)
            .count() as u64)
    }
    if left.shape() != right.shape() {
        return Err(Error::ShapeMismatch {
            expected: left.shape().to_vec(),
            got: right.shape().to_vec(),
        });
    }
    if left.dtype() != right.dtype() {
        return Err(Error::InvalidArgument(format!(
            "counting differing voxels: one volume holds {} and the other holds {}. Two element \
             types are not comparable voxel by voxel, and answering a count for them would be a \
             number about nothing.",
            left.dtype().numpy_name(),
            right.dtype().numpy_name()
        )));
    }
    match left.dtype() {
        Dtype::Bool => count::<bool>(left, right),
        Dtype::U8 => count::<u8>(left, right),
        Dtype::U16 => count::<u16>(left, right),
        Dtype::U32 => count::<u32>(left, right),
        Dtype::U64 => count::<u64>(left, right),
        Dtype::I8 => count::<i8>(left, right),
        Dtype::I16 => count::<i16>(left, right),
        Dtype::I32 => count::<i32>(left, right),
        Dtype::I64 => count::<i64>(left, right),
        Dtype::F32 => count::<f32>(left, right),
        Dtype::F64 => count::<f64>(left, right),
        // No `Voxels` variant holds one, so there is nothing to view and
        // nothing to count. `same` is in the same position.
        Dtype::F16 => Err(Error::InvalidArgument(
            "counting differing voxels: no buffer holds half-precision, so there is nothing to \
             compare. `Environment::same` cannot answer here either."
                .to_string(),
        )),
    }
}

/// [`differing_voxels`] over the executor's own buffers.
///
/// `Ok(None)` is the one honest absence: an accounting environment holds no
/// values, so there is nothing to difference. A mismatch of extent or element
/// type is an **error** and is propagated, because the executor guarantees
/// neither can happen here and a zero in their place would hide the day one
/// does.
fn differing_block_voxels(left: &BlockBuf, right: &BlockBuf) -> Result<Option<u64>> {
    let (BlockBuf::Array(left), BlockBuf::Array(right)) = (left, right) else {
        return Ok(None);
    };
    differing_voxels(left, right).map(Some)
}

#[cfg(test)]
mod differing_voxels_tests {
    use super::*;

    /// **The count refuses two volumes of different extents, by name** — which
    /// is the whole of G21, because the shape it replaces did not.
    ///
    /// The fixture is chosen so that the wrong implementation returns a
    /// *plausible* answer rather than an obviously silly one: the two volumes
    /// agree everywhere the smaller one reaches, so a bare `zip` — which
    /// truncates to the shorter iterator — answers **zero differing voxels** for
    /// a pair that do not even have the same shape. In a parity suite that reads
    /// as a pass. The assertion below is that we refuse instead, and the
    /// liveness partner is the `zip` itself, run here so the number it would
    /// have produced is on the record rather than described.
    #[test]
    fn counting_differing_voxels_refuses_two_extents_by_name() {
        use crate::voxels::Voxels;
        use ndarray::Array3;

        let small: Voxels = Array3::<u16>::from_elem((2, 3, 4), 7).into();
        let large: Voxels = Array3::<u16>::from_elem((2, 3, 8), 7).into();

        let error = differing_voxels(&small, &large).unwrap_err().to_string();
        assert!(
            error.contains("2, 3, 4") && error.contains("2, 3, 8"),
            "the refusal must name both extents, got {error}"
        );
        assert!(
            differing_voxels(&large, &small).is_err(),
            "and in either order"
        );

        // **Liveness: what the shape this replaces would have answered.**
        let truncating = small
            .view::<u16>()
            .unwrap()
            .iter()
            .zip(large.view::<u16>().unwrap().iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            truncating, 0,
            "the fixture must be one a truncating count answers plausibly, or this test is not \
             about truncation"
        );

        // The element type is refused by name too, and for the same reason.
        let other: Voxels = Array3::<u8>::from_elem((2, 3, 4), 7).into();
        let error = differing_voxels(&small, &other).unwrap_err().to_string();
        assert!(
            error.contains("uint16") && error.contains("uint8"),
            "the refusal must name both element types, got {error}"
        );

        // And it still counts when it can: the ordinary case, and one voxel of
        // it, so that a function returning zero unconditionally would fail here.
        let mut changed = Array3::<u16>::from_elem((2, 3, 4), 7);
        changed[[1, 2, 3]] = 8;
        let changed: Voxels = changed.into();
        assert_eq!(differing_voxels(&small, &small).unwrap(), 0);
        assert_eq!(differing_voxels(&small, &changed).unwrap(), 1);
    }
}

fn fold_constant(phase: &PhaseDecomposition, slots: &[&Chain], value: f64) -> Option<f64> {
    // A phase with a side output is never short-circuited. The short circuit is
    // licensed by `constant_maps_to`, which is an algebra over the *primary*
    // result and says nothing about the other arrays; skipping the block would
    // leave a hole in them, which the coverage guard would then report as a
    // failure of the op rather than of the skip. An op that can produce its side
    // outputs cheaply for a constant block skips inside `apply_side`.
    if phase
        .slots
        .iter()
        .any(|&slot| !slots[slot].side_outputs(phase.volume()).is_empty())
    {
        return None;
    }
    let mut current = value;
    for &slot in &phase.slots {
        current = slots[slot].constant_maps_to(current)?;
    }
    Some(current)
}

/// The side outputs each phase writes, in the order its slots write them.
///
/// A **fragment** phase whose slots declare side outputs is refused rather than
/// silently ignored: `run_fragment_task` does not apply the chain's slots at
/// all, so the arrays would be declared, allocated and never written, and the
/// coverage guard would then fire with a message about a hole rather than about
/// the phase being the wrong kind.
fn side_outputs_per_phase(
    decomposition: &Decomposition,
    slots: &[&Chain],
    work: &[PhaseWork<'_>],
) -> Result<Vec<Vec<Output>>> {
    let mut per_phase = Vec::with_capacity(decomposition.n_phases());
    for (index, phase) in decomposition.phases.iter().enumerate() {
        let declared: Vec<Output> = phase
            .slots
            .iter()
            .flat_map(|&slot| slots[slot].side_outputs(phase.volume()))
            .collect();
        if !declared.is_empty() && matches!(work[index], PhaseWork::Fragments(_)) {
            return Err(Error::InvalidArgument(format!(
                "phase {index} ({}) runs a fragment op, and its block ops declare {} side \
                 output(s) that nothing would write. A fragment phase applies no slot of the \
                 chain; put the op in a pixel phase, or emit the extra result as a fragment \
                 stream.",
                phase.names.join(">"),
                declared.len()
            )));
        }
        per_phase.push(declared);
    }
    Ok(per_phase)
}

/// One entry per distinct side output, and a refusal when two declarations of
/// one name disagree.
///
/// Two phases contributing to one array is legitimate — that is how a workflow
/// builds a table from several stages — but only if they agree about what the
/// array is. Two disagreeing declarations would make the array's shape depend on
/// which phase ran last.
fn distinct_side_outputs(per_phase: &[Vec<Output>]) -> Result<Vec<Output>> {
    let mut distinct: Vec<Output> = Vec::new();
    for phase in per_phase {
        for output in phase {
            match distinct.iter().find(|held| held.name == output.name) {
                None => distinct.push(output.clone()),
                Some(held) if held == output => {}
                Some(held) => {
                    return Err(Error::InvalidArgument(format!(
                        "side output {:?} is declared as {:?}/{} and as {:?}/{}",
                        output.name,
                        held.shape,
                        held.dtype.numpy_name(),
                        output.shape,
                        output.dtype.numpy_name()
                    )))
                }
            }
        }
    }
    Ok(distinct)
}

/// Where a task sits in the visit order the hints ask for.
///
/// A flat `[usize; 5]` so both policies are one comparable type: the *only*
/// difference between fusion and phase-major materialisation is where `phase`
/// sits in this key.
///
/// **Public because [`crate::simulate::ExecutorOrder`] calls it**, and calling
/// it is the point: a simulator claiming to model the executor's dispatch order
/// must not carry its own copy of that order. The alternative was a transcribed
/// key and a test comparing the two, which is a drift detector where sharing the
/// definition is a drift *impossibility*.
pub fn priority_key(task: &super::graph::Task, hints: &Hints) -> [usize; 5] {
    let axes = hints.visit_order.unwrap_or([0, 1, 2]);
    let spatial = [
        task.index[axes[0]],
        task.index[axes[1]],
        task.index[axes[2]],
    ];
    match hints.priority {
        SchedulePriority::PhaseMajor => {
            [task.phase, spatial[0], spatial[1], spatial[2], task.block]
        }
        SchedulePriority::BlockMajor => {
            [spatial[0], spatial[1], spatial[2], task.phase, task.block]
        }
    }
}

// ------------------------------------------------- choosing between paths --

/// The machine a plan is chosen for: how many blocks run at once, and how many
/// bytes they may hold between them.
///
/// **The information a block-size choice cannot be made without.** A plan
/// priced at one worker always answers "the largest block that fits" (see
/// [`Enumerating::concurrency`]), and a caller who fixes a block instead fixes
/// a number of blocks, which on a machine with more workers than blocks leaves
/// the rest parked. [`Host::detect`] is what a caller with nothing better to say
/// passes; a caller who knows its pool says [`Host::with_workers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Host {
    /// Blocks in flight at once: the worker pool.
    pub workers: usize,
    /// Bytes the blocks in flight may hold, as
    /// [`Constraints::budget_bytes`](crate::decomposition::Constraints::budget_bytes)
    /// means it.
    pub budget_bytes: u64,
}

/// Workers assumed where the machine cannot be asked.
///
/// Small on purpose, on the argument `budget::FALLBACK_BUDGET_BYTES` makes for
/// memory: a plan cut for four workers runs on forty at a few rounds too few
/// per phase, and one cut for forty runs on four at ten times the halo it
/// needs.
pub const FALLBACK_WORKERS: usize = 4;

impl Host {
    /// The machine this process runs on.
    ///
    /// * **Workers**: `std::thread::available_parallelism`, which on Linux
    ///   honours the CPU affinity mask and a cgroup CPU quota, so a container
    ///   limited to eight CPUs is an eight-worker machine whatever its host
    ///   has; [`FALLBACK_WORKERS`] where it cannot say.
    /// * **Memory**: [`crate::budget::default_budget_bytes`] — the
    ///   `BLOCKFLOW_MEMORY_BUDGET_BYTES` override, else half the machine or
    ///   three quarters of what is available from `/proc/meminfo`, else the
    ///   budget module's conservative fallback; and never more than the
    ///   process's memory cap leaves for blocks in flight when a cap is stated
    ///   or a cgroup sets one ([`crate::budget::process_cap`]).
    pub fn detect() -> Self {
        Self {
            workers: std::thread::available_parallelism().map_or(FALLBACK_WORKERS, |n| n.get()),
            budget_bytes: crate::budget::default_budget_bytes(),
        }
    }

    /// The same machine with a pool of `workers` (at least one).
    pub fn with_workers(mut self, workers: usize) -> Self {
        self.workers = workers.max(1);
        self
    }

    /// The same machine under a memory cap: blocks in flight get the cap's
    /// [`usable_bytes`](crate::budget::MemoryCap::usable_bytes).
    pub fn with_cap(mut self, cap: crate::budget::MemoryCap) -> Self {
        self.budget_bytes = cap.usable_bytes();
        self
    }

    /// [`Constraints`] for this machine: its concurrency and its budget, and
    /// the defaults for everything else.
    pub fn constraints(&self) -> Constraints {
        Constraints {
            expected_concurrency: self.workers.max(1),
            budget_bytes: Some(self.budget_bytes),
            ..Constraints::default()
        }
    }
}

/// The smallest block edge [`grid_candidates`] offers on an axis it cuts.
///
/// Below it a block is mostly halo for any op that reads a neighbourhood, and
/// the per-block overheads (a task, a read, a write, a chunk) start to rival
/// the work.
pub const MIN_GRID_EDGE: usize = 8;

/// How many blocks per worker [`choose_grid`] looks at, at most, before it
/// stops: room for a phase to run several rounds where that is what balances
/// the pool, without pricing lattices so fine that only the budget could want
/// them.
pub const GRID_BLOCKS_PER_WORKER: usize = 4;

/// The plan-wide block shapes worth pricing over `volume`: every grid that cuts
/// each axis into a power-of-two number of pieces of at least
/// [`MIN_GRID_EDGE`] (an axis may also stay whole), **in order of block
/// count**, fewest first, and among equal counts the more even shapes first.
///
/// **Per axis, not a scalar edge**, and that is the point of the function. A
/// scalar ladder clamps one edge to every axis, so it can offer cubes and the
/// volume and nothing between; an op whose reach is wide on two axes and
/// narrow on the third — a window in the image plane, a line along one axis —
/// is cut for free along the narrow one and expensively along the others, and
/// only a per-axis family contains the slab that says so. Measured on a vessel
/// segmentation of a `128 x 512 x 404` volume, whose plane-wide windows reach
/// 100 voxels in `y` and `x` and at most 2 in `z`: slabs of `[16, 512, 404]`
/// took 30% less CPU than `[64, 256, 256]` at the same eight blocks.
pub fn grid_candidates(volume: [usize; 3]) -> Vec<[usize; 3]> {
    let pieces = |extent: usize| -> Vec<usize> {
        let mut out = vec![1usize];
        let mut count = 2usize;
        while count <= extent && extent.div_ceil(count) >= MIN_GRID_EDGE {
            out.push(count);
            count *= 2;
        }
        out
    };
    let per_axis = [pieces(volume[0]), pieces(volume[1]), pieces(volume[2])];
    let mut shapes: Vec<(usize, usize, [usize; 3])> = Vec::new();
    for &a in &per_axis[0] {
        for &b in &per_axis[1] {
            for &c in &per_axis[2] {
                let block = [
                    volume[0].div_ceil(a),
                    volume[1].div_ceil(b),
                    volume[2].div_ceil(c),
                ];
                let blocks: usize = (0..3)
                    .map(|axis| volume[axis].div_ceil(block[axis]))
                    .product();
                // The spread of the edges, so that among grids of one block
                // count the one nearest a cube comes first: it is the one with
                // the least surface, and the order is part of the tie rule.
                let spread = block.iter().max().copied().unwrap_or(1)
                    / block.iter().min().copied().unwrap_or(1).max(1);
                shapes.push((blocks, spread, block));
            }
        }
    }
    shapes.sort();
    shapes.dedup_by_key(|entry| entry.2);
    shapes.into_iter().map(|(_, _, block)| block).collect()
}

/// A plan-wide grid [`choose_grid`] picked, the plan built on it, and what it
/// looked at to pick it.
pub struct ChosenGrid<T> {
    pub grid: BlockGrid,
    pub assembly: crate::assemble::Assembly,
    /// Whatever the caller's builder returned beside the assembly.
    pub built: T,
    /// The predicted makespan of the chosen plan, in the model's units.
    pub makespan: f64,
    /// Per phase of the chosen plan: its blocks in flight and what each is
    /// charged ([`ActiveSet`]).
    pub active: Vec<ActiveSet>,
    /// Every candidate looked at, with its predicted makespan, or why it was
    /// not priced.
    pub considered: Vec<([usize; 3], std::result::Result<f64, String>)>,
}

/// One phase's **active set** as the planner sized it: the blocks it may have
/// in flight at once under the memory budget, and the bytes each is charged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveSet {
    /// Bytes one block in flight is expected to hold
    /// ([`expected_bytes_per_block`]). The executor's admission charges the
    /// phase's first blocks this figure with the op margin, and later blocks
    /// what the first were measured to hold ([`Hints::memory`]).
    pub per_block: u64,
    /// Blocks in flight: the workers, the phase's blocks, or what the budget
    /// holds, whichever is fewest.
    pub in_flight: usize,
}

impl ActiveSet {
    /// What the phase holds at its widest: `per_block x in_flight`.
    pub fn bytes(&self) -> u64 {
        self.per_block.saturating_mul(self.in_flight as u64)
    }
}

/// The bytes each block of every phase of `decomposition` is charged against a
/// memory budget, margin included: [`Decomposition::active_bytes_per_block`]
/// through [`crate::budget::admission_bytes`]. What [`choose_grid`] plans the
/// blocks in flight with and what the executor's admission charges.
pub fn active_bytes_per_block(chain: &Chain, decomposition: &Decomposition) -> Vec<u64> {
    active_bytes_per_block_with(chain, decomposition, &[])
}

/// [`active_bytes_per_block`] with each fragment phase's own
/// [`FragmentOp::scratch_bytes`](crate::fragment::FragmentOp::scratch_bytes)
/// added: what the planner and the executor's admission charge. `work` may be
/// empty, which adds nothing.
pub fn active_bytes_per_block_with(
    chain: &Chain,
    decomposition: &Decomposition,
    work: &[PhaseWork<'_>],
) -> Vec<u64> {
    let scratch = scratch_bytes_per_block(decomposition, work);
    (0..decomposition.n_phases())
        .map(|phase| {
            crate::budget::admission_bytes(crate::budget::FrameworkFigure::Assumed(
                decomposition.active_bytes_per_block(chain, phase) + scratch[phase] as f64,
            ))
        })
        .collect()
}

/// Per phase: the bytes its fragment op says one block allocates beyond the
/// phase's buffers ([`FragmentOp::scratch_bytes`](crate::fragment::FragmentOp::scratch_bytes)),
/// at its largest block. Zero for every other phase, whose buffers the plan
/// counts from its chain.
pub fn scratch_bytes_per_block(decomposition: &Decomposition, work: &[PhaseWork<'_>]) -> Vec<u64> {
    decomposition
        .phases
        .iter()
        .enumerate()
        .map(|(index, phase)| match work.get(index) {
            Some(PhaseWork::Fragments(op)) => phase
                .blocks
                .iter()
                .map(|block| op.scratch_bytes(block.read.shape3()))
                .max()
                .unwrap_or(0),
            _ => 0,
        })
        .collect()
}

/// The same figures **without** the margin: what a block of each phase is
/// expected to hold, [`Decomposition::active_bytes_per_block`] as it is.
///
/// What the planner sizes the blocks in flight with. The margin is for op
/// scratch nothing declares, and on the vessel pipeline it made the charged
/// figure 1.3x to 5.5x what a block was measured to hold, so a plan sized on it
/// ran a third of the blocks it could afford — or, to keep the blocks in
/// flight, a finer grid paying a halo per block. The margin is applied where a
/// wrong figure would break the cap rather than slow the run: the executor's
/// first blocks of each phase are charged with it, and later blocks what the
/// first were measured to hold, never less than this figure.
pub fn expected_bytes_per_block(chain: &Chain, decomposition: &Decomposition) -> Vec<u64> {
    expected_bytes_per_block_with(chain, decomposition, &[])
}

/// [`expected_bytes_per_block`] with each fragment phase's own scratch added,
/// as [`active_bytes_per_block_with`] adds it.
pub fn expected_bytes_per_block_with(
    chain: &Chain,
    decomposition: &Decomposition,
    work: &[PhaseWork<'_>],
) -> Vec<u64> {
    let scratch = scratch_bytes_per_block(decomposition, work);
    (0..decomposition.n_phases())
        .map(|phase| {
            (decomposition.active_bytes_per_block(chain, phase) + scratch[phase] as f64).ceil()
                as u64
        })
        .collect()
}

/// **Size every phase's active set under `budget_bytes`** and price the plan
/// at it: the predicted makespan with each phase run at the blocks in flight
/// the budget allows, plus what the room left for the cache costs.
///
/// The budget is a **hard bound on the active set**: a phase none of whose
/// blocks fits alone makes the plan infeasible, and the error names the bytes
/// it needs. Below that, a phase runs fewer blocks at once than there are
/// workers rather than being refused — a slower plan that fits beats a fast one
/// that does not — and the makespan says how much slower.
///
/// **What is left for the cache is a cost, not a constraint.** A phase whose
/// blocks read a halo re-reads its neighbours' voxels, and the cost model's
/// read charge assumes those re-reads are served warm. The cache that serves
/// them holds what the budget leaves after the phase's blocks in flight; where
/// that is less than the phase's re-read bytes the shortfall is charged once
/// more at the model's read cost — a miss re-reads storage. With room to spare
/// the term is zero, so an uncapped plan is priced exactly as before.
/// Per phase: the most blocks that can usefully be in flight at once, from
/// its ops' [`crate::op::BlockOp::max_in_flight`], or `None` for no limit.
pub fn max_in_flight_per_phase(chain: &Chain, decomposition: &Decomposition) -> Vec<Option<usize>> {
    let slots = chain.slots();
    decomposition
        .phases
        .iter()
        .map(|phase| {
            phase
                .slots
                .iter()
                .filter_map(|&slot| slots.get(slot).and_then(|chain| chain.max_in_flight()))
                .min()
                .map(|limit| limit.max(1))
        })
        .collect()
}

pub fn price_under_budget(
    chain: &Chain,
    decomposition: &Decomposition,
    work: &[crate::fragment::PhaseWork<'_>],
    model: &super::decomposition::CostModel,
    workers: usize,
    budget_bytes: u64,
) -> Result<(f64, Vec<ActiveSet>)> {
    let workers = workers.max(1);
    let per_block = expected_bytes_per_block_with(chain, decomposition, work);
    let limits = max_in_flight_per_phase(chain, decomposition);
    if let Some((phase, &needed)) = per_block
        .iter()
        .enumerate()
        .find(|(_, &bytes)| bytes > budget_bytes)
    {
        return Err(Error::InvalidArgument(format!(
            "phase {phase} does not fit the budget: one block in flight needs {} MiB and the \
             budget for blocks in flight is {} MiB",
            needed.div_ceil(1 << 20),
            budget_bytes >> 20
        )));
    }
    let active: Vec<ActiveSet> = decomposition
        .phases
        .iter()
        .zip(&per_block)
        .zip(&limits)
        .map(|((phase, &bytes), limit)| {
            let held = budget_bytes.checked_div(bytes).unwrap_or(u64::MAX);
            ActiveSet {
                per_block: bytes,
                in_flight: workers
                    .min(phase.grid.n_blocks())
                    .min(usize::try_from(held).unwrap_or(usize::MAX))
                    .min(limit.unwrap_or(usize::MAX))
                    .max(1),
            }
        })
        .collect();
    let in_flight: Vec<usize> = active.iter().map(|set| set.in_flight).collect();
    let prices = phase_prices_at(chain, decomposition, work, model, &in_flight)?;
    let mut makespan = 0.0;
    for (index, ((cost, phase_makespan), set)) in prices.iter().zip(&active).enumerate() {
        makespan += phase_makespan;
        let phase = &decomposition.phases[index];
        let n = phase.grid.n_blocks();
        let images = phase.images_read(index).len().max(1) as f64;
        let halo_voxels =
            (cost.read_voxels_per_block / images - phase.grid.mean_core_voxels()).max(0.0) * images;
        if halo_voxels <= 0.0 || n <= 1 {
            continue;
        }
        let reread_bytes = halo_voxels * n as f64 * decomposition.dtype_at(index).size_of() as f64;
        let room = budget_bytes.saturating_sub(set.bytes()) as f64;
        let missed = (1.0 - room / reread_bytes).clamp(0.0, 1.0);
        if missed > 0.0 {
            makespan +=
                missed * halo_voxels * model.read_cost_per_voxel * rounds(n, set.in_flight) as f64;
        }
    }
    Ok((makespan, active))
}

/// **Choose the plan-wide block grid**: build the plan at each of
/// [`grid_candidates`] and keep the one the cost model predicts finishes first
/// on `host`, **within its memory budget**.
///
/// The price is [`price_under_budget`]: the phases' makespans at
/// `host.workers` — the same objective [`Enumerating`] minimises for one chain,
/// taken over a whole assembled plan: a phase of fewer blocks than workers
/// leaves the rest parked, a phase of more pays its halo once per block, and
/// the roofline in [`phase_makespan`] charges the reads a finer grid repeats —
/// except that **`host.budget_bytes` bounds each phase's active set**: a phase
/// whose blocks in flight would not fit runs fewer at once, priced as such, and
/// a candidate one of whose blocks does not fit alone is not chosen. So under a
/// tight cap the choice is between a finer grid at full parallelism and a
/// coarser one at less, on the predicted makespan of each. Neither is chosen
/// when the builder refuses.
///
/// Candidates are tried fewest blocks first, up to
/// [`GRID_BLOCKS_PER_WORKER`] per worker, and past that only until one fits —
/// which is what a volume too large for a coarse grid needs. Ties keep the
/// coarser grid. The choice is a function of the volume, the plan and `host`,
/// so it is the same for the same inputs.
///
/// When nothing fits, the error states the **smallest memory cap that would**:
/// the least, over the candidates, of their largest block's charge, plus the
/// cap's reserve ([`crate::budget::MemoryCap::needed_for`]).
///
/// `build` is handed a grid and returns the plan on it, which is how a plan
/// whose phases depend on the grid (per-phase choices, partitions) is priced as
/// it would run.
pub fn choose_grid<T>(
    volume: [usize; 3],
    host: &Host,
    model: &super::decomposition::CostModel,
    mut build: impl FnMut(BlockGrid) -> Result<(crate::assemble::Assembly, T)>,
) -> Result<ChosenGrid<T>> {
    let limit = GRID_BLOCKS_PER_WORKER.saturating_mul(host.workers.max(1));
    let mut considered = Vec::new();
    let mut best: Option<(f64, BlockGrid, crate::assemble::Assembly, T, Vec<ActiveSet>)> = None;
    // The least any candidate's largest block needed, for the error.
    let mut least_needed: Option<u64> = None;
    for block in grid_candidates(volume) {
        let grid = BlockGrid::new(volume, block)?;
        if grid.n_blocks() > limit && best.is_some() {
            break;
        }
        let priced = build(grid.clone()).and_then(|(assembly, built)| {
            let needed = expected_bytes_per_block_with(
                &assembly.workflow.chain,
                &assembly.decomposition,
                &assembly.work(),
            )
            .into_iter()
            .max()
            .unwrap_or(0);
            least_needed = Some(least_needed.map_or(needed, |least| least.min(needed)));
            let (makespan, active) = price_under_budget(
                &assembly.workflow.chain,
                &assembly.decomposition,
                &assembly.work(),
                model,
                host.workers.max(1),
                host.budget_bytes,
            )?;
            Ok((makespan, assembly, built, active))
        });
        match priced {
            Err(error) => considered.push((block, Err(error.to_string()))),
            Ok((makespan, assembly, built, active)) => {
                considered.push((block, Ok(makespan)));
                if best
                    .as_ref()
                    .is_none_or(|(old, ..)| makespan.total_cmp(old).is_lt())
                {
                    best = Some((makespan, grid, assembly, built, active));
                }
            }
        }
    }
    match best {
        Some((makespan, grid, assembly, built, active)) => Ok(ChosenGrid {
            grid,
            assembly,
            built,
            makespan,
            active,
            considered,
        }),
        None => {
            let minimum = least_needed.map_or(String::new(), |needed| {
                format!(
                    " The smallest active set any candidate needs is {} MiB (one block of its \
                     largest phase), so the least memory cap that can run this plan is about \
                     {} MiB.",
                    needed.div_ceil(1 << 20),
                    crate::budget::MemoryCap::needed_for(needed).div_ceil(1 << 20)
                )
            });
            Err(Error::InvalidArgument(format!(
                "choose_grid: no block grid over {volume:?} could be planned on {} workers within \
                 a budget of {} MiB for blocks in flight.{minimum} The candidates said: {}",
                host.workers,
                host.budget_bytes >> 20,
                considered
                    .iter()
                    .map(|(block, why)| format!(
                        "{block:?}: {}",
                        why.as_ref().err().map_or("", |e| e)
                    ))
                    .collect::<Vec<_>>()
                    .join("; ")
            )))
        }
    }
}

/// The block edge a phase running `chain` over `volume` would be given under
/// `constraints`: the largest candidate that fits, cut only on the axes the
/// reach admits.
///
/// The same arithmetic [`Greedy`] does, extracted so that a decision taken
/// *before* the partition — which of several ways of computing one result to
/// run — can be priced at the block the run will actually use rather than at a
/// block nobody chose. It is the whole chain's reach rather than a phase's,
/// because the partition is not known yet; that over-states the halo, which is
/// the direction the cost model is stated to be safe in.
pub fn planned_block(
    chain: &Chain,
    volume: [usize; 3],
    dtype: Dtype,
    constraints: &Constraints,
) -> Result<[usize; 3]> {
    let reach = chain.reach_spec(volume)?;
    // The whole chain as one phase, which is what this function is asked about;
    // its slots are `0..n` and every source leaf in it is one this run reads.
    let slots = chain.slots();
    let group: Vec<usize> = (0..slots.len()).collect();
    let traffic = super::decomposition::PhaseTraffic {
        images_read: super::decomposition::images_read_by(&slots, &group, volume)?,
        writes_an_image: true,
        // A run of chain slots is a pixel phase: it reads and computes once.
        repeats: 1,
        chain_buffers: super::decomposition::resident_buffers_of(&slots, &group),
    };
    let mut candidates = constraints.block_candidates.clone();
    candidates.sort_unstable_by(|a, b| b.cmp(a));
    let mut ignored = CandidateTally::default();
    for edge in candidates {
        // The same floor `Greedy` applies, so that a branch is priced at the
        // block the run will really use rather than at one the planner would
        // have refused to cut.
        if let Some((grid, _cost)) = affordable_candidate(
            constraints,
            &reach,
            volume,
            edge,
            &mut ignored,
            |grid| {
                price_phase(
                    grid,
                    &reach,
                    chain.cost_per_voxel_in(grid.block()),
                    1,
                    false,
                    dtype.size_of() as f64,
                    &constraints.model,
                    traffic,
                )
            },
            |cost| constraints.affords_working_set(cost),
        ) {
            return Ok(grid.block());
        }
    }
    // Nothing fits, and saying so is `decompose`'s job with `decompose`'s
    // message. The whole volume is the block a caller pricing a branch should
    // use in the meantime: it is the one grid that always exists.
    Ok(volume)
}

/// Resolve every [`Chain::Alternative`] in `chain` to its **cheapest** branch,
/// priced at `block`.
///
/// **This is a planning decision, and it is the one planning decision that could
/// not be taken until now.** `Chain::Alternative` has always been the way to say
/// "two ways of computing the same thing" — its own documentation puts it as
/// *reach is budgeted for every branch, execution runs one* — but `taken` was
/// whatever the chain's author wrote, so a chain carrying a fast path and a
/// general one ran whichever was named. The declarations needed to choose
/// between them are [`BlockOp::cost_per_voxel`] and, for a path whose advantage
/// depends on the block it is given, [`BlockOp::cost_per_voxel_in`]. Both are
/// declared by the op; nothing here knows what any branch does.
///
/// [`BlockOp::cost_per_voxel`]: crate::op::BlockOp::cost_per_voxel
/// [`BlockOp::cost_per_voxel_in`]: crate::op::BlockOp::cost_per_voxel_in
///
/// **Why choosing is safe, in the two senses that matter.**
///
/// * *It cannot invalidate a plan.* Every fold a plan is built from treats an
///   `Alternative` as the max over branches — reach, cost, and therefore the
///   halo, the valid regions and the budget — so a plan built for one branch is
///   a plan for every branch. That is not a coincidence, it is what `taken`
///   being an index into equally-planned branches means.
/// * *It cannot change an answer.* Branches of an `Alternative` are candidates
///   for one image: [`Chain::produces`] already refuses branches that write
///   different element types, and [`Chain::placed_output_shape`] already refuses
///   branches that write different extents. That the values agree is the chain
///   author's claim, exactly as it was before anything chose between them — what
///   changes here is *which* path computes, never what a path computes.
///
/// **The ordering, stated because it is a compromise.** The branch is chosen
/// before the partition, and the partition is what fixes the block; so `block`
/// is the block the *whole chain* would be given ([`planned_block`]) rather than
/// the block the phase this slot lands in will get. The two differ only when the
/// partition changes the reach enough to change the candidate, and the direction
/// of the error is known: a whole-chain reach is at least a phase's, so the
/// block is at most the phase's, so a path whose advantage grows with the block
/// is under-sold. Under-selling the fast path is the safe mistake — it keeps the
/// general one, which is the branch that is always correct.
///
/// A nested `Alternative` inside a chosen branch is resolved too, and one inside
/// a branch that is not chosen is left as it was: it is not going to run, and
/// rewriting it would put a decision in the plan about work that will not happen.
pub fn choose_branches(chain: Chain, block: [usize; 3]) -> Chain {
    match chain {
        Chain::Alternative { branches, taken } => {
            let mut chosen = taken;
            let mut best = f64::INFINITY;
            for (index, branch) in branches.iter().enumerate() {
                let cost = branch.cost_per_voxel_in(block);
                // Strictly cheaper, so ties keep the lower index and the choice
                // is a function of the branches rather than of their order in a
                // sort. A planner that is not deterministic is not a planner.
                if cost < best {
                    best = cost;
                    chosen = index;
                }
            }
            let branches: Vec<Chain> = branches
                .into_iter()
                .enumerate()
                .map(|(index, branch)| {
                    if index == chosen {
                        choose_branches(branch, block)
                    } else {
                        branch
                    }
                })
                .collect();
            Chain::Alternative {
                branches,
                taken: chosen,
            }
        }
        Chain::Sequence(children) => Chain::Sequence(
            children
                .into_iter()
                .map(|child| choose_branches(child, block))
                .collect(),
        ),
        Chain::Parallel { branches, combine } => Chain::Parallel {
            branches: branches
                .into_iter()
                .map(|branch| choose_branches(branch, block))
                .collect(),
            combine,
        },
        leaf => leaf,
    }
}

/// [`choose_branches`] at the block [`planned_block`] derives, which is the call
/// a caller who has a `Constraints` and no reason to name a block wants.
///
/// It is a free function rather than a step inside [`Strategy::decompose`]
/// because the chain belongs to the `Workflow` and `decompose` is handed it by
/// reference: the decision is recorded *in the chain*, where `taken` lives and
/// where the executor reads it, rather than in the `Decomposition`, which
/// records op names and not implementations. A plan carrying a branch index
/// would be a plan whose meaning depended on a chain it does not hold.
pub fn choose_paths(
    chain: Chain,
    volume: [usize; 3],
    dtype: Dtype,
    constraints: &Constraints,
) -> Result<Chain> {
    let block = planned_block(&chain, volume, dtype, constraints)?;
    Ok(choose_branches(chain, block))
}

// ------------------------------------------------------------ strategies --

/// The oracle: one block, no seams, one phase, serial.
///
/// Obviously correct — there is no halo to get wrong and no seam to stitch — so
/// every other strategy's output must equal this one's. That is the whole
/// conformance suite, and it needs no reference implementation written by hand.
#[derive(Debug, Default, Clone, Copy)]
pub struct Trivial;

impl Strategy for Trivial {
    fn name(&self) -> &'static str {
        "trivial"
    }

    fn decompose(&self, workflow: &Workflow, _constraints: &Constraints) -> Result<Decomposition> {
        let grid = BlockGrid::whole(workflow.shape)?;
        let slots = workflow.chain.slots();
        let reach = workflow.chain.reach_spec(workflow.shape)?;
        let names = slots.iter().map(|slot| slot.display_name()).collect();
        let decomposition = Decomposition::finish(
            &workflow.chain,
            workflow.shape,
            workflow.dtype,
            vec![PhaseDecomposition::derive(
                (0..slots.len()).collect(),
                names,
                reach,
                [0, 0, 0],
                grid,
            )],
        )?;
        // The oracle has exactly one plan to offer, so it consults the ops'
        // constraint by *checking* rather than by choosing: an op that mandates
        // anything other than the whole volume is told plainly that this
        // strategy has nothing for it, instead of being handed the one grid it
        // cannot use.
        check_block_constraints(&workflow.chain, &decomposition)?;
        Ok(decomposition)
    }

    fn hints(&self, _workflow: &Workflow, _decomposition: &Decomposition) -> Hints {
        Hints {
            visit_order: None,
            priority: SchedulePriority::PhaseMajor,
            concurrency: 1,
            cache_bytes: 0,
            prefetch_depth: 0,
            prefetch_chunk_bytes: 0,
            storage: StorageSettings::default(),
            keep_images: BTreeSet::new(),
            // **Nothing released, and that is the safe default a strategy can
            // take.** Whether the caller wants its input back afterwards is a
            // property of the caller and not of the plan, so a strategy has
            // nothing to say about it; see `Hints::release_images`.
            release_images: BTreeSet::new(),
            // **The policy every strategy advises, and the one that answers
            // `1` under this strategy's own concurrency.** A slab count is
            // derived from the pool and the block lattice, so a strategy states
            // the rule and not a number; see `SlabPolicy` for why the rule is
            // "fill idle workers" rather than a tuning curve.
            slab_policy: SlabPolicy::default(),
            memory: Some(crate::budget::process_budget()),
        }
    }
}

/// Choose the cuts by the `O(n^2)` dynamic program, with the block size for
/// each phase chosen independently. The `2^(n-1)` enumeration is retained and
/// selectable — see [`PartitionSearch`].
///
/// Per-phase block sizes are separable given the partition — the total is
/// `sum over phases of makespan_p` and the budget binds each phase
/// independently — so choosing them is an inner loop over candidates rather
/// than a `candidates^phases` product.
///
/// # The objective is a makespan, and that is what makes the block choice real
///
/// The per-phase block edge has always been an inner loop here. What it lacked
/// was a reason to answer differently in different phases. The old objective was
/// the phase's **serial work**, `cost_per_block x n_blocks`, and that is
/// `volume x redundancy x per-voxel` — `n_blocks` cancels, `redundancy >= 1`
/// falls monotonically as the block grows, and so the sweep answered *"the
/// largest candidate"* in every phase of every chain. The freedom was on paper.
///
/// It has to be more than read volume, because a smaller block trades two things
/// against each other and read volume is only one of them:
///
/// * it **raises** the read, by `prod((B + lo + hi) / B)` per cut axis — that is
///   the term the old objective had, and the term that makes a fragment-and-join
///   op want one block;
/// * it **creates** the concurrency, because the unit of parallelism is the
///   block. At one block a phase has one task, and a pool of 40 workers runs it
///   on one thread with 39 parked. A local op — reach zero, redundancy `1.0` at
///   every grid — pays *nothing* for the cut and is the whole width of the pool
///   faster for it. Read volume alone cannot see that: it is the same number at
///   every edge, and the tie-break then takes the largest.
///
/// So the objective is the phase's predicted **wall clock** — [`phase_makespan`],
/// the larger of a pool bound and a channel bound — summed over phases, which
/// are sequential because a phase boundary is a materialisation. `workers` is
/// [`Enumerating::concurrency`], the same number [`Strategy::hints`] hands the
/// executor; no coefficient is invented, and both bounds are built from
/// [`CostModel`](crate::decomposition::CostModel) as it already is.
///
/// **At `concurrency == 1` this is the old objective exactly**, bit for bit —
/// see [`phase_makespan`]. That is deliberate twice over: no plan built before
/// this moves, and the old objective stays reachable as the **negative
/// control**, a search that cannot see task count, takes one block everywhere,
/// and looks optimal on read volume while running on one thread.
///
/// # What it does not price
///
/// **Residency**, in two halves that go opposite ways and are worth separating.
///
/// * *The block half can only improve.* `budget_bytes` binds the measured
///   admission charge for `working_set_bytes_per_block x expected_concurrency`
///   per phase, and that test is monotone in the working set; a phase this
///   objective moves to a *smaller* block has a strictly smaller working set,
///   and one it leaves alone has the same.
///   `tests/per_phase_block.rs` asserts the priced peak does not rise.
/// * *The partition half can rise.* More phases means more intermediate images
///   alive, and buying a cut in order to give one half its own grid is exactly
///   what this objective does. The cut is priced — it has to pay its own
///   `materialise_cost_per_voxel` — but it is priced in **time**, and a whole
///   intermediate image is a lot of bytes to buy with seconds. A caller whose
///   ceiling is bytes says so with `budget_bytes`, or leaves `concurrency` at
///   one. This is the one direction in which raising `concurrency` is not free,
///   and it is stated here rather than discovered at tile scale.
///
/// **Anything that would break the DP.** Both bounds read this phase's own grid,
/// this phase's own price and the pool width, so the objective is additive over
/// phases and local to one group — see [`PartitionSearch`], whose list of what
/// would break additivity this does not join.
#[derive(Debug, Clone)]
pub struct Enumerating {
    /// Blocks the run will hold in flight — handed to the executor by
    /// [`Strategy::hints`], and the `workers` of the makespan objective above.
    ///
    /// `1` is the negative control and the default: it makes the objective the
    /// serial work total, which is monotone in the block edge, so every phase
    /// takes the largest candidate that fits.
    pub concurrency: usize,
    pub priority: SchedulePriority,
    /// Which search over contiguous partitions picks the cuts. Both give the
    /// same plan; see [`PartitionSearch`].
    pub search: PartitionSearch,
}

impl Default for Enumerating {
    fn default() -> Self {
        Self {
            concurrency: 1,
            priority: SchedulePriority::PhaseMajor,
            search: PartitionSearch::default(),
        }
    }
}

/// How [`Enumerating`] searches the space of contiguous partitions.
///
/// The two answer the same question, and where the precondition below holds
/// they return the **same partition** — not merely one of equal cost, which
/// matters because a plan's phase boundaries are asserted all over this crate.
/// `tests/partition_search.rs` sweeps random chains asserting exact agreement.
///
/// # The precondition is additivity
///
/// The dynamic program is licensed by exactly one property, and it is worth
/// writing as an equation rather than carrying as an intuition:
///
/// ```text
/// cost(partition) = sum over its groups of price(group)
/// ```
///
/// with `price(j..i)` a function of that group's slots and nothing else. It
/// holds here, and each clause of it is checkable:
///
/// * [`price_phase`] is charged per phase and the phase makespans are summed —
///   the same arithmetic [`predicted_makespan`] re-does over a finished plan,
///   one phase at a time. [`phase_makespan`] turns a per-block cost into a
///   phase time out of that phase's own grid, that phase's own read, and the
///   pool width, so it is as local to one group as the price it multiplies. At
///   `concurrency == 1` it reduces to `cost_per_block x n_blocks` and this is
///   [`crate::decomposition::predicted_cost`] exactly;
/// * [`crate::decomposition::summarise_slots`] and
///   [`crate::decomposition::constraint_for`] fold over the group alone, so the
///   reach, the traversal preferences and the mandate are the group's own;
/// * [`compute_charge_per_voxel`] is asked at the grid *this* phase chose, and the
///   budget is checked against that phase's own working set — so the block edge
///   is an inner loop, not a coupling between phases;
/// * and the one term that looks positional — `is_materialised`, "this phase
///   writes an intermediate rather than the workflow's output" — is `i < n`. It
///   depends on where the group *ends* and on nothing about the other groups.
///
/// # What would break it
///
/// This list is the specification for the heuristics that would have to replace
/// the DP, and the reason the enumeration is kept rather than deleted. Any one
/// of these makes `price` depend on more than its own group, at which point
/// `Exhaustive` is the correct search and the DP is not:
///
/// 1. **A materialisation charge that knows its consumer.** Today an
///    intermediate costs `materialise_cost_per_voxel` per core voxel whoever
///    reads it. Charge the *reader's* halo — the redundant re-read of a
///    boundary — and the price of group `j..i` depends on group `i..k`.
/// 2. **A cost of changing the block edge between phases.** Per-phase edges are
///    free of each other now. A rechunk penalty, or a cache that only survives
///    a boundary when the grids agree, couples adjacent phases. (Recoverable:
///    carry the chosen edge in the DP state, at `O(B^2 n^2)`.)
/// 3. **A budget that is global rather than per phase.** `budget_bytes` binds
///    one phase's working set at a time. A budget over the intermediates *alive
///    at once*, or a cap on total intermediate storage, is a knapsack across
///    groups and no prefix cost summarises it.
/// 4. **Any non-linear function of the phase count.** A fixed per-phase
///    overhead is additive and fine; a term in `n_phases^2`, or a hard cap on
///    phases, is not — though a cap is recoverable by adding the count to the
///    DP state.
/// 5. **Data-dependent savings priced at plan time.** The empty-block short
///    circuit fires only when *every remaining op* declares
///    `constant_maps_to`, which is a property of the whole suffix. Pricing it
///    would make a group's cost depend on every group after it.
/// 6. **Cost that is not a sum over a linear chain at all** — a fan-in whose
///    branches must be cut consistently, or fusing non-adjacent ops. Then the
///    plan is not a 1-D contiguous partition and neither search here applies.
/// 7. **A per-phase quantity folded from the phases before it.** The planner
///    prices every phase at `workflow.dtype` and at `workflow.shape`; an op
///    that changes the element type or the volume is priced as if it had not.
///    Were that fixed by folding the declared types and shapes, the folded
///    value would still be a function of the cut point `j` alone, so the DP
///    would survive — but only because the fold runs over a *prefix*. A fold
///    that depended on where the earlier cuts fell would not.
///
/// Note what is *not* on this list. Forced barrier cuts, budget-infeasible
/// groups and mandate conflicts are all local facts about one group, so they
/// are edges the DP simply does not take.
///
/// # A separate fact, for whoever prunes the inner scan: `price` is **not**
/// monotone
///
/// The obvious way to make the DP near-linear is an early exit: for a fixed
/// right end `i`, scan `j` leftwards and stop once `price(j..i)` alone exceeds
/// the best candidate already found for `i` — sound if prices are non-negative
/// (so `best[j] + price >= price`) **and** `price(j..i)` never falls as the
/// group widens. The first half holds. The second does not, and the
/// counterexample is a configuration this crate already has a test for.
///
/// Three ops each reaching 200 voxels on a 512-voxel axis, `split_axes = [0]`,
/// one candidate edge of 64:
///
/// ```text
/// slots 0..1   reach 200   splittable [0]   8 blocks   redundancy  7.25    507904
/// slots 0..2   reach 400   splittable [0]   8 blocks   redundancy 13.5    1359872
/// slots 0..3   reach 600   splittable  []   1 block    redundancy  3.34     471040
/// ```
///
/// The third widening is **cheaper than either of the first two, and cheaper
/// than the single slot**. Nothing has gone wrong: at a folded reach of 600 the
/// dependency spans the axis, [`splittable_axes`] stops offering to cut it, the
/// grid collapses to one block, and the amplification falls from 13.5x to
/// 3.3x. No forced cut prevents this group either — `barrier_cuts` fires on
/// slots that are *individually* full-reach, and none of these three is.
///
/// So the sources of non-monotonicity, all of them the same shape — **widening
/// changed which grid was chosen**:
///
/// * **[`splittable_axes`] dropping an axis** once the folded reach spans it,
///   as above. This is the big one, and it can cut the price by a factor.
/// * **A mandating op joining the group.** Its extent replaces the candidate
///   list entirely ([`crate::op::BlockConstraint::lattice`]), so the new grid
///   bears no relation to the old one and the price may go either way.
/// * **[`compute_charge_per_voxel`] at a changed block**, for an op whose cost has a
///   block extent in its denominator.
/// * **[`rounds`] crossing a step**, once the objective is a makespan: a
///   widening that costs a phase one more round is a jump the fixed-grid
///   argument does not cover either. Same shape as the three above — widening
///   changed what was chosen — and it is one more reason the prune stays
///   unwritten.
///
/// And two conditions the argument quietly assumes: every model coefficient and
/// every `cost_per_voxel` is non-negative (a negative one breaks both halves at
/// once), and the exit must compare **strictly** greater — the DP's key is the
/// lexicographic triple, so a wider group whose price merely *equals* the
/// running best can still win on the phase count or the cut mask.
///
/// What *is* safe: hold the grid fixed and the price is monotone. The folded
/// reach only grows ([`crate::reach::Reach::add`] sums per side, and `All`
/// absorbs), so redundancy only grows; `distinct_orders` only grows;
/// infeasibility is absorbing in this direction, because the working set only
/// grows and a mandate or space conflict cannot be undone by adding a member.
/// A budget that forces a *smaller* edge raises the *work* total too, since the
/// read is `volume x prod((B + lo + hi) / B)` and that falls with `B`. (Under
/// the makespan objective a smaller edge may still be cheaper because it buys
/// rounds — that is about which grid is chosen, not about the price at a fixed
/// one.) And the concern that a wider group swallows a phase boundary and its
/// write does **not** apply: `is_materialised` is `i < n`, so for a fixed `i` it is the same for
/// every `j`, and the saved boundary is priced in `best[j]`, outside this term.
///
/// An exact prune is therefore still available — it has to restart its bound
/// whenever the chosen grid changes, which happens at most a few times per axis
/// as the reach grows. That is design work, not a one-line guard.
/// **A parameter of the planner rather than of the answer**, and the first entry
/// in that space; [`crate::decomposition::BlockLadder`] is the second and
/// carries the space's definition and its acceptance bar. Every variant here
/// computes the same volume; what differs is which decomposition is chosen and
/// what the choosing costs.
///
/// [`splittable_axes`]: crate::decomposition::splittable_axes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartitionSearch {
    /// `best[i] = min over j < i of best[j] + price(j..i)`, at `O(n^2)` priced
    /// groups. The default.
    #[default]
    Dp,
    /// Every one of the `2^(n-1)` contiguous partitions, priced whole.
    ///
    /// Kept because the DP's licence is the additivity above, and a cost model
    /// that breaks it needs a search that never assumed it. It is also the
    /// oracle the DP is tested against.
    Exhaustive,
    /// **No partition at all: every slot in one phase, and only the block edge
    /// is chosen.**
    ///
    /// Not an optimisation of the two above — it answers a different question,
    /// and the difference is who decides the fusion. A caller that has already
    /// decided its chain is one phase, for a reason the cost model cannot see,
    /// does not want a search that may cut it. The case this was built for is a
    /// consumer's thinning stage: it fuses `n` passes into one round because the
    /// phase it really runs is an [`crate::iterate::IterativeOp`] with **one**
    /// substage, and the chain it hands a planner is a stand-in with `n` slots.
    /// Asking the DP about that stand-in gets a correct answer to a question the
    /// stage cannot act on — measured there, it returns one phase at one pass
    /// per round, two at two and four at four, buying a materialisation per pass
    /// that an iterative op has no way to perform.
    ///
    /// So the group is given and the sweep over [`Constraints::block_candidates`]
    /// is the whole of the search. That sweep is not re-implemented: it is the
    /// same [`PhasePricer`], the same [`price_phase`], the same
    /// [`phase_makespan`] and the same tie-break — *lower makespan, then the
    /// larger edge* — which is the point, because a caller that hand-rolls it
    /// prices a grid the search would never offer the moment either drifts.
    ///
    /// **A barrier is refused rather than fused over.** A full-reach op must be
    /// alone in its phase ([`crate::decomposition::is_planning_barrier`]), and a
    /// caller asking for one group across one is asking for a plan that is not
    /// legal rather than one that is merely expensive. The two searches drop
    /// such a partition and carry on; this one has nothing to carry on to, so it
    /// says so by name.
    ///
    /// [`Constraints::block_candidates`]: crate::decomposition::Constraints::block_candidates
    SingleGroup,
}

/// The longest chain the `O(n^2)` DP will plan.
///
/// What bounds it is not the search — `O(n^2)` priced groups at `n = 32` is 528
/// of them — but the **cut mask**, a `u32` in which bit `i` means "cut between
/// slot `i` and slot `i + 1`". `barrier_cuts`, `groups_for` and the tie-break
/// key all read that mask, so a chain needs `n - 1 <= 32` bits to state its own
/// boundaries. Widening the mask is the change that raises this, and it is a
/// mechanical one.
pub const MAX_SLOTS: usize = 32;

/// The longest chain [`PartitionSearch::Exhaustive`] will plan.
///
/// Enumeration is `2^(n-1)` partitions — 524288 at `n = 20` — and past this it
/// refuses rather than quietly taking minutes. This is the limit the DP exists
/// to lift, and it is the only thing `Exhaustive` costs.
pub const MAX_EXHAUSTIVE_SLOTS: usize = 20;

// -- one contiguous run of slots, folded, priced, and searched over ---------

/// One contiguous run of slots, folded a slot at a time.
///
/// The incremental fold is what keeps the DP at `O(n^2)` group prices: for a
/// fixed start the run grows by one slot per step, and the reach, the names and
/// the traversal preferences grow with it, so extending `j..i` to `j..i+1`
/// costs one slot's work rather than the run's.
///
/// It reproduces [`crate::decomposition::summarise_slots`] exactly, *including*
/// which slot a refused fold blames: that function stops at the first slot that
/// cannot join, and so does this, so every longer run from the same start
/// reports the same message. `tests/partition_search.rs` asserts the agreement
/// over every contiguous run of randomly generated chains.
#[derive(Debug, Clone)]
struct GroupFold {
    start: usize,
    end: usize,
    reach: Option<Reach>,
    names: Vec<String>,
    orders: Vec<[usize; 3]>,
    /// The first slot that could not join, in `summarise_slots`' own words.
    refusal: Option<String>,
}

impl GroupFold {
    fn new(start: usize) -> Self {
        Self {
            start,
            end: start,
            reach: None,
            names: Vec::new(),
            orders: Vec::new(),
            refusal: None,
        }
    }

    /// Take in the next slot, so the fold covers `start..end + 1`.
    fn extend(&mut self, slots: &[&Chain], volumes_at: &[[usize; 3]]) {
        let chain = slots[self.end];
        let volume = volumes_at[self.end];
        self.end += 1;
        self.names.push(chain.display_name());
        for order in chain.preferred_iterations() {
            if !self.orders.contains(&order) {
                self.orders.push(order);
            }
        }
        if self.refusal.is_some() {
            return;
        }
        // The first slot's space is the run's; see `summarise_slots` for why
        // this is not `Reach::none()` plus an addition.
        let stated = match chain.reach_spec(volume) {
            Ok(stated) => stated,
            Err(err) => {
                self.refusal = Some(err.to_string());
                return;
            }
        };
        self.reach = match self.reach.take() {
            None => Some(stated),
            Some(so_far) => match so_far.add(&stated) {
                Ok(folded) => Some(folded),
                Err(err) => {
                    self.refusal = Some(err.to_string());
                    return;
                }
            },
        };
    }
}

/// A contiguous run of slots, priced at the block edge it chose.
///
/// The derived [`PhaseDecomposition`] is deliberately **not** held. Deriving one
/// materialises a `BlockGeometry` per block, and the search prices `O(n^2)` runs
/// of which it keeps one partition's worth; the parts a phase is derived *from*
/// are a grid, two reaches and a list of names, so the search carries those and
/// derives once, for the plan it returns.
#[derive(Debug, Clone)]
struct PricedGroup {
    total: f64,
    reach: Reach,
    halo: Reach,
    names: Vec<String>,
    grid: BlockGrid,
}

impl PricedGroup {
    fn into_phase(self, start: usize, end: usize) -> PhaseDecomposition {
        PhaseDecomposition::derive(
            (start..end).collect(),
            self.names,
            self.reach,
            self.halo,
            self.grid,
        )
    }
}

/// What pricing one contiguous run came to.
///
/// **Not boxed, deliberately.** Clippy sees a large variant beside a small one
/// and suggests a `Box`. This value is returned by `price` and consumed
/// immediately; it is never collected. The DP prices `O(n^2)` runs, so boxing
/// would buy a smaller `enum` nobody stores at the price of an allocation per
/// run on the search's hot path.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone)]
enum GroupPrice {
    Priced(PricedGroup),
    /// Not usable as a phase. The string, when there is one, is a reason that is
    /// **not** the budget — two ops that cannot share a block, a reach in two
    /// coordinate spaces, a mandate no grid meets — kept so a final refusal can
    /// name it instead of blaming a budget that was never the problem.
    ///
    /// It is carried beside the price rather than raised, because *which*
    /// refusal a caller reports depends on the order it visits runs in, and the
    /// two searches visit in different orders.
    Refused(Option<String>),
}

/// What a plan predicts it will take on `workers`, under `model`.
///
/// [`crate::decomposition::predicted_cost`] is the same walk over the same
/// phases with the same [`price_phase`] arguments; the one difference is the
/// factor a phase's per-block cost is multiplied by — `n_blocks` there, and
/// [`rounds`] here. So `predicted_cost` is this at `workers == 1`, bit for bit,
/// and the relation is the whole of the change [`Enumerating`] documents.
///
/// It exists for the reason `predicted_cost` gives for itself: the search now
/// minimises a quantity, and a quantity nobody can read back off the plan is a
/// claim nobody can check. `tests/per_phase_block.rs` checks it — that the plan
/// the search returns is the plan that minimises this over the reachable ones.
///
/// The units are the model's: voxelwise maps under
/// [`CostModel::default`](crate::decomposition::CostModel::default),
/// nanoseconds under one calibrated from a [`crate::statistics::Snapshot`].
///
/// `work` is what [`crate::decomposition::predicted_cost`] takes it for, word
/// for word: a fragment or iterative phase owns no chain slot, and without it
/// such a phase prices at zero compute and at a read and a write it may not
/// perform. `&[]` is allowed for a plan that is all pixels and is **refused**
/// for one that is not.
pub fn predicted_makespan(
    chain: &Chain,
    decomposition: &Decomposition,
    work: &[crate::fragment::PhaseWork<'_>],
    model: &super::decomposition::CostModel,
    workers: usize,
) -> Result<f64> {
    Ok(
        predicted_phase_prices(chain, decomposition, work, model, workers)?
            .into_iter()
            .map(|(_, makespan)| makespan)
            .sum(),
    )
}

/// Price every phase, including fragment and iterative phases, using the same
/// objective as `predicted_makespan`. The cost is exposed so a caller choosing
/// a grid can apply `Constraints::affords_working_set` before ranking it.
pub fn predicted_phase_prices(
    chain: &Chain,
    decomposition: &Decomposition,
    work: &[crate::fragment::PhaseWork<'_>],
    model: &super::decomposition::CostModel,
    workers: usize,
) -> Result<Vec<(super::decomposition::PhaseCost, f64)>> {
    phase_prices_at(
        chain,
        decomposition,
        work,
        model,
        &vec![workers; decomposition.phases.len()],
    )
}

/// [`predicted_phase_prices`] with each phase at its own worker count: the
/// blocks in flight a memory budget allows it ([`price_under_budget`]).
pub fn phase_prices_at(
    chain: &Chain,
    decomposition: &Decomposition,
    work: &[crate::fragment::PhaseWork<'_>],
    model: &super::decomposition::CostModel,
    workers: &[usize],
) -> Result<Vec<(super::decomposition::PhaseCost, f64)>> {
    let slots = chain.slots();
    let mut priced = Vec::with_capacity(decomposition.phases.len());
    for (index, phase) in decomposition.phases.iter().enumerate() {
        if phase.slots.iter().any(|&slot| slot >= slots.len()) {
            return Err(Error::InvalidArgument(format!(
                "predicted_makespan: phase {index} names slot {:?}, and the chain has {}",
                phase.slots.iter().max(),
                slots.len()
            )));
        }
        let volume = decomposition.volume_at(index);
        let (_, _, _, orders) =
            super::decomposition::summarise_slots(&slots, &phase.slots, volume)?;
        let compute =
            super::decomposition::phase_compute_per_voxel(&slots, phase, work.get(index), model)?;
        let traffic = super::decomposition::phase_traffic(index, phase, work.get(index))?;
        let is_materialised = index + 1 < decomposition.phases.len();
        let cost = price_phase(
            &phase.grid,
            // The halo, not the reach: the two differ exactly where a granted
            // halo is wider than the ops asked for, and there the reach
            // under-charges by a factor that grows as the block shrinks. See
            // `price_phase`.
            &phase.halo,
            compute,
            orders.len(),
            is_materialised,
            decomposition.dtype_at(index).size_of() as f64,
            model,
            traffic,
        );
        // Zero for a phase that writes no image, so that the channel bound below
        // counts the same bytes `price_phase` charged for. See `PhaseTraffic`.
        let write = write_charge(model, traffic, is_materialised);
        let at = workers.get(index).copied().unwrap_or(1).max(1);
        let makespan = phase_makespan(&cost, &phase.grid, at, model, write);
        priced.push((cost, makespan));
    }
    Ok(priced)
}

/// What the partition search looked at, and what it threw away.
///
/// **A search that caps itself silently reads as a search that considered
/// everything.** Every number here is a count of something the search declined
/// to carry forward, and [`Enumerating::decompose_accounted`] is how a caller
/// reads them back off the plan it was given.
///
/// The space, stated so the counts have a denominator. For `n` slots the search
/// is over contiguous partitions **and** a block edge per phase. Those two are
/// separable — see [`Enumerating`] — so it is not `partitions x candidates^n`:
/// it is `n(n+1)/2` contiguous runs, each sweeping `block_candidates` once, and
/// then a search over partitions that only ever *looks up* a priced run.
///
/// What is pruned, in the order it happens:
///
/// * **barrier cuts** — `runs_forbidden_by_barrier` runs are never priced,
///   because a full-reach slot must be alone in its phase (`barrier_cuts`).
/// * **the reach-derived floor** — an axis a cut would not narrow is dropped
///   from the candidate's grid before it is priced ([`cuttable_axes`]). This is
///   not counted as a drop because the candidate survives; only its axes change.
/// * **candidates with no grid** — `candidates.no_grid`, an edge at which
///   [`BlockGrid::along`] produces nothing once the floor has taken its axes.
/// * **candidates over budget** — `candidates.over_budget`.
/// * **runs that cannot be a phase at all** — `runs_refused`: a mandate
///   conflict, two coordinate spaces, or no affordable candidate.
///
/// And one hard cap, which is the one worth shouting about: `slots` above
/// [`MAX_SLOTS`] is **refused**, not truncated. There is no silent cap in here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchAccount {
    pub slots: usize,
    /// The `workers` the makespan objective was taken against. `1` is the
    /// negative control — see [`Enumerating::concurrency`].
    pub workers: usize,
    /// `block_candidates.len()`, the width of the per-run inner sweep. A run
    /// with a mandated extent offers one grid instead; see
    /// [`CandidateTally::offered`].
    pub candidates_offered_per_run: usize,
    /// Contiguous runs priced, out of the `n(n+1)/2` that exist.
    pub runs_priced: usize,
    /// Of those, how many could not be a phase at all — a mandate conflict, two
    /// coordinate spaces, or no affordable candidate.
    pub runs_refused: usize,
    /// Runs never priced because a barrier cut forbids them.
    pub runs_forbidden_by_barrier: usize,
    /// The candidate sweep, summed over every run priced.
    pub candidates: CandidateTally,
    /// The chosen plan, phase by phase.
    ///
    /// This is the result the whole change exists for. Two entries with
    /// different blocks is a per-phase decision the caller can point at.
    pub chosen: Vec<ChosenPhase>,
}

/// One phase of the plan the search returned, as the search sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChosenPhase {
    /// The slot range this phase covers, `start..end`.
    pub slots: (usize, usize),
    pub block: [usize; 3],
    pub n_blocks: usize,
    /// `ceil(n_blocks / workers)` — see [`rounds`]. Equal to `n_blocks` under
    /// the negative control, which is what makes that control what it is.
    pub rounds: usize,
}

/// How many rounds of `workers` it takes to run `n_blocks` independent blocks.
///
/// **This is the term that makes the per-phase block choice a choice.** Blocks
/// inside a phase depend only on the phase before it — a boundary is a
/// materialisation — so the blocks of one phase are mutually independent and a
/// pool of `workers` runs them in `ceil(n / workers)` rounds. For identical
/// tasks that is not an approximation of the makespan, it *is* the makespan of
/// list scheduling, and the tasks are identical because [`price_phase`] charges
/// every block at the widest one.
///
/// At `workers == 1` it is `n_blocks`, so `cost_per_block * rounds` is the
/// literal expression the search used before this existed and every plan built
/// under it is bit-identical. See [`Enumerating::concurrency`].
pub fn rounds(n_blocks: usize, workers: usize) -> usize {
    n_blocks.div_ceil(workers.max(1))
}

/// What one phase is predicted to take on `workers`: a **roofline**, the larger
/// of the two lower bounds a phase has.
///
/// ```text
/// makespan = max( cost_per_block x ceil(n / workers) ,  read x n x read_cost + core x n x write )
///                 \------------- the pool ---------/    \------------ the channel ----------/
/// ```
///
/// # Why the second term has to be there
///
/// The first term alone says a phase can be made arbitrarily fast by cutting it
/// into more blocks, because it divides *everything* — the reads included — by
/// the pool. That is false and this crate has already paid for it once: a
/// 716-offset element on a `24 x 20` volume, cut into 336 blocks, ran past
/// fifteen minutes where one block read the volume once, and
/// [`cuttable_axes`] exists because of it. Blocks share a channel; workers do
/// not multiply bandwidth. Measured on this file's own probe before the term
/// existed, a phase whose reach denied every useful cut was handed 32 blocks at
/// **16x the read volume** for a predicted 2.5x — the same trade, re-derived.
///
/// So the phase cannot finish before its bytes have moved. That is a bound that
/// does not divide by anything, and the two together are what makes the search
/// buy parallelism where it is free (a local op reads the same total at every
/// grid) and refuse it where it is paid for in traffic (a wide reach reads
/// `(B + lo + hi) / B` times the volume, which is the whole term). Neither is a
/// tunable: both are built from coefficients
/// [`CostModel`](crate::decomposition::CostModel) already carries.
///
/// # It changes nothing at `workers == 1`
///
/// `cost_per_block` is `read x (read_cost + compute) + core x write + conflict`
/// and every one of those is non-negative — the assumption [`PartitionSearch`]
/// already states it searches under. So at `rounds == n` the first term is the
/// second plus the compute and the conflict, the `max` returns the first, and
/// the `f64` is the one the old objective produced. Bit for bit.
pub fn phase_makespan(
    cost: &super::decomposition::PhaseCost,
    grid: &BlockGrid,
    workers: usize,
    model: &super::decomposition::CostModel,
    write_cost_per_voxel: f64,
) -> f64 {
    let n = grid.n_blocks() as f64;
    let nodes = model.nodes.max(1);
    // **Workers that are actually running, on one machine.** A phase with fewer
    // blocks than slots cannot fill them, and the slots it does fill are spread
    // over the nodes — so the number that contends is `min(n, workers)` divided
    // by the machines they sit on. `div_ceil`, so the busiest node is the one
    // priced, which is the one the phase waits for.
    let concurrent = grid.n_blocks().min(workers.max(1)).div_ceil(nodes);
    // **The pool does not scale perfectly and the model used to say it did.**
    // `rounds` divides the work by the slots; this multiplies it back up by what
    // the slots cost each other, on the same Amdahl form and with the same
    // coefficient as `simulate::Machine::contention`. At `contention == 0.0` —
    // the shipped default — the expression is `cost_per_block * rounds`, bit for
    // bit, and every plan built under it is unmoved. See `CostModel::contention`
    // for the measurement that motivates it.
    let slowdown = 1.0 + model.contention * (concurrent.max(1) - 1) as f64;
    let pool = cost.cost_per_block * rounds(grid.n_blocks(), workers) as f64 * slowdown;
    // `mean_core_voxels`, so that `core * n` is the volume the phase writes
    // rather than the volume plus the grid's padding. `price_phase` charges the
    // same core, and the channel bound is meant to be the same bytes counted a
    // second way — a bound stated in a different unit from the term it is
    // maxed against would not be one.
    //
    // **Divided by the node count**, because each computer has its own link to
    // storage: the bound is a bandwidth, and `n` machines have `n` of them. One
    // node leaves it exactly as it was. What this does *not* model is the extra
    // bytes those machines fetch because they cannot share a page cache —
    // measured at 3.26x on eight nodes in `tests/multiple_computers.rs`, priced
    // nowhere, and the next item in `docs/design/planner-gaps.md`. So the
    // channel bound is optimistic on a cluster, and knowing in which direction
    // is the point of writing it down.
    let channel = (cost.read_voxels_per_block * n * model.read_cost_per_voxel
        + grid.mean_core_voxels() * n * write_cost_per_voxel)
        / nodes as f64;
    // `total_cmp`, not `f64::max`: the crate's arithmetic never selects between
    // two `f64`s through a partial order.
    if pool.total_cmp(&channel).is_lt() {
        channel
    } else {
        pool
    }
}

/// What one contiguous run's sweep over the candidate edges came to.
///
/// Kept because a search that silently drops candidates reads as a search that
/// considered everything. Folded into [`SearchAccount`] as the search prices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CandidateTally {
    /// Candidate grids this run had to choose between. That is
    /// `block_candidates.len()` for an ordinary run and **one** for a run whose
    /// ops mandate a block extent — a mandate replaces the candidate list rather
    /// than filtering it, so there is nothing to choose between and nothing
    /// dropped.
    pub offered: usize,
    /// Dropped because [`BlockGrid::along`] produces no grid at that edge —
    /// after [`cuttable_axes`] has taken the reach-derived floor off the axes.
    pub no_grid: usize,
    /// Dropped because the working set times the concurrency exceeds the budget.
    pub over_budget: usize,
    /// Priced and compared. `offered - no_grid - over_budget`.
    pub priced: usize,
}

/// Try one scalar candidate edge under the reach-derived floor and budget.
///
/// Selection policy deliberately stays with the caller: `Enumerating` keeps the
/// argmin of its makespan objective, while `Greedy` and `Materialising` keep the
/// first descending fit. This helper owns the shared mechanics that must not
/// drift between them.
pub fn affordable_candidate<T>(
    constraints: &Constraints,
    reach: &Reach,
    volume: [usize; 3],
    edge: usize,
    tally: &mut CandidateTally,
    price: impl FnOnce(&BlockGrid) -> T,
    affordable: impl FnOnce(&T) -> bool,
) -> Option<(BlockGrid, T)> {
    tally.offered += 1;
    let axes = cuttable_axes(&constraints.split_axes, reach, volume, edge);
    let grid = match BlockGrid::along(volume, &axes, edge) {
        Ok(grid) => grid,
        Err(_) => {
            tally.no_grid += 1;
            return None;
        }
    };
    let priced = price(&grid);
    if !affordable(&priced) {
        tally.over_budget += 1;
        return None;
    }
    tally.priced += 1;
    Some((grid, priced))
}

/// Fallible form of [`affordable_candidate`].
///
/// A construction error is not a budget refusal, so it propagates without
/// touching `over_budget`. This is the shape used when pricing a candidate must
/// first derive the phase that would be appended.
pub fn try_affordable_candidate<T>(
    constraints: &Constraints,
    reach: &Reach,
    volume: [usize; 3],
    edge: usize,
    tally: &mut CandidateTally,
    price: impl FnOnce(&BlockGrid) -> Result<T>,
    affordable: impl FnOnce(&T) -> bool,
) -> Result<Option<(BlockGrid, T)>> {
    tally.offered += 1;
    let axes = cuttable_axes(&constraints.split_axes, reach, volume, edge);
    let grid = match BlockGrid::along(volume, &axes, edge) {
        Ok(grid) => grid,
        Err(_) => {
            tally.no_grid += 1;
            return Ok(None);
        }
    };
    let priced = price(&grid)?;
    if !affordable(&priced) {
        tally.over_budget += 1;
        return Ok(None);
    }
    tally.priced += 1;
    Ok(Some((grid, priced)))
}

/// **The search's objective, for one phase and one grid** — what a phase of
/// `slots[group]` on this grid and halo is predicted to cost on `workers`.
///
/// `(the phase's cost, its predicted makespan)`. The second is the number the
/// partition search minimises and the first is what a budget is checked
/// against, and they are returned together because they are one derivation:
/// [`phase_makespan`]'s channel bound has to be stated in the same voxels and
/// at the same write charge [`price_phase`] used, or the `max` is a maximum over
/// two different units.
///
/// **This exists so that a plan can be priced by the planner's own objective
/// without being produced by it.** `PhasePricer` sweeps candidate grids and
/// keeps the argmin; `crate::arena` prices a *given* plan, including one another
/// strategy produced or one nobody would choose. Both call this, so the two
/// cannot drift into two objectives — which is the whole reason it is a function
/// here rather than a second expression there. `the_arena_prices_the_edge_the
/// _search_chose` is the check that says they have not.
///
/// `traffic` is passed rather than derived because deriving it can fail — a run
/// whose `Chain::Source` leaves name an image of another volume is refused as a
/// *run*, before any grid is priced — and that refusal belongs to the caller
/// that knows what a refusal means to it. [`crate::decomposition::images_read_by`]
/// is where it comes from on both sides.
pub fn phase_price(
    slots: &[&Chain],
    group: &[usize],
    grid: &BlockGrid,
    halo: &Reach,
    bytes_per_voxel: f64,
    distinct_orders: usize,
    is_materialised: bool,
    traffic: super::decomposition::PhaseTraffic,
    constraints: &Constraints,
    workers: usize,
) -> (super::decomposition::PhaseCost, f64) {
    let mut cost = price_phase(
        grid,
        halo,
        // Re-asked at this grid rather than carried, because an op may declare
        // a term whose denominator is a block extent — see
        // `decomposition::compute_per_voxel`. For every op that does not, this
        // is the same number by the same route.
        compute_charge_per_voxel(slots, group, grid.block(), &constraints.model),
        distinct_orders,
        is_materialised,
        bytes_per_voxel,
        &constraints.model,
        traffic,
    );
    cost.cost_per_block *= constraints.slab_amplification(grid, halo);
    // The per-voxel write charge `price_phase` applied, re-derived so that
    // `phase_makespan` puts the same number on the channel bound.
    let write_cost = write_charge(&constraints.model, traffic, is_materialised);
    let makespan = phase_makespan(&cost, grid, workers, &constraints.model, write_cost);
    (cost, makespan)
}

/// Everything needed to price one contiguous run of slots.
struct PhasePricer<'a> {
    slots: &'a [&'a Chain],
    /// `volumes_at[i]` is the image volume read by slot `i`; `volumes_at[i + 1]`
    /// is what that slot writes. A contiguous run `start..end` therefore reads
    /// `volumes_at[start]` and is cut into a grid over `volumes_at[end]`.
    volumes_at: &'a [[usize; 3]],
    /// Bytes per voxel of the image the run **starting at this slot** reads,
    /// one entry per slot: the element type folded along the chain with
    /// [`Chain::produces`].
    ///
    /// **Not `workflow.dtype` for every phase**, which is what this was and what
    /// `docs/design/planner-gaps.md` records as half of G3: a chain that
    /// binarizes half way through was priced as if the second half still moved
    /// eight bytes a voxel, so every term built on the byte count — the working
    /// set the budget tests, the traffic the roofline's channel bound is made of
    /// — was wrong by the ratio of the two types, which for `f64` to `bool` is
    /// **eight**.
    ///
    /// Indexed by the run's **first** slot, because that is the image the phase
    /// reads and therefore the traversal every term here is stated over. What it
    /// writes is a different type again, and `is_materialised` is what prices
    /// that — see `price_phase`.
    bytes_at: Vec<f64>,
    constraints: &'a Constraints,
    /// Blocks the run will hold in flight, from [`Enumerating::concurrency`] —
    /// the same number [`Strategy::hints`] hands the executor. See [`rounds`].
    workers: usize,
}

impl PhasePricer<'_> {
    /// Price the run `fold` covers, choosing its block edge.
    ///
    /// `is_materialised` is the whole of this function's dependence on the rest
    /// of the partition, and it is `fold.end < slots.len()` — see
    /// [`PartitionSearch`] on why that is what makes the DP legitimate.
    ///
    /// **The figure returned is a makespan, not a work total**, and the two
    /// differ by exactly [`rounds`]. See [`Enumerating`] for the argument.
    fn price(&self, fold: &GroupFold, is_materialised: bool) -> (GroupPrice, CandidateTally) {
        let mut tally = CandidateTally::default();
        // Reaches in two coordinate spaces cannot be folded without a grid, so a
        // run containing both is infeasible *as a run* — the same shape of
        // answer a block-shape conflict gives, and it drops the partition rather
        // than the plan.
        if let Some(refusal) = &fold.refusal {
            return (GroupPrice::Refused(Some(refusal.clone())), tally);
        }
        let group: Vec<usize> = (fold.start..fold.end).collect();
        let output_volume = self.volumes_at[fold.end];
        let reach = fold.reach.clone().unwrap_or_default();
        // What the ops in this run will accept. A conflict is a fact about
        // *this partition* — the same two ops in two phases are fine — so it
        // drops the partition and the search goes on.
        let mandated = match constraint_for_with(self.slots, &group, |slot| self.volumes_at[slot]) {
            Ok(found) => found,
            Err(err) => return (GroupPrice::Refused(Some(err.to_string())), tally),
        };
        // One traversal per array the run reads: its own input image plus every
        // distinct image a `Chain::Source` leaf in it names. See
        // `images_read_by`.
        let images_read =
            match images_read_by_with(self.slots, &group, |slot| self.volumes_at[slot]) {
                Ok(count) => count,
                Err(err) => return (GroupPrice::Refused(Some(err.to_string())), tally),
            };
        let traffic = super::decomposition::PhaseTraffic {
            images_read,
            // A run of chain slots is a pixel phase, and a pixel phase writes
            // the image after it — once, having read and computed once.
            writes_an_image: true,
            repeats: 1,
            chain_buffers: super::decomposition::resident_buffers_of(self.slots, &group),
        };
        // One function with the sweep below and with `crate::arena`, so that
        // "what the search minimises" is one expression in the crate.
        let price = |grid: &BlockGrid, halo: &Reach| {
            phase_price(
                self.slots,
                &group,
                grid,
                halo,
                self.bytes_at[fold.start],
                fold.orders.len(),
                is_materialised,
                traffic,
                self.constraints,
                self.workers,
            )
        };
        let affordable =
            |cost: &super::decomposition::PhaseCost| self.constraints.affords_working_set(cost);
        let mut chosen: Option<(f64, usize, BlockGrid)> = None;
        // The halo this phase grants. Equal to the reach unless an op mandates
        // an input extent, in which case it is the per-block window that hands
        // every block that extent — see `BlockConstraint::lattice`.
        let mut halo = reach.clone();
        let mut note: Option<String> = None;
        if let Some(constraint) = &mandated {
            // A mandate replaces the candidate list rather than filtering it:
            // `block_candidates` is a list of scalar edges and a mandated shape
            // is anisotropic in general, so it is not expressible as a candidate
            // at all. The budget still binds — a block that does not fit does
            // not fit — but there is nothing to choose between.
            match constraint.lattice(output_volume, &reach) {
                Ok(Some((grid, window))) => {
                    let (cost, makespan) = price(&grid, &window);
                    tally.offered += 1;
                    if affordable(&cost) {
                        tally.priced += 1;
                        halo = window;
                        chosen = Some((makespan, 0, grid));
                    } else {
                        tally.over_budget += 1;
                    }
                }
                Ok(None) => {
                    note = Some(format!(
                        "the ops of phase {}..{} mandate {constraint:?}, which no block grid \
                         produces: a grid's cores are `index * block`, evenly strided and \
                         disjoint. A plan for it has to state each block's fetch region \
                         explicitly.",
                        fold.start, fold.end
                    ));
                }
                Err(err) => note = Some(err.to_string()),
            }
        } else {
            for &edge in &self.constraints.block_candidates {
                // The reach-derived floor, per candidate: an axis is cut only
                // where the cut narrows what a block reads, which depends on the
                // edge and so cannot be hoisted out of this loop.
                let Some((grid, (_cost, phase_total))) = affordable_candidate(
                    self.constraints,
                    &reach,
                    output_volume,
                    edge,
                    &mut tally,
                    |grid| price(grid, &reach),
                    |(cost, _)| affordable(cost),
                ) else {
                    continue;
                };
                // **The objective** is `phase_total`, from `phase_price` above:
                // the phase's predicted wall clock rather than its serial work.
                // See `Enumerating` for why the difference is what makes this
                // loop a choice at all.
                // deterministic: lower cost, then the larger block edge
                let better = match &chosen {
                    None => true,
                    Some((best_cost, best_edge, _)) => {
                        (phase_total, std::cmp::Reverse(edge))
                            < (*best_cost, std::cmp::Reverse(*best_edge))
                    }
                };
                if better {
                    chosen = Some((phase_total, edge, grid));
                }
            }
        }
        let Some((total, _, grid)) = chosen else {
            return (GroupPrice::Refused(note), tally);
        };
        let priced = PricedGroup {
            total,
            reach,
            halo,
            names: fold.names.clone(),
            grid,
        };
        // The same check `execute` will run, run here: a mandated extent and a
        // non-zero reach are not jointly satisfiable, and the place to discover
        // that is the planner rather than the run.
        if let Some(constraint) = &mandated {
            let phase = priced.clone().into_phase(fold.start, fold.end);
            let label = format!("phase {}..{}", fold.start, fold.end);
            if let Err(err) = constraint.check(&phase.blocks, &label) {
                return (GroupPrice::Refused(Some(err.to_string())), tally);
            }
        }
        (GroupPrice::Priced(priced), tally)
    }
}

/// Every contiguous run of slots either search is allowed to make a phase of,
/// priced once.
///
/// This is the whole of the `O(2^n)` to `O(n^2)` change: the enumeration used to
/// re-price a run once per partition that contained it, and `n^2 / 2` runs is
/// the number of *distinct* things there are to price. The exhaustive search
/// reads the same table, so it is now `O(2^n)` table lookups rather than
/// `O(2^n)` pricings, and neither search can disagree with the other about what
/// a run costs.
struct PriceTable {
    /// `runs[start][end - start - 1]` is the run `start..end`. Rows are short
    /// where a forced cut stops them: a run may not span a barrier, and every
    /// longer run from the same start spans it too.
    runs: Vec<Vec<GroupPrice>>,
    n: usize,
    /// What the sweep over runs and candidates cost, and what it threw away.
    account: SearchAccount,
}

impl PriceTable {
    fn build(pricer: &PhasePricer, forced_cuts: u32) -> Self {
        let n = pricer.slots.len();
        let mut runs = Vec::with_capacity(n);
        let mut account = SearchAccount {
            slots: n,
            workers: pricer.workers.max(1),
            candidates_offered_per_run: pricer.constraints.block_candidates.len(),
            ..SearchAccount::default()
        };
        for start in 0..n {
            let mut row = Vec::new();
            let mut fold = GroupFold::new(start);
            for end in start + 1..=n {
                // Growing to `end` crosses the boundary between slots `end - 2`
                // and `end - 1`, which is cut mask bit `end - 2`. A forced cut
                // there ends the row: neither this run nor any longer one from
                // this start is a legal phase.
                if end >= start + 2 && forced_cuts & (1u32 << (end - 2)) != 0 {
                    account.runs_forbidden_by_barrier += n + 1 - end;
                    break;
                }
                fold.extend(pricer.slots, pricer.volumes_at);
                let (price, tally) = pricer.price(&fold, end < n);
                account.candidates.offered += tally.offered;
                account.candidates.no_grid += tally.no_grid;
                account.candidates.over_budget += tally.over_budget;
                account.candidates.priced += tally.priced;
                row.push(price);
            }
            runs.push(row);
        }
        let (refused, priced, _) = {
            let table = PriceTableRefusalView(&runs);
            table.refusals()
        };
        account.runs_priced = priced;
        account.runs_refused = refused;
        Self { runs, n, account }
    }

    /// The price of `start..end`, or `None` where a forced cut forbids the run.
    fn get(&self, start: usize, end: usize) -> Option<&GroupPrice> {
        self.runs.get(start)?.get(end.checked_sub(start + 1)?)
    }

    /// How many priced runs were refused, out of how many were priced, and the
    /// first reason that was not the budget — in `(start, end)` order, which is
    /// the DP's own.
    fn refusals(&self) -> (usize, usize, Option<String>) {
        PriceTableRefusalView(&self.runs).refusals()
    }
}

/// [`PriceTable::refusals`] over the rows alone, so `build` can tally them
/// before the table it is building exists.
struct PriceTableRefusalView<'a>(&'a [Vec<GroupPrice>]);

impl PriceTableRefusalView<'_> {
    fn refusals(&self) -> (usize, usize, Option<String>) {
        let mut refused = 0;
        let mut priced = 0;
        let mut note = None;
        for row in self.0 {
            for entry in row {
                priced += 1;
                if let GroupPrice::Refused(reason) = entry {
                    refused += 1;
                    if note.is_none() {
                        note.clone_from(reason);
                    }
                }
            }
        }
        (refused, priced, note)
    }
}

/// `best[i] = min over j < i of best[j] + price(j..i)`, in `O(n^2)`.
///
/// **The tie-break is the enumeration's, reproduced rather than reinvented.**
/// The enumeration keeps the candidate minimising `(total, n_phases, mask)`
/// lexicographically — it iterates masks upwards and compares that triple — and
/// all three components are additive over the groups of a partition: the total
/// by construction, the phase count as `+1` per group, and the mask because the
/// cuts of `0..j` occupy bits `0..j-1` while the run `j..i` contributes exactly
/// bit `j-1`, so prefix bits and suffix bits are disjoint and lower. A
/// lexicographic order on an additive triple is translation-invariant, so
/// minimising it over prefixes minimises it over whole partitions, and the DP
/// picks the same partition — not merely one of the same cost.
///
/// **The sum is accumulated in the same order too.** `best[j] + price(j..i)`
/// adds groups left to right, exactly as the enumeration's `total += ...` does,
/// so for any one partition the two produce the bit-identical `f64`. The one
/// place they could still part is a floating-point one: two prefixes whose costs
/// differ by less than an ulp of the eventual total compare `<` here and `==`
/// there, and the enumeration would then break the tie on the phase count. No
/// generated chain has produced it; it is stated because it is the only known
/// gap.
/// The whole chain as one phase, if that is a legal plan at all.
///
/// Two failures, distinguished because a caller can act on one and not the
/// other:
///
/// * **A barrier inside the group** is refused here with `Err`, naming the cut,
///   because no block candidate could ever fix it. The other two searches drop
///   the partition and keep going; this one has no other partition, and
///   answering "nothing fits the budget" would send the caller to widen a budget
///   that was never the problem.
/// * **No candidate fits** is `Ok(None)`, the same shape the other two return,
///   and the caller's message says a budget.
fn search_single_group(
    table: &PriceTable,
    forced_cuts: u32,
) -> Result<Option<Vec<(usize, usize)>>> {
    if forced_cuts != 0 {
        let first = forced_cuts.trailing_zeros() as usize;
        return Err(Error::InvalidArgument(format!(
            "enumerating: `PartitionSearch::SingleGroup` was asked for one phase over all \
             {} slots, and a full-reach op forces a cut between slots {first} and {}. A \
             planning barrier must be alone in its phase, so no block candidate makes this \
             one group legal — see `decomposition::is_planning_barrier`.",
            table.n,
            first + 1
        )));
    }
    Ok(match table.get(0, table.n) {
        Some(GroupPrice::Priced(_)) => Some(vec![(0, table.n)]),
        _ => None,
    })
}

fn search_dp(table: &PriceTable) -> Option<Vec<(usize, usize)>> {
    let n = table.n;
    // (cost, phases, cut mask, the cut this state came from)
    let mut best: Vec<Option<(f64, usize, u32, usize)>> = vec![None; n + 1];
    best[0] = Some((0.0, 0, 0, 0));
    for end in 1..=n {
        for start in 0..end {
            let Some((prefix_cost, prefix_phases, prefix_mask, _)) = best[start] else {
                continue;
            };
            let Some(GroupPrice::Priced(priced)) = table.get(start, end) else {
                continue;
            };
            let cost = prefix_cost + priced.total;
            let phases = prefix_phases + 1;
            let mask = prefix_mask | if start == 0 { 0 } else { 1u32 << (start - 1) };
            let better = match best[end] {
                None => true,
                Some((best_cost, best_phases, best_mask, _)) => {
                    (cost, phases, mask) < (best_cost, best_phases, best_mask)
                }
            };
            if better {
                best[end] = Some((cost, phases, mask, start));
            }
        }
    }
    best[n]?;
    let mut spans = Vec::new();
    let mut end = n;
    while end > 0 {
        let (_, _, _, start) = best[end].expect("a reachable state names a reachable predecessor");
        spans.push((start, end));
        end = start;
    }
    spans.reverse();
    Some(spans)
}

/// Every contiguous partition, priced whole and compared as a triple.
///
/// Unchanged in what it chooses: the mask order, the forced-cut filter, the
/// `(total, n_phases, mask)` comparison and the order refusals are recorded in
/// are all what they were. What moved is that a run's price now comes from
/// [`PriceTable`] instead of being recomputed for every partition containing it.
fn search_exhaustive(
    table: &PriceTable,
    forced_cuts: u32,
    note: &mut Option<String>,
    refusals: &mut usize,
) -> Option<Vec<(usize, usize)>> {
    let n = table.n;
    let mut best: Option<(f64, usize, u32, Vec<(usize, usize)>)> = None;
    for mask in 0u32..(1u32 << (n - 1)) {
        if mask & forced_cuts != forced_cuts {
            continue;
        }
        let mut total = 0.0_f64;
        let mut spans = Vec::new();
        let mut feasible = true;
        for group in groups_for(mask, n) {
            let start = group[0];
            let end = group[group.len() - 1] + 1;
            match table.get(start, end) {
                Some(GroupPrice::Priced(priced)) => {
                    total += priced.total;
                    spans.push((start, end));
                }
                Some(GroupPrice::Refused(reason)) => {
                    if let Some(reason) = reason {
                        note.get_or_insert_with(|| reason.clone());
                    }
                    feasible = false;
                    break;
                }
                // Unreachable while the mask honours the forced cuts, which the
                // filter above guarantees; treated as infeasible rather than
                // asserted, because a partition is a candidate and not a claim.
                None => {
                    feasible = false;
                    break;
                }
            }
        }
        if !feasible {
            *refusals += 1;
            continue;
        }
        let better = match &best {
            None => true,
            Some((best_cost, best_phases, best_mask, _)) => {
                (total, spans.len(), mask) < (*best_cost, *best_phases, *best_mask)
            }
        };
        if better {
            best = Some((total, spans.len(), mask, spans));
        }
    }
    best.map(|(_, _, _, spans)| spans)
}

impl Strategy for Enumerating {
    fn name(&self) -> &'static str {
        "enumerating"
    }

    fn decompose(&self, workflow: &Workflow, constraints: &Constraints) -> Result<Decomposition> {
        self.decompose_accounted(workflow, constraints)
            .map(|(decomposition, _)| decomposition)
    }

    fn hints(&self, workflow: &Workflow, decomposition: &Decomposition) -> Hints {
        Hints {
            visit_order: consensus_order(workflow, decomposition),
            priority: self.priority,
            concurrency: self.concurrency,
            cache_bytes: 0,
            prefetch_depth: 1,
            prefetch_chunk_bytes: 0,
            storage: StorageSettings::default(),
            // Nothing kept: a strategy advising on speed has no reason to want
            // an intermediate afterwards. A caller who does overrides it. And
            // nothing released, for `Hints::release_images`'s reason — the
            // input's fate belongs to whoever owns it.
            keep_images: BTreeSet::new(),
            release_images: BTreeSet::new(),
            slab_policy: SlabPolicy::default(),
            memory: Some(crate::budget::process_budget()),
        }
    }
}

fn slot_volumes(slots: &[&Chain], input: [usize; 3]) -> Result<Vec<[usize; 3]>> {
    let mut volumes = Vec::with_capacity(slots.len() + 1);
    let mut current = input;
    volumes.push(current);
    for slot in slots {
        current = slot.output_shape(current)?;
        volumes.push(current);
    }
    Ok(volumes)
}

impl Enumerating {
    /// [`Strategy::decompose`], with the [`SearchAccount`] it built the plan by.
    ///
    /// `decompose` is this and a `.0`. It exists separately because the trait
    /// returns a `Decomposition` and the counts are not part of the plan — they
    /// are a fact about the *search*, and a caller who wants to know what was
    /// dropped should not have to re-run it to find out.
    pub fn decompose_accounted(
        &self,
        workflow: &Workflow,
        constraints: &Constraints,
    ) -> Result<(Decomposition, SearchAccount)> {
        let slots = workflow.chain.slots();
        if slots.is_empty() {
            return Err(Error::InvalidArgument(
                "enumerating: the chain has no ops".to_string(),
            ));
        }
        let limit = match self.search {
            // No cut mask and no table of runs: one group is priced once, so
            // the `u32` mask that bounds the other two does not apply.
            PartitionSearch::SingleGroup => usize::MAX,
            PartitionSearch::Dp => MAX_SLOTS,
            PartitionSearch::Exhaustive => MAX_EXHAUSTIVE_SLOTS,
        };
        if slots.len() > limit {
            return Err(Error::InvalidArgument(match self.search {
                PartitionSearch::SingleGroup => {
                    unreachable!("SingleGroup has no slot limit, so this branch is unreachable")
                }
                PartitionSearch::Dp => format!(
                    "enumerating: {} slots exceeds the {MAX_SLOTS} the O(n^2) DP admits. The \
                     search is not what bounds it — the cut mask a plan is chosen by is a \
                     `u32`, and a chain this long cannot state its own boundaries in one.",
                    slots.len()
                ),
                PartitionSearch::Exhaustive => format!(
                    "enumerating: {} slots exceeds the exhaustive search's limit of \
                     {MAX_EXHAUSTIVE_SLOTS}; this is the case docs/design/BLOCK_OPS.md reserves \
                     the O(n^2) DP for, and `PartitionSearch::Dp` — the default — is it",
                    slots.len()
                ),
            }));
        }
        if constraints.block_candidates.is_empty() {
            return Err(Error::InvalidArgument(
                "enumerating: no block size candidates".to_string(),
            ));
        }
        let volume = workflow.shape;
        let volumes_at = slot_volumes(&slots, volume)?;
        // Cuts neither search is free to skip: a full-reach op is a planning
        // barrier, so it is its own phase whatever the cost model thinks. See
        // `is_planning_barrier`.
        let forced_cuts = barrier_cuts(&slots, &volumes_at);
        // The element type each run reads, folded once along the chain. Fallible
        // where the fold is: `Chain::produces` refuses an op handed a type it
        // does not accept, which is a plan that could not run and is better
        // refused here than at the block that reaches it. `check_dtypes` makes
        // the same check on a finished plan; this makes it before there is one.
        let mut reads = workflow.dtype;
        let mut bytes_at = Vec::with_capacity(slots.len());
        for slot in &slots {
            bytes_at.push(reads.size_of() as f64);
            reads = slot.produces(reads)?;
        }
        let pricer = PhasePricer {
            slots: &slots,
            volumes_at: &volumes_at,
            bytes_at,
            constraints,
            workers: self.concurrency.max(1),
        };
        let table = PriceTable::build(&pricer, forced_cuts);

        // Why a partition was dropped for a reason that is not the budget. Kept
        // so the final refusal can say "these two ops mandate different blocks"
        // rather than blaming a budget that was never the problem.
        let mut constraint_note: Option<String> = None;
        let mut budget_failures = 0usize;
        let spans = match self.search {
            PartitionSearch::SingleGroup => search_single_group(&table, forced_cuts)?,
            PartitionSearch::Dp => search_dp(&table),
            PartitionSearch::Exhaustive => search_exhaustive(
                &table,
                forced_cuts,
                &mut constraint_note,
                &mut budget_failures,
            ),
        };
        let spans = spans.ok_or_else(|| {
            let reason = |note: &Option<String>| match note {
                None => String::new(),
                Some(note) => format!(
                    " At least one partition was dropped for a reason that is not the budget: \
                     {note}"
                ),
            };
            Error::InvalidArgument(match self.search {
                PartitionSearch::SingleGroup => format!(
                    "enumerating: the one phase of all {} slots fits none of the block candidates                      {:?} within the {:?} byte budget at concurrency {}. `SingleGroup` has no                      other partition to fall back to — that is what asking for it means — so                      add a smaller candidate, raise the budget, or use `PartitionSearch::Dp` and                      let the search cut.{}",
                    slots.len(),
                    constraints.block_candidates,
                    constraints.budget_bytes,
                    constraints.expected_concurrency,
                    reason(&constraint_note),
                ),
                PartitionSearch::Exhaustive => format!(
                    "enumerating: none of the {} partitions fits the {:?} byte budget at \
                     concurrency {} with block candidates {:?}. Reduce the concurrency, add a \
                     smaller block candidate, or raise the budget.{}",
                    budget_failures,
                    constraints.budget_bytes,
                    constraints.expected_concurrency,
                    constraints.block_candidates,
                    reason(&constraint_note),
                ),
                PartitionSearch::Dp => {
                    let (refused, priced, note) = table.refusals();
                    format!(
                        "enumerating: no partition of the {} slots fits the {:?} byte budget at \
                         concurrency {} with block candidates {:?} — {refused} of the {priced} \
                         contiguous slot runs the O(n^2) search priced could not be a phase. \
                         Reduce the concurrency, add a smaller block candidate, or raise the \
                         budget.{}",
                        slots.len(),
                        constraints.budget_bytes,
                        constraints.expected_concurrency,
                        constraints.block_candidates,
                        reason(&note),
                    )
                }
            })
        })?;
        let phases: Vec<PhaseDecomposition> = spans
            .into_iter()
            .map(|(start, end)| match table.get(start, end) {
                Some(GroupPrice::Priced(priced)) => priced.clone().into_phase(start, end),
                _ => unreachable!("the search returns only runs it priced"),
            })
            .collect();

        let mut account = table.account.clone();
        account.chosen = phases
            .iter()
            .map(|phase| {
                let n = phase.grid.n_blocks();
                let start = phase.slots.first().copied().unwrap_or(0);
                let end = phase.slots.last().map_or(0, |last| last + 1);
                ChosenPhase {
                    slots: (start, end),
                    block: phase.grid.block(),
                    n_blocks: n,
                    rounds: rounds(n, account.workers),
                }
            })
            .collect();

        let decomposition = Decomposition::finish(&workflow.chain, volume, workflow.dtype, phases)?;
        Ok((decomposition, account))
    }
}

/// Cut where the ops disagree about traversal, fuse everywhere else; take the
/// largest block that fits the budget.
///
/// The decomposition is a heuristic — "disagreement on preferred order is a
/// candidate phase boundary" — and the run is the concurrent, block-major walk
/// of the DAG. It exists mainly so the conformance suite has a second,
/// genuinely different strategy to cross-pair with `Trivial`.
#[derive(Debug, Clone)]
pub struct Greedy {
    pub concurrency: usize,
}

impl Default for Greedy {
    fn default() -> Self {
        Self { concurrency: 4 }
    }
}

impl Strategy for Greedy {
    fn name(&self) -> &'static str {
        "greedy"
    }

    fn decompose(&self, workflow: &Workflow, constraints: &Constraints) -> Result<Decomposition> {
        let slots = workflow.chain.slots();
        if slots.is_empty() {
            return Err(Error::InvalidArgument(
                "greedy: the chain has no ops".to_string(),
            ));
        }
        let volume = workflow.shape;
        let volumes_at = slot_volumes(&slots, volume)?;
        let bytes = workflow.dtype.size_of() as f64;

        // Cut at every full-reach op, and wherever the traversal preference
        // changes. The first is structural and the second is the heuristic:
        // fusing across a barrier is not a cost trade-off this strategy is
        // entitled to make. See `is_planning_barrier`.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut current: Vec<usize> = Vec::new();
        let mut current_order: Option<[usize; 3]> = None;
        let mut current_mandate: Option<super::op::BlockConstraint> = None;
        let mut after_barrier = false;
        for (position, slot) in slots.iter().enumerate() {
            let order = slot.preferred_iterations().first().copied();
            let barrier = is_planning_barrier(slot, volumes_at[position]);
            // A third reason to cut, structural like the barrier rather than
            // heuristic like the order: two ops that mandate different blocks
            // cannot share a phase, and cutting between them is the plan that
            // runs. An op with no mandate joins whichever phase it lands in.
            let mandate = slot.block_constraint(volumes_at[position])?;
            let order_changed =
                order.is_some() && current_order.is_some() && order != current_order;
            let mandate_changed =
                mandate.is_some() && current_mandate.is_some() && mandate != current_mandate;
            if !current.is_empty() && (barrier || after_barrier || order_changed || mandate_changed)
            {
                groups.push(std::mem::take(&mut current));
                current_order = order;
                current_mandate = mandate;
            } else {
                if current_order.is_none() {
                    current_order = order;
                }
                if current_mandate.is_none() {
                    current_mandate = mandate;
                }
            }
            current.push(position);
            after_barrier = barrier;
        }
        groups.push(current);

        let mut phases = Vec::with_capacity(groups.len());
        for (position, group) in groups.iter().enumerate() {
            let is_materialised = position + 1 < groups.len();
            phases.push(phase_for_group(
                &slots,
                group,
                &volumes_at,
                bytes,
                is_materialised,
                constraints,
                "greedy",
                position,
            )?);
        }

        let decomposition = Decomposition::finish(&workflow.chain, volume, workflow.dtype, phases)?;
        Ok(decomposition)
    }

    fn hints(&self, workflow: &Workflow, decomposition: &Decomposition) -> Hints {
        Hints {
            visit_order: consensus_order(workflow, decomposition),
            // **Both of the next two lines are advice simulation says is
            // wrong**, and both are left standing until there is something real
            // to measure them against.
            //
            // `BlockMajor`: see [`SchedulePriority::BlockMajor`], whose claimed
            // "smaller working set" measures a third **larger** at one worker,
            // and which loses on the clock in twelve of sixteen configurations.
            //
            // `prefetch_depth: 2`: `blockflow`'s own simulator sweeps depths 0
            // to 64 across three worker counts and three cache sizes and finds
            // **depth 1 optimal in every configuration where prefetch can act
            // at all** (1.4% to 3.1%), depth 2 already behind it, and depth 4
            // and up worse than no prefetching. Two mechanisms, both real: a
            // prefetched chunk evicts one that was about to be used, and a run
            // of fetches ahead makes the next demand fetch queue behind all of
            // it.
            //
            // **Not changed here, because `prefetch_depth` still reaches
            // nothing.** `ZarrEnvironment` caches by default now, so a cache is
            // no longer the missing piece — but `with_prefetch` is separate, is
            // off by default, and nothing in the crate calls it, so this field
            // remains inert in production. Changing an inert number on a model's
            // word would be a change nobody could have measured. It is the first
            // thing to measure when the prefetcher is wired.
            priority: SchedulePriority::BlockMajor,
            concurrency: self.concurrency,
            cache_bytes: 0,
            prefetch_depth: 2,
            prefetch_chunk_bytes: 0,
            storage: StorageSettings::default(),
            keep_images: BTreeSet::new(),
            release_images: BTreeSet::new(),
            slab_policy: SlabPolicy::default(),
            memory: Some(crate::budget::process_budget()),
        }
    }
}

/// The phase a contiguous run of slots gets: its reach, its halo, and the
/// largest block grid the budget admits — or the one a mandate names.
///
/// Extracted because [`Greedy`] and [`Materialising`] differ in *where the cuts
/// go* and in nothing else once a group is in hand. Keeping one copy is not
/// tidiness: the budget test, the reach-derived floor and the mandate's lattice
/// are three places a second copy could drift, and a planner that prices a
/// candidate differently from its sibling makes the two incomparable, which is
/// exactly what a baseline exists to prevent.
///
/// `who` and `position` appear only in refusals, so each caller's message reads
/// as its own rather than as a shared internal's.
#[allow(clippy::too_many_arguments)]
fn phase_for_group(
    slots: &[&Chain],
    group: &[usize],
    volumes_at: &[[usize; 3]],
    bytes: f64,
    is_materialised: bool,
    constraints: &Constraints,
    who: &str,
    position: usize,
) -> Result<PhaseDecomposition> {
    group.first().copied().ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{who}: phase {position} has no slots, so it has no volume to price"
        ))
    })?;
    let end = group.last().copied().unwrap() + 1;
    let output_volume = volumes_at[end];
    // `compute` is dropped here and re-asked per candidate grid; see
    // `decomposition::compute_per_voxel`.
    let (reach, _, names, orders) = summarise_slots_with(slots, group, |slot| volumes_at[slot])?;
    let mandated = constraint_for_with(slots, group, |slot| volumes_at[slot])?;
    // The same count `PhasePricer::price` takes; see `images_read_by`.
    let traffic = super::decomposition::PhaseTraffic {
        images_read: images_read_by_with(slots, group, |slot| volumes_at[slot])?,
        writes_an_image: true,
        repeats: 1,
        chain_buffers: super::decomposition::resident_buffers_of(slots, group),
    };
    let mut grid = None;
    let mut halo = reach.clone();
    if let Some(constraint) = &mandated {
        // Mandated, so there is nothing to choose between; the budget still
        // binds. See `Enumerating` for why the candidate list is replaced
        // rather than filtered.
        let (candidate, window) = constraint.lattice(output_volume, &reach)?.ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{who}: phase {position} mandates {constraint:?}, which no block grid produces — \
                 a grid's cores are `index * block`, evenly strided and disjoint. A plan for it \
                 has to state each block's fetch region explicitly, which this strategy does not \
                 do."
            ))
        })?;
        halo = window;
        let cost = price_phase(
            &candidate,
            // The granted window, not the reach; see `price_phase`.
            &halo,
            compute_charge_per_voxel(slots, group, candidate.block(), &constraints.model),
            orders.len(),
            is_materialised,
            bytes,
            &constraints.model,
            traffic,
        );
        let fits = constraints.affords_working_set(&cost);
        if fits {
            grid = Some(candidate);
        }
    } else {
        // largest candidate that fits
        let mut candidates = constraints.block_candidates.clone();
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        let mut ignored = CandidateTally::default();
        for edge in candidates {
            // As in `Enumerating`: the reach-derived floor, asked per candidate
            // because it is a question about this edge.
            if let Some((candidate, _cost)) = affordable_candidate(
                constraints,
                &reach,
                output_volume,
                edge,
                &mut ignored,
                |candidate| {
                    price_phase(
                        candidate,
                        &reach,
                        compute_charge_per_voxel(
                            slots,
                            group,
                            candidate.block(),
                            &constraints.model,
                        ),
                        orders.len(),
                        is_materialised,
                        bytes,
                        &constraints.model,
                        traffic,
                    )
                },
                |cost| constraints.affords_working_set(cost),
            ) {
                grid = Some(candidate);
                break;
            }
        }
    }
    let grid = grid.ok_or_else(|| {
        Error::InvalidArgument(format!(
            "{who}: no block candidate in {:?} fits the {:?} byte budget for phase {position} \
             (reach {reach})",
            constraints.block_candidates, constraints.budget_bytes
        ))
    })?;
    let phase = PhaseDecomposition::derive(group.to_vec(), names, reach, halo, grid);
    if let Some(constraint) = &mandated {
        constraint.check(&phase.blocks, &format!("{who}: phase {position}"))?;
    }
    Ok(phase)
}

/// One phase per slot: materialise everything, fuse nothing.
///
/// The missing corner of the strategy table. [`Trivial`] is maximally *fused*
/// and unblocked — one block, one phase — so it has no halo to re-read and
/// nothing to time separately. [`Greedy`] and [`Enumerating`] both fuse, by
/// heuristic and by search. Nothing ran the opposite extreme with real blocking
/// until this, and it is worth having for three reasons at once.
///
/// **1. It is the pessimistic baseline.** With nothing measured to trust,
/// materialising every stage is the conservative plan: no fusion, so no halo
/// recomputation beyond each op's own reach, and every intermediate paid for in
/// full. A fused plan that cannot beat it has bought nothing.
///
/// **2. It is the measurement instrument, which is the main point.** Per-op cost
/// attribution has exactly one obstacle: `Chain::Parallel` is a single `apply`
/// and a fused `Sequence` hides its members inside one phase, so *the measurable
/// unit is the slot*. Under this strategy every op **is** its own phase, so
/// `Event::OpApplied` times each one on its own and `statistics::Recorder`'s
/// per-slot attribution is exact — with no fusion that has to be broken in order
/// to measure it. That is how [`crate::decomposition::CostModel`] gets
/// *calibrated* rather than seeded.
///
/// **3. It is a free incumbent.** Its cost is `O(n)` in the slots — one phase
/// each, one candidate sweep each — and it is feasible whenever anything is, so
/// [`Materialising::incumbent_cost`] bounds a future pruned search from above
/// before that search starts. A partial partition already dearer than this
/// cannot be completed into a better plan.
///
/// **Why it is always feasible when anything is.** Fusing slots into one phase
/// can only *grow* a phase's reach, and a grown reach can only shrink the set of
/// cuttable axes and grow the resident set at a given block edge. So if the
/// singleton phase for slot `i` fits no candidate, no phase containing slot `i`
/// fits one either, and no partition at all is affordable. The refusal this
/// strategy gives is therefore the honest one and not an artefact of refusing to
/// fuse.
///
/// **Barriers fall out.** A full-reach op is a planning barrier and must be
/// alone in its phase; one phase per slot satisfies that without a special case,
/// and `barriers_do_not_merge_with_a_neighbour` in `tests/materialising.rs`
/// asserts that it is not merely an accident of the group-building loop.
///
/// **What it is not.** It is not a strategy to run production work with — it
/// writes every intermediate to an image and reads it back — and it does not
/// claim to be cheap. It claims to be *legible*.
#[derive(Debug, Clone)]
pub struct Materialising {
    pub concurrency: usize,
    pub priority: SchedulePriority,
}

impl Default for Materialising {
    /// **Serial and phase-major, and that is a measurement decision.** Two
    /// blocks in flight would overlap two ops' wall clocks, and the per-slot
    /// nanoseconds `Event::OpApplied` reports would then sum to more than the
    /// run took. At concurrency 1 the sum is a partition of the run's time and
    /// the accounted fraction means what it says. A caller wanting the baseline
    /// as a *plan* rather than as an instrument raises `concurrency` and loses
    /// nothing but the attribution.
    fn default() -> Self {
        Self {
            concurrency: 1,
            priority: SchedulePriority::PhaseMajor,
        }
    }
}

impl Strategy for Materialising {
    fn name(&self) -> &'static str {
        "materialising"
    }

    fn decompose(&self, workflow: &Workflow, constraints: &Constraints) -> Result<Decomposition> {
        let slots = workflow.chain.slots();
        if slots.is_empty() {
            return Err(Error::InvalidArgument(
                "materialising: the chain has no ops".to_string(),
            ));
        }
        let volume = workflow.shape;
        let volumes_at = slot_volumes(&slots, volume)?;

        let mut phases = Vec::with_capacity(slots.len());
        // The element type the phase **reads**, folded slot by slot exactly as
        // `Decomposition::declare_dtypes` folds it and as
        // `decomposition::predicted_cost` reads it back with `dtype_at`.
        //
        // `Greedy` still hands `workflow.dtype` to every phase, which prices a
        // chain that binarizes halfway through as if the second half still moved
        // 8 bytes a voxel. That is one of the mispricings this strategy exists to
        // expose, and it is fixed *here* rather than in `price_phase` because it
        // is an argument a planner chooses, not arithmetic the pricer does. One
        // phase per slot is where it bites hardest: every dtype change is a phase
        // boundary, so there is no fusion hiding the discrepancy.
        //
        // It moves no voxel — `bytes` reaches only `working_set_bytes_per_block`,
        // which is a budget test.
        let mut reads = workflow.dtype;
        for position in 0..slots.len() {
            // Every phase but the last writes an intermediate. That is the whole
            // of "materialise everything": the test is the same one
            // `predicted_cost` makes, applied to a partition of singletons.
            let is_materialised = position + 1 < slots.len();
            phases.push(phase_for_group(
                &slots,
                &[position],
                &volumes_at,
                reads.size_of() as f64,
                is_materialised,
                constraints,
                "materialising",
                position,
            )?);
            reads = slots[position].produces(reads)?;
        }

        let decomposition = Decomposition::finish(&workflow.chain, volume, workflow.dtype, phases)?;
        Ok(decomposition)
    }

    fn hints(&self, workflow: &Workflow, decomposition: &Decomposition) -> Hints {
        Hints {
            visit_order: consensus_order(workflow, decomposition),
            priority: self.priority,
            concurrency: self.concurrency,
            cache_bytes: 0,
            prefetch_depth: 1,
            prefetch_chunk_bytes: 0,
            storage: StorageSettings::default(),
            keep_images: BTreeSet::new(),
            release_images: BTreeSet::new(),
            slab_policy: SlabPolicy::default(),
            memory: Some(crate::budget::process_budget()),
        }
    }
}

impl Materialising {
    /// What the fully materialised plan costs under `constraints.model`.
    ///
    /// **The incumbent bound, and it is free.** A branch-and-bound search over
    /// partitions needs an upper bound to prune against before it has explored
    /// anything, and this is one that is always available and always feasible —
    /// see the type's note on why refusing here means refusing everywhere. A
    /// partial partition whose priced prefix already exceeds this cannot be
    /// completed into a plan worth having.
    ///
    /// `O(n)` in the slots: one `phase_for_group` per slot, each a sweep over a
    /// candidate list that `Constraints` documents as short. No partition is
    /// enumerated and no table is built.
    ///
    /// It is deliberately **not** cached on the type. The cost is a function of
    /// the workflow and the constraints, neither of which this value holds, and a
    /// planner that memoised against the wrong one would be a planner whose
    /// answer depended on its history.
    ///
    /// **It is a work total, and [`Enumerating`] now minimises a makespan.** The
    /// two agree at `concurrency == 1` and part above it, in the direction that
    /// makes this an over-estimate: a makespan is never more than the work it is
    /// scheduled from. So it remains a valid *upper* bound for a pruned search
    /// over either objective — but a loose one at a wide pool, and anybody
    /// wiring branch-and-bound at `concurrency > 1` wants this strategy's plan
    /// through [`predicted_makespan`] instead, which is the same plan priced on
    /// the objective the search is minimising.
    pub fn incumbent_cost(&self, workflow: &Workflow, constraints: &Constraints) -> Result<f64> {
        let decomposition = self.decompose(workflow, constraints)?;
        // `&[]`: this strategy partitions a `Chain` and every phase it produces
        // owns slots of it, so there is no slotless phase for `work` to describe.
        super::decomposition::predicted_cost(
            &workflow.chain,
            &decomposition,
            &[],
            &constraints.model,
        )
    }
}

/// Cut mask bits the enumeration may not clear: one on each side of every
/// full-reach slot, so a barrier is always alone in its phase.
///
/// Stated as a mask over the same bit positions `groups_for` reads, so the
/// constraint costs one `&` per candidate partition and removes those
/// partitions from the search rather than pricing them out of it. A structural
/// fact should not depend on a weight.
fn barrier_cuts(slots: &[&Chain], volumes_at: &[[usize; 3]]) -> u32 {
    let barrier: Vec<bool> = slots
        .iter()
        .enumerate()
        .map(|(index, slot)| is_planning_barrier(slot, volumes_at[index]))
        .collect();
    let mut mask = 0u32;
    for slot in 1..slots.len() {
        if barrier[slot] || barrier[slot - 1] {
            mask |= 1 << (slot - 1);
        }
    }
    mask
}

/// The chain's traversal preference, if its ops agree. Disagreement yields
/// `None` — no preference is better than an arbitrary one.
fn consensus_order(workflow: &Workflow, _decomposition: &Decomposition) -> Option<[usize; 3]> {
    let orders = workflow.chain.preferred_iterations();
    (orders.len() == 1).then(|| orders[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomposition::CostModel;
    use crate::probes::{DecimateOp, IdentityOp};

    /// Slabs are held to the pool across pipelined phases: the tail of a
    /// four-block phase at two slabs a block and the head of a two-block phase
    /// offered four do not add up past `concurrency`.
    #[test]
    fn slab_threads_never_exceed_the_pool() {
        // Eight workers; three tasks of a four-block phase already hold two
        // threads each (three extra), and a two-block task is offered four.
        assert_eq!(slab_allotment(4, 8, 4, 3), 2);
        // Nothing left beside them: the task runs uncut, never with zero.
        assert_eq!(slab_allotment(4, 8, 5, 3), 1);
        assert_eq!(slab_allotment(4, 8, 9, 3), 1);
        // An idle pool grants the whole offer and no more.
        assert_eq!(slab_allotment(4, 8, 1, 0), 4);
        assert_eq!(slab_allotment(1, 8, 1, 0), 1);
        // Every task admitted with it keeps its own thread.
        assert_eq!(slab_allotment(4, 4, 2, 0), 3);
    }

    fn workflow(chain: Chain, shape: [usize; 3]) -> Workflow {
        Workflow::new(chain, shape, Dtype::F64)
    }

    #[test]
    fn the_trivial_decomposition_has_one_block_and_one_phase() {
        let chain = Chain::sequence(vec![
            Chain::op(IdentityOp::new("a", [7, 7, 7])),
            Chain::op(IdentityOp::new("b", [9, 0, 0])),
        ]);
        let workflow = workflow(chain, [16, 8, 8]);
        let decomposition = Trivial
            .decompose(&workflow, &Constraints::default())
            .unwrap();
        assert_eq!(decomposition.n_phases(), 1);
        assert_eq!(decomposition.n_tasks(), 1);
        // reach is recorded honestly even though a single block cannot be short
        assert_eq!(decomposition.chain_reach, [16, 7, 7]);
        assert_eq!(decomposition.phases[0].halo, [0, 0, 0]);
        decomposition.check().unwrap();
    }

    #[test]
    fn a_decomposition_may_partition_but_never_reorder() {
        let chain = Chain::sequence(vec![
            Chain::op(IdentityOp::new("a", [0, 0, 0])),
            Chain::op(IdentityOp::new("b", [0, 0, 0])),
        ]);
        let workflow = workflow(chain, [8, 4, 4]);
        let mut decomposition = Trivial
            .decompose(&workflow, &Constraints::default())
            .unwrap();
        decomposition.phases[0].slots = vec![1, 0];
        let env = super::super::env::AccountingEnvironment::new([8, 4, 4], [4, 4, 4], 8);
        let err = execute("test", &workflow, &decomposition, &Hints::default(), &env).unwrap_err();
        assert!(err.to_string().contains("never reorder or drop an op"));
    }

    #[test]
    fn plan_copies_runtime_contract_into_hints() {
        let workflow = workflow(Chain::op(IdentityOp::new("a", [0, 0, 0])), [8, 4, 4]);
        let storage = StorageSettings::chunked([2, 4, 4])
            .with_cache_bytes(256)
            .with_prefetch(3, 64);
        let constraints = Constraints {
            cache_bytes: 256,
            prefetch_depth: 3,
            prefetch_chunk_bytes: 64,
            storage,
            expected_concurrency: 5,
            ..Constraints::default()
        };
        let plan = Trivial.plan(&workflow, &constraints).unwrap();
        assert_eq!(plan.hints.concurrency, constraints.expected_concurrency);
        assert_eq!(plan.hints.cache_bytes, constraints.cache_bytes);
        assert_eq!(plan.hints.prefetch_depth, constraints.prefetch_depth);
        assert_eq!(
            plan.hints.prefetch_chunk_bytes,
            constraints.prefetch_chunk_bytes
        );
        assert_eq!(plan.hints.storage, storage);
    }

    #[test]
    fn partitioning_strategies_fold_volume_before_pricing_later_slots() {
        let input = [16usize, 4, 4];
        let smaller = [8usize, 4, 4];
        let chain = || {
            Chain::sequence(vec![
                Chain::op(DecimateOp::new("half", 2)),
                Chain::op(IdentityOp::new("whole-smaller", [smaller[0], 0, 0])),
            ])
        };
        let constraints = Constraints {
            budget_bytes: None,
            expected_concurrency: 1,
            model: CostModel::default(),
            block_candidates: vec![4],
            split_axes: vec![0],
            ..Default::default()
        };
        let planners: [(&str, Box<dyn Strategy>); 3] = [
            ("enumerating", Box::<Enumerating>::default()),
            ("greedy", Box::<Greedy>::default()),
            ("materialising", Box::<Materialising>::default()),
        ];

        for (name, planner) in planners {
            let plan = planner
                .decompose(&Workflow::new(chain(), input, Dtype::F64), &constraints)
                .unwrap();

            assert_eq!(
                plan.phases
                    .iter()
                    .map(|phase| phase.slots.clone())
                    .collect::<Vec<_>>(),
                vec![vec![0], vec![1]],
                "{name}: the second slot is a full-axis barrier only in the post-decimation volume"
            );
            assert_eq!(plan.volume_at(0), input, "{name}");
            assert_eq!(plan.volume_at(1), smaller, "{name}");
            assert_eq!(plan.volume_at(2), smaller, "{name}");
            assert_eq!(plan.phases[0].volume(), smaller, "{name}");
            assert_eq!(plan.phases[1].volume(), smaller, "{name}");
        }
    }
}

#[cfg(test)]
mod block_floor_tests {
    use super::*;
    use crate::decomposition::{cuttable_axes, splittable_axes, CostModel, PhaseTraffic};
    use crate::env::ArrayEnvironment;
    use crate::probes::WindowSumOp;
    use crate::reach::Reach;
    use crate::voxels::Voxels;

    /// The measured case, at the numbers it was measured at: a 716-offset
    /// element whose reach is 15 on a `[24, 20, 16]` volume.
    const VOLUME: [usize; 3] = [24, 20, 16];
    const RADIUS: [usize; 3] = [15, 15, 0];

    fn ramp(shape: [usize; 3]) -> Voxels {
        let n = shape[0] * shape[1] * shape[2];
        let data: Vec<f64> = (0..n).map(|i| (i % 37) as f64).collect();
        ndarray::Array3::from_shape_vec(shape, data).unwrap().into()
    }

    /// Total voxels fetched over the run, divided by the voxels in the volume.
    ///
    /// The number `forme.md` names as the one that justifies the floor: a
    /// small-reach stencil sits near `1.0`, and the distance from `1.0` *is* the
    /// cost of the decomposition.
    fn amplification(plan: &Decomposition) -> f64 {
        let read: usize = plan.exact_read_voxels().iter().sum();
        let volume: usize = VOLUME.iter().product();
        read as f64 / volume as f64
    }

    /// **What the floor is a floor against**, stated as arithmetic rather than
    /// as a claim: without it, the axes whose reach covers the volume are cut
    /// anyway, and every one of the resulting blocks reads all of them.
    #[test]
    fn cutting_an_axis_the_reach_already_spans_multiplies_the_read_and_saves_nothing() {
        let reach = Reach::from(RADIUS);
        let unfloored = splittable_axes(&[0, 1, 2], &reach, VOLUME);
        assert_eq!(unfloored, vec![0, 1, 2], "the old rule cuts all three");
        let grid = BlockGrid::along(VOLUME, &unfloored, 3).unwrap();
        assert_eq!(grid.n_blocks(), 336, "the plan that ran past 15 minutes");
        for axis in 0..2 {
            let (lo, hi) = reach.axis(axis).bound(VOLUME[axis]);
            assert!(
                3 + lo + hi >= VOLUME[axis],
                "axis {axis}: the read is clamped to the whole axis whatever the block edge is"
            );
        }

        // The floor keeps the one axis where a cut narrows the read and drops
        // the two where it does not. Not a refusal: a plan is still offered.
        let floored = cuttable_axes(&[0, 1, 2], &reach, VOLUME, 3);
        assert_eq!(floored, vec![2]);
        assert_eq!(
            BlockGrid::along(VOLUME, &floored, 3).unwrap().block(),
            [24, 20, 3]
        );
    }

    /// What the floor buys, measured on the two plans it chooses between.
    ///
    /// The arithmetic underneath
    /// `both_planners_take_the_measured_case_from_336_blocks_to_6`, kept separate
    /// from it so that a planner change and a floor change fail different tests:
    /// 336 blocks reading **48.9x** the volume, against six reading it once, for
    /// the same answer.
    ///
    /// The figure is `forme.md`'s *touched voxels / volume voxels* — the
    /// distance from `1.0` being the cost of the decomposition — taken from
    /// `Decomposition::exact_read_voxels`, which is the clamped geometry rather
    /// than the model's infinite-grid redundancy. 48.9 rather than 336 because
    /// axis 2's reach is zero, so the one axis a cut does narrow is narrowed.
    #[test]
    fn the_floor_takes_the_amplification_from_49_to_1() {
        let reach = Reach::from(RADIUS);
        let phase = |axes: &[usize], edge: usize| {
            let plan = Decomposition {
                volume: VOLUME,
                dtype: Dtype::F64,
                phases: vec![PhaseDecomposition::derive(
                    vec![0],
                    vec!["w".to_string()],
                    reach.clone(),
                    reach.clone(),
                    BlockGrid::along(VOLUME, axes, edge).unwrap(),
                )],
                chain_reach: RADIUS,
            };
            (plan.phases[0].grid.n_blocks(), amplification(&plan))
        };

        let (blocks, amplified) = phase(&splittable_axes(&[0, 1, 2], &reach, VOLUME), 3);
        assert_eq!(blocks, 336);
        assert!(
            (amplified - 48.9375).abs() < 1e-9,
            "the number the decision rests on moved: {amplified}"
        );

        let (blocks, amplified) = phase(&cuttable_axes(&[0, 1, 2], &reach, VOLUME, 3), 3);
        assert_eq!(blocks, 6);
        // exactly once: the one axis still cut carries no reach, so there is no
        // halo left to re-read. The `1.125` the motivating note recorded was
        // never asserted and does not reproduce.
        assert_eq!(amplified, 1.0);
    }

    /// **And it changes no voxel.** The floored plan, the unfloored one it
    /// replaced, and the single-block oracle all produce the same volume, byte
    /// for byte. A block grid is how the answer is cut up, never what it is —
    /// which is what makes the floor a cost decision that is safe to take. The
    /// same claim through the planners themselves is
    /// `neither_planner_moved_a_voxel_by_taking_the_floor`.
    #[test]
    fn the_floor_moves_the_grid_and_not_the_answer() {
        let workflow = Workflow::new(Chain::op(WindowSumOp::new("w", RADIUS)), VOLUME, Dtype::F64);
        let input = ramp(VOLUME);

        let run = |plan: &Decomposition| -> Voxels {
            let env = ArrayEnvironment::for_decomposition(input.clone(), plan, [4, 4, 4]).unwrap();
            execute("floor", &workflow, plan, &Hints::default(), &env).unwrap();
            env.image(plan.n_phases())
        };

        let oracle = run(&Trivial
            .decompose(&workflow, &Constraints::default())
            .unwrap());

        let reach = Reach::from(RADIUS);
        let plan = |axes: &[usize]| Decomposition {
            volume: VOLUME,
            dtype: Dtype::F64,
            phases: vec![PhaseDecomposition::derive(
                vec![0],
                vec!["w".to_string()],
                reach.clone(),
                reach.clone(),
                BlockGrid::along(VOLUME, axes, 3).unwrap(),
            )],
            chain_reach: RADIUS,
        };
        assert_eq!(
            run(&plan(&splittable_axes(&[0, 1, 2], &reach, VOLUME))),
            oracle,
            "the 336-block plan the floor removes"
        );
        assert_eq!(
            run(&plan(&cuttable_axes(&[0, 1, 2], &reach, VOLUME, 3))),
            oracle,
            "the plan the floor leaves"
        );
    }

    /// It cannot make a plan infeasible: the resident set on a dropped axis was
    /// already clamped to the volume, so the budget sees the same number.
    #[test]
    fn the_floor_never_turns_an_affordable_plan_into_an_unaffordable_one() {
        let workflow = Workflow::new(Chain::op(WindowSumOp::new("w", RADIUS)), VOLUME, Dtype::F64);
        let reach = workflow.chain.reach_spec(VOLUME).unwrap();
        for edge in [1usize, 2, 3, 4, 8, 16, 32] {
            let before =
                BlockGrid::along(VOLUME, &splittable_axes(&[0, 1, 2], &reach, VOLUME), edge)
                    .unwrap();
            let after = BlockGrid::along(
                VOLUME,
                &cuttable_axes(&[0, 1, 2], &reach, VOLUME, edge),
                edge,
            )
            .unwrap();
            let price = |grid: &BlockGrid| {
                price_phase(
                    grid,
                    &reach,
                    1.0,
                    1,
                    false,
                    8.0,
                    &CostModel::default(),
                    PhaseTraffic::one_in_one_out(),
                )
                .working_set_bytes_per_block
            };
            assert!(
                price(&after) <= price(&before),
                "edge {edge}: the floor raised the resident set"
            );
        }
    }

    // ------------------------------------------------ through the planners --

    /// The floor, through the two planners that now call it.
    ///
    /// The measured case at the edge it was measured at: both searches used to
    /// offer 336 blocks reading **48.9x** the volume and now offer 6 reading it
    /// **once**, for the same answer. The 336-block grid is still constructed
    /// here, from `splittable_axes`, so the comparison is the two plans and not
    /// two recollections.
    ///
    /// One recorded figure is corrected in passing: the note that motivated this
    /// put the floored plan at `1.125x`. It is exactly `1.0` — axis 2 carries no
    /// reach at all, so the one axis still cut has no halo to re-read, and the
    /// only assertion that had been made on it was `< 1.2`.
    #[test]
    fn both_planners_take_the_measured_case_from_336_blocks_to_6() {
        let workflow = Workflow::new(Chain::op(WindowSumOp::new("w", RADIUS)), VOLUME, Dtype::F64);
        let constraints = Constraints {
            budget_bytes: None,
            expected_concurrency: 1,
            model: CostModel::default(),
            block_candidates: vec![3],
            split_axes: vec![0, 1, 2],
            ..Default::default()
        };
        let reach = Reach::from(RADIUS);
        let unfloored = Decomposition {
            volume: VOLUME,
            dtype: Dtype::F64,
            phases: vec![PhaseDecomposition::derive(
                vec![0],
                vec!["w".to_string()],
                reach.clone(),
                reach.clone(),
                BlockGrid::along(VOLUME, &splittable_axes(&[0, 1, 2], &reach, VOLUME), 3).unwrap(),
            )],
            chain_reach: RADIUS,
        };
        assert_eq!(unfloored.phases[0].grid.n_blocks(), 336);
        assert_eq!(amplification(&unfloored), 48.9375);

        for (name, plan) in [
            (
                "enumerating",
                Enumerating::default()
                    .decompose(&workflow, &constraints)
                    .unwrap(),
            ),
            (
                "greedy",
                Greedy::default()
                    .decompose(&workflow, &constraints)
                    .unwrap(),
            ),
        ] {
            assert_eq!(plan.phases[0].grid.block(), [24, 20, 3], "{name}");
            assert_eq!(plan.phases[0].grid.n_blocks(), 6, "{name}");
            assert_eq!(amplification(&plan), 1.0, "{name}");
            plan.check().unwrap();
        }
    }

    /// **And the planners' own plans compute the same volume.** The grid moved,
    /// so this is the assertion that matters: the floored plan, the 336-block one
    /// it replaced and the single-block oracle agree byte for byte.
    #[test]
    fn neither_planner_moved_a_voxel_by_taking_the_floor() {
        let workflow = Workflow::new(Chain::op(WindowSumOp::new("w", RADIUS)), VOLUME, Dtype::F64);
        let input = ramp(VOLUME);
        let run = |plan: &Decomposition| -> Voxels {
            let env = ArrayEnvironment::for_decomposition(input.clone(), plan, [4, 4, 4]).unwrap();
            execute("floor", &workflow, plan, &Hints::default(), &env).unwrap();
            env.image(plan.n_phases())
        };
        let oracle = run(&Trivial
            .decompose(&workflow, &Constraints::default())
            .unwrap());
        let constraints = Constraints {
            budget_bytes: None,
            expected_concurrency: 1,
            model: CostModel::default(),
            block_candidates: vec![3],
            split_axes: vec![0, 1, 2],
            ..Default::default()
        };
        assert_eq!(
            run(&Enumerating::default()
                .decompose(&workflow, &constraints)
                .unwrap()),
            oracle
        );
        assert_eq!(
            run(&Greedy::default()
                .decompose(&workflow, &constraints)
                .unwrap()),
            oracle
        );
    }

    /// **The floor is not the "large means full" rule the barrier predicate was
    /// measured against**, and the way to show it is to run it over the chain
    /// that measurement was taken on.
    ///
    /// `docs/design/GRAPH_MIGRATION.md` §6.5.1 tabulates seven merge steps: four
    /// reduce over the whole volume, two reach a single voxel, and one is
    /// unbounded. `reaches_whole_axis` is an exact comparison rather than a
    /// threshold because of them. The floor changes **nothing** on any of the
    /// seven, and for two separate reasons that are worth keeping apart:
    ///
    /// * on the five whole-volume steps `splittable_axes` has already taken the
    ///   axis away, so there is nothing left for the floor to refuse;
    /// * on the two 1-voxel steps `edge + 1 + 1 < extent` at every candidate that
    ///   cuts anything at all, so every axis stays.
    ///
    /// So the earlier argument does not defeat this one by measurement either,
    /// and not only by the difference between segmenting and cutting.
    #[test]
    fn the_floor_changes_nothing_on_the_chain_the_barrier_rule_was_measured_on() {
        let volume = [512usize, 512, 256];
        let steps: [(&str, Reach); 7] = [
            ("prefix_sum", Reach::all()),
            ("publish_shells", Reach::symmetric([1, 1, 1])),
            ("prefix_sum_kept", Reach::all()),
            ("kept_shells", Reach::symmetric([1, 1, 1])),
            ("centre_id_of", Reach::all()),
            ("join_fragments", Reach::all()),
            ("coordinate_gather", Reach::all()),
        ];
        for (name, reach) in steps {
            for edge in [16usize, 32, 64, 128] {
                assert_eq!(
                    cuttable_axes(&[0, 1, 2], &reach, volume, edge),
                    splittable_axes(&[0, 1, 2], &reach, volume),
                    "{name} at edge {edge}: the floor took an axis the barrier rule left"
                );
            }
        }
    }

    /// **The partition survives the floor, and it is the pricing that saves it.**
    ///
    /// The floor turns a near-full-reach phase into a single block. Left with the
    /// clamp discount that block prices at redundancy `1.0` — cheaper than any
    /// phase that is still cut — and the search fuses the whole chain into it:
    /// seven slots, one phase, one block over the volume, which is the plan with
    /// no parallelism and the largest resident set there is. Charging it on the
    /// infinite grid instead gives back the three phases the chain had before the
    /// floor, with the flanking runs still cut into blocks.
    ///
    /// Both halves are asserted: the partition, and the price that produces it.
    /// The discount would be `1.0` and the charge is strictly above it.
    #[test]
    fn the_partition_survives_the_floor_because_the_dropped_axis_is_still_charged() {
        use crate::probes::IdentityOp;
        let volume = [4096usize, 4, 4];
        let noop = |name: &'static str| Chain::op(IdentityOp::new(name, [0, 0, 0]).with_cost(1.0));
        let chain = Chain::sequence(vec![
            noop("b0"),
            noop("b1"),
            noop("b2"),
            Chain::op(IdentityOp::new("wide", [volume[0] - 1, 0, 0]).with_cost(1.0)),
            noop("a0"),
            noop("a1"),
            noop("a2"),
        ]);
        let constraints = Constraints {
            budget_bytes: None,
            expected_concurrency: 1,
            model: CostModel::default(),
            block_candidates: vec![1024],
            split_axes: vec![0],
            ..Default::default()
        };
        let plan = Enumerating::default()
            .decompose(&Workflow::new(chain, volume, Dtype::F64), &constraints)
            .unwrap();
        assert_eq!(
            plan.phases
                .iter()
                .map(|phase| phase.slots.clone())
                .collect::<Vec<_>>(),
            vec![vec![0, 1, 2], vec![3], vec![4, 5, 6]],
            "the chain fused into the phase the floor left uncut"
        );
        // the flanking phases keep the grid they had: only the phase whose reach
        // denies the cut loses it
        assert_eq!(plan.phases[0].grid.n_blocks(), 4);
        assert_eq!(plan.phases[1].grid.n_blocks(), 1);
        assert_eq!(plan.phases[2].grid.n_blocks(), 4);

        // and the price that keeps it there, in the model's own number
        let single = BlockGrid::along(volume, &[], 1024).unwrap();
        assert_eq!(single.n_blocks(), 1);
        let charged = price_phase(
            &single,
            &Reach::symmetric([volume[0] - 1, 0, 0]),
            1.0,
            1,
            false,
            8.0,
            &CostModel::default(),
            PhaseTraffic::one_in_one_out(),
        )
        .redundancy;
        assert!(
            charged > 1.0,
            "the axis the floor dropped was given the clamp discount: {charged}"
        );
        // a bounded reach is charged strictly under a barrier's 3, whatever its
        // size — `lo + hi < 2 * extent` by definition of bounded
        assert!(
            charged < 3.0,
            "a bounded reach priced as a barrier: {charged}"
        );
    }
}

#[cfg(test)]
mod fold_tests {
    use super::*;
    use crate::decomposition::summarise_slots;
    use crate::op::BlockOp;
    use crate::probes::{IdentityOp, WindowSumOp};
    use crate::reach::{AxisReach, Space};
    use crate::voxels::Voxels;

    /// An op that states whatever reach the test wants, including forms the
    /// shipped probes cannot: one-sided, whole-axis, and in another coordinate
    /// space.
    struct Stated {
        name: &'static str,
        reach: Reach,
    }

    impl BlockOp for Stated {
        fn name(&self) -> &'static str {
            self.name
        }

        /// Derived from the full statement, because `Chain::reach_spec` checks
        /// that this is a bound on it rather than trusting that it is.
        fn reach(&self, axis: usize, volume_len: usize) -> usize {
            match self.reach.axis(axis) {
                AxisReach::Bounded { lo, hi } => *lo.max(hi),
                _ => volume_len,
            }
        }

        fn reach_spec(&self, _volume: [usize; 3]) -> Reach {
            self.reach.clone()
        }

        fn accepts(&self, _dtype: Dtype) -> bool {
            true
        }

        fn apply(&self, input: &Voxels, out: &mut Voxels, _at: &Anchor) -> Result<()> {
            out.assign(input)
        }
    }

    /// [`GroupFold`] is [`summarise_slots`], incrementally — including which
    /// slot it blames.
    ///
    /// This assertion is not redundant with `tests/partition_search.rs`. Both
    /// searches read the fold, so a fold that diverged from `summarise_slots`
    /// would move the DP's plan and the enumeration's plan *together* and the
    /// agreement sweep would see nothing. This is the check that the refactor
    /// kept the enumeration's own answer, rather than only that the two searches
    /// still agree with each other.
    #[test]
    fn folding_a_run_of_slots_matches_summarising_it() {
        let volume = [32, 16, 8];
        let chain = Chain::sequence(vec![
            Chain::op(IdentityOp::new("a", [2, 0, 0]).with_order([0, 1, 2])),
            Chain::op(WindowSumOp::new("b", [1, 1, 0])),
            Chain::op(Stated {
                name: "c",
                reach: Reach::asymmetric([(3, 1), (0, 2), (0, 0)]),
            }),
            // A reach in another space: it cannot be folded with the ones above
            // it, so every run that spans it is refused — by both, in the same
            // words.
            Chain::op(Stated {
                name: "d",
                reach: Reach::none().in_space(Space::source_index()),
            }),
            Chain::op(IdentityOp::new("e", [0, 0, 4]).with_order([2, 1, 0])),
            Chain::op(Stated {
                name: "f",
                reach: Reach::per_axis([AxisReach::All, AxisReach::none(), AxisReach::none()]),
            }),
        ]);
        let slots = chain.slots();
        let volumes_at = vec![volume; slots.len() + 1];
        let mut refusals = 0;
        for start in 0..slots.len() {
            let mut fold = GroupFold::new(start);
            for end in start + 1..=slots.len() {
                fold.extend(&slots, &volumes_at);
                let group: Vec<usize> = (start..end).collect();
                match summarise_slots(&slots, &group, volume) {
                    Ok((reach, _compute, names, orders)) => {
                        assert!(fold.refusal.is_none(), "{start}..{end}: {:?}", fold.refusal);
                        assert_eq!(
                            fold.reach.clone().unwrap_or_default(),
                            reach,
                            "{start}..{end}"
                        );
                        assert_eq!(fold.names, names, "{start}..{end}");
                        assert_eq!(fold.orders, orders, "{start}..{end}");
                    }
                    Err(err) => {
                        refusals += 1;
                        assert_eq!(
                            fold.refusal.as_deref(),
                            Some(err.to_string().as_str()),
                            "{start}..{end}: the fold and the summary must refuse alike"
                        );
                    }
                }
            }
        }
        assert!(refusals >= 6, "the refusing runs were not exercised");
    }
}

/// What the floor does to a chain of several ops, rather than to one op.
///
/// **This is where the number comes from, and it is bigger than the one-op case
/// suggests, because fusion adds reaches.** Five ops whose radii are transcribed
/// from the per-op measurement — 0, 1, 9, 5, and a disc of radius 15 across two
/// axes — fuse into one phase with a two-sided halo of 60 on two axes of a
/// 64-cube. That halo covers those axes at the benchmark's own block edge of 32,
/// so before the floor the planner cut all three anyway.
///
/// Measured through `Enumerating`, at `split_axes = [0, 1, 2]` and one candidate
/// edge, comparing the whole plan before wiring against the whole plan after —
/// *total blocks over every phase*, and `exact_read_voxels` summed over every
/// phase divided by the volume:
///
/// | volume | edge | before | after |
/// |---|---|---|---|
/// | `64^3` | 32 | 4 phases, 32 blocks, **6.90x** | 1 phase, 2 blocks, **1.47x** |
/// | `64^3` | 8 | 4 phases, 2048 blocks, **52.8x** | 2 phases, 520 blocks, **5.69x** |
/// | `64^3` | 3 | 5 phases, 53240 blocks, 451.8x | unchanged |
/// | `24 x 20 x 16` | 8 | 4 phases, 72 blocks, **28.1x** | 4 phases, 30 blocks, **7.15x** |
/// | `24 x 20 x 16` | 3 | 3 phases, 678 blocks, **11.1x** | 4 phases, 679 blocks, **7.12x** |
///
/// The third row is the floor declining to fire: at edge 3 no phase's halo covers
/// a 64 axis, every cut still narrows a read, and the plan is left alone. That is
/// the shape of the rule — it removes cuts that buy nothing and does not have an
/// opinion about the rest.
///
/// The row this test pins is the first, because it is the one at the blocking the
/// timing was taken at. It is asserted against the eight-block grid the same
/// phase would have been given, so the comparison is two grids and not a
/// recollection.
#[cfg(test)]
mod chain_floor_measurement {
    use super::*;
    use crate::decomposition::{splittable_axes, CostModel};
    use crate::probes::WindowSumOp;

    #[test]
    fn a_five_op_chain_reads_the_64_cube_1_47_times_where_it_read_it_6_9_times() {
        const VOLUME: [usize; 3] = [64, 64, 64];
        let radii: [(&str, [usize; 3]); 5] = [
            ("clip", [0, 0, 0]),
            ("median", [1, 1, 1]),
            ("deconvolve", [9, 9, 9]),
            ("adaptive", [5, 5, 5]),
            ("tubeness", [15, 15, 0]),
        ];
        let chain = Chain::sequence(
            radii
                .iter()
                .map(|(name, radius)| Chain::op(WindowSumOp::new(name, *radius)))
                .collect(),
        );
        let workflow = Workflow::new(chain, VOLUME, Dtype::F64);
        let constraints = Constraints {
            budget_bytes: None,
            expected_concurrency: 1,
            model: CostModel::default(),
            block_candidates: vec![32],
            split_axes: vec![0, 1, 2],
            ..Default::default()
        };
        let amplification = |plan: &Decomposition| {
            let read: usize = plan.exact_read_voxels().iter().sum();
            read as f64 / VOLUME.iter().product::<usize>() as f64
        };

        let plan = Enumerating::default()
            .decompose(&workflow, &constraints)
            .unwrap();
        assert_eq!(plan.n_phases(), 1, "the chain fuses");
        assert_eq!(plan.phases[0].grid.block(), [64, 64, 32]);
        assert_eq!(plan.phases[0].grid.n_blocks(), 2);
        assert!(
            (amplification(&plan) - 1.469).abs() < 5e-4,
            "{}",
            amplification(&plan)
        );

        // the grid the same phase would have been given without the floor: the
        // fused halo is 60 on two axes of 64, so cutting them re-reads them
        let reach = &plan.phases[0].reach;
        let unfloored = Decomposition {
            volume: VOLUME,
            dtype: Dtype::F64,
            phases: vec![PhaseDecomposition::derive(
                plan.phases[0].slots.clone(),
                plan.phases[0].names.clone(),
                reach.clone(),
                plan.phases[0].halo.clone(),
                BlockGrid::along(VOLUME, &splittable_axes(&[0, 1, 2], reach, VOLUME), 32).unwrap(),
            )],
            chain_reach: plan.chain_reach,
        };
        assert_eq!(unfloored.phases[0].grid.n_blocks(), 8);
        assert!(
            (amplification(&unfloored) - 5.514).abs() < 5e-4,
            "{}",
            amplification(&unfloored)
        );
    }
}
