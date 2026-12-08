// SPDX-License-Identifier: MIT
//
// Coordinator/worker plumbing with no task model of its own.
//
// Two layers:
//
// * **Transport and discovery**, moved here from `blockflow` unchanged and
//   still used by it: `http` (a blocking HTTP/1.1 server, one thread per
//   connection), `client` (JSON over HTTP, keep-alive, one retry), `net` (bind
//   policy, the advertised address on a multi-network node) and `rendezvous`
//   (file, env, object store, direct).
// * **`tasks`**, an opaque-task coordinator for programs whose work is
//   generated on the fly: a task is `{id, payload, cost_estimate, priority,
//   locality}` and the payload is the application's JSON. Workers join at any
//   time, pull with pull-ahead, renew leases while they hold tasks, and report
//   a small JSON result. Leases are **on** by default: an expired lease is
//   reissued and counted. This is the layer the slab-assembly evidence manager
//   uses.
//
// Why blockflow's own coordinator does not (yet) run on `tasks`: its handout
// is not "next task" but a decision over a static `(block, phase)` DAG with a
// modelled per-worker chunk cache, barrier placement and a whole-job abort on
// worker loss (decided 2026-08-17); its wire types carry regions and a
// decomposition. Those are what make it blockflow and they stay in
// `blockflow::distributed`. What the two share is everything below the
// handout decision, which is what this crate holds.

pub mod auth;
pub mod client;
pub mod error;
pub mod http;
pub mod local;
pub mod net;
pub mod rendezvous;
pub mod tasks;

pub use client::Client;
pub use error::{Error, Result};
pub use rendezvous::{
    DirectRendezvous, DirectoryObjects, EnvRendezvous, FileRendezvous, ObjectRendezvous,
    ObjectStore, Record, Rendezvous,
};
pub use tasks::{
    run_worker, ServerConfig, TaskEnvelope, TaskEvent, TaskServer, TaskStats, WorkerConfig,
    WorkerInfo, WorkerSummary, TASK_PROTOCOL_VERSION,
};

/// The coordinator's default port, where an environment supplies a host and not
/// a port. One above blockflow's progress view's, so a node running both needs
/// neither moved.
pub const DEFAULT_COORDINATOR_PORT: u16 = 8732;
