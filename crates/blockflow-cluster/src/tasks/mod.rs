// SPDX-License-Identifier: MIT
//
// An opaque-task coordinator: the application hands in tasks as they arise,
// workers pull them, results come back as small JSON values.
//
// What it is for
// --------------
// A search whose next step depends on the evidence that just arrived cannot
// write its task list up front, so the queue here is **open**: the owner keeps
// calling `submit` while workers run, and says `close` when it will add no
// more. Nothing here knows what a task means. A task is
//
//     { id, payload, cost_estimate, priority, locality }
//
// and the id is the owner's (a content key works well: submitting an id that
// is already queued, leased or done is refused, which is deduplication for free).
//
// Handout
// -------
// Highest `priority` first. Among equal priorities, a task whose `locality`
// matches the last one this worker ran comes first (same piece, same source:
// the worker's page cache already holds it), then submission order.
//
// Pull-ahead
// ----------
// A worker asks for `ahead + 1` tasks in hand, and its pull for the next one is
// sent from a communication thread while the current one runs, carrying the
// completions so far. Handout latency is therefore off the critical path.
//
// Leases (on by default — the opposite of blockflow's job default)
// ---------------------------------------------------------------
// Each handed-out task has a deadline. A worker renews the deadlines of every
// task it holds (running or prefetched) on each pull, and pulls at least every
// `lease / 3` while it holds any — so a slow task on a live worker never
// expires, and the `lease > (ahead + 1) x duration` trap described in
// `blockflow::distributed` does not arise: the deadline measures silence, not
// work. A lease that expires (worker killed, walltime ended, node gone) is
// reissued and counted. A worker reported lost by its launcher (`/lost`, or
// `TaskServer::worker_lost`) has its leases reissued at once.
//
// Tasks must be idempotent. A result that arrives for a task already reissued
// is accepted if the task is not done yet (first result wins) and counted as a
// duplicate otherwise.
//
// Membership
// ----------
// No fixed cohort: workers join and leave at any time (several allocations,
// walltimes ending). An unknown worker that pulls is told to join again, so a
// worker declared lost by mistake recovers by itself.

mod worker;

pub use worker::{run_worker, WorkerConfig, WorkerSummary};

use std::collections::{HashMap, HashSet};
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::http::{Request, Response};
use crate::net::{advertised_addr, check_bind};
use crate::rendezvous::{Record, Rendezvous};

/// Bumped when a message changes shape. A worker of another version is refused
/// at join with both numbers in the message.
pub const TASK_PROTOCOL_VERSION: u64 = 1;

pub mod path {
    pub const JOIN: &str = "/tasks/join";
    pub const PULL: &str = "/tasks/pull";
    pub const LEAVE: &str = "/tasks/leave";
    pub const LOST: &str = "/tasks/lost";
    pub const STATUS: &str = "/tasks/status";
}

// ------------------------------------------------------------------ types --

/// One unit of work. `payload` is the application's; this crate never reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskEnvelope {
    pub id: String,
    pub payload: Value,
    /// Seconds, roughly. Summed into the stats; a scheduler above may pack by it.
    #[serde(default)]
    pub cost_estimate: f64,
    /// Higher runs first.
    #[serde(default)]
    pub priority: f64,
    /// Tasks with the same locality prefer the same worker.
    #[serde(default)]
    pub locality: Option<String>,
    /// 1 on first handout, incremented on each reissue or retry. Set by the
    /// coordinator.
    #[serde(default)]
    pub attempt: u32,
}

impl TaskEnvelope {
    pub fn new(id: impl Into<String>, payload: Value) -> Self {
        Self {
            id: id.into(),
            payload,
            cost_estimate: 0.0,
            priority: 0.0,
            locality: None,
            attempt: 0,
        }
    }

    pub fn with_priority(mut self, priority: f64) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_cost(mut self, seconds: f64) -> Self {
        self.cost_estimate = seconds;
        self
    }

    pub fn with_locality(mut self, locality: impl Into<String>) -> Self {
        self.locality = Some(locality.into());
        self
    }
}

/// Who a worker is. `resources` is free-form (cpus, gpu, memory) for the owner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerInfo {
    pub id: String,
    #[serde(default)]
    pub host: String,
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub resources: Value,
}

/// What the owner hears about, in order.
#[derive(Debug, Clone, PartialEq)]
pub enum TaskEvent {
    WorkerJoined(WorkerInfo),
    /// `reissued`: the task ids it held that went back to the queue.
    WorkerLeft {
        worker: String,
        reason: String,
        reissued: Vec<String>,
    },
    Completed {
        id: String,
        worker: String,
        attempt: u32,
        result: Value,
        elapsed_ms: u64,
    },
    /// `final_`: no attempts left; the task will not run again.
    Failed {
        id: String,
        worker: String,
        attempt: u32,
        error: String,
        final_: bool,
    },
    Reissued {
        id: String,
        worker: String,
        reason: String,
    },
}

/// Counters, as of now.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskStats {
    pub submitted: usize,
    pub pending: usize,
    pub leased: usize,
    pub done: usize,
    pub failed: usize,
    pub retried: usize,
    pub reissued: usize,
    pub duplicates: usize,
    pub workers_live: usize,
    pub workers_joined: usize,
    pub workers_left: usize,
    pub handed_out: usize,
    /// Sum of `cost_estimate` over completed tasks.
    pub cost_done: f64,
    pub closed: bool,
}

/// What `submit` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submitted {
    Queued,
    /// Already pending or leased; nothing changed (but its priority is raised if
    /// the new one is higher).
    AlreadyQueued,
    /// Already completed or finally failed.
    AlreadyDone,
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// `127.0.0.1:0` by default: loopback, any port.
    pub bind: SocketAddr,
    /// Non-loopback binds are refused unless this is set (`net::check_bind`).
    pub allow_public: bool,
    /// The address to publish when `bind` is a wildcard.
    pub advertise: Option<String>,
    /// `Some(30 s)` by default. `None`: a lease never expires (blockflow's job
    /// default); only an explicit `worker_lost` reissues.
    pub lease: Option<Duration>,
    /// A task that fails this many times is final.
    pub max_attempts: u32,
    /// What an idle worker is told to wait before pulling again.
    pub wait: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:0".parse().expect("literal address"),
            allow_public: false,
            advertise: None,
            lease: Some(Duration::from_secs(30)),
            max_attempts: 3,
            wait: Duration::from_millis(50),
        }
    }
}

// ------------------------------------------------------------------ state --

struct Lease {
    task: TaskEnvelope,
    worker: String,
    deadline: Option<Instant>,
}

struct WorkerRec {
    info: WorkerInfo,
    last_locality: Option<String>,
}

struct State {
    config: ServerConfig,
    pending: Vec<(u64, TaskEnvelope)>,
    seq: u64,
    leased: HashMap<String, Lease>,
    done: HashSet<String>,
    attempts: HashMap<String, u32>,
    workers: HashMap<String, WorkerRec>,
    stats: TaskStats,
    events: Sender<TaskEvent>,
}

impl State {
    fn emit(&self, event: TaskEvent) {
        let _ = self.events.send(event);
    }

    fn submit(&mut self, task: TaskEnvelope) -> Submitted {
        if self.done.contains(&task.id) {
            return Submitted::AlreadyDone;
        }
        if let Some(lease) = self.leased.get_mut(&task.id) {
            lease.task.priority = lease.task.priority.max(task.priority);
            return Submitted::AlreadyQueued;
        }
        if let Some((_, queued)) = self.pending.iter_mut().find(|(_, t)| t.id == task.id) {
            queued.priority = queued.priority.max(task.priority);
            return Submitted::AlreadyQueued;
        }
        self.seq += 1;
        self.pending.push((self.seq, task));
        self.stats.submitted += 1;
        Submitted::Queued
    }

    fn requeue(&mut self, task: TaskEnvelope) {
        self.seq += 1;
        self.pending.push((self.seq, task));
    }

    /// Highest priority; then same locality as this worker's last task; then
    /// first submitted.
    fn take_for(&mut self, worker: &str) -> Option<TaskEnvelope> {
        if self.pending.is_empty() {
            return None;
        }
        let last = self
            .workers
            .get(worker)
            .and_then(|w| w.last_locality.clone());
        let mut best = 0usize;
        for i in 1..self.pending.len() {
            if better(&self.pending[i], &self.pending[best], last.as_deref()) {
                best = i;
            }
        }
        let (_, mut task) = self.pending.swap_remove(best);
        let attempt = self.attempts.entry(task.id.clone()).or_insert(0);
        *attempt += 1;
        task.attempt = *attempt;
        if let Some(rec) = self.workers.get_mut(worker) {
            if task.locality.is_some() {
                rec.last_locality = task.locality.clone();
            }
        }
        let deadline = self.config.lease.map(|lease| Instant::now() + lease);
        self.leased.insert(
            task.id.clone(),
            Lease {
                task: task.clone(),
                worker: worker.to_string(),
                deadline,
            },
        );
        self.stats.handed_out += 1;
        Some(task)
    }

    fn renew(&mut self, worker: &str, held: &[String]) {
        let Some(lease) = self.config.lease else {
            return;
        };
        let deadline = Instant::now() + lease;
        for id in held {
            if let Some(entry) = self.leased.get_mut(id) {
                if entry.worker == worker {
                    entry.deadline = Some(deadline);
                }
            }
        }
    }

    fn complete(&mut self, worker: &str, id: &str, attempt: u32, result: Value, elapsed_ms: u64) {
        if self.done.contains(id) {
            self.stats.duplicates += 1;
            return;
        }
        let task = if let Some(lease) = self.leased.remove(id) {
            Some(lease.task)
        } else if let Some(pos) = self.pending.iter().position(|(_, t)| t.id == id) {
            // Reissued and not yet handed out again: the late result still counts.
            Some(self.pending.swap_remove(pos).1)
        } else {
            None
        };
        let Some(task) = task else {
            // Never submitted, or cancelled.
            self.stats.duplicates += 1;
            return;
        };
        self.done.insert(id.to_string());
        self.stats.done += 1;
        self.stats.cost_done += task.cost_estimate;
        self.emit(TaskEvent::Completed {
            id: id.to_string(),
            worker: worker.to_string(),
            attempt,
            result,
            elapsed_ms,
        });
    }

    fn fail(&mut self, worker: &str, id: &str, attempt: u32, error: String) {
        let matches = self
            .leased
            .get(id)
            .is_some_and(|lease| lease.worker == worker && lease.task.attempt == attempt);
        if !matches {
            return;
        }
        let lease = self.leased.remove(id).expect("checked above");
        let final_ = attempt >= self.config.max_attempts;
        if final_ {
            self.done.insert(id.to_string());
            self.stats.failed += 1;
        } else {
            self.stats.retried += 1;
            self.requeue(lease.task);
        }
        self.emit(TaskEvent::Failed {
            id: id.to_string(),
            worker: worker.to_string(),
            attempt,
            error,
            final_,
        });
    }

    fn reissue_where<F: Fn(&Lease) -> bool>(&mut self, which: F, reason: &str) -> Vec<String> {
        let ids: Vec<String> = self
            .leased
            .iter()
            .filter(|(_, lease)| which(lease))
            .map(|(id, _)| id.clone())
            .collect();
        for id in &ids {
            let lease = self.leased.remove(id).expect("listed above");
            self.stats.reissued += 1;
            self.emit(TaskEvent::Reissued {
                id: id.clone(),
                worker: lease.worker.clone(),
                reason: reason.to_string(),
            });
            self.requeue(lease.task);
        }
        ids
    }

    fn expire(&mut self, now: Instant) {
        self.reissue_where(
            |lease| lease.deadline.is_some_and(|deadline| deadline <= now),
            "lease expired",
        );
    }

    fn remove_worker(&mut self, worker: &str, reason: &str) {
        let known = self.workers.remove(worker).is_some();
        let reissued = self.reissue_where(|lease| lease.worker == worker, reason);
        if known {
            self.stats.workers_left += 1;
            self.emit(TaskEvent::WorkerLeft {
                worker: worker.to_string(),
                reason: reason.to_string(),
                reissued,
            });
        }
    }

    fn finished(&self) -> bool {
        self.stats.closed && self.pending.is_empty() && self.leased.is_empty()
    }

    fn snapshot(&self) -> TaskStats {
        let mut stats = self.stats.clone();
        stats.pending = self.pending.len();
        stats.leased = self.leased.len();
        stats.workers_live = self.workers.len();
        stats
    }

    // ------------------------------------------------------------ messages --

    fn on_join(&mut self, body: &Value) -> std::result::Result<Value, String> {
        let protocol = body.get("protocol").and_then(Value::as_u64).unwrap_or(0);
        if protocol != TASK_PROTOCOL_VERSION {
            return Err(format!(
                "this coordinator speaks task protocol {TASK_PROTOCOL_VERSION} and the \
                 worker speaks {protocol}; run the same build on both ends"
            ));
        }
        let info: WorkerInfo =
            serde_json::from_value(body.get("worker").cloned().unwrap_or_default())
                .map_err(|err| format!("a join without a usable \"worker\": {err}"))?;
        if info.id.is_empty() {
            return Err("a worker id may not be empty".to_string());
        }
        if self.workers.contains_key(&info.id) {
            // A rejoin after a restart under the same id: whatever it held is gone.
            self.reissue_where(|lease| lease.worker == info.id, "worker rejoined");
        } else {
            self.stats.workers_joined += 1;
        }
        self.workers.insert(
            info.id.clone(),
            WorkerRec {
                info: info.clone(),
                last_locality: None,
            },
        );
        self.emit(TaskEvent::WorkerJoined(info.clone()));
        Ok(json!({
            "protocol": TASK_PROTOCOL_VERSION,
            "worker": info.id,
            "lease_ms": self.config.lease.map(|lease| lease.as_millis() as u64),
        }))
    }

    fn on_pull(&mut self, body: &Value) -> std::result::Result<Value, String> {
        let worker = body
            .get("worker")
            .and_then(Value::as_str)
            .ok_or("a pull without \"worker\"")?
            .to_string();
        // Results first, from anyone: tasks are idempotent and a result is a result.
        for item in body
            .get("completed")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
            let attempt = item.get("attempt").and_then(Value::as_u64).unwrap_or(0) as u32;
            let elapsed = item.get("elapsed_ms").and_then(Value::as_u64).unwrap_or(0);
            let result = item.get("result").cloned().unwrap_or(Value::Null);
            self.complete(&worker, id, attempt, result, elapsed);
        }
        for item in body
            .get("failed")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let id = item.get("id").and_then(Value::as_str).unwrap_or_default();
            let attempt = item.get("attempt").and_then(Value::as_u64).unwrap_or(0) as u32;
            let error = item
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unspecified")
                .to_string();
            self.fail(&worker, id, attempt, error);
        }
        if !self.workers.contains_key(&worker) {
            return Ok(json!({"state": "rejoin"}));
        }
        let held: Vec<String> = body
            .get("held")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        self.renew(&worker, &held);
        self.expire(Instant::now());
        let want = body.get("want").and_then(Value::as_u64).unwrap_or(1) as usize;
        let mut tasks = Vec::new();
        while tasks.len() < want {
            match self.take_for(&worker) {
                Some(task) => tasks.push(task),
                None => break,
            }
        }
        if !tasks.is_empty() {
            return Ok(json!({"state": "tasks", "tasks": tasks}));
        }
        if self.finished() {
            return Ok(json!({"state": "finished"}));
        }
        Ok(json!({"state": "wait", "after_ms": self.config.wait.as_millis() as u64}))
    }

    fn on_leave(&mut self, body: &Value, reason: &str) -> std::result::Result<Value, String> {
        let worker = body
            .get("worker")
            .and_then(Value::as_str)
            .ok_or("no \"worker\"")?
            .to_string();
        let why = body
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or(reason)
            .to_string();
        self.remove_worker(&worker, &why);
        Ok(json!({"ok": true}))
    }
}

fn better(a: &(u64, TaskEnvelope), b: &(u64, TaskEnvelope), last: Option<&str>) -> bool {
    if a.1.priority != b.1.priority {
        return a.1.priority > b.1.priority;
    }
    let near = |t: &TaskEnvelope| last.is_some() && t.locality.as_deref() == last;
    if near(&a.1) != near(&b.1) {
        return near(&a.1);
    }
    a.0 < b.0
}

// ----------------------------------------------------------------- server --

/// The coordinator: an HTTP surface over an open task queue. Cheap to share by
/// reference across the owner's threads; every method takes `&self`.
pub struct TaskServer {
    state: Arc<Mutex<State>>,
    events: Mutex<Receiver<TaskEvent>>,
    addr: SocketAddr,
    http: Option<crate::http::Server>,
    stop: Arc<AtomicBool>,
    reaper: Option<JoinHandle<()>>,
}

impl TaskServer {
    pub fn start(config: ServerConfig) -> Result<Self> {
        check_bind(&config.bind, config.allow_public)?;
        let listener = TcpListener::bind(config.bind)
            .map_err(|err| Error::backend(format!("cannot bind {}: {err}", config.bind)))?;
        let bound = listener
            .local_addr()
            .map_err(|err| Error::backend(format!("the listener has no address: {err}")))?;
        let addr = advertised_addr(bound, config.advertise.as_deref())?;
        let (sender, receiver) = channel();
        let lease = config.lease;
        let state = Arc::new(Mutex::new(State {
            config,
            pending: Vec::new(),
            seq: 0,
            leased: HashMap::new(),
            done: HashSet::new(),
            attempts: HashMap::new(),
            workers: HashMap::new(),
            stats: TaskStats::default(),
            events: sender,
        }));
        let http = {
            let state = state.clone();
            crate::http::serve(listener, move |request| route(&state, request))?
        };
        let stop = Arc::new(AtomicBool::new(false));
        // Expiry is also checked on every pull; the reaper covers a cohort that
        // has gone completely silent.
        let reaper = match lease {
            Some(lease) => {
                let state = state.clone();
                let stop = stop.clone();
                let tick = (lease / 4).max(Duration::from_millis(10));
                Some(
                    std::thread::Builder::new()
                        .name("blockflow-cluster-leases".to_string())
                        .spawn(move || {
                            // Wakes often for the stop flag, so shutdown
                            // does not wait out a quarter lease.
                            let mut last = Instant::now();
                            while !stop.load(Ordering::Acquire) {
                                std::thread::sleep(tick.min(Duration::from_millis(20)));
                                if last.elapsed() < tick {
                                    continue;
                                }
                                last = Instant::now();
                                if let Ok(mut state) = state.lock() {
                                    state.expire(last);
                                }
                            }
                        })
                        .map_err(|err| {
                            Error::backend(format!("starting the lease reaper: {err}"))
                        })?,
                )
            }
            None => None,
        };
        Ok(Self {
            state,
            events: Mutex::new(receiver),
            addr,
            http: Some(http),
            stop,
            reaper,
        })
    }

    /// The address workers should dial (the advertised one).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Publish this server's address under `job`.
    pub fn publish(&self, rendezvous: &dyn Rendezvous, job: &str) -> Result<()> {
        rendezvous.publish(&Record::new(job, self.addr))
    }

    pub fn submit(&self, task: TaskEnvelope) -> Submitted {
        self.lock().submit(task)
    }

    /// Remove a task that has not been handed out. `true` if it was pending.
    pub fn cancel(&self, id: &str) -> bool {
        let mut state = self.lock();
        match state.pending.iter().position(|(_, t)| t.id == id) {
            Some(pos) => {
                state.pending.swap_remove(pos);
                true
            }
            None => false,
        }
    }

    /// No more tasks will be submitted: workers are told `finished` once the
    /// queue drains.
    pub fn close(&self) {
        self.lock().stats.closed = true;
    }

    /// Reopen after `close` (the owner found more work after all).
    pub fn reopen(&self) {
        self.lock().stats.closed = false;
    }

    /// The launcher's signal that a worker process is gone: its leases are
    /// reissued now rather than at expiry.
    pub fn worker_lost(&self, worker: &str, reason: &str) {
        self.lock().remove_worker(worker, reason);
    }

    pub fn stats(&self) -> TaskStats {
        self.lock().snapshot()
    }

    /// The workers currently joined.
    pub fn workers(&self) -> Vec<WorkerInfo> {
        let state = self.lock();
        let mut out: Vec<WorkerInfo> = state.workers.values().map(|w| w.info.clone()).collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    /// `closed`, nothing pending, nothing leased.
    pub fn is_finished(&self) -> bool {
        self.lock().finished()
    }

    pub fn next_event(&self, timeout: Duration) -> Option<TaskEvent> {
        let receiver = self.events.lock().expect("event receiver");
        match receiver.recv_timeout(timeout) {
            Ok(event) => Some(event),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => None,
        }
    }

    pub fn drain_events(&self) -> Vec<TaskEvent> {
        let receiver = self.events.lock().expect("event receiver");
        receiver.try_iter().collect()
    }

    pub fn shutdown(mut self) {
        self.halt();
    }

    fn halt(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(http) = self.http.take() {
            http.shutdown();
        }
        if let Some(reaper) = self.reaper.take() {
            let _ = reaper.join();
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().expect("task state poisoned")
    }
}

impl Drop for TaskServer {
    fn drop(&mut self) {
        self.halt();
    }
}

fn route(state: &Arc<Mutex<State>>, request: &Request) -> Response {
    let body: Value = if request.body().is_empty() {
        Value::Null
    } else {
        match serde_json::from_slice(request.body()) {
            Ok(value) => value,
            Err(err) => return reply(400, json!({"error": format!("not JSON: {err}")})),
        }
    };
    let Ok(mut state) = state.lock() else {
        return reply(500, json!({"error": "coordinator state poisoned"}));
    };
    let answer = match (request.method(), request.path()) {
        ("POST", path::JOIN) => state.on_join(&body),
        ("POST", path::PULL) => state.on_pull(&body),
        ("POST", path::LEAVE) => state.on_leave(&body, "left"),
        ("POST", path::LOST) => state.on_leave(&body, "lost"),
        ("GET", path::STATUS) => {
            serde_json::to_value(state.snapshot()).map_err(|err| err.to_string())
        }
        (method, other) => {
            return reply(404, json!({"error": format!("no route {method} {other}")}))
        }
    };
    match answer {
        Ok(value) => reply(200, value),
        Err(message) => reply(409, json!({"error": message})),
    }
}

fn reply(status: u16, value: Value) -> Response {
    Response::new(status, "application/json", value.to_string().into_bytes())
}
