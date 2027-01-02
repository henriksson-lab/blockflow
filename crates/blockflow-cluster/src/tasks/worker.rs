// SPDX-License-Identifier: MIT
//
// The worker loop: join, pull, run, report — with the pull for the next task
// sent while the current one runs.
//
// Two threads. The **executor** is the caller's thread and runs the handler,
// which therefore needs no `Send` (it may hold a GPU context, a Python
// interpreter, an open store). The **communication thread** owns the HTTP
// client: it keeps `ahead + 1` tasks in hand, sends completions as they
// happen, and renews the leases of every held task at least every `lease / 3`.
//
// A pull that got no reply is sent again **unchanged** — same `seq`, same
// completions, same `want` — until it is answered: the coordinator answers a
// repeated `seq` from its cache, so a lost reply costs a round trip and never a
// second batch. Completions that finish meanwhile wait for the next pull. A
// reply that refuses (4xx) ends the worker; it is not resent.
//
// How long "no reply" takes to decide is tied to the lease: the client's
// timeout is a quarter of it (at most the client's default), so a pull whose
// reply was lost is resent — and, being a replay, renews the leases — well
// before they could expire. A timeout equal to the lease, which it used to be,
// let one lost reply cost every lease the worker held.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{path, TaskEnvelope, WorkerInfo, TASK_PROTOCOL_VERSION};
use crate::client::Client;
use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub addr: SocketAddr,
    /// Default `"<host>-<pid>"`, which is what `local::LocalWorkers` reports
    /// as lost when a child exits.
    pub id: Option<String>,
    /// Free-form, passed to the coordinator at join (cpus, gpu, memory).
    pub resources: Value,
    /// Tasks held beyond the running one. 1 hides the pull round trip.
    pub ahead: usize,
    /// Stop taking tasks after this many (a walltime stand-in; also tests).
    pub max_tasks: Option<usize>,
    /// Leave if the coordinator has had nothing to hand out for this long
    /// (a pilot worker releasing its node). `None`: wait until `finished`.
    pub idle_exit: Option<Duration>,
    /// Give up when the coordinator has been unreachable this long.
    pub unreachable_exit: Duration,
    /// Optional run-specific file held for the lifetime of a coordinator.
    /// On a failed connection, its removal means the session has ended.
    /// Only use for private, single-use files. Never use a reusable rendezvous.
    pub session_file: Option<std::path::PathBuf>,
    /// The coordinator's job token (`TaskServer::token`). Filled from the
    /// rendezvous record or `BLOCKFLOW_CLUSTER_TOKEN`.
    pub token: Option<String>,
}

impl WorkerConfig {
    pub fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            id: None,
            resources: Value::Null,
            ahead: 1,
            max_tasks: None,
            idle_exit: None,
            unreachable_exit: Duration::from_secs(60),
            session_file: None,
            token: std::env::var(crate::local::TOKEN_ENV)
                .ok()
                .filter(|t| !t.is_empty()),
        }
    }

    fn session_ended(&self) -> bool {
        // An IO error (e.g. unavailable mount) is not evidence of shutdown.
        self.session_file
            .as_ref()
            .is_some_and(|path| matches!(path.try_exists(), Ok(false)))
    }

    /// Resolve the coordinator through a rendezvous spec (`file:PATH`, ...).
    /// The token comes from the record, else from `BLOCKFLOW_CLUSTER_TOKEN`.
    pub fn from_rendezvous(spec: &str, timeout: Duration) -> Result<Self> {
        let record = crate::rendezvous::parse(spec)?.resolve(timeout)?;
        let mut config = Self::new(record.addr);
        if record.token.is_some() {
            config.token = record.token;
        }
        Ok(config)
    }

    /// A client for this coordinator, carrying the token.
    pub fn client(&self) -> Client {
        Client::new(self.addr).with_token(self.token.clone())
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct WorkerSummary {
    pub worker: String,
    pub completed: usize,
    pub failed: usize,
    /// Why the loop ended: "finished", "max_tasks", "idle", "unreachable".
    pub reason: String,
}

pub fn default_worker_id() -> String {
    format!("{}-{}", crate::net::host_name(), std::process::id())
}

enum Outcome {
    Done {
        id: String,
        attempt: u32,
        result: Value,
        elapsed_ms: u64,
    },
    Failed {
        id: String,
        attempt: u32,
        error: String,
    },
}

/// Run until the coordinator says `finished` (or a configured exit applies).
/// The handler's `Err` is reported as a task failure (retried by the
/// coordinator up to its `max_attempts`); a panic in the handler ends the
/// worker, and its leases expire.
pub fn run_worker<F>(config: WorkerConfig, mut handler: F) -> Result<WorkerSummary>
where
    F: FnMut(&TaskEnvelope) -> std::result::Result<Value, String>,
{
    let id = config.id.clone().unwrap_or_else(default_worker_id);
    let info = WorkerInfo {
        id: id.clone(),
        host: crate::net::host_name(),
        pid: std::process::id(),
        resources: config.resources.clone(),
    };
    let mut client = config.client();
    let lease = join(&mut client, &info, &config)?;
    client.set_timeout(reply_timeout(lease, client.timeout()));
    let (task_tx, task_rx) = channel::<TaskEnvelope>();
    let (out_tx, out_rx) = channel::<Outcome>();
    let comms = {
        let config = config.clone();
        let info = info.clone();
        std::thread::Builder::new()
            .name("blockflow-cluster-worker-comms".to_string())
            .spawn(move || communicate(client, config, info, lease, task_tx, out_rx))
            .map_err(|err| Error::backend(format!("starting the worker's comms thread: {err}")))?
    };
    let mut completed = 0usize;
    let mut failed = 0usize;
    for task in task_rx {
        let started = Instant::now();
        let outcome = match handler(&task) {
            Ok(result) => {
                completed += 1;
                Outcome::Done {
                    id: task.id.clone(),
                    attempt: task.attempt,
                    result,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                }
            }
            Err(error) => {
                failed += 1;
                Outcome::Failed {
                    id: task.id.clone(),
                    attempt: task.attempt,
                    error,
                }
            }
        };
        if out_tx.send(outcome).is_err() {
            break;
        }
    }
    drop(out_tx);
    let reason = comms
        .join()
        .map_err(|_| Error::backend("the worker's comms thread panicked"))??;
    Ok(WorkerSummary {
        worker: id,
        completed,
        failed,
        reason,
    })
}

/// Join, resending while nobody answers (a join is idempotent: a repeat under
/// the same id only hands back what this worker held, which is nothing yet).
/// A refusal (wrong protocol, wrong token) is final.
fn join(client: &mut Client, info: &WorkerInfo, config: &WorkerConfig) -> Result<Option<Duration>> {
    let started = Instant::now();
    let reply = loop {
        match client.post(
            path::JOIN,
            &json!({"protocol": TASK_PROTOCOL_VERSION, "worker": info}),
        ) {
            Ok(reply) => break reply,
            Err(err)
                if client.last_status().is_none()
                    && started.elapsed() < config.unreachable_exit
                    && !config.session_ended() =>
            {
                let _ = err;
                std::thread::sleep(Duration::from_millis(200));
            }
            Err(err) => return Err(err),
        }
    };
    Ok(reply
        .get("lease_ms")
        .and_then(Value::as_u64)
        .map(Duration::from_millis))
}

/// How long to wait for a reply before resending: a quarter of the lease, so a
/// lost reply is noticed and the pull resent (renewing every lease, see the
/// module header) long before a lease could run out. Never longer than the
/// client's own default, never shorter than a loopback round trip on a busy
/// machine.
fn reply_timeout(lease: Option<Duration>, default: Duration) -> Duration {
    match lease {
        Some(lease) => (lease / 4).clamp(Duration::from_millis(50), default),
        None => default,
    }
}

/// How long to wait before resending a pull nobody answered.
fn retry_pause(lease: Option<Duration>) -> Duration {
    let pause = Duration::from_millis(200);
    match lease {
        Some(lease) => pause.min(lease / 8).max(Duration::from_millis(5)),
        None => pause,
    }
}

fn communicate(
    mut client: Client,
    config: WorkerConfig,
    info: WorkerInfo,
    mut lease: Option<Duration>,
    task_tx: std::sync::mpsc::Sender<TaskEnvelope>,
    out_rx: std::sync::mpsc::Receiver<Outcome>,
) -> Result<String> {
    let tick = Duration::from_millis(10);
    let mut held: HashMap<String, u32> = HashMap::new();
    let mut completed: Vec<Value> = Vec::new();
    let mut failed: Vec<Value> = Vec::new();
    let mut received = 0usize;
    let mut next_pull = Instant::now();
    let mut last_contact = Instant::now();
    let mut idle_since: Option<Instant> = None;
    let mut unreachable_since: Option<Instant> = None;
    // The pull in flight: sent, not yet answered. Resent verbatim.
    let mut outstanding: Option<Value> = None;
    let mut seq = 0u64;
    let mut executor_gone = false;
    let mut finished = false;
    let reason = loop {
        // Collect what the executor has finished.
        match out_rx.recv_timeout(tick) {
            Ok(outcome) => {
                absorb(outcome, &mut held, &mut completed, &mut failed);
                while let Ok(outcome) = out_rx.try_recv() {
                    absorb(outcome, &mut held, &mut completed, &mut failed);
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => executor_gone = true,
        }
        let capped = config.max_tasks.is_some_and(|max| received >= max);
        let stopping = capped || finished || executor_gone;
        if executor_gone {
            // A handler panic: leave, so the coordinator reissues what was held.
            break "executor ended";
        }
        if stopping
            && held.is_empty()
            && completed.is_empty()
            && failed.is_empty()
            && outstanding.is_none()
        {
            break if capped { "max_tasks" } else { "finished" };
        }
        let mut want = if stopping {
            0
        } else {
            (config.ahead + 1).saturating_sub(held.len())
        };
        if let Some(max) = config.max_tasks {
            want = want.min(max.saturating_sub(received));
        }
        let now = Instant::now();
        let heartbeat_due = !held.is_empty()
            && lease.is_some_and(|lease| now.duration_since(last_contact) >= lease / 3);
        let send = match outstanding {
            // Resending a pull that got no reply, at the retry pace.
            Some(_) => now >= next_pull,
            None => {
                !completed.is_empty()
                    || !failed.is_empty()
                    || heartbeat_due
                    || (want > 0 && now >= next_pull)
            }
        };
        if !send {
            continue;
        }
        let body = outstanding.get_or_insert_with(|| {
            seq += 1;
            json!({
                "worker": info.id,
                "seq": seq,
                "held": held.keys().collect::<Vec<_>>(),
                "completed": std::mem::take(&mut completed),
                "failed": std::mem::take(&mut failed),
                "want": want,
            })
        });
        let reply = match client.post(path::PULL, body) {
            Ok(reply) => {
                unreachable_since = None;
                last_contact = Instant::now();
                outstanding = None;
                reply
            }
            Err(err) if client.last_status().is_some_and(|code| code < 500) => {
                // Refused: wrong token, a protocol mismatch, a stale `seq`.
                // Saying it again cannot help.
                drop(task_tx);
                return Err(err);
            }
            Err(_) if client.last_status().is_none() && config.session_ended() => {
                return Ok("finished".into());
            }
            Err(err) => {
                let since = *unreachable_since.get_or_insert(now);
                if now.duration_since(since) >= config.unreachable_exit {
                    eprintln!("blockflow-cluster worker {}: giving up: {err}", info.id);
                    break "unreachable";
                }
                let pause = retry_pause(lease);
                next_pull = now + pause;
                std::thread::sleep(pause);
                continue;
            }
        };
        match reply.get("state").and_then(Value::as_str).unwrap_or("wait") {
            "tasks" => {
                idle_since = None;
                for task in reply
                    .get("tasks")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let task: TaskEnvelope =
                        serde_json::from_value(task.clone()).map_err(|err| {
                            Error::backend(format!("a task that does not parse: {err}"))
                        })?;
                    held.insert(task.id.clone(), task.attempt);
                    received += 1;
                    if task_tx.send(task).is_err() {
                        executor_gone = true;
                    }
                }
            }
            "finished" => finished = true,
            "rejoin" => {
                held.clear();
                lease = join(&mut client, &info, &config)?;
                client.set_timeout(reply_timeout(lease, Duration::from_secs(30)));
            }
            _ => {
                let after = reply.get("after_ms").and_then(Value::as_u64).unwrap_or(50);
                next_pull = Instant::now() + Duration::from_millis(after);
                if held.is_empty() {
                    let since = *idle_since.get_or_insert(now);
                    if config
                        .idle_exit
                        .is_some_and(|idle| now.duration_since(since) >= idle)
                    {
                        break "idle";
                    }
                }
            }
        }
    };
    drop(task_tx);
    let _ = client.post(path::LEAVE, &json!({"worker": info.id, "reason": reason}));
    Ok(reason.to_string())
}

fn absorb(
    outcome: Outcome,
    held: &mut HashMap<String, u32>,
    completed: &mut Vec<Value>,
    failed: &mut Vec<Value>,
) {
    match outcome {
        Outcome::Done {
            id,
            attempt,
            result,
            elapsed_ms,
        } => {
            held.remove(&id);
            completed.push(
                json!({"id": id, "attempt": attempt, "result": result, "elapsed_ms": elapsed_ms}),
            );
        }
        Outcome::Failed { id, attempt, error } => {
            held.remove(&id);
            failed.push(json!({"id": id, "attempt": attempt, "error": error}));
        }
    }
}
