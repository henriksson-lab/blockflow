// SPDX-License-Identifier: MIT
//
// Original work for this crate.
//
// The coordinator's HTTP surface: ten paths, one JSON body each.
//
// Blocking, on ordinary threads, for the same reason the progress view is: the
// executor is synchronous, an async runtime would be a second concurrency model
// inside a crate that has one, and what an async framework buys (routing,
// extractors, middleware) is not what ten endpoints and a `match` need.
//
// Where the accept loop went, and why this file no longer has one
// ----------------------------------------------------------------
// It was `tiny_http`'s, then it was this file's, and it is now
// [`crate::http`]'s. The middle step is the one with the measurement behind it
// and it is recorded there in full: `tiny_http` queues connections that arrive
// together behind pool tasks that do not return while the connection lives, so
// a queued connection is read only when some *other* connection closes.
//
// Every client here holds a permanent connection — that is the design's
// no-stall property, three per worker so none waits behind another — so "some
// other connection closes" means "the job ends". Measured on this tree: a
// worker ready to ask for work at 7 ms had its first pull answered at 270 ms,
// while the coordinator reported its slowest *served* pull at 115 microseconds
// and its longest wait for the registry lock at 17. Neither process was busy.
// The worker ran nothing, and every test above it reported that as a spread
// that did not happen or a death that did not occur.
//
// The third step is not a measurement, it is the same argument `net::check_bind`
// already stands on. The progress view turned out to have the identical defect —
// its own header has the rates — and repairing it produced a second accept loop,
// a second connection reader and a second `query`. **A transport in two places
// has two chances to drift and no way to notice**, so there is one:
// [`crate::http`], one thread per connection taken at accept.
//
// **What did not move is the JSON**, and that is the seam rather than an
// oversight. `crate::http` hands a handler a request whose body is bytes,
// because the other consumer of it serves a quarter megabyte of WebAssembly to
// a browser; this protocol's bodies are JSON objects or nothing, and
// [`Incoming::of`] is the one line that says so. The coordinator's assumption
// stays in the coordinator and the progress view's generality stays out of it.
//
// The acceptance criterion for all of this is not in this file and not a unit
// test: `local::run` refuses any run in which a worker's first pull went
// unanswered for longer than **a hundred times the slowest pull that
// coordinator actually served**, floored at 50 ms so a job too short to have a
// slow pull cannot set an impossible bound. It is self-calibrating, it runs on
// every multi-node run, and it is what says a transport change did not cost
// anything.
//
// The bind, which is the one decision here with consequences
// ----------------------------------------------------------
// A coordinator **must** be reachable by other nodes, so it is exactly the
// `--allow-public` path the progress view refuses by default. That is not a
// reason to relax it: it is the reason to keep it a conscious choice. The policy
// itself lives in `net::check_bind`, shared with the progress view so the two
// cannot drift, and the address that is *published* is separate from the address
// that is *bound* — see `net::advertised_addr` for why a cluster with a
// management and a fabric network makes that a real distinction rather than a
// tidiness.
//
// The token
// ---------
// A coordinator reachable from the network can be read and driven by anyone
// who reaches it — take tasks, report completions, abort the job with `/lost`,
// submit jobs — so off loopback it **requires a job token** on every request,
// the scheme `blockflow_cluster::auth` defines for both coordinators:
// `Authorization: Bearer <token>`, compared in constant time, checked on the
// request's head before its body is read. `Options::token` names it; left
// `None` on a non-loopback bind, a random one is made. It reaches workers the
// way the task coordinator's does: in the rendezvous record (the file and
// object backends write it 0600) or in `BLOCKFLOW_CLUSTER_TOKEN`, which the
// local runner sets for the processes it starts.
//
// On loopback a token is required only when one is given. That keeps every
// loopback workflow that predates it — a persistent coordinator on a laptop,
// `--coordinator 127.0.0.1:PORT`, the in-process tests — working with nothing
// to configure, on the bind policy's own argument (`net::check_bind`): reaching
// a loopback socket already means being on this machine. The local runner sets
// one anyway, so the authenticated path is the one its runs exercise.
//
// Threads
// -------
// One per connection plus one accepting — [`crate::http`]'s, not this file's —
// and the number is not interesting: a request is a claim-table update or a
// `Vec::push` under one lock, and the whole cluster generates under one handout
// per second plus a few events per second. What matters is that no handler ever
// waits on anything except that lock — in particular, no handler asks a worker
// anything — and that no connection waits to be *read*, which is the property a
// pool cost us.

use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;

use serde_json::{json, Value};

use blockflow_cluster::auth::{authorized, check_token, random_token};

use crate::error::{Error, Result};
use crate::http::{param, query, Request, Response, ServeOptions};
use crate::net::{advertised_addr, check_bind};

use super::coordinator::Coordinator;
use super::protocol::{path, PROTOCOL_VERSION};
use super::spec::{check_job_shape, decompose, JobSpec};
use super::wire::{decomposition_from_json, text_or};

/// Not a registered number. One above the progress view's, so a node running
/// both does not need either to be moved.
pub const DEFAULT_PORT: u16 = 8732;

#[derive(Debug, Clone)]
pub struct Options {
    pub bind: SocketAddr,
    /// Permit a non-loopback bind. A coordinator serving other nodes needs it;
    /// see `net::check_bind` before setting it.
    pub allow_public: bool,
    /// What to publish to the rendezvous, when it differs from what was bound.
    pub advertise: Option<String>,
    /// The job token every request must carry. `None`: a random one on a
    /// non-loopback bind, none on loopback. See the module header.
    pub token: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            bind: SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT)),
            allow_public: false,
            advertise: None,
            token: None,
        }
    }
}

/// A running coordinator. Dropping it stops it.
///
/// A thin name over [`crate::http::Server`], kept because a caller of this
/// module holds a *coordinator* and because the address it publishes is not
/// always the address it bound — see [`Self::advertised`].
pub struct ServerHandle {
    server: crate::http::Server,
    advertised: SocketAddr,
    token: Option<String>,
}

impl ServerHandle {
    /// What was actually bound. Differs from `Options::bind` when the port was 0.
    pub fn bound(&self) -> SocketAddr {
        self.server.bound()
    }

    /// What to write to a rendezvous — the address another node should use.
    pub fn advertised(&self) -> SocketAddr {
        self.advertised
    }

    /// The job token every request must carry, if this coordinator requires
    /// one. A secret: publish it with the rendezvous record
    /// (`Record::with_token`) or hand it to workers in `BLOCKFLOW_CLUSTER_TOKEN`.
    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    /// Stop, and wait for every connection thread.
    ///
    /// The accept loop blocks on `accept` on purpose, so nothing short of a
    /// connection returns it; [`crate::http::Server`] wakes it by dialling the
    /// port it bound, which is the one thing guaranteed to be listening. That
    /// is the same repair this file used to carry itself, and
    /// `a_coordinator_stops_without_waiting_for_a_connection` below still says
    /// it works from this side.
    pub fn shutdown(self) {
        self.server.shutdown();
    }
}

pub fn serve(coordinator: Arc<Coordinator>, options: Options) -> Result<ServerHandle> {
    check_bind(&options.bind, options.allow_public)?;
    let listener = TcpListener::bind(options.bind).map_err(|err| {
        Error::backend(format!(
            "could not listen on {}: {err}. If the port is in use, pass a different one, \
             or 0 to let the system choose — a rendezvous publishes whatever was bound, \
             which is why an operating-system port is safe here.",
            options.bind
        ))
    })?;
    let bound = listener.local_addr().unwrap_or(options.bind);
    let advertised = advertised_addr(bound, options.advertise.as_deref())?;
    let token = required_token(bound, options.token)?;
    if !bound.ip().is_loopback() {
        eprintln!(
            "note: the coordinator is serving on {bound} and advertising {advertised}, \
             which is reachable from the network. Every request must carry this job's \
             token; workers find it in the rendezvous record or in BLOCKFLOW_CLUSTER_TOKEN."
        );
    }
    let gate = token.clone().map(|token| {
        Arc::new(move |request: &Request| {
            (!authorized(request, &token)).then(|| {
                Response::text(
                    401,
                    "application/json; charset=utf-8",
                    &json!({"error": format!(
                        "missing or wrong job token: this coordinator requires \
                         `Authorization: Bearer <token>` (protocol {PROTOCOL_VERSION}); \
                         workers take it from the rendezvous record or \
                         BLOCKFLOW_CLUSTER_TOKEN"
                    )})
                    .to_string(),
                )
            })
        }) as Arc<crate::http::Gate>
    });
    let serving = ServeOptions {
        gate,
        ..ServeOptions::default()
    };
    let server = crate::http::serve_with(listener, serving, move |request| {
        let incoming = Incoming::of(request);
        let (status, body) = handle(&incoming, coordinator.as_ref());
        // Every reply this protocol makes is a JSON body with a length, which
        // is what `distributed::client` refuses to read anything else in place
        // of. Nothing else is set: there is no cache to defeat here, because a
        // coordinator is asked nothing twice.
        Response::text(status, "application/json; charset=utf-8", &body.to_string())
    })?;
    Ok(ServerHandle {
        server,
        advertised,
        token,
    })
}

/// The token a coordinator bound at `bound` requires: `given`; else, off
/// loopback, a random one; else none. See the module header.
fn required_token(bound: SocketAddr, given: Option<String>) -> Result<Option<String>> {
    match given {
        Some(token) => {
            check_token(&token)?;
            Ok(Some(token))
        }
        None if !bound.ip().is_loopback() => Ok(Some(random_token()?)),
        None => Ok(None),
    }
}

/// One request, as this coordinator needs it: where it was sent and what it
/// carried.
///
/// **The one place this protocol's JSON assumption lives.** [`crate::http`]
/// hands a handler a body of *bytes*, because its other consumer serves a
/// quarter megabyte of WebAssembly to a browser and a shared transport that
/// parsed every body as JSON could not. Here every body is a JSON object or
/// nothing, so it is parsed once at the edge and every route below reads a
/// [`Value`].
struct Incoming {
    url: String,
    body: Value,
}

impl Incoming {
    /// A body that is not JSON becomes `Null` rather than an error, which is
    /// what a `GET` with no body has always produced and what every route below
    /// already handles: they ask the body for named fields and refuse by name
    /// when one is missing, which is a better message than "that was not JSON".
    fn of(request: &Request) -> Self {
        let body = request.body();
        Self {
            url: request.url().to_string(),
            body: if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(body).unwrap_or(Value::Null)
            },
        }
    }
}

/// The `job` a request means: from the body, or from the query string, or
/// absent — in which case the coordinator resolves the only job there is, which
/// is the per-run shape.
fn job_of(body: &Value, pairs: &[(String, String)]) -> Option<String> {
    body.get("job")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| param(pairs, "job"))
        .filter(|name| !name.is_empty())
}

/// Route one request and produce its status and body.
fn handle(request: &Incoming, coordinator: &Coordinator) -> (u16, Value) {
    let arrived = std::time::Instant::now();
    let url = &request.url;
    let route = url.split('?').next().unwrap_or("/").to_string();
    let pairs = query(url);
    let body = request.body.clone();
    let job = job_of(&body, &pairs);

    let outcome: Result<Value> = match route.as_str() {
        path::JOIN => {
            let hint = body
                .get("worker")
                .and_then(Value::as_str)
                .map(str::to_string);
            coordinator
                .join(job.as_deref(), hint.as_deref())
                .map(|joined| joined.to_json())
        }
        path::PULL => {
            let worker = text_or(&body, "worker", "");
            match coordinator.status(job.as_deref()) {
                Err(error) => Err(error),
                Ok(status) => coordinator
                    .pull(&status.job, &worker)
                    .map(|handout| handout.to_json()),
            }
        }
        path::REPORT => match (job.as_deref(), body.get("event")) {
            (_, None) => Err(Error::invalid("a report carries an \"event\"".to_string())),
            (named, Some(event)) => {
                let worker = text_or(&body, "worker", "");
                let seq = body.get("seq").and_then(Value::as_u64);
                coordinator
                    .status(named)
                    .and_then(|status| coordinator.report(&status.job, &worker, seq, event))
                    // `accepted` is false for an event this coordinator had
                    // already taken, which is how a sender's count of what it
                    // sent stays equal to the merged stream's length across a
                    // retry. See `Job::reported`.
                    .map(|accepted| json!({"ok": true, "accepted": accepted}))
            }
        },
        path::COMPLETED => task_of(&body).and_then(|task| {
            let worker = text_or(&body, "worker", "");
            let attempt = attempt_of(&body);
            // `pull` makes the completion a pull as well, answered under the
            // same lock: see `path::COMPLETED` and the worker's executor loop.
            let pull = body.get("pull").and_then(Value::as_bool).unwrap_or(false);
            coordinator.status(job.as_deref()).and_then(|status| {
                if pull {
                    coordinator
                        .completed_and_pull(&status.job, &worker, task, attempt)
                        .map(|(accepted, status, next)| {
                            let mut reply = status.to_json();
                            reply["accepted"] = json!(accepted);
                            reply["next"] = next.to_json();
                            reply
                        })
                } else {
                    coordinator
                        .completed(&status.job, &worker, task, attempt)
                        .map(|(accepted, status)| {
                            let mut reply = status.to_json();
                            reply["accepted"] = json!(accepted);
                            reply
                        })
                }
            })
        }),
        path::FAILED => task_of(&body).and_then(|task| {
            let worker = text_or(&body, "worker", "");
            let why = text_or(&body, "why", "unspecified");
            coordinator
                .status(job.as_deref())
                .and_then(|status| {
                    coordinator.failed(&status.job, &worker, task, attempt_of(&body), &why)
                })
                .map(|accepted| json!({"ok": true, "accepted": accepted}))
        }),
        // A worker is gone. The coordinator cannot see this — it has no signal
        // for a process it did not start, and the only alternative would be to
        // infer it from silence, which is a timeout, which is the mechanism
        // this design removed. So the party that *did* start the worker says
        // so: `local::run` here, a batch script or an orchestrator on a
        // cluster. See `coordinator::Job::worker_lost`.
        path::LOST => {
            let worker = text_or(&body, "worker", "");
            let why = text_or(&body, "why", "unspecified");
            if worker.is_empty() {
                Err(Error::invalid(
                    "a loss names the worker that was lost; the message it produces is \
                     no use without it"
                        .to_string(),
                ))
            } else {
                coordinator
                    .worker_lost(job.as_deref(), &worker, &why)
                    .map(|aborted| {
                        json!({
                            "aborted": true,
                            "worker": aborted.worker,
                            "why": aborted.why,
                            "message": aborted.message(),
                            "held": aborted.held.iter().map(|claim| json!({
                                "task": claim.task,
                                "phase": claim.phase,
                                "index": claim.index,
                                "held_ms": claim.held.as_millis() as u64,
                            })).collect::<Vec<_>>(),
                        })
                    })
            }
        }
        path::STATUS => coordinator
            .status(job.as_deref())
            .map(|status| status.to_json()),
        path::JOBS => Ok(json!({
            "protocol": PROTOCOL_VERSION,
            "jobs": coordinator.job_ids(),
            "exit_when_done": coordinator.exit_when_done(),
            "all_finished": coordinator.all_finished(),
        })),
        path::SUBMIT => submit(coordinator, &body),
        path::LOG => coordinator
            .status(job.as_deref())
            .and_then(|status| coordinator.inspect(&status.job, |job| job.status().to_json())),
        _ => Err(Error::invalid(format!(
            "{route:?} is not an endpoint. This is a coordinator, not a progress view: \
             {}, {}, {}, {}, {}, {}, {}, {}, {}.",
            path::JOIN,
            path::PULL,
            path::REPORT,
            path::COMPLETED,
            path::FAILED,
            path::LOST,
            path::STATUS,
            path::SUBMIT,
            path::JOBS
        ))),
    };

    // Timed before the response is written, so what is measured is what this
    // process did rather than what the socket did with it. See
    // `coordinator::Serving`.
    coordinator.served(&route, arrived.elapsed());
    match outcome {
        Ok(value) => (200, value),
        Err(error) => (400, json!({"error": error.to_string()})),
    }
}

/// The task a completion or a failure names. Required: a message without one
/// used to mean task 0, which let a malformed (or hostile) report complete a
/// task nobody ran.
fn task_of(body: &Value) -> Result<usize> {
    body.get("task")
        .and_then(Value::as_u64)
        .and_then(|task| usize::try_from(task).ok())
        .ok_or_else(|| {
            Error::invalid(
                "a completion or failure names its task as a number in \"task\"".to_string(),
            )
        })
}

/// The attempt a completion or failure is for, when the worker says (protocol
/// 3 workers always do).
fn attempt_of(body: &Value) -> Option<u32> {
    body.get("attempt")
        .and_then(Value::as_u64)
        .map(|attempt| u32::try_from(attempt).unwrap_or(u32::MAX))
}

/// Submit a job. The persistent coordinator's entry point, and the same call the
/// per-run one makes to itself once at startup.
fn submit(coordinator: &Coordinator, body: &Value) -> Result<Value> {
    let spec = JobSpec::from_json(body)?;
    // Bounded before anything is derived from it: a decomposition is built
    // from these numbers, and a hostile or mistaken shape would otherwise be
    // an allocation the size of whatever it claimed.
    check_job_shape(&spec)?;
    let decomposition = match body.get("decomposition") {
        Some(value) => decomposition_from_json(value)?,
        None => decompose(&spec, 1)?,
    };
    let id = coordinator.submit(spec, decomposition)?;
    let status = coordinator.status(Some(&id))?;
    Ok(status.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    use super::super::client::Client;

    /// **Every connection is read, however many arrive at once.**
    ///
    /// The property [`crate::http`] exists for, asserted here through *this*
    /// coordinator's own client and handler rather than inferred from a job
    /// finishing — which is a different claim from the transport being correct,
    /// and the one a worker depends on. Sixteen connections are opened together
    /// and *held*, which is what every client here does, and each one then has
    /// to be answered. Under a dispatch that hands connections to a fixed pool
    /// of threads and lets a task occupy its thread for the life of the
    /// connection, the ones past the pool size are never read at all; that is
    /// not a hypothetical, it is what `tiny_http` did here and what the header
    /// describes.
    ///
    /// The premise is asserted too: the connections are all still open when the
    /// last answer arrives, so this measured sixteen concurrent connections and
    /// not sixteen consecutive ones.
    #[test]
    fn every_connection_is_answered_even_when_they_all_arrive_at_once() {
        const CONNECTIONS: usize = 16;
        let coordinator = Arc::new(Coordinator::new(false));
        let handle = serve(
            coordinator,
            Options {
                bind: "127.0.0.1:0".parse().expect("a loopback address"),
                ..Default::default()
            },
        )
        .expect("a coordinator on loopback");
        let addr = handle.bound();

        let (done, answered) = mpsc::channel();
        let (release, go) = mpsc::channel::<()>();
        let go = Arc::new(std::sync::Mutex::new(go));
        let mut threads = Vec::new();
        for which in 0..CONNECTIONS {
            let done = done.clone();
            let go = go.clone();
            threads.push(std::thread::spawn(move || {
                let mut client = Client::new(addr);
                // The first request opens the connection.
                let first = client.get(path::JOBS).is_ok();
                done.send((which, first)).ok();
                // Hold it open until every peer has been answered, then use it
                // again: a connection that was read once must stay readable.
                let _ = go.lock().map(|go| go.recv_timeout(Duration::from_secs(10)));
                client.get(path::JOBS).is_ok()
            }));
        }
        drop(done);

        let mut answers = Vec::new();
        for _ in 0..CONNECTIONS {
            let answer = answered
                .recv_timeout(Duration::from_secs(10))
                .expect("every connection opened at once must be answered, not queued");
            answers.push(answer);
        }
        assert_eq!(answers.len(), CONNECTIONS);
        assert!(
            answers.iter().all(|(_, ok)| *ok),
            "some connection was answered with an error: {answers:?}"
        );
        // Every one of them was still open at this point, which is what makes
        // the count above a count of *concurrent* connections.
        for _ in 0..CONNECTIONS {
            release.send(()).ok();
        }
        for thread in threads {
            assert!(
                thread.join().expect("a client thread"),
                "a connection that had been served once stopped being readable"
            );
        }
        handle.shutdown();
    }

    /// Shutting down does not depend on a connection arriving, and does not
    /// leave the accept thread behind.
    ///
    /// The accept loop blocks on `accept` on purpose — a poll interval there is
    /// the delay before a connection is served, and the first version of this
    /// file proved that by reproducing the very stall it was written to remove.
    /// So `shutdown` has to wake it, and this is what says it still does now
    /// that the waking is [`crate::http::Server`]'s and not this file's.
    #[test]
    fn a_coordinator_stops_without_waiting_for_a_connection() {
        let coordinator = Arc::new(Coordinator::new(false));
        let handle = serve(
            coordinator,
            Options {
                bind: "127.0.0.1:0".parse().expect("a loopback address"),
                ..Default::default()
            },
        )
        .expect("a coordinator on loopback");
        let started = std::time::Instant::now();
        handle.shutdown();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "shutting down took {:?}, which means it waited for something",
            started.elapsed()
        );
    }

    fn on_loopback(token: Option<&str>) -> (Arc<Coordinator>, ServerHandle) {
        let coordinator = Arc::new(Coordinator::new(false));
        let handle = serve(
            coordinator.clone(),
            Options {
                bind: "127.0.0.1:0".parse().expect("a loopback address"),
                token: token.map(str::to_string),
                ..Default::default()
            },
        )
        .expect("a coordinator on loopback");
        (coordinator, handle)
    }

    /// With a token, every route refuses a request that does not carry it —
    /// reading, taking work, reporting, aborting the job and submitting one —
    /// and the coordinator's state is untouched by the attempts.
    #[test]
    fn a_coordinator_with_a_token_refuses_requests_without_it() {
        let (coordinator, handle) = on_loopback(Some("sesame"));
        assert_eq!(handle.token(), Some("sesame"));
        let (spec, decomposition) =
            super::super::spec::probe_job(4, 1, super::super::spec::ChainSpec::identity());
        coordinator.submit(spec, decomposition).unwrap();
        let addr = handle.bound();
        for token in [None, Some("wrong".to_string()), Some("sesame2".to_string())] {
            let mut intruder = Client::new(addr).with_token(token);
            for (method, route, body) in [
                ("GET", path::JOBS, json!(null)),
                ("POST", path::JOIN, json!({"worker": "x"})),
                ("POST", path::PULL, json!({"worker": "x"})),
                ("POST", path::COMPLETED, json!({"worker": "x", "task": 0})),
                ("POST", path::LOST, json!({"worker": "x", "why": "forged"})),
                ("POST", path::SUBMIT, json!({})),
            ] {
                let outcome = if method == "GET" {
                    intruder.get(route)
                } else {
                    intruder.post(route, &body)
                };
                let error = outcome.expect_err("an unauthenticated request was answered");
                assert_eq!(intruder.last_status(), Some(401), "{route}: {error}");
            }
        }
        let status = coordinator.status(None).unwrap();
        assert_eq!((status.workers, status.claimed, status.done), (0, 0, 0));
        assert!(coordinator.aborted().is_none());

        let mut member = Client::new(addr).with_token(Some("sesame".to_string()));
        member.get(path::JOBS).expect("the token opens every route");
        handle.shutdown();
    }

    /// Which token a coordinator requires: the one it was given; else, off
    /// loopback, a random one; on loopback, none — so loopback workflows that
    /// predate the token run unchanged.
    #[test]
    fn a_coordinator_off_loopback_always_has_a_token() {
        let public: SocketAddr = "10.0.0.4:8732".parse().unwrap();
        let local: SocketAddr = "127.0.0.1:8732".parse().unwrap();
        let made = required_token(public, None).unwrap().expect("a token");
        assert_eq!(made.len(), 64);
        assert_ne!(Some(made), required_token(public, None).unwrap());
        assert_eq!(required_token(local, None).unwrap(), None);
        assert_eq!(
            required_token(local, Some("given".to_string())).unwrap(),
            Some("given".to_string())
        );
        assert!(required_token(public, Some(String::new())).is_err());
    }

    /// A completion that names no task used to complete task 0.
    #[test]
    fn a_completion_without_a_task_is_refused() {
        let (coordinator, handle) = on_loopback(None);
        let (spec, decomposition) =
            super::super::spec::probe_job(4, 1, super::super::spec::ChainSpec::identity());
        coordinator.submit(spec, decomposition).unwrap();
        let mut client = Client::new(handle.bound());
        let joined = client.post(path::JOIN, &json!({"worker": "w"})).unwrap();
        assert_eq!(joined["worker"], "w");
        client.post(path::PULL, &json!({"worker": "w"})).unwrap();
        for route in [path::COMPLETED, path::FAILED] {
            let error = client
                .post(route, &json!({"worker": "w"}))
                .expect_err("a report without a task was taken");
            assert_eq!(client.last_status(), Some(400), "{error}");
            assert!(error.to_string().contains("\"task\""), "{error}");
        }
        let status = coordinator.status(None).unwrap();
        assert_eq!((status.done, status.claimed), (0, 1));
        handle.shutdown();
    }

    /// A stale holder's completion is answered — the worker carries on — but
    /// not believed.
    #[test]
    fn a_completion_from_a_non_holder_is_answered_but_not_taken() {
        let (coordinator, handle) = on_loopback(None);
        let (spec, decomposition) =
            super::super::spec::probe_job(4, 1, super::super::spec::ChainSpec::identity());
        coordinator.submit(spec, decomposition).unwrap();
        let mut holder = Client::new(handle.bound());
        let mut other = Client::new(handle.bound());
        holder
            .post(path::JOIN, &json!({"worker": "holder"}))
            .unwrap();
        other.post(path::JOIN, &json!({"worker": "other"})).unwrap();
        let handed = holder
            .post(path::PULL, &json!({"worker": "holder"}))
            .unwrap();
        let task = handed["task"]["task"].as_u64().expect("a task") as usize;
        let reply = other
            .post(
                path::COMPLETED,
                &json!({"worker": "other", "task": task, "attempt": 1, "pull": true}),
            )
            .unwrap();
        assert_eq!(reply["accepted"], false);
        assert!(reply.get("next").is_some());
        assert_eq!(coordinator.status(None).unwrap().done, 0);
        let reply = holder
            .post(
                path::COMPLETED,
                &json!({"worker": "holder", "task": task, "attempt": 1}),
            )
            .unwrap();
        assert_eq!(reply["accepted"], true);
        assert_eq!(coordinator.status(None).unwrap().done, 1);
        handle.shutdown();
    }

    /// A submitted job is bounded before its geometry is derived.
    #[test]
    fn a_job_of_absurd_shape_is_refused() {
        let (coordinator, handle) = on_loopback(None);
        let (spec, decomposition) =
            super::super::spec::probe_job(4, 1, super::super::spec::ChainSpec::identity());
        let mut document = spec.to_json(&decomposition).unwrap();
        let mut client = Client::new(handle.bound());
        // Billions of one-voxel blocks, claimed by a few bytes of JSON.
        document["decomposition"]["volume"] = json!([1 << 20, 1 << 20, 1 << 20]);
        document["decomposition"]["phases"][0]["volume"] = json!([1 << 20, 1 << 20, 1 << 20]);
        document["decomposition"]["phases"][0]["block"] = json!([1, 1, 1]);
        document["decomposition"]
            .as_object_mut()
            .unwrap()
            .remove("fingerprint");
        let started = std::time::Instant::now();
        let error = client.post(path::SUBMIT, &document).unwrap_err();
        assert!(error.to_string().contains("tasks"), "{error}");
        assert!(started.elapsed() < Duration::from_secs(5));
        // And a shape with no decomposition at all.
        let mut document = spec.to_json(&decomposition).unwrap();
        document.as_object_mut().unwrap().remove("decomposition");
        document["workflow"]["shape"] = json!([1usize << 30, 8, 8]);
        let error = client.post(path::SUBMIT, &document).unwrap_err();
        assert!(error.to_string().contains("shape"), "{error}");
        assert!(coordinator.job_ids().is_empty());
        handle.shutdown();
    }
}
