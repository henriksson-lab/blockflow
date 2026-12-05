// SPDX-License-Identifier: MIT
//
// The opaque-task coordinator, end to end over real sockets: worker threads in
// this process, and worker processes through the local harness.

use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

use blockflow_cluster::client::Client;
use blockflow_cluster::local::spawn_workers;
use blockflow_cluster::tasks::{path, Submitted};
use blockflow_cluster::{
    run_worker, ServerConfig, TaskEnvelope, TaskEvent, TaskServer, WorkerConfig,
    TASK_PROTOCOL_VERSION,
};
use serde_json::{json, Value};

fn server(lease_ms: Option<u64>) -> TaskServer {
    TaskServer::start(ServerConfig {
        lease: lease_ms.map(Duration::from_millis),
        wait: Duration::from_millis(10),
        ..ServerConfig::default()
    })
    .unwrap()
}

fn worker_thread(
    addr: std::net::SocketAddr,
    id: &str,
    max_tasks: Option<usize>,
    sleep_ms: u64,
) -> std::thread::JoinHandle<blockflow_cluster::WorkerSummary> {
    let mut config = WorkerConfig::new(addr);
    config.id = Some(id.to_string());
    config.max_tasks = max_tasks;
    std::thread::spawn(move || {
        run_worker(config, |task| {
            std::thread::sleep(Duration::from_millis(sleep_ms));
            let x = task.payload["x"].as_i64().ok_or("no x")?;
            Ok(json!({"y": 2 * x}))
        })
        .unwrap()
    })
}

/// Collect events until `n` tasks are completed or `timeout`.
fn collect(
    server: &TaskServer,
    n: usize,
    timeout: Duration,
) -> (BTreeMap<String, Value>, Vec<TaskEvent>) {
    let deadline = Instant::now() + timeout;
    let mut done = BTreeMap::new();
    let mut all = Vec::new();
    while done.len() < n && Instant::now() < deadline {
        if let Some(event) = server.next_event(Duration::from_millis(20)) {
            if let TaskEvent::Completed { id, result, .. } = &event {
                done.insert(id.clone(), result.clone());
            }
            all.push(event);
        }
    }
    (done, all)
}

#[test]
fn several_workers_drain_an_open_queue() {
    let server = server(Some(5_000));
    for i in 0..40 {
        server.submit(TaskEnvelope::new(format!("t{i}"), json!({"x": i})).with_cost(0.1));
    }
    let workers: Vec<_> = (0..3)
        .map(|w| worker_thread(server.addr(), &format!("w{w}"), None, 2))
        .collect();
    let (done, _) = collect(&server, 40, Duration::from_secs(30));
    server.close();
    let summaries: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
    assert_eq!(done.len(), 40);
    for i in 0..40 {
        assert_eq!(done[&format!("t{i}")], json!({"y": 2 * i}));
    }
    assert_eq!(summaries.iter().map(|s| s.completed).sum::<usize>(), 40);
    assert!(
        summaries.iter().all(|s| s.reason == "finished"),
        "{summaries:?}"
    );
    let stats = server.stats();
    assert_eq!(
        (stats.done, stats.pending, stats.leased, stats.reissued),
        (40, 0, 0, 0)
    );
    assert!((stats.cost_done - 4.0).abs() < 1e-9);
    assert!(server.is_finished());
}

#[test]
fn the_owner_adds_tasks_as_results_arrive() {
    // A chain: each result spawns the next task, which is what a search does.
    let server = server(Some(5_000));
    server.submit(TaskEnvelope::new("n0", json!({"x": 0})));
    let worker = worker_thread(server.addr(), "w", None, 0);
    let mut seen = 0;
    let deadline = Instant::now() + Duration::from_secs(30);
    while seen < 10 && Instant::now() < deadline {
        if let Some(TaskEvent::Completed { id, .. }) = server.next_event(Duration::from_millis(20))
        {
            seen += 1;
            let next: usize = id[1..].parse::<usize>().unwrap() + 1;
            if next < 10 {
                server.submit(TaskEnvelope::new(format!("n{next}"), json!({"x": next})));
            }
        }
    }
    server.close();
    assert_eq!(worker.join().unwrap().completed, 10);
}

#[test]
fn an_id_is_queued_once_and_done_once() {
    let server = server(Some(5_000));
    assert_eq!(
        server.submit(TaskEnvelope::new("a", json!({"x": 1}))),
        Submitted::Queued
    );
    assert_eq!(
        server.submit(TaskEnvelope::new("a", json!({"x": 1}))),
        Submitted::AlreadyQueued
    );
    let worker = worker_thread(server.addr(), "w", None, 0);
    let (done, _) = collect(&server, 1, Duration::from_secs(10));
    assert_eq!(done.len(), 1);
    assert_eq!(
        server.submit(TaskEnvelope::new("a", json!({"x": 1}))),
        Submitted::AlreadyDone
    );
    server.close();
    worker.join().unwrap();
    assert_eq!(server.stats().submitted, 1);
}

#[test]
fn a_silent_holder_loses_its_lease_and_the_task_is_reissued() {
    let server = server(Some(300));
    server.submit(TaskEnvelope::new("only", json!({"x": 21})));
    // A worker that takes the task and is never heard from again.
    let mut ghost = Client::new(server.addr());
    ghost
        .post(
            path::JOIN,
            &json!({"protocol": TASK_PROTOCOL_VERSION, "worker": {"id": "ghost"}}),
        )
        .unwrap();
    let reply = ghost
        .post(path::PULL, &json!({"worker": "ghost", "want": 1}))
        .unwrap();
    assert_eq!(reply["state"], "tasks");
    assert_eq!(reply["tasks"][0]["attempt"], 1);
    let worker = worker_thread(server.addr(), "live", None, 0);
    let (done, events) = collect(&server, 1, Duration::from_secs(10));
    server.close();
    worker.join().unwrap();
    assert_eq!(done["only"], json!({"y": 42}));
    assert!(events.iter().any(|e| matches!(e,
        TaskEvent::Reissued { id, worker, reason } if id == "only" && worker == "ghost" && reason == "lease expired")));
    assert!(events
        .iter()
        .any(|e| matches!(e, TaskEvent::Completed { attempt: 2, worker, .. } if worker == "live")));
    assert_eq!(server.stats().reissued, 1);
    // The ghost's late result is a counted duplicate, not a second completion.
    ghost
        .post(
            path::PULL,
            &json!({"worker": "ghost", "want": 0,
            "completed": [{"id": "only", "attempt": 1, "result": {"y": 0}}]}),
        )
        .unwrap();
    assert_eq!(server.stats().duplicates, 1);
    assert_eq!(server.stats().done, 1);
}

#[test]
fn a_slow_task_on_a_live_worker_keeps_its_lease() {
    // Lease 200 ms, task 700 ms, one task in hand and one prefetched: the
    // heartbeat renews both, so nothing is reissued.
    let server = server(Some(200));
    for i in 0..3 {
        server.submit(TaskEnvelope::new(format!("s{i}"), json!({"x": i})));
    }
    let worker = worker_thread(server.addr(), "slow", None, 700);
    let (done, _) = collect(&server, 3, Duration::from_secs(20));
    server.close();
    worker.join().unwrap();
    assert_eq!(done.len(), 3);
    assert_eq!(server.stats().reissued, 0);
}

#[test]
fn a_worker_holds_one_task_ahead() {
    let server = server(Some(5_000));
    for i in 0..4 {
        server.submit(TaskEnvelope::new(format!("p{i}"), json!({"x": i})));
    }
    let worker = worker_thread(server.addr(), "ahead", None, 400);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut max_leased = 0;
    while Instant::now() < deadline && server.stats().done < 4 {
        max_leased = max_leased.max(server.stats().leased);
        std::thread::sleep(Duration::from_millis(20));
    }
    server.close();
    worker.join().unwrap();
    // One running plus one prefetched while it runs.
    assert_eq!(max_leased, 2);
}

#[test]
fn a_worker_joins_late_and_another_leaves_early() {
    let server = server(Some(5_000));
    for i in 0..12 {
        server.submit(TaskEnvelope::new(format!("l{i}"), json!({"x": i})));
    }
    let early = worker_thread(server.addr(), "early", Some(3), 5);
    let early = early.join().unwrap();
    assert_eq!((early.completed, early.reason.as_str()), (3, "max_tasks"));
    assert_eq!(server.stats().workers_live, 0);
    let late = worker_thread(server.addr(), "late", None, 1);
    let (_, _) = collect(&server, 9, Duration::from_secs(20));
    server.close();
    assert_eq!(late.join().unwrap().completed, 9);
    let stats = server.stats();
    assert_eq!(
        (stats.done, stats.workers_joined, stats.workers_left),
        (12, 2, 2)
    );
}

#[test]
fn priority_first_then_locality_then_submission_order() {
    let server = server(Some(5_000));
    server.submit(TaskEnvelope::new("low", json!({"x": 0})).with_priority(0.0));
    server.submit(
        TaskEnvelope::new("hiB", json!({"x": 1}))
            .with_priority(5.0)
            .with_locality("B"),
    );
    server.submit(
        TaskEnvelope::new("hiA", json!({"x": 2}))
            .with_priority(5.0)
            .with_locality("A"),
    );
    server.submit(
        TaskEnvelope::new("hiB2", json!({"x": 3}))
            .with_priority(5.0)
            .with_locality("B"),
    );
    let mut c = Client::new(server.addr());
    c.post(
        path::JOIN,
        &json!({"protocol": TASK_PROTOCOL_VERSION, "worker": {"id": "c"}}),
    )
    .unwrap();
    let mut order = Vec::new();
    let mut held: Vec<String> = Vec::new();
    for _ in 0..4 {
        let reply = c
            .post(path::PULL, &json!({"worker": "c", "want": 1, "held": held}))
            .unwrap();
        let id = reply["tasks"][0]["id"].as_str().unwrap().to_string();
        held.push(id.clone());
        order.push(id);
    }
    // hiB first by submission order; then hiB2 (same locality as the last) before hiA.
    assert_eq!(order, ["hiB", "hiB2", "hiA", "low"]);
}

#[test]
fn failures_are_retried_then_final() {
    let server = TaskServer::start(ServerConfig {
        max_attempts: 2,
        wait: Duration::from_millis(10),
        ..ServerConfig::default()
    })
    .unwrap();
    server.submit(TaskEnvelope::new("flaky", json!({"x": 1})));
    server.submit(TaskEnvelope::new("bad", json!({"x": 2})));
    let mut config = WorkerConfig::new(server.addr());
    config.id = Some("f".to_string());
    let worker = std::thread::spawn(move || {
        run_worker(config, |task| match (task.id.as_str(), task.attempt) {
            ("flaky", 1) => Err("transient".to_string()),
            ("bad", _) => Err("always".to_string()),
            _ => Ok(json!("ok")),
        })
        .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut finals = HashSet::new();
    let mut completed = HashSet::new();
    while Instant::now() < deadline && finals.len() + completed.len() < 2 {
        match server.next_event(Duration::from_millis(20)) {
            Some(TaskEvent::Failed {
                id, final_: true, ..
            }) => {
                finals.insert(id);
            }
            Some(TaskEvent::Completed { id, .. }) => {
                completed.insert(id);
            }
            _ => {}
        }
    }
    server.close();
    worker.join().unwrap();
    assert!(completed.contains("flaky") && finals.contains("bad"));
    let stats = server.stats();
    assert_eq!((stats.done, stats.failed, stats.retried), (1, 1, 2));
}

#[test]
fn a_worker_of_another_protocol_is_refused() {
    let server = server(Some(5_000));
    let mut c = Client::new(server.addr());
    let err = c
        .post(
            path::JOIN,
            &json!({"protocol": TASK_PROTOCOL_VERSION + 1, "worker": {"id": "x"}}),
        )
        .unwrap_err();
    assert!(err.to_string().contains("task protocol"), "{err}");
}

#[test]
fn worker_processes_survive_one_being_killed() {
    let server = server(Some(2_000));
    for i in 0..12 {
        server.submit(TaskEnvelope::new(
            format!("m{i}"),
            json!({"x": i, "sleep_ms": 150}),
        ));
    }
    let program = std::path::PathBuf::from(env!("CARGO_BIN_EXE_blockflow-cluster-echo-worker"));
    let mut workers = spawn_workers(&program, &[], 2, server.addr(), &[], None).unwrap();
    // Kill worker 0 once it has done something; the harness relays the exit.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut killed = false;
    let mut done = BTreeMap::new();
    let mut lost_reissue = 0;
    while done.len() < 12 && Instant::now() < deadline {
        if let Some(event) = server.next_event(Duration::from_millis(20)) {
            match event {
                TaskEvent::Completed { id, result, .. } => {
                    done.insert(id, result);
                }
                TaskEvent::WorkerLeft { reissued, .. } => lost_reissue += reissued.len(),
                _ => {}
            }
        }
        if !killed && done.len() >= 2 {
            workers.kill(0).unwrap();
            killed = true;
        }
        workers.reap(Some(&server));
    }
    server.close();
    workers.wait_all();
    assert_eq!(done.len(), 12);
    for i in 0..12 {
        assert_eq!(done[&format!("m{i}")]["echo"]["x"], i);
    }
    assert!(killed);
    // The killed worker held its running task and one prefetched one.
    assert!(lost_reissue >= 1, "lost_reissue {lost_reissue}");
    assert!(server.stats().reissued >= 1);
}
