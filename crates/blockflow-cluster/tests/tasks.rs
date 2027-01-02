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

/// A raw client that carries the server's token, for hand-made messages.
fn client(server: &TaskServer) -> Client {
    Client::new(server.addr()).with_token(Some(server.token().to_string()))
}

fn worker_thread(
    server: &TaskServer,
    id: &str,
    max_tasks: Option<usize>,
    sleep_ms: u64,
) -> std::thread::JoinHandle<blockflow_cluster::WorkerSummary> {
    let (addr, token) = (server.addr(), server.token());
    let mut config = WorkerConfig::new(addr);
    config.id = Some(id.to_string());
    config.max_tasks = max_tasks;
    config.token = Some(token.to_string());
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
        .map(|w| worker_thread(&server, &format!("w{w}"), None, 2))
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
    let worker = worker_thread(&server, "w", None, 0);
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
    let worker = worker_thread(&server, "w", None, 0);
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
    let mut ghost = client(&server);
    ghost
        .post(
            path::JOIN,
            &json!({"protocol": TASK_PROTOCOL_VERSION, "worker": {"id": "ghost"}}),
        )
        .unwrap();
    let reply = ghost
        .post(path::PULL, &json!({"worker": "ghost", "seq": 1, "want": 1}))
        .unwrap();
    assert_eq!(reply["state"], "tasks");
    assert_eq!(reply["tasks"][0]["attempt"], 1);
    let worker = worker_thread(&server, "live", None, 0);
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
            &json!({"worker": "ghost", "seq": 2, "want": 0,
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
    let worker = worker_thread(&server, "slow", None, 700);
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
    let worker = worker_thread(&server, "ahead", None, 400);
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
    let early = worker_thread(&server, "early", Some(3), 5);
    let early = early.join().unwrap();
    assert_eq!((early.completed, early.reason.as_str()), (3, "max_tasks"));
    assert_eq!(server.stats().workers_live, 0);
    let late = worker_thread(&server, "late", None, 1);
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
    let mut c = client(&server);
    c.post(
        path::JOIN,
        &json!({"protocol": TASK_PROTOCOL_VERSION, "worker": {"id": "c"}}),
    )
    .unwrap();
    let mut order = Vec::new();
    let mut held: Vec<String> = Vec::new();
    for seq in 1..=4 {
        let reply = c
            .post(
                path::PULL,
                &json!({"worker": "c", "seq": seq, "want": 1, "held": held}),
            )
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
    config.token = Some(server.token().to_string());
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
    let mut c = client(&server);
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
    let mut workers =
        spawn_workers(&program, &[], 2, server.addr(), server.token(), &[], None).unwrap();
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

// ------------------------------------------------- protocol 2: idempotence --

fn join(c: &mut Client, id: &str) {
    c.post(
        path::JOIN,
        &json!({"protocol": TASK_PROTOCOL_VERSION, "worker": {"id": id}}),
    )
    .unwrap();
}

fn ids(reply: &Value) -> Vec<String> {
    reply["tasks"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| t["id"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn a_duplicated_pull_gets_the_same_batch() {
    let server = server(Some(5_000));
    for i in 0..6 {
        server.submit(TaskEnvelope::new(format!("d{i}"), json!({"x": i})));
    }
    let mut c = client(&server);
    join(&mut c, "dup");
    let pull = json!({"worker": "dup", "seq": 1, "want": 2});
    let first = c.post(path::PULL, &pull).unwrap();
    let again = c.post(path::PULL, &pull).unwrap();
    assert_eq!(first, again);
    assert_eq!(ids(&first).len(), 2);
    let stats = server.stats();
    assert_eq!(
        (
            stats.handed_out,
            stats.leased,
            stats.pending,
            stats.replayed
        ),
        (2, 2, 4, 1)
    );

    // A pull carrying a completion, delivered twice: applied once.
    let done_id = ids(&first)[0].clone();
    let report = json!({"worker": "dup", "seq": 2, "want": 1, "held": [ids(&first)[1]],
        "completed": [{"id": done_id, "attempt": 1, "result": {"ok": true}}]});
    let second = c.post(path::PULL, &report).unwrap();
    assert_eq!(c.post(path::PULL, &report).unwrap(), second);
    let stats = server.stats();
    assert_eq!(
        (
            stats.done,
            stats.duplicates,
            stats.handed_out,
            stats.replayed
        ),
        (1, 0, 3, 2)
    );
    let completions = server
        .drain_events()
        .into_iter()
        .filter(|e| matches!(e, TaskEvent::Completed { .. }))
        .count();
    assert_eq!(completions, 1);

    // An older sequence number is refused, and not resent by the client.
    let err = c.post(path::PULL, &pull).unwrap_err();
    assert_eq!(c.last_status(), Some(409), "{err}");
    assert_eq!(server.stats().handed_out, 3);
}

#[test]
fn a_lost_reply_and_its_retry_hand_out_one_batch() {
    use std::io::Write;
    let server = server(None); // no leases: a stranded batch would stay stranded
    for i in 0..5 {
        server.submit(TaskEnvelope::new(format!("r{i}"), json!({"x": i})));
    }
    let mut c = client(&server);
    join(&mut c, "lossy");
    // The pull goes out on its own connection, which is closed before the
    // reply is read: the coordinator acts on it and the answer is lost.
    let body = json!({"worker": "lossy", "seq": 1, "want": 2}).to_string();
    let mut raw = std::net::TcpStream::connect(server.addr()).unwrap();
    write!(
        raw,
        "POST {} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        path::PULL,
        server.token(),
        body.len(),
        body
    )
    .unwrap();
    raw.flush().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while server.stats().handed_out < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(raw);
    assert_eq!(server.stats().handed_out, 2);
    // The worker resends the same pull, and gets the batch it was given.
    let retry = c
        .post(path::PULL, &json!({"worker": "lossy", "seq": 1, "want": 2}))
        .unwrap();
    assert_eq!(ids(&retry).len(), 2);
    let stats = server.stats();
    assert_eq!(
        (
            stats.handed_out,
            stats.leased,
            stats.pending,
            stats.replayed
        ),
        (2, 2, 3, 1)
    );
    // Everything still completes, through the leases the replayed batch names.
    let completed: Vec<Value> = ids(&retry)
        .iter()
        .map(|id| json!({"id": id, "attempt": 1, "result": null}))
        .collect();
    c.post(
        path::PULL,
        &json!({"worker": "lossy", "seq": 2, "want": 0, "completed": completed}),
    )
    .unwrap();
    assert_eq!((server.stats().done, server.stats().leased), (2, 0));
}

#[test]
fn a_worker_whose_replies_are_lost_runs_every_task_once() {
    // A proxy in front of the server that drops the reply to every third
    // request on the floor (and closes that connection). The worker must
    // resend those pulls with their sequence number, and the coordinator must
    // never hand out a batch that nobody received.
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    let server = server(None);
    for i in 0..20 {
        server.submit(TaskEnvelope::new(format!("p{i}"), json!({"x": i})));
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    let upstream = server.addr();
    std::thread::spawn(move || {
        let mut n = 0usize;
        for downstream in listener.incoming() {
            let Ok(mut downstream) = downstream else {
                break;
            };
            let mut up = TcpStream::connect(upstream).unwrap();
            let mut up_reader = std::io::BufReader::new(up.try_clone().unwrap());
            // One request at a time: read a head + body, forward, read the
            // reply, forward or drop it.
            let mut down_reader = std::io::BufReader::new(downstream.try_clone().unwrap());
            while let Some(request) = read_message(&mut down_reader) {
                if up.write_all(&request).is_err() {
                    break;
                }
                let Some(reply) = read_message(&mut up_reader) else {
                    break;
                };
                n += 1;
                let is_pull = String::from_utf8_lossy(&request).contains(path::PULL);
                if is_pull && n.is_multiple_of(3) {
                    break; // the reply is lost with the connection
                }
                if downstream.write_all(&reply).is_err() {
                    break;
                }
            }
            let _ = downstream.shutdown(std::net::Shutdown::Both);
        }
    });
    fn read_message(reader: &mut impl std::io::BufRead) -> Option<Vec<u8>> {
        let mut head = Vec::new();
        let mut length = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).ok()? == 0 {
                return None;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("content-length") {
                    length = value.trim().parse().ok()?;
                }
            }
            head.extend_from_slice(line.as_bytes());
            if line == "\r\n" {
                break;
            }
        }
        let mut body = vec![0u8; length];
        std::io::Read::read_exact(reader, &mut body).ok()?;
        head.extend_from_slice(&body);
        Some(head)
    }
    let mut config = WorkerConfig::new(proxy_addr);
    config.id = Some("unlucky".to_string());
    config.token = Some(server.token().to_string());
    let runs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let worker = {
        let runs = runs.clone();
        std::thread::spawn(move || {
            run_worker(config, |task| {
                runs.lock().unwrap().push(task.id.clone());
                Ok(json!({"y": task.payload["x"]}))
            })
            .unwrap()
        })
    };
    let (done, _) = collect(&server, 20, Duration::from_secs(30));
    server.close();
    let summary = worker.join().unwrap();
    assert_eq!(done.len(), 20);
    let stats = server.stats();
    assert!(stats.replayed > 0, "{stats:?}");
    // Every task handed out once, run once, completed once.
    assert_eq!(
        (
            stats.handed_out,
            stats.reissued,
            stats.duplicates,
            stats.rejected
        ),
        (20, 0, 0, 0),
        "{stats:?}"
    );
    let mut runs = runs.lock().unwrap().clone();
    runs.sort();
    runs.dedup();
    assert_eq!((runs.len(), summary.completed), (20, 20));
}

// ------------------------------------------------ protocol 2: authentication --

#[test]
fn a_wrong_or_missing_token_is_refused() {
    let server = server(Some(5_000));
    server.submit(TaskEnvelope::new("secret", json!({"x": 1})));
    let join_body = json!({"protocol": TASK_PROTOCOL_VERSION, "worker": {"id": "intruder"}});
    for token in [
        None,
        Some("0".repeat(64)),
        Some(format!("{}x", server.token())),
    ] {
        let mut c = Client::new(server.addr()).with_token(token);
        let err = c.post(path::JOIN, &join_body).unwrap_err();
        assert_eq!(c.last_status(), Some(401), "{err}");
        assert!(err.to_string().contains("token"), "{err}");
        c.post(
            path::PULL,
            &json!({"worker": "intruder", "seq": 1, "want": 1}),
        )
        .unwrap_err();
        c.get(path::STATUS).unwrap_err();
    }
    let stats = server.stats();
    // Nine refusals, each sent once (a refusal is not retried).
    assert_eq!(
        (stats.unauthorized, stats.workers_joined, stats.handed_out),
        (9, 0, 0)
    );

    // A worker with the wrong token stops at once with the refusal.
    let mut config = WorkerConfig::new(server.addr());
    config.id = Some("wrong".to_string());
    config.token = Some("nope".to_string());
    let started = Instant::now();
    let err = run_worker(config, |_| Ok(Value::Null)).unwrap_err();
    assert!(err.to_string().contains("401"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(5));

    // The right token works.
    let mut c = client(&server);
    join(&mut c, "member");
    let reply = c
        .post(
            path::PULL,
            &json!({"worker": "member", "seq": 1, "want": 1}),
        )
        .unwrap();
    assert_eq!(ids(&reply), ["secret"]);
}

#[test]
fn a_completion_from_a_worker_without_the_lease_is_refused() {
    let server = server(Some(300));
    server.submit(TaskEnvelope::new("t", json!({"x": 1})));
    let mut holder = client(&server);
    let mut other = client(&server);
    join(&mut holder, "holder");
    join(&mut other, "other");
    let reply = holder
        .post(
            path::PULL,
            &json!({"worker": "holder", "seq": 1, "want": 1}),
        )
        .unwrap();
    assert_eq!(ids(&reply), ["t"]);
    let forged = json!({"id": "t", "attempt": 1, "result": {"forged": true}});
    other
        .post(
            path::PULL,
            &json!({"worker": "other", "seq": 1, "want": 0, "completed": [forged]}),
        )
        .unwrap();
    let stats = server.stats();
    assert_eq!((stats.done, stats.rejected, stats.leased), (0, 1, 1));

    // The holder goes silent; its lease expires and the task goes to `other`.
    std::thread::sleep(Duration::from_millis(500));
    let reply = other
        .post(path::PULL, &json!({"worker": "other", "seq": 2, "want": 1}))
        .unwrap();
    assert_eq!(reply["tasks"][0]["attempt"], 2);
    // The former holder's late result is refused; the task is still `other`'s.
    holder
        .post(
            path::PULL,
            &json!({"worker": "holder", "seq": 2, "want": 0,
                "completed": [{"id": "t", "attempt": 1, "result": {"late": true}}]}),
        )
        .unwrap();
    let stats = server.stats();
    assert_eq!((stats.done, stats.rejected, stats.leased), (0, 2, 1));
    other
        .post(
            path::PULL,
            &json!({"worker": "other", "seq": 3, "want": 0, "held": ["t"],
                "completed": [{"id": "t", "attempt": 2, "result": {"real": true}}]}),
        )
        .unwrap();
    let completed: Vec<Value> = server
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            TaskEvent::Completed { result, worker, .. } => {
                assert_eq!(worker, "other");
                Some(result)
            }
            _ => None,
        })
        .collect();
    assert_eq!(completed, [json!({"real": true})]);
    assert_eq!(server.stats().done, 1);
}

#[test]
fn the_server_serves_on_after_a_handler_panic() {
    let server = server(Some(5_000));
    for i in 0..8 {
        server.submit(TaskEnvelope::new(format!("h{i}"), json!({"x": i})));
    }
    server.panic_while_holding_state();
    // The owner's own calls, and the workers' requests, still work.
    assert_eq!(server.stats().pending, 8);
    let mut c = client(&server);
    assert_eq!(c.get(path::STATUS).unwrap()["pending"], 8);
    let worker = worker_thread(&server, "after", None, 0);
    let (done, _) = collect(&server, 8, Duration::from_secs(20));
    server.close();
    assert_eq!(worker.join().unwrap().completed, 8);
    assert_eq!(done.len(), 8);
    // And again, mid-run state intact.
    server.panic_while_holding_state();
    assert_eq!(server.stats().done, 8);
    assert!(server.is_finished());
}

#[test]
fn the_rendezvous_record_carries_the_token_privately() {
    let dir = std::env::temp_dir().join(format!(
        "blockflow-cluster-token-{}-{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("job.json");
    let server = server(Some(5_000));
    server
        .publish(&blockflow_cluster::FileRendezvous::new(file.clone()), "job")
        .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
    let spec = format!("file:{}", file.display());
    let config = WorkerConfig::from_rendezvous(&spec, Duration::from_secs(1)).unwrap();
    assert_eq!(config.token.as_deref(), Some(server.token()));
    assert_eq!(server.token().len(), 64);
    server.submit(TaskEnvelope::new("rv", json!({"x": 1})));
    server.close();
    let mut config = config;
    config.id = Some("rv".to_string());
    let summary = run_worker(config, |_| Ok(Value::Null)).unwrap();
    assert_eq!(summary.completed, 1);
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------ attempts and leases --

/// The review's reproduction: a task whose every worker dies holding it (here,
/// leaves holding it) is handed out `max_attempts` times and then fails,
/// finally, instead of being reissued forever.
#[test]
fn a_task_whose_workers_keep_leaving_fails_after_max_attempts() {
    let server = TaskServer::start(ServerConfig {
        max_attempts: 3,
        wait: Duration::from_millis(10),
        ..ServerConfig::default()
    })
    .unwrap();
    server.submit(TaskEnvelope::new("poison", json!(null)));
    server.close();
    let mut attempts = Vec::new();
    for i in 0..6 {
        let w = format!("w{i}");
        let mut c = client(&server);
        join(&mut c, &w);
        let reply = c
            .post(path::PULL, &json!({"worker": w, "seq": 1, "want": 1}))
            .unwrap();
        if let Some(attempt) = reply["tasks"][0]["attempt"].as_u64() {
            attempts.push(attempt);
        } else {
            assert_eq!(reply["state"], "finished", "{reply}");
        }
        c.post(
            path::LEAVE,
            &json!({"worker": w, "reason": "executor ended"}),
        )
        .unwrap();
    }
    assert_eq!(attempts, [1, 2, 3]);
    let stats = server.stats();
    assert_eq!(
        (
            stats.handed_out,
            stats.failed,
            stats.reissued,
            stats.pending
        ),
        (3, 1, 2, 0)
    );
    assert!(server.is_finished());
    let finals: Vec<_> = server
        .drain_events()
        .into_iter()
        .filter_map(|e| match e {
            TaskEvent::Failed {
                id,
                attempt,
                final_: true,
                error,
                ..
            } => Some((id, attempt, error)),
            _ => None,
        })
        .collect();
    assert_eq!(finals.len(), 1, "{finals:?}");
    assert_eq!((finals[0].0.as_str(), finals[0].1), ("poison", 3));
    assert!(finals[0].2.contains("executor ended"), "{finals:?}");
}

/// The same limit when the attempts end by lease expiry.
#[test]
fn a_task_whose_leases_keep_expiring_fails_after_max_attempts() {
    let server = TaskServer::start(ServerConfig {
        max_attempts: 2,
        lease: Some(Duration::from_millis(60)),
        wait: Duration::from_millis(10),
        ..ServerConfig::default()
    })
    .unwrap();
    server.submit(TaskEnvelope::new("sink", json!(null)));
    server.close();
    for i in 1..=2u64 {
        let mut c = client(&server);
        let w = format!("silent{i}");
        join(&mut c, &w);
        let reply = c
            .post(path::PULL, &json!({"worker": w, "seq": 1, "want": 1}))
            .unwrap();
        assert_eq!(reply["tasks"][0]["attempt"], i);
        // Never heard from again.
        std::thread::sleep(Duration::from_millis(250));
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while !server.is_finished() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let stats = server.stats();
    assert_eq!((stats.handed_out, stats.failed, stats.reissued), (2, 1, 1));
    assert!(server.is_finished());
}

/// A pull whose reply was lost is resent; the replay must renew the leases it
/// stands for, or one lost reply costs every lease the worker holds.
#[test]
fn a_replayed_pull_renews_the_leases_of_its_worker() {
    let server = server(Some(300));
    server.submit(TaskEnvelope::new("kept", json!({"x": 1})));
    server.submit(TaskEnvelope::new("held", json!({"x": 2})));
    let mut c = client(&server);
    join(&mut c, "w");
    let first = c
        .post(path::PULL, &json!({"worker": "w", "seq": 1, "want": 1}))
        .unwrap();
    assert_eq!(ids(&first).len(), 1);
    let second_pull = json!({"worker": "w", "seq": 2, "want": 1, "held": ids(&first)});
    let second = c.post(path::PULL, &second_pull).unwrap();
    assert_eq!(ids(&second).len(), 1);
    // The reply to seq 2 is "lost"; the worker resends it every 200 ms. The
    // leases are 300 ms, so without renewal both would expire by 400 ms.
    for _ in 0..4 {
        std::thread::sleep(Duration::from_millis(200));
        let replay = c.post(path::PULL, &second_pull).unwrap();
        assert_eq!(replay, second);
    }
    let stats = server.stats();
    assert_eq!(
        (stats.reissued, stats.leased, stats.replayed),
        (0, 2, 4),
        "{stats:?}"
    );
}

/// A task in a cached reply that has been taken back since is not replayed.
#[test]
fn a_replay_leaves_out_a_task_that_was_taken_back() {
    let server = server(Some(80));
    server.submit(TaskEnvelope::new("gone", json!({"x": 1})));
    let mut c = client(&server);
    join(&mut c, "late");
    let pull = json!({"worker": "late", "seq": 1, "want": 1});
    let first = c.post(path::PULL, &pull).unwrap();
    assert_eq!(ids(&first), ["gone"]);
    // Silent past the lease: the reaper takes the task back.
    let deadline = Instant::now() + Duration::from_secs(5);
    while server.stats().reissued == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(server.stats().reissued, 1);
    let replay = c.post(path::PULL, &pull).unwrap();
    assert!(ids(&replay).is_empty(), "{replay}");
    assert_eq!(replay["state"], "wait");
    assert_eq!(server.stats().leased, 0);
}

/// A result names the attempt it is for; one for an earlier attempt of a task
/// the same worker now holds again is refused.
#[test]
fn a_result_for_an_earlier_attempt_is_refused() {
    let server = server(Some(150));
    server.submit(TaskEnvelope::new("again", json!({"x": 1})));
    let mut c = client(&server);
    join(&mut c, "w");
    let first = c
        .post(path::PULL, &json!({"worker": "w", "seq": 1, "want": 1}))
        .unwrap();
    assert_eq!(first["tasks"][0]["attempt"], 1);
    std::thread::sleep(Duration::from_millis(500));
    let second = c
        .post(path::PULL, &json!({"worker": "w", "seq": 2, "want": 1}))
        .unwrap();
    assert_eq!(second["tasks"][0]["attempt"], 2);
    c.post(
        path::PULL,
        &json!({"worker": "w", "seq": 3, "want": 0, "held": ["again"],
            "completed": [{"id": "again", "attempt": 1, "result": {"stale": true}}]}),
    )
    .unwrap();
    assert_eq!((server.stats().done, server.stats().rejected), (0, 1));
    c.post(
        path::PULL,
        &json!({"worker": "w", "seq": 4, "want": 0,
            "completed": [{"id": "again", "attempt": 2, "result": {"fresh": true}}]}),
    )
    .unwrap();
    assert_eq!(server.stats().done, 1);
}

/// A lease too long for the clock to represent its end is no deadline, not a
/// panic in the request handler.
#[test]
fn an_absurd_lease_does_not_overflow() {
    let server = TaskServer::start(ServerConfig {
        lease: Some(Duration::MAX),
        ..ServerConfig::default()
    })
    .unwrap();
    server.submit(TaskEnvelope::new("x", json!(null)));
    let mut c = client(&server);
    join(&mut c, "w");
    let reply = c
        .post(path::PULL, &json!({"worker": "w", "seq": 1, "want": 1}))
        .unwrap();
    assert_eq!(ids(&reply), ["x"]);
    c.post(
        path::PULL,
        &json!({"worker": "w", "seq": 2, "want": 0, "held": ["x"]}),
    )
    .unwrap();
    assert_eq!(server.stats().leased, 1);
}

/// The token is checked on the head: a request without it is refused at once,
/// however large a body it announces, and that body is never waited for.
#[test]
fn an_unauthenticated_request_is_refused_before_its_body_is_read() {
    use std::io::{Read, Write};
    let server = server(Some(5_000));
    let mut stream = std::net::TcpStream::connect(server.addr()).unwrap();
    stream
        .write_all(
            b"POST /tasks/join HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n\
              Content-Length: 8000000\r\n\r\n{\"protocol\":",
        )
        .unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let started = Instant::now();
    let mut reply = String::new();
    let _ = stream.read_to_string(&mut reply);
    assert!(reply.starts_with("HTTP/1.1 401 Unauthorized"), "{reply}");
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(server.stats().unauthorized, 1);
}

#[test]
fn worker_activity_tracks_current_membership_and_accepted_reports() {
    let server = server(Some(5000));
    let mut c = client(&server);
    join(&mut c, "w");
    for id in ["a", "b"] {
        server.submit(TaskEnvelope::new(id, json!(null)));
    }
    c.post(path::PULL, &json!({"worker":"w","seq":1,"want":2}))
        .unwrap();
    assert_eq!(server.worker_activity()[0].leased, 2);
    let response = json!({"worker":"w","seq":2,"want":0,
        "completed":[{"id":"a","attempt":1,"result":true}],
        "failed":[{"id":"b","attempt":1,"error":"test"}]});
    for _ in 0..2 {
        c.post(path::PULL, &response).unwrap();
    }
    let table = server.worker_activity();
    assert_eq!(
        (
            table[0].leased,
            table[0].completed,
            table[0].failed_attempts
        ),
        (0, 1, 1)
    );
    join(&mut c, "w");
    assert_eq!(server.worker_activity()[0].completed, 0);
    server.worker_lost("w", "test");
    assert!(server.worker_activity().is_empty());
}

#[test]
fn disconnected_worker_retries_until_its_private_session_is_removed() {
    let server = server(Some(1_000));
    let file = std::env::temp_dir().join(format!(
        "bf-session-{}-{}",
        std::process::id(),
        server.addr().port()
    ));
    std::fs::File::create_new(&file).unwrap();
    let mut config = WorkerConfig::new(server.addr());
    config.token = Some(server.token().to_string());
    config.session_file = Some(file.clone());
    config.unreachable_exit = Duration::from_secs(6);
    let worker = std::thread::spawn(move || run_worker(config, |_| unreachable!()).unwrap());
    assert!(matches!(
        server.next_event(Duration::from_secs(5)),
        Some(TaskEvent::WorkerJoined(_))
    ));
    server.shutdown();
    std::thread::sleep(Duration::from_millis(450));
    assert!(!worker.is_finished());
    std::fs::remove_file(file).unwrap();
    assert_eq!(worker.join().unwrap().reason, "finished");
}
