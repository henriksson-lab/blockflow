// SPDX-License-Identifier: MIT
//
// The HTTP server's limits, over real sockets: idle and trickling connections
// are closed, a connection cap is enforced, and a gate sees a request's head
// before its body is read.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use blockflow_cluster::client::Client;
use blockflow_cluster::http::{serve_with, Request, Response, ServeOptions, Server};

fn ok(_: &Request) -> Response {
    Response::text(200, "application/json", "{}")
}

fn start(options: ServeOptions) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    serve_with(listener, options, ok).unwrap()
}

/// Read until the server closes the connection or `patience` runs out.
/// Returns what was read and whether the connection was closed.
fn read_until_closed(stream: &mut TcpStream, patience: Duration) -> (String, bool) {
    stream
        .set_read_timeout(Some(Duration::from_millis(50)))
        .unwrap();
    let deadline = Instant::now() + patience;
    let mut got = Vec::new();
    let mut chunk = [0u8; 4096];
    while Instant::now() < deadline {
        match stream.read(&mut chunk) {
            Ok(0) => return (String::from_utf8_lossy(&got).into_owned(), true),
            Ok(n) => got.extend_from_slice(&chunk[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            // A reset is a close too.
            Err(_) => return (String::from_utf8_lossy(&got).into_owned(), true),
        }
    }
    (String::from_utf8_lossy(&got).into_owned(), false)
}

#[test]
fn an_idle_connection_is_closed() {
    let server = start(ServeOptions {
        idle_timeout: Duration::from_millis(200),
        ..ServeOptions::default()
    });
    let mut stream = TcpStream::connect(server.bound()).unwrap();
    let started = Instant::now();
    let (_, closed) = read_until_closed(&mut stream, Duration::from_secs(5));
    assert!(closed, "a connection that said nothing was kept open");
    assert!(started.elapsed() >= Duration::from_millis(150));
}

#[test]
fn an_idle_kept_alive_connection_is_closed_after_its_last_request() {
    let server = start(ServeOptions {
        idle_timeout: Duration::from_millis(200),
        ..ServeOptions::default()
    });
    let mut stream = TcpStream::connect(server.bound()).unwrap();
    stream
        .write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        .unwrap();
    let (reply, closed) = read_until_closed(&mut stream, Duration::from_secs(5));
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    assert!(closed, "an idle keep-alive connection was kept open");
}

#[test]
fn a_request_that_trickles_in_is_cut_off() {
    let server = start(ServeOptions {
        request_timeout: Duration::from_millis(300),
        ..ServeOptions::default()
    });
    let mut stream = TcpStream::connect(server.bound()).unwrap();
    stream
        .set_write_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    // A byte every 50 ms: never idle, never finished.
    let started = Instant::now();
    let mut closed = false;
    for byte in b"GET / HTTP/1.1\r\nX-Slow: ".iter().cycle().take(200) {
        if stream.write_all(&[*byte]).is_err() {
            closed = true;
            break;
        }
        let mut probe = [0u8; 1];
        stream
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        match stream.read(&mut probe) {
            Ok(0) => {
                closed = true;
                break;
            }
            Ok(_) => {}
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => {
                closed = true;
                break;
            }
        }
    }
    assert!(
        closed,
        "a trickled request held its connection for {:?}",
        started.elapsed()
    );
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn connections_past_the_cap_are_refused_unread() {
    let server = start(ServeOptions {
        max_connections: 2,
        ..ServeOptions::default()
    });
    let mut held = Vec::new();
    for _ in 0..2 {
        let mut stream = TcpStream::connect(server.bound()).unwrap();
        // Served: proves the connection has its thread.
        stream
            .write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            .unwrap();
        let mut buf = [0u8; 256];
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let n = stream.read(&mut buf).unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 200"));
        held.push(stream);
    }
    let mut third = TcpStream::connect(server.bound()).unwrap();
    let (reply, closed) = read_until_closed(&mut third, Duration::from_secs(5));
    assert!(reply.starts_with("HTTP/1.1 503"), "{reply}");
    assert!(closed);
    // Room again once one closes.
    drop(held.pop());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let mut client = Client::new(server.bound());
        if client.get("/").is_ok() {
            break;
        }
        assert!(Instant::now() < deadline, "a freed slot was never reused");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The gate answers on the head: a request without the token is refused
/// without the server waiting for (or buffering) the body it announced, and
/// the handler never runs.
#[test]
fn the_gate_refuses_on_the_head_before_the_body_is_read() {
    let handled = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = {
        let handled = handled.clone();
        serve_with(
            listener,
            ServeOptions {
                gate: Some(Arc::new(|request: &Request| {
                    // The gate sees the head, never a body.
                    assert!(request.body().is_empty());
                    (request.header("authorization") != Some("Bearer right"))
                        .then(|| Response::text(401, "text/plain", "no"))
                })),
                ..ServeOptions::default()
            },
            move |_| {
                handled.fetch_add(1, Ordering::SeqCst);
                Response::text(200, "application/json", "{}")
            },
        )
        .unwrap()
    };
    // Announces 7 MB (under the body cap) and sends none of it.
    let mut stream = TcpStream::connect(server.bound()).unwrap();
    stream
        .write_all(b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 7000000\r\n\r\n")
        .unwrap();
    let started = Instant::now();
    let (reply, closed) = read_until_closed(&mut stream, Duration::from_secs(5));
    assert!(reply.starts_with("HTTP/1.1 401 Unauthorized"), "{reply}");
    assert!(reply.contains("Connection: close"), "{reply}");
    assert!(closed);
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(handled.load(Ordering::SeqCst), 0);

    // With the token the same request is read whole and handled.
    let mut client = Client::new(server.bound()).with_token(Some("right".to_string()));
    client.post("/x", &serde_json::json!({"a": 1})).unwrap();
    assert_eq!(handled.load(Ordering::SeqCst), 1);
}

/// A client whose kept connection the server closed for idling reopens it
/// instead of reporting a lost reply.
#[test]
fn a_client_reconnects_after_the_server_closes_an_idle_connection() {
    let server = start(ServeOptions {
        idle_timeout: Duration::from_millis(100),
        ..ServeOptions::default()
    });
    let mut client = Client::new(server.bound());
    client.get("/").unwrap();
    std::thread::sleep(Duration::from_millis(400));
    for _ in 0..3 {
        client.get("/").expect("the request after an idle close");
        std::thread::sleep(Duration::from_millis(250));
    }
}
