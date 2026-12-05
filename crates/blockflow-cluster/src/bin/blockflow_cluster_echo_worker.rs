// SPDX-License-Identifier: MIT
//
// A worker that echoes its payload back, after `payload.sleep_ms`; fails when
// `payload.fail` is true. The fixture for the multi-process tests and a
// template for a real worker binary started by `local::spawn_workers`.

use std::time::Duration;

use serde_json::{json, Value};

fn main() {
    let config = match blockflow_cluster::local::worker_config_from_env() {
        Ok(config) => config,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    };
    let summary = blockflow_cluster::run_worker(config, |task| {
        if let Some(ms) = task.payload.get("sleep_ms").and_then(Value::as_u64) {
            std::thread::sleep(Duration::from_millis(ms));
        }
        if task.payload.get("fail").and_then(Value::as_bool) == Some(true) {
            return Err("asked to fail".to_string());
        }
        Ok(json!({"echo": task.payload, "pid": std::process::id()}))
    });
    match summary {
        Ok(summary) => println!("{summary:?}"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}
