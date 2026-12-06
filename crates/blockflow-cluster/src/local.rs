// SPDX-License-Identifier: MIT
//
// N worker processes on this machine, for a coordinator running in the
// caller's process. The single-node form of "the same binaries under `srun`".
//
// Each child gets the coordinator's address in `BLOCKFLOW_CLUSTER_ADDR`, its
// job token in `BLOCKFLOW_CLUSTER_TOKEN` and its expected worker id in
// `BLOCKFLOW_CLUSTER_WORKER`. The harness is the
// launcher, so it has the real signal of a worker's death — the process exit —
// and relays it with `TaskServer::worker_lost`, which reissues that worker's
// leases at once rather than at expiry (blockflow's `local` does the same).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};

use crate::error::{Error, Result};
use crate::tasks::TaskServer;

/// The coordinator's address, `HOST:PORT`.
pub const ADDR_ENV: &str = "BLOCKFLOW_CLUSTER_ADDR";
/// The worker id the harness will report as lost when this child exits.
pub const WORKER_ENV: &str = "BLOCKFLOW_CLUSTER_WORKER";
/// The coordinator's job token (`TaskServer::token`).
pub const TOKEN_ENV: &str = "BLOCKFLOW_CLUSTER_TOKEN";

pub struct LocalWorker {
    pub worker: String,
    pub child: Child,
    pub exit: Option<ExitStatus>,
}

pub struct LocalWorkers {
    pub workers: Vec<LocalWorker>,
}

/// Start `count` copies of `program args...`. `log_dir`: each child's stdout and
/// stderr go to `<log_dir>/worker-<i>.log`; `None` inherits the caller's.
/// `token`: the coordinator's job token, passed in the child's environment.
pub fn spawn_workers(
    program: &Path,
    args: &[String],
    count: usize,
    addr: SocketAddr,
    token: &str,
    env: &[(String, String)],
    log_dir: Option<&Path>,
) -> Result<LocalWorkers> {
    let host = crate::net::host_name();
    let mut workers = Vec::with_capacity(count);
    for index in 0..count {
        let worker = format!("{host}-local{index}-{}", std::process::id());
        let mut command = Command::new(program);
        command
            .args(args)
            .env(ADDR_ENV, crate::net::addr_to_string(&addr))
            .env(WORKER_ENV, &worker)
            .env(TOKEN_ENV, token)
            .stdin(Stdio::null());
        for (key, value) in env {
            command.env(key, value);
        }
        if let Some(dir) = log_dir {
            std::fs::create_dir_all(dir)
                .map_err(|err| Error::backend(format!("creating {}: {err}", dir.display())))?;
            let path: PathBuf = dir.join(format!("worker-{index}.log"));
            let file = std::fs::File::create(&path)
                .map_err(|err| Error::backend(format!("creating {}: {err}", path.display())))?;
            let file2 = file
                .try_clone()
                .map_err(|err| Error::backend(format!("{}: {err}", path.display())))?;
            command.stdout(file).stderr(file2);
        }
        let child = command.spawn().map_err(|err| {
            Error::backend(format!(
                "starting worker {index} ({}): {err}",
                program.display()
            ))
        })?;
        workers.push(LocalWorker {
            worker,
            child,
            exit: None,
        });
    }
    Ok(LocalWorkers { workers })
}

impl LocalWorkers {
    pub fn pids(&self) -> Vec<u32> {
        self.workers.iter().map(|w| w.child.id()).collect()
    }

    /// Non-blocking: note children that exited since the last call and, if a
    /// server is given, report each as lost (a no-op for one that already
    /// left cleanly). Returns the newly exited.
    pub fn reap(&mut self, server: Option<&TaskServer>) -> Vec<(String, ExitStatus)> {
        let mut exited = Vec::new();
        for worker in &mut self.workers {
            if worker.exit.is_some() {
                continue;
            }
            if let Ok(Some(status)) = worker.child.try_wait() {
                worker.exit = Some(status);
                if let Some(server) = server {
                    server.worker_lost(&worker.worker, &format!("process exited: {status}"));
                }
                exited.push((worker.worker.clone(), status));
            }
        }
        exited
    }

    pub fn all_exited(&mut self) -> bool {
        self.reap(None);
        self.workers.iter().all(|w| w.exit.is_some())
    }

    /// Kill one child by its handle (its pid, never a pattern).
    pub fn kill(&mut self, index: usize) -> Result<()> {
        let worker = self
            .workers
            .get_mut(index)
            .ok_or_else(|| Error::invalid(format!("no local worker {index}")))?;
        worker
            .child
            .kill()
            .map_err(|err| Error::backend(format!("killing {}: {err}", worker.worker)))
    }

    /// Block until every child has exited.
    pub fn wait_all(&mut self) -> Vec<(String, ExitStatus)> {
        let mut out = Vec::new();
        for worker in &mut self.workers {
            let status = match worker.exit {
                Some(status) => status,
                None => match worker.child.wait() {
                    Ok(status) => status,
                    Err(_) => continue,
                },
            };
            worker.exit = Some(status);
            out.push((worker.worker.clone(), status));
        }
        out
    }
}

impl Drop for LocalWorkers {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            if worker.exit.is_none() && matches!(worker.child.try_wait(), Ok(None)) {
                let _ = worker.child.kill();
                let _ = worker.child.wait();
            }
        }
    }
}

/// For a worker binary started by `spawn_workers`: the address and id it was
/// given, as a ready `WorkerConfig`.
pub fn worker_config_from_env() -> Result<crate::tasks::WorkerConfig> {
    let addr =
        std::env::var(ADDR_ENV).map_err(|_| Error::invalid(format!("{ADDR_ENV} is not set")))?;
    let addr = crate::net::resolve_one(&addr, crate::DEFAULT_COORDINATOR_PORT)?;
    // `WorkerConfig::new` reads the token from `TOKEN_ENV`.
    let mut config = crate::tasks::WorkerConfig::new(addr);
    config.id = std::env::var(WORKER_ENV).ok();
    Ok(config)
}
