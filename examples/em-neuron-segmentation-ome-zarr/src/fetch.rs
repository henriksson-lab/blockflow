//! Downloads through `curl`, cached on disk: a file that already exists is
//! read back instead of fetched again. Downloaded bytes are untrusted.

use std::path::{Path, PathBuf};
use std::process::Command;

use blockflow::{Error, Result};

/// `url` (optionally the inclusive byte range `range`) into `path`, unless
/// `path` exists; returns the file's bytes. A range read must return exactly
/// the requested length.
pub fn curl(url: &str, range: Option<(u64, u64)>, path: &Path) -> Result<Vec<u8>> {
    if !path.exists() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(Error::backend)?;
        }
        // Unique temp name: several threads may want the same shard index.
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(format!(".part{}_{n}", std::process::id()));
        let tmp = PathBuf::from(tmp);
        let mut cmd = Command::new("curl");
        cmd.args(["-sS", "-f", "--retry", "4", "--retry-delay", "2", "-o"])
            .arg(&tmp);
        if let Some((a, b)) = range {
            cmd.arg("-r").arg(format!("{a}-{b}"));
        }
        cmd.arg(url);
        let status = cmd.status().map_err(Error::backend)?;
        if !status.success() {
            let _ = std::fs::remove_file(&tmp);
            return Err(Error::invalid(format!(
                "curl failed ({status}) for {url} range {range:?}"
            )));
        }
        std::fs::rename(&tmp, path).map_err(Error::backend)?;
    }
    let bytes = std::fs::read(path).map_err(Error::backend)?;
    if let Some((a, b)) = range {
        if bytes.len() as u64 != b - a + 1 {
            return Err(Error::invalid(format!(
                "short range read for {url}: {} of {}",
                bytes.len(),
                b - a + 1
            )));
        }
    }
    Ok(bytes)
}
