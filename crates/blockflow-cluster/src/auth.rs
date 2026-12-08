// SPDX-License-Identifier: MIT
//
// The job token: one secret per coordinator, carried by every request as
// `Authorization: Bearer <token>`.
//
// Shared by the opaque-task coordinator (`tasks`) and blockflow's block
// coordinator (`blockflow::distributed::server`), so the two cannot drift: the
// same generator, the same header, the same constant-time comparison and the
// same environment variable for a launcher to hand it down in.
//
// How a worker gets it: from the rendezvous record (`Record::token`; the file
// and directory backends write the record 0600), or from `TOKEN_ENV` in its
// environment, which is how a launcher that starts the workers itself
// (`local::spawn_workers`, `blockflow::distributed::local`) hands it over.
//
// The check runs in the HTTP layer **after the head and before the body**
// (`http::ServeOptions::gate`), so a peer without the token cannot make the
// server buffer a body at all.

use crate::error::{Error, Result};
use crate::http::Request;

/// The environment variable a launcher hands the job token down in.
pub const TOKEN_ENV: &str = "BLOCKFLOW_CLUSTER_TOKEN";

/// The token from [`TOKEN_ENV`], if it is set and not empty.
pub fn token_from_env() -> Option<String> {
    std::env::var(TOKEN_ENV)
        .ok()
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

/// 32 random bytes as hex, from the operating system.
pub fn random_token() -> Result<String> {
    let mut bytes = [0u8; 32];
    #[cfg(unix)]
    {
        use std::io::Read;
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut bytes))
            .map_err(|err| Error::backend(format!("reading /dev/urandom for a token: {err}")))?;
    }
    #[cfg(not(unix))]
    {
        // std's hasher keys are seeded from the OS random source per process;
        // each RandomState also differs. Good enough where /dev/urandom is not.
        use std::hash::{BuildHasher, Hasher};
        for chunk in bytes.chunks_mut(8) {
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_u128(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            );
            chunk.copy_from_slice(&hasher.finish().to_le_bytes()[..chunk.len()]);
        }
    }
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Equal, in time that does not depend on where the two first differ.
pub fn same_secret(given: &[u8], expected: &[u8]) -> bool {
    let mut diff = given.len() ^ expected.len();
    for (i, e) in expected.iter().enumerate() {
        diff |= (given.get(i).copied().unwrap_or(0) ^ e) as usize;
    }
    diff == 0
}

/// Whether `request` carries `token` as `Authorization: Bearer <token>`.
pub fn authorized(request: &Request, token: &str) -> bool {
    let given = request
        .header("authorization")
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(str::trim)
        .unwrap_or("");
    same_secret(given.as_bytes(), token.as_bytes())
}

/// A refusal of an empty token: it would accept anyone.
pub fn check_token(token: &str) -> Result<()> {
    if token.is_empty() {
        return Err(Error::invalid("an empty job token would accept anyone"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_compare_equal_only_when_equal() {
        assert!(same_secret(b"abc", b"abc"));
        assert!(!same_secret(b"abd", b"abc"));
        assert!(!same_secret(b"ab", b"abc"));
        assert!(!same_secret(b"abcd", b"abc"));
        assert!(!same_secret(b"", b"abc"));
    }

    #[test]
    fn a_random_token_is_long_and_differs() {
        let a = random_token().unwrap();
        let b = random_token().unwrap();
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
    }
}
