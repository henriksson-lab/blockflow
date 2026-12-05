// SPDX-License-Identifier: MIT
//
// The cluster layer's error. Two kinds, the same two `blockflow::Error` uses
// for this code, so `blockflow` converts one into the other without losing
// which it was (`impl From<blockflow_cluster::Error> for blockflow::Error`).

use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Bad input: an address, a spec, a message. Meant to be read.
    InvalidArgument(String),
    /// A socket, a file, a peer.
    Backend(String),
}

impl Error {
    pub fn invalid(message: impl fmt::Display) -> Self {
        Self::InvalidArgument(message.to_string())
    }

    pub fn backend(message: impl fmt::Display) -> Self {
        Self::Backend(message.to_string())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) => write!(formatter, "invalid argument: {message}"),
            Self::Backend(message) => write!(formatter, "backend: {message}"),
        }
    }
}

impl std::error::Error for Error {}
