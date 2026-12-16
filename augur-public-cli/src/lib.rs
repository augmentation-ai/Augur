// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_op_in_unsafe_fn)]

pub mod ed25519;
pub mod eula;
pub mod pack;
pub mod security;

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicRuntimeError {
    ReadOnlyGate(String),
    Isolation(String),
    SignatureInvalid(String),
    InvalidPack(String),
    Io(String),
    Usage(String),
}

impl PublicRuntimeError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::ReadOnlyGate(_) => 64,
            Self::Isolation(_) => 65,
            Self::SignatureInvalid(_) => 66,
            Self::InvalidPack(_) => 2,
            Self::Io(_) => 3,
            Self::Usage(_) => 2,
        }
    }
}

impl fmt::Display for PublicRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadOnlyGate(msg) => write!(f, "readonly gate refused write: {msg}"),
            Self::Isolation(msg) => write!(f, "path/isolation check failed: {msg}"),
            Self::SignatureInvalid(msg) => write!(f, "signature verification failed: {msg}"),
            Self::InvalidPack(msg) => write!(f, "invalid pack: {msg}"),
            Self::Io(msg) => write!(f, "io error: {msg}"),
            Self::Usage(msg) => write!(f, "usage error: {msg}"),
        }
    }
}

impl std::error::Error for PublicRuntimeError {}
