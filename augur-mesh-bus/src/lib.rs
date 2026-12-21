// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]
#![forbid(unsafe_op_in_unsafe_fn)]

pub mod crypto;
pub mod kv_store;
pub mod peer_log;
pub mod security;

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshBusError {
    ReadOnlyGate(String),
    Validation(String),
    Io(String),
    Usage(String),
}

impl MeshBusError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::ReadOnlyGate(_) => 64,
            Self::Validation(_) => 65,
            Self::Io(_) => 3,
            Self::Usage(_) => 2,
        }
    }
}

impl fmt::Display for MeshBusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadOnlyGate(msg) => write!(f, "readonly gate refused write: {msg}"),
            Self::Validation(msg) => write!(f, "validation/security check failed: {msg}"),
            Self::Io(msg) => write!(f, "io error: {msg}"),
            Self::Usage(msg) => write!(f, "usage error: {msg}"),
        }
    }
}

impl std::error::Error for MeshBusError {}

pub type Result<T> = std::result::Result<T, MeshBusError>;
