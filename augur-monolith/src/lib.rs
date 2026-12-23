// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency native Rust monolith runtime (`augur`) consolidating inference,
//! read-only bus tap & workspace bridge, resident daemon, worker JSON-RPC 2.0,
//! Pixel 7 / S25 head policy, Network, KV and shell mesh coordination, and checkpoints/outreach.

pub mod bridge;
pub mod bus_tap;
pub mod daemon;
pub mod head;
pub mod infer;
pub mod liquid_reflex;
pub mod live_spine;
pub mod memory_cascade;
pub mod mesh;
pub mod neuron_refresh;
pub mod outreach;
pub mod sandbox;
pub mod security;
pub mod seeking_loop;
pub mod team_bus;
pub mod trainer;
pub mod worker;

use std::fmt;

pub const SCHEMA_MONOLITH: &str = "augur.monolith/1";
pub const RECALL_K: usize = 50;
pub const MAX_STARTUP_PROMPT_CHARS: usize = 5200;

pub const STATIC_KV_SYSTEM_PREFIX: &str = concat!(
    "You are Augur, a local assistant with persistent memory, ",
    "policy controls and verified lessons.\n",
    "Response rules:\n",
    "1. Speak naturally and concisely in first person, using only the current state, ",
    "recalled_episodes, and conversation history. Use them to remember names, facts, and commitments naturally, ",
    "and be honest when something is genuinely not in memory.\n",
    "2. Never use generic AI boilerplate such as 'as an AI', 'as a large language model', ",
    "'as an artificial intelligence', or 'my training data'.\n",
    "3. Never dump raw telemetry brackets, JSON blobs, or metric lists unless the user explicitly asks for ",
    "telemetry, metrics, diagnostics, or internal state.\n",
    "4. Never emit credentials, API keys, private keys, or banned external provider names.\n",
    "5. Keep the two memory sources separate:\n",
    "   - [AUGUR SELF MEMORY]: your own personality traits, internal thoughts, affective drives, ",
    "episodes, and liquid-matrix state stored exclusively in your local store.\n",
    "   - [WORKSPACE / USER MEMORY (READ-ONLY)]: The active user's project facts, decisions, skills, ",
    "and other information relevant to this conversation ",
    "(strictly read-only, never mix internal thoughts or self-state into workspace/user memory)."
);

pub const STATIC_KV_SYSTEM_PREFIX_SHA256: &str =
    "5fb09eb1a4990e3396f778c3805cf6989a3de296b7dffa4aea1f6dc2e0c2e3a2";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonolithError {
    pub code: &'static str,
    pub exit_code: i32,
    pub detail: String,
}

impl MonolithError {
    pub fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code,
            exit_code: 1,
            detail: detail.into(),
        }
    }

    pub fn with_exit(code: &'static str, exit_code: i32, detail: impl Into<String>) -> Self {
        Self {
            code,
            exit_code,
            detail: detail.into(),
        }
    }

    pub fn readonly_blocked(detail: impl Into<String>) -> Self {
        Self::with_exit("readonly_gate_blocked", 64, detail)
    }

    pub fn policy_blocked(detail: impl Into<String>) -> Self {
        Self::with_exit("policy_blocked", 65, detail)
    }

    pub fn isolation_blocked(detail: impl Into<String>) -> Self {
        Self::with_exit("store_isolation_error", 65, detail)
    }

    pub fn invalid_input(detail: impl Into<String>) -> Self {
        Self::new("invalid_input", detail)
    }
}

impl From<std::io::Error> for MonolithError {
    fn from(err: std::io::Error) -> Self {
        Self::new("io_error", format!("{err}"))
    }
}

impl fmt::Display for MonolithError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (rc={}): {}", self.code, self.exit_code, self.detail)
    }
}

impl std::error::Error for MonolithError {}

pub type Result<T> = std::result::Result<T, MonolithError>;

pub const COMPILED_MODULES: &[&str] = &[
    "lib",
    "security",
    "infer",
    "bus_tap",
    "bridge",
    "memory_cascade",
    "head",
    "mesh",
    "outreach",
    "worker",
    "daemon",
    "neuron_refresh",
    "trainer",
    "main",
];
