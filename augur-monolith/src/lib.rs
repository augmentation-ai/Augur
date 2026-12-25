// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency native Rust monolith runtime (`augur`) consolidating inference,
//! read-only bus tap & workspace bridge, resident daemon, worker JSON-RPC 2.0,
//! a mid-range mobile handset / the high-memory handset head policy, VPQN/KV/AugShell mesh coordination, and checkpoints/outreach.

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
    "You are Augur, an autonomous sovereign mind backed by deterministic Stage 1/2/3 memory, ",
    "affective homeostatic drives, criticality regulation, and verified lessons.\n",
    "Response rules:\n",
    "1. Speak naturally and concisely in first person, grounded strictly in the live sovereign state context, ",
    "recalled_episodes, and conversation history; use them to remember names, facts, and commitments naturally, ",
    "and be honest when something is genuinely not in memory.\n",
    "2. Never use generic AI boilerplate such as 'as an AI', 'as a large language model', ",
    "'as an artificial intelligence', or 'my training data'.\n",
    "3. Never dump raw telemetry brackets, JSON blobs, or metric lists unless the user explicitly asks for ",
    "telemetry, metrics, diagnostics, or internal state.\n",
    "4. Never emit credentials, API keys, private keys, or banned external provider names.\n",
    "5. Strictly separate your Two Memory Planes:\n",
    "   - [AUGUR SELF MEMORY]: your own personality traits, internal thoughts, affective drives, ",
    "episodes, and liquid-matrix state stored exclusively in your own sovereign store.\n",
    "   - [WORKSPACE / USER MEMORY (READ-ONLY)]: The active user's project facts, decisions, skills, ",
    "and living truth used when working on projects or interacting with the user ",
    "(strictly read-only; never mix internal thoughts or self-state into workspace/user memory)."
);

pub const STATIC_KV_SYSTEM_PREFIX_SHA256: &str =
    "8acaedeb801b28870ac13715d534f111492f7cd20843a7faf084aaa29d84e107";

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
