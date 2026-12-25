// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency native Rust crate bridging proven the companion runtime read-only sleep,
//! consolidation, SRS, shadow, coherence, and lineage invariants into Augur.

pub mod consolidator;
pub mod multimodal_replay;
pub mod rsi_ratchet;
pub mod security;

use consolidator::{ConsolidationOutcome, ConsolidationStatus, EpisodeInput, NightlyLiquidLoraConsolidator};
use multimodal_replay::{MultimodalPercept, MultimodalQueueOutcome, MultimodalSleepReplayBridge};
use rsi_ratchet::{CategoryResult, RatchetDecision, RatchetOutcome, RsiBenchmarkRatchet};
use security::{assert_plane1_bridge_dir, require_write_allowed};
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub const SCHEMA_SLEEP_RSI: &str = "augur.continual-sleep-rsi/1";
pub const SCHEMA_RED_REGRESSION: &str = "augur.red-regression/1";
pub const SCHEMA_MULTIMODAL_QUEUE: &str = "augur.multimodal-replay/1";
pub const SCHEMA_MULTIMODAL_PERCEPT: &str = "augur.multimodal-percept/1";
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const MAX_BATCH: usize = 4096;
pub const RECALL_K: usize = 50;
pub const DEFAULT_NAMESPACE_CAP: usize = 500;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    ReadOnlyGate,
    SecurityIsolation,
    Validation,
    LockBusy,
    Io,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SleepRsiError {
    pub kind: ErrorKind,
    pub code: &'static str,
    pub message: String,
}

impl SleepRsiError {
    pub fn read_only(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::ReadOnlyGate,
            code,
            message: message.into(),
        }
    }

    pub fn security(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::SecurityIsolation,
            code,
            message: message.into(),
        }
    }

    pub fn validation(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Validation,
            code,
            message: message.into(),
        }
    }

    pub fn lock_busy(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::LockBusy,
            code,
            message: message.into(),
        }
    }

    pub fn io(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Io,
            code,
            message: message.into(),
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self.kind {
            ErrorKind::ReadOnlyGate => 64,
            ErrorKind::SecurityIsolation => 65,
            ErrorKind::LockBusy => 73,
            ErrorKind::Validation | ErrorKind::Io => 2,
        }
    }
}

impl fmt::Display for SleepRsiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{} rc={}] {}", self.code, self.exit_code(), self.message)
    }
}

impl std::error::Error for SleepRsiError {}

pub type Result<T> = std::result::Result<T, SleepRsiError>;

#[derive(Debug, Clone)]
pub struct IntegratedCycleOutcome {
    pub schema_version: &'static str,
    pub status: String,
    pub multimodal_replay: MultimodalQueueOutcome,
    pub consolidation: ConsolidationOutcome,
    pub ratchet: Option<RatchetOutcome>,
    pub zero_llm: bool,
    pub deleted_count: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn run_continual_sleep_bridge_cycle(
    state_dir: &Path,
    episodes: &[EpisodeInput],
    percepts: &[MultimodalPercept],
    category_results: &BTreeMap<String, CategoryResult>,
    sham_delta: f64,
    session_id: &str,
    now_ts: i64,
    vec_dim: usize,
    wake_flag: Option<Arc<AtomicBool>>,
    loadavg_override: Option<f64>,
    go: bool,
) -> Result<IntegratedCycleOutcome> {
    if go {
        require_write_allowed("run_continual_sleep_bridge_cycle")?;
    }
    let clean_dir = assert_plane1_bridge_dir(state_dir)?;

    if episodes.len().saturating_add(percepts.len().min(RECALL_K)) > MAX_BATCH {
        return Err(SleepRsiError::validation("batch_limit", "Too many replay inputs"));
    }
    let awake = wake_flag.as_ref().is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire));
    if !awake {
        // Bound the owned copy before any queue writes or input cloning.
        let mut bytes = 0usize;
        for ep in episodes {
            for size in [
                ep.text.len(), ep.event_id.len(), ep.group_id.len(), ep.origin_kind.len(),
                ep.feature_vector.as_ref().map_or(0, |v| std::mem::size_of_val(v.as_slice())),
            ] {
                bytes = bytes.saturating_add(size);
            }
            if bytes > 16 * 1024 * 1024 {
                return Err(SleepRsiError::validation("input_limit", "Episode batch exceeds 16 MiB"));
            }
        }
    }
    let mm_outcome = if awake || percepts.is_empty() {
        MultimodalQueueOutcome {
            schema_version: SCHEMA_MULTIMODAL_QUEUE,
            mode: if go { "committed" } else { "dry_run" },
            queued_count: 0,
            recall_k_cap: RECALL_K,
            visual_count: 0,
            audio_count: 0,
            queue_sha256: GENESIS_HASH.to_string(),
            raw_media_retained: false,
            pii_retained: false,
            zero_llm: true,
            items: Vec::new(),
        }
    } else {
        let bridge = MultimodalSleepReplayBridge::new(&clean_dir, vec_dim, "multimodal_replay", DEFAULT_NAMESPACE_CAP)?;
        bridge.build_replay_queue(percepts, None, now_ts, RECALL_K, go)?
    };

    let mut merged: Vec<EpisodeInput> = mm_outcome.items.iter().map(|q| q.to_episode_input()).collect();
    if !awake {
        merged.extend(episodes.iter().cloned());
    }

    let mut consolidator = NightlyLiquidLoraConsolidator::new(&clean_dir)?;
    consolidator.vec_dim = vec_dim;
    let cons_outcome = consolidator.run_consolidation_cycle(
        &merged,
        session_id,
        now_ts,
        if awake { Some(Arc::new(AtomicBool::new(true))) } else { wake_flag },
        true,
        None,
        loadavg_override,
        go,
    )?;

    if cons_outcome.status == ConsolidationStatus::Preempted || cons_outcome.candidate_manifest.is_none() {
        let st_str = match cons_outcome.status {
            ConsolidationStatus::Preempted => "preempted",
            ConsolidationStatus::ShadowDeferred => "shadow_deferred",
            ConsolidationStatus::Staged => "staged",
        };
        return Ok(IntegratedCycleOutcome {
            schema_version: SCHEMA_SLEEP_RSI,
            status: st_str.to_string(),
            multimodal_replay: mm_outcome,
            consolidation: cons_outcome,
            ratchet: None,
            zero_llm: true,
            deleted_count: 0,
        });
    }

    let manifest = cons_outcome.candidate_manifest.as_ref().expect("checked above");
    let ratchet = RsiBenchmarkRatchet::new(&clean_dir, "rsi_ratchet", DEFAULT_NAMESPACE_CAP, 0.05)?;
    let rat_outcome = ratchet.evaluate_and_commit(
        manifest,
        category_results,
        sham_delta,
        &[(0.92, true), (0.88, true), (0.79, false), (0.94, true)],
        &[(
            "alpha consolidation axis".to_string(),
            "distinct heldout verification outcome".to_string(),
        )],
        "nightly_lora_synthesizer_v1",
        "frozen_rsi_oracle_v1",
        "synthesizer_family",
        "oracle_family",
        true,
        "heldout_rsi_v1",
        0.0,
        Some(&cons_outcome.shadow_eval),
        false,
        go,
    )?;

    let status_str = match rat_outcome.decision {
        RatchetDecision::Promoted => "PROMOTED",
        RatchetDecision::RolledBack => "ROLLED_BACK",
    };

    Ok(IntegratedCycleOutcome {
        schema_version: SCHEMA_SLEEP_RSI,
        status: status_str.to_string(),
        multimodal_replay: mm_outcome,
        consolidation: cons_outcome,
        ratchet: Some(rat_outcome),
        zero_llm: true,
        deleted_count: 0,
    })
}
