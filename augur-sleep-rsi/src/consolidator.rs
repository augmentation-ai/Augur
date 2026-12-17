// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! NightlyLiquidLoraConsolidator: deterministic FSRS + Bjork storage strength,
//! surprise*need selection (<= 50), additive Track A LoRA candidate synthesis with
//! HMAC-SHA256 + SHA-256 hash chaining, load-gated shadow evaluation, and <25ms
//! cooperative wake preemption via Arc<AtomicBool>.

use crate::security::{
    append_jsonl_0600, assert_plane1_bridge_dir, atomic_write_json_0600,
    atomic_write_json_0600_nosync, check_finite, check_finite_nonneg, check_hex64, check_safe_id,
    check_safe_ns, constant_time_eq, current_loadavg1, derive_signer_key, derive_signer_key_id,
    enforce_ns_cap, hmac_sha256_hex, json_obj, read_committed_jsonl_0600, read_json_0600_strict,
    read_jsonl_0600, require_write_allowed, sanitize_clean_text, sha256_bytes, sha256_hex,
    to_canonical_json, utc_now_iso, with_sovereign_lock, JsonVal,
};
use crate::{
    Result, SleepRsiError, DEFAULT_NAMESPACE_CAP, GENESIS_HASH, RECALL_K, SCHEMA_SLEEP_RSI,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const FSRS_FACTOR: f64 = 19.0 / 81.0;
pub const FSRS_DECAY: f64 = -0.5;
pub const SECS_PER_DAY: f64 = 86_400.0;
pub const COHERENCE_SATURATION_N: f64 = 10_846.0;

pub const DEFAULT_LORA_RANK: usize = 8;
pub const DEFAULT_LORA_ALPHA: f64 = 8.0;
pub const DEFAULT_LORA_DIM: usize = 32;
pub const DEFAULT_MAX_LOADAVG: f64 = 4.0;
pub const DEFAULT_MAX_LORA_DELTA_NORM: f64 = 8.0;
pub const DEFAULT_WAKE_BUDGET_MS: f64 = 25.0;

pub const LORA_LEDGER_FILENAME: &str = "continual_lora_blocks.jsonl";
pub const LORA_CHECKPOINT_FILENAME: &str = "continual_lora_checkpoint.json";
pub const ACTIVE_HEAD_FILENAME: &str = "continual_lora_active_head.json";
pub const RATCHET_LEDGER_FILENAME: &str = "rsi_ratchet_ledger.jsonl";
pub const RED_REGRESSION_FILENAME: &str = "red_regression_bank.jsonl";

const CONSOLIDATION_STEPS: [&str; 5] = [
    "select_episodes",
    "synthesize_lora",
    "sign_manifest",
    "shadow_eval",
    "stage_candidate",
];

fn round8(v: f64) -> f64 {
    (v * 1e8).round() / 1e8
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

// ---------------------------------------------------------------------------
// Local FSRS Read-Time Retrievability + Bjork Storage Strength + Coherence
// ---------------------------------------------------------------------------
pub fn fsrs_retrievability(elapsed_s: f64, stability_days: f64) -> Result<f64> {
    let el = check_finite_nonneg(elapsed_s, "elapsed_s")?;
    let st = check_finite(stability_days, "stability_days")?;
    let t_days = el / SECS_PER_DAY;
    let r = (1.0 + FSRS_FACTOR * (t_days / st.max(1e-6))).powf(FSRS_DECAY);
    Ok(round8(r.clamp(0.0, 1.0)))
}

#[derive(Debug, Clone, PartialEq)]
pub struct FsrsReviewOutcome {
    pub retrievability_before: f64,
    pub stability_days: f64,
    pub peak_stability_days: f64,
    pub difficulty: f64,
}

pub fn fsrs_review(
    stability_days: f64,
    peak_stability_days: f64,
    difficulty: f64,
    grade: u8,
    elapsed_s: f64,
) -> Result<FsrsReviewOutcome> {
    if !(1..=4).contains(&grade) {
        return Err(SleepRsiError::validation(
            "invalid_fsrs_grade",
            format!("FSRS grade must be in 1..=4, got {grade}"),
        ));
    }
    let st = check_finite_nonneg(stability_days, "stability_days")?.max(0.01);
    let pk = check_finite_nonneg(peak_stability_days, "peak_stability_days")?.max(st);
    let df = check_finite(difficulty, "difficulty")?.clamp(1.0, 10.0);
    let r = fsrs_retrievability(elapsed_s, st)?;

    let new_st = if grade == 1 {
        let s_fail =
            1.9395 * df.powf(-0.11) * ((st + 1.0).powf(0.29605) - 1.0) * (2.2698 * (1.0 - r)).exp();
        s_fail.min(st).max(0.01)
    } else {
        let hard_bonus = if grade == 2 { 0.2315 } else { 1.0 };
        let easy_bonus = if grade == 4 { 2.9898 } else { 1.0 };
        let gain = (11.0 - df)
            * st.powf(-0.1192)
            * ((1.01925 * (1.0 - r)).exp() - 1.0)
            * hard_bonus
            * easy_bonus
            * 1.54575_f64.exp();
        (st * (1.0 + gain)).max(0.01)
    };

    let new_df = (df - 1.4604 * ((grade as f64) - 3.0) * ((10.0 - df) / 9.0)).clamp(1.0, 10.0);
    let new_peak = pk.max(new_st);
    Ok(FsrsReviewOutcome {
        retrievability_before: r,
        stability_days: round6(new_st),
        peak_stability_days: round6(new_peak),
        difficulty: round6(new_df),
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct SrsNeedOutcome {
    pub retrievability: f64,
    pub srs_urgency: f64,
    pub effective_need: f64,
    pub unreviewed_neutral: bool,
}

pub fn srs_need_score(
    base_need: f64,
    reps: u32,
    stability_days: Option<f64>,
    last_review_ts: Option<i64>,
    now_ts: i64,
) -> Result<SrsNeedOutcome> {
    let need = check_finite_nonneg(base_need, "episode.need")?;
    if reps == 0 || stability_days.is_none() || last_review_ts.is_none() {
        return Ok(SrsNeedOutcome {
            retrievability: 1.0,
            srs_urgency: 0.0,
            effective_need: round8(need),
            unreviewed_neutral: true,
        });
    }
    let st =
        check_finite_nonneg(stability_days.expect("checked"), "episode.stability_days")?.max(0.01);
    let last_ts = last_review_ts.expect("checked");
    let elapsed_s = ((now_ts.saturating_sub(last_ts)).max(0)) as f64;
    let r = fsrs_retrievability(elapsed_s, st)?;
    let urgency = round8(1.0 - r);
    let eff_need = round8(need * (1.0 + urgency));
    Ok(SrsNeedOutcome {
        retrievability: r,
        srs_urgency: urgency,
        effective_need: eff_need,
        unreviewed_neutral: false,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoherenceOutcome {
    pub unbounded: f64,
    pub bounded: f64,
    pub saturation_n: f64,
    pub cycle_density_honest_zero: bool,
}

pub fn compute_bounded_coherence(
    active_items: usize,
    importance_density: f64,
    namespace_breadth: usize,
    category_variety: usize,
    cycle_density: f64,
) -> Result<CoherenceOutcome> {
    let imp = check_finite_nonneg(importance_density, "importance_density")?.clamp(0.0, 1.0);
    let cyc = check_finite_nonneg(cycle_density, "cycle_density")?.clamp(0.0, 1.0);
    let breadth_term = 1.0 + (namespace_breadth as f64).ln_1p();
    let variety_term = 1.0 + (category_variety as f64).ln_1p();
    let imp_term = 1.0 + imp;
    let cyc_term = 1.0 + cyc;
    let unbounded = (active_items as f64) * breadth_term * variety_term * imp_term * cyc_term;
    let bounded = if unbounded > 0.0 {
        unbounded / (unbounded + COHERENCE_SATURATION_N)
    } else {
        0.0
    };
    Ok(CoherenceOutcome {
        unbounded: round6(unbounded),
        bounded: round8(bounded),
        saturation_n: COHERENCE_SATURATION_N,
        cycle_density_honest_zero: cyc == 0.0,
    })
}

pub fn normalize_vec(vec: &[f64], expected_dim: usize, label: &str) -> Result<Vec<f64>> {
    if vec.len() != expected_dim {
        return Err(SleepRsiError::validation(
            "dim_mismatch",
            format!("{label} dim {} != expected {expected_dim}", vec.len()),
        ));
    }
    let mut sq = 0.0_f64;
    for (i, &v) in vec.iter().enumerate() {
        check_finite(v, &format!("{label}[{i}]"))?;
        sq += v * v;
    }
    let norm = sq.sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return Err(SleepRsiError::validation(
            "zero_norm_vec",
            format!("{label} has zero or non-finite L2 norm"),
        ));
    }
    Ok(vec.iter().map(|&v| round8(v / norm)).collect())
}

pub fn cosine_sim(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() || a.is_empty() {
        return Err(SleepRsiError::validation(
            "cosine_dim_mismatch",
            format!("Cosine dim mismatch: {} vs {}", a.len(), b.len()),
        ));
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        check_finite(x, "cosine.a")?;
        check_finite(y, "cosine.b")?;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-12 {
        return Ok(0.0);
    }
    Ok(round8((dot / denom).clamp(-1.0, 1.0)))
}

fn text_to_key_vec(text: &str, dim: usize) -> Vec<f64> {
    let mut vec = vec![0.0_f64; dim];
    let tokens: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| {
                matches!(
                    c,
                    '.' | ','
                        | '!'
                        | '?'
                        | ';'
                        | ':'
                        | '"'
                        | '\''
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '{'
                        | '}'
                )
            })
            .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if tokens.is_empty() {
        vec[0] = 1.0;
        return vec;
    }
    for (idx_t, tok) in tokens.iter().enumerate() {
        let h = sha256_bytes(format!("u:{tok}").as_bytes());
        let slot = u32::from_be_bytes([h[0], h[1], h[2], h[3]]) as usize % dim;
        vec[slot] += if (h[4] & 1) == 0 { 1.0 } else { -1.0 };
        if idx_t + 1 < tokens.len() {
            let bg = format!("b:{}_{}", tok, tokens[idx_t + 1]);
            let hb = sha256_bytes(bg.as_bytes());
            let slot_b = u32::from_be_bytes([hb[0], hb[1], hb[2], hb[3]]) as usize % dim;
            vec[slot_b] += if (hb[4] & 1) == 0 { 0.6 } else { -0.6 };
        }
    }
    normalize_vec(&vec, dim, "text_key_vec").unwrap_or_else(|_| {
        let mut fallback = vec![0.0_f64; dim];
        fallback[0] = 1.0;
        fallback
    })
}

// ---------------------------------------------------------------------------
// Data Types & Track A FactoredLoRABlock
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct EpisodeInput {
    pub event_id: String,
    pub text: String,
    pub surprise: f64,
    pub need: f64,
    pub reps: u32,
    pub stability_days: Option<f64>,
    pub last_review_ts: Option<i64>,
    pub group_id: String,
    pub priority_boost: f64,
    pub feature_vector: Option<Vec<f64>>,
    pub is_derived: bool,
    pub origin_kind: String,
    pub writes_facts: bool,
}

impl Default for EpisodeInput {
    fn default() -> Self {
        Self {
            event_id: String::new(),
            text: String::new(),
            surprise: 0.5,
            need: 0.5,
            reps: 0,
            stability_days: None,
            last_review_ts: None,
            group_id: "default".to_string(),
            priority_boost: 0.0,
            feature_vector: None,
            is_derived: false,
            origin_kind: String::new(),
            writes_facts: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SelectedEpisode {
    pub event_id: String,
    pub text: String,
    pub surprise: f64,
    pub need: f64,
    pub priority: f64,
    pub momentum_used: bool,
    pub group_id: String,
    pub feature_vector: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactoredLoraBlock {
    pub block_id: String,
    pub key_vec: Vec<f64>,
    pub rank: usize,
    pub a_mat: Vec<Vec<f64>>,
    pub b_mat: Vec<Vec<f64>>,
    pub alpha: f64,
    pub parent_block_sha256: String,
    pub episode_count: usize,
}

impl FactoredLoraBlock {
    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.b_mat.len() != self.rank || self.b_mat.is_empty() || x.len() != self.b_mat[0].len()
        {
            return Err(SleepRsiError::validation(
                "lora_forward_dim",
                format!(
                    "Track A LoRA input dim mismatch: x={}, rank={}",
                    x.len(),
                    self.rank
                ),
            ));
        }
        let mut r_vec = vec![0.0_f64; self.rank];
        for (i, row) in self.b_mat.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (j, &xv) in x.iter().enumerate() {
                check_finite(xv, "forward.x")?;
                acc += row[j] * xv;
            }
            r_vec[i] = acc;
        }
        let scale = self.alpha / (self.rank as f64);
        let mut out = Vec::with_capacity(self.a_mat.len());
        for a_row in &self.a_mat {
            let mut acc = 0.0_f64;
            for (i, &rv) in r_vec.iter().enumerate() {
                acc += a_row[i] * rv;
            }
            let val = scale * acc;
            check_finite(val, "forward.out")?;
            out.push(val);
        }
        Ok(out)
    }

    pub fn to_json(&self) -> JsonVal {
        let kv = JsonVal::Arr(self.key_vec.iter().map(|&v| JsonVal::Num(v)).collect());
        let amat = JsonVal::Arr(
            self.a_mat
                .iter()
                .map(|r| JsonVal::Arr(r.iter().map(|&c| JsonVal::Num(c)).collect()))
                .collect(),
        );
        let bmat = JsonVal::Arr(
            self.b_mat
                .iter()
                .map(|r| JsonVal::Arr(r.iter().map(|&c| JsonVal::Num(c)).collect()))
                .collect(),
        );
        let meta = json_obj(vec![
            ("episode_count", JsonVal::Int(self.episode_count as i64)),
            (
                "parent_block_sha256",
                JsonVal::Str(self.parent_block_sha256.clone()),
            ),
            ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
            ("writes_facts", JsonVal::Bool(false)),
        ]);
        json_obj(vec![
            ("a_mat", amat),
            ("alpha", JsonVal::Num(self.alpha)),
            ("b_mat", bmat),
            ("block_id", JsonVal::Str(self.block_id.clone())),
            ("key_vec", kv),
            ("kind", JsonVal::Str("factored_lora".to_string())),
            ("payload_meta", meta),
            ("rank", JsonVal::Int(self.rank as i64)),
        ])
    }

    pub fn runtime_payload_sha256(&self) -> String {
        sha256_hex(to_canonical_json(&self.to_json()).as_bytes())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoraManifest {
    pub schema_version: String,
    pub block_id: String,
    pub namespace: String,
    pub session_id: String,
    pub parent_block_sha256: String,
    pub rank: usize,
    pub alpha: f64,
    pub vec_dim: usize,
    pub episode_ids: Vec<String>,
    pub runtime_payload_sha256: String,
    pub block: FactoredLoraBlock,
    pub coherence_bounded: f64,
    pub writes_facts: bool,
    pub zero_llm: bool,
    pub created_utc: String,
    pub block_sha256: String,
    pub signer_key_id: String,
    pub hmac_sha256_hex: String,
}

impl LoraManifest {
    pub fn core_json(&self) -> JsonVal {
        json_obj(vec![
            ("alpha", JsonVal::Num(self.alpha)),
            ("block_id", JsonVal::Str(self.block_id.clone())),
            ("coherence_bounded", JsonVal::Num(self.coherence_bounded)),
            ("created_utc", JsonVal::Str(self.created_utc.clone())),
            (
                "episode_ids",
                JsonVal::Arr(
                    self.episode_ids
                        .iter()
                        .map(|s| JsonVal::Str(s.clone()))
                        .collect(),
                ),
            ),
            ("lora_payload", self.block.to_json()),
            ("namespace", JsonVal::Str(self.namespace.clone())),
            (
                "parent_block_sha256",
                JsonVal::Str(self.parent_block_sha256.clone()),
            ),
            ("rank", JsonVal::Int(self.rank as i64)),
            ("representation", JsonVal::Str("factored_lora".to_string())),
            (
                "runtime_payload_sha256",
                JsonVal::Str(self.runtime_payload_sha256.clone()),
            ),
            ("schema_version", JsonVal::Str(self.schema_version.clone())),
            ("session_id", JsonVal::Str(self.session_id.clone())),
            ("vec_dim", JsonVal::Int(self.vec_dim as i64)),
            ("writes_facts", JsonVal::Bool(self.writes_facts)),
            ("zero_llm", JsonVal::Bool(self.zero_llm)),
        ])
    }

    pub fn signed_envelope_json(&self) -> JsonVal {
        let mut map = match self.core_json() {
            JsonVal::Obj(m) => m,
            _ => BTreeMap::new(),
        };
        map.insert(
            "block_sha256".to_string(),
            JsonVal::Str(self.block_sha256.clone()),
        );
        map.insert(
            "signer_key_id".to_string(),
            JsonVal::Str(self.signer_key_id.clone()),
        );
        JsonVal::Obj(map)
    }

    pub fn verify_integrity(&self, signer_seed: &str) -> std::result::Result<(), String> {
        if self.schema_version != SCHEMA_SLEEP_RSI {
            return Err("invalid_schema_version".to_string());
        }
        if check_hex64(&self.block_sha256, "block_sha256").is_err() {
            return Err("invalid_block_sha256".to_string());
        }
        if check_hex64(&self.parent_block_sha256, "parent_block_sha256").is_err() {
            return Err("invalid_parent_block_sha256".to_string());
        }
        if !matches!(self.rank, 4 | 8 | 16) || self.block.rank != self.rank {
            return Err("invalid_rank".to_string());
        }
        if self.block.b_mat.len() != self.rank || self.block.a_mat.len() != self.vec_dim {
            return Err("lora_dimension_mismatch".to_string());
        }
        let recomputed_block = sha256_hex(to_canonical_json(&self.core_json()).as_bytes());
        if !constant_time_eq(&recomputed_block, &self.block_sha256) {
            return Err("block_sha256_mismatch".to_string());
        }
        let recomputed_runtime = self.block.runtime_payload_sha256();
        if !constant_time_eq(&recomputed_runtime, &self.runtime_payload_sha256) {
            return Err("runtime_payload_sha256_mismatch".to_string());
        }
        let expected_key_id = derive_signer_key_id(signer_seed);
        if !constant_time_eq(&expected_key_id, &self.signer_key_id) {
            return Err("signer_key_id_mismatch".to_string());
        }
        let key = derive_signer_key(signer_seed);
        let expected_hmac = hmac_sha256_hex(
            &key,
            to_canonical_json(&self.signed_envelope_json()).as_bytes(),
        );
        if !constant_time_eq(&expected_hmac, &self.hmac_sha256_hex) {
            return Err("hmac_signature_invalid".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShadowEvalOutcome {
    pub status: String,
    pub shadow_passed: bool,
    pub deferred_due_to_load: bool,
    pub loadavg1: f64,
    pub max_loadavg: f64,
    pub sig_verified: bool,
    pub runtime_hash_verified: bool,
    pub probes_checked: usize,
    pub max_delta_norm: f64,
    pub min_delta_norm: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreemptionOutcome {
    pub preempted: bool,
    pub preempt_latency_ms: f64,
    pub within_25ms_budget: bool,
    pub checkpoint_saved: bool,
    pub resume_step: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsolidationStatus {
    Staged,
    ShadowDeferred,
    Preempted,
}

#[derive(Debug, Clone)]
pub struct ConsolidationOutcome {
    pub schema_version: &'static str,
    pub mode: &'static str,
    pub status: ConsolidationStatus,
    pub selected_count: usize,
    pub parent_block_sha256: String,
    pub candidate_block_sha256: Option<String>,
    pub candidate_manifest: Option<LoraManifest>,
    pub shadow_eval: ShadowEvalOutcome,
    pub promoted: bool,
    pub zero_llm: bool,
    pub deleted_count: usize,
    pub preemption: PreemptionOutcome,
}

// ---------------------------------------------------------------------------
// NightlyLiquidLoraConsolidator
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct NightlyLiquidLoraConsolidator {
    pub state_dir: PathBuf,
    pub rank: usize,
    pub alpha: f64,
    pub vec_dim: usize,
    pub max_loadavg: f64,
    pub max_lora_delta_norm: f64,
    pub namespace: String,
    pub namespace_cap: usize,
    pub signer_seed: String,
}

impl NightlyLiquidLoraConsolidator {
    pub fn new(state_dir: &Path) -> Result<Self> {
        Self::with_params(
            state_dir,
            DEFAULT_LORA_RANK,
            DEFAULT_LORA_ALPHA,
            DEFAULT_LORA_DIM,
            DEFAULT_MAX_LOADAVG,
            DEFAULT_MAX_LORA_DELTA_NORM,
            "nightly_lora",
            DEFAULT_NAMESPACE_CAP,
            "stage2-continual-lora-local",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_params(
        state_dir: &Path,
        rank: usize,
        alpha: f64,
        vec_dim: usize,
        max_loadavg: f64,
        max_lora_delta_norm: f64,
        namespace: &str,
        namespace_cap: usize,
        signer_seed: &str,
    ) -> Result<Self> {
        let clean_dir = assert_plane1_bridge_dir(state_dir)?;
        if !matches!(rank, 4 | 8 | 16) {
            return Err(SleepRsiError::validation(
                "invalid_lora_rank",
                format!("Track A LoRA rank must be in {{4, 8, 16}}, got {rank}"),
            ));
        }
        let clean_alpha = check_finite_nonneg(alpha, "alpha")?;
        if clean_alpha <= 0.0 {
            return Err(SleepRsiError::validation(
                "invalid_alpha",
                "alpha must be > 0.0",
            ));
        }
        if !(4..=512).contains(&vec_dim) {
            return Err(SleepRsiError::validation(
                "invalid_vec_dim",
                format!("vec_dim must be in 4..=512, got {vec_dim}"),
            ));
        }
        let clean_load = check_finite_nonneg(max_loadavg, "max_loadavg")?;
        if clean_load <= 0.0 {
            return Err(SleepRsiError::validation(
                "invalid_max_loadavg",
                "max_loadavg must be > 0.0",
            ));
        }
        let clean_norm = check_finite_nonneg(max_lora_delta_norm, "max_lora_delta_norm")?;
        let clean_ns = check_safe_ns(namespace, "namespace")?;
        if namespace_cap == 0 {
            return Err(SleepRsiError::validation(
                "invalid_cap",
                "namespace_cap must be >= 1",
            ));
        }
        Ok(Self {
            state_dir: clean_dir,
            rank,
            alpha: clean_alpha,
            vec_dim,
            max_loadavg: clean_load,
            max_lora_delta_norm: clean_norm,
            namespace: clean_ns,
            namespace_cap,
            signer_seed: signer_seed.to_string(),
        })
    }

    pub fn active_block_sha256(&self) -> Result<String> {
        with_sovereign_lock(&self.state_dir, true, |dir| {
            let head_path = dir.join(ACTIVE_HEAD_FILENAME);
            if fs::symlink_metadata(&head_path).is_ok() {
                let _ = read_json_0600_strict(&head_path)?;
            }
            let (rows, _) = read_committed_jsonl_0600(&dir.join(RATCHET_LEDGER_FILENAME))?;
            if let Some(last) = rows.last() {
                let bsha = last
                    .get("active_block_sha256_after")
                    .ok_or_else(|| {
                        SleepRsiError::security(
                            "missing_committed_active_sha256",
                            "ratchet_ledger missing active_block_sha256_after",
                        )
                    })?
                    .as_str("ratchet_ledger.active_block_sha256_after")?;
                return check_hex64(bsha, "ratchet_ledger.active_block_sha256_after");
            }
            Ok(GENESIS_HASH.to_string())
        })
    }

    pub fn select_episodes(
        &self,
        episodes: &[EpisodeInput],
        now_ts: i64,
        max_items: usize,
        include_red_regressions: bool,
    ) -> Result<Vec<SelectedEpisode>> {
        if max_items == 0 || max_items > RECALL_K {
            return Err(SleepRsiError::validation(
                "invalid_max_items",
                format!("max_items must be in 1..={RECALL_K}, got {max_items}"),
            ));
        }

        let mut combined: Vec<SelectedEpisode> = Vec::new();
        let red_path = self.state_dir.join(RED_REGRESSION_FILENAME);
        if include_red_regressions && fs::symlink_metadata(&red_path).is_ok() {
            let reg_rows = with_sovereign_lock(&self.state_dir, true, |dir| {
                read_jsonl_0600(&dir.join(RED_REGRESSION_FILENAME))
            })?;
            let start = reg_rows.len().saturating_sub(16);
            for (idx, r) in reg_rows[start..].iter().enumerate() {
                let rid = r
                    .get("regression_id")
                    .and_then(|v| match v {
                        JsonVal::Str(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .unwrap_or("unknown");
                let cat = r
                    .get("category")
                    .and_then(|v| match v {
                        JsonVal::Str(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .unwrap_or("general");
                let eid = format!("redreg_{rid}_{idx}");
                let txt = format!("Replay prevented regression category {cat}");
                let need = 1.25;
                combined.push(SelectedEpisode {
                    event_id: eid,
                    text: txt,
                    surprise: 1.0,
                    need,
                    priority: round8(1.0 * need),
                    momentum_used: false,
                    group_id: format!("redreg_{cat}"),
                    feature_vector: None,
                });
            }
        }

        for (idx, ep) in episodes.iter().enumerate() {
            // Anti-self-consumption: never feed derived outputs or fact writers back into consolidation.
            if ep.is_derived || ep.origin_kind == "derived_candidate" || ep.writes_facts {
                continue;
            }
            let eid = check_safe_id(&ep.event_id, &format!("episodes[{idx}].event_id"))?;
            let clean_text = sanitize_clean_text(&ep.text, &format!("episodes[{idx}].text"), 240)?;
            let surprise =
                check_finite_nonneg(ep.surprise, &format!("episodes[{idx}].surprise"))?.min(1.0);
            let srs = srs_need_score(
                ep.need,
                ep.reps,
                ep.stability_days,
                ep.last_review_ts,
                now_ts,
            )?;
            let boost = check_finite_nonneg(
                ep.priority_boost,
                &format!("episodes[{idx}].priority_boost"),
            )?
            .min(0.5);
            let eff_need = srs.effective_need + boost;
            let priority = round8(surprise * eff_need);
            let fvec = match &ep.feature_vector {
                Some(v) => Some(normalize_vec(
                    v,
                    self.vec_dim,
                    &format!("episodes[{idx}].feature_vector"),
                )?),
                None => None,
            };
            combined.push(SelectedEpisode {
                event_id: eid,
                text: clean_text,
                surprise,
                need: eff_need,
                priority,
                momentum_used: false,
                group_id: ep.group_id.clone(),
                feature_vector: fvec,
            });
        }

        combined.sort_by(|a, b| {
            b.priority
                .total_cmp(&a.priority)
                .then_with(|| b.surprise.total_cmp(&a.surprise))
                .then_with(|| a.event_id.cmp(&b.event_id))
        });
        combined.truncate(max_items);
        Ok(combined)
    }

    fn build_lora_block(
        &self,
        block_id: &str,
        selected: &[SelectedEpisode],
        parent_block_sha256: &str,
    ) -> Result<FactoredLoraBlock> {
        if selected.is_empty() {
            return Err(SleepRsiError::validation(
                "empty_episodes",
                "Cannot synthesize Track A LoRA candidate from 0 episodes",
            ));
        }

        let mut vecs = Vec::with_capacity(selected.len());
        let mut weights = Vec::with_capacity(selected.len());
        for ep in selected {
            let v = match &ep.feature_vector {
                Some(fv) => fv.clone(),
                None => text_to_key_vec(&ep.text, self.vec_dim),
            };
            vecs.push(v);
            weights.push(ep.priority.max(0.01));
        }

        let w_sum: f64 = weights.iter().sum();
        let mut key_raw = vec![0.0_f64; self.vec_dim];
        for (v, &w) in vecs.iter().zip(weights.iter()) {
            let scale = w / w_sum;
            for c in 0..self.vec_dim {
                key_raw[c] += scale * v[c];
            }
        }
        let key_vec = normalize_vec(&key_raw, self.vec_dim, "key_vec")?;

        let inv_sqrt_r = 1.0 / (self.rank as f64).sqrt();
        let mut b_mat = Vec::with_capacity(self.rank);
        let mut a_cols = Vec::with_capacity(self.rank);
        for r_idx in 0..self.rank {
            let src = &vecs[r_idx % vecs.len()];
            let sign = if r_idx % 2 == 0 { 1.0 } else { -1.0 };
            let shift = (r_idx * 3) % self.vec_dim;
            let b_row: Vec<f64> = (0..self.vec_dim)
                .map(|c| round6((sign * src[(c + shift) % self.vec_dim]) * inv_sqrt_r))
                .collect();
            b_mat.push(b_row);

            let a_col: Vec<f64> = (0..self.vec_dim)
                .map(|c| round6((key_vec[(c + r_idx) % self.vec_dim] * 0.25) * inv_sqrt_r))
                .collect();
            a_cols.push(a_col);
        }

        let mut a_mat = vec![vec![0.0_f64; self.rank]; self.vec_dim];
        for (row, a_row) in a_mat.iter_mut().enumerate() {
            for (r, a_col) in a_cols.iter().enumerate() {
                a_row[r] = a_col[row];
            }
        }

        Ok(FactoredLoraBlock {
            block_id: block_id.to_string(),
            key_vec,
            rank: self.rank,
            a_mat,
            b_mat,
            alpha: self.alpha,
            parent_block_sha256: parent_block_sha256.to_string(),
            episode_count: selected.len(),
        })
    }

    pub fn evaluate_shadow(
        &self,
        manifest: &LoraManifest,
        probe_vectors: Option<&[Vec<f64>]>,
        loadavg_override: Option<f64>,
    ) -> Result<ShadowEvalOutcome> {
        let cur_load = match loadavg_override {
            Some(v) => check_finite_nonneg(v, "loadavg1")?,
            None => current_loadavg1(),
        };
        if cur_load > self.max_loadavg {
            return Ok(ShadowEvalOutcome {
                status: "shadow_deferred".to_string(),
                shadow_passed: false,
                deferred_due_to_load: true,
                loadavg1: round6(cur_load),
                max_loadavg: self.max_loadavg,
                sig_verified: false,
                runtime_hash_verified: false,
                probes_checked: 0,
                max_delta_norm: 0.0,
                min_delta_norm: 0.0,
            });
        }

        let integrity_ok = manifest.verify_integrity(&self.signer_seed).is_ok();
        let hash_ok = constant_time_eq(
            &manifest.block.runtime_payload_sha256(),
            &manifest.runtime_payload_sha256,
        );

        let default_probe = vec![manifest.block.key_vec.clone()];
        let probes_slice = probe_vectors.unwrap_or(&default_probe);
        let limit = probes_slice.len().min(RECALL_K);

        let mut max_norm = 0.0_f64;
        let mut min_norm = f64::INFINITY;
        for (idx, pv) in probes_slice[..limit].iter().enumerate() {
            let np = normalize_vec(pv, self.vec_dim, &format!("shadow_probe[{idx}]"))?;
            let delta = manifest.block.forward(&np)?;
            let dnorm: f64 = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
            check_finite(dnorm, "shadow_delta_norm")?;
            max_norm = max_norm.max(dnorm);
            min_norm = min_norm.min(dnorm);
        }

        let norm_ok = max_norm > 0.0 && max_norm <= self.max_lora_delta_norm;
        let passed = integrity_ok && hash_ok && norm_ok;
        Ok(ShadowEvalOutcome {
            status: if passed {
                "shadow_passed"
            } else {
                "shadow_failed"
            }
            .to_string(),
            shadow_passed: passed,
            deferred_due_to_load: false,
            loadavg1: round6(cur_load),
            max_loadavg: self.max_loadavg,
            sig_verified: integrity_ok,
            runtime_hash_verified: hash_ok,
            probes_checked: limit,
            max_delta_norm: round6(max_norm),
            min_delta_norm: round6(if min_norm.is_infinite() {
                0.0
            } else {
                min_norm
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_consolidation_cycle(
        &self,
        episodes: &[EpisodeInput],
        session_id: &str,
        now_ts: i64,
        wake_flag: Option<Arc<AtomicBool>>,
        resume: bool,
        step_hook: Option<&dyn Fn(&str)>,
        loadavg_override: Option<f64>,
        go: bool,
    ) -> Result<ConsolidationOutcome> {
        if go {
            require_write_allowed("NightlyLiquidLoraConsolidator::run_consolidation_cycle")?;
        }
        let sid = check_safe_id(session_id, "session_id")?;

        let parent_sha = self.active_block_sha256()?;
        let mut completed_steps: BTreeSet<String> = BTreeSet::new();
        let cp_path = self.state_dir.join(LORA_CHECKPOINT_FILENAME);
        if resume && fs::symlink_metadata(&cp_path).is_ok() {
            let prev_cp = with_sovereign_lock(&self.state_dir, true, |dir| {
                read_json_0600_strict(&dir.join(LORA_CHECKPOINT_FILENAME))
            })?;
            let obj = prev_cp.as_obj("checkpoint")?;
            let st_val = obj.get("status").and_then(|v| match v {
                JsonVal::Str(s) => Some(s.as_str()),
                _ => None,
            });
            let sid_val = obj.get("session_id").and_then(|v| match v {
                JsonVal::Str(s) => Some(s.as_str()),
                _ => None,
            });
            let psha_val = obj.get("parent_block_sha256").and_then(|v| match v {
                JsonVal::Str(s) => Some(s.as_str()),
                _ => None,
            });
            if st_val == Some("preempted")
                && sid_val == Some(sid.as_str())
                && psha_val == Some(parent_sha.as_str())
            {
                if let Some(JsonVal::Arr(arr)) = obj.get("completed_steps") {
                    for item in arr {
                        if let JsonVal::Str(s) = item {
                            completed_steps.insert(s.clone());
                        }
                    }
                }
            }
        }
        let mut selected: Vec<SelectedEpisode> = Vec::new();
        let mut block: Option<FactoredLoraBlock> = None;
        let mut manifest: Option<LoraManifest> = None;
        let mut shadow_eval = ShadowEvalOutcome {
            status: "not_run".to_string(),
            shadow_passed: false,
            deferred_due_to_load: false,
            loadavg1: 0.0,
            max_loadavg: self.max_loadavg,
            sig_verified: false,
            runtime_hash_verified: false,
            probes_checked: 0,
            max_delta_norm: 0.0,
            min_delta_norm: 0.0,
        };

        let mut preempted = false;
        let mut preempt_latency_ms = 0.0;
        let mut resume_step: Option<String> = None;
        let mut checkpoint_saved = false;

        let check_wake = |next_step: &str,
                          completed: &BTreeSet<String>,
                          preempted: &mut bool,
                          preempt_latency_ms: &mut f64,
                          resume_step: &mut Option<String>,
                          checkpoint_saved: &mut bool|
         -> Result<bool> {
            if let Some(flag) = &wake_flag {
                if flag.load(Ordering::Acquire) {
                    let t0 = Instant::now();
                    *preempted = true;
                    *resume_step = Some(next_step.to_string());
                    let cp = json_obj(vec![
                        (
                            "completed_steps",
                            JsonVal::Arr(
                                completed.iter().map(|s| JsonVal::Str(s.clone())).collect(),
                            ),
                        ),
                        ("parent_block_sha256", JsonVal::Str(parent_sha.clone())),
                        ("resume_step", JsonVal::Str(next_step.to_string())),
                        ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
                        ("session_id", JsonVal::Str(sid.clone())),
                        ("status", JsonVal::Str("preempted".to_string())),
                        ("updated_utc", JsonVal::Str(utc_now_iso())),
                    ]);
                    // Measure true end-to-end wall-clock wake acknowledgement latency including lock wait and checkpoint persistence.
                    if go {
                        with_sovereign_lock(&self.state_dir, false, |dir| {
                            atomic_write_json_0600_nosync(&dir.join(LORA_CHECKPOINT_FILENAME), &cp)
                        })?;
                        *checkpoint_saved = true;
                    }
                    *preempt_latency_ms = round6(t0.elapsed().as_secs_f64() * 1000.0);
                    return Ok(true);
                }
            }
            Ok(false)
        };

        for (idx, step) in CONSOLIDATION_STEPS.iter().enumerate() {
            let skip_completed = completed_steps.contains(*step);
            if !skip_completed {
                if check_wake(
                    step,
                    &completed_steps,
                    &mut preempted,
                    &mut preempt_latency_ms,
                    &mut resume_step,
                    &mut checkpoint_saved,
                )? {
                    break;
                }
                if let Some(hook) = step_hook {
                    hook(step);
                }
                if check_wake(
                    step,
                    &completed_steps,
                    &mut preempted,
                    &mut preempt_latency_ms,
                    &mut resume_step,
                    &mut checkpoint_saved,
                )? {
                    break;
                }
            }

            match *step {
                "select_episodes" => {
                    selected = self.select_episodes(episodes, now_ts, RECALL_K, true)?;
                }
                "synthesize_lora" => {
                    if selected.is_empty() {
                        selected = self.select_episodes(episodes, now_ts, RECALL_K, true)?;
                    }
                    let ep_join = selected
                        .iter()
                        .map(|e| e.event_id.as_str())
                        .collect::<Vec<_>>()
                        .join("|");
                    let bid_seed = format!("{sid}|{now_ts}|{parent_sha}|{ep_join}");
                    let bid = format!("lora_{}", &sha256_hex(bid_seed.as_bytes())[..20]);
                    block = Some(self.build_lora_block(&bid, &selected, &parent_sha)?);
                }
                "sign_manifest" => {
                    let blk = block.as_ref().ok_or_else(|| {
                        SleepRsiError::validation(
                            "missing_block",
                            "LoRA block missing before sign_manifest",
                        )
                    })?;
                    let runtime_sha = blk.runtime_payload_sha256();
                    let groups: BTreeSet<&str> =
                        selected.iter().map(|e| e.group_id.as_str()).collect();
                    let coh = compute_bounded_coherence(
                        selected.len(),
                        0.5,
                        groups.len().max(1),
                        2,
                        0.0,
                    )?;
                    let mut m = LoraManifest {
                        schema_version: SCHEMA_SLEEP_RSI.to_string(),
                        block_id: blk.block_id.clone(),
                        namespace: self.namespace.clone(),
                        session_id: sid.clone(),
                        parent_block_sha256: parent_sha.clone(),
                        rank: self.rank,
                        alpha: self.alpha,
                        vec_dim: self.vec_dim,
                        episode_ids: selected.iter().map(|e| e.event_id.clone()).collect(),
                        runtime_payload_sha256: runtime_sha,
                        block: blk.clone(),
                        coherence_bounded: coh.bounded,
                        writes_facts: false,
                        zero_llm: true,
                        created_utc: utc_now_iso(),
                        block_sha256: String::new(),
                        signer_key_id: derive_signer_key_id(&self.signer_seed),
                        hmac_sha256_hex: String::new(),
                    };
                    m.block_sha256 = sha256_hex(to_canonical_json(&m.core_json()).as_bytes());
                    let key = derive_signer_key(&self.signer_seed);
                    m.hmac_sha256_hex = hmac_sha256_hex(
                        &key,
                        to_canonical_json(&m.signed_envelope_json()).as_bytes(),
                    );
                    manifest = Some(m);
                }
                "shadow_eval" => {
                    let m = manifest.as_ref().ok_or_else(|| {
                        SleepRsiError::validation(
                            "missing_manifest",
                            "Manifest missing before shadow_eval",
                        )
                    })?;
                    shadow_eval = self.evaluate_shadow(m, None, loadavg_override)?;
                }
                "stage_candidate" if !skip_completed && go && !shadow_eval.deferred_due_to_load => {
                    let m = manifest.as_ref().ok_or_else(|| {
                        SleepRsiError::validation(
                            "missing_manifest",
                            "Manifest missing before stage",
                        )
                    })?;
                    with_sovereign_lock(&self.state_dir, false, |dir| {
                        enforce_ns_cap(
                            dir,
                            LORA_LEDGER_FILENAME,
                            &self.namespace,
                            1,
                            self.namespace_cap,
                        )?;
                        let mut map = match m.signed_envelope_json() {
                            JsonVal::Obj(obj) => obj,
                            _ => BTreeMap::new(),
                        };
                        map.insert(
                            "hmac_sha256_hex".to_string(),
                            JsonVal::Str(m.hmac_sha256_hex.clone()),
                        );
                        map.insert("promoted".to_string(), JsonVal::Bool(false));
                        map.insert(
                            "shadow_passed".to_string(),
                            JsonVal::Bool(shadow_eval.shadow_passed),
                        );
                        map.insert(
                            "status".to_string(),
                            JsonVal::Str(shadow_eval.status.clone()),
                        );
                        append_jsonl_0600(&dir.join(LORA_LEDGER_FILENAME), &JsonVal::Obj(map))
                    })?;
                }
                _ => {}
            }

            if !skip_completed {
                completed_steps.insert((*step).to_string());
                let nxt_label = if idx + 1 >= CONSOLIDATION_STEPS.len() {
                    "completed"
                } else {
                    CONSOLIDATION_STEPS[idx + 1]
                };
                if check_wake(
                    nxt_label,
                    &completed_steps,
                    &mut preempted,
                    &mut preempt_latency_ms,
                    &mut resume_step,
                    &mut checkpoint_saved,
                )? {
                    break;
                }
            }
        }

        if !preempted && go && fs::symlink_metadata(&cp_path).is_ok() {
            let done_cp = json_obj(vec![
                (
                    "completed_steps",
                    JsonVal::Arr(
                        completed_steps
                            .iter()
                            .map(|s| JsonVal::Str(s.clone()))
                            .collect(),
                    ),
                ),
                ("parent_block_sha256", JsonVal::Str(parent_sha.clone())),
                ("resume_step", JsonVal::Null),
                ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
                ("session_id", JsonVal::Str(sid)),
                ("status", JsonVal::Str("completed".to_string())),
                ("updated_utc", JsonVal::Str(utc_now_iso())),
            ]);
            with_sovereign_lock(&self.state_dir, false, |dir| {
                atomic_write_json_0600(&dir.join(LORA_CHECKPOINT_FILENAME), &done_cp)
            })?;
        }

        let status = if preempted {
            ConsolidationStatus::Preempted
        } else if shadow_eval.deferred_due_to_load {
            ConsolidationStatus::ShadowDeferred
        } else {
            ConsolidationStatus::Staged
        };

        Ok(ConsolidationOutcome {
            schema_version: SCHEMA_SLEEP_RSI,
            mode: if go { "committed" } else { "dry_run" },
            status,
            selected_count: selected.len(),
            parent_block_sha256: parent_sha,
            candidate_block_sha256: manifest.as_ref().map(|m| m.block_sha256.clone()),
            candidate_manifest: manifest,
            shadow_eval,
            promoted: false,
            zero_llm: true,
            deleted_count: 0,
            preemption: PreemptionOutcome {
                preempted,
                preempt_latency_ms,
                within_25ms_budget: preempt_latency_ms < DEFAULT_WAKE_BUDGET_MS,
                checkpoint_saved,
                resume_step,
            },
        })
    }
}
