// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! RsiBenchmarkRatchet: RSI Layer 4 strict per-category no-regression gate,
//! matched-sham control, deterministic BRIEF-42 anti-circularity, bounded coherence,
//! atomic active-head promotion, and automatic rollback + permanent RED regressions.

use crate::consolidator::{
    LoraManifest, ShadowEvalOutcome, ACTIVE_HEAD_FILENAME, LORA_LEDGER_FILENAME,
    RATCHET_LEDGER_FILENAME, RED_REGRESSION_FILENAME,
};
use crate::security::{
    append_jsonl_0600, assert_plane1_bridge_dir, atomic_write_json_0600, check_finite,
    check_finite_nonneg, check_safe_file_meta, check_safe_ns, enforce_ns_cap, json_obj,
    read_committed_jsonl_0600, read_json_0600_strict, read_jsonl_0600,
    recover_jsonl_incomplete_tail, require_write_allowed, sha256_hex, utc_now_iso,
    with_sovereign_lock, JsonVal,
};
use crate::{Result, SleepRsiError, GENESIS_HASH, SCHEMA_RED_REGRESSION, SCHEMA_SLEEP_RSI};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const BRIEF42_MAX_LEXICAL_OVERLAP: f64 = 0.35;

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "how",
    "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "under", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
];

fn round8(v: f64) -> f64 {
    (v * 1e8).round() / 1e8
}

#[derive(Debug, Clone, PartialEq)]
pub enum CategoryResult {
    Counts {
        baseline_passed: usize,
        baseline_total: usize,
        candidate_passed: usize,
        candidate_total: usize,
    },
    Scores {
        baseline_score: f64,
        candidate_score: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RatchetDecision {
    Promoted,
    RolledBack,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RedRegressionRow {
    pub schema_version: &'static str,
    pub regression_id: String,
    pub namespace: String,
    pub category: String,
    pub baseline_score: f64,
    pub candidate_score: f64,
    pub drop: f64,
    pub candidate_block_sha256: String,
    pub parent_block_sha256: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Brief42Outcome {
    pub passed: bool,
    pub failures: Vec<String>,
    pub max_observed_overlap: f64,
    pub shuf_delta: f64,
}

#[derive(Debug, Clone)]
pub struct RatchetOutcome {
    pub schema_version: &'static str,
    pub mode: &'static str,
    pub cycle: usize,
    pub decision: RatchetDecision,
    pub passed: bool,
    pub rolled_back: bool,
    pub candidate_block_sha256: String,
    pub parent_block_sha256: String,
    pub active_block_sha256_after: String,
    pub category_deltas: BTreeMap<String, f64>,
    pub mean_delta: f64,
    pub sham_delta: f64,
    pub sham_margin: f64,
    pub brief42_passed: bool,
    pub shuf_delta: f64,
    pub coherence_bounded: f64,
    pub failures: Vec<String>,
    pub red_regressions_appended: usize,
    pub red_regression_rows: Vec<RedRegressionRow>,
    pub deleted_count: usize,
}

pub fn run_shuf_control(paired_scores: &[(f64, bool)], seed: u64) -> (f64, f64) {
    if paired_scores.is_empty() {
        return (0.0, 0.0);
    }
    let mut labels: Vec<bool> = paired_scores.iter().map(|&(_, lbl)| lbl).collect();
    let mut state = if seed == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        seed
    };
    if labels.len() > 1 {
        for i in (1..labels.len()).rev() {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let j = (z as usize) % (i + 1);
            labels.swap(i, j);
        }
    }

    let mean_hit = |lbls: &[bool]| -> f64 {
        let sum: f64 = paired_scores
            .iter()
            .zip(lbls.iter())
            .map(|(&(sc, _), &lbl)| if lbl { sc } else { (1.0 - sc) * 0.2 })
            .sum();
        round8(sum / (paired_scores.len() as f64))
    };

    let orig: Vec<bool> = paired_scores.iter().map(|&(_, l)| l).collect();
    (mean_hit(&orig), mean_hit(&labels))
}

fn content_tokens(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut buf = String::new();
    let flush = |b: &mut String, set: &mut BTreeSet<String>| {
        if !b.is_empty() {
            let tok = b.to_ascii_lowercase();
            if !STOPWORDS.contains(&tok.as_str()) {
                set.insert(tok);
            }
            b.clear();
        }
    };
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            buf.push(ch);
        } else {
            flush(&mut buf, &mut out);
        }
    }
    flush(&mut buf, &mut out);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_brief42_anticircularity(
    items: &[(String, String)],
    generator_id: &str,
    judge_id: &str,
    generator_family: &str,
    judge_family: &str,
    writes_facts: bool,
    frozen_real_heldout: bool,
    heldout_split_id: &str,
    candidate_score: f64,
    shuffled_gold_null_score: f64,
) -> Brief42Outcome {
    let mut failures = Vec::new();
    let mut max_obs = 0.0_f64;

    if items.is_empty() {
        failures.push("rule1_empty_items".to_string());
    } else {
        for (idx, (q, g)) in items.iter().enumerate() {
            let qt = content_tokens(q);
            let gt = content_tokens(g);
            if qt.is_empty() || gt.is_empty() {
                failures.push(format!("rule1_unscorable_{idx}"));
                continue;
            }
            let inter = qt.intersection(&gt).count();
            let union = qt.union(&gt).count();
            let overlap = round8((inter as f64) / (union as f64));
            if overlap > max_obs {
                max_obs = overlap;
            }
            if overlap >= BRIEF42_MAX_LEXICAL_OVERLAP {
                failures.push(format!("rule1_high_lexical_overlap_{idx}:{overlap}"));
            }
        }
    }

    let gen_id = generator_id.trim().to_ascii_lowercase();
    let jdg_id = judge_id.trim().to_ascii_lowercase();
    let gen_fam = generator_family.trim().to_ascii_lowercase();
    let jdg_fam = judge_family.trim().to_ascii_lowercase();
    if gen_id.is_empty() || jdg_id.is_empty() || gen_id == jdg_id {
        failures.push("rule2_generator_equals_or_missing_judge".to_string());
    }
    if gen_fam.is_empty() || jdg_fam.is_empty() || gen_fam == jdg_fam {
        failures.push("rule2_same_judge_family".to_string());
    }

    if writes_facts {
        failures.push("rule3_writes_facts_forbidden".to_string());
    }

    let shuf_delta = round8(candidate_score - shuffled_gold_null_score);
    if !frozen_real_heldout || heldout_split_id.trim().is_empty() {
        failures.push("rule4_not_frozen_real_heldout".to_string());
    } else if !(candidate_score.is_finite()
        && shuffled_gold_null_score.is_finite()
        && candidate_score > shuffled_gold_null_score)
    {
        failures.push("rule4_did_not_beat_shuffled_null".to_string());
    }

    Brief42Outcome {
        passed: failures.is_empty(),
        failures,
        max_observed_overlap: max_obs,
        shuf_delta,
    }
}

#[derive(Debug, Clone)]
pub struct RsiBenchmarkRatchet {
    pub state_dir: PathBuf,
    pub namespace: String,
    pub namespace_cap: usize,
    pub min_sham_margin: f64,
    pub signer_seed: String,
}

fn row_str(row: &BTreeMap<String, JsonVal>, key: &str) -> Option<String> {
    row.get(key).and_then(|v| match v {
        JsonVal::Str(s) => Some(s.clone()),
        _ => None,
    })
}

fn row_usize(row: &BTreeMap<String, JsonVal>, key: &str) -> Option<usize> {
    row.get(key).and_then(|v| match v {
        JsonVal::Int(n) if *n >= 0 => Some(*n as usize),
        _ => None,
    })
}

fn derive_committed_head_fields(
    rows: &[BTreeMap<String, JsonVal>],
) -> (String, String, String, usize) {
    if let Some(last) = rows.last() {
        let active_sha =
            row_str(last, "active_block_sha256_after").unwrap_or_else(|| GENESIS_HASH.to_string());
        let decision = row_str(last, "decision").unwrap_or_else(|| "PROMOTED".to_string());
        let parent_sha = if decision == "ROLLED_BACK" {
            row_str(last, "parent_after_sha256")
                .or_else(|| row_str(last, "parent_block_sha256"))
                .unwrap_or_else(|| GENESIS_HASH.to_string())
        } else {
            row_str(last, "parent_block_sha256").unwrap_or_else(|| GENESIS_HASH.to_string())
        };
        let block_id = row_str(last, "block_id_after").unwrap_or_else(|| {
            if active_sha == GENESIS_HASH {
                "genesis".to_string()
            } else {
                format!("blk_{}", &active_sha[..12.min(active_sha.len())])
            }
        });
        let cycle = row_usize(last, "cycle").unwrap_or(rows.len());
        (active_sha, parent_sha, block_id, cycle)
    } else {
        (
            GENESIS_HASH.to_string(),
            GENESIS_HASH.to_string(),
            "genesis".to_string(),
            0,
        )
    }
}

fn recover_committed_ratchet_state_locked(dir: &Path) -> Result<Vec<BTreeMap<String, JsonVal>>> {
    let ratchet_path = dir.join(RATCHET_LEDGER_FILENAME);
    let red_path = dir.join(RED_REGRESSION_FILENAME);
    let lora_path = dir.join(LORA_LEDGER_FILENAME);
    let _ = recover_jsonl_incomplete_tail(&ratchet_path)?;
    let _ = recover_jsonl_incomplete_tail(&red_path)?;
    let _ = recover_jsonl_incomplete_tail(&lora_path)?;

    let committed_rows = read_jsonl_0600(&ratchet_path)?;
    let head_path = dir.join(ACTIVE_HEAD_FILENAME);
    if let Some(last) = committed_rows.last() {
        let (active_sha, parent_sha, block_id, cycle) =
            derive_committed_head_fields(&committed_rows);
        let cur_head_sha = if fs::symlink_metadata(&head_path).is_ok() {
            match read_json_0600_strict(&head_path)? {
                JsonVal::Obj(map) => row_str(&map, "block_sha256"),
                _ => None,
            }
        } else {
            None
        };
        if cur_head_sha.as_deref() != Some(active_sha.as_str()) {
            let mut fields = vec![
                ("block_id", JsonVal::Str(block_id)),
                ("block_sha256", JsonVal::Str(active_sha)),
                ("cycle", JsonVal::Int(cycle as i64)),
                ("parent_block_sha256", JsonVal::Str(parent_sha)),
                ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
                (
                    "updated_utc",
                    JsonVal::Str(row_str(last, "created_utc").unwrap_or_else(utc_now_iso)),
                ),
            ];
            if row_str(last, "decision").as_deref() == Some("ROLLED_BACK") {
                if let Some(cs) = row_str(last, "candidate_block_sha256") {
                    fields.push(("rolled_back_candidate_sha256", JsonVal::Str(cs)));
                }
            }
            atomic_write_json_0600(&head_path, &json_obj(fields))?;
        }
    } else if let Ok(meta) = fs::symlink_metadata(&head_path) {
        check_safe_file_meta(&head_path, &meta)?;
        fs::remove_file(&head_path).map_err(|e| {
            SleepRsiError::io(
                "recover_stale_head_failed",
                format!("{}: {e}", head_path.display()),
            )
        })?;
    }
    Ok(committed_rows)
}

fn is_candidate_staged_and_verified(dir: &Path, candidate: &LoraManifest) -> Result<bool> {
    let (lora_rows, _) = read_committed_jsonl_0600(&dir.join(LORA_LEDGER_FILENAME))?;
    Ok(lora_rows.iter().any(|row| {
        row_str(row, "block_sha256").as_deref() == Some(candidate.block_sha256.as_str())
            && row_str(row, "runtime_payload_sha256").as_deref()
                == Some(candidate.runtime_payload_sha256.as_str())
            && row_str(row, "hmac_sha256_hex").as_deref()
                == Some(candidate.hmac_sha256_hex.as_str())
            && matches!(row.get("shadow_passed"), Some(JsonVal::Bool(true)))
            && row_str(row, "status").as_deref() == Some("shadow_passed")
            && !matches!(row.get("deferred_due_to_load"), Some(JsonVal::Bool(true)))
    }))
}

impl RsiBenchmarkRatchet {
    /// Repair any incomplete uncommitted JSONL tail and reconcile `active_head.json`
    /// directly from committed `ratchet_ledger.jsonl` records.
    pub fn recover_committed_state(&self) -> Result<String> {
        require_write_allowed("RsiBenchmarkRatchet::recover_committed_state")?;
        with_sovereign_lock(&self.state_dir, false, |dir| {
            let rows = recover_committed_ratchet_state_locked(dir)?;
            let (active_sha, _, _, _) = derive_committed_head_fields(&rows);
            Ok(active_sha)
        })
    }

    pub fn new(
        state_dir: &Path,
        namespace: &str,
        namespace_cap: usize,
        min_sham_margin: f64,
    ) -> Result<Self> {
        let clean_dir = assert_plane1_bridge_dir(state_dir)?;
        let ns = check_safe_ns(namespace, "namespace")?;
        if namespace_cap == 0 {
            return Err(SleepRsiError::validation(
                "invalid_cap",
                "namespace_cap must be >= 1",
            ));
        }
        let margin = check_finite_nonneg(min_sham_margin, "min_sham_margin")?;
        Ok(Self {
            state_dir: clean_dir,
            namespace: ns,
            namespace_cap,
            min_sham_margin: margin,
            signer_seed: "stage2-continual-lora-local".to_string(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_commit(
        &self,
        candidate_manifest: &LoraManifest,
        category_results: &BTreeMap<String, CategoryResult>,
        sham_delta: f64,
        heldout_probe_scores: &[(f64, bool)],
        brief42_items: &[(String, String)],
        generator_id: &str,
        judge_id: &str,
        generator_family: &str,
        judge_family: &str,
        frozen_real_heldout: bool,
        heldout_split_id: &str,
        baseline_coherence_bounded: f64,
        shadow_eval: Option<&ShadowEvalOutcome>,
        allow_equal_tie: bool,
        go: bool,
    ) -> Result<RatchetOutcome> {
        if go {
            require_write_allowed("RsiBenchmarkRatchet::evaluate_and_commit")?;
        }
        if category_results.is_empty() {
            return Err(SleepRsiError::validation(
                "empty_categories",
                "category_results must be non-empty",
            ));
        }

        let sham_d = check_finite(sham_delta, "sham_delta")?;
        let base_coh =
            check_finite_nonneg(baseline_coherence_bounded, "baseline_coherence_bounded")?;

        let mut failures: Vec<String> = Vec::new();
        if let Err(reason) = candidate_manifest.verify_integrity(&self.signer_seed) {
            failures.push(format!("manifest:{reason}"));
        }
        match shadow_eval {
            None => failures.push("shadow:missing_shadow_eval".to_string()),
            Some(se) => {
                if se.deferred_due_to_load {
                    failures.push("shadow:shadow_deferred".to_string());
                } else if !se.shadow_passed
                    || !se.sig_verified
                    || !se.runtime_hash_verified
                    || se.probes_checked == 0
                    || se.status != "shadow_passed"
                {
                    failures.push(format!("shadow:{}", se.status));
                }
            }
        }

        let (committed_rows, staged_verified) =
            with_sovereign_lock(&self.state_dir, true, |dir| {
                let head_path = dir.join(ACTIVE_HEAD_FILENAME);
                if fs::symlink_metadata(&head_path).is_ok() {
                    let _ = read_json_0600_strict(&head_path)?;
                }
                let (rows, _) = read_committed_jsonl_0600(&dir.join(RATCHET_LEDGER_FILENAME))?;
                let staged = is_candidate_staged_and_verified(dir, candidate_manifest)?;
                Ok((rows, staged))
            })?;
        let ledger_count = committed_rows.len();
        if !staged_verified {
            failures.push("shadow:unstaged_candidate".to_string());
        }

        let (expected_parent, prev_parent_sha, prev_block_id, _) =
            derive_committed_head_fields(&committed_rows);

        if candidate_manifest.parent_block_sha256 != expected_parent {
            let cp = candidate_manifest
                .parent_block_sha256
                .chars()
                .take(12)
                .collect::<String>();
            let ep = expected_parent.chars().take(12).collect::<String>();
            failures.push(format!("lineage_parent_mismatch:{cp}!={ep}"));
        }

        let mut category_deltas: BTreeMap<String, f64> = BTreeMap::new();
        let mut regressed_categories: Vec<(String, f64, f64, f64)> = Vec::new();
        let mut improved_count: usize = 0;

        for (cat, res) in category_results {
            let (b_score, c_score) = match res {
                CategoryResult::Counts {
                    baseline_passed,
                    baseline_total,
                    candidate_passed,
                    candidate_total,
                } => {
                    if *baseline_total == 0
                        || *candidate_total == 0
                        || *baseline_passed > *baseline_total
                        || *candidate_passed > *candidate_total
                    {
                        return Err(SleepRsiError::validation(
                            "invalid_category_counts",
                            format!("Invalid counts in category {cat}"),
                        ));
                    }
                    (
                        (*baseline_passed as f64) / (*baseline_total as f64),
                        (*candidate_passed as f64) / (*candidate_total as f64),
                    )
                }
                CategoryResult::Scores {
                    baseline_score,
                    candidate_score,
                } => (
                    check_finite_nonneg(*baseline_score, &format!("{cat}.baseline_score"))?,
                    check_finite_nonneg(*candidate_score, &format!("{cat}.candidate_score"))?,
                ),
            };
            let delta = round8(c_score - b_score);
            category_deltas.insert(cat.clone(), delta);
            if delta < 0.0 {
                failures.push(format!("category_regression:{cat}:{delta}"));
                regressed_categories.push((
                    cat.clone(),
                    round8(b_score),
                    round8(c_score),
                    round8(-delta),
                ));
            } else if delta > 0.0 {
                improved_count += 1;
            }
        }

        let mean_delta =
            round8(category_deltas.values().sum::<f64>() / (category_deltas.len() as f64));
        if !allow_equal_tie && improved_count == 0 {
            failures.push("no_category_improved".to_string());
        }
        let sham_margin = round8(mean_delta - sham_d);
        if sham_margin < self.min_sham_margin {
            failures.push(format!(
                "matched_sham_margin:{sham_margin}<{}",
                self.min_sham_margin
            ));
        }

        if candidate_manifest.coherence_bounded < base_coh {
            failures.push(format!(
                "coherence_regression:{}<{base_coh}",
                candidate_manifest.coherence_bounded
            ));
        }

        let (shuf_real, shuf_null) = run_shuf_control(heldout_probe_scores, 20261214);
        let b42 = evaluate_brief42_anticircularity(
            brief42_items,
            generator_id,
            judge_id,
            generator_family,
            judge_family,
            candidate_manifest.writes_facts,
            frozen_real_heldout,
            heldout_split_id,
            shuf_real,
            shuf_null,
        );
        if !b42.passed {
            for f in &b42.failures {
                failures.push(format!("brief42:{f}"));
            }
        }

        let passed = failures.is_empty();
        let decision = if passed {
            RatchetDecision::Promoted
        } else {
            RatchetDecision::RolledBack
        };
        let next_cycle = ledger_count + 1;
        let active_after = if passed {
            candidate_manifest.block_sha256.clone()
        } else {
            expected_parent.clone()
        };

        let mut red_rows: Vec<RedRegressionRow> = Vec::new();
        if !passed {
            let targets = if regressed_categories.is_empty() {
                vec![("gate_violation".to_string(), 1.0, 0.0, 1.0)]
            } else {
                regressed_categories
            };
            let f_join = failures.join("|");
            for (cat, b_sc, c_sc, drop_v) in targets {
                let r_seed = format!(
                    "{}|{}|{cat}|{f_join}",
                    candidate_manifest.block_sha256, expected_parent
                );
                let rid = format!("reg_{}", &sha256_hex(r_seed.as_bytes())[..24]);
                red_rows.push(RedRegressionRow {
                    schema_version: SCHEMA_RED_REGRESSION,
                    regression_id: rid,
                    namespace: self.namespace.clone(),
                    category: cat,
                    baseline_score: b_sc,
                    candidate_score: c_sc,
                    drop: drop_v,
                    candidate_block_sha256: candidate_manifest.block_sha256.clone(),
                    parent_block_sha256: expected_parent.clone(),
                    reasons: failures.clone(),
                });
            }
        }

        let now_str = utc_now_iso();
        if go {
            with_sovereign_lock(&self.state_dir, false, |dir| {
                // Recover any interrupted incomplete tail and reconcile active_head BEFORE checking lineage/count.
                let locked_rows = recover_committed_ratchet_state_locked(dir)?;
                let (locked_parent, _, _, _) = derive_committed_head_fields(&locked_rows);
                if locked_parent != expected_parent {
                    return Err(SleepRsiError::validation(
                        "lineage_head_raced",
                        format!(
                            "Active head changed during ratchet evaluation: expected {expected_parent}, found {locked_parent}"
                        ),
                    ));
                }
                if locked_rows.len() != ledger_count {
                    return Err(SleepRsiError::validation(
                        "ledger_count_raced",
                        format!(
                            "Ratchet ledger length changed during evaluation: expected {ledger_count}, found {}",
                            locked_rows.len()
                        ),
                    ));
                }
                if passed && !is_candidate_staged_and_verified(dir, candidate_manifest)? {
                    return Err(SleepRsiError::validation(
                        "unstaged_candidate_raced",
                        "Candidate missing staged verified shadow_passed entry under exclusive lock",
                    ));
                }
                enforce_ns_cap(
                    dir,
                    RATCHET_LEDGER_FILENAME,
                    &self.namespace,
                    1,
                    self.namespace_cap,
                )?;

                if !passed {
                    for row in &red_rows {
                        let rjson = json_obj(vec![
                            ("baseline_score", JsonVal::Num(row.baseline_score)),
                            (
                                "candidate_block_sha256",
                                JsonVal::Str(row.candidate_block_sha256.clone()),
                            ),
                            ("candidate_score", JsonVal::Num(row.candidate_score)),
                            ("category", JsonVal::Str(row.category.clone())),
                            ("created_utc", JsonVal::Str(now_str.clone())),
                            ("drop", JsonVal::Num(row.drop)),
                            ("namespace", JsonVal::Str(row.namespace.clone())),
                            (
                                "parent_block_sha256",
                                JsonVal::Str(row.parent_block_sha256.clone()),
                            ),
                            ("permanent_additive", JsonVal::Bool(true)),
                            (
                                "reasons",
                                JsonVal::Arr(
                                    row.reasons
                                        .iter()
                                        .map(|s| JsonVal::Str(s.clone()))
                                        .collect(),
                                ),
                            ),
                            ("regression_id", JsonVal::Str(row.regression_id.clone())),
                            (
                                "schema_version",
                                JsonVal::Str(SCHEMA_RED_REGRESSION.to_string()),
                            ),
                        ]);
                        append_jsonl_0600(&dir.join(RED_REGRESSION_FILENAME), &rjson)?;
                    }
                }

                let block_id_after = if passed {
                    candidate_manifest.block_id.clone()
                } else {
                    prev_block_id.clone()
                };
                let parent_after_sha = if passed {
                    expected_parent.clone()
                } else {
                    prev_parent_sha.clone()
                };

                let mut cat_map = BTreeMap::new();
                for (k, &v) in &category_deltas {
                    cat_map.insert(k.clone(), JsonVal::Num(v));
                }
                let ledger_json = json_obj(vec![
                    (
                        "active_block_sha256_after",
                        JsonVal::Str(active_after.clone()),
                    ),
                    ("block_id_after", JsonVal::Str(block_id_after.clone())),
                    ("brief42_passed", JsonVal::Bool(b42.passed)),
                    (
                        "candidate_block_sha256",
                        JsonVal::Str(candidate_manifest.block_sha256.clone()),
                    ),
                    ("category_deltas", JsonVal::Obj(cat_map)),
                    (
                        "coherence_bounded",
                        JsonVal::Num(candidate_manifest.coherence_bounded),
                    ),
                    ("created_utc", JsonVal::Str(now_str.clone())),
                    ("cycle", JsonVal::Int(next_cycle as i64)),
                    (
                        "decision",
                        JsonVal::Str(
                            match decision {
                                RatchetDecision::Promoted => "PROMOTED",
                                RatchetDecision::RolledBack => "ROLLED_BACK",
                            }
                            .to_string(),
                        ),
                    ),
                    ("deleted_count", JsonVal::Int(0)),
                    (
                        "failures",
                        JsonVal::Arr(failures.iter().map(|s| JsonVal::Str(s.clone())).collect()),
                    ),
                    ("mean_delta", JsonVal::Num(mean_delta)),
                    ("namespace", JsonVal::Str(self.namespace.clone())),
                    (
                        "parent_after_sha256",
                        JsonVal::Str(parent_after_sha.clone()),
                    ),
                    ("parent_block_sha256", JsonVal::Str(expected_parent.clone())),
                    ("passed", JsonVal::Bool(passed)),
                    (
                        "red_regressions_appended",
                        JsonVal::Int(red_rows.len() as i64),
                    ),
                    ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
                    ("sham_delta", JsonVal::Num(sham_d)),
                    ("sham_margin", JsonVal::Num(sham_margin)),
                    ("shuf_delta", JsonVal::Num(b42.shuf_delta)),
                ]);
                // Commit durable ledger decision FIRST; update ACTIVE_HEAD_FILENAME only AFTER durable append succeeds.
                append_jsonl_0600(&dir.join(RATCHET_LEDGER_FILENAME), &ledger_json)?;

                if passed {
                    let head_json = json_obj(vec![
                        (
                            "block_id",
                            JsonVal::Str(candidate_manifest.block_id.clone()),
                        ),
                        (
                            "block_sha256",
                            JsonVal::Str(candidate_manifest.block_sha256.clone()),
                        ),
                        ("cycle", JsonVal::Int(next_cycle as i64)),
                        ("parent_block_sha256", JsonVal::Str(expected_parent.clone())),
                        ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
                        ("updated_utc", JsonVal::Str(now_str.clone())),
                    ]);
                    atomic_write_json_0600(&dir.join(ACTIVE_HEAD_FILENAME), &head_json)
                } else {
                    let rollback_json = json_obj(vec![
                        ("block_id", JsonVal::Str(prev_block_id.clone())),
                        ("block_sha256", JsonVal::Str(expected_parent.clone())),
                        ("cycle", JsonVal::Int(next_cycle as i64)),
                        ("parent_block_sha256", JsonVal::Str(prev_parent_sha.clone())),
                        (
                            "rolled_back_candidate_sha256",
                            JsonVal::Str(candidate_manifest.block_sha256.clone()),
                        ),
                        ("schema_version", JsonVal::Str(SCHEMA_SLEEP_RSI.to_string())),
                        ("updated_utc", JsonVal::Str(now_str.clone())),
                    ]);
                    atomic_write_json_0600(&dir.join(ACTIVE_HEAD_FILENAME), &rollback_json)
                }
            })?;
        }

        Ok(RatchetOutcome {
            schema_version: SCHEMA_SLEEP_RSI,
            mode: if go { "committed" } else { "dry_run" },
            cycle: next_cycle,
            decision,
            passed,
            rolled_back: !passed,
            candidate_block_sha256: candidate_manifest.block_sha256.clone(),
            parent_block_sha256: expected_parent,
            active_block_sha256_after: active_after,
            category_deltas,
            mean_delta,
            sham_delta: sham_d,
            sham_margin,
            brief42_passed: b42.passed,
            shuf_delta: b42.shuf_delta,
            coherence_bounded: candidate_manifest.coherence_bounded,
            failures,
            red_regressions_appended: red_rows.len(),
            red_regression_rows: red_rows,
            deleted_count: 0,
        })
    }
}
