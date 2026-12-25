// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Deterministic Speculative KL Curator producing deduplicated `eagle_draft_sft`,
//! `router_calib`, and `dpo_pairs` datasets plus reproducibility digests.

use crate::crypto::sha256_hex;
use crate::distill::scrub_secrets;
use std::collections::{BTreeMap, BTreeSet};

pub const VOCAB_SIZE_26B: u32 = 262_144;

#[derive(Debug, Clone)]
pub struct SpeculativeKlRecord {
    pub id: Option<String>,
    pub context: Vec<u32>,
    pub accepted_token: u32,
    pub rejected_token: u32,
    pub target_dist: Vec<(u32, f64)>,
    pub draft_dist: Vec<(u32, f64)>,
}

#[derive(Debug, Clone)]
pub struct FrontierTraceRecord {
    pub prompt: String,
    pub chosen: String,
    pub rejected: Option<String>,
    pub model: String,
}

#[derive(Debug, Clone)]
pub struct EagleDraftSftRow {
    pub id: String,
    pub anchor_token: u32,
    pub target_token: u32,
    pub rejected_token: u32,
    pub context_tokens: Vec<u32>,
    pub target_probs: Vec<(u32, f64)>,
    pub kl_surprisal: f64,
    pub pair_freq: usize,
    pub weight: f64,
}

#[derive(Debug, Clone)]
pub struct RouterCalibRow {
    pub id: String,
    pub source: &'static str,
    pub escalate_target: bool,
    pub kl_surprisal: f64,
    pub pair_freq: usize,
}

#[derive(Debug, Clone)]
pub struct DpoPairRow {
    pub id: String,
    pub source: &'static str,
    pub chosen_token: Option<u32>,
    pub rejected_token: Option<u32>,
    pub chosen_text: Option<String>,
    pub rejected_text: Option<String>,
    pub kl_surprisal: f64,
}

#[derive(Debug, Clone)]
pub struct CurationBundle {
    pub eagle_draft_sft: Vec<EagleDraftSftRow>,
    pub router_calib: Vec<RouterCalibRow>,
    pub dpo_pairs: Vec<DpoPairRow>,
    pub kl_rows_total: usize,
    pub invalid_rows: usize,
    pub short_ctx_filtered: usize,
    pub dedup_dropped: usize,
    pub frontier_added: usize,
    pub unique_pairs: usize,
    pub summary_sha256: String,
}

pub fn compute_kl_surprisal(
    target_dist: &[(u32, f64)],
    draft_dist: &[(u32, f64)],
    accepted_token: u32,
) -> f64 {
    let t_prob = target_dist
        .iter()
        .find(|&&(tok, _)| tok == accepted_token)
        .map_or(1.0, |&(_, p)| p.clamp(1e-7, 1.0));
    let d_prob = draft_dist
        .iter()
        .find(|&&(tok, _)| tok == accepted_token)
        .map_or(1e-4, |&(_, p)| p.clamp(1e-7, 1.0));
    let kl = (t_prob * (t_prob / d_prob).ln()).max(0.0);
    (kl * 1_000_000.0).round() / 1_000_000.0
}

pub fn curate_speculative_kl(
    kl_records: &[SpeculativeKlRecord],
    frontier_records: &[FrontierTraceRecord],
    min_context_len: usize,
) -> CurationBundle {
    let mut kl_rows_total = 0usize;
    let mut invalid_rows = 0usize;
    let mut short_ctx_filtered = 0usize;
    let mut pair_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut valid_rows: Vec<&SpeculativeKlRecord> = Vec::new();

    for rec in kl_records {
        kl_rows_total += 1;
        if rec.accepted_token >= VOCAB_SIZE_26B
            || rec.rejected_token >= VOCAB_SIZE_26B
            || rec.accepted_token == rec.rejected_token
            || rec.context.iter().any(|&t| t >= VOCAB_SIZE_26B)
        {
            invalid_rows += 1;
            continue;
        }
        if rec.context.len() < min_context_len || rec.context.is_empty() {
            short_ctx_filtered += 1;
            continue;
        }
        *pair_counts
            .entry((rec.accepted_token, rec.rejected_token))
            .or_insert(0) += 1;
        valid_rows.push(rec);
    }

    let mut seen_dedup: BTreeSet<(Vec<u32>, u32, u32)> = BTreeSet::new();
    let mut eagle_draft_sft = Vec::new();
    let mut router_calib = Vec::new();
    let mut dpo_pairs = Vec::new();
    let mut dedup_dropped = 0usize;

    for rec in valid_rows {
        let start = rec.context.len().saturating_sub(16);
        let sig = (
            rec.context[start..].to_vec(),
            rec.accepted_token,
            rec.rejected_token,
        );
        if !seen_dedup.insert(sig) {
            dedup_dropped += 1;
            continue;
        }
        let anchor = *rec.context.last().unwrap();
        let freq = *pair_counts
            .get(&(rec.accepted_token, rec.rejected_token))
            .unwrap_or(&1);
        let kl_surp = compute_kl_surprisal(&rec.target_dist, &rec.draft_dist, rec.accepted_token);
        let rid = rec
            .id
            .clone()
            .unwrap_or_else(|| format!("kl-{}", eagle_draft_sft.len()));
        let mut target_probs: Vec<(u32, f64)> = rec
            .target_dist
            .iter()
            .copied()
            .filter(|&(t, _)| t < VOCAB_SIZE_26B)
            .take(4)
            .collect();
        if target_probs.is_empty() {
            target_probs.push((rec.accepted_token, 1.0));
        }
        let weight = ((1.0 + (1.0 + freq as f64).ln() * 0.25).min(4.0) * 10_000.0).round() / 10_000.0;

        eagle_draft_sft.push(EagleDraftSftRow {
            id: rid.clone(),
            anchor_token: anchor,
            target_token: rec.accepted_token,
            rejected_token: rec.rejected_token,
            context_tokens: rec.context.clone(),
            target_probs,
            kl_surprisal: kl_surp,
            pair_freq: freq,
            weight,
        });
        router_calib.push(RouterCalibRow {
            id: rid.clone(),
            source: "speculative_kl",
            escalate_target: true,
            kl_surprisal: kl_surp,
            pair_freq: freq,
        });
        dpo_pairs.push(DpoPairRow {
            id: rid,
            source: "speculative_kl",
            chosen_token: Some(rec.accepted_token),
            rejected_token: Some(rec.rejected_token),
            chosen_text: None,
            rejected_text: None,
            kl_surprisal: kl_surp,
        });
    }

    let mut frontier_added = 0usize;
    let mut seen_prompts: BTreeSet<String> = BTreeSet::new();
    for (idx, fr) in frontier_records.iter().enumerate() {
        let (prompt_clean, _) = scrub_secrets(fr.prompt.trim());
        let (chosen_clean, _) = scrub_secrets(fr.chosen.trim());
        if prompt_clean.is_empty() || chosen_clean.is_empty() {
            continue;
        }
        let p_hash = sha256_hex(format!("{prompt_clean}\n{chosen_clean}").as_bytes());
        if !seen_prompts.insert(p_hash) {
            continue;
        }
        frontier_added += 1;
        let low_p = prompt_clean.to_ascii_lowercase();
        let escalate = prompt_clean.len() >= 180 || low_p.contains("rust") || low_p.contains("patch");
        router_calib.push(RouterCalibRow {
            id: format!("frontier-{idx}"),
            source: "frontier_bus",
            escalate_target: escalate,
            kl_surprisal: 0.0,
            pair_freq: 1,
        });
        if let Some(rej) = &fr.rejected {
            let (rej_clean, _) = scrub_secrets(rej.trim());
            if !rej_clean.is_empty() && rej_clean != chosen_clean {
                dpo_pairs.push(DpoPairRow {
                    id: format!("frontier-dpo-{idx}"),
                    source: "frontier_bus",
                    chosen_token: None,
                    rejected_token: None,
                    chosen_text: Some(chosen_clean),
                    rejected_text: Some(rej_clean),
                    kl_surprisal: 0.0,
                });
            }
        }
    }

    let digest_input = format!(
        "eagle={}|router={}|dpo={}|unique={}|frontier={}",
        eagle_draft_sft.len(),
        router_calib.len(),
        dpo_pairs.len(),
        pair_counts.len(),
        frontier_added
    );
    CurationBundle {
        eagle_draft_sft,
        router_calib,
        dpo_pairs,
        kl_rows_total,
        invalid_rows,
        short_ctx_filtered,
        dedup_dropped,
        frontier_added,
        unique_pairs: pair_counts.len(),
        summary_sha256: sha256_hex(digest_input.as_bytes()),
    }
}
