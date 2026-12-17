// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! Virtual Context MMU: PageTable + deterministic BM25 / exact-tag / cycle-safe supersession pager.

use std::collections::{BTreeMap, BTreeSet};

use crate::security::{MemCodecError, Result};

pub const MIN_ATTENTION_SLOTS: usize = 512;
pub const MAX_ATTENTION_SLOTS: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryRecord {
    pub id: String,
    pub namespace: String,
    pub tags: BTreeSet<String>,
    pub text: String,
    pub token_count: usize,
    pub supersedes: Option<String>,
    pub created_seq: u64,
    pub pinned: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PageEntry {
    pub id: String,
    pub slot_start: usize,
    pub slot_len: usize,
    pub score: f64,
    pub pinned: bool,
    pub created_seq: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PagedContext {
    pub slot_budget: usize,
    pub used_slots: usize,
    pub entries: Vec<PageEntry>,
    pub superseded_ids: BTreeSet<String>,
    pub evicted_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PageTable {
    slot_budget: usize,
    records: BTreeMap<String, MemoryRecord>,
}

impl PageTable {
    pub fn new(slot_budget: usize) -> Result<Self> {
        if !(MIN_ATTENTION_SLOTS..=MAX_ATTENTION_SLOTS).contains(&slot_budget) {
            return Err(MemCodecError::policy(
                "invalid_slot_budget",
                format!(
                    "slot_budget={slot_budget} must be within [{MIN_ATTENTION_SLOTS}, {MAX_ATTENTION_SLOTS}]"
                ),
            ));
        }
        Ok(Self {
            slot_budget,
            records: BTreeMap::new(),
        })
    }

    pub fn slot_budget(&self) -> usize {
        self.slot_budget
    }

    /// Additive-only insert (refuses overwriting an existing distinct record id).
    pub fn insert(&mut self, record: MemoryRecord) -> Result<()> {
        if record.id.is_empty()
            || record.id.trim() != record.id
            || record.id.bytes().any(|b| b < 32 || b == 127)
        {
            return Err(MemCodecError::policy(
                "invalid_record_id",
                "record id must be non-empty, control-free, without surrounding whitespace",
            ));
        }
        if let Some(sup) = &record.supersedes {
            if sup.is_empty() || sup.trim() != sup || sup.bytes().any(|b| b < 32 || b == 127) {
                return Err(MemCodecError::policy(
                    "invalid_supersedes",
                    "supersedes must be non-empty, control-free, without surrounding whitespace",
                ));
            }
        }
        if record.token_count == 0 {
            return Err(MemCodecError::policy(
                "invalid_token_count",
                format!("record {} has token_count=0", record.id),
            ));
        }
        if self.records.contains_key(&record.id) {
            return Err(MemCodecError::policy(
                "duplicate_record_id",
                format!("additive-only refusal: record {} already exists", record.id),
            ));
        }
        self.records.insert(record.id.clone(), record);
        Ok(())
    }

    /// Cycle-safe supersession resolution. Fails closed (`rc=65`) on any supersession cycle.
    pub fn resolve_active(&self) -> Result<(Vec<&MemoryRecord>, BTreeSet<String>)> {
        let mut superseded = BTreeSet::new();
        for rec in self.records.values() {
            let mut visited = BTreeSet::new();
            visited.insert(rec.id.as_str());
            let mut cur = rec.supersedes.as_deref();
            while let Some(target_id) = cur {
                if !visited.insert(target_id) {
                    return Err(MemCodecError::policy(
                        "supersession_cycle",
                        format!("supersession cycle detected involving {target_id}"),
                    ));
                }
                superseded.insert(target_id.to_string());
                cur = self
                    .records
                    .get(target_id)
                    .and_then(|r| r.supersedes.as_deref());
            }
        }
        let active = self
            .records
            .values()
            .filter(|r| !superseded.contains(&r.id))
            .collect();
        Ok((active, superseded))
    }

    pub fn page_for_query(
        &self,
        query: &str,
        query_tags: &BTreeSet<String>,
    ) -> Result<PagedContext> {
        let (active, superseded_ids) = self.resolve_active()?;
        let query_terms = tokenize(query);

        // Deterministic BM25 statistics over active corpus
        let n_docs = active.len();
        let total_tokens: usize = active.iter().map(|r| tokenize(&r.text).len().max(1)).sum();
        let avg_dl = if n_docs == 0 {
            1.0
        } else {
            (total_tokens as f64) / (n_docs as f64)
        };

        let mut df: BTreeMap<String, usize> = BTreeMap::new();
        let mut doc_tfs: BTreeMap<&str, (usize, BTreeMap<String, usize>)> = BTreeMap::new();
        for rec in &active {
            let toks = tokenize(&rec.text);
            let dl = toks.len().max(1);
            let mut tf: BTreeMap<String, usize> = BTreeMap::new();
            for t in toks {
                *tf.entry(t).or_insert(0) += 1;
            }
            for term in tf.keys() {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
            doc_tfs.insert(rec.id.as_str(), (dl, tf));
        }

        let k1 = 1.5_f64;
        let b = 0.75_f64;

        let mut scored: Vec<(&MemoryRecord, f64)> = Vec::with_capacity(active.len());
        for rec in &active {
            let (dl, tf) = &doc_tfs[rec.id.as_str()];
            let mut score = 0.0_f64;

            for q in &query_terms {
                let f = *tf.get(q).unwrap_or(&0) as f64;
                if f > 0.0 {
                    let df_q = *df.get(q).unwrap_or(&0) as f64;
                    let idf = (((n_docs as f64) - df_q + 0.5) / (df_q + 0.5) + 1.0).ln();
                    let denom = f + k1 * (1.0 - b + b * ((*dl as f64) / avg_dl));
                    score += idf * ((f * (k1 + 1.0)) / denom);
                }
            }

            // Deterministic exact-tag boost
            let tag_hits = query_tags.intersection(&rec.tags).count();
            score += (tag_hits as f64) * 4.0;
            if rec.pinned {
                score += 1000.0;
            }

            scored.push((rec, score));
        }

        // Deterministic tie-breaking: score desc, pinned desc, created_seq desc, id asc
        scored.sort_by(|(ra, sa), (rb, sb)| {
            sb.total_cmp(sa)
                .then_with(|| rb.pinned.cmp(&ra.pinned))
                .then_with(|| rb.created_seq.cmp(&ra.created_seq))
                .then_with(|| ra.id.cmp(&rb.id))
        });

        let mut used_slots = 0_usize;
        let mut entries = Vec::new();
        let mut evicted_ids = Vec::new();

        for (rec, score) in scored {
            if used_slots.saturating_add(rec.token_count) <= self.slot_budget {
                entries.push(PageEntry {
                    id: rec.id.clone(),
                    slot_start: used_slots,
                    slot_len: rec.token_count,
                    score,
                    pinned: rec.pinned,
                    created_seq: rec.created_seq,
                });
                used_slots += rec.token_count;
            } else {
                evicted_ids.push(rec.id.clone());
            }
        }

        Ok(PagedContext {
            slot_budget: self.slot_budget,
            used_slots,
            entries,
            superseded_ids,
            evicted_ids,
        })
    }
}

fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}
