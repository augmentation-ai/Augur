// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Pure-Rust zero-dependency deterministic Memory Cascade + Supersession + Abstention module:
//! - Deterministic lexical BM25 -> exact-tag/canonical-key/docset cascade scoring
//! - Deterministic cycle-safe supersession resolver (transitive unverified protection + cycle-to-external resolution)
//! - Deterministic `[ABSTAIN_IF_UNVERIFIED]` guard for ungrounded or partially-covered factual key/docset queries
//! - Strict fail-closed read-only docset/library loader (`O_NOFOLLOW`, PWD symlink guard, strict boolean `verified`)
//! - Strictly deterministic ordering (`BTreeMap`/`BTreeSet` only, zero `HashMap` nondeterminism)

use crate::security::{
    assert_isolated_store_path, read_regular_nofollow, redact_secrets, strict_json_parse, JsonValue,
};
use crate::{MonolithError, Result, RECALL_K};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const DEFAULT_CASCADE_CONTEXT_CHARS: usize = 2600;
pub const DEFAULT_MIN_CASCADE_SCORE_MILLI: i64 = 500;
pub const ABSTAIN_MARKER: &str = "[ABSTAIN_IF_UNVERIFIED]";
pub const ABSTAIN_DIRECTIVE: &str = "[ABSTAIN_IF_UNVERIFIED] No verified workspace, episode, or docset record matched the requested factual key or query above threshold. Do NOT fabricate APIs, numbers, config keys, endpoints, or facts. State clearly that the requested fact is not verified in available read-only memory or attached docsets.";

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "in", "is", "it", "me", "my", "of", "on", "or", "please", "tell", "that", "the", "their",
    "this", "to", "us", "was", "what", "when", "where", "which", "who", "why", "with",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MemoryPlane {
    SelfEpisode,
    WorkspaceFact,
    DocsetRecord,
}

impl MemoryPlane {
    pub fn priority(self) -> u8 {
        match self {
            Self::SelfEpisode => 0,
            Self::WorkspaceFact => 1,
            Self::DocsetRecord => 2,
        }
    }

    pub fn section_header(self) -> &'static str {
        match self {
            Self::SelfEpisode => "[AUGUR SELF MEMORY]",
            Self::WorkspaceFact => "[WORKSPACE / USER MEMORY (READ-ONLY)]",
            Self::DocsetRecord => "[DOCSET LIBRARY (READ-ONLY)]",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryRecord {
    pub id: String,
    pub plane: MemoryPlane,
    pub text: String,
    pub canonical_key: Option<String>,
    pub supersedes_id: Option<String>,
    pub tags: Vec<String>,
    pub docset_id: Option<String>,
    pub updated_at_unix: u64,
    pub verified: bool,
    pub confidence_milli: u16,
}

impl MemoryRecord {
    pub fn episode(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            plane: MemoryPlane::SelfEpisode,
            text: text.into(),
            canonical_key: None,
            supersedes_id: None,
            tags: Vec::new(),
            docset_id: None,
            updated_at_unix: 0,
            verified: true,
            confidence_milli: 1000,
        }
    }

    pub fn workspace(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            plane: MemoryPlane::WorkspaceFact,
            text: text.into(),
            canonical_key: None,
            supersedes_id: None,
            tags: Vec::new(),
            docset_id: None,
            updated_at_unix: 0,
            verified: true,
            confidence_milli: 1000,
        }
    }

    pub fn docset(
        id: impl Into<String>,
        docset_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            plane: MemoryPlane::DocsetRecord,
            text: text.into(),
            canonical_key: None,
            supersedes_id: None,
            tags: Vec::new(),
            docset_id: Some(docset_id.into()),
            updated_at_unix: 0,
            verified: true,
            confidence_milli: 1000,
        }
    }

    pub fn with_canonical_key(mut self, key: impl Into<String>) -> Self {
        self.canonical_key = Some(key.into());
        self
    }

    pub fn with_supersedes(mut self, parent_id: impl Into<String>) -> Self {
        self.supersedes_id = Some(parent_id.into());
        self
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    pub fn with_updated_at(mut self, ts: u64) -> Self {
        self.updated_at_unix = ts;
        self
    }

    pub fn with_verified(mut self, verified: bool) -> Self {
        self.verified = verified;
        self
    }

    pub fn with_confidence(mut self, confidence_milli: u16) -> Self {
        self.confidence_milli = confidence_milli.min(1000);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeConfig {
    pub max_results: usize,
    pub max_context_chars: usize,
    pub min_score_milli: i64,
    pub abstention_enabled: bool,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            max_results: RECALL_K,
            max_context_chars: DEFAULT_CASCADE_CONTEXT_CHARS,
            min_score_milli: DEFAULT_MIN_CASCADE_SCORE_MILLI,
            abstention_enabled: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupersessionResolution {
    pub active: Vec<MemoryRecord>,
    pub superseded_ids: Vec<String>,
    pub cycle_broken_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoredMemoryHit {
    pub record: MemoryRecord,
    pub bm25_milli: i64,
    pub cascade_boost_milli: i64,
    pub total_score_milli: i64,
    pub matched_tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CascadeOutcome {
    pub hits: Vec<ScoredMemoryHit>,
    pub superseded_ids: Vec<String>,
    pub cycle_broken_ids: Vec<String>,
    pub uncovered_keys: Vec<String>,
    pub abstain_recommended: bool,
    pub abstention_reason: Option<String>,
    pub abstention_directive: Option<String>,
    pub query_targets_factual_key: bool,
    pub verified_hit_count: usize,
}

type WinnerRankKey<'a> = (
    bool,
    u64,
    u16,
    &'a str,
    u8,
    &'a str,
    &'a str,
    &'a str,
    &'a str,
    &'a [String],
);

fn winner_rank_tuple(rec: &MemoryRecord) -> WinnerRankKey<'_> {
    (
        rec.verified,
        rec.updated_at_unix,
        rec.confidence_milli,
        rec.id.as_str(),
        rec.plane.priority(),
        rec.text.as_str(),
        rec.canonical_key.as_deref().unwrap_or(""),
        rec.docset_id.as_deref().unwrap_or(""),
        rec.supersedes_id.as_deref().unwrap_or(""),
        rec.tags.as_slice(),
    )
}

/// Resolve explicit `supersedes_id` chains (with transitive unverified suppression & cycle-to-external
/// resolution) and `canonical_key` collisions deterministically, keeping the latest verified record.
pub fn resolve_supersession(records: &[MemoryRecord]) -> SupersessionResolution {
    let mut by_id: BTreeMap<String, MemoryRecord> = BTreeMap::new();
    for rec in records {
        if rec.id.trim().is_empty() {
            continue;
        }
        match by_id.get(&rec.id) {
            Some(existing) if winner_rank_tuple(existing) >= winner_rank_tuple(rec) => {}
            _ => {
                by_id.insert(rec.id.clone(), rec.clone());
            }
        }
    }

    let mut parent_of: BTreeMap<String, String> = BTreeMap::new();
    for (id, rec) in &by_id {
        if let Some(raw_parent) = rec.supersedes_id.as_deref() {
            let p = raw_parent.trim();
            if !p.is_empty() && by_id.contains_key(p) {
                parent_of.insert(id.clone(), p.to_string());
            }
        }
    }

    let mut superseded_set: BTreeSet<String> = BTreeSet::new();
    let mut cycle_broken_set: BTreeSet<String> = BTreeSet::new();

    // 1) Transitive unverified-descendant check: any unverified node whose supersedes_id chain
    //    reaches a verified ancestor is superseded (and never suppresses that verified ancestor).
    for (start_id, start_rec) in &by_id {
        if start_rec.verified {
            continue;
        }
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut cur = start_id.clone();
        while visited.insert(cur.clone()) {
            let Some(next) = parent_of.get(&cur) else {
                break;
            };
            if by_id.get(next).is_some_and(|r| r.verified) {
                superseded_set.insert(start_id.clone());
                break;
            }
            cur = next.clone();
        }
    }

    // Build effective supersession edges (ignoring edges from suppressed unverified descendants).
    let mut valid_edges: BTreeMap<String, String> = BTreeMap::new();
    for (child, parent) in &parent_of {
        if superseded_set.contains(child) {
            continue;
        }
        valid_edges.insert(child.clone(), parent.clone());
    }

    // 2) Detect every cycle component in `valid_edges` and resolve external-to-cycle successors.
    let mut cycles: BTreeSet<BTreeSet<String>> = BTreeSet::new();
    for start_id in valid_edges.keys() {
        let mut path: Vec<String> = Vec::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        let mut cur = start_id.clone();
        while visited.insert(cur.clone()) {
            path.push(cur.clone());
            let Some(next) = valid_edges.get(&cur) else {
                break;
            };
            if let Some(pos) = path.iter().position(|id| id == next) {
                let comp: BTreeSet<String> = path[pos..].iter().cloned().collect();
                cycles.insert(comp);
                break;
            }
            cur = next.clone();
        }
    }

    let mut in_any_cycle: BTreeSet<String> = BTreeSet::new();
    for comp in &cycles {
        for cid in comp {
            cycle_broken_set.insert(cid.clone());
            in_any_cycle.insert(cid.clone());
        }
    }

    for comp in &cycles {
        let has_external_successor = valid_edges
            .iter()
            .any(|(child, parent)| !comp.contains(child) && comp.contains(parent));
        if has_external_successor {
            // An external verified successor supersedes the entire cycle component.
            for cid in comp {
                superseded_set.insert(cid.clone());
            }
        } else if comp.len() > 1 {
            let mut best_id = comp.iter().next().cloned().unwrap_or_default();
            for cid in comp {
                if let (Some(best_rec), Some(cand_rec)) = (by_id.get(&best_id), by_id.get(cid)) {
                    if winner_rank_tuple(cand_rec) > winner_rank_tuple(best_rec) {
                        best_id = cid.clone();
                    }
                }
            }
            for cid in comp {
                if cid != &best_id {
                    superseded_set.insert(cid.clone());
                }
            }
        }
    }

    // 3) Apply acyclic `valid_edges`: any node pointing to a non-cycle parent supersedes that parent.
    for (child, parent) in &valid_edges {
        if child != parent && !in_any_cycle.contains(parent) {
            superseded_set.insert(parent.clone());
        }
    }

    // 4) Resolve `canonical_key` collisions among remaining active records.
    let mut by_canonical_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (id, rec) in &by_id {
        if superseded_set.contains(id) {
            continue;
        }
        if let Some(raw_key) = rec.canonical_key.as_deref() {
            let norm = raw_key.trim().to_ascii_lowercase();
            if !norm.is_empty() {
                by_canonical_key.entry(norm).or_default().push(id.clone());
            }
        }
    }

    for (_key, group_ids) in by_canonical_key {
        if group_ids.len() <= 1 {
            continue;
        }
        let mut best_id = group_ids[0].clone();
        for gid in &group_ids[1..] {
            if let (Some(best_rec), Some(cand_rec)) = (by_id.get(&best_id), by_id.get(gid)) {
                if winner_rank_tuple(cand_rec) > winner_rank_tuple(best_rec) {
                    best_id = gid.clone();
                }
            }
        }
        for gid in group_ids {
            if gid != best_id {
                superseded_set.insert(gid);
            }
        }
    }

    let mut active = Vec::new();
    for (id, rec) in by_id {
        if !superseded_set.contains(&id) {
            active.push(rec);
        }
    }

    SupersessionResolution {
        active,
        superseded_ids: superseded_set.into_iter().collect(),
        cycle_broken_ids: cycle_broken_set.into_iter().collect(),
    }
}

fn is_stopword(tok: &str) -> bool {
    STOPWORDS.binary_search(&tok).is_ok()
}

fn push_subtokens(raw_tok: &str, out: &mut Vec<String>) {
    if raw_tok.is_empty() {
        return;
    }
    let has_delim = raw_tok.contains(['.', '_', '-', '/', ':']);
    if has_delim {
        out.push(raw_tok.to_string());
    }
    for sub in raw_tok.split(['.', '_', '-', '/', ':']) {
        let s = sub.trim();
        if !s.is_empty() && !is_stopword(s) {
            out.push(s.to_string());
        }
    }
}

/// Deterministically tokenize text into normalized lexical terms, preserving compound identifiers
/// alongside their component subtokens.
pub fn tokenize_terms(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | '/' | ':') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let trimmed = cur.trim_matches(['.', '_', '-', '/', ':']);
            push_subtokens(trimmed, &mut out);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_matches(['.', '_', '-', '/', ':']);
        push_subtokens(trimmed, &mut out);
    }
    out
}

/// Extract delimiter-preserved boundary tokens from text (keeping `.`, `_`, `-`, `/`, `:` inside
/// identifiers intact so `payment.provider` and `payment.provider_backup` never collide).
fn extract_boundary_tokens_case_preserved(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-' | '/' | ':') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let trimmed = cur.trim_matches(['.', '_', '-', '/', ':']);
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_matches(['.', '_', '-', '/', ':']);
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn is_structured_key_token(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    if tok.contains(['_', '.', '/', ':']) && tok.chars().any(|c| c.is_ascii_alphanumeric()) {
        return true;
    }
    if tok.contains('-')
        && tok.chars().any(|c| c.is_ascii_alphabetic())
        && tok
            .chars()
            .any(|c| c.is_ascii_digit() || c.is_ascii_uppercase())
    {
        return true;
    }
    tok.bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        && tok.bytes().any(|b| b.is_ascii_uppercase())
}

/// Extract normalized structured key identifiers from a query (including `-`, `_`, `.`, `/`, `:`,
/// and UPPERCASE keys such as `AUGUR-PORT` or `RECALL_K`).
pub fn extract_structured_keys(query: &str) -> Vec<String> {
    let mut keys = BTreeSet::new();
    for tok in extract_boundary_tokens_case_preserved(query) {
        if is_structured_key_token(&tok) {
            keys.insert(tok.to_ascii_lowercase());
        }
    }
    keys.into_iter().collect()
}

fn record_boundary_token_set(rec: &MemoryRecord) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for tok in extract_boundary_tokens_case_preserved(&rec.text) {
        let low = tok.to_ascii_lowercase();
        if low.contains(':') && !low.contains("::") {
            for part in low.split(':').filter(|p| !p.is_empty()) {
                set.insert(part.to_string());
            }
        }
        set.insert(low);
    }
    if let Some(ref ck) = rec.canonical_key {
        let norm = ck.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            set.insert(norm);
        }
    }
    if let Some(ref did) = rec.docset_id {
        let norm = did.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            set.insert(norm);
        }
    }
    for tag in &rec.tags {
        let norm = tag.trim().to_ascii_lowercase();
        if !norm.is_empty() {
            set.insert(norm);
        }
    }
    set
}

fn record_matches_structured_key(rec: &MemoryRecord, sk: &str) -> bool {
    let tokens = record_boundary_token_set(rec);
    if tokens.contains(sk) {
        return true;
    }
    // Also permit exact contiguous non-empty segment sequence inside `rec.text` when separated by
    // whitespace (without dropping 1-2 char segments like `id`, `db`, `ip`), while never matching
    // a different compound identifier (e.g. `payment.provider_backup` != `payment.provider`).
    let segments: Vec<&str> = sk
        .split(['.', '_', '-', '/', ':'])
        .filter(|s| !s.is_empty())
        .collect();
    if segments.len() >= 2 {
        let text_words: Vec<String> = extract_boundary_tokens_case_preserved(&rec.text)
            .into_iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        if text_words.len() >= segments.len() {
            for win in text_words.windows(segments.len()) {
                if win.iter().zip(segments.iter()).all(|(w, s)| w == s) {
                    return true;
                }
            }
        }
    }
    false
}

/// Detect whether a query asks a factual lookup targeting a specific workspace/docset key or API.
/// Returns `false` on casual greetings, conversational status questions, or degenerate inputs.
pub fn is_factual_key_query(query: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return false;
    }
    let mut unique_chars = BTreeSet::new();
    for c in trimmed.chars().filter(|c| !c.is_whitespace()) {
        unique_chars.insert(c);
        if unique_chars.len() > 3 {
            break;
        }
    }
    if unique_chars.len() <= 2 {
        return false;
    }

    if !extract_structured_keys(trimmed).is_empty() {
        return true;
    }

    let q_terms = tokenize_terms(trimmed);
    let meaningful = q_terms.iter().filter(|t| t.len() >= 3).count();
    if meaningful == 0 {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();
    let factual_cues = [
        "what is ",
        "what's ",
        "what are ",
        "which ",
        "when was ",
        "where is ",
        "who is ",
        "how many ",
        "how much ",
        "value of ",
        "version of ",
        "port for ",
        "url for ",
        "endpoint ",
        "config ",
        "setting ",
        "docset ",
        "docs for ",
        "lookup ",
        "exact ",
    ];
    factual_cues.iter().any(|cue| lower.contains(cue))
}

fn record_index_terms(rec: &MemoryRecord) -> Vec<String> {
    let mut terms = tokenize_terms(&rec.text);
    if let Some(ref k) = rec.canonical_key {
        terms.extend(tokenize_terms(k));
    }
    if let Some(ref d) = rec.docset_id {
        terms.extend(tokenize_terms(d));
    }
    for tag in &rec.tags {
        terms.extend(tokenize_terms(tag));
    }
    terms
}

/// Run the deterministic Memory Cascade:
/// 1. Resolve `supersedes_id` chains (transitive unverified protection + cycle-to-external resolution)
///    and `canonical_key` collisions.
/// 2. Score active records with BM25 + exact-tag / canonical-key / docset cascade boosts, enforcing
///    complete delimiter-aware key matching when structured keys are targeted.
/// 3. Sort deterministically with verified hits prioritized ahead of unverified hits before capping to `max_results`.
/// 4. Evaluate `[ABSTAIN_IF_UNVERIFIED]` guard when a factual query has 0 verified hits or uncovered keys.
pub fn run_memory_cascade(
    query: &str,
    records: &[MemoryRecord],
    cfg: &CascadeConfig,
) -> CascadeOutcome {
    let resolved = resolve_supersession(records);
    let q_terms = tokenize_terms(query);
    let q_term_set: BTreeSet<String> = q_terms.iter().cloned().collect();
    let structured_keys = extract_structured_keys(query);
    let query_lower = query.to_ascii_lowercase();
    let query_targets_factual_key = is_factual_key_query(query);

    if resolved.active.is_empty() || q_term_set.is_empty() {
        let abstain = cfg.abstention_enabled && query_targets_factual_key;
        let uncovered_keys = if abstain { structured_keys } else { Vec::new() };
        let directive = if abstain {
            if uncovered_keys.is_empty() {
                Some(ABSTAIN_DIRECTIVE.to_string())
            } else {
                Some(format!(
                    "{ABSTAIN_DIRECTIVE} Unverified keys: {}.",
                    uncovered_keys.join(", ")
                ))
            }
        } else {
            None
        };
        return CascadeOutcome {
            hits: Vec::new(),
            superseded_ids: resolved.superseded_ids,
            cycle_broken_ids: resolved.cycle_broken_ids,
            uncovered_keys,
            abstain_recommended: abstain,
            abstention_reason: abstain
                .then(|| "zero verified active records matched factual key query".to_string()),
            abstention_directive: directive,
            query_targets_factual_key,
            verified_hit_count: 0,
        };
    }

    let n_docs = resolved.active.len() as f64;
    let mut doc_terms_list: Vec<Vec<String>> = Vec::with_capacity(resolved.active.len());
    let mut doc_tf_list: Vec<BTreeMap<String, usize>> = Vec::with_capacity(resolved.active.len());
    let mut df_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_len: usize = 0;

    for rec in &resolved.active {
        let terms = record_index_terms(rec);
        total_len += terms.len();
        let mut tf: BTreeMap<String, usize> = BTreeMap::new();
        for t in &terms {
            *tf.entry(t.clone()).or_insert(0) += 1;
        }
        for t in tf.keys() {
            *df_map.entry(t.clone()).or_insert(0) += 1;
        }
        doc_terms_list.push(terms);
        doc_tf_list.push(tf);
    }

    let avgdl = (total_len as f64 / n_docs).max(1.0);
    let k1 = 1.2_f64;
    let b = 0.75_f64;

    let mut scored: Vec<ScoredMemoryHit> = Vec::new();
    for (idx, rec) in resolved.active.iter().enumerate() {
        let dl = doc_terms_list[idx].len() as f64;
        let tf_map = &doc_tf_list[idx];

        let mut bm25 = 0.0_f64;
        for q_tok in &q_term_set {
            let tf = *tf_map.get(q_tok).unwrap_or(&0) as f64;
            if tf == 0.0 {
                continue;
            }
            let df = *df_map.get(q_tok).unwrap_or(&0) as f64;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1);
            let denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
            bm25 += idf * ((tf * (k1 + 1.0)) / denom);
        }
        let bm25_milli = (bm25 * 1000.0).round() as i64;

        let mut boost_milli: i64 = 0;
        let mut matched_tags: Vec<String> = Vec::new();
        let mut tag_boost: i64 = 0;
        let query_tokens_boundary: BTreeSet<String> = extract_boundary_tokens_case_preserved(query)
            .into_iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        for raw_tag in &rec.tags {
            let tag_norm = raw_tag.trim().to_ascii_lowercase();
            if tag_norm.is_empty() {
                continue;
            }
            let tag_toks = tokenize_terms(&tag_norm);
            let exact_match = query_tokens_boundary.contains(&tag_norm)
                || q_term_set.contains(&tag_norm)
                || (!tag_toks.is_empty() && tag_toks.iter().all(|t| q_term_set.contains(t)));
            if exact_match {
                matched_tags.push(raw_tag.clone());
                tag_boost = (tag_boost + 2500).min(5000);
            }
        }
        matched_tags.sort();
        matched_tags.dedup();
        boost_milli += tag_boost;

        if let Some(ref ckey) = rec.canonical_key {
            let key_norm = ckey.trim().to_ascii_lowercase();
            if !key_norm.is_empty()
                && (structured_keys.iter().any(|sk| sk == &key_norm)
                    || query_tokens_boundary.contains(&key_norm))
            {
                boost_milli += 3500;
            }
        }

        if let Some(ref did) = rec.docset_id {
            let doc_norm = did.trim().to_ascii_lowercase();
            let doc_toks = tokenize_terms(&doc_norm);
            if !doc_norm.is_empty()
                && (query_lower.contains(&doc_norm)
                    || q_term_set.contains(&doc_norm)
                    || (!doc_toks.is_empty() && doc_toks.iter().all(|t| q_term_set.contains(t))))
            {
                boost_milli += 2500;
            }
        }

        if !structured_keys.is_empty() {
            let matches_any_key = structured_keys
                .iter()
                .any(|sk| record_matches_structured_key(rec, sk));
            if !matches_any_key {
                continue;
            }
            boost_milli += 2000;
        }

        let raw_score_milli = bm25_milli + boost_milli;
        if raw_score_milli < cfg.min_score_milli {
            continue;
        }
        if rec.verified {
            boost_milli += 500;
        }
        let total_score_milli = bm25_milli + boost_milli;
        scored.push(ScoredMemoryHit {
            record: rec.clone(),
            bm25_milli,
            cascade_boost_milli: boost_milli,
            total_score_milli,
            matched_tags,
        });
    }

    // Prioritize verified hits ahead of unverified distractors before top-K truncation.
    scored.sort_by(|a, b_hit| {
        b_hit
            .record
            .verified
            .cmp(&a.record.verified)
            .then_with(|| b_hit.total_score_milli.cmp(&a.total_score_milli))
            .then_with(|| b_hit.record.updated_at_unix.cmp(&a.record.updated_at_unix))
            .then_with(|| {
                a.record
                    .plane
                    .priority()
                    .cmp(&b_hit.record.plane.priority())
            })
            .then_with(|| a.record.id.cmp(&b_hit.record.id))
    });

    let limit = cfg.max_results.min(RECALL_K);
    if scored.len() > limit {
        scored.truncate(limit);
    }

    let verified_hit_count = scored.iter().filter(|h| h.record.verified).count();
    let uncovered_keys: Vec<String> = structured_keys
        .into_iter()
        .filter(|sk| {
            !scored
                .iter()
                .any(|h| h.record.verified && record_matches_structured_key(&h.record, sk))
        })
        .collect();

    let abstain = cfg.abstention_enabled
        && ((query_targets_factual_key && verified_hit_count == 0) || !uncovered_keys.is_empty());
    let (abstention_reason, abstention_directive) =
        build_abstention_details(abstain, verified_hit_count, scored.len(), &uncovered_keys);

    CascadeOutcome {
        hits: scored,
        superseded_ids: resolved.superseded_ids,
        cycle_broken_ids: resolved.cycle_broken_ids,
        uncovered_keys,
        abstain_recommended: abstain,
        abstention_reason,
        abstention_directive,
        query_targets_factual_key,
        verified_hit_count,
    }
}

fn build_abstention_details(
    abstain: bool,
    complete_verified_count: usize,
    total_hits: usize,
    uncovered_keys: &[String],
) -> (Option<String>, Option<String>) {
    if !abstain {
        return (None, None);
    }
    let reason = if !uncovered_keys.is_empty() && complete_verified_count > 0 {
        format!(
            "missing or incomplete verified hits for structured keys: {}",
            uncovered_keys.join(", ")
        )
    } else if total_hits == 0 {
        "zero verified cascade hits above threshold for factual key query".to_string()
    } else if uncovered_keys.is_empty() {
        "only unverified or truncated hits matched factual key query".to_string()
    } else {
        format!(
            "missing or incomplete verified hits for structured keys: {}",
            uncovered_keys.join(", ")
        )
    };
    let directive = if uncovered_keys.is_empty() {
        ABSTAIN_DIRECTIVE.to_string()
    } else {
        format!(
            "{ABSTAIN_DIRECTIVE} Unverified keys: {}.",
            uncovered_keys.join(", ")
        )
    };
    (Some(reason), Some(directive))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedCascadeSections {
    pub sections: Vec<String>,
    pub complete_record_ids: BTreeSet<String>,
    pub clipped_record_ids: BTreeSet<String>,
}

fn truncate_with_ellipsis(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    if max_chars <= 3 {
        return s.chars().take(max_chars).collect();
    }
    let mut out: String = s.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

/// Render cascade context sections into `max_chars` while tracking which verified record IDs
/// fit completely verbatim vs. were clipped or omitted.
pub fn render_cascade_sections_tracked(
    outcome: &CascadeOutcome,
    max_chars: usize,
) -> RenderedCascadeSections {
    let mut sections: Vec<String> = Vec::new();
    let mut complete_record_ids: BTreeSet<String> = BTreeSet::new();
    let mut clipped_record_ids: BTreeSet<String> = BTreeSet::new();
    let mut used = 0usize;

    if let Some(ref directive) = outcome.abstention_directive {
        let intact_opt = if directive.chars().count() <= max_chars {
            Some(directive.as_str())
        } else if ABSTAIN_DIRECTIVE.chars().count() <= max_chars {
            Some(ABSTAIN_DIRECTIVE)
        } else if ABSTAIN_MARKER.chars().count() <= max_chars {
            Some(ABSTAIN_MARKER)
        } else {
            None
        };
        if let Some(selected) = intact_opt {
            used += selected.chars().count();
            sections.push(selected.to_string());
        }
    }

    let clean_item = |raw: &str| -> String {
        let (scrubbed, _) = redact_secrets(raw);
        scrubbed.split_whitespace().collect::<Vec<_>>().join(" ")
    };

    for plane in [
        MemoryPlane::SelfEpisode,
        MemoryPlane::WorkspaceFact,
        MemoryPlane::DocsetRecord,
    ] {
        let mut lines: Vec<(&str, String)> = Vec::new();
        for hit in &outcome.hits {
            if hit.record.plane != plane || !hit.record.verified {
                continue;
            }
            let text_clean = clean_item(&hit.record.text);
            let line = match (&hit.record.canonical_key, &hit.record.docset_id) {
                (Some(k), Some(d)) => format!("- [{d}:{k}] {text_clean}"),
                (Some(k), None) => format!("- [{k}] {text_clean}"),
                (None, Some(d)) => format!("- [{d}] {text_clean}"),
                (None, None) => format!("- {text_clean}"),
            };
            lines.push((hit.record.id.as_str(), line));
        }
        if lines.is_empty() {
            continue;
        }
        let header = plane.section_header();
        let mut section = String::from(header);
        let sep_cost = if sections.is_empty() { 0 } else { 2 };
        let header_len = section.chars().count();
        if used + sep_cost + header_len + 12 >= max_chars {
            break;
        }
        let mut added_any = false;
        for (rec_id, line) in lines {
            let cur_len = section.chars().count();
            let avail_for_line = max_chars.saturating_sub(used + sep_cost + cur_len + 1);
            if avail_for_line < 12 {
                break;
            }
            let next_line = if line.chars().count() <= avail_for_line {
                complete_record_ids.insert(rec_id.to_string());
                line
            } else if !added_any {
                clipped_record_ids.insert(rec_id.to_string());
                truncate_with_ellipsis(&line, avail_for_line)
            } else {
                break;
            };
            section.push('\n');
            section.push_str(&next_line);
            added_any = true;
        }
        if added_any {
            used += sep_cost + section.chars().count();
            sections.push(section);
        }
    }

    RenderedCascadeSections {
        sections,
        complete_record_ids,
        clipped_record_ids,
    }
}

/// Format ranked cascade hits and optional `[ABSTAIN_IF_UNVERIFIED]` guard into plane-separated
/// context sections bounded strictly within `max_chars`.
pub fn format_cascade_context_sections(outcome: &CascadeOutcome, max_chars: usize) -> Vec<String> {
    render_cascade_sections_tracked(outcome, max_chars).sections
}

/// Render cascade context sections into `max_chars`, recomputing per-key coverage from complete
/// unclipped rendered records to a verified fixed point so stale covered-key omissions cannot occur.
pub fn render_cascade_with_coverage(
    query: &str,
    outcome: &mut CascadeOutcome,
    cfg: &CascadeConfig,
    max_chars: usize,
) -> RenderedCascadeSections {
    render_cascade_with_budget(query, outcome, cfg, max_chars, max_chars)
}

fn fitting_directive_chars(directive: &str, max_chars: usize) -> usize {
    let d_len = directive.chars().count();
    if d_len <= max_chars {
        d_len
    } else if ABSTAIN_DIRECTIVE.chars().count() <= max_chars {
        ABSTAIN_DIRECTIVE.chars().count()
    } else if ABSTAIN_MARKER.chars().count() <= max_chars {
        ABSTAIN_MARKER.chars().count()
    } else {
        0
    }
}

/// Render cascade context sections with separate `evidence_max_chars` (evidence budget) and
/// `total_max_chars` (hard ceiling reserving intact `[ABSTAIN_IF_UNVERIFIED]` guard text even when
/// `evidence_max_chars` is smaller than the directive), iterating to a deterministic fixed point.
pub fn render_cascade_with_budget(
    query: &str,
    outcome: &mut CascadeOutcome,
    cfg: &CascadeConfig,
    evidence_max_chars: usize,
    total_max_chars: usize,
) -> RenderedCascadeSections {
    render_cascade_with_budget_and_pre_covered(
        query,
        outcome,
        cfg,
        evidence_max_chars,
        total_max_chars,
        &[],
        false,
    )
}

/// Variant of `render_cascade_with_budget` treating `pre_covered_keys` (already compiled verbatim
/// into the verified KV-cached system prefix) as covered so duplicate bullets are omitted without
/// triggering false `[ABSTAIN_IF_UNVERIFIED]` warnings.
pub fn render_cascade_with_budget_and_pre_covered(
    query: &str,
    outcome: &mut CascadeOutcome,
    cfg: &CascadeConfig,
    evidence_max_chars: usize,
    total_max_chars: usize,
    pre_covered_keys: &[String],
    pre_covered_factual_query: bool,
) -> RenderedCascadeSections {
    let evidence_max_chars = evidence_max_chars.min(total_max_chars);
    let structured_keys = extract_structured_keys(query);
    let is_pre_covered = |sk: &str| {
        pre_covered_keys
            .iter()
            .any(|pk| pk.eq_ignore_ascii_case(sk))
    };

    if !pre_covered_keys.is_empty() || pre_covered_factual_query {
        outcome.uncovered_keys.retain(|sk| !is_pre_covered(sk));
        let init_abstain = cfg.abstention_enabled
            && ((outcome.query_targets_factual_key
                && outcome.hits.is_empty()
                && !pre_covered_factual_query)
                || !outcome.uncovered_keys.is_empty());
        let (init_reason, init_directive) = build_abstention_details(
            init_abstain,
            outcome.hits.len() + usize::from(pre_covered_factual_query),
            outcome.hits.len(),
            &outcome.uncovered_keys,
        );
        outcome.abstain_recommended = init_abstain;
        outcome.abstention_reason = init_reason;
        outcome.abstention_directive = init_directive;
    }

    let max_iters = structured_keys
        .len()
        .saturating_add(outcome.hits.len())
        .saturating_add(4);

    for _pass in 0..max_iters {
        let pass_limit = if outcome.abstain_recommended {
            let guard_len = outcome
                .abstention_directive
                .as_deref()
                .map(|d| fitting_directive_chars(d, total_max_chars))
                .unwrap_or(0);
            evidence_max_chars.max(guard_len)
        } else {
            evidence_max_chars
        };

        let rendered = render_cascade_sections_tracked(outcome, pass_limit);
        let complete_hits: Vec<&ScoredMemoryHit> = outcome
            .hits
            .iter()
            .filter(|h| h.record.verified && rendered.complete_record_ids.contains(&h.record.id))
            .collect();
        let post_uncovered: Vec<String> = structured_keys
            .iter()
            .filter(|sk| {
                !is_pre_covered(sk)
                    && !complete_hits
                        .iter()
                        .any(|h| record_matches_structured_key(&h.record, sk))
            })
            .cloned()
            .collect();
        let effective_covered_count = complete_hits.len() + usize::from(pre_covered_factual_query);
        let post_abstain = cfg.abstention_enabled
            && ((outcome.query_targets_factual_key && effective_covered_count == 0)
                || !post_uncovered.is_empty());
        let (post_reason, post_directive) = build_abstention_details(
            post_abstain,
            effective_covered_count,
            outcome.hits.len(),
            &post_uncovered,
        );
        if outcome.uncovered_keys == post_uncovered
            && outcome.abstain_recommended == post_abstain
            && outcome.abstention_directive == post_directive
        {
            return rendered;
        }
        outcome.uncovered_keys = post_uncovered;
        outcome.abstain_recommended = post_abstain;
        outcome.abstention_reason = post_reason;
        outcome.abstention_directive = post_directive;
    }

    // Conservative fallback on nonconvergence: mark remaining un-pre-covered requested keys uncovered
    // and emit only the exact fitting abstention guard within `total_max_chars`.
    outcome.uncovered_keys = structured_keys
        .iter()
        .filter(|sk| !is_pre_covered(sk))
        .cloned()
        .collect();
    outcome.abstain_recommended = cfg.abstention_enabled
        && ((outcome.query_targets_factual_key && !pre_covered_factual_query)
            || !outcome.uncovered_keys.is_empty());
    let (fb_reason, fb_directive) = build_abstention_details(
        outcome.abstain_recommended,
        usize::from(pre_covered_factual_query),
        outcome.hits.len(),
        &outcome.uncovered_keys,
    );
    outcome.abstention_reason = fb_reason;
    outcome.abstention_directive = fb_directive;
    let fallback_cap = outcome
        .abstention_directive
        .as_deref()
        .map(|d| fitting_directive_chars(d, total_max_chars))
        .unwrap_or(0);
    render_cascade_sections_tracked(outcome, fallback_cap)
}

fn invalid_docset_err(detail: impl Into<String>) -> MonolithError {
    MonolithError::with_exit("invalid_docset_record", 65, detail)
}

fn parse_docset_json_record(val: &JsonValue, idx: usize) -> Result<MemoryRecord> {
    let obj = val
        .as_obj()
        .ok_or_else(|| invalid_docset_err("docset record must be a JSON object"))?;

    let id = match obj.get("id") {
        None => format!("doc_rec_{idx}"),
        Some(JsonValue::Str(s)) if !s.trim().is_empty() => s.trim().to_string(),
        Some(_) => {
            return Err(invalid_docset_err(
                "docset record id must be a non-empty string",
            ))
        }
    };

    let text = match obj
        .get("text")
        .or_else(|| obj.get("content"))
        .or_else(|| obj.get("body"))
    {
        Some(JsonValue::Str(s)) => s.clone(),
        _ => {
            return Err(invalid_docset_err(format!(
                "docset record {id} missing string text"
            )));
        }
    };

    let plane = match obj.get("plane") {
        None => MemoryPlane::DocsetRecord,
        Some(JsonValue::Str(s)) => match s.as_str() {
            "self" | "self_episode" | "episode" => MemoryPlane::SelfEpisode,
            "workspace" | "workspace_fact" => MemoryPlane::WorkspaceFact,
            "docset" | "docset_record" => MemoryPlane::DocsetRecord,
            other => {
                return Err(invalid_docset_err(format!(
                    "docset record {id} unknown plane: {other}"
                )));
            }
        },
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} plane must be string"
            )));
        }
    };

    let docset_id = match obj.get("docset_id").or_else(|| obj.get("docset")) {
        None => None,
        Some(JsonValue::Str(s)) => Some(s.clone()),
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} docset_id must be string"
            )));
        }
    };

    let canonical_key = match obj.get("canonical_key").or_else(|| obj.get("key")) {
        None => None,
        Some(JsonValue::Str(s)) => Some(s.clone()),
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} canonical_key must be string"
            )));
        }
    };

    let supersedes_id = match obj.get("supersedes_id").or_else(|| obj.get("supersedes")) {
        None => None,
        Some(JsonValue::Str(s)) => Some(s.clone()),
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} supersedes_id must be string"
            )));
        }
    };

    let updated_at_unix = match obj.get("updated_at_unix").or_else(|| obj.get("updated_at")) {
        None => 0,
        Some(JsonValue::Int(n)) if *n >= 0 => *n as u64,
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} updated_at_unix must be non-negative integer"
            )));
        }
    };

    // Strict boolean policy: only explicit JSON `true` is verified; omitted `verified` stays `false`;
    // non-boolean values ("false", 0, null, etc.) fail closed with rc=65.
    let verified = match obj.get("verified") {
        None => false,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} verified must be strict boolean"
            )));
        }
    };

    let confidence_milli = match obj.get("confidence_milli") {
        None => 1000,
        Some(JsonValue::Int(n)) if (0..=1000).contains(n) => *n as u16,
        Some(_) => {
            return Err(invalid_docset_err(format!(
                "docset record {id} confidence_milli must be integer in 0..=1000"
            )));
        }
    };

    let mut tags = Vec::new();
    if let Some(raw_tags) = obj.get("tags") {
        let arr = raw_tags.as_array().ok_or_else(|| {
            invalid_docset_err(format!("docset record {id} tags must be string array"))
        })?;
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                invalid_docset_err(format!("docset record {id} tag entry must be string"))
            })?;
            let t = s.trim();
            if !t.is_empty() {
                tags.push(t.to_string());
            }
        }
    }

    Ok(MemoryRecord {
        id,
        plane,
        text,
        canonical_key,
        supersedes_id,
        tags,
        docset_id,
        updated_at_unix,
        verified,
        confidence_milli,
    })
}

/// Strictly read-only loader for attached JSONL/JSON docset or library files (`O_NOFOLLOW`,
/// PWD symlink check for relative paths, zero writes).
pub fn load_docset_records_readonly(path: &Path) -> Result<Vec<MemoryRecord>> {
    if path.is_relative() {
        let cwd = std::env::current_dir()
            .map_err(|e| MonolithError::isolation_blocked(format!("current_dir failed: {e}")))?;
        let checked_cwd = assert_isolated_store_path(&cwd)?;
        assert_isolated_store_path(checked_cwd.join(path))?;
        if let Some(pwd_os) = std::env::var_os("PWD") {
            let pwd_path = std::path::PathBuf::from(&pwd_os);
            if pwd_path.is_absolute()
                && std::fs::canonicalize(&pwd_path).ok().as_ref() == Some(&checked_cwd)
            {
                assert_isolated_store_path(&pwd_path)?;
                assert_isolated_store_path(pwd_path.join(path))?;
            }
        }
    }
    let clean = assert_isolated_store_path(path)?;
    let bytes = read_regular_nofollow(&clean).map_err(|e| {
        if e.exit_code == 65 {
            e
        } else {
            MonolithError::with_exit(e.code, 65, e.detail)
        }
    })?;
    let text = String::from_utf8(bytes)
        .map_err(|_| invalid_docset_err("docset file is not valid UTF-8"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let parsed = strict_json_parse(trimmed)
            .map_err(|e| invalid_docset_err(format!("invalid docset JSON: {}", e.detail)))?;
        let arr = parsed
            .as_array()
            .ok_or_else(|| invalid_docset_err("expected JSON array in docset"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            out.push(parse_docset_json_record(item, idx)?);
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let val = strict_json_parse(l).map_err(|e| {
            invalid_docset_err(format!("invalid docset JSONL line {idx}: {}", e.detail))
        })?;
        out.push(parse_docset_json_record(&val, idx)?);
    }
    Ok(out)
}
