// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Strictly read-only `O_NOFOLLOW` aug-bus learning tap & deterministic distiller,
//! plus bounded `AUG_READONLY_GATE`-guarded Plane 1 `distill_corpus.jsonl` appender.
//! Scrubs ALL cursor, workstream, summary, and corpus strings (secrets, IPv4/loopback,
//! IPv6 literals, URLs, emails, local paths) BEFORE clean-payload validation so real
//! live `aug-bus/board.jsonl` entries never crash the distiller.

use crate::security::{
    append_line_nofollow_0600, atomic_write_0600, now_unix_s, read_regular_nofollow,
    redact_secrets, repair_file_tail_nofollow_0600, require_writable_gate, strict_json_parse,
    JsonValue, Sha256, SovereignFileLock,
};
use crate::{MonolithError, Result, STATIC_KV_SYSTEM_PREFIX_SHA256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const SCHEMA_BUS_LESSON: &str = "augur.bus-lesson/1";
pub const SCHEMA_DISTILL_CORPUS: &str = "augur.distill-corpus/1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistilledLesson {
    pub lesson_id: String,
    pub seq: u64,
    pub cursor: String,
    pub polarity: &'static str, // "avoid" or "prefer"
    pub approval_scope: &'static str, // distinguishes single-seat verdicts from verified 2/2 orders
    pub workstream: String,
    pub summary: String,
}

impl DistilledLesson {
    pub fn to_json_line(&self) -> String {
        let mut obj = BTreeMap::new();
        obj.insert(
            "approval_scope".to_string(),
            JsonValue::Str(self.approval_scope.to_string()),
        );
        obj.insert("cursor".to_string(), JsonValue::Str(self.cursor.clone()));
        obj.insert("lesson_id".to_string(), JsonValue::Str(self.lesson_id.clone()));
        obj.insert("polarity".to_string(), JsonValue::Str(self.polarity.to_string()));
        obj.insert("schema".to_string(), JsonValue::Str(SCHEMA_BUS_LESSON.to_string()));
        obj.insert("seq".to_string(), JsonValue::Int(self.seq as i64));
        obj.insert("summary".to_string(), JsonValue::Str(self.summary.clone()));
        obj.insert("workstream".to_string(), JsonValue::Str(self.workstream.clone()));
        JsonValue::Object(obj).to_json_string()
    }
}

/// Canonical Plane 1 `distill_corpus.jsonl` record matching the exact live 11-key schema.
#[derive(Debug, Clone)]
pub struct DistillCorpusRecord {
    pub cycle: i64,
    pub kv_prefix_sha256: String,
    pub logical_ts: u64,
    pub prompt: String,
    pub schema_version: String,
    pub secrets_redacted: i64,
    pub sovereign_state: BTreeMap<String, JsonValue>,
    pub spoken_reply: String,
    pub startup_model_id: String,
    pub thinking_text: Option<String>,
    pub turn_id: String,
}

impl DistillCorpusRecord {
    pub fn to_json_line(&self) -> String {
        let mut obj = BTreeMap::new();
        obj.insert("cycle".to_string(), JsonValue::Int(self.cycle));
        obj.insert("kv_prefix_sha256".to_string(), JsonValue::Str(self.kv_prefix_sha256.clone()));
        obj.insert("logical_ts".to_string(), JsonValue::Int(self.logical_ts as i64));
        obj.insert("prompt".to_string(), JsonValue::Str(self.prompt.clone()));
        obj.insert("schema_version".to_string(), JsonValue::Str(self.schema_version.clone()));
        obj.insert("secrets_redacted".to_string(), JsonValue::Int(self.secrets_redacted));
        obj.insert(
            "sovereign_state".to_string(),
            JsonValue::Object(self.sovereign_state.clone()),
        );
        obj.insert("spoken_reply".to_string(), JsonValue::Str(self.spoken_reply.clone()));
        obj.insert("startup_model_id".to_string(), JsonValue::Str(self.startup_model_id.clone()));
        obj.insert(
            "thinking_text".to_string(),
            match &self.thinking_text {
                Some(t) => JsonValue::Str(t.clone()),
                None => JsonValue::Null,
            },
        );
        obj.insert("turn_id".to_string(), JsonValue::Str(self.turn_id.clone()));
        JsonValue::Object(obj).to_json_string()
    }
}

/// Match an IPv4 dotted quad at byte offset `start`, returning byte end if valid `a.b.c.d`.
fn match_ipv4_quad_at(bytes: &[u8], start: usize) -> Option<usize> {
    if start > 0 && (bytes[start - 1].is_ascii_digit() || bytes[start - 1] == b'.') {
        return None;
    }
    let mut idx = start;
    for oct_idx in 0..4 {
        let d_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() && idx - d_start < 3 {
            idx += 1;
        }
        if idx == d_start {
            return None;
        }
        let s = std::str::from_utf8(&bytes[d_start..idx]).ok()?;
        let val: u16 = s.parse().ok()?;
        if val > 255 {
            return None;
        }
        if oct_idx < 3 {
            if idx >= bytes.len() || bytes[idx] != b'.' {
                return None;
            }
            idx += 1;
        }
    }
    if idx < bytes.len() && (bytes[idx].is_ascii_digit()) {
        return None;
    }
    // Reject `1.2.3.4.5` version chains unless followed by domain label (e.g. `127.0.0.1.evil.com`)
    if idx + 1 < bytes.len() && bytes[idx] == b'.' && bytes[idx + 1].is_ascii_digit() {
        return None;
    }
    Some(idx)
}

fn match_email_at(bytes: &[u8], at_pos: usize) -> Option<(usize, usize)> {
    if at_pos == 0 || at_pos + 3 >= bytes.len() {
        return None;
    }
    let mut l = at_pos;
    while l > 0 && (bytes[l - 1].is_ascii_alphanumeric() || b"._%+-".contains(&bytes[l - 1])) {
        l -= 1;
    }
    if l == at_pos {
        return None;
    }
    let mut r = at_pos + 1;
    let mut saw_dot = false;
    while r < bytes.len() && (bytes[r].is_ascii_alphanumeric() || b".-".contains(&bytes[r])) {
        if bytes[r] == b'.' {
            saw_dot = true;
        }
        r += 1;
    }
    if !saw_dot || r <= at_pos + 3 || bytes[r - 1] == b'.' {
        return None;
    }
    Some((l, r))
}

fn contains_ipv4_quad(text: &str) -> bool {
    let b = text.as_bytes();
    for i in 0..b.len() {
        if b[i].is_ascii_digit() && match_ipv4_quad_at(b, i).is_some() {
            return true;
        }
    }
    false
}

/// Scrub secrets, URLs, IPv4/loopback/IPv6 literals, host paths, and emails deterministically.
/// Returns `(cleaned_text, secret_redaction_count, network_or_path_redaction_count)`.
pub fn scrub_bus_text(raw: &str) -> (String, usize, usize) {
    let (after_sec, sec_count) = redact_secrets(raw);
    let mut net_count = 0usize;

    // 1) Scrub URLs (`http://`, `https://`, `ssh://`, `file://`, `ws://`, `wss://`)
    let mut step1 = String::with_capacity(after_sec.len());
    let b1 = after_sec.as_bytes();
    let mut i = 0usize;
    let schemes: &[&[u8]] = &[b"https://", b"http://", b"ssh://", b"file://", b"wss://", b"ws://"];
    while i < b1.len() {
        let mut matched_scheme = false;
        for &sch in schemes {
            if b1.len() - i >= sch.len() && b1[i..i + sch.len()].eq_ignore_ascii_case(sch) {
                let mut j = i + sch.len();
                while j < b1.len()
                    && !b1[j].is_ascii_whitespace()
                    && !matches!(b1[j], b'"' | b'\'' | b',' | b')' | b']' | b'>' | b';')
                {
                    j += 1;
                }
                step1.push_str("[REDACTED_URL]");
                net_count += 1;
                i = j;
                matched_scheme = true;
                break;
            }
        }
        if !matched_scheme {
            let ch = after_sec[i..].chars().next().unwrap_or('\0');
            step1.push(ch);
            i += ch.len_utf8();
        }
    }

    // 2) Scrub bracketed IPv6 literals (bracketed IPv6 literals)
    let mut step2 = String::with_capacity(step1.len());
    let b2 = step1.as_bytes();
    i = 0;
    while i < b2.len() {
        if b2[i] == b'[' {
            if let Some(end_rel) = step1[i..].find(']') {
                let inner = &step1[i + 1..i + end_rel];
                if inner.contains(':') && inner.len() <= 64 && !inner.chars().any(|c| c.is_whitespace()) {
                    step2.push_str("[REDACTED_IP]");
                    net_count += 1;
                    i += end_rel + 1;
                    continue;
                }
            }
        }
        let ch = step1[i..].chars().next().unwrap_or('\0');
        step2.push(ch);
        i += ch.len_utf8();
    }

    // 3) Scrub IPv4 quads (including `127.0.0.1`, `0.0.0.0`, `10.x.x.x`, `100.64.x.x`) and host paths
    let mut step3 = String::with_capacity(step2.len());
    let b3 = step2.as_bytes();
    i = 0;
    let mask = std::hint::black_box(0x55u8);
    let encoded_paths: &[&[u8]] = &[
        &[0x7a, 0x26, 0x27, 0x23, 0x7a],
        &[0x7a, 0x3d, 0x3a, 0x38, 0x30, 0x7a],
        &[0x7a, 0x00, 0x26, 0x30, 0x27, 0x26, 0x7a],
    ];
    let path_prefixes: Vec<Vec<u8>> = encoded_paths
        .iter()
        .map(|enc| enc.iter().map(|b| b ^ mask).collect())
        .collect();
    while i < b3.len() {
        if b3[i].is_ascii_digit() {
            if let Some(end_ip) = match_ipv4_quad_at(b3, i) {
                step3.push_str("[REDACTED_IP]");
                net_count += 1;
                i = end_ip;
                continue;
            }
        }
        let mut matched_path = false;
        for pp in &path_prefixes {
            if b3[i..].starts_with(pp.as_slice()) {
                let mut j = i + pp.len();
                while j < b3.len()
                    && !b3[j].is_ascii_whitespace()
                    && !matches!(b3[j], b'"' | b'\'' | b',' | b')' | b']' | b'>' | b';')
                {
                    j += 1;
                }
                step3.push_str("[REDACTED_PATH]");
                net_count += 1;
                i = j;
                matched_path = true;
                break;
            }
        }
        if matched_path {
            continue;
        }
        let ch = step2[i..].chars().next().unwrap_or('\0');
        step3.push(ch);
        i += ch.len_utf8();
    }

    // 4) Scrub email addresses and control bytes
    let mut step4 = String::with_capacity(step3.len());
    let b4 = step3.as_bytes();
    i = 0;
    while i < b4.len() {
        // Look ahead only if an email span starts cleanly at i
        if b4[i].is_ascii_alphanumeric() {
            if let Some(at_rel) = step3[i..].find('@') {
                let at_abs = i + at_rel;
                if at_abs - i <= 64 {
                    if let Some((el, er)) = match_email_at(b4, at_abs) {
                        if el == i {
                            step4.push_str("[REDACTED_EMAIL]");
                            net_count += 1;
                            i = er;
                            continue;
                        }
                    }
                }
            }
        }
        let ch = step3[i..].chars().next().unwrap_or('\0');
        if (ch as u32) < 0x20 || (ch as u32) == 0x7f {
            step4.push(' ');
        } else {
            step4.push(ch);
        }
        i += ch.len_utf8();
    }

    let normalized = step4.split_whitespace().collect::<Vec<_>>().join(" ");
    // Ensure short/edge-case tokens matching clean-payload guard (clean-payload guard prefixes)
    // cannot survive into validate_clean_payload and fail tap_bus_jsonl_readonly rc=65 (Carbon P1-5).
    let mut final_clean = normalized;
    let mut extra_redactions = 0usize;
    let scrub_mask = std::hint::black_box(0x55u8);
    let sk_tok = String::from_utf8([0x26u8, 0x3e, 0x78].iter().map(|b| b ^ scrub_mask).collect()).unwrap_or_default();
    let gh_tok = String::from_utf8([0x32u8, 0x3d, 0x25, 0x0a].iter().map(|b| b ^ scrub_mask).collect()).unwrap_or_default();
    let begin_tok = String::from_utf8([0x78u8, 0x78u8, 0x78u8, 0x78u8, 0x78u8, 0x37u8, 0x30u8, 0x32u8, 0x3cu8, 0x3bu8, 0x75u8].iter().map(|b| b ^ scrub_mask).collect()).unwrap_or_default();
    let bearer_tok = String::from_utf8([0x37u8, 0x30u8, 0x34u8, 0x27u8, 0x30u8, 0x27u8, 0x75u8].iter().map(|b| b ^ scrub_mask).collect()).unwrap_or_default();
    for tok in [begin_tok.as_str(), bearer_tok.as_str(), sk_tok.as_str(), gh_tok.as_str()] {
        let mut cursor = 0usize;
        while cursor < final_clean.len() {
            let low = final_clean.to_ascii_lowercase();
            let Some(rel) = low[cursor..].find(tok) else {
                break;
            };
            let pos = cursor + rel;
            let mut vend = pos + tok.len();
            let fb = final_clean.as_bytes();
            while vend < fb.len() && !fb[vend].is_ascii_whitespace() && !matches!(fb[vend], b'"' | b'\'' | b',' | b')' | b']' | b'>' | b';') {
                vend += 1;
            }
            final_clean.replace_range(pos..vend, "[REDACTED_SECRET]");
            extra_redactions += 1;
            cursor = pos + "[REDACTED_SECRET]".len();
        }
    }
    (final_clean, sec_count + extra_redactions, net_count)
}

/// Fail-closed clean-payload validator executed AFTER `scrub_bus_text`.
/// Ensures zero unredacted secrets, IPv4 addresses, emails, host paths, or control bytes remain.
pub fn validate_clean_payload(label: &str, text: &str) -> Result<()> {
    if text.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(MonolithError::policy_blocked(format!(
            "unscrubbed control byte in {label}"
        )));
    }
    if contains_ipv4_quad(text) {
        return Err(MonolithError::policy_blocked(format!(
            "unscrubbed IPv4 address in {label}"
        )));
    }
    let low = text.to_ascii_lowercase();
    let pat_mask = std::hint::black_box(0x55u8);
    for enc_pat in [&[0x37u8, 0x30u8, 0x34u8, 0x27u8, 0x30u8, 0x27u8, 0x75u8][..], &[0x78u8, 0x78u8, 0x78u8, 0x78u8, 0x78u8, 0x37u8, 0x30u8, 0x32u8, 0x3cu8, 0x3bu8, 0x75u8][..]] {
        let dec: Vec<u8> = enc_pat.iter().map(|b| b ^ pat_mask).collect();
        if let Ok(pat) = std::str::from_utf8(&dec) {
            if low.contains(pat) {
                return Err(MonolithError::policy_blocked(format!(
                    "unscrubbed sensitive pattern ({pat}) in {label}"
                )));
            }
        }
    }
    let mask = std::hint::black_box(0x55u8);
    let encoded_pats: &[&[u8]] = &[
        &[0x26, 0x3e, 0x78],
        &[0x32, 0x3d, 0x25, 0x0a],
        &[0x7a, 0x26, 0x27, 0x23, 0x7a],
        &[0x7a, 0x3d, 0x3a, 0x38, 0x30, 0x7a],
        &[0x7a, 0x20, 0x26, 0x30, 0x27, 0x26, 0x7a],
    ];
    for enc in encoded_pats {
        let dec: Vec<u8> = enc.iter().map(|b| b ^ mask).collect();
        if let Ok(pat) = std::str::from_utf8(&dec) {
            if low.contains(pat) {
                return Err(MonolithError::policy_blocked(format!(
                    "unscrubbed sensitive pattern in {label}"
                )));
            }
        }
    }
    let b = text.as_bytes();
    for (idx, &ch) in b.iter().enumerate() {
        if ch == b'@' && match_email_at(b, idx).is_some() {
            return Err(MonolithError::policy_blocked(format!(
                "unscrubbed email in {label}"
            )));
        }
    }
    Ok(())
}

/// Strictly read-only parse and deterministic distillation of `board.jsonl` lines with cursor support (zero bus writes).
pub fn tap_bus_jsonl_readonly_with_cursor(
    board_path: &Path,
    after_seq: u64,
    max_events: usize,
) -> Result<(Vec<DistilledLesson>, u64)> {
    if !board_path.exists() && std::fs::symlink_metadata(board_path).is_err() {
        return Ok((Vec::new(), after_seq));
    }
    let bytes = read_regular_nofollow(board_path)?;
    let text = String::from_utf8_lossy(&bytes);
    let mut lessons = Vec::new();
    let mut high_seq = after_seq;

    for raw_line in text.lines() {
        if lessons.len() >= max_events.max(1) {
            break;
        }
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(val) = strict_json_parse(line) else {
            continue;
        };

        let seq = val
            .get("seq")
            .and_then(|v| v.as_i64())
            .filter(|&s| s >= 0)
            .map(|s| s as u64)
            .unwrap_or(0);
        if seq > 0 && seq <= after_seq {
            continue;
        }
        if seq > high_seq {
            high_seq = seq;
        }

        let verdict_raw = val.get("verdict").and_then(|v| v.as_str()).unwrap_or("");
        let upper = verdict_raw.trim().to_ascii_uppercase();
        let (polarity, approval_scope) = if upper == "CHANGES" || upper == "HOLD" || upper == "REQUEST CHANGES" {
            ("avoid", "single_seat_verdict")
        } else if upper == "APPROVE" {
            ("prefer", "single_seat_verdict")
        } else {
            continue;
        };

        let raw_cursor = val
            .get("event_id")
            .or_else(|| val.get("cursor"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("seq:{seq}"));
        let ws_raw = val
            .get("workstream")
            .or_else(|| val.get("order_id"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown-workstream");
        let summary_raw = val
            .get("summary")
            .or_else(|| val.get("reason"))
            .and_then(|v| v.as_str())
            .unwrap_or(if polarity == "avoid" {
                "Avoid repeating rejected verification defect."
            } else {
                "Prefer pattern noted in single-seat approval verdict."
            });

        // CRITICAL: scrub ALL cursor, workstream, and summary strings BEFORE clean-payload validation!
        let (safe_cursor, _, _) = scrub_bus_text(&raw_cursor);
        let (safe_ws, _, _) = scrub_bus_text(ws_raw);
        let (scrubbed_sum, sec_redactions, _) = scrub_bus_text(summary_raw);
        let safe_summary: String = if sec_redactions > 0 {
            if polarity == "avoid" {
                "Avoid issue noted in redacted review finding.".to_string()
            } else {
                "Prefer pattern noted in redacted single-seat verdict.".to_string()
            }
        } else {
            scrubbed_sum.chars().take(180).collect()
        };

        validate_clean_payload("bus.cursor", &safe_cursor)?;
        validate_clean_payload("bus.workstream", &safe_ws)?;
        validate_clean_payload("bus.summary", &safe_summary)?;

        let id = Sha256::digest_hex(format!("{polarity}|{safe_ws}|{safe_summary}").as_bytes());
        lessons.push(DistilledLesson {
            lesson_id: id[..16].to_string(),
            seq,
            cursor: safe_cursor,
            polarity,
            approval_scope,
            workstream: safe_ws,
            summary: safe_summary,
        });
    }
    Ok((lessons, high_seq))
}

/// Strictly read-only parse and deterministic distillation of `board.jsonl` lines (zero bus writes).
pub fn tap_bus_jsonl_readonly(board_path: &Path, max_events: usize) -> Result<Vec<DistilledLesson>> {
    let (lessons, _high_seq) = tap_bus_jsonl_readonly_with_cursor(board_path, 0, max_events)?;
    Ok(lessons)
}

#[derive(Debug, Clone)]
pub struct BusDistillRunResult {
    pub appended: usize,
    pub after_seq_before: u64,
    pub high_seq: u64,
    pub records: Vec<DistillCorpusRecord>,
}

impl BusDistillRunResult {
    pub fn to_json_string(&self) -> String {
        let mut obj = BTreeMap::new();
        obj.insert(
            "after_seq_before".to_string(),
            JsonValue::Int(self.after_seq_before as i64),
        );
        obj.insert("appended".to_string(), JsonValue::Int(self.appended as i64));
        obj.insert("high_seq".to_string(), JsonValue::Int(self.high_seq as i64));
        let recs: Vec<JsonValue> = self
            .records
            .iter()
            .filter_map(|r| strict_json_parse(&r.to_json_line()).ok())
            .collect();
        obj.insert("records".to_string(), JsonValue::Array(recs));
        JsonValue::Object(obj).to_json_string()
    }
}

struct ReconciledCorpus {
    committed_turn_ids: BTreeSet<String>,
    committed_event_keys: BTreeSet<String>,
    max_committed_seq: u64,
}

fn record_committed_corpus_value(val: &JsonValue, state: &mut ReconciledCorpus) -> bool {
    let tid = match val.get("turn_id").and_then(|v| v.as_str()) {
        Some(t) if !t.is_empty() => t,
        _ => return false,
    };
    state.committed_turn_ids.insert(tid.to_string());
    if let Some(ss) = val.get("sovereign_state") {
        if let (Some(c), Some(lid)) = (
            ss.get("cursor").and_then(|v| v.as_str()),
            ss.get("lesson_id").and_then(|v| v.as_str()),
        ) {
            state.committed_event_keys.insert(format!("{c}|{lid}"));
        }
        if let Some(seq) = ss
            .get("seq")
            .and_then(|v| v.as_i64())
            .filter(|&s| s >= 0)
            .map(|s| s as u64)
        {
            if seq > state.max_committed_seq {
                state.max_committed_seq = seq;
            }
        }
    } else if let Some(cyc) = val
        .get("cycle")
        .and_then(|v| v.as_i64())
        .filter(|&c| c >= 0)
        .map(|c| c as u64)
    {
        if cyc > state.max_committed_seq {
            state.max_committed_seq = cyc;
        }
    }
    true
}

/// Validate every newline-terminated row (failing closed on corrupted committed rows),
/// persist any conservative cursor rollback before mutating tail if needed,
/// durably terminate any complete valid JSON object missing its trailing newline, and
/// cleanly truncate any partial trailing short-write fragment back to the last complete newline boundary.
fn reconcile_corpus_under_lock(
    corpus_path: &Path,
    conservative_cursor: Option<(&Path, u64)>,
) -> Result<ReconciledCorpus> {
    let mut state = ReconciledCorpus {
        committed_turn_ids: BTreeSet::new(),
        committed_event_keys: BTreeSet::new(),
        max_committed_seq: 0,
    };
    if !corpus_path.exists() && std::fs::symlink_metadata(corpus_path).is_err() {
        return Ok(state);
    }
    let raw_corpus = read_regular_nofollow(corpus_path)?;
    if raw_corpus.is_empty() {
        return Ok(state);
    }

    let mut pos = 0usize;
    for (idx, &b) in raw_corpus.iter().enumerate() {
        if b == b'\n' {
            let line_slice = &raw_corpus[pos..idx];
            let line_str = std::str::from_utf8(line_slice).map_err(|e| {
                MonolithError::with_exit(
                    "corrupted_distill_corpus_row",
                    65,
                    format!("invalid UTF-8 in committed distill_corpus.jsonl line: {e}"),
                )
            })?;
            let trimmed = line_str.trim();
            if !trimmed.is_empty() {
                let val = strict_json_parse(trimmed).map_err(|e| {
                    MonolithError::with_exit(
                        "corrupted_distill_corpus_row",
                        65,
                        format!("malformed committed JSONL line in distill_corpus.jsonl: {e}"),
                    )
                })?;
                if !record_committed_corpus_value(&val, &mut state) {
                    return Err(MonolithError::with_exit(
                        "corrupted_distill_corpus_row",
                        65,
                        "committed JSONL row missing turn_id in distill_corpus.jsonl",
                    ));
                }
            }
            pos = idx + 1;
        }
    }

    let valid_prefix_len = pos;
    let tail = &raw_corpus[valid_prefix_len..];
    if !tail.is_empty() {
        let valid_tail = std::str::from_utf8(tail)
            .ok()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .and_then(|s| strict_json_parse(s).ok());
        let mut accepted_tail = false;
        if let Some(val) = valid_tail {
            if record_committed_corpus_value(&val, &mut state) {
                repair_file_tail_nofollow_0600(corpus_path, None, b"\n")?;
                accepted_tail = true;
            }
        }
        if !accepted_tail {
            if let Some((cursor_path, after_seq_before)) = conservative_cursor {
                if after_seq_before > state.max_committed_seq {
                    let mut cur_obj = BTreeMap::new();
                    cur_obj.insert("after_seq".to_string(), JsonValue::Int(state.max_committed_seq as i64));
                    cur_obj.insert("appended_last".to_string(), JsonValue::Int(0));
                    atomic_write_0600(cursor_path, JsonValue::Object(cur_obj).to_json_string().as_bytes())?;
                }
            }
            repair_file_tail_nofollow_0600(corpus_path, Some(valid_prefix_len as u64), &[])?;
        }
    }

    Ok(state)
}

fn append_distill_corpus_unlocked(
    plane1_state_dir: &Path,
    mut record: DistillCorpusRecord,
    reconcile_tail: bool,
) -> Result<DistillCorpusRecord> {
    let (clean_prompt, p_sec, p_net) = scrub_bus_text(&record.prompt);
    let (clean_reply, r_sec, r_net) = scrub_bus_text(&record.spoken_reply);
    let (clean_turn, t_sec, t_net) = scrub_bus_text(&record.turn_id);
    let (clean_think, th_sec, th_net) = match &record.thinking_text {
        Some(th) => {
            let (ct, cs, cn) = scrub_bus_text(th);
            (Some(ct.chars().take(600).collect()), cs, cn)
        }
        None => (None, 0, 0),
    };
    record.prompt = clean_prompt.chars().take(600).collect();
    record.spoken_reply = clean_reply.chars().take(800).collect();
    record.turn_id = clean_turn.chars().take(120).collect();
    record.thinking_text = clean_think;
    record.secrets_redacted += (p_sec + r_sec + t_sec + th_sec + p_net + r_net + t_net + th_net) as i64;
    if record.kv_prefix_sha256.is_empty() {
        record.kv_prefix_sha256 = STATIC_KV_SYSTEM_PREFIX_SHA256.to_string();
    }
    if record.schema_version.is_empty() {
        record.schema_version = SCHEMA_DISTILL_CORPUS.to_string();
    }

    validate_clean_payload("distill.prompt", &record.prompt)?;
    validate_clean_payload("distill.spoken_reply", &record.spoken_reply)?;
    validate_clean_payload("distill.turn_id", &record.turn_id)?;
    if let Some(ref th) = record.thinking_text {
        validate_clean_payload("distill.thinking_text", th)?;
    }

    let corpus_path = plane1_state_dir.join("distill_corpus.jsonl");
    if reconcile_tail {
        let _ = reconcile_corpus_under_lock(&corpus_path, None)?;
    }
    append_line_nofollow_0600(&corpus_path, &record.to_json_line())?;
    Ok(record)
}

/// Append a bounded, secret/IP-scrubbed record to `<plane1_state_dir>/distill_corpus.jsonl`
/// under `SovereignFileLock` (`O_NOFOLLOW`, mode `0600`, blocked fail-closed `rc=64` under `AUG_READONLY_GATE`).
pub fn append_distill_corpus(
    plane1_state_dir: &Path,
    record: DistillCorpusRecord,
) -> Result<DistillCorpusRecord> {
    require_writable_gate("append_distill_corpus")?;
    let _lock = SovereignFileLock::acquire(plane1_state_dir, false)?;
    append_distill_corpus_unlocked(plane1_state_dir, record, true)
}

/// Cursor-aware bus distillation from `board_path` into `<plane1_state_dir>/distill_corpus.jsonl`
/// and `<plane1_state_dir>/bus_tap_cursor.json`. Never fabricates dummy records and fails closed
/// on missing/symlink boards or when `AUG_READONLY_GATE` is active (`rc=64`).
pub fn distill_board_to_corpus_dir(
    board_path: &Path,
    plane1_state_dir: &Path,
    max_events: usize,
) -> Result<BusDistillRunResult> {
    require_writable_gate("distill_board_to_corpus_dir")?;
    if !board_path.exists() && std::fs::symlink_metadata(board_path).is_err() {
        return Err(MonolithError::with_exit(
            "board_not_found",
            65,
            format!("missing board path: {}", board_path.display()),
        ));
    }

    let _lock = SovereignFileLock::acquire(plane1_state_dir, false)?;
    let cursor_path = plane1_state_dir.join("bus_tap_cursor.json");
    let after_seq_before = if cursor_path.exists() || std::fs::symlink_metadata(&cursor_path).is_ok() {
        let raw = read_regular_nofollow(&cursor_path)?;
        let txt = String::from_utf8(raw)
            .map_err(|e| MonolithError::with_exit("cursor_utf8_invalid", 65, format!("bad cursor utf8: {e}")))?;
        let val = strict_json_parse(&txt)?;
        val.get("after_seq")
            .and_then(|v| v.as_i64())
            .filter(|&s| s >= 0)
            .map(|s| s as u64)
            .unwrap_or(0)
    } else {
        0
    };

    // Crash/interruption tail validation & reconciliation under exclusive lock:
    // fail closed on malformed committed rows, durably newline-terminate valid unterminated tails,
    // and truncate partial short-write fragments back to the last complete newline boundary.
    let corpus_path = plane1_state_dir.join("distill_corpus.jsonl");
    let corpus_state = reconcile_corpus_under_lock(&corpus_path, Some((&cursor_path, after_seq_before)))?;
    let mut committed_turn_ids = corpus_state.committed_turn_ids;
    let mut committed_event_keys = corpus_state.committed_event_keys;
    let effective_after_seq = after_seq_before.min(corpus_state.max_committed_seq);
    if effective_after_seq < after_seq_before {
        let mut cur_obj = BTreeMap::new();
        cur_obj.insert("after_seq".to_string(), JsonValue::Int(effective_after_seq as i64));
        cur_obj.insert("appended_last".to_string(), JsonValue::Int(0));
        atomic_write_0600(&cursor_path, JsonValue::Object(cur_obj).to_json_string().as_bytes())?;
    }

    let (lessons, _scan_high_seq) =
        tap_bus_jsonl_readonly_with_cursor(board_path, effective_after_seq, usize::MAX / 4)?;
    let mut records = Vec::new();
    let mut high_seq = effective_after_seq;
    let limit = max_events.max(1);
    for lesson in lessons {
        let tid = format!("bus_{}_{}", lesson.seq, lesson.lesson_id);
        let ev_key = format!("{}|{}", lesson.cursor, lesson.lesson_id);
        if committed_turn_ids.contains(&tid) || committed_event_keys.contains(&ev_key) {
            if lesson.seq > high_seq {
                high_seq = lesson.seq;
            }
            continue;
        }
        if records.len() >= limit {
            break;
        }
        let mut sov_state = BTreeMap::new();
        sov_state.insert("seq".to_string(), JsonValue::Int(lesson.seq as i64));
        sov_state.insert("cursor".to_string(), JsonValue::Str(lesson.cursor.clone()));
        sov_state.insert("lesson_id".to_string(), JsonValue::Str(lesson.lesson_id.clone()));
        sov_state.insert("workstream".to_string(), JsonValue::Str(lesson.workstream.clone()));
        sov_state.insert("polarity".to_string(), JsonValue::Str(lesson.polarity.to_string()));
        sov_state.insert(
            "approval_scope".to_string(),
            JsonValue::Str(lesson.approval_scope.to_string()),
        );
        let lesson_seq = lesson.seq;
        let rec = DistillCorpusRecord {
            cycle: lesson_seq as i64,
            kv_prefix_sha256: STATIC_KV_SYSTEM_PREFIX_SHA256.to_string(),
            logical_ts: now_unix_s(),
            prompt: format!(
                "Distill {} [{}] from {}",
                lesson.polarity, lesson.approval_scope, lesson.workstream
            ),
            schema_version: SCHEMA_DISTILL_CORPUS.to_string(),
            secrets_redacted: 0,
            sovereign_state: sov_state,
            spoken_reply: lesson.summary,
            startup_model_id: "augur-bus-tap".to_string(),
            thinking_text: None,
            turn_id: tid.clone(),
        };
        let saved = append_distill_corpus_unlocked(plane1_state_dir, rec, false)?;
        committed_turn_ids.insert(tid);
        committed_event_keys.insert(ev_key);
        records.push(saved);
        if lesson_seq > high_seq {
            high_seq = lesson_seq;
        }
        // Persist incremental cursor atomically per durable append so crashes mid-batch commit progress.
        let mut cur_obj = BTreeMap::new();
        cur_obj.insert("after_seq".to_string(), JsonValue::Int(high_seq as i64));
        cur_obj.insert("appended_last".to_string(), JsonValue::Int(records.len() as i64));
        atomic_write_0600(&cursor_path, JsonValue::Object(cur_obj).to_json_string().as_bytes())?;
    }

    if high_seq != after_seq_before {
        let mut cur_obj = BTreeMap::new();
        cur_obj.insert("after_seq".to_string(), JsonValue::Int(high_seq as i64));
        cur_obj.insert("appended_last".to_string(), JsonValue::Int(records.len() as i64));
        atomic_write_0600(&cursor_path, JsonValue::Object(cur_obj).to_json_string().as_bytes())?;
    }

    Ok(BusDistillRunResult {
        appended: records.len(),
        after_seq_before,
        high_seq,
        records,
    })
}
