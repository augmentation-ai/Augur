// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Clean-room 7-domain multi-model distillation bridge and `AUGNIDX1` heatmap generator.

use crate::crypto::{fnv1a64, sha256_hex};
use std::collections::{BTreeMap, BTreeSet};

pub const DOMAINS: [&str; 7] = [
    "chat_short",
    "code_math",
    "general",
    "long_doc",
    "rust_systems",
    "tool_json",
    "vision_multimodal",
];

pub const IDLE_STUB_MARKER: &str = "idle engineering proposal";

pub fn default_experts_for_domain(domain: &str) -> &'static [(u16, u16, u32)] {
    match domain {
        "chat_short" => &[(0, 10, 32768), (1, 14, 24576), (2, 3, 16384)],
        "code_math" => &[(0, 2, 32768), (1, 7, 28672), (2, 11, 20480)],
        "long_doc" => &[(0, 8, 32768), (1, 15, 28672), (2, 4, 20480)],
        "rust_systems" => &[(0, 0, 32768), (1, 1, 28672), (2, 13, 24576)],
        "tool_json" => &[(0, 4, 32768), (1, 6, 24576), (2, 2, 20480)],
        "vision_multimodal" => &[(0, 6, 32768), (1, 9, 24576), (2, 12, 16384)],
        _ => &[(0, 12, 32768), (1, 5, 24576), (2, 9, 16384)],
    }
}

/// Deterministically scrub credential/token/key shapes without relying on regex crates.
pub fn scrub_secrets(text: &str) -> (String, usize) {
    let mut redactions = 0usize;
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let prefixes = [
        "sk-",
        "AIza",
        "ghp_",
        "gho_",
        "github_pat_",
        "hf_",
        "AKIA",
        "xoxb-",
        "xoxp-",
        "eyJ",
    ];
    let pem_begin = "-----BEGIN ";
    let pem_end = "PRIVATE KEY-----";
    if let Some(start) = rest.find(pem_begin) {
        if let Some(end_rel) = rest[start..].find(pem_end) {
            let after = start + end_rel + pem_end.len();
            let mut joined = String::with_capacity(text.len());
            joined.push_str(&text[..start]);
            joined.push_str("[REDACTED_PRIVATE_KEY]");
            joined.push_str(&text[after..]);
            let (inner, inner_cnt) = scrub_secrets(&joined);
            return (inner, inner_cnt + 1);
        }
    }

    while !rest.is_empty() {
        let mut earliest: Option<(usize, &str)> = None;
        for &pfx in &prefixes {
            if let Some(pos) = rest.find(pfx) {
                let boundary_ok = pos == 0
                    || !rest[..pos]
                        .chars()
                        .next_back()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
                if boundary_ok && earliest.is_none_or(|(bp, _)| pos < bp) {
                    earliest = Some((pos, pfx));
                }
            }
        }
        if let Some(bpos) = rest.find("Bearer ") {
            if earliest.is_none_or(|(bp, _)| bpos < bp) {
                earliest = Some((bpos, "Bearer "));
            }
        }

        let Some((pos, pfx)) = earliest else {
            out.push_str(rest);
            break;
        };

        out.push_str(&rest[..pos]);
        let after_pfx = &rest[pos + pfx.len()..];
        let tok_len = after_pfx
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | '+' | '=')))
            .unwrap_or(after_pfx.len());
        if tok_len >= 8 {
            if pfx == "Bearer " {
                out.push_str("Bearer [REDACTED_TOKEN]");
            } else {
                out.push_str("[REDACTED_KEY]");
            }
            redactions += 1;
            rest = &after_pfx[tok_len..];
        } else {
            out.push_str(pfx);
            rest = after_pfx;
        }
    }
    (out, redactions)
}

#[derive(Debug, Clone)]
pub struct RawDistillInput {
    pub source_kind: String,
    pub seq: u64,
    pub text: String,
    pub has_tool_metadata: bool,
    pub experts: Vec<(u16, u16)>,
    pub cluster: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnifiedCorpusRow {
    pub id: String,
    pub source: String,
    pub seq: u64,
    pub domain: String,
    pub text_sha256: String,
    pub text: String,
    pub secrets_redacted: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationRow {
    pub id: String,
    pub domain: String,
    /// Optional validated cluster id (`[a-z0-9_-]{1,48}`); `None` serializes as JSON `null`, never `"~"`.
    pub cluster: Option<String>,
    pub experts: Vec<(u16, u16)>,
}

impl ObservationRow {
    pub fn to_json_line(&self) -> String {
        let cluster_json = match &self.cluster {
            Some(c) => format!("\"{c}\""),
            None => "null".to_string(),
        };
        let exp_str: Vec<String> = self.experts.iter().map(|(l, e)| format!("[{l},{e}]")).collect();
        format!(
            "{{\"cluster\":{cluster_json},\"domain\":\"{}\",\"experts\":[{}],\"id\":\"{}\"}}",
            self.domain,
            exp_str.join(","),
            self.id
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct BridgeStats {
    pub input_rows: usize,
    pub empty_rows: usize,
    pub idle_stubs_dropped: usize,
    pub secrets_scrubbed: usize,
    pub duplicates_dropped: usize,
}

#[derive(Debug, Clone)]
pub struct BridgeOutput {
    pub corpus_rows: Vec<UnifiedCorpusRow>,
    pub observation_rows: Vec<ObservationRow>,
    pub domain_hits: BTreeMap<String, usize>,
    pub heatmap_text: String,
    pub stats: BridgeStats,
}

pub fn validate_cluster_id(raw: Option<&str>) -> Option<String> {
    let val = raw?.trim();
    if val.is_empty() || val.len() > 48 || val == "~" {
        return None;
    }
    if val
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
    {
        Some(val.to_string())
    } else {
        None
    }
}

pub fn classify_domain(text: &str, has_tool_metadata: bool) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if has_tool_metadata {
        return "tool_json";
    }
    if lower.contains("vision")
        || lower.contains("image_rgb")
        || lower.contains("multimodal")
        || lower.contains("rgba")
    {
        return "vision_multimodal";
    }
    if lower.contains("rust")
        || lower.contains("cargo")
        || lower.contains("clippy")
        || lower.contains("rustc")
        || lower.contains("crate::")
    {
        return "rust_systems";
    }
    if lower.contains("def ")
        || lower.contains("algorithm")
        || lower.contains("patch")
        || lower.contains("refactor")
        || lower.contains("mutex")
        || lower.contains("kernel")
    {
        return "code_math";
    }
    if lower.contains("{\"") || lower.contains("json") || lower.contains("schema") || lower.contains("toolcall") {
        return "tool_json";
    }
    if text.len() > 2048 {
        return "long_doc";
    }
    if text.trim().len() <= 32 {
        return "chat_short";
    }
    "general"
}

pub fn build_heatmap_augnidx1(
    domain_hits: &BTreeMap<String, usize>,
    domain_scores: &BTreeMap<String, BTreeMap<(u16, u16), u32>>,
) -> String {
    let mut lines: Vec<String> = vec!["AUGNIDX1".to_string()];
    let mut sorted_domains: Vec<&str> = DOMAINS.to_vec();
    sorted_domains.sort_unstable();
    for dom in sorted_domains {
        let hits = (*domain_hits.get(dom).unwrap_or(&0)).max(1);
        lines.push(format!("D\t{dom}\tAUGNIDX1:{dom}\t~\t{hits}"));
        let mut scores: BTreeMap<(u16, u16), u32> = domain_scores.get(dom).cloned().unwrap_or_default();
        if scores.is_empty() {
            for &(layer, expert, score) in default_experts_for_domain(dom) {
                scores.insert((layer, expert), score);
            }
        }
        let mut ranked: Vec<((u16, u16), u32)> = scores
            .into_iter()
            .map(|(k, v)| (k, v.clamp(1, 65535)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for ((layer, expert), score) in ranked.into_iter().take(16) {
            lines.push(format!("E\t{dom}\t{layer}\t{expert}\t{score}"));
        }
    }
    let body = format!("{}\n", lines.join("\n"));
    let crc = fnv1a64(body.as_bytes());
    format!("{body}CRC:{crc:016x}\n")
}

pub fn verify_heatmap_crc(heatmap: &str) -> Result<usize, &'static str> {
    if !heatmap.starts_with("AUGNIDX1\n") {
        return Err("missing AUGNIDX1 header");
    }
    let idx = heatmap.rfind("\nCRC:").ok_or("missing CRC footer")?;
    let body = &heatmap[..=idx];
    let crc_line = heatmap[idx + 5..].trim();
    if crc_line.len() != 16 {
        return Err("invalid CRC footer length");
    }
    let got_crc = u64::from_str_radix(crc_line, 16).map_err(|_| "invalid CRC hex")?;
    let expect_crc = fnv1a64(body.as_bytes());
    if got_crc != expect_crc {
        return Err("CRC mismatch");
    }
    let domain_lines = body.lines().filter(|l| l.starts_with("D\t")).count();
    Ok(domain_lines)
}

pub fn run_bridge(inputs: &[RawDistillInput]) -> BridgeOutput {
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut corpus_rows = Vec::new();
    let mut observation_rows = Vec::new();
    let mut domain_hits: BTreeMap<String, usize> = BTreeMap::new();
    let mut domain_scores: BTreeMap<String, BTreeMap<(u16, u16), u32>> = BTreeMap::new();
    let mut stats = BridgeStats::default();

    for inp in inputs {
        stats.input_rows += 1;
        let trimmed = inp.text.trim();
        if trimmed.is_empty() {
            stats.empty_rows += 1;
            continue;
        }
        if trimmed.to_ascii_lowercase().contains(IDLE_STUB_MARKER) {
            stats.idle_stubs_dropped += 1;
            continue;
        }
        let (clean_text, n_red) = scrub_secrets(trimmed);
        stats.secrets_scrubbed += n_red;
        let digest = sha256_hex(clean_text.as_bytes());
        let dedup_key = (inp.source_kind.clone(), digest.clone());
        if !seen.insert(dedup_key) {
            stats.duplicates_dropped += 1;
            continue;
        }
        let dom = classify_domain(&clean_text, inp.has_tool_metadata).to_string();
        *domain_hits.entry(dom.clone()).or_insert(0) += 1;

        let mut experts = Vec::new();
        let score_map = domain_scores.entry(dom.clone()).or_default();
        for &(l, e) in inp.experts.iter().take(16) {
            if l < 256 && e < 256 {
                experts.push((l, e));
                *score_map.entry((l, e)).or_insert(0) += 4096;
            }
        }
        if experts.is_empty() {
            for &(l, e, w) in default_experts_for_domain(&dom) {
                experts.push((l, e));
                *score_map.entry((l, e)).or_insert(0) += (w / 16).max(1);
            }
        }

        let row_id = format!("{}:{}", inp.source_kind, &digest[..16]);
        let truncated: String = clean_text.chars().take(4096).collect();
        corpus_rows.push(UnifiedCorpusRow {
            id: row_id.clone(),
            source: inp.source_kind.clone(),
            seq: inp.seq,
            domain: dom.clone(),
            text_sha256: digest,
            text: truncated,
            secrets_redacted: true,
        });
        observation_rows.push(ObservationRow {
            id: row_id,
            domain: dom,
            cluster: validate_cluster_id(inp.cluster.as_deref()),
            experts,
        });
    }

    let heatmap_text = build_heatmap_augnidx1(&domain_hits, &domain_scores);
    BridgeOutput {
        corpus_rows,
        observation_rows,
        domain_hits,
        heatmap_text,
        stats,
    }
}
