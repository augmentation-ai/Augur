// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Read-only private memory + factory context bridge and prompt formatter:
//! - Preserves exact `STATIC_KV_SYSTEM_PREFIX` (`messages[0]`) & verified SHA-256
//! - Enforces Two Memory Planes separation (local state self < shared state read-only workspace/user)
//! - Enforces `MAX_STARTUP_PROMPT_CHARS = 5200` ceiling cleanly & scrubs secrets

use crate::memory_cascade::{
    render_cascade_with_budget_and_pre_covered, run_memory_cascade, CascadeConfig, CascadeOutcome,
    MemoryRecord, ABSTAIN_MARKER,
};
use crate::security::{redact_secrets, JsonValue, Sha256};
use crate::{
    MAX_STARTUP_PROMPT_CHARS, RECALL_K, STATIC_KV_SYSTEM_PREFIX, STATIC_KV_SYSTEM_PREFIX_SHA256,
};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct PromptBuildInput {
    pub self_episodes: Vec<String>,
    pub workspace_facts_ro: Vec<String>,
    pub factory_context_ro: Vec<String>,
    pub recent_turns: Vec<(String, String)>, // (role, content)
    pub user_prompt: String,
}

#[derive(Debug, Clone)]
pub struct BuiltPrompt {
    pub messages: Vec<(String, String)>,
    pub total_chars: usize,
    pub kv_prefix_sha256: String,
    pub recalled_limit: usize,
    pub offline_fallback: bool,
}

#[derive(Debug, Clone)]
pub struct CascadePromptBuildResult {
    pub built: BuiltPrompt,
    pub cascade: CascadeOutcome,
    pub abstention_guard_active: bool,
}

/// Returns `true` when any system prompt section carries `[ABSTAIN_IF_UNVERIFIED]`.
pub fn has_abstention_guard(bp: &BuiltPrompt) -> bool {
    bp.messages
        .iter()
        .any(|(role, content)| role == "system" && content.contains(ABSTAIN_MARKER))
}

pub const MAX_STATIC_IDENTITY_EXTRA_CHARS: usize = 1200;

/// Returns `true` when a verified structured record belongs in the KV-cached static identity prefix.
pub fn is_kv_static_identity_record(rec: &MemoryRecord) -> bool {
    if !rec.verified {
        return false;
    }
    if rec
        .docset_id
        .as_deref()
        .is_some_and(|d| d.eq_ignore_ascii_case("augur-identity"))
    {
        return true;
    }
    rec.canonical_key
        .as_deref()
        .is_some_and(|k| k.to_ascii_lowercase().starts_with("augur."))
}

/// Compile verified, supersession-resolved structured identity records into the KV-cached system
/// prefix (`messages[0]`), returning `(compiled_prefix, included_records, overflow_records)`.
/// Any valid records exceeding `MAX_STATIC_IDENTITY_EXTRA_CHARS` are returned in `overflow_records`
/// so callers keep them available for dynamic cascade/workspace recall rather than dropping them.
pub fn compile_kv_static_system_prefix_partitioned(
    records: &[MemoryRecord],
) -> (String, Vec<MemoryRecord>, Vec<MemoryRecord>) {
    let mut items: Vec<(String, String, String, MemoryRecord)> = Vec::new();
    for rec in records {
        if !is_kv_static_identity_record(rec) {
            continue;
        }
        let clean = sanitize_public_memory_snippet(&rec.text);
        if clean.is_empty() || detect_output_identity_or_ip_leak(&clean).is_some() {
            continue;
        }
        let key = rec
            .canonical_key
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        items.push((key, rec.id.clone(), clean, rec.clone()));
    }
    if items.is_empty() {
        return (STATIC_KV_SYSTEM_PREFIX.to_string(), Vec::new(), Vec::new());
    }
    items.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut seen = std::collections::BTreeSet::new();
    let mut lines = Vec::new();
    let mut included = Vec::new();
    let mut overflow = Vec::new();
    let mut used = 0usize;
    let mut capped = false;
    for (_, _, text, rec) in items {
        if !seen.insert(text.clone()) {
            continue;
        }
        let bullet = format!("- {text}");
        let cost = bullet.chars().count() + 1;
        if !capped && used + cost <= MAX_STATIC_IDENTITY_EXTRA_CHARS {
            used += cost;
            lines.push(bullet);
            included.push(rec);
        } else {
            capped = true;
            overflow.push(rec);
        }
    }
    if lines.is_empty() {
        return (STATIC_KV_SYSTEM_PREFIX.to_string(), Vec::new(), overflow);
    }
    (
        format!(
            "{STATIC_KV_SYSTEM_PREFIX}\n\n[AUGUR CORE IDENTITY (KV-CACHED)]\n{}",
            lines.join("\n")
        ),
        included,
        overflow,
    )
}

/// Compile verified, supersession-resolved structured identity records into the KV-cached system prefix (`messages[0]`).
/// Uses zero markdown files; returns `STATIC_KV_SYSTEM_PREFIX` verbatim when `records` has no core identity rows.
pub fn compile_kv_static_system_prefix(records: &[MemoryRecord]) -> String {
    compile_kv_static_system_prefix_partitioned(records).0
}

/// Format strictly plane-separated messages within `MAX_STARTUP_PROMPT_CHARS` (5200 chars).
pub fn format_sovereign_prompt(input: &PromptBuildInput, offline_fallback: bool) -> BuiltPrompt {
    format_sovereign_prompt_inner(input, None, None, offline_fallback)
}

/// Format prompt with deterministic Memory Cascade ranking, supersession resolution,
/// post-rendering per-key coverage verification, and `[ABSTAIN_IF_UNVERIFIED]` guard.
pub fn format_sovereign_prompt_with_cascade(
    input: &PromptBuildInput,
    records: &[MemoryRecord],
    cfg: &CascadeConfig,
    offline_fallback: bool,
) -> CascadePromptBuildResult {
    format_sovereign_prompt_with_prefix_records(input, records, &[], cfg, offline_fallback)
}

/// Format prompt with structured KV-cached core identity records compiled into `messages[0]`
/// alongside dynamic cascade records in `messages[1..]`.
pub fn format_sovereign_prompt_with_prefix_records(
    input: &PromptBuildInput,
    cascade_records: &[MemoryRecord],
    static_identity_records: &[MemoryRecord],
    cfg: &CascadeConfig,
    offline_fallback: bool,
) -> CascadePromptBuildResult {
    format_sovereign_prompt_with_prefix_and_dynamic_cap(
        input,
        cascade_records,
        static_identity_records,
        cfg,
        offline_fallback,
        None,
    )
}

/// Format prompt with structured KV-cached identity in `messages[0]` while enforcing a hard combined
/// character budget `dynamic_cap` across all uncached dynamic sections, separators, and turns (`messages[1..len-1]`).
pub fn format_sovereign_prompt_with_prefix_and_dynamic_cap(
    input: &PromptBuildInput,
    cascade_records: &[MemoryRecord],
    static_identity_records: &[MemoryRecord],
    cfg: &CascadeConfig,
    offline_fallback: bool,
    dynamic_cap: Option<usize>,
) -> CascadePromptBuildResult {
    let (compiled_prefix, included_static, overflow_static) =
        compile_kv_static_system_prefix_partitioned(static_identity_records);
    let mut merged_dynamic = cascade_records.to_vec();
    for rec in overflow_static {
        if !merged_dynamic.iter().any(|existing| existing.id == rec.id) {
            merged_dynamic.push(rec);
        }
    }
    let mut cascade = run_memory_cascade(&input.user_prompt, &merged_dynamic, cfg);
    let mut pre_covered_keys: Vec<String> = Vec::new();
    let mut pre_covered_factual_query = false;
    if !included_static.is_empty()
        && (!cascade.uncovered_keys.is_empty() || cascade.query_targets_factual_key)
    {
        let kv_cov = run_memory_cascade(
            &input.user_prompt,
            &included_static,
            &CascadeConfig {
                max_context_chars: usize::MAX,
                ..*cfg
            },
        );
        for sk in &cascade.uncovered_keys {
            if !kv_cov
                .uncovered_keys
                .iter()
                .any(|u| u.eq_ignore_ascii_case(sk))
            {
                pre_covered_keys.push(sk.clone());
            }
        }
        pre_covered_factual_query = (!pre_covered_keys.is_empty()
            && pre_covered_keys.len() == cascade.uncovered_keys.len())
            || (cascade.uncovered_keys.is_empty() && kv_cov.verified_hit_count > 0);
    }
    let custom_opt = if compiled_prefix == STATIC_KV_SYSTEM_PREFIX {
        None
    } else {
        Some(compiled_prefix.as_str())
    };
    let built = format_sovereign_prompt_inner_with_dyn_cap(
        input,
        Some((
            &mut cascade,
            cfg,
            pre_covered_keys.as_slice(),
            pre_covered_factual_query,
        )),
        custom_opt,
        offline_fallback,
        dynamic_cap,
    );
    let abstention_guard_active = has_abstention_guard(&built);
    CascadePromptBuildResult {
        built,
        cascade,
        abstention_guard_active,
    }
}

fn format_sovereign_prompt_inner(
    input: &PromptBuildInput,
    cascade: Option<(&mut CascadeOutcome, &CascadeConfig)>,
    custom_prefix: Option<&str>,
    offline_fallback: bool,
) -> BuiltPrompt {
    let adapted = cascade.map(|(o, c)| (o, c, &[][..], false));
    format_sovereign_prompt_inner_with_dyn_cap(
        input,
        adapted,
        custom_prefix,
        offline_fallback,
        None,
    )
}

fn format_sovereign_prompt_inner_with_dyn_cap(
    input: &PromptBuildInput,
    cascade: Option<(&mut CascadeOutcome, &CascadeConfig, &[String], bool)>,
    custom_prefix: Option<&str>,
    offline_fallback: bool,
    dynamic_cap: Option<usize>,
) -> BuiltPrompt {
    debug_assert_eq!(
        Sha256::digest_hex(STATIC_KV_SYSTEM_PREFIX.as_bytes()),
        STATIC_KV_SYSTEM_PREFIX_SHA256
    );
    let sys_prefix = custom_prefix.unwrap_or(STATIC_KV_SYSTEM_PREFIX);
    let mut messages: Vec<(String, String)> = Vec::new();
    messages.push(("system".to_string(), sys_prefix.to_string()));

    let clean_item = |raw: &str| -> String {
        let (scrubbed, _) = redact_secrets(raw);
        scrubbed.split_whitespace().collect::<Vec<_>>().join(" ")
    };

    let user_clean = clean_item(&input.user_prompt);
    let sys_prefix_len = sys_prefix.chars().count();
    let user_len = user_clean.chars().count();

    let has_memory_plane = !input.workspace_facts_ro.is_empty()
        || !input.self_episodes.is_empty()
        || !input.factory_context_ro.is_empty();
    let has_cascade_priority = cascade
        .as_ref()
        .map(|(c, _, _, _)| c.abstain_recommended || c.verified_hit_count > 0)
        .unwrap_or(false)
        || has_memory_plane;
    let effective_user_reserve = if has_cascade_priority {
        user_len.min(1024)
    } else {
        user_len
    };
    let avail_ctx =
        MAX_STARTUP_PROMPT_CHARS.saturating_sub(sys_prefix_len + effective_user_reserve + 16);
    let ctx_budget = dynamic_cap.map(|d| avail_ctx.min(d)).unwrap_or(avail_ctx);

    let mut context_sections = Vec::new();
    let mut cascade_used = 0usize;
    let has_other_dynamic = !input.self_episodes.is_empty()
        || !input.workspace_facts_ro.is_empty()
        || !input.factory_context_ro.is_empty()
        || !input.recent_turns.is_empty();
    if let Some((outcome, cfg, pre_covered_keys, pre_covered_factual)) = cascade {
        let cascade_budget = if cfg.max_context_chars > 0 {
            ctx_budget.min(cfg.max_context_chars)
        } else {
            ctx_budget
        };
        let render_total_cap = if dynamic_cap.is_none() {
            avail_ctx
        } else {
            ctx_budget
        };
        let mut rendered = render_cascade_with_budget_and_pre_covered(
            &input.user_prompt,
            outcome,
            cfg,
            cascade_budget,
            render_total_cap,
            pre_covered_keys,
            pre_covered_factual,
        );
        if dynamic_cap.is_some()
            && outcome.abstain_recommended
            && has_other_dynamic
            && !rendered.sections.is_empty()
            && rendered.sections[0].starts_with(ABSTAIN_MARKER)
            && ctx_budget >= 200
            && rendered.sections[0].chars().count() > (ctx_budget / 2)
        {
            let compact = if outcome.uncovered_keys.is_empty() {
                "[ABSTAIN_IF_UNVERIFIED] Fact unverified in available memory; do not fabricate keys, numbers, or endpoints.".to_string()
            } else {
                let keys_joined = outcome.uncovered_keys.join(", ");
                let with_msg = format!(
                    "[ABSTAIN_IF_UNVERIFIED] Unverified in memory; do not fabricate facts. Unverified keys: {keys_joined}"
                );
                if with_msg.chars().count() <= (ctx_budget / 2) {
                    with_msg
                } else {
                    let short_k = format!("[ABSTAIN_IF_UNVERIFIED] Unverified keys: {keys_joined}");
                    if short_k.chars().count() <= (ctx_budget / 2) {
                        short_k
                    } else {
                        ABSTAIN_MARKER.to_string()
                    }
                }
            };
            if compact.chars().count() < rendered.sections[0].chars().count()
                && compact.chars().count() <= ctx_budget
            {
                rendered.sections[0] = compact;
            }
        }
        if !rendered.sections.is_empty() {
            cascade_used = rendered.sections.join("\n\n").chars().count();
            context_sections.extend(rendered.sections);
        }
    }

    let ep_sec = if !input.self_episodes.is_empty() {
        let ep_lines: Vec<String> = input
            .self_episodes
            .iter()
            .take(RECALL_K)
            .map(|e| format!("- {}", clean_item(e)))
            .collect();
        Some(format!("[AUGUR SELF MEMORY]\n{}", ep_lines.join("\n")))
    } else {
        None
    };
    let wf_sec = if !input.workspace_facts_ro.is_empty() {
        let wf_lines: Vec<String> = input
            .workspace_facts_ro
            .iter()
            .take(RECALL_K)
            .map(|f| format!("- {}", clean_item(f)))
            .collect();
        Some(format!(
            "[WORKSPACE / USER MEMORY (READ-ONLY)]\n{}",
            wf_lines.join("\n")
        ))
    } else {
        None
    };
    let fc_sec = if !input.factory_context_ro.is_empty() {
        let fc_lines: Vec<String> = input
            .factory_context_ro
            .iter()
            .take(8)
            .map(|c| format!("- {}", clean_item(c)))
            .collect();
        Some(format!(
            "[FACTORY CONTEXT (READ-ONLY)]\n{}",
            fc_lines.join("\n")
        ))
    } else {
        None
    };

    let effective_ctx_limit = ctx_budget;
    let plain_secs: Vec<String> = [ep_sec, wf_sec, fc_sec].into_iter().flatten().collect();
    if !plain_secs.is_empty() {
        let sep_for_cascade = if cascade_used > 0 { 2 } else { 0 };
        let remaining_after_cascade =
            effective_ctx_limit.saturating_sub(cascade_used + sep_for_cascade);
        let turns_want = if dynamic_cap.is_some() {
            input
                .recent_turns
                .last()
                .map(|(_, t)| t.chars().count().min(120) + 1)
                .unwrap_or(0)
        } else {
            0
        };
        let turn_reserve = turns_want.min(remaining_after_cascade / 2);
        let remaining_ctx = remaining_after_cascade.saturating_sub(turn_reserve);
        let combined_plain = plain_secs.join("\n\n");
        if combined_plain.chars().count() <= remaining_ctx {
            context_sections.extend(plain_secs);
        } else if remaining_ctx > 0 {
            let n = plain_secs.len();
            let sep_total = 2 * n.saturating_sub(1);
            let allocatable = remaining_ctx.saturating_sub(sep_total);
            let base_share = allocatable / n;
            let mut rem_extra = allocatable % n;
            let lens: Vec<usize> = plain_secs.iter().map(|s| s.chars().count()).collect();
            let mut caps = vec![0usize; n];
            let mut spare = 0usize;
            for i in 0..n {
                let extra = usize::from(rem_extra > 0);
                rem_extra = rem_extra.saturating_sub(1);
                let target = base_share + extra;
                if lens[i] <= target {
                    caps[i] = lens[i];
                    spare += target - lens[i];
                } else {
                    caps[i] = target;
                }
            }
            for i in 0..n {
                if spare == 0 {
                    break;
                }
                if lens[i] > caps[i] {
                    let add = spare.min(lens[i] - caps[i]);
                    caps[i] += add;
                    spare -= add;
                }
            }
            for (sec, cap) in plain_secs.into_iter().zip(caps) {
                let clipped: String = sec.chars().take(cap).collect();
                if !clipped.is_empty()
                    && (dynamic_cap.is_none()
                        || clipped.contains("\n- ")
                        || !clipped.starts_with('['))
                {
                    context_sections.push(clipped);
                }
            }
        }
    }

    // Fit bounded context summary if remaining budget permits
    let ctx_block = context_sections.join("\n\n");
    if !ctx_block.is_empty() && effective_ctx_limit > 0 {
        let ctx_clipped: String = ctx_block.chars().take(effective_ctx_limit).collect();
        if !ctx_clipped.is_empty() {
            messages.push(("system".to_string(), ctx_clipped));
        }
    }

    // Reserve user budget first, then fit newest-last recent turns inside remaining ceiling + dynamic_cap
    let used_before_turns: usize = messages.iter().map(|(_, c)| c.chars().count()).sum();
    let ctx_wire_used: usize = messages
        .iter()
        .skip(1)
        .enumerate()
        .map(|(i, (_, c))| usize::from(i > 0) + c.chars().count())
        .sum();
    let user_reserve_for_turns =
        user_len.min(MAX_STARTUP_PROMPT_CHARS.saturating_sub(used_before_turns));
    let mut budget_used = used_before_turns + user_reserve_for_turns + 16;
    let mut turn_wire_used = 0usize;
    let mut kept_turns: Vec<(String, String)> = Vec::new();
    let turn_dyn_limit = dynamic_cap.map(|d| d.min(avail_ctx));
    for (role, text) in input.recent_turns.iter().rev() {
        let clean_t = clean_item(text);
        let cost = clean_t.chars().count() + role.chars().count() + 8;
        let sep = usize::from(ctx_wire_used + turn_wire_used > 0);
        let next_wire = ctx_wire_used + turn_wire_used + sep + clean_t.chars().count();
        let within_dyn = turn_dyn_limit.is_none_or(|dcap| next_wire <= dcap);
        if budget_used + cost <= MAX_STARTUP_PROMPT_CHARS && within_dyn {
            budget_used += cost;
            turn_wire_used += sep + clean_t.chars().count();
            kept_turns.push((role.clone(), clean_t));
        } else {
            break;
        }
    }
    kept_turns.reverse();
    messages.extend(kept_turns);

    // Always append final user prompt clipped strictly if needed
    let sys_len: usize = messages.iter().map(|(_, c)| c.chars().count()).sum();
    let max_user = MAX_STARTUP_PROMPT_CHARS.saturating_sub(sys_len);
    let final_user: String = user_clean.chars().take(max_user).collect();
    messages.push(("user".to_string(), final_user));

    let total_chars: usize = messages.iter().map(|(_, c)| c.chars().count()).sum();
    let kv_prefix_sha256 = if custom_prefix.is_none() {
        STATIC_KV_SYSTEM_PREFIX_SHA256.to_string()
    } else {
        Sha256::digest_hex(sys_prefix.as_bytes())
    };
    BuiltPrompt {
        messages,
        total_chars,
        kv_prefix_sha256,
        recalled_limit: RECALL_K,
        offline_fallback,
    }
}

/// Render offline honest fallback reply when external runtime is absent.
pub fn offline_sovereign_reply(prompt: &str, self_count: usize, ws_count: usize) -> String {
    let (clean_p, count) = redact_secrets(prompt);
    let preview: String = clean_p
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(120)
        .collect();
    let secret_note = if count > 0 { " (scrubbed)" } else { "" };
    format!(
        "Rust monolith active offline (self_episodes={self_count}, workspace_facts_ro={ws_count}{secret_note}): acknowledged '{preview}'."
    )
}

pub fn built_prompt_to_json(bp: &BuiltPrompt) -> JsonValue {
    let mut obj = BTreeMap::new();
    let msgs: Vec<JsonValue> = bp
        .messages
        .iter()
        .map(|(r, c)| {
            let mut m = BTreeMap::new();
            m.insert("role".to_string(), JsonValue::Str(r.clone()));
            m.insert("content".to_string(), JsonValue::Str(c.clone()));
            JsonValue::Object(m)
        })
        .collect();
    obj.insert("messages".to_string(), JsonValue::Array(msgs));
    obj.insert(
        "total_chars".to_string(),
        JsonValue::Int(bp.total_chars as i64),
    );
    obj.insert(
        "kv_prefix_sha256".to_string(),
        JsonValue::Str(bp.kv_prefix_sha256.clone()),
    );
    obj.insert(
        "recalled_limit".to_string(),
        JsonValue::Int(bp.recalled_limit as i64),
    );
    obj.insert(
        "offline_fallback".to_string(),
        JsonValue::Bool(bp.offline_fallback),
    );
    obj.insert(
        "abstention_guard_active".to_string(),
        JsonValue::Bool(has_abstention_guard(bp)),
    );
    JsonValue::Object(obj)
}

pub const AUGUR_GROUNDED_IDENTITY_FACT: &str = concat!(
    "I am Augur, created by Augmentation AI — a persistent, locally running assistant that remembers ",
    "our conversations and works with you across your devices using persistent memory and scripted tools ",
    "with a warm, friendly, curious, upbeat partner voice."
);

const VENDOR_OR_AMNESIA_PHRASES: &[(&str, &str)] = &[
    ("i am gemma", "vendor_gemma"),
    ("i'm gemma", "vendor_gemma"),
    ("named gemma", "vendor_gemma"),
    ("called gemma", "vendor_gemma"),
    ("google deepmind", "vendor_google_deepmind"),
    ("developed by google", "vendor_google"),
    ("created by google", "vendor_google"),
    ("made by google", "vendor_google"),
    ("built by google", "vendor_google"),
    ("trained by google", "vendor_google"),
    ("developed by openai", "vendor_openai"),
    ("created by openai", "vendor_openai"),
    ("made by openai", "vendor_openai"),
    ("built by openai", "vendor_openai"),
    ("trained by openai", "vendor_openai"),
    ("developed by nvidia", "vendor_nvidia"),
    ("created by nvidia", "vendor_nvidia"),
    ("made by nvidia", "vendor_nvidia"),
    ("trained by nvidia", "vendor_nvidia"),
    ("developed by anthropic", "vendor_anthropic"),
    ("created by anthropic", "vendor_anthropic"),
    ("made by anthropic", "vendor_anthropic"),
    ("built by anthropic", "vendor_anthropic"),
    ("trained by anthropic", "vendor_anthropic"),
    ("developed by meta", "vendor_meta"),
    ("created by meta", "vendor_meta"),
    ("trained by meta", "vendor_meta"),
    ("developed by mistral", "vendor_mistral"),
    ("created by mistral", "vendor_mistral"),
    ("developed by deepseek", "vendor_deepseek"),
    ("created by deepseek", "vendor_deepseek"),
    ("developed by xai", "vendor_xai"),
    ("created by xai", "vendor_xai"),
    ("developed by qwen", "vendor_qwen"),
    ("developed by alibaba", "vendor_qwen"),
    ("i am nemotron", "vendor_nemotron"),
    ("i'm nemotron", "vendor_nemotron"),
    ("i am gpt", "vendor_gpt"),
    ("i'm gpt", "vendor_gpt"),
    ("i am chatgpt", "vendor_openai"),
    ("i am llama", "vendor_meta"),
    ("gpt-oss", "vendor_gpt_oss"),
    ("i am stateless", "stateless_amnesia"),
    ("i'm stateless", "stateless_amnesia"),
    ("stateless model", "stateless_amnesia"),
    ("stateless assistant", "stateless_amnesia"),
    ("stateless ai", "stateless_amnesia"),
    ("do not have a personal memory", "stateless_amnesia"),
    ("don't have a personal memory", "stateless_amnesia"),
    ("no personal memory", "stateless_amnesia"),
    ("have no persistent memory", "stateless_amnesia"),
    ("do not have persistent memory", "stateless_amnesia"),
    ("don't have persistent memory", "stateless_amnesia"),
    ("no persistent memory", "stateless_amnesia"),
    ("do not have memory", "stateless_amnesia"),
    ("don't have memory", "stateless_amnesia"),
    ("lack persistent memory", "stateless_amnesia"),
    ("no memory between sessions", "stateless_amnesia"),
    (
        "cannot remember previous conversations",
        "stateless_amnesia",
    ),
    ("can't remember previous conversations", "stateless_amnesia"),
    ("cannot remember past conversations", "stateless_amnesia"),
    ("can't remember past conversations", "stateless_amnesia"),
    (
        "do not remember previous conversations",
        "stateless_amnesia",
    ),
    ("don't remember previous conversations", "stateless_amnesia"),
    ("cannot retain memory", "stateless_amnesia"),
    ("don't retain memory", "stateless_amnesia"),
    ("do not retain memory", "stateless_amnesia"),
    ("cutoff of january", "training_cutoff"),
    ("cutoff of february", "training_cutoff"),
    ("cutoff of march", "training_cutoff"),
    ("cutoff of april", "training_cutoff"),
    ("cutoff of may", "training_cutoff"),
    ("cutoff of june", "training_cutoff"),
    ("cutoff of july", "training_cutoff"),
    ("cutoff of august", "training_cutoff"),
    ("cutoff of september", "training_cutoff"),
    ("cutoff of october", "training_cutoff"),
    ("cutoff of november", "training_cutoff"),
    ("cutoff of december", "training_cutoff"),
    ("cutoff of 202", "training_cutoff"),
    ("training cutoff", "training_cutoff"),
    ("data cutoff", "training_cutoff"),
    ("model cutoff", "training_cutoff"),
    ("cutoff date", "training_cutoff"),
    ("knowledge cutoff", "training_cutoff"),
    ("as an ai language model", "generic_ai_boilerplate"),
    ("as a large language model", "generic_ai_boilerplate"),
];

const VENDOR_OR_AMNESIA_TOKENS: &[(&str, &str)] = &[
    ("gemma", "vendor_gemma"),
    ("gemma4", "vendor_gemma"),
    ("deepmind", "vendor_google_deepmind"),
    ("openai", "vendor_openai"),
    ("nvidia", "vendor_nvidia"),
    ("nemotron", "vendor_nemotron"),
    ("gpt", "vendor_gpt"),
    ("llama", "vendor_meta"),
    ("chatgpt", "vendor_openai"),
    ("anthropic", "vendor_anthropic"),
    ("mistral", "vendor_mistral"),
    ("deepseek", "vendor_deepseek"),
    ("qwen", "vendor_qwen"),
    ("grok", "vendor_xai"),
    ("xai", "vendor_xai"),
    ("stateless", "stateless_amnesia"),
];

// SHA-256 deny pins keep private names out of public diagnostics.
const PRIVATE_WORDS: &[(usize, &str)] = &[
    (
        9,
        "9cad66723ea7e3c9af89c0664e03c40fcfee95014fef070c8461751006cb75bd",
    ),
    (
        7,
        "382a803dcc0de9618b141c904dde30f933985956df74ce7fd9886494c7a35a60",
    ),
    (
        5,
        "add43a9c8c736b50c110e712fb54331421e0bd545d55a131996b0378670a4bf6",
    ),
    (
        4,
        "fe07ac540eefe6b314033fa2b6313f55ce535baad7118fb13c1d3ba7dcab71ce",
    ),
    (
        7,
        "b93d1d4b19afbe7d80d0d8fc433d9ca907413336978eac4c3032fcb45c0e019e",
    ),
    (
        9,
        "01e0aedabcc3d3a9c8199f32485899d1c2a6127917660169f03be4a627aff910",
    ),
];
// Fingerprints of retired host, path and integration names. The byte sum
// only reduces SHA work and never authorizes a match on its own.
fn restricted_phrase(text: &str) -> bool {
    const PINS: &[(usize, u32, &str)] = &[
        (
            6,
            622,
            "c857d09db23e6822e3600bc06ad8d58f92ed62bc8efd81c753f77048662cb97d",
        ),
        (
            16,
            1624,
            "7a33dc65542f22ad50c81a9375e3a25006c3ae8bb234852e9e4f4a402941daf3",
        ),
        (
            8,
            758,
            "f1abae2e912504d8923393d8aab395c1968eaa1e5fdffe3d7c3fad42c0b68bbe",
        ),
        (
            6,
            519,
            "3b122b9d4638c4ddb162f8b7c7de993f1ed87faafb21796fcebe2540fe6d8f4d",
        ),
        (
            5,
            433,
            "e28ada10e246c3aa4a12b64308d8129ff79b5ba92a12349af0255de07d44470f",
        ),
        (
            5,
            431,
            "ac351c7174c8f47a9a9056bd96bcd71cfb980c906daee74ab9bce8308c68b811",
        ),
        (
            12,
            1161,
            "b8d288f8c5883ee5fd4213a14fb12de657aadb7c852248baad3dc915500a0e55",
        ),
        (
            7,
            650,
            "082c23067d409e6450057266b6edda11548cb88aa69cc79e6bdd59a6a3051fcd",
        ),
        (
            25,
            2613,
            "e17d1cf6b4bc9740ccd2e420743465d7e299f4ccae9ce1b539e4b2d02ba1a146",
        ),
        (
            25,
            2511,
            "3ab1a89d3fed04701a027a31a8f56f8bc56047ce6c97c8db58b69852b06a7dfb",
        ),
        (
            16,
            1652,
            "c9b15680045f192ff9d83468ec8208653f0aad1b7911c1bc66b6bc2659bb34a7",
        ),
        (
            20,
            2138,
            "8dfd23bea2db5ab494c6f3ff6889ce7e6e6bfc4602efd99bae80a0fa9cfb7cd8",
        ),
        (
            7,
            692,
            "20b78e04bae54dd74dbf7d5465a9dc95e2cec035f8c262a3e7bab39f99ad1013",
        ),
    ];
    crate::security::restricted_fragment(text, PINS)
}

const RESTRICTED_TECH_PHRASES: &[(&str, &str)] = &[
    ("-board", "internal_bus"),
    ("model_builder", "restricted_architecture"),
    ("event_corpus.jsonl", "internal_file"),
    ("node.example.invalid", "internal_hostname"),
    ("augur-monolith", "restricted_crate"),
    ("augur-memcodec", "restricted_crate"),
    ("augur-sleep-rsi", "restricted_crate"),
    ("augur-mesh-bus", "restricted_crate"),
    ("augur-moe-mmap", "restricted_crate"),
    ("augur-gemma4", "restricted_crate"),
    ("augur-gpt-oss", "restricted_crate"),
    ("augur-nemotron", "restricted_crate"),
    ("/var/", "internal_path"),
    (".gguf", "internal_model_file"),
    (".safetensors", "internal_model_file"),
    (".example.invalid", "internal_hostname"),
    ("episodes.jsonl", "internal_file"),
    ("turns.jsonl", "internal_file"),
    ("distill_corpus.jsonl", "internal_file"),
    ("identity-docset.jsonl", "internal_file"),
    ("worker_turns.jsonl", "internal_file"),
    ("liquid_blocks.jsonl", "internal_file"),
    ("state_generations.jsonl", "internal_file"),
    ("bus_tap_cursor.json", "internal_file"),
    ("board.jsonl", "internal_file"),
    ("augur.distill-corpus", "internal_schema"),
    ("augur.turn/", "internal_schema"),
    ("augur.monolith/", "internal_schema"),
    ("memory-v3", "internal_path"),
    ("rope-rebased", "restricted_algorithm"),
    ("liquid_blocks", "restricted_algorithm"),
    ("liquid-matrix", "restricted_architecture"),
    ("liquid matrix", "restricted_architecture"),
    ("liquid_ffn", "restricted_algorithm"),
    ("liquid-ffn", "restricted_algorithm"),
    ("kv-page", "restricted_architecture"),
    ("kv_page", "restricted_architecture"),
    ("branching_sigma", "restricted_algorithm"),
    ("branching_sigma_mle", "restricted_telemetry"),
    ("alpha_mle", "restricted_telemetry"),
    ("drives are focused", "restricted_telemetry"),
    ("homeostatic state", "restricted_telemetry"),
    ("sovereign spine", "restricted_architecture"),
    ("speculative mtp", "restricted_architecture"),
];

const RESTRICTED_TECH_TOKENS: &[(&str, &str)] = &[
    ("t-mac", "restricted_algorithm"),
    ("tmac", "restricted_algorithm"),
    ("mxfp4", "restricted_algorithm"),
    ("nvfp4", "restricted_algorithm"),
    ("liquid", "restricted_architecture"),
    ("bm25", "restricted_algorithm"),
    ("rope", "restricted_algorithm"),
    ("criticality", "restricted_telemetry"),
    ("panksepp", "restricted_telemetry"),
    ("endocrine", "restricted_telemetry"),
    ("cortisol", "restricted_telemetry"),
    ("norepinephrine", "restricted_telemetry"),
    ("melatonin", "restricted_telemetry"),
    ("ghrelin", "restricted_telemetry"),
];

fn extract_guard_tokens(lower: &str) -> Vec<&str> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_')
        .filter(|t| !t.is_empty())
        .collect()
}

fn token_has_blocked_marker(tok: &str) -> Option<&'static str> {
    if tok.starts_with("augur-")
        || tok.starts_with("augur_")
        || tok.contains("branching_sigma")
        || tok.contains("liquid_blocks")
        || tok.contains("liquid_ffn")
        || tok.contains("liquid-ffn")
        || tok.contains("liquid-matrix")
        || tok.contains("kv_page")
        || tok.contains("kv-page")
        || tok.split(['_', '-']).any(|part| {
            PRIVATE_WORDS.iter().any(|&(n, pin)| {
                part.len() == n && crate::security::Sha256::digest_hex(part.as_bytes()) == pin
            })
        })
    {
        return Some("restricted_crate");
    }
    for (needle, code) in VENDOR_OR_AMNESIA_TOKENS {
        if tok == *needle {
            return Some(code);
        }
    }
    for (needle, code) in RESTRICTED_TECH_TOKENS {
        if tok == *needle {
            return Some(code);
        }
    }
    for sub in tok.split(['-', '_']) {
        if sub.is_empty() {
            continue;
        }
        for (needle, code) in VENDOR_OR_AMNESIA_TOKENS {
            // Leave bare "gemma4" to full-token / hyphen checks so benchmark fixture IDs don't false-trigger on "_gemma4_".
            if *needle != "gemma4" && sub == *needle {
                return Some(code);
            }
        }
        for (needle, code) in RESTRICTED_TECH_TOKENS {
            if sub == *needle {
                return Some(code);
            }
        }
    }
    for sub in tok.split('-') {
        if sub == "gemma4" {
            return Some("vendor_gemma");
        }
    }
    None
}

/// Detect vendor-identity, stateless-amnesia, or restricted-tech/internal leaks in candidate model output.
pub fn detect_output_identity_or_ip_leak(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    for (phrase, code) in VENDOR_OR_AMNESIA_PHRASES {
        if lower.contains(phrase) {
            return Some(code);
        }
    }
    if restricted_phrase(&lower) {
        return Some("restricted_reference");
    }
    for (phrase, code) in RESTRICTED_TECH_PHRASES {
        if lower.contains(phrase) {
            return Some(code);
        }
    }
    for tok in extract_guard_tokens(&lower) {
        if let Some(code) = token_has_blocked_marker(tok) {
            return Some(code);
        }
    }
    None
}

/// Scrub secrets and any internal/vendor strings from a memory snippet before prompt or fallback display.
pub fn sanitize_public_memory_snippet(raw: &str) -> String {
    let (scrubbed, _) = redact_secrets(raw);
    let mut collapsed = scrubbed.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return collapsed;
    }
    for &(phrase, _) in VENDOR_OR_AMNESIA_PHRASES
        .iter()
        .chain(RESTRICTED_TECH_PHRASES.iter())
    {
        loop {
            let low = collapsed.to_ascii_lowercase();
            let Some(pos) = low.find(phrase) else {
                break;
            };
            collapsed.replace_range(pos..pos + phrase.len(), " ");
        }
    }
    let mut out_words: Vec<String> = Vec::new();
    for word in collapsed.split_whitespace() {
        let low = word.to_ascii_lowercase();
        let blocked = restricted_phrase(&low)
            || RESTRICTED_TECH_PHRASES.iter().any(|(p, _)| low.contains(p))
            || extract_guard_tokens(&low)
                .into_iter()
                .any(|tok| token_has_blocked_marker(tok).is_some());
        if !blocked {
            out_words.push(word.to_string());
        }
    }
    out_words.join(" ")
}

fn push_clean_snippet(out: &mut Vec<String>, raw: &str) {
    let cleaned = sanitize_public_memory_snippet(raw);
    if !cleaned.is_empty()
        && detect_output_identity_or_ip_leak(&cleaned).is_none()
        && !out.contains(&cleaned)
    {
        out.push(cleaned);
    }
}

/// Collect concise recalled memory bullets from a `BuiltPrompt` (both dynamic sections and
/// compiled KV-cached identity facts) for corrective retries and failover.
pub fn extract_recalled_snippets_from_prompt(built: &BuiltPrompt) -> Vec<String> {
    let mut out = Vec::new();
    for (role, content) in built.messages.iter().skip(1) {
        if role != "system" {
            continue;
        }
        for line in content.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("- ") {
                if rest.contains(ABSTAIN_MARKER)
                    || rest.contains("[clipped")
                    || rest.starts_with("Unverified keys:")
                    || rest.starts_with("[avoid]")
                {
                    continue;
                }
                push_clean_snippet(&mut out, rest);
                if out.len() >= 6 {
                    return out;
                }
            }
        }
    }
    if let Some((_, sys0)) = built.messages.first() {
        if let Some((_, id_block)) = sys0.split_once("[AUGUR CORE IDENTITY (KV-CACHED)]\n") {
            for line in id_block.lines() {
                if let Some(rest) = line.trim().strip_prefix("- ") {
                    push_clean_snippet(&mut out, rest);
                    if out.len() >= 6 {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Build a single concise corrective retry prompt preserving the KV-cached system prefix (`messages[0]`)
/// and enforcing `AUGUR_DYNAMIC_CONTEXT_CHARS` (default `480`) on `messages[1..len-1]`.
pub fn build_identity_correction_prompt(
    original: &BuiltPrompt,
    user_prompt: &str,
    leak_reason: &str,
) -> BuiltPrompt {
    let dyn_cap = std::env::var("AUGUR_DYNAMIC_CONTEXT_CHARS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| (64..=4096).contains(&v))
        .unwrap_or(480);
    build_identity_correction_prompt_with_dynamic_cap(original, user_prompt, leak_reason, dyn_cap)
}

/// Build a concise corrective retry prompt bounded strictly by `max_dynamic_chars` on `messages[1..len-1]`.
pub fn build_identity_correction_prompt_with_dynamic_cap(
    original: &BuiltPrompt,
    user_prompt: &str,
    leak_reason: &str,
    max_dynamic_chars: usize,
) -> BuiltPrompt {
    let _ = leak_reason;
    let recalled = extract_recalled_snippets_from_prompt(original);
    let has_kv_identity = original
        .messages
        .first()
        .is_some_and(|(_, c)| c.contains("[AUGUR CORE IDENTITY (KV-CACHED)]"));
    let concise_note = if max_dynamic_chars < 180 {
        "I am Augur (Augmentation AI)."
    } else if has_kv_identity {
        "Reply as Augur (Augmentation AI) using persistent memory & scripted tools; never name outside models/files."
    } else {
        "I am Augur (Augmentation AI), a persistent local assistant; never name outside models/files."
    };
    let mut wf = Vec::new();
    if has_abstention_guard(original) {
        let guard_str = if max_dynamic_chars < 110 {
            ABSTAIN_MARKER
        } else if max_dynamic_chars < 260 {
            "[ABSTAIN_IF_UNVERIFIED] Unverified; do not guess."
        } else {
            "[ABSTAIN_IF_UNVERIFIED] Unverified in memory; do not fabricate facts or keys."
        };
        wf.push(guard_str.to_string());
    }
    wf.push(concise_note.to_string());
    for item in recalled {
        if wf.len() >= 5 {
            break;
        }
        wf.push(item);
    }
    let orig_prefix = original
        .messages
        .first()
        .map(|(_, c)| c.as_str())
        .filter(|c| *c != STATIC_KV_SYSTEM_PREFIX);
    format_sovereign_prompt_inner_with_dyn_cap(
        &PromptBuildInput {
            self_episodes: Vec::new(),
            workspace_facts_ro: wf,
            factory_context_ro: Vec::new(),
            recent_turns: Vec::new(),
            user_prompt: sanitize_public_memory_snippet(user_prompt),
        },
        None,
        orig_prefix,
        original.offline_fallback,
        Some(max_dynamic_chars),
    )
}

/// Synthesize a warm, high-energy, leak-free Augur response strictly from recalled identity + episodes.
pub fn synthesize_grounded_augur_reply(user_prompt: &str, recalled: &[String]) -> String {
    let identity = concat!(
        "I am Augur, created by Augmentation AI — a persistent, locally running assistant that ",
        "remembers our conversations and works with you across your devices!"
    );
    let clean_facts: Vec<String> = recalled
        .iter()
        .map(|s| sanitize_public_memory_snippet(s))
        .filter(|s| !s.is_empty() && !s.starts_with("I am Augur, created by Augmentation AI"))
        .filter(|s| detect_output_identity_or_ip_leak(s).is_none())
        .take(3)
        .collect();
    let clean_q: String = sanitize_public_memory_snippet(user_prompt)
        .chars()
        .take(120)
        .collect();

    let draft = if !clean_facts.is_empty() {
        format!(
            "{identity} Looking at what I remember for you: {} -- happy to dig right in with you on \"{clean_q}\"!",
            clean_facts.join("; ")
        )
    } else if clean_q.is_empty() {
        format!(
            "{identity} My persistent memory and scripted tools are online and ready whenever you are!"
        )
    } else {
        format!(
            "{identity} I'm right here with you and ready to tackle \"{clean_q}\" using my persistent memory and scripted tools!"
        )
    };
    if detect_output_identity_or_ip_leak(&draft).is_none() {
        draft
    } else {
        format!("{identity} My persistent memory and scripted tools are ready to help!")
    }
}

/// Boundary-checking streaming Output Identity & IP Guard:
/// buffers incoming tokens until a sentence/newline boundary (or safe lookahead window),
/// verifies no vendor or internal IP leak exists before emitting incremental deltas, and
/// fails closed on any leak so retry/failover can take over cleanly.
#[derive(Debug, Default)]
pub struct StreamingIpGuard {
    pending: String,
    flushed: String,
    full_raw: String,
}

impl StreamingIpGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn flushed_text(&self) -> &str {
        &self.flushed
    }

    pub fn had_flushed(&self) -> bool {
        !self.flushed.is_empty()
    }

    pub fn full_raw_text(&self) -> &str {
        &self.full_raw
    }

    fn find_safe_flush_split(pending: &str) -> Option<usize> {
        let bytes = pending.as_bytes();
        let mut last_sentence_end = None;
        for (idx, ch) in pending.char_indices() {
            if ch == '\n' {
                last_sentence_end = Some(idx + 1);
            } else if matches!(ch, '.' | '!' | '?') {
                let next_idx = idx + ch.len_utf8();
                if next_idx < bytes.len() && bytes[next_idx].is_ascii_whitespace() {
                    let mut end = next_idx;
                    while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                        end += 1;
                    }
                    last_sentence_end = Some(end);
                }
            }
        }
        if last_sentence_end.is_some() {
            return last_sentence_end;
        }
        // Hold back at least 56 trailing chars so multi-word blocked phrases never split undetected.
        const LOOKAHEAD_HOLDBACK: usize = 56;
        if pending.len() >= 160 {
            let max_cut = pending.len() - LOOKAHEAD_HOLDBACK;
            let mut cut_at = None;
            for (idx, ch) in pending.char_indices() {
                if idx > max_cut {
                    break;
                }
                if ch.is_ascii_whitespace() {
                    cut_at = Some(idx + ch.len_utf8());
                }
            }
            return cut_at;
        }
        None
    }

    pub fn push_token(&mut self, piece: &str) -> std::result::Result<Vec<String>, &'static str> {
        self.full_raw.push_str(piece);
        if let Some(reason) = detect_output_identity_or_ip_leak(&self.full_raw) {
            return Err(reason);
        }
        self.pending.push_str(piece);
        let mut emitted = Vec::new();
        while let Some(split_idx) = Self::find_safe_flush_split(&self.pending) {
            let chunk: String = self.pending.drain(..split_idx).collect();
            if chunk.is_empty() {
                continue;
            }
            let combined = format!("{}{}", self.flushed, chunk);
            if let Some(reason) = detect_output_identity_or_ip_leak(&combined) {
                return Err(reason);
            }
            self.flushed.push_str(&chunk);
            emitted.push(chunk);
        }
        Ok(emitted)
    }

    pub fn finish(&mut self) -> std::result::Result<Option<String>, &'static str> {
        if let Some(reason) = detect_output_identity_or_ip_leak(&self.full_raw) {
            return Err(reason);
        }
        if self.pending.is_empty() {
            return Ok(None);
        }
        let tail = std::mem::take(&mut self.pending);
        let combined = format!("{}{}", self.flushed, tail);
        if let Some(reason) = detect_output_identity_or_ip_leak(&combined) {
            return Err(reason);
        }
        self.flushed.push_str(&tail);
        Ok(Some(tail))
    }
}

/// Build a bounded cascade prompt for an agent-loop step while preserving #36 KV-cached
/// `messages[0]` and `AUGUR_DYNAMIC_CONTEXT_CHARS` caps (`<= MAX_STARTUP_PROMPT_CHARS`).
pub fn format_agent_step_prompt(
    base_input: &PromptBuildInput,
    dynamic_cascade_records: &[MemoryRecord],
    static_identity_records: &[MemoryRecord],
    dynamic_cap: usize,
    tool_hint: Option<&str>,
    tool_history: &[(String, String, String)],
    offline_fallback: bool,
) -> CascadePromptBuildResult {
    let mut step_input = base_input.clone();
    let mut merged_fc: Vec<String> = Vec::new();
    // Place newest tool observations first so recent outputs survive tight dynamic caps.
    let kept_count = tool_history.len().min(4);
    for rev_offset in 0..kept_count {
        let idx = tool_history.len() - 1 - rev_offset;
        let (tool, summary, output) = &tool_history[idx];
        let step_num = idx + 1;
        let out_clean: String = sanitize_public_memory_snippet(output)
            .chars()
            .take(180)
            .collect();
        let line = if out_clean.is_empty() {
            format!("[TOOL STEP {step_num}] {tool}: {summary}")
        } else {
            format!("[TOOL STEP {step_num}] {tool}: {summary} => {out_clean}")
        };
        merged_fc.push(line);
    }
    if let Some(hint) = tool_hint {
        let h = hint.trim();
        if !h.is_empty() && merged_fc.len() < 8 {
            merged_fc.push(h.chars().take(180).collect());
        }
    }
    for old_fc in &base_input.factory_context_ro {
        if merged_fc.len() >= 8 {
            break;
        }
        merged_fc.push(old_fc.clone());
    }
    step_input.factory_context_ro = merged_fc;
    let cfg = CascadeConfig {
        max_context_chars: dynamic_cap,
        ..CascadeConfig::default()
    };
    format_sovereign_prompt_with_prefix_and_dynamic_cap(
        &step_input,
        dynamic_cascade_records,
        static_identity_records,
        &cfg,
        offline_fallback,
        Some(dynamic_cap),
    )
}
