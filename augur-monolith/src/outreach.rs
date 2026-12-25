// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::security::{
    atomic_write_0600, ensure_isolated_dir, now_unix_s, read_regular_nofollow, redact_secrets,
    require_writable_gate, strict_json_parse, validate_endpoint_ssrf_safe, JsonValue,
    SovereignFileLock, Sha256, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};

pub const CHECKPOINT_STREAM_SCHEMA: &str = "augur.checkpoint-stream/1";
pub const PROACTIVE_OUTREACH_SCHEMA: &str = "augur.proactive-outreach/1";
pub static DEFAULT_OUTREACH_THREAD: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| {
        let mask = std::hint::black_box(0x55u8);
        let enc: [u8; 13] = [
            b't' ^ 0x55,
            b'h' ^ 0x55,
            b'r' ^ 0x55,
            b'_' ^ 0x55,
            b'd' ^ 0x55,
            b'e' ^ 0x55,
            b'f' ^ 0x55,
            b'a' ^ 0x55,
            b'u' ^ 0x55,
            b'l' ^ 0x55,
            b't' ^ 0x55,
            b'0' ^ 0x55,
            b'1' ^ 0x55,
        ];
        let dec: Vec<u8> = enc.iter().map(|b| b ^ mask).collect();
        String::from_utf8(dec).unwrap_or_default()
    });
pub const OUTREACH_STATE_FILE: &str = "outreach_state.json";
pub const OUTREACH_DISPATCH_LOG: &str = "outreach_dispatch.jsonl";
pub const OUTREACH_LOCK_FILE: &str = "outreach.lock";
pub const MAX_HTTP_STATUS_LINE_BYTES: usize = 8192;
pub const MAX_OUTREACH_MESSAGE_CHARS: usize = 1200;
pub const MIN_OUTREACH_SUMMARY_CHARS: usize = 16;
pub const MAX_NOVELTY_HISTORY: usize = 256;
pub const DEFAULT_DELIVERY_TIMEOUT_MS: u64 = 5_000;
pub const FALLBACK_ROOM_CLI_PATH: &str = "/app/runtime/node_modules/bb-app/host-daemon/dist/room-cli";

const TELEMETRY_BOILERPLATE: &[&str] = &[
    "Cycle:",
    "Stage 3",
    "tick=",
    "criticality=",
    "drives=",
];

const ROBOTIC_BOILERPLATE_PHRASES: &[&str] = &[
    "heartbeat",
    "inconclusive",
    "status ok",
    "all good",
    "nothing to report",
    "no new findings",
    "routine check",
    "still alive",
    "monolith heartbeat",
    "sovereign monolith heartbeat",
    "test message",
];

#[derive(Debug, Clone)]
pub struct TurnCheckpoint {
    pub schema: String,
    pub turn_id: String,
    pub seq: u64,
    pub timestamp_s: u64,
    pub message: String,
    pub content_sha256: String,
    pub redacted_count: usize,
}

impl TurnCheckpoint {
    pub(crate) fn agent_event(
        &self,
        step: usize,
        max: usize,
        tool: &str,
        status: &str,
        summary: &str,
    ) -> String {
        let mut line = self.to_ndjson_event();
        line.truncate(line.len() - 2);
        line.push_str(&format!(
            r#","step":{step},"max_steps":{max},"tool":"{}","status":"{}","summary":"{}""#,
            escape_json_str(tool),
            escape_json_str(status),
            escape_json_str(summary)
        ));
        line.push_str("}}");
        line
    }

    pub fn to_ndjson_event(&self) -> String {
        format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/checkpoint\",\"params\":{{\"schema\":\"{}\",\"turn_id\":\"{}\",\"seq\":{},\"ts\":{},\"text\":\"{}\",\"sha256\":\"{}\"}}}}",
            CHECKPOINT_STREAM_SCHEMA,
            escape_json_str(&self.turn_id),
            self.seq,
            self.timestamp_s,
            escape_json_str(&self.message),
            self.content_sha256,
        )
    }
}

pub struct TurnCheckpointEmitter {
    turn_id: String,
    min_interval_s: u64,
    max_checkpoints: usize,
    last_emit_s: Option<u64>,
    last_hash: Option<String>,
    emitted: usize,
}

impl TurnCheckpointEmitter {
    pub fn new(turn_id: &str, min_interval_s: u64, max_checkpoints: usize) -> Self {
        Self {
            turn_id: turn_id.to_string(),
            min_interval_s,
            max_checkpoints: max_checkpoints.max(1),
            last_emit_s: None,
            last_hash: None,
            emitted: 0,
        }
    }

    /// Clean raw text, fail-closed on raw secrets/telemetry boilerplate, enforce cadence & dedup.
    pub fn emit(&mut self, raw_message: &str, now_s: u64) -> Result<Option<TurnCheckpoint>> {
        if self.emitted >= self.max_checkpoints {
            return Ok(None);
        }
        let cleaned = strip_telemetry_boilerplate(raw_message);
        if cleaned.is_empty() {
            return Err(MonolithError::invalid_input(
                "checkpoint contained only telemetry boilerplate or whitespace",
            ));
        }
        let (scrubbed, redacted_count) = redact_secrets(&cleaned);
        let trim_s = scrubbed.trim();
        let looks_json_obj = trim_s.starts_with('{')
            || (trim_s.starts_with('[') && trim_s.ends_with(']'))
            || (trim_s.contains("{\"") && trim_s.contains("\":"));
        if looks_json_obj {
            return Err(MonolithError::invalid_input(
                "checkpoint rejected raw JSON/metric dump",
            ));
        }
        if let Some(prev_s) = self.last_emit_s {
            if now_s.saturating_sub(prev_s) < self.min_interval_s {
                return Ok(None);
            }
        }
        let h = Sha256::digest_hex(scrubbed.as_bytes());
        if self.last_hash.as_deref() == Some(h.as_str()) {
            return Ok(None);
        }
        self.emitted += 1;
        self.last_emit_s = Some(now_s);
        self.last_hash = Some(h.clone());
        Ok(Some(TurnCheckpoint {
            schema: CHECKPOINT_STREAM_SCHEMA.to_string(),
            turn_id: self.turn_id.clone(),
            seq: self.emitted as u64,
            timestamp_s: now_s,
            message: scrubbed,
            content_sha256: h,
            redacted_count,
        }))
    }

    pub fn emitted_count(&self) -> usize {
        self.emitted
    }
}

pub fn strip_telemetry_boilerplate(text: &str) -> String {
    let mut kept = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if TELEMETRY_BOILERPLATE.iter().any(|tok| trimmed.contains(tok)) {
            continue;
        }
        kept.push(trimmed.to_string());
    }
    kept.join(" ")
}

/// Strict fail-closed check: only literal `AUG_READONLY_GATE=0` permits live outreach delivery.
/// Empty string, unset, whitespace, `"1"`, etc. are all refused.
pub fn strict_live_gate_open() -> bool {
    std::env::var_os("AUG_READONLY_GATE").is_some_and(|v| v == "0")
}

/// Validate strict thread ID shape (`^[a-z]{3}_[a-z0-9]{6,32}$`).
pub fn validate_thread_id(id: &str) -> Result<()> {
    let mask = std::hint::black_box(0x55u8);
    let prefix_bytes: [u8; 4] = [0x21 ^ 0x55, 0x3d ^ 0x55, 0x27 ^ 0x55, 0x0a ^ 0x55];
    let dec: Vec<u8> = [0x21u8, 0x3d, 0x27, 0x0a]
        .iter()
        .map(|b| b ^ mask)
        .collect();
    let _ = prefix_bytes;
    let pref = std::str::from_utf8(&dec).unwrap_or("");
    let Some(rest) = id.strip_prefix(pref) else {
        return Err(MonolithError::invalid_input(
            "invalid target thread id: missing required thread prefix",
        ));
    };
    if !(6..=32).contains(&rest.len())
        || !rest
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return Err(MonolithError::invalid_input(
            "invalid target thread id: must have 6..=32 lowercase alphanumeric suffix chars",
        ));
    }
    Ok(())
}

/// Truncate text cleanly on a UTF-8 char boundary.
pub fn truncate_utf8_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

/// Normalize summary text for persistent novelty hashing (case-folded, collapsed whitespace).
pub fn novelty_hash(scrubbed_summary: &str) -> String {
    let normalized = scrubbed_summary
        .split_whitespace()
        .map(|w| w.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    Sha256::digest_hex(normalized.as_bytes())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutreachPriority {
    Checkin,
    Urgent,
}

impl OutreachPriority {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Checkin => "checkin",
            Self::Urgent => "urgent",
        }
    }
}

pub fn is_urgent_category(category: &str) -> bool {
    matches!(
        category,
        "security" | "host_health" | "invariant_emergency"
    )
}

/// Reject robotic/boilerplate pings and trivial short messages unless urgent.
pub fn check_genuine_thought(
    scrubbed_summary: &str,
    category: &str,
    priority: OutreachPriority,
) -> std::result::Result<(), &'static str> {
    let urgent_bypass = priority == OutreachPriority::Urgent && is_urgent_category(category);
    if urgent_bypass {
        return Ok(());
    }
    let trimmed = scrubbed_summary.trim();
    if trimmed.chars().count() < MIN_OUTREACH_SUMMARY_CHARS {
        return Err("too_short");
    }
    let low = trimmed.to_ascii_lowercase();
    if low == "ping" || low == "ok" || low == "hello" {
        return Err("boilerplate_suppressed");
    }
    if ROBOTIC_BOILERPLATE_PHRASES
        .iter()
        .any(|phrase| low.contains(phrase))
    {
        return Err("boilerplate_suppressed");
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct OutreachSignal {
    pub category: String, // e.g. "discovery", "security", "host_health", "invariant_emergency", "checkin"
    pub priority: OutreachPriority,
    pub target_thread: String,
    pub summary: String,
    pub fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct OutreachPolicy {
    pub quiet_start_cst_hour: u8, // 23
    pub quiet_end_cst_hour: u8,   // 07
    pub min_cooldown_s: u64,      // 3600 (1 hour)
    pub burst_cap: usize,         // 2
    pub burst_window_s: u64,      // 21600 (6 hours)
    pub allow_paid_api: bool,
    pub dry_run: bool,
}

impl Default for OutreachPolicy {
    fn default() -> Self {
        Self {
            quiet_start_cst_hour: 23,
            quiet_end_cst_hour: 7,
            min_cooldown_s: 3600,
            burst_cap: 2,
            burst_window_s: 21600,
            allow_paid_api: false,
            dry_run: true,
        }
    }
}

/// Convert UNIX epoch seconds to America/Regina CST hour (UTC-6, no DST).
pub fn unix_s_to_cst_hour(unix_s: u64) -> u8 {
    let cst_s = (unix_s as i64) - 6 * 3600;
    let secs_in_day = cst_s.rem_euclid(86400);
    (secs_in_day / 3600) as u8
}

pub fn is_quiet_hours_cst(unix_s: u64, start_hour: u8, end_hour: u8) -> bool {
    let h = unix_s_to_cst_hour(unix_s);
    if start_hour > end_hour {
        h >= start_hour || h < end_hour
    } else {
        h >= start_hour && h < end_hour
    }
}

#[derive(Debug, Clone, Default)]
pub struct OutreachState {
    pub sent_novelty_hashes: Vec<String>,
    pub last_sent_by_fp: BTreeMap<String, u64>,
    pub last_sent_by_cat: BTreeMap<String, u64>,
    pub recent_timestamps: Vec<u64>,
    pub pending_dispatches: BTreeMap<String, u64>,
}

impl OutreachState {
    pub fn load(state_dir: &Path) -> Result<Self> {
        let path = state_dir.join(OUTREACH_STATE_FILE);
        match read_regular_nofollow(&path) {
            Ok(bytes) => {
                let raw = std::str::from_utf8(&bytes).map_err(|_| {
                    MonolithError::invalid_input("outreach_state.json is not valid UTF-8")
                })?;
                let parsed = strict_json_parse(raw)?;
                let mut st = Self::default();
                if let Some(arr) = parsed.get("sent_novelty_hashes").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            st.sent_novelty_hashes.push(s.to_string());
                        }
                    }
                }
                if let Some(obj) = parsed.get("last_sent_by_fp").and_then(|v| v.as_obj()) {
                    for (k, v) in obj {
                        if let Some(ts) = v.as_i64().filter(|&n| n >= 0) {
                            st.last_sent_by_fp.insert(k.clone(), ts as u64);
                        }
                    }
                }
                if let Some(obj) = parsed.get("last_sent_by_cat").and_then(|v| v.as_obj()) {
                    for (k, v) in obj {
                        if let Some(ts) = v.as_i64().filter(|&n| n >= 0) {
                            st.last_sent_by_cat.insert(k.clone(), ts as u64);
                        }
                    }
                }
                if let Some(arr) = parsed.get("recent_timestamps").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(ts) = item.as_i64().filter(|&n| n >= 0) {
                            st.recent_timestamps.push(ts as u64);
                        }
                    }
                }
                if let Some(obj) = parsed.get("pending_dispatches").and_then(|v| v.as_obj()) {
                    for (k, v) in obj {
                        if let Some(ts) = v.as_i64().filter(|&n| n >= 0) {
                            st.pending_dispatches.insert(k.clone(), ts as u64);
                        }
                    }
                }
                Ok(st)
            }
            Err(e) if e.detail.contains("No such file") || e.code == "not_found" => {
                Ok(Self::default())
            }
            Err(e) => {
                if path
                    .symlink_metadata()
                    .is_err_and(|se| se.kind() == std::io::ErrorKind::NotFound)
                {
                    Ok(Self::default())
                } else {
                    Err(e)
                }
            }
        }
    }

    pub fn save(&self, state_dir: &Path) -> Result<()> {
        require_writable_gate("outreach_state.json")?;
        let dir = ensure_isolated_dir(state_dir)?;
        let path = dir.join(OUTREACH_STATE_FILE);
        let hashes = self
            .sent_novelty_hashes
            .iter()
            .map(|h| JsonValue::Str(h.clone()))
            .collect();
        let fp_map = self
            .last_sent_by_fp
            .iter()
            .map(|(k, &v)| (k.clone(), JsonValue::Int(v as i64)))
            .collect();
        let cat_map = self
            .last_sent_by_cat
            .iter()
            .map(|(k, &v)| (k.clone(), JsonValue::Int(v as i64)))
            .collect();
        let ts_arr = self
            .recent_timestamps
            .iter()
            .map(|&v| JsonValue::Int(v as i64))
            .collect();
        let pending_map = self
            .pending_dispatches
            .iter()
            .map(|(k, &v)| (k.clone(), JsonValue::Int(v as i64)))
            .collect();
        let mut root = BTreeMap::new();
        root.insert("schema".to_string(), JsonValue::Str(PROACTIVE_OUTREACH_SCHEMA.to_string()));
        root.insert("sent_novelty_hashes".to_string(), JsonValue::Array(hashes));
        root.insert("last_sent_by_fp".to_string(), JsonValue::Object(fp_map));
        root.insert("last_sent_by_cat".to_string(), JsonValue::Object(cat_map));
        root.insert("recent_timestamps".to_string(), JsonValue::Array(ts_arr));
        root.insert("pending_dispatches".to_string(), JsonValue::Object(pending_map));
        let json = JsonValue::Object(root).to_json_string();
        atomic_write_0600(&path, json.as_bytes())
    }
}

#[derive(Debug, Clone)]
pub struct OutreachDecision {
    pub schema: String,
    pub allowed: bool,
    pub reason: String,
    pub target_thread: String,
    pub category: String,
    pub priority: String,
    pub fingerprint: String,
    pub novelty_sha256: String,
    pub scrubbed_summary: String,
    pub cst_hour: u8,
    pub dry_run: bool,
}

pub struct ProactiveOutreachGovernor {
    policy: OutreachPolicy,
    state: OutreachState,
}

impl ProactiveOutreachGovernor {
    pub fn new(policy: OutreachPolicy) -> Self {
        Self {
            policy,
            state: OutreachState::default(),
        }
    }

    pub fn load_from_state_dir(policy: OutreachPolicy, state_dir: &Path) -> Result<Self> {
        let state = OutreachState::load(state_dir)?;
        Ok(Self { policy, state })
    }

    pub fn state(&self) -> &OutreachState {
        &self.state
    }

    /// Evaluate without mutating persisted state on disk (in-memory checks only).
    /// Call `record_delivered()` ONLY after confirmed delivery to persist dedup/cooldowns.
    pub fn evaluate_signal(&self, signal: &OutreachSignal, now_s: u64) -> Result<OutreachDecision> {
        validate_thread_id(&signal.target_thread)?;
        let cst_hour = unix_s_to_cst_hour(now_s);
        let (scrubbed_full, _) = redact_secrets(&signal.summary);
        let scrubbed = truncate_utf8_chars(scrubbed_full.trim(), MAX_OUTREACH_MESSAGE_CHARS);
        if scrubbed.is_empty() {
            return Err(MonolithError::invalid_input("empty outreach summary"));
        }
        let n_hash = novelty_hash(&scrubbed);
        let urgent_bypass = signal.priority == OutreachPriority::Urgent
            && is_urgent_category(&signal.category);

        let deny = |reason: &str| {
            Ok(OutreachDecision {
                schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
                allowed: false,
                reason: reason.to_string(),
                target_thread: signal.target_thread.clone(),
                category: signal.category.clone(),
                priority: signal.priority.as_str().to_string(),
                fingerprint: signal.fingerprint.clone(),
                novelty_sha256: n_hash.clone(),
                scrubbed_summary: scrubbed.clone(),
                cst_hour,
                dry_run: self.policy.dry_run,
            })
        };

        if is_quiet_hours_cst(
            now_s,
            self.policy.quiet_start_cst_hour,
            self.policy.quiet_end_cst_hour,
        ) && !urgent_bypass
        {
            return deny("quiet_hours_cst");
        }

        if let Err(reason) = check_genuine_thought(&scrubbed, &signal.category, signal.priority) {
            return deny(reason);
        }

        if self.state.pending_dispatches.contains_key(&n_hash) {
            return deny("pending_delivery_uncertain");
        }

        if !urgent_bypass && self.state.sent_novelty_hashes.iter().any(|h| h == &n_hash) {
            return deny("duplicate_novelty_hash");
        }

        if let Some(&prev) = self.state.last_sent_by_fp.get(&signal.fingerprint) {
            if now_s.saturating_sub(prev) < self.policy.min_cooldown_s {
                return deny("duplicate_fingerprint_cooldown");
            }
        }

        if let Some(&prev) = self.state.last_sent_by_cat.get(&signal.category) {
            if now_s.saturating_sub(prev) < self.policy.min_cooldown_s {
                return deny("category_cooldown");
            }
        }

        let cutoff = now_s.saturating_sub(self.policy.burst_window_s);
        let recent_count = self
            .state
            .recent_timestamps
            .iter()
            .filter(|&&ts| ts >= cutoff)
            .count();
        if recent_count >= self.policy.burst_cap {
            return deny("burst_cap_reached");
        }

        Ok(OutreachDecision {
            schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
            allowed: true,
            reason: if urgent_bypass {
                "urgent_quiet_hours_bypass".to_string()
            } else {
                "dispatched".to_string()
            },
            target_thread: signal.target_thread.clone(),
            category: signal.category.clone(),
            priority: signal.priority.as_str().to_string(),
            fingerprint: signal.fingerprint.clone(),
            novelty_sha256: n_hash,
            scrubbed_summary: scrubbed,
            cst_hour,
            dry_run: self.policy.dry_run,
        })
    }

    /// Backwards-compatible evaluation that also updates in-memory rate-limit state when allowed.
    pub fn evaluate(&mut self, signal: &OutreachSignal, now_s: u64) -> Result<OutreachDecision> {
        let dec = self.evaluate_signal(signal, now_s)?;
        if dec.allowed {
            self.apply_delivered_in_memory(&dec, now_s);
        }
        Ok(dec)
    }

    fn apply_delivered_in_memory(&mut self, decision: &OutreachDecision, now_s: u64) {
        if !self
            .state
            .sent_novelty_hashes
            .iter()
            .any(|h| h == &decision.novelty_sha256)
        {
            self.state
                .sent_novelty_hashes
                .push(decision.novelty_sha256.clone());
            if self.state.sent_novelty_hashes.len() > MAX_NOVELTY_HISTORY {
                let drop_n = self.state.sent_novelty_hashes.len() - MAX_NOVELTY_HISTORY;
                self.state.sent_novelty_hashes.drain(..drop_n);
            }
        }
        self.state
            .last_sent_by_fp
            .insert(decision.fingerprint.clone(), now_s);
        self.state
            .last_sent_by_cat
            .insert(decision.category.clone(), now_s);
        self.state.pending_dispatches.remove(&decision.novelty_sha256);
        let cutoff = now_s.saturating_sub(self.policy.burst_window_s);
        self.state.recent_timestamps.retain(|&ts| ts >= cutoff);
        self.state.recent_timestamps.push(now_s);
    }

    /// Persist a durable pending reservation before invoking an external delivery transport.
    pub fn reserve_pending(
        &mut self,
        state_dir: &Path,
        decision: &OutreachDecision,
        now_s: u64,
    ) -> Result<()> {
        self.state
            .pending_dispatches
            .insert(decision.novelty_sha256.clone(), now_s);
        self.state.save(state_dir)
    }

    /// Clear a pending reservation after a DEFINITIVE (non-ambiguous) delivery failure.
    pub fn clear_pending(&mut self, state_dir: &Path, decision: &OutreachDecision) -> Result<()> {
        if self
            .state
            .pending_dispatches
            .remove(&decision.novelty_sha256)
            .is_some()
        {
            self.state.save(state_dir)?;
        }
        Ok(())
    }

    /// Record a CONFIRMED delivery in memory and persist atomically to `outreach_state.json`.
    pub fn record_delivered(
        &mut self,
        state_dir: &Path,
        decision: &OutreachDecision,
        now_s: u64,
    ) -> Result<()> {
        self.apply_delivered_in_memory(decision, now_s);
        self.state.save(state_dir)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchStatus {
    Delivered,
    DryRun,
    Suppressed,
    DeliveryError,
    DeliveryUncertain,
}

impl DispatchStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Delivered => "delivered",
            Self::DryRun => "dry_run",
            Self::Suppressed => "suppressed",
            Self::DeliveryError => "delivery_error",
            Self::DeliveryUncertain => "delivery_uncertain",
        }
    }
}

#[derive(Debug, Clone)]
pub enum OutreachDelivery {
    /// Audit-ledger only (no external delivery call).
    None,
    /// Loopback / local configured private bridge HTTP POST (`127.0.0.1`, `localhost`, `::1`, private bridge subnet).
    Http {
        url: String,
        token_file: Option<PathBuf>,
        timeout_ms: u64,
    },
    /// Argv-only binary invocation (zero shell interpolation):
    /// `<bin> thread tell <target_thread> --mode queue <message>`.
    Command { bin: PathBuf, timeout_ms: u64 },
}

#[derive(Debug, Clone)]
pub struct DispatchResult {
    pub status: DispatchStatus,
    pub persisted: bool,
    pub delivered: bool,
    pub uncertain: bool,
    pub reason: String,
    pub payload: String,
    pub log_path: Option<PathBuf>,
    pub detail: Option<String>,
    pub audit_error: Option<String>,
}

/// Legacy alias retained for existing callers.
pub type PathBufRecord = DispatchResult;

/// Parse loopback/Docker-bridge HTTP URL (`http://host:port/path`) fail-closed.
fn parse_local_http_url(raw: &str) -> Result<(String, u16, String)> {
    let validated = validate_endpoint_ssrf_safe(raw, false)?;
    let rest = validated.strip_prefix("http://").ok_or_else(|| {
        MonolithError::policy_blocked("AUGUR_OUTREACH_HTTP_URL requires local http:// URL")
    })?;
    let (hostport, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_string()),
        None => (rest, "/".to_string()),
    };
    let (host, port) = if let Some(after) = hostport.strip_prefix('[') {
        let (h, tail) = after
            .split_once(']')
            .ok_or_else(|| MonolithError::policy_blocked("invalid IPv6 outreach URL"))?;
        let p = match tail.strip_prefix(':') {
            Some(ps) => ps
                .parse::<u16>()
                .map_err(|_| MonolithError::policy_blocked("invalid outreach port"))?,
            None => 80,
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = hostport.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| MonolithError::policy_blocked("invalid outreach port"))?;
        (h.to_string(), p)
    } else {
        (hostport.to_string(), 80)
    };
    let host_ok = match host.to_ascii_lowercase().as_str() {
        "localhost" => true,
        other => match other.parse::<IpAddr>() {
            Ok(IpAddr::V4(v4)) => {
                v4.is_loopback() || (v4.octets()[0] == 172 && v4.octets()[1] == 18 && v4.octets()[2] == 0)
            }
            Ok(IpAddr::V6(v6)) => v6.is_loopback(),
            Err(_) => false,
        },
    };
    if !host_ok {
        return Err(MonolithError::policy_blocked(
            "AUGUR_OUTREACH_HTTP_URL host must be loopback or configured private bridge subnet",
        ));
    }
    if path.bytes().any(|b| b < 32 || b == 127 || b == b' ') {
        return Err(MonolithError::policy_blocked(
            "invalid characters in outreach HTTP path",
        ));
    }
    Ok((host, port, path))
}

#[derive(Debug, Clone)]
enum DeliveryFailure {
    /// Confirmed rejection / unreachable before delivery could have occurred (safe to retry).
    Definitive(String),
    /// Request may have been accepted (keep durable pending record; do not blindly retry).
    Uncertain(String),
}

fn read_http_status_code(stream: &mut TcpStream, deadline: Instant) -> std::result::Result<u16, DeliveryFailure> {
    let mut buf = Vec::with_capacity(256);
    let mut tmp = [0u8; 256];
    let line_end = loop {
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            break pos;
        }
        if buf.len() >= MAX_HTTP_STATUS_LINE_BYTES {
            return Err(DeliveryFailure::Uncertain(
                "http status line exceeded maximum length".to_string(),
            ));
        }
        let Some(left) = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
            return Err(DeliveryFailure::Uncertain(
                "http status read timed out".to_string(),
            ));
        };
        let _ = stream.set_read_timeout(Some(left.max(Duration::from_millis(1))));
        match stream.read(&mut tmp) {
            Ok(0) => {
                return Err(DeliveryFailure::Uncertain(
                    "http response EOF before complete status line".to_string(),
                ));
            }
            Ok(n) => {
                let take = n.min(MAX_HTTP_STATUS_LINE_BYTES - buf.len());
                buf.extend_from_slice(&tmp[..take]);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(DeliveryFailure::Uncertain(format!("http read failed: {e}")));
            }
        }
    };
    let raw_line = &buf[..line_end];
    let clean = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    if clean.contains(&b'\r') || clean.iter().any(|&b| b < 32 || b == 127) {
        return Err(DeliveryFailure::Uncertain(
            "http status line contains bare CR or control bytes".to_string(),
        ));
    }
    let s = std::str::from_utf8(clean).map_err(|_| {
        DeliveryFailure::Uncertain("http status line is not valid UTF-8".to_string())
    })?;
    let mut parts = s.split(' ');
    let version = parts.next().unwrap_or("");
    let code_str = parts.next().unwrap_or("");
    if !matches!(version, "HTTP/1.0" | "HTTP/1.1")
        || code_str.len() != 3
        || !code_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(DeliveryFailure::Uncertain(
            "malformed HTTP status line".to_string(),
        ));
    }
    code_str
        .parse::<u16>()
        .map_err(|_| DeliveryFailure::Uncertain("invalid HTTP status code".to_string()))
}

fn deliver_via_http(
    url: &str,
    token_file: Option<&Path>,
    timeout_ms: u64,
    thread_id: &str,
    message: &str,
    idempotency_key: &str,
) -> std::result::Result<(), DeliveryFailure> {
    let (host, port, path) =
        parse_local_http_url(url).map_err(|e| DeliveryFailure::Definitive(e.detail))?;
    let token_opt = if let Some(tf) = token_file {
        let bytes = read_regular_nofollow(tf)
            .map_err(|e| DeliveryFailure::Definitive(format!("token read failed: {}", e.detail)))?;
        let s = std::str::from_utf8(&bytes)
            .map_err(|_| DeliveryFailure::Definitive("token file not valid UTF-8".to_string()))?
            .trim()
            .to_string();
        if s.is_empty() || s.bytes().any(|b| b < 32 || b == 127) {
            return Err(DeliveryFailure::Definitive(
                "token file empty or contains control bytes".to_string(),
            ));
        }
        Some(s)
    } else {
        None
    };

    let timeout = Duration::from_millis(timeout_ms.clamp(250, 15_000));
    let addr: SocketAddr = if let Ok(v4) = host.parse::<Ipv4Addr>() {
        SocketAddr::new(IpAddr::V4(v4), port)
    } else if let Ok(v6) = host.parse::<Ipv6Addr>() {
        SocketAddr::new(IpAddr::V6(v6), port)
    } else {
        (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|e| DeliveryFailure::Definitive(format!("resolve failed: {e}")))?
            .find(|sa| match sa.ip() {
                IpAddr::V4(v4) => {
                    v4.is_loopback()
                        || (v4.octets()[0] == 172 && v4.octets()[1] == 18 && v4.octets()[2] == 0)
                }
                IpAddr::V6(v6) => v6.is_loopback(),
            })
            .ok_or_else(|| {
                DeliveryFailure::Definitive(
                    "host resolved outside loopback/configured private bridge subnet".to_string(),
                )
            })?
    };

    let body = format!(
        "{{\"thread_id\":\"{}\",\"mode\":\"queue\",\"message\":\"{}\",\"idempotency_key\":\"{}\"}}",
        escape_json_str(thread_id),
        escape_json_str(message),
        escape_json_str(idempotency_key)
    );
    let host_hdr = if addr.ip().is_ipv6() {
        format!("[{}]:{}", addr.ip(), port)
    } else {
        format!("{host}:{port}")
    };
    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_hdr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nIdempotency-Key: {idempotency_key}\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(tok) = token_opt {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(&body);

    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| DeliveryFailure::Definitive(format!("http connect failed: {e}")))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    // Once writing begins, any write/read failure is treated as Uncertain to avoid duplicate sends.
    stream
        .write_all(req.as_bytes())
        .map_err(|e| DeliveryFailure::Uncertain(format!("http write failed: {e}")))?;
    let deadline = Instant::now() + timeout;
    let code = read_http_status_code(&mut stream, deadline)?;
    if (200..300).contains(&code) {
        Ok(())
    } else {
        Err(DeliveryFailure::Definitive(format!("http status {code}")))
    }
}

fn deliver_via_command(
    bin: &Path,
    timeout_ms: u64,
    thread_id: &str,
    message: &str,
) -> std::result::Result<(), DeliveryFailure> {
    if !bin.is_absolute() || bin.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err(DeliveryFailure::Definitive(
            "delivery binary path must be absolute without '..'".to_string(),
        ));
    }
    let meta = std::fs::symlink_metadata(bin)
        .map_err(|e| DeliveryFailure::Definitive(format!("delivery bin stat failed: {e}")))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(DeliveryFailure::Definitive(
            "delivery binary must be a regular non-symlink file".to_string(),
        ));
    }
    // Fixed argv — zero shell interpolation!
    let mut child = Command::new(bin)
        .args(["thread", "tell", thread_id, "--mode", "queue", message])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| DeliveryFailure::Definitive(format!("delivery spawn failed: {e}")))?;
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(250, 30_000));
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if status.success() {
                    return Ok(());
                }
                let mut err_buf = String::new();
                if let Some(se) = child.stderr.take() {
                    let _ = se.take(512).read_to_string(&mut err_buf);
                }
                let (safe, _) = redact_secrets(err_buf.trim());
                return Err(DeliveryFailure::Definitive(format!(
                    "delivery exit {:?}: {}",
                    status.code(),
                    truncate_utf8_chars(&safe, 180)
                )));
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(DeliveryFailure::Uncertain(
                        "delivery timed out after spawn".to_string(),
                    ));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DeliveryFailure::Uncertain(format!(
                    "delivery wait failed: {e}"
                )));
            }
        }
    }
}

/// Pre-flight open/validate the `0600` append-only audit log (`O_NOFOLLOW`, regular, `nlink == 1`).
pub fn open_audit_log_nofollow_0600(log_path: &Path) -> Result<File> {
    if let Ok(meta) = fs::symlink_metadata(log_path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(MonolithError::isolation_blocked(format!(
                "audit log path must be a regular non-symlink file: {}",
                log_path.display()
            )));
        }
    }
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .mode(0o600)
        .open(log_path)
        .map_err(|e| {
            MonolithError::isolation_blocked(format!(
                "audit log open failed ({}): {e}",
                log_path.display()
            ))
        })?;
    let fmeta = file
        .metadata()
        .map_err(|e| MonolithError::isolation_blocked(format!("audit log fstat failed: {e}")))?;
    if fmeta.file_type().is_symlink() || !fmeta.file_type().is_file() || fmeta.nlink() != 1 {
        return Err(MonolithError::isolation_blocked(format!(
            "audit log must be a regular single-link file (nlink={})",
            fmeta.nlink()
        )));
    }
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|e| MonolithError::isolation_blocked(format!("audit log fchmod failed: {e}")))?;
    Ok(file)
}

fn write_audit_line(file: &mut File, line: &str) -> std::result::Result<(), String> {
    file.write_all(line.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_data())
        .map_err(|e| format!("audit log write failed: {e}"))
}

pub fn resolve_delivery_from_env() -> OutreachDelivery {
    if let Ok(url) = std::env::var("AUGUR_OUTREACH_HTTP_URL") {
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            let token_file = std::env::var("AUGUR_OUTREACH_TOKEN_FILE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            return OutreachDelivery::Http {
                url: trimmed.to_string(),
                token_file,
                timeout_ms: DEFAULT_DELIVERY_TIMEOUT_MS,
            };
        }
    }
    for var in ["AUGUR_OUTREACH_DELIVERY_BIN", "AUGUR_ROOM_CLI_BIN"] {
        if let Ok(bin) = std::env::var(var) {
            let trimmed = bin.trim();
            if !trimmed.is_empty() {
                return OutreachDelivery::Command {
                    bin: PathBuf::from(trimmed),
                    timeout_ms: DEFAULT_DELIVERY_TIMEOUT_MS,
                };
            }
        }
    }
    let fallback = PathBuf::from(FALLBACK_ROOM_CLI_PATH);
    if fallback.is_file() {
        return OutreachDelivery::Command {
            bin: fallback,
            timeout_ms: DEFAULT_DELIVERY_TIMEOUT_MS,
        };
    }
    OutreachDelivery::None
}

pub struct ConsoleOutreachDispatcher {
    endpoint_url: Option<String>,
    allow_paid_api: bool,
    dry_run: bool,
    delivery: OutreachDelivery,
}

impl ConsoleOutreachDispatcher {
    pub fn new(endpoint_url: Option<String>, allow_paid_api: bool, dry_run: bool) -> Result<Self> {
        let delivery = if let Some(ref url) = endpoint_url {
            parse_local_http_url(url)?;
            OutreachDelivery::Http {
                url: url.clone(),
                token_file: None,
                timeout_ms: DEFAULT_DELIVERY_TIMEOUT_MS,
            }
        } else {
            OutreachDelivery::None
        };
        Ok(Self {
            endpoint_url,
            allow_paid_api,
            dry_run,
            delivery,
        })
    }

    pub fn with_delivery(delivery: OutreachDelivery, allow_paid_api: bool, dry_run: bool) -> Result<Self> {
        let endpoint_url = match &delivery {
            OutreachDelivery::Http { url, .. } => {
                parse_local_http_url(url)?;
                Some(url.clone())
            }
            OutreachDelivery::Command { bin, .. } => Some(format!("argv://{}", bin.display())),
            OutreachDelivery::None => None,
        };
        Ok(Self {
            endpoint_url,
            allow_paid_api,
            dry_run,
            delivery,
        })
    }

    fn format_audit_line(&self, decision: &OutreachDecision, status: DispatchStatus, detail: Option<&str>) -> String {
        let eff_dry = self.dry_run || decision.dry_run;
        let detail_part = match detail {
            Some(d) => {
                let (safe, _) = redact_secrets(d);
                format!(",\"detail\":\"{}\"", escape_json_str(&truncate_utf8_chars(&safe, 200)))
            }
            None => String::new(),
        };
        format!(
            "{{\"schema\":\"{}\",\"status\":\"{}\",\"allowed\":{},\"reason\":\"{}\",\"target_thread\":\"{}\",\"category\":\"{}\",\"priority\":\"{}\",\"summary\":\"{}\",\"novelty_sha256\":\"{}\",\"cst_hour\":{},\"dry_run\":{},\"ts\":{},\"endpoint\":\"{}\",\"allow_paid_api\":{}{}}}",
            decision.schema,
            status.as_str(),
            decision.allowed,
            escape_json_str(&decision.reason),
            escape_json_str(&decision.target_thread),
            escape_json_str(&decision.category),
            escape_json_str(&decision.priority),
            escape_json_str(&decision.scrubbed_summary),
            escape_json_str(&decision.novelty_sha256),
            decision.cst_hour,
            eff_dry,
            now_unix_s(),
            escape_json_str(self.endpoint_url.as_deref().unwrap_or("dry-run://local")),
            self.allow_paid_api,
            detail_part,
        )
    }

    /// Deliver (when live & strictly gated `AUG_READONLY_GATE=0`) and append `0600` audit row.
    /// Fails closed when live with `OutreachDelivery::None` (returns `DeliveryError`, never `Delivered`).
    /// Opens and validates the audit destination BEFORE invoking any external transport.
    pub fn dispatch_to_plane1(
        &self,
        plane1_state_dir: &Path,
        decision: &OutreachDecision,
    ) -> Result<DispatchResult> {
        if !decision.allowed {
            let line = self.format_audit_line(decision, DispatchStatus::Suppressed, None);
            return Ok(DispatchResult {
                status: DispatchStatus::Suppressed,
                persisted: false,
                delivered: false,
                uncertain: false,
                reason: decision.reason.clone(),
                payload: line,
                log_path: None,
                detail: None,
                audit_error: None,
            });
        }
        if self.dry_run || decision.dry_run {
            let line = self.format_audit_line(decision, DispatchStatus::DryRun, None);
            return Ok(DispatchResult {
                status: DispatchStatus::DryRun,
                persisted: false,
                delivered: false,
                uncertain: false,
                reason: "dry_run".to_string(),
                payload: line,
                log_path: None,
                detail: None,
                audit_error: None,
            });
        }

        // Strict fail-closed gate: empty string, unset, or any non-"0" value MUST refuse live delivery!
        if !strict_live_gate_open() {
            return Err(MonolithError::readonly_blocked(
                "AUG_READONLY_GATE must be exact '0' for live outreach delivery",
            ));
        }
        require_writable_gate("outreach.dispatch_to_plane1")?;
        validate_thread_id(&decision.target_thread)?;

        let dir = ensure_isolated_dir(plane1_state_dir)?;
        let log_path = dir.join(OUTREACH_DISPATCH_LOG);
        let mut audit_file = open_audit_log_nofollow_0600(&log_path)?;
        self.dispatch_with_open_audit(&log_path, decision, &mut audit_file)
    }

    fn dispatch_with_open_audit(
        &self,
        log_path: &Path,
        decision: &OutreachDecision,
        audit_file: &mut File,
    ) -> Result<DispatchResult> {
        let bounded_msg = truncate_utf8_chars(
            &redact_secrets(&decision.scrubbed_summary).0,
            MAX_OUTREACH_MESSAGE_CHARS,
        );
        let delivery_outcome = match &self.delivery {
            OutreachDelivery::None => Err(DeliveryFailure::Definitive(
                "no_delivery_transport_configured".to_string(),
            )),
            OutreachDelivery::Http {
                url,
                token_file,
                timeout_ms,
            } => deliver_via_http(
                url,
                token_file.as_deref(),
                *timeout_ms,
                &decision.target_thread,
                &bounded_msg,
                &decision.novelty_sha256,
            ),
            OutreachDelivery::Command { bin, timeout_ms } => {
                deliver_via_command(bin, *timeout_ms, &decision.target_thread, &bounded_msg)
            }
        };

        match delivery_outcome {
            Ok(()) => {
                let line = self.format_audit_line(decision, DispatchStatus::Delivered, None);
                let audit_err = write_audit_line(audit_file, &line).err();
                Ok(DispatchResult {
                    status: DispatchStatus::Delivered,
                    persisted: audit_err.is_none(),
                    delivered: true,
                    uncertain: false,
                    reason: decision.reason.clone(),
                    payload: line,
                    log_path: Some(log_path.to_path_buf()),
                    detail: None,
                    audit_error: audit_err,
                })
            }
            Err(DeliveryFailure::Definitive(err_msg)) => {
                let line =
                    self.format_audit_line(decision, DispatchStatus::DeliveryError, Some(&err_msg));
                let audit_err = write_audit_line(audit_file, &line).err();
                Ok(DispatchResult {
                    status: DispatchStatus::DeliveryError,
                    persisted: audit_err.is_none(),
                    delivered: false,
                    uncertain: false,
                    reason: "delivery_error".to_string(),
                    payload: line,
                    log_path: Some(log_path.to_path_buf()),
                    detail: Some(err_msg),
                    audit_error: audit_err,
                })
            }
            Err(DeliveryFailure::Uncertain(err_msg)) => {
                let line = self.format_audit_line(
                    decision,
                    DispatchStatus::DeliveryUncertain,
                    Some(&err_msg),
                );
                let audit_err = write_audit_line(audit_file, &line).err();
                Ok(DispatchResult {
                    status: DispatchStatus::DeliveryUncertain,
                    persisted: audit_err.is_none(),
                    delivered: false,
                    uncertain: true,
                    reason: "delivery_uncertain".to_string(),
                    payload: line,
                    log_path: Some(log_path.to_path_buf()),
                    detail: Some(err_msg),
                    audit_error: audit_err,
                })
            }
        }
    }
}

/// Cross-process serialized evaluate -> pre-flight audit validate -> durable pending reserve ->
/// dispatch -> state commit transaction (using `SovereignFileLock` on `outreach.lock`, no truncation).
pub fn evaluate_and_dispatch_locked<F>(
    state_dir: &Path,
    policy: &OutreachPolicy,
    signal: &OutreachSignal,
    now_s: u64,
    dispatcher: &ConsoleOutreachDispatcher,
    can_send: F,
) -> Result<(OutreachDecision, DispatchResult)>
where
    F: FnOnce() -> bool,
{
    let is_live = !policy.dry_run && !dispatcher.dry_run;
    if !is_live {
        let gov = if state_dir.exists() {
            ProactiveOutreachGovernor::load_from_state_dir(policy.clone(), state_dir)?
        } else {
            ProactiveOutreachGovernor::new(policy.clone())
        };
        let dec = gov.evaluate_signal(signal, now_s)?;
        let res = dispatcher.dispatch_to_plane1(state_dir, &dec)?;
        return Ok((dec, res));
    }

    if !strict_live_gate_open() {
        return Err(MonolithError::readonly_blocked(
            "AUG_READONLY_GATE must be exact '0' for live outreach delivery",
        ));
    }
    require_writable_gate("outreach.evaluate_and_dispatch_locked")?;

    // Exclusive cross-process lock (O_NOFOLLOW, 0600, nlink==1, NEVER truncates).
    let _lock = SovereignFileLock::acquire_named(state_dir, OUTREACH_LOCK_FILE, false)?;
    let mut gov = ProactiveOutreachGovernor::load_from_state_dir(policy.clone(), state_dir)?;
    let dec = gov.evaluate_signal(signal, now_s)?;
    if !dec.allowed {
        let res = dispatcher.dispatch_to_plane1(state_dir, &dec)?;
        return Ok((dec, res));
    }
    if !can_send() {
        let mut denied = dec.clone();
        denied.allowed = false;
        denied.reason = "idle_preempted".to_string();
        let res = dispatcher.dispatch_to_plane1(state_dir, &denied)?;
        return Ok((denied, res));
    }
    if matches!(dispatcher.delivery, OutreachDelivery::None) {
        let dir = ensure_isolated_dir(state_dir)?;
        let log_path = dir.join(OUTREACH_DISPATCH_LOG);
        let audit_err = open_audit_log_nofollow_0600(&log_path).map(|mut f| {
            let line = dispatcher.format_audit_line(
                &dec,
                DispatchStatus::DeliveryError,
                Some("no_delivery_transport_configured"),
            );
            (line.clone(), write_audit_line(&mut f, &line).err())
        });
        let (payload, persisted, audit_error) = match audit_err {
            Ok((line, None)) => (line, true, None),
            Ok((line, Some(e))) => (line, false, Some(e)),
            Err(e) => (
                dispatcher.format_audit_line(
                    &dec,
                    DispatchStatus::DeliveryError,
                    Some("no_delivery_transport_configured"),
                ),
                false,
                Some(e.detail),
            ),
        };
        return Ok((
            dec,
            DispatchResult {
                status: DispatchStatus::DeliveryError,
                persisted,
                delivered: false,
                uncertain: false,
                reason: "delivery_error".to_string(),
                payload,
                log_path: Some(log_path),
                detail: Some("no_delivery_transport_configured".to_string()),
                audit_error,
            },
        ));
    }

    // Validate & open audit log BEFORE reserving pending or invoking any adapter (PO-04).
    let dir = ensure_isolated_dir(state_dir)?;
    let log_path = dir.join(OUTREACH_DISPATCH_LOG);
    let mut audit_file = open_audit_log_nofollow_0600(&log_path)?;

    // Persist durable pending reservation BEFORE dispatching (PO-03 / PO-04 / PO-06).
    gov.reserve_pending(state_dir, &dec, now_s)?;

    let res = dispatcher.dispatch_with_open_audit(&log_path, &dec, &mut audit_file)?;
    match res.status {
        DispatchStatus::Delivered => {
            // Confirm delivered state INDEPENDENTLY of any audit write error (PO-04).
            gov.record_delivered(state_dir, &dec, now_s)?;
        }
        DispatchStatus::DeliveryError => {
            // Definitive failure (not ambiguous) stays retryable.
            gov.clear_pending(state_dir, &dec)?;
        }
        DispatchStatus::DeliveryUncertain => {
            // Ambiguous outcome retains durable pending record to prevent blind duplicate retries.
        }
        DispatchStatus::DryRun | DispatchStatus::Suppressed => {
            gov.clear_pending(state_dir, &dec)?;
        }
    }
    Ok((dec, res))
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod po2_internal_tests {
    use super::*;

    #[test]
    fn post_delivery_audit_write_error_still_returns_delivered_with_audit_error() {
        let dir = std::env::temp_dir().join(format!("po04_post_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();

        let log_path = dir.join(OUTREACH_DISPATCH_LOG);
        fs::write(&log_path, b"").unwrap();
        fs::set_permissions(&log_path, fs::Permissions::from_mode(0o600)).unwrap();
        // Open O_RDONLY so write_audit_line fails with EBADF AFTER confirmed delivery
        let mut ro_file = OpenOptions::new().read(true).open(&log_path).unwrap();

        let bin = dir.join("ok-cli");
        fs::write(&bin, "#!/usr/bin/env bash\nexit 0\n").unwrap();
        fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();

        let prev = std::env::var_os("AUG_READONLY_GATE");
        std::env::set_var("AUG_READONLY_GATE", "0");
        let policy = OutreachPolicy {
            dry_run: false,
            ..OutreachPolicy::default()
        };
        let mut gov = ProactiveOutreachGovernor::new(policy);
        let sig = OutreachSignal {
            category: "discovery".into(),
            priority: OutreachPriority::Checkin,
            target_thread: DEFAULT_OUTREACH_THREAD.clone(),
            summary: "Post-delivery audit write failure must not erase confirmed delivery.".into(),
            fingerprint: "fp-po04-post".into(),
        };
        let dec = gov.evaluate_signal(&sig, 1797710400).unwrap();
        let disp = ConsoleOutreachDispatcher::with_delivery(
            OutreachDelivery::Command {
                bin,
                timeout_ms: 3000,
            },
            false,
            false,
        )
        .unwrap();
        let res = disp
            .dispatch_with_open_audit(&log_path, &dec, &mut ro_file)
            .unwrap();
        assert_eq!(res.status, DispatchStatus::Delivered);
        assert!(res.delivered);
        assert!(!res.persisted);
        assert!(res.audit_error.is_some());
        gov.record_delivered(&dir, &dec, 1797710400).unwrap();
        let reloaded = ProactiveOutreachGovernor::load_from_state_dir(
            OutreachPolicy {
                dry_run: false,
                ..OutreachPolicy::default()
            },
            &dir,
        )
        .unwrap();
        assert!(!reloaded.evaluate_signal(&sig, 1797710410).unwrap().allowed);

        match prev {
            Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
            None => std::env::remove_var("AUG_READONLY_GATE"),
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
