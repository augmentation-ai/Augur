// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::path::Path;

use crate::security::{
    append_line_nofollow_0600, ensure_isolated_dir, now_unix_s, redact_secrets,
    require_writable_gate, validate_endpoint_ssrf_safe, Sha256,
};
use crate::{MonolithError, Result};

pub const CHECKPOINT_STREAM_SCHEMA: &str = "augur.checkpoint-stream/1";
pub const PROACTIVE_OUTREACH_SCHEMA: &str = "augur.proactive-outreach/1";

const TELEMETRY_BOILERPLATE: &[&str] = &[
    "Cycle:",
    "Stage 3",
    "tick=",
    "criticality=",
    "drives=",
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
        if scrubbed.trim().starts_with('{') || scrubbed.contains("\":") {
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

#[derive(Debug, Clone)]
pub struct OutreachSignal {
    pub category: String, // e.g. "security", "host_health", "invariant_emergency", "checkin"
    pub priority: OutreachPriority,
    pub target_thread: String,
    pub summary: String,
    pub fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct OutreachPolicy {
    pub quiet_start_cst_hour: u8, // 23
    pub quiet_end_cst_hour: u8,   // 07
    pub min_cooldown_s: u64,
    pub burst_cap: usize,
    pub burst_window_s: u64,
    pub allow_paid_api: bool,
    pub dry_run: bool,
}

impl Default for OutreachPolicy {
    fn default() -> Self {
        Self {
            quiet_start_cst_hour: 23,
            quiet_end_cst_hour: 7,
            min_cooldown_s: 300,
            burst_cap: 3,
            burst_window_s: 600,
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

#[derive(Debug, Clone)]
pub struct OutreachDecision {
    pub schema: String,
    pub allowed: bool,
    pub reason: String,
    pub target_thread: String,
    pub priority: String,
    pub scrubbed_summary: String,
    pub cst_hour: u8,
    pub dry_run: bool,
}

pub struct ProactiveOutreachGovernor {
    policy: OutreachPolicy,
    last_sent_by_fp: BTreeMap<String, u64>,
    last_sent_by_cat: BTreeMap<String, u64>,
    recent_timestamps: Vec<u64>,
}

impl ProactiveOutreachGovernor {
    pub fn new(policy: OutreachPolicy) -> Self {
        Self {
            policy,
            last_sent_by_fp: BTreeMap::new(),
            last_sent_by_cat: BTreeMap::new(),
            recent_timestamps: Vec::new(),
        }
    }

    pub fn evaluate(&mut self, signal: &OutreachSignal, now_s: u64) -> Result<OutreachDecision> {
        let cst_hour = unix_s_to_cst_hour(now_s);
        let (scrubbed, _) = redact_secrets(&signal.summary);
        if scrubbed.trim().is_empty() {
            return Err(MonolithError::invalid_input("empty outreach summary"));
        }

        let urgent_bypass = signal.priority == OutreachPriority::Urgent
            && matches!(
                signal.category.as_str(),
                "security" | "host_health" | "invariant_emergency"
            );

        if is_quiet_hours_cst(now_s, self.policy.quiet_start_cst_hour, self.policy.quiet_end_cst_hour)
            && !urgent_bypass
        {
            return Ok(OutreachDecision {
                schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
                allowed: false,
                reason: "quiet_hours_cst".to_string(),
                target_thread: signal.target_thread.clone(),
                priority: signal.priority.as_str().to_string(),
                scrubbed_summary: scrubbed,
                cst_hour,
                dry_run: self.policy.dry_run,
            });
        }

        if let Some(&prev) = self.last_sent_by_fp.get(&signal.fingerprint) {
            if now_s.saturating_sub(prev) < self.policy.min_cooldown_s {
                return Ok(OutreachDecision {
                    schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
                    allowed: false,
                    reason: "duplicate_fingerprint_cooldown".to_string(),
                    target_thread: signal.target_thread.clone(),
                    priority: signal.priority.as_str().to_string(),
                    scrubbed_summary: scrubbed,
                    cst_hour,
                    dry_run: self.policy.dry_run,
                });
            }
        }

        if let Some(&prev) = self.last_sent_by_cat.get(&signal.category) {
            if now_s.saturating_sub(prev) < self.policy.min_cooldown_s {
                return Ok(OutreachDecision {
                    schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
                    allowed: false,
                    reason: "category_cooldown".to_string(),
                    target_thread: signal.target_thread.clone(),
                    priority: signal.priority.as_str().to_string(),
                    scrubbed_summary: scrubbed,
                    cst_hour,
                    dry_run: self.policy.dry_run,
                });
            }
        }

        let cutoff = now_s.saturating_sub(self.policy.burst_window_s);
        self.recent_timestamps.retain(|&ts| ts >= cutoff);
        if self.recent_timestamps.len() >= self.policy.burst_cap {
            return Ok(OutreachDecision {
                schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
                allowed: false,
                reason: "burst_cap_reached".to_string(),
                target_thread: signal.target_thread.clone(),
                priority: signal.priority.as_str().to_string(),
                scrubbed_summary: scrubbed,
                cst_hour,
                dry_run: self.policy.dry_run,
            });
        }

        self.last_sent_by_fp.insert(signal.fingerprint.clone(), now_s);
        self.last_sent_by_cat.insert(signal.category.clone(), now_s);
        self.recent_timestamps.push(now_s);

        Ok(OutreachDecision {
            schema: PROACTIVE_OUTREACH_SCHEMA.to_string(),
            allowed: true,
            reason: if urgent_bypass {
                "urgent_quiet_hours_bypass".to_string()
            } else {
                "dispatched".to_string()
            },
            target_thread: signal.target_thread.clone(),
            priority: signal.priority.as_str().to_string(),
            scrubbed_summary: scrubbed,
            cst_hour,
            dry_run: self.policy.dry_run,
        })
    }
}

pub struct OutreachDispatcher {
    endpoint_url: Option<String>,
    allow_paid_api: bool,
    dry_run: bool,
}

impl OutreachDispatcher {
    pub fn new(endpoint_url: Option<String>, allow_paid_api: bool, dry_run: bool) -> Result<Self> {
        if let Some(ref url) = endpoint_url {
            validate_endpoint_ssrf_safe(url, allow_paid_api)?;
        }
        Ok(Self {
            endpoint_url,
            allow_paid_api,
            dry_run,
        })
    }

    pub fn dispatch_to_plane1(
        &self,
        plane1_state_dir: &Path,
        decision: &OutreachDecision,
    ) -> Result<PathBufRecord> {
        let line = format!(
            "{{\"schema\":\"{}\",\"allowed\":{},\"reason\":\"{}\",\"target_thread\":\"{}\",\"priority\":\"{}\",\"summary\":\"{}\",\"cst_hour\":{},\"dry_run\":{},\"ts\":{},\"endpoint\":\"{}\",\"allow_paid_api\":{}}}",
            decision.schema,
            decision.allowed,
            escape_json_str(&decision.reason),
            escape_json_str(&decision.target_thread),
            escape_json_str(&decision.priority),
            escape_json_str(&decision.scrubbed_summary),
            decision.cst_hour,
            self.dry_run || decision.dry_run,
            now_unix_s(),
            escape_json_str(self.endpoint_url.as_deref().unwrap_or("dry-run://local")),
            self.allow_paid_api,
        );
        if self.dry_run || decision.dry_run || !decision.allowed {
            return Ok(PathBufRecord {
                persisted: false,
                payload: line,
                log_path: None,
            });
        }
        require_writable_gate("outreach.dispatch_to_plane1")?;
        let dir = ensure_isolated_dir(plane1_state_dir)?;
        let log_path = dir.join("outreach_dispatch.jsonl");
        append_line_nofollow_0600(&log_path, &line)?;
        Ok(PathBufRecord {
            persisted: true,
            payload: line,
            log_path: Some(log_path),
        })
    }
}

#[derive(Debug, Clone)]
pub struct PathBufRecord {
    pub persisted: bool,
    pub payload: String,
    pub log_path: Option<std::path::PathBuf>,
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
