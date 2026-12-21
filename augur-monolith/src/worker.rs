// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bridge::{built_prompt_to_json, format_agent_step_with_voice};
use crate::live_spine::{
    evaluate_heavy_query_offload, raw_turn_with_preview,
    cascade_controlled, finalize_controlled,
    persist_bound_turn, preflight_bound_turn, DurableInput,
    prepare_live_state_agent_context, prepare_live_state_cascade_prompt, verify_pass1b_bundle,
    TurnPreflightStatus, VerifiedSpineBundle, ENV_INFERENCE_SOCKET,
};
use crate::outreach::TurnCheckpointEmitter;
use crate::live_spine::Lane;
use std::time::{Duration, Instant};

use crate::sandbox::plan;
use crate::sandbox::{
    execute_tool_with_plan_diag, parse_agent_tool_call, resolve_sandbox_root,
    sanitize_code_tool_output_for_prompt, sandbox_test, ToolExecutionResult,
    DEFAULT_AGENT_MAX_STEPS, DEFAULT_SANDBOX_TEST_TIMEOUT_MS, HARD_CAP_AGENT_MAX_STEPS,
    MAX_TOOL_OUTPUT_CHARS,
};
use crate::security::{
    is_readonly_gated, now_unix_s, require_writable_gate, strict_json_parse, JsonValue, Sha256,
};
use crate::{MonolithError, Result, MAX_STARTUP_PROMPT_CHARS, SCHEMA_MONOLITH};

const HEARTBEAT: Duration = Duration::from_secs(25);
const AGENT_WALL: Duration = Duration::from_secs(1800);

// Poll on the inference thread. No timer thread, competing writer or queued
// heartbeat can outlive a turn. Check the client again after a write failure.
fn monitored<T>(
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
    notify: impl FnMut(u64),
    run: impl FnOnce(Option<&dyn Fn() -> bool>) -> T,
) -> T {
    monitor_with_clock(lane, resume, notify, run, Instant::now)
}

fn monitor_with_clock<T>(
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
    notify: impl FnMut(u64),
    run: impl FnOnce(Option<&dyn Fn() -> bool>) -> T,
    clock: impl Fn() -> Instant,
) -> T {
    let Lane::Agent(end) = lane else { return run(resume); };
    let start = clock();
    let next = std::cell::Cell::new(start + HEARTBEAT);
    let send = std::cell::RefCell::new(notify);
    let poll = || {
        let alive = || resume.is_none_or(|f| f());
        if !alive() { return false; }
        let now = clock();
        if now >= end { return false; }
        if now >= next.get() {
            next.set(now + HEARTBEAT);
            send.borrow_mut()(now.duration_since(start).as_secs());
            return alive();
        }
        true
    };
    run(Some(&poll))
}

#[test]
fn foreground_cadence() {
    use std::cell::Cell;
    let base = Instant::now();
    assert_eq!(AGENT_WALL.as_secs(), 1800);
    let secs = Cell::new(0);
    let live = Cell::new(true);
    let events = std::cell::RefCell::new(Vec::new());
    let observe = |s| events.borrow_mut().push(s);
    let clock = || base + Duration::from_secs(secs.get());
    monitor_with_clock(Lane::Agent(base + AGENT_WALL), Some(&|| live.get()), observe, |f| {
        let poll = f.unwrap();
        for t in [0, 24, 25, 26, 49, 50, 151, 151] {
            secs.set(t);
            assert!(poll());
        }
        live.set(false);
        secs.set(177);
        assert!(!poll());
        live.set(true);
        secs.set(1800);
        assert!(!poll());
    }, clock);
    for lane in [Lane::Idle, Lane::Standard] {
        monitor_with_clock(lane, None, observe, |f| assert!(f.is_none()), clock);
    }
    assert_eq!(*events.borrow(), vec![25,50,151]);
    let calls=Cell::new(0);
    monitor_with_clock(Lane::Agent(base + AGENT_WALL), Some(&|| live.get()), |_| live.set(false), |f| {
        assert!(!f.unwrap()());
    }, || {
        calls.set(calls.get()+1);
        base + Duration::from_secs(calls.get()*25)
    });
}

#[derive(Debug, Clone, Default)]
pub struct WorkerConfig {
    pub state_dir: Option<PathBuf>,
    pub snapshot_dir: Option<PathBuf>,
    pub spine_dir: Option<PathBuf>,
    pub sandbox_dir: Option<PathBuf>,
    pub max_steps: Option<usize>,
    pub persist: bool,
    pub check_only: bool,
    pub stream_events: bool,
    pub inference_socket: Option<PathBuf>,
}

fn validate_max_steps_val(n: usize) -> Result<usize> {
    if !(1..=HARD_CAP_AGENT_MAX_STEPS).contains(&n) {
        return Err(MonolithError::policy_blocked(format!(
            "invalid max_steps={n} (must be 1..={HARD_CAP_AGENT_MAX_STEPS})"
        )));
    }
    Ok(n)
}

pub fn parse_worker_args(args: &[String]) -> Result<WorkerConfig> {
    let mut cfg = WorkerConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" => {
                i += 1;
                if i >= args.len() {
                    return Err(MonolithError::invalid_input("missing --state-dir value"));
                }
                cfg.state_dir = Some(PathBuf::from(&args[i]));
            }
            "--snapshot-dir" => {
                i += 1;
                if i >= args.len() {
                    return Err(MonolithError::invalid_input("missing --snapshot-dir value"));
                }
                cfg.snapshot_dir = Some(PathBuf::from(&args[i]));
            }
            "--spine-dir" => {
                i += 1;
                if i >= args.len() {
                    return Err(MonolithError::invalid_input("missing --spine-dir value"));
                }
                cfg.spine_dir = Some(PathBuf::from(&args[i]));
            }
            "--persist" => cfg.persist = true,
            "--check" => cfg.check_only = true,
            "--stream-events" => cfg.stream_events = true,
            "--inference-socket" => {
                i += 1;
                if i >= args.len() {
                    return Err(MonolithError::invalid_input("missing --inference-socket value"));
                }
                cfg.inference_socket = Some(PathBuf::from(&args[i]));
            }
            "--sandbox-dir" => {
                i += 1;
                if i >= args.len() {
                    return Err(MonolithError::policy_blocked("missing --sandbox-dir value"));
                }
                cfg.sandbox_dir = Some(PathBuf::from(&args[i]));
            }
            "--max-steps" => {
                i += 1;
                if i >= args.len() {
                    return Err(MonolithError::policy_blocked("missing --max-steps value"));
                }
                let parsed = args[i].trim().parse::<usize>().map_err(|_| {
                    MonolithError::policy_blocked(format!("invalid --max-steps integer: {}", args[i]))
                })?;
                cfg.max_steps = Some(validate_max_steps_val(parsed)?);
            }
            other => {
                return Err(MonolithError::invalid_input(format!(
                    "unknown worker flag: {other}"
                )));
            }
        }
        i += 1;
    }
    Ok(cfg)
}

pub(crate) fn thread_key(obj: &std::collections::BTreeMap<String, JsonValue>) -> &str {
    obj
        .get("thread_id")
        .or_else(|| obj.get("threadId"))
        .or_else(|| obj.get("session_id"))
        .or_else(|| obj.get("sessionId"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
}

// A question mark alone must not turn a polite execution request into a status check.
fn plan_check_in(prompt: &str) -> bool {
    let lower = prompt.trim().to_ascii_lowercase();
    let mut status = false;
    for clause in lower.split(['.', '!', '?', ';', ',', '\n']) {
        let words: Vec<_> = clause
            .split(|c: char| !c.is_alphabetic())
            .filter(|s| !s.is_empty())
            .skip_while(|s| matches!(*s, "hey" | "hi" | "augur" | "please" | "okay"))
            .collect();
        let mut request = words.as_slice();
        if let ["can" | "could" | "would" | "will", "you" | "ya" | "yah", rest @ ..] = request {
            request = rest;
        }
        while let ["please" | "just" | "go" | "ahead" | "and", rest @ ..] = request {
            request = rest;
        }
        match request {
            ["do", "you" | "ya" | "yah", ..] => {}
            ["keep" | "continue" | "resume" | "finish" | "run" | "do" | "start" | "execute"
            | "build" | "fix" | "write" | "test" | "complete" | "implement" | "make", ..] => {
                return false
            }
            ["status" | "progress", ..]
            | ["any", "update" | "updates" | "progress" | "news", ..]
            | ["how", "are", "things" | "you", ..]
            | ["where", "are", "we", ..] => status = true,
            ["how", ..]
                if words
                    .iter()
                    .any(|w| matches!(*w, "going" | "doing" | "making" | "coming")) =>
            {
                status = true
            }
            ["what", ..]
                if words
                    .iter()
                    .any(|w| matches!(*w, "doing" | "working" | "status" | "progress")) =>
            {
                status = true
            }
            _ => {}
        }
    }
    status || lower.ends_with('?')
}

// Only parsed prose reaches this helper. Apply the same identity and voice guards
// as normal completion without spending another inference at the nudge limit.
fn plan_voice(raw: &str, at_limit: bool) -> Option<String> {
    if crate::bridge::detect_output_identity_or_ip_leak(raw).is_some() {
        return None;
    }
    let natural = crate::bridge::natural_prose(raw)?;
    let text = crate::security::redact_secrets(natural.trim()).0;
    let minimum = if at_limit { 2 } else { 1 };
    let words = text
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphabetic));
    if text.starts_with(['{', '[', '<'])
        || text.starts_with("~~~")
        || text.starts_with("```")
        || (text.contains('{') && text.contains("\"tool\""))
        || text.contains("\"tool_call\"")
        || words.take(minimum).count() < minimum
    {
        return None;
    }
    Some(text)
}

#[derive(Default)]
pub(crate) struct TurnControl<'a> {
    pub resume: Option<&'a dyn Fn() -> bool>,
    pub commit: Option<&'a Mutex<()>>,
    pub background: bool,
}

impl TurnControl<'_> {
    fn lock(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        self.commit.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

#[derive(Default)]
pub(crate) struct TurnSignals {
    pub canvas_sha256: Option<String>,
    pub success: u32,
    pub failed: u32,
    pub explored: bool,
    pub reflected: bool,
    pub social: bool,
    pub last_error: bool,
    pub recovered: bool,
}

#[path = "agent.rs"]
mod agent;

#[path = "reflex_wire.rs"]
mod reflex_wire;
pub use reflex_wire::reflex_distill;

#[derive(Default)]
struct Inbox {
    pending: Vec<String>,
    bytes: usize,
    count: usize,
    closed: bool,
}

// The same lock orders admission, prompt snapshots and the final close.
// Never hold it while writing events, formatting prompts or running tools.
#[derive(Default)]
struct Steering(Mutex<BTreeMap<String, Inbox>>);

struct ActiveTurn<'a> {
    registry: &'a Steering,
    id: &'a str,
}

impl Drop for ActiveTurn<'_> {
    fn drop(&mut self) {
        self.registry.lock().remove(self.id);
    }
}

impl Steering {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Inbox>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn register<'a>(&'a self, id: &'a str) -> Option<ActiveTurn<'a>> {
        let mut registry = self.lock();
        let std::collections::btree_map::Entry::Vacant(slot) = registry.entry(id.into()) else {
            return None;
        };
        slot.insert(Inbox::default());
        Some(ActiveTurn { registry: self, id })
    }

    fn enqueue(&self, rpc: &str, params: Option<&JsonValue>) -> String {
        let field = |key| params?.get(key)?.as_str();
        let invalid = || rpc_error(rpc, -32602, "invalid steering request");
        let (Some(id), Some(text)) = (field("turnId"), field("text")) else {
            return invalid();
        };
        if id.trim().is_empty()
            || id.chars().any(char::is_control)
            || text.len() > 64 * 1024
            || text.trim().is_empty()
            || text.chars().any(char::is_control)
            || blocked_route(text)
        {
            return invalid();
        }
        let completing = || rpc_ok(rpc, r#"{"accepted":false,"reason":"turn_completing"}"#);
        let mut turns = self.lock();
        let Some(inbox) = turns.get_mut(id) else {
            return if turns.is_empty() {
                completing()
            } else {
                invalid()
            };
        };
        if inbox.closed {
            return completing();
        }
        if inbox.count >= 32 || inbox.bytes + text.len() > 192 * 1024 {
            return rpc_error(rpc, -32602, "turn steering budget exhausted");
        }
        inbox.count += 1;
        inbox.bytes += text.len();
        inbox.pending.push(text.to_owned());
        drop(turns);
        rpc_ok(
            rpc,
            &format!(
                r#"{{"accepted":true,"queued":true,"turnId":"{}"}}"#,
                esc(id)
            ),
        )
    }
}

// Apply the worker's route policy to arbitrary prose, including long UTF-8
// tokens. Identifier validation alone would reject ordinary spaces and code.
fn blocked_route(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    crate::security::contains_banned_route_hash(&lower)
        || [
            concat!("ver", "tex"),
            "aiplatform.googleapis.com",
            concat!("open", "router"),
            "api.openai.com",
            "api.anthropic.com",
            "generativelanguage.googleapis.com",
            concat!("open", "ai/"),
            concat!("anthr", "opic/"),
        ]
        .iter()
        .any(|marker| lower.contains(marker))
}

impl ActiveTurn<'_> {
    fn take(&self, last: bool) -> Vec<String> {
        let mut turns = self.registry.lock();
        let inbox = turns.get_mut(self.id).expect("registered turn");
        inbox.closed |= last;
        std::mem::take(&mut inbox.pending)
    }

    // A reply racing an accepted message must use another available step.
    // Hard stops (loop guards, blocked plan) retain their original semantics.
    fn finish(&self, can_continue: bool) -> (bool, usize) {
        let mut turns = self.registry.lock();
        let inbox = turns.get_mut(self.id).expect("registered turn");
        let pending = inbox.pending.len();
        inbox.closed = pending == 0 || !can_continue;
        (inbox.closed, pending)
    }
}

// Keep full messages in the turn. Render a fair FIFO excerpt of each in the
// existing user slot, never in the cached system prefix or tool observations.
fn guided_prompt(original: &str, protected: &str, notes: &[String]) -> (String, bool) {
    let clean_request =
        crate::security::redact_secrets(original.strip_prefix(protected).unwrap_or(original)).0;
    let request = clean_request.trim();
    let mut prompt = protected.to_owned();
    if !protected.is_empty() {
        prompt.push(' ');
    }
    let mut clipped = false;
    let excerpt = |s: &str, limit: usize, clipped: &mut bool| {
        if s.chars().count() <= limit {
            return s.to_owned();
        }
        *clipped = true;
        let head: String = s.chars().take((limit - 3) / 2).collect();
        let tail: String = s.chars().rev().take((limit - 3).div_ceil(2)).collect();
        format!("{head}...{}", tail.chars().rev().collect::<String>())
    };
    let budget = 1024usize.saturating_sub(prompt.chars().count() + 24);
    // Reserve at least five characters and a separator per update, even
    // when escaping makes a one-character note longer than the original.
    let requested: usize = notes.iter().map(|n| n.chars().count().max(5) + 3).sum();
    let primary = budget
        .saturating_sub(requested)
        .max(200)
        .min(request.chars().count());
    prompt.push_str(&excerpt(request, primary, &mut clipped));
    prompt.push_str(" User follow-ups:");
    let mut left = budget - primary;
    for (i, note) in notes.iter().enumerate() {
        let clean = crate::security::redact_secrets(note)
            .0
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        let cap = left / (notes.len() - i) - 3;
        let part = excerpt(clean.trim(), cap, &mut clipped);
        left -= part.chars().count() + 3;
        prompt.push_str(" | ");
        prompt.push_str(&part);
    }
    (prompt, clipped)
}

#[cfg(test)]
mod steering_tests {
    use super::*;
    fn push(s: &Steering, id: &str, text: &str) -> String {
        let p = JsonValue::Object(BTreeMap::from([
            ("turnId".into(), JsonValue::Str(id.into())),
            ("text".into(), JsonValue::Str(text.into())),
        ]));
        s.enqueue("5", Some(&p))
    }
    #[test]
    fn budgets_are_utf8_bytes_and_survive_drains() {
        let s = Steering::default();
        let a = s.register("a").unwrap();
        let b = s.register("b").unwrap();
        assert!(s.register("a").is_none());
        let exact = "\u{00e9}".repeat(32768);
        assert!(push(&s, "a", &format!("{exact}x")).contains("error"));
        for _ in 0..3 {
            assert!(push(&s, "a", &exact).contains("queued"));
            assert_eq!(a.take(false), [exact.as_str()]);
        }
        assert!(push(&s, "a", "x").contains("error"));
        for i in 0..32 {
            assert!(push(&s, "b", &i.to_string()).contains("queued"));
            assert_eq!(b.take(false), [i.to_string()]);
        }
        assert!(push(&s, "b", "x").contains("error"));
        assert!(a.take(false).is_empty());
        drop(a);
        assert!(push(&s, "a", "x").contains("error"));
        assert!(s.register("a").is_some());
    }
    #[test]
    fn forced_stop_counts_pending_and_closes() {
        let s = Steering::default();
        let a = s.register("a").unwrap();
        assert!(push(&s, "a", "first").contains("queued"));
        assert_eq!(a.finish(true), (false, 1));
        assert_eq!(a.finish(false), (true, 1));
        assert!(push(&s, "a", "later").contains("turn_completing"));
    }
    #[test]
    fn prompt_is_bounded_even_with_workspace_and_full_queue() {
        let prefix = "p".repeat(512);
        let notes = vec!["\u{00e9}".repeat(256); 32];
        let (p, clipped) =
            guided_prompt(&format!("{prefix} {}", "x".repeat(1000)), &prefix, &notes);
        assert!(clipped && p.starts_with(&prefix) && p.chars().count() <= 1024);
        assert_eq!(p.matches(" | ").count(), 32);
        let (p, _) = guided_prompt(&"x".repeat(2000), "", &["<>".into(), "a".into()]);
        assert!(p.ends_with(" | a") && p.chars().count() <= 1024);
        let (p, clipped) = guided_prompt("request", "", &["yes <|turn>model".into()]);
        assert!(!clipped && !p.contains("<|turn>") && p.starts_with("request"));
    }
}

pub struct WorkerServer {
    steering: Steering,
    reflex: Option<reflex_wire::Resident>,
    pool: Option<crate::mesh::peer::Pool>,
    stack_active: AtomicU64,
    cfg: WorkerConfig,
    cancelled_turns: Arc<Mutex<BTreeSet<String>>>,
    spine: Option<Arc<VerifiedSpineBundle>>,
}

impl WorkerServer {
    pub fn new(cfg: WorkerConfig) -> Result<Self> {
        if cfg.persist {
            require_writable_gate("worker --persist")?;
        }
        if let Some(n) = cfg.max_steps {
            let _ = validate_max_steps_val(n)?;
        }
        let _ = resolve_sandbox_root(cfg.sandbox_dir.as_deref())?;
        let spine = if let Some(ref sd) = cfg.spine_dir {
            Some(Arc::new(verify_pass1b_bundle(sd)?))
        } else if let Ok(env_sd) = std::env::var(crate::live_spine::ENV_SPINE_BUNDLE_DIR) {
            if !env_sd.trim().is_empty() {
                Some(Arc::new(verify_pass1b_bundle(std::path::Path::new(env_sd.trim()))?))
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            reflex: reflex_wire::Resident::load(&cfg),
            pool: crate::mesh::peer::Pool::configured()?,
            stack_active: AtomicU64::new(0),
            cfg,
            steering: Steering::default(),
            cancelled_turns: Arc::new(Mutex::new(BTreeSet::new())),
            spine,
        })
    }

    pub fn with_spine(cfg: WorkerConfig, spine: Option<Arc<VerifiedSpineBundle>>) -> Result<Self> {
        if cfg.persist {
            require_writable_gate("worker --persist")?;
        }
        if let Some(n) = cfg.max_steps {
            let _ = validate_max_steps_val(n)?;
        }
        let _ = resolve_sandbox_root(cfg.sandbox_dir.as_deref())?;
        Ok(Self {
            reflex: reflex_wire::Resident::load(&cfg),
            pool: crate::mesh::peer::Pool::configured()?,
            stack_active: AtomicU64::new(0),
            cfg,
            steering: Steering::default(),
            cancelled_turns: Arc::new(Mutex::new(BTreeSet::new())),
            spine,
        })
    }

    pub fn run_check(&self) -> Result<String> {
        let sandbox_ok = resolve_sandbox_root(self.cfg.sandbox_dir.as_deref())?.is_some();
        let max_steps = self.cfg.max_steps.unwrap_or(DEFAULT_AGENT_MAX_STEPS);
        let spine_run = self
            .spine
            .as_ref()
            .map(|s| s.run_id.as_str())
            .unwrap_or("");
        Ok(format!(
            "{{\"ok\":true,\"schema\":\"{}\",\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0,\"readonly_gated\":{},\"persist\":{},\"stream_events\":{},\"sandbox_configured\":{},\"max_steps\":{},\"spine_verified\":{},\"spine_run_id\":\"{}\"}}",
            SCHEMA_MONOLITH,
            is_readonly_gated(),
            self.cfg.persist,
            self.cfg.stream_events,
            sandbox_ok,
            max_steps,
            self.spine.is_some(),
            esc(spine_run)
        ))
    }

    /// Process one JSON-RPC 2.0 line and return zero or more NDJSON output lines.
    pub fn handle_rpc_line(&self, line: &str) -> Vec<String> {
        let mut out = Vec::new();
        self.handle_rpc_line_streaming(line, &mut |ev| out.push(ev));
        out
    }

    /// Process one JSON-RPC 2.0 line, invoking `on_line` immediately as live SSE deltas/events arrive.
    pub fn handle_rpc_line_streaming(&self, line: &str, on_line: &mut dyn FnMut(String)) {
        self.handle_observed_rpc(line, on_line, &|_| Ok(()))
    }

    pub(crate) fn handle_observed_rpc(&self, line: &str, on_line: &mut dyn FnMut(String),
        complete: &dyn Fn(&TurnSignals) -> Result<()>) {
        self.handle_interruptible_rpc(line, on_line, complete, TurnControl::default())
    }

    pub(crate) fn handle_interruptible_rpc(
        &self,
        line: &str,
        on_line: &mut dyn FnMut(String),
        complete: &dyn Fn(&TurnSignals) -> Result<()>,
        control: TurnControl<'_>,
    ) {
        self.dispatch(line, on_line, complete, control, None)
    }

    fn dispatch(
        &self, line: &str, on_line: &mut dyn FnMut(String),
        complete: &dyn Fn(&TurnSignals) -> Result<()>, control: TurnControl<'_>,
        started: Option<std::sync::mpsc::Sender<()>>,
    ) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        let parsed = match strict_json_parse(trimmed) {
            Ok(v) => v,
            Err(e) => {
                on_line(rpc_error("null", -32700, &format!("parse error: {e}")));
                return;
            }
        };
        let obj = match parsed.as_obj() {
            Some(o) => o,
            None => {
                on_line(rpc_error("null", -32600, "request must be a JSON object"));
                return;
            }
        };
        let id_raw = match obj.get("id") {
            Some(JsonValue::Int(n)) => n.to_string(),
            Some(JsonValue::Float(f)) => f.to_string(),
            Some(JsonValue::Str(s)) => format!("\"{}\"", esc(s)),
            _ => "null".to_string(),
        };
        let method = match obj.get("method").and_then(|v| v.as_str()) {
            Some(m) => m,
            None => {
                on_line(rpc_error(&id_raw, -32600, "missing method"));
                return;
            }
        };
        let params = obj.get("params");

        match method {
            "ping" => on_line(rpc_ok(
                &id_raw,
                "{\"ok\":true,\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0}",
            )),
            "initialize" => on_line(rpc_ok(
                &id_raw,
                "{\"protocolVersion\":1,\"serverInfo\":{\"name\":\"augur-monolith\",\"version\":\"0.1.0\",\"runtime\":\"rust-monolith\"}}",
            )),
            "model/list" => on_line(rpc_ok(
                &id_raw,
                "{\"models\":[{\"id\":\"augur-sovereign-q4\",\"provider\":\"augur-monolith\",\"local\":true,\"paid_api\":false}]}",
            )),
            "turn/cancel" => {
                let turn_id = params
                    .and_then(|p| p.as_obj())
                    .and_then(|o| o.get("turn_id").or_else(|| o.get("turnId")))
                    .and_then(|v| v.as_str())
                    .unwrap_or("default")
                    .to_string();
                if let Ok(mut set) = self.cancelled_turns.lock() {
                    set.insert(turn_id.clone());
                }
                on_line(rpc_ok(
                    &id_raw,
                    &format!("{{\"cancelled\":true,\"turn_id\":\"{}\"}}", esc(&turn_id)),
                ));
            }
            "task/stack" => self.stack(&id_raw, params, on_line),
            "turn/steer" => on_line(self.steering.enqueue(&id_raw, params)),
            "turn/run" => self.handle_turn_run_streaming(&id_raw, params, on_line, control, complete, started),
            other => on_line(rpc_error(
                &id_raw,
                -32601,
                &format!("method not found: {other}"),
            )),
        }
    }

    pub(crate) fn idle_batch(&self, thread: &str, resume: &dyn Fn() -> bool) -> Option<usize> {
        if self.cfg.sandbox_dir.is_none() || self.cfg.state_dir.is_none() || is_readonly_gated() {
            return None;
        }
        let params = JsonValue::Object(std::collections::BTreeMap::from([
            ("thread_id".into(), JsonValue::Str(thread.into())),
            (
                "prompt".into(),
                JsonValue::Str("Continue the saved plan. Work within this sandbox only.".into()),
            ),
            ("stream_events".into(), JsonValue::Bool(false)),
            (
                "max_steps".into(),
                JsonValue::Int(self.cfg.max_steps.unwrap_or(3).min(3) as i64),
            ),
        ]));
        let mut steps = None;
        self.handle_turn_run_streaming(
            "1",
            Some(&params),
            &mut |line| {
                if let Ok(v) = strict_json_parse(&line) {
                    steps = v
                        .get("result")
                        .and_then(|r| r.get("agent_steps"))
                        .and_then(JsonValue::as_i64)
                        .map(|v| v as usize);
                }
            },
            TurnControl { resume: Some(resume), background: true, commit: None },
            &|_| Ok(()),
            None,
        );
        steps
    }

    fn handle_turn_run_streaming(
        &self,
        id_raw: &str,
        params: Option<&JsonValue>,
        on_line: &mut dyn FnMut(String),
        control: TurnControl<'_>,
        complete: &dyn Fn(&TurnSignals) -> Result<()>,
        started: Option<std::sync::mpsc::Sender<()>>,
    ) {
        let interrupted = || control.resume.is_some_and(|resume| !resume());
        if interrupted() {
            return;
        }
        let mut signals = TurnSignals::default();
        let obj = match params.and_then(|p| p.as_obj()) {
            Some(o) => o,
            None => {
                on_line(rpc_error(id_raw, -32602, "params must be object"));
                return;
            }
        };

        let map_err_code = |e: &MonolithError| -> i32 {
            match e.exit_code {
                64 => -32064,
                65 => -32065,
                69 => -32069,
                _ => -32000,
            }
        };

        if obj.contains_key("sandbox_dir") || obj.contains_key("sandboxDir") {
            on_line(rpc_error(
                id_raw,
                -32065,
                "turn/run cannot override --sandbox-dir / AUGUR_SANDBOX_DIR",
            ));
            return;
        }
        let sandbox_root = match resolve_sandbox_root(self.cfg.sandbox_dir.as_deref()) {
            Ok(r) => r,
            Err(e) => {
                on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                return;
            }
        };
        let rpc_max_steps_opt = match obj.get("max_steps").or_else(|| obj.get("maxSteps")) {
            Some(JsonValue::Int(n)) => {
                if *n < 1 || *n > HARD_CAP_AGENT_MAX_STEPS as i64 {
                    on_line(rpc_error(
                        id_raw,
                        -32065,
                        &format!("invalid max_steps={n} (must be 1..={HARD_CAP_AGENT_MAX_STEPS})"),
                    ));
                    return;
                }
                Some(*n as usize)
            }
            Some(_) => {
                on_line(rpc_error(
                    id_raw,
                    -32065,
                    &format!("invalid non-integer max_steps (must be 1..={HARD_CAP_AGENT_MAX_STEPS})"),
                ));
                return;
            }
            None => None,
        };
        let max_steps = rpc_max_steps_opt
            .or(self.cfg.max_steps)
            .unwrap_or(DEFAULT_AGENT_MAX_STEPS);
        if let Err(e) = validate_max_steps_val(max_steps) {
            on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
            return;
        }
        let agent_mode_active =
            sandbox_root.is_some() || rpc_max_steps_opt.is_some() || self.cfg.max_steps.is_some();

        let persist_req = obj
            .get("persist")
            .and_then(|v| v.as_bool())
            .unwrap_or(self.cfg.persist);
        if persist_req && is_readonly_gated() {
            on_line(rpc_error(
                id_raw,
                -32064,
                "refused write/persist while AUG_READONLY_GATE is active (exit 64)",
            ));
            return;
        }

        let thread_id = thread_key(obj).to_owned();
        let prompt_preview = obj
            .get("prompt")
            .or_else(|| obj.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        static OMITTED_TURN_SEQ: AtomicU64 = AtomicU64::new(1);
        let turn_id = obj
            .get("turn_id")
            .or_else(|| obj.get("turnId"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                let seq = OMITTED_TURN_SEQ.fetch_add(1, Ordering::Relaxed);
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let h = Sha256::digest_hex(format!("{thread_id}:{prompt_preview}").as_bytes());
                format!("turn_{}_{}_{}_{}", std::process::id(), nanos, seq, &h[..8])
            });

        if let Ok(set) = self.cancelled_turns.lock() {
            if set.contains(&turn_id) {
                on_line(rpc_error(id_raw, -32010, "turn cancelled"));
                return;
            }
        }

        let prompt_text = obj
            .get("prompt")
            .or_else(|| obj.get("text"))
            .and_then(|v| v.as_str())
            .unwrap_or("Hello Augur");
        // Record only event classes, never raw conversation or tool output.
        for word in prompt_text.split(|c: char| !c.is_alphabetic()) {
            match word.to_ascii_lowercase().as_str() {
                "hello" | "hi" | "thanks" | "thank" | "appreciate" | "team" | "together"
                | "love" | "glad" | "welcome" | "hey" | "collaborate" | "collaboration" => signals.social = true,
                "reflect" | "reflection" | "remember" | "feel" => signals.reflected = true,
                "learn" | "learned" | "discover" | "explore" => signals.explored = true,
                _ => {}
            }
        }
        let _visual = match crate::sandbox::minds_eye::scope(obj) {
            Ok(scope) => scope,
            Err(_) => { on_line(rpc_error(id_raw,-32065,"invalid image")); return; }
        };
        let workspace = match obj.get("workspace").map(|v| {
            v.as_obj().and_then(|m| crate::sandbox::minds_eye::simulate(m).ok())
        }) {
            None => None,
            Some(Some(frame)) => Some(frame),
            Some(None) => { on_line(rpc_error(id_raw,-32065,"invalid workspace")); return; }
        };
        let image_ack = if obj.contains_key("image_rgb") { r#","image_processed":true"# } else { "" };
        // Preserve the full turn identity for replay, independently of display budgets.
        let mut checks = Vec::new();
        if let Some(frame) = &workspace {
            checks.push(format!("Spatial checks {}", frame.checks.to_json_string()));
        }
        if let Some(encoded) = obj.get("image_rgb").and_then(JsonValue::as_str) {
            checks.push(format!("Image digest {}", Sha256::digest_hex(encoded.as_bytes())));
        }
        // JsonValue serializes nested BTreeMap keys in order and preserves array order.
        // Equal spatial checks need not describe the same input scene.
        let workspace_digest = obj.get("workspace").filter(|_| persist_req)
            .map(|input| Sha256::digest_hex(input.to_json_string().as_bytes()));
        let mut durable_prompt = prompt_text.to_owned();
        for check in &checks {
            durable_prompt.push('\n');
            durable_prompt.push_str(check);
        }
        let durable_input = DurableInput {
            prompt: &durable_prompt,
            workspace_sha256: workspace_digest.as_deref(),
        };
        // The bridge reserves the beginning of the final user message.
        let protected = checks.join(" ");
        if protected.chars().count() > 512 {
            on_line(rpc_error(id_raw, -32065, "workspace checks exceed budget"));
            return;
        }
        let display;
        let prompt_text = if protected.is_empty() {
            prompt_text
        } else {
            display = format!("{protected}\n{prompt_text}");
            &display
        };
        signals.canvas_sha256 = workspace.as_ref().and_then(|v| v.pixels.as_ref())
            .map(|px| Sha256::digest_hex(px));
        let model = obj.get("model").and_then(|v| v.as_str());
        let reasoning_level = obj
            .get("reasoningLevel")
            .or_else(|| obj.get("reasoning_level"))
            .and_then(|v| v.as_str())
            .unwrap_or("medium");
        let force_heavy = obj
            .get("heavy")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let stream_events = obj
            .get("stream_events")
            .and_then(|v| v.as_bool())
            .unwrap_or(self.cfg.stream_events);

        let rpc_docset = obj
            .get("docset_path")
            .or_else(|| obj.get("docsetPath"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let env_sock = std::env::var(ENV_INFERENCE_SOCKET)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let effective_sock = self
            .cfg
            .inference_socket
            .as_deref()
            .or(env_sock.as_deref());

        let preflight = if persist_req {
            match preflight_bound_turn(
                self.cfg.state_dir.as_deref(),
                &thread_id,
                &turn_id,
                durable_input,
            ) {
                Ok(status) => status,
                Err(e) => {
                    let rpc_code = match e.exit_code {
                        64 => -32064,
                        65 => -32065,
                        69 => -32069,
                        _ => -32000,
                    };
                    on_line(rpc_error(id_raw, rpc_code, &e.to_string()));
                    return;
                }
            }
        } else {
            TurnPreflightStatus::New {}
        };

        let started = started.filter(|_| agent_mode_active && max_steps > 1);
        let mut stop_reason = "completed";
        let mut ready = false;
        let mut router = None;
        let mut streamed_deltas = false;
        let mut last_streamed_text = String::new();
        let mut tool_history: Vec<(String, String, String)> = Vec::new();
        // A hit rejoins the existing commit, checkpoint, event and delta path.
        let hit = self.reflex.as_ref()
            .filter(|_| !control.background && matches!(preflight, TurnPreflightStatus::New {}))
            .and_then(|r| r.route(obj, prompt_text, &thread_id, self.spine.is_some()));
        // Non-persistent reflexes have no turn writes. Publish the guarded answer
        // before refreshing the daemon's progression and endocrine snapshots.
        let post_reply = hit.is_some() && !persist_req && control.commit.is_some();
        let (built, mut reply, offload, backend_used, steps_taken) = match (&preflight, hit) {
            (TurnPreflightStatus::New {}, Some((answer, offload))) => {
                if interrupted() { return; }
                if stream_events {
                    let mut emitter = TurnCheckpointEmitter::new(&turn_id, 0, 4);
                    if let Ok(Some(cp)) = emitter.emit("Verified local response", now_unix_s()) {
                        on_line(cp.to_ndjson_event());
                    }
                }
                let empty = crate::bridge::BuiltPrompt {
                    messages: vec![], total_chars: 0, recalled_limit: 0, offline_fallback: false,
                    kv_prefix_sha256: Sha256::digest_hex(b""),
                };
                (empty, answer, offload, "liquid-reflex-system1".to_owned(), 0usize)
            }
            (TurnPreflightStatus::AlreadyCommitted { reply: cached_reply }, _) => {
                if stream_events {
                    let mut emitter = TurnCheckpointEmitter::new(&turn_id, 0, 4);
                    if let Ok(Some(cp)) =
                        emitter.emit("Building sovereign context prefix", now_unix_s())
                    {
                        on_line(cp.to_ndjson_event());
                    }
                }
                let cascade_res = match prepare_live_state_cascade_prompt(
                    rpc_docset.as_deref(),
                    self.cfg.state_dir.as_deref(),
                    &thread_id,
                    prompt_text,
                ) {
                    Ok(res) => res,
                    Err(e) => {
                        on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                        return;
                    }
                };
                let offload =
                    match evaluate_heavy_query_offload(prompt_text, reasoning_level, force_heavy) {
                        Ok(o) => o,
                        Err(e) => {
                            on_line(rpc_error(id_raw, -32065, &e.to_string()));
                            return;
                        }
                    };
                (
                    cascade_res.built,
                    cached_reply.clone(),
                    offload,
                    "durable-idempotent-cache".to_string(),
                    1usize,
                )
            }
            (status @ (TurnPreflightStatus::New {} | TurnPreflightStatus::PartialMatch), _)
                if !agent_mode_active =>
            {
                if stream_events {
                    let mut emitter = TurnCheckpointEmitter::new(&turn_id, 0, 4);
                    if let Ok(Some(cp)) =
                        emitter.emit("Building sovereign context prefix", now_unix_s())
                    {
                        on_line(cp.to_ndjson_event());
                    }
                }
                let hold_live_deltas = matches!(status, TurnPreflightStatus::PartialMatch);
                let mut emit_delta = |delta: &str, full_text: &str, is_replace: bool| {
                    streamed_deltas = true;
                    last_streamed_text = full_text.to_string();
                    let rep_field = if is_replace { ",\"replace\":true" } else { "" };
                    on_line(format!(
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/delta\",\"params\":{{\"turn_id\":\"{}\",\"delta\":\"{}\",\"text\":\"{}\"{image_ack}{}}}}}",
                        esc(&turn_id),
                        esc(delta),
                        esc(full_text),
                        rep_field
                    ));
                };
                let (cascade_res, outcome) = match cascade_controlled(
                    control.resume,
                    self.spine.as_deref(),
                    prompt_text,
                    rpc_docset.as_deref(),
                    self.cfg.state_dir.as_deref(),
                    &thread_id,
                    model,
                    reasoning_level,
                    force_heavy,
                    effective_sock,
                    stream_events && !hold_live_deltas,
                    &mut emit_delta,
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                        return;
                    }
                };
                router = outcome.router.to_json_value();
                (
                    cascade_res.built,
                    outcome.reply,
                    outcome.offload,
                    outcome.backend_used,
                    1usize,
                )
            }
            (TurnPreflightStatus::New {} | TurnPreflightStatus::PartialMatch, _) => {
                let steering = if control.background || max_steps == 1 {
                    None
                } else if let Some(active) = self.steering.register(&turn_id) {
                    Some(active)
                } else {
                    on_line(rpc_error(id_raw, -32602, "turn id already active"));
                    return;
                };
                drop(started);
                let mut notes = Vec::new();
                let mut agent_ctx = match prepare_live_state_agent_context(
                    rpc_docset.as_deref(),
                    self.cfg.state_dir.as_deref(),
                    &thread_id,
                    prompt_text,
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                        return;
                    }
                };
                let expected_kv_sha = agent_ctx.initial_cascade.built.kv_prefix_sha256.clone();
                let expected_prefix0 = agent_ctx
                    .initial_cascade
                    .built
                    .messages
                    .first()
                    .map(|(_, c)| c.clone())
                    .unwrap_or_default();
                let state = self.cfg.state_dir.as_deref();
                let mut task = match plan::load(state, &thread_id) {
                    Ok(v) => v,
                    Err(e) => {
                        on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                        return;
                    }
                };
                let background = control.background;
                let saved_check_in = !background
                    && task.as_ref().is_some_and(plan::active)
                    && plan_check_in(prompt_preview);
                let idle = control.resume.filter(|_| background);
                if background
                    && !task.as_ref().is_some_and(|v| {
                        plan::active(v)
                            && v.get("auto_continue").and_then(JsonValue::as_bool) == Some(true)
                    })
                {
                    return;
                }
                let spec = if background {
                    "Resume the saved task. Emit one <tool_call>{\"tool\":\"NAME\",\"args\":{...}}</tool_call> per step. Only sandbox_list {path?:string}, sandbox_read {path:string,max_bytes?:int}, sandbox_write {path:string,content:string}, task_plan {goal:string,steps:[{id:string,title:string,status:pending|in_progress|done|blocked}],auto_continue?:bool,notes?:string}. Update task_plan after doing the work. No commands or network.".to_owned()
                } else {
                    crate::sandbox::agent_tool_spec(sandbox_root.is_some())
                };
                let lane = if stream_events && !background {
                    Lane::Agent(Instant::now() + AGENT_WALL)
                } else {
                    Lane::Standard
                };
                let mut emitter = TurnCheckpointEmitter::new(&turn_id, 0, max_steps * 4 + 4 + 72);
                let mut report = |on_line: &mut dyn FnMut(String), step: usize, tool: &str, status: &str, summary: &str| {
                    if !stream_events && tool != "steer" {
                        return;
                    }
                    let safe = crate::bridge::sanitize_public_memory_snippet(summary);
                    let summary = crate::sandbox::truncate_chars_clean(
                        &safe.replace(['{', '}', '"'], " "),
                        180,
                    );
                    let text = format!("Step {step}/{max_steps} {tool} {status} {summary}");
                    if let Ok(Some(cp)) = emitter.emit(&text, now_unix_s()) {
                        on_line(cp.agent_event(step, max_steps, tool, status, &summary));
                    }
                };
                // Canonical JSON objects are sorted maps. Keep only a digest
                // of potentially large arguments and the original history index.
                let mut completed = std::collections::BTreeMap::new();
                let mut last_duplicate = None;
                let mut loop_done = None;
                let mut failures = 0;
                let mut dupes_since_progress: usize = 0;
                let mut nudges = 0;
                let mut last_tool_error: Option<String> = None;
                for step in 1..=max_steps {
                    if interrupted() {
                        return;
                    }
                    if let Some(active) = &steering {
                        if step > 1 {
                            let batch = active.take(step == max_steps);
                            if !batch.is_empty() {
                                let count = batch.len();
                                notes.extend(batch);
                                let (prompt, clipped) = guided_prompt(prompt_text, &protected, &notes);
                                agent_ctx.base_input.user_prompt = prompt;
                                let detail = if clipped { " (bounded excerpts)" } else { "" };
                                report(on_line, step, "steer", "absorbed",
                                    &format!("Applied {count} user updates{detail}"));
                            }
                        }
                    }
                    // The formatter selects eight recent entries and needs the
                    // full count to label their original step numbers.
                    if let Some(doc) = &task {
                        let last = doc
                            .get("checkpoint")
                            .and_then(|v| v.get("summary"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        tool_history.push((
                            "current_plan".into(),
                            plan::brief(doc),
                            last.to_string(),
                        ));
                    }
                    let checking_in = saved_check_in && signals.success == 0;
                    let step_cascade = format_agent_step_with_voice(
                        &agent_ctx.base_input,
                        &agent_ctx.dynamic_cascade_records,
                        &agent_ctx.static_identity_records,
                        agent_ctx.dynamic_cap,
                        (Some(&spec), agent_ctx.voice.as_deref(), checking_in),
                        &tool_history,
                        true,
                    );
                    if task.is_some() {
                        tool_history.pop();
                    }
                    if !protected.is_empty() && step_cascade.built.messages.last()
                        .is_none_or(|(_, question)| !question.starts_with(&protected)) {
                        on_line(rpc_error(id_raw, -32065, "workspace checks do not fit"));
                        return;
                    }
                    let built = step_cascade.built;
                    if built.kv_prefix_sha256 != expected_kv_sha
                        || built
                            .messages
                            .first()
                            .is_none_or(|(_, c)| c != &expected_prefix0)
                        || built.total_chars > MAX_STARTUP_PROMPT_CHARS
                    {
                        on_line(rpc_error(
                            id_raw,
                            -32065,
                            "prompt invariant violation before inference step",
                        ));
                        return;
                    }
                    report(on_line, step, "", "thinking", "Querying local runtime");
                    let inference = if let Some(resume) = idle {
                        crate::live_spine::idle_turn(effective_sock, &built, resume)
                    } else {
                        // Heartbeats and previews share the inference thread. A steer can
                        // replace a provisional answer, never append to the old draft.
                        let sink = std::cell::RefCell::new(&mut *on_line);
                        let mut guard = crate::bridge::StreamingIpGuard::new();
                        let mut held = false;
                        let mut first = true;
                        let mut preview = |token: &str| {
                            if held { return; }
                            // Agent steps may contain XML, fenced or bare JSON calls.
                            // Hold from the first possible opener until the parser decides.
                            let prose = token.split(['<', '`', '{']).next().unwrap_or("");
                            held = prose.len() != token.len();
                            if prose.is_empty() { return; }
                            let Ok(parts) = guard.push_token(prose) else { held = true; return; };
                            if parts.is_empty() { return; }
                            let Some(text) = crate::bridge::natural_prose(guard.flushed_text()) else { return; };
                            if text.trim().is_empty() { return; }
                            let suffix = text.strip_prefix(&last_streamed_text);
                            let replace = streamed_deltas && (first || suffix.is_none());
                            let delta = if replace { &text } else { suffix.unwrap_or(&text) };
                            if delta.is_empty() { return; }
                            let flag = if replace { r#","replace":true"# } else { "" };
                            sink.borrow_mut()(format!(
                                r#"{{"jsonrpc":"2.0","method":"turn/delta","params":{{"turn_id":"{}","delta":"{}","text":"{}"{image_ack}{flag}}}}}"#,
                                esc(&turn_id), esc(delta), esc(&text),
                            ));
                            first = false;
                            streamed_deltas = true;
                            last_streamed_text = text;
                        };
                        let show = stream_events && !background && task.is_none()
                            && matches!(preflight, TurnPreflightStatus::New {});
                        monitored(lane, control.resume, |elapsed| {
                            report(*sink.borrow_mut(), step, "", "waiting", &format!("Waiting for local inference ({elapsed}s)"));
                        }, |resume| raw_turn_with_preview(
                            lane,
                            resume,
                            self.spine.as_deref(),
                            &built,
                            if notes.is_empty() { prompt_text } else { &agent_ctx.base_input.user_prompt },
                            model,
                            reasoning_level,
                            force_heavy,
                            effective_sock,
                            show.then_some(&mut preview),
                        ))
                    };
                    if interrupted() {
                        return;
                    }
                    let outcome = match inference {
                        Ok(v) => v,
                        Err(e) => {
                            on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                            return;
                        }
                    };
                    let parsed = parse_agent_tool_call(&outcome.reply);
                    let name = match &parsed {
                        Ok(Some(c)) => c.tool.as_str(),
                        Ok(None) => "reply",
                        Err(_) => "tool_call",
                    };
                    let key = parsed.as_ref().ok().and_then(Option::as_ref).map(|call| {
                        (call.tool.clone(), Sha256::digest_hex(call.args.to_json_string().as_bytes()))
                    });
                    let prior: Option<usize> = key.as_ref().and_then(|k| completed.get(k).copied());
                    let repeated = prior.is_some() && last_duplicate == prior;
                    last_duplicate = prior;
                    let mut status = "ok";
                    let mut summary = String::new();
                    let mut output = String::new();
                    let mut step_safe_error: Option<String> = None;
                    let mut finish = false;
                    let mut spoken = None;
                    match (&parsed, prior) {
                        (_, Some(index)) => {
                            let (_, previous, result) = &tool_history[index];
                            status = "duplicate";
                            dupes_since_progress += 1;
                            nudges = 0;
                            summary = format!("{name} already succeeded. Move to the next step or give the final answer. Prior: {previous}");
                            output.clone_from(result);
                            // At the batch boundary the existing step_limit checkpoint takes precedence.
                            if (repeated || dupes_since_progress >= 2) && step < max_steps {
                                stop_reason = "duplicate_tool_call";
                                finish = true;
                            }
                        }
                        (Ok(None), None) => {
                            failures = 0;
                            dupes_since_progress = 0;
                            if task.as_ref().is_some_and(plan::active) {
                                if checking_in {
                                    spoken = plan_voice(&outcome.reply, false);
                                }
                                if spoken.is_some() {
                                    finish = true;
                                } else if nudges < 2 && step < max_steps {
                                    nudges += 1;
                                    status = "continuing";
                                    summary = "[CONTINUE] Execute the next pending step now. Use a tool and update task_plan.".into();
                                } else {
                                    stop_reason = if nudges == 2 {
                                        if !background {
                                            spoken = plan_voice(&outcome.reply, true);
                                        }
                                        "nudge_limit"
                                    } else {
                                        "step_limit"
                                    };
                                    finish = true;
                                }
                            } else {
                                finish = true;
                            }
                        }
                        _ => {
                            nudges = 0;
                            let result = match &parsed {
                                Ok(Some(call)) => {
                                    // Preserve the no-plan last-step side effect guard.
                                    if step == max_steps && task.is_none() && name != "task_plan" {
                                        on_line(rpc_error(
                                            id_raw,
                                            -32065,
                                            "agent_max_steps_exceeded: no plan to resume",
                                        ));
                                        return;
                                    }
                                    // Recheck after the last event write, including tool-open
                                    // notifications. Serialize only plan mutations with admission.
                                    let mut raw_test_verified: Option<bool> = None;
                                    let mut execute_allowlisted_tool = |call, root, state, docset, thread| {
                                        let _write = (name == "task_plan").then(|| control.lock());
                                        if interrupted() {
                                            return Err(MonolithError::new("turn_preempted", "turn interrupted"));
                                        }
                                        if name == "sandbox_test" {
                                            let (res, diag, verified) =
                                                execute_sandbox_test_with_verified(call, root)?;
                                            raw_test_verified = verified;
                                            Ok((res, diag))
                                        } else {
                                            execute_tool_with_plan_diag(call, root, state, docset, thread, task.as_ref())
                                        }
                                    };
                                    if background
                                        && !matches!(
                                            name,
                                            "sandbox_list"
                                                | "sandbox_read"
                                                | "sandbox_write"
                                                | "task_plan"
                                        )
                                    {
                                        Err(MonolithError::policy_blocked(
                                            "tool unavailable in background",
                                        ))
                                    } else {
                                        report(on_line, step, name, "running", "Executing tool");
                                        if interrupted() {
                                            return;
                                        }
                                        let card = stream_events.then(|| {
                                            let id = tool_card_id(&turn_id, step);
                                            on_line(tool_open(&id, call));
                                            id
                                        });
                                        let executed = execute_allowlisted_tool(
                                            call,
                                            sandbox_root.as_deref(),
                                            state,
                                            rpc_docset.as_deref(),
                                            &thread_id,
                                        );
                                        if let Some(id) = card {
                                            on_line(tool_close(&id, name, &executed));
                                        }
                                        executed.map(|(res, _)| (res, raw_test_verified))
                                    }
                                }
                                Err(e) => Err(e.clone()),
                                Ok(None) => unreachable!(),
                            };
                            if interrupted() {
                                return;
                            }
                            let mut step_raw_test_verified: Option<bool> = None;
                            match result {
                                Ok((r, raw_verified)) => {
                                    step_raw_test_verified = raw_verified;
                                    status = if r.ok { "ok" } else { "error" };
                                    if !r.ok {
                                        step_safe_error = sanitize_safe_error_text(&r.summary);
                                    }
                                    summary = r.summary;
                                    output = r.output;
                                    if name == "minds_eye" {
                                        signals.canvas_sha256 = strict_json_parse(&output).ok()
                                            .and_then(|j| j.get("canvas_sha256")?.as_str().map(str::to_owned));
                                    }
                                    if name == "task_plan" {
                                        task = match plan::load(state, &thread_id) {
                                            Ok(v) => v,
                                            Err(e) => {
                                                on_line(rpc_error(
                                                    id_raw,
                                                    map_err_code(&e),
                                                    &e.to_string(),
                                                ));
                                                return;
                                            }
                                        };
                                    }
                                }
                                Err(e)
                                    if matches!(
                                        e.code,
                                        "tool_input"
                                            | "sandbox_file_not_found"
                                            | "sandbox_browser_timeout"
                                            | "sandbox_browser_connect_failed"
                                    ) =>
                                {
                                    status = "error";
                                    if let Some(reason) = safe_tool_error_reason(&e) {
                                        step_safe_error = Some(reason);
                                    }
                                    summary = e.detail;
                                }
                                Err(e) => {
                                    let safe_step1_hint = matches!(
                                        e.detail.as_str(),
                                        "sandbox_write refused reserved cargo configuration/target path"
                                            | "sandbox_test 'cargo' refused .cargo/config* override inside sandbox"
                                    );
                                    let guidance = match &parsed {
                                        Ok(Some(call))
                                            if !background
                                                && ((step > 1 && signals.success > 0)
                                                    || safe_step1_hint) =>
                                        {
                                            crate::sandbox::refusal_guidance(call, &e, sandbox_root.as_deref())
                                        }
                                        _ => None,
                                    };
                                    let Some(hint) = guidance else {
                                        report(on_line, step, name, "refused", "Tool refused by policy");
                                        on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                                        return;
                                    };
                                    status = "error";
                                    summary = hint.into();
                                }
                            }
                            if status == "error" {
                                signals.failed += 1;
                                signals.last_error = true;
                                failures += 1;
                                if let Some(ref reason) = step_safe_error {
                                    last_tool_error = Some(reason.clone());
                                }
                                summary = format!("[TOOL ERROR] {summary}. Correct the call or try another approach.");
                                if failures >= 3 {
                                    stop_reason = "tool_error_limit";
                                    finish = true;
                                }
                            } else {
                                signals.success += 1;
                                dupes_since_progress = 0;
                                signals.recovered |= signals.last_error;
                                signals.last_error = false;
                                last_tool_error = None;
                                signals.social |= matches!(name, "team_bus_read" | "team_bus_post");
                                signals.explored |= matches!(name, "sandbox_list" | "sandbox_read" | "memory_search" | "sandbox_browser_verify");
                                signals.reflected |= matches!(name, "task_plan" | "sandbox_test") || signals.failed > 0;
                                failures = 0;
                                if let Ok(Some(call)) = &parsed {
                                    award_verified_tool_xp(
                                        state,
                                        rpc_docset.as_deref(),
                                        &thread_id,
                                        call,
                                        &output,
                                        step_raw_test_verified,
                                        task.as_ref(),
                                    );
                                }
                            }
                            if background
                                && task.as_ref().is_some_and(|v| {
                                    !plan::active(v)
                                        || v.get("auto_continue").and_then(JsonValue::as_bool)
                                            != Some(true)
                                })
                            {
                                finish = true;
                            }
                        }
                    }
                    if !finish && step == max_steps {
                        finish = true;
                        stop_reason = "step_limit";
                    }
                    let clean = |s: &str, max| {
                        crate::sandbox::truncate_chars_clean(
                            &crate::bridge::sanitize_public_memory_snippet(s),
                            max,
                        )
                    };
                    if let (true, Some(active)) = (finish, &steering) {
                        let retry = name == "reply" && stop_reason == "completed" && step < max_steps
                            && !task.as_ref().is_some_and(|doc| plan::unfinished(doc) && !plan::active(doc));
                        let pending;
                        (finish, pending) = active.finish(retry);
                        if !finish {
                            spoken = None;
                            status = "continuing";
                        } else if pending > 0 {
                            report(on_line, step, "steer", "not_applied",
                                &format!("Turn stopped before {pending} user updates. Resend next turn."));
                        }
                    }
                    summary = clean(&summary, if status == "error" { 360 } else { 180 });
                    output = if matches!(name, "sandbox_read" | "sandbox_test" | "sandbox_exec") {
                        crate::sandbox::sanitize_code_tool_output_for_prompt(
                            &output,
                            crate::sandbox::MAX_TOOL_OUTPUT_CHARS,
                        )
                    } else {
                        clean(&output, crate::sandbox::MAX_TOOL_OUTPUT_CHARS)
                    };
                    // Keep the full observation in the private agent history only.
                    let exit = tool_exit(name, &summary).map(|code| format!("exit={code}"));
                    let err_progress = (status == "error")
                        .then(|| step_safe_error.as_deref().map(|r| format!("Tool failed: {r}")))
                        .flatten();
                    let progress = exit
                        .as_deref()
                        .or(err_progress.as_deref())
                        .unwrap_or(match status {
                            "error" => "Tool failed",
                            "continuing" => "Continuing task",
                            _ if name == "reply" => "Reply ready",
                            "duplicate" => "Already succeeded, skipped duplicate",
                            _ => "Tool completed",
                        });
                    report(on_line, step, name, status, progress);
                    if let (Some(key), "ok") = (key, status) {
                        completed.insert(key, tool_history.len());
                    }
                    if !summary.is_empty() || name != "reply" {
                        let label = if prior.is_some() { "duplicate" } else { name };
                        tool_history.push((label.to_owned(), summary.clone(), output.clone()));
                    }
                    if finish
                        && task
                            .as_ref()
                            .is_some_and(|doc| plan::unfinished(doc) && !plan::active(doc))
                    {
                        stop_reason = "blocked";
                    }
                    // Preserve the saved plan and checkpoint byte for byte on direct answers.
                    let answering = checking_in && spoken.is_some();
                    if let (Some(dir), Some(doc)) = (state, task.as_ref().filter(|_| !answering)) {
                        let _write = control.lock();
                        if interrupted() {
                            return;
                        }
                        let label = if finish { stop_reason } else { status };
                        let text = format!("{name} {summary} {output}");
                        task = match plan::checkpoint(
                            dir, &thread_id, doc, step, label, &text, background,
                        ) {
                            Ok(next) => Some(next),
                            Err(e) => {
                                on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                                return;
                            }
                        };
                    }
                    if interrupted() {
                        return;
                    }
                    if !finish {
                        continue;
                    }
                    ready = task.as_ref().is_some_and(plan::active);

                    let reply = if let Some(text) = spoken {
                        text
                    } else if prior.is_some() {
                        format!("Progress after {step} steps. {name} already succeeded. Skipped repeated work. Completion is unconfirmed.")
                    } else if stop_reason != "completed" || background {
                        let detail = match (
                            task.as_ref().map(plan::brief),
                            stop_reason == "tool_error_limit",
                            last_tool_error.as_deref(),
                        ) {
                            (Some(brief), true, Some(err)) => {
                                format!("{brief} Last tool error: {err}")
                            }
                            (Some(brief), _, _) => brief,
                            (None, true, Some(err)) => format!("Last tool error: {err}"),
                            (None, _, _) => "Check the last tool error.".into(),
                        };
                        format!("Progress after {step} steps ({stop_reason}). {detail}")
                    } else {
                        monitored(lane, control.resume, |elapsed| {
                            report(on_line, step, "", "waiting", &format!("Waiting for local inference ({elapsed}s)"));
                        }, |resume| finalize_controlled(
                            lane,
                            resume,
                            self.spine.as_deref(),
                            outcome.reply,
                            &built,
                            if notes.is_empty() { prompt_text } else { &agent_ctx.base_input.user_prompt },
                            model,
                            reasoning_level,
                            force_heavy,
                            effective_sock,
                        ))
                    };
                    report(
                        on_line,
                        step,
                        name,
                        stop_reason,
                        if ready {
                            "Ready for continuation"
                        } else {
                            "Batch finished"
                        },
                    );
                    router = outcome.router.to_json_value();
                    loop_done = Some((built, reply, outcome.offload, outcome.backend_used, step));
                    break;
                }
                let Some(done) = loop_done else {
                    return;
                };
                done
            }
        };

        let completion = control.lock();
        if interrupted() {
            return;
        }
        if obj.contains_key("image_rgb")
            && !matches!(preflight, TurnPreflightStatus::AlreadyCommitted { .. })
            && !crate::sandbox::minds_eye::confirmed() {
            on_line(rpc_error(id_raw, -32065, "visual processing unconfirmed"));
            return;
        }
        if persist_req && !matches!(preflight, TurnPreflightStatus::AlreadyCommitted { .. }) {
            match persist_bound_turn(
                self.cfg.state_dir.as_deref(),
                &thread_id,
                &turn_id,
                durable_input,
                &reply,
                &built.kv_prefix_sha256,
                built.total_chars,
            ) {
                Ok(canonical) => {
                    reply = canonical;
                }
                Err(e) => {
                    on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                    return;
                }
            }
        }

        if !post_reply && !matches!(preflight, TurnPreflightStatus::AlreadyCommitted { .. }) {
            if interrupted() {
                return;
            }
            if let Err(e) = complete(&signals) {
                on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                return;
            }
        }
        let router_json = router.map_or_else(String::new, |meta| {
            let timing = meta.get("ttft_ms").and_then(JsonValue::as_i64)
                .map_or_else(String::new, |ms| format!(r#","first_token_ms":{ms}"#));
            format!(r#","router":{}{timing}"#, meta.to_json_string())
        });
        let until_sent = if post_reply { completion } else { drop(completion); None };
        if post_reply && interrupted() { return; }
        if stream_events {
            on_line(format!(
                "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/event\",\"params\":{{\"turn_id\":\"{}\",\"stage\":\"sovereign_spine\",\"offload_target\":\"{}\",\"backend_used\":\"{}\",\"spine_verified\":{},\"agent_steps\":{}{router_json}}}}}",
                esc(&turn_id),
                esc(&offload.offload_target),
                esc(&backend_used),
                self.spine.is_some(),
                steps_taken
            ));
            if !streamed_deltas || last_streamed_text != reply {
                let rep_field = if streamed_deltas { ",\"replace\":true" } else { "" };
                on_line(format!(
                    "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/delta\",\"params\":{{\"turn_id\":\"{}\",\"delta\":\"{}\",\"text\":\"{}\"{image_ack}{}}}}}",
                    esc(&turn_id),
                    esc(&reply),
                    esc(&reply),
                    rep_field
                ));
            }
        }

        let workspace_json = workspace.map_or_else(String::new, |frame| {
            format!(",\"workspace\":{}", frame.snapshot.to_json_string())
        });
        let prompt_json = built_prompt_to_json(&built).to_json_string();
        let offload_json = offload.to_json_value().to_json_string();
        let tool_calls_json = JsonValue::Array(
            tool_history
                .iter()
                .filter(|(t, _, _)| !matches!(t.as_str(), "reply" | "tool_call" | "duplicate"))
                .map(|(t, _, _)| JsonValue::Str(t.clone()))
                .collect(),
        )
        .to_json_string();
        let spine_run_id = self
            .spine
            .as_ref()
            .map(|s| s.run_id.as_str())
            .unwrap_or("");
        on_line(rpc_ok(
            id_raw,
            &format!(
                "{{\"turn_id\":\"{}\",\"text\":\"{}\",\"reply\":\"{}\",\"backend_used\":\"{}\",\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0,\"spine_verified\":{},\"spine_run_id\":\"{}\",\"heavy_offload\":{},\"prompt_envelope\":{},\"persisted\":{},\"agent_steps\":{},\"tool_calls\":{},\"stop_reason\":\"{stop_reason}\",\"ready_for_continuation\":{ready}{image_ack}{workspace_json}{router_json}}}",
                esc(&turn_id),
                esc(&reply),
                esc(&reply),
                esc(&backend_used),
                self.spine.is_some(),
                esc(spine_run_id),
                offload_json,
                prompt_json,
                persist_req,
                steps_taken,
                tool_calls_json
            ),
        ));
        drop(until_sent);
        if post_reply && complete(&signals).is_err() {
            eprintln!("reflex post-response state refresh failed");
        }
    }

    pub fn serve_stdio(&self) -> Result<()> {
        if self.cfg.check_only {
            println!("{}", self.run_check()?);
            return Ok(());
        }
        if let Some(pool) = &self.pool {
            if pool.listener().is_some() {
                return pool.serve(|text| self.compute_text(text));
            }
        }
        std::thread::scope(|scope| {
            let mut active: Vec<std::thread::ScopedJoinHandle<'_, Result<()>>> = Vec::new();
            let stopped = |_| MonolithError::new("thread_error", "worker stopped");
            // Keep normal RPCs serial and bounded. A queued ping must not
            // block reading a steer while inference or a tool is in flight.
            use std::sync::mpsc::{channel, sync_channel, Sender};
            let (send, requests) = sync_channel::<(String, Option<Sender<()>>)>(8);
            let foreground = std::thread::Builder::new().spawn_scoped(scope, move || {
                for (line, started) in requests {
                    self.write_response(&line, started)?;
                }
                Ok::<_, MonolithError>(())
            })?;
            self.read_requests(|line| {
                let parsed = strict_json_parse(&line).ok();
                let method = parsed.as_ref().and_then(|p| p.get("method")).and_then(JsonValue::as_str);
                match method {
                    Some("turn/steer") => return self.write_response(&line, None),
                    Some("task/stack") => {
                        for i in (0..active.len()).rev() {
                            if active[i].is_finished() {
                                active.swap_remove(i).join().map_err(stopped)??;
                            }
                        }
                        if active.len() < 8 {
                            active.push(scope.spawn(move || self.write_response(&line, None)));
                            return Ok(());
                        }
                    }
                    _ => {
                        // Dropping the sender signals registration or early
                        // return, so pipelined input cannot race startup.
                        let (started, ready) = if method == Some("turn/run") {
                            let (tx, rx) = channel();
                            (Some(tx), Some(rx))
                        } else {
                            (None, None)
                        };
                        send.send((line, started))
                            .map_err(|_| MonolithError::new("thread_error", "worker stopped"))?;
                        if let Some(rx) = ready {
                            let _ = rx.recv();
                        }
                        return Ok(());
                    }
                }
                let id = parsed
                    .as_ref()
                    .and_then(|v| v.get("id"))
                    .map_or("null".into(), JsonValue::to_json_string);
                writeln!(
                    io::stdout().lock(),
                    "{}",
                    rpc_error(&id, -32000, "worker busy")
                )?;
                Ok(())
            })?;
            // EOF closes the queue only after the final request was sent.
            drop(send);
            foreground.join().map_err(stopped)??;
            for handle in active {
                handle.join().map_err(stopped)??;
            }
            Ok(())
        })
    }

    fn write_response(&self, line: &str, started: Option<std::sync::mpsc::Sender<()>>) -> Result<()> {
        let mut failure = None;
        let mut write = |response: String| {
            let mut out = io::stdout().lock();
            if let Err(e) = writeln!(out, "{response}").and_then(|_| out.flush()) {
                failure = Some(e);
            }
        };
        self.dispatch(line, &mut write, &|_| Ok(()), TurnControl::default(), started);
        failure.map_or(Ok(()), |e| Err(MonolithError::from(e)))
    }

    fn read_requests(&self, mut run: impl FnMut(String) -> Result<()>) -> Result<()> {
        const MAX_RPC_LINE_BYTES: usize = 1024 * 1024;
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = stdin.lock();
        let mut out = stdout;
        loop {
            let mut buf = Vec::new();
            let mut limited = (&mut reader).take((MAX_RPC_LINE_BYTES + 1) as u64);
            let n = limited.read_until(b'\n', &mut buf)?;
            if n == 0 {
                break;
            }
            if buf.len() > MAX_RPC_LINE_BYTES {
                // Drain remaining bytes up to newline so next request aligns cleanly
                if !buf.ends_with(b"\n") {
                    let mut sink = [0u8; 4096];
                    loop {
                        let avail = reader.fill_buf()?;
                        if avail.is_empty() {
                            break;
                        }
                        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                            reader.consume(pos + 1);
                            break;
                        }
                        let len = avail.len().min(sink.len());
                        sink[..len].copy_from_slice(&avail[..len]);
                        reader.consume(len);
                    }
                }
                writeln!(
                    out,
                    "{}",
                    rpc_error("null", -32600, "request line exceeds 1 MiB cap")
                )?;
                out.flush()?;
                continue;
            }
            let line = match String::from_utf8(buf) {
                Ok(s) => s,
                Err(_) => {
                    writeln!(
                        out,
                        "{}",
                        rpc_error("null", -32700, "invalid UTF-8 RPC line")
                    )?;
                    out.flush()?;
                    continue;
                }
            };
            run(line)?;
        }
        Ok(())
    }
}

// Bind the pair to the provider turn without disclosing the raw turn identifier.
fn tool_card_id(turn: &str, step: usize) -> String {
    format!("tool_{}_{step}", &Sha256::digest_hex(turn.as_bytes())[..24])
}

fn tool_open(id: &str, call: &crate::sandbox::AgentToolCall) -> String {
    // Parser validation has already restricted both tool and field names.
    // Never echo paths, queries, command lines, bodies or nested plan text.
    let mut args = std::collections::BTreeMap::new();
    if let Some(fields) = call.args.as_obj() {
        for (key, value) in fields {
            let display = match key.as_str() {
                "runner" | "timeout_ms" | "auto_continue" => value.clone(),
                "steps" | "args" => JsonValue::Int(value.as_array().map_or(0, |v| v.len()) as i64),
                "content" => JsonValue::Str(format!("{} bytes", value.as_str().unwrap_or("").len())),
                _ => JsonValue::Str("[hidden]".into()),
            };
            args.insert(key.clone(), display);
        }
    }
    let args = JsonValue::Object(args).to_json_string();
    let tool = esc(&call.tool);
    format!(r#"{{"jsonrpc":"2.0","method":"turn/event","params":{{"event":"tool.call","callId":"{id}","tool":"{tool}","server":"augur-sandbox","args":{args}}}}}"#)
}

// Only extract a numeric status from the runner summary.
fn tool_exit(name: &str, output: &str) -> Option<i32> {
    if !matches!(name, "sandbox_exec" | "sandbox_test") {
        return None;
    }
    output.split_once("exit=")?.1.split_once(')')?.0.parse().ok()
}

fn sanitize_safe_error_text(raw: &str) -> Option<String> {
    let clean = crate::sandbox::truncate_chars_clean(
        &crate::bridge::sanitize_public_memory_snippet(raw),
        140,
    );
    let trimmed = clean.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

fn safe_tool_error_reason(err: &MonolithError) -> Option<String> {
    if !matches!(
        err.code,
        "tool_input"
            | "sandbox_file_not_found"
            | "sandbox_browser_timeout"
            | "sandbox_browser_connect_failed"
    ) {
        return None;
    }
    sanitize_safe_error_text(&err.detail)
}

fn tool_close(
    id: &str,
    name: &str,
    outcome: &Result<(crate::sandbox::ToolExecutionResult, Option<String>)>,
) -> String {
    let (ok, bytes, error): (bool, usize, std::borrow::Cow<'static, str>) = match outcome {
        Ok((r, _)) if r.ok => (true, r.output.len(), std::borrow::Cow::Borrowed("")),
        Ok((r, diag)) => {
            let candidate = diag
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    let t = r.output.trim();
                    (!t.is_empty()).then_some(t)
                })
                .unwrap_or(r.summary.trim());
            let clean = crate::sandbox::sanitize_code_tool_output_for_prompt(candidate, 512);
            if clean.trim().is_empty() {
                (
                    false,
                    r.output.len(),
                    std::borrow::Cow::Borrowed(r#","error":"Tool reported failure""#),
                )
            } else {
                (
                    false,
                    r.output.len(),
                    std::borrow::Cow::Owned(format!(r#","error":"{}""#, esc(&clean))),
                )
            }
        }
        Err(e) => {
            let safe_msg = if matches!(
                e.code,
                "tool_input"
                    | "sandbox_file_not_found"
                    | "sandbox_browser_timeout"
                    | "sandbox_browser_connect_failed"
            ) || matches!(
                e.detail.as_str(),
                "sandbox_write refused reserved cargo configuration/target path"
                    | "sandbox_test 'cargo' refused .cargo/config* override inside sandbox"
            ) {
                let clean = crate::sandbox::sanitize_code_tool_output_for_prompt(&e.detail, 512);
                if clean.trim().is_empty() {
                    None
                } else {
                    Some(clean)
                }
            } else {
                None
            };
            if let Some(reason) = safe_msg {
                (
                    false,
                    0,
                    std::borrow::Cow::Owned(format!(r#","error":"{}""#, esc(&reason))),
                )
            } else {
                (
                    false,
                    0,
                    std::borrow::Cow::Borrowed(r#","error":"Tool execution refused or failed""#),
                )
            }
        }
    };
    let exit = outcome
        .as_ref()
        .ok()
        .and_then(|(r, _)| tool_exit(name, &r.summary))
        .map(|code| format!(r#","exitCode":{code}"#))
        .unwrap_or_default();
    let tool = esc(name);
    format!(r#"{{"jsonrpc":"2.0","method":"turn/event","params":{{"event":"tool.result","callId":"{id}","tool":"{tool}","server":"augur-sandbox","result":{{"ok":{ok},"outputBytes":{bytes}{exit}}}{error}}}}}"#)
}

fn rpc_ok(id_raw: &str, result_json: &str) -> String {
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id_raw},\"result\":{result_json}}}")
}

fn rpc_error(id_raw: &str, code: i32, msg: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{id_raw},\"error\":{{\"code\":{code},\"message\":\"{}\"}}}}",
        esc(msg)
    )
}

fn esc(s: &str) -> String {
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

fn norm_text(s: &str, lower: bool) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if lower {
        collapsed.to_ascii_lowercase()
    } else {
        collapsed
    }
}

fn resolve_test_runner(raw: &str) -> String {
    let lower = norm_text(raw, true);
    if lower == "python" {
        "python3".to_string()
    } else {
        lower
    }
}

fn parse_count_before(text: &str, needle: &str) -> Option<u64> {
    let lower = text.to_ascii_lowercase();
    let idx = lower.find(needle)?;
    let prefix = lower[..idx].trim_end();
    let digits = prefix
        .rsplit(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|s| !s.is_empty())?;
    digits.parse::<u64>().ok()
}

fn parse_count_after(text: &str, needle: &str) -> Option<u64> {
    let lower = text.to_ascii_lowercase();
    let idx = lower.find(needle)?;
    let suffix = lower[idx + needle.len()..].trim_start();
    let digits = suffix
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|s| !s.is_empty())?;
    digits.parse::<u64>().ok()
}

fn parse_unittest_ran(output: &str) -> Option<u64> {
    output
        .lines()
        .map(str::trim)
        .filter(|l| {
            let low = l.to_ascii_lowercase();
            low.starts_with("ran ") && (low.contains(" test in ") || low.contains(" tests in "))
        })
        .filter_map(|l| parse_count_after(l, "ran "))
        .next_back()
}

fn parse_unittest_non_pass(output: &str) -> u64 {
    let Some(status_line) = output
        .lines()
        .map(str::trim)
        .rfind(|t| *t == "OK" || t.starts_with("OK (") || t.starts_with("FAILED"))
    else {
        return u64::MAX;
    };
    if status_line == "OK" {
        return 0;
    }
    if !status_line.starts_with("OK (") {
        return u64::MAX;
    }
    let inner = status_line
        .trim_start_matches("OK (")
        .trim_end_matches(')');
    let mut non_pass = 0u64;
    for part in inner.split(',') {
        let p = part.trim().to_ascii_lowercase();
        for key in ["skipped=", "expected failures=", "unexpected successes="] {
            if let Some(rest) = p.strip_prefix(key) {
                non_pass = non_pass.saturating_add(rest.trim().parse::<u64>().unwrap_or(0));
            }
        }
    }
    non_pass
}

/// Require an actual passing test execution (not utility flags or all-skipped suites) (XP-01, XP-R2-02, XP-R2-05).
fn is_verified_test_run(resolved_runner: &str, args: &[String], output: &str) -> bool {
    if args.iter().any(|a| {
        matches!(
            a.trim(),
            "--version" | "-V" | "-VV" | "--help" | "-h" | "--list" | "--no-run" | "--collect-only"
        )
    }) {
        return false;
    }
    let lower = output.to_ascii_lowercase();
    match resolved_runner {
        "python3" => {
            let is_unittest = args
                .windows(2)
                .any(|w| w[0].trim() == "-m" && w[1].trim() == "unittest");
            let is_pytest = args
                .windows(2)
                .any(|w| w[0].trim() == "-m" && w[1].trim() == "pytest");
            if is_unittest {
                let Some(ran) = parse_unittest_ran(output) else {
                    return false;
                };
                if ran == 0 {
                    return false;
                }
                let ok_line = output.lines().any(|l| {
                    let t = l.trim();
                    t == "OK" || t.starts_with("OK (")
                });
                let has_fail = output.lines().any(|l| l.trim().starts_with("FAILED"));
                let non_pass = parse_unittest_non_pass(output);
                ok_line && !has_fail && ran.saturating_sub(non_pass) >= 1
            } else if is_pytest {
                let summary = output
                    .lines()
                    .map(|l| l.trim().to_ascii_lowercase())
                    .rfind(|l| l.contains(" passed") || l.contains(" skipped") || l.contains(" failed") || l.contains(" error"));
                let Some(sum) = summary else {
                    return false;
                };
                let passed = parse_count_before(&sum, " passed").unwrap_or(0);
                let failed = parse_count_before(&sum, " failed").unwrap_or(0);
                let errors = parse_count_before(&sum, " error").unwrap_or(0);
                passed >= 1
                    && failed == 0
                    && errors == 0
                    && !sum.contains("no tests ran")
                    && !lower.contains("\n=== failures ===")
                    && !lower.contains("\n=== errors ===")
            } else {
                false
            }
        }
        "cargo" => {
            let first_sub = args
                .iter()
                .map(|s| s.trim())
                .find(|s| !s.is_empty() && !s.starts_with('-'));
            if first_sub != Some("test") {
                return false;
            }
            let mut saw_ok = false;
            let mut total_passed = 0u64;
            let mut total_failed = 0u64;
            for line in lower.lines() {
                let t = line.trim();
                if t.starts_with("test result: failed") {
                    return false;
                }
                if t.starts_with("test result: ok.") {
                    saw_ok = true;
                    total_passed = total_passed
                        .saturating_add(parse_count_before(t, " passed;").unwrap_or(0));
                    total_failed = total_failed
                        .saturating_add(parse_count_before(t, " failed;").unwrap_or(0));
                }
            }
            saw_ok && total_failed == 0 && total_passed >= 1
        }
        "go" => {
            let first_sub = args
                .iter()
                .map(|s| s.trim())
                .find(|s| !s.is_empty() && !s.starts_with('-'));
            if first_sub != Some("test") {
                return false;
            }
            (output.contains("\nok\t") || output.contains("ok ") || output.contains("--- PASS:"))
                && !output.contains("FAIL")
        }
        "npm" | "node" => {
            let is_test = args.iter().any(|a| matches!(a.trim(), "test" | "--test"));
            if !is_test {
                return false;
            }
            let passed = parse_count_after(output, "pass ")
                .or_else(|| parse_count_before(output, " passing"))
                .unwrap_or(0);
            let failed = parse_count_after(output, "fail ").unwrap_or(0);
            passed >= 1 && failed == 0 && !lower.contains("failing")
        }
        _ => false,
    }
}

fn scrub_sandbox_path_for_display(raw: &str, root: &std::path::Path) -> String {
    let mut prefixes: Vec<String> = Vec::new();
    for cand in [std::fs::canonicalize(root).ok(), Some(root.to_path_buf())]
        .into_iter()
        .flatten()
    {
        if let Some(s) = cand.to_str() {
            let trimmed = s.trim_end_matches('/');
            if !trimmed.is_empty() && !prefixes.iter().any(|p| p == trimmed) {
                prefixes.push(trimmed.to_string());
            }
        }
    }
    prefixes.sort_by_key(|p| std::cmp::Reverse(p.len()));
    let mut out = raw.to_string();
    for pref in prefixes {
        out = out.replace(&pref, "/workspace");
    }
    out
}

/// Run `sandbox_test` once and verify the pass summary on the bounded runner output
/// BEFORE prompt display truncation clips long verbose summaries (XP-R3-02).
fn execute_sandbox_test_with_verified(
    call: &crate::sandbox::AgentToolCall,
    sandbox_dir: Option<&std::path::Path>,
) -> Result<(ToolExecutionResult, Option<String>, Option<bool>)> {
    let args_obj = call
        .args
        .as_obj()
        .ok_or_else(|| MonolithError::policy_blocked("tool args must be JSON object"))?;
    require_writable_gate("sandbox_test")?;
    let root = resolve_sandbox_root(sandbox_dir)?.ok_or_else(|| {
        MonolithError::isolation_blocked(
            "sandbox_test refused: no explicit --sandbox-dir or AUGUR_SANDBOX_DIR configured",
        )
    })?;
    let runner = args_obj
        .get("runner")
        .and_then(|v| v.as_str())
        .ok_or_else(|| MonolithError::policy_blocked("sandbox_test requires 'runner' string"))?;
    let mut argv = Vec::new();
    if let Some(arr) = args_obj.get("args") {
        let slice = arr.as_array().ok_or_else(|| {
            MonolithError::policy_blocked("sandbox_test 'args' must be an array")
        })?;
        for item in slice {
            let s = item.as_str().ok_or_else(|| {
                MonolithError::policy_blocked("sandbox_test 'args' elements must be strings")
            })?;
            argv.push(s.to_string());
        }
    }
    let timeout_ms = match args_obj.get("timeout_ms") {
        None => None,
        Some(v) => {
            let t = v.as_i64().filter(|&x| x >= 0).ok_or_else(|| {
                MonolithError::policy_blocked("sandbox_test timeout_ms must be integer")
            })?;
            Some(t as u64)
        }
    };
    let res = sandbox_test(&root, runner, &argv, timeout_ms)?;
    let status_txt = if res.timed_out {
        format!(
            "timed out after {}ms (process group killed)",
            timeout_ms.unwrap_or(DEFAULT_SANDBOX_TEST_TIMEOUT_MS)
        )
    } else {
        format!("exit={}", res.exit_code.unwrap_or(-1))
    };
    let ok = !res.timed_out && res.exit_code == Some(0);
    let stdout_scrubbed =
        scrub_sandbox_path_for_display(res.stdout.trim_end_matches(['\r', '\n']), &root);
    let stderr_scrubbed =
        scrub_sandbox_path_for_display(res.stderr.trim_end_matches(['\r', '\n']), &root);
    let stdout_clean = stdout_scrubbed.as_str();
    let stderr_clean = stderr_scrubbed.as_str();
    let has_stderr = !stderr_clean.trim().is_empty();
    let stderr_diag = has_stderr.then(|| sanitize_code_tool_output_for_prompt(stderr_clean, 512));
    let combined = format!("{status_txt}\nstdout:\n{stdout_clean}\nstderr:\n{stderr_clean}");
    let resolved = resolve_test_runner(runner);
    let raw_verified = ok.then(|| is_verified_test_run(&resolved, &argv, &combined));
    let output = if !ok && has_stderr {
        let err_block = sanitize_code_tool_output_for_prompt(stderr_clean, 2048);
        let header = format!("{status_txt}\nstderr:\n{err_block}\nstdout:\n");
        let rem = MAX_TOOL_OUTPUT_CHARS.saturating_sub(header.chars().count());
        let out_block = if stdout_clean.is_empty() || rem == 0 {
            String::new()
        } else {
            sanitize_code_tool_output_for_prompt(stdout_clean, rem)
        };
        format!("{header}{out_block}")
    } else {
        sanitize_code_tool_output_for_prompt(&combined, MAX_TOOL_OUTPUT_CHARS)
    };
    Ok((
        ToolExecutionResult {
            tool: call.tool.clone(),
            ok,
            summary: format!("ran {} ({})", res.runner, status_txt),
            output,
        },
        stderr_diag,
        raw_verified,
    ))
}

fn is_short_vq_cluster(flag: &str) -> bool {
    flag.starts_with('-')
        && flag.len() >= 2
        && !flag.starts_with("--")
        && flag[1..].chars().all(|c| c == 'v' || c == 'q')
}

enum ShortClusterMatch<'a> {
    IgnorableOnly,
    Value(char, usize, &'a str),
    None,
}

fn consume_short_cluster<'a>(
    raw_tokens: &'a [String],
    idx: usize,
    ignorable: &[char],
    value_flags: &[char],
) -> ShortClusterMatch<'a> {
    let tok = raw_tokens[idx].as_str();
    if !tok.starts_with('-') || tok.starts_with("--") || tok.len() < 2 {
        return ShortClusterMatch::None;
    }
    let body = &tok[1..];
    for (off, ch) in body.char_indices() {
        if value_flags.contains(&ch) {
            let rest = &body[off + ch.len_utf8()..];
            if rest.is_empty() {
                if idx + 1 < raw_tokens.len() {
                    return ShortClusterMatch::Value(ch, 2, raw_tokens[idx + 1].as_str());
                }
                return ShortClusterMatch::None;
            }
            let val = rest.strip_prefix('=').unwrap_or(rest);
            return ShortClusterMatch::Value(ch, 1, val);
        }
        if !ignorable.contains(&ch) {
            return ShortClusterMatch::None;
        }
    }
    ShortClusterMatch::IgnorableOnly
}

fn is_python_pre_module_ignorable_cluster(flag: &str) -> bool {
    flag.starts_with('-')
        && flag.len() >= 2
        && !flag.starts_with("--")
        && flag[1..]
            .chars()
            .all(|c| matches!(c, 'B' | 'E' | 'I' | 's' | 'u' | 'v' | 'q'))
}

fn is_short_jobs_flag(tok: &str) -> bool {
    tok.starts_with("-j")
        && tok.len() > 2
        && tok[2..].chars().all(|c| c.is_ascii_digit())
}

fn strip_leading_dot_slash(mut s: &str) -> &str {
    while let Some(rest) = s.strip_prefix("./") {
        if rest.is_empty() {
            break;
        }
        s = rest;
    }
    s
}

fn canonical_dir_token(raw: &str) -> String {
    let rooted = raw.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        if rooted {
            "/".to_string()
        } else {
            ".".to_string()
        }
    } else if rooted {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

// Exact CPython 3.13 `unittest` / `unittest discover` long options (no pytest options like --color) (XP-R8-01).
const UNITTEST_LONG_OPTS: &[&str] = &[
    "--verbose",
    "--quiet",
    "--locals",
    "--failfast",
    "--catch",
    "--buffer",
    "--durations",
    "--start-directory",
    "--pattern",
    "--top-level-directory",
];

/// Resolve CPython 3.13 `unittest` / `unittest discover` long options (including unambiguous
/// `argparse` abbreviations) from a single canonical table (XP-R7-01, XP-R8-01).
fn resolve_unittest_long_opt(name: &str) -> Option<&'static str> {
    if !name.starts_with("--") || name.len() < 3 {
        return None;
    }
    if let Some(&exact) = UNITTEST_LONG_OPTS.iter().find(|&&opt| opt == name) {
        return Some(exact);
    }
    let mut found: Option<&'static str> = None;
    for &opt in UNITTEST_LONG_OPTS {
        if opt.starts_with(name) {
            if found.is_some() {
                return None;
            }
            found = Some(opt);
        }
    }
    found
}

/// Compress consecutive `*` runs outside `[...]` bracket expressions (including leading `!`/`]`
/// and treating unclosed `[` as literal), matching CPython 3.13 `fnmatch.translate` (XP-R8-01, XP-R9-01).
fn collapse_fnmatch_stars(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    while i < n {
        let ch = chars[i];
        if ch == '[' {
            let mut j = i + 1;
            if j < n && chars[j] == '!' {
                j += 1;
            }
            if j < n && chars[j] == ']' {
                j += 1;
            }
            while j < n && chars[j] != ']' {
                j += 1;
            }
            if j < n {
                for &bc in &chars[i..=j] {
                    out.push(bc);
                }
                i = j + 1;
                continue;
            }
            out.push('[');
            i += 1;
            continue;
        }
        if ch == '*' {
            out.push('*');
            while i < n && chars[i] == '*' {
                i += 1;
            }
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Mirror CPython 3.13 `unittest.main._convert_select_pattern` and `fnmatch` wildcard-star
/// compression outside `[...]` bracket expressions (XP-R7-01, XP-R8-01).
fn canonical_unittest_select_pattern(raw: &str) -> String {
    let wrapped = if raw.contains('*') {
        raw.to_string()
    } else {
        format!("*{raw}*")
    };
    collapse_fnmatch_stars(&wrapped)
}

fn consume_selector_opt<'a>(
    raw_tokens: &'a [String],
    idx: usize,
    short_flag: &str,
    long_flag: Option<&str>,
) -> Option<(usize, &'a str)> {
    let tok = raw_tokens[idx].as_str();
    if let Some(lf) = long_flag {
        if let Some(rest) = tok.strip_prefix(lf) {
            if let Some(val) = rest.strip_prefix('=') {
                return Some((1, val));
            }
            if rest.is_empty() && idx + 1 < raw_tokens.len() {
                return Some((2, raw_tokens[idx + 1].as_str()));
            }
        }
    }
    if let Some(rest) = tok.strip_prefix(short_flag) {
        if let Some(val) = rest.strip_prefix('=') {
            return Some((1, val));
        }
        if rest.is_empty() {
            if idx + 1 < raw_tokens.len() {
                return Some((2, raw_tokens[idx + 1].as_str()));
            }
            return None;
        }
        if !tok.starts_with("--") {
            return Some((1, rest));
        }
    }
    None
}

fn push_features_into(set: &mut BTreeSet<String>, raw: &str) {
    for feat in raw.split([',', ' ']).map(str::trim).filter(|s| !s.is_empty()) {
        set.insert(feat.to_string());
    }
}

fn canonical_python_test_args(raw_tokens: &[String]) -> String {
    let mut mod_name: Option<&str> = None;
    let mut pre_out: Vec<String> = Vec::new();
    let mut subcmd: Option<String> = None;
    let mut opt_selectors: BTreeSet<String> = BTreeSet::new();
    let mut targets: BTreeSet<String> = BTreeSet::new();
    let mut extra_flags: BTreeSet<String> = BTreeSet::new();
    let mut disc_s: Option<String> = None;
    let mut disc_p: Option<String> = None;
    let mut disc_t: Option<String> = None;
    let mut disc_pos_count: usize = 0;
    let mut after_sep = false;
    let mut idx = 0usize;
    while idx < raw_tokens.len() {
        let tok = raw_tokens[idx].as_str();
        if mod_name.is_none() {
            if tok == "-m" && idx + 1 < raw_tokens.len() {
                let m = raw_tokens[idx + 1].as_str();
                mod_name = Some(m);
                pre_out.push("-m".to_string());
                pre_out.push(m.to_string());
                idx += 2;
                continue;
            }
            if tok == "-W" && idx + 1 < raw_tokens.len() {
                idx += 2;
                continue;
            }
            if is_python_pre_module_ignorable_cluster(tok) {
                idx += 1;
                continue;
            }
            let clean = if tok.starts_with('-') {
                tok
            } else {
                strip_leading_dot_slash(tok)
            };
            pre_out.push(clean.to_string());
            idx += 1;
            continue;
        }
        let is_unittest = mod_name == Some("unittest");
        let is_pytest = mod_name == Some("pytest");
        if is_unittest && !after_sep {
            if tok == "--" {
                after_sep = true;
                idx += 1;
                continue;
            }
            if tok.starts_with("--") {
                let (opt_name, eq_val) = match tok.split_once('=') {
                    Some((n, v)) => (n, Some(v)),
                    None => (tok, None),
                };
                if let Some(canon) = resolve_unittest_long_opt(opt_name) {
                    match canon {
                        "--verbose"
                        | "--quiet"
                        | "--locals"
                        | "--failfast"
                        | "--catch"
                        | "--buffer" => {
                            idx += 1;
                            continue;
                        }
                        "--durations" => {
                            idx += if eq_val.is_some() || idx + 1 >= raw_tokens.len() {
                                1
                            } else {
                                2
                            };
                            continue;
                        }
                        "--start-directory" | "--top-level-directory" | "--pattern" => {
                            let (step, val) = if let Some(v) = eq_val {
                                (1, v)
                            } else if idx + 1 < raw_tokens.len() {
                                (2, raw_tokens[idx + 1].as_str())
                            } else {
                                extra_flags.insert(tok.to_string());
                                idx += 1;
                                continue;
                            };
                            match canon {
                                "--start-directory" => disc_s = Some(canonical_dir_token(val)),
                                "--top-level-directory" => disc_t = Some(canonical_dir_token(val)),
                                "--pattern" => disc_p = Some(val.to_string()),
                                _ => {}
                            }
                            idx += step;
                            continue;
                        }
                        _ => {}
                    }
                }
            }
            match consume_short_cluster(
                raw_tokens,
                idx,
                &['v', 'q', 'b', 'f', 'c'],
                &['k', 's', 'p', 't'],
            ) {
                ShortClusterMatch::IgnorableOnly => {
                    idx += 1;
                    continue;
                }
                ShortClusterMatch::Value(flag, step, val) => {
                    match flag {
                        's' => disc_s = Some(canonical_dir_token(val)),
                        't' => disc_t = Some(canonical_dir_token(val)),
                        'p' => disc_p = Some(val.to_string()),
                        'k' => {
                            opt_selectors
                                .insert(format!("-k\x1f{}", canonical_unittest_select_pattern(val)));
                        }
                        _ => {}
                    }
                    idx += step;
                    continue;
                }
                ShortClusterMatch::None => {}
            }
            if subcmd.is_none() && targets.is_empty() && tok.eq_ignore_ascii_case("discover") {
                subcmd = Some("discover".to_string());
                idx += 1;
                continue;
            }
        } else if is_pytest && !after_sep {
            if tok == "--" {
                after_sep = true;
                idx += 1;
                continue;
            }
            if matches!(
                tok,
                "--quiet"
                    | "--verbose"
                    | "--exitfirst"
                    | "--showlocals"
                    | "--no-header"
                    | "--no-summary"
                    | "--disable-warnings"
            ) || tok.starts_with("--color=")
                || tok.starts_with("--tb=")
                || tok.starts_with("--capture=")
                || tok.starts_with("--durations=")
                || tok.starts_with("--durations-min=")
                || tok.starts_with("--maxfail=")
                || (tok.starts_with("-r") && tok.len() > 2)
            {
                idx += 1;
                continue;
            }
            if matches!(
                tok,
                "--color" | "--tb" | "--capture" | "--durations" | "--durations-min" | "--maxfail" | "-r"
            ) {
                idx += if idx + 1 < raw_tokens.len() { 2 } else { 1 };
                continue;
            }
            match consume_short_cluster(
                raw_tokens,
                idx,
                &['v', 'q', 'x', 's', 'l'],
                &['k', 'm'],
            ) {
                ShortClusterMatch::IgnorableOnly => {
                    idx += 1;
                    continue;
                }
                ShortClusterMatch::Value(flag, step, val) => {
                    opt_selectors.insert(format!("-{flag}\x1f{val}"));
                    idx += step;
                    continue;
                }
                ShortClusterMatch::None => {}
            }
        } else if !after_sep
            && (is_short_vq_cluster(tok)
                || matches!(
                    tok,
                    "--quiet" | "--verbose" | "--no-header" | "--no-summary"
                )
                || tok.starts_with("--color="))
        {
            idx += 1;
            continue;
        } else if !after_sep && tok == "--color" {
            idx += if idx + 1 < raw_tokens.len() { 2 } else { 1 };
            continue;
        }
        if !after_sep && tok.starts_with('-') {
            extra_flags.insert(tok.to_string());
        } else if is_unittest && subcmd.as_deref() == Some("discover") {
            // Python argparse assigns each positional left-to-right, overwriting any earlier named flag (XP-R6-02).
            match disc_pos_count {
                0 => {
                    disc_s = Some(canonical_dir_token(tok));
                }
                1 => {
                    disc_p = Some(tok.to_string());
                }
                2 => {
                    disc_t = Some(canonical_dir_token(tok));
                }
                _ => {
                    targets.insert(strip_leading_dot_slash(tok).to_string());
                }
            }
            disc_pos_count += 1;
        } else {
            targets.insert(strip_leading_dot_slash(tok).to_string());
        }
        idx += 1;
    }
    if mod_name.is_some() {
        let is_implicit_unittest_discover = mod_name == Some("unittest")
            && subcmd.is_none()
            && targets.is_empty()
            && extra_flags.is_empty();
        if subcmd.as_deref() == Some("discover") || is_implicit_unittest_discover {
            let eff_s = disc_s.unwrap_or_else(|| ".".to_string());
            let eff_p = collapse_fnmatch_stars(disc_p.as_deref().unwrap_or("test*.py"));
            let eff_t = disc_t.unwrap_or_else(|| eff_s.clone());
            opt_selectors.insert(format!("-s\x1f{eff_s}"));
            opt_selectors.insert(format!("-p\x1f{eff_p}"));
            opt_selectors.insert(format!("-t\x1f{eff_t}"));
            pre_out.push("discover".to_string());
        } else {
            if let Some(sub) = subcmd {
                pre_out.push(sub);
            }
            if let Some(s) = disc_s {
                opt_selectors.insert(format!("-s\x1f{s}"));
            }
            if let Some(p) = disc_p {
                opt_selectors.insert(format!("-p\x1f{}", collapse_fnmatch_stars(&p)));
            }
            if let Some(t) = disc_t {
                opt_selectors.insert(format!("-t\x1f{t}"));
            }
        }
        pre_out.extend(opt_selectors);
        pre_out.extend(extra_flags);
        pre_out.extend(targets);
    }
    pre_out.join("\x1f")
}

fn canonical_cargo_test_args(raw_tokens: &[String]) -> String {
    let mut subcmd: Option<String> = None;
    let mut pre_opts: BTreeSet<String> = BTreeSet::new();
    let mut features: BTreeSet<String> = BTreeSet::new();
    let mut post_opts: BTreeSet<String> = BTreeSet::new();
    let mut post_filters: BTreeSet<String> = BTreeSet::new();
    let mut after_sep = false;
    let mut idx = 0usize;
    while idx < raw_tokens.len() {
        let tok = raw_tokens[idx].as_str();
        if !after_sep && tok == "--" {
            after_sep = true;
            idx += 1;
            continue;
        }
        if !after_sep {
            if subcmd.is_none() && !tok.starts_with('-') {
                subcmd = Some(tok.to_string());
                idx += 1;
                continue;
            }
            if is_short_vq_cluster(tok)
                || is_short_jobs_flag(tok)
                || matches!(
                    tok,
                    "--quiet"
                        | "--verbose"
                        | "--nocapture"
                        | "--show-output"
                        | "--report-time"
                        | "--no-fail-fast"
                        | "--offline"
                        | "--locked"
                        | "--frozen"
                )
                || tok.starts_with("--color=")
                || tok.starts_with("--format=")
                || tok.starts_with("--message-format=")
                || tok.starts_with("--jobs=")
                || tok.starts_with("--test-threads=")
            {
                idx += 1;
                continue;
            }
            if matches!(
                tok,
                "--color" | "--format" | "--message-format" | "-j" | "--jobs" | "--test-threads"
            ) {
                idx += if idx + 1 < raw_tokens.len() { 2 } else { 1 };
                continue;
            }
            if let Some((step, val)) =
                consume_selector_opt(raw_tokens, idx, "-p", Some("--package"))
            {
                pre_opts.insert(format!("--package={val}"));
                idx += step;
                continue;
            }
            if let Some((step, val)) =
                consume_selector_opt(raw_tokens, idx, "-F", Some("--features"))
            {
                push_features_into(&mut features, val);
                idx += step;
                continue;
            }
            if matches!(tok, "--test" | "--bin" | "--example" | "--bench")
                && idx + 1 < raw_tokens.len()
            {
                pre_opts.insert(format!("{tok}={}", raw_tokens[idx + 1]));
                idx += 2;
                continue;
            }
            pre_opts.insert(tok.to_string());
            idx += 1;
        } else {
            if matches!(tok, "--nocapture" | "--show-output" | "--report-time" | "--quiet" | "-q")
                || tok.starts_with("--color=")
                || tok.starts_with("--format=")
                || tok.starts_with("--test-threads=")
            {
                idx += 1;
                continue;
            }
            if matches!(tok, "--color" | "--format" | "--test-threads") {
                idx += if idx + 1 < raw_tokens.len() { 2 } else { 1 };
                continue;
            }
            if tok.starts_with('-') {
                post_opts.insert(tok.to_string());
            } else {
                post_filters.insert(tok.to_string());
            }
            idx += 1;
        }
    }
    if !features.is_empty() {
        let joined: Vec<&str> = features.iter().map(String::as_str).collect();
        pre_opts.insert(format!("--features={}", joined.join(",")));
    }
    let mut out = Vec::new();
    if let Some(sub) = subcmd {
        out.push(sub);
    }
    out.extend(pre_opts);
    if !post_opts.is_empty() || !post_filters.is_empty() {
        out.push("--".to_string());
        out.extend(post_opts);
        out.extend(post_filters);
    }
    out.join("\x1f")
}

fn canonical_test_args(resolved_runner: &str, arr: &[JsonValue]) -> String {
    let raw_tokens: Vec<String> = arr
        .iter()
        .filter_map(JsonValue::as_str)
        .map(|s| norm_text(s, false))
        .filter(|s| !s.is_empty())
        .collect();
    match resolved_runner {
        "python3" => return canonical_python_test_args(&raw_tokens),
        "cargo" => return canonical_cargo_test_args(&raw_tokens),
        _ => {}
    }
    let mut out = Vec::with_capacity(raw_tokens.len());
    let mut skip_next = false;
    for tok in &raw_tokens {
        if skip_next {
            skip_next = false;
            continue;
        }
        let drop_solo = match resolved_runner {
            "go" => matches!(tok.as_str(), "-v" | "-json") || tok.starts_with("-parallel="),
            "npm" | "node" => {
                is_short_vq_cluster(tok)
                    || matches!(tok.as_str(), "-s" | "--silent" | "--quiet" | "--verbose")
                    || tok.starts_with("--test-reporter=")
                    || tok.starts_with("--color=")
                    || tok.starts_with("--test-concurrency=")
            }
            _ => false,
        };
        if drop_solo {
            continue;
        }
        let drop_with_val = match resolved_runner {
            "go" => tok == "-parallel",
            "npm" | "node" => matches!(
                tok.as_str(),
                "--test-reporter" | "--color" | "--test-concurrency"
            ),
            _ => false,
        };
        if drop_with_val {
            skip_next = true;
            continue;
        }
        out.push(tok.clone());
    }
    out.join("\x1f")
}

fn canonical_tool_dedup(tool: &str, args: &JsonValue) -> String {
    let mut parts = vec![tool.to_string()];
    if let Some(obj) = args.as_obj() {
        let resolved_runner = obj
            .get("runner")
            .and_then(JsonValue::as_str)
            .map(resolve_test_runner)
            .unwrap_or_default();
        for (k, v) in obj {
            if matches!(k.as_str(), "timeout_ms" | "max_results" | "screenshot_path") {
                continue;
            }
            let val_norm = match v {
                JsonValue::Str(s) if k == "runner" => resolve_test_runner(s),
                JsonValue::Str(s) => {
                    let lower = matches!(
                        k.as_str(),
                        "query" | "url" | "path" | "expected_text" | "goal"
                    );
                    norm_text(s, lower)
                }
                JsonValue::Array(arr) if k == "args" => {
                    if tool == "sandbox_test" {
                        canonical_test_args(&resolved_runner, arr)
                    } else {
                        arr.iter()
                            .filter_map(JsonValue::as_str)
                            .map(|s| norm_text(s, false))
                            .collect::<Vec<_>>()
                            .join("\x1f")
                    }
                }
                other => other.to_json_string(),
            };
            parts.push(format!("{k}={val_norm}"));
        }
    } else {
        parts.push(args.to_json_string());
    }
    parts.join("|")
}

fn award_verified_tool_xp(
    state_dir: Option<&std::path::Path>,
    docset_path: Option<&std::path::Path>,
    thread_id: &str,
    call: &crate::sandbox::AgentToolCall,
    output: &str,
    raw_test_verified: Option<bool>,
    task: Option<&JsonValue>,
) {
    let Some(dir) = state_dir else {
        return;
    };
    // Fail closed unless AUG_READONLY_GATE is exact ASCII "0" (XP-04).
    if !crate::daemon::progression::is_exact_zero_gate() {
        return;
    }
    let out_trimmed = output.trim();
    match call.tool.as_str() {
        "sandbox_test" => {
            let runner_raw = call
                .args
                .get("runner")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let resolved = resolve_test_runner(runner_raw);
            let argv: Vec<String> = call
                .args
                .get("args")
                .and_then(JsonValue::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(JsonValue::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let verified =
                raw_test_verified.unwrap_or_else(|| is_verified_test_run(&resolved, &argv, output));
            if !verified {
                return;
            }
            let dedup = canonical_tool_dedup("sandbox_test", &call.args);
            let summary = format!("verified sandbox_test {resolved}");
            if let Err(e) = crate::daemon::progression::record_verified_work_xp(
                dir,
                "task_confirmed",
                "coding_rust",
                &dedup,
                &summary,
            ) {
                eprintln!("progression xp skipped: {e}");
            }
        }
        "web_search" => {
            if out_trimmed.is_empty() || out_trimmed == "no public web results found" {
                return;
            }
            let dedup = canonical_tool_dedup("web_search", &call.args);
            if let Err(e) = crate::daemon::progression::record_verified_work_xp(
                dir,
                "task_confirmed",
                "research",
                &dedup,
                "verified web_search result",
            ) {
                eprintln!("progression xp skipped: {e}");
            }
        }
        "sandbox_browser_verify" => {
            if out_trimmed.is_empty() {
                return;
            }
            let dedup = canonical_tool_dedup("sandbox_browser_verify", &call.args);
            if let Err(e) = crate::daemon::progression::record_verified_work_xp(
                dir,
                "task_confirmed",
                "research",
                &dedup,
                "verified sandbox_browser_verify",
            ) {
                eprintln!("progression xp skipped: {e}");
            }
        }
        "memory_search" => {
            if out_trimmed.is_empty() || out_trimmed == "no matching verified memory records found"
            {
                return;
            }
            // Only credit verified docset lessons (never chat-turn self_episodes), require
            // substantive query-term overlap, and deduplicate by stable record identity (XP-02).
            let Some(doc_path) = docset_path else {
                return;
            };
            let Ok(records) = crate::live_spine::load_isolated_docset_records(doc_path) else {
                return;
            };
            let query_raw = call
                .args
                .get("query")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .trim();
            let query_terms: BTreeSet<String> = query_raw
                .split(|c: char| !c.is_ascii_alphanumeric())
                .map(|t| t.to_ascii_lowercase())
                .filter(|t| {
                    t.len() >= 3
                        && !matches!(
                            t.as_str(),
                            "the" | "and" | "for" | "with" | "that" | "this" | "from" | "what"
                                | "how" | "are" | "was" | "were" | "have" | "has"
                        )
                })
                .collect();
            if query_terms.is_empty() {
                return;
            }
            let mut returned_bullets: Vec<String> = Vec::new();
            let lines: Vec<&str> = output.lines().collect();
            let mut li = 0usize;
            while li < lines.len() {
                if let Some(first) = lines[li].trim().strip_prefix("- ") {
                    let mut combined = first.to_owned();
                    if lines
                        .get(li + 1)
                        .is_some_and(|next| next.trim() == "...[truncated]")
                    {
                        combined.push_str("\n...[truncated]");
                        li += 1;
                    }
                    let norm_b = norm_text(&combined, true);
                    if !norm_b.is_empty() {
                        returned_bullets.push(norm_b);
                    }
                }
                li += 1;
            }
            if returned_bullets.is_empty() {
                return;
            }
            let active_records = crate::live_spine::resolve_verified_active_records(&records);
            let mut candidates: Vec<(crate::memory_cascade::MemoryRecord, String, String)> =
                Vec::new();
            for rec in active_records.into_iter().filter(|r| r.verified) {
                let clean = crate::bridge::sanitize_public_memory_snippet(&rec.text);
                if clean.is_empty()
                    || crate::bridge::detect_output_identity_or_ip_leak(&clean).is_some()
                {
                    continue;
                }
                let (scrubbed, _) = crate::security::redact_secrets(&clean);
                let bullet = norm_text(&crate::sandbox::truncate_chars_clean(&scrubbed, 220), true);
                let norm_body = norm_text(&rec.text, true);
                let matches_query = norm_body
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|tok| query_terms.contains(tok));
                if matches_query {
                    candidates.push((rec, bullet, norm_body));
                }
            }
            if candidates.is_empty() {
                return;
            }
            // Select in cascade rank order and credit at most one distinct lesson per returned bullet (XP-02, XP-R2-04).
            let raw_recs: Vec<crate::memory_cascade::MemoryRecord> =
                candidates.iter().map(|(r, _, _)| r.clone()).collect();
            let cascade = crate::memory_cascade::run_memory_cascade(
                query_raw,
                &raw_recs,
                &crate::memory_cascade::CascadeConfig {
                    max_results: returned_bullets.len().clamp(1, 10),
                    max_context_chars: 1800,
                    min_score_milli: 0,
                    abstention_enabled: false,
                },
            );
            let mut ranked_indices: Vec<usize> = Vec::with_capacity(candidates.len());
            for hit in cascade.hits {
                if let Some(idx) = candidates.iter().position(|(r, _, _)| r.id == hit.record.id) {
                    if !ranked_indices.contains(&idx) {
                        ranked_indices.push(idx);
                    }
                }
            }
            for idx in 0..candidates.len() {
                if !ranked_indices.contains(&idx) {
                    ranked_indices.push(idx);
                }
            }
            let mut used_indices = BTreeSet::new();
            let mut seen_lessons = BTreeSet::new();
            for ret_bullet in &returned_bullets {
                let Some(idx) = ranked_indices.iter().copied().find(|&i| {
                    !used_indices.contains(&i) && candidates[i].1 == *ret_bullet
                }) else {
                    continue;
                };
                used_indices.insert(idx);
                let norm_body = &candidates[idx].2;
                let stable_id = format!("docset_lesson|{norm_body}");
                if seen_lessons.insert(stable_id.clone()) {
                    if let Err(e) = crate::daemon::progression::record_verified_work_xp(
                        dir,
                        "lesson_applied",
                        "memory",
                        &stable_id,
                        "verified memory lesson",
                    ) {
                        eprintln!("progression xp skipped: {e}");
                    }
                }
            }
        }
        "memory_save" => {
            let lesson_body = call
                .args
                .get("content")
                .or_else(|| call.args.get("text"))
                .or_else(|| call.args.get("lesson"))
                .and_then(JsonValue::as_str)
                .map(|s| norm_text(s, true))
                .unwrap_or_default();
            if lesson_body.is_empty() {
                return;
            }
            let dedup = format!("memory_record|{lesson_body}");
            if let Err(e) = crate::daemon::progression::record_verified_work_xp(
                dir,
                "lesson_applied",
                "memory",
                &dedup,
                "verified memory save",
            ) {
                eprintln!("progression xp skipped: {e}");
            }
        }
        "task_plan" => {
            let Some(doc) = task else {
                return;
            };
            let goal = doc
                .get("goal")
                .and_then(JsonValue::as_str)
                .map(|s| norm_text(s, true))
                .unwrap_or_default();
            let Some(steps) = doc.get("steps").and_then(JsonValue::as_array) else {
                return;
            };
            // Deduplicate completed steps by semantic goal + title (never step id) (XP-03).
            let mut seen_steps = BTreeSet::new();
            let thread_norm = norm_text(thread_id, true);
            for step in steps {
                if step.get("status").and_then(JsonValue::as_str) != Some("done") {
                    continue;
                }
                let title = step
                    .get("title")
                    .and_then(JsonValue::as_str)
                    .map(|s| norm_text(s, true))
                    .unwrap_or_default();
                let step_key = if !title.is_empty() {
                    title.clone()
                } else {
                    step.get("id")
                        .and_then(JsonValue::as_str)
                        .map(|s| norm_text(s, true))
                        .unwrap_or_default()
                };
                if step_key.is_empty() || !seen_steps.insert(step_key.clone()) {
                    continue;
                }
                let dedup = format!("task_plan_step|{thread_norm}|{goal}|{step_key}");
                let summary = format!("completed plan step: {step_key}");
                if let Err(e) = crate::daemon::progression::record_verified_work_xp(
                    dir,
                    "task_confirmed",
                    "reasoning",
                    &dedup,
                    &summary,
                ) {
                    eprintln!("progression xp skipped: {e}");
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod xp_parser_tests {
    use super::{canonical_tool_dedup, is_verified_test_run};
    use crate::daemon::progression::Object;
    use crate::security::JsonValue as J;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    fn test_call_args(runner: &str, args: &[&str]) -> J {
        let mut obj = Object::new();
        obj.insert("runner".into(), J::Str(runner.into()));
        obj.insert(
            "args".into(),
            J::Array(args.iter().map(|s| J::Str((*s).into())).collect()),
        );
        J::Object(obj)
    }

    #[test]
    fn skipped_and_verbose_and_multisummary_parsers() {
        // XP-R2-02: entirely skipped unittest or pytest must NOT earn XP.
        assert!(!is_verified_test_run(
            "python3",
            &svec(&["-m", "unittest", "test_skip.py"]),
            "----------------------------------------------------------------------\nRan 1 test in 0.000s\n\nOK (skipped=1)\n"
        ));
        assert!(!is_verified_test_run(
            "python3",
            &svec(&["-m", "pytest", "test_skip.py"]),
            "=== 1 skipped in 0.01s ===\n"
        ));
        // Mixed unittest (2 ran, 1 skipped => 1 real pass) DOES earn XP.
        assert!(is_verified_test_run(
            "python3",
            &svec(&["-m", "unittest", "-v", "test_mix.py"]),
            "test_a (test_mix.T.test_a) ... ok\ntest_b (test_mix.T.test_b) ... skipped 'x'\n\n----------------------------------------------------------------------\nRan 2 tests in 0.001s\n\nOK (skipped=1)\n"
        ));
        // XP-R2-05: verbose pytest and verbose unittest pass cleanly.
        assert!(is_verified_test_run(
            "python3",
            &svec(&["-m", "pytest", "-v", "test_ok.py"]),
            "test_ok.py::test_ok PASSED [100%]\n=== 1 passed in 0.01s ===\n"
        ));
        assert!(!is_verified_test_run(
            "python3",
            &svec(&["-m", "unittest", "-V"]),
            "Ran 1 test in 0.001s\n\nOK\n"
        ));
        // XP-R2-05: Cargo integration tests following 0-test unit crate summary.
        let cargo_multi = "\
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n\
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";
        assert!(is_verified_test_run("cargo", &svec(&["test", "--offline"]), cargo_multi));
        let cargo_empty = "\
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\
test result: ok. 0 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";
        assert!(!is_verified_test_run("cargo", &svec(&["test", "--offline"]), cargo_empty));
    }

    #[test]
    fn dedup_normalizes_display_flags_but_keeps_selectors() {
        let base = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "test_ok.py"]),
        );
        for v in [
            &["-m", "unittest", "-q", "test_ok.py"][..],
            &["-m", "unittest", "--quiet", "test_ok.py"][..],
            &["-m", "unittest", "-v", "test_ok.py"][..],
            &["-m", "unittest", "--verbose", "test_ok.py"][..],
            &["-m", "unittest", "-b", "test_ok.py"][..],
            &["-m", "unittest", "--buffer", "test_ok.py"][..],
            &["-m", "unittest", "-f", "-c", "test_ok.py"][..],
            &["-m", "unittest", "--failfast", "--catch", "test_ok.py"][..],
            &["-m", "unittest", "--locals", "test_ok.py"][..],
            &["-m", "unittest", "--durations=1", "test_ok.py"][..],
            &["-m", "unittest", "--durations", "2", "test_ok.py"][..],
            &["-m", "unittest", "-qbf", "test_ok.py"][..],
            &["-B", "-u", "-m", "unittest", "-vv", "test_ok.py"][..],
        ] {
            assert_eq!(base, canonical_tool_dedup("sandbox_test", &test_call_args("python", v)), "{v:?}");
        }
        let disc_short = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"]),
        );
        let disc_long = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "discover", "--start-directory", "tests", "--pattern=test_*.py"]),
        );
        let disc_other = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "discover", "-s", "other", "-p", "test_*.py"]),
        );
        assert_eq!(disc_short, disc_long);
        assert_ne!(disc_short, disc_other);
        let other = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "test_other.py"]),
        );
        assert_ne!(base, other);

        let pytest_base = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "pytest", "test_ok.py"]),
        );
        let pytest_opts = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args(
                "python3",
                &["-m", "pytest", "-q", "-s", "-l", "-x", "--tb=short", "--durations=5", "--maxfail=1", "--color=no", "test_ok.py"],
            ),
        );
        assert_eq!(pytest_base, pytest_opts);

        let cargo_base = canonical_tool_dedup("sandbox_test", &test_call_args("cargo", &["test", "--offline"]));
        for v in [
            &["test", "-q", "--offline", "--", "--nocapture"][..],
            &["test", "--offline", "--", "--show-output"][..],
            &["test", "--offline", "--", "--test-threads=1"][..],
            &["test", "--offline", "--", "--test-threads", "1"][..],
            &["test", "--offline", "-j", "1"][..],
            &["test", "--offline", "-j1"][..],
            &["test", "--offline", "--jobs", "2"][..],
            &["test", "--offline", "--jobs=2"][..],
            &["test", "--offline", "--no-fail-fast", "--locked", "--color", "never"][..],
            &["test"][..],
        ] {
            assert_eq!(cargo_base, canonical_tool_dedup("sandbox_test", &test_call_args("cargo", v)), "{v:?}");
        }
        let cargo_feat1 = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("cargo", &["test", "--offline", "--features", "b,a", "-p", "pkg"]),
        );
        let cargo_feat2 = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("cargo", &["test", "--package=pkg", "--features=a,b"]),
        );
        let cargo_feat_other = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("cargo", &["test", "--package", "pkg", "--features", "a"]),
        );
        assert_eq!(cargo_feat1, cargo_feat2);
        assert_eq!(
            cargo_feat1,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("cargo", &["test", "-ppkg", "--features", "a", "--features", "b"]),
            )
        );
        assert_eq!(
            cargo_feat1,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("cargo", &["test", "--package=pkg", "-F", "b,a", "--features=a"]),
            )
        );
        assert_eq!(
            cargo_feat1,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("cargo", &["test", "-p=pkg", "-Fa", "-Fb"]),
            )
        );
        assert_ne!(cargo_feat1, cargo_feat_other);

        let k_base = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "-k", "test_ok.Test.test_ok", "test_ok.py"]),
        );
        assert_eq!(
            k_base,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("python3", &["-m", "unittest", "-ktest_ok.Test.test_ok", "./test_ok.py"]),
            )
        );
        assert_eq!(
            k_base,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("python3", &["-m", "unittest", "test_ok.py", "-k=test_ok.Test.test_ok"]),
            )
        );
        for eq_k in [
            &["-m", "unittest", "-q", "-k", "test_ok.Test.test_ok", "test_ok.py"][..],
            &["-m", "unittest", "-qk", "test_ok.Test.test_ok", "test_ok.py"][..],
            &["-m", "unittest", "-qktest_ok.Test.test_ok", "test_ok.py"][..],
            &["-m", "unittest", "-vktest_ok.Test.test_ok", "test_ok.py"][..],
            &["-m", "unittest", "-bktest_ok.Test.test_ok", "test_ok.py"][..],
            &["-m", "unittest", "-fktest_ok.Test.test_ok", "test_ok.py"][..],
        ] {
            assert_eq!(k_base, canonical_tool_dedup("sandbox_test", &test_call_args("python3", eq_k)), "{eq_k:?}");
        }
        assert_ne!(
            k_base,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("python3", &["-m", "unittest", "-qktest_other", "test_ok.py"]),
            )
        );
        let disc_k = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "discover", "-s", "tests", "-p", "test_colors.py", "-k", "test_green"]),
        );
        for eq_d in [
            &["-m", "unittest", "discover", "--start-directory", "tests", "--pattern", "test_colors.py", "-ktest_green"][..],
            &["-m", "unittest", "discover", "tests", "test_colors.py", "-k", "test_green"][..],
            &["-m", "unittest", "discover", "-qstests", "-qptest_colors.py", "-vktest_green"][..],
            &["-m", "unittest", "discover", "./tests/", "test_colors.py", "-fktest_green"][..],
        ] {
            assert_eq!(disc_k, canonical_tool_dedup("sandbox_test", &test_call_args("python3", eq_d)), "{eq_d:?}");
        }
        assert_ne!(
            disc_k,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("python3", &["-m", "unittest", "discover", "-s", "tests", "-p", "test_colors.py", "-k", "test_blue"]),
            )
        );
        assert_eq!(
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover"])),
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-s", "./", "-p", "test*.py"])),
        );
        let pytest_node = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "pytest", "test_a.py::test_fn"]),
        );
        assert_eq!(
            pytest_node,
            canonical_tool_dedup(
                "sandbox_test",
                &test_call_args("python3", &["-m", "pytest", "./test_a.py::test_fn", "test_a.py::test_fn"]),
            )
        );
        assert_ne!(pytest_base, pytest_node);
        let cargo_sel = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("cargo", &["test", "--offline", "specific_fn"]),
        );
        assert_ne!(cargo_base, cargo_sel);
    }

    #[test]
    fn unittest_exact_table_and_star_collapse() {
        use super::{canonical_unittest_select_pattern, resolve_unittest_long_opt};
        for (abbr, full) in [
            ("--v", "--verbose"),
            ("--q", "--quiet"),
            ("--l", "--locals"),
            ("--d", "--durations"),
            ("--f", "--failfast"),
            ("--c", "--catch"),
            ("--b", "--buffer"),
            ("--s", "--start-directory"),
            ("--p", "--pattern"),
            ("--t", "--top-level-directory"),
        ] {
            assert_eq!(resolve_unittest_long_opt(abbr), Some(full), "{abbr}");
        }
        assert_eq!(resolve_unittest_long_opt("--color"), None);
        assert_eq!(resolve_unittest_long_opt("--no-header"), None);

        for raw in [
            "test_green",
            "*test_green*",
            "**test_green*",
            "*test_green**",
            "**test_green**",
            "***test_green***",
        ] {
            assert_eq!(canonical_unittest_select_pattern(raw), "*test_green*", "{raw}");
        }
        assert_eq!(canonical_unittest_select_pattern("[**]foo**bar"), "[**]foo*bar");
        assert_eq!(canonical_unittest_select_pattern("[!]*]foo**"), "[!]*]foo*");
        assert_eq!(canonical_unittest_select_pattern("[]**]foo**"), "[]**]foo*");
        assert_eq!(canonical_unittest_select_pattern("[*]"), "[*]");
        assert_eq!(canonical_unittest_select_pattern("unclosed[**foo"), "unclosed[*foo");
        assert_ne!(
            canonical_unittest_select_pattern("*test_green*"),
            canonical_unittest_select_pattern("*test_blue*"),
        );

        // XP-R9-01: discovery `-p` / `--pattern` / positional pattern collapses star runs
        // WITHOUT implicit `*...*` wrapping and preserves bracket expressions.
        let p_def = canonical_tool_dedup(
            "sandbox_test",
            &test_call_args("python3", &["-m", "unittest", "discover", "-k", "test_green"]),
        );
        for args in [
            &["-m", "unittest", "discover", "-p", "test*.py", "-k", "test_green"][..],
            &["-m", "unittest", "discover", "-p", "test**.py", "-k", "test_green"][..],
            &["-m", "unittest", "discover", "--pattern=test***.py", "-k", "test_green"][..],
            &["-m", "unittest", "discover", ".", "test****.py", "-k", "test_green"][..],
            &["-m", "unittest", "discover", "-p", "test*****.py", "-k", "test_green"][..],
        ] {
            assert_eq!(p_def, canonical_tool_dedup("sandbox_test", &test_call_args("python3", args)), "{args:?}");
        }
        assert_eq!(
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "other*.py"])),
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "other**.py"])),
        );
        assert_ne!(
            p_def,
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "other*.py", "-k", "test_green"])),
        );
        assert_eq!(
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "test[**]**.py"])),
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "test[**]*.py"])),
        );
        assert_ne!(
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "colors"])),
            canonical_tool_dedup("sandbox_test", &test_call_args("python3", &["-m", "unittest", "discover", "-p", "*colors*"])),
        );
    }
}
