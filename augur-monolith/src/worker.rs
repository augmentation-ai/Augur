// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

use std::collections::BTreeSet;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::bridge::{built_prompt_to_json, format_agent_step_prompt};
use crate::live_spine::{
    evaluate_heavy_query_offload, execute_raw_turn_on_backend,
    execute_sovereign_turn_with_cascade_and_stream, finalize_sovereign_reply,
    persist_completed_turn_canonical, preflight_existing_turn_commit_readonly,
    prepare_live_state_agent_context, prepare_live_state_cascade_prompt, verify_pass1b_bundle,
    TurnPreflightStatus, VerifiedSpineBundle, ENV_INFERENCE_SOCKET,
};
use crate::outreach::TurnCheckpointEmitter;
use crate::sandbox::{
    execute_allowlisted_tool, parse_agent_tool_call, resolve_sandbox_root, DEFAULT_AGENT_MAX_STEPS,
    HARD_CAP_AGENT_MAX_STEPS,
};
use crate::security::{
    is_readonly_gated, now_unix_s, require_writable_gate, strict_json_parse, JsonValue, Sha256,
};
use crate::{MonolithError, Result, MAX_STARTUP_PROMPT_CHARS, SCHEMA_MONOLITH};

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
                    return Err(MonolithError::invalid_input(
                        "missing --inference-socket value",
                    ));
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
                    MonolithError::policy_blocked(format!(
                        "invalid --max-steps integer: {}",
                        args[i]
                    ))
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

pub struct WorkerServer {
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
                Some(Arc::new(verify_pass1b_bundle(std::path::Path::new(
                    env_sd.trim(),
                ))?))
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            cfg,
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
            cfg,
            cancelled_turns: Arc::new(Mutex::new(BTreeSet::new())),
            spine,
        })
    }

    pub fn run_check(&self) -> Result<String> {
        let sandbox_ok = resolve_sandbox_root(self.cfg.sandbox_dir.as_deref())?.is_some();
        let max_steps = self.cfg.max_steps.unwrap_or(DEFAULT_AGENT_MAX_STEPS);
        let spine_run = self.spine.as_ref().map(|s| s.run_id.as_str()).unwrap_or("");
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
            "turn/run" => self.handle_turn_run_streaming(&id_raw, params, on_line),
            other => on_line(rpc_error(
                &id_raw,
                -32601,
                &format!("method not found: {other}"),
            )),
        }
    }

    fn handle_turn_run_streaming(
        &self,
        id_raw: &str,
        params: Option<&JsonValue>,
        on_line: &mut dyn FnMut(String),
    ) {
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
                    &format!(
                        "invalid non-integer max_steps (must be 1..={HARD_CAP_AGENT_MAX_STEPS})"
                    ),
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
                "refused write/persist while AUGUR_READ_ONLY is active (exit 64)",
            ));
            return;
        }

        let thread_id = obj
            .get("thread_id")
            .or_else(|| obj.get("threadId"))
            .or_else(|| obj.get("session_id"))
            .or_else(|| obj.get("sessionId"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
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
        let model = obj.get("model").and_then(|v| v.as_str());
        let reasoning_level = obj
            .get("reasoningLevel")
            .or_else(|| obj.get("reasoning_level"))
            .and_then(|v| v.as_str())
            .unwrap_or("medium");
        let force_heavy = obj.get("heavy").and_then(|v| v.as_bool()).unwrap_or(false);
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
        let effective_sock = self.cfg.inference_socket.as_deref().or(env_sock.as_deref());

        let preflight = if persist_req {
            match preflight_existing_turn_commit_readonly(
                self.cfg.state_dir.as_deref(),
                &thread_id,
                &turn_id,
                prompt_text,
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

        let mut streamed_deltas = false;
        let mut last_streamed_text = String::new();
        let mut tool_history: Vec<(String, String, String)> = Vec::new();
        let (built, mut reply, offload, backend_used, steps_taken) = match &preflight {
            TurnPreflightStatus::AlreadyCommitted {
                reply: cached_reply,
            } => {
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
            status @ (TurnPreflightStatus::New {} | TurnPreflightStatus::PartialMatch)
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
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/delta\",\"params\":{{\"turn_id\":\"{}\",\"delta\":\"{}\",\"text\":\"{}\"{}}}}}",
                        esc(&turn_id),
                        esc(delta),
                        esc(full_text),
                        rep_field
                    ));
                };
                let (cascade_res, outcome) = match execute_sovereign_turn_with_cascade_and_stream(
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
                (
                    cascade_res.built,
                    outcome.reply,
                    outcome.offload,
                    outcome.backend_used,
                    1usize,
                )
            }
            TurnPreflightStatus::New {} | TurnPreflightStatus::PartialMatch => {
                let agent_ctx = match prepare_live_state_agent_context(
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
                let tool_hint = if sandbox_root.is_some() {
                    Some("Scripted tools online: sandbox_list, sandbox_read, sandbox_write, sandbox_test, sandbox_exec, sandbox_browser_verify, memory_search (JSON {\"tool\":...,\"args\":...}).")
                } else {
                    Some("Scripted tools online: memory_search, sandbox_browser_verify (JSON {\"tool\":...,\"args\":...}).")
                };
                let mut step_cascade = format_agent_step_prompt(
                    &agent_ctx.base_input,
                    &agent_ctx.dynamic_cascade_records,
                    &agent_ctx.static_identity_records,
                    agent_ctx.dynamic_cap,
                    tool_hint,
                    &[],
                    true,
                );
                let mut emitter = TurnCheckpointEmitter::new(&turn_id, 0, max_steps * 2 + 4);
                let mut loop_done = None;

                for step in 1..=max_steps {
                    let prefix0_ok = step_cascade
                        .built
                        .messages
                        .first()
                        .is_some_and(|(_, c)| c == &expected_prefix0);
                    if step_cascade.built.kv_prefix_sha256 != expected_kv_sha
                        || !prefix0_ok
                        || step_cascade.built.total_chars > MAX_STARTUP_PROMPT_CHARS
                    {
                        on_line(rpc_error(
                            id_raw,
                            -32065,
                            "prompt invariant violation before inference step",
                        ));
                        return;
                    }
                    if stream_events {
                        if let Ok(Some(cp)) = emitter.emit(
                            &format!(
                                "Agent step {step} of {max_steps}: querying sovereign runtime"
                            ),
                            now_unix_s(),
                        ) {
                            on_line(cp.to_ndjson_event());
                        }
                    }

                    let outcome = match execute_raw_turn_on_backend(
                        self.spine.as_deref(),
                        &step_cascade.built,
                        prompt_text,
                        model,
                        reasoning_level,
                        force_heavy,
                        effective_sock,
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                            return;
                        }
                    };

                    let parsed_call = match parse_agent_tool_call(&outcome.reply) {
                        Ok(c) => c,
                        Err(e) => {
                            on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                            return;
                        }
                    };

                    if let Some(call) = parsed_call {
                        if step == max_steps {
                            on_line(rpc_error(
                                id_raw,
                                -32065,
                                &format!(
                                    "agent_max_steps_exceeded: step limit ({max_steps}) reached without final response"
                                ),
                            ));
                            return;
                        }
                        if stream_events {
                            if let Ok(Some(cp)) = emitter.emit(
                                &format!(
                                    "Agent step {step} of {max_steps}: executing scripted tool {}",
                                    call.tool
                                ),
                                now_unix_s(),
                            ) {
                                on_line(cp.to_ndjson_event());
                            }
                        }
                        let exec_res = match execute_allowlisted_tool(
                            &call,
                            self.cfg.sandbox_dir.as_deref(),
                            self.cfg.state_dir.as_deref(),
                            rpc_docset.as_deref(),
                            &thread_id,
                        ) {
                            Ok(r) => r,
                            Err(e) => {
                                on_line(rpc_error(id_raw, map_err_code(&e), &e.to_string()));
                                return;
                            }
                        };
                        tool_history.push((exec_res.tool, exec_res.summary, exec_res.output));
                        step_cascade = format_agent_step_prompt(
                            &agent_ctx.base_input,
                            &agent_ctx.dynamic_cascade_records,
                            &agent_ctx.static_identity_records,
                            agent_ctx.dynamic_cap,
                            tool_hint,
                            &tool_history,
                            true,
                        );
                        continue;
                    }

                    let guarded_reply = finalize_sovereign_reply(
                        self.spine.as_deref(),
                        outcome.reply,
                        &step_cascade.built,
                        prompt_text,
                        model,
                        reasoning_level,
                        force_heavy,
                        effective_sock,
                    );
                    if stream_events {
                        if let Ok(Some(cp)) = emitter.emit(
                            &format!("Completed sovereign response in {step} step(s)"),
                            now_unix_s(),
                        ) {
                            on_line(cp.to_ndjson_event());
                        }
                    }
                    loop_done = Some((
                        step_cascade.built,
                        guarded_reply,
                        outcome.offload,
                        outcome.backend_used,
                        step,
                    ));
                    break;
                }

                let Some(done_tuple) = loop_done else {
                    on_line(rpc_error(
                        id_raw,
                        -32065,
                        &format!(
                            "agent_max_steps_exceeded: no final answer within {max_steps} step(s)"
                        ),
                    ));
                    return;
                };
                done_tuple
            }
        };

        if persist_req && !matches!(preflight, TurnPreflightStatus::AlreadyCommitted { .. }) {
            match persist_completed_turn_canonical(
                self.cfg.state_dir.as_deref(),
                &thread_id,
                &turn_id,
                prompt_text,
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

        if stream_events {
            on_line(format!(
                "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/event\",\"params\":{{\"turn_id\":\"{}\",\"stage\":\"sovereign_spine\",\"offload_target\":\"{}\",\"backend_used\":\"{}\",\"spine_verified\":{},\"agent_steps\":{}}}}}",
                esc(&turn_id),
                esc(&offload.offload_target),
                esc(&backend_used),
                self.spine.is_some(),
                steps_taken
            ));
            if !streamed_deltas || last_streamed_text != reply {
                let rep_field = if streamed_deltas {
                    ",\"replace\":true"
                } else {
                    ""
                };
                on_line(format!(
                    "{{\"jsonrpc\":\"2.0\",\"method\":\"turn/delta\",\"params\":{{\"turn_id\":\"{}\",\"delta\":\"{}\",\"text\":\"{}\"{}}}}}",
                    esc(&turn_id),
                    esc(&reply),
                    esc(&reply),
                    rep_field
                ));
            }
        }

        let prompt_json = built_prompt_to_json(&built).to_json_string();
        let offload_json = offload.to_json_value().to_json_string();
        let tool_calls_json = JsonValue::Array(
            tool_history
                .iter()
                .map(|(t, _, _)| JsonValue::Str(t.clone()))
                .collect(),
        )
        .to_json_string();
        let spine_run_id = self.spine.as_ref().map(|s| s.run_id.as_str()).unwrap_or("");
        on_line(rpc_ok(
            id_raw,
            &format!(
                "{{\"turn_id\":\"{}\",\"text\":\"{}\",\"reply\":\"{}\",\"backend_used\":\"{}\",\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0,\"spine_verified\":{},\"spine_run_id\":\"{}\",\"heavy_offload\":{},\"prompt_envelope\":{},\"persisted\":{},\"agent_steps\":{},\"tool_calls\":{}}}",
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
    }

    pub fn serve_stdio(&self) -> Result<()> {
        if self.cfg.check_only {
            println!("{}", self.run_check()?);
            return Ok(());
        }
        const MAX_RPC_LINE_BYTES: usize = 1024 * 1024;
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = stdin.lock();
        let mut out = stdout.lock();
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
            let mut write_err: Option<io::Error> = None;
            self.handle_rpc_line_streaming(&line, &mut |resp| {
                if write_err.is_none() {
                    if let Err(e) = writeln!(out, "{resp}").and_then(|_| out.flush()) {
                        write_err = Some(e);
                    }
                }
            });
            if let Some(e) = write_err {
                return Err(e.into());
            }
        }
        Ok(())
    }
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
