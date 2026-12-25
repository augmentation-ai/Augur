// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur::team_bus;

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;

use augur::bridge::{built_prompt_to_json, offline_sovereign_reply};
use augur::bus_tap::{distill_board_to_corpus_dir, tap_bus_jsonl_readonly};
use augur::daemon::{
    check_resident_backend, run_consolidate_hook, run_resident_daemon, status_resident_daemon,
    ResidentDaemonConfig, ENV_ENABLE_SLEEP_RSI,
};
use augur::head::{head_status_map, SovereignHeadState};
use augur::live_spine::{
    execute_sovereign_turn_with_cascade, prepare_live_state_cascade_prompt,
    resolve_configured_spine_dir, run_spine_learning_cycle, SpineCycleConfig,
    ENV_INFERENCE_SOCKET,
};
use augur::mesh::{MeshRegistry, MeshRole};
use augur::outreach::{
    evaluate_and_dispatch_locked, resolve_delivery_from_env, strict_live_gate_open,
    validate_thread_id, ConsoleOutreachDispatcher, DispatchStatus, OutreachDelivery,
    OutreachPolicy, OutreachPriority, OutreachSignal, TurnCheckpointEmitter,
    DEFAULT_DELIVERY_TIMEOUT_MS, DEFAULT_OUTREACH_THREAD,
};
use augur::security::{
    is_readonly_gated, now_unix_s, require_writable_gate, sha256_file_hex, JsonValue,
};
use augur::trainer::{
    compiled_features, gpu_trainer_status, CpuReferenceTrainer, GpuTrainerBackend,
    GraduationGate, GraduationMetrics, TrainBudget,
};
use augur::worker::{parse_worker_args, WorkerServer};
use augur::{COMPILED_MODULES, RECALL_K, SCHEMA_MONOLITH, STATIC_KV_SYSTEM_PREFIX_SHA256};

fn print_usage() {
    eprintln!(
        "augur (native Rust monolith)\n\
         Subcommands: worker | reflex-distill | daemon | spine-cycle | head | infer | bus-tap | bridge | mesh | outreach | train | imprint | consolidate | health | version"
    );
}

fn cmd_health() -> i32 {
    let exe_sha = env::current_exe()
        .ok()
        .and_then(|p| sha256_file_hex(&p).ok())
        .unwrap_or_else(|| "unknown".to_string());
    let features = compiled_features()
        .iter()
        .map(|f| format!("\"{f}\""))
        .collect::<Vec<_>>()
        .join(",");
    let modules = COMPILED_MODULES
        .iter()
        .map(|m| format!("\"{m}\""))
        .collect::<Vec<_>>()
        .join(",");
    let st = gpu_trainer_status();
    println!(
        "{{\"ok\":true,\"schema\":\"{}\",\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0,\"recall_k\":{},\"kv_prefix_sha256\":\"{}\",\"readonly_gated\":{},\"features\":[{}],\"gpu_trainer_backend\":\"{}\",\"gpu_trainer_available\":{},\"cpu_trainer_available\":{},\"gpu_library_detected\":{},\"compiled_modules\":[{}],\"binary_sha256\":\"{}\"}}",
        SCHEMA_MONOLITH,
        RECALL_K,
        STATIC_KV_SYSTEM_PREFIX_SHA256,
        is_readonly_gated(),
        features,
        st.backend_name,
        st.gpu_trainer_available,
        st.cpu_trainer_available,
        st.library_detected,
        modules,
        exe_sha
    );
    0
}

/// Validate the small local configuration before any model, listener or worker thread starts.
fn configure_voice(
    path: Option<&std::path::Path>,
    live: bool,
    sandbox: &mut Option<PathBuf>,
    steps: &mut Option<usize>,
) -> augur::Result<()> {
    use augur::live_spine::*;
    use augur::security::{assert_isolated_store_path, strict_json_parse, O_NOFOLLOW_FLAG};
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    let invalid =
        || augur::MonolithError::policy_blocked("invalid local startup voice configuration");
    let mut vars = BTreeMap::new();
    if let Some(path) = path {
        let path = assert_isolated_store_path(path)?;
        const CAP: u64 = 65536;
        if !path
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() <= CAP)
        {
            return Err(invalid());
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG | 0o4000) // Linux O_NONBLOCK
            .open(&path)
            .map_err(|_| invalid())?;
        let meta = file.metadata().map_err(|_| invalid())?;
        if !meta.is_file()
            || meta.nlink() != 1
            || meta.len() > CAP
            || meta.mode() & 0o022 != 0
            || meta.uid() != std::fs::metadata("/proc/self")?.uid()
        {
            return Err(invalid());
        }
        let mut data = String::new();
        file.take(CAP + 1)
            .read_to_string(&mut data)
            .map_err(|_| invalid())?;
        if data.len() as u64 != meta.len() {
            return Err(invalid());
        }
        let doc = strict_json_parse(&data).map_err(|_| invalid())?;
        let cfg = doc.as_obj().ok_or_else(invalid)?;
        let number = |name, lo, hi| -> augur::Result<Option<i64>> {
            cfg.get(name)
                .map(|j| {
                    j.as_i64()
                        .filter(|v| (lo..=hi).contains(v))
                        .ok_or_else(invalid)
                })
                .transpose()
        };
        let url = cfg
            .get("url")
            .and_then(JsonValue::as_str)
            .ok_or_else(invalid)?;
        augur::daemon::validate_voice_url(url)?;
        vars.insert(ENV_STARTUP_LLM_URL, url.to_string());
        if let Some(value) = cfg.get("egress_bridge_url") {
            let key = augur::sandbox::ENV_EGRESS_BRIDGE_URL;
            let bridge = augur::sandbox::validate_egress_bridge_url(value.as_str().ok_or_else(invalid)?)?;
            if env::var_os(key).is_none() {
                vars.insert(key, bridge);
            }
        }
        if let Some(model) = cfg.get("model") {
            let model = model.as_str().ok_or_else(invalid)?;
            vars.insert(
                ENV_STARTUP_LLM_MODEL,
                augur::security::validate_model_identifier_policy_safe(model)?,
            );
        }
        for (key, expected) in [
            ("owner_context_ro", true),
            ("allow_paid_api", false),
            ("enabled", true),
        ] {
            if cfg.get(key).is_some_and(|v| v.as_bool() != Some(expected)) {
                return Err(invalid());
            }
        }
        if let Some(n) = number(
            "max_tokens",
            MIN_STARTUP_MAX_TOKENS as i64,
            MAX_STARTUP_MAX_TOKENS as i64,
        )? {
            vars.insert(ENV_STARTUP_MAX_TOKENS, n.to_string());
        }
        if let Some(n) = number("timeout_s", 1, 180)? {
            vars.insert("AUGUR_STARTUP_LLM_TIMEOUT_S", n.to_string());
        }
        if let Some(n) = number("max_steps", 1, 64)? {
            if steps.is_none() && env::var_os("AUGUR_MAX_STEPS").is_none() {
                *steps = Some(n as usize);
            }
        }
        if let Some(dir) = cfg.get("sandbox_dir") {
            let dir = PathBuf::from(dir.as_str().ok_or_else(invalid)?);
            if sandbox.is_none() && env::var_os("AUGUR_SANDBOX_DIR").is_none() {
                *sandbox = Some(dir);
            }
        }
    }
    if live || path.is_some() {
        if env::var_os("AUGUR_OWNER_CONTEXT_RO").is_some_and(|v| v != "1" && v != "true")
            || env::var_os("AUGUR_ALLOW_PAID_API").is_some_and(|v| v != "0" && v != "false")
        {
            return Err(invalid());
        }
        vars.insert("AUGUR_OWNER_CONTEXT_RO", "1".into());
        vars.insert("AUGUR_ALLOW_PAID_API", "0".into());
        let timeout = "AUGUR_STARTUP_LLM_TIMEOUT_S";
        if let Some(raw) = vars
            .get(timeout)
            .cloned()
            .or_else(|| env::var_os(timeout).map(|s| s.to_string_lossy().into_owned()))
        {
            let seconds = raw
                .parse::<u64>()
                .ok()
                .filter(|n| (1..=180).contains(n))
                .ok_or_else(invalid)?;
            vars.insert(ENV_MONOLITH_TIMEOUT_MS, (seconds * 1000).to_string());
        }
        // Only the single-threaded CLI bootstrap mutates its own environment.
        for (k, v) in vars {
            env::set_var(k, v);
        }
        resolve_startup_max_tokens()?;
        resolve_startup_temperature()?;
        resolve_startup_top_p()?;
        if let Some(model) = env::var_os(ENV_STARTUP_LLM_MODEL) {
            augur::security::validate_model_identifier_policy_safe(
                model.to_str().ok_or_else(invalid)?,
            )?;
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(2);
    }
    let sub = args[1].as_str();
    let mut rest = args[2..].to_vec();
    if matches!(sub, "worker" | "daemon") {
        if let Some(i) = rest.iter().position(|v| v == "--reflex-key-path") {
            if rest.get(i + 1).is_none_or(|v| v.starts_with("--")) {
                std::process::exit(65);
            }
            // Only the path is configured, before any worker thread starts.
            env::set_var("AUGUR_REFLEX_KEY_PATH", &rest[i + 1]);
            rest.drain(i..=i + 1);
        }
    }
    let rest = rest.as_slice();

    let rc = match sub {
        "reflex-distill" => match augur::worker::reflex_distill(rest) {
            Ok(()) => { println!("verified reflex saved"); 0 }
            Err(e) => { eprintln!("reflex distillation refused"); e.exit_code }
        },
        "team-bus" => team_bus::run(rest),
        "version" | "--version" => {
            println!("augur 0.1.0 (rust-monolith, Apache-2.0)");
            0
        }
        "health" => cmd_health(),
        "worker" => match parse_worker_args(rest).and_then(WorkerServer::new) {
            Ok(srv) => match srv.serve_stdio() {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("worker error: {e}");
                    e.exit_code
                }
            },
            Err(e) => {
                eprintln!("worker init error: {e}");
                e.exit_code
            }
        },
        "head" => {
            let mut st = SovereignHeadState::default();
            let _ = st.living_tick(0.5);
            let m = head_status_map(&st);
            println!(
                "{{\"device\":\"mid_range_mobile\",\"readonly_gated\":{},\"head\":{}}}",
                is_readonly_gated(),
                JsonValue::Object(m).to_json_string()
            );
            0
        }
        "bridge" => {
            let mut state_dir: Option<PathBuf> = None;
            let mut docset_path: Option<PathBuf> = None;
            let mut thread_id = "default".to_string();
            let mut prompt_words: Vec<String> = Vec::new();
            let mut i = 0usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--state-dir" if i + 1 < rest.len() => {
                        i += 1;
                        state_dir = Some(PathBuf::from(&rest[i]));
                    }
                    "--docset" if i + 1 < rest.len() => {
                        i += 1;
                        docset_path = Some(PathBuf::from(&rest[i]));
                    }
                    "--thread-id" if i + 1 < rest.len() => {
                        i += 1;
                        thread_id = rest[i].clone();
                    }
                    _ => prompt_words.push(rest[i].clone()),
                }
                i += 1;
            }
            let prompt = prompt_words.join(" ");
            let p = if prompt.is_empty() { "status" } else { &prompt };
            let cascade_res = prepare_live_state_cascade_prompt(
                docset_path.as_deref(),
                state_dir.as_deref(),
                &thread_id,
                p,
            );
            match cascade_res {
                Ok(res) => {
                    let self_cnt = res
                        .cascade
                        .hits
                        .iter()
                        .filter(|h| h.record.plane == augur::memory_cascade::MemoryPlane::SelfEpisode)
                        .count();
                    let ws_ro_cnt = res.cascade.hits.len().saturating_sub(self_cnt);
                    let reply = offline_sovereign_reply(p, self_cnt, ws_ro_cnt);
                    let mut obj = BTreeMap::new();
                    obj.insert("prompt".to_string(), built_prompt_to_json(&res.built));
                    obj.insert("reply".to_string(), JsonValue::Str(reply));
                    obj.insert(
                        "abstention_guard_active".to_string(),
                        JsonValue::Bool(res.abstention_guard_active),
                    );
                    obj.insert(
                        "cascade_hits".to_string(),
                        JsonValue::Int(res.cascade.hits.len() as i64),
                    );
                    println!("{}", JsonValue::Object(obj).to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("bridge error: {e}");
                    e.exit_code
                }
            }
        }
        "bus-tap" => {
            let mut board: Option<PathBuf> = None;
            let mut max_events = 20usize;
            let mut append_dir: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--board" if i + 1 < rest.len() => {
                        i += 1;
                        board = Some(PathBuf::from(&rest[i]));
                    }
                    "--limit" if i + 1 < rest.len() => {
                        i += 1;
                        max_events = rest[i].parse().unwrap_or(20);
                    }
                    "--append-distill-dir" if i + 1 < rest.len() => {
                        i += 1;
                        append_dir = Some(PathBuf::from(&rest[i]));
                    }
                    _ => {}
                }
                i += 1;
            }
            if let Some(dir) = append_dir {
                if let Some(bp) = board {
                    match distill_board_to_corpus_dir(&bp, &dir, max_events) {
                        Ok(run_res) => {
                            println!("{}", run_res.to_json_string());
                            0
                        }
                        Err(e) => {
                            eprintln!("bus-tap append error: {e}");
                            e.exit_code
                        }
                    }
                } else {
                    eprintln!("bus-tap error: --append-distill-dir requires --board <path>");
                    2
                }
            } else if let Some(bp) = board {
                match tap_bus_jsonl_readonly(&bp, max_events) {
                    Ok(lessons) => {
                        println!("{{\"lessons\":{}}}", lessons.len());
                        0
                    }
                    Err(e) => {
                        eprintln!("bus-tap error: {e}");
                        e.exit_code
                    }
                }
            } else {
                println!("{{\"lessons\":0,\"readonly\":true}}");
                0
            }
        }
        "mesh" => {
            let mut reg = MeshRegistry::default();
            match reg.register_card(
                "local-host",
                MeshRole::Contributor,
                "http://127.0.0.1:8080",
                16,
                false,
                false,
            ) {
                Ok(_) => {
                    println!("{}", reg.summary_json().to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("mesh error: {e}");
                    e.exit_code
                }
            }
        }
        "outreach" => {
            let mut write_dir: Option<PathBuf> = None;
            let mut thread_id = std::env::var("AUGUR_OUTREACH_THREAD_ID")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| DEFAULT_OUTREACH_THREAD.to_string());
            let mut category: Option<String> = None;
            let mut summary: Option<String> = None;
            let mut fingerprint: Option<String> = None;
            let mut http_url: Option<String> = None;
            let mut token_file: Option<PathBuf> = None;
            let mut delivery_bin: Option<PathBuf> = None;
            let mut urgent = false;
            let mut live_flag = false;
            let mut dry_flag = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--write-dir" if i + 1 < rest.len() => {
                        i += 1;
                        write_dir = Some(PathBuf::from(&rest[i]));
                    }
                    "--thread" if i + 1 < rest.len() => {
                        i += 1;
                        thread_id = rest[i].clone();
                    }
                    "--category" if i + 1 < rest.len() => {
                        i += 1;
                        category = Some(rest[i].clone());
                    }
                    "--summary" if i + 1 < rest.len() => {
                        i += 1;
                        summary = Some(rest[i].clone());
                    }
                    "--fingerprint" if i + 1 < rest.len() => {
                        i += 1;
                        fingerprint = Some(rest[i].clone());
                    }
                    "--http-url" if i + 1 < rest.len() => {
                        i += 1;
                        http_url = Some(rest[i].clone());
                    }
                    "--token-file" if i + 1 < rest.len() => {
                        i += 1;
                        token_file = Some(PathBuf::from(&rest[i]));
                    }
                    "--delivery-bin" if i + 1 < rest.len() => {
                        i += 1;
                        delivery_bin = Some(PathBuf::from(&rest[i]));
                    }
                    "--urgent" => urgent = true,
                    "--live" => live_flag = true,
                    "--dry-run" => dry_flag = true,
                    unknown => {
                        eprintln!("outreach error: unknown or incomplete option: {unknown}");
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            if live_flag && dry_flag {
                eprintln!("outreach error: conflicting --live and --dry-run flags");
                std::process::exit(2);
            }
            if let Err(e) = validate_thread_id(&thread_id) {
                eprintln!("outreach error: {e}");
                std::process::exit(2);
            }
            let Some(summary_text) = summary.filter(|s| !s.trim().is_empty()) else {
                eprintln!(
                    "usage: augur outreach --summary <text> [--thread <id>] [--category <cat>] [--urgent] [--write-dir <dir>] [--live|--dry-run] [--http-url <url> [--token-file <path>] | --delivery-bin <path>]"
                );
                std::process::exit(2);
            };
            let env_live = std::env::var_os("AUGUR_OUTREACH_LIVE").is_some_and(|v| v == "1");
            let want_live = !dry_flag && (live_flag || env_live);
            if want_live && !strict_live_gate_open() {
                eprintln!("outreach error: AUG_READONLY_GATE must be exact '0' for --live");
                std::process::exit(64);
            }
            if write_dir.is_some() && !strict_live_gate_open() {
                eprintln!("outreach error: AUG_READONLY_GATE must be exact '0' for --write-dir");
                std::process::exit(64);
            }
            if want_live && write_dir.is_none() {
                eprintln!("outreach error: --write-dir <dir> is required for --live outreach");
                std::process::exit(2);
            }
            let policy = OutreachPolicy {
                dry_run: !want_live,
                ..OutreachPolicy::default()
            };
            let eff_category = category.unwrap_or_else(|| {
                if urgent {
                    "invariant_emergency".to_string()
                } else {
                    "discovery".to_string()
                }
            });
            let eff_fp = fingerprint.unwrap_or_else(|| {
                format!(
                    "{eff_category}:{}",
                    &augur::security::Sha256::digest_hex(summary_text.as_bytes())[..16]
                )
            });
            let sig = OutreachSignal {
                category: eff_category,
                priority: if urgent {
                    OutreachPriority::Urgent
                } else {
                    OutreachPriority::Checkin
                },
                target_thread: thread_id,
                summary: summary_text,
                fingerprint: eff_fp,
            };
            let now_s = now_unix_s();
            let mut emitter = TurnCheckpointEmitter::new("cli", 0, 2);
            let _ = emitter.emit("Evaluated proactive outreach gate", now_s);
            let delivery = if let Some(url) = http_url {
                OutreachDelivery::Http {
                    url,
                    token_file,
                    timeout_ms: DEFAULT_DELIVERY_TIMEOUT_MS,
                }
            } else if let Some(bin) = delivery_bin {
                OutreachDelivery::Command {
                    bin,
                    timeout_ms: DEFAULT_DELIVERY_TIMEOUT_MS,
                }
            } else if want_live {
                resolve_delivery_from_env()
            } else {
                OutreachDelivery::None
            };
            let target_dir = write_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("/tmp/augur-dry"));
            match ConsoleOutreachDispatcher::with_delivery(delivery, false, !want_live)
                .and_then(|d| {
                    evaluate_and_dispatch_locked(&target_dir, &policy, &sig, now_s, &d, || true)
                }) {
                Ok((_dec, rec)) => {
                    if let Some(ref ae) = rec.audit_error {
                        eprintln!("outreach audit error: {ae}");
                    }
                    println!("{}", rec.payload);
                    if matches!(
                        rec.status,
                        DispatchStatus::DeliveryError | DispatchStatus::DeliveryUncertain
                    ) || rec.audit_error.is_some()
                    {
                        1
                    } else {
                        0
                    }
                }
                Err(e) => {
                    eprintln!("outreach dispatch error: {e}");
                    e.exit_code
                }
            }
        }
        "train" | "imprint" => {
            let mut out_dir: Option<PathBuf> = None;
            let mut backend = "cpu";
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--out-dir" if i + 1 < rest.len() => {
                        i += 1;
                        out_dir = Some(PathBuf::from(&rest[i]));
                    }
                    "--backend" if i + 1 < rest.len() => {
                        i += 1;
                        backend = match rest[i].as_str() {
                            "cuda" => "cuda",
                            _ => "cpu",
                        };
                    }
                    _ => {}
                }
                i += 1;
            }
            let budget = TrainBudget::default();
            let gate = GraduationGate::default();
            let metrics = GraduationMetrics {
                final_loss: 1.4,
                max_repetition_ratio: 0.04,
                heldout_iq_score: 0.85,
            };
            let rows = 2usize;
            let cols = 64usize;
            let weights = vec![0.25f32; rows * cols];
            let activations = vec![1.0f32; cols];

            if backend == "cuda" {
                #[cfg(feature = "cuda")]
                {
                    let cuda_b = augur::trainer::LibtorchCudaBackend;
                    let dir = out_dir.unwrap_or_else(|| PathBuf::from("/tmp/augur-train-cuda"));
                    match cuda_b.train_and_export_block(
                        &dir,
                        "blk_0",
                        0,
                        "gate_proj",
                        &weights,
                        &activations,
                        rows,
                        cols,
                        64,
                        4,
                        &budget,
                        &gate,
                        &metrics,
                    ) {
                        Ok(res) => {
                            println!("{{\"ok\":true,\"bin_sha256\":\"{}\"}}", res.bin_sha256);
                            0
                        }
                        Err(e) => {
                            eprintln!("cuda backend failed closed: {e}");
                            e.exit_code
                        }
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (&budget, &gate, &metrics, &weights, &activations, &out_dir);
                    eprintln!("cuda_backend_unavailable: rebuild with --features cuda");
                    65
                }
            } else {
                let trainer = CpuReferenceTrainer;
                if let Some(dir) = out_dir {
                    match trainer.train_and_export_block(
                        &dir,
                        "blk_0",
                        0,
                        "gate_proj",
                        &weights,
                        &activations,
                        rows,
                        cols,
                        64,
                        4,
                        &budget,
                        &gate,
                        &metrics,
                    ) {
                        Ok(res) => {
                            println!(
                                "{{\"ok\":true,\"backend\":\"{}\",\"roundtrip_ok\":{},\"max_abs_error\":{},\"bin_sha256\":\"{}\"}}",
                                res.backend_used, res.roundtrip_ok, res.max_abs_error, res.bin_sha256
                            );
                            0
                        }
                        Err(e) => {
                            eprintln!("train export error: {e}");
                            e.exit_code
                        }
                    }
                } else {
                    println!(
                        "{{\"ok\":true,\"backend\":\"{}\",\"dry_run\":true,\"readonly_gated\":{}}}",
                        trainer.name(),
                        is_readonly_gated()
                    );
                    0
                }
            }
        }
        "consolidate" => {
            let mut state_dir = PathBuf::from("/tmp/augur-consolidate-dry");
            let mut dry_run = true;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--state-dir" if i + 1 < rest.len() => {
                        i += 1;
                        state_dir = PathBuf::from(&rest[i]);
                    }
                    "--apply" => dry_run = false,
                    _ => {}
                }
                i += 1;
            }
            match run_consolidate_hook(&state_dir, dry_run) {
                Ok(json) => {
                    println!("{json}");
                    0
                }
                Err(e) => {
                    eprintln!("consolidate error: {e}");
                    e.exit_code
                }
            }
        }
        "infer" => {
            if rest.is_empty() {
                println!(
                    "{{\"ok\":true,\"page_size\":{},\"q4_spine_budget_mb\":{}}}",
                    augur::infer::os_page_size(),
                    augur::infer::Q4SpineBudget::new(512 * 1024 * 1024).max_resident_bytes
                        / (1024 * 1024)
                );
                0
            } else {
                let mut infer_sock: Option<PathBuf> = None;
                let mut prompt_val: Option<String> = None;
                let mut shutdown_req = false;
                let mut bad_arg: Option<String> = None;
                let mut i = 0usize;
                while i < rest.len() {
                    match rest[i].as_str() {
                        "--inference-socket" if i + 1 < rest.len() => {
                            i += 1;
                            infer_sock = Some(PathBuf::from(&rest[i]));
                        }
                        "--prompt" if i + 1 < rest.len() => {
                            i += 1;
                            prompt_val = Some(rest[i].clone());
                        }
                        "--shutdown" => {
                            shutdown_req = true;
                        }
                        other => {
                            bad_arg = Some(format!("unknown infer arg: {other}"));
                            break;
                        }
                    }
                    i += 1;
                }
                if let Some(msg) = bad_arg {
                    eprintln!("infer arg error: {msg}");
                    2
                } else if shutdown_req {
                    if let Err(e) = require_writable_gate("infer --shutdown") {
                        eprintln!("infer shutdown blocked: {e}");
                        e.exit_code
                    } else {
                        let env_sock = std::env::var(ENV_INFERENCE_SOCKET)
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .map(PathBuf::from);
                        let eff_sock = infer_sock.as_deref().or(env_sock.as_deref());
                        match eff_sock {
                            Some(sp) => match augur::live_spine::invoke_unix_socket_shutdown(sp) {
                                Ok(res) => {
                                    println!("{}", res.to_json_string());
                                    0
                                }
                                Err(e) => {
                                    eprintln!("infer shutdown error: {e}");
                                    e.exit_code
                                }
                            },
                            None => {
                                eprintln!("infer arg error: --shutdown requires --inference-socket or AUGUR_INFERENCE_SOCKET");
                                2
                            }
                        }
                    }
                } else {
                    let p_text = prompt_val.unwrap_or_else(|| "Hello Augur".to_string());
                    let env_sock = std::env::var(ENV_INFERENCE_SOCKET)
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from);
                    let eff_sock = infer_sock.as_deref().or(env_sock.as_deref());
                    match execute_sovereign_turn_with_cascade(
                        None,
                        &p_text,
                        None,
                        None,
                        "medium",
                        false,
                        eff_sock,
                    ) {
                        Ok((cascade_res, res)) => {
                            let mut obj = std::collections::BTreeMap::new();
                            obj.insert("ok".to_string(), JsonValue::Bool(true));
                            obj.insert(
                                "backend_used".to_string(),
                                JsonValue::Str(res.backend_used),
                            );
                            if let Some(ms) = res.router.ttft_ms {
                                obj.insert("first_token_ms".into(), JsonValue::Int(ms));
                            }
                            if let Some(router) = res.router.to_json_value() {
                                obj.insert("router".into(), router);
                            }
                            obj.insert("reply".to_string(), JsonValue::Str(res.reply));
                            obj.insert(
                                "abstention_guard_active".to_string(),
                                JsonValue::Bool(cascade_res.abstention_guard_active),
                            );
                            obj.insert(
                                "cascade_hits".to_string(),
                                JsonValue::Int(cascade_res.cascade.hits.len() as i64),
                            );
                            println!("{}", JsonValue::Object(obj).to_json_string());
                            0
                        }
                        Err(e) => {
                            eprintln!("infer error: {e}");
                            e.exit_code
                        }
                    }
                }
            }
        }
        "daemon" => {
            if rest.is_empty() {
                println!(
                    "{{\"ok\":true,\"daemon_mode\":\"sovereign_loop\",\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0,\"readonly_gated\":{},\"paid_api\":false}}",
                    is_readonly_gated()
                );
                0
            } else {
                let mut action = "status";
                let mut status_bind = None;
                let mut state_dir: Option<PathBuf> = None;
                let mut spine_dir: Option<PathBuf> = None;
                let mut sock_path: Option<PathBuf> = None;
                let mut infer_sock: Option<PathBuf> = None;
                let mut voice: Option<PathBuf> = None;
                let mut sandbox_dir = None;
                let mut max_steps = None;
                let mut tick_ms: u64 = 15_000;
                let mut idle_step_timeout_s = None;
                let mut idle_think_interval_s = None;
                let mut max_conns: Option<usize> = None;
                let mut max_ticks: Option<u64> = None;
                let mut sleep_rsi_enabled = std::env::var(ENV_ENABLE_SLEEP_RSI)
                    .ok()
                    .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
                let mut sleep_rsi_board: Option<PathBuf> = None;
                let mut sleep_rsi_interval_ms: u64 = 60_000;
                let mut sleep_rsi_limit: usize = 50;
                let mut bad_flag: Option<String> = None;
                let mut i = 0usize;
                while i < rest.len() {
                    match rest[i].as_str() {
                        "start" => action = "start",
                        "--status-bind" => {
                            if status_bind.is_some() || i + 1 >= rest.len() || rest[i + 1].starts_with('-') {
                                eprintln!("daemon requires one address after --status-bind");
                                std::process::exit(65);
                            }
                            i += 1;
                            status_bind = Some(rest[i].clone());
                        }
                        "status" => action = "status",
                        "--check" | "check" => action = "check",
                        "--state-dir" if i + 1 < rest.len() => {
                            i += 1;
                            state_dir = Some(PathBuf::from(&rest[i]));
                        }
                        "--startup-voice" if i + 1 < rest.len() && voice.is_none() => {
                            i += 1;
                            voice = Some(PathBuf::from(&rest[i]));
                        }
                        "--spine-dir" if i + 1 < rest.len() && spine_dir.is_none() => {
                            i += 1;
                            spine_dir = Some(PathBuf::from(&rest[i]));
                        }
                        "--sock-path" if i + 1 < rest.len() => {
                            i += 1;
                            sock_path = Some(PathBuf::from(&rest[i]));
                        }
                        "--inference-socket" if i + 1 < rest.len() && infer_sock.is_none() => {
                            i += 1;
                            infer_sock = Some(PathBuf::from(&rest[i]));
                        }
                        "--sandbox-dir" if i + 1 < rest.len() => {
                            i += 1;
                            sandbox_dir = Some(PathBuf::from(&rest[i]));
                        }
                        "--max-steps" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<usize>() {
                                Ok(n) if (1..=augur::sandbox::HARD_CAP_AGENT_MAX_STEPS).contains(&n) => max_steps = Some(n),
                                _ => {
                                    bad_flag = Some("invalid --max-steps (expected 1..=64)".into());
                                    break;
                                }
                            }
                        }
                        "--enable-sleep-rsi" => sleep_rsi_enabled = true,
                        "--sleep-rsi-board" if i + 1 < rest.len() => {
                            i += 1;
                            sleep_rsi_board = Some(PathBuf::from(&rest[i]));
                        }
                        "--sleep-rsi-interval-ms" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<u64>() {
                                Ok(v) if v >= 25 => sleep_rsi_interval_ms = v,
                                _ => {
                                    bad_flag = Some(format!("invalid --sleep-rsi-interval-ms: {}", rest[i]));
                                    break;
                                }
                            }
                        }
                        "--sleep-rsi-limit" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<usize>() {
                                Ok(v) if v > 0 && v <= 200 => sleep_rsi_limit = v,
                                _ => {
                                    bad_flag = Some(format!("invalid --sleep-rsi-limit: {}", rest[i]));
                                    break;
                                }
                            }
                        }
                        "--idle-step-timeout-s" | "--idle-think-interval-s" if i + 1 < rest.len() => {
                            let slot = if rest[i] == "--idle-step-timeout-s" {
                                &mut idle_step_timeout_s
                            } else {
                                &mut idle_think_interval_s
                            };
                            i += 1;
                            if slot.is_some() || !rest[i].bytes().all(|b| b.is_ascii_digit()) {
                                bad_flag = Some("invalid or duplicate idle option".into());
                                break;
                            }
                            *slot = Some(rest[i].parse::<u64>().unwrap_or(u64::MAX));
                        }
                        "--tick-ms" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<u64>() {
                                Ok(v) if v >= 25 => tick_ms = v,
                                _ => {
                                    bad_flag = Some(format!("invalid --tick-ms: {}", rest[i]));
                                    break;
                                }
                            }
                        }
                        "--max-conns" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<usize>() {
                                Ok(v) if v > 0 => max_conns = Some(v),
                                _ => {
                                    bad_flag = Some(format!("invalid --max-conns: {}", rest[i]));
                                    break;
                                }
                            }
                        }
                        "--max-ticks" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<u64>() {
                                Ok(v) if v > 0 => max_ticks = Some(v),
                                _ => {
                                    bad_flag = Some(format!("invalid --max-ticks: {}", rest[i]));
                                    break;
                                }
                            }
                        }
                        other => {
                            bad_flag = Some(format!("unknown daemon arg: {other}"));
                            break;
                        }
                    }
                    i += 1;
                }
                if let Some(err_msg) = bad_flag {
                    eprintln!("daemon arg error: {err_msg}");
                    64
                } else {
                    let sd = state_dir.unwrap_or_else(|| {
                        std::env::var("AUGUR_STATE_DIR")
                            .map(PathBuf::from)
                            .unwrap_or_else(|_| PathBuf::from("/tmp/augur-daemon-state"))
                    });
                    let configure = |sandbox: &mut Option<PathBuf>, steps: &mut Option<usize>| {
                        augur::daemon::validate_idle_settings(idle_step_timeout_s.unwrap_or(120), idle_think_interval_s.unwrap_or(300))?;
                        let live = spine_dir.is_none() && env::var_os(augur::live_spine::ENV_SPINE_BUNDLE_DIR).is_none();
                        let dir = if live { PathBuf::new() } else { resolve_configured_spine_dir(spine_dir.as_deref())? };
                        if voice.is_some() && (infer_sock.is_some() || env::var_os(ENV_INFERENCE_SOCKET).is_some()) {
                            return Err(augur::MonolithError::policy_blocked("ambiguous voice and inference socket"));
                        }
                        configure_voice(voice.as_deref(), live, sandbox, steps)?;
                        Ok(dir)
                    };
                    match action {
                        "check" => match configure(&mut sandbox_dir, &mut max_steps)
                            .and_then(|sp| check_resident_backend(&sd, &sp, infer_sock.as_deref()))
                        {
                            Ok(res) => {
                                println!("{}", res.to_json_string());
                                0
                            }
                            Err(e) => {
                                eprintln!("daemon check failed closed: {e}");
                                e.exit_code
                            }
                        },
                        "status" => match status_resident_daemon(&sd, spine_dir.as_deref()) {
                            Ok(res) => {
                                println!("{}", res.to_json_string());
                                0
                            }
                            Err(e) => {
                                eprintln!("daemon status error: {e}");
                                e.exit_code
                            }
                        },
                        _ => {
                            if let Err(e) = require_writable_gate("daemon start") {
                                eprintln!("daemon start failed closed: {e}");
                                e.exit_code
                            } else {
                                match configure(&mut sandbox_dir, &mut max_steps).and_then(|sp| {
                                    if status_bind.is_none() {
                                        status_bind = env::var_os("AUGUR_DAEMON_STATUS_BIND")
                                            .map(|s| s.into_string().map_err(|_| augur::MonolithError::policy_blocked("invalid daemon status bind address")))
                                            .transpose()?;
                                    }
                                    run_resident_daemon(ResidentDaemonConfig {
                                        state_dir: sd,
                                        spine_dir: sp,
                                        sock_path,
                                        status_bind,
                                        inference_socket: infer_sock,
                                        sandbox_dir,
                                        max_steps,
                                        tick_ms,
                                        idle_step_timeout_s: idle_step_timeout_s.unwrap_or(120),
                                        idle_think_interval_s: idle_think_interval_s.unwrap_or(300),
                                        max_connections: max_conns,
                                        max_idle_ticks: max_ticks,
                                        sleep_rsi_enabled,
                                        sleep_rsi_board_path: sleep_rsi_board,
                                        sleep_rsi_interval_ms,
                                        sleep_rsi_limit,
                                    })
                                }) {
                                    Ok(res) => {
                                        println!("{}", res.to_json_string());
                                        0
                                    }
                                    Err(e) => {
                                        eprintln!("daemon start failed closed: {e}");
                                        e.exit_code
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        "spine-cycle" => {
            let mut board_path: Option<PathBuf> = None;
            let mut state_dir: Option<PathBuf> = None;
            let mut spine_dir: Option<PathBuf> = None;
            let mut eval_results_path: Option<PathBuf> = None;
            let mut limit: usize = 50;
            let mut apply = false;
            let mut shadow_only = true;
            let mut bad_flag: Option<String> = None;
            let mut i = 0usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--board" if i + 1 < rest.len() => {
                        i += 1;
                        board_path = Some(PathBuf::from(&rest[i]));
                    }
                    "--state-dir" if i + 1 < rest.len() => {
                        i += 1;
                        state_dir = Some(PathBuf::from(&rest[i]));
                    }
                    "--spine-dir" if i + 1 < rest.len() => {
                        i += 1;
                        spine_dir = Some(PathBuf::from(&rest[i]));
                    }
                    "--eval-results" if i + 1 < rest.len() => {
                        i += 1;
                        eval_results_path = Some(PathBuf::from(&rest[i]));
                    }
                    "--limit" if i + 1 < rest.len() => {
                        i += 1;
                        match rest[i].parse::<usize>() {
                            Ok(v) if v > 0 => limit = v.min(crate::RECALL_K),
                            _ => {
                                bad_flag = Some(format!("invalid --limit: {}", rest[i]));
                                break;
                            }
                        }
                    }
                    "--apply" => apply = true,
                    "--check" => apply = false,
                    "--shadow-only" => shadow_only = true,
                    "--promote-shadow" => shadow_only = false,
                    other => {
                        bad_flag = Some(format!("unknown spine-cycle arg: {other}"));
                        break;
                    }
                }
                i += 1;
            }
            if let Some(err_msg) = bad_flag {
                eprintln!("spine-cycle arg error: {err_msg}");
                64
            } else {
                let bp = board_path.unwrap_or_else(|| PathBuf::from("/tmp/messagebus/board.jsonl"));
                let sd = state_dir.unwrap_or_else(|| PathBuf::from("/tmp/augur-spine-cycle-state"));
                match resolve_configured_spine_dir(spine_dir.as_deref()).and_then(|sp| {
                    run_spine_learning_cycle(&SpineCycleConfig {
                        board_path: bp,
                        state_dir: sd,
                        spine_dir: sp,
                        limit,
                        apply,
                        shadow_only,
                        eval_results_path,
                    })
                }) {
                    Ok(val) => {
                        println!("{}", val.to_json_string());
                        0
                    }
                    Err(e) => {
                        eprintln!("spine-cycle failed closed: {e}");
                        e.exit_code
                    }
                }
            }
        }
        _ => {
            print_usage();
            2
        }
    };
    std::process::exit(rc);
}
