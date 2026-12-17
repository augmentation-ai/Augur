// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

mod team_bus;

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;

use augur::bridge::{built_prompt_to_json, offline_sovereign_reply};
use augur::bus_tap::{distill_board_to_corpus_dir, tap_bus_jsonl_readonly};
use augur::daemon::{
    check_resident_daemon, run_consolidate_hook, run_resident_daemon, status_resident_daemon,
    ResidentDaemonConfig, ENV_ENABLE_SLEEP_RSI,
};
use augur::head::{head_status_map, SovereignHeadState};
use augur::live_spine::{
    execute_sovereign_turn_with_cascade, prepare_live_state_cascade_prompt,
    resolve_configured_spine_dir, run_spine_learning_cycle, SpineCycleConfig, ENV_INFERENCE_SOCKET,
};
use augur::mesh::{MeshRegistry, MeshRole};
use augur::outreach::{
    OutreachDecision, OutreachDispatcher, OutreachPolicy, OutreachPriority, OutreachSignal,
    ProactiveOutreachGovernor, TurnCheckpointEmitter,
};
use augur::security::{
    is_readonly_gated, now_unix_s, require_writable_gate, sha256_file_hex, JsonValue,
};
use augur::trainer::{
    compiled_features, gpu_trainer_status, CpuReferenceTrainer, GpuTrainerBackend, GraduationGate,
    GraduationMetrics, TrainBudget,
};
use augur::worker::{parse_worker_args, WorkerServer};
use augur::{COMPILED_MODULES, RECALL_K, SCHEMA_MONOLITH, STATIC_KV_SYSTEM_PREFIX_SHA256};

fn print_usage() {
    eprintln!(
        "augur (native Rust monolith)\n\
         Subcommands: worker | daemon | spine-cycle | head | infer | bus-tap | bridge | mesh | outreach | train | imprint | consolidate | health | version"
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
        "{{\"ok\":true,\"schema\":\"{}\",\"runtime\":\"rust-monolith\",\"python_runtime_deps\":0,\"retrieval_depth\":{},\"kv_prefix_sha256\":\"{}\",\"readonly_gated\":{},\"features\":[{}],\"gpu_trainer_backend\":\"{}\",\"gpu_trainer_available\":{},\"cpu_trainer_available\":{},\"gpu_library_detected\":{},\"compiled_modules\":[{}],\"binary_sha256\":\"{}\"}}",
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

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(2);
    }
    let sub = args[1].as_str();
    let rest = &args[2..];

    let rc = match sub {
        "team-bus" => team_bus::run(rest),
        "version" | "--version" => {
            println!("augur 0.1.0 (rust-monolith, Apache-2.0, Copyright 2026 Augmentation AI)");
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
                "{{\"device\":\"pixel7\",\"readonly_gated\":{},\"head\":{}}}",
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
                        .filter(|h| {
                            h.record.plane == augur::memory_cascade::MemoryPlane::SelfEpisode
                        })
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
                &format!("http://{}:8080", std::net::Ipv4Addr::from([127, 0, 0, 1])),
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
            let mut urgent = false;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--write-dir" if i + 1 < rest.len() => {
                        i += 1;
                        write_dir = Some(PathBuf::from(&rest[i]));
                    }
                    "--urgent" => urgent = true,
                    _ => {}
                }
                i += 1;
            }
            let mut policy = OutreachPolicy::default();
            if write_dir.is_some() {
                policy.dry_run = false;
                if let Err(e) = require_writable_gate("outreach --write-dir") {
                    eprintln!("outreach error: {e}");
                    std::process::exit(e.exit_code);
                }
            }
            let mut gov = ProactiveOutreachGovernor::new(policy);
            let sig = OutreachSignal {
                category: if urgent {
                    "invariant_emergency".to_string()
                } else {
                    "checkin".to_string()
                },
                priority: if urgent {
                    OutreachPriority::Urgent
                } else {
                    OutreachPriority::Checkin
                },
                target_thread: std::env::var("AUGUR_OUTREACH_TARGET")
                    .unwrap_or_else(|_| "local".into()),
                summary: "Sovereign monolith heartbeat".to_string(),
                fingerprint: "cli-heartbeat".to_string(),
            };
            let dec: OutreachDecision = match gov.evaluate(&sig, now_unix_s()) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("outreach evaluate error: {e}");
                    std::process::exit(e.exit_code);
                }
            };
            let mut emitter = TurnCheckpointEmitter::new("cli", 0, 2);
            let _ = emitter.emit("Evaluated proactive outreach gate", now_unix_s());
            if let Some(dir) = write_dir {
                match OutreachDispatcher::new(None, false, false)
                    .and_then(|d| d.dispatch_to_plane1(&dir, &dec))
                {
                    Ok(rec) => {
                        println!("{}", rec.payload);
                        0
                    }
                    Err(e) => {
                        eprintln!("outreach dispatch error: {e}");
                        e.exit_code
                    }
                }
            } else {
                let d = OutreachDispatcher::new(None, false, true).unwrap();
                let rec = d
                    .dispatch_to_plane1(std::env::temp_dir().join("augur-dry").as_path(), &dec)
                    .unwrap();
                println!("{}", rec.payload);
                0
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
                    let dir =
                        out_dir.unwrap_or_else(|| std::env::temp_dir().join("augur-train-cuda"));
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
            let mut state_dir = std::env::temp_dir().join("augur-consolidate-dry");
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
                        None, &p_text, None, None, "medium", false, eff_sock,
                    ) {
                        Ok((cascade_res, res)) => {
                            let mut obj = std::collections::BTreeMap::new();
                            obj.insert("ok".to_string(), JsonValue::Bool(true));
                            obj.insert(
                                "backend_used".to_string(),
                                JsonValue::Str(res.backend_used),
                            );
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
                let mut state_dir: Option<PathBuf> = None;
                let mut spine_dir: Option<PathBuf> = None;
                let mut sock_path: Option<PathBuf> = None;
                let mut infer_sock: Option<PathBuf> = None;
                let mut tick_ms: u64 = 15_000;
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
                        "status" => action = "status",
                        "--check" | "check" => action = "check",
                        "--state-dir" if i + 1 < rest.len() => {
                            i += 1;
                            state_dir = Some(PathBuf::from(&rest[i]));
                        }
                        "--spine-dir" if i + 1 < rest.len() => {
                            i += 1;
                            spine_dir = Some(PathBuf::from(&rest[i]));
                        }
                        "--sock-path" if i + 1 < rest.len() => {
                            i += 1;
                            sock_path = Some(PathBuf::from(&rest[i]));
                        }
                        "--inference-socket" if i + 1 < rest.len() => {
                            i += 1;
                            infer_sock = Some(PathBuf::from(&rest[i]));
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
                                    bad_flag = Some(format!(
                                        "invalid --sleep-rsi-interval-ms: {}",
                                        rest[i]
                                    ));
                                    break;
                                }
                            }
                        }
                        "--sleep-rsi-limit" if i + 1 < rest.len() => {
                            i += 1;
                            match rest[i].parse::<usize>() {
                                Ok(v) if v > 0 && v <= 200 => sleep_rsi_limit = v,
                                _ => {
                                    bad_flag =
                                        Some(format!("invalid --sleep-rsi-limit: {}", rest[i]));
                                    break;
                                }
                            }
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
                            .unwrap_or_else(|_| augur::daemon::default_daemon_state())
                    });
                    match action {
                        "check" => match resolve_configured_spine_dir(spine_dir.as_deref())
                            .and_then(|sp| check_resident_daemon(&sd, &sp))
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
                                match resolve_configured_spine_dir(spine_dir.as_deref()).and_then(
                                    |sp| {
                                        run_resident_daemon(ResidentDaemonConfig {
                                            state_dir: sd,
                                            spine_dir: sp,
                                            sock_path,
                                            inference_socket: infer_sock,
                                            tick_ms,
                                            max_connections: max_conns,
                                            max_idle_ticks: max_ticks,
                                            sleep_rsi_enabled,
                                            sleep_rsi_board_path: sleep_rsi_board,
                                            sleep_rsi_interval_ms,
                                            sleep_rsi_limit,
                                        })
                                    },
                                ) {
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
                let bp = board_path.unwrap_or_else(|| {
                    std::env::var_os("AUGUR_BOARD_PATH")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| std::env::temp_dir().join("workspace-board/board.jsonl"))
                });
                let sd = state_dir
                    .unwrap_or_else(|| std::env::temp_dir().join("augur-spine-cycle-state"));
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
