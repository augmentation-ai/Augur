// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

use augur_gemma4_moe_infer::liquid::{DEFAULT_EXPERT_PREFETCH_K, MAX_EXPERT_PREFETCH_K};
use augur_gemma4_moe_infer::model::{
    default_threads, serve_daemon, validate_http_bind_addr, validate_sampling_params,
    Gemma4MoeEngine,
};
use augur_gemma4_moe_infer::security::{
    atomic_write_nofollow, enforce_readonly_gate, is_readonly_gated, JsonValue,
};
use augur_gemma4_moe_infer::tokenizer::Tokenizer;
use augur_gemma4_moe_infer::{
    InferError, SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK, SCHEMA_MOE_EXPERT_PACK,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process;

fn err_exit(err: InferError) -> ! {
    eprintln!(
        "augur-gemma4-moe-infer error: [{}] {}",
        err.code, err.message
    );
    process::exit(err.exit_code);
}

fn require_val(args: &[String], idx: usize, flag: &str) -> String {
    if idx + 1 >= args.len() {
        eprintln!("augur-gemma4-moe-infer: {flag} requires a value");
        process::exit(2);
    }
    args[idx + 1].clone()
}

fn cmd_health() {
    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "crate".to_string(),
        JsonValue::Str("augur_gemma4_moe_infer".to_string()),
    );
    obj.insert(
        "runtime".to_string(),
        JsonValue::Str("pure-rust-cpu-moe-mmap-streaming".to_string()),
    );
    obj.insert(
        "readonly_gated".to_string(),
        JsonValue::Bool(is_readonly_gated()),
    );
    obj.insert(
        "readonly_inference_allowed".to_string(),
        JsonValue::Bool(true),
    );
    obj.insert(
        "schemas".to_string(),
        JsonValue::Arr(vec![
            JsonValue::Str(SCHEMA_MOE_EXPERT_PACK.to_string()),
            JsonValue::Str(SCHEMA_LIQUID_BASE_GROUPS.to_string()),
            JsonValue::Str(SCHEMA_LIQUID_BLOCK.to_string()),
        ]),
    );
    obj.insert(
        "origin_policy".to_string(),
        JsonValue::Str("enforced".to_string()),
    );
    println!("{}", JsonValue::Obj(obj).to_json_string());
}

fn parse_expert_cache_mb(raw: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(mb) if mb.checked_mul(1024 * 1024).is_some() => mb,
        _ => {
            eprintln!("augur-gemma4-moe-infer: invalid --expert-cache-mb '{raw}' (must be non-negative uint without overflow)");
            process::exit(2);
        }
    }
}

fn parse_expert_prefetch_k(raw: &str) -> usize {
    match raw.parse::<usize>() {
        Ok(k) if k <= MAX_EXPERT_PREFETCH_K => k,
        _ => {
            eprintln!("augur-gemma4-moe-infer: invalid --expert-prefetch-k '{raw}' (must be 0..={MAX_EXPERT_PREFETCH_K})");
            process::exit(2);
        }
    }
}

#[derive(Default)]
struct ShortlistOptions {
    enabled: bool,
    exact: bool,
    draft: Option<usize>,
    budget: Option<u64>,
}
impl ShortlistOptions {
    fn parse(&mut self, flag: &str, value: Option<&String>) -> usize {
        self.enabled = true;
        match flag {
            "--packed-shortlist" => 1,
            "--exact-head" => {
                self.exact = true;
                1
            }
            "--draft-k" => {
                let k = value
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|n| *n == 0 || (4..=8).contains(n))
                    .unwrap_or_else(|| {
                        err_exit(InferError::usage("draft_k", "expected 0 or 4..8"))
                    });
                self.draft = Some(k);
                2
            }
            _ => {
                let bytes = value
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|n| *n > 0 && *n <= augur_gemma4_moe_infer::model::MAX_ACTIVE_BYTES)
                    .unwrap_or_else(|| {
                        err_exit(InferError::usage(
                            "active_budget",
                            "invalid active weight limit",
                        ))
                    });
                self.budget = Some(bytes);
                2
            }
        }
    }
    fn configure(self, engine: Gemma4MoeEngine) -> Gemma4MoeEngine {
        if !self.enabled {
            return engine;
        }
        engine
            .with_packed_shortlist(
                self.draft.unwrap_or(6),
                self.exact,
                self.budget
                    .unwrap_or(augur_gemma4_moe_infer::model::MAX_ACTIVE_BYTES),
            )
            .unwrap_or_else(|e| err_exit(e))
    }
}
fn cmd_serve(args: &[String]) -> ! {
    if let Err(e) = enforce_readonly_gate() {
        err_exit(e);
    }

    let mut sock_path: Option<PathBuf> = None;
    let mut http_bind: Option<String> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut moe_bundle: Option<PathBuf> = None;
    let mut dense_liquid_bundle: Option<PathBuf> = None;
    let mut threads: usize = default_threads();
    let mut expert_cache_mb: usize = 0;
    let mut shortlist = ShortlistOptions::default();
    let mut dense_cache: Option<PathBuf> = None;
    let mut snapshot: Option<PathBuf> = None;
    let mut expert_prefetch_k: usize = 0;
    let mut i = 2usize;

    while i < args.len() {
        match args[i].as_str() {
            "--socket" => {
                sock_path = Some(PathBuf::from(require_val(args, i, "--socket")));
                i += 2;
            }
            "--http-bind" => {
                http_bind = Some(require_val(args, i, "--http-bind"));
                i += 2;
            }
            "--hf-dir" => {
                model_dir = Some(PathBuf::from(require_val(args, i, "--hf-dir")));
                i += 2;
            }
            "--moe-bundle" => {
                moe_bundle = Some(PathBuf::from(require_val(args, i, "--moe-bundle")));
                i += 2;
            }
            "--dense-liquid-bundle" | "--liquid-bundle" => {
                dense_liquid_bundle = Some(PathBuf::from(require_val(args, i, args[i].as_str())));
                i += 2;
            }
            "--threads" => {
                let raw = require_val(args, i, "--threads");
                let parsed = raw.parse::<usize>().unwrap_or(0);
                if parsed == 0 {
                    eprintln!("augur-gemma4-moe-infer: invalid --threads '{raw}' (must be >= 1)");
                    process::exit(2);
                }
                threads = parsed;
                i += 2;
            }
            flag @ ("--packed-shortlist"
            | "--draft-k"
            | "--exact-head"
            | "--active-budget-bytes") => {
                i += shortlist.parse(flag, args.get(i + 1));
            }
            "--dense-quant-cache" => {
                dense_cache = Some(PathBuf::from(require_val(args, i, "--dense-quant-cache")));
                i += 2;
            }
            "--prefix-snapshot" => {
                snapshot = Some(PathBuf::from(require_val(args, i, "--prefix-snapshot")));
                i += 2;
            }
            "--expert-cache-mb" => {
                let raw = require_val(args, i, "--expert-cache-mb");
                expert_cache_mb = parse_expert_cache_mb(&raw);
                i += 2;
            }
            "--expert-prefetch" => {
                expert_prefetch_k = DEFAULT_EXPERT_PREFETCH_K;
                i += 1;
            }
            "--expert-prefetch-k" => {
                let raw = require_val(args, i, "--expert-prefetch-k");
                expert_prefetch_k = parse_expert_prefetch_k(&raw);
                i += 2;
            }
            other => {
                eprintln!("augur-gemma4-moe-infer: unknown serve flag '{other}'");
                process::exit(2);
            }
        }
    }

    if sock_path.is_none() && http_bind.is_none() {
        eprintln!("augur-gemma4-moe-infer: --socket or --http-bind required for serve");
        process::exit(2);
    }
    #[cfg(not(unix))]
    if sock_path.is_some() {
        eprintln!(
            "augur-gemma4-moe-infer: --socket is unsupported on non-Unix targets; use --http-bind"
        );
        process::exit(2);
    }
    if let Some(ref bind_raw) = http_bind {
        if let Err(e) = validate_http_bind_addr(bind_raw) {
            err_exit(e);
        }
    }
    let hf = model_dir.unwrap_or_else(|| {
        eprintln!("augur-gemma4-moe-infer: --hf-dir required for serve");
        process::exit(2);
    });
    let mb = moe_bundle.unwrap_or_else(|| {
        eprintln!("augur-gemma4-moe-infer: --moe-bundle required for serve");
        process::exit(2);
    });

    let engine = Gemma4MoeEngine::load_with_dense_cache(
        &hf,
        &mb,
        dense_liquid_bundle.as_deref(),
        threads,
        expert_cache_mb,
        expert_prefetch_k,
        dense_cache.as_deref(),
    )
    .unwrap_or_else(|e| err_exit(e));
    let mut engine = shortlist.configure(engine);
    if let Some(path) = &snapshot {
        engine
            .enable_prefix_snapshot(path)
            .unwrap_or_else(|e| err_exit(e));
    }
    engine.detach_shortlist_sources();
    let tokenizer = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap_or_else(|e| err_exit(e));

    serve_daemon(
        &engine,
        &tokenizer,
        sock_path.as_deref(),
        http_bind.as_deref(),
    )
    .unwrap_or_else(|e| err_exit(e));
    process::exit(0);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("health") {
        cmd_health();
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("serve") {
        cmd_serve(&args);
    }

    let mut model_dir: Option<PathBuf> = None;
    let mut moe_bundle: Option<PathBuf> = None;
    let mut dense_liquid_bundle: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut write_out: Option<PathBuf> = None;
    let mut max_tokens: usize = 16;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 0.95;
    let mut seed: u64 = 1;
    let mut threads: usize = default_threads();
    let mut expert_cache_mb: usize = 0;
    let mut shortlist = ShortlistOptions::default();
    let mut dense_cache: Option<PathBuf> = None;
    let mut snapshot: Option<PathBuf> = None;
    let mut expert_prefetch_k: usize = 0;
    let mut json_out = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--hf-dir" => {
                model_dir = Some(PathBuf::from(require_val(&args, i, "--hf-dir")));
                i += 2;
            }
            "--moe-bundle" => {
                moe_bundle = Some(PathBuf::from(require_val(&args, i, "--moe-bundle")));
                i += 2;
            }
            "--dense-liquid-bundle" | "--liquid-bundle" => {
                dense_liquid_bundle = Some(PathBuf::from(require_val(&args, i, args[i].as_str())));
                i += 2;
            }
            "--prompt" => {
                prompt = Some(require_val(&args, i, "--prompt"));
                i += 2;
            }
            "--write-out" => {
                write_out = Some(PathBuf::from(require_val(&args, i, "--write-out")));
                i += 2;
            }
            "--max-tokens" => {
                let raw = require_val(&args, i, "--max-tokens");
                max_tokens = raw.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-moe-infer: invalid --max-tokens '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--temperature" => {
                let raw = require_val(&args, i, "--temperature");
                temperature = raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-moe-infer: invalid --temperature '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--top-p" => {
                let raw = require_val(&args, i, "--top-p");
                top_p = raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-moe-infer: invalid --top-p '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--seed" => {
                let raw = require_val(&args, i, "--seed");
                seed = raw.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-moe-infer: invalid --seed '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--threads" => {
                let raw = require_val(&args, i, "--threads");
                let parsed = raw.parse::<usize>().unwrap_or(0);
                if parsed == 0 {
                    eprintln!("augur-gemma4-moe-infer: invalid --threads '{raw}' (must be >= 1)");
                    process::exit(2);
                }
                threads = parsed;
                i += 2;
            }
            flag @ ("--packed-shortlist"
            | "--draft-k"
            | "--exact-head"
            | "--active-budget-bytes") => {
                i += shortlist.parse(flag, args.get(i + 1));
            }
            "--dense-quant-cache" => {
                dense_cache = Some(PathBuf::from(require_val(&args, i, "--dense-quant-cache")));
                i += 2;
            }
            "--prefix-snapshot" => {
                snapshot = Some(PathBuf::from(require_val(&args, i, "--prefix-snapshot")));
                i += 2;
            }
            "--expert-cache-mb" => {
                let raw = require_val(&args, i, "--expert-cache-mb");
                expert_cache_mb = parse_expert_cache_mb(&raw);
                i += 2;
            }
            "--expert-prefetch" => {
                expert_prefetch_k = DEFAULT_EXPERT_PREFETCH_K;
                i += 1;
            }
            "--expert-prefetch-k" => {
                let raw = require_val(&args, i, "--expert-prefetch-k");
                expert_prefetch_k = parse_expert_prefetch_k(&raw);
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => {
                eprintln!("augur-gemma4-moe-infer: unknown flag '{other}'");
                process::exit(2);
            }
        }
    }

    if let Err(e) = validate_sampling_params(temperature, top_p) {
        err_exit(e);
    }

    if let Some(output) = &write_out {
        if let Err(e) = enforce_readonly_gate() {
            err_exit(e);
        }
        let pack = dense_cache
            .as_ref()
            .map(|dir| dir.join(augur_gemma4_moe_infer::safetensors::CACHE_NAME));
        for path in snapshot.iter().chain(pack.iter()) {
            let conflict = match (std::path::absolute(path), std::path::absolute(output)) {
                (Ok(a), Ok(b)) => {
                    a == b
                        || (cfg!(windows)
                            && a.to_string_lossy()
                                .eq_ignore_ascii_case(&b.to_string_lossy()))
                }
                _ => true,
            };
            if conflict {
                err_exit(InferError::policy(
                    "snapshot_output",
                    "cache and output must be distinct",
                ));
            }
        }
    }

    let hf = model_dir.unwrap_or_else(|| {
        eprintln!("augur-gemma4-moe-infer: --hf-dir required");
        process::exit(2);
    });
    let mb = moe_bundle.unwrap_or_else(|| {
        eprintln!("augur-gemma4-moe-infer: --moe-bundle required");
        process::exit(2);
    });
    let prompt_text = prompt.unwrap_or_else(|| {
        eprintln!("augur-gemma4-moe-infer: --prompt required");
        process::exit(2);
    });

    let engine = Gemma4MoeEngine::load_with_dense_cache(
        &hf,
        &mb,
        dense_liquid_bundle.as_deref(),
        threads,
        expert_cache_mb,
        expert_prefetch_k,
        dense_cache.as_deref(),
    )
    .unwrap_or_else(|e| err_exit(e));
    let mut engine = shortlist.configure(engine);
    if let Some(path) = &snapshot {
        engine
            .enable_prefix_snapshot(path)
            .unwrap_or_else(|e| err_exit(e));
    }
    engine.detach_shortlist_sources();
    let tokenizer = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap_or_else(|e| err_exit(e));

    let prompt_ids = tokenizer.encode(&prompt_text, true);
    let (gen_ids, telemetry) = if snapshot.is_some() {
        engine.generate_with_prefix_cache(&prompt_ids, max_tokens, temperature, top_p, seed)
    } else {
        engine.generate_with_telemetry(&prompt_ids, max_tokens, temperature, top_p, seed)
    }
    .unwrap_or_else(|e| err_exit(e));
    let reply = tokenizer.decode(&gen_ids);

    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    telemetry.emit_shortlist_stats(&mut obj);
    if snapshot.is_some() {
        obj.insert(
            "prefix_cache_hits".into(),
            JsonValue::Int(telemetry.prefix_cache_hits as i64),
        );
    }
    obj.insert(
        "prompt_tokens".to_string(),
        JsonValue::Arr(
            prompt_ids
                .iter()
                .map(|&id| JsonValue::Int(id as i64))
                .collect(),
        ),
    );
    obj.insert(
        "generated_tokens".to_string(),
        JsonValue::Arr(
            gen_ids
                .iter()
                .map(|&id| JsonValue::Int(id as i64))
                .collect(),
        ),
    );
    obj.insert("reply".to_string(), JsonValue::Str(reply.clone()));
    obj.insert(
        "selected_experts_count".to_string(),
        JsonValue::Int(telemetry.selected_experts.len() as i64),
    );
    obj.insert(
        "unique_packs_opened_count".to_string(),
        JsonValue::Int(telemetry.unique_packs_opened.len() as i64),
    );
    obj.insert(
        "unique_packs_opened".to_string(),
        JsonValue::Arr(
            telemetry
                .unique_packs_opened
                .iter()
                .map(|p| JsonValue::Str(p.clone()))
                .collect(),
        ),
    );
    obj.insert(
        "peak_live_expert_mmaps".to_string(),
        JsonValue::Int(telemetry.peak_live_expert_mmaps as i64),
    );
    obj.insert(
        "expert_cache_mb".to_string(),
        JsonValue::Int(engine.moe.expert_cache_mb() as i64),
    );
    obj.insert(
        "expert_mmap_lru_hits".to_string(),
        JsonValue::Int(telemetry.expert_mmap_lru_hits as i64),
    );
    obj.insert(
        "expert_prefetch_k".to_string(),
        JsonValue::Int(engine.moe.expert_prefetch_k() as i64),
    );
    obj.insert(
        "prefetch_hints_issued".to_string(),
        JsonValue::Int(telemetry.prefetch_hints_issued as i64),
    );
    let rendered_json = JsonValue::Obj(obj).to_json_string();

    if let Some(out_path) = write_out {
        let content = if json_out {
            format!("{rendered_json}\n")
        } else {
            format!("{reply}\n")
        };
        atomic_write_nofollow(&out_path, content.as_bytes()).unwrap_or_else(|e| err_exit(e));
    }

    if json_out {
        println!("{rendered_json}");
    } else {
        println!("{reply}");
    }
}
