// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_gpt_oss_moe::model::{default_threads, GptOssEngine};
use augur_gpt_oss_moe::pack_hf::pack_model_dir_with_meta;
use augur_gpt_oss_moe::security::{
    atomic_write_nofollow, enforce_readonly_gate, is_readonly_gated, validate_gpt_oss_origin,
    JsonValue,
};
use augur_gpt_oss_moe::server::{serve_daemon, validate_http_bind_addr};
use augur_gpt_oss_moe::simd::detected_simd_tier;
use augur_gpt_oss_moe::tokenizer::Tokenizer;
use augur_gpt_oss_moe::{
    InferError, ALLOWED_GPT_OSS_MODELS, DEFAULT_TOP_K, SCHEMA_GPT_OSS_EXPERT_PACK,
    SCHEMA_GPT_OSS_SHARD_MANIFEST,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process;

fn err_exit(err: InferError) -> ! {
    eprintln!("augur-gpt-oss-moe error: [{}] {}", err.code, err.message);
    process::exit(err.exit_code);
}

fn require_val(args: &[String], idx: usize, flag: &str) -> String {
    if idx + 1 >= args.len() {
        eprintln!("augur-gpt-oss-moe: {flag} requires a value");
        process::exit(2);
    }
    args[idx + 1].clone()
}

fn cmd_health() {
    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert("crate".to_string(), JsonValue::Str("augur_gpt_oss_moe".to_string()));
    obj.insert(
        "runtime".to_string(),
        JsonValue::Str("pure-rust-mxfp4-moe-mmap-streaming".to_string()),
    );
    obj.insert(
        "simd_tier".to_string(),
        JsonValue::Str(detected_simd_tier().as_str().to_string()),
    );
    obj.insert("top_k".to_string(), JsonValue::Int(DEFAULT_TOP_K as i64));
    obj.insert("readonly_gated".to_string(), JsonValue::Bool(is_readonly_gated()));
    obj.insert("origin_policy".to_string(), JsonValue::Bool(true));
    obj.insert(
        "allowed_models".to_string(),
        JsonValue::Arr(
            ALLOWED_GPT_OSS_MODELS
                .iter()
                .map(|m| JsonValue::Str((*m).to_string()))
                .collect(),
        ),
    );
    obj.insert(
        "schemas".to_string(),
        JsonValue::Arr(vec![
            JsonValue::Str(SCHEMA_GPT_OSS_SHARD_MANIFEST.to_string()),
            JsonValue::Str(SCHEMA_GPT_OSS_EXPERT_PACK.to_string()),
        ]),
    );
    println!("{}", JsonValue::Obj(obj).to_json_string());
}

fn cmd_verify_model(args: &[String]) -> ! {
    let mut moe_bundle: Option<PathBuf> = None;
    let mut model_id: Option<String> = None;
    let mut license: Option<String> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--moe-bundle" => {
                moe_bundle = Some(PathBuf::from(require_val(args, i, "--moe-bundle")));
                i += 2;
            }
            "--model-id" => {
                model_id = Some(require_val(args, i, "--model-id"));
                i += 2;
            }
            "--license" => {
                license = Some(require_val(args, i, "--license"));
                i += 2;
            }
            other => {
                eprintln!("augur-gpt-oss-moe verify-model: unknown flag {other}");
                process::exit(2);
            }
        }
    }
    if let Some(mid) = &model_id {
        let lic = match license.as_deref() {
            Some(l) => l,
            None => err_exit(InferError::policy(
                "missing_license",
                "verify-model --model-id requires explicit --license Apache-2.0",
            )),
        };
        if let Err(e) = validate_gpt_oss_origin(mid, Some(lic)) {
            err_exit(e);
        }
        let mut obj = BTreeMap::new();
        obj.insert("ok".to_string(), JsonValue::Bool(true));
        obj.insert("model_id".to_string(), JsonValue::Str(mid.clone()));
        obj.insert("license".to_string(), JsonValue::Str(lic.to_string()));
        obj.insert("origin_policy".to_string(), JsonValue::Bool(true));
        println!("{}", JsonValue::Obj(obj).to_json_string());
        process::exit(0);
    }
    let dir = match moe_bundle {
        Some(p) => p,
        None => {
            eprintln!("augur-gpt-oss-moe verify-model requires --moe-bundle <dir> or --model-id <id>");
            process::exit(2);
        }
    };
    let engine = match GptOssEngine::open_bundle(&dir) {
        Ok(e) => e,
        Err(e) => err_exit(e),
    };
    if let Err(e) = engine.verify_all_expert_packs() {
        err_exit(e);
    }
    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "model_id".to_string(),
        JsonValue::Str(engine.config.model_id.clone()),
    );
    obj.insert(
        "experts_verified".to_string(),
        JsonValue::Int(
            (engine.config.num_hidden_layers * engine.config.num_local_experts) as i64,
        ),
    );
    println!("{}", JsonValue::Obj(obj).to_json_string());
    process::exit(0);
}

fn cmd_infer(args: &[String]) -> ! {
    let mut moe_bundle: Option<PathBuf> = None;
    let mut prompt = String::new();
    let mut max_tokens: usize = 8;
    let mut threads: usize = default_threads();
    let mut out_path: Option<PathBuf> = None;
    let mut i = 2usize;

    while i < args.len() {
        match args[i].as_str() {
            "--moe-bundle" => {
                moe_bundle = Some(PathBuf::from(require_val(args, i, "--moe-bundle")));
                i += 2;
            }
            "--prompt" => {
                prompt = require_val(args, i, "--prompt");
                i += 2;
            }
            "--max-tokens" => {
                let raw = require_val(args, i, "--max-tokens");
                max_tokens = raw.parse::<usize>().unwrap_or(0);
                if max_tokens == 0 {
                    eprintln!("augur-gpt-oss-moe: invalid --max-tokens '{raw}'");
                    process::exit(2);
                }
                i += 2;
            }
            "--threads" => {
                let raw = require_val(args, i, "--threads");
                threads = raw.parse::<usize>().unwrap_or(0);
                if threads == 0 {
                    eprintln!("augur-gpt-oss-moe: invalid --threads '{raw}'");
                    process::exit(2);
                }
                i += 2;
            }
            "--out" => {
                if let Err(e) = enforce_readonly_gate() {
                    err_exit(e);
                }
                out_path = Some(PathBuf::from(require_val(args, i, "--out")));
                i += 2;
            }
            other => {
                eprintln!("augur-gpt-oss-moe infer: unknown flag {other}");
                process::exit(2);
            }
        }
    }

    let bundle_dir = match moe_bundle {
        Some(p) => p,
        None => {
            eprintln!("augur-gpt-oss-moe infer requires --moe-bundle <dir>");
            process::exit(2);
        }
    };
    let engine = match GptOssEngine::open_bundle(&bundle_dir) {
        Ok(e) => e,
        Err(e) => err_exit(e),
    };
    let tokenizer = match Tokenizer::from_json_path(&bundle_dir.join("tokenizer.json")) {
        Ok(t) => t,
        Err(e) => err_exit(e),
    };
    let out = match engine.generate(&tokenizer, &prompt, max_tokens, threads) {
        Ok(res) => res,
        Err(e) => err_exit(e),
    };

    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "model_id".to_string(),
        JsonValue::Str(engine.config.model_id.clone()),
    );
    obj.insert("threads".to_string(), JsonValue::Int(threads as i64));
    obj.insert("text".to_string(), JsonValue::Str(out.text));
    obj.insert(
        "prompt_tokens".to_string(),
        JsonValue::Int(out.prompt_tokens as i64),
    );
    obj.insert(
        "finish_reason".to_string(),
        JsonValue::Str(out.finish_reason.as_str().to_string()),
    );
    obj.insert(
        "generated_token_ids".to_string(),
        JsonValue::Arr(
            out.token_ids
                .iter()
                .map(|id| JsonValue::Int(*id as i64))
                .collect(),
        ),
    );
    obj.insert(
        "peak_live_expert_mmaps".to_string(),
        JsonValue::Int(out.telemetry.peak_live_expert_mmaps as i64),
    );
    obj.insert(
        "total_expert_calls".to_string(),
        JsonValue::Int(out.telemetry.total_expert_calls as i64),
    );
    let json_s = JsonValue::Obj(obj).to_json_string();
    if let Some(op) = out_path {
        if let Err(e) = atomic_write_nofollow(&op, json_s.as_bytes()) {
            err_exit(e);
        }
    }
    println!("{json_s}");
    process::exit(0);
}

fn cmd_serve(args: &[String]) -> ! {
    if let Err(e) = enforce_readonly_gate() {
        err_exit(e);
    }

    let mut sock_path: Option<PathBuf> = None;
    let mut http_bind: Option<String> = None;
    let mut moe_bundle: Option<PathBuf> = None;
    let mut threads: usize = default_threads();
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
            "--moe-bundle" => {
                moe_bundle = Some(PathBuf::from(require_val(args, i, "--moe-bundle")));
                i += 2;
            }
            "--threads" => {
                let raw = require_val(args, i, "--threads");
                threads = raw.parse::<usize>().unwrap_or(0);
                if threads == 0 {
                    eprintln!("augur-gpt-oss-moe: invalid --threads '{raw}'");
                    process::exit(2);
                }
                i += 2;
            }
            other => {
                eprintln!("augur-gpt-oss-moe serve: unknown flag {other}");
                process::exit(2);
            }
        }
    }

    if let Some(bind_raw) = &http_bind {
        if let Err(e) = validate_http_bind_addr(bind_raw) {
            err_exit(e);
        }
    }

    let bundle_dir = match moe_bundle {
        Some(p) => p,
        None => {
            eprintln!("augur-gpt-oss-moe serve requires --moe-bundle <dir>");
            process::exit(2);
        }
    };
    let engine = match GptOssEngine::open_bundle(&bundle_dir) {
        Ok(e) => e,
        Err(e) => err_exit(e),
    };
    let tokenizer = match Tokenizer::from_json_path(&bundle_dir.join("tokenizer.json")) {
        Ok(t) => t,
        Err(e) => err_exit(e),
    };
    if let Err(e) = serve_daemon(
        &engine,
        &tokenizer,
        sock_path.as_deref(),
        http_bind.as_deref(),
        threads,
    ) {
        err_exit(e);
    }
    process::exit(0);
}

fn cmd_pack_hf(args: &[String]) {
    if let Err(e) = enforce_readonly_gate() {
        err_exit(e);
    }
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut model_id: Option<String> = None;
    let mut license: Option<String> = None;
    let mut delete_verified_shards = false;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--hf-dir" => {
                if model_dir.is_some() {
                    eprintln!("augur-gpt-oss-moe: duplicate --hf-dir");
                    process::exit(2);
                }
                model_dir = Some(PathBuf::from(require_val(args, i, "--hf-dir")));
                i += 2;
            }
            "--out-dir" => {
                if out_dir.is_some() {
                    eprintln!("augur-gpt-oss-moe: duplicate --out-dir");
                    process::exit(2);
                }
                out_dir = Some(PathBuf::from(require_val(args, i, "--out-dir")));
                i += 2;
            }
            "--model-id" => {
                if model_id.is_some() {
                    eprintln!("augur-gpt-oss-moe: duplicate --model-id");
                    process::exit(2);
                }
                model_id = Some(require_val(args, i, "--model-id"));
                i += 2;
            }
            "--license" => {
                if license.is_some() {
                    eprintln!("augur-gpt-oss-moe: duplicate --license");
                    process::exit(2);
                }
                license = Some(require_val(args, i, "--license"));
                i += 2;
            }
            "--delete-verified-shards" => {
                if delete_verified_shards {
                    eprintln!("augur-gpt-oss-moe: duplicate --delete-verified-shards");
                    process::exit(2);
                }
                delete_verified_shards = true;
                i += 1;
            }
            other => {
                eprintln!("augur-gpt-oss-moe: unknown pack-hf flag: {other}");
                process::exit(2);
            }
        }
    }
    let Some(model_dir) = model_dir else {
        eprintln!("augur-gpt-oss-moe: --hf-dir is required");
        process::exit(2);
    };
    let Some(out_dir) = out_dir else {
        eprintln!("augur-gpt-oss-moe: --out-dir is required");
        process::exit(2);
    };
    match pack_model_dir_with_meta(
        &model_dir,
        &out_dir,
        delete_verified_shards,
        model_id.as_deref(),
        license.as_deref(),
    ) {
        Ok(report) => {
            let mut obj = BTreeMap::new();
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            obj.insert("model_id".to_string(), JsonValue::Str(report.model_id));
            obj.insert(
                "shards_processed".to_string(),
                JsonValue::Int(report.shards_processed as i64),
            );
            obj.insert(
                "shards_deleted".to_string(),
                JsonValue::Int(report.shards_deleted as i64),
            );
            obj.insert(
                "experts_written".to_string(),
                JsonValue::Int(report.experts_written as i64),
            );
            obj.insert(
                "out_dir".to_string(),
                JsonValue::Str(report.out_dir.display().to_string()),
            );
            println!("{}", JsonValue::Obj(obj).to_json_string());
        }
        Err(e) => err_exit(e),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match sub {
        "health" => cmd_health(),
        "verify-model" => cmd_verify_model(&args),
        "infer" => cmd_infer(&args),
        "serve" => cmd_serve(&args),
        "pack-hf" => cmd_pack_hf(&args),
        _ => {
            eprintln!(
                "usage: augur-gpt-oss-moe <health|verify-model|infer|serve|pack-hf> [flags]"
            );
            process::exit(2);
        }
    }
}
