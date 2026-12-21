// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_gemma4_infer::model::{default_threads, serve_daemon, Gemma4Engine};
use augur_gemma4_infer::neuron_fastpath::{
    NeuronFastpathState, NeuronIndex, NeuronProfiler,
};
use augur_gemma4_infer::security::{enforce_readonly_gate, is_readonly_gated, JsonValue};
use augur_gemma4_infer::tokenizer::Tokenizer;
use augur_gemma4_infer::{InferError, SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process;
use std::sync::{Arc, Mutex};

fn err_exit(err: InferError) -> ! {
    eprintln!("augur-gemma4-infer error: {err}");
    process::exit(err.exit_code);
}

fn require_val(args: &[String], idx: usize, flag: &str) -> String {
    if idx + 1 >= args.len() {
        eprintln!("augur-gemma4-infer: {flag} requires a value");
        process::exit(2);
    }
    args[idx + 1].clone()
}

fn cmd_health() {
    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "crate".to_string(),
        JsonValue::Str("augur_gemma4_infer".to_string()),
    );
    obj.insert(
        "runtime".to_string(),
        JsonValue::Str("pure-rust-cpu-mmap".to_string()),
    );
    obj.insert(
        "readonly_gated".to_string(),
        JsonValue::Bool(is_readonly_gated()),
    );
    obj.insert(
        "schemas".to_string(),
        JsonValue::Arr(vec![
            JsonValue::Str(SCHEMA_LIQUID_BASE_GROUPS.to_string()),
            JsonValue::Str(SCHEMA_LIQUID_BLOCK.to_string()),
        ]),
    );
    obj.insert("origin_policy".to_string(), JsonValue::Bool(true));
    println!("{}", JsonValue::Obj(obj).to_json_string());
}

#[derive(Default)]
struct TurboArgs {
    q8_kv: bool,
    cache: Option<PathBuf>,
    packed: bool,
    q4_full: bool,
    short: bool,
    exact: bool,
    budget: Option<usize>,
    draft: Option<usize>,
}

impl TurboArgs {
    fn parse(&mut self, args: &[String], i: &mut usize) -> bool {
        let flag = args[*i].as_str();
        let value = || require_val(args, *i, flag);
        match flag {
            "--kv-quant" => {
                if value() != "q8" || self.q8_kv {
                    eprintln!("augur-gemma4-infer: expected a single --kv-quant q8");
                    process::exit(2);
                }
                self.q8_kv = true;
                *i += 1;
            }
            "--quantized" => self.packed = true,
            "--q4-full" => self.q4_full = true,
            "--packed-shortlist" => self.short = true,
            "--exact-head" => self.exact = true,
            "--dense-quant-cache" => {
                self.cache = Some(value().into());
                *i += 1;
            }
            "--active-budget-bytes" => {
                self.budget = Some(value().parse().unwrap_or(0));
                *i += 1;
            }
            "--draft-k" => {
                self.draft = Some(value().parse().unwrap_or(usize::MAX));
                *i += 1;
            }
            _ => return false,
        }
        *i += 1;
        true
    }
    fn configure(&self, e: Gemma4Engine) -> Gemma4Engine {
        let e = if self.q8_kv { e.with_q8_kv() } else { e };
        let short = self.short
            || self.exact
            || self.budget.is_some()
            || (!self.q4_full && self.draft.is_some());
        if !short && !self.packed && !self.q4_full && self.cache.is_none() {
            return e;
        }
        e.with_turbo_mode(
            self.cache.as_deref(),
            self.q4_full || short || self.exact,
            short,
            self.budget
                .unwrap_or(augur_gemma4_infer::model::packed::LIMIT),
            self.exact,
            self.draft.unwrap_or(if short { 6 } else { 0 }),
        )
        .unwrap_or_else(|e| err_exit(e))
    }
}

struct FastpathArgs {
    neuron_index: Option<PathBuf>,
    shortlist_margin: Option<f32>,
    early_exit_margin: Option<f32>,
    early_exit_min_layer: Option<usize>,
    profile_out: Option<PathBuf>,
    profile_top_k: Option<usize>,
    profile_shortlist_k: Option<usize>,
}

impl Default for FastpathArgs {
    fn default() -> Self {
        Self {
            neuron_index: std::env::var_os("AUGUR_E4B_NEURON_INDEX")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            shortlist_margin: None,
            early_exit_margin: None,
            early_exit_min_layer: None,
            profile_out: std::env::var_os("AUGUR_E4B_PROFILE_NEURONS_OUT")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            profile_top_k: None,
            profile_shortlist_k: None,
        }
    }
}

fn env_non_empty(name: &str) -> Option<String> {
    let raw = std::env::var_os(name)?;
    if raw.is_empty() {
        return None;
    }
    match raw.into_string() {
        Ok(s) => Some(s),
        Err(_) => {
            eprintln!("augur-gemma4-infer: invalid non-UTF-8 {name}");
            process::exit(2);
        }
    }
}

impl FastpathArgs {
    fn load_env_defaults(&mut self) {
        if self.shortlist_margin.is_none() {
            if let Some(raw) = env_non_empty("AUGUR_E4B_SHORTLIST_MARGIN") {
                let v = raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid AUGUR_E4B_SHORTLIST_MARGIN '{raw}'");
                    process::exit(2);
                });
                self.shortlist_margin = Some(v);
            }
        }
        if self.early_exit_margin.is_none() {
            if let Some(raw) = env_non_empty("AUGUR_E4B_EARLY_EXIT_MARGIN") {
                let v = raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid AUGUR_E4B_EARLY_EXIT_MARGIN '{raw}'");
                    process::exit(2);
                });
                self.early_exit_margin = Some(v);
            }
        }
        if self.early_exit_min_layer.is_none() {
            if let Some(raw) = env_non_empty("AUGUR_E4B_EARLY_EXIT_MIN_LAYER") {
                let v = raw.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid AUGUR_E4B_EARLY_EXIT_MIN_LAYER '{raw}'");
                    process::exit(2);
                });
                self.early_exit_min_layer = Some(v);
            }
        }
    }

    fn parse(&mut self, args: &[String], i: &mut usize) -> bool {
        let flag = args[*i].as_str();
        let value = || require_val(args, *i, flag);
        match flag {
            "--neuron-index" => self.neuron_index = Some(PathBuf::from(value())),
            "--shortlist-margin" => {
                let raw = value();
                self.shortlist_margin = Some(raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --shortlist-margin '{raw}'");
                    process::exit(2);
                }));
            }
            "--early-exit-margin" => {
                let raw = value();
                self.early_exit_margin = Some(raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --early-exit-margin '{raw}'");
                    process::exit(2);
                }));
            }
            "--early-exit-min-layer" => {
                let raw = value();
                self.early_exit_min_layer = Some(raw.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --early-exit-min-layer '{raw}'");
                    process::exit(2);
                }));
            }
            "--profile-neurons-out" => self.profile_out = Some(PathBuf::from(value())),
            "--profile-top-k" => {
                let raw = value();
                self.profile_top_k = Some(raw.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --profile-top-k '{raw}'");
                    process::exit(2);
                }));
            }
            "--profile-shortlist-k" => {
                let raw = value();
                self.profile_shortlist_k = Some(raw.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --profile-shortlist-k '{raw}'");
                    process::exit(2);
                }));
            }
            _ => return false,
        }
        *i += 2;
        true
    }

    fn is_active(&self) -> bool {
        self.neuron_index.is_some()
            || self.early_exit_margin.is_some()
            || self.profile_out.is_some()
    }

    fn validate(&self, num_hidden_layers: Option<usize>) {
        if let Some(m) = self.shortlist_margin {
            if !m.is_finite() || m < 0.0 {
                err_exit(augur_gemma4_infer::InferError::usage(
                    "invalid_shortlist_margin",
                    "--shortlist-margin must be finite and >= 0.0",
                ));
            }
        }
        if let Some(m) = self.early_exit_margin {
            if !m.is_finite() || m <= 0.0 {
                err_exit(augur_gemma4_infer::InferError::usage(
                    "invalid_early_exit_margin",
                    "--early-exit-margin must be finite and > 0.0",
                ));
            }
        }
        if let (Some(min_l), Some(n_layers)) = (self.early_exit_min_layer, num_hidden_layers) {
            if min_l >= n_layers {
                err_exit(augur_gemma4_infer::InferError::usage(
                    "invalid_early_exit_min_layer",
                    format!(
                        "--early-exit-min-layer {min_l} must be < num_hidden_layers {n_layers}"
                    ),
                ));
            }
        }
    }

    fn configure(&self, e: Gemma4Engine) -> Gemma4Engine {
        self.validate(Some(e.config.num_hidden_layers));
        if !self.is_active() {
            return e;
        }
        let idx = self.neuron_index.as_ref().map(|p| {
            Arc::new(NeuronIndex::load_for_config(p, &e.config).unwrap_or_else(|err| err_exit(err)))
        });
        let profiler = self.profile_out.as_ref().map(|_| {
            Arc::new(Mutex::new(NeuronProfiler::new(
                e.config.num_hidden_layers,
                e.config.intermediate_size,
                e.config.vocab_size,
            )))
        });
        let min_layer = self
            .early_exit_min_layer
            .unwrap_or((e.config.num_hidden_layers * 2) / 3);
        let state = NeuronFastpathState::new(
            idx,
            self.shortlist_margin.unwrap_or(2.0),
            self.early_exit_margin,
            min_layer,
            profiler,
        )
        .unwrap_or_else(|err| err_exit(err));
        e.with_neuron_fastpath(state)
            .unwrap_or_else(|err| err_exit(err))
    }

    fn maybe_export(&self, engine: &Gemma4Engine) {
        if let Some(ref out_path) = self.profile_out {
            let ffn_k = self
                .profile_top_k
                .unwrap_or_else(|| (engine.config.intermediate_size / 5).max(1));
            let short_k = self
                .profile_shortlist_k
                .unwrap_or_else(|| engine.config.vocab_size.min(256));
            engine
                .export_neuron_profile(out_path, ffn_k, short_k)
                .unwrap_or_else(|err| err_exit(err));
        }
    }
}

fn main() {
    let mut turbo = TurboArgs::default();
    let mut fastpath = FastpathArgs::default();
    let args: Vec<String> = std::env::args_os()
        .map(|raw| {
            raw.into_string().unwrap_or_else(|_| {
                eprintln!("augur-gemma4-infer: invalid non-UTF-8 command-line argument");
                process::exit(2);
            })
        })
        .collect();
    if args.get(1).map(|s| s.as_str()) == Some("health") {
        cmd_health();
        return;
    }

    if let Err(e) = enforce_readonly_gate() {
        err_exit(e);
    }

    if args.get(1).map(|s| s.as_str()) == Some("serve") {
        let mut sock_path: Option<PathBuf> = None;
        let mut http_bind: Option<String> = None;
        let mut hf_dir: Option<PathBuf> = None;
        let mut liquid_bundle: Option<PathBuf> = None;
        let mut threads: usize = default_threads();
        let mut i = 2usize;
        while i < args.len() {
            if turbo.parse(&args, &mut i) || fastpath.parse(&args, &mut i) {
                continue;
            }
            match args[i].as_str() {
                "--socket" => {
                    sock_path = Some(PathBuf::from(require_val(&args, i, "--socket")));
                    i += 2;
                }
                "--http-bind" => {
                    http_bind = Some(require_val(&args, i, "--http-bind"));
                    i += 2;
                }
                "--hf-dir" => {
                    hf_dir = Some(PathBuf::from(require_val(&args, i, "--hf-dir")));
                    i += 2;
                }
                "--liquid-bundle" => {
                    liquid_bundle = Some(PathBuf::from(require_val(&args, i, "--liquid-bundle")));
                    i += 2;
                }
                "--threads" => {
                    let raw = require_val(&args, i, "--threads");
                    let parsed = raw.parse::<usize>().unwrap_or(0);
                    if parsed == 0 {
                        eprintln!("augur-gemma4-infer: invalid --threads '{raw}' (must be >= 1)");
                        process::exit(2);
                    }
                    threads = parsed;
                    i += 2;
                }
                other => {
                    eprintln!("augur-gemma4-infer: unknown serve flag '{other}'");
                    process::exit(2);
                }
            }
        }
        if sock_path.is_none() && http_bind.is_none() {
            eprintln!(
                "augur-gemma4-infer: at least one of --socket or --http-bind is required for serve"
            );
            process::exit(2);
        }
        let hf = hf_dir.unwrap_or_else(|| {
            eprintln!("augur-gemma4-infer: --hf-dir required for serve");
            process::exit(2);
        });
        let lb = liquid_bundle.unwrap_or_else(|| {
            eprintln!("augur-gemma4-infer: --liquid-bundle required for serve");
            process::exit(2);
        });
        fastpath.load_env_defaults();
        fastpath.validate(None);
        if sock_path.is_none() && fastpath.profile_out.is_some() {
            err_exit(InferError::usage(
                "profile_requires_socket",
                "--profile-neurons-out requires --socket for graceful shutdown and export",
            ));
        }
        if let Some(bind) = &http_bind {
            augur_gemma4_infer::model::validate_http_bind_addr(bind)
                .unwrap_or_else(|e| err_exit(e));
        }
        let engine = turbo.configure(fastpath.configure(
            Gemma4Engine::load_with_threads(&hf, &lb, threads).unwrap_or_else(|e| err_exit(e)),
        ));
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
        fastpath.maybe_export(&engine);
        return;
    }

    let mut hf_dir: Option<PathBuf> = None;
    let mut liquid_bundle: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut max_tokens: usize = 16;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 0.95;
    let mut seed: u64 = 1;
    let mut threads: usize = default_threads();
    let mut json_out = false;

    let mut i = 1usize;
    while i < args.len() {
        if turbo.parse(&args, &mut i) || fastpath.parse(&args, &mut i) {
            continue;
        }
        match args[i].as_str() {
            "--hf-dir" => {
                hf_dir = Some(PathBuf::from(require_val(&args, i, "--hf-dir")));
                i += 2;
            }
            "--liquid-bundle" => {
                liquid_bundle = Some(PathBuf::from(require_val(&args, i, "--liquid-bundle")));
                i += 2;
            }
            "--prompt" => {
                prompt = Some(require_val(&args, i, "--prompt"));
                i += 2;
            }
            "--max-tokens" => {
                let raw = require_val(&args, i, "--max-tokens");
                max_tokens = raw.parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --max-tokens '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--temperature" => {
                let raw = require_val(&args, i, "--temperature");
                temperature = raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --temperature '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--top-p" => {
                let raw = require_val(&args, i, "--top-p");
                top_p = raw.parse::<f32>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --top-p '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--seed" => {
                let raw = require_val(&args, i, "--seed");
                seed = raw.parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("augur-gemma4-infer: invalid --seed '{raw}'");
                    process::exit(2);
                });
                i += 2;
            }
            "--threads" => {
                let raw = require_val(&args, i, "--threads");
                let parsed = raw.parse::<usize>().unwrap_or(0);
                if parsed == 0 {
                    eprintln!("augur-gemma4-infer: invalid --threads '{raw}' (must be >= 1)");
                    process::exit(2);
                }
                threads = parsed;
                i += 2;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            other => {
                eprintln!("augur-gemma4-infer: unknown flag '{other}'");
                process::exit(2);
            }
        }
    }

    let hf = hf_dir.unwrap_or_else(|| {
        eprintln!("augur-gemma4-infer: --hf-dir required");
        process::exit(2);
    });
    let lb = liquid_bundle.unwrap_or_else(|| {
        eprintln!("augur-gemma4-infer: --liquid-bundle required");
        process::exit(2);
    });
    let prompt_text = prompt.unwrap_or_else(|| {
        eprintln!("augur-gemma4-infer: --prompt required");
        process::exit(2);
    });

    fastpath.load_env_defaults();
    fastpath.validate(None);
    let engine = turbo.configure(fastpath.configure(
        Gemma4Engine::load_with_threads(&hf, &lb, threads).unwrap_or_else(|e| err_exit(e)),
    ));
    let tokenizer = Tokenizer::from_file(
        &hf.join("tokenizer.json"),
        engine.config.bos_token_id,
        engine.config.eos_token_ids.clone(),
    )
    .unwrap_or_else(|e| err_exit(e));

    let prompt_ids = tokenizer.encode(&prompt_text, true);
    let gen_ids = engine
        .generate(&prompt_ids, max_tokens, temperature, top_p, seed)
        .unwrap_or_else(|e| err_exit(e));
    fastpath.maybe_export(&engine);
    let reply = tokenizer.decode(&gen_ids);

    if json_out {
        let mut obj = BTreeMap::new();
        obj.insert("ok".to_string(), JsonValue::Bool(true));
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
        engine.metrics(&mut obj);
        if fastpath.is_active() {
            engine.neuron_fastpath_metrics(&mut obj);
        }
        obj.insert("reply".to_string(), JsonValue::Str(reply));
        println!("{}", JsonValue::Obj(obj).to_json_string());
    } else {
        println!("{reply}");
    }
}
