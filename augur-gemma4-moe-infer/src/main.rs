// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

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
    eprintln!("augur-gemma4-moe-infer error: [{}] {}", err.code, err.message);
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
    obj.insert("crate".to_string(), JsonValue::Str("augur_gemma4_moe_infer".to_string()));
    obj.insert(
        "runtime".to_string(),
        JsonValue::Str("pure-rust-cpu-moe-mmap-streaming".to_string()),
    );
    obj.insert("readonly_gated".to_string(), JsonValue::Bool(is_readonly_gated()));
    // This standalone health invocation has no served requests.
    obj.insert("prefill_disconnect_aborts".into(), JsonValue::Int(0));
    for key in [
        "planner_prefetch_hints",
        "planner_prefetch_spans_coalesced",
        "planner_prefetch_bytes_advised",
        "planner_prefetch_budget_capped",
    ] {
        obj.insert(key.into(), JsonValue::Int(0));
    }
    obj.insert("readonly_inference_allowed".to_string(), JsonValue::Bool(true));
    obj.insert(
        "schemas".to_string(),
        JsonValue::Arr(vec![
            JsonValue::Str(SCHEMA_MOE_EXPERT_PACK.to_string()),
            JsonValue::Str(SCHEMA_LIQUID_BASE_GROUPS.to_string()),
            JsonValue::Str(SCHEMA_LIQUID_BLOCK.to_string()),
        ]),
    );
    obj.insert("origin_policy".to_string(), JsonValue::Str("enforced".to_string()));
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

const PREFETCH_ENV: &str = "AUGUR_26B_PREFETCH_BUDGET_MB";

fn parse_prefetch_budget(raw: &str) -> usize {
    if !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit()) {
        if let Some(bytes) = raw
            .parse::<usize>()
            .ok()
            .and_then(|mb| mb.checked_mul(1024 * 1024))
        {
            return bytes;
        }
    }
    eprintln!("augur-gemma4-moe-infer: invalid --prefetch-budget-mb or {PREFETCH_ENV} (expected nonnegative whole MiB)");
    process::exit(2)
}

fn prefetch_budget(cli: Option<usize>) -> usize {
    cli.unwrap_or_else(|| match std::env::var(PREFETCH_ENV) {
        Ok(raw) => parse_prefetch_budget(&raw),
        Err(std::env::VarError::NotPresent) => {
            augur_gemma4_moe_infer::model::DEFAULT_PREFETCH_BUDGET_BYTES
        }
        Err(std::env::VarError::NotUnicode(_)) => {
            eprintln!("augur-gemma4-moe-infer: invalid UTF-8 in {PREFETCH_ENV}");
            process::exit(2)
        }
    })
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

#[derive(Default, Clone, Copy)]
struct ShortlistOptions {
    q4_full: bool,
    enabled: bool,
    exact: bool,
    draft: Option<usize>,
    budget: Option<u64>,
}
impl ShortlistOptions {
    fn parse(&mut self, flag: &str, value: Option<&String>) -> usize {
        if flag == "--q4-full" {
            if self.q4_full {
                err_exit(InferError::usage("duplicate_flag", "duplicate --q4-full flag"));
            }
            if self.enabled {
                err_exit(InferError::usage("q4_options", "incompatible shortlist options"));
            }
            self.q4_full = true;
            return 1;
        }
        if self.q4_full {
            err_exit(InferError::usage("q4_options", "incompatible shortlist options"));
        }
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
        if self.q4_full {
            return engine.with_q4_full().unwrap_or_else(|e| err_exit(e));
        }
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
#[derive(Default)]
struct NeuronArgs(BTreeMap<String, String>);
impl NeuronArgs {
    fn take(&mut self, args: &[String], i: usize) -> bool {
        let flag = &args[i];
        if !matches!(
            flag.as_str(),
            "--neuron-index"
                | "--shortlist-margin"
                | "--early-exit-margin"
                | "--early-exit-min-layer"
                | "--profile-neurons-out"
                | "--profile-top-k"
                | "--export-routing-trace"
                | "--trace-prompt-id"
                | "--trace-prompt-ids"
        ) {
            return false;
        }
        let raw = require_val(args, i, flag);
        if raw.trim().is_empty()
            || raw.starts_with('-')
            || self.0.insert(flag.clone(), raw).is_some()
        {
            err_exit(InferError::usage(
                "neuron_options",
                format!("duplicate or invalid {flag}"),
            ))
        }
        true
    }
    fn configure(self, engine: Gemma4MoeEngine) -> Gemma4MoeEngine {
        use augur_gemma4_moe_infer::model::neuron_fastpath::Options;
        let get = |flag: &str, env: &str| {
            self.0.get(flag).cloned().or_else(|| {
                if env.is_empty() {
                    return None;
                }
                std::env::var_os(env).map(|s| {
                    s.into_string()
                        .ok()
                        .filter(|s| !s.trim().is_empty() && !s.starts_with('-'))
                        .unwrap_or_else(|| {
                            err_exit(InferError::usage(
                                "neuron_options",
                                format!("invalid {env}"),
                            ))
                        })
                })
            })
        };
        let numeric = |s: String| {
            s.parse::<f32>()
                .unwrap_or_else(|_| err_exit(InferError::usage("neuron_options", "invalid margin")))
        };
        let integer = |s: String| {
            s.parse::<usize>().unwrap_or_else(|_| {
                err_exit(InferError::usage("neuron_options", "invalid integer"))
            })
        };
        let early = get("--early-exit-margin", "AUGUR_26B_EARLY_EXIT_MARGIN").map(numeric);
        let min = get("--early-exit-min-layer", "AUGUR_26B_EARLY_EXIT_MIN_LAYER").map(integer);
        if min.is_some() && early.is_none() {
            err_exit(InferError::usage(
                "neuron_options",
                "minimum layer requires early exit",
            ))
        }
        engine
            .with_neurons(Options {
                index: get("--neuron-index", "AUGUR_26B_NEURON_INDEX").map(PathBuf::from),
                margin: get("--shortlist-margin", "AUGUR_26B_SHORTLIST_MARGIN")
                    .map(numeric)
                    .unwrap_or(2.),
                early,
                min_layer: min.unwrap_or(0),
                profile: get("--profile-neurons-out", "").map(PathBuf::from),
                top_k: get("--profile-top-k", "").map(integer),
            })
            .unwrap_or_else(|e| err_exit(e))
    }
}

use augur_gemma4_moe_infer::model::RoutingCounts;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::fs::OpenOptions;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

fn trace_error(message: &str) -> ! {
    err_exit(InferError::usage("routing_trace", message))
}

struct TraceExport {
    #[cfg(target_os = "linux")]
    dir: File,
    #[cfg(target_os = "linux")]
    path: PathBuf,
    #[cfg(target_os = "linux")]
    name: String,
    ids: Vec<String>,
    lines: String,
}

impl NeuronArgs {
    fn trace(&self, serving: bool, outputs: &[Option<&PathBuf>]) -> Option<TraceExport> {
        let path = self.0.get("--export-routing-trace").cloned().or_else(|| {
            std::env::var_os("AUGUR_26B_EXPORT_ROUTING_TRACE").map(|s| {
                s.into_string()
                    .unwrap_or_else(|_| trace_error("invalid trace path"))
            })
        });
        let single = self.0.get("--trace-prompt-id");
        let batch = self.0.get("--trace-prompt-ids");
        let Some(raw) = path else {
            if single.is_some() || batch.is_some() {
                trace_error("prompt id requires a trace output");
            }
            return None;
        };
        let ids = match (single, batch) {
            (Some(id), None) => vec![id.clone()],
            (None, Some(list)) if !serving && list.contains(',') => {
                list.split(',').map(String::from).collect()
            }
            _ => trace_error("specify one trace prompt id or a one-shot list"),
        };
        if ids.len() > 256
            || ids.iter().enumerate().any(|(i, id)| {
                id.is_empty()
                    || id.starts_with('-')
                    || id.len() > 64
                    || ids[..i].contains(id)
                    || !id
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
            })
        {
            trace_error("invalid or duplicate trace id");
        }
        let path = Path::new(&raw);
        if !cfg!(target_os = "linux")
            || !path.is_absolute()
            || raw.trim() != raw
            || raw.chars().any(char::is_control)
            || raw[1..].split('/').any(|p| matches!(p, "" | "." | ".."))
        {
            trace_error("expected an absolute trace file path");
        }
        for output in outputs.iter().flatten().copied().chain(
            self.0
                .get("--profile-neurons-out")
                .map(PathBuf::from)
                .iter(),
        ) {
            if std::path::absolute(output).map_or(true, |p| p == path) {
                trace_error("trace and other outputs must differ");
            }
        }
        if std::env::var("AUG_READONLY_GATE").as_deref() != Ok("0") {
            err_exit(InferError::readonly_gated(
                "routing export requires AUG_READONLY_GATE=0",
            ));
        }
        #[cfg(not(target_os = "linux"))]
        trace_error("routing export requires Linux");
        #[cfg(target_os = "linux")]
        {
            let dir = TraceExport::open_parent(path)
                .unwrap_or_else(|_| trace_error("unsafe or unavailable trace directory"));
            let name = path.file_name().unwrap().to_str().unwrap().to_owned();
            if !matches!(std::fs::symlink_metadata(TraceExport::trace_child(&dir, &name)), Err(e) if e.kind()==std::io::ErrorKind::NotFound)
            {
                trace_error("trace output exists or is inaccessible");
            }
            Some(TraceExport {
                dir,
                path: path.to_owned(),
                name,
                ids,
                lines: String::new(),
            })
        }
    }
}

impl TraceExport {
    #[cfg(target_os = "linux")]
    fn trace_child(dir: &File, name: &str) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd())).join(name)
    }

    #[cfg(target_os = "linux")]
    // Resolve each component from a pinned directory. Never follow a user symlink.
    fn open_parent(path: &Path) -> std::io::Result<File> {
        let mut dir = File::open("/")?;
        for component in path.parent().unwrap().strip_prefix("/").unwrap().iter() {
            dir = OpenOptions::new()
                .read(true)
                .custom_flags(0o200000 | 0o400000 /* O_DIRECTORY | O_NOFOLLOW */)
                .open(Self::trace_child(&dir, component.to_str().unwrap()))?;
            if dir.metadata()?.mode() & 0o002 != 0 {
                return Err(std::io::ErrorKind::PermissionDenied.into());
            }
        }
        Ok(dir)
    }

    fn append(&mut self, index: usize, pairs: Vec<(usize, usize)>) {
        use std::fmt::Write;
        if pairs.is_empty() {
            trace_error("no router selections for trace");
        }
        // IDs are restricted to ASCII identifier characters at option parsing.
        write!(self.lines, "{{\"id\":\"{}\",\"experts\":[", self.ids[index]).unwrap();
        for (i, (layer, expert)) in pairs.iter().enumerate() {
            if i != 0 {
                self.lines.push(',');
            }
            write!(self.lines, "[{layer},{expert}]").unwrap();
        }
        self.lines.push_str("]}\n");
    }

    fn publish(self) {
        if let Err(e) = self.write_new() {
            err_exit(InferError::new("routing_trace_write", e.to_string()));
        }
    }

    #[cfg(target_os = "linux")]
    fn write_new(&self) -> std::io::Result<()> {
        use std::{ffi::CString, io::Write};
        unsafe extern "C" {
            fn renameat2(
                oldfd: i32,
                old: *const std::ffi::c_char,
                newfd: i32,
                new: *const std::ffi::c_char,
                flags: u32,
            ) -> i32;
        }
        if std::env::var("AUG_READONLY_GATE").as_deref() != Ok("0")
            || self.dir.metadata()?.mode() & 0o002 != 0
        {
            return Err(std::io::ErrorKind::PermissionDenied.into());
        }
        // Long-running daemons must not write into a renamed or replaced parent.
        let current = Self::open_parent(&self.path)?.metadata()?;
        let original = self.dir.metadata()?;
        if (current.dev(), current.ino()) != (original.dev(), original.ino()) {
            return Err(std::io::ErrorKind::PermissionDenied.into());
        }
        let fd = self.dir.as_raw_fd();
        let temp = format!(".routing-{}-{}.tmp", std::process::id(), fd);
        if temp == self.name {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let tmp = Self::trace_child(&self.dir, &temp);
        let old = CString::new(temp)?;
        let new = CString::new(self.name.as_str())?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(0o400000)
            .open(&tmp)?;
        let result = (|| {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
            file.write_all(self.lines.as_bytes())?;
            file.sync_all()?;
            // SAFETY: both C strings and the directory FD live through RENAME_NOREPLACE.
            if unsafe { renameat2(fd, old.as_ptr(), fd, new.as_ptr(), 1) } != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(tmp);
        }
        result?;
        self.dir.sync_all()
    }

    #[cfg(not(target_os = "linux"))]
    fn write_new(&self) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

fn cmd_serve(args: &[String]) -> ! {
    if let Err(e) = enforce_readonly_gate() {
        err_exit(e);
    }

    let mut sock_path: Option<PathBuf> = None;
    let mut http_bind: Option<String> = None;
    let mut hf_dir: Option<PathBuf> = None;
    let mut moe_bundle: Option<PathBuf> = None;
    let mut dense_liquid_bundle: Option<PathBuf> = None;
    let mut threads: usize = default_threads();
    let mut expert_cache_mb: usize = 0;
    let mut neurons = NeuronArgs::default();
    let mut shortlist = ShortlistOptions::default();
    let mut dense_cache: Option<PathBuf> = None;
    let mut snapshot: Option<PathBuf> = None;
    let mut expert_prefetch_k: usize = 0;
    let mut budget = None;
    let mut i = 2usize;

    while i < args.len() {
        if neurons.take(args, i) {
            i += 2;
            continue;
        }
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
                hf_dir = Some(PathBuf::from(require_val(args, i, "--hf-dir")));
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
            flag @ ("--q4-full" | "--packed-shortlist" | "--draft-k" | "--exact-head" | "--active-budget-bytes") => {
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
            "--prefetch-budget-mb" => {
                budget = Some(parse_prefetch_budget(&require_val(args, i, "--prefetch-budget-mb")));
                i += 2;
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

    let budget = prefetch_budget(budget);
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
    let trace = neurons.trace(true, &[sock_path.as_ref(), snapshot.as_ref()]);
    let hf = hf_dir.unwrap_or_else(|| {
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
    let mut engine = neurons.configure(shortlist.configure(engine));
    engine.set_prefetch_budget_bytes(budget);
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

    if trace.is_some() {
        engine.enable_daemon_trace();
    }
    serve_daemon(
        &engine,
        &tokenizer,
        sock_path.as_deref(),
        http_bind.as_deref(),
    )
    .unwrap_or_else(|e| err_exit(e));
    engine.export_neurons().unwrap_or_else(|e| err_exit(e));
    if let Some(mut t) = trace {
        t.append(0, engine.daemon_routes());
        t.publish();
    }
    process::exit(0);
}

fn main() {
    #[cfg(unix)]
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("peer-serve")) {
        if let Err(e) = augur_gemma4_moe_infer::model::serve_peer() {
            eprintln!("peer-serve failed {e}");
            std::process::exit(2);
        }
        return;
    }
    let args: Vec<String> = std::env::args_os()
        .map(|s| s.into_string().unwrap_or_else(|_| err_exit(InferError::usage("args", "invalid UTF-8 argument"))))
        .collect();
    if args.get(1).map(|s| s.as_str()) == Some("health") {
        cmd_health();
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("serve") {
        cmd_serve(&args);
    }

    let mut hf_dir: Option<PathBuf> = None;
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
    let mut neurons = NeuronArgs::default();
    let mut shortlist = ShortlistOptions::default();
    let mut dense_cache: Option<PathBuf> = None;
    let mut snapshot: Option<PathBuf> = None;
    let mut expert_prefetch_k: usize = 0;
    let mut budget = None;
    let mut json_out = false;

    let mut i = 1usize;
    while i < args.len() {
        if neurons.take(&args, i) {
            i += 2;
            continue;
        }
        match args[i].as_str() {
            "--hf-dir" => {
                hf_dir = Some(PathBuf::from(require_val(&args, i, "--hf-dir")));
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
            flag @ ("--q4-full" | "--packed-shortlist" | "--draft-k" | "--exact-head" | "--active-budget-bytes") => {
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
            "--prefetch-budget-mb" => {
                budget = Some(parse_prefetch_budget(&require_val(&args, i, "--prefetch-budget-mb")));
                i += 2;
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

    let budget = prefetch_budget(budget);
    if let Err(e) = validate_sampling_params(temperature, top_p) {
        err_exit(e);
    }

    let mut trace = neurons.trace(false, &[write_out.as_ref(), snapshot.as_ref()]);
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

    let hf = hf_dir.unwrap_or_else(|| {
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
    let mut engine = neurons.configure(shortlist.configure(engine));
    engine.set_prefetch_budget_bytes(budget);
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

    // The calibrator joins its corpus with blank lines. Only explicit batch
    // mode splits it. Profile all prompts in one engine, with separate KV runs.
    let mut last_prompt = prompt_text.as_str();
    if let Some(t) = &mut trace {
        if t.ids.len() > 1 {
            let parts: Vec<_> = prompt_text.split("\n\n").collect();
            if parts.len() != t.ids.len() || parts.iter().any(|p| p.trim().is_empty()) || snapshot.is_some() {
                trace_error("batch requires one nonempty prompt per id and no snapshot");
            }
            let (last, first) = parts.split_last().unwrap();
            last_prompt = last;
            for (i, part) in first.iter().enumerate() {
                let ids = tokenizer.encode(part, true);
                let (_, run) = engine.generate_with_telemetry(&ids, max_tokens, temperature, top_p, seed)
                    .unwrap_or_else(|e| err_exit(e));
                let mut counts = RoutingCounts::default();
                counts.observe(&run);
                t.append(i, counts.ranked());
            }
        }
    }
    let prompt_ids = tokenizer.encode(last_prompt, true);
    let (gen_ids, telemetry) = if snapshot.is_some() {
        engine.generate_with_prefix_cache(&prompt_ids, max_tokens, temperature, top_p, seed)
    } else {
        engine.generate_with_telemetry(&prompt_ids, max_tokens, temperature, top_p, seed)
    }
    .unwrap_or_else(|e| err_exit(e));
    engine.export_neurons().unwrap_or_else(|e| err_exit(e));
    if let Some(mut t) = trace {
        let mut counts = RoutingCounts::default();
        counts.observe(&telemetry);
        t.append(t.ids.len() - 1, counts.ranked());
        t.publish();
    }
    let reply = tokenizer.decode(&gen_ids);

    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    if shortlist.q4_full {
        obj.insert("dense_mode".into(), JsonValue::Str("q4-full".into()));
    }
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
