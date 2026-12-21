// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use augur_gpt_oss_moe::model::{default_threads, GptOssEngine};
use augur_gpt_oss_moe::pack_hf::pack_hf_dir_with_meta;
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

use augur_gpt_oss_moe::model::neuron_fastpath::Options;
use augur_gpt_oss_moe::security::{
    path_exists_nofollow, resolve_nofollow_path, validate_dir_nofollow, O_NOFOLLOW_FLAG,
};
use augur_gpt_oss_moe::Result;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;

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

fn invalid(msg: impl Into<String>) -> InferError {
    InferError::usage("invalid_neuron_option", msg)
}
fn write_gate() -> Result<()> {
    if std::env::var("AUG_READONLY_GATE").as_deref() != Ok("0") {
        return Err(InferError::readonly_gated(
            "export requires AUG_READONLY_GATE=0",
        ));
    }
    Ok(())
}

#[derive(Default)]
struct NativeArgs(BTreeMap<String, String>);
impl NativeArgs {
    const FLAGS: [&'static str; 9] = [
        "--prefetch-budget-mb",
        "--neuron-index",
        "--profile-neurons-out",
        "--profile-top-k",
        "--shortlist-margin",
        "--early-exit-margin",
        "--early-exit-min-layer",
        "--export-routing-trace",
        "--trace-prompt-id",
    ];

    fn parse(&mut self, args: &[String], i: &mut usize) -> bool {
        let key = &args[*i];
        if !Self::FLAGS.contains(&key.as_str()) {
            return false;
        }
        let value = require_val(args, *i, key);
        if self.0.insert(key.clone(), value).is_some() {
            err_exit(invalid(format!("duplicate {key}")));
        }
        *i += 2;
        true
    }

    fn number<T: std::str::FromStr>(&self, key: &str) -> Result<Option<T>> {
        self.0
            .get(key)
            .map(|s| s.parse().map_err(|_| invalid(key)))
            .transpose()
    }

    fn open(mut self, dir: &Path, other: Option<&Path>, serve: bool) -> Result<GptOssEngine> {
        for key in Self::FLAGS {
            if !self.0.contains_key(key) {
                let name = format!(
                    "AUGUR_120B_{}",
                    key[2..].replace('-', "_").to_ascii_uppercase()
                );
                if let Some(raw) = std::env::var_os(name) {
                    self.0
                        .insert(key.to_owned(), raw.into_string().map_err(|_| invalid(key))?);
                }
            }
            if self.0.get(key).is_some_and(|s| {
                s.trim().is_empty() || s.starts_with('-') || s.chars().any(char::is_control)
            }) {
                return Err(invalid(key));
            }
        }
        let budget = self.0.get("--prefetch-budget-mb").map(|raw| {
            if !raw.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid("--prefetch-budget-mb requires decimal MiB"));
            }
            raw.parse::<usize>().ok()
                .and_then(|mb| mb.checked_mul(1024 * 1024))
                .ok_or_else(|| invalid("--prefetch-budget-mb overflows byte count"))
        }).transpose()?;
        let path = |k: &str| self.0.get(k).map(PathBuf::from);
        let options = Options {
            index: path("--neuron-index"),
            profile: path("--profile-neurons-out"),
            margin: self.number("--early-exit-margin")?,
            min_layer: self.number("--early-exit-min-layer")?,
            shortlist_margin: self.number("--shortlist-margin")?,
        };
        let k = self.number::<usize>("--profile-top-k")?;
        if [options.margin, options.shortlist_margin]
            .into_iter()
            .flatten()
            .any(|f| !f.is_finite() || f < 0.)
            || options.min_layer == Some(0)
            || k == Some(0)
            || (k.is_some() && options.profile.is_none())
            || (options.profile.is_some() && (options.index.is_some() || options.margin.is_some()))
        {
            return Err(invalid(
                "expected finite nonnegative margins, positive layer and K, and dense profiling",
            ));
        }
        let trace = path("--export-routing-trace");
        let id = self
            .0
            .get("--trace-prompt-id")
            .map(String::as_str)
            .unwrap_or("turn1");
        if id.len() > 65536 || (trace.is_none() && self.0.contains_key("--trace-prompt-id")) {
            return Err(invalid(
                "--trace-prompt-id requires a trace and at most 65536 bytes",
            ));
        }
        if serve {
            enforce_readonly_gate()?;
        }
        if trace.is_some() || options.profile.is_some() || other.is_some() {
            write_gate()?;
        }
        let mut destinations = Vec::new();
        for p in [trace.as_deref(), options.profile.as_deref(), other]
            .into_iter()
            .flatten()
        {
            let resolved = resolve_nofollow_path(p)?;
            if destinations.contains(&resolved) {
                return Err(invalid("output paths must be distinct"));
            }
            destinations.push(resolved);
        }
        let target = trace.map(|p| TraceFile::prepare(dir, &p, id)).transpose()?;
        let mut engine = GptOssEngine::open_for_cli(dir, options, k)?;
        if let Some(bytes) = budget {
            engine.set_prefetch_budget_bytes(bytes);
        }
        if let Some(out) = target {
            engine.trace_next_turn(move |pairs| out.publish(pairs));
        }
        Ok(engine)
    }
}

struct TraceFile {
    dir: File,
    parent: PathBuf,
    name: std::ffi::CString,
    id: String,
}

fn trace_io(e: std::io::Error) -> InferError {
    InferError::policy("routing_trace", e.to_string())
}
impl TraceFile {
    fn prepare(bundle: &Path, path: &Path, id: &str) -> Result<Self> {
        if path.as_os_str().as_encoded_bytes().ends_with(b"/") {
            return Err(invalid("trace requires a file name"));
        }
        let output = resolve_nofollow_path(path)?;
        if output.starts_with(validate_dir_nofollow(bundle)?) || path_exists_nofollow(&output)? {
            return Err(InferError::policy(
                "routing_trace",
                "expected a new file outside the model bundle",
            ));
        }
        let name = std::ffi::CString::new(
            output
                .file_name()
                .ok_or_else(|| invalid("missing trace name"))?
                .as_encoded_bytes(),
        )
        .map_err(|_| invalid("invalid trace name"))?;
        let parent = validate_dir_nofollow(
            output
                .parent()
                .ok_or_else(|| invalid("missing trace parent"))?,
        )?;
        // Walk from / with no-follow opens. Keep the final directory descriptor
        // through staging, no-replace publication and the durability barrier.
        let mut dir = File::open("/").map_err(trace_io)?;
        for part in parent.components() {
            if let std::path::Component::Normal(segment) = part {
                dir = OpenOptions::new()
                    .read(true)
                    .custom_flags(O_NOFOLLOW_FLAG | 0o200000)
                    .open(Self::at(&dir).join(segment))
                    .map_err(trace_io)?;
            }
        }
        let out = Self {
            dir,
            parent,
            name,
            id: id.to_string(),
        };
        out.check_parent()?;
        Ok(out)
    }
    fn at(dir: &File) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd()))
    }
    fn check_parent(&self) -> Result<()> {
        let m = self.dir.metadata().map_err(trace_io)?;
        let p =
            std::fs::symlink_metadata(validate_dir_nofollow(&self.parent)?).map_err(trace_io)?;
        if m.mode() & 2 != 0 || (m.dev(), m.ino()) != (p.dev(), p.ino()) {
            return Err(InferError::policy(
                "routing_trace",
                "world-writable or changed trace directory",
            ));
        }
        Ok(())
    }
    fn publish(&self, pairs: &[(usize, usize)]) -> Result<()> {
        write_gate()?;
        self.check_parent()?;
        let mut line = format!(
            "{{\"id\":{},\"experts\":[",
            JsonValue::Str(self.id.clone()).to_json_string()
        );
        for (i, (l, e)) in pairs.iter().enumerate() {
            if i != 0 {
                line.push(',');
            }
            line.push_str(&format!("[{l},{e}]"));
        }
        line.push_str("]}\n");
        let parent = Self::at(&self.dir);
        let mut tmp = None;
        for i in 0..64 {
            let name = format!(".augur-route-{}-{i}", process::id());
            if name.as_bytes() == self.name.as_bytes() {
                continue;
            }
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(O_NOFOLLOW_FLAG)
                .open(parent.join(&name))
            {
                Ok(file) => {
                    tmp = Some((name, file));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(trace_io(e)),
            }
        }
        let (temp, mut file) =
            tmp.ok_or_else(|| InferError::new("routing_trace", "no free staging name"))?;
        let staged = parent.join(&temp);
        let publish = (|| {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(trace_io)?;
            file.write_all(line.as_bytes()).map_err(trace_io)?;
            file.sync_all().map_err(trace_io)?;
            self.check_parent()?;
            let src = std::ffi::CString::new(temp).expect("generated filename");
            let fd = self.dir.as_raw_fd();
            unsafe extern "C" {
                fn renameat2(
                    oldfd: i32,
                    old: *const std::ffi::c_char,
                    newfd: i32,
                    new: *const std::ffi::c_char,
                    flags: u32,
                ) -> i32;
            }
            // SAFETY: both names are live C strings relative to the pinned
            // open directory. RENAME_NOREPLACE prevents a concurrent overwrite.
            if unsafe { renameat2(fd, src.as_ptr(), fd, self.name.as_ptr(), 1) } != 0 {
                return Err(trace_io(std::io::Error::last_os_error()));
            }
            Ok(())
        })();
        if let Err(e) = publish {
            let _ = std::fs::remove_file(staged);
            return Err(e);
        }
        self.dir.sync_all().map_err(|e| {
            InferError::new(
                "routing_trace",
                format!("trace renamed, directory sync failed: {e}"),
            )
        })
    }
}

fn cmd_infer(args: &[String]) -> ! {
    let mut moe_bundle: Option<PathBuf> = None;
    let mut prompt = String::new();
    let mut max_tokens: usize = 8;
    let mut threads: usize = default_threads();
    let mut out_path: Option<PathBuf> = None;
    let mut native = NativeArgs::default();
    let mut i = 2usize;

    while i < args.len() {
        if native.parse(args, &mut i) {
            continue;
        }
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
    let engine = match native.open(&bundle_dir, out_path.as_deref(), false) {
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
    let mut sock_path: Option<PathBuf> = None;
    let mut http_bind: Option<String> = None;
    let mut moe_bundle: Option<PathBuf> = None;
    let mut threads: usize = default_threads();
    let mut native = NativeArgs::default();
    let mut i = 2usize;

    while i < args.len() {
        if native.parse(args, &mut i) {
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
    let engine = match native.open(&bundle_dir, sock_path.as_deref(), true) {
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
    let mut hf_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut model_id: Option<String> = None;
    let mut license: Option<String> = None;
    let mut delete_verified_shards = false;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--hf-dir" => {
                if hf_dir.is_some() {
                    eprintln!("augur-gpt-oss-moe: duplicate --hf-dir");
                    process::exit(2);
                }
                hf_dir = Some(PathBuf::from(require_val(args, i, "--hf-dir")));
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
    let Some(hf_dir) = hf_dir else {
        eprintln!("augur-gpt-oss-moe: --hf-dir is required");
        process::exit(2);
    };
    let Some(out_dir) = out_dir else {
        eprintln!("augur-gpt-oss-moe: --out-dir is required");
        process::exit(2);
    };
    match pack_hf_dir_with_meta(
        &hf_dir,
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
    #[cfg(unix)]
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("peer-serve")) {
        if let Err(e) = augur_gpt_oss_moe::model::serve_peer() {
            eprintln!("peer-serve failed {e}");
            std::process::exit(2);
        }
        return;
    }
    let args: Vec<String> = std::env::args_os().map(|s| s.into_string().unwrap_or_else(|_| err_exit(invalid("non-UTF-8 argument")))).collect();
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
