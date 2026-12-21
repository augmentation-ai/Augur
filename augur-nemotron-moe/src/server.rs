// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Private-only HTTP server (loopback / private RFC 1918 interface) and
//! atomic 0600 MOVED_TO Unix socket daemon (/proc/self/fd/<dirfd>/s bind).

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use crate::json::{strict_json_parse, JsonValue};
use crate::model::{
    context_error, sample_token_centered, HybridState, NemotronModel, PackIndex, SimpleTokenizer,
};
use crate::nvfp4::{default_threads, MAX_THREADS};
use crate::model::neuron_fastpath::{Metrics, Options, Runtime, NONBLOCK};
use std::sync::Arc;
use crate::security::{
    acquire_flock_nonblocking_preserve, enforce_readonly_gate,
    expected_license_for_nemotron_origin, resolve_abs_path, validate_nvidia_nemotron_provenance,
    validate_path_nofollow, FlockGuard, InferError, Result, O_NOFOLLOW_FLAG,
};

pub const MAX_REQUEST_BYTES: usize = 1024 * 1024; // 1 MiB
const SOCKET_TIMEOUT_SECS: u64 = 5;
const MAX_SUN_PATH_BYTES: usize = 107;
static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn validate_private_http_bind(bind_arg: &str) -> Result<SocketAddr> {
    if bind_arg.contains('%') {
        return Err(InferError::policy(
            "non_private_http_bind_refused",
            "refused scoped IPv6 address in --http-bind",
        ));
    }
    let addr: SocketAddr = bind_arg.parse().map_err(|_| {
        InferError::policy(
            "invalid_http_bind",
            format!("--http-bind must be <ip>:<port>, got {bind_arg:?}"),
        )
    })?;
    let allowed = match addr {
        SocketAddr::V4(v4) => {
            let oct = v4.ip().octets();
            oct == [127, 0, 0, 1] || oct == [172, 18, 0, 1]
        }
        SocketAddr::V6(v6) => v6.ip().is_loopback() && v6.scope_id() == 0,
    };
    if !allowed {
        return Err(InferError::policy(
            "non_private_http_bind_refused",
            format!(
                "refused non-allowlisted --http-bind {}; only loopback or private RFC 1918 interface allowed",
                addr.ip()
            ),
        ));
    }
    Ok(addr)
}

/// Parses RFC 9112 OWS (`SP` / `HTAB`) `Content-Length` header value strictly.
pub fn parse_rfc9112_content_length(raw_val: &str) -> Result<usize> {
    let trimmed = raw_val.trim_matches(|c| c == ' ' || c == '\t');
    if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return Err(InferError::policy(
            "invalid_content_length",
            format!("invalid Content-Length: {raw_val:?}"),
        ));
    }
    let len = trimmed
        .parse::<usize>()
        .map_err(|_| InferError::policy("content_length_overflow", "Content-Length overflow"))?;
    if len > MAX_REQUEST_BYTES {
        return Err(InferError::policy(
            "payload_too_large",
            format!("Content-Length {len} exceeds {MAX_REQUEST_BYTES} bytes"),
        ));
    }
    Ok(len)
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_json_error(code: &str, message: &str) -> String {
    format!(
        r#"{{"error":{{"code":{},"message":{}}}}}"#,
        json_escape_str(code),
        json_escape_str(message)
    )
}

fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn http_json_error(stream: &mut TcpStream, status: &str, code: &str, message: &str) {
    let body = format_json_error(code, message);
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

#[derive(Default)]
struct Hints {
    inspected: usize,
    pairs: Vec<(usize, usize)>,
    off: bool,
}

impl Hints {
    fn extend(&mut self, value: &str) {
        let number = |raw: &str| {
            if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            raw.parse::<usize>().ok()
        };
        for raw in value.split(',').take(64 - self.inspected) {
            self.inspected += 1;
            if let Some((l, e)) = raw.trim_matches([' ', '\t']).split_once(':') {
                if let (Some(l), Some(e)) = (number(l), number(e)) {
                    if !self.pairs.contains(&(l, e)) {
                        self.pairs.push((l, e));
                    }
                }
            }
        }
    }
}

// One lazy, bounded queue. No weight opens on the inference thread, and
// no prefetched file can participate in inference without normal verification.
struct Prefetch {
    pack: PathBuf,
    tx: Option<std::sync::mpsc::SyncSender<Vec<String>>>,
}
impl Prefetch {
    fn submit(&mut self, model: &NemotronModel, hints: &Hints, metrics: &Metrics) {
        let Some(reg) = &model.expert_registry else {
            return;
        };
        let files: Vec<_> = hints
            .pairs
            .iter()
            .filter_map(|&(layer, id)| {
                let crate::model::BlockWeights::Moe(m) = model.blocks.get(layer)? else {
                    return None;
                };
                let rel = m.expert_rel_paths.get(id)?;
                reg.has_entry(rel).then(|| rel.clone())
            })
            .collect();
        if files.is_empty() {
            return;
        }
        if self.tx.is_none() {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<String>>(2);
            let pack = self.pack.clone();
            let spawn = std::thread::Builder::new()
                .name("nemotron-readahead".into())
                .spawn(move || {
                    for batch in rx {
                        for rel in batch {
                            let path = pack.join(rel);
                            if validate_path_nofollow(&path).is_err() {
                                continue;
                            }
                            if let Ok(f) = OpenOptions::new()
                                .read(true)
                                .custom_flags(O_NOFOLLOW_FLAG | NONBLOCK)
                                .open(path)
                            {
                                if f.metadata().is_ok_and(|m| m.is_file() && m.nlink() == 1) {
                                    unsafe extern "C" {
                                        fn posix_fadvise(
                                            fd: i32,
                                            off: i64,
                                            len: i64,
                                            advice: i32,
                                        ) -> i32;
                                    }
                                    // SAFETY: the regular file descriptor remains live. Linux POSIX_FADV_WILLNEED.
                                    unsafe {
                                        posix_fadvise(f.as_raw_fd(), 0, 1 << 20, 3);
                                    }
                                }
                            }
                        }
                    }
                });
            if spawn.is_err() {
                return;
            }
            self.tx = Some(tx);
        }
        let count = files.len() as u64;
        if self
            .tx
            .as_ref()
            .is_some_and(|tx| tx.try_send(files).is_ok())
        {
            metrics.hints.fetch_add(count, Ordering::Relaxed);
        }
    }
}

struct Chat {
    hints: Hints,
    system: usize,
    ids: Vec<usize>,
    output: usize,
    stream: bool,
}

fn prepare_chat(body: &[u8], loaded: &str, index: &PackIndex<'_>, capacity: usize) -> Result<Chat> {
    if index.tokenizer.vocab.is_empty() {
        return Err(InferError::policy("invalid_vocab", "empty vocabulary"));
    }
    let json = strict_json_parse(body)?;
    let obj = json
        .as_obj()
        .ok_or_else(|| InferError::policy("invalid_request", "expected object"))?;
    if ["image_rgb", "image_url", "images"]
        .iter()
        .any(|key| !matches!(obj.get(*key), None | Some(JsonValue::Null)))
    {
        return Err(InferError::policy(
            "unsupported_image_input",
            "this model accepts text only",
        ));
    }
    if obj.get("model").and_then(JsonValue::as_str) != Some(loaded) {
        return Err(InferError::policy(
            "model_mismatch",
            "requested model is not loaded",
        ));
    }
    let stream = match obj.get("stream") {
        None => false,
        Some(JsonValue::Bool(b)) => *b,
        _ => return Err(InferError::policy("bad_stream", "stream must be boolean")),
    };
    let requested = match obj.get("max_tokens") {
        None => None,
        Some(JsonValue::Int(n @ 1..=4096)) => Some(*n as usize),
        _ => {
            return Err(InferError::policy(
                "bad_max_tokens",
                "max_tokens must be in 1..=4096",
            ))
        }
    };
    let invalid = || {
        InferError::policy(
            "invalid_messages",
            "expected role and string content for each message",
        )
    };
    let messages = obj
        .get("messages")
        .and_then(JsonValue::as_arr)
        .filter(|m| !m.is_empty())
        .ok_or_else(invalid)?;
    let mut prompt = String::new();
    let mut system_end = 0;
    for message in messages {
        let msg = message.as_obj().ok_or_else(invalid)?;
        let role = msg
            .get("role")
            .and_then(JsonValue::as_str)
            .ok_or_else(invalid)?;
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(invalid());
        }
        let text = msg
            .get("content")
            .and_then(JsonValue::as_str)
            .ok_or_else(invalid)?;
        if index.chat_markers {
            if text.contains("<|im_start|>") || text.contains("<|im_end|>") {
                return Err(invalid());
            }
            prompt.push_str("<|im_start|>");
            prompt.push_str(role);
            prompt.push('\n');
            prompt.push_str(text);
            prompt.push_str("<|im_end|>\n");
        } else {
            // Plain packs use one JSON-quoted string per line, including embedded newlines.
            prompt.push_str(role);
            prompt.push_str(": ");
            prompt.push_str(&json_escape_str(text));
            prompt.push('\n');
        }
        if matches!(role, "system" | "developer") {
            system_end = prompt.len();
        }
    }
    prompt.push_str(if index.chat_markers {
        "<|im_start|>assistant\n"
    } else {
        "assistant: "
    });
    let limit = capacity
        .checked_sub(requested.unwrap_or(1))
        .ok_or_else(context_error)?;
    let ids = index.encode(&prompt, limit)?;
    let output = requested.unwrap_or_else(|| (capacity - ids.len()).min(192));
    // A literal pack token may cross the message boundary. Save only
    // complete IDs that also occur at the start of the actual prompt.
    let system = if system_end == 0 {
        0
    } else {
        index
            .encode(&prompt[..system_end], usize::MAX)
            .map(|before| before.iter().zip(&ids).take_while(|(a, b)| a == b).count())
            .unwrap_or(0)
    };
    Ok(Chat {
        hints: Hints::default(),
        system,
        ids,
        output,
        stream,
    })
}

const MAX_PREFIX_TOKENS: usize = 4096;
const MAX_ENTRIES: usize = 4;

struct Checkpoint {
    ids: Vec<usize>,
    state: HybridState,
    experts: std::collections::BTreeSet<String>,
}

#[derive(Default)]
struct PrefixCache(Vec<Checkpoint>);

impl PrefixCache {
    fn tokens(&self) -> usize {
        self.0.iter().map(|e| e.ids.len()).sum()
    }

    fn lookup(&self, ids: &[usize]) -> Option<usize> {
        // Mamba is recurrent. A longer snapshot cannot be truncated to
        // a divergent prefix. Only exact hybrid boundaries are resumable.
        self.0
            .iter()
            .enumerate()
            .filter(|(_, e)| e.ids.len() < ids.len() && ids.starts_with(&e.ids))
            .max_by_key(|(_, e)| e.ids.len())
            .map(|(i, _)| i)
    }

    fn commit(&mut self, reply: Reply) {
        if let Some(i) = reply.parent {
            self.0[i..].rotate_left(1);
        }
        for entry in reply.pending {
            self.0.retain(|e| e.ids != entry.ids);
            self.0.push(entry);
            while self.0.len() > MAX_ENTRIES || self.tokens() > MAX_PREFIX_TOKENS {
                self.0.remove(0);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
const O_DIRECTORY_FLAG: i32 = 0o40_000;
#[cfg(not(target_arch = "aarch64"))]
const O_DIRECTORY_FLAG: i32 = 0o200_000;

/// One output per service invocation. Pin the destination directory at
/// startup, and verify its name still refers to it before publication.
pub struct RoutingTrace {
    path: PathBuf,
    dir: File,
    id: String,
    counts: crate::model::RoutingCounts,
}

fn trace_gate() -> Result<()> {
    if std::env::var_os("AUG_READONLY_GATE").as_deref() != Some(std::ffi::OsStr::new("0")) {
        return Err(InferError::readonly(
            "calibration output requires AUG_READONLY_GATE=0",
        ));
    }
    Ok(())
}

impl RoutingTrace {
    pub fn from_flags(
        flags: &std::collections::BTreeMap<String, String>,
        pack: &Path,
    ) -> Result<Option<Self>> {
        if flags.contains_key("--profile-neurons-out")
            || std::env::var_os("AUGUR_NEMOTRON_PROFILE_NEURONS_OUT").is_some()
        {
            trace_gate()?;
        }
        let value = flags
            .get("--export-routing-trace")
            .map(std::ffi::OsString::from)
            .or_else(|| std::env::var_os("AUGUR_NEMOTRON_EXPORT_ROUTING_TRACE"));
        let id = flags.get("--trace-prompt-id");
        let Some(value) = value else {
            if id.is_some() {
                return Err(InferError::usage("trace id requires an export path"));
            }
            return Ok(None);
        };
        let id = id
            .filter(|s| {
                (1..=64).contains(&s.len())
                    && !s.starts_with('-')
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            })
            .ok_or_else(|| InferError::usage("expected a safe --trace-prompt-id"))?;
        let invalid = || InferError::usage("invalid or unavailable routing trace output");
        let raw = value.to_str().ok_or_else(invalid)?;
        let path = Path::new(raw);
        if !path.is_absolute()
            || raw.trim() != raw
            || raw.chars().any(char::is_control)
            || raw[1..].split('/').any(|s| matches!(s, "" | "." | "..") || s.len() > 255)
        {
            return Err(invalid());
        }
        trace_gate()?;
        validate_path_nofollow(path).map_err(|_| invalid())?;
        if path.starts_with(pack.canonicalize().map_err(|_| invalid())?) {
            return Err(invalid());
        }
        let profile = flags
            .get("--profile-neurons-out")
            .map(std::ffi::OsString::from)
            .or_else(|| std::env::var_os("AUGUR_NEMOTRON_PROFILE_NEURONS_OUT"));
        if let Some(p) = profile {
            if std::path::absolute(p).map_err(|_| invalid())? == path {
                return Err(invalid());
            }
        }
        if let Some(socket) = flags.get("--socket") {
            let sock = std::path::absolute(socket).map_err(|_| invalid())?;
            let name = sock
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(invalid)?;
            if [
                sock.with_file_name(format!(".{name}.lock")),
                sock.with_file_name(format!("{name}.lock")),
                sock,
            ]
            .contains(&path.to_owned())
            {
                return Err(invalid());
            }
        }
        let dir = Self::parent(path).map_err(|_| invalid())?;
        if !matches!(fs::symlink_metadata(path),Err(e) if e.kind()==std::io::ErrorKind::NotFound) {
            return Err(invalid());
        }
        Ok(Some(Self {
            path: path.into(),
            dir,
            id: id.clone(),
            counts: Default::default(),
        }))
    }

    fn child(dir: &File, name: &std::ffi::OsStr) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd())).join(name)
    }

    fn parent(path: &Path) -> std::io::Result<File> {
        use std::io::ErrorKind;
        let mut dir = File::open("/")?;
        for component in path.parent().ok_or(ErrorKind::InvalidInput)?.components() {
            if let std::path::Component::Normal(name) = component {
                dir = OpenOptions::new()
                    .read(true)
                    .custom_flags(O_NOFOLLOW_FLAG | O_DIRECTORY_FLAG)
                    .open(Self::child(&dir, name))?;
                if dir.metadata()?.mode() & 0o002 != 0 {
                    return Err(ErrorKind::PermissionDenied.into());
                }
            }
        }
        Ok(dir)
    }

    fn publish(self) -> std::io::Result<()> {
        use std::io::ErrorKind;
        let pairs = self.counts.ranked();
        if pairs.is_empty() {
            return Err(ErrorKind::InvalidData.into());
        }
        let data = pairs
            .iter()
            .map(|(layer, expert)| format!("[{layer},{expert}]"))
            .collect::<Vec<_>>()
            .join(",");
        let record = format!("{{\"id\":\"{}\",\"experts\":[{}]}}\n", self.id, data);
        let same = |a: &fs::Metadata, b: &fs::Metadata| (a.dev(), a.ino()) == (b.dev(), b.ino());
        let check_dir = || -> std::io::Result<()> {
            if !same(
                &Self::parent(&self.path)?.metadata()?,
                &self.dir.metadata()?,
            ) || trace_gate().is_err()
            {
                return Err(ErrorKind::PermissionDenied.into());
            }
            Ok(())
        };
        check_dir()?;
        let dst = Self::child(
            &self.dir,
            self.path.file_name().ok_or(ErrorKind::InvalidInput)?,
        );
        let name = format!(
            ".route-{}-{}.tmp",
            std::process::id(),
            STAGE_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let tmp = Self::child(&self.dir, name.as_ref());
        if tmp == dst {
            return Err(ErrorKind::InvalidInput.into());
        }
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&tmp)?;
        let result = (|| {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            file.write_all(record.as_bytes())?;
            file.sync_all()?;
            check_dir()?;
            let m = fs::symlink_metadata(&tmp)?;
            if !same(&m, &file.metadata()?) || m.nlink() != 1 || m.mode() & 0o7777 != 0o600 {
                return Err(ErrorKind::InvalidData.into());
            }
            rename_noreplace(&tmp, &dst)?;
            self.dir.sync_all()
        })();
        if result.is_err() {
            if let (Ok(a), Ok(b)) = (file.metadata(), fs::symlink_metadata(&tmp)) {
                if same(&a, &b) {
                    let _ = fs::remove_file(tmp);
                }
            }
        }
        result
    }
}

struct Session<'a> {
    trace: Option<RoutingTrace>,
    trace_error: Option<InferError>,
    sparse_hits: Arc<AtomicU64>,
    runtime: Option<Runtime>,
    prefetch: Option<Prefetch>,
    model: &'a mut NemotronModel,
    prefix_kv_cache: PrefixCache,
    threads: usize,
}

struct Reply {
    content: String,
    reason: &'static str,
    usage: String,
    parent: Option<usize>,
    pending: Vec<Checkpoint>,
}

impl Reply {
    fn json(&self, model: &str) -> String {
        format!(
            r#"{{"id":"nemotron-chat-1","object":"chat.completion","model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}}},"finish_reason":"{}"}}],"usage":{}}}"#,
            json_escape_str(model),
            json_escape_str(&self.content),
            self.reason,
            self.usage
        )
    }
}

fn aborted() -> InferError {
    InferError::io("stream_aborted", "client disconnected")
}

impl<'a> Session<'a> {
    fn new(model: &'a mut NemotronModel, threads: usize) -> Self {
        Self {
            model,
            threads,
            runtime: None,
            trace: None,
            trace_error: None,
            sparse_hits: Arc::default(),
            prefetch: None,
            prefix_kv_cache: PrefixCache::default(),
        }
    }

    // Called after the terminal flush and peer check, under the session lock.
    // Failed turns never consume the ID or contribute to the next trace.
    fn delivered(&mut self, reply: Reply) {
        self.prefix_kv_cache.commit(reply);
        if let Some(trace) = self.trace.take() {
            if let Err(e) = trace.publish() {
                let err = InferError::io("routing_trace_write", e.to_string());
                eprintln!("ERR: {err}");
                self.trace_error = Some(err);
            }
        }
    }

    fn trace_status(&mut self) -> Result<()> {
        self.trace_error.take().map_or(Ok(()), Err)
    }

    fn generate(
        &mut self,
        chat: &Chat,
        tokenizer: &SimpleTokenizer,
        check: impl Fn() -> Result<()>,
        emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Reply> {
        if let Some(run) = &mut self.runtime {
            run.off = chat.hints.off;
        }
        let result = if let Some(trace) = &mut self.trace {
            trace.counts = Default::default();
            self.generate_inner::<true>(chat, tokenizer, check, emit)
        } else {
            self.generate_inner::<false>(chat, tokenizer, check, emit)
        };
        let result = result.and_then(|reply| {
            if let Some(run) = &mut self.runtime {
                run.finish()?;
            }
            Ok(reply)
        });
        if let Some(reg) = &mut self.model.expert_registry {
            reg.prefix_experts = None;
        }
        if result.as_ref().is_err_and(|e| e.code != "stream_aborted") {
            self.prefix_kv_cache.0.clear();
        }
        result
    }

    fn generate_inner<const TRACE: bool>(
        &mut self,
        chat: &Chat,
        tokenizer: &SimpleTokenizer,
        check: impl Fn() -> Result<()>,
        mut emit: impl FnMut(&str) -> Result<()>,
    ) -> Result<Reply> {
        check()?;
        if tokenizer.vocab.len() != self.model.cfg.vocab_size || chat.ids.is_empty() {
            return Err(InferError::policy(
                "invalid_prompt",
                "empty prompt or incompatible vocabulary",
            ));
        }
        let parent = if TRACE || self.runtime.as_ref().is_some_and(Runtime::profiling) {
            None // Calibration observes every prompt row, even on repeated prompts.
        } else {
            self.prefix_kv_cache.lookup(&chat.ids)
        };
        let hit = parent.map(|i| &self.prefix_kv_cache.0[i]);
        if let Some(reg) = &mut self.model.expert_registry {
            // Validate every expert behind a reused state, including experts
            // that the new suffix will never select.
            reg.prefix_experts = Some(Default::default());
            if let Some(entry) = hit {
                for path in &entry.experts {
                    check()?;
                    reg.with_verified_expert(path, |_| Ok(()))?;
                }
            }
        }
        let mut state = hit.map_or_else(|| self.model.new_state(), |e| e.state.clone());
        let hits = state.pos;
        let mut pending = Vec::new();
        let mut logits = Vec::new();
        let mut advance = |model: &mut NemotronModel, id, state: &mut HybridState, logits| {
            if TRACE || self.runtime.is_some() {
                let mut kernel = crate::model::Observed::<TRACE> {
                    runtime: self.runtime.as_mut(),
                    sparse_hits: &self.sparse_hits,
                    counts: if TRACE { self.trace.as_mut().map(|t| &mut t.counts) } else { None },
                };
                model.planned_step(id, state, self.threads, logits, &check, &mut kernel)
            } else {
                model.request_step(id, state, self.threads, logits, &check)
            }
        };
        let end = (chat.ids.len() - 1).min(MAX_PREFIX_TOKENS);
        let system = chat.system.min(end);
        // Prefer a stable system boundary when both states would exceed the budget.
        let last = if system + end > MAX_PREFIX_TOKENS {
            system
        } else {
            end
        };
        for &id in &chat.ids[hits..] {
            check()?;
            let final_id = state.pos + 1 == chat.ids.len();
            logits = advance(self.model, id, &mut state, final_id)?;
            if state.pos == system || state.pos == last {
                check()?;
                pending.push(Checkpoint {
                    ids: chat.ids[..state.pos].to_vec(),
                    state: state.clone(),
                    experts: self
                        .model
                        .expert_registry
                        .as_ref()
                        .and_then(|r| r.prefix_experts.clone())
                        .unwrap_or_default(),
                });
            }
        }
        if let Some(reg) = &mut self.model.expert_registry {
            reg.prefix_experts = None;
        }
        let mut visible = Visible::default();
        let mut content = String::new();
        let mut count = 0;
        for step in 0..chat.output {
            check()?;
            let id = sample_token_centered(&logits, 0.0, 0.5)?;
            count += 1;
            let delta = visible.push(&tokenizer.vocab[id], step + 1 == chat.output);
            check()?;
            if !delta.is_empty() {
                emit(&delta)?;
                content.push_str(&delta);
            }
            if visible.stopped || step + 1 == chat.output {
                break;
            }
            check()?;
            logits = advance(self.model, id, &mut state, true)?;
        }
        check()?;
        let usage = format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{count},"total_tokens":{},"prefix_cache_hits":{hits}}}"#,
            chat.ids.len(),
            chat.ids.len() + count
        );
        Ok(Reply {
            content,
            usage,
            parent,
            pending,
            reason: if visible.stopped { "stop" } else { "length" },
        })
    }
}

// Process raw input before publishing a delta. When removing a span joins
// two fragments, continue matching the pending prefix, even across tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Span {
    Think,
    Thought,
    Bracket,
    Channel,
    Tool,
    Call,
    Response,
}

#[derive(Clone, Copy)]
enum Action {
    Open(Span),
    Close(Span),
    ChannelLabel,
    TurnLabel,
    Discard,
    Stop,
}

const MARKERS: &[(&str, Action)] = {
    use Action::*;
    use Span::*;
    &[
        ("<think>", Open(Think)),
        ("<|think|>", Open(Think)),
        ("</think>", Close(Think)),
        ("</think|>", Close(Think)),
        ("<think|>", Close(Think)),
        ("<|/think|>", Close(Think)),
        ("<thought>", Open(Thought)),
        ("<|thought>", Open(Thought)),
        ("<|thought|>", Open(Thought)),
        ("</thought>", Close(Thought)),
        ("</thought|>", Close(Thought)),
        ("<thought|>", Close(Thought)),
        ("<|/thought|>", Close(Thought)),
        ("[thought]", Open(Bracket)),
        ("[/thought]", Close(Bracket)),
        ("<|channel>", ChannelLabel),
        ("<channel|>", Close(Channel)),
        ("<|tool>", Open(Tool)),
        ("<tool|>", Close(Tool)),
        ("<|tool_call>", Open(Call)),
        ("<tool_call|>", Close(Call)),
        ("<|tool_response>", Open(Response)),
        ("<tool_response|>", Close(Response)),
        ("<|turn>", TurnLabel),
        ("<bos>", Discard),
        ("<|im_end|>", Stop),
        ("<|im_start|>", Stop),
        ("<|endoftext|>", Stop),
        ("<|eot_id|>", Stop),
        ("<eos>", Stop),
        ("</s>", Stop),
        ("<turn|>", Stop),
        ("<end_of_turn>", Stop),
    ]
};

#[derive(Default)]
struct Visible {
    // Each open span shields any unfinished outer prefix from its content.
    hidden: Vec<(Span, usize)>,
    pending: String,
    label: Option<Action>,
    name: String,
    stopped: bool,
}

impl Visible {
    fn close(&mut self, kind: Span) {
        if let Some(&(top, depth)) = self.hidden.last() {
            if top == kind {
                self.pending.truncate(depth);
                self.hidden.pop();
            }
        }
    }

    fn action(&mut self, action: Action) {
        match action {
            Action::Open(kind) => self.hidden.push((kind, self.pending.len())),
            Action::Close(kind) => self.close(kind),
            Action::ChannelLabel | Action::TurnLabel => self.label = Some(action),
            Action::Stop => self.stopped = true,
            Action::Discard => {}
        }
    }

    fn label_char(&mut self, label: Action, c: char, out: &mut String) {
        // Only a fully delimited final channel may resume public prose.
        // An unknown or malformed channel hides its entire body.
        let channel = matches!(label, Action::ChannelLabel);
        let labels: &[&str] = if channel {
            &["final\n", "final\r\n"]
        } else {
            &[
                "model\n",
                "assistant\n",
                "user\n",
                "system\n",
                "model\r\n",
                "assistant\r\n",
                "user\r\n",
                "system\r\n",
            ]
        };
        self.name.push(c);
        if labels.contains(&self.name.as_str()) {
            self.label = None;
            self.name.clear();
            if channel {
                self.close(Span::Channel);
            }
        } else if !labels.iter().any(|label| label.starts_with(&self.name)) {
            self.label = None;
            let name = std::mem::take(&mut self.name);
            if channel {
                self.action(Action::Open(Span::Channel));
                // The first mismatching character could begin a closing tag.
                self.raw_char(c, out);
            } else {
                // A turn opener need not have a role. Preserve ordinary text.
                for ch in name.chars() {
                    self.raw_char(ch, out);
                }
            }
        }
    }

    fn raw_char(&mut self, c: char, out: &mut String) {
        let floor = self.hidden.last().map_or(0, |&(_, n)| n);
        if self.pending.len() == floor && !matches!(c, '<' | '[') {
            if self.hidden.is_empty() {
                out.push(c);
            }
            return;
        }
        // Unresolved fragments share one buffer. The last introducer is
        // at most one marker length from the end. Truncating a match
        // exposes an earlier prefix for the next raw character.
        self.pending.push(c);
        let start = self.pending.rfind(['<', '[']).expect("marker introducer");
        let part = &self.pending[start..];
        for &(tag, action) in MARKERS {
            if tag
                .as_bytes()
                .get(..part.len())
                .is_some_and(|p| p.eq_ignore_ascii_case(part.as_bytes()))
            {
                if tag.len() == part.len() {
                    self.pending.truncate(start);
                    self.action(action);
                }
                return;
            }
        }
        // No control marker can extend this text. Previously held fragments
        // are now ordinary prose, unless inside a private span.
        if self.hidden.is_empty() {
            out.push_str(&self.pending);
            self.pending.clear();
        } else {
            self.pending.truncate(floor);
        }
    }

    fn push(&mut self, piece: &str, final_piece: bool) -> String {
        let mut out = String::new();
        for c in piece.chars() {
            if self.stopped {
                break;
            }
            if let Some(label) = self.label {
                self.label_char(label, c, &mut out);
            } else {
                self.raw_char(c, &mut out);
            }
        }
        if self.stopped || final_piece {
            // Peel adjacent unfinished tags at EOF. Bare comparison signs
            // and bracket punctuation in visible prose are legitimate.
            let visible = self.hidden.first().map_or(self.pending.len(), |&(_, n)| n);
            let mut rest = &self.pending[..visible];
            while !rest.is_empty() {
                let n = rest[1..].find(['<', '[']).map_or(rest.len(), |i| i + 1);
                if n == 1 {
                    out.push_str(&rest[..n]);
                }
                rest = &rest[n..];
            }
            self.pending.clear();
            self.hidden.clear();
            self.label = None;
            self.name.clear();
        }
        out
    }
}

pub fn handle_chat_request_with_model(
    body: &[u8],
    loaded_model: &str,
    model: &mut NemotronModel,
    tokenizer: &SimpleTokenizer,
) -> (u16, String) {
    let chat = match prepare_chat(
        body,
        loaded_model,
        &PackIndex::new(tokenizer),
        model.cfg.max_position_embeddings,
    ) {
        Ok(chat) => chat,
        Err(e) => return (400, format_json_error(e.code, &e.message)),
    };
    match Session::new(model, default_threads()).generate(&chat, tokenizer, || Ok(()), |_| Ok(())) {
        Ok(reply) => (200, reply.json(loaded_model)),
        Err(e) => (500, format_json_error(e.code, &e.message)),
    }
}

// A FIN (including EOF on peek) only closes the request direction. A reader
// may still be waiting for every response byte. Abort on HUP, errors or failed
// writes, without consuming pipelined input or waiting for the peer.
fn peer_alive(stream: &impl AsRawFd, unix: bool) -> bool {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 0x0001;
    const POLLERR: i16 = 0x0008;
    const POLLHUP: i16 = 0x0010;
    const POLLNVAL: i16 = 0x0020;
    const MSG_PEEK: i32 = 0x02;
    const MSG_DONTWAIT: i32 = 0x40;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    let fd = stream.as_raw_fd();
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: pfd points to one initialized PollFd for a live socket descriptor.
    let rc = unsafe { poll(&mut pfd, 1, 0) };
    if rc < 0 {
        return std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
    }
    if rc == 0 {
        return true;
    }
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
        return false;
    }
    if unix {
        return true;
    }
    if (pfd.revents & POLLIN) != 0 {
        let mut b = 0u8;
        // SAFETY: non-blocking 1-byte peek on a live socket descriptor.
        let n = unsafe { recv(fd, &mut b as *mut u8, 1, MSG_PEEK | MSG_DONTWAIT) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if !matches!(
                err.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) {
                return false;
            }
        }
    }
    true
}

fn tcp_peer_alive(stream: &TcpStream) -> bool {
    peer_alive(stream, false)
}

fn check_peer(stream: &TcpStream) -> Result<()> {
    if tcp_peer_alive(stream) {
        Ok(())
    } else {
        Err(aborted())
    }
}

struct Service<'a> {
    sparse_hits: Arc<AtomicU64>,
    policy_off: AtomicU64,
    metrics: Arc<Metrics>,
    session: Mutex<Session<'a>>,
    capacity: usize,
    cache_tokens: AtomicUsize,
    sse_aborts: AtomicU64,
    json_aborts: AtomicU64,
    threads: usize,
}

impl<'a> Service<'a> {
    fn new(model: &'a mut NemotronModel, threads: usize) -> Self {
        let session = Session::new(model, threads);
        Self {
            sparse_hits: Arc::clone(&session.sparse_hits),
            policy_off: AtomicU64::new(0),
            metrics: Arc::default(),
            capacity: session.model.cfg.max_position_embeddings,
            session: Mutex::new(session),
            cache_tokens: AtomicUsize::new(0),
            sse_aborts: AtomicU64::new(0),
            json_aborts: AtomicU64::new(0),
            threads,
        }
    }

    fn acquire(
        &self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<std::sync::MutexGuard<'_, Session<'a>>> {
        loop {
            check()?;
            match self.session.try_lock() {
                Ok(guard) => {
                    check()?;
                    return Ok(guard);
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(3))
                }
                Err(_) => {
                    return Err(InferError::io(
                        "server_unavailable",
                        "inference lock poisoned",
                    ))
                }
            }
        }
    }

    fn respond(&self, stream: &TcpStream, chat: Chat, name: &str, tokenizer: &SimpleTokenizer) {
        self.respond_to(&mut &*stream, &chat, name, tokenizer, || check_peer(stream));
    }

    fn respond_to(
        &self,
        writer: &mut impl Write,
        chat: &Chat,
        name: &str,
        tokenizer: &SimpleTokenizer,
        check: impl Fn() -> Result<()>,
    ) {
        // Count once per failed transport, including admission and the final flush.
        if self.deliver(writer, chat, name, tokenizer, &check).is_err() {
            let counter = if chat.stream {
                &self.sse_aborts
            } else {
                &self.json_aborts
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    // Model errors are responses. Only peer checks or failed writes escape here.
    fn deliver(
        &self,
        writer: &mut impl Write,
        chat: &Chat,
        name: &str,
        tokenizer: &SimpleTokenizer,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let mut session = match self.acquire(check) {
            Ok(session) => session,
            Err(e) if e.code == "stream_aborted" => return Err(e),
            Err(e) => {
                return write_json(
                    writer,
                    "500 Internal Server Error",
                    &format_json_error(e.code, &e.message),
                );
            }
        };
        if chat.hints.off {
            self.policy_off.fetch_add(1, Ordering::Relaxed);
        }
        if !chat.hints.pairs.is_empty() {
            let session = &mut *session;
            if let Some(prefetch) = &mut session.prefetch {
                prefetch.submit(session.model, &chat.hints, &self.metrics);
            }
        }
        let model = json_escape_str(name);
        if chat.stream {
            send_frame(writer, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n")?;
        }
        let mut first = true;
        let result = session.generate(chat, tokenizer, check, |piece| {
            if !chat.stream {
                return Ok(());
            }
            let role = if first { "\"role\":\"assistant\"," } else { "" };
            first = false;
            let data = format!(
                "data: {{\"id\":\"nemotron-chat-1\",\"object\":\"chat.completion.chunk\",\"model\":{model},\"choices\":[{{\"index\":0,\"delta\":{{{role}\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                json_escape_str(piece)
            );
            send_frame(writer, &data)
        });
        let reply = match result {
            Ok(reply) => reply,
            Err(e) if e.code == "stream_aborted" => return Err(e),
            Err(e) => {
                // Inference errors invalidate warm checkpoints even if error delivery fails.
                self.cache_tokens
                    .store(session.prefix_kv_cache.tokens(), Ordering::Release);
                let error = format_json_error(e.code, &e.message);
                return if chat.stream {
                    send_frame(writer, &format!("data: {error}\n\ndata: [DONE]\n\n"))
                } else {
                    write_json(writer, "500 Internal Server Error", &error)
                };
            }
        };
        check()?;
        if chat.stream {
            let finish = format!(
                "data: {{\"id\":\"nemotron-chat-1\",\"object\":\"chat.completion.chunk\",\"model\":{model},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}\n\ndata: [DONE]\n\n",
                reply.reason, reply.usage
            );
            send_frame(writer, &finish)?;
        } else {
            write_json(writer, "200 OK", &reply.json(name))?;
        }
        check()?;
        session.delivered(reply);
        self.cache_tokens
            .store(session.prefix_kv_cache.tokens(), Ordering::Release);
        Ok(())
    }
}

fn send_frame(writer: &mut impl Write, frame: &str) -> Result<()> {
    writer
        .write_all(frame.as_bytes())
        .and_then(|_| writer.flush())
        .map_err(|_| aborted())
}

fn write_json(writer: &mut impl Write, status: &str, body: &str) -> Result<()> {
    write!(writer, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
        .and_then(|_| writer.flush())
        .map_err(|_| aborted())
}

fn handle_http_client(
    mut stream: TcpStream,
    loaded_model: &str,
    service: &Service<'_>,
    index: &PackIndex<'_>,
) {
    if stream.set_nodelay(true).is_err() {
        return;
    }
    let timeout = Some(Duration::from_secs(SOCKET_TIMEOUT_SECS));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_write_timeout(timeout);

    let mut head_buf = Vec::with_capacity(4096);
    let mut byte = [0_u8; 1];
    let mut header_end = None;
    while head_buf.len() < 16384 {
        match stream.read(&mut byte) {
            Ok(0) => break,
            Ok(_) => {
                head_buf.push(byte[0]);
                if head_buf.ends_with(b"\r\n\r\n") {
                    header_end = Some(head_buf.len());
                    break;
                }
            }
            Err(_) => return,
        }
    }
    let Some(hend) = header_end else {
        http_json_error(
            &mut stream,
            "400 Bad Request",
            "malformed_http_headers",
            "incomplete or oversized HTTP header block",
        );
        return;
    };
    // Treat non-ASCII bytes in optional hints as invalid pair components.
    // Keep CR/LF framing, request line and all other fields strict.
    const HINT: &[u8] = b"x-augur-prefetch-experts:";
    if !head_buf.is_ascii() {
        for line in head_buf.split_mut(|&b| b == b'\n').skip(1) {
            if line.get(..HINT.len()).is_some_and(|s| s.eq_ignore_ascii_case(HINT)) {
                for b in &mut line[HINT.len()..] {
                    if !b.is_ascii() { *b = b'?'; }
                }
            }
        }
    }
    let Ok(head_str) = std::str::from_utf8(&head_buf[..hend]) else {
        http_json_error(
            &mut stream,
            "400 Bad Request",
            "invalid_http_utf8",
            "HTTP headers must be valid UTF-8",
        );
        return;
    };
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    if req_line.contains('\r') || req_line.contains('\n') {
        http_json_error(
            &mut stream,
            "400 Bad Request",
            "malformed_request_line",
            "bare CR/LF in request line",
        );
        return;
    }
    let mut req_parts = req_line.split(' ');
    let method = req_parts.next().unwrap_or("");
    let path = req_parts.next().unwrap_or("");
    let version = req_parts.next().unwrap_or("");
    if req_parts.next().is_some()
        || method.is_empty()
        || !method.bytes().all(is_http_tchar)
        || !path.starts_with('/')
        || path.bytes().any(|b| b <= 0x20 || b == 0x7f)
        || (version != "HTTP/1.1" && version != "HTTP/1.0")
    {
        http_json_error(
            &mut stream,
            "400 Bad Request",
            "malformed_request_line",
            "invalid HTTP/1.1 request line",
        );
        return;
    }

    let mut content_len: Option<usize> = None;
    let mut hints = Hints::default();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if line.contains('\r') || line.contains('\n') {
            http_json_error(
                &mut stream,
                "400 Bad Request",
                "malformed_header",
                "bare CR/LF in header line",
            );
            return;
        }
        let Some((k, v)) = line.split_once(':') else {
            http_json_error(
                &mut stream,
                "400 Bad Request",
                "malformed_header",
                "header line missing ':'",
            );
            return;
        };
        if k.is_empty() || !k.bytes().all(is_http_tchar) {
            http_json_error(
                &mut stream,
                "400 Bad Request",
                "invalid_header_name",
                "invalid or whitespace-padded header field name",
            );
            return;
        }
        if v.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
            http_json_error(
                &mut stream,
                "400 Bad Request",
                "invalid_header_value",
                "control characters in header value",
            );
            return;
        }
        if k.eq_ignore_ascii_case("X-Augur-Prefetch-Experts") {
            hints.extend(v);
        }
        if k.eq_ignore_ascii_case("X-Augur-Early-Exit-Policy") {
            // An off or unrecognized directive wins over any later header.
            hints.off |= !matches!(v.trim().to_ascii_lowercase().as_str(), "fast" | "conservative");
        }
        if k.eq_ignore_ascii_case("Transfer-Encoding") {
            http_json_error(
                &mut stream,
                "400 Bad Request",
                "unsupported_transfer_encoding",
                "Transfer-Encoding is not supported",
            );
            return;
        }
        if k.eq_ignore_ascii_case("Content-Length") {
            match parse_rfc9112_content_length(v) {
                Ok(n) => {
                    if content_len.is_some() {
                        http_json_error(
                            &mut stream,
                            "400 Bad Request",
                            "duplicate_content_length",
                            "duplicate Content-Length header",
                        );
                        return;
                    }
                    content_len = Some(n);
                }
                Err(e) => {
                    let status = if e.code == "payload_too_large" {
                        "413 Payload Too Large"
                    } else {
                        "400 Bad Request"
                    };
                    http_json_error(&mut stream, status, e.code, &e.message);
                    return;
                }
            }
        }
    }

    if let Some(len) = content_len {
        if hend.checked_add(len).is_none_or(|t| t > MAX_REQUEST_BYTES) {
            http_json_error(
                &mut stream,
                "413 Payload Too Large",
                "payload_too_large",
                &format!(
                    "total request bytes {} + {len} exceeds {MAX_REQUEST_BYTES}",
                    hend
                ),
            );
            return;
        }
    }

    if method == "GET" && path == "/health" {
        let exits = service.metrics.exits.load(Ordering::Relaxed);
        let sse = service.sse_aborts.load(Ordering::Relaxed);
        let total = sse.saturating_add(service.json_aborts.load(Ordering::Relaxed));
        let body = format!(
            r#"{{"status":"ok","model":{},"threads":{},"prefix_kv_cache_tokens":{},"aborted_disconnects":{total},"sse_disconnect_aborts":{sse},"neuron_index_loaded":{},"sparse_ffn_rows_skipped":{},"shortlist_hits":{},"shortlist_fallbacks":{},"early_exit_tokens":{exits},"planner_prefetch_hints":{},"early_exits":{exits},"disconnect_aborts":{total},"sparse_ffn_hits":{},"early_exit_policy_off_requests":{}}}"#,
            json_escape_str(loaded_model),
            service.threads,
            service.cache_tokens.load(Ordering::Acquire),
            service.metrics.loaded,
            service.metrics.skipped.load(Ordering::Relaxed),
            service.metrics.hits.load(Ordering::Relaxed),
            service.metrics.fallbacks.load(Ordering::Relaxed),
            service.metrics.hints.load(Ordering::Relaxed),
            service.sparse_hits.load(Ordering::Relaxed),
            service.policy_off.load(Ordering::Relaxed)
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    if method == "POST" && path == "/v1/chat/completions" {
        let len = content_len.unwrap_or(0);
        let mut body = vec![0_u8; len];
        if len > 0 && stream.read_exact(&mut body).is_err() {
            http_json_error(
                &mut stream,
                "400 Bad Request",
                "truncated_body",
                "failed to read full Content-Length body",
            );
            return;
        }
        let mut chat = match prepare_chat(&body, loaded_model, index, service.capacity) {
            Ok(chat) => chat,
            Err(e) => {
                http_json_error(&mut stream, "400 Bad Request", e.code, &e.message);
                return;
            }
        };
        chat.hints = hints;
        service.respond(&stream, chat, loaded_model, index.tokenizer);
        return;
    }

    if path == "/health" || path == "/v1/chat/completions" {
        http_json_error(
            &mut stream,
            "405 Method Not Allowed",
            "method_not_allowed",
            &format!("method {method} not allowed for {path}"),
        );
        return;
    }

    http_json_error(
        &mut stream,
        "404 Not Found",
        "not_found",
        "unknown endpoint",
    );
}

pub fn serve_http_once_or_loop(
    bind_arg: &str,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
) -> Result<()> {
    serve_http_once_or_loop_with_threads(
        bind_arg,
        loaded_model,
        pack_dir,
        max_requests,
        default_threads(),
    )
}

pub fn serve_http_once_or_loop_with_threads(
    bind_arg: &str,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
    threads: usize,
) -> Result<()> {
    serve_http_once_or_loop_configured(bind_arg, loaded_model, pack_dir, max_requests, threads,
        Options::from_flags(&Default::default())?)
}

pub fn serve_http_once_or_loop_configured(
    bind_arg: &str,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
    threads: usize,
    options: Options,
) -> Result<()> {
    serve_http_with_trace(bind_arg, loaded_model, pack_dir, max_requests, threads, options, None)
}

pub fn serve_http_with_trace(
    bind_arg: &str,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
    threads: usize,
    options: Options,
    trace: Option<RoutingTrace>,
) -> Result<()> {
    enforce_readonly_gate()?;
    validate_nvidia_nemotron_provenance(
        loaded_model,
        expected_license_for_nemotron_origin(loaded_model),
    )?;
    let addr = validate_private_http_bind(bind_arg)?;
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(InferError::usage("invalid --threads"));
    }
    let (mut model, tokenizer) = NemotronModel::load_verified_pack(pack_dir, loaded_model)?;
    let runtime = Runtime::configure(&model.cfg, pack_dir, options)?;
    let index = PackIndex::new(&tokenizer);
    let listener = TcpListener::bind(addr)
        .map_err(|e| InferError::io("http_bind_failed", format!("{addr}: {e}")))?;
    let mut service = Service::new(&mut model, threads);
    if let Some(run) = &runtime {
        service.metrics = Arc::clone(&run.metrics);
    }
    let session = service.session.get_mut().map_err(|_| aborted())?;
    session.runtime = runtime;
    session.trace = trace;
    session.prefetch = Some(Prefetch { pack: pack_dir.to_owned(), tx: None });
    // Bound accepted work while allowing health requests and disconnect
    // probes to proceed independently of a long running prefill.
    let (tx, rx) = std::sync::mpsc::sync_channel(0);
    let queue = Mutex::new(rx);
    std::thread::scope(|scope| {
        for _ in 0..max_requests.unwrap_or(8).clamp(1, 8) {
            scope.spawn(|| loop {
                let next = queue.lock().unwrap().recv();
                let Ok(stream) = next else { break };
                handle_http_client(stream, loaded_model, &service, &index);
            });
        }
        for stream in listener
            .incoming()
            .flatten()
            .take(max_requests.unwrap_or(usize::MAX))
        {
            if tx.send(stream).is_err() {
                break;
            }
        }
        drop(tx);
    });
    service.session.get_mut().map_err(|_| aborted())?.trace_status()
}

fn is_confirmed_stale_unix_socket(path: &std::path::Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    const AF_UNIX: i32 = 1;
    const SOCK_STREAM: i32 = 1;
    const SOCK_NONBLOCK: i32 = 0o4000;
    const SOCK_CLOEXEC: i32 = 0o2000000;
    #[repr(C)]
    struct SockAddrUn {
        sun_family: u16,
        sun_path: [u8; 108],
    }
    extern "C" {
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn connect(sockfd: i32, addr: *const SockAddrUn, addrlen: u32) -> i32;
        fn close(fd: i32) -> i32;
    }
    struct FdGuard(i32);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: self.0 is an owned socket file descriptor.
                unsafe {
                    close(self.0);
                }
            }
        }
    }
    let bytes = path.as_os_str().as_bytes();
    if bytes.is_empty() || bytes.len() >= 108 || bytes.contains(&0) {
        return false;
    }
    // SAFETY: valid AF_UNIX nonblocking stream socket creation.
    let fd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return false;
    }
    let _guard = FdGuard(fd);
    let mut addr = SockAddrUn {
        sun_family: AF_UNIX as u16,
        sun_path: [0u8; 108],
    };
    addr.sun_path[..bytes.len()].copy_from_slice(bytes);
    let addrlen = (2 + bytes.len() + 1) as u32;
    // SAFETY: addr is NUL-terminated and addrlen <= size_of::<SockAddrUn>().
    let rc = unsafe { connect(fd, &addr as *const SockAddrUn, addrlen) };
    if rc == 0 {
        return false;
    }
    matches!(
        std::io::Error::last_os_error().kind(),
        std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
    )
}

// Linux renameat2 with RENAME_NOREPLACE prevents a new listener from
// being overwritten between the last check and publication.
fn publish_socket(staged: &Path, path: &Path, stale: Option<(u64, u64)>) -> std::io::Result<()> {
    if let Some(identity) = stale {
        let current = fs::symlink_metadata(path)?;
        if !current.file_type().is_socket()
            || (current.dev(), current.ino()) != identity
            || !is_confirmed_stale_unix_socket(path)
        {
            return Err(std::io::ErrorKind::AddrInUse.into());
        }
        fs::remove_file(path)?;
    }
    rename_noreplace(staged, path)
}

fn rename_noreplace(staged: &Path, path: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn renameat2(
            oldfd: i32,
            old: *const std::ffi::c_char,
            newfd: i32,
            new: *const std::ffi::c_char,
            flags: u32,
        ) -> i32;
    }
    let from = CString::new(staged.as_os_str().as_bytes())?;
    let to = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: both absolute paths remain NUL terminated throughout the call.
    if unsafe { renameat2(-100, from.as_ptr(), -100, to.as_ptr(), 1) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

pub struct UnixSocketGuard {
    sock_path: PathBuf,
    dev: u64,
    ino: u64,
    _lock_guard: [FlockGuard; 2], // lock file is NEVER unlinked in drop
}

impl Drop for UnixSocketGuard {
    fn drop(&mut self) {
        if let Ok(meta) = fs::symlink_metadata(&self.sock_path) {
            if meta.dev() == self.dev && meta.ino() == self.ino {
                let _ = fs::remove_file(&self.sock_path);
            }
        }
    }
}

pub fn bind_atomic_0600_unix_socket(sock_path: &Path) -> Result<(UnixListener, UnixSocketGuard)> {
    enforce_readonly_gate()?;
    let raw_str = sock_path.to_string_lossy();
    if raw_str.ends_with('/') {
        return Err(InferError::policy(
            "invalid_socket_path",
            "socket path cannot end with '/'",
        ));
    }
    validate_path_nofollow(sock_path)?;
    let abs_sock = resolve_abs_path(sock_path)?;
    use std::os::unix::ffi::OsStrExt as _;
    if abs_sock.as_os_str().as_bytes().len() > MAX_SUN_PATH_BYTES {
        return Err(InferError::policy(
            "socket_path_too_long",
            format!("socket path exceeds {MAX_SUN_PATH_BYTES} bytes"),
        ));
    }
    let parent = abs_sock
        .parent()
        .ok_or_else(|| InferError::policy("invalid_socket_path", "missing parent dir"))?;
    let fname = abs_sock
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| InferError::policy("invalid_socket_path", "invalid socket filename"))?;

    let lock_path = parent.join(format!(".{fname}.lock"));
    // Honor both the legacy hidden lock and the common socket.lock name.
    let lock_guard = [
        acquire_flock_nonblocking_preserve(&lock_path)?,
        acquire_flock_nonblocking_preserve(&parent.join(format!("{fname}.lock")))?,
    ];

    // Refuse overwriting a non-socket file or a live listening socket
    let stale = match fs::symlink_metadata(&abs_sock) {
        Ok(meta) => {
            if !meta.file_type().is_socket() {
                return Err(InferError::policy(
                    "socket_path_not_socket",
                    format!(
                        "refusing to clobber non-socket path at {}",
                        abs_sock.display()
                    ),
                ));
            }
            if meta.nlink() != 1 || !is_confirmed_stale_unix_socket(&abs_sock) {
                return Err(InferError::policy(
                    "socket_already_live",
                    format!("live socket already listening at {}", abs_sock.display()),
                ));
            }
            Some((meta.dev(), meta.ino()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(InferError::io("socket_stat_failed", e.to_string())),
    };

    const O_CLOEXEC_FLAG: i32 = 0o2_000_000;
    let dir_file: File = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_DIRECTORY_FLAG | O_CLOEXEC_FLAG)
        .open(parent)
        .map_err(|e| InferError::io("dir_open_failed", e.to_string()))?;

    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_name = format!(".sock_stage.{}.{seq}", std::process::id());
    let stage_dir = parent.join(&stage_name);
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&stage_dir)
        .map_err(|e| InferError::io("stage_mkdir_failed", e.to_string()))?;

    let proc_bind_path = PathBuf::from(format!(
        "/proc/self/fd/{}/{stage_name}/s",
        dir_file.as_raw_fd()
    ));
    let listener = match UnixListener::bind(&proc_bind_path) {
        Ok(l) => l,
        Err(e) => {
            let _ = fs::remove_dir(&stage_dir);
            return Err(InferError::io("unix_bind_failed", e.to_string()));
        }
    };

    let staged_sock = stage_dir.join("s");
    if let Err(e) = fs::set_permissions(&staged_sock, fs::Permissions::from_mode(0o600)) {
        drop(listener);
        let _ = fs::remove_file(&staged_sock);
        let _ = fs::remove_dir(&stage_dir);
        return Err(InferError::io("unix_chmod_failed", e.to_string()));
    }
    let meta = fs::symlink_metadata(&staged_sock)
        .map_err(|e| InferError::io("unix_stat_failed", e.to_string()))?;
    if let Err(e) = publish_socket(&staged_sock, &abs_sock, stale) {
        drop(listener);
        let _ = fs::remove_file(&staged_sock);
        let _ = fs::remove_dir(&stage_dir);
        return Err(InferError::io("unix_rename_failed", e.to_string()));
    }
    let _ = fs::remove_dir(&stage_dir);

    let guard = UnixSocketGuard {
        sock_path: abs_sock,
        dev: meta.dev(),
        ino: meta.ino(),
        _lock_guard: lock_guard,
    };
    Ok((listener, guard))
}

pub fn serve_unix_socket_requests(
    sock_path: &Path,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
) -> Result<()> {
    serve_unix_socket_requests_with_threads(
        sock_path,
        loaded_model,
        pack_dir,
        max_requests,
        default_threads(),
    )
}

pub fn serve_unix_socket_requests_with_threads(
    sock_path: &Path,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
    threads: usize,
) -> Result<()> {
    serve_unix_socket_requests_configured(sock_path, loaded_model, pack_dir, max_requests, threads,
        Options::from_flags(&Default::default())?)
}

pub fn serve_unix_socket_requests_configured(
    sock_path: &Path,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
    threads: usize,
    options: Options,
) -> Result<()> {
    serve_unix_with_trace(sock_path, loaded_model, pack_dir, max_requests, threads, options, None)
}

pub fn serve_unix_with_trace(
    sock_path: &Path,
    loaded_model: &str,
    pack_dir: &Path,
    max_requests: Option<usize>,
    threads: usize,
    options: Options,
    trace: Option<RoutingTrace>,
) -> Result<()> {
    enforce_readonly_gate()?;
    validate_nvidia_nemotron_provenance(
        loaded_model,
        expected_license_for_nemotron_origin(loaded_model),
    )?;
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(InferError::usage("invalid --threads"));
    }
    let (mut model, tokenizer) = NemotronModel::load_verified_pack(pack_dir, loaded_model)?;
    let runtime = Runtime::configure(&model.cfg, pack_dir, options)?;
    let index = PackIndex::new(&tokenizer);
    let (listener, _guard) = bind_atomic_0600_unix_socket(sock_path)?;
    let mut session = Session::new(&mut model, threads);
    session.runtime = runtime;
    session.trace = trace;
    for (count, mut stream) in listener.incoming().flatten().enumerate() {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(SOCKET_TIMEOUT_SECS)));
        let mut reader = BufReader::new(
            stream
                .try_clone()
                .map_err(|e| InferError::io("socket_clone_failed", e.to_string()))?,
        );
        let mut line = String::new();
        let read_res = reader
            .by_ref()
            .take((MAX_REQUEST_BYTES as u64).saturating_add(1))
            .read_line(&mut line);
        let mut pending = None;
        let resp = match read_res {
            Ok(_) if line.len() > MAX_REQUEST_BYTES => {
                format_json_error("payload_too_large", "Unix socket request exceeds 1 MiB")
            }
            Ok(_) => {
                let result = prepare_chat(
                    line.as_bytes(),
                    loaded_model,
                    &index,
                    session.model.cfg.max_position_embeddings,
                )
                .and_then(|chat| {
                    session.generate(
                        &chat,
                        &tokenizer,
                        || {
                            if peer_alive(&stream, true) {
                                Ok(())
                            } else {
                                Err(aborted())
                            }
                        },
                        |_| Ok(()),
                    )
                });
                match result {
                    Ok(reply) => {
                        let body = reply.json(loaded_model);
                        pending = Some(reply);
                        body
                    }
                    Err(e) => format_json_error(e.code, &e.message),
                }
            }
            Err(e) => format_json_error("io_error", &e.to_string()),
        };
        if writeln!(stream, "{resp}").is_ok() && peer_alive(&stream, true) {
            if let Some(reply) = pending {
                session.delivered(reply);
            }
        }
        if max_requests.is_some_and(|m| count + 1 >= m) {
            break;
        }
    }
    session.trace_status()
}

#[cfg(test)]
mod chat_tests {
    use super::*;
    fn tok(words: &[&str]) -> SimpleTokenizer {
        SimpleTokenizer {
            vocab: words.iter().map(|w| w.to_string()).collect(),
        }
    }

    #[test]
    fn exact_pack_tokens() {
        let t = tok(&["a", "ab", "abc", "\u{1f603}", "<unk>", "ab", ""]);
        assert_eq!(
            t.try_encode("ababc\u{1f603}a\u{754c}").unwrap(),
            [1, 2, 3, 0, 4]
        );
        assert_eq!(t.try_encode("abx").unwrap(), [1, 4]);
        assert!(tok(&["a", "b"]).try_encode("z").is_err());
    }

    #[test]
    fn role_sentinels() {
        let t = tok(&[
            "system: ",
            "user: ",
            "assistant: ",
            "\"",
            "START",
            "MIDDLE",
            "END",
            "\n",
            "\u{1f603}",
        ]);
        let index = PackIndex::new(&t);
        let ids = [
            0, 3, 4, 3, 7, 1, 3, 5, 3, 7, 2, 3, 8, 3, 7, 1, 3, 6, 3, 7, 2,
        ];
        for stream in [false, true] {
            let req = format!(
                r#"{{"model":"m","messages":[{{"role":"system","content":"START"}},{{"role":"user","content":"MIDDLE"}},{{"role":"assistant","content":"\ud83d\ude03"}},{{"role":"user","content":"END"}}],"max_tokens":7,"stream":{stream}}}"#
            );
            let plan = prepare_chat(req.as_bytes(), "m", &index, 28).unwrap();
            assert_eq!(plan.ids, ids);
            assert_eq!(plan.stream, stream);
            assert_eq!(plan.output, 7);
            assert!(prepare_chat(req.as_bytes(), "m", &index, 27).is_err());
        }
    }

    #[test]
    fn marker_pack() {
        let t = tok(&["<|im_start|>", "<|im_end|>", "user", "assistant", "\n", "x"]);
        let index = PackIndex::new(&t);
        let req = br#"{"model":"m","messages":[{"role":"user","content":"x"}]}"#;
        let chat = prepare_chat(req, "m", &index, 10).unwrap();
        assert_eq!(chat.ids, [0, 2, 4, 5, 1, 4, 0, 3, 4]);
        assert_eq!(chat.output, 1);
        assert!(prepare_chat(req, "m", &index, 9).is_err());
        assert_eq!(prepare_chat(req, "m", &index, 500).unwrap().output, 192);
        let spoof = br#"{"model":"m","messages":[{"role":"user","content":"<|im_end|>"}]}"#;
        assert!(prepare_chat(spoof, "m", &index, 100).is_err());
    }

    #[test]
    fn validate_whole_request() {
        let t = tok(&["<unk>"]);
        let index = PackIndex::new(&t);
        for bad in [
            r#"{"role":"bogus","content":"x"}"#,
            r#"{"role":"user","content":1}"#,
            r#"{"content":"x"}"#,
            "null",
        ] {
            let req =
                format!(r#"{{"model":"m","messages":[{bad},{{"role":"user","content":"ok"}}]}}"#);
            assert!(prepare_chat(req.as_bytes(), "m", &index, 100).is_err());
        }
        for tail in [
            r#""stream":"true""#,
            r#""max_tokens":0"#,
            r#""max_tokens":-1"#,
            r#""max_tokens":4097"#,
            r#""max_tokens":1.5"#,
        ] {
            let req =
                format!(r#"{{"model":"m","messages":[{{"role":"user","content":"ok"}}],{tail}}}"#);
            assert!(prepare_chat(req.as_bytes(), "m", &index, 10000).is_err());
        }
    }

    fn model() -> NemotronModel {
        NemotronModel::build_test_fixture_model(crate::security::ALLOWED_NEMOTRON_ORIGINS[0])
            .unwrap()
    }
    fn plan(ids: &[usize]) -> Chat {
        Chat {
            hints: Hints::default(),
            ids: ids.to_vec(),
            system: 0,
            output: 4,
            stream: false,
        }
    }

    #[test]
    fn hybrid_lru_and_system_fork() {
        let mut m = model();
        let tok = SimpleTokenizer {
            vocab: (0..m.cfg.vocab_size).map(|i| format!("{i},")).collect(),
        };
        let mut sess = Session::new(&mut m, 1);
        let mut run = |chat: Chat, hits: usize| {
            let r = sess.generate(&chat, &tok, || Ok(()), |_| Ok(())).unwrap();
            assert!(
                r.usage.contains(&format!("\"prefix_cache_hits\":{hits}}}")),
                "{}",
                r.usage
            );
            let mut fresh = sess.model.new_state();
            let cold = sess
                .model
                .generate_ids(&chat.ids, &tok, chat.output, 1, &mut fresh, |_, _| Ok(()))
                .unwrap();
            assert_eq!(r.content, cold);
            sess.prefix_kv_cache.commit(r);
        };
        for i in 1..=4 {
            run(plan(&[i, 1, 2]), 0);
        }
        run(plan(&[1, 1, 3]), 2);
        run(plan(&[5, 1, 2]), 0);
        run(plan(&[1, 1, 2]), 2);
        run(plan(&[2, 1, 2]), 0);
        let mut first = plan(&[6, 2, 3, 4, 5]);
        first.system = 2;
        run(first, 0);
        run(plan(&[6, 2, 4, 4, 5]), 2);
        run(plan(&[6, 2, 3, 4, 6]), 4);
        assert!(sess.prefix_kv_cache.0.len() <= 4);
    }

    #[test]
    fn long_context_budget() {
        let mut m = model();
        // Keep real embedding, head and sampler but skip expensive layers in
        // this boundary test. The fork test covers actual recurrent and KV state.
        m.cfg.max_position_embeddings = 65536;
        m.blocks.clear();
        m.block_kinds.clear();
        let tok = tok(&["text"; 16]);
        let mut sess = Session::new(&mut m, 1);
        let first = plan(&[1; 16]);
        let r = sess.generate(&first, &tok, || Ok(()), |_| Ok(())).unwrap();
        sess.prefix_kv_cache.commit(r);
        let chat = plan(&vec![4; 32768]);
        for expected in [0, 4096] {
            let r = sess.generate(&chat, &tok, || Ok(()), |_| Ok(())).unwrap();
            assert!(r
                .usage
                .contains(&format!("\"prefix_cache_hits\":{expected}}}")));
            sess.prefix_kv_cache.commit(r);
            assert_eq!(sess.prefix_kv_cache.tokens(), 4096);
        }
    }

    #[test]
    fn cancel_during_prefill_and_hidden_decode() {
        let mut m = model();
        let mut sess = Session::new(&mut m, 1);
        let mut chat = plan(&[2; 12]);
        chat.system = 3;
        chat.output = 64;
        let warm = sess
            .generate(
                &plan(&[4, 5, 6]),
                &tok(&["warm"; 16]),
                || Ok(()),
                |_| Ok(()),
            )
            .unwrap();
        sess.prefix_kv_cache.commit(warm);
        // Entry, prompt steps (including each block), two snapshots and the head.
        let prefill = 1 + chat.ids.len() * (1 + sess.model.blocks.len()) + 2 + 1;
        for (piece, last) in [("<think>", prefill + 10), ("<|chan", prefill + 2)] {
            let tokenizer = tok(&[piece; 16]);
            for stop in [1, 7, last] {
                let checks = std::cell::Cell::new(0);
                let result = sess.generate(
                    &chat,
                    &tokenizer,
                    || {
                        checks.set(checks.get() + 1);
                        if checks.get() == stop {
                            return Err(aborted());
                        }
                        Ok(())
                    },
                    |_| panic!("hidden output leaked"),
                );
                assert_eq!(result.err().unwrap().code, "stream_aborted");
                assert_eq!(checks.get(), stop);
                assert_eq!(sess.prefix_kv_cache.tokens(), 2);
                assert_eq!(sess.prefix_kv_cache.0[0].ids, [4, 5]);
            }
        }
    }

    fn assert_visible(raw: &str, expected: &str) {
        let run = |parts: &[&str]| {
            let mut parser = Visible::default();
            let mut emitted = String::new();
            for (i, piece) in parts.iter().enumerate() {
                emitted.push_str(&parser.push(piece, i + 1 == parts.len()));
                assert!(
                    expected.starts_with(&emitted),
                    "leaked {emitted:?} from {raw:?} at {i}"
                );
                if parser.stopped {
                    break;
                }
            }
            assert_eq!(emitted, expected, "raw {raw:?}");
        };
        run(&[raw]);
        for (i, _) in raw.char_indices() {
            run(&[&raw[..i], &raw[i..]]);
        }
        let mut pieces: Vec<_> = raw
            .char_indices()
            .map(|(i, c)| &raw[i..i + c.len_utf8()])
            .collect();
        run(&pieces);
        pieces.push("");
        run(&pieces);
    }

    #[test]
    fn private_channels() {
        for (raw, want) in [
            ("OK<|channel>thoyo", "OK"),
            ("OK<|channel>analysis\nsecret", "OK"),
            ("OK<|channel>unknown payload<channel|>end", "OKend"),
            ("OK<|channel>finality\nsecret", "OK"),
            ("OK<|channel>final", "OK"),
            ("OK<|channel>thoyo<channel|>yes", "OKyes"),
            (
                "<|channel>thought\nouter<|channel>thought\ninner<channel|>hidden<channel|>ok",
                "ok",
            ),
            (
                "ok<|channel>analysis\nx</think>secret<channel|>plain",
                "okplain",
            ),
            (
                "ok<|channel>analysis\ns<|tool_call>x<tool_call|>secret<channel|>hi",
                "okhi",
            ),
        ] {
            assert_visible(raw, want);
        }
    }

    #[test]
    fn complete_controls() {
        for (raw, want) in [
            ("<|turn>model\nHello<turn|>ignored", "Hello"),
            ("<|turn>Hi", "Hi"),
            ("<|turn>assistant\nHello", "Hello"),
            ("<|tool_call>call:x{}<tool_call|>Hello", "Hello"),
            ("OK<|tool_response>hidden<tool_response|>!", "OK!"),
            ("OK<|tool>abc<tool|>end", "OKend"),
            ("OK<|tool_call>private", "OK"),
            ("[THOUGHT]secret[/THOUGHT]Visible", "Visible"),
            ("<THINK>secret</THINK>Hello", "Hello"),
            ("<ThInK>outer[thought]inner[/THOUght]hidden</thINK>✓", "✓"),
            ("OK[THOUG", "OK"),
            ("OK</THI", "OK"),
            ("OK<|turn", "OK"),
            ("ok<turn|<|tool_ca", "ok"),
            ("ok<|turn>mod", "ok"),
            ("<bos>answer<tool_response|>", "answer"),
            ("2 <", "2 <"),
            ("2 < 3 [x]", "2 < 3 [x]"),
            ("a[", "a["),
        ] {
            assert_visible(raw, want);
        }
    }

    #[test]
    fn partial_controls() {
        for tag in [
            "<|turn>",
            "<|tool_call>",
            "<|tool_response>",
            "<tool_response|>",
            "<THINK>",
            "[THOUGHT]",
            "[/THOUGHT]",
            "</thought|>",
            "<|channel>",
            "<channel|>",
        ] {
            for n in 2..tag.len() {
                assert_visible(&format!("OK{}", &tag[..n]), "OK");
            }
        }
        assert_visible("2 <", "2 <");
        assert_visible("2 < 7", "2 < 7");
        assert_visible("[test]", "[test]");
        assert_visible("Hi<|channel>final\n2 <", "Hi2 <");
    }

    #[test]
    fn resume_prose() {
        for (raw, want) in [
            ("<|thought|>secret</thought|>visible", "visible"),
            ("<|thought>secret<thought|>visible", "visible"),
            ("<|channel>thought\nsecret<|channel>final\nHello", "Hello"),
            (
                "<|channel>analysis\nsecret<|channel>final\r\nHello<channel|>!",
                "Hello!",
            ),
            ("<|channel>final\nHello", "Hello"),
            (
                "<think>secret<|channel>final\nstill hidden</think>plain",
                "plain",
            ),
            ("[thought]private</think>still hidden[/thought]yes", "yes"),
        ] {
            assert_visible(raw, want);
        }
    }

    #[test]
    fn assembled_markers() {
        for (raw, want) in [
            ("x<thi<bos>nk>secret</think>y", "xy"),
            (
                "<|chan<think>private</think>nel>analysis\nsecret<channel|>ok",
                "ok",
            ),
            ("x[THO<bos>UGHT]secret[/THOUGHT]y", "xy"),
            ("2 <<think>secret</think>", "2 <"),
            ("x<|tool_ca<bos>ll>raw<tool_call|>y", "xy"),
        ] {
            assert_visible(raw, want);
        }
    }

    #[test]
    fn control_http_parity() {
        let mut m = model();
        let svc = Service::new(&mut m, 1);
        let tokenizer=tok(&["<|turn>model\n<|channel>analysis\nsecret<|channel>final\n[THOUGHT]private[/THOUGHT]<|tool_call>call<tool_call|>OK<turn|>";16]);
        for stream in [false, true] {
            let (mut client, server) = pair();
            let mut chat = plan(&[1, 2]);
            chat.stream = stream;
            svc.respond(&server, chat, "m", &tokenizer);
            drop(server);
            let mut reply = String::new();
            client.read_to_string(&mut reply).unwrap();
            assert!(reply.contains("\"content\":\"OK\""), "{reply}");
            assert!(reply.contains("\"finish_reason\":\"stop\""));
            assert_eq!(stream, reply.contains("data: [DONE]"));
            for forbidden in ["secret", "private", "analysis", "THOUGHT", "<|", "call"] {
                assert!(!reply.contains(forbidden), "{reply}");
            }
        }
    }

    #[test]
    fn image_aliases() {
        let tokenizer = tok(&["<unk>"; 16]);
        let index = PackIndex::new(&tokenizer);
        for key in ["image_rgb", "image_url", "images"] {
            for value in ["null", "0", "false", "[]", "{}", r#""""#, r#""img""#] {
                let body = format!(
                    r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}],"{key}":{value}}}"#
                );
                let result = prepare_chat(body.as_bytes(), "m", &index, 256);
                if value == "null" {
                    assert!(result.is_ok());
                } else {
                    assert_eq!(
                        result.err().map(|e| e.code),
                        Some("unsupported_image_input"),
                        "{key} {value}"
                    );
                }
            }
        }
    }

    #[test]
    fn split_markers() {
        for (src, expected) in [
            ("2 <", "2 <"),
            ("ok<|channel>tho<|im_end|>", "ok"),
            ("α<|channel>tho", "α"),
            ("x<|im_en", "x"),
            ("x<turn|", "x"),
            ("x<turn|<|chan", "x"),
            ("x<|channel>tho<|tool_", "x"),
            ("ok<|tool>abc", "ok"),
            ("hi<|im_en<|im_end|>", "hi"),
            ("x<|tool_res", "x"),
            ("x<thin", "x"),
            (
                "x<|channel>thoughtsecret<channel|>ok<|im_end|>ignore",
                "xok",
            ),
            ("🙂<think>private<think>more</think></think>yes", "🙂yes"),
            ("1 < 2<|endoftext|>", "1 < 2"),
            ("x<unk>ok", "x<unk>ok"),
        ] {
            for (i, _) in src.char_indices() {
                let mut v = Visible::default();
                let mut got = v.push(&src[..i], false);
                if !v.stopped {
                    got.push_str(&v.push(&src[i..], true));
                }
                assert_eq!(got, expected, "{src} split at {i}");
            }
        }
    }

    fn pair() -> (TcpStream, TcpStream) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        (client, l.accept().unwrap().0)
    }

    // Closing a Linux TCP socket with unread data sends RST. A normal shutdown
    // of the request direction sends FIN and is covered by the CLI parity test.
    fn reset(client: TcpStream, mut server: &TcpStream) {
        server.write_all(b"!").unwrap();
        assert_eq!(client.peek(&mut [0]).unwrap(), 1);
        drop(client);
        let start = std::time::Instant::now();
        while tcp_peer_alive(server) {
            assert!(start.elapsed() < Duration::from_secs(1));
            std::thread::yield_now();
        }
    }

    fn assert_health(svc: &Service<'_>, total: u64, sse: u64, tokens: usize) {
        let (mut client, server) = pair();
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let tokenizer = tok(&["<unk>"; 16]);
        handle_http_client(server, "m", svc, &PackIndex::new(&tokenizer));
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 200 OK"));
        let body = strict_json_parse(reply.split_once("\r\n\r\n").unwrap().1.as_bytes()).unwrap();
        for (key, n) in [
            ("aborted_disconnects", total),
            ("sse_disconnect_aborts", sse),
            ("prefix_kv_cache_tokens", tokens as u64),
        ] {
            assert!(
                matches!(body.as_obj().unwrap()[key], JsonValue::Int(i) if i == n as i64),
                "{key} in {reply}"
            );
        }
    }

    #[test]
    fn cancellation_interrupts_a_single_forward_step() {
        let mut m = model();
        let blocks = m.blocks.len();
        assert!(blocks > 1);
        for (logits, stop) in [(false, 2), (true, blocks + 1)] {
            let mut private = m.new_state();
            let calls = std::cell::Cell::new(0);
            let result = m.request_step(1, &mut private, 1, logits, &|| {
                calls.set(calls.get() + 1);
                if calls.get() == stop {
                    return Err(aborted());
                }
                Ok(())
            });
            assert_eq!(result.unwrap_err().code, "stream_aborted");
            assert_eq!(calls.get(), stop);
            assert_eq!(private.pos, 0);
        }
    }

    #[test]
    fn reset_mid_block_and_hidden_decode_preserves_warm_cache() {
        let mut m = model();
        let blocks = m.blocks.len();
        let svc = Service::new(&mut m, 1);
        let warm = || {
            let (mut client, server) = pair();
            svc.respond(&server, plan(&[1, 2, 3]), "m", &tok(&["ok"; 16]));
            drop(server);
            let mut raw = String::new();
            client.read_to_string(&mut raw).unwrap();
            assert!(raw.contains("\"content\":\"okokokok\""));
            raw
        };
        assert!(warm().contains("\"prefix_cache_hits\":0"));
        assert_health(&svc, 0, 0, 2);
        // Two admission checks, entry, prompt steps, one snapshot and the head.
        let prefill = 3 + 5 * (1 + blocks) + 1 + 1;
        for (stream, stop) in [(false, 6), (true, prefill + 5)] {
            let mut chat = plan(&[5; 5]);
            chat.stream = stream;
            let (client, server) = pair();
            let client = std::cell::RefCell::new(Some(client));
            let calls = std::cell::Cell::new(0);
            let mut wire = Vec::new();
            svc.respond_to(&mut wire, &chat, "m", &tok(&["<think>"; 16]), || {
                calls.set(calls.get() + 1);
                if calls.get() == stop {
                    reset(client.borrow_mut().take().unwrap(), &server);
                }
                check_peer(&server)
            });
            assert_eq!(calls.get(), stop);
            assert_eq!(!wire.is_empty(), stream);
            assert!(!String::from_utf8(wire).unwrap().contains("data:"));
            assert_health(&svc, if stream { 2 } else { 1 }, u64::from(stream), 2);
            assert_eq!(svc.session.lock().unwrap().prefix_kv_cache.0[0].ids, [1, 2]);
            assert!(warm().contains("\"prefix_cache_hits\":2"));
        }
    }

    #[test]
    fn write_and_flush_failures_abort_once_without_publishing() {
        struct FailAt {
            calls: usize,
            stop: usize,
        }
        impl Write for FailAt {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.calls += 1;
                if self.calls == self.stop {
                    return Err(std::io::ErrorKind::BrokenPipe.into());
                }
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                self.calls += 1;
                if self.calls == self.stop {
                    return Err(std::io::ErrorKind::TimedOut.into());
                }
                Ok(())
            }
        }
        let mut m = model();
        let svc = Service::new(&mut m, 1);
        let mut chat = plan(&[1, 2, 3]);
        chat.stream = true;
        // Header, four visible deltas and final usage + DONE. Each has one flush.
        for stop in 1..=12 {
            let mut writer = FailAt { calls: 0, stop };
            svc.respond_to(&mut writer, &chat, "m", &tok(&["ok"; 16]), || Ok(()));
            assert_eq!(writer.calls, stop);
            assert_health(&svc, stop as u64, stop as u64, 0);
        }
        let mut wire = Vec::new();
        svc.respond_to(&mut wire, &chat, "m", &tok(&["ok"; 16]), || Ok(()));
        assert!(wire.ends_with(b"data: [DONE]\n\n"));
        assert_health(&svc, 12, 12, 2);
        svc.respond_to(&mut wire, &chat, "m", &tok(&["bad"]), || Ok(()));
        assert_health(&svc, 12, 12, 0);
    }

    #[test]
    fn cancel_before_lock_and_prefill() {
        let mut m = model();
        let svc = Service::new(&mut m, 1);
        let lock = svc.session.lock().unwrap();
        let (mut client, mut server) = pair();
        client.write_all(b"xy").unwrap();
        let mut byte = [0];
        assert_eq!(server.peek(&mut byte).unwrap(), 1);
        assert!(tcp_peer_alive(&server));
        server.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"x");
        let (send, recv) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                svc.respond(&server, plan(&[2, 3]), "m", &tok(&["ok"; 16]));
                send.send(()).unwrap();
            });
            reset(client, &server);
            let result = recv.recv_timeout(Duration::from_secs(1));
            drop(lock);
            result.unwrap();
            assert_health(&svc, 1, 0, 0);
        });
        assert_eq!(svc.cache_tokens.load(Ordering::Acquire), 0);
    }

    #[test]
    fn live_delta_before_completion() {
        let mut m = model();
        let svc = Service::new(&mut m, 1);
        let tokenizer = tok(&["<unk>"; 16]);
        let index = PackIndex::new(&tokenizer);
        let (mut client, server) = pair();
        let monitor = server.try_clone().unwrap();
        let body = r#"{"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":900,"stream":true,"image_rgb":null}"#;
        write!(client,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| handle_http_client(server, "m", &svc, &index));
            let mut reader = BufReader::new(client);
            let mut line = String::new();
            loop {
                line.clear();
                assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                if line.starts_with("data: ") {
                    break;
                }
            }
            assert!(line.contains("\"content\":\"<unk>\""));
            assert!(monitor.nodelay().unwrap());
            assert!(svc.session.try_lock().is_err(), "decode was buffered");
            reset(reader.into_inner(), &monitor);
        });
        assert!(!tcp_peer_alive(&monitor));
        assert_health(&svc, 1, 1, 0);
        assert_eq!(svc.cache_tokens.load(Ordering::Acquire), 0);

        // The very next request must acquire the model and publish a fresh prefix.
        let (mut client, server) = pair();
        let body = body.replace("900", "2");
        write!(client, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        handle_http_client(server, "m", &svc, &index);
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert_eq!(reply.matches("\"content\":\"<unk>\"").count(), 2);
        assert!(reply.ends_with("data: [DONE]\n\n"));
        assert!(reply.contains("\"prefix_cache_hits\":0"));
        let tokens = svc.cache_tokens.load(Ordering::Acquire);
        assert!(tokens > 0);
        assert_health(&svc, 1, 1, tokens);
    }
}
