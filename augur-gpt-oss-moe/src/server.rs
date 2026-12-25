// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Hardened Unix domain socket (`0600` atomic `MOVED_TO` + `O_NOFOLLOW` flock lock,
//! 100ms-polled multi-turn bounded NDJSON line framing) and strictly private HTTP/1.1
//! server (local loopback or private bridge interface only; RFC 9112 OWS `Content-Length`,
//! 1 MiB body limit, 5s timeout, OpenAI `/v1/chat/completions`).

use crate::model::{validate_sampling_params, GenerateOptions, GptOssEngine};
use crate::security::{
    enforce_readonly_gate, resolve_nofollow_path, strict_json_parse, validate_dir_nofollow,
    validate_gpt_oss_origin, JsonValue, O_NOFOLLOW_FLAG,
};
use crate::simd::detected_simd_tier;
use crate::tokenizer::{format_gpt_oss_chat_prompt, strip_chat_markers_fixed_point, Tokenizer};
use crate::{InferError, Result};
use std::collections::BTreeMap;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const MAX_DAEMON_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_HTTP_REQUEST_BYTES: usize = 1024 * 1024;
pub const MAX_HTTP_HEADERS: usize = 64;
pub const HTTP_CLIENT_TIMEOUT_SECS: u64 = 5;
pub const UNIX_POLL_MILLIS: u64 = 100;
pub const MAX_CONCURRENT_CLIENTS: usize = 32;
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 107;

static DAEMON_SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32));
}

extern "C" fn daemon_signal_handler(_sig: i32) {
    DAEMON_SIGNAL_STOP.store(true, Ordering::SeqCst);
}

struct DaemonCtx<'a> {
    engine: &'a GptOssEngine,
    tokenizer: &'a Tokenizer,
    threads: usize,
    shutdown: &'a AtomicBool,
    active_clients: &'a AtomicUsize,
    infer_lock: &'a Mutex<()>,
    req_seq: &'a AtomicU64,
    disconnect_aborts: AtomicU64,
}

pub struct SocketGuard {
    pub path: PathBuf,
    pub dev: u64,
    pub ino: u64,
    pub _lock_file: File,
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        // Unlink ONLY the socket inode matching our created (dev, ino); NEVER unlink `.lock`.
        if let Ok(meta) = std::fs::symlink_metadata(&self.path) {
            if meta.file_type().is_socket() && meta.dev() == self.dev && meta.ino() == self.ino {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}

pub fn bind_unix_listener_0600(sock_path: &Path) -> Result<(UnixListener, SocketGuard)> {
    enforce_readonly_gate()?;

    if sock_path.as_os_str().is_empty() || sock_path.to_string_lossy().ends_with('/') {
        return Err(InferError::policy(
            "invalid_socket_path",
            "socket path must not be empty or end with '/'",
        ));
    }
    let abs_sock = resolve_nofollow_path(sock_path)?;

    let parent = abs_sock.parent().ok_or_else(|| {
        InferError::policy("invalid_socket_path", "socket path missing parent directory")
    })?;
    let clean_parent = validate_dir_nofollow(parent)?;
    let fname = abs_sock.file_name().ok_or_else(|| {
        InferError::policy("invalid_socket_path", "socket path missing file name")
    })?;
    let canon_sock = clean_parent.join(fname);
    if canon_sock.as_os_str().len() > MAX_UNIX_SOCKET_PATH_BYTES {
        return Err(InferError::policy(
            "invalid_socket_path",
            format!(
                "socket path length {} exceeds {MAX_UNIX_SOCKET_PATH_BYTES}-byte sun_path limit",
                canon_sock.as_os_str().len()
            ),
        ));
    }

    let lock_path = clean_parent.join(format!("{}.lock", fname.to_string_lossy()));
    if let Ok(lmeta) = std::fs::symlink_metadata(&lock_path) {
        if lmeta.file_type().is_symlink() {
            return Err(InferError::policy(
                "socket_lock_symlink_refused",
                format!("refusing symlink lock path {}", lock_path.display()),
            ));
        }
    }
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&lock_path)
        .map_err(|e| {
            InferError::new(
                "socket_lock_open_failed",
                format!("open lock {}: {e}", lock_path.display()),
            )
        })?;
    if let Err(e) = lock_file.try_lock() {
        return Err(InferError::policy(
            "socket_already_locked",
            format!("daemon already holds lock on {}: {e}", lock_path.display()),
        ));
    }

    match std::fs::symlink_metadata(&canon_sock) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(InferError::policy(
                    "socket_symlink_refused",
                    format!("refusing symlink socket path {}", canon_sock.display()),
                ));
            }
            if meta.file_type().is_socket() {
                if UnixStream::connect(&canon_sock).is_ok() {
                    return Err(InferError::policy(
                        "socket_already_active",
                        format!("active daemon already listening at {}", canon_sock.display()),
                    ));
                }
                std::fs::remove_file(&canon_sock).map_err(|e| {
                    InferError::new("socket_cleanup_failed", format!("remove stale socket: {e}"))
                })?;
            } else {
                return Err(InferError::policy(
                    "socket_path_exists",
                    format!("refusing non-socket path {}", canon_sock.display()),
                ));
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => {
            return Err(InferError::policy(
                "socket_stat_failed",
                format!("stat {}: {e}", canon_sock.display()),
            ));
        }
    }

    let fname_str = fname.to_string_lossy();
    let mut created_tmp_dir: Option<PathBuf> = None;
    for attempt in 0..64u32 {
        let stage_name = format!(".augd_{}_{attempt}", std::process::id());
        if stage_name == fname_str.as_ref() {
            continue;
        }
        let candidate = clean_parent.join(&stage_name);
        match DirBuilder::new().mode(0o700).create(&candidate) {
            Ok(()) => {
                created_tmp_dir = Some(candidate);
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(InferError::new(
                    "socket_bind_failed",
                    format!("create private socket dir {}: {e}", candidate.display()),
                ));
            }
        }
    }

    let tmp_dir = created_tmp_dir.ok_or_else(|| {
        InferError::new(
            "socket_staging_exhausted",
            "unable to allocate private socket staging directory",
        )
    })?;
    let dir_file = match OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&tmp_dir)
    {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_dir(&tmp_dir);
            return Err(InferError::new(
                "socket_bind_failed",
                format!("open staging dir {}: {e}", tmp_dir.display()),
            ));
        }
    };
    let proc_sock = format!("/proc/self/fd/{}/s", dir_file.as_raw_fd());
    let tmp_sock = tmp_dir.join("s");
    let listener = match UnixListener::bind(&proc_sock) {
        Ok(l) => l,
        Err(e) => {
            drop(dir_file);
            let _ = std::fs::remove_file(&tmp_sock);
            let _ = std::fs::remove_dir(&tmp_dir);
            return Err(InferError::new(
                "socket_bind_failed",
                format!("bind {proc_sock}: {e}"),
            ));
        }
    };
    if let Err(e) = std::fs::set_permissions(&proc_sock, std::fs::Permissions::from_mode(0o600)) {
        drop(dir_file);
        let _ = std::fs::remove_file(&tmp_sock);
        let _ = std::fs::remove_dir(&tmp_dir);
        return Err(InferError::new(
            "socket_chmod_failed",
            format!("chmod 0600 {proc_sock}: {e}"),
        ));
    }
    if let Err(e) = std::fs::rename(&tmp_sock, &canon_sock) {
        drop(dir_file);
        let _ = std::fs::remove_file(&tmp_sock);
        let _ = std::fs::remove_dir(&tmp_dir);
        return Err(InferError::new(
            "socket_bind_failed",
            format!("rename {} -> {}: {e}", tmp_sock.display(), canon_sock.display()),
        ));
    }
    drop(dir_file);
    let _ = std::fs::remove_dir(&tmp_dir);

    let bound_meta = std::fs::symlink_metadata(&canon_sock).map_err(|e| {
        let _ = std::fs::remove_file(&canon_sock);
        InferError::new("socket_stat_failed", format!("stat bound socket: {e}"))
    })?;
    let guard = SocketGuard {
        path: canon_sock,
        dev: bound_meta.dev(),
        ino: bound_meta.ino(),
        _lock_file: lock_file,
    };
    Ok((listener, guard))
}

/// Strictly validates private HTTP bind address (loopback or private bridge interface only).
pub fn validate_http_bind_addr(raw: &str) -> Result<SocketAddr> {
    let addr: SocketAddr = raw.parse().map_err(|_| {
        InferError::policy(
            "http_bind_refused",
            format!(
                "invalid --http-bind '{raw}': expected <ip:port> on local loopback or private bridge IP"
            ),
        )
    })?;
    let allowed = match addr {
        SocketAddr::V4(v4) => {
            let ip = *v4.ip();
            ip == Ipv4Addr::LOCALHOST || ip == Ipv4Addr::new(172, 18, 0, 1)
        }
        SocketAddr::V6(v6) => *v6.ip() == Ipv6Addr::LOCALHOST && v6.scope_id() == 0,
    };
    if !allowed {
        let ip_s = match addr.ip() {
            IpAddr::V4(v) => v.to_string(),
            IpAddr::V6(v) => v.to_string(),
        };
        return Err(InferError::policy(
            "http_bind_refused",
            format!(
                "refusing non-allowlisted --http-bind IP '{ip_s}' (allowed: local loopback or private bridge interface)"
            ),
        ));
    }
    Ok(addr)
}

pub fn bind_http_listener(raw: &str) -> Result<TcpListener> {
    enforce_readonly_gate()?;
    let addr = validate_http_bind_addr(raw)?;
    TcpListener::bind(addr)
        .map_err(|e| InferError::new("http_bind_failed", format!("bind {addr}: {e}")))
}

fn is_http_tchar(b: u8) -> bool {
    matches!(
        b,
        b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_'
            | b'`' | b'|' | b'~' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z'
    )
}

fn http_err_json(code: &str, msg: &str) -> String {
    let mut err_obj = BTreeMap::new();
    err_obj.insert("message".to_string(), JsonValue::Str(msg.to_string()));
    err_obj.insert("type".to_string(), JsonValue::Str("invalid_request_error".to_string()));
    err_obj.insert("code".to_string(), JsonValue::Str(code.to_string()));
    let mut root = BTreeMap::new();
    root.insert("error".to_string(), JsonValue::Obj(err_obj));
    JsonValue::Obj(root).to_json_string()
}

fn write_http_response(stream: &mut impl Write, status: u16, reason: &str, body: &str) -> bool {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())
        .and_then(|_| stream.write_all(body.as_bytes()))
        .and_then(|_| stream.flush())
        .is_ok()
}

pub fn read_http_request(
    stream: &mut TcpStream,
    shutdown: &AtomicBool,
) -> std::result::Result<(String, String, Vec<u8>), (u16, String)> {
    read_with_planner(stream, shutdown, &mut Planner::default())
}

#[derive(Default)]
struct Planner {
    off: bool,
    seen: usize,
    hints: Vec<(usize, usize)>,
}

impl Planner {
    fn header(&mut self, key: &str, value: &str) {
        if key.eq_ignore_ascii_case("x-augur-early-exit-policy") {
            self.off |= value.eq_ignore_ascii_case("off");
        } else if key.eq_ignore_ascii_case("x-augur-prefetch-experts") {
            for pair in value.split(',').take(64 - self.seen) {
                self.seen += 1;
                let Some((l, e)) = pair.trim_matches([' ', '\t']).split_once(':') else { continue };
                let number = |s: &str| {
                    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) { return None; }
                    s.parse::<usize>().ok()
                };
                if let (Some(layer), Some(expert)) = (number(l), number(e)) {
                    self.hints.push((layer, expert));
                }
            }
        }
    }
}

fn read_with_planner(
    stream: &mut TcpStream,
    shutdown: &AtomicBool,
    planner: &mut Planner,
) -> std::result::Result<(String, String, Vec<u8>), (u16, String)> {
    let deadline = Instant::now() + Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS);
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    let hdr_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HTTP_REQUEST_BYTES {
            return Err((
                413,
                http_err_json("payload_too_large", "HTTP headers exceed 1 MiB limit"),
            ));
        }
        if shutdown.load(Ordering::Acquire) || DAEMON_SIGNAL_STOP.load(Ordering::Acquire) {
            return Err((503, http_err_json("server_shutdown", "server shutting down")));
        }
        if Instant::now() >= deadline {
            return Err((408, http_err_json("request_timeout", "HTTP request header timeout")));
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err((
                    400,
                    http_err_json("malformed_http", "unexpected EOF before end of headers"),
                ));
            }
            Ok(n) => {
                if buf.len() + n > MAX_HTTP_REQUEST_BYTES {
                    return Err((
                        413,
                        http_err_json("payload_too_large", "HTTP request exceeds 1 MiB limit"),
                    ));
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(e) => return Err((400, http_err_json("read_error", &format!("read error: {e}")))),
        }
    };

    let hdr_total = hdr_end + 4;
    let hdr_str = std::str::from_utf8(&buf[..hdr_end])
        .map_err(|_| (400, http_err_json("invalid_utf8", "HTTP headers must be UTF-8")))?;
    let mut lines = hdr_str.split("\r\n");
    let req_line = lines
        .next()
        .ok_or_else(|| (400, http_err_json("malformed_http", "missing HTTP request line")))?;
    if req_line.contains('\r') || req_line.contains('\n') {
        return Err((400, http_err_json("malformed_http", "bare CR/LF in request line")));
    }
    let mut parts = req_line.split(' ');
    let (Some(method), Some(raw_target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err((400, http_err_json("malformed_http", "invalid HTTP request line")));
    };
    if method.is_empty() || !matches!(version, "HTTP/1.1" | "HTTP/1.0") || !raw_target.starts_with('/') {
        return Err((
            400,
            http_err_json("malformed_http", "unsupported HTTP version or target"),
        ));
    }
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();
    let method = method.to_string();

    let mut content_len: Option<usize> = None;
    let mut hdr_count = 0usize;
    for line in lines {
        if line.contains('\r') || line.contains('\n') {
            return Err((400, http_err_json("malformed_http", "bare CR/LF in header")));
        }
        hdr_count += 1;
        if hdr_count > MAX_HTTP_HEADERS {
            return Err((400, http_err_json("too_many_headers", "too many HTTP headers")));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err((400, http_err_json("malformed_http", "invalid HTTP header")));
        };
        if k.is_empty() || !k.bytes().all(is_http_tchar) {
            return Err((
                400,
                http_err_json("malformed_http", "invalid HTTP header field-name"),
            ));
        }
        // RFC 9112 OWS (SP / HTAB) only.
        let val = v.trim_matches(|c| c == ' ' || c == '\t');
        planner.header(k, val);
        if k.eq_ignore_ascii_case("transfer-encoding") {
            return Err((
                400,
                http_err_json(
                    "unsupported_transfer_encoding",
                    "Transfer-Encoding is not supported",
                ),
            ));
        }
        if k.eq_ignore_ascii_case("content-length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err((
                    400,
                    http_err_json("invalid_content_length", "invalid Content-Length"),
                ));
            }
            let parsed = val.parse::<usize>().map_err(|_| {
                (
                    400,
                    http_err_json("invalid_content_length", "invalid Content-Length"),
                )
            })?;
            if content_len.replace(parsed).is_some() {
                return Err((
                    400,
                    http_err_json("duplicate_content_length", "duplicate Content-Length header"),
                ));
            }
        }
    }

    let body_len = content_len.unwrap_or(0);
    let total_len = match hdr_total.checked_add(body_len) {
        Some(t) if t <= MAX_HTTP_REQUEST_BYTES => t,
        _ => {
            return Err((
                413,
                http_err_json("payload_too_large", "HTTP header + body exceeds 1 MiB limit"),
            ));
        }
    };

    while buf.len() < total_len {
        if shutdown.load(Ordering::Acquire) || DAEMON_SIGNAL_STOP.load(Ordering::Acquire) {
            return Err((503, http_err_json("server_shutdown", "server shutting down")));
        }
        if Instant::now() >= deadline {
            return Err((408, http_err_json("request_timeout", "HTTP request body timeout")));
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err((
                    400,
                    http_err_json("truncated_body", "unexpected EOF before Content-Length"),
                ));
            }
            Ok(n) => {
                let need = total_len - buf.len();
                buf.extend_from_slice(&chunk[..n.min(need)]);
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(e) => return Err((400, http_err_json("read_error", &format!("read error: {e}")))),
        }
    }

    Ok((method, path, buf[hdr_total..total_len].to_vec()))
}

struct ParsedInferRequest {
    prompt: String,
    max_tokens: usize,
    temperature: f64,
    top_p: f64,
    seed: u64,
    stream: bool,
}

/// Strictly validates inference payloads across BOTH HTTP `/v1/chat/completions` and Unix `infer`:
/// enforces the origin policy, exact match with loaded `engine.config.model_id`, exact field JSON types,
/// and finite sampling bounds.
fn parse_infer_request(
    parsed: &JsonValue,
    loaded_model_id: &str,
) -> std::result::Result<ParsedInferRequest, (&'static str, String)> {
    let obj = parsed
        .as_obj()
        .ok_or(("invalid_json_type", "request payload must be a JSON object".to_string()))?;

    if let Some(m_val) = obj.get("model") {
        let req_model = m_val
            .as_str()
            .ok_or(("invalid_model", "'model' field must be a string".to_string()))?;
        validate_gpt_oss_origin(req_model, None).map_err(|e| (e.code, e.message))?;
        if !req_model.eq_ignore_ascii_case(loaded_model_id) {
            return Err((
                "model_mismatch",
                format!(
                    "requested model '{req_model}' does not match loaded model '{loaded_model_id}'"
                ),
            ));
        }
    }

    let max_tokens = match obj.get("max_tokens") {
        None => 16usize,
        Some(v) => {
            let n = v.as_u64().ok_or((
                "bad_max_tokens",
                "'max_tokens' must be an integer in 1..=4096".to_string(),
            ))?;
            usize::try_from(n).map_err(|_| {
                ("bad_max_tokens", "'max_tokens' exceeds usize".to_string())
            })?
        }
    };

    let temperature = match obj.get("temperature") {
        None => 0.0f64,
        Some(v) => v.as_f64().ok_or((
            "bad_temperature",
            "'temperature' must be a finite number in [0.0, 2.0]".to_string(),
        ))?,
    };

    let top_p = match obj.get("top_p") {
        None => 1.0f64,
        Some(v) => v.as_f64().ok_or((
            "bad_top_p",
            "'top_p' must be a finite number in (0.0, 1.0]".to_string(),
        ))?,
    };

    let seed = match obj.get("seed") {
        None => 0x9E37_79B9_7F4A_7C15u64,
        Some(v) => v
            .as_u64()
            .ok_or(("bad_seed", "'seed' must be a non-negative integer".to_string()))?,
    };

    let stream_flag = match obj.get("stream") {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or(("bad_stream", "'stream' must be a boolean".to_string()))?,
    };

    validate_sampling_params(temperature, top_p, max_tokens).map_err(|e| (e.code, e.message))?;

    let prompt = if let Some(msgs_val) = obj.get("messages") {
        let msgs = msgs_val
            .as_arr()
            .ok_or(("bad_messages", "'messages' must be a non-empty array".to_string()))?;
        if msgs.is_empty() {
            return Err((
                "empty_messages",
                "'messages' array must contain at least one message".to_string(),
            ));
        }
        let mut pairs = Vec::with_capacity(msgs.len());
        for m in msgs {
            let m_obj = m.as_obj().ok_or((
                "bad_message_entry",
                "each message entry must be a JSON object".to_string(),
            ))?;
            let role = m_obj
                .get("role")
                .and_then(|x| x.as_str())
                .ok_or((
                    "bad_message_role",
                    "each message must have string 'role'".to_string(),
                ))?
                .to_string();
            let content = m_obj
                .get("content")
                .and_then(|x| x.as_str())
                .ok_or((
                    "bad_message_content",
                    "each message must have string 'content'".to_string(),
                ))?
                .to_string();
            pairs.push((role, content));
        }
        format_gpt_oss_chat_prompt(&pairs)
    } else if let Some(p_val) = obj.get("prompt") {
        let p = p_val
            .as_str()
            .ok_or(("bad_prompt", "'prompt' must be a string".to_string()))?;
        strip_chat_markers_fixed_point(p)
    } else {
        return Err((
            "missing_messages",
            "expected non-empty 'messages' array or string 'prompt'".to_string(),
        ));
    };

    Ok(ParsedInferRequest {
        prompt,
        max_tokens,
        temperature,
        top_p,
        seed,
        stream: stream_flag,
    })
}

#[derive(PartialEq, Eq)]
enum Peer {
    Open,
    Fin,
    Dead,
}

fn probe_error(e: std::io::Error) -> Peer {
    match e.kind() {
        ErrorKind::WouldBlock | ErrorKind::Interrupted => Peer::Open,
        _ => Peer::Dead,
    }
}

fn tcp_peer_alive(stream: &TcpStream) -> bool {
    peer_state(stream) != Peer::Dead
}

#[cfg(target_os = "linux")]
fn peer_state(stream: &TcpStream) -> Peer {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 1;
    const POLLRDHUP: i16 = 0x2000;
    const ERR_HUP_NVAL: i16 = 8 | 16 | 32;
    const MSG_PEEK: i32 = 2;
    const MSG_DONTWAIT: i32 = 0x40;
    extern "C" {
        fn poll(fds: *mut PollFd, count: usize, timeout: i32) -> i32;
        fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    let mut p = PollFd { fd: stream.as_raw_fd(), events: POLLIN | POLLRDHUP, revents: 0 };
    // SAFETY: a single initialized Linux pollfd, borrowing a live socket.
    if unsafe { poll(&mut p, 1, 0) } < 0 {
        return probe_error(std::io::Error::last_os_error());
    }
    if p.revents & ERR_HUP_NVAL != 0 {
        return Peer::Dead;
    }
    // FIN behind additional queued bytes must not mask abandonment.
    if p.revents & POLLRDHUP != 0 {
        return Peer::Fin;
    }
    if p.revents & POLLIN == 0 {
        return Peer::Open;
    }
    let mut byte = 0;
    // SAFETY: recv may write at most one byte. Never consume queued input.
    let n = unsafe { recv(p.fd, &mut byte, 1, MSG_PEEK | MSG_DONTWAIT) };
    match n {
        0 => Peer::Fin,
        1 => Peer::Open,
        _ => probe_error(std::io::Error::last_os_error()),
    }
}

#[cfg(not(target_os = "linux"))]
fn peer_state(stream: &TcpStream) -> Peer {
    // Only the handler owns this blocking socket. Restore it before any write.
    if !portable_peer_alive(stream) || stream.set_nonblocking(true).is_err() {
        return Peer::Dead;
    }
    let peek = stream.peek(&mut [0]);
    if stream.set_nonblocking(false).is_err() {
        return Peer::Dead;
    }
    match peek {
        Ok(0) => Peer::Fin,
        Ok(_) => Peer::Open,
        Err(e) => probe_error(e),
    }
}

#[cfg(any(test, not(target_os = "linux")))]
fn portable_peer_alive(stream: &TcpStream) -> bool {
    // SO_ERROR neither waits for request bytes nor changes shared file flags.
    matches!(stream.take_error(), Ok(None))
}

fn finish_sse(writer: &mut impl Write, payload: &str) -> std::io::Result<()> {
    writer.write_all(format!("data: {payload}\n\ndata: [DONE]\n\n").as_bytes())?;
    writer.flush()
}

fn acquire_infer_lock_cancellable(
    lock: &Mutex<()>,
    alive: impl Fn() -> bool,
) -> Option<std::sync::MutexGuard<'_, ()>> {
    while alive() {
        let guard = match lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
        };
        return alive().then_some(guard);
    }
    None
}

fn usage(out: &crate::model::GenerationOutput) -> JsonValue {
    JsonValue::Obj(BTreeMap::from([
        ("prompt_tokens".into(), JsonValue::Int(out.prompt_tokens as i64)),
        ("completion_tokens".into(), JsonValue::Int(out.token_ids.len() as i64)),
        ("prefix_cache_hits".into(), JsonValue::Int(out.telemetry.prefix_cache_hits as i64)),
    ]))
}

fn health_payload(ctx: &DaemonCtx<'_>) -> String {
    let engine = ctx.engine;
    let mut obj = BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert("model".to_string(), JsonValue::Str(engine.config.model_id.clone()));
    obj.insert("license".to_string(), JsonValue::Str(engine.config.license.clone()));
    obj.insert(
        "simd_tier".to_string(),
        JsonValue::Str(detected_simd_tier().as_str().to_string()),
    );
    obj.insert("peak_live_expert_mmaps_bound".to_string(), JsonValue::Int(1));
    obj.insert("origin_policy".to_string(), JsonValue::Bool(true));
    let aborts = ctx.disconnect_aborts.load(Ordering::Relaxed).min(i64::MAX as u64);
    engine.neuron_health(&mut obj);
    engine.prefetch_health(&mut obj);
    obj.insert("sparse_ffn_hits".into(), JsonValue::Int(engine.sparse_ffn_hits().min(i64::MAX as u64) as i64));
    obj.insert("early_exits".into(), obj["early_exit_tokens"].clone());
    obj.insert("disconnect_aborts".into(), JsonValue::Int(aborts as i64));
    obj.insert("prefix_kv_cache_tokens".into(), JsonValue::Int(engine.prefix_kv_cache_tokens() as i64));
    let peers = engine.peer_health().into_iter().enumerate().map(|(index, p)| {
        JsonValue::Obj(BTreeMap::from([
            ("index".into(), JsonValue::Int(index as i64)),
            ("healthy".into(), JsonValue::Bool(p.healthy)),
            ("cooldown".into(), JsonValue::Bool(p.cooldown)),
            ("hits".into(), JsonValue::Int(p.hits as i64)),
            ("misses".into(), JsonValue::Int(p.misses as i64)),
            ("skipped".into(), JsonValue::Int(p.skipped as i64)),
            ("latency_us".into(), JsonValue::Int(p.latency_us as i64)),
        ]))
    }).collect();
    obj.insert("mesh_peers".into(), JsonValue::Arr(peers));
    let active_bytes = engine.o1_active_bytes_per_token();
    obj.insert(
        "uniform_o1_active_budget".to_string(),
        JsonValue::Bool(engine.o1_budget_ok()),
    );
    obj.insert(
        "active_bytes_per_token".to_string(),
        JsonValue::Int(active_bytes as i64),
    );
    obj.insert(
        "o1_budget_bytes".to_string(),
        JsonValue::Int(crate::model::UNIFORM_O1_ACTIVE_BYTES_BUDGET as i64),
    );
    obj.insert(
        "o1_budget_ok".to_string(),
        JsonValue::Bool(engine.o1_budget_ok()),
    );
    obj.insert(
        "default_threads".to_string(),
        JsonValue::Int(crate::model::default_threads() as i64),
    );
    JsonValue::Obj(obj).to_json_string()
}

fn run_http_client(mut stream: TcpStream, ctx: &DaemonCtx<'_>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS)));

    let mut planner = Planner::default();
    match read_with_planner(&mut stream, ctx.shutdown, &mut planner) {
        Err((code, body)) => {
            let reason = match code {
                408 => "Request Timeout",
                413 => "Payload Too Large",
                503 => "Service Unavailable",
                _ => "Bad Request",
            };
            write_http_response(&mut stream, code, reason, &body);
        }
        Ok((method, path, body_bytes)) => {
            if method == "GET" && path == "/health" {
                write_http_response(&mut stream, 200, "OK", &health_payload(ctx));
            } else if method == "POST" && path == "/v1/chat/completions" {
                // Preserve the legacy SSE client that sends its half-close with
                // the request. A FIN first seen after parsing always cancels.
                let initial_peer = peer_state(&stream);
                let raw = match String::from_utf8(body_bytes) {
                    Ok(s) => s,
                    Err(_) => {
                        write_http_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &http_err_json("invalid_utf8", "request body must be UTF-8"),
                        );
                        ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                };
                let parsed = match strict_json_parse(&raw) {
                    Ok(v) => v,
                    Err(e) => {
                        write_http_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &http_err_json(e.code, &e.message),
                        );
                        ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                };
                let req = match parse_infer_request(&parsed, &ctx.engine.config.model_id) {
                    Ok(r) => r,
                    Err((code, msg)) => {
                        write_http_response(
                            &mut stream,
                            400,
                            "Bad Request",
                            &http_err_json(code, &msg),
                        );
                        ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                };

                let stopping = || ctx.shutdown.load(Ordering::Acquire)
                    || DAEMON_SIGNAL_STOP.load(Ordering::Acquire);
                let aborted = || {
                    if !stopping() {
                        ctx.disconnect_aborts.fetch_add(1, Ordering::Relaxed);
                    }
                };
                let alive = || {
                    !stopping() && match initial_peer {
                        Peer::Dead => false,
                        Peer::Fin if req.stream => tcp_peer_alive(&stream),
                        _ => peer_state(&stream) == Peer::Open,
                    }
                };
                let Some(_guard) = acquire_infer_lock_cancellable(ctx.infer_lock, alive) else {
                    aborted();
                    ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
                    return;
                };
                ctx.engine.planner_prefetch_batch(&planner.hints, alive);
                let _ = stream.set_nodelay(true);
                let opts = GenerateOptions {
                    max_tokens: req.max_tokens,
                    threads: ctx.threads,
                    temperature: req.temperature,
                    top_p: req.top_p,
                    seed: req.seed,
                };
                if req.stream {
                    let mut stream = &stream;
                    let sse_headers = concat!(
                        "HTTP/1.1 200 OK\r\n",
                        "Content-Type: text/event-stream\r\n",
                        "Cache-Control: no-cache\r\n",
                        "Connection: close\r\n",
                        "\r\n"
                    );
                    if stream.write_all(sse_headers.as_bytes()).is_err() || stream.flush().is_err() {
                        aborted();
                        ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    let seq_id = ctx.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
                    let cmpl_id = format!("chatcmpl-gptoss-{seq_id}");
                    let mut chunk_idx = 0usize;
                    let res = ctx.engine.generate_pending(
                        ctx.tokenizer,
                        &req.prompt,
                        &opts,
                        !planner.off,
                        alive,
                        |_tok_id, piece| {
                            let mut delta = BTreeMap::new();
                            if chunk_idx == 0 {
                                delta.insert("role".to_string(), JsonValue::Str("assistant".to_string()));
                            }
                            delta.insert("content".to_string(), JsonValue::Str(piece.to_string()));
                            chunk_idx += 1;

                            let mut choice = BTreeMap::new();
                            choice.insert("index".to_string(), JsonValue::Int(0));
                            choice.insert("delta".to_string(), JsonValue::Obj(delta));
                            choice.insert("finish_reason".to_string(), JsonValue::Null);

                            let mut root = BTreeMap::new();
                            root.insert("id".to_string(), JsonValue::Str(cmpl_id.clone()));
                            root.insert(
                                "object".to_string(),
                                JsonValue::Str("chat.completion.chunk".to_string()),
                            );
                            root.insert(
                                "model".to_string(),
                                JsonValue::Str(ctx.engine.config.model_id.clone()),
                            );
                            root.insert(
                                "choices".to_string(),
                                JsonValue::Arr(vec![JsonValue::Obj(choice)]),
                            );
                            let line = format!("data: {}\n\n", JsonValue::Obj(root).to_json_string());
                            if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                                return Err(());
                            }
                            Ok(())
                        },
                    );
                    let terminal = match res {
                        Ok((out, pending)) => {
                            let mut choice = BTreeMap::new();
                            choice.insert("index".to_string(), JsonValue::Int(0));
                            choice.insert("delta".to_string(), JsonValue::Obj(BTreeMap::new()));
                            choice.insert(
                                "finish_reason".to_string(),
                                JsonValue::Str(out.finish_reason.as_str().to_string()),
                            );
                            let mut root = BTreeMap::new();
                            root.insert("id".to_string(), JsonValue::Str(cmpl_id));
                            root.insert(
                                "object".to_string(),
                                JsonValue::Str("chat.completion.chunk".to_string()),
                            );
                            root.insert(
                                "model".to_string(),
                                JsonValue::Str(ctx.engine.config.model_id.clone()),
                            );
                            root.insert(
                                "choices".to_string(),
                                JsonValue::Arr(vec![JsonValue::Obj(choice)]),
                            );
                            root.insert("usage".into(), usage(&out));
                            Some((JsonValue::Obj(root).to_json_string(), pending))
                        }
                        Err(e) if e.code != "stream_aborted" => Some((http_err_json(e.code, &e.message), None)),
                        Err(_) => None,
                    };
                    if let Some((payload, pending)) = terminal {
                        if alive() && finish_sse(&mut stream, &payload).is_ok() {
                            ctx.engine.commit_prefix(pending);
                        } else {
                            aborted();
                        }
                    } else {
                        aborted();
                    }
                } else {
                match ctx.engine.generate_pending(
                    ctx.tokenizer, &req.prompt, &opts, !planner.off, alive, |_, _| Ok(()),
                ) {
                    Ok((out, pending)) => {
                        let seq_id = ctx.req_seq.fetch_add(1, Ordering::Relaxed) + 1;
                        let usage = usage(&out);
                        let mut msg = BTreeMap::new();
                        msg.insert("role".to_string(), JsonValue::Str("assistant".to_string()));
                        msg.insert("content".to_string(), JsonValue::Str(out.text));

                        let mut choice = BTreeMap::new();
                        choice.insert("index".to_string(), JsonValue::Int(0));
                        choice.insert("message".to_string(), JsonValue::Obj(msg));
                        choice.insert(
                            "finish_reason".to_string(),
                            JsonValue::Str(out.finish_reason.as_str().to_string()),
                        );

                        let mut telemetry_obj = BTreeMap::new();
                        telemetry_obj.insert(
                            "peak_live_expert_mmaps".to_string(),
                            JsonValue::Int(out.telemetry.peak_live_expert_mmaps as i64),
                        );
                        telemetry_obj.insert(
                            "total_expert_calls".to_string(),
                            JsonValue::Int(out.telemetry.total_expert_calls as i64),
                        );
                        telemetry_obj.insert(
                            "verified_cache_hits".to_string(),
                            JsonValue::Int(out.telemetry.verified_cache_hits as i64),
                        );
                        telemetry_obj.insert(
                            "verified_cache_misses".to_string(),
                            JsonValue::Int(out.telemetry.verified_cache_misses as i64),
                        );

                        let mut root = BTreeMap::new();
                        root.insert(
                            "id".to_string(),
                            JsonValue::Str(format!("chatcmpl-gptoss-{seq_id}")),
                        );
                        root.insert(
                            "object".to_string(),
                            JsonValue::Str("chat.completion".to_string()),
                        );
                        root.insert(
                            "model".to_string(),
                            JsonValue::Str(ctx.engine.config.model_id.clone()),
                        );
                        root.insert(
                            "choices".to_string(),
                            JsonValue::Arr(vec![JsonValue::Obj(choice)]),
                        );
                        root.insert("usage".to_string(), usage);
                        root.insert(
                            "augur_telemetry".to_string(),
                            JsonValue::Obj(telemetry_obj),
                        );
                        let body = JsonValue::Obj(root).to_json_string();
                        if alive() && write_http_response(&mut &stream, 200, "OK", &body) {
                            ctx.engine.commit_prefix(pending);
                        } else {
                            aborted();
                        }
                    }
                    Err(e) if e.code == "stream_aborted" => aborted(),
                    Err(e) => {
                        write_http_response(
                            &mut stream,
                            500,
                            "Internal Server Error",
                            &http_err_json(e.code, &e.message),
                        );
                    }
                }
                }
            } else {
                write_http_response(
                    &mut stream,
                    404,
                    "Not Found",
                    &http_err_json("not_found", "unknown endpoint"),
                );
            }
        }
    }
    ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
}

enum NextLine {
    Frame(String),
    Eof,
    TooLarge,
    UnterminatedEof,
    Shutdown,
    IoErr,
}

fn read_bounded_unix_line(
    stream: &mut UnixStream,
    pending: &mut Vec<u8>,
    shutdown: &AtomicBool,
) -> NextLine {
    let mut chunk = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS);
    loop {
        if let Some(nl_pos) = pending.iter().position(|&b| b == b'\n') {
            if nl_pos > MAX_DAEMON_LINE_BYTES {
                return NextLine::TooLarge;
            }
            let mut raw = pending[..nl_pos].to_vec();
            pending.drain(..=nl_pos);
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            return match String::from_utf8(raw) {
                Ok(s) => NextLine::Frame(s),
                Err(_) => NextLine::IoErr,
            };
        }
        if pending.len() > MAX_DAEMON_LINE_BYTES {
            return NextLine::TooLarge;
        }
        if shutdown.load(Ordering::Acquire) || DAEMON_SIGNAL_STOP.load(Ordering::Acquire) {
            return NextLine::Shutdown;
        }
        if Instant::now() >= deadline {
            return NextLine::IoErr;
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                if pending.is_empty() {
                    return NextLine::Eof;
                }
                return NextLine::UnterminatedEof;
            }
            Ok(n) => pending.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                continue;
            }
            Err(_) => return NextLine::IoErr,
        }
    }
}

fn run_unix_client(mut stream: UnixStream, ctx: &DaemonCtx<'_>) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(UNIX_POLL_MILLIS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS)));
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(_) => {
            ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
            return;
        }
    };
    let mut pending: Vec<u8> = Vec::with_capacity(4096);

    loop {
        if ctx.shutdown.load(Ordering::Acquire) || DAEMON_SIGNAL_STOP.load(Ordering::Acquire) {
            break;
        }
        let line = match read_bounded_unix_line(&mut stream, &mut pending, ctx.shutdown) {
            NextLine::Frame(s) => s,
            NextLine::Eof | NextLine::Shutdown => break,
            NextLine::TooLarge => {
                let _ = writeln!(
                    writer,
                    "{}",
                    http_err_json("line_too_large", "Unix socket request line exceeds 1 MiB limit")
                );
                let _ = writer.flush();
                break;
            }
            NextLine::UnterminatedEof => {
                let _ = writeln!(
                    writer,
                    "{}",
                    http_err_json("unterminated_line", "EOF before newline delimiter")
                );
                let _ = writer.flush();
                break;
            }
            NextLine::IoErr => break,
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let close_after = match strict_json_parse(trimmed) {
            Ok(v) => {
                let op = v.get("op").and_then(|x| x.as_str()).unwrap_or("");
                match op {
                    "health" => {
                        let _ = writeln!(writer, "{}", health_payload(ctx));
                        false
                    }
                    "shutdown" => {
                        ctx.shutdown.store(true, Ordering::Release);
                        let mut obj = BTreeMap::new();
                        obj.insert("ok".to_string(), JsonValue::Bool(true));
                        obj.insert("shutting_down".to_string(), JsonValue::Bool(true));
                        let _ = writeln!(writer, "{}", JsonValue::Obj(obj).to_json_string());
                        true
                    }
                    "infer" => {
                        match parse_infer_request(&v, &ctx.engine.config.model_id) {
                            Ok(req) if req.stream => {
                                let _ = writeln!(
                                    writer,
                                    "{}",
                                    http_err_json(
                                        "stream_unsupported_on_unix",
                                        "SSE streaming requires HTTP /v1/chat/completions"
                                    )
                                );
                            }
                            Ok(req) => {
                                let _guard = ctx.infer_lock.lock();
                                let opts = GenerateOptions {
                                    max_tokens: req.max_tokens,
                                    threads: ctx.threads,
                                    temperature: req.temperature,
                                    top_p: req.top_p,
                                    seed: req.seed,
                                };
                                match ctx.engine.generate_with_options(
                                    ctx.tokenizer,
                                    &req.prompt,
                                    &opts,
                                ) {
                                    Ok(out) => {
                                        let mut obj = BTreeMap::new();
                                        obj.insert("ok".to_string(), JsonValue::Bool(true));
                                        obj.insert("usage".into(), usage(&out));
                                        obj.insert("text".to_string(), JsonValue::Str(out.text));
                                        obj.insert(
                                            "prompt_tokens".to_string(),
                                            JsonValue::Int(out.prompt_tokens as i64),
                                        );
                                        obj.insert(
                                            "generated_tokens".to_string(),
                                            JsonValue::Int(out.token_ids.len() as i64),
                                        );
                                        obj.insert(
                                            "finish_reason".to_string(),
                                            JsonValue::Str(out.finish_reason.as_str().to_string()),
                                        );
                                        obj.insert(
                                            "peak_live_expert_mmaps".to_string(),
                                            JsonValue::Int(out.telemetry.peak_live_expert_mmaps as i64),
                                        );
                                        let _ = writeln!(
                                            writer,
                                            "{}",
                                            JsonValue::Obj(obj).to_json_string()
                                        );
                                    }
                                    Err(e) => {
                                        let _ = writeln!(
                                            writer,
                                            "{}",
                                            http_err_json(e.code, &e.message)
                                        );
                                    }
                                }
                            }
                            Err((code, msg)) => {
                                let _ = writeln!(writer, "{}", http_err_json(code, &msg));
                            }
                        }
                        false
                    }
                    _ => {
                        let _ = writeln!(
                            writer,
                            "{}",
                            http_err_json("unknown_op", "expected health, infer, or shutdown")
                        );
                        false
                    }
                }
            }
            Err(e) => {
                let _ = writeln!(writer, "{}", http_err_json(e.code, &e.message));
                false
            }
        };
        let _ = writer.flush();
        if close_after {
            break;
        }
    }
    ctx.active_clients.fetch_sub(1, Ordering::AcqRel);
}

pub fn serve_daemon(
    engine: &GptOssEngine,
    tokenizer: &Tokenizer,
    sock_path: Option<&Path>,
    http_bind: Option<&str>,
    threads: usize,
) -> Result<()> {
    enforce_readonly_gate()?;
    if sock_path.is_none() && http_bind.is_none() {
        return Err(InferError::usage(
            "serve_missing_endpoint",
            "at least one of --socket or --http-bind is required for serve",
        ));
    }

    let http_listener = match http_bind {
        Some(raw) => {
            let l = bind_http_listener(raw)?;
            l.set_nonblocking(true)
                .map_err(|e| InferError::new("http_nonblocking_failed", format!("{e}")))?;
            Some(l)
        }
        None => None,
    };

    let unix_pair = match sock_path {
        Some(p) => {
            let (l, guard) = bind_unix_listener_0600(p)?;
            l.set_nonblocking(true)
                .map_err(|e| InferError::new("socket_nonblocking_failed", format!("{e}")))?;
            Some((l, guard))
        }
        None => None,
    };
    let unix_listener = unix_pair.as_ref().map(|(l, _)| l);
    let _unix_guard = unix_pair.as_ref().map(|(_, g)| g);

    DAEMON_SIGNAL_STOP.store(false, Ordering::SeqCst);
    const SIGINT_NUM: i32 = 2;
    const SIGTERM_NUM: i32 = 15;
    // SAFETY: `daemon_signal_handler` only writes an `AtomicBool`.
    unsafe {
        signal(SIGINT_NUM, daemon_signal_handler);
        signal(SIGTERM_NUM, daemon_signal_handler);
    }

    let shutdown_flag = AtomicBool::new(false);
    let active_clients = AtomicUsize::new(0);
    let infer_lock = Mutex::new(());
    let req_seq = AtomicU64::new(0);
    let ctx = DaemonCtx {
        engine,
        tokenizer,
        threads,
        shutdown: &shutdown_flag,
        active_clients: &active_clients,
        infer_lock: &infer_lock,
        req_seq: &req_seq,
        disconnect_aborts: AtomicU64::new(0),
    };
    let ctx_ref = &ctx;

    std::thread::scope(|s| {
        while !shutdown_flag.load(Ordering::Acquire) && !DAEMON_SIGNAL_STOP.load(Ordering::Acquire)
        {
            let mut did_work = false;
            if let Some(ul) = unix_listener {
                match ul.accept() {
                    Ok((stream, _)) => {
                        did_work = true;
                        let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_CLIENTS {
                            active_clients.fetch_sub(1, Ordering::AcqRel);
                            let mut w = stream;
                            let _ = writeln!(w, "{}", http_err_json("server_busy", "max clients reached"));
                        } else {
                            let res = std::thread::Builder::new().spawn_scoped(s, move || {
                                run_unix_client(stream, ctx_ref);
                            });
                            if res.is_err() {
                                active_clients.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::WouldBlock
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::ConnectionReset
                                | ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
            }
            if let Some(hl) = &http_listener {
                match hl.accept() {
                    Ok((stream, _)) => {
                        did_work = true;
                        let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_CLIENTS {
                            active_clients.fetch_sub(1, Ordering::AcqRel);
                            let mut w = stream;
                            write_http_response(
                                &mut w,
                                503,
                                "Service Unavailable",
                                &http_err_json("server_busy", "max clients reached"),
                            );
                        } else {
                            let res = std::thread::Builder::new().spawn_scoped(s, move || {
                                run_http_client(stream, ctx_ref);
                            });
                            if res.is_err() {
                                active_clients.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::WouldBlock
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::ConnectionReset
                                | ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
            }
            if !did_work {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        while active_clients.load(Ordering::Acquire) > 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_close_keeps_reply_and_portable_probe_preserves_socket_mode() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut socket, _) = listener.accept().unwrap();
        socket.set_nonblocking(true).unwrap();
        assert!(portable_peer_alive(&socket));
        socket.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        assert_eq!(socket.read(&mut [0]).unwrap_err().kind(), ErrorKind::WouldBlock);
        socket.set_nonblocking(false).unwrap();
        client.write_all(b"xy").unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        assert!(tcp_peer_alive(&socket));
        let mut request = Vec::new();
        socket.read_to_end(&mut request).unwrap();
        assert_eq!(request, b"xy");
        assert!(tcp_peer_alive(&socket) && portable_peer_alive(&socket));
        finish_sse(&mut socket, "{}").unwrap();
        drop(socket);
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert_eq!(reply, "data: {}\n\ndata: [DONE]\n\n");
    }

    #[test]
    fn terminal_write_and_flush_errors_propagate() {
        let mut short = [0; 15];
        assert_eq!(finish_sse(&mut short.as_mut_slice(), "{}").unwrap_err().kind(), ErrorKind::WriteZero);
        struct FlushError;
        impl Write for FlushError {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> { Ok(b.len()) }
            fn flush(&mut self) -> std::io::Result<()> { Err(ErrorKind::BrokenPipe.into()) }
        }
        assert_eq!(finish_sse(&mut FlushError, "{}").unwrap_err().kind(), ErrorKind::BrokenPipe);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn peek_preserves_input_and_reset_aborts_queue() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut socket, _) = listener.accept().unwrap();
        client.write_all(b"xy").unwrap();
        let mut byte = [0];
        socket.peek(&mut byte).unwrap();
        assert!(tcp_peer_alive(&socket));
        socket.read_exact(&mut byte).unwrap();
        assert_eq!(byte, [b'x']);
        // Closing with unread response data produces a TCP reset on Linux.
        socket.write_all(b"response").unwrap();
        client.peek(&mut byte).unwrap();
        drop(client);
        let lock = Mutex::new(());
        let _busy = lock.lock().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let got = acquire_infer_lock_cancellable(&lock, || {
            assert!(Instant::now() < deadline);
            tcp_peer_alive(&socket)
        });
        assert!(got.is_none());
        socket.read_exact(&mut byte).unwrap();
        assert_eq!(byte, [b'y']);
        assert!(!tcp_peer_alive(&socket));
    }
}
