// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! Private-only HTTP server (loopback / private RFC 1918 interface) and
//! atomic 0600 MOVED_TO Unix socket daemon (/proc/self/fd/<dirfd>/s bind).

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::json::{strict_json_parse, JsonValue};
use crate::model::{context_error, NemotronModel, PackIndex, SimpleTokenizer};
use crate::nvfp4::{default_threads, MAX_THREADS};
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

struct Chat {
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
    Ok(Chat {
        ids,
        output,
        stream,
    })
}

pub fn handle_chat_request_with_model(
    body: &[u8],
    loaded_model: &str,
    model: &mut NemotronModel,
    tokenizer: &SimpleTokenizer,
) -> (u16, String) {
    json_request(
        body,
        loaded_model,
        model,
        &PackIndex::new(tokenizer),
        default_threads(),
    )
}

fn json_request(
    body: &[u8],
    loaded_model: &str,
    model: &mut NemotronModel,
    index: &PackIndex<'_>,
    threads: usize,
) -> (u16, String) {
    match prepare_chat(body, loaded_model, index, model.cfg.max_position_embeddings) {
        Ok(chat) => json_reply(chat, loaded_model, model, index.tokenizer, threads),
        Err(e) => (400, format_json_error(e.code, &e.message)),
    }
}

fn json_reply(
    chat: Chat,
    loaded_model: &str,
    model: &mut NemotronModel,
    tokenizer: &SimpleTokenizer,
    threads: usize,
) -> (u16, String) {
    let mut state = model.new_state();
    let content = match model.generate_ids(
        &chat.ids,
        tokenizer,
        chat.output,
        threads,
        &mut state,
        |_, _| Ok(()),
    ) {
        Ok(t) => t,
        Err(e) => return (500, format_json_error(e.code, &e.message)),
    };
    let resp = format!(
        r#"{{"id":"nemotron-chat-1","object":"chat.completion","model":{},"choices":[{{"index":0,"message":{{"role":"assistant","content":{}}},"finish_reason":"length"}}]}}"#,
        json_escape_str(loaded_model),
        json_escape_str(&content)
    );
    (200, resp)
}

fn handle_http_chat_sse(
    stream: &mut TcpStream,
    chat: Chat,
    loaded_model: &str,
    model: &mut NemotronModel,
    tokenizer: &SimpleTokenizer,
    threads: usize,
) {
    let sse_head = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n",
        "Cache-Control: no-cache\r\n",
        "Connection: close\r\n",
        "\r\n"
    );
    if stream.write_all(sse_head.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }

    let mut state = model.new_state();
    let mut chunk_idx = 0usize;
    let res = model.generate_ids(
        &chat.ids,
        tokenizer,
        chat.output,
        threads,
        &mut state,
        |_tok_id, piece| {
            let delta = if chunk_idx == 0 {
                format!(
                    "{{\"role\":\"assistant\",\"content\":{}}}",
                    json_escape_str(piece)
                )
            } else {
                format!("{{\"content\":{}}}", json_escape_str(piece))
            };
            chunk_idx += 1;
            let line = format!(
                "data: {{\"id\":\"nemotron-chat-1\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null}}]}}\n\n",
                json_escape_str(loaded_model),
                delta
            );
            if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                return Err(());
            }
            Ok(())
        },
    );
    match res {
        Ok(_) => {
            let done_line = format!(
                "data: {{\"id\":\"nemotron-chat-1\",\"object\":\"chat.completion.chunk\",\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"length\"}}]}}\n\ndata: [DONE]\n\n",
                json_escape_str(loaded_model)
            );
            let _ = stream.write_all(done_line.as_bytes());
            let _ = stream.flush();
        }
        Err(e) => {
            if e.code != "stream_aborted" {
                let err_line = format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    format_json_error(e.code, &e.message)
                );
                let _ = stream.write_all(err_line.as_bytes());
                let _ = stream.flush();
            }
        }
    }
}

fn handle_http_client(
    mut stream: TcpStream,
    loaded_model: &str,
    model: &mut NemotronModel,
    index: &PackIndex<'_>,
    threads: usize,
) {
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
        let body = format!(
            r#"{{"status":"ok","model":{},"threads":{threads}}}"#,
            json_escape_str(loaded_model)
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
        let chat = match prepare_chat(
            &body,
            loaded_model,
            index,
            model.cfg.max_position_embeddings,
        ) {
            Ok(chat) => chat,
            Err(e) => {
                http_json_error(&mut stream, "400 Bad Request", e.code, &e.message);
                return;
            }
        };
        if chat.stream {
            handle_http_chat_sse(
                &mut stream,
                chat,
                loaded_model,
                model,
                index.tokenizer,
                threads,
            );
            return;
        }
        let (code, resp_body) = json_reply(chat, loaded_model, model, index.tokenizer, threads);
        let status_txt = match code {
            200 => "200 OK",
            500 => "500 Internal Server Error",
            _ => "400 Bad Request",
        };
        let resp = format!(
            "HTTP/1.1 {status_txt}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            resp_body.len(),
            resp_body
        );
        let _ = stream.write_all(resp.as_bytes());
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
    let index = PackIndex::new(&tokenizer);
    let listener = TcpListener::bind(addr)
        .map_err(|e| InferError::io("http_bind_failed", format!("{addr}: {e}")))?;
    for (handled, s) in listener.incoming().flatten().enumerate() {
        handle_http_client(s, loaded_model, &mut model, &index, threads);
        if max_requests.is_some_and(|m| handled + 1 >= m) {
            break;
        }
    }
    Ok(())
}

pub struct UnixSocketGuard {
    sock_path: PathBuf,
    dev: u64,
    ino: u64,
    _lock_guard: FlockGuard, // lock file is NEVER unlinked in drop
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
    let lock_guard = acquire_flock_nonblocking_preserve(&lock_path)?;

    // Refuse overwriting a non-socket file or a live listening socket
    match fs::symlink_metadata(&abs_sock) {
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
            if UnixStream::connect(&abs_sock).is_ok() {
                return Err(InferError::policy(
                    "socket_already_live",
                    format!("live socket already listening at {}", abs_sock.display()),
                ));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(InferError::io("socket_stat_failed", e.to_string())),
    }

    const O_DIRECTORY_FLAG: i32 = 0o200_000;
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
    if let Err(e) = fs::rename(&staged_sock, &abs_sock) {
        drop(listener);
        let _ = fs::remove_file(&staged_sock);
        let _ = fs::remove_dir(&stage_dir);
        return Err(InferError::io("unix_rename_failed", e.to_string()));
    }
    let _ = fs::remove_dir(&stage_dir);

    let meta = fs::symlink_metadata(&abs_sock)
        .map_err(|e| InferError::io("unix_stat_failed", e.to_string()))?;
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
    enforce_readonly_gate()?;
    validate_nvidia_nemotron_provenance(
        loaded_model,
        expected_license_for_nemotron_origin(loaded_model),
    )?;
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(InferError::usage("invalid --threads"));
    }
    let (mut model, tokenizer) = NemotronModel::load_verified_pack(pack_dir, loaded_model)?;
    let index = PackIndex::new(&tokenizer);
    let (listener, _guard) = bind_atomic_0600_unix_socket(sock_path)?;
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
        let resp = match read_res {
            Ok(_) if line.len() > MAX_REQUEST_BYTES => {
                format_json_error("payload_too_large", "Unix socket request exceeds 1 MiB")
            }
            Ok(_) => {
                let (_code, r) =
                    json_request(line.as_bytes(), loaded_model, &mut model, &index, threads);
                r
            }
            Err(e) => format_json_error("io_error", &e.to_string()),
        };
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.write_all(b"\n");
        if max_requests.is_some_and(|m| count + 1 >= m) {
            break;
        }
    }
    Ok(())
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
}
