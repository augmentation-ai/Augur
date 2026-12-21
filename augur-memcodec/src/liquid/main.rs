// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

mod bench;
mod cache;
mod http;
mod json;

use augur_memcodec::{registry::order_routes, security};
use cache::Cache;
use http::{head, transfer, CHAT};
use json::{strict_json_parse as parse, JsonValue as Json};
use std::{
    io::{BufReader, Read, Write},
    net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream},
    os::unix::{
        fs::PermissionsExt,
        net::{UnixListener, UnixStream},
    },
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Routes = [Option<SocketAddr>; 4];
const NAMES: [&str; 4] = ["gemma-4-26b", "gpt-oss-120b", "nemotron-3", "gemma-4-e4b"];
pub const UNIFORM_O1_ACTIVE_BYTES_BUDGET: u64 = 33_554_432;

fn address(raw: &str) -> Result<SocketAddr> {
    let addr: SocketAddr = if let Some(port) = raw.strip_prefix("localhost:") {
        (std::net::Ipv4Addr::LOCALHOST, port.parse::<u16>()?).into()
    } else {
        raw.parse()?
    };
    if matches!(addr,SocketAddr::V6(v) if v.scope_id()!=0) {
        return Err("scoped address".into());
    }
    if !match addr.ip() {
        IpAddr::V4(v) => {
            v.is_loopback() || v.is_private() || matches!(v.octets(), [100, 64..=127, _, _])
        }
        IpAddr::V6(v) => v.is_loopback() || v.is_unique_local(),
    } {
        return Err("private address required".into());
    }
    Ok(addr)
}
fn endpoint(raw: &str) -> Result<SocketAddr> {
    let rest = raw
        .strip_prefix("http://")
        .ok_or("expected HTTP endpoint")?
        .trim_end_matches('/');
    let host = rest
        .strip_suffix(CHAT)
        .or_else(|| rest.strip_suffix("/v1"))
        .unwrap_or(rest);
    address(host)
}

fn identity(slot: usize, h: &Json) -> Result<String> {
    if h.field("model").is_some()
        && h.field("model_id").is_some()
        && h.field("model") != h.field("model_id")
    {
        return Err("conflicting identities".into());
    }
    if h.field("busy").is_some_and(|b| *b != Json::Bool(false))
        || ["ok", "ready", "healthy"]
            .iter()
            .any(|k| h.field(k).is_some_and(|v| *v != Json::Bool(true)))
        || h.field("status")
            .is_some_and(|s| !matches!(s.as_str(), Some("ok" | "ready" | "healthy" | "live")))
    {
        return Err("unavailable".into());
    }
    let runtime = h.text("runtime");
    let model = match h.field("model").or_else(|| h.field("model_id")) {
        Some(Json::Str(name)) => name,
        None if slot == 0 && runtime == Some("pure-rust-gemma4-moe-26b") => {
            "google/gemma-4-26B-A4B-it"
        }
        None if slot == 3
            && matches!(runtime, Some("pure-rust-gemma4-e4b" | "pure-rust-cpu-mmap")) =>
        {
            "google/gemma-4-e4b-it"
        }
        _ => return Err("unidentified backend".into()),
    };
    let allowed: &[&str] = match slot {
        0 => &[
            "gemma4",
            "gemma-4-26b",
            "gemma4-26b",
            "augur-gemma4-26b-a4b-pure-rust",
            "google/gemma-4-26b-a4b-it",
            "google/gemma-4-26b-a4b-it-qat",
        ],
        1 => &["gpt-oss-120b", "openai/gpt-oss-120b"],
        2 => &[
            "nemotron-3",
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
            "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
        ],
        3 => &[
            "gemma-4-e4b",
            "gemma4-e4b",
            "augur-gemma4-e4b",
            "google/gemma-4-e4b-it",
        ],
        _ => &[],
    };
    if !allowed.iter().any(|s| s.eq_ignore_ascii_case(model)) {
        return Err("wrong model".into());
    }
    Ok(model.to_owned())
}

const FAST_QUERY_MAX_BYTES: usize = 512;

fn plan_for_routes(
    query: &str,
    total: usize,
    has_tools: bool,
    fast_configured: bool,
) -> ([usize; 4], &'static str) {
    let (preferred, reason) = if total >= 32768 {
        (2usize, "long-context-pack")
    } else {
        let text = query[query.ceil_char_boundary(query.len().saturating_sub(4096))..]
            .to_ascii_lowercase();
        let is_reasoning_or_code = has_tools
            || text.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
                matches!(
                    w,
                    "deep"
                        | "reason"
                        | "reasoning"
                        | "analyze"
                        | "analyse"
                        | "architecture"
                        | "architect"
                        | "design"
                        | "coding"
                        | "code"
                        | "debug"
                        | "implement"
                        | "refactor"
                        | "algorithm"
                        | "rust"
                        | "programming"
                        | "prove"
                        | "proof"
                        | "python"
                        | "function"
                        | "sql"
                        | "derive"
                )
            });
        if is_reasoning_or_code {
            (1usize, "reasoning-code-pack")
        } else if fast_configured && query.len() <= FAST_QUERY_MAX_BYTES {
            (3usize, "fast-tier-pack")
        } else {
            (0usize, "general-pack")
        }
    };
    let mut routes = [0, 1, 2, 3];
    order_routes(&mut routes, |&i| (i == preferred, 4 - i as u8, 0));
    (routes, reason)
}

fn plan_with_reason(query: &str, total: usize, has_tools: bool) -> ([usize; 4], &'static str) {
    plan_for_routes(query, total, has_tools, false)
}

#[allow(dead_code)]
fn plan(query: &str, total: usize) -> [usize; 4] {
    plan_with_reason(query, total, false).0
}

struct Request {
    json: Json,
    query: String,
    total: usize,
    stream: bool,
    has_tools: bool,
    has_image: bool,
    preferred: Option<usize>,
}
impl Request {
    fn new(body: &[u8]) -> Result<Self> {
        let mut json = parse(body)?;
        let Json::Object(map) = &mut json else {
            return Err("object required".into());
        };
        let stream = match map.get("stream") {
            None => false,
            Some(Json::Bool(b)) => *b,
            _ => return Err("stream flag".into()),
        };
        let has_tools = map
            .get("tools")
            .and_then(Json::as_arr)
            .is_some_and(|a| !a.is_empty());
        let has_image = map
            .get("image_rgb")
            .is_some_and(|v| !matches!(v, Json::Null));
        let preferred = match map.get("model") {
            None => None,
            Some(model) => match model.as_str().ok_or("model")? {
                "auto" | "augur" | "augur-liquid-core" | "liquid-core" => None,
                m => Some(
                    (0..4)
                        .find(|&i| identity(i, &json_model(m)).is_ok())
                        .ok_or("unsupported model")?,
                ),
            },
        };
        let mut total = 0;
        let mut query = None;
        for msg in map
            .get("messages")
            .and_then(Json::as_arr)
            .ok_or("messages")?
        {
            let role = msg.text("role").ok_or("role")?;
            let content = msg.field("content").ok_or("content")?;
            let text = match content {
                Json::Str(s) => s.clone(),
                Json::Array(parts) => parts
                    .iter()
                    .filter_map(|p| p.text("text"))
                    .collect::<Vec<_>>()
                    .join("\n"),
                Json::Null if role == "assistant" => String::new(),
                _ => return Err("message content".into()),
            };
            total += text.len();
            if role == "user" {
                query = Some(text)
            }
        }
        Ok(Self {
            json,
            query: query.ok_or("no user message")?,
            total,
            stream,
            has_tools,
            has_image,
            preferred,
        })
    }
    fn encode(&mut self, model: String) -> String {
        let Json::Object(map) = &mut self.json else {
            unreachable!()
        };
        map.insert("model".into(), Json::Str(model));
        let mut body = String::new();
        self.json.encode(&mut body);
        body
    }
}
fn json_model(m: &str) -> Json {
    Json::Object([("model".into(), Json::Str(m.into()))].into())
}

trait Client: Read + Write + Send + Sized {
    fn duplicate(&self) -> std::io::Result<Self>;
    fn stop_read(&self) -> std::io::Result<()>;
    fn timeouts(&self, t: Option<Duration>) -> std::io::Result<()>;
}
macro_rules! client {
    ($kind:ty) => {
        impl Client for $kind {
            fn duplicate(&self) -> std::io::Result<Self> {
                self.try_clone()
            }
            fn stop_read(&self) -> std::io::Result<()> {
                self.shutdown(Shutdown::Read)
            }
            fn timeouts(&self, t: Option<Duration>) -> std::io::Result<()> {
                self.set_write_timeout(Some(Duration::from_secs(10)))?;
                self.set_read_timeout(t)
            }
        }
    };
}
client!(TcpStream);
client!(UnixStream);

struct Stats {
    requests: AtomicU64,
    selected: [AtomicU64; 4],
    failovers: AtomicU64,
    aborts: AtomicU64,
    pages: AtomicU64,
    drafts: AtomicU64,
    route_us: AtomicU64,
    stitch_us: AtomicU64,
    probe_us: AtomicU64,
    active: AtomicU64,
    active_bytes_per_token: AtomicU64,
    o1_parity_ok: AtomicBool,
    last_tok_s_milli: AtomicU64,
    last_route_slot: AtomicU64,
}
impl Default for Stats {
    fn default() -> Self {
        Self {
            requests: AtomicU64::new(0),
            selected: Default::default(),
            failovers: AtomicU64::new(0),
            aborts: AtomicU64::new(0),
            pages: AtomicU64::new(0),
            drafts: AtomicU64::new(0),
            route_us: AtomicU64::new(0),
            stitch_us: AtomicU64::new(0),
            probe_us: AtomicU64::new(0),
            active: AtomicU64::new(0),
            active_bytes_per_token: AtomicU64::new(0),
            o1_parity_ok: AtomicBool::new(false),
            last_tok_s_milli: AtomicU64::new(0),
            last_route_slot: AtomicU64::new(u64::MAX),
        }
    }
}
struct Router {
    routes: Routes,
    cache: Cache,
    stats: Stats,
}
fn micros(t: Instant) -> u64 {
    t.elapsed().as_micros() as u64
}
impl Router {
    fn new(routes: Routes, cache: Cache) -> Self {
        Self {
            routes,
            cache,
            stats: Stats::default(),
        }
    }
    fn report(&self) -> String {
        let s = &self.stats;
        let n = s.requests.load(Relaxed);
        let d = s.drafts.load(Relaxed);
        let fast_configured = self.routes[3].is_some();
        let active_bytes = s.active_bytes_per_token.load(Relaxed);
        let active_bytes_json = if active_bytes == 0 {
            "null".to_owned()
        } else {
            active_bytes.to_string()
        };
        let o1_ok = s.o1_parity_ok.load(Relaxed);
        let tok_s = s.last_tok_s_milli.load(Relaxed) as f64 / 1000.0;
        let last_slot = s.last_route_slot.load(Relaxed) as usize;
        let route_name = NAMES.get(last_slot).copied().unwrap_or("none");
        format!(
            r#"{{"requests":{n},"draft_hits":{d},"draft_hit_rate":{},"kv_pages":{},"cached_pages":{},"disk_hits":{},"filtered":{},"route_us":{},"stitch_us":{},"probe_us":{},"failovers":{},"aborts":{},"uniform_o1_liquid_state":{o1_ok},"active_bytes_per_token":{active_bytes_json},"route":"{route_name}","tok_s":{tok_s:.3},"fast_tier_configured":{fast_configured},"weights":{{"gemma-4-26b":{},"gpt-oss-120b":{},"nemotron-3":{},"gemma-4-e4b":{}}}}}"#,
            d as f64 / n.max(1) as f64,
            s.pages.load(Relaxed),
            self.cache.len(),
            self.cache.hits,
            self.cache.stripped,
            s.route_us.load(Relaxed),
            s.stitch_us.load(Relaxed),
            s.probe_us.load(Relaxed),
            s.failovers.load(Relaxed),
            s.aborts.load(Relaxed),
            s.selected[0].load(Relaxed),
            s.selected[1].load(Relaxed),
            s.selected[2].load(Relaxed),
            s.selected[3].load(Relaxed)
        )
    }
    fn handle(&self, mut client: impl Client) -> Result<()> {
        client.timeouts(Some(Duration::from_secs(10)))?;
        let mut reader = BufReader::new(&mut client);
        let bad = r#"{"error":{"message":"invalid request"}}"#;
        let Ok(h) = head(&mut reader) else {
            return http::reply(&mut client, "400 Bad Request", bad);
        };
        let parts: Vec<_> = h.line.split(' ').collect();
        match parts.as_slice() {
            ["GET", "/health", "HTTP/1.1" | "HTTP/1.0"] => {
                return http::reply(&mut client, "200 OK", r#"{"status":"ok"}"#)
            }
            ["GET", "/v1/liquid-core/stats", "HTTP/1.1" | "HTTP/1.0"] => {
                return http::reply(&mut client, "200 OK", &self.report())
            }
            ["POST", CHAT, "HTTP/1.1" | "HTTP/1.0"] if h.size.is_some() || h.chunked => (),
            _ => return http::reply(&mut client, "404 Not Found", bad),
        }
        let mut body = Vec::new();
        if h.size.is_some_and(|n| n > 1 << 20)
            || transfer(&mut reader, &h, &mut body, 1 << 20).is_err()
        {
            return http::reply(&mut client, "400 Bad Request", bad);
        }
        let Ok(mut req) = Request::new(&body) else {
            return http::reply(&mut client, "400 Bad Request", bad);
        };
        client.timeouts(None)?;
        let mut monitor = client.duplicate()?;
        let cancelled = AtomicBool::new(false);
        let upstream = std::sync::Mutex::new(None::<TcpStream>);
        // A blocking read wakes on FIN/RST even during upstream prefill.
        // Each connection carries only one request. No HTTP pipelining.
        let done = AtomicBool::new(false);

        thread::scope(|watch| {
            watch.spawn(|| {
                while !done.load(Relaxed) {
                    match monitor.read(&mut [0; 1024]) {
                        Ok(0) => break,
                        Ok(_) => continue,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
                if !done.load(Relaxed) {
                    cancelled.store(true, std::sync::atomic::Ordering::Release);
                    if let Some(s) = upstream.lock().unwrap().as_ref() {
                        let _ = s.shutdown(Shutdown::Both);
                    }
                    self.stats.aborts.fetch_add(1, Relaxed);
                }
            });
            let result = self.route(&mut client, &mut req, &cancelled, &upstream);
            done.store(true, Relaxed);
            let _ = client.stop_read();
            result
        })
    }

    fn route(
        &self,
        client: &mut impl Write,
        req: &mut Request,
        cancel: &AtomicBool,
        up: &std::sync::Mutex<Option<TcpStream>>,
    ) -> Result<()> {
        let stats = &self.stats;
        stats.requests.fetch_add(1, Relaxed);
        let now = Instant::now();
        if req.has_image && req.preferred.is_some_and(|p| p != 0) {
            return http::reply(
                client,
                "400 Bad Request",
                r#"{"error":{"message":"requested model does not support image_rgb"}}"#,
            );
        }
        let (mut routes, mut route_reason) = if req.has_image {
            ([0, 1, 2, 3], "visual-pack")
        } else {
            plan_for_routes(
                &req.query,
                req.total,
                req.has_tools,
                self.routes[3].is_some(),
            )
        };
        if let Some(preferred) = req.preferred {
            order_routes(&mut routes, |&i| (i == preferred, 4 - i as u8, 0));
            route_reason = "explicit-model";
        }
        let route_plan = if req.has_image {
            NAMES[0].to_owned()
        } else {
            format!(
                "{},{},{},{}",
                NAMES[routes[0]], NAMES[routes[1]], NAMES[routes[2]], NAMES[routes[3]]
            )
        };
        let route_us = micros(now);
        stats.route_us.store(route_us, Relaxed);
        let now = Instant::now();
        let ctx = self.cache.stitch(&req.query)?;
        let stitch_us = micros(now);
        stats.stitch_us.store(stitch_us, Relaxed);
        stats.pages.store(ctx.count as u64, Relaxed);
        if !ctx.draft.is_empty() {
            stats.drafts.fetch_add(1, Relaxed);
        }
        let now = Instant::now();
        let deadline = now + http::PROBE;
        let probes = self.routes.map(|_| std::sync::mpsc::channel());
        for (slot, addr) in self.routes.iter().enumerate() {
            if req.has_image && slot != 0 {
                continue;
            }
            if let Some(addr) = *addr {
                let tx = probes[slot].0.clone();
                thread::spawn(move || {
                    let _ = tx.send(http::probe(slot, addr, deadline));
                });
            }
        }
        for slot in routes {
            if req.has_image && slot != 0 {
                continue;
            }
            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                return Ok(());
            }
            let Some(addr) = self.routes[slot] else {
                continue;
            };
            let Ok(Ok(probe_info)) = probes[slot]
                .1
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            else {
                continue;
            };
            stats.probe_us.store(micros(now), Relaxed);
            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                return Ok(());
            }
            let Ok(s) = http::connect(addr) else { continue };
            {
                let mut current = up.lock().unwrap();
                if cancel.load(std::sync::atomic::Ordering::Acquire) {
                    return Ok(());
                }
                *current = Some(s.try_clone()?);
            }
            let mut reader = BufReader::new(s);
            let relay_start = Instant::now();
            if http::post(reader.get_ref(), addr, &req.encode(probe_info.model)).is_err() {
                continue;
            }
            let Ok(h) = head(&mut reader) else { continue };
            let Ok(status) = h.status() else { continue };
            if matches!(status, 408 | 409 | 425 | 429 | 500..=599)
                || (req.stream && (status == 400 || status == 200 && h.mime != "text/event-stream"))
                || (req.has_image
                    && req.stream
                    && status == 200
                    && !h
                        .image_ack
                        .as_deref()
                        .is_some_and(|v| v.eq_ignore_ascii_case("processed")))
            {
                continue;
            }
            if status != 200 {
                return http::reply(
                    client,
                    "400 Bad Request",
                    r#"{"error":{"message":"backend rejected request"}}"#,
                );
            }
            let failover = slot != routes[0];
            if failover {
                stats.failovers.fetch_add(1, Relaxed);
            }
            stats.selected[slot].fetch_add(1, Relaxed);
            let measured_bytes = probe_info.active_bytes_per_token;
            let o1_parity = measured_bytes.is_some_and(|b| b <= UNIFORM_O1_ACTIVE_BYTES_BUDGET);
            stats
                .active_bytes_per_token
                .store(measured_bytes.unwrap_or(0), Relaxed);
            stats.o1_parity_ok.store(o1_parity, Relaxed);
            stats.last_route_slot.store(slot as u64, Relaxed);
            let active_hdr = measured_bytes.map_or_else(|| "unknown".to_owned(), |b| b.to_string());
            let mime = if req.stream {
                "text/event-stream"
            } else {
                "application/json"
            };
            let image_hdr = h
                .image_ack
                .as_deref()
                .map_or_else(String::new, |ack| format!("X-Augur-Image: {ack}\r\n"));
            write!(client,"HTTP/1.1 200 OK\r\n{image_hdr}Content-Type: {mime}\r\nConnection: close\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nX-Augur-Weight-Selected: {}\r\nX-Augur-Route-Plan: {route_plan}\r\nX-Augur-Route-Reason: {route_reason}\r\nX-Augur-Failover: {failover}\r\nX-Augur-Active-Bytes-Per-Token: {active_hdr}\r\nX-Augur-O1-Parity: {o1_parity}\r\nX-Augur-Kv-Pages: {}\r\nX-Augur-Route-Us: {route_us}\r\nX-Augur-Stitch-Us: {stitch_us}\r\nX-Augur-Draft-Tokens: {}\r\n",NAMES[slot],ctx.count,ctx.draft.len())?;
            let res = http::relay(&mut reader, &h, client);
            if res.is_ok() {
                let elapsed_us = relay_start.elapsed().as_micros().max(1) as u64;
                let tok_s_milli = probe_info
                    .tok_s_milli
                    .unwrap_or_else(|| (1_000_000_000 / elapsed_us).max(1));
                stats.last_tok_s_milli.store(tok_s_milli, Relaxed);
            }
            return res;
        }
        if cancel.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        http::reply(
            client,
            "503 Service Unavailable",
            r#"{"error":{"message":"no compatible backend"}}"#,
        )
    }
    fn dispatch(self: &Arc<Self>, client: impl Client + 'static) {
        if self.stats.active.fetch_add(1, Relaxed) >= 32 {
            self.stats.active.fetch_sub(1, Relaxed);
            return;
        }
        let router = self.clone();
        thread::spawn(move || {
            let _ = router.handle(client);
            router.stats.active.fetch_sub(1, Relaxed);
        });
    }
}

struct BoundUnix {
    listener: UnixListener,
    _lock: std::fs::File,
}

static STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

// Nonblocking AF_UNIX liveness probe: returns true ONLY when the kernel
// explicitly confirms no process is listening (ECONNREFUSED / ENOENT).
// A busy listener with a saturated backlog returns EAGAIN/EWOULDBLOCK
// immediately and is treated as occupied without hanging.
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

// Publish the bound node with its final mode in one no-replace operation.
// Hold an exclusive non-blocking sibling lock so duplicate starts preserve any live listener
// while stale sockets left by a crashed process recover cleanly.
fn bind_socket(path: PathBuf) -> Result<BoundUnix> {
    use std::{
        ffi::CString,
        fs::{self, OpenOptions},
        io::ErrorKind,
        os::{
            fd::AsRawFd,
            unix::{
                ffi::OsStrExt,
                fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt},
            },
        },
    };
    #[cfg(target_arch = "aarch64")]
    const O_NOFOLLOW_FLAG: i32 = 0o100_000;
    #[cfg(not(target_arch = "aarch64"))]
    const O_NOFOLLOW_FLAG: i32 = 0o400_000;
    const LOCK_EX_NB: i32 = 2 | 4;
    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
        fn geteuid() -> u32;
    }

    security::enforce_readonly_gate()?;
    security::validate_path_nofollow(&path)?;
    let raw = path.as_os_str().as_bytes();
    if raw.is_empty() || raw.len() >= 108 || raw.ends_with(b"/") {
        return Err("invalid or occupied socket path".into());
    }
    let parent = path.parent().ok_or("missing socket parent")?;
    let parent = if parent.as_os_str().is_empty() {
        std::path::Path::new(".")
    } else {
        parent
    };
    let fname = path.file_name().ok_or("invalid or occupied socket path")?;
    if !fs::symlink_metadata(parent)?.is_dir() {
        return Err("missing socket parent".into());
    }
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Ok(meta) if meta.file_type().is_socket() => {}
        _ => return Err("invalid or occupied socket path".into()),
    }
    let mut lock_name = fname.to_os_string();
    lock_name.push(".lock");
    let lock_path = parent.join(lock_name);
    security::validate_path_nofollow(&lock_path)?;
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&lock_path)?;
    let lock_meta = lock_file.metadata()?;
    // SAFETY: geteuid has no preconditions and always succeeds.
    let euid = unsafe { geteuid() };
    if !lock_meta.is_file()
        || lock_meta.nlink() != 1
        || lock_meta.uid() != euid
        || (lock_meta.mode() & 0o077) != 0
    {
        return Err("invalid or occupied socket path".into());
    }
    // SAFETY: lock_file owns a valid open descriptor for the duration of the syscall.
    if unsafe { flock(lock_file.as_raw_fd(), LOCK_EX_NB) } != 0 {
        return Err("invalid or occupied socket path".into());
    }
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Ok(meta) if meta.file_type().is_socket() && is_confirmed_stale_unix_socket(&path) => {
            fs::remove_file(&path)?;
        }
        _ => return Err("invalid or occupied socket path".into()),
    }
    let stage = parent.join(format!(
        ".lc-{}-{}",
        std::process::id(),
        STAGE_SEQ.fetch_add(1, Relaxed)
    ));
    fs::DirBuilder::new().mode(0o700).create(&stage)?;
    let temp = stage.join("s");
    let result = (|| -> Result<UnixListener> {
        let listener = UnixListener::bind(&temp)?;
        fs::set_permissions(&temp, fs::Permissions::from_mode(0o600))?;
        let source = CString::new(temp.as_os_str().as_bytes())?;
        let target = CString::new(path.as_os_str().as_bytes())?;
        const AT_FDCWD: i32 = -100;
        const RENAME_NOREPLACE: u32 = 1;
        extern "C" {
            fn renameat2(
                oldfd: i32,
                old: *const std::ffi::c_char,
                newfd: i32,
                new: *const std::ffi::c_char,
                flags: u32,
            ) -> i32;
        }
        // SAFETY: both owned NUL-terminated paths remain live across the syscall.
        if unsafe {
            renameat2(
                AT_FDCWD,
                source.as_ptr(),
                AT_FDCWD,
                target.as_ptr(),
                RENAME_NOREPLACE,
            )
        } != 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(listener)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    let _ = fs::remove_dir(stage);
    Ok(BoundUnix {
        listener: result?,
        _lock: lock_file,
    })
}

fn serve(
    routes: Routes,
    dir: Option<PathBuf>,
    bind: Option<SocketAddr>,
    socket: Option<PathBuf>,
) -> Result<()> {
    let tcp = bind.map(TcpListener::bind).transpose()?;
    let unix = socket.map(bind_socket).transpose()?;
    let router = Arc::new(Router::new(routes, Cache::load(dir.as_deref())?));
    if let Some(bound) = unix {
        let r = router.clone();
        let run = move || -> Result<()> {
            let _lock = bound._lock;
            for stream in bound.listener.incoming() {
                r.dispatch(stream?)
            }
            Ok(())
        };
        if tcp.is_none() {
            return run();
        }
        thread::spawn(run);
    }
    if let Some(listener) = tcp {
        eprintln!("listening {}", listener.local_addr()?);
        for stream in listener.incoming() {
            let s = stream?;
            s.set_nodelay(true)?;
            router.dispatch(s);
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().ok_or("expected serve, selftest or bench")?;
    if command == "selftest" && args.next().is_none() {
        return bench::selftest();
    }
    if !matches!(command.as_str(), "serve" | "bench") {
        return Err("unknown command".into());
    }
    let mut urls = [
        std::env::var("AUGUR_GEMMA4_URL").ok(),
        std::env::var("AUGUR_GPT_OSS_URL").ok(),
        std::env::var("AUGUR_NEMOTRON_URL").ok(),
        std::env::var("AUGUR_FAST_URL")
            .ok()
            .or_else(|| std::env::var("AUGUR_E4B_URL").ok()),
    ];
    let (mut dir, mut bind, mut socket) = (None, None, None);
    let mut flags = std::collections::BTreeSet::new();
    while let Some(key) = args.next() {
        let canonical = if key == "--e4b-url" { "--fast-url" } else { key.as_str() };
        if !flags.insert(canonical.to_owned()) {
            return Err("duplicate flag".into());
        }
        let value = args.next().ok_or("expected value")?;
        match canonical {
            "--http-bind" if command == "serve" => bind = Some(address(&value)?),
            "--socket" if command == "serve" => socket = Some(PathBuf::from(value)),
            "--state-dir" => dir = Some(PathBuf::from(value)),
            "--gemma4-url" => urls[0] = Some(value),
            "--gpt-oss-url" => urls[1] = Some(value),
            "--nemotron-url" => urls[2] = Some(value),
            "--fast-url" => urls[3] = Some(value),
            _ => return Err("unknown flag".into()),
        }
    }
    let mut routes = [None; 4];
    for (slot, url) in urls.iter().enumerate() {
        routes[slot] = url.as_deref().map(endpoint).transpose()?
    }
    if command == "bench" {
        return bench::run(routes, dir.as_deref());
    }
    if bind.is_none() && socket.is_none() {
        return Err("listener required".into());
    }
    serve(routes, dir, bind, socket)
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(
            e.downcast_ref::<security::MemCodecError>()
                .map_or(65, |e| e.exit_code),
        )
    }
}

#[cfg(test)]
mod tests;
