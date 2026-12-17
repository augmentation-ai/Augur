// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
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
type Routes = [Option<SocketAddr>; 3];
const NAMES: [&str; 3] = ["gemma-4-26b", "gpt-oss-120b", "nemotron-3"];

fn address(raw: &str) -> Result<SocketAddr> {
    let addr: SocketAddr = if let Some((_, port)) = raw
        .split_once(':')
        .filter(|(name, _)| name.strip_suffix("host") == Some("local"))
    {
        (
            std::net::Ipv4Addr::from([127, 0, 0, 1]),
            port.parse::<u16>()?,
        )
            .into()
    } else {
        raw.parse()?
    };
    if matches!(addr,SocketAddr::V6(v) if v.scope_id()!=0) {
        return Err("scoped address".into());
    }
    if !match addr.ip() {
        IpAddr::V4(v) => v.is_loopback() || v.is_private(),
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
        _ => return Err("unidentified backend".into()),
    };
    let allowed: &[&str] = match slot {
        0 => &[
            "gemma4",
            "gemma-4-26b",
            "gemma4-26b",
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
        _ => &[],
    };
    if !allowed.iter().any(|s| s.eq_ignore_ascii_case(model)) {
        return Err("wrong model".into());
    }
    Ok(model.to_owned())
}

fn plan(query: &str, total: usize) -> [usize; 3] {
    let preferred = if total >= 32768 {
        2
    } else {
        let text = query[query.ceil_char_boundary(query.len().saturating_sub(4096))..]
            .to_ascii_lowercase();
        usize::from(text.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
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
        }))
    };
    let mut routes = [0, 1, 2];
    order_routes(&mut routes, |&i| (i == preferred, 3 - i as u8, 0));
    routes
}

struct Request {
    json: Json,
    query: String,
    total: usize,
    stream: bool,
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
        let preferred = match map.get("model") {
            None => None,
            Some(model) => match model.as_str().ok_or("model")? {
                "auto" | "augur" | "augur-liquid-core" | "liquid-core" => None,
                m => Some(
                    (0..3)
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

#[derive(Default)]
struct Stats {
    requests: AtomicU64,
    selected: [AtomicU64; 3],
    failovers: AtomicU64,
    aborts: AtomicU64,
    pages: AtomicU64,
    drafts: AtomicU64,
    route_us: AtomicU64,
    stitch_us: AtomicU64,
    probe_us: AtomicU64,
    active: AtomicU64,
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
        format!(
            r#"{{"requests":{n},"draft_hits":{d},"draft_hit_rate":{},"kv_pages":{},"cached_pages":{},"disk_hits":{},"filtered":{},"route_us":{},"stitch_us":{},"probe_us":{},"failovers":{},"aborts":{},"weights":{{"gemma-4-26b":{},"gpt-oss-120b":{},"nemotron-3":{}}}}}"#,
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
            s.selected[2].load(Relaxed)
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
        let mut routes = plan(&req.query, req.total);
        if let Some(preferred) = req.preferred {
            order_routes(&mut routes, |&i| (i == preferred, 3 - i as u8, 0));
        }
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
            if let Some(addr) = *addr {
                let tx = probes[slot].0.clone();
                thread::spawn(move || {
                    let _ = tx.send(http::probe(slot, addr, deadline));
                });
            }
        }
        for slot in routes {
            if cancel.load(std::sync::atomic::Ordering::Acquire) {
                return Ok(());
            }
            let Some(addr) = self.routes[slot] else {
                continue;
            };
            let Ok(Ok(model)) = probes[slot]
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
            if http::post(reader.get_ref(), addr, &req.encode(model)).is_err() {
                continue;
            }
            let Ok(h) = head(&mut reader) else { continue };
            let Ok(status) = h.status() else { continue };
            if matches!(status, 408 | 409 | 425 | 429 | 500..=599)
                || (req.stream && (status == 400 || status == 200 && h.mime != "text/event-stream"))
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
            if slot != routes[0] {
                stats.failovers.fetch_add(1, Relaxed);
            }
            stats.selected[slot].fetch_add(1, Relaxed);
            let mime = if req.stream {
                "text/event-stream"
            } else {
                "application/json"
            };
            write!(client,"HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nConnection: close\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nX-Augur-Weight-Selected: {}\r\nX-Augur-Kv-Pages: {}\r\nX-Augur-Route-Us: {route_us}\r\nX-Augur-Stitch-Us: {stitch_us}\r\nX-Augur-Draft-Tokens: {}\r\n",NAMES[slot],ctx.count,ctx.draft.len())?;
            return http::relay(&mut reader, &h, client);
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

// Publish the bound node with its final mode in one no-replace operation.
// Use a private sibling directory so even a permissive umask cannot expose it.
fn bind_socket(path: PathBuf) -> Result<UnixListener> {
    use std::{
        ffi::CString,
        fs,
        os::unix::{ffi::OsStrExt, fs::DirBuilderExt},
    };
    security::enforce_readonly_gate()?;
    security::validate_path_nofollow(&path)?;
    let parent = path.parent().ok_or("missing socket parent")?;
    if path.as_os_str().as_bytes().len() >= 108 || path.try_exists()? {
        return Err("invalid or occupied socket path".into());
    }
    let stage = parent.join(format!(".lc-{}", std::process::id()));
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
    result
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
    if let Some(listener) = unix {
        let r = router.clone();
        let run = move || -> Result<()> {
            for stream in listener.incoming() {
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
        "AUGUR_GEMMA4_URL",
        "AUGUR_GPT_OSS_URL",
        "AUGUR_NEMOTRON_URL",
    ]
    .map(|k| std::env::var(k).ok());
    let (mut dir, mut bind, mut socket) = (None, None, None);
    let mut flags = std::collections::BTreeSet::new();
    while let Some(key) = args.next() {
        if !flags.insert(key.clone()) {
            return Err("duplicate flag".into());
        }
        let value = args.next().ok_or("expected value")?;
        match key.as_str() {
            "--http-bind" if command == "serve" => bind = Some(address(&value)?),
            "--socket" if command == "serve" => socket = Some(PathBuf::from(value)),
            "--state-dir" => dir = Some(PathBuf::from(value)),
            "--gemma4-url" => urls[0] = Some(value),
            "--gpt-oss-url" => urls[1] = Some(value),
            "--nemotron-url" => urls[2] = Some(value),
            _ => return Err("unknown flag".into()),
        }
    }
    let mut routes = [None; 3];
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
