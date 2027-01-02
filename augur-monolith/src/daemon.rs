// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#[path = "progression.rs"]
pub mod progression;

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::live_spine::{
    resolve_configured_spine_dir, run_spine_learning_cycle, verify_pass1b_bundle, SpineCycleConfig,
    VerifiedSpineBundle,
};
use crate::outreach::{
    evaluate_and_dispatch_locked, resolve_delivery_from_env, strict_live_gate_open,
    validate_thread_id, ConsoleOutreachDispatcher, DispatchResult, DispatchStatus,
    OutreachPolicy, OutreachPriority, OutreachSignal, DEFAULT_OUTREACH_THREAD,
};
use crate::security::{
    assert_isolated_store_path, atomic_write_0600, ensure_isolated_dir, is_readonly_gated,
    now_unix_s, read_regular_nofollow, require_writable_gate, strict_json_parse, JsonValue,
    SovereignFileLock,
};
use crate::worker::{WorkerConfig, WorkerServer};
use crate::{MonolithError, Result};

#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub state_dir: PathBuf,
    pub idle_tick_ms: u64,
    pub allow_paid_api: bool, // always stays false on background loop
}

#[derive(Default)]
struct ThreadEpoch {
    generation: AtomicU64,
    // Linearize admission with short plan writes, never with inference.
    commit: Mutex<()>,
}

pub struct DaemonCoordinator {
    turns: Mutex<std::collections::BTreeMap<String, std::sync::Weak<ThreadEpoch>>>,
    agent: Object,
    started: Instant,
    wake_flag: AtomicBool,
    last_turn: AtomicU64,
    delay_ms: AtomicU64,
    active: AtomicU64,
    public_pulse: Mutex<PublicPulse>,
    background_thinking: AtomicBool,
    idle_think_count: AtomicU64,
    ticks_completed: AtomicU64,
    preemptions: AtomicU64,
    neuron_refresh_runs: AtomicU64,
    neuron_refresh_last_ts: AtomicU64,
    neuron_refresh_last_status: Mutex<&'static str>,
    running: AtomicBool,
    cvar_lock: Mutex<()>,
    cvar: Condvar,
}

impl DaemonCoordinator {
    pub fn new() -> Arc<Self> {
        Self::with_agent(Object::new())
    }

    fn with_agent(agent: Object) -> Arc<Self> {
        let initial_refresh_status = if crate::neuron_refresh::is_enabled_from_env() {
            "pending"
        } else {
            "disabled"
        };
        Arc::new(Self {
            turns: Mutex::default(),
            agent,
            started: Instant::now(),
            wake_flag: AtomicBool::new(false),
            last_turn: AtomicU64::new(0),
            delay_ms: AtomicU64::new(0),
            active: AtomicU64::new(0),
            public_pulse: Mutex::default(),
            background_thinking: AtomicBool::new(false),
            idle_think_count: AtomicU64::new(0),
            ticks_completed: AtomicU64::new(0),
            preemptions: AtomicU64::new(0),
            neuron_refresh_runs: AtomicU64::new(0),
            neuron_refresh_last_ts: AtomicU64::new(0),
            neuron_refresh_last_status: Mutex::new(initial_refresh_status),
            running: AtomicBool::new(true),
            cvar_lock: Mutex::new(()),
            cvar: Condvar::new(),
        })
    }

    fn record_neuron_refresh(&self, outcome: &crate::neuron_refresh::RefreshOutcome) {
        if matches!(
            outcome.status,
            crate::neuron_refresh::RefreshStatus::Ok
                | crate::neuron_refresh::RefreshStatus::Error
                | crate::neuron_refresh::RefreshStatus::ReadonlyGated
        ) {
            self.neuron_refresh_runs.fetch_add(1, Ordering::AcqRel);
            self.neuron_refresh_last_ts
                .store(outcome.ts_unix, Ordering::Release);
            *self
                .neuron_refresh_last_status
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = outcome.status.as_str();
        }
    }

    fn neuron_refresh_snapshot(&self) -> (u64, &'static str, u64) {
        let runs = self.neuron_refresh_runs.load(Ordering::Acquire);
        let status = *self
            .neuron_refresh_last_status
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ts = self.neuron_refresh_last_ts.load(Ordering::Acquire);
        (runs, status, ts)
    }

    fn begin_turn(&self, thread: &str) -> (Arc<ThreadEpoch>, u64) {
        let epoch = {
            let mut turns = self.turns.lock().unwrap_or_else(|e| e.into_inner());
            turns.retain(|_, slot| slot.strong_count() > 0);
            let slot = turns.entry(thread.to_owned()).or_default();
            slot.upgrade().unwrap_or_else(|| {
                let epoch = Arc::new(ThreadEpoch::default());
                *slot = Arc::downgrade(&epoch);
                epoch
            })
        };
        let guard = epoch.commit.lock().unwrap_or_else(|e| e.into_inner());
        let generation = epoch.generation.fetch_add(1, Ordering::AcqRel) + 1;
        drop(guard);
        (epoch, generation)
    }

    fn idle(&self) -> bool {
        self.running.load(Ordering::Acquire)
            && self.active.load(Ordering::Acquire) == 0
            && !self.wake_flag.load(Ordering::Acquire)
    }

    pub fn request_interactive_wake(&self) {
        self.preempt(Instant::now());
    }

    fn preempt(&self, start: Instant) {
        let _guard = self.cvar_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wake_flag.store(true, Ordering::SeqCst);
        self.preemptions.fetch_add(1, Ordering::Relaxed);
        self.delay_ms
            .store(start.elapsed().as_millis() as u64, Ordering::Release);
        self.cvar.notify_all();
    }

    pub fn stop(&self) {
        let _guard = self.cvar_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.running.store(false, Ordering::SeqCst);
        self.cvar.notify_all();
    }

    pub fn wait_or_preempt(&self, max_wait: Duration) -> (bool, Duration) {
        let start = Instant::now();
        let guard = match self.cvar_lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if self.wake_flag.swap(false, Ordering::SeqCst) {
            return (true, start.elapsed());
        }
        let (_g, _) = match self.cvar.wait_timeout_while(guard, max_wait, |_| {
            self.running.load(Ordering::SeqCst) && !self.wake_flag.load(Ordering::SeqCst)
        }) {
            Ok(res) => res,
            Err(p) => p.into_inner(),
        };
        let woken = self.wake_flag.swap(false, Ordering::SeqCst);
        (woken, start.elapsed())
    }

    pub fn stats(&self) -> (u64, u64) {
        (
            self.ticks_completed.load(Ordering::Relaxed),
            self.preemptions.load(Ordering::Relaxed),
        )
    }
}

fn verify_peer_cred_uid(stream: &UnixStream) -> Result<()> {
    use std::os::fd::AsRawFd;
    #[repr(C)]
    struct Ucred {
        pid: i32,
        uid: u32,
        gid: u32,
    }
    const SOL_SOCKET_VAL: i32 = 1;
    const SO_PEERCRED_VAL: i32 = 17;
    extern "C" {
        fn getsockopt(
            fd: i32,
            level: i32,
            optname: i32,
            optval: *mut i32,
            optlen: *mut u32,
        ) -> i32;
        fn geteuid() -> u32;
    }
    let mut cred = Ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = std::mem::size_of::<Ucred>() as u32;
    // SAFETY: `cred` and `len` are valid initialized stack values matching `socklen_t`.
    let rc = unsafe {
        getsockopt(
            stream.as_raw_fd(),
            SOL_SOCKET_VAL,
            SO_PEERCRED_VAL,
            (&mut cred as *mut Ucred).cast::<i32>(),
            &mut len,
        )
    };
    if rc != 0 || len as usize != std::mem::size_of::<Ucred>() {
        return Err(MonolithError::isolation_blocked(
            "daemon.sock peer credentials unavailable",
        ));
    }
    let my_uid = unsafe { geteuid() };
    if cred.uid != my_uid {
        return Err(MonolithError::isolation_blocked(format!(
            "daemon.sock peer UID mismatch: expected {my_uid}, got {}",
            cred.uid
        )));
    }
    Ok(())
}

/// Bind a Unix domain socket atomically inside a private `0700` staging directory,
/// apply `0600` permissions before publishing, and rename into place.
/// Uses `/proc/self/fd/<dir_fd>/s` so long parent paths never exceed `SUN_LEN`.
fn bind_unix_socket_0600(sock_path: &Path) -> Result<UnixListener> {
    use std::os::fd::AsRawFd;
    #[cfg(target_os = "macos")]
    const O_DIRECTORY_FLAG: i32 = 0x10_0000;
    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
    const O_DIRECTORY_FLAG: i32 = 0o40_000;
    #[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
    const O_DIRECTORY_FLAG: i32 = 0o200_000;
    #[cfg(target_os = "macos")]
    const O_CLOEXEC_FLAG: i32 = 0x0100_0000;
    #[cfg(not(target_os = "macos"))]
    const O_CLOEXEC_FLAG: i32 = 0o2_000_000;
    let parent = sock_path
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("socket path missing parent"))?;
    let mut rand_bytes = [0u8; 8];
    fs::File::open("/dev/urandom")?.read_exact(&mut rand_bytes)?;
    let mut suffix = String::with_capacity(16);
    for b in rand_bytes {
        use std::fmt::Write as _;
        let _ = write!(suffix, "{b:02x}");
    }
    let stage_dir = parent.join(format!(".daemon-sock-{suffix}"));
    fs::DirBuilder::new().mode(0o700).create(&stage_dir)?;
    let dir_file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(crate::security::O_NOFOLLOW_FLAG | O_DIRECTORY_FLAG | O_CLOEXEC_FLAG)
        .open(&stage_dir)
    {
        Ok(f) => f,
        Err(e) => {
            let _ = fs::remove_dir(&stage_dir);
            return Err(e.into());
        }
    };
    let proc_sock = format!("/proc/self/fd/{}/s", dir_file.as_raw_fd());
    let tmp_sock = stage_dir.join("s");
    let res = (|| -> Result<UnixListener> {
        let listener = UnixListener::bind(&proc_sock)?;
        fs::set_permissions(&proc_sock, fs::Permissions::from_mode(0o600))?;
        fs::rename(&tmp_sock, sock_path)?;
        Ok(listener)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp_sock);
    }
    drop(dir_file);
    let _ = fs::remove_dir(&stage_dir);
    res
}

/// Bind `daemon.sock` in an isolated Plane 1 directory while holding `SovereignFileLock` (0600 / RO-gated).
pub fn serve_unix_socket_once_or_until_stop(
    state_dir: &Path,
    coord: Arc<DaemonCoordinator>,
    max_connections: usize,
) -> Result<PathBuf> {
    require_writable_gate("daemon.serve_unix_socket")?;
    progression::guard_path(state_dir)?;
    let dir = ensure_isolated_dir(state_dir)?;
    let _lock = SovereignFileLock::acquire(&dir, false)?;
    let sock_path = dir.join("daemon.sock");
    assert_isolated_store_path(&sock_path)?;
    require(!sock_path.try_exists()?)?;
    let listener = bind_unix_socket_0600(&sock_path)?;
    listener.set_nonblocking(true)?;

    let mut handled = 0usize;
    let deadline = Instant::now() + Duration::from_secs(5);
    while handled < max_connections
        && Instant::now() < deadline
        && coord.running.load(Ordering::SeqCst)
    {
        match listener.accept() {
            Ok((stream, _)) => {
                handle_sock_conn(stream, &coord);
                handled += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(sock_path)
}

fn handle_sock_conn(mut stream: UnixStream, coord: &DaemonCoordinator) {
    const MAX_CTRL_LINE_BYTES: usize = 4096;
    if verify_peer_cred_uid(&stream).is_err() {
        let _ = writeln!(stream, "{{\"ok\":false,\"error\":\"peer_uid_denied\"}}");
        return;
    }
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let Ok(clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(clone);
    let mut buf = Vec::new();
    let Ok(n) = (&mut reader)
        .take((MAX_CTRL_LINE_BYTES + 1) as u64)
        .read_until(b'\n', &mut buf)
    else {
        return;
    };
    if n == 0 {
        return;
    }
    if buf.len() > MAX_CTRL_LINE_BYTES {
        let _ = writeln!(stream, "{{\"ok\":false,\"error\":\"line_too_long\"}}");
        return;
    }
    let Ok(line) = String::from_utf8(buf) else {
        let _ = writeln!(stream, "{{\"ok\":false,\"error\":\"invalid_utf8\"}}");
        return;
    };
    let cmd = line.trim();
    if cmd == "WAKE" || cmd.contains("turn/run") {
        coord.request_interactive_wake();
        let _ = writeln!(stream, "{{\"ok\":true,\"preempted\":true}}");
    } else if cmd == "STOP" {
        coord.stop();
        let _ = writeln!(stream, "{{\"ok\":true,\"stopped\":true}}");
    } else {
        let (ticks, pre) = coord.stats();
        let _ = writeln!(
            stream,
            "{{\"ok\":true,\"ticks\":{ticks},\"preemptions\":{pre}}}"
        );
    }
}

pub fn run_consolidate_hook(state_dir: &Path, dry_run: bool) -> Result<String> {
    let dir = assert_isolated_store_path(state_dir)?;
    if !dry_run {
        require_writable_gate("daemon.consolidate")?;
    }
    let mut obj = std::collections::BTreeMap::new();
    obj.insert("ok".to_string(), crate::security::JsonValue::Bool(true));
    obj.insert(
        "hook".to_string(),
        crate::security::JsonValue::Str("sleep_rsi_consolidate_seam".to_string()),
    );
    obj.insert(
        "state_dir".to_string(),
        crate::security::JsonValue::Str(dir.display().to_string()),
    );
    obj.insert(
        "dry_run".to_string(),
        crate::security::JsonValue::Bool(dry_run),
    );
    obj.insert(
        "paid_api_calls".to_string(),
        crate::security::JsonValue::Int(0),
    );
    Ok(crate::security::JsonValue::Object(obj).to_json_string())
}

#[derive(Debug, Clone)]
pub struct ResidentDaemonConfig {
    pub state_dir: PathBuf,
    pub spine_dir: PathBuf,
    pub sock_path: Option<PathBuf>,
    pub status_bind: Option<String>,
    pub inference_socket: Option<PathBuf>,
    pub sandbox_dir: Option<PathBuf>,
    pub max_steps: Option<usize>,
    pub tick_ms: u64,
    pub idle_step_timeout_s: u64,
    pub idle_think_interval_s: u64,
    pub max_connections: Option<usize>,
    pub max_idle_ticks: Option<u64>,
    pub sleep_rsi_enabled: bool,
    pub sleep_rsi_board_path: Option<PathBuf>,
    pub sleep_rsi_interval_ms: u64,
    pub sleep_rsi_limit: usize,
}

impl Default for ResidentDaemonConfig {
    fn default() -> Self {
        Self {
            state_dir: PathBuf::from("/tmp/augur-daemon-state"),
            spine_dir: PathBuf::new(),
            sock_path: None,
            status_bind: None,
            inference_socket: None,
            sandbox_dir: None,
            max_steps: None,
            tick_ms: 15_000,
            idle_step_timeout_s: 120,
            idle_think_interval_s: 300,
            max_connections: None,
            max_idle_ticks: None,
            sleep_rsi_enabled: false,
            sleep_rsi_board_path: None,
            sleep_rsi_interval_ms: 60_000,
            sleep_rsi_limit: 50,
        }
    }
}

pub const ENV_ENABLE_SLEEP_RSI: &str = "AUGUR_ENABLE_SLEEP_RSI";
pub const ENV_SLEEP_RSI_BOARD_PATH: &str = "AUGUR_SLEEP_RSI_BOARD_PATH";

/// Config-gated, non-overlapping, zero-LLM continual-learning tick (`messagebus` -> `augur-sleep-rsi`).
/// OFF by default; fails closed under `AUG_READONLY_GATE=1`.
pub fn run_sleep_rsi_daemon_tick(
    cfg: &ResidentDaemonConfig,
    busy_flag: &AtomicBool,
) -> Result<Option<JsonValue>> {
    if !cfg.sleep_rsi_enabled || cfg.spine_dir.as_os_str().is_empty() {
        return Ok(None);
    }
    if is_readonly_gated() {
        return Err(MonolithError::readonly_blocked(
            "refusing sleep-rsi continual-learning tick while AUG_READONLY_GATE is active",
        ));
    }
    if busy_flag
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Ok(None);
    }
    struct BusyReset<'a>(&'a AtomicBool);
    impl Drop for BusyReset<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    let _reset = BusyReset(busy_flag);

    progression::guard_path(&cfg.state_dir)?;
    let clean_state = assert_isolated_store_path(&cfg.state_dir)?;
    let board_path = match &cfg.sleep_rsi_board_path {
        Some(p) => p.clone(),
        None => std::env::var(ENV_SLEEP_RSI_BOARD_PATH)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| clean_state.join("message_bus.jsonl")),
    };
    let bounded_limit = cfg.sleep_rsi_limit.clamp(1, 200);
    let outcome = run_spine_learning_cycle(&SpineCycleConfig {
        board_path,
        state_dir: clean_state,
        spine_dir: cfg.spine_dir.clone(),
        limit: bounded_limit,
        apply: true,
        shadow_only: true,
        eval_results_path: None,
    })?;
    Ok(Some(outcome))
}

pub fn validate_voice_url(url: &str) -> Result<()> {
    let bad = || MonolithError::policy_blocked("expected a local HTTP origin with explicit port");
    let (host, port) = url
        .strip_prefix("http://")
        .and_then(|s| s.split_once(':'))
        .ok_or_else(bad)?;
    if host != "127.0.0.1" && host.parse::<std::net::Ipv4Addr>() != Ok(std::net::Ipv4Addr::new(172, 18, 0, 1))
        || port.starts_with('0')
        || !port.bytes().all(|c| c.is_ascii_digit())
        || port.parse::<u16>().is_err()
    {
        return Err(bad());
    }
    crate::security::validate_endpoint_ssrf_safe(url, false)?;
    Ok(())
}

// The empty default path means omitted. Explicit empty CLI/env paths fail in the resolver.
fn resident_backend(
    dir: &Path,
    socket: Option<&Path>,
) -> Result<(Option<Arc<VerifiedSpineBundle>>, Object)> {
    use crate::live_spine::{ENV_INFERENCE_SOCKET, ENV_SPINE_BUNDLE_DIR, ENV_STARTUP_LLM_URL};
    let explicit = (!dir.as_os_str().is_empty()).then_some(dir);
    let spine = if explicit.is_some() || std::env::var_os(ENV_SPINE_BUNDLE_DIR).is_some() {
        Some(Arc::new(verify_pass1b_bundle(
            &resolve_configured_spine_dir(explicit)?,
        )?))
    } else {
        None
    };
    let url = std::env::var_os(ENV_STARTUP_LLM_URL);
    let ambient = std::env::var_os(ENV_INFERENCE_SOCKET);
    if spine.is_none() {
        if let Some(sock) = socket {
            crate::live_spine::validate_inference_socket_path(sock)?;
        } else if ambient.is_some() || url.is_none() {
            return Err(MonolithError::policy_blocked("configure --spine-dir, --inference-socket, --startup-voice or AUGUR_STARTUP_LLM_URL"));
        }
        if let Some(raw) = &url {
            validate_voice_url(raw.to_str().ok_or_else(invalid)?)?;
        }
    }
    let backend = if socket.is_some() || ambient.is_some() {
        "inference_socket"
    } else if url.is_some() {
        "startup_http"
    } else {
        "pass1b"
    };
    let fields = Object::from([
        ("spine_verified".into(), J::Bool(spine.is_some())),
        (
            "spine_mode".into(),
            text(if spine.is_some() {
                "pass1b"
            } else {
                "none_live_voice"
            }),
        ),
        ("inference_backend".into(), text(backend)),
        (
            "spine_run_id".into(),
            spine.as_ref().map_or(J::Null, |b| text(&b.run_id)),
        ),
        (
            "spine_sums_sha256".into(),
            spine.as_ref().map_or(J::Null, |b| text(&b.sums_sha256)),
        ),
    ]);
    Ok((spine, fields))
}

pub fn check_resident_daemon(state_dir: &Path, spine_dir: &Path) -> Result<JsonValue> {
    check_resident_backend(state_dir, spine_dir, None)
}

pub fn check_resident_backend(
    state_dir: &Path,
    spine_dir: &Path,
    socket: Option<&Path>,
) -> Result<JsonValue> {
    let clean_state = assert_isolated_store_path(state_dir)?;
    let (bundle, mut obj) = resident_backend(spine_dir, socket)?;
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "runtime".to_string(),
        JsonValue::Str("rust-monolith".to_string()),
    );
    obj.insert("python_runtime_deps".to_string(), JsonValue::Int(0));
    obj.insert(
        "readonly_gated".to_string(),
        JsonValue::Bool(is_readonly_gated()),
    );
    obj.insert(
        "state_dir".to_string(),
        JsonValue::Str(clean_state.display().to_string()),
    );
    obj.insert("spine".to_string(), bundle.as_ref().map_or(J::Null, |b| b.summary_json()));
    Ok(JsonValue::Object(obj))
}

/// Non-mutating resident daemon status reader (`O_NOFOLLOW`, read-only safe).
pub fn status_resident_daemon(state_dir: &Path, spine_dir_opt: Option<&Path>) -> Result<JsonValue> {
    let clean_state = assert_isolated_store_path(state_dir)?;
    let state_file = clean_state.join("daemon_state.json");
    let state_json = if state_file.exists() || fs::symlink_metadata(&state_file).is_ok() {
        let raw = read_regular_nofollow(&state_file)?;
        let txt = String::from_utf8(raw)
            .map_err(|_| MonolithError::isolation_blocked("daemon_state.json invalid utf8"))?;
        strict_json_parse(&txt)?
    } else {
        JsonValue::Null
    };
    let mut obj = std::collections::BTreeMap::new();
    obj.insert("ok".to_string(), JsonValue::Bool(true));
    obj.insert(
        "runtime".to_string(),
        JsonValue::Str("rust-monolith".to_string()),
    );
    obj.insert("python_runtime_deps".to_string(), JsonValue::Int(0));
    let sock_path = state_json.get("sock_path").and_then(J::as_str)
        .map(PathBuf::from).unwrap_or_else(|| clean_state.join("daemon.sock"));
    let socket_present = fs::symlink_metadata(assert_isolated_store_path(&sock_path)?)
        .is_ok_and(|m| m.file_type().is_socket());
    for name in [
        "sandbox_dir",
        "max_steps",
        "pid",
        "tick_count",
        "uptime_s",
        "spine_verified",
        "spine_mode",
        "inference_backend",
        "neuron_refresh_runs",
        "neuron_refresh_last_status",
        "neuron_refresh_last_ts",
    ] {
        obj.insert(name.into(), state_json.get(name).cloned().unwrap_or(J::Null));
    }
    let active = socket_present && state_json.get("online").and_then(J::as_bool) == Some(true)
        && state_json.get("agent_mode").and_then(J::as_bool) == Some(true);
    obj.insert("agent_mode".into(), J::Bool(active));
    obj.insert(
        "socket_present".to_string(),
        JsonValue::Bool(socket_present),
    );
    obj.insert("state".to_string(), state_json);
    if let Ok(resolved) = resolve_configured_spine_dir(spine_dir_opt) {
        match verify_pass1b_bundle(&resolved) {
            Ok(b) => {
                obj.insert("spine".to_string(), b.summary_json());
            }
            Err(e) => {
                obj.insert("spine_verified".to_string(), JsonValue::Bool(false));
                obj.insert("spine_error".to_string(), JsonValue::Str(e.to_string()));
            }
        }
    }
    Ok(JsonValue::Object(obj))
}

use crate::security::{append_line_nofollow_0600, JsonValue as J, Sha256, O_NOFOLLOW_FLAG};
use progression::{canonical, hash, integer, invalid, private, require, string, text, Object};
use std::io::{Seek, SeekFrom};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};

fn read_value(p: &Path) -> Result<J> {
    let bytes = read_regular_nofollow(p)?;
    strict_json_parse(std::str::from_utf8(&bytes).map_err(|_| invalid())?).map_err(|_| invalid())
}
// Read a bounded suffix, dropping a split first line. No full-history scan per tick.
fn tail(p: &Path, cap: u64) -> Result<String> {
    if !private(p)? {
        return Ok(String::new());
    }
    let mut f = fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(p)?;
    let len = f.metadata()?.len();
    let start = len.saturating_sub(cap);
    f.seek(SeekFrom::Start(start))?;
    let mut bytes = Vec::new();
    f.take(cap).read_to_end(&mut bytes)?;
    require(bytes.is_empty() || bytes.last() == Some(&b'\n'))?;
    let begin = if start > 0 {
        bytes.iter().position(|&b| b == b'\n').ok_or_else(invalid)? + 1
    } else {
        0
    };
    String::from_utf8(bytes.split_off(begin)).map_err(|_| invalid())
}
fn generation_hash(row: &J) -> Result<String> {
    let mut body = Object::new();
    for key in ["cycle", "parent_hash", "payload"] {
        body.insert(key.into(), row.get(key).cloned().ok_or_else(invalid)?);
    }
    hash(&J::Object(body), true)
}
fn verify_generation(row: &J) -> Result<()> {
    require(
        integer(row, "cycle")? > 0
            && integer(row, "logical_ts").is_ok()
            && row.get("archived").and_then(J::as_bool).is_some()
            && row.get("payload").and_then(J::as_obj).is_some()
            && (matches!(row.get("parent_hash"), Some(J::Null))
                || string(row, "parent_hash").is_ok_and(progression::digest))
            && generation_hash(row)? == string(row, "block_sha256")?,
    )
}
fn current(dir: &Path) -> Result<Option<J>> {
    let snapshot = dir.join("active_state.json");
    let mut head = if private(&snapshot)? {
        let row = bounded_snapshot(&snapshot, 512 << 10)?.ok_or_else(invalid)?;
        verify_generation(&row)?;
        require(row.get("archived") == Some(&J::Bool(false)))?;
        Some(row)
    } else {
        None
    };
    // Recover an append committed just before a crash during snapshot replacement.
    let log = tail(&dir.join("state_generations.jsonl"), 1024 * 1024)?;
    for line in log.lines().rev() {
        let row = strict_json_parse(line).map_err(|_| invalid())?;
        verify_generation(&row)?;
        if row.get("archived") == Some(&J::Bool(true)) {
            continue;
        }
        if let Some(old) = head.as_ref() {
            let n = integer(&row, "cycle")?;
            let prior = integer(old, "cycle")?;
            if n == prior {
                require(row.get("block_sha256") == old.get("block_sha256"))?;
            }
            if n <= prior {
                break;
            }
            require(
                prior.checked_add(1) == Some(n)
                    && row.get("parent_hash") == old.get("block_sha256"),
            )?;
        }
        head = Some(row);
        break;
    }
    Ok(head)
}
// Scale impulses by remaining headroom, with a slow rhythm even at rest.
fn regulate(map: &mut Object, key: &str, target: f64, delta: f64) -> f64 {
    let old = map
        .get(key)
        .and_then(J::as_f64)
        .filter(|x| x.is_finite())
        .unwrap_or(target)
        .clamp(0.0, 1.0);
    let base = old * 0.82 + target * 0.18;
    let space = if delta >= 0.0 { 1.0 - base } else { base };
    let value = ((base + delta * space).clamp(0.01, 0.99) * 10000.0).round() / 10000.0;
    map.insert(key.into(), J::Float(value));
    value
}

fn respond(
    payload: &mut Object,
    card: &J,
    cycle: i64,
    turn: Option<&crate::worker::TurnSignals>,
    learned: bool,
) -> Result<String> {
    let sub = |k: &str| {
        payload
            .get(k)
            .and_then(J::as_obj)
            .cloned()
            .unwrap_or_default()
    };
    let mut drives = sub("panksepp");
    let mut hormones = sub("endocrine");
    let mut critical = sub("criticality");
    let mut prior = sub("legacy_endocrine");
    for name in ["melatonin", "ghrelin"] {
        if let Some(value) = hormones.remove(name) {
            prior.insert(name.into(), value);
        }
    }
    if !prior.is_empty() {
        payload.insert("legacy_endocrine".into(), J::Object(prior));
    }
    let [seek, play, dopa] = progression::modulation(card)?;
    let phase = (cycle % 24) as f64 * std::f64::consts::TAU / 24.;
    let rhythm = 0.024 * phase.sin();
    let mut reward = if learned { 0.22 } else { 0.0 };
    let mut caution = 0.0;
    let mut explore = 0.0;
    let mut warmth = if learned { 0.15 } else { 0.0 };
    if let Some(s) = turn {
        let recovered = s.recovered && !s.last_error;
        if s.last_error {
            caution = 0.34 + 0.045 * f64::from(s.failed.min(3));
        } else if s.success > 0 || s.explored {
            reward =
                0.28 + 0.075 * f64::from(s.success.min(3)) + if recovered { 0.12 } else { 0.0 };
        }
        if s.explored {
            explore = 0.14;
        }
        if s.social || s.reflected {
            warmth = if s.social { 0.49 } else { 0.24 };
        }
        payload.insert(
            "last_turn_signals".into(),
            J::Object(Object::from([
                ("cycle".into(), J::Int(cycle)),
                ("tool_success".into(), J::Int(s.success.into())),
                ("tool_failure".into(), J::Int(s.failed.into())),
                ("exploration".into(), J::Bool(s.explored)),
                ("reflection".into(), J::Bool(s.reflected)),
                ("collaboration".into(), J::Bool(s.social)),
                ("recovery".into(), J::Bool(recovered)),
            ])),
        );
    }
    let mut dominant = ("", -1.);
    for (name, target, delta) in [
        (
            "seeking",
            0.58 + seek + rhythm,
            reward + explore - caution * 0.25,
        ),
        ("care", 0.54 - rhythm, warmth),
        ("play", 0.40 + play + rhythm, warmth * 0.64 + reward * 0.16),
        ("fear", 0.12 - rhythm, caution * 0.75 - reward * 0.85),
        ("panic", 0.08 + rhythm, caution * 0.15 - warmth * 0.36),
        ("rage", 0.05 - rhythm, caution * 0.12 - warmth * 0.42),
        ("lust", 0.10 + rhythm, warmth * 0.19 + reward * 0.07),
    ] {
        let val = regulate(&mut drives, name, target, delta);
        if val > dominant.1 {
            dominant = (name, val);
        }
    }
    for (name, target, delta) in [
        ("dopamine", 0.48 + dopa + rhythm, reward - caution * 0.27),
        ("serotonin", 0.56 - rhythm, warmth * 0.72 + reward * 0.08),
        (
            "cortisol",
            0.15 + rhythm,
            caution - reward * 0.82 - warmth * 0.13,
        ),
        (
            "norepinephrine",
            0.35 - rhythm,
            caution + explore * 0.25 - reward * 0.24,
        ),
        ("oxytocin", 0.46 + rhythm, warmth),
        ("endorphins", 0.35 - rhythm, reward + warmth * 0.20),
    ] {
        regulate(&mut hormones, name, target, delta);
    }
    let sigma = critical
        .get("branching_sigma_mle")
        .and_then(J::as_f64)
        .unwrap_or(1.);
    let aim = 0.98 + rhythm + 0.06 * (reward - caution);
    critical.insert(
        "branching_sigma_mle".into(),
        J::Float((0.85 * sigma + 0.15 * aim).clamp(0.75, 1.25)),
    );
    critical.insert("alpha_mle".into(), J::Float(1.50 + 0.04 * phase.sin()));
    critical.insert("regime".into(), text("critical"));
    payload.insert("criticality".into(), J::Object(critical));
    payload.insert("panksepp".into(), J::Object(drives));
    payload.insert("endocrine".into(), J::Object(hormones));
    payload.insert("dominant_drive".into(), text(dominant.0));
    Ok(dominant.0.to_owned())
}

fn bounded_snapshot(path: &Path, cap: u64) -> Result<Option<J>> {
    if !private(path)? {
        return Ok(None);
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)?;
    let meta = file.metadata()?;
    require(
        meta.is_file() && meta.nlink() == 1 && meta.mode() & 0o7777 == 0o600 && meta.len() <= cap,
    )?;
    let mut data = String::new();
    file.take(cap + 1).read_to_string(&mut data)?;
    require(data.len() as u64 == meta.len())?;
    Ok(Some(strict_json_parse(&data).map_err(|_| invalid())?))
}

/// Use only the hash-checked generation shape already consumed by feeling().
pub(crate) fn reflex_context(dir: &Path) -> Result<crate::liquid_reflex::Context> {
    let row = bounded_snapshot(&dir.join("active_state.json"), 512 << 10)?.ok_or_else(invalid)?;
    verify_generation(&row)?;
    require(row.get("archived") == Some(&J::Bool(false)))?;
    let payload = row.get("payload").ok_or_else(invalid)?;
    require(payload.get("allow_paid_api").is_none_or(|v| v.as_bool() == Some(false))
        && payload.get("owner_context_ro").is_none_or(|v| v.as_bool() == Some(true)))?;
    readings(payload, "panksepp", DRIVES)?;
    let drive = string(payload, "dominant_drive")?;
    let dominant_drive = DRIVES.iter().position(|v| *v == drive).ok_or_else(invalid)? as u8;
    let sigma = payload.get("criticality").and_then(|v| v.get("branching_sigma_mle"))
        .and_then(J::as_f64).filter(|x| (0.0..=2.0).contains(x)).ok_or_else(invalid)? as f32;
    let mut hormones = [0.; 7];
    for (out, level) in hormones.iter_mut().zip(readings(payload, "endocrine", HORMONES)?) {
        *out = level as f32;
    }
    Ok(crate::liquid_reflex::Context {
        sigma, dominant_drive, hormones, ..Default::default()
    })
}

const DRIVES: [&str; 7] = ["seeking", "care", "play", "rage", "fear", "panic", "lust"];
const HORMONES: [&str; 6] = [
    "dopamine",
    "serotonin",
    "cortisol",
    "norepinephrine",
    "oxytocin",
    "endorphins",
];
fn readings<const N: usize>(payload: &J, key: &str, names: [&str; N]) -> Result<[f64; N]> {
    let map = payload.get(key).ok_or_else(invalid)?;
    let mut values = [0.0; N];
    for (out, name) in values.iter_mut().zip(names) {
        *out = map
            .get(name)
            .and_then(J::as_f64)
            .filter(|x| (0.0..=1.0).contains(x))
            .ok_or_else(invalid)?;
    }
    Ok(values)
}

fn mood(d: [f64; 7], h: [f64; 6], sigma: f64) -> &'static str {
    if h[2] >= 0.36 || d[4] >= 0.45 || d[5] >= 0.5 || sigma > 1.16 {
        return "cautious vigilance, check assumptions";
    }
    if d[2] >= 0.70 && h[5] >= 0.65 {
        return "witty, inventive spark";
    }
    if d[0] + h[0] >= 1.34 && d[0] + h[0] >= d[1] + h[4] {
        return "energized curiosity, follow the evidence";
    }
    if d[1] + h[4] >= 1.28 {
        return "grounded warmth, listen closely";
    }
    if h[3] > 0.59 || d[3] > 0.35 {
        return "focused resolve, take one careful step";
    }
    if sigma < 0.88 {
        return "quiet reflection";
    }
    "calm interest"
}

// Agent turns only need the telemetry and speaking rule. Keep the extra
// conversational guidance for standalone chat and identity retries.
const CHAT_GUIDANCE: &str = "\nVoice guidance: ";

pub(crate) fn agent_voice(state: &str) -> &str {
    state.split_once(CHAT_GUIDANCE).map_or(state, |(short, _)| short)
}

// Only schema-checked numbers and locally selected phrases may reach the model.
pub(crate) fn feeling(dir: &Path) -> Result<Option<String>> {
    let active = bounded_snapshot(&dir.join("active_state.json"), 512 << 10)?;
    let progress = bounded_snapshot(&dir.join(progression::SNAPSHOT), 64 << 10)?;
    let Some(row) = active else { return Ok(None) };
    verify_generation(&row)?;
    require(row.get("archived") == Some(&J::Bool(false)))?;
    let cycle = integer(&row, "cycle")?;
    let p = row.get("payload").ok_or_else(invalid)?;
    let h = readings(p, "endocrine", HORMONES)?;
    let d = readings(p, "panksepp", DRIVES)?;
    let drive = string(p, "dominant_drive")?;
    require(DRIVES.contains(&drive))?;
    let sig = p
        .get("criticality")
        .and_then(|v| v.get("branching_sigma_mle"))
        .and_then(J::as_f64)
        .filter(|v| (0.0..=10.).contains(v))
        .ok_or_else(invalid)?;
    let xp = if let Some(card) = progress {
        require(string(&card, "schema_version")? == "augur.progression_state/1")?;
        let lv = integer(&card, "level")?;
        let points = integer(&card, "total_xp")?;
        require((0..=99).contains(&lv) && points >= 0)?;
        if let Some(doms) = card.get("domains").and_then(J::as_obj) {
            let mut active = Vec::new();
            for (key, label) in [
                ("coding_rust", "code"),
                ("memory", "mem"),
                ("appsec_pentest", "sec"),
                ("systems_vpqn", "sys"),
                ("research", "res"),
                ("reasoning", "rsn"),
            ] {
                let n = doms
                    .get(key)
                    .and_then(|v| v.get("level"))
                    .and_then(J::as_i64)
                    .unwrap_or(0);
                require((0..=99).contains(&n))?;
                if n > 0 {
                    active.push(format!("{label}:{n}"));
                }
            }
            if active.is_empty() {
                format!("Level {lv}, {points} XP")
            } else {
                format!("Level {lv}, {points} XP [{}]", active.join(" "))
            }
        } else {
            format!("Level {lv}, {points} XP")
        }
    } else {
        "progress unavailable".into()
    };
    let list = |keys: &[&str], values: &[f64], upper: bool| {
        keys.iter()
            .zip(values)
            .map(|(k, x)| {
                let name = if upper {
                    k.to_ascii_uppercase()
                } else {
                    k.to_string()
                };
                format!("{name}={:.0}", x * 100.0)
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let status = bounded_snapshot(&dir.join("daemon_state.json"),64 << 10)?;
    let online = status.as_ref().is_some_and(|v| v.get("online")==Some(&J::Bool(true))
        && v.get("idle_cognition_enabled")==Some(&J::Bool(true)));
    let count = status.as_ref().and_then(|v|v.get("idle_think_count")).and_then(J::as_i64).unwrap_or(0).max(0);
    let next = status.as_ref().map_or("none", |v| choice(v, "idle_next_plan", &NEXT, "none"));
    let tone = mood(d, h, sig);
    let felt = tone.split(',').next().unwrap_or(tone);
    let state = format!(
        "[Internal Endocrine & Affective State] cycle={cycle} σ={sig:.3} top={drive} {xp}\n\
         %: {} {}\n{felt}. idle_thoughts={count} last plan={next}. Speak naturally. Keep private.\
         {CHAT_GUIDANCE}criticality={sig:.3} dominant_drive={drive} (LUST means affinity). \
         Felt tone: {tone}. Idle cognition={online}. Keep telemetry private. \
         Ground continuity with the active user across the memory store, VPQN, AugShell and Augur. \
         Never use canned pep talks or stock closers.",
        list(&HORMONES, &h, false), list(&DRIVES, &d, true)
    );
    require(state.len() <= 740)?;
    Ok(Some(state))
}

fn advance(dir: &Path, card: &J, turn: Option<&crate::worker::TurnSignals>, learned: bool) -> Result<(i64, String)> {
    advance_for(dir, card, turn, learned, if turn.is_some() { "resident_turn" } else { "resident_tick" })
}

fn advance_for(dir: &Path, card: &J, turn: Option<&crate::worker::TurnSignals>, learned: bool, reason: &str) -> Result<(i64, String)> {
    require_writable_gate("heartbeat")?;
    let _guard = SovereignFileLock::acquire(dir, false)?;
    let previous = current(dir)?;
    let prev = previous.as_ref().unwrap_or(&J::Null);
    let cycle = integer(prev, "cycle")
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(invalid)?;
    let logical_ts = integer(prev, "logical_ts")
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(invalid)?
        .max(now_unix_s() as i64);
    let mut payload = prev
        .get("payload")
        .and_then(J::as_obj)
        .cloned()
        .unwrap_or_default();
    let dominant = respond(&mut payload, card, cycle, turn, learned)?;
    payload.insert("level".into(), J::Int(integer(card, "level")?));
    if let Some(hash) = turn.and_then(|s| s.canvas_sha256.as_deref()) {
        require(progression::digest(hash))?;
        payload.insert("canvas_sha256".into(), text(hash));
    }
    payload.insert("allow_paid_api".into(), J::Bool(false));
    let mut row = Object::from([
        (
            "parent_hash".into(),
            prev.get("block_sha256").cloned().unwrap_or(J::Null),
        ),
        ("cycle".into(), J::Int(cycle)),
        ("logical_ts".into(), J::Int(logical_ts)),
        ("payload".into(), J::Object(payload)),
        ("reason".into(), text(reason)),
        ("archived".into(), J::Bool(false)),
    ]);
    row.insert(
        "block_sha256".into(),
        text(&generation_hash(&J::Object(row.clone()))?),
    );
    let line = canonical(&J::Object(row), false)?;
    require(line.len() < 512 * 1024)?;
    append_line_nofollow_0600(&dir.join("state_generations.jsonl"), &line)?;
    atomic_write_0600(&dir.join("active_state.json"), line.as_bytes())?;
    Ok((cycle, dominant))
}

use std::net::{SocketAddr, TcpListener, TcpStream};

// No names, wildcards, mapped addresses, scope IDs or ephemeral ports.
fn status_listener(raw: Option<&str>) -> Result<Option<TcpListener>> {
    let Some(raw) = raw else { return Ok(None) };
    let invalid_bind = || MonolithError::policy_blocked("invalid daemon status bind address");
    let (host, port) = raw.rsplit_once(':').ok_or_else(invalid_bind)?;
    if !matches!(host, "127.0.0.1" | "[::1]") && host.parse::<std::net::Ipv4Addr>() != Ok(std::net::Ipv4Addr::new(172, 18, 0, 1))
        || port.is_empty()
        || port.len() > 5
        || !port.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid_bind());
    }
    let addr: SocketAddr = raw.parse().map_err(|_| invalid_bind())?;
    if addr.port() == 0 {
        return Err(invalid_bind());
    }
    let listener = TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    Ok(Some(listener))
}

// Only primitive counters and a value selected from DRIVES cross this boundary.
// Never expose daemon_state, agent metadata or the Unix RPC handler here.
#[derive(Clone, Copy, Default)]
struct PublicPulse {
    cycle: i64,
    level: i64,
    ticks: u64,
    drive: &'static str,
    updated: i64,
}

fn status_json(coord: &DaemonCoordinator, dst: &mut impl Write) -> std::io::Result<()> {
    let p = *coord.public_pulse.lock().unwrap_or_else(|e| e.into_inner());
    let thinking = coord.active.load(Ordering::Acquire) > 0
        || coord.background_thinking.load(Ordering::Acquire);
    let enabled = coord
        .agent
        .get("idle_cognition_enabled")
        .and_then(J::as_bool)
        .unwrap_or(false);
    write!(
        dst,
        concat!(
            r#"{{"schema_version":"augur.daemon_status_http/1","online":{},"thinking":{},"cycle":{},"level":{},"ticks":{},"uptime_s":{},"#,
            r#""idle_think_count":{},"dominant_drive":"{}","idle_cognition_enabled":{},"updated_at_unix":{}}}"#
        ),
        coord.running.load(Ordering::Acquire),
        thinking,
        p.cycle,
        p.level,
        p.ticks,
        coord.started.elapsed().as_secs(),
        coord.idle_think_count.load(Ordering::Acquire),
        p.drive,
        enabled,
        p.updated
    )
}

enum Route {
    Health,
    Status,
    Error(&'static str),
}

fn parse_status_request(header: &[u8]) -> Route {
    let bad = Route::Error("400 Bad Request");
    let Ok(s) = std::str::from_utf8(header) else {
        return bad;
    };
    let mut lines = s.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let (Some(method), Some(path), Some("HTTP/1.0" | "HTTP/1.1"), None) =
        (first.next(), first.next(), first.next(), first.next())
    else {
        return bad;
    };
    if method.is_empty()
        || !method.bytes().all(|b| b.is_ascii_graphic())
        || path.is_empty()
        || !path.bytes().all(|b| b.is_ascii_graphic())
    {
        return bad;
    }
    if method != "GET" {
        return Route::Error("405 Method Not Allowed");
    }
    let mut length = false;
    for line in lines {
        let Some((key, value)) = line.split_once(':') else {
            return bad;
        };
        if key.is_empty()
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            || value.bytes().any(|b| b.is_ascii_control() && b != b'\t')
            || key.eq_ignore_ascii_case("transfer-encoding")
        {
            return bad;
        }
        if key.eq_ignore_ascii_case("content-length") {
            if length || value.trim_matches([' ', '\t']) != "0" {
                return bad;
            }
            length = true;
        }
    }
    match path {
        "/health" => Route::Health,
        "/status" => Route::Status,
        _ => Route::Error("404 Not Found"),
    }
}

// One bodyless request per connection. Never reserve from an input length.
fn read_status_request(stream: &mut TcpStream, end: Instant) -> std::io::Result<Route> {
    let mut bytes = [0u8; 8192];
    let mut used: usize = 0;
    while used < bytes.len() {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        stream.set_read_timeout(Some(left))?;
        let n = match stream.read(&mut bytes[used..]) {
            Ok(0) => return Ok(Route::Error("400 Bad Request")),
            Ok(n) => n,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break
            }
            Err(e) => return Err(e),
        };
        let start = used.saturating_sub(3);
        used += n;
        if let Some(i) = bytes[start..used].windows(4).position(|w| w == b"\r\n\r\n") {
            return Ok(parse_status_request(&bytes[..start + i]));
        }
    }
    Ok(if used == bytes.len() {
        Route::Error("431 Request Header Fields Too Large")
    } else {
        Route::Error("408 Request Timeout")
    })
}

fn serve_status(mut stream: TcpStream, coord: &DaemonCoordinator) -> std::io::Result<()> {
    let end = Instant::now() + Duration::from_secs(2);
    let mut body = [0u8; 512];
    let mut buf = std::io::Cursor::new(&mut body[..]);
    let code = match read_status_request(&mut stream, end)? {
        Route::Health => {
            buf.write_all(br#"{"ok":true,"service":"augur-daemon"}"#)?;
            "200 OK"
        }
        Route::Status => {
            status_json(coord, &mut buf)?;
            "200 OK"
        }
        Route::Error(code) => code,
    };
    let n = buf.position() as usize;
    let allow = if code.starts_with("405") {
        "Allow: GET\r\n"
    } else {
        ""
    };
    let mut response = [0u8; 768];
    let mut out = std::io::Cursor::new(&mut response[..]);
    write!(out,"HTTP/1.1 {code}\r\n{allow}Content-Type: application/json\r\nContent-Length: {n}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")?;
    out.write_all(&body[..n])?;
    let size = out.position() as usize;
    stream.set_write_timeout(Some(
        end.saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1)),
    ))?;
    stream.write_all(&response[..size])?;
    stream.shutdown(std::net::Shutdown::Write)
}

fn status_worker(listener: &TcpListener, coord: &DaemonCoordinator) {
    while coord.running.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = serve_status(stream, coord);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10))
            }
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

struct Pulse {
    continuity: Continuity,
    started: i64,
    clock: Instant,
    interval: u64,
    ticks: u64,
    cycle: i64,
    drive: String,
    last_count: i64,
    reflection: String,
    events: Vec<J>,
    level: i64,
}
impl Pulse {
    fn event(&mut self, kind: &str, n: i64) {
        if self.events.len() == 8 {
            self.events.remove(0);
        }
        self.events.push(J::Object(Object::from([
            ("kind".into(), text(kind)),
            ("count".into(), J::Int(n)),
            ("at_unix".into(), J::Int(now_unix_s() as i64)),
        ])));
    }
    // Merge repeated episodes into a compact frequency index. Never copy raw text into status.
    fn reflect(&mut self, dir: &Path, coord: &DaemonCoordinator, card: &J) -> Result<()> {
        if !coord.idle() {
            return Ok(());
        }
        let raw = tail(&dir.join("episodes.jsonl"), 65536)?;
        let mut frequencies = Object::new();
        let mut count = 0;
        for line in raw.lines().rev().take(32) {
            if !coord.idle() {
                return Ok(());
            }
            let episode = strict_json_parse(line).map_err(|_| invalid())?;
            let Some(content) = ["text", "summary", "prompt", "content"]
                .iter()
                .find_map(|k| episode.get(k).and_then(J::as_str))
            else {
                continue;
            };
            let normalized = content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            if normalized.is_empty() {
                continue;
            }
            let key = Sha256::digest_hex(normalized.as_bytes());
            let freq = frequencies.entry(key).or_insert(J::Int(0));
            *freq = J::Int(freq.as_i64().unwrap_or(0) + 1);
            count += 1;
        }
        if !coord.idle() {
            return Ok(());
        }
        self.reflection = format!(
            "{} distinct of {count} recent episodes. Seeking task: {}",
            frequencies.len(),
            string(card, "next_action")?
        );
        let rollup = J::Object(Object::from([
            ("cycle".into(), J::Int(self.cycle)),
            ("frequencies".into(), J::Object(frequencies)),
            ("summary".into(), text(&self.reflection)),
        ]));
        let p = dir.join("idle_consolidation.json");
        private(&p)?;
        atomic_write_0600(&p, rollup.to_json_string().as_bytes())?;
        self.event("reflection", count);
        Ok(())
    }
    fn persist(
        &self,
        dir: &Path,
        online: bool,
        sock: &Path,
        coord: &DaemonCoordinator,
        handled: usize,
    ) -> Result<()> {
        let now = now_unix_s() as i64;
        let last = coord.last_turn.load(Ordering::Acquire) as i64;
        let mut fields = Object::from([
            ("schema_version".into(), text("augur.daemon_state/1")),
            ("online".into(), J::Bool(online)),
            ("runtime".into(), text("rust-monolith")),
            ("python_runtime_deps".into(), J::Int(0)),
            ("sock_path".into(), text(&sock.to_string_lossy())),
            ("pid".into(), J::Int(std::process::id() as i64)),
            ("started_at_unix".into(), J::Int(self.started)),
            ("updated_at_unix".into(), J::Int(now)),
            ("updated_ts".into(), J::Int(now)),
            (
                "uptime_s".into(),
                J::Int(self.clock.elapsed().as_secs() as i64),
            ),
            ("tick_interval_ms".into(), J::Int(self.interval as i64)),
            ("tick_count".into(), J::Int(self.ticks as i64)),
            ("ticks".into(), J::Int(self.ticks as i64)),
            ("connections_handled".into(), J::Int(handled as i64)),
            ("allow_paid_api".into(), J::Bool(false)),
            ("cycle".into(), J::Int(self.cycle)),
            ("level".into(), J::Int(self.level)),
            ("preemptions".into(), J::Int(coord.stats().1 as i64)),
            (
                "last_preempt_ms".into(),
                J::Int(coord.delay_ms.load(Ordering::Acquire) as i64),
            ),
            ("last_distill_count".into(), J::Int(self.last_count)),
            ("last_reflection_summary".into(), text(&self.reflection)),
            ("dominant_drive".into(), text(&self.drive)),
            ("recent_idle_events".into(), J::Array(self.events.clone())),
            ("idle_think_count".into(), J::Int(self.continuity.count)),
            ("last_idle_think_unix".into(), J::Int(self.continuity.time)),
            ("last_idle_thought_summary".into(), text(&self.continuity.summary)),
            ("idle_next_plan".into(), text(self.continuity.summary.rsplit(" / ").next().unwrap_or(""))),
        ]);
        fields.insert(
            "last_turn_unix".into(),
            if last > 0 { J::Int(last) } else { J::Null },
        );
        fields.insert(
            "elapsed_since_last_turn_s".into(),
            if last > 0 {
                J::Int((now - last).max(0))
            } else {
                J::Null
            },
        );
        let (refresh_runs, refresh_status, refresh_ts) = coord.neuron_refresh_snapshot();
        fields.insert("neuron_refresh_runs".into(), J::Int(refresh_runs as i64));
        fields.insert("neuron_refresh_last_status".into(), text(refresh_status));
        fields.insert("neuron_refresh_last_ts".into(), J::Int(refresh_ts as i64));
        fields.extend(coord.agent.clone());
        *coord.public_pulse.lock().unwrap_or_else(|e| e.into_inner()) = PublicPulse {
            cycle: self.cycle,
            level: self.level,
            ticks: self.ticks,
            drive: DRIVES.iter().copied().find(|&v| v == self.drive).unwrap_or("seeking"),
            updated: now,
        };
        let path = dir.join("daemon_state.json");
        private(&path)?;
        atomic_write_0600(&path, J::Object(fields).to_json_string().as_bytes())
    }
}

// Linux poll(2), non-consuming even if the client pipelined extra bytes.
fn client_alive(stream: &UnixStream) -> bool {
    use std::os::fd::AsRawFd;
    #[repr(C)]
    struct PollFd { fd: i32, events: i16, revents: i16 }
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, count: u64, timeout: i32) -> i32;
    }
    const RDHUP: i16 = 0x2000;
    let mut fd = PollFd { fd: stream.as_raw_fd(), events: RDHUP, revents: 0 };
    loop {
        // SAFETY: one initialized pollfd, borrowed stream alive, no blocking.
        let rc = unsafe { poll(&mut fd, 1, 0) };
        if rc >= 0 {
            return fd.revents == 0; // RDHUP, HUP, ERR and NVAL all terminate the turn
        }
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return false;
        }
    }
}

fn handle_resident_socket_client(
    accepted: Instant,
    mut stream: UnixStream,
    coord: &DaemonCoordinator,
    worker: &WorkerServer,
    state_dir: &Path,
) {
    if verify_peer_cred_uid(&stream).is_err() {
        let _ = writeln!(
            stream,
            "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32001,\"message\":\"peer UID denied\"}}}}"
        );
        return;
    }
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    const MAX_SOCK_LINE_BYTES: usize = 512 * 1024;
    let clone = match stream.try_clone() {
        Ok(c) => c,
        Err(_) => return,
    };
    let mut reader = BufReader::new(clone);
    let mut buf = Vec::new();
    let n = match (&mut reader)
        .take((MAX_SOCK_LINE_BYTES + 1) as u64)
        .read_until(b'\n', &mut buf)
    {
        Ok(n) => n,
        Err(_) => return,
    };
    if n == 0 {
        return;
    }
    if buf.len() > MAX_SOCK_LINE_BYTES {
        let _ = writeln!(
            stream,
            "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32600,\"message\":\"socket line exceeds 512 KiB cap\"}}}}"
        );
        return;
    }
    let line = match String::from_utf8(buf) {
        Ok(s) => s,
        Err(_) => {
            let _ = writeln!(
                stream,
                "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":\"invalid UTF-8 socket line\"}}}}"
            );
            return;
        }
    };
    let trimmed = line.trim();
    if matches!(trimmed, "WAKE" | "PING" | "ping") {
        coord.preempt(accepted);
        let _ = writeln!(stream, "{{\"ok\":true,\"preempted\":true}}");
        return;
    }
    if trimmed == "STOP" {
        coord.stop();
        let _ = writeln!(stream, "{{\"ok\":true,\"stopped\":true}}");
        return;
    }
    if trimmed == "STATUS" {
        let (ticks, pre) = coord.stats();
        let mut status_obj = coord.agent.clone();
        status_obj.insert("idle_think_count".into(), J::Int(coord.idle_think_count.load(Ordering::Acquire) as i64));
        status_obj.insert("pid".into(), J::Int(std::process::id() as i64));
        status_obj.insert("tick_count".into(), J::Int(ticks as i64));
        status_obj.insert("uptime_s".into(), J::Int(coord.started.elapsed().as_secs() as i64));
        status_obj.insert("ok".to_string(), JsonValue::Bool(true));
        status_obj.insert(
            "runtime".to_string(),
            JsonValue::Str("rust-monolith".to_string()),
        );
        status_obj.insert("python_runtime_deps".to_string(), JsonValue::Int(0));
        status_obj.insert("ticks".to_string(), JsonValue::Int(ticks as i64));
        status_obj.insert("preemptions".to_string(), JsonValue::Int(pre as i64));
        let (refresh_runs, refresh_status, refresh_ts) = coord.neuron_refresh_snapshot();
        status_obj.insert(
            "neuron_refresh_runs".to_string(),
            JsonValue::Int(refresh_runs as i64),
        );
        status_obj.insert(
            "neuron_refresh_last_status".to_string(),
            JsonValue::Str(refresh_status.to_string()),
        );
        status_obj.insert(
            "neuron_refresh_last_ts".to_string(),
            JsonValue::Int(refresh_ts as i64),
        );
        let _ = writeln!(stream, "{}", JsonValue::Object(status_obj).to_json_string());
        return;
    }
    let request = strict_json_parse(trimmed).ok();
    let method = request
        .as_ref()
        .and_then(|r| r.get("method"))
        .and_then(J::as_str);
    struct Interactive<'a>(&'a AtomicU64);
    impl Drop for Interactive<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    let epoch = if matches!(method, Some("turn/run" | "turn/cancel")) {
        let params = request.as_ref().and_then(|r| r.get("params")).and_then(J::as_obj);
        Some(coord.begin_turn(params.map_or("default", crate::worker::thread_key)))
    } else {
        None
    };
    let _turn = if matches!(method, Some("turn/run" | "turn/cancel")) {
        coord.active.fetch_add(1, Ordering::AcqRel);
        if method == Some("turn/run") {
            coord.last_turn.store(now_unix_s(), Ordering::Release);
        }
        coord.preempt(accepted);
        Some(Interactive(&coord.active))
    } else {
        None
    };
    let failed = std::cell::Cell::new(false);
    let resume = || {
        !failed.get()
            && coord.running.load(Ordering::Acquire)
            && epoch.as_ref().is_none_or(|(e, n)| e.generation.load(Ordering::Acquire) == *n)
            && client_alive(&stream)
    };
    let control = crate::worker::TurnControl {
        resume: Some(&resume),
        commit: epoch.as_ref().map(|(e, _)| &e.commit),
        background: false,
    };
    let mut writer = &stream;
    worker.handle_interruptible_rpc(trimmed, &mut |line| {
        if resume() && writeln!(writer, "{line}").is_err() {
            failed.set(true);
        }
    }, &|signals| {
        let card = progression::refresh(state_dir)?;
        advance(state_dir, &card, Some(signals), false)?;
        coord.last_turn.store(now_unix_s(), Ordering::Release);
        Ok(())
    }, control);
    let _ = stream.flush();
}

const IDLE_LIMIT: usize = 256 * 1024;
const THINK_STEPS: usize = 3;

pub fn validate_idle_settings(timeout: u64, interval: u64) -> Result<()> {
    if !(10..=180).contains(&timeout) || !(interval == 0 || (60..=3600).contains(&interval)) {
        return Err(MonolithError::policy_blocked(
            "invalid idle deadline or interval",
        ));
    }
    Ok(())
}

#[derive(Default)]
struct Continuity {
    count: i64,
    time: i64,
    summary: String,
}

const NEXT: [&str; 4] = ["inspect", "draft", "compare", "revise"];
const IDEAS: [&str; 4] = ["missing_input", "regression", "coverage", "stability"];
const FINDINGS: [&str; 3] = ["needs_check", "blocked", "inconclusive"];

fn choice<'a>(row: &J, key: &str, values: &[&'a str], default: &'a str) -> &'a str {
    values
        .iter()
        .copied()
        .find(|v| row.get(key).and_then(J::as_str) == Some(*v))
        .unwrap_or(default)
}

const SOURCE: &str = "resident_idle";
const EPISODES: &str = "episodes.jsonl";
const LESSONS: &str = "distill_corpus.jsonl";

// Retain at most 256 KiB of our rows per shared file. Preserve every foreign
// record byte for byte, including interleaved durable user turn records.
struct Plane {
    data: String,
    own: Vec<(usize, usize)>,
    last: Continuity,
}
fn plane(dir: &Path, name: &str) -> Result<Plane> {
    let path = dir.join(name);
    let mut last = Continuity::default();
    let mut data = String::new();
    let mut own = Vec::new();
    if private(&path)? {
        let fd = fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&path)?;
        let m = fd.metadata()?;
        const LIMIT: u64 = 64 << 20;
        require(
            m.is_file()
                && m.nlink() == 1
                && m.mode() & 0o7777 == 0o600
                && m.uid() == fs::metadata("/proc/self")?.uid()
                && m.len() <= LIMIT,
        )?;
        fd.take(LIMIT + 1).read_to_string(&mut data)?;
        require(data.len() as u64 == m.len() && (data.is_empty() || data.ends_with('\n')))?;
        let mut offset = 0;
        for line in data.split_inclusive('\n') {
            let start = offset;
            offset += line.len();
            if !line.contains(SOURCE) {
                continue;
            }
            let row = strict_json_parse(line).map_err(|_| invalid())?;
            let fields = if name == EPISODES {
                &row
            } else {
                row.get("sovereign_state").unwrap_or(&J::Null)
            };
            if fields.get("source").and_then(J::as_str) != Some(SOURCE) {
                continue;
            }
            require(line.len() <= 2048 && row.get("thread_id").is_none())?;
            let count = integer(fields, "idle_seq")?;
            if name == EPISODES {
                require(row.get("turn_id").is_none() && string(&row, "kind")? == "episode_event")?;
                let idea = choice(fields, "hypothesis", &IDEAS, "");
                let finding = choice(fields, "finding", &FINDINGS, "");
                let next = choice(fields, "next_plan", &NEXT, "");
                require(
                    !idea.is_empty()
                        && !finding.is_empty()
                        && !next.is_empty()
                        && count > last.count,
                )?;
                last = Continuity {
                    count,
                    time: integer(&row, "event_ts")?,
                    summary: format!("{idea} / {finding} / {next}"),
                };
            } else {
                require(string(&row, "turn_id")? == format!("resident_idle_{count}"))?;
            }
            own.push((start, offset));
        }
    }
    Ok(Plane { data, own, last })
}
impl Plane {
    fn push(&self, line: &str) -> Result<String> {
        require(line.len() <= 2048)?;
        let mut size = self.own.iter().map(|(a, b)| b - a).sum::<usize>() + line.len() + 1;
        let mut kept = String::new();
        let mut from = 0;
        for &(a, b) in &self.own {
            if size <= IDLE_LIMIT {
                break;
            }
            kept.push_str(&self.data[from..a]);
            size -= b - a;
            from = b;
        }
        kept.push_str(&self.data[from..]);
        kept.push_str(line);
        kept.push('\n');
        Ok(kept)
    }
}

struct Reflection {
    steps: usize,
    signals: crate::worker::TurnSignals,
    conclusion: J,
    actions: Vec<J>,
}

fn record(
    dir: &Path,
    prior: i64,
    thought: &Reflection,
    cycle: i64,
    resume: &dyn Fn() -> bool,
) -> Result<Continuity> {
    require_writable_gate("idle episode")?;
    let _guard = SovereignFileLock::acquire(dir, false)?;
    let episodes = plane(dir, EPISODES)?;
    let lessons = plane(dir, LESSONS)?;
    require(prior == episodes.last.count && idle_policy())?;
    let count = prior.checked_add(1).ok_or_else(invalid)?;
    let time = now_unix_s() as i64;
    let v = &thought.conclusion;
    let failed = thought.signals.failed;
    let idea = choice(v, "hypothesis", &IDEAS, "stability");
    let finding = if failed > 0 {
        "blocked"
    } else {
        choice(v, "finding", &FINDINGS, "inconclusive")
    };
    let next = choice(
        v,
        "next_plan",
        &NEXT,
        if failed > 0 { "revise" } else { "inspect" },
    );
    let proposal = match next {
        "compare" => "Compare experiment results with baseline",
        "draft" => "Draft a fix and test plan",
        "revise" => "Review failed checks and revise plan",
        _ => "Inspect input and check evidence",
    };
    let lesson = match next {
        "compare" => "Compare experiment output with baseline",
        "draft" => "Draft a fix and test plan",
        "revise" => "Review failed checks and update plan",
        _ => "Inspect input and check evidence",
    };
    let mut facts = Object::from([
        ("source".into(), text(SOURCE)),
        ("idle_seq".into(), J::Int(count)),
        ("steps".into(), J::Int(thought.steps as i64)),
        ("actions".into(), J::Array(thought.actions.clone())),
        ("tools_ok".into(), J::Int(thought.signals.success.into())),
        ("tools_failed".into(), J::Int(failed.into())),
        ("hypothesis".into(), text(idea)),
        ("finding".into(), text(finding)),
        ("next_plan".into(), text(next)),
    ]);
    let mut ep = facts.clone();
    ep.extend(Object::from([
        ("kind".into(),text("episode_event")),("scope".into(),text("shared")),
        ("tier".into(),text("consolidated")),("event_ts".into(),J::Int(time)),
        ("text".into(),text(&format!("Idle engineering hypothesis {}. Finding {}, {} successful tools and {failed} failed. Next proposal: {proposal}.",
            idea.replace('_'," "),finding.replace('_'," "),thought.signals.success))),
    ]));
    // Use the canonical lesson schema and identify the actual private source.
    facts.insert("polarity".into(), text("prefer"));
    let entry = crate::bus_tap::DistillCorpusRecord {
        cycle,
        kv_prefix_sha256: crate::STATIC_KV_SYSTEM_PREFIX_SHA256.into(),
        logical_ts: time as u64,
        prompt: "Idle engineering proposal".into(),
        schema_version: crate::bus_tap::SCHEMA_DISTILL_CORPUS.into(),
        secrets_redacted: 0,
        sovereign_state: facts,
        spoken_reply: lesson.into(),
        startup_model_id: "augur-bus-tap".into(),
        thinking_text: None,
        turn_id: format!("resident_idle_{count}"),
    };
    let a = episodes.push(&J::Object(ep).to_json_string())?;
    let b = lessons.push(&entry.to_json_line())?;
    let p = dir.join(EPISODES);
    let q = dir.join(LESSONS);
    private(&p)?;
    private(&q)?;
    require(resume())?;
    atomic_write_0600(&p, a.as_bytes())?;
    if let Err(e) = atomic_write_0600(&q, b.as_bytes()) {
        atomic_write_0600(&p, episodes.data.as_bytes())?;
        return Err(e);
    }
    Ok(Continuity {
        count,
        time,
        summary: format!("{idea} / {finding} / {next}"),
    })
}

// Private task namespace, no user history, no autonomous escalation to a recurring plan.
fn think(
    dir: &Path,
    sandbox: Option<&Path>,
    socket: Option<&Path>,
    resume: &dyn Fn() -> bool,
) -> Result<Reflection> {
    let voice = feeling(dir)?.ok_or_else(invalid)?;
    let mut history = Vec::new();
    let mut thought = Reflection {
        steps: 0,
        signals: crate::worker::TurnSignals {
            reflected: true,
            ..Default::default()
        },
        conclusion: J::Null,
        actions: Vec::new(),
    };
    use crate::sandbox::plan;
    let mut previous = plan::load(Some(dir), plan::IDLE_THREAD)?;
    if let Some(plan) = previous.as_ref() {
        history.push((
            "current_plan".into(),
            "Review milestones".into(),
            plan::brief(plan),
        ));
    }
    for step in 1..=THINK_STEPS {
        require(resume() && idle_policy())?;
        let prompt = crate::bridge::idle_prompt(&voice, &history, sandbox.is_some());
        require(
            crate::live_spine::format_gemma4_chat_prompt(&prompt)
                .chars()
                .count()
                <= crate::MAX_STARTUP_PROMPT_CHARS,
        )?;
        let answer = crate::live_spine::idle_turn(socket, &prompt, resume)?.reply;
        require(resume() && !answer.trim().is_empty())?;
        thought.steps = step;
        let Some(call) = crate::sandbox::parse_agent_tool_call(&answer)? else {
            // Only project a controlled vocabulary. Never save a model transcript.
            thought.conclusion = strict_json_parse(answer.trim()).unwrap_or(J::Null);
            break;
        };
        let root = sandbox.ok_or_else(invalid)?;
        let name = call.tool.as_str();
        require(matches!(
            name,
            "sandbox_list" | "sandbox_read" | "sandbox_write" | "task_plan"
        ))?;
        if name == "task_plan" {
            require(resume() && idle_policy())?;
            let saved = plan::idle_milestones(dir, &call.args, previous.as_ref())?;
            history.push((
                "current_plan".into(),
                "Milestones updated".into(),
                plan::brief(&saved),
            ));
            thought.actions.push(text("task_plan"));
            thought.signals.success += 1;
            previous = Some(saved);
            continue;
        }
        if name == "sandbox_write" {
            let path = string(&call.args, "path")?.trim();
            require(
                !path.is_empty()
                    && path.len() <= 96
                    && !path.starts_with('.')
                    && path
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                    && !path.to_ascii_lowercase().contains("deploy.lock")
                    && root
                        .join(path)
                        .symlink_metadata()
                        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            )?;
        }
        require(resume() && idle_policy())?;
        let result =
            crate::sandbox::execute_allowlisted_tool(&call, Some(root), None, None, "self_check")?;
        thought.actions.push(text(name));
        if result.ok {
            thought.signals.success += 1;
        } else {
            thought.signals.failed += 1;
        }
        thought.signals.explored |= matches!(name, "sandbox_list" | "sandbox_read");
        history.push((call.tool, result.summary, result.output));
    }
    Ok(thought)
}

enum IdleResult {
    Empty,
    Plan,
    Completed(u64, Reflection),
}

fn maybe_dispatch_idle_outreach(
    state_dir: &Path,
    thought: &Reflection,
    coord: &DaemonCoordinator,
    epoch: u64,
) -> Result<Option<DispatchResult>> {
    let finding = choice(&thought.conclusion, "finding", &FINDINGS, "inconclusive");
    if finding == "inconclusive" {
        return Ok(None);
    }
    let hypothesis = choice(&thought.conclusion, "hypothesis", &IDEAS, "stability");
    let next = choice(&thought.conclusion, "next_plan", &NEXT, "inspect");
    let target_thread = std::env::var("AUGUR_OUTREACH_THREAD_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_OUTREACH_THREAD.to_string());
    if validate_thread_id(&target_thread).is_err() {
        return Ok(None);
    }
    let live_requested =
        std::env::var_os("AUGUR_OUTREACH_LIVE").is_some_and(|v| v == "1") && strict_live_gate_open();
    let policy = OutreachPolicy {
        dry_run: !live_requested,
        ..OutreachPolicy::default()
    };
    let summary = format!(
        "Idle check found {} while testing {} ({} ok, {} failed); next step: {}.",
        finding.replace('_', " "),
        hypothesis.replace('_', " "),
        thought.signals.success,
        thought.signals.failed,
        next.replace('_', " ")
    );
    let signal = OutreachSignal {
        category: if finding == "blocked" {
            "host_health".to_string()
        } else {
            "discovery".to_string()
        },
        priority: OutreachPriority::Checkin,
        target_thread,
        fingerprint: format!("idle:{hypothesis}:{finding}:{next}"),
        summary,
    };
    let now_s = now_unix_s();
    let delivery = if live_requested {
        resolve_delivery_from_env()
    } else {
        crate::outreach::OutreachDelivery::None
    };
    let dispatcher = ConsoleOutreachDispatcher::with_delivery(delivery, false, !live_requested)?;
    let (_dec, res) = evaluate_and_dispatch_locked(state_dir, &policy, &signal, now_s, &dispatcher, || {
        // Re-check idleness while holding outreach.lock so Augur never speaks over an active turn.
        coord.idle() && coord.stats().1 == epoch && idle_policy()
    })?;
    Ok(Some(res))
}

// Explicit auto_continue plans take priority. Interactive wake
// increments an epoch so a wake cannot be lost when the condition is cleared.
fn idle_policy() -> bool {
    !is_readonly_gated()
        && std::env::var_os("AUGUR_OWNER_CONTEXT_RO").is_none_or(|v| v == "1" || v == "true")
        && std::env::var_os("AUGUR_ALLOW_PAID_API").is_none_or(|v| v == "0" || v == "false")
}

fn run_idle_plan(
    state: &Path,
    worker: &WorkerServer,
    coord: &DaemonCoordinator,
    epoch: u64,
    timeout: Duration,
) -> Result<bool> {
    let deadline = Instant::now() + timeout;
    let resume = || coord.idle() && coord.stats().1 == epoch && Instant::now() < deadline;
    if !idle_policy() || !resume() {
        return Ok(false);
    }
    let Some(doc) = crate::sandbox::plan::background(state)? else {
        return Ok(false);
    };
    let thread = string(&doc, "thread_id")?;
    if !resume() {
        return Ok(false);
    }
    let steps = worker.idle_batch(thread, &resume);
    if !resume() {
        if coord.stats().1 != epoch || !coord.idle() { return Ok(false); }
        return Err(invalid());
    }
    if let Some(n) = steps {
        crate::team_bus::progress(state, n)?;
        return Ok(true);
    }
    // A hard refusal must not spin on the same plan every idle tick.
    if let Some(latest) = crate::sandbox::plan::load(Some(state), thread)? {
        // A conflict is not permission to mark a newer plan as failed.
        if latest == doc && resume() {
            crate::sandbox::plan::checkpoint(
                state,
                thread,
                &latest,
                0,
                "needs_attention",
                "Background work paused",
                true,
            )?;
        }
    }
    Ok(true)
}

/// Fail-closed pure-Rust resident daemon serving a verified Pass 1B bundle over a `0600` Unix socket.
pub fn run_resident_daemon(cfg: ResidentDaemonConfig) -> Result<JsonValue> {
    require_writable_gate("daemon start")?;
    let status = status_listener(cfg.status_bind.as_deref())?;
    validate_idle_settings(cfg.idle_step_timeout_s, cfg.idle_think_interval_s)?;
    if cfg.spine_dir.as_os_str().is_empty() && !idle_policy() {
        return Err(MonolithError::policy_blocked("unsafe resident idle policy"));
    }
    let idle_socket = cfg.inference_socket.clone().or_else(||
        std::env::var_os(crate::live_spine::ENV_INFERENCE_SOCKET).map(PathBuf::from));
    let url = std::env::var_os(crate::live_spine::ENV_STARTUP_LLM_URL);
    if let Some(raw) = &url {
        crate::live_spine::validate_idle_url(raw.to_str().ok_or_else(invalid)?)?;
    }
    let interval_s = cfg.idle_think_interval_s;
    let enabled = interval_s != 0 && idle_policy() && (idle_socket.is_some() || url.is_some());
    let timeout = Duration::from_secs(cfg.idle_step_timeout_s);
    let think_interval = Duration::from_secs(interval_s);
    let continuity = plane(&cfg.state_dir,EPISODES)?.last;
    plane(&cfg.state_dir,LESSONS)?;
    crate::sandbox::plan::load(Some(&cfg.state_dir),crate::sandbox::plan::IDLE_THREAD)?;
    let sandbox_dir = crate::sandbox::resolve_sandbox_root(cfg.sandbox_dir.as_deref())?;
    let max_steps = match (cfg.max_steps, std::env::var_os("AUGUR_MAX_STEPS")) {
        (Some(n), _) => Some(n),
        (_, Some(raw)) => Some(
            raw.to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| MonolithError::policy_blocked("invalid AUGUR_MAX_STEPS"))?,
        ),
        _ => sandbox_dir
            .as_ref()
            .map(|_| crate::sandbox::DEFAULT_AGENT_MAX_STEPS),
    };
    if max_steps.is_some_and(|n| !(1..=crate::sandbox::HARD_CAP_AGENT_MAX_STEPS).contains(&n)) {
        return Err(MonolithError::policy_blocked("max_steps must be 1..=64"));
    }
    if let Some(root) = &sandbox_dir {
        let state = assert_isolated_store_path(&cfg.state_dir)?;
        if state.starts_with(root) || root.starts_with(&state) {
            return Err(MonolithError::isolation_blocked("separate sandbox and daemon state required"));
        }
    }
    let (verified_spine, mut agent) = resident_backend(&cfg.spine_dir, cfg.inference_socket.as_deref())?;
    if let Some(bundle) = &verified_spine {
        bundle.warm_head_pages();
    }
    let sleep_enabled = cfg.sleep_rsi_enabled && verified_spine.is_some();
    agent.extend(Object::from([
        ("sleep_rsi_enabled".into(), J::Bool(sleep_enabled)),
        ("agent_mode".into(), J::Bool(max_steps.is_some())),
        ("idle_cognition_enabled".into(), J::Bool(enabled)),
        ("idle_think_interval_s".into(), J::Int(interval_s as i64)),
        ("idle_step_timeout_s".into(), J::Int(cfg.idle_step_timeout_s as i64)),
        ("sandbox_dir".into(), sandbox_dir.as_ref().map_or(J::Null, |p| text(&p.to_string_lossy()))),
        ("max_steps".into(), max_steps.map_or(J::Null, |n| J::Int(n as i64))),
    ]));
    for leaf in [
        "active_state.json",
        "state_generations.jsonl",
        "daemon_state.json",
        "idle_consolidation.json",
        "episodes.jsonl",
        "turns.jsonl",
        "augur.lock",
        "daemon.lock",
        progression::SNAPSHOT,
        progression::LEDGER_FILENAME,
    ] {
        private(&cfg.state_dir.join(leaf))?;
    }
    let clean_state = ensure_isolated_dir(&cfg.state_dir)?;

    let sock_path = match cfg.sock_path {
        Some(ref sp) => {
            assert_isolated_store_path(sp)?;
            require(
                !sp.to_string_lossy()
                    .to_ascii_lowercase()
                    .contains("deploy.lock"),
            )?;
            progression::guard_path(sp)?;
            if let Some(p) = sp.parent() {
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(p)?;
            }
            sp.clone()
        }
        None => clean_state.join("daemon.sock"),
    };

    progression::guard_path(&sock_path)?;
    let _lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(clean_state.join("daemon.lock"))?;
    require(_lock.metadata()?.nlink() == 1)?;
    _lock.try_lock().map_err(|_| invalid())?;
    let initial = progression::progress_card(&clean_state)?;
    let prior = {
        let _generation_lock = SovereignFileLock::acquire(&clean_state, false)?;
        current(&clean_state)?.unwrap_or(J::Null)
    };
    if let Ok(meta) = fs::symlink_metadata(&sock_path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
            return Err(MonolithError::isolation_blocked(format!(
                "refusing non-socket or symlink daemon socket path: {}",
                sock_path.display()
            )));
        }
        require(
            UnixStream::connect(&sock_path)
                .is_err_and(|e| e.kind() == std::io::ErrorKind::ConnectionRefused),
        )?;
        fs::remove_file(&sock_path)?;
    }

    let listener = bind_unix_socket_0600(&sock_path)?;
    listener.set_nonblocking(true)?;

    struct SocketGuard(PathBuf, u64);
    impl Drop for SocketGuard {
        fn drop(&mut self) {
            if self
                .0
                .symlink_metadata()
                .is_ok_and(|m| m.file_type().is_socket() && m.ino() == self.1)
            {
                let _ = fs::remove_file(&self.0);
            }
        }
    }
    let _socket = SocketGuard(sock_path.clone(), sock_path.symlink_metadata()?.ino());
    let can_resume = sandbox_dir.is_some()
        && (cfg.inference_socket.is_some()
            || std::env::var_os(crate::live_spine::ENV_INFERENCE_SOCKET).is_some()
            || std::env::var_os(crate::live_spine::ENV_STARTUP_LLM_URL).is_some());
    let worker = WorkerServer::with_spine(
        WorkerConfig {
            state_dir: Some(clean_state.clone()),
            snapshot_dir: None,
            spine_dir: None,
            persist: false,
            check_only: false,
            stream_events: true,
            inference_socket: cfg.inference_socket.clone(),
            sandbox_dir: sandbox_dir.clone(),
            max_steps,
        },
        verified_spine,
    )?;

    let coord = DaemonCoordinator::with_agent(agent);
    let interval = cfg.tick_ms.clamp(25, 60_000);
    let tick = Duration::from_millis(interval);
    let sleep_interval = Duration::from_millis(cfg.sleep_rsi_interval_ms.clamp(25, 3_600_000));
    coord.idle_think_count.store(continuity.count as u64, Ordering::Release);
    let mut pulse = Pulse {
        continuity,
        started: now_unix_s() as i64,
        clock: Instant::now(),
        interval,
        ticks: 0,
        cycle: integer(&prior, "cycle").unwrap_or(0),
        drive: prior
            .get("payload")
            .and_then(|v| v.get("dominant_drive"))
            .and_then(J::as_str)
            .unwrap_or("seeking")
            .to_owned(),
        last_count: 0,
        reflection: String::new(),
        events: Vec::new(),
        level: integer(&initial, "level")?,
    };
    let mut sleep_rsi_ticks = 0u64;
    let mut sleep_rsi_errors = 0u64;
    let connections = AtomicU64::new(0);
    let mut last_sleep = Instant::now();
    if private(&clean_state.join("daemon_state.json"))? {
        let old = read_value(&clean_state.join("daemon_state.json"))?;
        if let Ok(last) = integer(&old, "last_turn_unix") {
            coord.last_turn.store(last.max(0) as u64, Ordering::Release);
        }
    }

    // Make the first RPC safe even before the first scheduled tick or after a legacy restart.
    let first_card = progression::refresh(&clean_state)?;
    if prior.get("payload").and_then(|p| p.get("endocrine"))
        .is_none_or(|h| HORMONES.iter().any(|key| h.get(key).is_none())) {
        (pulse.cycle, pulse.drive) = advance(&clean_state, &first_card, None, false)?;
    }
    pulse.persist(&clean_state, true, &sock_path, &coord, 0)?;
    let busy = AtomicBool::new(false);
    std::thread::scope(|scope| -> Result<()> {
        // Never put socket admission behind disk work, conversation inference or a partial line.
        let accept = scope.spawn(|| -> Result<()> {
            let mut clients: Vec<std::thread::ScopedJoinHandle<'_, ()>> = Vec::new();
            while coord.running.load(Ordering::Acquire) {
                clients.retain(|c| !c.is_finished());
                if cfg
                    .max_connections
                    .is_some_and(|max| connections.load(Ordering::Acquire) as usize >= max)
                {
                    if clients.is_empty() {
                        coord.stop();
                        break;
                    }
                } else if clients.len() < 16 {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            connections.fetch_add(1, Ordering::Relaxed);
                            let accepted = Instant::now();
                            let (c, w, v) = (&coord, &worker, &clean_state);
                            clients.push(scope.spawn(move || {
                                handle_resident_socket_client(accepted, stream, c, w, v)
                            }));
                            continue;
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                            ) => {}
                        Err(e) => {
                            coord.stop();
                            return Err(e.into());
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        });
        // Fixed workers share one nonblocking listener. No per-request thread or user-space queue.
        if let Some(listener) = &status {
            for _ in 0..4 {
                if let Err(e) = std::thread::Builder::new().spawn_scoped(scope, || status_worker(listener, &coord)) {
                    coord.stop();
                    return Err(e.into());
                }
            }
        }
        let mut job: Option<std::thread::ScopedJoinHandle<'_, Result<Option<J>>>> = None;
        let mut background: Option<std::thread::ScopedJoinHandle<'_, Result<IdleResult>>> = None;
        let mut neuron_refresh_limiter = crate::neuron_refresh::RefreshLimiter::new();
        let mut next_think = Instant::now() + think_interval;
        let mut seen_epoch = coord.stats().1;
        let mut next_batch = Instant::now();
        let mut deadline = Instant::now() + tick;
        let result = (|| -> Result<()> {
            let mut wake = false;
            let mut learned = false;
            while coord.running.load(Ordering::Acquire) {
                let observed_epoch = coord.stats().1;
                if observed_epoch != seen_epoch || !coord.idle() {
                    seen_epoch = observed_epoch;
                    next_think = Instant::now() + think_interval;
                }
                if background.as_ref().is_some_and(|job| job.is_finished()) {
                    if let Some(done) = background.take() {
                        match done.join().map_err(|_| invalid())? {
                            Ok(IdleResult::Empty) => (),
                            Ok(IdleResult::Completed(epoch, thought)) => {
                                next_think = Instant::now() + think_interval;
                                if idle_policy() && coord.idle() && coord.stats().1 == epoch {
                                    let card = progression::refresh(&clean_state)?;
                                    let resume = || coord.idle() && coord.stats().1 == epoch;
                                    pulse.continuity = match record(&clean_state, pulse.continuity.count, &thought, pulse.cycle, &resume) {
                                        Ok(row)=>row,
                                        Err(_) if !resume()=>continue,
                                        Err(e)=>return Err(e),
                                    };
                                    (pulse.cycle,pulse.drive) = advance_for(&clean_state, &card, Some(&thought.signals), false, SOURCE)?;
                                    pulse.event("idle_thought", thought.steps as i64);
                                    // Publish to STATUS before the state rename becomes observable.
                                    coord.idle_think_count.store(pulse.continuity.count as u64, Ordering::Release);
                                    pulse.persist(&clean_state, true, &sock_path, &coord, connections.load(Ordering::Acquire) as usize)?;
                                    if coord.idle() && coord.stats().1 == epoch && idle_policy() {
                                        match maybe_dispatch_idle_outreach(&clean_state, &thought, &coord, epoch) {
                                            Ok(Some(res)) => {
                                                if res.audit_error.is_some() {
                                                    pulse.event("outreach_audit_error", 1);
                                                } else if res.status == DispatchStatus::DeliveryError {
                                                    pulse.event("outreach_error", 1);
                                                } else if res.status == DispatchStatus::DeliveryUncertain {
                                                    pulse.event("outreach_uncertain", 1);
                                                } else if res.delivered {
                                                    pulse.event("outreach_delivered", 1);
                                                }
                                            }
                                            Ok(None) => (),
                                            Err(_) => pulse.event("outreach_error", 1),
                                        }
                                    }
                                }
                            }
                            result => {
                                pulse.event(if result.is_ok() { "task_checkpoint" } else { "idle_error" }, 1);
                                next_batch = Instant::now() + Duration::from_secs(15);
                                next_think = Instant::now() + think_interval;
                            }
                        }
                    }
                }
                if let Some(done) = job.take() {
                    if done.is_finished() {
                        match done.join().map_err(|_| invalid())? {
                            Ok(Some(out)) => {
                                sleep_rsi_ticks += 1;
                                pulse.last_count = integer(&out, "corpus_appended")?;
                                learned |= pulse.last_count > 0;
                                pulse.event("distill", pulse.last_count);
                            }
                            Ok(None) => (),
                            Err(_) => {
                                sleep_rsi_errors += 1;
                                pulse.event("distill_error", 0);
                            }
                        }
                    } else {
                        job = Some(done);
                    }
                }
                if Instant::now() >= deadline {
                    let card = progression::refresh(&clean_state)?;
                    pulse.level = integer(&card, "level")?;
                    let turns = clean_state.join("turns.jsonl");
                    if private(&turns)? {
                        coord
                            .last_turn
                            .fetch_max(turns.metadata()?.mtime().max(0) as u64, Ordering::AcqRel);
                    }
                    (pulse.cycle, pulse.drive) =
                        advance(&clean_state, &card, None, std::mem::take(&mut learned))?;
                    pulse.ticks += 1;
                    coord.ticks_completed.store(pulse.ticks, Ordering::Release);
                    if !wake && coord.idle() {
                        pulse.reflect(&clean_state, &coord, &card)?;
                        let nr_outcome =
                            crate::neuron_refresh::maybe_run_idle_refresh(&mut neuron_refresh_limiter);
                        coord.record_neuron_refresh(&nr_outcome);
                        match nr_outcome.status {
                            crate::neuron_refresh::RefreshStatus::Ok => {
                                pulse.event("neuron_refresh", nr_outcome.domains as i64);
                            }
                            crate::neuron_refresh::RefreshStatus::Error => {
                                pulse.event("neuron_refresh_error", 1);
                            }
                            _ => {}
                        }
                        let due = enabled && observed_epoch == coord.stats().1 && Instant::now() >= next_think;
                        if (can_resume || due) && idle_policy() && background.is_none()
                            && Instant::now() >= next_batch
                        {
                            let epoch = observed_epoch;
                            let (dir, w, c) = (&clean_state, &worker, &coord);
                            let (root,sock) = (sandbox_dir.as_deref(),idle_socket.as_deref());
                            if due { next_think = Instant::now() + think_interval; }
                            background = Some(scope.spawn(move || {
                                struct Thinking<'a>(&'a AtomicBool);
                                impl Drop for Thinking<'_> {
                                    fn drop(&mut self) {
                                        self.0.store(false, Ordering::Release);
                                    }
                                }
                                c.background_thinking.store(true, Ordering::Release);
                                let _thinking = Thinking(&c.background_thinking);
                                if can_resume && run_idle_plan(dir,w,c,epoch,timeout)? {
                                    return Ok(IdleResult::Plan);
                                }
                                if !due { return Ok(IdleResult::Empty); }
                                let end = Instant::now() + timeout;
                                let resume = || c.idle() && c.stats().1 == epoch && Instant::now()<end;
                                if !resume() || crate::sandbox::plan::background(dir)?.is_some() {
                                    return Ok(IdleResult::Empty);
                                }
                                let reflection = think(dir,root,sock,&resume);
                                if !resume() { return Ok(IdleResult::Empty); }
                                Ok(IdleResult::Completed(epoch,reflection?))
                            }));
                        }
                    }
                    pulse.persist(
                        &clean_state,
                        true,
                        &sock_path,
                        &coord,
                        connections.load(Ordering::Acquire) as usize,
                    )?;
                    if cfg.max_idle_ticks.is_some_and(|limit| pulse.ticks >= limit) {
                        break;
                    }
                    deadline = Instant::now() + tick;
                    wake = false;
                }
                if sleep_enabled
                    && !wake
                    && job.is_none()
                    && last_sleep.elapsed() >= sleep_interval
                    && coord.idle()
                {
                    last_sleep = Instant::now();
                    job = Some(scope.spawn(|| {
                        if coord.idle() {
                            run_sleep_rsi_daemon_tick(&cfg, &busy)
                        } else {
                            Ok(None)
                        }
                    }));
                }
                let wait = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(20));
                if coord.wait_or_preempt(wait).0 {
                    next_think = Instant::now() + think_interval;
                    wake = true;
                    pulse.persist(
                        &clean_state,
                        true,
                        &sock_path,
                        &coord,
                        connections.load(Ordering::Acquire) as usize,
                    )?;
                }
            }
            Ok(())
        })();
        coord.stop();
        accept.join().map_err(|_| invalid())??;
        if let Some(done) = background {
            let _ = done.join();
        }
        if let Some(done) = job {
            match done.join().map_err(|_| invalid())? {
                Ok(Some(out)) => {
                    sleep_rsi_ticks += 1;
                    pulse.last_count = integer(&out, "corpus_appended")?;
                }
                Ok(None) => (),
                Err(_) => sleep_rsi_errors += 1,
            }
        }
        result
    })?;
    let handled = connections.load(Ordering::Acquire) as usize;
    let ticks = pulse.ticks;
    let pre = coord.stats().1;
    pulse.persist(
        &clean_state,
        false,
        &sock_path,
        &coord,
        handled,
    )?;

    let mut summary = std::collections::BTreeMap::new();
    summary.insert("ok".to_string(), JsonValue::Bool(true));
    summary.insert(
        "runtime".to_string(),
        JsonValue::Str("rust-monolith".to_string()),
    );
    summary.insert("python_runtime_deps".to_string(), JsonValue::Int(0));
    summary.extend(coord.agent.clone());
    summary.insert(
        "connections_handled".to_string(),
        JsonValue::Int(handled as i64),
    );
    summary.insert(
        "sleep_rsi_enabled".to_string(),
        JsonValue::Bool(sleep_enabled),
    );
    summary.insert(
        "sleep_rsi_ticks".to_string(),
        JsonValue::Int(sleep_rsi_ticks as i64),
    );
    summary.insert(
        "sleep_rsi_errors".to_string(),
        JsonValue::Int(sleep_rsi_errors as i64),
    );
    summary.insert("ticks".to_string(), JsonValue::Int(ticks as i64));
    summary.insert("preemptions".to_string(), JsonValue::Int(pre as i64));
    let (refresh_runs, refresh_status, refresh_ts) = coord.neuron_refresh_snapshot();
    summary.insert(
        "neuron_refresh_runs".to_string(),
        JsonValue::Int(refresh_runs as i64),
    );
    summary.insert(
        "neuron_refresh_last_status".to_string(),
        JsonValue::Str(refresh_status.to_string()),
    );
    summary.insert(
        "neuron_refresh_last_ts".to_string(),
        JsonValue::Int(refresh_ts as i64),
    );
    Ok(JsonValue::Object(summary))
}
#[cfg(test)]
mod feelings {
    use super::*;
    use crate::worker::TurnSignals;
    fn card() -> J {
        J::Object(Object::from([("total_xp".into(), J::Int(0))]))
    }
    fn vector(p: &Object) -> Vec<f64> {
        let a = J::Object(p.clone());
        let mut out = readings(&a, "panksepp", DRIVES).unwrap().to_vec();
        out.extend(readings(&a, "endocrine", HORMONES).unwrap());
        out
    }
    #[test]
    fn decay() {
        let mut p = Object::from([(
            "endocrine".into(),
            J::Object(Object::from([
                ("melatonin".into(), J::Float(0.35)),
                ("ghrelin".into(), J::Float(0.27)),
            ])),
        )]);
        let success = TurnSignals {
            success: 4,
            explored: true,
            social: true,
            ..Default::default()
        };
        for cycle in 1..=80 {
            respond(&mut p, &card(), cycle, Some(&success), false).unwrap();
        }
        let peaks = vector(&p);
        assert!(peaks.iter().all(|v| *v > 0.0 && *v < 1.0));
        assert_eq!(p["endocrine"].as_obj().unwrap().len(), 6);
        assert_eq!(p["legacy_endocrine"].get("ghrelin"), Some(&J::Float(0.27)));
        for cycle in 81..=145 {
            respond(&mut p, &card(), cycle, None, false).unwrap();
        }
        let rest = vector(&p);
        assert!(rest[0] < peaks[0] && rest[7] < peaks[7] && rest[9] > peaks[9]);
        let mut moved = [false; 13];
        for cycle in 146..=170 {
            respond(&mut p, &card(), cycle, None, false).unwrap();
            for (i, x) in vector(&p).iter().enumerate() {
                moved[i] |= (*x - rest[i]).abs() > 0.002;
            }
        }
        assert!(moved.iter().all(|x| *x));
    }
    #[test]
    fn profiles() {
        let mut d = [0.1; 7];
        let mut h = [0.1; 6];
        assert_eq!(mood(d, h, 1.0), "calm interest");
        d[2] = 0.85;
        h[5] = 0.9;
        assert!(mood(d, h, 1.0).contains("inventive"));
        assert!(mood(d, h, 1.2).contains("vigilance"));
        d[4] = 0.8;
        assert!(mood(d, h, 1.0).contains("vigilance"));
        let mut p = Object::new();
        respond(&mut p, &card(), 1, None, false).unwrap();
        let mut after = p.clone();
        let mut learned = p.clone();
        respond(&mut learned, &card(), 2, None, true).unwrap();
        assert!(vector(&learned)[7] > vector(&p)[7] + 0.05);
        assert!(vector(&learned)[11] > vector(&p)[11] + 0.03);
        let mut s = TurnSignals {
            success: 1,
            failed: 1,
            ..Default::default()
        };
        respond(&mut p, &card(), 2, Some(&s), false).unwrap();
        s.recovered = true;
        respond(&mut after, &card(), 2, Some(&s), false).unwrap();
        assert!(vector(&after)[7] > vector(&p)[7]);
        assert!(vector(&after)[9] < vector(&p)[9]);
    }
}
