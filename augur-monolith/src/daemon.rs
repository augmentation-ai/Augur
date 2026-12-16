// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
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

pub struct DaemonCoordinator {
    wake_flag: AtomicBool,
    last_turn: AtomicU64,
    delay_ms: AtomicU64,
    active: AtomicU64,
    ticks_completed: AtomicU64,
    preemptions: AtomicU64,
    running: AtomicBool,
    cvar_lock: Mutex<()>,
    cvar: Condvar,
}

impl DaemonCoordinator {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            wake_flag: AtomicBool::new(false),
            last_turn: AtomicU64::new(0),
            delay_ms: AtomicU64::new(0),
            active: AtomicU64::new(0),
            ticks_completed: AtomicU64::new(0),
            preemptions: AtomicU64::new(0),
            running: AtomicBool::new(true),
            cvar_lock: Mutex::new(()),
            cvar: Condvar::new(),
        })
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
    let listener = UnixListener::bind(&sock_path)?;
    fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600))?;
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
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .unwrap_or_else(|_| stream.try_clone().unwrap()),
    );
    let mut line = String::new();
    if reader.read_line(&mut line).is_ok() {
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
    pub inference_socket: Option<PathBuf>,
    pub tick_ms: u64,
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
            state_dir: default_daemon_state(),
            spine_dir: PathBuf::new(),
            sock_path: None,
            inference_socket: None,
            tick_ms: 15_000,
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

/// Config-gated, non-overlapping, zero-LLM continual-learning tick (`team-board` -> `augur-sleep-rsi`).
/// OFF by default; fails closed under `AUG_READONLY_GATE=1`.
pub fn run_sleep_rsi_daemon_tick(
    cfg: &ResidentDaemonConfig,
    busy_flag: &AtomicBool,
) -> Result<Option<JsonValue>> {
    if !cfg.sleep_rsi_enabled {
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
            .unwrap_or_else(|| clean_state.join("team_board.jsonl")),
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

/// Non-mutating check validating isolated `state_dir` and graduated Pass 1B `spine_dir`.
pub fn check_resident_daemon(state_dir: &Path, spine_dir: &Path) -> Result<JsonValue> {
    let clean_state = assert_isolated_store_path(state_dir)?;
    let bundle = verify_pass1b_bundle(spine_dir)?;
    let mut obj = std::collections::BTreeMap::new();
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
    obj.insert("spine".to_string(), bundle.summary_json());
    Ok(JsonValue::Object(obj))
}

/// Non-mutating resident daemon status reader (`O_NOFOLLOW`, read-only safe).
pub fn status_resident_daemon(state_dir: &Path, spine_dir_opt: Option<&Path>) -> Result<JsonValue> {
    let clean_state = assert_isolated_store_path(state_dir)?;
    let sock_path = clean_state.join("daemon.sock");
    let socket_present = fs::symlink_metadata(&sock_path)
        .map(|m| !m.file_type().is_symlink() && m.file_type().is_socket())
        .unwrap_or(false);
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
        let row = read_value(&snapshot)?;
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
fn regulate(map: &mut Object, key: &str, target: f64, delta: f64) -> f64 {
    let old = map.get(key).and_then(J::as_f64).unwrap_or(target);
    let value = ((old * 0.88 + target * 0.12 + delta).clamp(0., 1.) * 10000.).round() / 10000.;
    map.insert(key.into(), J::Float(value));
    value
}
fn advance(dir: &Path, card: &J, interactive: bool) -> Result<(i64, String)> {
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
    let [seek, play, dopa] = progression::modulation(card)?;
    let phase = (cycle % 12) as f64 * std::f64::consts::TAU / 12.;
    let stimulus = if interactive {
        0.95
    } else {
        0.60 + 0.08 * phase.cos()
    };
    let mut dominant = ("", -1.);
    for (name, target, delta) in [
        ("seeking", stimulus, seek),
        ("care", if interactive { 0.8 } else { 0.58 }, 0.),
        ("play", 0.40, play),
        ("fear", 0.12, 0.),
        ("panic", 0.08, 0.),
        ("rage", 0.05, 0.),
        ("lust", 0.10, 0.),
    ] {
        let val = regulate(&mut drives, name, target, delta);
        if val > dominant.1 {
            dominant = (name, val);
        }
    }
    for (name, target, delta) in [
        ("dopamine", stimulus * 0.75, dopa),
        ("serotonin", 0.56, 0.),
        ("cortisol", 0.15, 0.),
        ("norepinephrine", stimulus * 0.6, 0.),
        ("melatonin", 0.45 - 0.15 * phase.sin(), 0.),
        ("ghrelin", 0.28, 0.),
    ] {
        regulate(&mut hormones, name, target, delta);
    }
    let sigma = critical
        .get("branching_sigma_mle")
        .and_then(J::as_f64)
        .unwrap_or(1.);
    critical.insert(
        "branching_sigma_mle".into(),
        J::Float((0.85 * sigma + 0.15 * (0.9 + 0.1 * stimulus)).clamp(0.75, 1.25)),
    );
    critical.insert("alpha_mle".into(), J::Float(1.50 + 0.04 * phase.sin()));
    critical.insert("regime".into(), text("critical"));
    payload.insert("criticality".into(), J::Object(critical));
    payload.insert("panksepp".into(), J::Object(drives));
    payload.insert("endocrine".into(), J::Object(hormones));
    payload.insert("dominant_drive".into(), text(dominant.0));
    payload.insert("level".into(), J::Int(integer(card, "level")?));
    payload.insert("allow_paid_api".into(), J::Bool(false));
    let mut row = Object::from([
        (
            "parent_hash".into(),
            prev.get("block_sha256").cloned().unwrap_or(J::Null),
        ),
        ("cycle".into(), J::Int(cycle)),
        ("logical_ts".into(), J::Int(logical_ts)),
        ("payload".into(), J::Object(payload)),
        ("reason".into(), text("resident_tick")),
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
    Ok((cycle, dominant.0.to_owned()))
}

struct Pulse {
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
        spine: &VerifiedSpineBundle,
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
            ("spine_verified".into(), J::Bool(true)),
            ("spine_run_id".into(), text(&spine.run_id)),
            ("spine_sums_sha256".into(), text(&spine.sums_sha256)),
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
        let path = dir.join("daemon_state.json");
        private(&path)?;
        atomic_write_0600(&path, J::Object(fields).to_json_string().as_bytes())
    }
}

fn handle_resident_socket_client(
    accepted: Instant,
    mut stream: UnixStream,
    coord: &DaemonCoordinator,
    worker: &WorkerServer,
    spine: &VerifiedSpineBundle,
) {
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
        let mut status_obj = std::collections::BTreeMap::new();
        status_obj.insert("ok".to_string(), JsonValue::Bool(true));
        status_obj.insert(
            "runtime".to_string(),
            JsonValue::Str("rust-monolith".to_string()),
        );
        status_obj.insert("python_runtime_deps".to_string(), JsonValue::Int(0));
        status_obj.insert("spine_verified".to_string(), JsonValue::Bool(true));
        status_obj.insert(
            "spine_run_id".to_string(),
            JsonValue::Str(spine.run_id.clone()),
        );
        status_obj.insert("ticks".to_string(), JsonValue::Int(ticks as i64));
        status_obj.insert("preemptions".to_string(), JsonValue::Int(pre as i64));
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
    for out_line in worker.handle_rpc_line(trimmed) {
        if writeln!(stream, "{out_line}").is_err() {
            break;
        }
    }
    let _ = stream.flush();
}

/// Fail-closed pure-Rust resident daemon serving a verified Pass 1B bundle over a `0600` Unix socket.
pub fn run_resident_daemon(cfg: ResidentDaemonConfig) -> Result<JsonValue> {
    require_writable_gate("daemon start")?;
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
    let verified_spine = Arc::new(verify_pass1b_bundle(&cfg.spine_dir)?);
    verified_spine.warm_head_pages();

    let sock_path = match cfg.sock_path {
        Some(ref sp) => {
            assert_isolated_store_path(sp)?;
            require(
                !crate::security::reserved_lock(&sp.to_string_lossy().to_ascii_lowercase()),
            )?;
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

    let listener = UnixListener::bind(&sock_path)?;
    fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600))?;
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
    let worker = WorkerServer::with_spine(
        WorkerConfig {
            state_dir: Some(clean_state.clone()),
            snapshot_dir: None,
            spine_dir: None,
            persist: false,
            check_only: false,
            stream_events: true,
            inference_socket: cfg.inference_socket.clone(),
            ..WorkerConfig::default()
        },
        Some(verified_spine.clone()),
    )?;

    let coord = DaemonCoordinator::new();
    let interval = cfg.tick_ms.clamp(25, 60_000);
    let tick = Duration::from_millis(interval);
    let sleep_interval = Duration::from_millis(cfg.sleep_rsi_interval_ms.clamp(25, 3_600_000));
    let mut pulse = Pulse {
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

    pulse.persist(&clean_state, true, &verified_spine, &sock_path, &coord, 0)?;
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
                            let (c, w, v) = (&coord, &worker, &verified_spine);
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
        let mut job: Option<std::thread::ScopedJoinHandle<'_, Result<Option<J>>>> = None;
        let mut deadline = Instant::now() + tick;
        let result = (|| -> Result<()> {
            let mut wake = false;
            while coord.running.load(Ordering::Acquire) {
                if let Some(done) = job.take() {
                    if done.is_finished() {
                        match done.join().map_err(|_| invalid())? {
                            Ok(Some(out)) => {
                                sleep_rsi_ticks += 1;
                                pulse.last_count = integer(&out, "corpus_appended")?;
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
                        advance(&clean_state, &card, wake || !coord.idle())?;
                    pulse.ticks += 1;
                    coord.ticks_completed.store(pulse.ticks, Ordering::Release);
                    if !wake && coord.idle() {
                        pulse.reflect(&clean_state, &coord, &card)?;
                    }
                    pulse.persist(
                        &clean_state,
                        true,
                        &verified_spine,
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
                if cfg.sleep_rsi_enabled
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
                    wake = true;
                    pulse.persist(
                        &clean_state,
                        true,
                        &verified_spine,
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
        &verified_spine,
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
    summary.insert(
        "spine_run_id".to_string(),
        JsonValue::Str(verified_spine.run_id.clone()),
    );
    summary.insert(
        "connections_handled".to_string(),
        JsonValue::Int(handled as i64),
    );
    summary.insert(
        "sleep_rsi_enabled".to_string(),
        JsonValue::Bool(cfg.sleep_rsi_enabled),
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
    Ok(JsonValue::Object(summary))
}

/// Explicit state configuration takes precedence over the process temp root.
pub fn default_daemon_state() -> PathBuf {
    std::env::var_os("AUGUR_STATE_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("augur-daemon-state"))
}
