// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

#![forbid(unsafe_code)]

//! Deterministic, zero-LLM closed-loop idle-sleep refresh from read-only routing
//! observation traces (`JSONL`) into `augur-memory-turn-planner`'s `heatmap_v1.dat`
//! (`AUGNIDX1`) binary format.
//!
//! Default OFF (`AUGUR_NEURON_REFRESH_ENABLE=1` required). Never invokes an LLM,
//! never touches user/workspace memory stores or frozen weights, and fails closed
//! under `AUG_READONLY_GATE != "0"` without mutating existing outputs.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions, TryLockError};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::security::{
    assert_isolated_store_path, now_unix_s, strict_json_parse, JsonValue, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};

pub const ENV_NEURON_REFRESH_ENABLE: &str = "AUGUR_NEURON_REFRESH_ENABLE";
pub const ENV_NEURON_TRACE_PATH: &str = "AUGUR_NEURON_TRACE_PATH";
pub const ENV_NEURON_HEATMAP_OUT: &str = "AUGUR_NEURON_HEATMAP_OUT";
pub const ENV_NEURON_REFRESH_MIN_INTERVAL_SECS: &str = "AUGUR_NEURON_REFRESH_MIN_INTERVAL_SECS";

pub const STORE_MAGIC: &str = "AUGNIDX1";
const ABSENT_CLUSTER_SENTINEL: &str = "~";
pub const MAX_TRACE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_TRACE_LINE_BYTES: usize = 16_384;
pub const MAX_TRACE_RECORDS: usize = 65_536;
pub const MAX_STORE_BYTES: usize = 1_048_576;
pub const MAX_DOMAINS: usize = 64;
pub const MAX_EXPERTS_PER_DOMAIN: usize = 64;
pub const MAX_EXPERTS_PER_RECORD: usize = 256;
pub const DEFAULT_MIN_INTERVAL_SECS: u64 = 300;
pub const MIN_INTERVAL_SECS_LOWER: u64 = 10;
pub const MIN_INTERVAL_SECS_UPPER: u64 = 86_400;

const DECAY_NUM: u32 = 7;
const DECAY_DEN: u32 = 8;
const HIT_BOOST_Q16: u16 = 8_192;
const INITIAL_HIT_Q16: u16 = 32_768;

#[cfg(target_os = "macos")]
const O_NONBLOCK_FLAG: i32 = 0x0004;
#[cfg(not(target_os = "macos"))]
const O_NONBLOCK_FLAG: i32 = 0o4000;
#[cfg(target_os = "macos")]
const O_DIRECTORY_FLAG: i32 = 0x10_0000;
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
const O_DIRECTORY_FLAG: i32 = 0o40_000;
#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
const O_DIRECTORY_FLAG: i32 = 0o200_000;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);
static PUBLISH_MUTEX: Mutex<()> = Mutex::new(());

struct PublishGuard<'a> {
    lock_file: Option<fs::File>,
    _in_proc: MutexGuard<'a, ()>,
}

impl Drop for PublishGuard<'_> {
    fn drop(&mut self) {
        if let Some(f) = self.lock_file.take() {
            let _ = f.unlock();
        }
    }
}

fn publish_lock_path(checked_out: &Path) -> Result<(PathBuf, PathBuf)> {
    let parent = checked_out
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("output path missing parent"))?
        .to_path_buf();
    let fname = checked_out
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && !s.starts_with('.'))
        .ok_or_else(|| MonolithError::isolation_blocked("invalid output filename"))?;
    Ok((parent.clone(), parent.join(format!(".{fname}.publish.lock"))))
}

fn verify_lock_file_descriptor(lock_path: &Path, f: &fs::File) -> Result<()> {
    let fmeta = f.metadata()?;
    if !fmeta.file_type().is_file()
        || fmeta.nlink() != 1
        || (fmeta.mode() & 0o022) != 0
        || fmeta.uid() != current_euid()?
    {
        return Err(MonolithError::isolation_blocked(format!(
            "unsafe publish lock object refused: {}",
            lock_path.display()
        )));
    }
    let pmeta = fs::symlink_metadata(lock_path).map_err(MonolithError::io_error_from)?;
    if pmeta.file_type().is_symlink()
        || !pmeta.file_type().is_file()
        || (pmeta.dev(), pmeta.ino()) != (fmeta.dev(), fmeta.ino())
    {
        return Err(MonolithError::isolation_blocked(format!(
            "publish lock identity check failed: {}",
            lock_path.display()
        )));
    }
    Ok(())
}

fn open_verified_lock_file(lock_path: &Path) -> Result<fs::File> {
    let euid = current_euid()?;
    for _ in 0..3 {
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK_FLAG)
            .mode(0o600)
            .open(lock_path)
        {
            Ok(f) => {
                verify_lock_file_descriptor(lock_path, &f)?;
                return Ok(f);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let lmeta = fs::symlink_metadata(lock_path).map_err(|err| {
                    MonolithError::isolation_blocked(format!(
                        "publish lock stat failed {}: {err}",
                        lock_path.display()
                    ))
                })?;
                if lmeta.file_type().is_symlink()
                    || !lmeta.file_type().is_file()
                    || lmeta.nlink() != 1
                    || (lmeta.mode() & 0o022) != 0
                    || lmeta.uid() != euid
                {
                    return Err(MonolithError::isolation_blocked(format!(
                        "refusing symlink, FIFO, or non-regular publish lock: {}",
                        lock_path.display()
                    )));
                }
                match OpenOptions::new()
                    .read(true)
                    .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK_FLAG)
                    .open(lock_path)
                {
                    Ok(f) => {
                        verify_lock_file_descriptor(lock_path, &f)?;
                        return Ok(f);
                    }
                    Err(open_err) if open_err.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(open_err) => return Err(MonolithError::io_error_from(open_err)),
                }
            }
            Err(e) => return Err(MonolithError::io_error_from(e)),
        }
    }
    Err(MonolithError::isolation_blocked(format!(
        "publish lock open raced repeatedly: {}",
        lock_path.display()
    )))
}

fn validate_trace_before_lock(trace_path: &Path, out_path: &Path) -> Result<()> {
    let (trace_checked, trace_meta, out_checked, _) =
        validate_distinct_io_paths(trace_path, out_path)?;
    if trace_meta.file_type().is_symlink()
        || !trace_meta.file_type().is_file()
        || trace_meta.nlink() != 1
        || (trace_meta.mode() & 0o002) != 0
        || trace_meta.uid() != current_euid()?
    {
        return Err(MonolithError::isolation_blocked(format!(
            "unsafe trace file refused: {}",
            trace_checked.display()
        )));
    }
    let trace_parent = trace_checked
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("trace path missing parent"))?;
    validate_safe_parent_dir(trace_parent)?;

    let (_, lock_path) = publish_lock_path(&out_checked)?;
    if trace_checked == lock_path {
        return Err(MonolithError::isolation_blocked(format!(
            "refusing aliased trace and publish lock paths: {}",
            lock_path.display()
        )));
    }
    match fs::symlink_metadata(&lock_path) {
        Ok(lmeta) => {
            if (lmeta.dev(), lmeta.ino()) == (trace_meta.dev(), trace_meta.ino()) {
                return Err(MonolithError::isolation_blocked(format!(
                    "refusing trace sharing device/inode with publish lock: {}",
                    lock_path.display()
                )));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(MonolithError::io_error_from(e)),
    }
    Ok(())
}

fn acquire_publish_lock(out_path: &Path) -> Result<PublishGuard<'static>> {
    let (checked, _) = check_isolated_path_strict(out_path, false)?;
    let (parent, lock_path) = publish_lock_path(&checked)?;

    let in_proc = PUBLISH_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _ = ensure_safe_out_parent_fd(&parent)?;
    let lock_file = open_verified_lock_file(&lock_path)?;
    let deadline = Instant::now() + Duration::from_millis(1_000);

    loop {
        match lock_file.try_lock() {
            Ok(()) => {
                return Ok(PublishGuard {
                    lock_file: Some(lock_file),
                    _in_proc: in_proc,
                });
            }
            Err(TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(MonolithError::new(
                        "io_error",
                        format!("cooperating publish lock busy for {}", checked.display()),
                    ));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(TryLockError::Error(e)) => return Err(MonolithError::io_error_from(e)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshStatus {
    Disabled,
    Cooldown,
    ReadonlyGated,
    Ok,
    Error,
}

impl RefreshStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Cooldown => "cooldown",
            Self::ReadonlyGated => "readonly_gated",
            Self::Ok => "ok",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshOutcome {
    pub status: RefreshStatus,
    pub ts_unix: u64,
    pub records_processed: usize,
    pub domains: usize,
    pub bytes_written: usize,
}

impl RefreshOutcome {
    const fn skipped(status: RefreshStatus, ts_unix: u64) -> Self {
        Self {
            status,
            ts_unix,
            records_processed: 0,
            domains: 0,
            bytes_written: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NeuronRefreshConfig {
    pub enabled: bool,
    pub trace_path: PathBuf,
    pub heatmap_out: PathBuf,
    pub min_interval_secs: u64,
}

#[derive(Debug, Default)]
pub struct RefreshLimiter {
    last_attempt: Option<Instant>,
}

impl RefreshLimiter {
    pub fn new() -> Self {
        Self { last_attempt: None }
    }

    pub fn is_due(&self, now: Instant, min_interval: Duration) -> bool {
        self.last_attempt
            .is_none_or(|prev| now.saturating_duration_since(prev) >= min_interval)
    }

    pub fn mark_attempt(&mut self, now: Instant) {
        self.last_attempt = Some(now);
    }
}

/// Return true strictly when `AUGUR_NEURON_REFRESH_ENABLE` equals `"1"`.
pub fn is_enabled_from_env() -> bool {
    std::env::var_os(ENV_NEURON_REFRESH_ENABLE).is_some_and(|v| v == "1")
}

/// Strict write gate for neuron heatmap refresh: permits writes ONLY when
/// `AUG_READONLY_GATE` is set to exact `"0"`.
pub fn write_gate_open() -> bool {
    std::env::var_os("AUG_READONLY_GATE").is_some_and(|v| v == "0")
}

fn parse_min_interval_from_env() -> Result<u64> {
    match std::env::var_os(ENV_NEURON_REFRESH_MIN_INTERVAL_SECS) {
        None => Ok(DEFAULT_MIN_INTERVAL_SECS),
        Some(raw) => {
            let s = raw
                .to_str()
                .ok_or_else(|| MonolithError::invalid_input("non-utf8 refresh interval"))?
                .trim();
            if s.is_empty() {
                return Ok(DEFAULT_MIN_INTERVAL_SECS);
            }
            let parsed = s
                .parse::<u64>()
                .map_err(|_| MonolithError::invalid_input("invalid refresh min interval secs"))?;
            Ok(parsed.clamp(MIN_INTERVAL_SECS_LOWER, MIN_INTERVAL_SECS_UPPER))
        }
    }
}

fn env_required_abs_path(var: &str) -> Result<PathBuf> {
    let raw = std::env::var_os(var).ok_or_else(|| {
        MonolithError::invalid_input(format!("missing required env var {var}"))
    })?;
    let s = raw
        .to_str()
        .ok_or_else(|| MonolithError::isolation_blocked(format!("non-utf8 path in {var}")))?;
    if s.is_empty() || !s.starts_with('/') {
        return Err(MonolithError::isolation_blocked(format!(
            "{var} must be a non-empty absolute path"
        )));
    }
    assert_isolated_store_path(s)
}

fn config_from_env() -> Result<Option<NeuronRefreshConfig>> {
    if !is_enabled_from_env() {
        return Ok(None);
    }
    let trace_path = env_required_abs_path(ENV_NEURON_TRACE_PATH)?;
    let heatmap_out = env_required_abs_path(ENV_NEURON_HEATMAP_OUT)?;
    let min_interval_secs = parse_min_interval_from_env()?;
    Ok(Some(NeuronRefreshConfig {
        enabled: true,
        trace_path,
        heatmap_out,
        min_interval_secs,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExpertHeat {
    layer: u16,
    expert_id: u32,
    score_q16: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DomainHeatEntry {
    domain_id: String,
    neuron_index_table: String,
    vocab_shortlist_cluster: Option<String>,
    domain_hits: u64,
    experts: Vec<ExpertHeat>,
}

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub fn validate_domain_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 32
        || !id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        return Err(MonolithError::invalid_input(format!(
            "invalid domain_id: {id}"
        )));
    }
    Ok(())
}

pub fn validate_cluster_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 48
        || !id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
    {
        return Err(MonolithError::invalid_input(format!(
            "invalid cluster_id: {id}"
        )));
    }
    Ok(())
}

/// Deterministic zero-LLM mapping from trace observation `id` to valid Turn Planner domain ID
/// when optional `domain` field is omitted.
pub fn map_observation_domain(id: &str, explicit_domain: Option<&str>) -> Result<String> {
    if let Some(dom) = explicit_domain {
        validate_domain_id(dom)?;
        return Ok(dom.to_owned());
    }
    let low = id.to_ascii_lowercase();
    let has_prefix = |p: &str| {
        low.strip_prefix(p)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(|c: char| c.is_ascii_digit() || c == '_' || c == '-'))
    };
    if has_prefix("rs") || has_prefix("rust") {
        return Ok("rust_systems".to_owned());
    }
    if has_prefix("math") || has_prefix("code") {
        return Ok("code_math".to_owned());
    }
    if has_prefix("json") || has_prefix("tool") {
        return Ok("tool_json".to_owned());
    }
    if has_prefix("chat") {
        return Ok("chat_short".to_owned());
    }
    if has_prefix("gen") || has_prefix("general") {
        return Ok("general".to_owned());
    }
    let bucket = fnv1a_64(id.as_bytes()) % 16;
    Ok(format!("domain_{bucket:02}"))
}

fn current_euid() -> Result<u32> {
    Ok(fs::metadata("/proc/self")?.uid())
}

fn validate_safe_parent_dir(dir: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(dir).map_err(|e| {
        MonolithError::isolation_blocked(format!("parent dir stat failed {}: {e}", dir.display()))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(MonolithError::isolation_blocked(format!(
            "unsafe symlink or non-dir parent: {}",
            dir.display()
        )));
    }
    if (meta.mode() & 0o022) != 0 {
        return Err(MonolithError::isolation_blocked(format!(
            "refusing writable group/world directory: {}",
            dir.display()
        )));
    }
    if meta.uid() != current_euid()? {
        return Err(MonolithError::isolation_blocked(format!(
            "parent dir owner mismatch: {}",
            dir.display()
        )));
    }
    Ok(())
}

fn check_isolated_path_strict(raw: &Path, must_exist: bool) -> Result<(PathBuf, Option<fs::Metadata>)> {
    if !raw.is_absolute() {
        return Err(MonolithError::isolation_blocked("store path must be absolute"));
    }
    let checked = assert_isolated_store_path(raw)?;
    let mut cur = PathBuf::new();
    let mut comps = checked.components().peekable();
    while let Some(comp) = comps.next() {
        cur.push(comp.as_os_str());
        if matches!(comp, std::path::Component::RootDir) {
            continue;
        }
        let is_last = comps.peek().is_none();
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MonolithError::isolation_blocked(format!(
                        "symlink component refused: {}",
                        cur.display()
                    )));
                }
                if !is_last && !meta.file_type().is_dir() {
                    return Err(MonolithError::isolation_blocked(format!(
                        "non-directory ancestor refused: {}",
                        cur.display()
                    )));
                }
                if is_last {
                    return Ok((checked, Some(meta)));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if must_exist {
                    return Err(MonolithError::isolation_blocked(format!(
                        "missing store path {}: {e}",
                        cur.display()
                    )));
                }
                return Ok((checked, None));
            }
            Err(e) => {
                return Err(MonolithError::io_error_from(e));
            }
        }
    }
    Ok((checked, None))
}

fn validate_distinct_io_paths(
    trace_path: &Path,
    out_path: &Path,
) -> Result<(PathBuf, fs::Metadata, PathBuf, Option<fs::Metadata>)> {
    let (trace_checked, trace_meta_opt) = check_isolated_path_strict(trace_path, true)?;
    let trace_meta = trace_meta_opt.ok_or_else(|| {
        MonolithError::isolation_blocked(format!("missing trace path: {}", trace_checked.display()))
    })?;
    let (out_checked, out_meta_opt) = check_isolated_path_strict(out_path, false)?;
    if trace_checked == out_checked {
        return Err(MonolithError::isolation_blocked(format!(
            "refusing aliased trace and heatmap paths: {}",
            out_checked.display()
        )));
    }
    if let Some(ref out_meta) = out_meta_opt {
        if out_meta.file_type().is_symlink()
            || !out_meta.file_type().is_file()
            || out_meta.nlink() != 1
        {
            return Err(MonolithError::isolation_blocked(format!(
                "refusing symlink, non-regular, or hardlinked output: {}",
                out_checked.display()
            )));
        }
        if (out_meta.dev(), out_meta.ino()) == (trace_meta.dev(), trace_meta.ino()) {
            return Err(MonolithError::isolation_blocked(format!(
                "refusing output sharing device/inode with trace: {}",
                out_checked.display()
            )));
        }
    }
    Ok((trace_checked, trace_meta, out_checked, out_meta_opt))
}

fn read_trace_safe(trace_path: &Path) -> Result<(String, (u64, u64))> {
    let (checked, lmeta_opt) = check_isolated_path_strict(trace_path, true)?;
    let lmeta = lmeta_opt.ok_or_else(|| {
        MonolithError::isolation_blocked(format!("missing trace path: {}", checked.display()))
    })?;
    let parent = checked
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("trace path missing parent"))?;
    validate_safe_parent_dir(parent)?;

    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return Err(MonolithError::isolation_blocked(format!(
            "non-regular or symlink trace refused: {}",
            checked.display()
        )));
    }
    if lmeta.nlink() != 1 {
        return Err(MonolithError::isolation_blocked(
            "hardlinked trace file refused",
        ));
    }
    if (lmeta.mode() & 0o002) != 0 {
        return Err(MonolithError::isolation_blocked(
            "world-writable trace file refused",
        ));
    }
    if lmeta.len() > MAX_TRACE_BYTES as u64 {
        return Err(MonolithError::invalid_input(format!(
            "trace exceeds max bytes ({} > {MAX_TRACE_BYTES})",
            lmeta.len()
        )));
    }

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK_FLAG)
        .open(&checked)?;
    let fmeta = file.metadata()?;
    if !fmeta.is_file()
        || (fmeta.dev(), fmeta.ino()) != (lmeta.dev(), lmeta.ino())
        || fmeta.nlink() != 1
        || (fmeta.mode() & 0o002) != 0
    {
        return Err(MonolithError::isolation_blocked(
            "trace descriptor identity or permissions failed verification",
        ));
    }
    if fmeta.len() > MAX_TRACE_BYTES as u64 {
        return Err(MonolithError::invalid_input("trace exceeds 4 MiB cap"));
    }

    let mut raw = Vec::with_capacity((fmeta.len() as usize).min(MAX_TRACE_BYTES));
    file.take(MAX_TRACE_BYTES as u64 + 1)
        .read_to_end(&mut raw)?;
    if raw.len() > MAX_TRACE_BYTES {
        return Err(MonolithError::invalid_input("trace exceeded 4 MiB read cap"));
    }
    let text = String::from_utf8(raw)
        .map_err(|_| MonolithError::invalid_input("trace file must be valid UTF-8"))?;
    Ok((text, (fmeta.dev(), fmeta.ino())))
}

struct ParsedObservation {
    domain_id: String,
    cluster: Option<String>,
    experts: Vec<(u16, u32)>,
}

fn validate_strict_json_lexemes(raw: &str) -> Result<()> {
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'"' {
                in_str = false;
                i += 1;
            } else if b == b'\\' {
                i += 1;
                let esc = *bytes
                    .get(i)
                    .ok_or_else(|| MonolithError::invalid_input("unterminated JSON escape"))?;
                i += 1;
                if esc == b'u' {
                    let hex = bytes
                        .get(i..i + 4)
                        .ok_or_else(|| MonolithError::invalid_input("short \\u escape"))?;
                    if !hex.iter().all(u8::is_ascii_hexdigit) {
                        return Err(MonolithError::invalid_input("non-hex \\u escape"));
                    }
                    i += 4;
                }
            } else if b < 0x20 {
                return Err(MonolithError::invalid_input(
                    "unescaped control byte in JSON string",
                ));
            } else {
                i += 1;
            }
        } else if b == b'"' {
            in_str = true;
            i += 1;
        } else if b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r') {
            return Err(MonolithError::invalid_input(
                "non-RFC8259 whitespace or control byte in JSON",
            ));
        } else if b == 0x7f {
            return Err(MonolithError::invalid_input("DEL byte in JSON"));
        } else {
            i += 1;
        }
    }
    Ok(())
}

fn parse_trace_line(line: &str) -> Result<ParsedObservation> {
    if line.is_empty() || line.len() > MAX_TRACE_LINE_BYTES || line.contains('\0') {
        return Err(MonolithError::invalid_input(
            "empty, NUL-containing, or oversized JSONL line",
        ));
    }
    validate_strict_json_lexemes(line)?;
    let val = strict_json_parse(line)?;
    let obj = val
        .as_obj()
        .ok_or_else(|| MonolithError::invalid_input("JSONL record must be object"))?;
    for key in obj.keys() {
        if !matches!(key.as_str(), "id" | "domain" | "cluster" | "experts") {
            return Err(MonolithError::invalid_input(format!(
                "unexpected JSONL field: {key}"
            )));
        }
    }

    let id = obj
        .get("id")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| MonolithError::invalid_input("missing string id"))?;
    if id.is_empty() || id.len() > 128 || id.bytes().any(|b| b < 32 || b == 127) {
        return Err(MonolithError::invalid_input("invalid observation id"));
    }

    let explicit_domain = match obj.get("domain") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Str(s)) => Some(s.as_str()),
        Some(_) => return Err(MonolithError::invalid_input("invalid domain type")),
    };
    let domain_id = map_observation_domain(id, explicit_domain)?;

    let cluster = match obj.get("cluster") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Str(s)) => {
            validate_cluster_id(s)?;
            Some(s.clone())
        }
        Some(_) => return Err(MonolithError::invalid_input("invalid cluster type")),
    };

    let experts_arr = match obj.get("experts") {
        Some(JsonValue::Array(arr)) => arr,
        _ => return Err(MonolithError::invalid_input("missing experts array")),
    };
    if experts_arr.is_empty() || experts_arr.len() > MAX_EXPERTS_PER_RECORD {
        return Err(MonolithError::invalid_input(
            "experts count out of range 1..=256",
        ));
    }

    let mut experts = Vec::with_capacity(experts_arr.len());
    for pair_val in experts_arr {
        let Some(pair) = (match pair_val {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }) else {
            return Err(MonolithError::invalid_input("expert entry must be [layer, expert]"));
        };
        if pair.len() != 2 {
            return Err(MonolithError::invalid_input(
                "expert pair must have length 2",
            ));
        }
        let layer_i = pair[0]
            .as_i64()
            .ok_or_else(|| MonolithError::invalid_input("layer must be integer"))?;
        let exp_i = pair[1]
            .as_i64()
            .ok_or_else(|| MonolithError::invalid_input("expert_id must be integer"))?;
        let layer = u16::try_from(layer_i)
            .map_err(|_| MonolithError::invalid_input("layer out of u16 bounds"))?;
        let expert_id = u32::try_from(exp_i)
            .map_err(|_| MonolithError::invalid_input("expert_id out of u32 bounds"))?;
        experts.push((layer, expert_id));
    }

    Ok(ParsedObservation {
        domain_id,
        cluster,
        experts,
    })
}

fn apply_observation(
    domains: &mut BTreeMap<String, DomainHeatEntry>,
    obs: &ParsedObservation,
) -> Result<()> {
    validate_domain_id(&obs.domain_id)?;
    if let Some(c) = obs.cluster.as_deref() {
        validate_cluster_id(c)?;
    }

    let entry = domains
        .entry(obs.domain_id.clone())
        .or_insert_with(|| DomainHeatEntry {
            domain_id: obs.domain_id.clone(),
            neuron_index_table: format!("{STORE_MAGIC}:{}", obs.domain_id),
            vocab_shortlist_cluster: None,
            domain_hits: 0,
            experts: Vec::new(),
        });

    entry.domain_hits = entry.domain_hits.saturating_add(1);
    if let Some(c) = obs.cluster.as_deref() {
        entry.vocab_shortlist_cluster = Some(c.to_owned());
    }

    let mut map: BTreeMap<(u16, u32), u16> = BTreeMap::new();
    for exp in &entry.experts {
        let decayed = ((u32::from(exp.score_q16) * DECAY_NUM) / DECAY_DEN) as u16;
        if decayed > 0 {
            map.insert((exp.layer, exp.expert_id), decayed);
        }
    }
    for &(layer, expert_id) in &obs.experts {
        let next = match map.get(&(layer, expert_id)) {
            Some(&cur) => cur.saturating_add(HIT_BOOST_Q16),
            None => INITIAL_HIT_Q16,
        };
        map.insert((layer, expert_id), next);
    }

    let mut experts: Vec<ExpertHeat> = map
        .into_iter()
        .map(|((layer, expert_id), score_q16)| ExpertHeat {
            layer,
            expert_id,
            score_q16,
        })
        .collect();
    experts.sort_by(|a, b| {
        b.score_q16
            .cmp(&a.score_q16)
            .then_with(|| a.layer.cmp(&b.layer))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
    experts.truncate(MAX_EXPERTS_PER_DOMAIN);
    entry.experts = experts;

    while domains.len() > MAX_DOMAINS {
        let victim = domains
            .values()
            .filter(|d| d.domain_id != obs.domain_id)
            .min_by(|a, b| {
                a.domain_hits
                    .cmp(&b.domain_hits)
                    .then_with(|| b.domain_id.cmp(&a.domain_id))
            })
            .map(|d| d.domain_id.clone());
        match victim {
            Some(k) => {
                domains.remove(&k);
            }
            None => break,
        }
    }

    Ok(())
}

/// Parse JSONL observations strictly and build exact `AUGNIDX1` `heatmap_v1.dat` bytes.
pub fn build_heatmap_from_jsonl(jsonl: &str) -> Result<(Vec<u8>, usize, usize)> {
    if jsonl.len() > MAX_TRACE_BYTES {
        return Err(MonolithError::invalid_input("trace exceeds 4 MiB limit"));
    }
    let mut domains: BTreeMap<String, DomainHeatEntry> = BTreeMap::new();
    let mut count = 0usize;
    let has_trailing_nl = jsonl.ends_with('\n');
    let body_input = jsonl.strip_suffix('\n').unwrap_or(jsonl);
    let mut raw_lines = body_input.split('\n').peekable();
    while let Some(raw_line) = raw_lines.next() {
        let has_nl_terminator = raw_lines.peek().is_some() || has_trailing_nl;
        let line = if has_nl_terminator {
            raw_line.strip_suffix('\r').unwrap_or(raw_line)
        } else {
            raw_line
        };
        if count >= MAX_TRACE_RECORDS {
            return Err(MonolithError::invalid_input(format!(
                "trace exceeds max record count {MAX_TRACE_RECORDS}"
            )));
        }
        let obs = parse_trace_line(line)?;
        apply_observation(&mut domains, &obs)?;
        count += 1;
    }
    if count == 0 || domains.is_empty() {
        return Err(MonolithError::invalid_input("empty trace refused"));
    }

    let mut body = String::new();
    body.push_str(STORE_MAGIC);
    body.push('\n');
    for entry in domains.values().take(MAX_DOMAINS) {
        let cluster = entry
            .vocab_shortlist_cluster
            .as_deref()
            .unwrap_or(ABSENT_CLUSTER_SENTINEL);
        body.push_str(&format!(
            "D\t{}\t{}\t{}\t{}\n",
            entry.domain_id, entry.neuron_index_table, cluster, entry.domain_hits
        ));
        for exp in entry.experts.iter().take(MAX_EXPERTS_PER_DOMAIN) {
            body.push_str(&format!(
                "E\t{}\t{}\t{}\t{}\n",
                entry.domain_id, exp.layer, exp.expert_id, exp.score_q16
            ));
        }
    }
    let digest = fnv1a_64(body.as_bytes());
    body.push_str(&format!("CRC:{digest:016x}\n"));
    let encoded = body.into_bytes();
    if encoded.len() > MAX_STORE_BYTES {
        return Err(MonolithError::invalid_input(format!(
            "encoded heatmap exceeds max store bytes ({} > {MAX_STORE_BYTES})",
            encoded.len()
        )));
    }
    Ok((encoded, count, domains.len()))
}

fn ensure_safe_out_parent_fd(parent: &Path) -> Result<fs::File> {
    match fs::symlink_metadata(parent) {
        Ok(_) => validate_safe_parent_dir(parent)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)?;
            let checked = assert_isolated_store_path(parent)?;
            fs::set_permissions(&checked, fs::Permissions::from_mode(0o700))?;
            validate_safe_parent_dir(&checked)?;
        }
        Err(e) => return Err(MonolithError::io_error_from(e)),
    }
    let dir_fd = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_DIRECTORY_FLAG)
        .open(parent)?;
    let dmeta = dir_fd.metadata()?;
    let pmeta = fs::symlink_metadata(parent)?;
    if !dmeta.is_dir()
        || (dmeta.dev(), dmeta.ino()) != (pmeta.dev(), pmeta.ino())
        || (dmeta.mode() & 0o022) != 0
        || dmeta.uid() != current_euid()?
    {
        return Err(MonolithError::isolation_blocked(format!(
            "parent dir descriptor verification failed: {}",
            parent.display()
        )));
    }
    Ok(dir_fd)
}

trait IoCompat {
    fn io_error_from(e: std::io::Error) -> Self;
}

impl IoCompat for MonolithError {
    fn io_error_from(e: std::io::Error) -> Self {
        Self::new("io_error", e.to_string())
    }
}

fn backup_prior_0600(
    checked: &Path,
    orig: &fs::Metadata,
    bak: &Path,
) -> Result<(fs::Metadata, u32)> {
    let orig_mode = orig.mode() & 0o777;
    let src_file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK_FLAG)
        .open(checked)?;
    let src_meta = src_file.metadata()?;
    if !src_meta.file_type().is_file()
        || (src_meta.dev(), src_meta.ino()) != (orig.dev(), orig.ino())
        || src_meta.nlink() != 1
    {
        return Err(MonolithError::isolation_blocked(format!(
            "prior output identity or link count changed before backup: {}",
            checked.display()
        )));
    }
    if src_meta.len() > MAX_STORE_BYTES as u64 {
        return Err(MonolithError::invalid_input(format!(
            "prior output exceeds max backup bytes ({} > {MAX_STORE_BYTES})",
            src_meta.len()
        )));
    }
    let mut prior_bytes = Vec::with_capacity((src_meta.len() as usize).min(MAX_STORE_BYTES));
    (&src_file)
        .take(MAX_STORE_BYTES as u64 + 1)
        .read_to_end(&mut prior_bytes)?;
    if prior_bytes.len() > MAX_STORE_BYTES {
        return Err(MonolithError::invalid_input(
            "prior output exceeded max backup read cap",
        ));
    }
    let end_meta = src_file.metadata()?;
    if (end_meta.dev(), end_meta.ino(), end_meta.len(), end_meta.nlink())
        != (src_meta.dev(), src_meta.ino(), src_meta.len(), 1)
        || prior_bytes.len() as u64 != end_meta.len()
    {
        return Err(MonolithError::isolation_blocked(format!(
            "prior output changed while reading backup: {}",
            checked.display()
        )));
    }
    drop(src_file);

    let mut bak_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .mode(0o600)
        .open(bak)?;
    let write_res = (|| -> std::io::Result<fs::Metadata> {
        bak_file.write_all(&prior_bytes)?;
        bak_file.flush()?;
        bak_file.set_permissions(fs::Permissions::from_mode(0o600))?;
        bak_file.sync_all()?;
        bak_file.metadata()
    })();
    let bmeta = match write_res {
        Ok(m) => {
            drop(bak_file);
            m
        }
        Err(err) => {
            drop(bak_file);
            let _ = fs::remove_file(bak);
            return Err(err.into());
        }
    };
    if !bmeta.file_type().is_file()
        || (bmeta.mode() & 0o777) != 0o600
        || bmeta.nlink() != 1
        || bmeta.len() != prior_bytes.len() as u64
    {
        let _ = fs::remove_file(bak);
        return Err(MonolithError::isolation_blocked(
            "prior generation backup copy failed verification",
        ));
    }
    Ok((bmeta, orig_mode))
}

fn prepare_backup_for_restore(bak: &Path, bmeta: &fs::Metadata, orig_mode: u32) -> Result<()> {
    let bak_file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK_FLAG)
        .open(bak)?;
    let cur = bak_file.metadata()?;
    if !cur.file_type().is_file()
        || (cur.dev(), cur.ino()) != (bmeta.dev(), bmeta.ino())
        || cur.nlink() != 1
        || cur.len() != bmeta.len()
    {
        return Err(MonolithError::isolation_blocked(format!(
            "backup copy identity verification failed before restore: {}",
            bak.display()
        )));
    }
    if orig_mode != 0o600 {
        bak_file.set_permissions(fs::Permissions::from_mode(orig_mode))?;
        bak_file.sync_all()?;
    }
    Ok(())
}

fn atomic_publish_0600_locked(
    out_path: &Path,
    encoded: &[u8],
    trace_dev_ino: Option<(u64, u64)>,
) -> Result<()> {
    if !write_gate_open() {
        return Err(MonolithError::readonly_blocked(
            "AUG_READONLY_GATE != 0 blocks neuron heatmap publication",
        ));
    }
    let (checked, out_meta_opt) = check_isolated_path_strict(out_path, false)?;
    let parent = checked
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("output path missing parent"))?;
    let fname = checked
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && !s.starts_with('.'))
        .ok_or_else(|| MonolithError::isolation_blocked("invalid output filename"))?;

    let dir_fd = ensure_safe_out_parent_fd(parent)?;

    let prior_meta = match fs::symlink_metadata(&checked) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() || meta.nlink() != 1 {
                return Err(MonolithError::isolation_blocked(format!(
                    "refusing symlink, non-regular, or hardlinked output: {}",
                    checked.display()
                )));
            }
            if let Some(t_id) = trace_dev_ino {
                if (meta.dev(), meta.ino()) == t_id {
                    return Err(MonolithError::isolation_blocked(format!(
                        "refusing output sharing device/inode with trace: {}",
                        checked.display()
                    )));
                }
            }
            Some(meta)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if out_meta_opt.is_some() {
                return Err(MonolithError::io_error_from(e));
            }
            None
        }
        Err(e) => return Err(MonolithError::io_error_from(e)),
    };

    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    let mut tmp_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .mode(0o600)
        .open(&tmp_path)?;

    let write_res = (|| -> std::io::Result<fs::Metadata> {
        tmp_file.write_all(encoded)?;
        tmp_file.flush()?;
        tmp_file.set_permissions(fs::Permissions::from_mode(0o600))?;
        tmp_file.sync_all()?;
        tmp_file.metadata()
    })();
    let tmp_meta = match write_res {
        Ok(m) => {
            drop(tmp_file);
            m
        }
        Err(err) => {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
    };
    if (tmp_meta.mode() & 0o777) != 0o600 || tmp_meta.nlink() != 1 {
        let _ = fs::remove_file(&tmp_path);
        return Err(MonolithError::isolation_blocked(
            "staged heatmap temp file failed mode/link check",
        ));
    }

    let bak_entry = if let Some(ref orig) = prior_meta {
        let bak_seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let bak = parent.join(format!(
            ".{fname}.{}.{bak_seq}.bak.tmp",
            std::process::id()
        ));
        match backup_prior_0600(&checked, orig, &bak) {
            Ok((bmeta, orig_mode)) => Some((bak, bmeta, orig_mode)),
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
        }
    } else {
        None
    };

    if let Err(err) = fs::rename(&tmp_path, &checked) {
        if let Some((ref bak, _, _)) = bak_entry {
            let _ = fs::remove_file(bak);
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    if let Err(sync_err) = dir_fd.sync_all() {
        let current_meta_res = fs::symlink_metadata(&checked);
        let still_ours = matches!(
            &current_meta_res,
            Ok(cur)
                if !cur.file_type().is_symlink()
                    && cur.file_type().is_file()
                    && (cur.dev(), cur.ino()) == (tmp_meta.dev(), tmp_meta.ino())
                    && cur.nlink() == 1
        );
        if !still_ours {
            let bak_note = bak_entry
                .as_ref()
                .map(|(b, _, _)| format!("; prior backup retained at {}", b.display()))
                .unwrap_or_default();
            return match current_meta_res {
                Ok(_) => Err(MonolithError::new(
                    "io_error",
                    format!(
                        "directory fsync failed for {} ({sync_err}); displaced publication no longer matches staged generation, preserving current target{bak_note}",
                        checked.display()
                    ),
                )),
                Err(meta_err) => Err(MonolithError::new(
                    "io_error",
                    format!(
                        "unresolved publication at {} after directory fsync failure ({sync_err}); target verification failed ({meta_err}){bak_note}",
                        checked.display()
                    ),
                )),
            };
        }

        if let Some((bak, bmeta, orig_mode)) = bak_entry {
            if let Err(prep_err) = prepare_backup_for_restore(&bak, &bmeta, orig_mode) {
                return Err(MonolithError::new(
                    "io_error",
                    format!(
                        "unresolved publication at {} after directory fsync failure ({sync_err}); backup restore preparation failed ({prep_err}); backup retained at {}",
                        checked.display(),
                        bak.display()
                    ),
                ));
            }
            match fs::rename(&bak, &checked) {
                Ok(()) => {
                    let verified = fs::symlink_metadata(&checked).is_ok_and(|cur| {
                        cur.file_type().is_file()
                            && (cur.dev(), cur.ino()) == (bmeta.dev(), bmeta.ino())
                            && cur.nlink() == 1
                            && (cur.mode() & 0o777) == orig_mode
                            && cur.len() == bmeta.len()
                    });
                    if !verified {
                        return Err(MonolithError::new(
                            "io_error",
                            format!(
                                "unresolved publication at {} after directory fsync failure ({sync_err}): restored output failed verification",
                                checked.display()
                            ),
                        ));
                    }
                    if let Err(corr_err) = dir_fd.sync_all() {
                        return Err(MonolithError::new(
                            "io_error",
                            format!(
                                "unresolved publication at {} after directory fsync failure ({sync_err}): prior heatmap restored, but corrective directory sync failed ({corr_err})",
                                checked.display()
                            ),
                        ));
                    }
                    return Err(MonolithError::new(
                        "io_error",
                        format!(
                            "directory fsync failed for {} ({sync_err}); prior heatmap restored, verified, and directory synced",
                            checked.display()
                        ),
                    ));
                }
                Err(restore_err) => {
                    return Err(MonolithError::new(
                        "io_error",
                        format!(
                            "unresolved publication at {} after directory fsync failure ({sync_err}); backup restore from {} failed ({restore_err})",
                            checked.display(),
                            bak.display()
                        ),
                    ));
                }
            }
        }

        match fs::remove_file(&checked) {
            Ok(()) => {
                if let Err(corr_err) = dir_fd.sync_all() {
                    return Err(MonolithError::new(
                        "io_error",
                        format!(
                            "unresolved publication at {} after directory fsync failure ({sync_err}): unsynced output removed, but corrective directory sync failed ({corr_err})",
                            checked.display()
                        ),
                    ));
                }
                return Err(MonolithError::new(
                    "io_error",
                    format!(
                        "directory fsync failed for {} ({sync_err}); unsynced output removed and directory synced",
                        checked.display()
                    ),
                ));
            }
            Err(rm_err) => {
                return Err(MonolithError::new(
                    "io_error",
                    format!(
                        "unresolved publication at {} after directory fsync failure ({sync_err}); cleanup removal failed ({rm_err})",
                        checked.display()
                    ),
                ));
            }
        }
    }

    if let Some((bak, _, _)) = bak_entry {
        if let Err(err) = fs::remove_file(&bak) {
            return Err(MonolithError::new(
                "io_error",
                format!(
                    "published {} cleanly, but failed to remove backup file {}: {err}",
                    checked.display(),
                    bak.display()
                ),
            ));
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn atomic_publish_0600(
    out_path: &Path,
    encoded: &[u8],
    trace_dev_ino: Option<(u64, u64)>,
) -> Result<()> {
    let _publish_lock = acquire_publish_lock(out_path)?;
    atomic_publish_0600_locked(out_path, encoded, trace_dev_ino)
}

/// Run one explicit refresh cycle from `cfg` without rate limiting.
pub fn refresh_once(cfg: &NeuronRefreshConfig) -> Result<RefreshOutcome> {
    let ts_unix = now_unix_s();
    if !cfg.enabled {
        return Ok(RefreshOutcome::skipped(RefreshStatus::Disabled, ts_unix));
    }
    if !write_gate_open() {
        return Ok(RefreshOutcome::skipped(RefreshStatus::ReadonlyGated, ts_unix));
    }
    validate_trace_before_lock(&cfg.trace_path, &cfg.heatmap_out)?;
    let _publish_lock = acquire_publish_lock(&cfg.heatmap_out)?;
    let _ = validate_distinct_io_paths(&cfg.trace_path, &cfg.heatmap_out)?;
    let (trace_text, trace_dev_ino) = read_trace_safe(&cfg.trace_path)?;
    let (encoded, records_processed, domains) = build_heatmap_from_jsonl(&trace_text)?;
    atomic_publish_0600_locked(&cfg.heatmap_out, &encoded, Some(trace_dev_ino))?;
    Ok(RefreshOutcome {
        status: RefreshStatus::Ok,
        ts_unix,
        records_processed,
        domains,
        bytes_written: encoded.len(),
    })
}

/// Idle-sleep daemon hook: no-op when disabled or within cooldown interval;
/// fail-closed on invalid config/input (under cooldown) without crashing the daemon.
pub fn maybe_run_idle_refresh(limiter: &mut RefreshLimiter) -> RefreshOutcome {
    let ts_unix = now_unix_s();
    if !is_enabled_from_env() {
        return RefreshOutcome::skipped(RefreshStatus::Disabled, ts_unix);
    }
    let interval_res = parse_min_interval_from_env();
    let cooldown_secs = interval_res
        .as_ref()
        .copied()
        .unwrap_or(DEFAULT_MIN_INTERVAL_SECS);
    let now = Instant::now();
    let min_interval = Duration::from_secs(cooldown_secs);
    if !limiter.is_due(now, min_interval) {
        return RefreshOutcome::skipped(RefreshStatus::Cooldown, ts_unix);
    }
    limiter.mark_attempt(now);

    if interval_res.is_err() {
        return RefreshOutcome::skipped(RefreshStatus::Error, ts_unix);
    }
    let cfg = match config_from_env() {
        Ok(Some(c)) => c,
        Ok(None) => return RefreshOutcome::skipped(RefreshStatus::Disabled, ts_unix),
        Err(_) => return RefreshOutcome::skipped(RefreshStatus::Error, ts_unix),
    };

    match refresh_once(&cfg) {
        Ok(outcome) => outcome,
        Err(_) => RefreshOutcome::skipped(RefreshStatus::Error, ts_unix),
    }
}
