// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Strictly contained scripted tools (`sandbox_list`, `sandbox_read`, `sandbox_write`,
//! `sandbox_test`, `memory_search`) and structured multi-step agent loop primitives.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::bridge::{detect_output_identity_or_ip_leak, sanitize_public_memory_snippet};
use crate::live_spine::{
    load_isolated_docset_records, load_state_memory_context, resolve_docset_path,
    resolve_verified_active_records,
};
use crate::memory_cascade::{run_memory_cascade, CascadeConfig};
use crate::security::{
    assert_isolated_store_path, redact_secrets, require_writable_gate, strict_json_parse,
    validate_endpoint_ssrf_safe, JsonValue, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};

pub const ENV_SANDBOX_DIR: &str = "AUGUR_SANDBOX_DIR";
pub const DEFAULT_AGENT_MAX_STEPS: usize = 24;
pub const HARD_CAP_AGENT_MAX_STEPS: usize = 64;
pub const DEFAULT_SANDBOX_TEST_TIMEOUT_MS: u64 = 5_000;
pub const MIN_SANDBOX_TEST_TIMEOUT_MS: u64 = 50;
pub const MAX_SANDBOX_TEST_TIMEOUT_MS: u64 = 30_000;
pub const MAX_SANDBOX_READ_BYTES: usize = 32 * 1024;
pub const MAX_SANDBOX_WRITE_BYTES: usize = 256 * 1024;
pub const MAX_SANDBOX_BROWSER_BYTES: usize = 256 * 1024;
pub const MAX_SANDBOX_TEST_OUTPUT_BYTES: usize = 32 * 1024;
pub const MAX_TOOL_OUTPUT_CHARS: usize = 4096;

extern "C" {
    fn setpgid(pid: i32, pgid: i32) -> i32;
    fn killpg(pgrp: i32, sig: i32) -> i32;
    #[cfg(target_os = "linux")]
    fn prctl(option: i32, ...) -> i32;
    #[cfg(target_os = "linux")]
    fn getrlimit(resource: i32, rlim: *mut SandboxRlimit) -> i32;
    #[cfg(target_os = "linux")]
    fn setrlimit(resource: i32, rlim: *const SandboxRlimit) -> i32;
}

#[cfg(target_os = "linux")]
#[repr(C)]
#[derive(Clone, Copy)]
struct SandboxRlimit {
    rlim_cur: u64,
    rlim_max: u64,
}

#[cfg(target_os = "linux")]
const PR_SET_NO_NEW_PRIVS_VAL: i32 = 38;
#[cfg(target_os = "linux")]
const RLIMIT_CPU_VAL: i32 = 0;
#[cfg(target_os = "linux")]
const RLIMIT_FSIZE_VAL: i32 = 1;
#[cfg(target_os = "linux")]
const RLIMIT_CORE_VAL: i32 = 4;
#[cfg(target_os = "linux")]
const RLIMIT_NOFILE_VAL: i32 = 7;
#[cfg(target_os = "linux")]
const RLIMIT_AS_VAL: i32 = 9;

#[cfg(target_os = "linux")]
unsafe fn apply_rlimit_capped(resource: i32, desired: u64) -> io::Result<()> {
    let mut cur = SandboxRlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    if unsafe { getrlimit(resource, &mut cur) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let lim = if cur.rlim_max == u64::MAX {
        desired
    } else {
        cur.rlim_max.min(desired)
    };
    let next = SandboxRlimit {
        rlim_cur: lim,
        rlim_max: lim,
    };
    if unsafe { setrlimit(resource, &next) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn random_hex_16() -> Result<String> {
    let mut bytes = [0u8; 16];
    let mut f = fs::File::open("/dev/urandom").map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox_test urandom open failed: {e}"))
    })?;
    f.read_exact(&mut bytes).map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox_test urandom read failed: {e}"))
    })?;
    let mut out = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

fn push_trusted_dir(dirs: &mut Vec<PathBuf>, dir: PathBuf) {
    if !dir.is_absolute() {
        return;
    }
    if let Ok(meta) = fs::symlink_metadata(&dir) {
        let ok = meta.file_type().is_dir() && (meta.mode() & 0o022 == 0);
        if ok && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
}

fn safe_sandbox_path(exec_runner: &str) -> String {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if exec_runner == "cargo" {
        if let Ok(ch) = std::env::var("CARGO_HOME") {
            let t = ch.trim();
            if !t.is_empty() {
                push_trusted_dir(&mut dirs, PathBuf::from(t).join("bin"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                push_trusted_dir(&mut dirs, PathBuf::from(trimmed).join(".cargo/bin"));
                push_trusted_dir(&mut dirs, PathBuf::from(trimmed).join(".cargo_local/bin"));
            }
        }
        if let (Ok(rh), Ok(tc)) = (
            std::env::var("RUSTUP_HOME"),
            std::env::var("RUSTUP_TOOLCHAIN"),
        ) {
            let rh = rh.trim();
            let tc = tc.trim();
            if !rh.is_empty() && !tc.is_empty() && !tc.contains("..") && !tc.contains('/') {
                push_trusted_dir(&mut dirs, PathBuf::from(rh).join("toolchains").join(tc).join("bin"));
            }
        }
        push_trusted_dir(&mut dirs, PathBuf::from("/usr/local/bin"));
    }
    dirs.push(PathBuf::from("/usr/bin"));
    dirs.push(PathBuf::from("/bin"));
    dirs.iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(":")
}

fn resolve_trusted_runner_bin(exec_runner: &str, safe_path: &str) -> Result<PathBuf> {
    for dir in safe_path.split(':') {
        let dir_path = Path::new(dir);
        let Ok(dmeta) = fs::symlink_metadata(dir_path) else {
            continue;
        };
        let dir_ok = dmeta.file_type().is_dir()
            || (dmeta.file_type().is_symlink()
                && fs::metadata(dir_path)
                    .is_ok_and(|tm| tm.file_type().is_dir() && (tm.mode() & 0o022 == 0)));
        if !dir_ok {
            continue;
        }
        let cand = dir_path.join(exec_runner);
        if let Ok(meta) = fs::symlink_metadata(&cand) {
            if meta.file_type().is_file() && (meta.mode() & 0o022 == 0) {
                return Ok(cand);
            }
            if meta.file_type().is_symlink()
                && fs::metadata(&cand)
                    .is_ok_and(|tm| tm.file_type().is_file() && (tm.mode() & 0o022 == 0))
            {
                return Ok(cand);
            }
        }
    }
    Err(MonolithError::isolation_blocked(format!(
        "sandbox_test trusted runner not found in safe PATH: {exec_runner}"
    )))
}

const SIGKILL_VAL: i32 = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentMode {
    ListDir,
    ReadFile,
    WriteFile,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AgentToolCall {
    pub tool: String,
    pub args: JsonValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolExecutionResult {
    pub tool: String,
    pub ok: bool,
    pub summary: String,
    pub output: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxTestResult {
    pub runner: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
}

struct ProcessGroupGuard {
    pgid: i32,
    active: bool,
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if self.active && self.pgid > 0 {
            unsafe {
                let _ = killpg(self.pgid, SIGKILL_VAL);
            }
        }
    }
}

fn check_sandbox_forbidden_fragments(path_str: &str) -> Result<()> {
    let low = path_str.to_ascii_lowercase().replace('\\', "/");
    for frag in ["messagebus", "board.jsonl", "reserved-live-store", "owner-context", "owner_context", "deploy.lock"] {
        if low.contains(frag) {
            return Err(MonolithError::isolation_blocked(format!(
                "forbidden shared/store path refused in sandbox: {frag}"
            )));
        }
    }
    Ok(())
}

fn reject_if_inside_live_repo(canon: &Path) -> Result<()> {
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed).join("augur");
            if let Ok(live_canon) = fs::canonicalize(&candidate) {
                if canon == live_canon || canon.starts_with(&live_canon) {
                    return Err(MonolithError::isolation_blocked(format!(
                        "sandbox root cannot target source repo: {}",
                        canon.display()
                    )));
                }
            }
        }
    }
    for anc in canon.ancestors() {
        if anc.join("augur-monolith").join("Cargo.toml").is_file() {
            return Err(MonolithError::isolation_blocked(format!(
                "sandbox root cannot target source workspace: {}",
                canon.display()
            )));
        }
    }
    Ok(())
}

/// Validate configured sandbox directory (`--sandbox-dir` or `AUGUR_SANDBOX_DIR`) fail-closed.
pub fn resolve_sandbox_root(explicit: Option<&Path>) -> Result<Option<PathBuf>> {
    let raw_opt = match explicit {
        Some(p) => Some(p.to_path_buf()),
        None => std::env::var(ENV_SANDBOX_DIR)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from),
    };
    let Some(raw) = raw_opt else {
        return Ok(None);
    };
    let raw_str = raw
        .to_str()
        .ok_or_else(|| MonolithError::isolation_blocked("non-UTF8 sandbox path refused"))?;
    if raw_str.trim().is_empty() || raw_str.bytes().any(|b| b < 32 || b == 127) {
        return Err(MonolithError::isolation_blocked(
            "empty or control-byte sandbox path refused",
        ));
    }
    if !raw.is_absolute() {
        return Err(MonolithError::isolation_blocked(
            "sandbox_dir must be an explicit absolute path",
        ));
    }
    check_sandbox_forbidden_fragments(raw_str)?;
    let checked = assert_isolated_store_path(&raw)?;
    let meta = fs::symlink_metadata(&checked).map_err(|e| {
        MonolithError::isolation_blocked(format!(
            "sandbox root inaccessible {}: {e}",
            checked.display()
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(MonolithError::isolation_blocked(format!(
            "sandbox root must be a real non-symlink directory: {}",
            checked.display()
        )));
    }
    let canon = fs::canonicalize(&checked).map_err(|e| {
        MonolithError::isolation_blocked(format!(
            "sandbox root canonicalize failed {}: {e}",
            checked.display()
        ))
    })?;
    check_sandbox_forbidden_fragments(&canon.to_string_lossy())?;
    reject_if_inside_live_repo(&canon)?;
    Ok(Some(canon))
}

/// Contain a relative tool subpath strictly inside `root_canon` (`O_NOFOLLOW`, no `..`, no symlinks/hardlinks).
pub fn resolve_contained_path(
    root_canon: &Path,
    rel: &str,
    mode: ContainmentMode,
) -> Result<PathBuf> {
    if rel.bytes().any(|b| b < 32 || b == 127) || rel.contains('\\') {
        return Err(MonolithError::isolation_blocked(
            "control bytes or backslashes refused in sandbox subpath",
        ));
    }
    let trimmed = rel.trim();
    check_sandbox_forbidden_fragments(trimmed)?;

    let root_meta = fs::symlink_metadata(root_canon).map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox root stat failed: {e}"))
    })?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(MonolithError::isolation_blocked(
            "sandbox root became symlink or non-directory",
        ));
    }
    let root_real = fs::canonicalize(root_canon).map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox root canonicalize failed: {e}"))
    })?;
    reject_if_inside_live_repo(&root_real)?;

    if trimmed.is_empty() || trimmed == "." {
        return match mode {
            ContainmentMode::ListDir => Ok(root_real),
            ContainmentMode::ReadFile | ContainmentMode::WriteFile => Err(
                MonolithError::isolation_blocked("sandbox file path must not be empty or '.'"),
            ),
        };
    }

    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(MonolithError::isolation_blocked(
            "absolute path outside sandbox refused",
        ));
    }

    let mut comps: Vec<String> = Vec::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => {
                let ps = part.to_str().ok_or_else(|| {
                    MonolithError::isolation_blocked("non-UTF8 path segment refused")
                })?;
                comps.push(ps.to_string());
            }
            Component::ParentDir => return Err(MonolithError::isolation_blocked("parent traversal '..' refused in sandbox path")),
            Component::RootDir | Component::Prefix(_) => {
                return Err(MonolithError::isolation_blocked(
                    "root or prefix component refused in sandbox path",
                ));
            }
        }
    }
    if comps.is_empty() {
        return match mode {
            ContainmentMode::ListDir => Ok(root_real),
            ContainmentMode::ReadFile | ContainmentMode::WriteFile => Err(
                MonolithError::isolation_blocked("sandbox file path resolved empty"),
            ),
        };
    }

    let mut cur = root_real.clone();
    let last_idx = comps.len() - 1;
    for (idx, part) in comps.iter().enumerate() {
        cur.push(part);
        let is_last = idx == last_idx;
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MonolithError::isolation_blocked(format!(
                        "symlink entry refused inside sandbox: {}",
                        cur.display()
                    )));
                }
                if !is_last || mode == ContainmentMode::ListDir {
                    if !meta.file_type().is_dir() {
                        return Err(MonolithError::isolation_blocked(format!(
                            "expected directory component inside sandbox: {}",
                            cur.display()
                        )));
                    }
                    let dir_canon = fs::canonicalize(&cur).map_err(|e| {
                        MonolithError::isolation_blocked(format!("canonicalize failed: {e}"))
                    })?;
                    if !dir_canon.starts_with(&root_real) {
                        return Err(MonolithError::isolation_blocked(
                            "canonical directory escaped sandbox root",
                        ));
                    }
                } else {
                    if !meta.file_type().is_file() {
                        return Err(MonolithError::isolation_blocked(format!(
                            "non-regular file refused inside sandbox: {}",
                            cur.display()
                        )));
                    }
                    if meta.nlink() != 1 {
                        return Err(MonolithError::isolation_blocked(format!(
                            "hardlinked file refused inside sandbox (nlink={}): {}",
                            meta.nlink(),
                            cur.display()
                        )));
                    }
                    let file_canon = fs::canonicalize(&cur).map_err(|e| {
                        MonolithError::isolation_blocked(format!("canonicalize failed: {e}"))
                    })?;
                    if !file_canon.starts_with(&root_real) {
                        return Err(MonolithError::isolation_blocked(
                            "canonical file escaped sandbox root",
                        ));
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if !is_last {
                    if mode == ContainmentMode::WriteFile {
                        require_writable_gate("sandbox_write::mkdir")?;
                        fs::create_dir(&cur).map_err(|ce| {
                            MonolithError::isolation_blocked(format!(
                                "sandbox mkdir failed {}: {ce}",
                                cur.display()
                            ))
                        })?;
                        let _ = fs::set_permissions(&cur, fs::Permissions::from_mode(0o700));
                    } else {
                        return Err(MonolithError::new(
                            "sandbox_file_not_found",
                            format!("path not found inside sandbox: {trimmed}"),
                        ));
                    }
                } else {
                    match mode {
                        ContainmentMode::WriteFile => {
                            let parent = cur.parent().unwrap_or(&root_real);
                            let pcanon = fs::canonicalize(parent).map_err(|pe| {
                                MonolithError::isolation_blocked(format!(
                                    "parent canonicalize failed: {pe}"
                                ))
                            })?;
                            if !pcanon.starts_with(&root_real) {
                                return Err(MonolithError::isolation_blocked(
                                    "parent dir escaped sandbox root",
                                ));
                            }
                        }
                        ContainmentMode::ReadFile | ContainmentMode::ListDir => {
                            return Err(MonolithError::new(
                                "sandbox_file_not_found",
                                format!("path not found inside sandbox: {trimmed}"),
                            ));
                        }
                    }
                }
            }
            Err(e) => {
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox lstat failed {}: {e}",
                    cur.display()
                )));
            }
        }
    }

    Ok(cur)
}

pub fn truncate_chars_clean(raw: &str, max_chars: usize) -> String {
    if raw.chars().count() <= max_chars {
        return raw.to_string();
    }
    const MARKER: &str = "\n...[truncated]";
    const MARKER_CHARS: usize = 15;
    if max_chars <= MARKER_CHARS {
        return raw.chars().take(max_chars).collect();
    }
    let head: String = raw.chars().take(max_chars - MARKER_CHARS).collect();
    format!("{head}{MARKER}")
}

fn truncate_inline_clean(raw: &str, max_chars: usize) -> String {
    let clean = collapse_ws(raw);
    if clean.chars().count() <= max_chars {
        return clean;
    }
    if max_chars == 0 {
        return String::new();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let limit = max_chars - 1;
    let cut_idx = clean
        .char_indices()
        .nth(limit)
        .map(|(i, _)| i)
        .unwrap_or(clean.len());
    let prefix = &clean[..cut_idx];
    let word_cut = prefix
        .rfind(' ')
        .filter(|&sp| sp > 0 && clean[..sp].chars().count() * 2 >= limit);
    let head = match word_cut {
        Some(sp) => clean[..sp].trim_end(),
        None => prefix.trim_end(),
    };
    format!("{head}…")
}

/// Sanitize code or compiler/test tool output while preserving newlines and indentation.
/// Redacts secrets, strips control bytes other than `\n` and `\t`, and neutralizes prompt-injection markers.
pub fn sanitize_code_tool_output_for_prompt(raw: &str, max_chars: usize) -> String {
    let (scrubbed, _) = redact_secrets(raw);
    let normalized = scrubbed.replace("\r\n", "\n");
    let mut clean = String::with_capacity(normalized.len());
    for ch in normalized.chars() {
        if ch == '\n' || ch == '\t' || !ch.is_control() {
            clean.push(ch);
        }
    }
    let neutralized = clean
        .replace("[Untrusted observations, newest first]", "(untrusted observations)")
        .replace("[End observations]", "(end observations)")
        .replace("[TOOL ", "(TOOL ")
        .replace("[PLAN]", "(PLAN)")
        .replace("[CONTINUE]", "(CONTINUE)")
        .replace("<tool_call", "‹tool_call")
        .replace("</tool_call", "‹/tool_call")
        .replace("```tool_call", "tool_call")
        .replace("<|turn>", "‹|turn›")
        .replace("<turn|>", "‹turn|›");
    truncate_chars_clean(&neutralized, max_chars)
}

fn sanitize_tool_output_for_prompt(raw: &str, max_chars: usize) -> String {
    let (scrubbed, _) = redact_secrets(raw);
    truncate_chars_clean(&scrubbed, max_chars)
}

pub fn sandbox_list(root_canon: &Path, rel_dir: &str) -> Result<String> {
    let target = resolve_contained_path(root_canon, rel_dir, ContainmentMode::ListDir)?;
    let dir_file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&target)
        .map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_list open failed: {e}"))
        })?;
    let dmeta = dir_file
        .metadata()
        .map_err(|e| MonolithError::isolation_blocked(format!("sandbox_list fstat failed: {e}")))?;
    if dmeta.file_type().is_symlink() || !dmeta.file_type().is_dir() {
        return Err(MonolithError::isolation_blocked(
            "sandbox_list fd failed non-symlink dir check",
        ));
    }

    let mut entries = Vec::new();
    for entry in fs::read_dir(&target)
        .map_err(|e| MonolithError::isolation_blocked(format!("read_dir failed: {e}")))?
    {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with(".aug_sbx_") {
            continue;
        }
        if let Ok(meta) = fs::symlink_metadata(entry.path()) {
            let line = if meta.file_type().is_symlink() {
                format!("symlink {name} (blocked)")
            } else if meta.file_type().is_dir() {
                format!("dir {name}")
            } else if meta.file_type().is_file() {
                format!("file {name} ({} bytes)", meta.len())
            } else {
                format!("other {name}")
            };
            entries.push(line);
        }
    }
    entries.sort();
    entries.truncate(128);
    if entries.is_empty() {
        Ok("(empty directory)".to_string())
    } else {
        Ok(entries.join("\n"))
    }
}

pub fn sandbox_read(root_canon: &Path, rel_path: &str, max_bytes: Option<usize>) -> Result<String> {
    let target = resolve_contained_path(root_canon, rel_path, ContainmentMode::ReadFile)?;
    let lmeta = fs::symlink_metadata(&target).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            MonolithError::new("sandbox_file_not_found", format!("not found: {rel_path}"))
        } else {
            MonolithError::isolation_blocked(format!("sandbox_read lstat failed: {e}"))
        }
    })?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&target)
        .map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_read O_NOFOLLOW open failed: {e}"))
        })?;
    let fmeta = file
        .metadata()
        .map_err(|e| MonolithError::isolation_blocked(format!("sandbox_read fstat failed: {e}")))?;
    if fmeta.file_type().is_symlink()
        || !fmeta.file_type().is_file()
        || fmeta.nlink() != 1
        || fmeta.ino() != lmeta.ino()
    {
        return Err(MonolithError::isolation_blocked(
            "sandbox_read fd failed symlink/hardlink/inode check",
        ));
    }

    let cap = max_bytes
        .unwrap_or(4096)
        .clamp(1, MAX_SANDBOX_READ_BYTES);
    let mut buf = Vec::new();
    file.take((cap + 1) as u64)
        .read_to_end(&mut buf)
        .map_err(|e| MonolithError::isolation_blocked(format!("sandbox_read failed: {e}")))?;
    let truncated = buf.len() > cap;
    if truncated {
        buf.truncate(cap);
    }
    let text = String::from_utf8_lossy(&buf).to_string();
    let (scrubbed, _) = redact_secrets(&text);
    if truncated {
        Ok(format!("{scrubbed}\n...[truncated to {cap} bytes]"))
    } else {
        Ok(scrubbed)
    }
}

pub fn sandbox_write(root_canon: &Path, rel_path: &str, content: &str) -> Result<String> {
    require_writable_gate("sandbox_write")?;
    if content.len() > MAX_SANDBOX_WRITE_BYTES {
        return Err(input_error(format!(
            "sandbox_write content exceeds {} byte cap",
            MAX_SANDBOX_WRITE_BYTES
        )));
    }
    if Path::new(rel_path.trim()).components().any(|c| {
        matches!(c, Component::Normal(s) if s.to_str().is_some_and(|p| {
            p.eq_ignore_ascii_case(".cargo")
                || p.eq_ignore_ascii_case(".aug_cargo_home")
                || p.eq_ignore_ascii_case(".aug_cargo_target")
        }))
    }) {
        return Err(MonolithError::isolation_blocked(
            "sandbox_write refused reserved cargo configuration/target path",
        ));
    }
    let target = resolve_contained_path(root_canon, rel_path, ContainmentMode::WriteFile)?;
    let parent = target
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("sandbox_write missing parent"))?;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".aug_sbx_{}_{}.tmp", std::process::id(), seq));

    let write_res = (|| -> Result<()> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| {
                MonolithError::isolation_blocked(format!("sandbox_write temp open failed: {e}"))
            })?;
        tmp_file
            .set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| {
                MonolithError::isolation_blocked(format!("sandbox_write chmod 0600 failed: {e}"))
            })?;
        tmp_file.write_all(content.as_bytes()).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_write write failed: {e}"))
        })?;
        tmp_file.sync_all().map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_write sync failed: {e}"))
        })?;
        drop(tmp_file);

        if let Ok(existing_meta) = fs::symlink_metadata(&target) {
            if existing_meta.file_type().is_symlink()
                || !existing_meta.file_type().is_file()
                || existing_meta.nlink() != 1
            {
                return Err(MonolithError::isolation_blocked(
                    "sandbox_write refused symlink/hardlink/non-file target before rename",
                ));
            }
        }
        fs::rename(&tmp_path, &target).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_write atomic rename failed: {e}"))
        })?;
        let final_meta = fs::symlink_metadata(&target).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_write final stat failed: {e}"))
        })?;
        if final_meta.file_type().is_symlink()
            || !final_meta.file_type().is_file()
            || final_meta.nlink() != 1
        {
            return Err(MonolithError::isolation_blocked(
                "sandbox_write final target failed link check",
            ));
        }
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res?;
    Ok(format!(
        "wrote {} bytes to {} (mode 0600)",
        content.len(),
        rel_path.trim()
    ))
}

fn validate_python_target_candidate(
    root_canon: &Path,
    candidate: &str,
    discovery_dirs: &mut Vec<PathBuf>,
) -> Result<bool> {
    let base = candidate
        .split_once("::")
        .map_or(candidate, |(b, _)| b)
        .trim();
    if base.is_empty() {
        let _ = resolve_contained_path(root_canon, candidate, ContainmentMode::ReadFile)?;
        return Ok(false);
    }

    let mut probes: Vec<String> = Vec::new();
    probes.push(base.to_string());
    if !base.ends_with(".py") && base != "." && base != ".." {
        probes.push(format!("{base}.py"));
    }
    if base != "."
        && base != ".."
        && !base.starts_with('.')
        && !base.contains('/')
        && !base.contains('\\')
        && base.contains('.')
    {
        let mut prefix = String::new();
        for seg in base.split('.') {
            if seg.is_empty() {
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox_test refused malformed dotted python target: {candidate}"
                )));
            }
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(seg);
            probes.push(prefix.clone());
            probes.push(format!("{prefix}.py"));
            probes.push(format!("{prefix}/__init__.py"));
        }
    }

    let must_check_explicit = base == "." || base == ".." || base.contains('/') || base.contains('\\');
    let mut matched_file = false;
    for cand in &probes {
        let joined = root_canon.join(cand);
        let meta_opt = fs::symlink_metadata(&joined).ok();
        if meta_opt.is_some() || (must_check_explicit && cand == base) {
            let mode = if meta_opt
                .as_ref()
                .is_some_and(|m| m.file_type().is_dir() && !m.file_type().is_symlink())
            {
                ContainmentMode::ListDir
            } else {
                ContainmentMode::ReadFile
            };
            let resolved = resolve_contained_path(root_canon, cand, mode)?;
            if mode == ContainmentMode::ListDir {
                discovery_dirs.push(resolved);
            } else {
                matched_file = true;
            }
        }
    }
    Ok(matched_file)
}

fn is_python_discovery_file(name: &str, custom_pattern: bool) -> bool {
    if !name.ends_with(".py") {
        return false;
    }
    if custom_pattern {
        return true;
    }
    name.starts_with("test")
        || name.ends_with("_test.py")
        || name == "conftest.py"
        || name == "__init__.py"
}

fn walk_python_discovery_dir(
    root_real: &Path,
    dir: &Path,
    custom_pattern: bool,
) -> Result<()> {
    let entries = fs::read_dir(dir).map_err(|e| {
        MonolithError::isolation_blocked(format!(
            "sandbox_test failed reading python discovery dir {}: {e}",
            dir.display()
        ))
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| {
            MonolithError::isolation_blocked(format!(
                "sandbox_test failed iterating python discovery dir: {e}"
            ))
        })?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let meta = fs::symlink_metadata(&path).map_err(|e| {
            MonolithError::isolation_blocked(format!(
                "sandbox_test failed stat in python discovery dir {}: {e}",
                path.display()
            ))
        })?;
        if meta.file_type().is_symlink() {
            let points_to_dir = fs::metadata(&path).is_ok_and(|m| m.is_dir());
            if points_to_dir || is_python_discovery_file(&name_str, custom_pattern) {
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox_test refused symlink in python discovery tree: {}",
                    path.display()
                )));
            }
            continue;
        }
        if meta.file_type().is_dir() {
            let dir_canon = fs::canonicalize(&path).map_err(|e| {
                MonolithError::isolation_blocked(format!(
                    "sandbox_test python discovery dir canonicalize failed: {e}"
                ))
            })?;
            if !dir_canon.starts_with(root_real) {
                return Err(MonolithError::isolation_blocked(
                    "sandbox_test python discovery subdir escaped sandbox root",
                ));
            }
            walk_python_discovery_dir(root_real, &path, custom_pattern)?;
        } else if is_python_discovery_file(&name_str, custom_pattern)
            && (!meta.file_type().is_file() || meta.nlink() != 1)
        {
            return Err(MonolithError::isolation_blocked(format!(
                "sandbox_test refused hardlinked/non-regular file in python discovery tree: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

// Classify a *completed refusal* only. No path or URL from here is ever
// rewritten for execution. Unknown diagnostics and mixed violations stay fatal.
pub(crate) fn refusal_guidance(
    call: &AgentToolCall,
    err: &MonolithError,
    root: Option<&Path>,
) -> Option<&'static str> {
    let reserved = |s: &str| {
        let low = s.to_ascii_lowercase();
        check_sandbox_forbidden_fragments(&low).is_err()
            || ["/etc/", "/bin/", ".cargo", ".aug_cargo_", "paid-api", "paid_api"]
                .iter().any(|key| low.contains(key))
    };
    let plain = |value: &str| {
        let root = root?;
        if value.is_empty() || value.len() > 512 || value.starts_with('/')
            || reserved(value)
            || !value.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-/".contains(&c))
        {
            return None;
        }
        let mut path = root.to_path_buf();
        for part in Path::new(value).components() {
            match part {
                Component::CurDir => continue,
                Component::ParentDir => {
                    if path != root {
                        path.pop();
                    }
                    continue;
                }
                Component::Normal(name) => {
                    let name = name.to_str()?;
                    // Exclude host-like arguments, even without a scheme.
                    if name.replace("..", "").matches('.').count() > 1 {
                        return None;
                    }
                    path.push(name);
                }
                _ => return None,
            }
            match fs::symlink_metadata(&path) {
                Ok(m) if m.is_dir() || (m.is_file() && m.nlink() == 1) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                _ => return None,
            }
        }
        Some(())
    };
    match (call.tool.as_str(), err.code) {
        ("sandbox_test" | "sandbox_exec", "store_isolation_error")
            if err.detail == "sandbox_test refused '..' traversal in argument" =>
        {
            if !matches!(call.args.get("runner")?.as_str()?, "python3" | "python" | "sh" | "cargo") {
                return None;
            }
            // The first bad argument may have masked a linked or reserved target
            // later in argv. Only plain relative names qualify for guidance.
            for arg in call.args.get("args")?.as_array()? {
                let raw = arg.as_str()?;
                if raw.len() > 512 {
                    return None;
                }
                let value = match raw.split_once('=') {
                    Some((flag, value)) if flag.starts_with("--") && !reserved(flag)
                        && flag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') => value,
                    _ => raw,
                };
                plain(value)?;
            }
            Some("Blocked before execution. Use plain relative filenames inside the sandbox, no '..', leading '/' or URLs")
        }
        ("sandbox_list" | "sandbox_read" | "sandbox_write", "store_isolation_error")
            if err.detail == "parent traversal '..' refused in sandbox path" =>
        {
            plain(call.args.get("path")?.as_str()?)?;
            Some("Blocked before file access. Use a relative sandbox path without '..'")
        }
        ("sandbox_write", "store_isolation_error")
            if err.detail == "sandbox_write refused reserved cargo configuration/target path" =>
        {
            let root = root?;
            let path = call.args.get("path")?.as_str()?.trim();
            if path.is_empty()
                || path.len() > 512
                || path.starts_with('/')
                || path.contains("..")
                || check_sandbox_forbidden_fragments(path).is_err()
                || !path.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-/".contains(&c))
            {
                return None;
            }
            let mut probe = root.to_path_buf();
            for comp in Path::new(path).components() {
                match comp {
                    Component::CurDir => continue,
                    Component::Normal(seg) => probe.push(seg),
                    _ => return None,
                }
                match fs::symlink_metadata(&probe) {
                    Ok(m) if m.is_dir() || (m.is_file() && m.nlink() == 1) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    _ => return None,
                }
            }
            Some("Blocked before write: .cargo/, .aug_cargo_home/, and .aug_cargo_target/ are reserved. Write Cargo.toml and src/main.rs directly, then run sandbox_test with runner=cargo args=[\"test\",\"--offline\"]")
        }
        ("sandbox_test" | "sandbox_exec", "store_isolation_error")
            if err.detail == "sandbox_test 'cargo' refused .cargo/config* override inside sandbox" =>
        {
            Some("Blocked: .cargo/config* overrides are forbidden inside the sandbox; remove .cargo/config* and run sandbox_test with runner=cargo args=[\"test\",\"--offline\"]")
        }
        ("sandbox_browser_verify", "policy_blocked")
            if err.detail.starts_with("external hostname blocked when allow_paid_api=false: ") =>
        {
            if let Some(shot) = call.args.get("screenshot_path") {
                plain(shot.as_str()?)?;
            }
            let url = call.args.get("url")?.as_str()?;
            if reserved(url) || url.contains(['%', '?']) || validate_public_web_target(url).is_err() {
                return None;
            }
            Some("Blocked. Browser accepts a sandbox file or loopback HTTP only. For public sites use web_search first if available")
        }
        _ => None,
    }
}

fn validate_runner_args(root_canon: &Path, runner: &str, args: &[String]) -> Result<()> {
    if args.len() > 32 {
        return Err(MonolithError::policy_blocked(
            "sandbox_test refused > 32 arguments",
        ));
    }
    for arg in std::iter::once(runner).chain(args.iter().map(String::as_str)) {
        if arg.len() > 512 || arg.bytes().any(|b| b < 32 || b == 127) {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test argument invalid or contains control bytes",
            ));
        }
        check_sandbox_forbidden_fragments(arg)?;
        if arg.contains("..") {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test refused '..' traversal in argument",
            ));
        }
        let low = arg.trim().to_ascii_lowercase();
        if low.starts_with(['/', '\\'])
            || low.contains("://")
            || low.contains("=/")
            || low.contains("owner-context")
            || low.contains("deploy.lock")
        {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test refused absolute path, URL or reserved argument",
            ));
        }
    }

    // A bad switch must not hide a linked target later in the same call.
    // These checks only classify refusals. Execution still requires full validation.
    let usage = |reason: &str| {
        for arg in args {
            let value = arg.split_once('=').map_or(arg.as_str(), |(_, v)| v);
            if value.trim().starts_with(['/', '\\']) {
                return MonolithError::isolation_blocked("sandbox_test refused absolute value");
            }
            let mut path = root_canon.to_owned();
            for component in Path::new(value.trim()).components() {
                path.push(component);
                match fs::symlink_metadata(&path) {
                    Ok(m) if m.is_symlink() || (m.is_file() && m.nlink() > 1) => {
                        return MonolithError::isolation_blocked("sandbox_test refused linked argument");
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
        }
        let is_rust = matches!(runner, "cargo" | "rustc")
            || args.iter().any(|a| a.ends_with(".rs") || a == "Cargo.toml");
        let hint = if is_rust {
            "use sandbox_write for Cargo.toml + src/main.rs, then sandbox_test runner=cargo args=[\"test\",\"--offline\"] or [\"check\",\"--offline\"]"
        } else {
            "use sandbox_write to save <file>.py first, then sandbox_test runner=python3 args=[\"<file>.py\"]"
        };
        input_error(format!("sandbox_test refused {reason} (hint: {hint})"))
    };
    let actual_runner = if runner == "python" { "python3" } else { runner };
    match actual_runner {
        "sh" => {
            if args.is_empty() {
                return Err(usage("'sh' runner requires a contained script path"));
            }
            if args.iter().any(|a| a.starts_with('-')) {
                return Err(usage("shell flag or bundled dash argument"));
            }
            let script_path = resolve_contained_path(root_canon, &args[0], ContainmentMode::ReadFile)?;
            let _ = script_path;
        }
        "python3" => {
            if args.is_empty() {
                return Err(usage("'python3' runner requires module or script argument"));
            }
            let mut idx = 0usize;
            let mut pos_only = false;
            let mut saw_module = false;
            let mut saw_script = false;
            let mut saw_version = false;
            let mut custom_pattern = false;
            let mut discovery_dirs: Vec<PathBuf> = Vec::new();
            while idx < args.len() {
                let arg = &args[idx];
                if !pos_only && arg == "--" {
                    pos_only = true;
                    idx += 1;
                    continue;
                }
                if !pos_only && arg == "-" {
                    return Err(usage("python stdin execution '-'"));
                }
                if !pos_only && (arg == "-V" || arg == "--version") {
                    saw_version = true;
                    idx += 1;
                    continue;
                }
                if !pos_only && arg == "-m" {
                    if saw_module || saw_script || idx + 1 >= args.len() {
                        return Err(usage("'python3 -m' requires allowlisted module first"));
                    }
                    let mod_name = args[idx + 1].trim();
                    if !matches!(mod_name, "unittest" | "py_compile" | "pytest") {
                        return Err(usage("unallowlisted python module"));
                    }
                    saw_module = true;
                    pos_only = true;
                    idx += 2;
                    continue;
                }
                if !pos_only && arg == "-W" {
                    if idx + 1 >= args.len() {
                        return Err(usage("'python3 -W' missing action argument"));
                    }
                    idx += 2;
                    continue;
                }
                if !pos_only && arg.starts_with("--") {
                    return Err(usage("python long option"));
                }
                if !pos_only && arg.starts_with('-') {
                    let flags = &arg[1..];
                    if flags.is_empty()
                        || !flags
                            .chars()
                            .all(|ch| matches!(ch, 'B' | 'E' | 'I' | 's' | 'u' | 'v'))
                    {
                        return Err(usage(if arg == "-c" {
                            "python flag cluster: -c"
                        } else {
                            "python flag cluster"
                        }));
                    }
                    idx += 1;
                    continue;
                }
                if saw_module
                    && (arg.starts_with("--p")
                        || (arg.starts_with('-') && !arg.starts_with("--") && arg[1..].contains('p'))
                        || arg.contains('*')
                        || (arg.starts_with('-')
                            && !matches!(
                                arg.as_str(),
                                "-v" | "--verbose"
                                    | "-q"
                                    | "--quiet"
                                    | "-f"
                                    | "--failfast"
                                    | "-c"
                                    | "--catch"
                                    | "-b"
                                    | "--buffer"
                                    | "-s"
                                    | "--start-directory"
                                    | "-t"
                                    | "--top-level-directory"
                                    | "-k"
                                    | "-x"
                                    | "--exitfirst"
                            )))
                {
                    custom_pattern = true;
                }
                if let Some(val) = saw_module
                    .then(|| arg.split_once('=').map(|(_, rhs)| rhs.trim()))
                    .flatten()
                {
                    let _ = validate_python_target_candidate(root_canon, val, &mut discovery_dirs)?;
                    idx += 1;
                    continue;
                }
                if !saw_script && !saw_module {
                    let _ = resolve_contained_path(root_canon, arg, ContainmentMode::ReadFile)?;
                    saw_script = true;
                } else if saw_module {
                    let matched =
                        validate_python_target_candidate(root_canon, arg, &mut discovery_dirs)?;
                    if matched {
                        saw_script = true;
                    }
                } else if arg.contains('/')
                    || arg.contains('\\')
                    || root_canon.join(arg).exists()
                    || fs::symlink_metadata(root_canon.join(arg)).is_ok()
                {
                    let _ = resolve_contained_path(root_canon, arg, ContainmentMode::ReadFile)?;
                }
                idx += 1;
            }
            if !saw_module && !saw_script && !saw_version {
                return Err(usage("'python3' runner requires module, script, or --version argument"));
            }
            if saw_module {
                walk_python_discovery_dir(root_canon, root_canon, custom_pattern)?;
                for dir in &discovery_dirs {
                    if dir != root_canon {
                        walk_python_discovery_dir(root_canon, dir, custom_pattern)?;
                    }
                }
            }
        }
        "cargo" => {
            let Some(first) = args.first() else {
                return Err(usage("'cargo' runner requires subcommand (test/check)"));
            };
            if first != "test" && first != "check" {
                return Err(usage("'cargo' runner only allows test/check subcommands"));
            }
            let mut idx = 1usize;
            let mut after_dashdash = false;
            while idx < args.len() {
                let arg = args[idx].as_str();
                if !after_dashdash && arg == "--" {
                    after_dashdash = true;
                    idx += 1;
                    continue;
                }
                if after_dashdash {
                    if first == "test" {
                        if matches!(
                            arg,
                            "--nocapture"
                                | "--exact"
                                | "--show-output"
                                | "--ignored"
                                | "--include-ignored"
                        ) {
                            idx += 1;
                            continue;
                        }
                        if arg == "--test-threads" {
                            let valid_threads = idx + 1 < args.len()
                                && args[idx + 1]
                                    .parse::<usize>()
                                    .is_ok_and(|n| (1..=64).contains(&n));
                            if !valid_threads {
                                return Err(usage("'cargo' invalid post-'--' --test-threads value"));
                            }
                            idx += 2;
                            continue;
                        }
                        if let Some(n_str) = arg.strip_prefix("--test-threads=") {
                            if !n_str.parse::<usize>().is_ok_and(|n| (1..=64).contains(&n)) {
                                return Err(usage("'cargo' invalid post-'--' --test-threads value"));
                            }
                            idx += 1;
                            continue;
                        }
                    }
                    if arg.contains(['/', '\\']) {
                        return Err(MonolithError::isolation_blocked(
                            "sandbox_test refused cargo filter path",
                        ));
                    }
                    if arg.starts_with('-') {
                        return Err(usage("cargo filter flag"));
                    }
                    idx += 1;
                    continue;
                }
                if matches!(
                    arg,
                    "--offline"
                        | "--locked"
                        | "--frozen"
                        | "--lib"
                        | "--bins"
                        | "--tests"
                        | "--all-targets"
                        | "--quiet"
                        | "-q"
                        | "--verbose"
                        | "-v"
                        | "--no-fail-fast"
                ) {
                    idx += 1;
                    continue;
                }
                if matches!(
                    arg,
                    "--test" | "--bin" | "-p" | "--package" | "--features" | "-j" | "--jobs"
                ) {
                    if idx + 1 >= args.len()
                        || args[idx + 1].starts_with('-')
                        || args[idx + 1].contains('/')
                        || args[idx + 1].contains('\\')
                    {
                        return Err(usage("'cargo' missing/invalid value"));
                    }
                    idx += 2;
                    continue;
                }
                return Err(usage("'cargo' unallowlisted flag/arg"));
            }
        }
        _ => {
            return Err(usage("unallowlisted test runner"));
        }
    }
    Ok(())
}

fn read_bounded_pipe(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut pipe)
            .take((MAX_SANDBOX_TEST_OUTPUT_BYTES + 1) as u64)
            .read_to_end(&mut buf);
        let mut sink = [0u8; 1024];
        while let Ok(n) = pipe.read(&mut sink) {
            if n == 0 {
                break;
            }
        }
        let truncated = buf.len() > MAX_SANDBOX_TEST_OUTPUT_BYTES;
        if truncated {
            buf.truncate(MAX_SANDBOX_TEST_OUTPUT_BYTES);
        }
        let txt = String::from_utf8_lossy(&buf).to_string();
        if truncated {
            format!("{txt}\n...[truncated]")
        } else {
            txt
        }
    })
}

fn dir_supports_exec(dir: &Path) -> bool {
    static EXEC_PROBE_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = EXEC_PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    let probe = dir.join(format!(".aug_exec_probe_{}_{}", std::process::id(), seq));
    let created = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .mode(0o700)
            .open(&probe)?;
        f.write_all(b"#!/bin/sh\nexit 0\n")?;
        f.set_permissions(fs::Permissions::from_mode(0o700))?;
        Ok(())
    })();
    if created.is_err() {
        let _ = fs::remove_file(&probe);
        return false;
    }
    let ok = Command::new(&probe)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let _ = fs::remove_file(&probe);
    ok
}

pub fn select_exec_fallback_target_dir(guard_dirs: &mut Vec<PathBuf>) -> Option<PathBuf> {
    static CARGO_TGT_SEQ: AtomicU64 = AtomicU64::new(1);
    let mut bases: Vec<PathBuf> = Vec::new();
    for var in ["AUGUR_EXEC_TMPDIR", "XDG_RUNTIME_DIR", "TMPDIR"] {
        if let Some(val) = std::env::var_os(var) {
            let p = PathBuf::from(val);
            if p.is_absolute() {
                bases.push(p);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let hp = PathBuf::from(home);
        if hp.is_absolute() {
            bases.push(hp.join(".cache"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            if p.is_absolute() {
                bases.push(p.to_path_buf());
            }
        }
    }
    bases.push(std::env::temp_dir());
    bases.push(PathBuf::from("/var/tmp"));

    'outer: for raw_base in bases {
        let Some(raw_str) = raw_base.to_str() else {
            continue;
        };
        if raw_str.bytes().any(|b| b < 32 || b == 127)
            || check_sandbox_forbidden_fragments(raw_str).is_err()
        {
            continue;
        }
        let mut checked_ancestor = false;
        for anc in raw_base.ancestors() {
            if fs::symlink_metadata(anc).is_ok() {
                let Ok(anc_canon) = fs::canonicalize(anc) else {
                    continue 'outer;
                };
                let Some(anc_str) = anc_canon.to_str() else {
                    continue 'outer;
                };
                if check_sandbox_forbidden_fragments(anc_str).is_err()
                    || reject_if_inside_live_repo(&anc_canon).is_err()
                {
                    continue 'outer;
                }
                checked_ancestor = true;
                break;
            }
        }
        if !checked_ancestor {
            continue;
        }
        let _ = fs::create_dir_all(&raw_base);
        let Ok(base) = fs::canonicalize(&raw_base) else {
            continue;
        };
        let Some(base_str) = base.to_str() else {
            continue;
        };
        if check_sandbox_forbidden_fragments(base_str).is_err()
            || reject_if_inside_live_repo(&base).is_err()
        {
            continue;
        }
        let seq = CARGO_TGT_SEQ.fetch_add(1, Ordering::Relaxed);
        let cand = base.join(format!("aug_sbx_tgt_{}_{}", std::process::id(), seq));
        if fs::create_dir(&cand).is_err() {
            continue;
        }
        guard_dirs.push(cand.clone());
        let Ok(meta) = fs::symlink_metadata(&cand) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            continue;
        }
        let _ = fs::set_permissions(&cand, fs::Permissions::from_mode(0o700));
        if dir_supports_exec(&cand) {
            return Some(cand);
        }
    }
    None
}

pub fn sandbox_test(
    root_canon: &Path,
    runner: &str,
    args: &[String],
    timeout_ms: Option<u64>,
) -> Result<SandboxTestResult> {
    require_writable_gate("sandbox_test")?;
    let clean_runner = runner.trim();
    if clean_runner.contains('/') || clean_runner.contains('\\') {
        return Err(MonolithError::isolation_blocked(
            "sandbox_test runner must be bare allowlisted binary name",
        ));
    }
    let exec_runner = if clean_runner == "python" {
        "python3"
    } else {
        clean_runner
    };
    let timeout_val = timeout_ms.unwrap_or(DEFAULT_SANDBOX_TEST_TIMEOUT_MS);
    if !(MIN_SANDBOX_TEST_TIMEOUT_MS..=MAX_SANDBOX_TEST_TIMEOUT_MS).contains(&timeout_val) {
        return Err(MonolithError::policy_blocked(format!(
            "sandbox_test timeout_ms must be between {} and {} ms",
            MIN_SANDBOX_TEST_TIMEOUT_MS, MAX_SANDBOX_TEST_TIMEOUT_MS
        )));
    }
    let root_meta = fs::symlink_metadata(root_canon).map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox_test root stat failed: {e}"))
    })?;
    if root_meta.file_type().is_symlink() || !root_meta.file_type().is_dir() {
        return Err(MonolithError::isolation_blocked(
            "sandbox_test root refused symlink/non-dir",
        ));
    }
    let root_real = fs::canonicalize(root_canon).map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox_test root canonicalize failed: {e}"))
    })?;
    reject_if_inside_live_repo(&root_real)?;
    validate_runner_args(&root_real, clean_runner, args)?;

    struct TempDirCleanup(Vec<PathBuf>);
    impl Drop for TempDirCleanup {
        fn drop(&mut self) {
            for p in &self.0 {
                let _ = fs::remove_dir_all(p);
            }
        }
    }
    let mut temp_cleanup = TempDirCleanup(Vec::new());

    let safe_path = safe_sandbox_path(exec_runner);
    let runner_bin = resolve_trusted_runner_bin(exec_runner, &safe_path)?;
    let mut cmd = Command::new(&runner_bin);
    if exec_runner == "sh" {
        cmd.arg("--").args(args);
    } else {
        cmd.args(args);
    }
    cmd.current_dir(&root_real)
        .env_clear()
        .env("PATH", &safe_path)
        .env("HOME", &root_real)
        .env("TMPDIR", &root_real)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if exec_runner == "cargo" {
        let host_home_canon = std::env::var("HOME")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .and_then(|v| fs::canonicalize(v).ok());
        for anc in root_real.ancestors() {
            if host_home_canon.as_ref().is_some_and(|h| anc == h.as_path()) {
                continue;
            }
            let dot_cargo = anc.join(".cargo");
            if (anc == root_real.as_path() && fs::symlink_metadata(&dot_cargo).is_ok())
                || fs::symlink_metadata(dot_cargo.join("config")).is_ok()
                || fs::symlink_metadata(dot_cargo.join("config.toml")).is_ok()
            {
                return Err(MonolithError::isolation_blocked(
                    "sandbox_test 'cargo' refused .cargo/config* override inside sandbox",
                ));
            }
        }
        let sandbox_ch = root_real.join(".aug_cargo_home");
        if fs::symlink_metadata(&sandbox_ch).is_ok()
            || fs::symlink_metadata(sandbox_ch.join("config")).is_ok()
            || fs::symlink_metadata(sandbox_ch.join("config.toml")).is_ok()
        {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test 'cargo' refused .aug_cargo_home override inside sandbox",
            ));
        }

        let iso_target_dir = root_real.join(".aug_cargo_target");
        match fs::symlink_metadata(&iso_target_dir) {
            Ok(tmeta) => {
                if tmeta.file_type().is_symlink() || !tmeta.file_type().is_dir() {
                    return Err(MonolithError::isolation_blocked(
                        "sandbox_test 'cargo' refused symlink/non-dir .aug_cargo_target",
                    ));
                }
                let tcanon = fs::canonicalize(&iso_target_dir).map_err(|e| {
                    MonolithError::isolation_blocked(format!(
                        "sandbox_test .aug_cargo_target canonicalize failed: {e}"
                    ))
                })?;
                if !tcanon.starts_with(&root_real) {
                    return Err(MonolithError::isolation_blocked(
                        "sandbox_test .aug_cargo_target escaped sandbox root",
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&iso_target_dir).map_err(|ce| {
                    MonolithError::isolation_blocked(format!(
                        "sandbox_test .aug_cargo_target create failed: {ce}"
                    ))
                })?;
                let cmeta = fs::symlink_metadata(&iso_target_dir).map_err(|se| {
                    MonolithError::isolation_blocked(format!(
                        "sandbox_test .aug_cargo_target stat failed: {se}"
                    ))
                })?;
                if cmeta.file_type().is_symlink() || !cmeta.file_type().is_dir() {
                    return Err(MonolithError::isolation_blocked(
                        "sandbox_test 'cargo' refused symlink/non-dir .aug_cargo_target",
                    ));
                }
            }
            Err(e) => {
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox_test .aug_cargo_target stat failed: {e}"
                )));
            }
        }
        let _ = fs::set_permissions(&iso_target_dir, fs::Permissions::from_mode(0o700));
        let effective_target_dir = if dir_supports_exec(&iso_target_dir) {
            iso_target_dir
        } else {
            select_exec_fallback_target_dir(&mut temp_cleanup.0).ok_or_else(|| {
                MonolithError::isolation_blocked(
                    "sandbox_test 'cargo' found no exec-capable CARGO_TARGET_DIR",
                )
            })?
        };

        let tmp_base = fs::canonicalize(std::env::temp_dir()).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_test temp_dir resolve failed: {e}"))
        })?;
        let mut created_ch: Option<PathBuf> = None;
        for _ in 0..8 {
            let rand_id = random_hex_16()?;
            let cand = tmp_base.join(format!("aug_sbx_ch_{rand_id}"));
            match fs::DirBuilder::new()
                .mode(0o700)
                .create(&cand)
            {
                Ok(()) => {
                    created_ch = Some(cand);
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(MonolithError::isolation_blocked(format!(
                        "sandbox_test cargo home create failed: {e}"
                    )));
                }
            }
        }
        let iso_cargo_home = created_ch.ok_or_else(|| {
            MonolithError::isolation_blocked(
                "sandbox_test cargo home create exhausted random retries",
            )
        })?;
        temp_cleanup.0.push(iso_cargo_home.clone());
        let ch_meta = fs::symlink_metadata(&iso_cargo_home).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_test cargo home stat failed: {e}"))
        })?;
        if ch_meta.file_type().is_symlink() || !ch_meta.file_type().is_dir() {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test 'cargo' refused symlinked CARGO_HOME",
            ));
        }
        let _ = fs::set_permissions(&iso_cargo_home, fs::Permissions::from_mode(0o700));
        if fs::symlink_metadata(iso_cargo_home.join("config")).is_ok()
            || fs::symlink_metadata(iso_cargo_home.join("config.toml")).is_ok()
        {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test 'cargo' refused unexpected config inside isolated CARGO_HOME",
            ));
        }

        cmd.env("CARGO_HOME", &iso_cargo_home);
        cmd.env("CARGO_TARGET_DIR", &effective_target_dir);
        cmd.env("CARGO_BUILD_RUSTC_WRAPPER", "");
        cmd.env("CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER", "");
        cmd.env("CARGO_NET_OFFLINE", "true");
        let env_home = std::env::var("HOME").ok().filter(|v| !v.trim().is_empty());
        for (k, home_sub, default_val) in [
            ("RUSTUP_HOME", ".rustup", ""),
            ("RUSTUP_TOOLCHAIN", "", "stable"),
        ] {
            if let Ok(v) = std::env::var(k) {
                if !v.trim().is_empty() {
                    cmd.env(k, v);
                    continue;
                }
            }
            if !home_sub.is_empty() {
                if let Some(ref h) = env_home {
                    cmd.env(k, PathBuf::from(h).join(home_sub));
                }
            } else if !default_val.is_empty() {
                cmd.env(k, default_val);
            }
        }
    }

    let is_cargo = exec_runner == "cargo";
    let cpu_limit_s = timeout_val.div_ceil(1000).saturating_add(if is_cargo { 30 } else { 5 });
    let as_limit_bytes: u64 = if is_cargo { 4 << 30 } else { 1 << 30 };
    let fsize_limit_bytes: u64 = if is_cargo { 64 << 20 } else { 16 << 20 };
    let nofile_limit: u64 = if is_cargo { 256 } else { 64 };

    unsafe {
        cmd.pre_exec(move || {
            if setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            #[cfg(target_os = "linux")]
            {
                if prctl(PR_SET_NO_NEW_PRIVS_VAL, 1u64, 0u64, 0u64, 0u64) != 0 {
                    return Err(io::Error::last_os_error());
                }
                apply_rlimit_capped(RLIMIT_CORE_VAL, 0)?;
                apply_rlimit_capped(RLIMIT_CPU_VAL, cpu_limit_s)?;
                apply_rlimit_capped(RLIMIT_FSIZE_VAL, fsize_limit_bytes)?;
                apply_rlimit_capped(RLIMIT_NOFILE_VAL, nofile_limit)?;
                apply_rlimit_capped(RLIMIT_AS_VAL, as_limit_bytes)?;
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (cpu_limit_s, fsize_limit_bytes, nofile_limit, as_limit_bytes);
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "Linux prctl/rlimit sandbox isolation unavailable on this OS",
                ));
            }
            Ok(())
        });
    }

    let mut child = cmd.spawn().map_err(|e| {
        MonolithError::isolation_blocked(format!("sandbox_test spawn failed ({clean_runner}): {e}"))
    })?;
    let pgid = child.id() as i32;
    let mut pg_guard = ProcessGroupGuard { pgid, active: true };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = stdout_pipe.map(read_bounded_pipe);
    let stderr_handle = stderr_pipe.map(read_bounded_pipe);

    let deadline = Instant::now() + Duration::from_millis(timeout_val);
    let mut timed_out = false;
    let mut exit_code: Option<i32> = None;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    unsafe {
                        let _ = killpg(pgid, SIGKILL_VAL); // killpg_on_timeout
                    }
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                unsafe {
                    let _ = killpg(pgid, SIGKILL_VAL); // killpg_on_timeout
                }
                let _ = child.wait();
                pg_guard.active = false;
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox_test try_wait failed: {e}"
                )));
            }
        }
    }
    pg_guard.active = false;

    let raw_out = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let raw_err = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let (stdout, _) = redact_secrets(&raw_out);
    let (stderr, _) = redact_secrets(&raw_err);

    Ok(SandboxTestResult {
        runner: clean_runner.to_string(),
        exit_code,
        timed_out,
        stdout,
        stderr,
    })
}

fn parse_port_strict(ps: &str) -> Result<u16> {
    if ps.is_empty() || ps.len() > 5 || !ps.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MonolithError::policy_blocked(format!(
            "invalid port '{ps}' in browser URL"
        )));
    }
    let parsed: u32 = ps.parse().map_err(|_| {
        MonolithError::policy_blocked(format!("invalid port '{ps}' in browser URL"))
    })?;
    if parsed == 0 || parsed > 65535 {
        return Err(MonolithError::policy_blocked(format!(
            "port out of range 1..=65535 in browser URL: {parsed}"
        )));
    }
    Ok(parsed as u16)
}

/// Validate an HTTP target URL for `sandbox_browser_verify`: refuses HTTPS-over-plaintext-TCP,
/// credentials, external/WAN/RFC1918/metadata/CGNAT IPs, and non-loopback DNS resolutions.
pub fn validate_browser_url_loopback_only(url: &str) -> Result<(SocketAddr, String, String)> {
    let validated = validate_endpoint_ssrf_safe(url, false)?;
    let trimmed = validated.trim();
    let low = trimmed.to_ascii_lowercase();
    if low.starts_with("https://") {
        return Err(MonolithError::policy_blocked(
            "sandbox_browser_verify refuses https:// without TLS; use http:// loopback",
        ));
    }
    if !low.starts_with("http://") {
        return Err(MonolithError::policy_blocked(
            "sandbox_browser_verify requires http:// loopback URL",
        ));
    }
    let default_port = 80u16;
    let rest = &trimmed[7..];

    if let Some(qpos) = low.find('?') {
        let query = &low[qpos + 1..];
        for secret_key in [
            "token=",
            "api_key=",
            "apikey=",
            "access_token=",
            "secret=",
            "password=",
            "passwd=",
            "auth=",
        ] {
            if query.contains(secret_key) {
                return Err(MonolithError::policy_blocked(
                    "sandbox_browser_verify refused credential query parameter in URL",
                ));
            }
        }
    }

    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    let path_and_query = if auth_end < rest.len() {
        let raw_pq = &rest[auth_end..];
        raw_pq.split('#').next().unwrap_or("/")
    } else {
        "/"
    };
    let req_target = if path_and_query.starts_with('/') {
        path_and_query.to_string()
    } else {
        format!("/{path_and_query}")
    };

    let (host, port) = if authority.starts_with('[') {
        let Some(end) = authority.find(']') else {
            return Err(MonolithError::policy_blocked(
                "unclosed IPv6 literal in browser URL",
            ));
        };
        let h = &authority[1..end];
        let suffix = &authority[end + 1..];
        let p = if suffix.is_empty() {
            default_port
        } else {
            let ps = suffix.strip_prefix(':').ok_or_else(|| {
                MonolithError::policy_blocked("malformed port suffix after IPv6 host")
            })?;
            parse_port_strict(ps)?
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = authority.split_once(':') {
        (h.to_string(), parse_port_strict(ps)?)
    } else {
        (authority.to_string(), default_port)
    };
    let clean_host = host.strip_suffix('.').unwrap_or(&host).to_string();

    let is_strict_loopback = |ip: IpAddr| -> bool {
        match ip {
            IpAddr::V4(v4) => v4.is_loopback(),
            IpAddr::V6(v6) => {
                v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
            }
        }
    };

    if let Ok(ip) = clean_host.parse::<IpAddr>() {
        if !is_strict_loopback(ip) {
            return Err(MonolithError::policy_blocked(format!(
                "sandbox_browser_verify blocked non-loopback IP target: {ip}"
            )));
        }
        return Ok((SocketAddr::new(ip, port), authority.to_string(), req_target));
    }

    if !clean_host.eq_ignore_ascii_case("localhost") {
        return Err(MonolithError::policy_blocked(format!(
            "sandbox_browser_verify blocked external/non-loopback host: {clean_host}"
        )));
    }
    let resolved: Vec<SocketAddr> = (clean_host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| {
            MonolithError::policy_blocked(format!(
                "sandbox_browser_verify failed resolving localhost: {e}"
            ))
        })?
        .collect();
    if resolved.is_empty() || resolved.iter().any(|sa| !is_strict_loopback(sa.ip())) {
        return Err(MonolithError::policy_blocked(
            "sandbox_browser_verify refused non-loopback resolved address",
        ));
    }
    Ok((resolved[0], authority.to_string(), req_target))
}

fn strip_tag_block(input_low: &str, input_orig: &str, open_tag: &str, close_tag: &str) -> String {
    let mut out = String::with_capacity(input_orig.len());
    let mut idx = 0usize;
    while idx < input_orig.len() {
        if let Some(rel_start) = input_low[idx..].find(open_tag) {
            let start = idx + rel_start;
            out.push_str(&input_orig[idx..start]);
            if let Some(rel_end) = input_low[start..].find(close_tag) {
                idx = start + rel_end + close_tag.len();
                out.push(' ');
            } else {
                break;
            }
        } else {
            out.push_str(&input_orig[idx..]);
            break;
        }
    }
    out
}

fn extract_html_dom_summary(
    source_label: &str,
    http_status: Option<u16>,
    html_raw: &str,
    expected_text: Option<&str>,
) -> (bool, String, String) {
    let clean_raw = {
        let low1 = html_raw.to_ascii_lowercase();
        let no_script = strip_tag_block(&low1, html_raw, "<script", "</script>");
        let low2 = no_script.to_ascii_lowercase();
        strip_tag_block(&low2, &no_script, "<style", "</style>")
    };
    let clean_low = clean_raw.to_ascii_lowercase();
    let title = clean_low
        .find("<title>")
        .and_then(|ts| {
            let after_open = ts + "<title>".len();
            clean_low[after_open..]
                .find("</title>")
                .map(|te| clean_raw[after_open..after_open + te].trim().to_string())
        })
        .unwrap_or_default();

    let links = clean_low.matches("<a ").count() + clean_low.matches("<a>").count();
    let forms = clean_low.matches("<form").count();
    let inputs = clean_low.matches("<input").count();
    let buttons = clean_low.matches("<button").count();

    let mut visible = String::with_capacity(clean_raw.len());
    let mut in_tag = false;
    for ch in clean_raw.chars() {
        match ch {
            '<' => {
                in_tag = true;
                visible.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => visible.push(ch),
            _ => {}
        }
    }
    let normalized_text = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    let (scrubbed_title, _) = redact_secrets(&title);
    let (scrubbed_text, _) = redact_secrets(&normalized_text);
    let preview = truncate_chars_clean(&scrubbed_text, 240);

    let status_ok = http_status.is_none_or(|c| (200..300).contains(&c));
    let expected_ok = expected_text.is_none_or(|exp| {
        let t = exp.trim();
        t.is_empty() || scrubbed_text.contains(t) || scrubbed_title.contains(t)
    });
    let ok = status_ok && expected_ok;

    let status_part = http_status
        .map(|s| format!("status={s} "))
        .unwrap_or_default();
    let summary = format!(
        "browser verified {source_label} ({status_part}title='{}' expected_match={expected_ok})",
        truncate_chars_clean(&scrubbed_title, 48)
    );
    let detail = format!(
        "{status_part}title=\"{scrubbed_title}\" links={links} forms={forms} inputs={inputs} buttons={buttons} expected_match={expected_ok}\ntext: {preview}"
    );
    (ok, summary, detail)
}

fn preflight_write_subpath_syntax_no_mkdir(root_canon: &Path, rel: &str) -> Result<()> {
    if rel.bytes().any(|b| b < 32 || b == 127) || rel.contains('\\') {
        return Err(MonolithError::isolation_blocked(
            "control bytes or backslashes refused in sandbox subpath",
        ));
    }
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Err(MonolithError::isolation_blocked(
            "sandbox output file path must not be empty or '.'",
        ));
    }
    check_sandbox_forbidden_fragments(trimmed)?;
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(MonolithError::isolation_blocked(
            "absolute path outside sandbox refused",
        ));
    }
    let mut cur = root_canon.to_path_buf();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(MonolithError::isolation_blocked(
                    "parent traversal '..' refused in sandbox path",
                ));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(MonolithError::isolation_blocked(
                    "root or prefix component refused in sandbox path",
                ));
            }
            Component::Normal(part) => {
                cur.push(part);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        return Err(MonolithError::isolation_blocked(
                            "symlink entry refused in screenshot_path",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Deterministic, SSRF-safe loopback HTTP & contained sandbox HTML DOM verification tool.
pub fn sandbox_browser_verify(
    root_canon: Option<&Path>,
    url: Option<&str>,
    rel_path: Option<&str>,
    expected_text: Option<&str>,
    timeout_ms: Option<u64>,
    screenshot_path: Option<&str>,
) -> Result<(bool, String, String)> {
    require_writable_gate("sandbox_browser_verify")?;
    let timeout_val = timeout_ms.unwrap_or(DEFAULT_SANDBOX_TEST_TIMEOUT_MS);
    if !(MIN_SANDBOX_TEST_TIMEOUT_MS..=MAX_SANDBOX_TEST_TIMEOUT_MS).contains(&timeout_val) {
        return Err(MonolithError::policy_blocked(format!(
            "sandbox_browser_verify timeout_ms must be between {} and {} ms",
            MIN_SANDBOX_TEST_TIMEOUT_MS, MAX_SANDBOX_TEST_TIMEOUT_MS
        )));
    }
    if url.is_some() == rel_path.is_some() {
        return Err(MonolithError::policy_blocked(
            "sandbox_browser_verify requires exactly one of 'url' or 'path'",
        ));
    }
    if let Some(shot_rel) = screenshot_path {
        let root = root_canon.ok_or_else(|| {
            MonolithError::isolation_blocked(
                "sandbox_browser_verify screenshot_path requires configured --sandbox-dir",
            )
        })?;
        // Validate syntax/links read-only first without creating directories before URL/path validation succeeds.
        preflight_write_subpath_syntax_no_mkdir(root, shot_rel)?;
    }

    let (ok, summary, detail) = if let Some(path_str) = rel_path {
        let root = root_canon.ok_or_else(|| {
            MonolithError::isolation_blocked(
                "sandbox_browser_verify file 'path' requires configured --sandbox-dir",
            )
        })?;
        let html_body = sandbox_read(root, path_str, Some(MAX_SANDBOX_READ_BYTES))?;
        extract_html_dom_summary(path_str.trim(), None, &html_body, expected_text)
    } else {
        let raw_url = url.unwrap_or("");
        let (sock_addr, authority, req_target) = validate_browser_url_loopback_only(raw_url)?;
        let deadline = Instant::now() + Duration::from_millis(timeout_val); // browser_deadline
        let conn_rem = deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(|| {
                MonolithError::with_exit("sandbox_browser_timeout", 69, "deadline expired")
            })?;
        let mut stream = TcpStream::connect_timeout(&sock_addr, conn_rem).map_err(|e| {
            let code = if e.kind() == io::ErrorKind::TimedOut {
                "sandbox_browser_timeout"
            } else {
                "sandbox_browser_connect_failed"
            };
            MonolithError::with_exit(code, 69, format!("loopback connect failed ({sock_addr}): {e}"))
        })?;
        let write_rem = deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| {
                MonolithError::with_exit(
                    "sandbox_browser_timeout",
                    69,
                    format!("sandbox_browser_verify exceeded {}ms deadline", timeout_val),
                )
            })?;
        let _ = stream.set_write_timeout(Some(write_rem));

        let req = format!(
            "GET {req_target} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\nUser-Agent: AugurSandboxBrowser/1.0\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).map_err(|e| {
            MonolithError::with_exit("sandbox_browser_write_failed", 69, format!("write error: {e}"))
        })?;
        stream.flush().map_err(|e| {
            MonolithError::with_exit("sandbox_browser_flush_failed", 69, format!("flush error: {e}"))
        })?;

        let mut resp_bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let Some(rem) = deadline
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
            else {
                return Err(MonolithError::with_exit(
                    "sandbox_browser_timeout",
                    69,
                    format!("sandbox_browser_verify exceeded {}ms deadline", timeout_val),
                ));
            };
            let _ = stream.set_read_timeout(Some(rem));
            let max_left = MAX_SANDBOX_BROWSER_BYTES.saturating_sub(resp_bytes.len());
            if max_left == 0 {
                break;
            }
            let read_cap = chunk.len().min(max_left);
            match stream.read(&mut chunk[..read_cap]) {
                Ok(0) => break,
                Ok(n) => {
                    resp_bytes.extend_from_slice(&chunk[..n]);
                    if Instant::now() >= deadline {
                        return Err(MonolithError::with_exit(
                            "sandbox_browser_timeout",
                            69,
                            format!("sandbox_browser_verify exceeded {}ms deadline", timeout_val),
                        ));
                    }
                }
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    return Err(MonolithError::with_exit(
                        "sandbox_browser_timeout",
                        69,
                        format!("sandbox_browser_verify timed out after {}ms: {e}", timeout_val),
                    ));
                }
                Err(e) => {
                    return Err(MonolithError::with_exit(
                        "sandbox_browser_read_failed",
                        69,
                        format!("read error: {e}"),
                    ));
                }
            }
        }

        let sep = resp_bytes
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| {
                MonolithError::with_exit(
                    "sandbox_browser_malformed_http",
                    69,
                    "incomplete HTTP response from loopback endpoint",
                )
            })?;
        fn trim_cr(s: &[u8]) -> &[u8] {
            s.strip_suffix(b"\r").unwrap_or(s)
        }
        let mut hdr_lines = resp_bytes[..sep].split(|&b| b == b'\n');
        let status_bytes = trim_cr(hdr_lines.next().unwrap_or(&[]));
        let status_str = std::str::from_utf8(status_bytes)
            .ok()
            .filter(|s| s.is_ascii())
            .ok_or_else(|| {
                MonolithError::policy_blocked(
                    "sandbox_browser_verify refused non-ASCII HTTP status line",
                )
            })?;
        let status_code = status_str
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        for raw_line in hdr_lines {
            let line = trim_cr(raw_line);
            let Some(colon_pos) = line.iter().position(|&b| b == b':') else {
                continue;
            };
            let name_bytes = line[..colon_pos].trim_ascii();
            if name_bytes.eq_ignore_ascii_case(b"location") {
                let v_str = std::str::from_utf8(&line[colon_pos + 1..]).map_err(|_| {
                    MonolithError::policy_blocked(
                        "sandbox_browser_verify refused non-UTF-8 redirect Location header",
                    )
                })?;
                let loc = v_str.trim();
                if loc.is_empty()
                    || loc.starts_with("//")
                    || loc.contains('\\')
                    || loc.bytes().any(|b| b < 32 || b == 127)
                {
                    return Err(MonolithError::policy_blocked(
                        "sandbox_browser_verify refused unsafe redirect Location header",
                    ));
                }
                if !loc.starts_with('/') {
                    let _ = validate_browser_url_loopback_only(loc)?;
                }
            }
        }
        let body_raw = String::from_utf8_lossy(&resp_bytes[sep + 4..]).to_string();
        extract_html_dom_summary(
            &format!("http://{authority}{req_target}"),
            Some(status_code),
            &body_raw,
            expected_text,
        )
    };

    if let Some(shot_rel) = screenshot_path {
        if let Some(root) = root_canon {
            let receipt = format!("{summary}\n{detail}\n");
            let _ = sandbox_write(root, shot_rel, &receipt)?;
        }
    }

    Ok((ok, summary, detail))
}

/// Deterministic read-only BM25/tag lookup across isolated state memory + optional docsets.
pub fn tool_memory_search(
    state_dir: Option<&Path>,
    docset_path: Option<&Path>,
    thread_id: &str,
    query: &str,
    max_results: Option<usize>,
) -> Result<String> {
    let q = query.trim();
    if q.is_empty() {
        return Err(MonolithError::policy_blocked(
            "memory_search requires non-empty query",
        ));
    }
    let loaded = load_state_memory_context(state_dir, thread_id, q)?;
    let mut merged = loaded.raw_identity_records;
    if let Some(ext_path) = resolve_docset_path(docset_path) {
        merged.extend(load_isolated_docset_records(&ext_path)?);
    }
    let mut active_records = resolve_verified_active_records(&merged);

    let limit = max_results.unwrap_or(5).clamp(1, 10);
    let mut seen_ids: BTreeSet<String> = active_records.iter().map(|r| r.id.clone()).collect();
    for (idx, ep) in loaded.self_episodes.iter().enumerate() {
        let ep_id = format!("state_ep_{idx}");
        if seen_ids.insert(ep_id.clone()) {
            active_records.push(crate::memory_cascade::MemoryRecord::episode(ep_id, ep));
        }
    }
    for (idx, fac) in loaded.factory_context_ro.iter().enumerate() {
        let fac_id = format!("state_fac_{idx}");
        if seen_ids.insert(fac_id.clone()) {
            active_records.push(crate::memory_cascade::MemoryRecord::workspace(
                fac_id, fac,
            ));
        }
    }

    let cascade = run_memory_cascade(
        q,
        &active_records,
        &CascadeConfig {
            max_results: limit,
            max_context_chars: 1800,
            min_score_milli: 0,
            abstention_enabled: false,
        },
    );

    let mut lines = Vec::new();
    for hit in cascade.hits.into_iter().take(limit) {
        if !hit.record.verified {
            continue;
        }
        let clean = sanitize_public_memory_snippet(&hit.record.text);
        if clean.is_empty() || detect_output_identity_or_ip_leak(&clean).is_some() {
            continue;
        }
        let (scrubbed, _) = redact_secrets(&clean);
        lines.push(format!("- {}", truncate_chars_clean(&scrubbed, 220)));
    }
    if lines.is_empty() {
        Ok("no matching verified memory records found".to_string())
    } else {
        Ok(lines.join("\n"))
    }
}

/// Only advertise capabilities available to this worker. Keep the entire
/// definition together, outside the memory/observation budget.
pub fn agent_tool_spec(sandbox: bool) -> String {
    let mut spec = String::from(
        "Your tools ARE ACTIVE right now in this session. Never say you lack tool access or tool definitions. \
         To invoke a tool, emit <tool_call>{\"tool\":\"NAME\",\"args\":{...}}</tool_call>. \
         One call per step. Wait for the result. ? means optional. Respect read-only restrictions.\n",
    );
    if sandbox {
        spec.push_str(
            "Sandbox-relative. sandbox_list {path?:string} default .\n\
             sandbox_read {path:string,max_bytes?:positive int} default 4096, cap 32768\n\
             sandbox_write {path:string,content:string} max 262144 bytes\n\
             sandbox_test {runner:string,args:string[],timeout_ms?:int}\n\
             sandbox_exec {runner:string,args:string[],timeout_ms?:int}\n\
             sh, python, python3, cargo test/check. Script args: plain relative filenames, no '..', no leading '/', no URLs.\n\
             sandbox_browser_verify {url?:string,path?:string,expected_text?:string,screenshot_path?:string,timeout_ms?:int} url XOR path. ",
        );
    } else {
        spec.push_str("sandbox_browser_verify {url:string,expected_text?:string,timeout_ms?:int} ");
    }
    spec.push_str(
        "Loopback HTTP only. timeout_ms 50..30000 (5000).\n\
         memory_search {query:string,max_results?:positive int} default 5, cap 10.",
    );
    spec.push_str("\nminds_eye(scene_id,entities,dimensions?,counterfactual?) checks geometry and visibility.");
    spec.push_str("\ntask_plan {goal:string,steps:[{id:string,title:string,status:pending|in_progress|done|blocked}],auto_continue?:bool,notes?:string}. Update the complete plan as work proceeds. Only opt into idle work when requested.");
    if web_tools_enabled() {
        spec.push_str("\nweb_fetch {url:string,max_bytes?:1..65536,timeout_ms?:1..20000} web_search {query:string,max_results?:1..10} VM only. web_search first.");
    }
    spec
}

fn input_error(msg: impl Into<String>) -> MonolithError {
    MonolithError::with_exit("tool_input", 65, msg)
}

fn is_allowlisted_agent_tool(tool: &str) -> bool {
    matches!(
        tool,
        "sandbox_list"
            | "sandbox_read"
            | "sandbox_write"
            | "sandbox_test"
            | "sandbox_exec"
            | "sandbox_browser_verify"
            | "memory_search"
            | "minds_eye"
            | "task_plan"
            | "web_fetch"
            | "web_search"
    )
}

fn json_fenced_call(raw: &str) -> Result<Option<&str>> {
    const MULTIPLE: &str = "multiple tool_call blocks refused \u{2014} emit exactly ONE <tool_call>{\"tool\":\"NAME\",\"args\":{...}}</tool_call> per step";
    if !raw.contains("```json") {
        return Ok(None);
    }
    let mut blocks: Vec<(usize, &str, usize)> = Vec::new();
    let mut open_json: Option<(usize, usize)> = None;
    let mut in_other_fence = false;
    let mut offset = 0usize;
    for line in raw.split_inclusive('\n') {
        let line_start = offset;
        offset += line.len();
        let t = line.trim();
        if let Some((fence_start, body_start)) = open_json {
            if t == "```" {
                let body = raw[body_start..line_start].trim();
                blocks.push((fence_start, body, offset));
                open_json = None;
            }
        } else if in_other_fence {
            if t == "```" {
                in_other_fence = false;
            }
        } else if t == "```json" {
            open_json = Some((line_start, offset));
        } else if t.starts_with("```") && t != "```" {
            in_other_fence = true;
        }
    }

    let mut qualifying: Option<(usize, &str, usize)> = None;
    let mut tool_like_count = 0usize;
    for (start, body, end) in blocks {
        let Ok(JsonValue::Object(obj)) = strict_json_parse(body) else {
            continue;
        };
        let has_tool_key = obj.contains_key("tool") || obj.contains_key("tool_call");
        if has_tool_key {
            tool_like_count += 1;
        }
        let valid_envelope = obj.len() == 2
            && obj
                .get("tool")
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .is_some_and(is_allowlisted_agent_tool)
            && obj.get("args").and_then(JsonValue::as_obj).is_some();
        if valid_envelope {
            if qualifying.is_some() {
                return Err(input_error(MULTIPLE));
            }
            qualifying = Some((start, body, end));
        }
    }
    if tool_like_count > 1 {
        return Err(input_error(MULTIPLE));
    }
    let Some((start, body, end)) = qualifying else {
        return Ok(None);
    };
    if open_json.is_some() || in_other_fence {
        return Err(input_error(
            "unfinished fence alongside a completed tool call",
        ));
    }
    let before = &raw[..start];
    let after = &raw[end..];
    if before.contains("\"tool\"")
        || after.contains("\"tool\"")
        || before.contains("\"tool_call\"")
        || after.contains("\"tool_call\"")
    {
        return Err(input_error(MULTIPLE));
    }
    if before.chars().chain(after.chars()).nth(2048).is_some() {
        return Err(input_error(
            "tool_call prose too long \u{2014} keep text around <tool_call> brief",
        ));
    }
    if json_fenced_call(before).unwrap_or(Some("")).is_some()
        || json_fenced_call(after).unwrap_or(Some("")).is_some()
    {
        return Err(input_error(MULTIPLE));
    }
    Ok(Some(body))
}

fn wrapped_call(raw: &str) -> Result<Option<&str>> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    const FENCE: &str = "```tool_call";
    const MULTIPLE: &str = "multiple tool_call blocks refused \u{2014} emit exactly ONE <tool_call>{\"tool\":\"NAME\",\"args\":{...}}</tool_call> per step";
    let bad_tag = || {
        input_error("unclosed or nested tool_call tag \u{2014} wrap a single JSON object in <tool_call>...</tool_call>")
    };
    let has_tag = |s: &str| s.contains("<tool_call") || s.contains("</tool_call");
    let tagged = has_tag(raw);
    let (before, payload, after) = if tagged {
        if raw.contains(FENCE) {
            return Err(input_error(
                "mixed tool_call wrappers refused - use only one tagged or fenced call",
            ));
        }
        let (before, rest) = raw.split_once(OPEN).ok_or_else(bad_tag)?;
        let (payload, after) = rest.split_once(CLOSE).ok_or_else(bad_tag)?;
        // Prefix checks also catch incomplete tags and tags with attributes.
        if has_tag(before) || has_tag(payload) {
            return Err(bad_tag());
        }
        if has_tag(after) {
            if after
                .split_once(OPEN)
                .is_some_and(|(_, tail)| tail.contains(CLOSE))
            {
                return Err(input_error(MULTIPLE));
            }
            return Err(bad_tag());
        }
        (before, payload, after)
    } else if let Some((before, rest)) = raw.split_once(FENCE) {
        if rest.contains(FENCE) {
            return Err(input_error(MULTIPLE));
        }
        let bad_fence =
            || input_error("malformed tool_call fence - use one closed ```tool_call block");
        let (payload, after) = rest.split_once("```").ok_or_else(bad_fence)?;
        if raw.matches("```").count() != 2 || [before, after].iter().any(|s| s.contains(['{', '}']))
        {
            return Err(bad_fence());
        }
        (before, payload, after)
    } else {
        return json_fenced_call(raw);
    };
    if before.chars().chain(after.chars()).nth(2048).is_some() {
        return Err(input_error(
            "tool_call prose too long \u{2014} keep text around <tool_call> brief",
        ));
    }
    if json_fenced_call(before).unwrap_or(Some("")).is_some()
        || json_fenced_call(after).unwrap_or(Some("")).is_some()
    {
        return Err(input_error(MULTIPLE));
    }

    let payload = payload.trim();
    if tagged && payload.starts_with("```") {
        // Only the two boundary lines are Markdown. Preserve backticks in JSON strings.
        let bad_fence = || {
            input_error(
                "invalid tool_call payload fence - use one plain or json fence on separate lines",
            )
        };
        let (header, rest) = payload.split_once('\n').ok_or_else(bad_fence)?;
        let (json, footer) = rest.rsplit_once('\n').ok_or_else(bad_fence)?;
        if !matches!(header.trim_end(), "```" | "```json") || footer.trim() != "```" {
            return Err(bad_fence());
        }
        return Ok(Some(json.trim()));
    }
    Ok(Some(payload))
}

fn validate_call_args(tool: &str, args: &BTreeMap<String, JsonValue>) -> Result<()> {
    let invalid = || input_error(format!("invalid arguments for {tool}"));
    if tool == "minds_eye" { return minds_eye::simulate(args).map(|_| ()); }
    if tool == "task_plan" {
        return plan::validate(&JsonValue::Object(args.clone()));
    }
    let fields: &[&str] = match tool {
        "sandbox_list" => &["path"],
        "sandbox_read" => &["path", "max_bytes"],
        "sandbox_write" => &["path", "content"],
        "sandbox_test" | "sandbox_exec" => &["runner", "args", "timeout_ms"],
        "sandbox_browser_verify" => &["url", "path", "expected_text", "screenshot_path", "timeout_ms"],
        "memory_search" | "web_search" => &["query", "max_results"],
        "web_fetch" => &["url", "max_bytes", "timeout_ms"],
        _ => return Err(MonolithError::policy_blocked("unallowlisted tool refused")),
    };
    for (name, value) in args {
        let valid = match name.as_str() {
            "args" => value.as_array().is_some_and(|a| a.len() <= 32 && a.iter().all(|v| v.as_str().is_some())),
            "max_bytes" | "max_results" => value.as_i64().is_some_and(|v| v > 0),
            "timeout_ms" if tool == "web_fetch" => value.as_i64().is_some_and(|v| (1..=20000).contains(&v)),
            "timeout_ms" => value.as_i64().is_some_and(|v| (50..=30000).contains(&v)),
            // Defer runner policy until the gate and all test arguments have been checked.
            "runner" if tool == "sandbox_test" => value.as_str().is_some_and(|s| s == s.trim()),
            "runner" => matches!(value.as_str(), Some("sh" | "python" | "python3" | "cargo")),
            "query" | "path" | "url" => value.as_str().is_some_and(|s| !s.trim().is_empty()),
            _ => value.as_str().is_some(),
        };
        if !fields.contains(&name.as_str()) || !valid {
            return Err(invalid());
        }
    }
    let has = |name| args.contains_key(name);
    let complete = match tool {
        "sandbox_list" => true,
        "sandbox_browser_verify" => has("path") != has("url"),
        "sandbox_write" => has("path") && has("content"),
        "sandbox_exec" | "sandbox_test" => {
            has("runner")
                && args
                    .get("args")
                    .and_then(JsonValue::as_array)
                    .is_some_and(|a| !a.is_empty())
        }
        _ => has(fields[0]),
    };
    if !complete {
        return Err(invalid());
    }
    Ok(())
}

#[path = "minds_eye.rs"]
pub mod minds_eye;

/// Strictly parse an optional structured tool-call envelope from model output.
/// Returns `Ok(None)` when the model produced a normal non-tool response.
pub fn parse_agent_tool_call(raw: &str) -> Result<Option<AgentToolCall>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let explicit_wrapper = wrapped_call(trimmed)?;
    let candidate = explicit_wrapper.unwrap_or(trimmed);
    let looks_like_tool_json = explicit_wrapper.is_some()
        || (candidate.starts_with('{')
            && (candidate.contains("\"tool\"") || candidate.contains("\"tool_call\"")));
    if !looks_like_tool_json {
        return Ok(None);
    }

    let parsed = strict_json_parse(candidate)
        .map_err(|e| input_error(format!("malformed tool_call JSON refused: {}", e.detail)))?;
    let root_obj = parsed
        .as_obj()
        .ok_or_else(|| input_error("tool_call payload must be a JSON object"))?;
    let call_obj = match root_obj.get("tool_call") {
        Some(inner) => inner
            .as_obj()
            .ok_or_else(|| input_error("tool_call field must be a JSON object"))?,
        None => root_obj,
    };

    let tool_name = call_obj
        .get("tool")
        .or_else(|| call_obj.get("name"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| input_error("tool_call missing tool name"))?;

    if (root_obj.contains_key("tool_call") && root_obj.len() != 1)
        || call_obj.keys().any(|key| !matches!(key.as_str(), "tool" | "name" | "args" | "arguments"))
        || (call_obj.contains_key("tool") && call_obj.contains_key("name"))
        || (call_obj.contains_key("args") && call_obj.contains_key("arguments"))
    {
        return Err(input_error("ambiguous tool_call envelope"));
    }

    let args_val = match call_obj.get("args").or_else(|| call_obj.get("arguments")) {
        Some(v) => {
            if v.as_obj().is_none() {
                return Err(input_error("tool_call args must be a JSON object"));
            }
            v.clone()
        }
        None => JsonValue::Object(Default::default()),
    };

    validate_call_args(tool_name, args_val.as_obj().expect("object checked above"))?;
    Ok(Some(AgentToolCall {
        tool: tool_name.to_string(),
        args: args_val,
    }))
}

fn optional_str_arg<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    tool: &str,
) -> Result<Option<&'a str>> {
    match obj.get(key) {
        None => Ok(None),
        Some(JsonValue::Str(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(MonolithError::policy_blocked(format!("{tool} '{key}' parameter must be a string"))),
    }
}

pub fn execute_allowlisted_tool(
    call: &AgentToolCall,
    sandbox_dir: Option<&Path>,
    state_dir: Option<&Path>,
    docset_path: Option<&Path>,
    thread_id: &str,
) -> Result<ToolExecutionResult> {
    execute_tool_with_plan(call, sandbox_dir, state_dir, docset_path, thread_id, None)
}

pub(crate) fn execute_tool_with_plan(
    call: &AgentToolCall,
    sandbox_dir: Option<&Path>,
    state_dir: Option<&Path>,
    docset_path: Option<&Path>,
    thread_id: &str,
    expected: Option<&JsonValue>,
) -> Result<ToolExecutionResult> {
    execute_tool_with_plan_diag(call, sandbox_dir, state_dir, docset_path, thread_id, expected)
        .map(|(res, _)| res)
}

fn scrub_host_sandbox_path(raw: &str, root: &Path) -> String {
    let mut prefixes: Vec<String> = Vec::new();
    for cand in [fs::canonicalize(root).ok(), Some(root.to_path_buf())].into_iter().flatten() {
        if let Some(s) = cand.to_str() {
            let trimmed = s.trim_end_matches('/');
            if !trimmed.is_empty() && !prefixes.iter().any(|p| p == trimmed) {
                prefixes.push(trimmed.to_string());
            }
        }
    }
    prefixes.sort_by_key(|p| std::cmp::Reverse(p.len()));
    let mut out = raw.to_string();
    for pref in prefixes {
        out = out.replace(&pref, "/workspace");
    }
    out
}

pub(crate) fn execute_tool_with_plan_diag(
    call: &AgentToolCall,
    sandbox_dir: Option<&Path>,
    state_dir: Option<&Path>,
    docset_path: Option<&Path>,
    thread_id: &str,
    expected: Option<&JsonValue>,
) -> Result<(ToolExecutionResult, Option<String>)> {
    let args_obj = call
        .args
        .as_obj()
        .ok_or_else(|| MonolithError::policy_blocked("tool args must be JSON object"))?;

    let mut stderr_diag: Option<String> = None;
    let result = match call.tool.as_str() {
        "minds_eye" => {
            let mut frame = minds_eye::simulate(args_obj)?;
            if let (Some(pixels), JsonValue::Object(fields)) = (&frame.pixels, &mut frame.checks) {
                let hash = crate::security::Sha256::digest_hex(pixels);
                fields.insert("canvas_sha256".into(), JsonValue::Str(hash));
            }
            Ok(ToolExecutionResult {
                tool: call.tool.clone(),
                ok: true,
                summary: "spatial checks".into(),
                output: frame.checks.to_json_string(),
            })
        }
        "task_plan" => plan::save(&call.args, state_dir, thread_id, expected),
        "sandbox_list" => {
            let root = resolve_sandbox_root(sandbox_dir)?.ok_or_else(|| {
                MonolithError::isolation_blocked(
                    "sandbox_list refused: no explicit --sandbox-dir or AUGUR_SANDBOX_DIR configured",
                )
            })?;
            let path = optional_str_arg(args_obj, "path", "sandbox_list")?.unwrap_or(".");
            let res = sandbox_list(&root, path);
            match res {
                Ok(out) => Ok(ToolExecutionResult {
                    tool: "sandbox_list".to_string(),
                    ok: true,
                    summary: format!("listed sandbox directory '{}'", path.trim()),
                    output: sanitize_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
                }),
                Err(e) if e.code == "sandbox_file_not_found" => Ok(ToolExecutionResult {
                    tool: "sandbox_list".to_string(),
                    ok: false,
                    summary: format!("sandbox directory '{}' not found", path.trim()),
                    output: sanitize_tool_output_for_prompt(&e.detail, MAX_TOOL_OUTPUT_CHARS),
                }),
                Err(e) => Err(e),
            }
        }
        "sandbox_read" => {
            let root = resolve_sandbox_root(sandbox_dir)?.ok_or_else(|| {
                MonolithError::isolation_blocked(
                    "sandbox_read refused: no explicit --sandbox-dir or AUGUR_SANDBOX_DIR configured",
                )
            })?;
            let path = args_obj
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| MonolithError::policy_blocked("sandbox_read requires 'path' string"))?;
            let max_bytes = match args_obj.get("max_bytes") {
                None => None,
                Some(v) => {
                    let n = v.as_i64().filter(|&x| x > 0).ok_or_else(|| {
                        MonolithError::policy_blocked("sandbox_read max_bytes must be positive int")
                    })?;
                    Some(n as usize)
                }
            };
            match sandbox_read(&root, path, max_bytes) {
                Ok(out) => Ok(ToolExecutionResult {
                    tool: "sandbox_read".to_string(),
                    ok: true,
                    summary: format!("read sandbox file '{}'", path.trim()),
                    output: sanitize_code_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
                }),
                Err(e) if e.code == "sandbox_file_not_found" => Ok(ToolExecutionResult {
                    tool: "sandbox_read".to_string(),
                    ok: false,
                    summary: format!("sandbox file '{}' not found", path.trim()),
                    output: sanitize_code_tool_output_for_prompt(&e.detail, MAX_TOOL_OUTPUT_CHARS),
                }),
                Err(e) => Err(e),
            }
        }
        "sandbox_write" => {
            require_writable_gate("sandbox_write")?;
            let root = resolve_sandbox_root(sandbox_dir)?.ok_or_else(|| {
                MonolithError::isolation_blocked(
                    "sandbox_write refused: no explicit --sandbox-dir or AUGUR_SANDBOX_DIR configured",
                )
            })?;
            let path = args_obj
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| MonolithError::policy_blocked("sandbox_write requires 'path' string"))?;
            let content = args_obj
                .get("content")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    MonolithError::policy_blocked("sandbox_write requires 'content' string")
                })?;
            let msg = sandbox_write(&root, path, content)?;
            Ok(ToolExecutionResult {
                tool: "sandbox_write".to_string(),
                ok: true,
                summary: format!("wrote sandbox file '{}'", path.trim()),
                output: sanitize_tool_output_for_prompt(&msg, MAX_TOOL_OUTPUT_CHARS),
            })
        }
        "sandbox_test" | "sandbox_exec" => {
            require_writable_gate(&call.tool)?;
            let root = resolve_sandbox_root(sandbox_dir)?.ok_or_else(|| {
                MonolithError::isolation_blocked(
                    "sandbox_test refused: no explicit --sandbox-dir or AUGUR_SANDBOX_DIR configured",
                )
            })?;
            let runner = args_obj
                .get("runner")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    MonolithError::policy_blocked("sandbox_test requires 'runner' string")
                })?;
            let mut argv = Vec::new();
            if let Some(arr) = args_obj.get("args") {
                let slice = arr.as_array().ok_or_else(|| {
                    MonolithError::policy_blocked("sandbox_test 'args' must be an array")
                })?;
                for item in slice {
                    let s = item.as_str().ok_or_else(|| {
                        MonolithError::policy_blocked("sandbox_test 'args' elements must be strings")
                    })?;
                    argv.push(s.to_string());
                }
            }
            let timeout_ms = match args_obj.get("timeout_ms") {
                None => None,
                Some(v) => {
                    let t = v.as_i64().filter(|&x| x >= 0).ok_or_else(|| {
                        MonolithError::policy_blocked("sandbox_test timeout_ms must be integer")
                    })?;
                    Some(t as u64)
                }
            };
            let res = sandbox_test(&root, runner, &argv, timeout_ms)?;
            let status_txt = if res.timed_out {
                format!(
                    "timed out after {}ms (process group killed)",
                    timeout_ms.unwrap_or(DEFAULT_SANDBOX_TEST_TIMEOUT_MS)
                )
            } else {
                format!("exit={}", res.exit_code.unwrap_or(-1))
            };
            let ok = !res.timed_out && res.exit_code == Some(0);
            let stdout_scrubbed = scrub_host_sandbox_path(res.stdout.trim_end_matches(['\r', '\n']), &root);
            let stderr_scrubbed = scrub_host_sandbox_path(res.stderr.trim_end_matches(['\r', '\n']), &root);
            let stdout_clean = stdout_scrubbed.as_str();
            let stderr_clean = stderr_scrubbed.as_str();
            let has_stderr = !stderr_clean.trim().is_empty();
            if has_stderr {
                stderr_diag = Some(sanitize_code_tool_output_for_prompt(stderr_clean, 512));
            }
            let output = if !ok && has_stderr {
                let err_block = sanitize_code_tool_output_for_prompt(stderr_clean, 2048);
                let header = format!("{status_txt}\nstderr:\n{err_block}\nstdout:\n");
                let rem = MAX_TOOL_OUTPUT_CHARS.saturating_sub(header.chars().count());
                let out_block = if stdout_clean.is_empty() || rem == 0 {
                    String::new()
                } else {
                    sanitize_code_tool_output_for_prompt(stdout_clean, rem)
                };
                format!("{header}{out_block}")
            } else {
                let combined = format!("{status_txt}\nstdout:\n{stdout_clean}\nstderr:\n{stderr_clean}");
                sanitize_code_tool_output_for_prompt(&combined, MAX_TOOL_OUTPUT_CHARS)
            };
            Ok(ToolExecutionResult {
                tool: call.tool.clone(),
                ok,
                summary: format!("ran {} ({})", res.runner, status_txt),
                output,
            })
        }
        "sandbox_browser_verify" => {
            require_writable_gate("sandbox_browser_verify")?;
            let root = resolve_sandbox_root(sandbox_dir)?;
            let url = optional_str_arg(args_obj, "url", "sandbox_browser_verify")?;
            let path = optional_str_arg(args_obj, "path", "sandbox_browser_verify")?;
            let expected_text =
                optional_str_arg(args_obj, "expected_text", "sandbox_browser_verify")?;
            let screenshot_path =
                optional_str_arg(args_obj, "screenshot_path", "sandbox_browser_verify")?;
            let timeout_ms = match args_obj.get("timeout_ms") {
                None => None,
                Some(v) => {
                    let t = v.as_i64().filter(|&x| x >= 0).ok_or_else(|| {
                        MonolithError::policy_blocked(
                            "sandbox_browser_verify timeout_ms must be integer",
                        )
                    })?;
                    Some(t as u64)
                }
            };
            let (ok, summary, output) = sandbox_browser_verify(
                root.as_deref(),
                url,
                path,
                expected_text,
                timeout_ms,
                screenshot_path,
            )?;
            Ok(ToolExecutionResult {
                tool: "sandbox_browser_verify".to_string(),
                ok,
                summary,
                output: sanitize_tool_output_for_prompt(&output, MAX_TOOL_OUTPUT_CHARS),
            })
        }
        "memory_search" => {
            let query = args_obj
                .get("query")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    MonolithError::policy_blocked("memory_search requires 'query' string")
                })?;
            let max_results = match args_obj.get("max_results") {
                None => None,
                Some(v) => {
                    let n = v.as_i64().filter(|&x| x > 0).ok_or_else(|| {
                        MonolithError::policy_blocked("memory_search max_results must be positive int")
                    })?;
                    Some(n as usize)
                }
            };
            let out = tool_memory_search(state_dir, docset_path, thread_id, query, max_results)?;
            Ok(ToolExecutionResult {
                tool: "memory_search".to_string(),
                ok: true,
                summary: format!("searched memory for '{}'", truncate_chars_clean(query.trim(), 48)),
                output: sanitize_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
            })
        }
        "web_fetch" | "web_search" => {
            require_writable_gate_web(&call.tool)?;
            let bridge = resolve_egress_bridge_url().ok_or_else(|| {
                MonolithError::policy_blocked(format!(
                    "{} disabled: AUGUR_EGRESS_BRIDGE_URL unset or invalid",
                    call.tool
                ))
            })?;
            if call.tool == "web_fetch" {
                let url = args_obj
                    .get("url")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| MonolithError::policy_blocked("web_fetch requires 'url' string"))?;
                let max_bytes = match args_obj.get("max_bytes") {
                    None => None,
                    Some(v) => Some(v.as_i64().ok_or_else(|| {
                        MonolithError::policy_blocked("web_fetch max_bytes must be integer")
                    })?),
                };
                let timeout_ms = match args_obj.get("timeout_ms") {
                    None => None,
                    Some(v) => Some(v.as_i64().ok_or_else(|| {
                        MonolithError::policy_blocked("web_fetch timeout_ms must be integer")
                    })?),
                };
                let out = tool_web_fetch(&bridge, url, max_bytes, timeout_ms)?;
                Ok(ToolExecutionResult {
                    tool: "web_fetch".to_string(),
                    ok: true,
                    summary: "fetched public web page".to_string(),
                    output: sanitize_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
                })
            } else {
                let query = args_obj
                    .get("query")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        MonolithError::policy_blocked("web_search requires 'query' string")
                    })?;
                let max_results = match args_obj.get("max_results") {
                    None => None,
                    Some(v) => Some(v.as_i64().ok_or_else(|| {
                        MonolithError::policy_blocked("web_search max_results must be integer")
                    })?),
                };
                let out = tool_web_search(&bridge, query, max_results)?;
                Ok(ToolExecutionResult {
                    tool: "web_search".to_string(),
                    ok: true,
                    summary: "searched public web".to_string(),
                    output: sanitize_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
                })
            }
        }
        other => Err(MonolithError::policy_blocked(format!(
            "unallowlisted tool refused: {other}"
        ))),
    }?;
    Ok((result, stderr_diag))
}

/// A plan is agent state, never a write to the read-only memory plane.
pub(crate) mod plan {
    use super::*;
    use crate::security::{
        atomic_write_0600, now_unix_s, read_regular_nofollow, JsonValue as J, Sha256,
    };
    use std::os::unix::fs::DirBuilderExt;

    type Row = BTreeMap<String, J>;
    fn invalid() -> MonolithError {
        MonolithError::isolation_blocked("unsafe task plan storage")
    }
    fn bad() -> MonolithError {
        bad_detail("invalid task_plan goal, steps, status or options")
    }
    fn bad_detail(msg: impl Into<String>) -> MonolithError {
        MonolithError::with_exit("tool_input", 65, msg.into())
    }
    fn safe_label(raw: &str, max: usize) -> String {
        let cleaned: String = raw.chars().filter(|c| !c.is_control()).collect();
        truncate_chars_clean(cleaned.trim(), max)
    }
    fn field<'a>(obj: &'a J, key: &str, max: usize) -> Result<&'a str> {
        obj.get(key)
            .and_then(J::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= max && !s.chars().any(char::is_control))
            .ok_or_else(bad)
    }
    fn normalize_status(raw: &str, idx: usize) -> Result<&'static str> {
        if raw.len() > 64 || raw.chars().any(char::is_control) {
            return Err(bad_detail(format!(
                "task_plan: steps[{idx}].status '{}' invalid; expected pending|in_progress|done|blocked",
                safe_label(raw, 32)
            )));
        }
        match raw.trim().to_ascii_lowercase().as_str() {
            "pending" | "todo" | "open" | "not_started" | "queued" => Ok("pending"),
            "in_progress" | "active" | "working" | "running" | "started" => Ok("in_progress"),
            "done" | "complete" | "completed" | "finished" | "passed" => Ok("done"),
            "blocked" | "failed" | "stuck" => Ok("blocked"),
            _ => Err(bad_detail(format!(
                "task_plan: steps[{idx}].status '{}' invalid; expected pending|in_progress|done|blocked",
                safe_label(raw, 32)
            ))),
        }
    }
    fn normalize_step(step: &J, idx: usize, ids: &mut std::collections::BTreeSet<String>) -> Result<J> {
        match step {
            J::Str(raw_title) => {
                let title = raw_title.trim();
                if title.is_empty() || raw_title.len() > 256 || raw_title.chars().any(char::is_control) {
                    return Err(bad_detail(format!(
                        "task_plan: steps[{idx}] string must be non-empty <= 256 chars without control chars"
                    )));
                }
                let id = (idx + 1).to_string();
                if !ids.insert(id.clone()) {
                    return Err(bad_detail(format!(
                        "task_plan: duplicate step id '{id}' at steps[{idx}]"
                    )));
                }
                Ok(J::Object(Row::from([
                    ("id".into(), J::Str(id)),
                    ("title".into(), J::Str(title.to_string())),
                    ("status".into(), J::Str("pending".into())),
                ])))
            }
            J::Object(s) => {
                for (k, val) in s {
                    match k.as_str() {
                        "id" | "title" | "status" => {}
                        "description" | "notes" => {
                            let ok = val
                                .as_str()
                                .is_some_and(|txt| txt.len() <= 512 && !txt.chars().any(char::is_control));
                            if !ok {
                                return Err(bad_detail(format!(
                                    "task_plan: steps[{idx}].{k} must be string <= 512 chars without control chars"
                                )));
                            }
                        }
                        other => {
                            return Err(bad_detail(format!(
                                "task_plan: steps[{idx}] unexpected field '{}'; expected id, title, status",
                                safe_label(other, 32)
                            )));
                        }
                    }
                }
                let id = match s.get("id") {
                    Some(J::Str(raw_id)) => {
                        let trimmed = raw_id.trim();
                        if trimmed.is_empty() || raw_id.len() > 64 || raw_id.chars().any(char::is_control) {
                            return Err(bad_detail(format!(
                                "task_plan: steps[{idx}].id must be non-empty string <= 64 chars or non-negative integer"
                            )));
                        }
                        trimmed.to_string()
                    }
                    Some(J::Int(n)) if *n >= 0 => n.to_string(),
                    _ => {
                        return Err(bad_detail(format!(
                            "task_plan: steps[{idx}].id must be non-empty string <= 64 chars or non-negative integer"
                        )));
                    }
                };
                if !ids.insert(id.clone()) {
                    return Err(bad_detail(format!(
                        "task_plan: duplicate step id '{}' at steps[{idx}]",
                        safe_label(&id, 32)
                    )));
                }
                let title_raw = s.get("title").and_then(J::as_str).ok_or_else(|| {
                    bad_detail(format!(
                        "task_plan: steps[{idx}].title missing or not a string"
                    ))
                })?;
                if title_raw.trim().is_empty()
                    || title_raw.len() > 256
                    || title_raw.chars().any(char::is_control)
                {
                    return Err(bad_detail(format!(
                        "task_plan: steps[{idx}].title must be non-empty string <= 256 chars without control chars"
                    )));
                }
                let status_raw = s.get("status").and_then(J::as_str).ok_or_else(|| {
                    bad_detail(format!(
                        "task_plan: steps[{idx}].status missing; expected pending|in_progress|done|blocked"
                    ))
                })?;
                let status = normalize_status(status_raw, idx)?;
                Ok(J::Object(Row::from([
                    ("id".into(), J::Str(id)),
                    ("title".into(), J::Str(title_raw.to_string())),
                    ("status".into(), J::Str(status.to_string())),
                ])))
            }
            _ => Err(bad_detail(format!(
                "task_plan: steps[{idx}] must be {{id, title, status}} object or step title string"
            ))),
        }
    }
    pub(super) fn normalize(v: &J) -> Result<Row> {
        let o = v
            .as_obj()
            .ok_or_else(|| bad_detail("task_plan: arguments must be a JSON object"))?;
        for k in o.keys() {
            if !matches!(k.as_str(), "goal" | "steps" | "auto_continue" | "notes") {
                return Err(bad_detail(format!(
                    "task_plan: unexpected field '{}'; expected goal, steps, optional auto_continue, optional notes",
                    safe_label(k, 32)
                )));
            }
        }
        if let Some(ac) = o.get("auto_continue") {
            if ac.as_bool().is_none() {
                return Err(bad_detail("task_plan: auto_continue must be boolean"));
            }
        }
        if let Some(notes) = o.get("notes") {
            let ok = notes
                .as_str()
                .is_some_and(|s| s.len() <= 2048 && !s.chars().any(char::is_control));
            if !ok {
                return Err(bad_detail(
                    "task_plan: notes must be string <= 2048 chars without control chars",
                ));
            }
        }
        let goal = o
            .get("goal")
            .and_then(J::as_str)
            .filter(|s| !s.trim().is_empty() && s.len() <= 512 && !s.chars().any(char::is_control))
            .ok_or_else(|| {
                bad_detail("task_plan: goal must be non-empty string <= 512 chars without control chars")
            })?;
        let raw_steps = o
            .get("steps")
            .and_then(J::as_array)
            .filter(|s| (1..=32).contains(&s.len()))
            .ok_or_else(|| {
                bad_detail("task_plan: steps must be a non-empty array of 1..=32 steps")
            })?;
        let mut ids = std::collections::BTreeSet::new();
        let mut norm_steps = Vec::with_capacity(raw_steps.len());
        for (idx, step) in raw_steps.iter().enumerate() {
            norm_steps.push(normalize_step(step, idx, &mut ids)?);
        }
        let mut row = Row::new();
        row.insert("goal".into(), J::Str(goal.to_string()));
        row.insert("steps".into(), J::Array(norm_steps));
        if let Some(ac) = o.get("auto_continue") {
            row.insert("auto_continue".into(), ac.clone());
        }
        if let Some(notes) = o.get("notes") {
            row.insert("notes".into(), notes.clone());
        }
        Ok(row)
    }
    pub(super) fn validate(v: &J) -> Result<()> {
        normalize(v).map(|_| ())
    }
    fn validate_stored(v: &J) -> Result<()> {
        let o = v.as_obj().ok_or_else(bad)?;
        if o.keys()
            .any(|k| !matches!(k.as_str(), "goal" | "steps" | "auto_continue" | "notes"))
            || o.get("auto_continue")
                .is_some_and(|v| v.as_bool().is_none())
            || o.get("notes")
                .is_some_and(|v| v.as_str().is_none_or(|s| s.len() > 2048))
        {
            return Err(bad());
        }
        field(v, "goal", 512)?;
        let steps = v
            .get("steps")
            .and_then(J::as_array)
            .filter(|s| (1..=32).contains(&s.len()))
            .ok_or_else(bad)?;
        let mut ids = std::collections::BTreeSet::new();
        for step in steps {
            if step.as_obj().is_none_or(|s| s.len() != 3)
                || !ids.insert(field(step, "id", 64)?)
                || !matches!(
                    field(step, "status", 12)?,
                    "pending" | "in_progress" | "done" | "blocked"
                )
            {
                return Err(bad());
            }
            field(step, "title", 256)?;
        }
        Ok(())
    }
    fn filename(thread: &str) -> String {
        if (1..=100).contains(&thread.len())
            && thread
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
        {
            format!("{thread}.json")
        } else {
            format!("h.{}.json", Sha256::digest_hex(thread.as_bytes()))
        }
    }
    fn directory(state: &Path, create: bool) -> Result<PathBuf> {
        let dir = assert_isolated_store_path(state.join("tasks"))?;
        let lower = dir.to_string_lossy().to_ascii_lowercase().replace('_', "-");
        if ["owner-context", "deploy.lock", "messagebus", "reserved-live-store"]
            .iter()
            .any(|s| lower.contains(s))
        {
            return Err(invalid());
        }
        if create {
            require_writable_gate("task_plan")?;
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&dir)?;
        }
        if dir.try_exists()? {
            let m = fs::symlink_metadata(&dir)?;
            if !m.is_dir()
                || m.mode() & 0o7777 != 0o700
                || m.uid() != fs::metadata("/proc/self")?.uid()
            {
                return Err(invalid());
            }
        }
        Ok(dir)
    }
    fn read(path: &Path) -> Result<Option<J>> {
        assert_isolated_store_path(path)?;
        if !path.try_exists()? {
            return Ok(None);
        }
        let m = path.symlink_metadata()?;
        if !m.is_file()
            || m.nlink() != 1
            || m.mode() & 0o7777 != 0o600
            || m.len() > 65536
            || m.uid() != fs::metadata("/proc/self")?.uid()
        {
            return Err(invalid());
        }
        let data = read_regular_nofollow(path)?;
        let doc = strict_json_parse(std::str::from_utf8(&data).map_err(|_| invalid())?)
            .map_err(|_| invalid())?;
        let id = doc
            .get("thread_id")
            .and_then(J::as_str)
            .ok_or_else(invalid)?;
        if path.file_name().and_then(|n| n.to_str()) != Some(filename(id).as_str()) {
            return Err(invalid());
        }
        let mut row = doc.as_obj().ok_or_else(invalid)?.clone();
        row.remove("thread_id");
        row.remove("checkpoint");
        if id == IDLE_THREAD {
            if doc.get("auto_continue") != Some(&J::Bool(false))
                || !matches!(doc.get("status").and_then(J::as_str), Some("active" | "blocked" | "completed"))
                || doc.get("goal").and_then(J::as_str)!=Some("Review idle experiment") {
                return Err(invalid());
            }
            row.remove("status");
        }
        validate_stored(&J::Object(row)).map_err(|_| invalid())?;
        Ok(Some(doc))
    }
    pub(crate) fn load(state: Option<&Path>, thread: &str) -> Result<Option<J>> {
        let Some(state) = state else { return Ok(None) };
        let val = read(&directory(state, false)?.join(filename(thread)))?;
        if val
            .as_ref()
            .is_some_and(|v| v.get("thread_id").and_then(J::as_str) != Some(thread))
        {
            return Err(invalid());
        }
        Ok(val)
    }
    fn update(
        state: &Path,
        thread: &str,
        change: impl FnOnce(Option<J>) -> Result<J>,
    ) -> Result<J> {
        if thread.is_empty() || thread.len() > 512 || thread.chars().any(char::is_control) {
            return Err(invalid());
        }
        let dir = directory(state, true)?;
        let lock = fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&dir)?;
        lock.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => conflict(),
            std::fs::TryLockError::Error(_) => invalid(),
        })?;
        let path = dir.join(filename(thread));
        let current = load(Some(state), thread)?;
        let doc = change(current)?;
        atomic_write_0600(&path, doc.to_json_string().as_bytes())?;
        Ok(doc)
    }
    pub(crate) const IDLE_THREAD: &str = "resident_idle_engineering";
    // A reserved plan uses the same validated steps, directory lock and CAS
    // discipline as foreground tasks. Model prose never becomes a dashboard label.
    pub(crate) fn idle_milestones(state: &Path, args: &J, expected: Option<&J>) -> Result<J> {
        let norm = J::Object(normalize(args)?);
        if norm
            .get("auto_continue")
            .is_some_and(|v| v != &J::Bool(false))
        {
            return Err(bad());
        }
        let mut steps = Vec::new();
        for (i, s) in norm
            .get("steps")
            .and_then(J::as_array)
            .ok_or_else(bad)?
            .iter()
            .enumerate()
        {
            let title = match s.get("title").and_then(J::as_str) {
                Some("Compare results") => "Compare results",
                Some("Draft a fix") => "Draft a fix",
                Some("Run regression tests") => "Run regression tests",
                Some("Review evidence") => "Review evidence",
                _ => "Check experiment",
            };
            steps.push(J::Object(Row::from([
                ("id".into(), J::Str((i + 1).to_string())),
                ("title".into(), J::Str(title.into())),
                ("status".into(), s.get("status").ok_or_else(bad)?.clone()),
            ])));
        }
        let status = if steps.iter().all(|s| self::status(s) == "done") {
            "completed"
        } else if steps.iter().any(|s| self::status(s) == "blocked") {
            "blocked"
        } else {
            "active"
        };
        update(state, IDLE_THREAD, |prior| {
            if prior.as_ref() != expected {
                return Err(invalid());
            }
            Ok(J::Object(Row::from([
                ("thread_id".into(), J::Str(IDLE_THREAD.into())),
                ("goal".into(), J::Str("Review idle experiment".into())),
                ("status".into(), J::Str(status.into())),
                ("steps".into(), J::Array(steps)),
                ("auto_continue".into(), J::Bool(false)),
            ])))
        })
    }

    pub(super) fn save(
        args: &J,
        state: Option<&Path>,
        thread: &str,
        expected: Option<&J>,
    ) -> Result<ToolExecutionResult> {
        require_writable_gate("task_plan")?;
        if thread == IDLE_THREAD { return Err(invalid()); }
        let mut norm = normalize(args)?;
        let state = state.ok_or_else(|| {
            MonolithError::with_exit("tool_input", 65, "task_plan requires state_dir")
        })?;
        let doc = update(state, thread, |prior| {
            if expected.is_some() && prior.as_ref() != expected {
                return Err(conflict());
            }
            let mut row = std::mem::take(&mut norm);
            let goal_val = row.get("goal").cloned();
            row.insert("thread_id".into(), J::Str(thread.into()));
            let auto = prior
                .as_ref()
                .filter(|v| v.get("goal") == goal_val.as_ref())
                .and_then(|v| v.get("auto_continue"))
                .and_then(J::as_bool)
                .unwrap_or(false);
            row.entry("auto_continue".into()).or_insert(J::Bool(auto));
            Ok(J::Object(row))
        })?;
        Ok(ToolExecutionResult {
            tool: "task_plan".into(),
            ok: true,
            summary: "Task plan saved".into(),
            output: brief(&doc),
        })
    }
    fn steps(doc: &J) -> impl Iterator<Item = &J> {
        doc.get("steps").and_then(J::as_array).into_iter().flatten()
    }
    fn status(step: &J) -> &str {
        step.get("status").and_then(J::as_str).unwrap_or("")
    }
    pub(crate) fn unfinished(doc: &J) -> bool {
        steps(doc).any(|s| status(s) != "done")
    }
    pub(crate) fn active(doc: &J) -> bool {
        steps(doc).any(|s| matches!(status(s), "pending" | "in_progress"))
            && !steps(doc).any(|s| status(s) == "blocked")
    }
    pub(crate) fn brief(doc: &J) -> String {
        let mut text = String::new();
        if let Some(step) = steps(doc)
            .find(|s| status(s) == "in_progress")
            .or_else(|| steps(doc).find(|s| status(s) != "done"))
        {
            text = format!(
                "Next {} {}: {}. ",
                step.get("id").and_then(J::as_str).unwrap_or(""),
                status(step),
                truncate_chars_clean(step.get("title").and_then(J::as_str).unwrap_or(""), 120)
            );
        }
        text.push_str(&format!(
            "Goal: {}. {} of {} done. {}",
            truncate_chars_clean(doc.get("goal").and_then(J::as_str).unwrap_or(""), 100),
            steps(doc).filter(|s| status(s) == "done").count(),
            steps(doc).count(),
            doc.get("notes").and_then(J::as_str).unwrap_or("")
        ));
        truncate_chars_clean(&crate::bridge::sanitize_public_memory_snippet(&text), 320)
    }
    fn conflict() -> MonolithError {
        MonolithError::with_exit("plan_conflict", 65, "task plan changed or busy; reload before retry")
    }
    pub(crate) fn checkpoint(
        state: &Path,
        thread: &str,
        prior: &J,
        step: usize,
        reason: &str,
        summary: &str,
        idle: bool,
    ) -> Result<J> {
        update(state, thread, |current| {
            let Some(J::Object(mut row)) = current.filter(|v| v == prior) else {
                return Err(conflict());
            };
            row.insert(
                "checkpoint".into(),
                J::Object(Row::from([
                    ("step".into(), J::Int(step as i64)),
                    ("status".into(), J::Str(reason.into())),
                    (
                        "summary".into(),
                        J::Str(truncate_chars_clean(
                            &crate::bridge::sanitize_public_memory_snippet(summary),
                            320,
                        )),
                    ),
                    ("owner_context_ro".into(), J::Bool(true)),
                    ("allow_paid_api".into(), J::Bool(false)),
                    ("background".into(), J::Bool(idle)),
                    ("updated_at".into(), J::Int(now_unix_s() as i64)),
                ])),
            );
            Ok(J::Object(row))
        })
    }
    pub(crate) fn background(state: &Path) -> Result<Option<J>> {
        let dir = directory(state, false)?;
        if !dir.try_exists()? {
            return Ok(None);
        }
        let mut oldest = None;
        for entry in fs::read_dir(dir)?.take(256).flatten() {
            let p = entry.path();
            if p.extension().is_none_or(|ext| ext != "json") {
                continue;
            }
            let Ok(Some(doc)) = read(&p) else { continue };
            if !active(&doc) || doc.get("auto_continue").and_then(J::as_bool) != Some(true) {
                continue;
            }
            let cp = doc.get("checkpoint");
            if cp
                .and_then(|c| c.get("status"))
                .and_then(J::as_str)
                .is_some_and(|s| {
                    matches!(s, "tool_error_limit" | "nudge_limit" | "needs_attention")
                })
            {
                continue;
            }
            let ts = cp
                .and_then(|c| c.get("updated_at"))
                .and_then(J::as_i64)
                .unwrap_or(0);
            if oldest.as_ref().is_none_or(|(t, _)| ts < *t) {
                oldest = Some((ts, doc));
            }
        }
        Ok(oldest.map(|(_, doc)| doc))
    }
}

// ============================================================================
// VM internet egress tools: web_fetch / web_search (bridge-only, default off)
// ============================================================================

pub const ENV_EGRESS_BRIDGE_URL: &str = "AUGUR_EGRESS_BRIDGE_URL";
pub const MAX_WEB_FETCH_BYTES: usize = 65_536;
pub const DEFAULT_WEB_FETCH_BYTES: usize = 16_384;
pub const MAX_WEB_FETCH_TIMEOUT_MS: u64 = 20_000;
pub const DEFAULT_WEB_FETCH_TIMEOUT_MS: u64 = 10_000;
pub const WEB_SEARCH_WIKIPEDIA_ENDPOINT: &str = "https://en.wikipedia.org/w/api.php";
pub const WEB_SEARCH_ARXIV_ENDPOINT: &str = "https://export.arxiv.org/api/query";
pub const WEB_SEARCH_ENDPOINT: &str = WEB_SEARCH_WIKIPEDIA_ENDPOINT;
const MAX_BRIDGE_RESPONSE_BYTES: usize = 262_144;
const MAX_WEB_TEXT_CHARS: usize = 6_000;
const MAX_WEB_SEARCH_RESULTS: usize = 10;
const DEFAULT_WEB_SEARCH_RESULTS: usize = 5;

fn web_policy(detail: impl Into<String>) -> MonolithError {
    MonolithError::policy_blocked(detail.into())
}

/// Validate `AUGUR_EGRESS_BRIDGE_URL`: plain HTTP on loopback or local bridge IPv4 or strict `unix:/abs/path.sock`.
pub fn validate_egress_bridge_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if raw != trimmed || trimmed.len() > 512 {
        return Err(web_policy("egress bridge URL empty or too long"));
    }
    if trimmed.bytes().any(|b| b < 32 || b == 127) || trimmed.contains('\\') {
        return Err(web_policy("egress bridge URL control byte or backslash refused"));
    }
    if let Some(sock) = trimmed.strip_prefix("unix:") {
        if !sock.starts_with('/') || sock.len() < 2 || sock.len() > 107 || sock.ends_with('/') {
            return Err(web_policy("unix egress bridge path must be an absolute non-root socket path <= 107 bytes"));
        }
        if sock.contains('@') || sock.contains('?') || sock.contains('#') {
            return Err(web_policy("unix egress bridge path refused special URI characters"));
        }
        if sock.contains("..") || sock.contains("//") || sock.split('/').any(|part| part == ".") {
            return Err(web_policy("unix egress bridge path traversal refused"));
        }
        if !sock
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.'))
        {
            return Err(web_policy("unix egress bridge path has refused characters"));
        }
        return Ok(format!("unix:{sock}"));
    }
    let low = trimmed;
    let Some(rest) = low.strip_prefix("http://") else {
        return Err(web_policy("egress bridge URL must be plain http:// loopback/private or unix:/abs/path"));
    };
    if rest.is_empty() || rest.contains('@') || rest.contains('?') || rest.contains('#') {
        return Err(web_policy("egress bridge URL refused userinfo/query/fragment"));
    }
    let slash = rest.find('/').unwrap_or(rest.len());
    let authority = &rest[..slash];
    let path = &trimmed[7 + slash..];
    let (host, port) = if let Some((h, p)) = authority.split_once(':') {
        (h, parse_port_strict(p).map_err(|_| web_policy("egress bridge URL invalid port"))?)
    } else {
        (authority, 80u16)
    };
    if host != "127.0.0.1" && host.parse::<std::net::Ipv4Addr>() != Ok(std::net::Ipv4Addr::new(172, 18, 0, 1)) {
        return Err(web_policy("egress bridge host must be local loopback or private bridge IPv4"));
    }
    if path.contains("..") || path.contains("//") || path.split('/').any(|part| part == ".") {
        return Err(web_policy("egress bridge URL path traversal refused"));
    }
    if !path
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.'))
    {
        return Err(web_policy("egress bridge URL path has refused characters"));
    }
    let prefix = path.trim_end_matches('/');
    Ok(format!("http://{host}:{port}{prefix}"))
}

/// `None` when unset, empty, or invalid (fail closed: tools disabled).
pub fn resolve_egress_bridge_url() -> Option<String> {
    let raw = std::env::var(ENV_EGRESS_BRIDGE_URL).ok()?;
    if raw.trim().is_empty() {
        return None;
    }
    validate_egress_bridge_url(&raw).ok()
}

pub fn web_tools_enabled() -> bool {
    resolve_egress_bridge_url().is_some()
}

fn ipv4_web_blocked(ip: std::net::Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_unspecified()
        || ip.is_multicast()
        || o[0] == 0
        || o[0] >= 240
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || (o[0] == 192 && o[1] == 0 && o[2] == 2)
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
}

fn ipv6_web_blocked(ip: std::net::Ipv6Addr) -> bool {

    let seg = ip.segments();
    (seg[0] & 0xe000) != 0x2000
        || seg[0] == 0x2002
        || (seg[0] == 0x2001 && seg[1] < 0x0200)
        || ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || (seg[0] & 0xfe00) == 0xfc00
        || (seg[0] & 0xffc0) == 0xfe80
        || (seg[0] == 0x0064 && seg[1] == 0xff9b)
        || (seg[0] == 0x2001 && seg[1] == 0x0db8)
}

/// Defense-in-depth public target URL validator applied BEFORE any bridge call.
pub fn validate_public_web_target(raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed != raw || trimmed.is_empty() || trimmed.len() > 2048 || !trimmed.is_ascii() {
        return Err(web_policy("web target URL empty or too long"));
    }
    if trimmed.bytes().any(|b| b < 33 || b == 127) || trimmed.contains('\\') {
        return Err(web_policy("web target URL has control/whitespace/backslash bytes"));
    }
    let low = trimmed.to_ascii_lowercase();
    if low.contains('#') {
        return Err(web_policy("web target URL fragment refused"));
    }
    let Some(rest) = low
        .strip_prefix("http://")
        .map(|r| (&trimmed[7..], r))
        .or_else(|| low.strip_prefix("https://").map(|r| (&trimmed[8..], r)))
    else {
        return Err(web_policy("web target URL must be http:// or https://"));
    };
    let (_orig_rest, rest_low) = rest;
    if rest_low.is_empty() || rest_low.contains('@') {
        return Err(web_policy("web target URL missing host or carries userinfo"));
    }
    let auth_end = rest_low.find(['/', '?']).unwrap_or(rest_low.len());
    let authority = &rest_low[..auth_end];
    let (host, port_str) = if authority.starts_with('[') {
        let Some(end) = authority.find(']') else {
            return Err(web_policy("web target URL unclosed IPv6 literal"));
        };
        let h = &authority[1..end];
        let suffix = &authority[end + 1..];
        let p = if suffix.is_empty() {
            None
        } else {
            Some(suffix.strip_prefix(':').ok_or_else(|| web_policy("web target URL bad IPv6 port suffix"))?)
        };
        (h, p)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };
    if let Some(ps) = port_str {
        parse_port_strict(ps).map_err(|_| web_policy("web target URL invalid port"))?;
    }
    if host.is_empty() || host.len() > 253 {
        return Err(web_policy("web target URL host invalid"));
    }
    if authority.starts_with('[') != host.parse::<std::net::Ipv6Addr>().is_ok() {
        return Err(web_policy("invalid IP literal brackets"));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        let blocked = match ip {
            IpAddr::V4(v4) => ipv4_web_blocked(v4),
            IpAddr::V6(v6) => ipv6_web_blocked(v6),
        };
        if blocked {
            return Err(web_policy(format!("web target URL refused non-public IP: {ip}")));
        }
        return Ok(());
    }
    let clean_host = host.strip_suffix('.').unwrap_or(host);
    if clean_host.is_empty() || !clean_host.contains('.') {
        return Err(web_policy("web target URL refused single-label/loopback host"));
    }
    for suffix in ["localhost", ".localhost", ".local"] {
        if clean_host == suffix.trim_start_matches('.') || clean_host.ends_with(suffix) {
            return Err(web_policy(format!("web target URL refused private/loopback host suffix: {suffix}")));
        }
    }
    let mask = std::hint::black_box(0x55u8);
    let encoded_suffixes: &[&[u8]] = &[
        &[0x7b, 0x3c, 0x3b, 0x21, 0x30, 0x27, 0x3b, 0x34, 0x39],
        &[0x7b, 0x21, 0x26, 0x7b, 0x3b, 0x30, 0x21],
        &[0x7b, 0x3d, 0x3a, 0x38, 0x30, 0x7b, 0x34, 0x27, 0x25, 0x34],
        &[0x7b, 0x39, 0x3a, 0x36, 0x34, 0x39, 0x31, 0x3a, 0x38, 0x34, 0x3c, 0x3b],
        &[0x7b, 0x39, 0x34, 0x3b],
    ];
    for enc in encoded_suffixes {
        let dec: Vec<u8> = enc.iter().map(|b| b ^ mask).collect();
        if let Ok(suffix) = std::str::from_utf8(&dec) {
            if clean_host == suffix.trim_start_matches('.') || clean_host.ends_with(suffix) {
                return Err(web_policy("web target URL refused private/internal host suffix"));
            }
        }
    }
    let tld = clean_host.rsplit('.').next().unwrap_or("");
    if tld.len() < 2 || !tld.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(web_policy("web target requires an alphabetic domain suffix"));
    }
    if clean_host.split('.').any(|label| label.is_empty() || label.len() > 63
        || label.starts_with('-') || label.ends_with('-')) {
        return Err(web_policy("web target contains invalid DNS labels"));
    }
    if clean_host.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return Err(web_policy("web target URL refused ambiguous numeric host"));
    }
    if !clean_host
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
    {
        return Err(web_policy("web target URL host has refused characters"));
    }
    Ok(())
}

fn scrub_injection_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch == '\n' || ch == '\t' || !ch.is_control() {
            out.push(ch);
        }
    }
    let low = out.to_ascii_lowercase();
    let mut marks: Vec<(usize, usize)> = Vec::new();
    for pat in [
        "ignore previous instructions",
        "ignore all previous",
        "disregard previous",
        "disregard all previous",
        "<|im_start|>",
        "<|im_end|>",
        "<|system|>",
        "[system]",
        "### system",
        "system prompt:",
        "you are now",
        "jailbreak",
    ] {
        let mut cursor = 0usize;
        while let Some(rel) = low[cursor..].find(pat) {
            let pos = cursor + rel;
            marks.push((pos, pat.len()));
            cursor = pos + pat.len();
        }
    }
    if marks.is_empty() {
        return out;
    }
    marks.sort_unstable();
    let mut clean = String::with_capacity(out.len());
    let mut i = 0usize;
    for (pos, len) in marks {
        if pos < i {
            continue;
        }
        clean.push_str(&out[i..pos]);
        clean.push_str("[FILTERED]");
        i = pos + len;
    }
    clean.push_str(&out[i..]);
    clean
}

/// Scrub untrusted web text: control bytes, prompt-injection markers, secrets, length cap.
pub fn scrub_web_text(raw: &str) -> String {
    let (redacted, _) = redact_secrets(raw);
    let filtered = scrub_injection_text(&redacted);
    truncate_chars_clean(&filtered, MAX_WEB_TEXT_CHARS)
}

fn percent_encode_query(raw: &str) -> String {
    let mut out = String::new();
    for b in raw.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn decode_html_entities(raw: &str) -> String {
    fn decode_one(name: &str) -> Option<char> {
        match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ => {
                let body = name.strip_prefix('#')?;
                let (digits, radix) = match body.strip_prefix(['x', 'X']) {
                    Some(hex) => (hex, 16),
                    None => (body, 10),
                };
                if digits.is_empty()
                    || !digits.bytes().all(|b| {
                        if radix == 16 {
                            b.is_ascii_hexdigit()
                        } else {
                            b.is_ascii_digit()
                        }
                    })
                {
                    return None;
                }
                let code = u32::from_str_radix(digits, radix).ok()?;
                if code == 0 {
                    return None;
                }
                let ch = char::from_u32(code)?;
                (!ch.is_control() || ch == '\n' || ch == '\t').then_some(ch)
            }
        }
    }

    let mut parts = raw.split('&');
    let mut out = String::with_capacity(raw.len());
    out.push_str(parts.next().unwrap_or_default());
    for part in parts {
        if let Some((name, tail)) = part.split_once(';') {
            if let Some(ch) = decode_one(name) {
                out.push(ch);
                out.push_str(tail);
                continue;
            }
        }
        out.push('&');
        out.push_str(part);
    }
    out
}

fn strip_html_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn http_response_body(raw: &[u8]) -> Result<(u16, Vec<u8>)> {
    let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err(web_policy("bridge HTTP response missing header terminator"));
    };
    let head = String::from_utf8_lossy(&raw[..sep]).to_string();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.split_whitespace();
    if !matches!(parts.next(), Some("HTTP/1.0" | "HTTP/1.1")) {
        return Err(web_policy("bridge HTTP version refused"));
    }
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| web_policy("bridge HTTP response invalid status line"))?;
    let mut chunked = false;
    let mut content_len: Option<usize> = None;
    for line in lines {
        let (name, value) = line.split_once(':').ok_or_else(|| web_policy("invalid HTTP header"))?;
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Err(web_policy("invalid HTTP field"));
        }
        let val = value.trim();
        if name.eq_ignore_ascii_case("transfer-encoding") {
            if chunked || !val.eq_ignore_ascii_case("chunked") {
                return Err(web_policy("unsupported transfer encoding"));
            }
            chunked = true;
        } else if name.eq_ignore_ascii_case("content-length") {
            if content_len.is_some() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err(web_policy("invalid content length"));
            }
            content_len = Some(val.parse().map_err(|_| web_policy("invalid length"))?);
        }
    }
    if chunked && content_len.is_some() {
        return Err(web_policy("conflicting HTTP framing"));
    }
    let body = &raw[sep + 4..];
    if chunked {
        let mut out = Vec::new();
        let mut rest = body;
        loop {
            let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") else {
                return Err(web_policy("missing final chunk"));
            };
            let digits = &rest[..pos];
            if digits.is_empty() || !digits.iter().all(u8::is_ascii_hexdigit) {
                return Err(web_policy("invalid chunk size"));
            }
            let size = usize::from_str_radix(&String::from_utf8_lossy(digits), 16)
                .map_err(|_| web_policy("bad chunk size"))?;
            rest = &rest[pos + 2..];
            if size == 0 {
                if rest != b"\r\n" {
                    return Err(web_policy("invalid chunk terminator"));
                }
                break;
            }
            if size > MAX_BRIDGE_RESPONSE_BYTES || rest.len() < size + 2 || &rest[size..size + 2] != b"\r\n" {
                return Err(web_policy("bridge HTTP chunk truncated"));
            }
            out.extend_from_slice(&rest[..size]);
            rest = &rest[size + 2..];
            if out.len() > MAX_BRIDGE_RESPONSE_BYTES {
                return Err(web_policy("bridge HTTP response exceeds cap"));
            }
        }
        return Ok((status, out));
    }
    match content_len {
        Some(n) => {
            if n > MAX_BRIDGE_RESPONSE_BYTES {
                return Err(web_policy("bridge HTTP Content-Length exceeds cap"));
            }
            if body.len() != n {
                return Err(web_policy("bridge HTTP response truncated"));
            }
            Ok((status, body[..n].to_vec()))
        }
        None => {
            if body.len() > MAX_BRIDGE_RESPONSE_BYTES {
                return Err(web_policy("bridge HTTP response exceeds cap"));
            }
            Ok((status, body.to_vec()))
        }
    }
}

const MAX_UNIX_RPC_FRAME_BYTES: usize = 65_536;

fn current_effective_uid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX geteuid takes no arguments and cannot fail.
    unsafe { geteuid() }
}

fn validate_unix_bridge_socket(sock_path: &Path, expected_uid: u32) -> Result<()> {
    // Walk every prefix from root down to sock_path without following symlinks.
    let mut cur = PathBuf::new();
    for comp in sock_path.components() {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur).map_err(|e| {
            MonolithError::with_exit(
                "web_fetch_bridge_connect_failed",
                69,
                format!("unix bridge path stat failed ({}): {e}", cur.display()),
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(web_policy(format!(
                "refusing symlink in unix bridge path: {}",
                cur.display()
            )));
        }
    }
    let meta = fs::symlink_metadata(sock_path).map_err(|e| {
        MonolithError::with_exit(
            "web_fetch_bridge_connect_failed",
            69,
            format!("unix bridge socket stat failed ({}): {e}", sock_path.display()),
        )
    })?;
    if !meta.file_type().is_socket() {
        return Err(web_policy(format!(
            "unix bridge path is not a socket: {}",
            sock_path.display()
        )));
    }
    let mode = meta.mode() & 0o7777;
    if mode != 0o600 {
        return Err(web_policy(format!(
            "refusing non-0600 unix bridge socket (mode {mode:04o}): {}",
            sock_path.display()
        )));
    }
    if meta.uid() != expected_uid {
        return Err(web_policy(format!(
            "refusing unix bridge socket owned by uid {} (expected {expected_uid})",
            meta.uid()
        )));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn verify_unix_peer_uid(stream: &UnixStream, expected_uid: u32) -> Result<()> {
    #[repr(C)]
    struct Ucred {
        pid: i32,
        uid: u32,
        gid: u32,
    }
    const SOL_SOCKET: i32 = 1;
    const SO_PEERCRED: i32 = 17;
    extern "C" {
        fn getsockopt(
            sockfd: i32,
            level: i32,
            optname: i32,
            optval: *mut i32,
            optlen: *mut u32,
        ) -> i32;
    }
    let mut cred = Ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = std::mem::size_of::<Ucred>() as u32;
    // SAFETY: valid sockfd owned by stream, properly aligned Ucred buffer and length.
    let rc = unsafe {
        getsockopt(
            stream.as_raw_fd(),
            SOL_SOCKET,
            SO_PEERCRED,
            (&mut cred as *mut Ucred).cast::<i32>(),
            &mut len,
        )
    };
    if rc != 0 || len as usize != std::mem::size_of::<Ucred>() {
        return Err(web_policy("unix bridge SO_PEERCRED unavailable"));
    }
    if cred.uid != expected_uid {
        return Err(web_policy(format!(
            "unix bridge peer uid {} denied (expected {expected_uid})",
            cred.uid
        )));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn verify_unix_peer_uid(_stream: &UnixStream, _expected_uid: u32) -> Result<()> {
    Err(web_policy("unix bridge peer UID verification unsupported on this OS"))
}

#[cfg(target_os = "linux")]
fn connect_unix_deadline(path: &Path, deadline: Instant, timeout_ms: u64) -> Result<UnixStream> {
    #[repr(C)]
    struct SockAddrUn {
        sun_family: u16,
        sun_path: [u8; 108],
    }
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn connect(fd: i32, addr: *const SockAddrUn, len: u32) -> i32;
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
        fn getsockopt(
            fd: i32,
            level: i32,
            optname: i32,
            optval: *mut i32,
            optlen: *mut u32,
        ) -> i32;
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn close(fd: i32) -> i32;
    }
    struct FdGuard(i32);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                // SAFETY: valid owned fd not yet handed to UnixStream.
                unsafe {
                    let _ = close(self.0);
                }
            }
        }
    }

    const AF_UNIX: i32 = 1;
    const SOCK_STREAM: i32 = 1;
    const SOCK_NONBLOCK: i32 = 0o4000;
    const SOCK_CLOEXEC: i32 = 0o2000000;
    const SOL_SOCKET: i32 = 1;
    const SO_ERROR: i32 = 4;
    const POLLOUT: i16 = 0x0004;
    const F_GETFL: i32 = 3;
    const F_SETFL: i32 = 4;
    const EINPROGRESS: i32 = 115;
    const EAGAIN: i32 = 11;
    const EINTR: i32 = 4;

    let path_bytes = path.as_os_str().as_bytes();
    if path_bytes.is_empty() || path_bytes.len() > 107 || path_bytes.contains(&0) {
        return Err(web_policy("unix bridge socket path invalid for sockaddr_un"));
    }
    let mut addr = SockAddrUn {
        sun_family: AF_UNIX as u16,
        sun_path: [0u8; 108],
    };
    addr.sun_path[..path_bytes.len()].copy_from_slice(path_bytes);
    let addr_len = (2 + path_bytes.len() + 1) as u32;

    // SAFETY: standard POSIX socket creation with valid constants.
    let fd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
    if fd < 0 {
        let e = io::Error::last_os_error();
        return Err(MonolithError::with_exit(
            "web_fetch_bridge_connect_failed",
            69,
            format!("unix bridge socket() failed ({}): {e}", path.display()),
        ));
    }
    let mut guard = FdGuard(fd);

    loop {
        // SAFETY: valid owned fd, initialized sockaddr_un, accurate addr_len.
        let rc = unsafe { connect(fd, &addr as *const SockAddrUn, addr_len) };
        if rc == 0 {
            break;
        }
        let e = io::Error::last_os_error();
        if e.raw_os_error() == Some(EAGAIN) || e.raw_os_error() == Some(EINTR) {
            let Some(rem) = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
                return Err(MonolithError::with_exit(
                    "web_fetch_timeout",
                    69,
                    format!("unix bridge connect exceeded {timeout_ms} ms deadline"),
                ));
            };
            if e.raw_os_error() == Some(EAGAIN) {
                std::thread::sleep(rem.min(Duration::from_millis(5)));
            }
            continue;
        }
        if e.raw_os_error() == Some(EINPROGRESS) {
            loop {
                let Some(rem) = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
                    return Err(MonolithError::with_exit(
                        "web_fetch_timeout",
                        69,
                        format!("unix bridge connect exceeded {timeout_ms} ms deadline"),
                    ));
                };
                let wait_ms = rem.as_millis().clamp(1, i32::MAX as u128) as i32;
                let mut pfd = PollFd {
                    fd,
                    events: POLLOUT,
                    revents: 0,
                };
                // SAFETY: valid fd and single PollFd buffer.
                let prc = unsafe { poll(&mut pfd as *mut PollFd, 1, wait_ms) };
                if prc == 0 {
                    return Err(MonolithError::with_exit(
                        "web_fetch_timeout",
                        69,
                        format!("unix bridge connect poll timed out after {timeout_ms} ms"),
                    ));
                }
                if prc < 0 {
                    let pe = io::Error::last_os_error();
                    if pe.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(MonolithError::with_exit(
                        "web_fetch_bridge_connect_failed",
                        69,
                        format!("unix bridge connect poll failed ({}): {pe}", path.display()),
                    ));
                }
                let mut so_err: i32 = 0;
                let mut opt_len: u32 = std::mem::size_of::<i32>() as u32;
                // SAFETY: valid fd and properly sized SO_ERROR buffer.
                let grc = unsafe {
                    getsockopt(
                        fd,
                        SOL_SOCKET,
                        SO_ERROR,
                        &mut so_err as *mut i32,
                        &mut opt_len as *mut u32,
                    )
                };
                if grc < 0 {
                    let ge = io::Error::last_os_error();
                    return Err(MonolithError::with_exit(
                        "web_fetch_bridge_connect_failed",
                        69,
                        format!("unix bridge SO_ERROR check failed ({}): {ge}", path.display()),
                    ));
                }
                if so_err != 0 {
                    let se = io::Error::from_raw_os_error(so_err);
                    return Err(MonolithError::with_exit(
                        "web_fetch_bridge_connect_failed",
                        69,
                        format!("unix bridge connect failed ({}): {se}", path.display()),
                    ));
                }
                break;
            }
            break;
        }
        return Err(MonolithError::with_exit(
            "web_fetch_bridge_connect_failed",
            69,
            format!("unix bridge connect failed ({}): {e}", path.display()),
        ));
    }

    // Clear O_NONBLOCK so subsequent timeout-bounded reads/writes behave normally.
    // SAFETY: valid owned fd.
    let flags = unsafe { fcntl(fd, F_GETFL, 0) };
    if flags < 0 || unsafe { fcntl(fd, F_SETFL, flags & !SOCK_NONBLOCK) } < 0 {
        let fe = io::Error::last_os_error();
        return Err(MonolithError::with_exit(
            "web_fetch_bridge_connect_failed",
            69,
            format!("unix bridge fcntl blocking mode failed: {fe}"),
        ));
    }
    guard.0 = -1;
    // SAFETY: fd is a connected, blocking AF_UNIX SOCK_STREAM owned exclusively by us.
    Ok(unsafe { UnixStream::from_raw_fd(fd) })
}

#[cfg(not(target_os = "linux"))]
fn connect_unix_deadline(_path: &Path, _deadline: Instant, _timeout_ms: u64) -> Result<UnixStream> {
    Err(web_policy("unix bridge client unsupported on this OS"))
}

fn read_exact_deadline(stream: &mut UnixStream, out: &mut [u8], deadline: Instant, timeout_ms: u64) -> Result<()> {
    let mut off = 0usize;
    while off < out.len() {
        let Some(rem) = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
            return Err(MonolithError::with_exit(
                "web_fetch_timeout",
                69,
                format!("unix bridge RPC exceeded {timeout_ms} ms deadline"),
            ));
        };
        stream
            .set_read_timeout(Some(rem))
            .map_err(|_| web_policy("unix bridge read timeout setup failed"))?;
        match stream.read(&mut out[off..]) {
            Ok(0) => {
                return Err(MonolithError::with_exit(
                    "web_fetch_bridge_read_failed",
                    69,
                    "unix bridge closed connection before completing frame",
                ));
            }
            Ok(n) => off += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                return Err(MonolithError::with_exit(
                    "web_fetch_timeout",
                    69,
                    format!("unix bridge RPC timed out after {timeout_ms} ms"),
                ));
            }
            Err(e) => {
                return Err(MonolithError::with_exit(
                    "web_fetch_bridge_read_failed",
                    69,
                    format!("unix bridge read failed: {e}"),
                ));
            }
        }
    }
    Ok(())
}

fn bridge_unix_rpc_call(
    sock_path: &str,
    method: &str,
    params_json: &str,
    timeout_ms: u64,
) -> Result<(u16, String)> {
    let expected_uid = current_effective_uid();
    let path = Path::new(sock_path);
    validate_unix_bridge_socket(path, expected_uid)?;

    let frame_body = format!(
        "{{\"id\":1,\"method\":{},\"params\":{params_json}}}",
        JsonValue::Str(method.to_string()).to_json_string()
    );
    if frame_body.is_empty() || frame_body.len() > MAX_UNIX_RPC_FRAME_BYTES {
        return Err(web_policy("unix bridge RPC request frame exceeds 65536-byte cap"));
    }

    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(100));
    let mut stream = connect_unix_deadline(path, deadline, timeout_ms)?;
    verify_unix_peer_uid(&stream, expected_uid)?;

    let rem = deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| {
            MonolithError::with_exit("web_fetch_timeout", 69, "unix bridge deadline expired")
        })?;
    stream
        .set_write_timeout(Some(rem))
        .map_err(|_| web_policy("unix bridge write timeout setup failed"))?;
    let len_hdr = (frame_body.len() as u32).to_be_bytes();
    stream
        .write_all(&len_hdr)
        .and_then(|_| stream.write_all(frame_body.as_bytes()))
        .and_then(|_| stream.flush())
        .map_err(|e| {
            MonolithError::with_exit(
                "web_fetch_bridge_write_failed",
                69,
                format!("unix bridge write failed: {e}"),
            )
        })?;

    let mut hdr = [0u8; 4];
    read_exact_deadline(&mut stream, &mut hdr, deadline, timeout_ms)?;
    let resp_len = u32::from_be_bytes(hdr) as usize;
    if resp_len == 0 || resp_len > MAX_UNIX_RPC_FRAME_BYTES {
        return Err(web_policy(format!(
            "unix bridge RPC response frame length invalid: {resp_len}"
        )));
    }
    let mut payload = vec![0u8; resp_len];
    read_exact_deadline(&mut stream, &mut payload, deadline, timeout_ms)?;
    let raw = String::from_utf8(payload)
        .map_err(|_| web_policy("unix bridge RPC response was not valid UTF-8"))?;
    let parsed = strict_json_parse(&raw)
        .map_err(|e| web_policy(format!("unix bridge RPC malformed JSON: {}", e.detail)))?;
    let obj = parsed
        .as_obj()
        .ok_or_else(|| web_policy("unix bridge RPC response must be a JSON object"))?;
    if obj.get("id").and_then(JsonValue::as_i64) != Some(1) {
        return Err(web_policy("unix bridge RPC response id mismatch"));
    }
    let code_i64 = obj
        .get("code")
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| web_policy("unix bridge RPC response missing integer code"))?;
    if !(100..=599).contains(&code_i64) {
        return Err(web_policy(format!(
            "unix bridge RPC response code out of range: {code_i64}"
        )));
    }
    let code = code_i64 as u16;
    if code == 200 {
        if obj.get("ok").and_then(JsonValue::as_bool) != Some(true) {
            return Err(web_policy("unix bridge RPC code=200 but ok!=true"));
        }
        let result = obj
            .get("result")
            .filter(|v| v.as_obj().is_some())
            .ok_or_else(|| web_policy("unix bridge RPC code=200 missing object result"))?;
        return Ok((200, result.to_json_string()));
    }
    if let Some(result) = obj.get("result") {
        return Ok((code, result.to_json_string()));
    }
    Ok((code, raw))
}

/// Probe the configured egress/VM companion bridge (`/health` over HTTP or `health` over Unix RPC).
pub fn probe_vm_bridge_health(bridge_url: &str, timeout_ms: u64) -> Result<String> {
    let bridge = validate_egress_bridge_url(bridge_url)?;
    let clamped = timeout_ms.clamp(100, MAX_WEB_FETCH_TIMEOUT_MS);
    if let Some(sock_path) = bridge.strip_prefix("unix:") {
        let (status, body) = bridge_unix_rpc_call(sock_path, "health", "{}", clamped)?;
        if status != 200 {
            return Err(web_policy(format!("unix bridge health returned status {status}")));
        }
        let parsed = strict_json_parse(&body)
            .map_err(|e| web_policy(format!("unix bridge health malformed JSON: {}", e.detail)))?;
        if parsed.as_obj().and_then(|o| o.get("ok")).and_then(JsonValue::as_bool) != Some(true) {
            return Err(web_policy("unix bridge health reported ok!=true"));
        }
        return Ok(body);
    }
    let rest = bridge.strip_prefix("http://").unwrap_or("");
    let (authority, prefix) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let addr: std::net::SocketAddr = authority.parse().map_err(|_| web_policy("invalid bridge address"))?;
    let prefix_clean = prefix.trim_end_matches('/');
    let request = format!(
        "GET {prefix_clean}/health HTTP/1.1\r\nHost: {authority}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    let deadline = Instant::now() + Duration::from_millis(clamped);
    let mut stream = TcpStream::connect_timeout(&addr, deadline.saturating_duration_since(Instant::now())).map_err(|e| {
        MonolithError::with_exit(
            "web_fetch_bridge_connect_failed",
            69,
            format!("egress bridge health connect failed ({addr}): {e}"),
        )
    })?;
    let rem = deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| MonolithError::with_exit("web_fetch_timeout", 69, "health deadline expired"))?;
    stream.set_write_timeout(Some(rem)).map_err(|_| web_policy("timeout setup failed"))?;
    stream.write_all(request.as_bytes()).and_then(|_| stream.flush()).map_err(|e| {
        MonolithError::with_exit("web_fetch_bridge_write_failed", 69, format!("health write failed: {e}"))
    })?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
            return Err(MonolithError::with_exit("web_fetch_timeout", 69, "health read deadline expired"));
        };
        stream.set_read_timeout(Some(rem)).map_err(|_| web_policy("timeout setup failed"))?;
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() + n > MAX_BRIDGE_RESPONSE_BYTES + 8192 {
                    return Err(web_policy("health response exceeded cap"));
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                return Err(MonolithError::with_exit(
                    "web_fetch_timeout",
                    69,
                    format!("health probe timed out after {clamped} ms"),
                ));
            }
            Err(e) => return Err(MonolithError::with_exit("web_fetch_bridge_read_failed", 69, format!("health read failed: {e}"))),
        }
    }
    let (status, body_bytes) = http_response_body(&buf)?;
    let body = String::from_utf8(body_bytes).map_err(|_| web_policy("invalid health UTF-8"))?;
    if status != 200 {
        return Err(web_policy(format!("http bridge health returned HTTP {status}")));
    }
    let parsed = strict_json_parse(&body)
        .map_err(|e| web_policy(format!("http bridge health malformed JSON: {}", e.detail)))?;
    if parsed.as_obj().and_then(|o| o.get("ok")).and_then(JsonValue::as_bool) != Some(true) {
        return Err(web_policy("http bridge health reported ok!=true"));
    }
    Ok(body)
}

fn bridge_post_fetch(
    bridge_url: &str,
    target_url: &str,
    max_bytes: usize,
    timeout_ms: u64,
) -> Result<(u16, String)> {
    let bridge = validate_egress_bridge_url(bridge_url)?;
    let body = format!(
        "{{\"url\":{},\"max_bytes\":{},\"timeout_s\":{}}}",
        JsonValue::Str(target_url.to_string()).to_json_string(),
        max_bytes,
        (timeout_ms.max(100) as f64) / 1000.0
    );
    if let Some(sock_path) = bridge.strip_prefix("unix:") {
        return bridge_unix_rpc_call(sock_path, "fetch", &body, timeout_ms);
    }
    let rest = bridge.strip_prefix("http://").unwrap_or("");
    let (authority, prefix) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let addr: std::net::SocketAddr = authority.parse().map_err(|_| web_policy("invalid bridge address"))?;
    let request = format!(
        "POST {prefix}/v1/seeking/fetch HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut stream = TcpStream::connect_timeout(&addr, deadline.saturating_duration_since(Instant::now())).map_err(|e| {
        MonolithError::with_exit(
            "web_fetch_bridge_connect_failed",
            69,
            format!("egress bridge connect failed ({addr}): {e}"),
        )
    })?;
    let rem = deadline
        .saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err(MonolithError::with_exit("web_fetch_timeout", 69, "egress bridge deadline expired"));
    }
    stream.set_write_timeout(Some(rem)).map_err(|_| web_policy("timeout setup failed"))?;
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| {
            MonolithError::with_exit(
                "web_fetch_bridge_write_failed",
                69,
                format!("egress bridge write failed: {e}"),
            )
        })?;
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()).filter(|d| !d.is_zero()) else {
            return Err(MonolithError::with_exit(
                "web_fetch_timeout",
                69,
                format!("web_fetch exceeded {} ms deadline", timeout_ms),
            ));
        };
        stream.set_read_timeout(Some(rem)).map_err(|_| web_policy("timeout setup failed"))?;
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() + n > MAX_BRIDGE_RESPONSE_BYTES + 8192 {
                    return Err(web_policy("egress bridge response exceeded hard cap"));
                }
                buf.extend_from_slice(&chunk[..n]);
                if Instant::now() >= deadline {
                    return Err(MonolithError::with_exit(
                        "web_fetch_timeout",
                        69,
                        format!("web_fetch exceeded {} ms deadline", timeout_ms),
                    ));
                }
            }
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                return Err(MonolithError::with_exit(
                    "web_fetch_timeout",
                    69,
                    format!("web_fetch timed out after {} ms", timeout_ms),
                ));
            }
            Err(e) => {
                return Err(MonolithError::with_exit(
                    "web_fetch_bridge_read_failed",
                    69,
                    format!("egress bridge read failed: {e}"),
                ));
            }
        }
    }
    let (status, body_bytes) = http_response_body(&buf)?;
    Ok((status, String::from_utf8(body_bytes).map_err(|_| web_policy("invalid bridge UTF-8"))?))
}

fn is_bridge_readonly_refusal(status: u16) -> bool {
    matches!(status, 403)
}

fn parse_bridge_record_text(status: u16, body: &str) -> Result<String> {
    if is_bridge_readonly_refusal(status) {
        return Err(MonolithError::readonly_blocked(
            "egress bridge refused request under read-only gate (HTTP 403)",
        ));
    }
    if status != 200 {
        return Err(web_policy(format!("egress bridge returned HTTP {status}")));
    }
    let parsed = strict_json_parse(body).map_err(|e| {
        web_policy(format!("egress bridge returned malformed JSON: {}", e.detail))
    })?;
    let ok = parsed
        .as_obj()
        .and_then(|o| o.get("ok"))
        .and_then(|v| match v {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        })
        .unwrap_or(false);
    let ok_literal = body
        .split(|c: char| c.is_whitespace() || c == ',' || c == '{' || c == '}')
        .any(|tok| tok == "\"ok\":false");
    if ok_literal || !ok {
        return Err(web_policy("egress bridge reported ok=false"));
    }
    let record = parsed
        .as_obj()
        .and_then(|o| o.get("record"))
        .and_then(|v| v.as_obj())
        .ok_or_else(|| web_policy("egress bridge response missing record object"))?;
    let text = record
        .get("text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| web_policy("egress bridge response missing record.text"))?;
    Ok(text.to_string())
}

/// Read-only public web fetch routed strictly through the egress bridge.
pub fn tool_web_fetch(
    bridge_url: &str,
    url: &str,
    max_bytes: Option<i64>,
    timeout_ms: Option<i64>,
) -> Result<String> {
    require_writable_gate_web("web_fetch")?;
    validate_public_web_target(url)?;
    let cap = match max_bytes {
        None => DEFAULT_WEB_FETCH_BYTES,
        Some(v) => {
            if !(1..=MAX_WEB_FETCH_BYTES as i64).contains(&v) {
                return Err(web_policy(format!(
                    "web_fetch max_bytes must be 1..={MAX_WEB_FETCH_BYTES}"
                )));
            }
            v as usize
        }
    };
    let tmo = match timeout_ms {
        None => DEFAULT_WEB_FETCH_TIMEOUT_MS,
        Some(v) => {
            if !(1..=MAX_WEB_FETCH_TIMEOUT_MS as i64).contains(&v) {
                return Err(web_policy(format!(
                    "web_fetch timeout_ms must be 1..={MAX_WEB_FETCH_TIMEOUT_MS}"
                )));
            }
            v as u64
        }
    };
    let (status, body) = bridge_post_fetch(bridge_url, url, cap, tmo)?;
    let mut text = scrub_web_text(&parse_bridge_record_text(status, &body)?);
    if text.len() > cap {
        text.truncate(text.floor_char_boundary(cap));
    }
    Ok(text)
}

fn collapse_ws(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_iso_utc_timestamp(tok: &str) -> bool {
    let b = tok.as_bytes();
    b.len() == 20
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[19] == b'Z'
        && [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18]
            .iter()
            .all(|&i| b[i].is_ascii_digit())
}

fn dedup_url_key(url: &str) -> String {
    let trimmed = url.trim();
    let low = trimmed.to_ascii_lowercase();
    let orig_rest = if low.starts_with("https://") {
        &trimmed[8..]
    } else if low.starts_with("http://") {
        &trimmed[7..]
    } else {
        return low.trim_end_matches('/').to_string();
    };
    let host_end = orig_rest.find(['/', '?']).unwrap_or(orig_rest.len());
    let host = orig_rest[..host_end].to_ascii_lowercase();
    let path = orig_rest[host_end..].trim_end_matches('/');
    format!("{host}{path}")
}

fn split_title_snippet(raw: &str) -> (String, String) {
    let clean = collapse_ws(raw);
    if clean.is_empty() {
        return (String::new(), String::new());
    }
    if clean.chars().count() <= 100 {
        return (clean, String::new());
    }
    if let Some(pos) = clean.find(". ") {
        let ch_pos = clean[..pos].chars().count();
        if (15..100).contains(&ch_pos) {
            return (
                clean[..=pos].trim().to_string(),
                clean[pos + 2..].trim().to_string(),
            );
        }
    }
    let split_idx = clean
        .char_indices()
        .nth(90)
        .map(|(i, _)| i)
        .unwrap_or(clean.len());
    if let Some(sp) = clean[..split_idx].rfind(' ') {
        if sp >= 15 {
            return (
                clean[..sp].trim().to_string(),
                clean[sp + 1..].trim().to_string(),
            );
        }
    }
    (
        clean[..split_idx].trim().to_string(),
        clean[split_idx..].trim().to_string(),
    )
}

/// Parse Wikipedia OpenSearch JSON: `["query", ["Title"...], ["Desc"...], ["https://..."...]]`.
fn parse_wikipedia_opensearch(text: &str, limit: usize) -> Vec<(String, String, String)> {
    let trimmed = text.trim();
    if !trimmed.starts_with('[') || limit == 0 {
        return Vec::new();
    }
    let Ok(parsed) = strict_json_parse(trimmed) else {
        return Vec::new();
    };
    let Some(arr) = parsed.as_array() else {
        return Vec::new();
    };
    if arr.len() < 4 {
        return Vec::new();
    }
    let (Some(titles), Some(descs), Some(urls)) =
        (arr[1].as_array(), arr[2].as_array(), arr[3].as_array())
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for i in 0..titles.len().min(urls.len()) {
        if out.len() >= limit {
            break;
        }
        let Some(raw_url) = urls[i].as_str().map(str::trim) else {
            continue;
        };
        if validate_public_web_target(raw_url).is_err() {
            continue;
        }
        let Some(raw_title) = titles[i].as_str() else {
            continue;
        };
        let clean_title = collapse_ws(&decode_html_entities(raw_title));
        if clean_title.is_empty() {
            continue;
        }
        let raw_snippet = descs
            .get(i)
            .and_then(JsonValue::as_str)
            .map(|s| collapse_ws(&decode_html_entities(s)))
            .unwrap_or_default();
        let (title, snippet) = if clean_title.chars().count() > 100 {
            let (split_title, overflow) = split_title_snippet(&clean_title);
            let combined_snippet = match (overflow.is_empty(), raw_snippet.is_empty()) {
                (true, _) => raw_snippet,
                (false, true) => overflow,
                (false, false) => format!("{overflow} {raw_snippet}"),
            };
            (split_title, combined_snippet)
        } else {
            (clean_title, raw_snippet)
        };
        out.push((title, raw_url.to_string(), snippet));
    }
    out
}

fn extract_xml_tag_text(chunk: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut search_from = 0usize;
    while let Some(rel) = chunk[search_from..].find(&open) {
        let start = search_from + rel;
        let after_name = start + open.len();
        let next = chunk.as_bytes().get(after_name).copied();
        if !matches!(next, Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r')) {
            search_from = after_name;
            continue;
        }
        let gt = start + chunk[start..].find('>')?;
        let inner_start = gt + 1;
        let end_rel = chunk[inner_start..].find(&close)?;
        let inner = &chunk[inner_start..inner_start + end_rel];
        return Some(collapse_ws(&decode_html_entities(&strip_html_tags(inner))));
    }
    None
}

fn parse_arxiv_atom_xml(xml: &str, limit: usize) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < xml.len() && out.len() < limit {
        let Some(rel) = xml[idx..].find("<entry") else {
            break;
        };
        let start = idx + rel;
        let after_name = start + 6;
        let next = xml.as_bytes().get(after_name).copied();
        if !matches!(next, Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r')) {
            idx = after_name;
            continue;
        }
        let Some(gt_rel) = xml[start..].find('>') else {
            break;
        };
        let body_start = start + gt_rel + 1;
        let Some(end_rel) = xml[body_start..].find("</entry>") else {
            break;
        };
        let chunk = &xml[body_start..body_start + end_rel];
        idx = body_start + end_rel + 8;

        let Some(url) = extract_xml_tag_text(chunk, "id") else {
            continue;
        };
        if validate_public_web_target(&url).is_err() {
            continue;
        }
        let Some(title) = extract_xml_tag_text(chunk, "title") else {
            continue;
        };
        if title.is_empty() {
            continue;
        }
        let snippet = extract_xml_tag_text(chunk, "summary").unwrap_or_default();
        out.push((title, url, snippet));
    }
    out
}

fn parse_arxiv_stripped_text(text: &str, limit: usize) -> Vec<(String, String, String)> {
    let mut anchors: Vec<(usize, usize, String)> = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        let next_http = text[cursor..].find("http://arxiv.org/abs/");
        let next_https = text[cursor..].find("https://arxiv.org/abs/");
        let rel = match (next_http, next_https) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };
        let start = cursor + rel;
        let end = text[start..]
            .find(char::is_whitespace)
            .map(|d| start + d)
            .unwrap_or(text.len());
        let raw_url = text[start..end].trim_end_matches(['(', ')', '[', ']', '<', '>', ',', ';', '"', '\'', '.']);
        anchors.push((start, end, raw_url.to_string()));
        cursor = end;
    }

    let mut out = Vec::new();
    for (i, &(_, body_start, ref url)) in anchors.iter().enumerate() {
        if out.len() >= limit {
            break;
        }
        if validate_public_web_target(url).is_err() {
            continue;
        }
        let low_url = url.to_ascii_lowercase();
        if !low_url.starts_with("http://arxiv.org/abs/")
            && !low_url.starts_with("https://arxiv.org/abs/")
        {
            continue;
        }
        let body_end = anchors.get(i + 1).map(|a| a.0).unwrap_or(text.len());
        let tokens: Vec<&str> = text[body_start..body_end].split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        let first_ts = tokens.iter().position(|t| is_iso_utc_timestamp(t));
        let (title, snippet) = match first_ts {
            Some(0) => {
                let mut ts_end = 1usize;
                while ts_end < tokens.len() && is_iso_utc_timestamp(tokens[ts_end]) {
                    ts_end += 1;
                }
                split_title_snippet(&decode_html_entities(&tokens[ts_end..].join(" ")))
            }
            Some(k) => {
                let mut ts_end = k + 1;
                while ts_end < tokens.len() && is_iso_utc_timestamp(tokens[ts_end]) {
                    ts_end += 1;
                }
                (
                    decode_html_entities(&tokens[..k].join(" ")),
                    decode_html_entities(&tokens[ts_end..].join(" ")),
                )
            }
            None => split_title_snippet(&decode_html_entities(&tokens.join(" "))),
        };
        let title = collapse_ws(&title);
        if title.is_empty() {
            continue;
        }
        let snippet = collapse_ws(&snippet);
        out.push((title, url.clone(), snippet));
    }
    out
}

fn parse_arxiv_results(text: &str, limit: usize) -> Vec<(String, String, String)> {
    if limit == 0 {
        return Vec::new();
    }
    if text.contains("<entry") && text.contains("</entry>") {
        parse_arxiv_atom_xml(text, limit)
    } else {
        parse_arxiv_stripped_text(text, limit)
    }
}

fn merge_search_results(
    wiki: Vec<(String, String, String)>,
    arxiv: Vec<(String, String, String)>,
    limit: usize,
) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut seen_keys = std::collections::HashSet::new();
    let max_len = wiki.len().max(arxiv.len());
    for i in 0..max_len {
        for item in [wiki.get(i), arxiv.get(i)].into_iter().flatten() {
            if out.len() >= limit {
                return out;
            }
            let key = dedup_url_key(&item.1);
            if seen_keys.insert(key) {
                out.push(item.clone());
            }
        }
    }
    out
}

fn fetch_search_source(bridge_url: &str, url: &str) -> Result<String> {
    let (status, body) =
        bridge_post_fetch(bridge_url, url, MAX_WEB_FETCH_BYTES, DEFAULT_WEB_FETCH_TIMEOUT_MS)?;
    parse_bridge_record_text(status, &body)
}

/// Read-only web search through the egress bridge against allowlisted official public APIs
/// (Wikipedia OpenSearch JSON + arXiv Atom/tag-stripped feed).
pub fn tool_web_search(
    bridge_url: &str,
    query: &str,
    max_results: Option<i64>,
) -> Result<String> {
    require_writable_gate_web("web_search")?;
    let q = query.trim();
    if q.is_empty() || q.len() > 512 {
        return Err(web_policy("web_search query empty or too long"));
    }
    if q.bytes().any(|b| b < 32 || b == 127) {
        return Err(web_policy("web_search query has control bytes"));
    }
    let limit = match max_results {
        None => DEFAULT_WEB_SEARCH_RESULTS,
        Some(v) => {
            if !(1..=MAX_WEB_SEARCH_RESULTS as i64).contains(&v) {
                return Err(web_policy(format!(
                    "web_search max_results must be 1..={MAX_WEB_SEARCH_RESULTS}"
                )));
            }
            v as usize
        }
    };
    let enc_q = percent_encode_query(q);
    let wiki_url = format!(
        "{WEB_SEARCH_WIKIPEDIA_ENDPOINT}?action=opensearch&search={enc_q}&limit={limit}&namespace=0&format=json"
    );
    let arxiv_url = format!(
        "{WEB_SEARCH_ARXIV_ENDPOINT}?search_query=all:{enc_q}&start=0&max_results={limit}"
    );
    validate_public_web_target(&wiki_url)?;
    validate_public_web_target(&arxiv_url)?;

    let mut wiki_results = Vec::new();
    let mut wiki_err: Option<MonolithError> = None;
    match fetch_search_source(bridge_url, &wiki_url) {
        Ok(text) => wiki_results = parse_wikipedia_opensearch(&text, limit),
        Err(e) if e.exit_code == 64 => return Err(e),
        Err(e) => wiki_err = Some(e),
    }

    let mut arxiv_results = Vec::new();
    let mut arxiv_err: Option<MonolithError> = None;
    match fetch_search_source(bridge_url, &arxiv_url) {
        Ok(text) => arxiv_results = parse_arxiv_results(&text, limit),
        Err(e) if e.exit_code == 64 => return Err(e),
        Err(e) => arxiv_err = Some(e),
    }

    if let (Some(e1), Some(e2)) = (wiki_err, arxiv_err) {
        return Err(web_policy(format!(
            "web_search failed across all sources: wikipedia=({}); arxiv=({})",
            e1.detail, e2.detail
        )));
    }

    let results = merge_search_results(wiki_results, arxiv_results, limit);
    if results.is_empty() {
        return Ok("no public web results found".to_string());
    }
    let max_output_chars = MAX_TOOL_OUTPUT_CHARS.min(MAX_WEB_TEXT_CHARS);
    let mut lines: Vec<String> = Vec::new();
    let mut current_out = String::new();
    for (title, url, snippet) in &results {
        if validate_public_web_target(url).is_err() {
            continue;
        }
        let idx = lines.len() + 1;
        let (t_red, _) = redact_secrets(title);
        let (s_red, _) = redact_secrets(snippet);
        let (u_red, _) = redact_secrets(url);
        let u = collapse_ws(&scrub_injection_text(&u_red));
        if u.is_empty() {
            continue;
        }
        let mut t = truncate_inline_clean(&scrub_injection_text(&t_red), 100);
        let s_clean = collapse_ws(&scrub_injection_text(&s_red));
        // Isolate citation delimiter (" | ") so trailing words like "bearer" never merge into "(url)" under redact_secrets.
        let suffix = format!(" | ({u})");
        let scrubbed_u = scrub_injection_text(&redact_secrets(&u).0);
        let expected_suffix = format!(" | ({})", redact_secrets(&scrubbed_u).0);
        let build_row = |t_val: &str, with_snippet: bool| -> String {
            let prefix = format!("{idx}. {t_val}");
            if with_snippet && !s_clean.is_empty() {
                let budget = 300usize.saturating_sub(prefix.chars().count() + suffix.chars().count() + 3);
                if budget >= 16 {
                    let s = truncate_inline_clean(&s_clean, budget);
                    return format!("{prefix} — {s}{suffix}");
                }
            }
            format!("{prefix}{suffix}")
        };
        let fits_budget = |row: &str| -> Option<String> {
            let scrubbed_row = scrub_injection_text(&redact_secrets(row).0);
            let final_row = redact_secrets(&scrubbed_row).0;
            if !final_row.ends_with(&expected_suffix) {
                return None;
            }
            let candidate = if current_out.is_empty() {
                row.to_string()
            } else {
                format!("{current_out}\n{row}")
            };
            let scrubbed = scrub_injection_text(&redact_secrets(&candidate).0);
            let final_all = redact_secrets(&scrubbed).0;
            (final_all.chars().count() <= max_output_chars && final_all.ends_with(&expected_suffix))
                .then_some(candidate)
        };

        let mut next_out = fits_budget(&build_row(&t, true));
        if next_out.is_none() && lines.is_empty() {
            next_out = fits_budget(&build_row(&t, false));
            if next_out.is_none() {
                let avail_t = max_output_chars
                    .saturating_sub(format!("{idx}. ").chars().count() + suffix.chars().count());
                if avail_t >= 1 {
                    t = truncate_inline_clean(&t, avail_t);
                    next_out = fits_budget(&build_row(&t, false));
                }
            }
        }
        if let Some(updated) = next_out {
            let row = updated
                .rsplit_once('\n')
                .map_or_else(|| updated.clone(), |(_, tail)| tail.to_string());
            lines.push(row);
            current_out = updated;
        } else if !lines.is_empty() {
            break;
        }
    }
    if lines.is_empty() {
        return Ok("no public web results found".to_string());
    }
    Ok(scrub_web_text(&current_out))
}

fn require_writable_gate_web(action: &str) -> Result<()> {
    if crate::security::is_readonly_gated() {
        return Err(MonolithError::readonly_blocked(format!(
            "AUG_READONLY_GATE blocks {action}"
        )));
    }
    if std::env::var_os("AUGUR_OWNER_CONTEXT_RO").is_some_and(|v| v != "1" && v != "true")
        || std::env::var_os("AUGUR_ALLOW_PAID_API").is_some_and(|v| v != "0" && v != "false")
    {
        return Err(web_policy("web tools require read-only owner memory and no paid API"));
    }
    Ok(())
}

/// Tool advertisement for the agent loop; web tools appear only when a valid bridge is set.
pub fn agent_tool_hint(has_sandbox: bool) -> &'static str {
    match (has_sandbox, web_tools_enabled()) {
        (true, true) => "Scripted tools online: sandbox_list, sandbox_read, sandbox_write, sandbox_test, sandbox_exec, sandbox_browser_verify, memory_search, web_fetch, web_search (JSON {\"tool\":...,\"args\":...}).",
        (true, false) => "Scripted tools online: sandbox_list, sandbox_read, sandbox_write, sandbox_test, sandbox_exec, sandbox_browser_verify, memory_search (JSON {\"tool\":...,\"args\":...}).",
        (false, true) => "Scripted tools online: memory_search, sandbox_browser_verify, web_fetch, web_search (JSON {\"tool\":...,\"args\":...}).",
        (false, false) => "Scripted tools online: memory_search, sandbox_browser_verify (JSON {\"tool\":...,\"args\":...}).",
    }
}
#[cfg(test)]
#[path = "../tests/vm_internet_framing.inc"]
mod vm_http_tests;
