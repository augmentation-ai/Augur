// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Strictly contained scripted tools (`sandbox_list`, `sandbox_read`, `sandbox_write`,
//! `sandbox_test`, `memory_search`) and structured multi-step agent loop primitives.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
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
pub const DEFAULT_AGENT_MAX_STEPS: usize = 6;
pub const HARD_CAP_AGENT_MAX_STEPS: usize = 16;
pub const DEFAULT_SANDBOX_TEST_TIMEOUT_MS: u64 = 5_000;
pub const MIN_SANDBOX_TEST_TIMEOUT_MS: u64 = 50;
pub const MAX_SANDBOX_TEST_TIMEOUT_MS: u64 = 30_000;
pub const MAX_SANDBOX_READ_BYTES: usize = 32 * 1024;
pub const MAX_SANDBOX_WRITE_BYTES: usize = 256 * 1024;
pub const MAX_SANDBOX_BROWSER_BYTES: usize = 256 * 1024;
pub const MAX_SANDBOX_TEST_OUTPUT_BYTES: usize = 32 * 1024;
pub const MAX_TOOL_OUTPUT_CHARS: usize = 700;

extern "C" {
    fn setpgid(pid: i32, pgid: i32) -> i32;
    fn killpg(pgrp: i32, sig: i32) -> i32;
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
    if crate::security::restricted_fragment(&low, crate::security::BOARD_DENY) {
        return Err(MonolithError::isolation_blocked(
            "protected board path refused",
        ));
    }
    for frag in ["-board", "board.jsonl", "memory-v3"] {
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

    let root_meta = fs::symlink_metadata(root_canon)
        .map_err(|e| MonolithError::isolation_blocked(format!("sandbox root stat failed: {e}")))?;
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
            Component::ParentDir => {
                return Err(MonolithError::isolation_blocked(
                    "parent traversal '..' refused in sandbox path",
                ))
            }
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
    if max_chars <= 16 {
        return raw.chars().take(max_chars).collect();
    }
    let head: String = raw.chars().take(max_chars - 14).collect();
    format!("{head}...[truncated]")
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
        .map_err(|e| MonolithError::isolation_blocked(format!("sandbox_list open failed: {e}")))?;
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

    let cap = max_bytes.unwrap_or(4096).clamp(1, MAX_SANDBOX_READ_BYTES);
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
        return Err(MonolithError::policy_blocked(format!(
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

    let must_check_explicit =
        base == "." || base == ".." || base.contains('/') || base.contains('\\');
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

fn walk_python_discovery_dir(root_real: &Path, dir: &Path, custom_pattern: bool) -> Result<()> {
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

fn validate_runner_args(root_canon: &Path, runner: &str, args: &[String]) -> Result<()> {
    if args.len() > 32 {
        return Err(MonolithError::policy_blocked(
            "sandbox_test refused > 32 arguments",
        ));
    }
    for arg in args {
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
        let low = arg.to_ascii_lowercase();
        if low.starts_with('/') {
            return Err(MonolithError::isolation_blocked(
                "sandbox_test refused absolute path argument outside sandbox",
            ));
        }
    }

    let actual_runner = if runner == "python" {
        "python3"
    } else {
        runner
    };
    match actual_runner {
        "sh" => {
            if args.is_empty() {
                return Err(MonolithError::policy_blocked(
                    "sandbox_test 'sh' runner requires a contained script path",
                ));
            }
            if args.iter().any(|a| a.starts_with('-')) {
                return Err(MonolithError::isolation_blocked(
                    "sandbox_test refused shell flag or bundled dash argument",
                ));
            }
            let script_path =
                resolve_contained_path(root_canon, &args[0], ContainmentMode::ReadFile)?;
            let _ = script_path;
        }
        "python3" => {
            if args.is_empty() {
                return Err(MonolithError::policy_blocked(
                    "sandbox_test 'python3' runner requires module or script argument",
                ));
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
                    return Err(MonolithError::isolation_blocked(
                        "sandbox_test refused python stdin execution '-'",
                    ));
                }
                if !pos_only && (arg == "-V" || arg == "--version") {
                    saw_version = true;
                    idx += 1;
                    continue;
                }
                if !pos_only && arg == "-m" {
                    if saw_module || saw_script || idx + 1 >= args.len() {
                        return Err(MonolithError::isolation_blocked(
                            "sandbox_test 'python3 -m' requires allowlisted module first",
                        ));
                    }
                    let mod_name = args[idx + 1].trim();
                    if !matches!(mod_name, "unittest" | "py_compile" | "pytest") {
                        return Err(MonolithError::isolation_blocked(format!(
                            "sandbox_test refused unallowlisted python module: {mod_name}"
                        )));
                    }
                    saw_module = true;
                    pos_only = true;
                    idx += 2;
                    continue;
                }
                if !pos_only && arg == "-W" {
                    if idx + 1 >= args.len() {
                        return Err(MonolithError::isolation_blocked(
                            "sandbox_test 'python3 -W' missing action argument",
                        ));
                    }
                    idx += 2;
                    continue;
                }
                if !pos_only && arg.starts_with("--") {
                    return Err(MonolithError::isolation_blocked(format!(
                        "sandbox_test refused python long option: {arg}"
                    )));
                }
                if !pos_only && arg.starts_with('-') {
                    let flags = &arg[1..];
                    if flags.is_empty()
                        || !flags
                            .chars()
                            .all(|ch| matches!(ch, 'B' | 'E' | 'I' | 's' | 'u' | 'v'))
                    {
                        return Err(MonolithError::isolation_blocked(format!(
                            "sandbox_test refused python flag cluster: {arg}"
                        )));
                    }
                    idx += 1;
                    continue;
                }
                if saw_module
                    && (arg.starts_with("--p")
                        || (arg.starts_with('-')
                            && !arg.starts_with("--")
                            && arg[1..].contains('p'))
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
                return Err(MonolithError::policy_blocked(
                    "sandbox_test 'python3' runner requires module, script, or --version argument",
                ));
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
                return Err(MonolithError::policy_blocked(
                    "sandbox_test 'cargo' runner requires subcommand (test/check)",
                ));
            };
            if first != "test" && first != "check" {
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox_test 'cargo' runner only allows test/check subcommands (got {first})"
                )));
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
                                return Err(MonolithError::isolation_blocked(
                                    "sandbox_test 'cargo' invalid post-'--' --test-threads value",
                                ));
                            }
                            idx += 2;
                            continue;
                        }
                        if let Some(n_str) = arg.strip_prefix("--test-threads=") {
                            if !n_str.parse::<usize>().is_ok_and(|n| (1..=64).contains(&n)) {
                                return Err(MonolithError::isolation_blocked(
                                    "sandbox_test 'cargo' invalid post-'--' --test-threads value",
                                ));
                            }
                            idx += 1;
                            continue;
                        }
                    }
                    if arg.starts_with('-') || arg.contains('/') || arg.contains('\\') {
                        return Err(MonolithError::isolation_blocked(format!(
                            "sandbox_test 'cargo' refused post-'--' filter arg: {arg}"
                        )));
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
                        return Err(MonolithError::isolation_blocked(format!(
                            "sandbox_test 'cargo' missing/invalid value for {arg}"
                        )));
                    }
                    idx += 2;
                    continue;
                }
                return Err(MonolithError::isolation_blocked(format!(
                    "sandbox_test 'cargo' refused unallowlisted flag/arg: {arg}"
                )));
            }
        }
        other => {
            return Err(MonolithError::isolation_blocked(format!(
                "unallowlisted test runner refused: {other}"
            )));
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

    let mut cmd = Command::new(exec_runner);
    if exec_runner == "sh" {
        cmd.arg("--").args(args);
    } else {
        cmd.args(args);
    }
    let parent_path =
        std::env::var("PATH").unwrap_or_else(|_| "/usr/local/bin:/usr/bin:/bin".to_string());
    cmd.current_dir(&root_real)
        .env_clear()
        .env("PATH", &parent_path)
        .env("HOME", &root_real)
        .env("TMPDIR", &root_real)
        .env("AUGUR_READ_ONLY", "0")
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
                    "sandbox_test 'cargo' refused Cargo config override inside sandbox",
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

        static CARGO_HOME_SEQ: AtomicU64 = AtomicU64::new(1);
        let tmp_base = fs::canonicalize(std::env::temp_dir()).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_test temp_dir resolve failed: {e}"))
        })?;
        let iso_cargo_home = tmp_base.join(format!(
            "aug_sbx_ch_{}_{}",
            std::process::id(),
            CARGO_HOME_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&iso_cargo_home).map_err(|e| {
            MonolithError::isolation_blocked(format!("sandbox_test cargo home create failed: {e}"))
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

    unsafe {
        cmd.pre_exec(|| {
            if setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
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
        for field in [
            "token",
            "api_key",
            "apikey",
            "access_token",
            "secret",
            "password",
            "passwd",
            "auth",
        ] {
            if query.contains(&format!("{field}=")) {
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

    if !crate::security::loopback_name(&clean_host) {
        return Err(MonolithError::policy_blocked(format!(
            "sandbox_browser_verify blocked external/non-loopback host: {clean_host}"
        )));
    }
    let resolved: Vec<SocketAddr> = (clean_host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| {
            MonolithError::policy_blocked(format!(
                "sandbox_browser_verify failed resolving loopback: {e}"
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
            MonolithError::with_exit(
                code,
                69,
                format!("loopback connect failed ({sock_addr}): {e}"),
            )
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
            MonolithError::with_exit(
                "sandbox_browser_write_failed",
                69,
                format!("write error: {e}"),
            )
        })?;
        stream.flush().map_err(|e| {
            MonolithError::with_exit(
                "sandbox_browser_flush_failed",
                69,
                format!("flush error: {e}"),
            )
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
                        format!(
                            "sandbox_browser_verify timed out after {}ms: {e}",
                            timeout_val
                        ),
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
            active_records.push(crate::memory_cascade::MemoryRecord::workspace(fac_id, fac));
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

/// Strictly parse an optional structured tool-call envelope from model output.
/// Returns `Ok(None)` when the model produced a normal non-tool response.
pub fn parse_agent_tool_call(raw: &str) -> Result<Option<AgentToolCall>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let explicit_wrapper = if let Some(rest) = trimmed.strip_prefix("<tool_call>") {
        let Some(inner) = rest.strip_suffix("</tool_call>") else {
            return Err(MonolithError::policy_blocked(
                "malformed <tool_call> wrapper without closing tag",
            ));
        };
        Some(inner.trim())
    } else if trimmed.contains("<tool_call>") {
        return Err(MonolithError::policy_blocked(
            "malformed inline <tool_call> tag refused",
        ));
    } else {
        trimmed
            .strip_prefix("```tool_call")
            .and_then(|s| s.strip_suffix("```"))
            .map(str::trim)
    };

    let candidate = explicit_wrapper.unwrap_or(trimmed);
    let looks_like_tool_json = explicit_wrapper.is_some()
        || (candidate.starts_with('{')
            && (candidate.contains("\"tool\"") || candidate.contains("\"tool_call\"")));
    if !looks_like_tool_json {
        return Ok(None);
    }

    let parsed = strict_json_parse(candidate).map_err(|e| {
        MonolithError::policy_blocked(format!("malformed tool_call JSON refused: {}", e.detail))
    })?;
    let root_obj = parsed
        .as_obj()
        .ok_or_else(|| MonolithError::policy_blocked("tool_call payload must be a JSON object"))?;
    let call_obj = match root_obj.get("tool_call") {
        Some(inner) => inner.as_obj().ok_or_else(|| {
            MonolithError::policy_blocked("tool_call field must be a JSON object")
        })?,
        None => root_obj,
    };

    let tool_name = call_obj
        .get("tool")
        .or_else(|| call_obj.get("name"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MonolithError::policy_blocked("tool_call missing tool name"))?;

    if !matches!(
        tool_name,
        "sandbox_list"
            | "sandbox_read"
            | "sandbox_write"
            | "sandbox_test"
            | "sandbox_exec"
            | "sandbox_browser_verify"
            | "memory_search"
    ) {
        return Err(MonolithError::policy_blocked(format!(
            "unallowlisted scripted tool refused: {tool_name}"
        )));
    }

    let args_val = match call_obj.get("args").or_else(|| call_obj.get("arguments")) {
        Some(v) => {
            if v.as_obj().is_none() {
                return Err(MonolithError::policy_blocked(
                    "tool_call args must be a JSON object",
                ));
            }
            v.clone()
        }
        None => JsonValue::Object(Default::default()),
    };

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
        Some(_) => Err(MonolithError::policy_blocked(format!(
            "{tool} '{key}' parameter must be a string"
        ))),
    }
}

pub fn execute_allowlisted_tool(
    call: &AgentToolCall,
    sandbox_dir: Option<&Path>,
    state_dir: Option<&Path>,
    docset_path: Option<&Path>,
    thread_id: &str,
) -> Result<ToolExecutionResult> {
    let args_obj = call
        .args
        .as_obj()
        .ok_or_else(|| MonolithError::policy_blocked("tool args must be JSON object"))?;

    match call.tool.as_str() {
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
                .ok_or_else(|| {
                    MonolithError::policy_blocked("sandbox_read requires 'path' string")
                })?;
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
                    output: sanitize_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
                }),
                Err(e) if e.code == "sandbox_file_not_found" => Ok(ToolExecutionResult {
                    tool: "sandbox_read".to_string(),
                    ok: false,
                    summary: format!("sandbox file '{}' not found", path.trim()),
                    output: sanitize_tool_output_for_prompt(&e.detail, MAX_TOOL_OUTPUT_CHARS),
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
                .ok_or_else(|| {
                    MonolithError::policy_blocked("sandbox_write requires 'path' string")
                })?;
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
                        MonolithError::policy_blocked(
                            "sandbox_test 'args' elements must be strings",
                        )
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
            let combined = format!(
                "{status_txt}\nstdout:\n{}\nstderr:\n{}",
                res.stdout.trim(),
                res.stderr.trim()
            );
            Ok(ToolExecutionResult {
                tool: call.tool.clone(),
                ok: !res.timed_out && res.exit_code == Some(0),
                summary: format!("ran {} ({})", res.runner, status_txt),
                output: sanitize_tool_output_for_prompt(&combined, MAX_TOOL_OUTPUT_CHARS),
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
                        MonolithError::policy_blocked(
                            "memory_search max_results must be positive int",
                        )
                    })?;
                    Some(n as usize)
                }
            };
            let out = tool_memory_search(state_dir, docset_path, thread_id, query, max_results)?;
            Ok(ToolExecutionResult {
                tool: "memory_search".to_string(),
                ok: true,
                summary: format!(
                    "searched memory for '{}'",
                    truncate_chars_clean(query.trim(), 48)
                ),
                output: sanitize_tool_output_for_prompt(&out, MAX_TOOL_OUTPUT_CHARS),
            })
        }
        other => Err(MonolithError::policy_blocked(format!(
            "unallowlisted tool refused: {other}"
        ))),
    }
}
