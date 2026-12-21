// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed filesystem, symlink, isolated-store, flock, and readonly-gate guards.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0o400_000;

const ELOOP_ERRNO: i32 = 40;
const LOCK_EX_FLAG: i32 = 2;
const LOCK_UN_FLAG: i32 = 8;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemCodecError {
    pub code: &'static str,
    pub message: String,
    pub exit_code: i32,
}

impl MemCodecError {
    pub fn readonly(msg: impl Into<String>) -> Self {
        Self {
            code: "readonly_gate",
            message: msg.into(),
            exit_code: 64,
        }
    }

    pub fn policy(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
            exit_code: 65,
        }
    }

    pub fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: "usage",
            message: msg.into(),
            exit_code: 2,
        }
    }

    pub fn io(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
            exit_code: 1,
        }
    }
}

impl fmt::Display for MemCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for MemCodecError {}

pub type Result<T> = std::result::Result<T, MemCodecError>;

pub fn enforce_readonly_gate() -> Result<()> {
    if let Some(raw) = std::env::var_os("AUG_READONLY_GATE") {
        if !raw.is_empty() && raw != "0" {
            return Err(MemCodecError::readonly(format!(
                "write refused: AUG_READONLY_GATE={raw:?}"
            )));
        }
    }
    Ok(())
}

fn check_protected_components(path: &Path) -> Result<()> {
    const PROTECTED_SEGMENT_SHA256: &[&str] = &[
        "59896a3d5e2de546e513a2714bafeaf58b4d8deaa8c9ecf0a86cc0db63ef9ed2",
        "20c356ce2998c3afcb135ef6d8de07ca01c1b4cf6a05936a063798203e529d34",
        "82aaebbfb2aa4c8915822b263f8709407a5b78956a082a4275f9503ecf2fb3d0",
        "f2d101f63c94fe3ad9316657b35fd3b6f16fed4704f961a6359db064d9bb7c6c",
        "035956cb9f7f07a1ade8d8e76882bd6e2b2c65b83d64000c96db7ee93a35c78b",
    ];
    let raw_lower = path.to_string_lossy().to_ascii_lowercase().replace('\\', "/");
    if let Ok(extra) = std::env::var("AUGUR_EXTRA_FORBIDDEN_STORE_FRAGMENTS") {
        for pat in extra
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
        {
            if raw_lower.contains(&pat) {
                return Err(MemCodecError::policy(
                    "isolated_store_refusal",
                    format!("refused configured protected store path: {}", path.display()),
                ));
            }
        }
    }
    let comps: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    for comp in &comps {
        if comp.strip_prefix("aug-") == Some("bus") || comp == "board.jsonl" {
            return Err(MemCodecError::policy(
                "isolated_store_refusal",
                format!("refused protected live/bus store path: {}", path.display()),
            ));
        }
        let dig = crate::sha256::sha256_hex(comp.as_bytes());
        if PROTECTED_SEGMENT_SHA256.contains(&dig.as_str()) {
            return Err(MemCodecError::policy(
                "isolated_store_refusal",
                format!("refused protected live/bus store path: {}", path.display()),
            ));
        }
    }
    for pair in comps.windows(2) {
        let joined = format!("{}/{}", pair[0], pair[1]);
        let dig = crate::sha256::sha256_hex(joined.as_bytes());
        if PROTECTED_SEGMENT_SHA256.contains(&dig.as_str()) {
            return Err(MemCodecError::policy(
                "isolated_store_refusal",
                format!("refused protected live/bus store path: {}", path.display()),
            ));
        }
    }
    Ok(())
}

fn check_no_symlink_components(abs: &Path) -> Result<()> {
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        cur.push(comp);
        if matches!(comp, Component::RootDir) {
            continue;
        }
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                return Err(MemCodecError::policy(
                    "symlink_rejected",
                    format!("symlink rejected at {}", cur.display()),
                ));
            }
        }
    }
    Ok(())
}

fn resolve_abs_path(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    let cwd = std::env::current_dir()
        .map_err(|e| MemCodecError::io("cwd_failed", e.to_string()))?;
    if let Some(pwd_os) = std::env::var_os("PWD") {
        let pwd = PathBuf::from(pwd_os);
        if pwd.is_absolute() {
            if let (Ok(cwd_m), Ok(pwd_m)) = (fs::metadata(&cwd), fs::metadata(&pwd)) {
                if cwd_m.dev() == pwd_m.dev() && cwd_m.ino() == pwd_m.ino() {
                    check_no_symlink_components(&pwd)?;
                    check_protected_components(&pwd)?;
                }
            }
        }
    }
    Ok(cwd.join(path))
}

pub fn check_isolated_store_path(path: &Path) -> Result<()> {
    let raw = path.to_string_lossy();
    if raw.is_empty() {
        return Err(MemCodecError::policy("invalid_path", "empty path"));
    }
    if raw.bytes().any(|b| b < 32 || b == 127) {
        return Err(MemCodecError::policy("invalid_path", "control byte in path"));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(MemCodecError::policy(
                "path_traversal",
                format!("'..' disallowed in path: {}", path.display()),
            ));
        }
    }
    check_protected_components(path)?;
    let abs = resolve_abs_path(path)?;
    check_protected_components(&abs)?;
    Ok(())
}

pub fn validate_path_nofollow(path: &Path) -> Result<()> {
    check_isolated_store_path(path)?;
    let abs = resolve_abs_path(path)?;
    check_no_symlink_components(&abs)?;

    // Canonicalize deepest existing ancestor to catch symlinked/bind-mounted escapes
    let mut ancestor = abs.clone();
    let mut suffix_rev: Vec<std::ffi::OsString> = Vec::new();
    while !ancestor.exists() {
        if let Some(name) = ancestor.file_name() {
            suffix_rev.push(name.to_os_string());
        } else {
            break;
        }
        if !ancestor.pop() {
            break;
        }
    }
    if ancestor.exists() {
        if let Ok(mut canon) = fs::canonicalize(&ancestor) {
            for seg in suffix_rev.iter().rev() {
                canon.push(seg);
            }
            check_protected_components(&canon)?;
        }
    }
    Ok(())
}

pub fn ensure_dir_0700_nofollow(dir: &Path) -> Result<()> {
    enforce_readonly_gate()?;
    validate_path_nofollow(dir)?;
    let abs = resolve_abs_path(dir)?;
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        cur.push(comp);
        if matches!(comp, Component::RootDir) {
            continue;
        }
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(MemCodecError::policy(
                        "non_dir_rejected",
                        format!("expected real directory at {}", cur.display()),
                    ));
                }
            }
            Err(_) => {
                fs::create_dir(&cur).or_else(|e| {
                    if e.kind() == std::io::ErrorKind::AlreadyExists {
                        let m = fs::symlink_metadata(&cur)
                            .map_err(|err| MemCodecError::io("stat_failed", err.to_string()))?;
                        if m.is_dir() && !m.file_type().is_symlink() {
                            return Ok(());
                        }
                    }
                    Err(MemCodecError::io("mkdir_failed", e.to_string()))
                })?;
                use std::os::unix::fs::PermissionsExt as _;
                let _ = fs::set_permissions(&cur, fs::Permissions::from_mode(0o700));
            }
        }
    }
    Ok(())
}

fn map_open_err(path: &Path, code: &'static str, err: std::io::Error) -> MemCodecError {
    if err.raw_os_error() == Some(ELOOP_ERRNO) {
        MemCodecError::policy("symlink_rejected", format!("ELOOP on {}", path.display()))
    } else {
        MemCodecError::io(code, format!("{}: {err}", path.display()))
    }
}

pub fn open_regular_nofollow_ro(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    validate_path_nofollow(path)?;
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .map_err(|e| map_open_err(path, "open_failed", e))?;
    let meta = file
        .metadata()
        .map_err(|e| MemCodecError::io("stat_failed", e.to_string()))?;
    if !meta.is_file() {
        return Err(MemCodecError::policy(
            "non_regular_file",
            format!("not a regular file: {}", path.display()),
        ));
    }
    if meta.nlink() != 1 {
        return Err(MemCodecError::policy(
            "hardlink_rejected",
            format!("nlink={} != 1 on {}", meta.nlink(), path.display()),
        ));
    }
    if meta.len() as usize > max_bytes {
        return Err(MemCodecError::policy(
            "file_too_large",
            format!("{} exceeds {max_bytes} bytes", path.display()),
        ));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.read_to_end(&mut buf)
        .map_err(|e| MemCodecError::io("read_failed", e.to_string()))?;
    Ok(buf)
}

pub fn atomic_write_0600_nofollow(path: &Path, data: &[u8]) -> Result<()> {
    enforce_readonly_gate()?;
    validate_path_nofollow(path)?;
    let abs = resolve_abs_path(path)?;
    let parent = abs
        .parent()
        .ok_or_else(|| MemCodecError::policy("invalid_path", "missing parent directory"))?;
    ensure_dir_0700_nofollow(parent)?;
    let fname = abs
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| MemCodecError::policy("invalid_path", "invalid filename"))?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&tmp_path)
        .map_err(|e| map_open_err(&tmp_path, "tmp_create_failed", e))?;

    let write_res = (|| -> std::io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(MemCodecError::io("tmp_write_failed", e.to_string()));
    }
    drop(file);
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        MemCodecError::io("rename_failed", e.to_string())
    })?;
    if let Ok(dir_f) = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(parent)
    {
        let _ = dir_f.sync_all();
    }
    Ok(())
}

pub struct FlockGuard {
    file: File,
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        // SAFETY: self.file owns a valid open file descriptor until Drop finishes.
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN_FLAG);
        }
    }
}

pub fn acquire_flock_exclusive(lock_path: &Path) -> Result<FlockGuard> {
    enforce_readonly_gate()?;
    validate_path_nofollow(lock_path)?;
    let abs = resolve_abs_path(lock_path)?;
    if let Some(parent) = abs.parent() {
        ensure_dir_0700_nofollow(parent)?;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(lock_path)
        .map_err(|e| map_open_err(lock_path, "lock_open_failed", e))?;
    let meta = file
        .metadata()
        .map_err(|e| MemCodecError::io("lock_stat_failed", e.to_string()))?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(MemCodecError::policy(
            "invalid_lock_file",
            format!("lock file must be regular with nlink==1: {}", lock_path.display()),
        ));
    }
    // SAFETY: file.as_raw_fd() is a valid open descriptor for the lifetime of `file`.
    let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX_FLAG) };
    if rc != 0 {
        return Err(MemCodecError::io(
            "flock_failed",
            format!("flock failed on {}", lock_path.display()),
        ));
    }
    Ok(FlockGuard { file })
}
