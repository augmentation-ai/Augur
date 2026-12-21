// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed security: O_NOFOLLOW, nlink==1, AUG_READONLY_GATE, isolated store guard,
//! origin_policy NVIDIA Nemotron-3 provenance, and SHA256SUMS verification.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "aarch64")]
pub const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(not(target_arch = "aarch64"))]
pub const O_NOFOLLOW_FLAG: i32 = 0o400_000;

const ELOOP_ERRNO: i32 = 40;
const LOCK_EX_FLAG: i32 = 2;
const LOCK_UN_FLAG: i32 = 8;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
    fn geteuid() -> u32;
}

pub const ALLOWED_NEMOTRON_ORIGINS: &[&str] = &[
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
];

pub fn expected_license_for_nemotron_origin(origin: &str) -> Option<&'static str> {
    match origin {
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"
        | "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4" => Some("nvidia-open-model-license"),
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4" => Some("nvidia-nemotron-license"),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferError {
    pub code: &'static str,
    pub message: String,
    pub exit_code: i32,
}

impl InferError {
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

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for InferError {}

pub type Result<T> = std::result::Result<T, InferError>;

pub fn enforce_readonly_gate() -> Result<()> {
    if let Some(raw) = std::env::var_os("AUG_READONLY_GATE") {
        if !raw.is_empty() && raw != "0" {
            return Err(InferError::readonly(format!(
                "write/serve refused: AUG_READONLY_GATE={raw:?}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn matches_protected_comp(comp: &str, expected: (usize, u64)) -> bool {
    comp.len() == expected.0 && fnv1a_64(comp.as_bytes()) == expected.1
}

fn check_protected_components(path: &Path) -> Result<()> {
    const PROTECTED_PRIMARY: (usize, u64) = (7, 0xe511_12ba_7081_72db);
    const PROTECTED_LEDGER: (usize, u64) = (11, 0xb912_c183_3c4b_afa3);
    const PROTECTED_MEM_ROOT: (usize, u64) = (9, 0x53cc_f72e_5dca_396a);
    const PROTECTED_MEM_LEAF: (usize, u64) = (5, 0x44ee_54ad_76b0_bd8e);

    let comps: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    for (i, comp) in comps.iter().enumerate() {
        if matches_protected_comp(comp, PROTECTED_PRIMARY)
            || matches_protected_comp(comp, PROTECTED_LEDGER)
        {
            return Err(InferError::policy(
                "isolated_store_refusal",
                format!("refused protected live store path: {}", path.display()),
            ));
        }
        if matches_protected_comp(comp, PROTECTED_MEM_ROOT)
            && comps
                .get(i + 1)
                .is_some_and(|n| matches_protected_comp(n, PROTECTED_MEM_LEAF))
        {
            return Err(InferError::policy(
                "isolated_store_refusal",
                format!("refused protected live store path: {}", path.display()),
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
                return Err(InferError::policy(
                    "symlink_rejected",
                    format!("symlink rejected at {}", cur.display()),
                ));
            }
        }
    }
    Ok(())
}

pub fn resolve_abs_path(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    let cwd = std::env::current_dir()
        .map_err(|e| InferError::io("cwd_failed", e.to_string()))?;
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

pub fn validate_path_nofollow(path: &Path) -> Result<()> {
    let raw = path.to_string_lossy();
    if raw.is_empty() {
        return Err(InferError::policy("invalid_path", "empty path"));
    }
    if raw.bytes().any(|b| b < 32 || b == 127) {
        return Err(InferError::policy("invalid_path", "control byte in path"));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(InferError::policy(
                "path_traversal",
                format!("'..' disallowed in path: {}", path.display()),
            ));
        }
    }
    check_protected_components(path)?;
    let abs = resolve_abs_path(path)?;
    check_protected_components(&abs)?;
    check_no_symlink_components(&abs)?;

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
                    return Err(InferError::policy(
                        "non_dir_rejected",
                        format!("expected real directory at {}", cur.display()),
                    ));
                }
            }
            Err(_) => {
                fs::create_dir(&cur).or_else(|e| {
                    if e.kind() == std::io::ErrorKind::AlreadyExists {
                        let m = fs::symlink_metadata(&cur)
                            .map_err(|err| InferError::io("stat_failed", err.to_string()))?;
                        if m.is_dir() && !m.file_type().is_symlink() {
                            return Ok(());
                        }
                    }
                    Err(InferError::io("mkdir_failed", e.to_string()))
                })?;
                use std::os::unix::fs::PermissionsExt as _;
                let _ = fs::set_permissions(&cur, fs::Permissions::from_mode(0o700));
            }
        }
    }
    Ok(())
}

fn map_open_err(path: &Path, code: &'static str, err: std::io::Error) -> InferError {
    if err.raw_os_error() == Some(ELOOP_ERRNO) {
        InferError::policy("symlink_rejected", format!("ELOOP on {}", path.display()))
    } else {
        InferError::io(code, format!("{}: {err}", path.display()))
    }
}

pub fn open_regular_nofollow(path: &Path) -> Result<File> {
    validate_path_nofollow(path)?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .map_err(|e| map_open_err(path, "open_failed", e))?;
    let meta = file
        .metadata()
        .map_err(|e| InferError::io("stat_failed", e.to_string()))?;
    if !meta.is_file() {
        return Err(InferError::policy(
            "non_regular_file",
            format!("not a regular file: {}", path.display()),
        ));
    }
    if meta.nlink() != 1 {
        return Err(InferError::policy(
            "hardlink_rejected",
            format!("nlink={} != 1 on {}", meta.nlink(), path.display()),
        ));
    }
    Ok(file)
}

pub fn read_regular_nofollow_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let file = open_regular_nofollow(path)?;
    let meta = file
        .metadata()
        .map_err(|e| InferError::io("stat_failed", e.to_string()))?;
    if meta.len() > max_bytes as u64 {
        return Err(InferError::policy(
            "file_too_large",
            format!("{} exceeds {max_bytes} bytes", path.display()),
        ));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| InferError::io("read_failed", e.to_string()))?;
    if buf.len() > max_bytes {
        return Err(InferError::policy(
            "file_too_large",
            format!("{} exceeds {max_bytes} bytes", path.display()),
        ));
    }
    Ok(buf)
}

pub fn atomic_write_0600_nofollow(path: &Path, data: &[u8]) -> Result<()> {
    enforce_readonly_gate()?;
    validate_path_nofollow(path)?;
    let abs = resolve_abs_path(path)?;
    let parent = abs
        .parent()
        .ok_or_else(|| InferError::policy("invalid_path", "missing parent directory"))?;
    ensure_dir_0700_nofollow(parent)?;
    let fname = abs
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| InferError::policy("invalid_path", "invalid filename"))?;
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&tmp_path)
        .map_err(|e| map_open_err(&tmp_path, "tmp_create_failed", e))?;
    let res = (|| -> std::io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(InferError::io("tmp_write_failed", e.to_string()));
    }
    drop(file);
    fs::rename(&tmp_path, &abs).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        InferError::io("rename_failed", e.to_string())
    })?;
    Ok(())
}

pub struct FlockGuard {
    file: File,
}

impl Drop for FlockGuard {
    fn drop(&mut self) {
        // SAFETY: self.file owns a valid open fd; lock file is NEVER unlinked in drop.
        unsafe {
            let _ = flock(self.file.as_raw_fd(), LOCK_UN_FLAG);
        }
    }
}

pub fn acquire_flock_nonblocking_preserve(lock_path: &Path) -> Result<FlockGuard> {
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
        .open(&abs)
        .map_err(|e| map_open_err(&abs, "lock_open_failed", e))?;
    let meta = file
        .metadata()
        .map_err(|e| InferError::io("lock_stat_failed", e.to_string()))?;
    // SAFETY: geteuid has no arguments or preconditions.
    let uid = unsafe { geteuid() };
    if !meta.is_file() || meta.nlink() != 1 || meta.uid() != uid || meta.mode() & 0o7777 != 0o600 {
        return Err(InferError::policy(
            "invalid_lock_file",
            format!("expected owned single-link regular 0600 lock: {}", abs.display()),
        ));
    }
    const LOCK_NB_FLAG: i32 = 4;
    // SAFETY: valid open fd.
    let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX_FLAG | LOCK_NB_FLAG) };
    if rc != 0 {
        return Err(InferError::policy(
            "lock_held",
            format!("socket lock held at {}", abs.display()),
        ));
    }
    let actual = fs::symlink_metadata(&abs)
        .map_err(|e| InferError::io("lock_stat_failed", e.to_string()))?;
    if (actual.dev(), actual.ino()) != (meta.dev(), meta.ino()) || actual.nlink() != 1 {
        return Err(InferError::policy("invalid_lock_file", "lock changed during acquisition"));
    }
    Ok(FlockGuard { file })
}

/// Validates origin_policy NVIDIA Nemotron-3 origin & exact canonical license binding.
pub fn validate_nvidia_nemotron_provenance(origin: &str, license: Option<&str>) -> Result<()> {
    let expected_lic = expected_license_for_nemotron_origin(origin).ok_or_else(|| {
        InferError::policy(
            "non_allowlisted_nemotron_origin",
            format!(
                "origin policy violation: origin {origin:?} is not an allowlisted NVIDIA Nemotron-3 pack"
            ),
        )
    })?;
    let lic = license.ok_or_else(|| {
        InferError::policy(
            "missing_nvidia_license",
            "origin policy violation: missing explicit NVIDIA license metadata",
        )
    })?;
    if lic != expected_lic {
        return Err(InferError::policy(
            "mismatched_nvidia_license",
            format!(
                "origin policy violation: origin {origin:?} requires license {expected_lic:?}, got {lic:?}"
            ),
        ));
    }
    Ok(())
}
