// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::{MeshBusError, Result};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x0004;
#[cfg(not(target_os = "macos"))]
const O_NONBLOCK: i32 = 0o4000;
pub const READONLY_ENV: &str = "AUG_READONLY_GATE";
pub const MAX_JSON_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_BLOB_FILE_BYTES: usize = 256 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "macos")]
const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
const O_NOFOLLOW_FLAG: i32 = 0o400_000;

pub fn is_readonly_gate() -> bool {
    match std::env::var_os(READONLY_ENV) {
        None => false,
        Some(v) => v != "0",
    }
}

pub fn enforce_writable(op: &str) -> Result<()> {
    if is_readonly_gate() {
        return Err(MeshBusError::ReadOnlyGate(format!(
            "{op} blocked while {READONLY_ENV} gate active"
        )));
    }
    Ok(())
}

fn check_forbidden_external_targets(path: &Path) -> Result<()> {
    let raw = path.to_string_lossy();
    let lower = raw.to_ascii_lowercase();
    let comp_strs: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    const PROTECTED_SEGMENT_SHA256: &[&str] = &[
        "59896a3d5e2de546e513a2714bafeaf58b4d8deaa8c9ecf0a86cc0db63ef9ed2",
        "20c356ce2998c3afcb135ef6d8de07ca01c1b4cf6a05936a063798203e529d34",
        "efd929920b4ad31f881b7e3d234f514080b3b90d7a408282940445a4c1b59404",
        "1d2ff6f395652519284a74f4247b94d1d944eceae96709ddfac716a95fb1f15b",
        "f2d101f63c94fe3ad9316657b35fd3b6f16fed4704f961a6359db064d9bb7c6c",
        "035956cb9f7f07a1ade8d8e76882bd6e2b2c65b83d64000c96db7ee93a35c78b",
    ];
    for comp in &comp_strs {
        if comp == "messagebus" || comp == "board.jsonl" {
            return Err(MeshBusError::Validation(format!(
                "path violates messagebus/board.jsonl isolation boundary: {raw}"
            )));
        }
        let dig = encode_hex(&crate::crypto::sha256_bytes(comp.as_bytes()));
        if PROTECTED_SEGMENT_SHA256.contains(&dig.as_str()) {
            return Err(MeshBusError::Validation(
                "path targets forbidden live memory store".to_string(),
            ));
        }
    }
    for pair in comp_strs.windows(2) {
        let combined = format!("{}/{}", pair[0], pair[1]);
        let dig = encode_hex(&crate::crypto::sha256_bytes(combined.as_bytes()));
        if PROTECTED_SEGMENT_SHA256.contains(&dig.as_str()) {
            return Err(MeshBusError::Validation(format!(
                "path violates live-store isolation boundary: {raw}"
            )));
        }
    }
    if let Ok(extra) = std::env::var("AUGUR_EXTRA_FORBIDDEN_STORE_FRAGMENTS") {
        for pat in extra.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()) {
            if lower.contains(&pat) {
                return Err(MeshBusError::Validation(
                    "path matches configured forbidden store fragment".to_string(),
                ));
            }
        }
    }
    Ok(())
}

fn check_walk_no_symlinks(path: &Path) -> Result<()> {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp.as_os_str());
        if cur.as_os_str() == "/" {
            continue;
        }
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MeshBusError::Validation(format!(
                        "symlink path component rejected: {}",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(MeshBusError::Io(format!(
                    "metadata check failed on {}: {e}",
                    cur.display()
                )));
            }
        }
    }
    Ok(())
}

fn validate_raw_path_syntax(path: &Path) -> Result<()> {
    let raw = path.to_string_lossy();
    if raw.is_empty() || raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(MeshBusError::Validation(
            "path contains empty or control bytes".to_string(),
        ));
    }
    if raw.starts_with('-') {
        return Err(MeshBusError::Validation(
            "leading dash disallowed in path".to_string(),
        ));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(MeshBusError::Validation(
                "parent traversal '..' rejected".to_string(),
            ));
        }
    }
    Ok(())
}

pub fn validate_path_no_symlinks(path: &Path) -> Result<PathBuf> {
    validate_raw_path_syntax(path)?;

    let resolved = if path.is_relative() {
        if let Some(pwd_os) = std::env::var_os("PWD") {
            let pwd_path = PathBuf::from(&pwd_os);
            validate_raw_path_syntax(&pwd_path)?;
            if pwd_path.is_absolute() {
                check_forbidden_external_targets(&pwd_path)?;
                check_walk_no_symlinks(&pwd_path)?;
            }
        }
        let cwd = std::env::current_dir()
            .map_err(|e| MeshBusError::Io(format!("current_dir failed: {e}")))?;
        let mut out = PathBuf::new();
        for comp in cwd.components() {
            if !matches!(comp, Component::CurDir) {
                out.push(comp.as_os_str());
            }
        }
        for comp in path.components() {
            if !matches!(comp, Component::CurDir) {
                out.push(comp.as_os_str());
            }
        }
        out
    } else {
        let mut out = PathBuf::new();
        for comp in path.components() {
            if !matches!(comp, Component::CurDir) {
                out.push(comp.as_os_str());
            }
        }
        out
    };

    check_forbidden_external_targets(&resolved)?;
    check_walk_no_symlinks(&resolved)?;
    Ok(resolved)
}

pub struct DirLockGuard {
    file: File,
}

impl Drop for DirLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

// A stalled publisher must not block peer sync indefinitely.
fn lock_bounded(file: &File, shared: bool) -> Result<()> {
    use std::fs::TryLockError;
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        let result = if shared { file.try_lock_shared() } else { file.try_lock() };
        match result {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(TryLockError::WouldBlock) => return Err(MeshBusError::Io("lock deadline exceeded".into())),
            Err(TryLockError::Error(e)) => return Err(MeshBusError::Io(e.to_string())),
        }
    }
}

pub fn acquire_dir_lock_exclusive(dir: &Path, lock_name: &str) -> Result<DirLockGuard> {
    enforce_writable("directory exclusive lock")?;
    let checked_dir = validate_path_no_symlinks(dir)?;
    let checked_lock = validate_path_no_symlinks(&checked_dir.join(lock_name))?;
    let mut existing_opts = OpenOptions::new();
    existing_opts
        .read(true)
        .write(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK);
    let f = match existing_opts.open(&checked_lock) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut create_opts = OpenOptions::new();
            create_opts
                .read(true)
                .write(true)
                .create(true)
                .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
                .mode(0o600);
            create_opts.open(&checked_lock).map_err(|err| {
                if err.raw_os_error() == Some(40) {
                    MeshBusError::Validation(format!(
                        "symlink rejected on lock open: {}",
                        checked_lock.display()
                    ))
                } else {
                    MeshBusError::Io(format!(
                        "create lock {} failed: {err}",
                        checked_lock.display()
                    ))
                }
            })?
        }
        Err(e) if e.raw_os_error() == Some(40) => {
            return Err(MeshBusError::Validation(format!(
                "symlink rejected on lock open: {}",
                checked_lock.display()
            )));
        }
        Err(e) => {
            return Err(MeshBusError::Io(format!(
                "open lock {} failed: {e}",
                checked_lock.display()
            )));
        }
    };
    let meta = f
        .metadata()
        .map_err(|e| MeshBusError::Io(format!("stat lock {} failed: {e}", checked_lock.display())))?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(MeshBusError::Validation(format!(
            "lock file must be regular with nlink=1: {}",
            checked_lock.display()
        )));
    }
    if (meta.permissions().mode() & 0o777) != 0o600 {
        f.set_permissions(Permissions::from_mode(0o600))
            .map_err(|e| MeshBusError::Io(format!("fchmod 0600 on lock failed: {e}")))?;
    }
    lock_bounded(&f, false)?;
    Ok(DirLockGuard { file: f })
}

pub fn acquire_dir_lock_shared_if_exists(dir: &Path, lock_name: &str) -> Result<Option<DirLockGuard>> {
    let checked_dir = validate_path_no_symlinks(dir)?;
    let checked_lock = validate_path_no_symlinks(&checked_dir.join(lock_name))?;
    let mut opts = OpenOptions::new();
    opts.read(true).custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK);
    let f = match opts.open(&checked_lock) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(40) => {
            return Err(MeshBusError::Validation(format!(
                "symlink rejected on shared lock open: {}",
                checked_lock.display()
            )));
        }
        Err(e) => {
            return Err(MeshBusError::Io(format!(
                "open shared lock {} failed: {e}",
                checked_lock.display()
            )));
        }
    };
    let meta = f
        .metadata()
        .map_err(|e| MeshBusError::Io(format!("stat shared lock failed: {e}")))?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(MeshBusError::Validation(format!(
            "lock file must be regular with nlink=1: {}",
            checked_lock.display()
        )));
    }
    lock_bounded(&f, true)?;
    Ok(Some(DirLockGuard { file: f }))
}

pub fn ensure_dir_secure(dir: &Path) -> Result<PathBuf> {
    enforce_writable("directory create")?;
    let checked = validate_path_no_symlinks(dir)?;
    let mut cur = PathBuf::new();
    for comp in checked.components() {
        cur.push(comp.as_os_str());
        if cur.as_os_str() == "/" || matches!(comp, Component::CurDir) {
            continue;
        }
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(MeshBusError::Validation(format!(
                        "symlink directory component rejected: {}",
                        cur.display()
                    )));
                }
                if !meta.file_type().is_dir() {
                    return Err(MeshBusError::Validation(format!(
                        "non-directory component rejected: {}",
                        cur.display()
                    )));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&cur).map_err(|err| {
                    MeshBusError::Io(format!("mkdir {} failed: {err}", cur.display()))
                })?;
                fs::set_permissions(&cur, Permissions::from_mode(0o700)).map_err(|err| {
                    MeshBusError::Io(format!("chmod 0700 {} failed: {err}", cur.display()))
                })?;
            }
            Err(e) => {
                return Err(MeshBusError::Io(format!(
                    "mkdir stat {} failed: {e}",
                    cur.display()
                )));
            }
        }
    }
    validate_path_no_symlinks(&checked)
}

pub fn read_regular_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let checked = validate_path_no_symlinks(path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK);
    let file = opts.open(&checked).map_err(|e| {
        if e.raw_os_error() == Some(40) {
            MeshBusError::Validation(format!("symlink rejected on open: {}", checked.display()))
        } else if e.kind() == std::io::ErrorKind::NotFound {
            MeshBusError::Validation(format!("missing required file: {}", checked.display()))
        } else {
            MeshBusError::Io(format!("open {} failed: {e}", checked.display()))
        }
    })?;
    let meta = file
        .metadata()
        .map_err(|e| MeshBusError::Io(format!("fstat {} failed: {e}", checked.display())))?;
    if !meta.file_type().is_file() {
        return Err(MeshBusError::Validation(format!(
            "target is not a regular file: {}",
            checked.display()
        )));
    }
    if meta.nlink() != 1 {
        return Err(MeshBusError::Validation(format!(
            "refusing hardlinked file (nlink={}): {}",
            meta.nlink(),
            checked.display()
        )));
    }
    let len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
    if len > max_bytes {
        return Err(MeshBusError::Validation(format!(
            "file exceeds max size ({len} > {max_bytes}): {}",
            checked.display()
        )));
    }
    let mut out = Vec::with_capacity(len);
    let mut handle = file.take((max_bytes as u64).saturating_add(1));
    handle
        .read_to_end(&mut out)
        .map_err(|e| MeshBusError::Io(format!("read {} failed: {e}", checked.display())))?;
    if out.len() > max_bytes {
        return Err(MeshBusError::Validation(
            "file grew past limit during read".to_string(),
        ));
    }
    Ok(out)
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

pub fn write_atomic_0600_nofollow(path: &Path, bytes: &[u8]) -> Result<()> {
    enforce_writable("atomic write")?;
    let checked = validate_path_no_symlinks(path)?;
    let parent = checked
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| MeshBusError::Validation("output path missing parent dir".to_string()))?;
    ensure_dir_secure(parent)?;
    validate_path_no_symlinks(&checked)?;
    if let Ok(meta) = fs::symlink_metadata(&checked) {
        if !meta.is_file() || meta.nlink() != 1 {
            return Err(MeshBusError::Validation(format!(
                "refusing overwrite of linked or non-regular file: {}",
                checked.display()
            )));
        }
    }

    let pid = std::process::id();
    let file_name = checked
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| MeshBusError::Validation("invalid output filename".to_string()))?;

    let mut opened: Option<(PathBuf, File)> = None;
    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate =
            checked.with_file_name(format!(".{file_name}.tmp.{pid}.{nanos}.{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
            .mode(0o600);
        match opts.open(&candidate) {
            Ok(f) => {
                opened = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(MeshBusError::Io(format!("temp create failed: {e}")));
            }
        }
    }
    let (tmp, mut f) = opened.ok_or_else(|| {
        MeshBusError::Io("temp create exhausted unique candidate names".to_string())
    })?;
    let mut guard = TempFileGuard {
        path: Some(tmp.clone()),
    };

    f.set_permissions(Permissions::from_mode(0o600))
        .map_err(|e| MeshBusError::Io(format!("fchmod 0600 failed: {e}")))?;
    f.write_all(bytes)
        .map_err(|e| MeshBusError::Io(format!("temp write failed: {e}")))?;
    f.sync_all()
        .map_err(|e| MeshBusError::Io(format!("temp fsync failed: {e}")))?;
    drop(f);
    fs::rename(&tmp, &checked)
        .map_err(|e| MeshBusError::Io(format!("atomic rename failed: {e}")))?;
    guard.disarm();
    Ok(())
}

pub fn remove_file_nofollow(path: &Path) -> Result<()> {
    enforce_writable("file unlink")?;
    let checked = validate_path_no_symlinks(path)?;
    match fs::symlink_metadata(&checked) {
        Ok(meta) => {
            if !meta.is_file() || meta.nlink() != 1 {
                return Err(MeshBusError::Validation(format!(
                    "refusing unlink of non-regular file: {}",
                    checked.display()
                )));
            }
            fs::remove_file(&checked)
                .map_err(|e| MeshBusError::Io(format!("unlink {} failed: {e}", checked.display())))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(MeshBusError::Io(format!(
            "stat before unlink {} failed: {e}",
            checked.display()
        ))),
    }
}

pub fn random_seed_32() -> Result<[u8; 32]> {
    let mut opts = OpenOptions::new();
    opts.read(true).custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK);
    let mut f = opts
        .open("/dev/urandom")
        .map_err(|e| MeshBusError::Io(format!("open /dev/urandom failed: {e}")))?;
    let mut buf = [0u8; 32];
    f.read_exact(&mut buf)
        .map_err(|e| MeshBusError::Io(format!("read /dev/urandom failed: {e}")))?;
    Ok(buf)
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn validate_hex_exact(hex: &str, expected_bytes: usize, label: &str) -> Result<Vec<u8>> {
    if hex.len() != expected_bytes * 2 {
        return Err(MeshBusError::Validation(format!(
            "{label} must be {} hex chars (got {})",
            expected_bytes * 2,
            hex.len()
        )));
    }
    decode_hex(hex)
}

pub fn validate_lower_hex_64(hex: &str, label: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(MeshBusError::Validation(format!(
            "{label} must be 64 lowercase hex chars"
        )));
    }
    let raw = decode_hex(hex)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    Ok(out)
}

pub fn decode_hex(hex: &str) -> Result<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return Err(MeshBusError::Validation(
            "odd-length hex string".to_string(),
        ));
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(MeshBusError::Validation(
            "invalid hex character".to_string(),
        )),
    }
}

pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        self.write_canonical(&mut out);
        out
    }

    fn write_canonical(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(v) => out.push_str(&v.to_string()),
            Self::Float(v) => {
                if !v.is_finite() {
                    out.push_str("null");
                } else if *v == 0.0 {
                    out.push_str("0.0");
                } else if v.fract() == 0.0 && v.abs() < 1e15 {
                    out.push_str(&format!("{v:.1}"));
                } else if v.abs() >= 1e15 || (v.abs() > 0.0 && v.abs() < 1e-4) {
                    out.push_str(&format!("{v:e}"));
                } else {
                    out.push_str(&v.to_string());
                }
            }
            Self::Str(s) => write_escaped_json_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_canonical(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_json_str(k, out);
                    out.push(':');
                    v.write_canonical(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_json_str(s: &str, out: &mut String) {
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
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn strict_json_parse(raw: &str) -> Result<JsonValue> {
    if raw.len() > MAX_JSON_BYTES {
        return Err(MeshBusError::Validation("json input too large".to_string()));
    }
    let mut parser = JsonParser {
        bytes: raw.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(MeshBusError::Validation(
            "trailing bytes after json value".to_string(),
        ));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > 64 {
            return Err(MeshBusError::Validation("json nesting too deep".to_string()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(MeshBusError::Validation("unexpected json token".to_string())),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(MeshBusError::Validation("invalid json literal".to_string()))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(MeshBusError::Validation(
                    "expected json object key".to_string(),
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(MeshBusError::Validation(
                    "expected ':' after json key".to_string(),
                ));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(MeshBusError::Validation(
                    "duplicate json object key rejected".to_string(),
                ));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(MeshBusError::Validation(
                        "expected ',' or '}' in json object".to_string(),
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue> {
        self.pos += 1;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => {
                    return Err(MeshBusError::Validation(
                        "expected ',' or ']' in json array".to_string(),
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                    MeshBusError::Validation("unterminated json escape".to_string())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let cp = self.parse_hex_u16()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(MeshBusError::Validation(
                                    "lone high surrogate in json".to_string(),
                                ));
                            }
                            self.pos += 2;
                            let lo = self.parse_hex_u16()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(MeshBusError::Validation(
                                    "invalid low surrogate in json".to_string(),
                                ));
                            }
                            let combined =
                                0x10000 + (((cp as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                MeshBusError::Validation("invalid unicode scalar".to_string())
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(cp as u32).ok_or_else(|| {
                                MeshBusError::Validation("invalid unicode scalar".to_string())
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(MeshBusError::Validation(
                            "unsupported json escape".to_string(),
                        ));
                    }
                }
                continue;
            }
            if b < 0x20 {
                return Err(MeshBusError::Validation(
                    "unescaped control byte in json string".to_string(),
                ));
            }
            let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| {
                MeshBusError::Validation("invalid utf-8 in json string".to_string())
            })?;
            let ch = s.chars().next().ok_or_else(|| {
                MeshBusError::Validation("unexpected end of json string".to_string())
            })?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(MeshBusError::Validation(
            "unterminated json string".to_string(),
        ))
    }

    fn parse_hex_u16(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(MeshBusError::Validation(
                "truncated unicode escape".to_string(),
            ));
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            val = (val << 4) | (hex_nibble(b)? as u16);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        let mut is_float = false;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        if self.peek() == Some(b'0') {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(MeshBusError::Validation(
                    "leading zero in json number".to_string(),
                ));
            }
        } else if matches!(self.peek(), Some(b'1'..=b'9')) {
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        } else {
            return Err(MeshBusError::Validation("invalid json number".to_string()));
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(MeshBusError::Validation(
                    "missing fractional digits in json number".to_string(),
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(MeshBusError::Validation(
                    "missing exponent digits in json number".to_string(),
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| MeshBusError::Validation("invalid utf-8 in json number".to_string()))?;
        if is_float {
            let v: f64 = slice
                .parse()
                .map_err(|_| MeshBusError::Validation("invalid float literal".to_string()))?;
            if !v.is_finite() {
                return Err(MeshBusError::Validation(
                    "non-finite float rejected".to_string(),
                ));
            }
            Ok(JsonValue::Float(v))
        } else {
            let v: i64 = slice
                .parse()
                .map_err(|_| MeshBusError::Validation("integer overflow in json".to_string()))?;
            Ok(JsonValue::Int(v))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_strict_json_and_constant_time_checks() {
        assert_eq!(
            strict_json_parse("{\"a\":1,\"a\":2}").unwrap_err().exit_code(),
            65
        );
        assert_eq!(strict_json_parse("{\"a\":01}").unwrap_err().exit_code(), 65);
        assert_eq!(
            strict_json_parse("{\"a\":1} trailing").unwrap_err().exit_code(),
            65
        );
        assert!(constant_time_eq(b"hello", b"hello"));
        assert!(!constant_time_eq(b"hello", b"hellx"));
        assert!(!constant_time_eq(b"hello", b"hell"));
        assert_eq!(JsonValue::Float(-0.0).to_canonical_json(), "0.0");
        assert_eq!(JsonValue::Float(0.0).to_canonical_json(), "0.0");
    }
}
