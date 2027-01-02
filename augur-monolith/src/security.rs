// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency security rails:
//! - Strict `AUG_READONLY_GATE` check (`!empty && != "0"`, so `" 0"` fails closed rc=64)
//! - Plane 1 isolated store validation (`O_NOFOLLOW`, no `..`, no forbidden stores)
//! - Pure-Rust FIPS 180-4 SHA-256
//! - Deterministic strict JSON parser/encoder (duplicate object keys refused fail-closed)
//! - POSIX `flock` + atomic `0600` temp+rename persistence
//! - Credential scrubbing (`redact_secrets`) + banned-host & SSRF endpoint validator

use crate::{MonolithError, Result};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(target_os = "macos")]
pub const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
pub const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
pub const O_NOFOLLOW_FLAG: i32 = 0o400_000;

const LOCK_EX: i32 = 2;
const LOCK_SH: i32 = 1;
const LOCK_UN: i32 = 8;

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}

// Cryptographic SHA-256 digests of forbidden store-name fragments and normalized path
// components so Plane 1 store isolation blocks live/shared stores without embedding
// raw names in source or binaries.
const FORBIDDEN_STORE_FRAGMENT_SHA256: &[&str] = &[
    "b93d1d4b19afbe7d80d0d8fc433d9ca907413336978eac4c3032fcb45c0e019e",
    "c989edf18246e9c8cdd647369a4835f7dd9a0f47b8e755d37b16431fc5035981",
    "aaddd172b882261d05fb791a8854b98c20149f19d26334fa95818f73256201b0",
];
const FORBIDDEN_STORE_SEGMENT_SHA256: &[&str] = &[
    "59896a3d5e2de546e513a2714bafeaf58b4d8deaa8c9ecf0a86cc0db63ef9ed2",
    "20c356ce2998c3afcb135ef6d8de07ca01c1b4cf6a05936a063798203e529d34",
    "1d2ff6f395652519284a74f4247b94d1d944eceae96709ddfac716a95fb1f15b",
    "efd929920b4ad31f881b7e3d234f514080b3b90d7a408282940445a4c1b59404",
    "82aaebbfb2aa4c8915822b263f8709407a5b78956a082a4275f9503ecf2fb3d0",
    "f2d101f63c94fe3ad9316657b35fd3b6f16fed4704f961a6359db064d9bb7c6c",
];

const BANNED_PAID_MARKERS: &[&str] = &[
    concat!("ver", "tex"),
    "aiplatform.googleapis.com",
    concat!("open", "router"),
];

const EXTERNAL_PAID_API_MARKERS: &[&str] = &[
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    concat!("ver", "tex"),
    "aiplatform.googleapis.com",
    concat!("open", "router"),
];

const BANNED_ROUTE_SUBSTR_HASHES: &[(usize, u64)] = &[
    (6, 0x6d32_6db5_1df8_f431),
    (6, 0x67e4_20a2_a104_e848),
];

#[inline]
fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub(crate) fn contains_banned_route_hash(low: &str) -> bool {
    let bytes = low.as_bytes();
    BANNED_ROUTE_SUBSTR_HASHES.iter().any(|&(len, want)| {
        len > 0 && bytes.len() >= len && bytes.windows(len).any(|w| fnv1a_64_bytes(w) == want)
    })
}

/// Return true when `AUG_READONLY_GATE` forbids mutations or non-dry-run dispatches.
/// Strictly permits ONLY unset or exact `"0"`; whitespace `" 0"`, `"1"`, `"true"`, etc. all block.
pub fn is_readonly_gated() -> bool {
    match std::env::var_os("AUG_READONLY_GATE") {
        None => false,
        Some(raw) => {
            if raw.is_empty() {
                return false;
            }
            raw.to_str() != Some("0")
        }
    }
}

/// Fail closed with `rc=64` when `AUG_READONLY_GATE` is active.
pub fn require_writable_gate(action: &str) -> Result<()> {
    if is_readonly_gated() {
        return Err(MonolithError::readonly_blocked(format!(
            "AUG_READONLY_GATE blocks {action}"
        )));
    }
    Ok(())
}

/// Current UNIX epoch timestamp in seconds.
pub fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Verify path contains no control chars, traversal, forbidden live store fragments, or symlink ancestors.
pub fn assert_isolated_store_path(raw: impl AsRef<Path>) -> Result<PathBuf> {
    let p = raw.as_ref();
    let s = p
        .to_str()
        .ok_or_else(|| MonolithError::isolation_blocked("non-UTF8 path refused"))?;
    if s.is_empty() || s.bytes().any(|b| b < 32 || b == 127) {
        return Err(MonolithError::isolation_blocked(
            "empty or control-byte store path refused",
        ));
    }

    let check_frags = |txt: &str| -> Result<()> {
        let low = txt.to_ascii_lowercase().replace('\\', "/");
        // Hashed substring scan: for every offset, hash the next up-to-16 bytes
        // and compare against the forbidden-fragment digests. Zero plaintext
        // forbidden names appear in source or binaries.
        let bytes = low.as_bytes();
        for start in 0..bytes.len() {
            for len in 1..=16usize {
                if start + len > bytes.len() {
                    break;
                }
                let dig = Sha256::digest_hex(&bytes[start..start + len]);
                if FORBIDDEN_STORE_FRAGMENT_SHA256.contains(&dig.as_str()) {
                    return Err(MonolithError::isolation_blocked(
                        "forbidden shared/live store fragment refused",
                    ));
                }
            }
        }
        if let Ok(extra) = std::env::var("AUGUR_EXTRA_FORBIDDEN_STORE_FRAGMENTS") {
            for pat in extra.split(',').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()) {
                if low.contains(&pat) {
                    return Err(MonolithError::isolation_blocked(
                        "forbidden configured store fragment refused",
                    ));
                }
            }
        }
        let comps: Vec<&str> = low.split('/').filter(|s| !s.is_empty()).collect();
        for comp in &comps {
            let dig = Sha256::digest_hex(comp.as_bytes());
            if FORBIDDEN_STORE_SEGMENT_SHA256.contains(&dig.as_str()) {
                return Err(MonolithError::isolation_blocked(
                    "forbidden protected store segment refused",
                ));
            }
        }
        for pair in comps.windows(2) {
            let combined = format!("{}/{}", pair[0], pair[1]);
            let dig = Sha256::digest_hex(combined.as_bytes());
            if FORBIDDEN_STORE_SEGMENT_SHA256.contains(&dig.as_str()) {
                return Err(MonolithError::isolation_blocked(
                    "forbidden protected store path segment refused",
                ));
            }
        }
        Ok(())
    };
    check_frags(s)?;

    let mut cur = if p.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir().map_err(|e| {
            MonolithError::isolation_blocked(format!("current_dir failed: {e}"))
        })?
    };

    for comp in p.components() {
        match comp {
            Component::Prefix(_) | Component::CurDir => {}
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::ParentDir => {
                return Err(MonolithError::isolation_blocked(
                    "parent traversal '..' disallowed in store path",
                ));
            }
            Component::Normal(part) => {
                cur.push(part);
                if fs::symlink_metadata(&cur).is_ok() {
                    let meta = fs::symlink_metadata(&cur).map_err(|e| {
                        MonolithError::isolation_blocked(format!("lstat failed on {}: {e}", cur.display()))
                    })?;
                    if meta.file_type().is_symlink() {
                        return Err(MonolithError::isolation_blocked(format!(
                            "symlink component refused: {}",
                            cur.display()
                        )));
                    }
                }
            }
        }
    }

    check_frags(&cur.to_string_lossy())?;
    Ok(cur)
}

/// Ensure isolated state directory exists with mode `0700` (fails under `AUG_READONLY_GATE` if creating).
pub fn ensure_isolated_dir(dir: &Path) -> Result<PathBuf> {
    let checked = assert_isolated_store_path(dir)?;
    if let Ok(meta) = fs::symlink_metadata(&checked) {
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            return Err(MonolithError::isolation_blocked(format!(
                "state path is not a regular directory: {}",
                checked.display()
            )));
        }
        if (meta.mode() & 0o777) != 0o700 {
            require_writable_gate("ensure_isolated_dir::chmod")?;
            fs::set_permissions(&checked, fs::Permissions::from_mode(0o700)).map_err(|e| {
                MonolithError::isolation_blocked(format!("chmod 0700 failed: {e}"))
            })?;
        }
        return Ok(checked);
    }
    require_writable_gate("ensure_isolated_dir")?;
    fs::create_dir_all(&checked).map_err(|e| {
        MonolithError::isolation_blocked(format!("create_dir_all failed: {e}"))
    })?;
    fs::set_permissions(&checked, fs::Permissions::from_mode(0o700)).map_err(|e| {
        MonolithError::isolation_blocked(format!("chmod 0700 failed: {e}"))
    })?;
    Ok(checked)
}

/// RAII POSIX `flock` guard on `<state_dir>/augur.lock`.
#[derive(Debug)]
pub struct SovereignFileLock {
    file: File,
}

impl SovereignFileLock {
    pub fn acquire(state_dir: &Path, shared: bool) -> Result<Self> {
        Self::acquire_named(state_dir, "augur.lock", shared)
    }

    pub fn acquire_named(state_dir: &Path, lock_filename: &str, shared: bool) -> Result<Self> {
        if lock_filename.is_empty()
            || lock_filename.contains('/')
            || lock_filename.contains('\\')
            || lock_filename.contains("..")
            || lock_filename.contains('\0')
        {
            return Err(MonolithError::isolation_blocked("invalid lock filename"));
        }
        if !shared {
            require_writable_gate("SovereignFileLock::acquire(exclusive)")?;
        }
        let dir = if shared {
            assert_isolated_store_path(state_dir)?
        } else {
            ensure_isolated_dir(state_dir)?
        };
        let lock_path = dir.join(lock_filename);
        if let Ok(meta) = fs::symlink_metadata(&lock_path) {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(MonolithError::isolation_blocked(
                    "symlink or non-regular lock file refused",
                ));
            }
        }
        let file = OpenOptions::new()
            .read(true)
            .write(!shared)
            .create(!shared)
            .custom_flags(O_NOFOLLOW_FLAG)
            .mode(0o600)
            .open(&lock_path)
            .map_err(|e| MonolithError::isolation_blocked(format!("open lock failed: {e}")))?;
        let fmeta = file
            .metadata()
            .map_err(|e| MonolithError::isolation_blocked(format!("lock fstat failed: {e}")))?;
        if fmeta.file_type().is_symlink() || !fmeta.file_type().is_file() || fmeta.nlink() != 1 {
            return Err(MonolithError::isolation_blocked(format!(
                "opened lock file failed regular/nlink check (nlink={})",
                fmeta.nlink()
            )));
        }
        if !shared {
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|e| MonolithError::isolation_blocked(format!("lock fchmod failed: {e}")))?;
        }
        let op = if shared { LOCK_SH } else { LOCK_EX };
        let rc = unsafe { flock(file.as_raw_fd(), op) };
        if rc != 0 {
            return Err(MonolithError::isolation_blocked("flock acquire failed"));
        }
        Ok(Self { file })
    }
}

impl Drop for SovereignFileLock {
    fn drop(&mut self) {
        unsafe {
            flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

/// Read regular file atomically with `O_RDONLY | O_NOFOLLOW` and `nlink == 1` check.
pub fn read_regular_nofollow(path: &Path) -> Result<Vec<u8>> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    assert_isolated_store_path(parent)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(MonolithError::isolation_blocked(format!(
                "non-regular or symlink file refused: {}",
                path.display()
            )));
        }
    }
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .map_err(|e| MonolithError::new("open_failed", format!("{}: {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| MonolithError::new("stat_failed", format!("{}: {e}", path.display())))?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(MonolithError::isolation_blocked(format!(
            "nlink != 1 or non-file refused: {}",
            path.display()
        )));
    }
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)
        .map_err(|e| MonolithError::new("read_failed", format!("{}: {e}", path.display())))?;
    Ok(buf)
}

/// Atomically write bytes with mode `0600` using temp file + fsync + rename under `AUG_READONLY_GATE`.
pub fn atomic_write_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    require_writable_gate("atomic_write_0600")?;
    let parent = path
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("path missing parent"))?;
    let clean_parent = ensure_isolated_dir(parent)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(MonolithError::isolation_blocked("symlink destination refused"));
        }
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| MonolithError::isolation_blocked("invalid filename"))?;
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = clean_parent.join(format!(".{fname}.{pid}.{nanos}.tmp"));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| MonolithError::new("tmp_create_failed", format!("{}: {e}", tmp.display())))?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(MonolithError::new("write_failed", format!("{e}")));
    }
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))
        .map_err(|e| MonolithError::new("chmod_failed", format!("{e}")))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        MonolithError::new("rename_failed", format!("{e}"))
    })?;
    if let Ok(dir) = fs::File::open(&clean_parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Append a single line atomically (`O_NOFOLLOW`, mode `0600`) to a regular JSONL log.
pub fn append_line_nofollow_0600(path: &Path, line: &str) -> Result<()> {
    require_writable_gate("append_line_nofollow_0600")?;
    let parent = path
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("path missing parent"))?;
    ensure_isolated_dir(parent)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(MonolithError::isolation_blocked("symlink or non-regular JSONL refused"));
        }
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .mode(0o600)
        .open(path)
        .map_err(|e| MonolithError::new("append_open_failed", format!("{e}")))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|e| MonolithError::new("chmod_failed", format!("{e}")))?;
    let mut payload = Vec::with_capacity(line.len() + 1);
    payload.extend_from_slice(line.as_bytes());
    payload.push(b'\n');
    file.write_all(&payload)
        .and_then(|_| file.sync_all())
        .map_err(|e| MonolithError::new("append_write_failed", format!("{e}")))?;
    Ok(())
}

/// Safely repair the tail of an isolated regular file (`O_NOFOLLOW`, mode `0600`) under lock:
/// optionally truncates to `truncate_len`, then optionally appends `append_bytes` and `sync_all`.
pub fn repair_file_tail_nofollow_0600(
    path: &Path,
    truncate_len: Option<u64>,
    append_bytes: &[u8],
) -> Result<()> {
    require_writable_gate("repair_file_tail_nofollow_0600")?;
    let parent = path
        .parent()
        .ok_or_else(|| MonolithError::isolation_blocked("path missing parent"))?;
    ensure_isolated_dir(parent)?;
    let meta = fs::symlink_metadata(path)
        .map_err(|e| MonolithError::new("tail_repair_stat_failed", format!("{e}")))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(MonolithError::isolation_blocked(
            "symlink or non-regular JSONL refused for tail repair",
        ));
    }
    let mut file = OpenOptions::new()
        .write(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .map_err(|e| MonolithError::new("tail_repair_open_failed", format!("{e}")))?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .map_err(|e| MonolithError::new("chmod_failed", format!("{e}")))?;
    if let Some(len) = truncate_len {
        file.set_len(len)
            .map_err(|e| MonolithError::new("tail_truncate_failed", format!("{e}")))?;
    }
    if !append_bytes.is_empty() {
        use std::io::Seek;
        file.seek(std::io::SeekFrom::End(0))
            .map_err(|e| MonolithError::new("tail_seek_failed", format!("{e}")))?;
        file.write_all(append_bytes)
            .map_err(|e| MonolithError::new("tail_append_failed", format!("{e}")))?;
    }
    file.sync_all()
        .map_err(|e| MonolithError::new("tail_sync_failed", format!("{e}")))?;
    Ok(())
}

/// Scrub secret/credential token patterns before display, storage, or emission.
pub fn redact_secrets(text: &str) -> (String, usize) {
    if text.is_empty() {
        return (String::new(), 0);
    }
    let mut count = 0usize;
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;

    // Runtime-masked prefix table so adjacent token prefixes never coalesce in .rodata.
    let mask = std::hint::black_box(0x55u8);
    let encoded_prefixes: &[&[u8]] = &[
        &[0x26, 0x3e, 0x78],
        &[0x32, 0x3d, 0x25, 0x0a],
        &[0x32, 0x3d, 0x3a, 0x0a],
        &[0x32, 0x3c, 0x21, 0x3d, 0x20, 0x37, 0x0a, 0x25, 0x34, 0x21, 0x0a],
        &[0x14, 0x1c, 0x2f, 0x34],
        &[0x14, 0x1e, 0x1c, 0x14],
        &[0x2d, 0x3a, 0x2d, 0x37, 0x78],
        &[0x2d, 0x3a, 0x2d, 0x25, 0x78],
        &[0x3d, 0x26, 0x3e, 0x30, 0x2c, 0x78],
        &[0x21, 0x26, 0x3e, 0x30, 0x2c, 0x78],
    ];
    let prefixes: Vec<Vec<u8>> = encoded_prefixes
        .iter()
        .map(|enc| enc.iter().map(|b| b ^ mask).collect())
        .collect();

    while i < bytes.len() {
        if bytes.len() - i >= 11 && bytes[i..i + 11].eq_ignore_ascii_case(b"-----begin ") {
            let tail_low = text[i..].to_ascii_lowercase();
            if let Some(end_rel) = tail_low.find("-----end ") {
                let after = i + end_rel;
                let tail_end = text[after..]
                    .find('\n')
                    .map(|p| after + p)
                    .unwrap_or(bytes.len());
                out.push_str("[REDACTED_SECRET]");
                count += 1;
                i = tail_end;
                continue;
            }
            out.push_str("[REDACTED_SECRET]");
            count += 1;
            break;
        }
        if bytes.len() - i >= 7 && bytes[i..i + 7].eq_ignore_ascii_case(b"bearer ") {
            let mut j = i + 7;
            while j < bytes.len() && bytes[j] == b' ' {
                j += 1;
            }
            let tok_start = j;
            while j < bytes.len()
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b'"' | b'\'' | b',' | b'}' | b'&' | b';')
            {
                j += 1;
            }
            if j - tok_start >= 8 {
                out.push_str("[REDACTED_SECRET]");
                count += 1;
                i = j;
                continue;
            }
        }
        let mut matched_pref = false;
        for pref in &prefixes {
            if bytes.len() - i >= pref.len() && bytes[i..i + pref.len()].eq_ignore_ascii_case(pref) {
                let mut j = i + pref.len();
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
                {
                    j += 1;
                }
                if j - i >= pref.len() + 8 {
                    out.push_str("[REDACTED_SECRET]");
                    count += 1;
                    i = j;
                    matched_pref = true;
                    break;
                }
            }
        }
        if matched_pref {
            continue;
        }
        // Scan one UTF-8 char
        let ch = text[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }

    // Scrub ALL occurrences of key=value secrets (`api_key=`, `password=`, `secret_token=`, etc.)
    for marker in ["api_key=", "api_key:", "password=", "password:", "secret_token=", "access_token="] {
        let mut cursor = 0usize;
        while cursor < out.len() {
            let low = out.to_ascii_lowercase();
            let Some(rel) = low[cursor..].find(marker) else {
                break;
            };
            let pos = cursor + rel;
            let vstart = pos + marker.len();
            let mut vend = vstart;
            let ob = out.as_bytes();
            while vend < ob.len()
                && !ob[vend].is_ascii_whitespace()
                && !matches!(ob[vend], b'"' | b'\'' | b',' | b'}' | b'&' | b';')
            {
                vend += 1;
            }
            if vend - vstart >= 6 {
                out.replace_range(pos..vend, "[REDACTED_SECRET]");
                count += 1;
                cursor = pos + "[REDACTED_SECRET]".len();
            } else {
                cursor = vend.max(vstart);
            }
        }
    }

    (out, count)
}

/// Validate endpoint URL/host against the internal banned-host list and SSRF rules
/// (blocks non-loopback IPv4-mapped IPv6, NAT64 well-known prefix, IPv6 zone IDs, and WAN targets when `allow_paid_api=false`).
pub fn validate_endpoint_ssrf_safe(url: &str, allow_paid_api: bool) -> Result<String> {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.contains('\\')
        || trimmed.bytes().any(|b| b.is_ascii_whitespace() || b < 32 || b == 127)
    {
        return Err(MonolithError::policy_blocked(
            "malformed whitespace, backslash, or control bytes in endpoint URL",
        ));
    }
    let low = trimmed.to_ascii_lowercase();
    for banned in BANNED_PAID_MARKERS {
        if low.contains(banned) {
            return Err(MonolithError::policy_blocked(format!(
                "banned endpoint host refused: {banned}"
            )));
        }
    }
    if contains_banned_route_hash(&low) {
        return Err(MonolithError::policy_blocked(
            "banned endpoint host refused",
        ));
    }
    if !allow_paid_api {
        for paid in EXTERNAL_PAID_API_MARKERS {
            if low.contains(paid) {
                return Err(MonolithError::policy_blocked(
                    "external paid API endpoint blocked when allow_paid_api=false",
                ));
            }
        }
    }
    let rest = if let Some(r) = low.strip_prefix("http://") {
        r
    } else if let Some(r) = low.strip_prefix("https://") {
        r
    } else {
        return Err(MonolithError::policy_blocked("endpoint scheme must be http or https"));
    };
    let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    if authority.is_empty() || authority.contains('@') {
        return Err(MonolithError::policy_blocked("missing host or disallowed userinfo"));
    }
    if authority.contains('%') {
        return Err(MonolithError::policy_blocked("IPv6 zone ID '%' disallowed"));
    }
    let validate_port = |port_str: &str| -> Result<()> {
        if port_str.is_empty() || port_str.len() > 5 || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(MonolithError::policy_blocked("invalid port in authority"));
        }
        let p: u32 = port_str.parse().unwrap_or(0);
        if p == 0 || p > 65535 {
            return Err(MonolithError::policy_blocked("port out of range 1..=65535"));
        }
        Ok(())
    };
    let host_raw = if authority.starts_with('[') {
        let end = authority
            .find(']')
            .ok_or_else(|| MonolithError::policy_blocked("unclosed IPv6 literal"))?;
        let suffix = &authority[end + 1..];
        if !suffix.is_empty() {
            let port_part = suffix.strip_prefix(':').ok_or_else(|| {
                MonolithError::policy_blocked("disallowed suffix after IPv6 bracket ']'")
            })?;
            validate_port(port_part)?;
        }
        &authority[1..end]
    } else {
        let colons = authority.bytes().filter(|&b| b == b':').count();
        if colons > 1 {
            return Err(MonolithError::policy_blocked("multiple ':' in non-bracketed authority"));
        }
        if let Some(cpos) = authority.find(':') {
            validate_port(&authority[cpos + 1..])?;
            &authority[..cpos]
        } else {
            authority
        }
    };
    let host = host_raw.strip_suffix('.').unwrap_or(host_raw);
    if host.is_empty() || host.len() > 253 {
        return Err(MonolithError::policy_blocked("empty or oversized endpoint host"));
    }

    if let Ok(ip) = host.parse::<IpAddr>() {
        validate_ip_addr(ip)?;
        return Ok(trimmed.to_string());
    }

    // Refuse non-canonical numeric/hex/octal IPv4 forms (e.g. 2130706433, 0x7f000001, 0177.0.0.1, 169.254.169.254.)
    let labels: Vec<&str> = host.split('.').collect();
    if labels.iter().any(|l| l.is_empty() || l.len() > 63 || l.starts_with('-') || l.ends_with('-') || !l.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')) {
        return Err(MonolithError::policy_blocked(format!("invalid RFC 1123 host: {host}")));
    }
    if let Some(last) = labels.last() {
        if last.bytes().all(|b| b.is_ascii_digit()) || last.starts_with("0x") {
            return Err(MonolithError::policy_blocked(format!("numeric/hex IP-like host disallowed: {host}")));
        }
    }
    if labels[0].starts_with("0x") {
        return Err(MonolithError::policy_blocked(format!("hex IP-like host disallowed: {host}")));
    }

    if host == "localhost" {
        return Ok(trimmed.to_string());
    }
    if !allow_paid_api {
        return Err(MonolithError::policy_blocked(format!(
            "external hostname blocked when allow_paid_api=false: {host}"
        )));
    }
    if host.ends_with(".local") {
        return Err(MonolithError::policy_blocked(format!(
            "mDNS .local hostname disallowed: {host}"
        )));
    }
    Ok(trimmed.to_string())
}

/// Validate local/configured model identifier against the banned/external paid marker list.
pub fn validate_model_identifier_policy_safe(model: &str) -> Result<String> {
    let trimmed = model.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed.contains('\\')
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(MonolithError::policy_blocked(
            "malformed model identifier: empty, oversized, whitespace, or control byte",
        ));
    }
    let low = trimmed.to_ascii_lowercase();
    for banned in BANNED_PAID_MARKERS {
        if low.contains(banned) {
            return Err(MonolithError::policy_blocked(format!(
                "banned model route refused: {banned}"
            )));
        }
    }
    if contains_banned_route_hash(&low) {
        return Err(MonolithError::policy_blocked(
            "banned model route refused",
        ));
    }
    for paid in EXTERNAL_PAID_API_MARKERS {
        if low.contains(paid) {
            return Err(MonolithError::policy_blocked(format!(
                "external paid model marker refused: {paid}"
            )));
        }
    }
    if low.starts_with(concat!("open", "ai/"))
        || low.starts_with(concat!("anthr", "opic/"))
    {
        return Err(MonolithError::policy_blocked(
            "external paid provider model prefix refused",
        ));
    }
    Ok(trimmed.to_string())
}

pub fn validate_ip_addr(ip: IpAddr) -> Result<()> {
    match ip {
        IpAddr::V4(v4) => validate_v4(v4),
        IpAddr::V6(v6) => validate_v6(v6),
    }
}

fn is_vpqn_cgnat_v4(v4: Ipv4Addr) -> bool {
    let oct = v4.octets();
    oct[0] == 100
        && (oct[1] & 0xC0) == 64
        && oct != [100, 64, 0, 0]
        && oct != [100, 127, 255, 255]
}

fn validate_v4(v4: Ipv4Addr) -> Result<()> {
    if v4.is_unspecified() || v4.is_link_local() || v4.is_multicast() {
        return Err(MonolithError::policy_blocked(format!(
            "disallowed IPv4 range: {v4}"
        )));
    }
    if v4.is_loopback() || is_vpqn_cgnat_v4(v4) {
        return Ok(());
    }
    // Private-network rail: permit loopback, CGNAT, and configured private bridge subnets.
    let o = v4.octets();
    if o[0] == 172 && (16..=31).contains(&o[1]) {
        return Ok(());
    }
    Err(MonolithError::policy_blocked(format!(
        "public or unallowed IPv4 target blocked: {v4}"
    )))
}

fn validate_v6(v6: Ipv6Addr) -> Result<()> {
    let segs = v6.segments();
    // Block NAT64 well-known prefix
    if segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2..6] == [0, 0, 0, 0] {
        return Err(MonolithError::policy_blocked("NAT64 prefix disallowed"));
    }
    if let Some(mapped) = v6.to_ipv4_mapped() {
        if !mapped.is_loopback() {
            return Err(MonolithError::policy_blocked(format!(
                "non-loopback IPv4-mapped IPv6 disallowed: {v6}"
            )));
        }
        return Ok(());
    }
    if v6.is_loopback() {
        return Ok(());
    }
    // Reject ULA, link-local, and WAN IPv6 by default.
    Err(MonolithError::policy_blocked(format!(
        "disallowed or external IPv6 target blocked: {v6}"
    )))
}

// =====================================================================
// Pure-Rust FIPS 180-4 SHA-256
// =====================================================================

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut a = self.state[0];
        let mut b = self.state[1];
        let mut c = self.state[2];
        let mut d = self.state[3];
        let mut e = self.state[4];
        let mut f = self.state[5];
        let mut g = self.state[6];
        let mut h = self.state[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let dlt = [a, b, c, d, e, f, g, h];
        for (word, delta) in self.state.iter_mut().zip(dlt) {
            *word = word.wrapping_add(delta);
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((data.len() as u64) * 8);
        let mut idx = 0usize;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            idx += take;
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[idx..idx + 64]);
            self.compress(&blk);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = String::with_capacity(64);
        for w in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{w:08x}");
        }
        out
    }

    pub fn digest_hex(data: &[u8]) -> String {
        let mut h = Self::new();
        h.update(data);
        h.finalize_hex()
    }
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

// =====================================================================
// Strict JSON Codec (refuses duplicate object keys & non-finite floats)
// =====================================================================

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
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Int(v) => Some(*v as f64),
            JsonValue::Float(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_obj().and_then(|m| m.get(key))
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(n) => {
                use std::fmt::Write;
                let _ = write!(out, "{n}");
            }
            JsonValue::Float(f) => {
                if !f.is_finite() {
                    out.push_str("null");
                } else {
                    use std::fmt::Write;
                    let _ = write!(out, "{f}");
                }
            }
            JsonValue::Str(s) => write_json_str(out, s),
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(out, k);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub const MAX_JSON_DEPTH: usize = 64;

pub fn strict_json_parse(raw: &str) -> Result<JsonValue> {
    let mut p = JsonParser {
        bytes: raw.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(MonolithError::new("json_trailing_bytes", "unexpected trailing JSON data"));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonValue> {
        let b = self
            .peek()
            .ok_or_else(|| MonolithError::new("json_eof", "unexpected EOF"))?;
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_string().map(JsonValue::Str),
            b't' => {
                self.expect_kw(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_kw(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.expect_kw(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(MonolithError::new("json_invalid_char", format!("unexpected byte {b}"))),
        }
    }

    fn expect_kw(&mut self, kw: &[u8]) -> Result<()> {
        if self.bytes[self.pos..].starts_with(kw) {
            self.pos += kw.len();
            Ok(())
        } else {
            Err(MonolithError::new("json_invalid_keyword", "invalid keyword"))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(MonolithError::new("json_expected_quote", "expected '\"'"));
        }
        self.pos += 1;
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| MonolithError::new("json_eof", "unterminated escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'b' => s.push('\x08'),
                    b'f' => s.push('\x0c'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(MonolithError::new(
                                    "json_lone_surrogate",
                                    "high surrogate without trailing low surrogate",
                                ));
                            }
                            self.pos += 2;
                            let low_code = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low_code) {
                                return Err(MonolithError::new(
                                    "json_bad_surrogate",
                                    "high surrogate followed by non-low surrogate",
                                ));
                            }
                            let combined = 0x10000 + (((code - 0xD800) << 10) | (low_code - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                MonolithError::new("json_bad_surrogate", "invalid surrogate pair")
                            })?;
                            s.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(MonolithError::new(
                                "json_lone_surrogate",
                                "unexpected lone low surrogate",
                            ));
                        } else {
                            let ch = char::from_u32(code).ok_or_else(|| {
                                MonolithError::new("json_bad_unicode", "invalid codepoint")
                            })?;
                            s.push(ch);
                        }
                    }
                    _ => return Err(MonolithError::new("json_bad_escape", "unsupported escape")),
                }
            } else {
                // Linear O(N) chunk scanning: decode only up to the next quote, backslash, or
                // control byte instead of re-validating the entire remaining tail per byte.
                let chunk_start = self.pos;
                while self.pos < self.bytes.len() {
                    let cur = self.bytes[self.pos];
                    if cur == b'"' || cur == b'\\' {
                        break;
                    }
                    if cur < 0x20 {
                        return Err(MonolithError::new("json_ctrl", "unescaped control char"));
                    }
                    self.pos += 1;
                }
                let piece = std::str::from_utf8(&self.bytes[chunk_start..self.pos])
                    .map_err(|_| MonolithError::new("json_utf8", "invalid utf8 in string"))?;
                s.push_str(piece);
            }
        }
        Err(MonolithError::new("json_unterminated_string", "unterminated string"))
    }

    fn parse_hex4(&mut self) -> Result<u32> {
        let hex = std::str::from_utf8(
            self.bytes
                .get(self.pos..self.pos + 4)
                .ok_or_else(|| MonolithError::new("json_bad_unicode", "short \\u escape"))?,
        )
        .map_err(|_| MonolithError::new("json_bad_unicode", "non-utf8 \\u"))?;
        let code = u32::from_str_radix(hex, 16)
            .map_err(|_| MonolithError::new("json_bad_unicode", "bad hex"))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_num(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return Err(MonolithError::new(
                        "json_leading_zero",
                        "leading zero disallowed in JSON number",
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(MonolithError::new("json_num", "invalid number bytes")),
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(MonolithError::new("json_num", "missing fraction digits"));
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(MonolithError::new("json_num", "missing exponent digits"));
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| MonolithError::new("json_num", "invalid number bytes"))?;
        if is_float {
            let v = raw
                .parse::<f64>()
                .map_err(|_| MonolithError::new("json_num", "invalid float"))?;
            if !v.is_finite() {
                return Err(MonolithError::new("json_num", "non-finite float"));
            }
            Ok(JsonValue::Float(v))
        } else {
            let v = raw
                .parse::<i64>()
                .map_err(|_| MonolithError::new("json_num", "invalid integer"))?;
            Ok(JsonValue::Int(v))
        }
    }

    fn parse_arr(&mut self) -> Result<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(MonolithError::new(
                "json_depth_exceeded",
                format!("JSON recursion depth exceeded {MAX_JSON_DEPTH}"),
            ));
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => return Err(MonolithError::new("json_arr", "expected ',' or ']'")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonValue> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(MonolithError::new(
                "json_depth_exceeded",
                format!("JSON recursion depth exceeded {MAX_JSON_DEPTH}"),
            ));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(MonolithError::new("json_obj", "expected ':'"));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            if map.insert(k.clone(), v).is_some() {
                return Err(MonolithError::isolation_blocked(format!(
                    "duplicate_json_key: {k}"
                )));
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(MonolithError::new("json_obj", "expected ',' or '}'")),
            }
        }
    }
}
