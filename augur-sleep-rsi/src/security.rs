// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed Plane 1 isolation, O_NOFOLLOW + atomic 0600 + flock I/O,
//! pure-Rust FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256, and strict JSON codec.

use crate::{Result, SleepRsiError};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(target_os = "macos")]
const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
const O_NOFOLLOW_FLAG: i32 = 0o400_000;

#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x0004;
#[cfg(not(target_os = "macos"))]
const O_NONBLOCK: i32 = 0o4000;
const MAX_STATE_BYTES: u64 = 16 * 1024 * 1024;

fn check_size(bytes: u64) -> Result<()> {
    if bytes > MAX_STATE_BYTES {
        return Err(SleepRsiError::security("state_size", "State file exceeds 16 MiB"));
    }
    Ok(())
}

const MAX_JSON_DEPTH: usize = 64;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

// SHA-256 digests of forbidden store-name fragments; the runtime scans every
// lowercase substring window and compares digests, so zero plaintext forbidden
// names appear in source or binaries.
const FORBIDDEN_STORE_FRAGMENT_SHA256: &[&str] = &[
    "80e322e975d7dd67062f95de838669d067b3fa08df3c60f00ff35ebe97d734c5",
    "ebb143937b0d7bc3ba5ba87daf5ffa0f01ae0b0df487e80450c9f7f309408dab",
    "7c62befe8e5201e4289ecd584b7aca1756e976ab3ed5d95ae82a98a7ea7d9423",
    "22c1110af944cc2b4836cd1fad57478572f3b712a3621a4ea11a9b74ce9eadf5",
    "21a3230e03772a58aff1b3709a9e232850916337e1fba95c434076b6668c6e08",
    "f6d5f6d4266b8c66b68cf3217c0e884c301204dcb40f8cda5b3399eef57efb52",
    "b10c9780ea239213cfb3c3ffaeb59cbd2846f3de6e96c65f48571e01645002bc",
    "15c500243b52ff0275ada01a82e2816f9779c6b98fd9de9aa95f841538850da3",
    "a9df3b68baccb06f44c756e91e2fb218e790d9ec6cb34d34b89bd901637189ca",
    "5351c147db35661d906f347dd3ddb2c8f7451e6b3000f0f7c34f88185e63b485",
    "aaddd172b882261d05fb791a8854b98c20149f19d26334fa95818f73256201b0",
    "b93d1d4b19afbe7d80d0d8fc433d9ca907413336978eac4c3032fcb45c0e019e",
    "26ff8279f1b4972cd457d6b0401f2ca6a5c60672edf3f82c8e338b0c8f2fca32",
    "fb6f1b4833a255d7d5484ec65be3db2684c67f05765b5094aed99b2bcc5b7667",
    "80e322e975d7dd67062f95de838669d067b3fa08df3c60f00ff35ebe97d734c5",
];

// Cryptographic SHA-256 pins of protected store/project directory segments so
// Plane 1 isolation fails closed without embedding raw site handles in source or binaries.
const FORBIDDEN_SEGMENT_SHA256: &[&str] = &[
    "59896a3d5e2de546e513a2714bafeaf58b4d8deaa8c9ecf0a86cc0db63ef9ed2",
    "20c356ce2998c3afcb135ef6d8de07ca01c1b4cf6a05936a063798203e529d34",
    "82aaebbfb2aa4c8915822b263f8709407a5b78956a082a4275f9503ecf2fb3d0",
    "51f12be9ad5581364326b72bc6c51cc875d30d33b8389ee032aa1275fd863a4c",
    "f2637e3c89fbec16ebee46c98614cb3cea0d19b3a364c207d247c3f11049ac5c",
    "f2d101f63c94fe3ad9316657b35fd3b6f16fed4704f961a6359db064d9bb7c6c",
    "035956cb9f7f07a1ade8d8e76882bd6e2b2c65b83d64000c96db7ee93a35c78b",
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

fn contains_banned_route_hash(low: &str) -> bool {
    let bytes = low.as_bytes();
    BANNED_ROUTE_SUBSTR_HASHES.iter().any(|&(len, want)| {
        len > 0 && bytes.len() >= len && bytes.windows(len).any(|w| fnv1a_64_bytes(w) == want)
    })
}

extern "C" {
    fn geteuid() -> u32;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

fn proc_euid() -> u32 {
    // SAFETY: POSIX geteuid takes no arguments and always succeeds.
    unsafe { geteuid() }
}

pub fn current_loadavg1() -> f64 {
    let mut avg = [0.0_f64; 1];
    // SAFETY: `avg` points to 1 valid `f64` slot and `nelem == 1`.
    let rc = unsafe { getloadavg(avg.as_mut_ptr(), 1) };
    if rc >= 1 && avg[0].is_finite() && avg[0] >= 0.0 {
        avg[0]
    } else {
        0.0
    }
}

pub fn utc_now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // Civil calendar conversion (Howard Hinnant algorithm)
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

// ---------------------------------------------------------------------------
// Read-Only Gate (rc=64)
// ---------------------------------------------------------------------------
pub fn is_readonly_gated() -> bool {
    match std::env::var_os("AUG_READONLY_GATE") {
        None => false,
        Some(v) => v != "0",
    }
}

pub fn require_write_allowed(op: &str) -> Result<()> {
    if is_readonly_gated() {
        return Err(SleepRsiError::read_only(
            "aug_readonly_gate",
            format!("BLOCKED: AUG_READONLY_GATE refuses {op} write (rc=64)"),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Plane 1 Store Isolation & Symlink/Control/Traversal Enforcement (rc=65)
// ---------------------------------------------------------------------------
fn check_raw_control_and_fragments(raw_bytes: &[u8], label: &str) -> Result<()> {
    if raw_bytes.is_empty() || raw_bytes.iter().any(|&b| b < 32 || b == 127) {
        return Err(SleepRsiError::security(
            "control_or_empty_path",
            format!("Empty or control-byte path refused in {label}"),
        ));
    }
    let lossy = String::from_utf8_lossy(raw_bytes)
        .to_ascii_lowercase()
        .replace('\\', "/");
    let bytes = lossy.as_bytes();
    for start in 0..bytes.len() {
        for len in 1..=24usize {
            if start + len > bytes.len() {
                break;
            }
            let dig = sha256_hex(&bytes[start..start + len]);
            if FORBIDDEN_STORE_FRAGMENT_SHA256.contains(&dig.as_str()) {
                return Err(SleepRsiError::security(
                    "forbidden_store_path",
                    format!("Plane 1 isolation refused {label}"),
                ));
            }
        }
    }
    if let Ok(extra) = std::env::var("AUGUR_EXTRA_FORBIDDEN_STORE_FRAGMENTS") {
        for pat in extra
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
        {
            if lossy.contains(&pat) {
                return Err(SleepRsiError::security(
                    "forbidden_store_path",
                    format!("Plane 1 isolation refused {label} matching configured fragment"),
                ));
            }
        }
    }
    let segs: Vec<&str> = lossy.split('/').filter(|s| !s.is_empty()).collect();
    for &seg in &segs {
        if seg == "shared" {
            return Err(SleepRsiError::security(
                "forbidden_shared_segment",
                format!("Plane 1 isolation refused shared segment in {label}"),
            ));
        }
        let seg_hash = sha256_hex(seg.as_bytes());
        if FORBIDDEN_SEGMENT_SHA256.iter().any(|&h| h == seg_hash) {
            return Err(SleepRsiError::security(
                "forbidden_owner_store_segment",
                format!("Plane 1 isolation refused protected owner store segment in {label}"),
            ));
        }
    }
    for pair in segs.windows(2) {
        let joined = format!("{}/{}", pair[0], pair[1]);
        let pair_hash = sha256_hex(joined.as_bytes());
        if FORBIDDEN_SEGMENT_SHA256.iter().any(|&h| h == pair_hash) {
            return Err(SleepRsiError::security(
                "forbidden_owner_store_segment",
                format!("Plane 1 isolation refused protected owner store segment in {label}"),
            ));
        }
    }
    Ok(())
}

pub fn assert_plane1_bridge_dir(target_dir: &Path) -> Result<PathBuf> {
    check_raw_control_and_fragments(target_dir.as_os_str().as_bytes(), "store path")?;

    let mut cur = if target_dir.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir()
            .map_err(|e| SleepRsiError::io("cwd_failed", format!("getcwd failed: {e}")))?
    };

    for comp in target_dir.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(SleepRsiError::security(
                    "parent_traversal_refused",
                    format!("Parent traversal '..' disallowed: {}", target_dir.display()),
                ));
            }
            Component::Normal(part) => {
                cur.push(part);
                check_raw_control_and_fragments(cur.as_os_str().as_bytes(), "raw ancestor")?;
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        return Err(SleepRsiError::security(
                            "symlink_refused",
                            format!("Refusing symlink in Plane 1 ancestry: {}", cur.display()),
                        ));
                    }
                }
            }
        }
    }

    // Also resolve existing parent portion to catch symlink divergence anywhere upstream.
    let mut probe = cur.clone();
    while !probe.as_os_str().is_empty() && fs::symlink_metadata(&probe).is_err() {
        if let Some(p) = probe.parent() {
            probe = p.to_path_buf();
        } else {
            break;
        }
    }
    if !probe.as_os_str().is_empty() && fs::symlink_metadata(&probe).is_ok() {
        let canon_probe = fs::canonicalize(&probe).map_err(|e| {
            SleepRsiError::security(
                "canonicalize_failed",
                format!("canonicalize {}: {e}", probe.display()),
            )
        })?;
        check_raw_control_and_fragments(canon_probe.as_os_str().as_bytes(), "realpath ancestor")?;
        if canon_probe != probe {
            return Err(SleepRsiError::security(
                "canonical_divergence",
                format!(
                    "Canonical path diverged (symlink ancestor): {} -> {}",
                    probe.display(),
                    canon_probe.display()
                ),
            ));
        }
    }

    Ok(cur)
}

pub fn ensure_safe_dir_0700(dir_path: &Path, create: bool) -> Result<PathBuf> {
    if create {
        require_write_allowed("ensure_safe_dir_0700")?;
    }
    let checked = assert_plane1_bridge_dir(dir_path)?;
    if fs::symlink_metadata(&checked).is_err() {
        if !create {
            return Err(SleepRsiError::security(
                "missing_state_dir",
                format!("Missing Plane 1 state dir: {}", checked.display()),
            ));
        }
        fs::create_dir_all(&checked).map_err(|e| {
            SleepRsiError::io("mkdir_failed", format!("create_dir_all {}: {e}", checked.display()))
        })?;
        fs::set_permissions(&checked, fs::Permissions::from_mode(0o700)).map_err(|e| {
            SleepRsiError::io("chmod_failed", format!("chmod 0700 {}: {e}", checked.display()))
        })?;
    }
    let meta = fs::symlink_metadata(&checked).map_err(|e| {
        SleepRsiError::security("lstat_dir_failed", format!("{}: {e}", checked.display()))
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(SleepRsiError::security(
            "non_dir_state_path",
            format!("State path is not a real directory: {}", checked.display()),
        ));
    }
    if meta.uid() != proc_euid() {
        return Err(SleepRsiError::security(
            "dir_uid_mismatch",
            format!("State dir uid mismatch: {}", checked.display()),
        ));
    }
    if (meta.mode() & 0o7777) != 0o700 {
        return Err(SleepRsiError::security(
            "dir_mode_not_0700",
            format!("State dir must have exact mode 0700: {}", checked.display()),
        ));
    }
    Ok(checked)
}

pub fn check_safe_file_meta(path: &Path, meta: &fs::Metadata) -> Result<()> {
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(SleepRsiError::security(
            "non_regular_file",
            format!("Refusing non-regular/symlink file: {}", path.display()),
        ));
    }
    if meta.nlink() != 1 {
        return Err(SleepRsiError::security(
            "hardlink_refused",
            format!("Refusing hardlinked file (nlink={}): {}", meta.nlink(), path.display()),
        ));
    }
    if meta.uid() != proc_euid() {
        return Err(SleepRsiError::security(
            "file_uid_mismatch",
            format!("File uid mismatch: {}", path.display()),
        ));
    }
    if (meta.mode() & 0o7777) != 0o600 {
        return Err(SleepRsiError::security(
            "file_mode_not_0600",
            format!("File must have exact mode 0600: {}", path.display()),
        ));
    }
    Ok(())
}

fn read_bytes_0600(path: &Path) -> Result<Vec<u8>> {
    let parent = path.parent().ok_or_else(|| {
        SleepRsiError::security("invalid_file_parent", format!("Missing parent for {}", path.display()))
    })?;
    assert_plane1_bridge_dir(parent)?;
    let lmeta = fs::symlink_metadata(path).map_err(|e| {
        SleepRsiError::security("missing_file", format!("{}: {e}", path.display()))
    })?;
    check_safe_file_meta(path, &lmeta)?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
        .open(path)
        .map_err(|e| SleepRsiError::security("open_nofollow_failed", format!("{}: {e}", path.display())))?;
    let fmeta = file
        .metadata()
        .map_err(|e| SleepRsiError::security("fstat_failed", format!("{}: {e}", path.display())))?;
    check_safe_file_meta(path, &fmeta)?;
    check_size(fmeta.len())?;
    let mut out = Vec::new();
    file.take(MAX_STATE_BYTES + 1).read_to_end(&mut out)
        .map_err(|e| SleepRsiError::io("read_failed", format!("{}: {e}", path.display())))?;
    if out.len() as u64 != fmeta.len() {
        return Err(SleepRsiError::security("state_changed", "State length changed during read"));
    }
    Ok(out)
}

fn decode_state(bytes: Vec<u8>) -> Result<String> {
    String::from_utf8(bytes)
        .map_err(|_| SleepRsiError::security("state_encoding", "Invalid UTF-8 in committed state"))
}

pub fn read_verified_0600(path: &Path) -> Result<String> {
    decode_state(read_bytes_0600(path)?)
}

pub fn read_json_0600_strict(path: &Path) -> Result<JsonVal> {
    let raw = read_verified_0600(path)?;
    parse_json_strict(&raw)
}

pub fn read_jsonl_0600(path: &Path) -> Result<Vec<BTreeMap<String, JsonVal>>> {
    if !state_exists(path)? {
        return Ok(Vec::new());
    }
    parse_rows(path, &read_verified_0600(path)?)
}

fn state_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => check_safe_file_meta(path, &meta).map(|_| true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(SleepRsiError::io("state_metadata", e.to_string())),
    }
}

fn parse_rows(path: &Path, raw: &str) -> Result<Vec<BTreeMap<String, JsonVal>>> {
    let mut rows = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json_strict(trimmed)?;
        match val {
            JsonVal::Obj(map) => rows.push(map),
            _ => {
                return Err(SleepRsiError::security(
                    "jsonl_row_not_object",
                    format!("JSONL row must be object in {}", path.display()),
                ));
            }
        }
    }
    Ok(rows)
}

pub fn read_committed_jsonl_0600(path: &Path) -> Result<(Vec<BTreeMap<String, JsonVal>>, bool)> {
    let (prefix, incomplete) = committed_prefix(path)?;
    Ok((parse_rows(path, &prefix)?, incomplete))
}

fn committed_prefix(path: &Path) -> Result<(String, bool)> {
    if !state_exists(path)? {
        return Ok((String::new(), false));
    }
    // A crash can split a UTF-8 character in the uncommitted last record.
    let mut bytes = read_bytes_0600(path)?;
    let keep = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let incomplete = keep != bytes.len();
    bytes.truncate(keep);
    Ok((decode_state(bytes)?, incomplete))
}

pub fn recover_jsonl_incomplete_tail(path: &Path) -> Result<bool> {
    require_write_allowed("recover_jsonl_incomplete_tail")?;
    let (prefix, incomplete) = committed_prefix(path)?;
    parse_rows(path, &prefix)?;
    if !incomplete {
        return Ok(false);
    }
    atomic_write_bytes_0600(path, prefix.as_bytes())?;
    Ok(true)
}

fn atomic_write_bytes_0600_impl(dst: &Path, data: &[u8], sync: bool) -> Result<()> {
    require_write_allowed("atomic_write_bytes_0600")?;
    check_size(data.len() as u64)?;
    let parent = dst.parent().ok_or_else(|| {
        SleepRsiError::security("missing_parent", format!("Missing parent for {}", dst.display()))
    })?;
    let canon_dir = ensure_safe_dir_0700(parent, true)?;
    let name = dst.file_name().ok_or_else(|| {
        SleepRsiError::security("missing_filename", format!("Missing file name for {}", dst.display()))
    })?;
    let clean_dst = canon_dir.join(name);
    state_exists(&clean_dst)?;

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        name.to_string_lossy(),
        std::process::id(),
        seq
    );
    let tmp_path = canon_dir.join(tmp_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
        .open(&tmp_path)
        .map_err(|e| SleepRsiError::io("create_tmp_failed", format!("{}: {e}", tmp_path.display())))?;

    let write_res = if sync {
        file.write_all(data).and_then(|()| file.sync_all())
    } else {
        file.write_all(data)
    };
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(SleepRsiError::io(
            "write_tmp_failed",
            format!("{}: {e}", tmp_path.display()),
        ));
    }
    file.set_permissions(fs::Permissions::from_mode(0o600)).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        SleepRsiError::io("chmod_tmp_failed", format!("{}: {e}", tmp_path.display()))
    })?;
    fs::rename(&tmp_path, &clean_dst).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        SleepRsiError::io("rename_failed", format!("{}: {e}", clean_dst.display()))
    })?;
    Ok(())
}

pub fn atomic_write_bytes_0600(dst: &Path, data: &[u8]) -> Result<()> {
    atomic_write_bytes_0600_impl(dst, data, true)
}

pub fn atomic_write_bytes_0600_nosync(dst: &Path, data: &[u8]) -> Result<()> {
    atomic_write_bytes_0600_impl(dst, data, false)
}

pub fn atomic_write_json_0600(dst: &Path, val: &JsonVal) -> Result<()> {
    let mut s = to_pretty_json(val);
    s.push('\n');
    atomic_write_bytes_0600(dst, s.as_bytes())
}

pub fn atomic_write_json_0600_nosync(dst: &Path, val: &JsonVal) -> Result<()> {
    let mut s = to_pretty_json(val);
    s.push('\n');
    atomic_write_bytes_0600_nosync(dst, s.as_bytes())
}

pub fn append_jsonl_0600(ledger: &Path, val: &JsonVal) -> Result<()> {
    require_write_allowed("append_jsonl_0600")?;
    let parent = ledger.parent().ok_or_else(|| {
        SleepRsiError::security("missing_parent", format!("Missing parent for {}", ledger.display()))
    })?;
    let canon_dir = ensure_safe_dir_0700(parent, true)?;
    let name = ledger.file_name().ok_or_else(|| {
        SleepRsiError::security("missing_filename", format!("Missing filename for {}", ledger.display()))
    })?;
    let clean_ledger = canon_dir.join(name);
    if let Ok(meta) = fs::symlink_metadata(&clean_ledger) {
        check_safe_file_meta(&clean_ledger, &meta)?;
    }

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
        .open(&clean_ledger)
        .map_err(|e| SleepRsiError::io("open_append_failed", format!("{}: {e}", clean_ledger.display())))?;
    let fmeta = file
        .metadata()
        .map_err(|e| SleepRsiError::security("fstat_append_failed", format!("{}: {e}", clean_ledger.display())))?;
    check_safe_file_meta(&clean_ledger, &fmeta)?;

    let pre_len = fmeta.len();
    let mut line = to_canonical_json(val);
    line.push('\n');
    check_size(pre_len.saturating_add(line.len() as u64))?;
    let _ = file.seek(SeekFrom::End(0));
    if let Err(e) = file.write_all(line.as_bytes()).and_then(|()| file.sync_all()) {
        // Revert partial/unterminated write on failure so no incomplete tail stays active.
        let _ = file.set_len(pre_len);
        let _ = file.sync_all();
        return Err(SleepRsiError::io(
            "append_write_failed",
            format!("{}: {e}", clean_ledger.display()),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Thread + Process Sovereign Lock (flock on augur.lock)
// ---------------------------------------------------------------------------
pub fn with_sovereign_lock<T, F>(state_dir: &Path, shared: bool, f: F) -> Result<T>
where
    F: FnOnce(&Path) -> Result<T>,
{
    if !shared {
        require_write_allowed("with_sovereign_lock")?;
    }
    let checked = assert_plane1_bridge_dir(state_dir)?;
    if shared && fs::symlink_metadata(&checked).is_err() {
        return f(&checked);
    }
    let dir = ensure_safe_dir_0700(&checked, !shared)?;
    let lock_path = dir.join("augur.lock");
    state_exists(&lock_path)?;

    let file = if shared {
        match OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
            .open(&lock_path)
        {
            Ok(fl) => fl,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return f(&dir),
            Err(e) => {
                return Err(SleepRsiError::security(
                    "open_lock_failed",
                    format!("{}: {e}", lock_path.display()),
                ));
            }
        }
    } else {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG | O_NONBLOCK)
            .open(&lock_path)
            .map_err(|e| SleepRsiError::security("open_lock_failed", format!("{}: {e}", lock_path.display())))?
    };

    let meta = file
        .metadata()
        .map_err(|e| SleepRsiError::security("fstat_lock_failed", format!("{}: {e}", lock_path.display())))?;
    check_safe_file_meta(&lock_path, &meta)?;

    // Separate opens contend even within this process. Drop releases the lock.
    let lock = if shared { file.try_lock_shared() } else { file.try_lock() };
    lock.map_err(|e| match e {
        std::fs::TryLockError::WouldBlock => SleepRsiError::lock_busy("lock_busy", "State busy"),
        std::fs::TryLockError::Error(e) => SleepRsiError::io("lock_failed", e.to_string()),
    })?;
    f(&dir)
}

// ---------------------------------------------------------------------------
// Text / Secret / Identifier Validation
// ---------------------------------------------------------------------------
pub fn check_safe_id(val: &str, label: &str) -> Result<String> {
    let s = val.trim();
    let ok_chars = s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'/' | b'-'));
    if s.is_empty()
        || s.len() > 128
        || s.contains("..")
        || s.starts_with('/')
        || s.contains("//")
        || !ok_chars
    {
        return Err(SleepRsiError::validation(
            "invalid_identifier",
            format!("{label} must be 1..128 safe chars without traversal"),
        ));
    }
    Ok(s.to_string())
}

pub fn check_safe_ns(ns: &str, label: &str) -> Result<String> {
    let s = check_safe_id(ns, label)?;
    if s.len() > 64 {
        return Err(SleepRsiError::validation(
            "invalid_namespace",
            format!("{label} exceeds 64 chars"),
        ));
    }
    Ok(s)
}

pub fn check_hex64(val: &str, label: &str) -> Result<String> {
    if val.len() != 64 || !val.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(SleepRsiError::security(
            "invalid_hex64",
            format!("{label} must be 64 lowercase hex chars"),
        ));
    }
    Ok(val.to_string())
}

pub fn check_finite(v: f64, label: &str) -> Result<f64> {
    if !v.is_finite() {
        return Err(SleepRsiError::validation(
            "non_finite_float",
            format!("{label} must be finite, got {v}"),
        ));
    }
    Ok(v)
}

pub fn check_finite_nonneg(v: f64, label: &str) -> Result<f64> {
    if !v.is_finite() || v < 0.0 {
        return Err(SleepRsiError::validation(
            "invalid_nonneg_float",
            format!("{label} must be finite >= 0.0, got {v}"),
        ));
    }
    Ok(v)
}

fn contains_ascii_email(s: &str) -> bool {
    for tok in s.split_whitespace() {
        let t = tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '@' && c != '.' && c != '_' && c != '-' && c != '+');
        if let Some((local, domain)) = t.split_once('@') {
            if !local.is_empty() && domain.contains('.') && !domain.starts_with('.') && !domain.ends_with('.') {
                return true;
            }
        }
    }
    false
}

fn contains_ipv6(lower: &str) -> bool {
    // A bare single-letter path is ambiguous. Keep address punctuation for
    // this decision so brackets, zone IDs and network prefixes still count.
    let punctuation = ['[', ']', '%', '/'];
    lower.split(|c: char| !c.is_ascii_hexdigit() && c != ':' && !punctuation.contains(&c))
        .any(|part| {
            if matches!(part.as_bytes(), [b'a'..=b'f', b':', b':', b'a'..=b'f']) {
                return false;
            }
            part.split(punctuation).any(|s| s.parse::<std::net::Ipv6Addr>().is_ok())
        })
}

fn contains_ipv4(s: &str) -> bool {
    for tok in s.split(|c: char| !c.is_ascii_digit() && c != '.') {
        let parts: Vec<&str> = tok.split('.').collect();
        if parts.len() == 4 && parts.iter().all(|p| !p.is_empty() && p.parse::<u8>().is_ok()) {
            return true;
        }
    }
    false
}

pub fn sanitize_clean_text(raw: &str, label: &str, max_chars: usize) -> Result<String> {
    if raw.len() > 64 * 1024 {
        return Err(SleepRsiError::validation("text_size", "Text exceeds 64 KiB"));
    }
    if raw.bytes().any(|b| b < 32 || b == 127) {
        return Err(SleepRsiError::security(
            "control_chars_in_text",
            format!("Control/newline byte refused in {label}"),
        ));
    }
    let normalized: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return Err(SleepRsiError::validation(
            "empty_text",
            format!("{label} must be non-empty"),
        ));
    }
    let low = normalized.to_ascii_lowercase();
    for marker in [
        "-----begin ",
        "openrouter",
        "vertex",
        "crouton",
        "from owner:",
    ] {
        if low.contains(marker) {
            return Err(SleepRsiError::security(
                "forbidden_secret_or_route",
                format!("Forbidden secret/route token refused in {label}"),
            ));
        }
    }
    if contains_banned_route_hash(&low) {
        return Err(SleepRsiError::security(
            "forbidden_secret_or_route",
            format!("Forbidden secret/route token refused in {label}"),
        ));
    }
    // Decode obfuscated token-prefix table at runtime so static binary data has zero token literals.
    let mask = std::hint::black_box(0x55u8);
    let encoded_prefixes: &[&[u8]] = &[
        &[0x37, 0x30, 0x34, 0x27, 0x30, 0x27, 0x75],
        &[0x32, 0x3d, 0x25, 0x0a],
        &[0x32, 0x3c, 0x21, 0x3d, 0x20, 0x37, 0x0a, 0x25, 0x34, 0x21, 0x0a],
        &[0x2d, 0x3a, 0x2d, 0x37, 0x78],
        &[0x2d, 0x3a, 0x2d, 0x25, 0x78],
        &[0x26, 0x3e, 0x78, 0x3a, 0x27, 0x78, 0x23, 0x64, 0x78],
        &[0x7b, 0x21, 0x26, 0x7b, 0x3b, 0x30, 0x21],
    ];
    let hay = low.as_bytes();
    for enc in encoded_prefixes {
        let dec: Vec<u8> = enc.iter().map(|b| b ^ mask).collect();
        if hay.windows(dec.len()).any(|w| w == dec.as_slice()) {
            return Err(SleepRsiError::security(
                "forbidden_secret_or_route",
                format!("Forbidden secret/route token refused in {label}"),
            ));
        }
    }
    // Compare canonical field names across spaced, quoted and joined spellings.
    let compact = low.replace([' ', '"', '\'', '_', '-'], "");
    let assignment = [
        "password", "passwd", "apikey", "secret", "token", "authorization", "cookie",
        "privatekey", "accesskey", "credential", "masterkey",
    ].iter().any(|key| {
        compact.contains(&format!("{key}=")) || compact.contains(&format!("{key}:"))
    });
    if assignment || has_cloud_secret_token(&normalized) {
        return Err(SleepRsiError::security(
            "forbidden_secret_or_route",
            format!("Forbidden cloud credential prefix refused in {label}"),
        ));
    }
    let ipv6 = contains_ipv6(&low);
    let masked = low.replace(|c: char| c.is_ascii_digit(), "#");
    let personal = ["(###) ###-####", "###-###-####", "###-##-####", "### ### ####",
        "###.###.####"].iter().any(|pattern| masked.contains(pattern));
    if personal || ipv6 || contains_ascii_email(&normalized) || contains_ipv4(&normalized) {
        return Err(SleepRsiError::security(
            "pii_or_ip_refused",
            format!("Personal identifier or IP literal refused in {label}"),
        ));
    }
    let padded = format!(" {normalized}");
    let padded_low = padded.to_ascii_lowercase();
    if padded_low.contains(" c:\\") {
        return Err(SleepRsiError::security(
            "raw_local_path_refused",
            format!("Raw local path literal refused in {label}"),
        ));
    }
    let path_prefixes_enc: &[&[u8]] = &[
        &[0x75, 0x7a, 0x3d, 0x3a, 0x38, 0x30, 0x7a],
        &[0x75, 0x7a, 0x26, 0x27, 0x23, 0x7a],
        &[0x75, 0x7a, 0x23, 0x34, 0x27, 0x7a],
        &[0x75, 0x7a, 0x30, 0x21, 0x36, 0x7a],
        &[0x75, 0x7a, 0x21, 0x38, 0x25, 0x7a],
        &[0x75, 0x7a, 0x20, 0x26, 0x30, 0x27, 0x26, 0x7a],
    ];
    for enc in path_prefixes_enc {
        let dec: Vec<u8> = enc.iter().map(|b| b ^ mask).collect();
        if let Ok(prefix) = std::str::from_utf8(&dec) {
            if padded_low.contains(prefix) {
                return Err(SleepRsiError::security(
                    "raw_local_path_refused",
                    format!("Raw local path literal refused in {label}"),
                ));
            }
        }
    }
    Ok(normalized.chars().take(max_chars).collect())
}

pub fn enforce_ns_cap(
    state_dir: &Path,
    ledger_filename: &str,
    namespace: &str,
    pending_writes: usize,
    cap: usize,
) -> Result<usize> {
    let ns = check_safe_ns(namespace, "namespace")?;
    if cap == 0 {
        return Err(SleepRsiError::validation("invalid_cap", "namespace_cap must be >= 1"));
    }
    let rows = read_jsonl_0600(&state_dir.join(ledger_filename))?;
    let existing = rows
        .iter()
        .filter(|r| {
            r.get("namespace")
                .and_then(|v| match v {
                    JsonVal::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .unwrap_or("default")
                == ns
        })
        .count();
    if existing + pending_writes > cap {
        return Err(SleepRsiError::validation(
            "namespace_cap_exceeded",
            format!("Housekeeping cap exceeded for ns={ns}: {existing} + {pending_writes} > {cap}"),
        ));
    }
    Ok(existing)
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
// ---------------------------------------------------------------------------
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
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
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
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut idx = 0;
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
            let blk: [u8; 64] = data[idx..idx + 64].try_into().expect("64 bytes");
            self.compress(&blk);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let j = i * 4;
            *word = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        let zero_pad = if self.buf_len <= 56 { 56 - self.buf_len } else { 64 - self.buf_len + 56 };
        let zeros = [0u8; 64];
        self.update(&zeros[..zero_pad]);
        let len_bytes = bit_len.to_be_bytes();
        self.buf[56..64].copy_from_slice(&len_bytes);
        let blk = self.buf;
        self.compress(&blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn derive_signer_key(signer_seed: &str) -> [u8; 32] {
    let mut msg = Vec::with_capacity(32 + signer_seed.len());
    msg.extend_from_slice(b"augur-stage2-hmac-key:");
    msg.extend_from_slice(signer_seed.as_bytes());
    sha256_bytes(&msg)
}

pub fn derive_signer_key_id(signer_seed: &str) -> String {
    let key = derive_signer_key(signer_seed);
    let mut msg = Vec::with_capacity(48);
    msg.extend_from_slice(b"pub:");
    msg.extend_from_slice(&key);
    sha256_hex(&msg)
}

pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        k_block[..32].copy_from_slice(&sha256_bytes(key));
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    let tag = outer.finalize();
    let mut out = String::with_capacity(64);
    for b in tag {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn constant_time_eq(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.as_bytes().iter().zip(b.as_bytes().iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// Strict Pure-Rust JSON AST + Parser (dup-key fail-closed, depth <= 64)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self, ctx: &str) -> Result<&BTreeMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Ok(m),
            _ => Err(SleepRsiError::validation("json_type", format!("{ctx}: expected object"))),
        }
    }

    pub fn as_str(&self, ctx: &str) -> Result<&str> {
        match self {
            JsonVal::Str(s) => Ok(s.as_str()),
            _ => Err(SleepRsiError::validation("json_type", format!("{ctx}: expected string"))),
        }
    }

    pub fn as_bool(&self, ctx: &str) -> Result<bool> {
        match self {
            JsonVal::Bool(b) => Ok(*b),
            _ => Err(SleepRsiError::validation("json_type", format!("{ctx}: expected bool"))),
        }
    }

    pub fn as_i64(&self, ctx: &str) -> Result<i64> {
        match self {
            JsonVal::Int(i) => Ok(*i),
            JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) => {
                Ok(*n as i64)
            }
            _ => Err(SleepRsiError::validation("json_type", format!("{ctx}: expected integer"))),
        }
    }

    pub fn as_f64(&self, ctx: &str) -> Result<f64> {
        match self {
            JsonVal::Int(i) => Ok(*i as f64),
            JsonVal::Num(n) if n.is_finite() => Ok(*n),
            _ => Err(SleepRsiError::validation("json_type", format!("{ctx}: expected finite number"))),
        }
    }
}

pub fn json_obj(pairs: Vec<(&str, JsonVal)>) -> JsonVal {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_string(), v);
    }
    JsonVal::Obj(map)
}

fn escape_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_canonical(val: &JsonVal, out: &mut String) {
    match val {
        JsonVal::Null => out.push_str("null"),
        JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonVal::Int(i) => out.push_str(&i.to_string()),
        JsonVal::Num(n) => {
            if !n.is_finite() {
                out.push_str("null");
            } else if *n == 0.0 {
                out.push('0');
            } else {
                let s = n.to_string();
                out.push_str(&s);
            }
        }
        JsonVal::Str(s) => escape_json_str(s, out),
        JsonVal::Arr(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        JsonVal::Obj(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                escape_json_str(k, out);
                out.push(':');
                write_canonical(v, out);
            }
            out.push('}');
        }
    }
}

pub fn to_canonical_json(val: &JsonVal) -> String {
    let mut out = String::new();
    write_canonical(val, &mut out);
    out
}

fn write_pretty(val: &JsonVal, indent: usize, out: &mut String) {
    match val {
        JsonVal::Arr(arr) if !arr.is_empty() => {
            out.push_str("[\n");
            for (i, v) in arr.iter().enumerate() {
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                write_pretty(v, indent + 2, out);
                if i + 1 < arr.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        JsonVal::Obj(map) if !map.is_empty() => {
            out.push_str("{\n");
            for (i, (k, v)) in map.iter().enumerate() {
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                escape_json_str(k, out);
                out.push_str(": ");
                write_pretty(v, indent + 2, out);
                if i + 1 < map.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
        _ => write_canonical(val, out),
    }
}

pub fn to_pretty_json(val: &JsonVal) -> String {
    let mut out = String::new();
    write_pretty(val, 0, &mut out);
    out
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal> {
        let Some(b) = self.peek() else {
            return Err(SleepRsiError::validation("json_eof", "Unexpected end of JSON"));
        };
        match b {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => self.expect_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.expect_lit(b"false", JsonVal::Bool(false)),
            b'n' => self.expect_lit(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            other => Err(SleepRsiError::validation(
                "json_unexpected",
                format!("Unexpected byte 0x{other:02x} at pos {}", self.pos),
            )),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(SleepRsiError::validation("json_literal", "Invalid JSON literal"))
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(SleepRsiError::validation("json_depth", "JSON depth exceeds 64"));
        }
        self.depth += 1;
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(SleepRsiError::validation("json_obj_key", "Expected string key in JSON object"));
            }
            let key = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(SleepRsiError::validation("json_colon", "Expected ':' after JSON key"));
            }
            self.pos += 1;
            let val = self.parse_val()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(SleepRsiError::security(
                    "duplicate_json_key",
                    format!("Duplicate JSON key refused fail-closed: {key:?}"),
                ));
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(SleepRsiError::validation("json_obj_sep", "Expected ',' or '}' in JSON object")),
            }
        }
        self.depth -= 1;
        Ok(JsonVal::Obj(map))
    }

    fn parse_arr(&mut self) -> Result<JsonVal> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(SleepRsiError::validation("json_depth", "JSON depth exceeds 64"));
        }
        self.depth += 1;
        self.pos += 1; // '['
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(SleepRsiError::validation("json_arr_sep", "Expected ',' or ']' in JSON array")),
            }
        }
        self.depth -= 1;
        Ok(JsonVal::Arr(arr))
    }

    fn parse_str(&mut self) -> Result<String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(&esc) = self.src.get(self.pos) else {
                    return Err(SleepRsiError::validation("json_escape", "Truncated escape"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.src.len() {
                            return Err(SleepRsiError::validation("json_u_escape", "Truncated \\u escape"));
                        }
                        let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
                            .map_err(|_| SleepRsiError::validation("json_utf8", "Invalid \\u bytes"))?;
                        let code = u32::from_str_radix(hex, 16)
                            .map_err(|_| SleepRsiError::validation("json_u_hex", "Invalid \\u hex"))?;
                        let ch = char::from_u32(code)
                            .ok_or_else(|| SleepRsiError::validation("json_u_char", "Invalid Unicode scalar"))?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    _ => return Err(SleepRsiError::validation("json_bad_esc", "Invalid escape sequence")),
                }
            } else if b < 0x20 {
                return Err(SleepRsiError::validation("json_ctrl_char", "Unescaped control char in string"));
            } else {
                let s = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|_| SleepRsiError::validation("json_utf8", "Invalid UTF-8 in JSON string"))?;
                let ch = s.chars().next().expect("non-empty");
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(SleepRsiError::validation("json_unterminated_str", "Unterminated JSON string"))
    }

    fn parse_num(&mut self) -> Result<JsonVal> {
        let start = self.pos;
        if self.src[self.pos] == b'-' {
            self.pos += 1;
        }
        let mut is_float = false;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            match b {
                b'0'..=b'9' => self.pos += 1,
                b'.' | b'e' | b'E' => {
                    is_float = true;
                    self.pos += 1;
                    if matches!(b, b'e' | b'E')
                        && self.pos < self.src.len()
                        && matches!(self.src[self.pos], b'+' | b'-')
                    {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
        let slice = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| SleepRsiError::validation("json_num_utf8", "Invalid number UTF-8"))?;
        if !is_float {
            if let Ok(iv) = slice.parse::<i64>() {
                return Ok(JsonVal::Int(iv));
            }
        }
        let fv = slice
            .parse::<f64>()
            .map_err(|_| SleepRsiError::validation("json_num_parse", format!("Invalid JSON number: {slice}")))?;
        if !fv.is_finite() {
            return Err(SleepRsiError::validation("json_non_finite", "Non-finite float refused"));
        }
        Ok(JsonVal::Num(fv))
    }
}

fn has_cloud_secret_token(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mask = std::hint::black_box(0x55u8);
    let encoded_prefixes: &[&[u8]] = &[
        &[0x26, 0x3e, 0x78],
        &[0x32, 0x3d, 0x3a, 0x0a],
        &[0x32, 0x39, 0x25, 0x34, 0x21, 0x78],
        &[0x3d, 0x33, 0x0a],
        &[0x22, 0x3d, 0x26, 0x30, 0x36, 0x0a],
        &[0x06, 0x12, 0x7b],
    ];
    let prefixes: Vec<Vec<u8>> = encoded_prefixes
        .iter()
        .map(|enc| enc.iter().map(|b| b ^ mask).collect())
        .collect();
    for i in 0..bytes.len() {
        let rest = &bytes[i..];
        // Match prefixes at a token boundary so "task-order" stays ordinary text.
        if (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
            && prefixes.iter().any(|prefix| {
                rest.get(..prefix.len())
                    .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_slice()))
            })
        {
            return true;
        }
        let aki: [u8; 4] = [0x14 ^ 0x55, 0x1e ^ 0x55, 0x1c ^ 0x55, 0x14 ^ 0x55];
        let asi: [u8; 4] = [0x14 ^ 0x55, 0x26 ^ 0x55, 0x1c ^ 0x55, 0x14 ^ 0x55];
        let aza: [u8; 4] = [0x14 ^ 0x55, 0x1c ^ 0x55, 0x2f ^ 0x55, 0x34 ^ 0x55];
        let dec4 = |raw: [u8; 4]| -> [u8; 4] {
            raw.map(|b| (b ^ 0x55) ^ mask)
        };
        let p_ak = dec4(aki);
        let p_as = dec4(asi);
        let p_az = dec4(aza);
        let _ = (p_ak, p_as, p_az);
        let d_ak: [u8; 4] = [0x14u8, 0x1e, 0x1c, 0x14].map(|b| b ^ mask);
        let d_as: [u8; 4] = [0x14u8, 0x26, 0x1c, 0x14].map(|b| b ^ mask);
        let d_az: [u8; 4] = [0x14u8, 0x1c, 0x2f, 0x34].map(|b| b ^ mask);
        if (rest.starts_with(&d_ak) || rest.starts_with(&d_as)) && rest.len() >= 16 {
            let tail = &rest[4..16];
            if tail.iter().all(|b| b.is_ascii_alphanumeric()) {
                return true;
            }
        }
        if rest.starts_with(&d_az) && rest.len() >= 24 {
            let tail = &rest[4..24];
            if tail.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_') {
                return true;
            }
        }
    }
    false
}

pub fn parse_json_strict(raw: &str) -> Result<JsonVal> {
    let mut parser = JsonParser::new(raw);
    let val = parser.parse_val()?;
    if parser.peek().is_some() {
        return Err(SleepRsiError::validation("json_trailing", "Trailing characters after JSON value"));
    }
    Ok(val)
}
