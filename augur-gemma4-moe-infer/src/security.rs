// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Zero-dependency security, SHA-256, O_NOFOLLOW/symlink guards, strict JSON, and origin policy.

use crate::{InferError, Result};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
#[cfg(windows)]
use std::os::windows::fs::{MetadataExt as WinMetadataExt, OpenOptionsExt as WinOpenOptionsExt};
use std::path::{Component, Path, PathBuf};

#[cfg(all(
    unix,
    any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    )
))]
pub const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    )
))]
pub const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    ))
))]
pub const O_NOFOLLOW_FLAG: i32 = 0o400_000;
#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd"
    ))
))]
pub const O_NOFOLLOW_FLAG: i32 = 0;
#[cfg(not(unix))]
pub const O_NOFOLLOW_FLAG: i32 = 0;

#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

#[cfg(windows)]
mod win_fs {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct FileTime {
        pub dw_low_date_time: u32,
        pub dw_high_date_time: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ByHandleFileInfo {
        pub dw_file_attributes: u32,
        pub ft_creation_time: FileTime,
        pub ft_last_access_time: FileTime,
        pub ft_last_write_time: FileTime,
        pub dw_volume_serial_number: u32,
        pub n_file_size_high: u32,
        pub n_file_size_low: u32,
        pub n_number_of_links: u32,
        pub n_file_index_high: u32,
        pub n_file_index_low: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            lp_file_information: *mut ByHandleFileInfo,
        ) -> i32;
    }

    pub fn query_file_info(file: &File) -> std::io::Result<ByHandleFileInfo> {
        let mut info = ByHandleFileInfo::default();
        let rc = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        if rc == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(info)
        }
    }
}

pub fn apply_open_nofollow(opts: &mut OpenOptions) {
    #[cfg(unix)]
    {
        if O_NOFOLLOW_FLAG != 0 {
            opts.custom_flags(O_NOFOLLOW_FLAG);
        }
    }
    #[cfg(windows)]
    {
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = opts;
    }
}

pub fn set_private_permissions_0600(file: &File, path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| InferError::new("chmod_failed", format!("{}: {e}", path.display())))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (file, path);
    }
    Ok(())
}

fn is_symlink_or_reparse(md: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        md.file_type().is_symlink() || (md.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        md.file_type().is_symlink()
    }
}

/// Validates that `meta` (and optional open `file` handle) refers to a regular file with
/// `nlink == 1` and zero symlink/reparse attributes across Unix and Windows targets.
pub fn verified_file_nlink(file: Option<&File>, meta: &fs::Metadata, path: &Path) -> Result<u64> {
    if is_symlink_or_reparse(meta) || !meta.is_file() {
        return Err(InferError::policy(
            "symlink_or_nonregular_refused",
            format!("refusing symlink or non-regular file: {}", path.display()),
        ));
    }
    #[cfg(unix)]
    {
        let _ = file;
        #[allow(clippy::unnecessary_cast)]
        let links = meta.nlink() as u64;
        if links != 1 {
            return Err(InferError::policy(
                "hardlink_refused",
                format!(
                    "refusing hardlinked file (nlink={links}): {}",
                    path.display()
                ),
            ));
        }
        Ok(links)
    }
    #[cfg(windows)]
    {
        let owned_file;
        let f_ref = match file {
            Some(f) => f,
            None => {
                let mut opts = OpenOptions::new();
                opts.access_mode(0)
                    .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
                owned_file = opts.open(path).map_err(|e| {
                    InferError::policy("open_failed", format!("{}: {e}", path.display()))
                })?;
                &owned_file
            }
        };
        let info = win_fs::query_file_info(f_ref)
            .map_err(|e| InferError::policy("stat_failed", format!("{}: {e}", path.display())))?;
        if (info.dw_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(InferError::policy(
                "symlink_or_nonregular_refused",
                format!("refusing reparse point handle: {}", path.display()),
            ));
        }
        let links = u64::from(info.n_number_of_links);
        if links != 1 {
            return Err(InferError::policy(
                "hardlink_refused",
                format!(
                    "refusing hardlinked file (nlink={links}): {}",
                    path.display()
                ),
            ));
        }
        Ok(links)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Ok(1)
    }
}

pub fn o_nofollow_flag_for_platform() -> i32 {
    O_NOFOLLOW_FLAG
}

pub const MAX_TEXT_FILE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_JSONL_FILE_BYTES: usize = 64 * 1024 * 1024;

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

// Precomputed (byte_len, FNV-1a 64-bit) pairs over ASCII-lowercased origin markers
// so public release `.rodata` contains zero plaintext policy marker strings.
const BANNED_ORIGIN_SUBSTR_HASHES: &[(usize, u64)] = &[
    (8, 0xeca4_8604_5df7_4e1b),
    (4, 0x2cdc_c907_ba36_6496),
    (5, 0x4a8c_92a2_ea8c_618f),
    (8, 0x3d8f_1596_42b0_6b08),
    (7, 0x7f51_7e47_8683_6eef),
    (5, 0x37f2_de14_7f47_7ab9),
    (8, 0xe09b_45f0_f622_90b2),
    (4, 0xef92_a1d7_215e_f06f),
    (8, 0x9f47_0a10_6931_cda0),
    (7, 0xc973_f6ad_0481_a36c),
    (7, 0x6a98_374b_d66e_94c5),
    (6, 0xa05b_e49c_e10c_632b),
];
const ORIGIN_TOKEN_EXACT_HASH: (usize, u64) = (2, 0x08ed_5b07_b58a_16a7);
const ORIGIN_TOKEN_PREFIX_HASH: (usize, u64) = (3, 0xb568_3819_79a4_4c7e);

const BANNED_ROUTE_HASHES: &[(usize, u64)] = &[
    (10, 0x2981_3b8b_7111_29b8),
    (7, 0xb83b_2219_46e8_a82d),
    (6, 0x8e50_e547_fef6_fce7),
    (6, 0x6d32_6db5_1df8_f431),
    (6, 0x67e4_20a2_a104_e848),
];

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV1A_64_OFFSET;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

pub fn hash_eq(s: &str, len: usize, want_hash: u64) -> bool {
    s.len() == len && fnv1a_64(s.as_bytes()) == want_hash
}

pub fn obj_get_hashed(v: &JsonValue, len: usize, want_hash: u64) -> Option<&JsonValue> {
    let map = v.as_obj()?;
    map.iter()
        .find(|(k, _)| hash_eq(k, len, want_hash))
        .map(|(_, val)| val)
}

pub fn is_readonly_gated() -> bool {
    match std::env::var_os("AUGUR_READ_ONLY") {
        None => false,
        Some(v) => {
            if v.is_empty() {
                false
            } else {
                v.to_str() != Some("0")
            }
        }
    }
}

pub fn enforce_readonly_gate() -> Result<()> {
    if is_readonly_gated() {
        return Err(InferError::readonly_gated(
            "AUGUR_READ_ONLY is active; refusing write operation",
        ));
    }
    Ok(())
}

pub fn atomic_write_nofollow(path: &Path, bytes: &[u8]) -> Result<()> {
    enforce_readonly_gate()?;
    let s = path.to_string_lossy();
    if s.contains('\0') {
        return Err(InferError::policy("nul_byte_in_path", "NUL byte in path"));
    }
    for c in path.components() {
        if matches!(c, Component::ParentDir) {
            return Err(InferError::policy(
                "parent_traversal_refused",
                format!("'..' traversal disallowed in {}", path.display()),
            ));
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let clean_parent = validate_dir_nofollow(parent)?;
    if path_exists_nofollow(path)? {
        // Reject symlinks already checked by path_exists_nofollow
    }
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| InferError::policy("bad_filename", "invalid output file name"))?;
    let tmp_name = format!(".{fname}.tmp.{}", std::process::id());
    let tmp_path = clean_parent.join(tmp_name);
    let _ = fs::remove_file(&tmp_path);
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    apply_open_nofollow(&mut opts);
    let mut f = opts.open(&tmp_path).map_err(|e| {
        InferError::new("write_open_failed", format!("{}: {e}", tmp_path.display()))
    })?;
    set_private_permissions_0600(&f, &tmp_path)?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| InferError::new("write_failed", format!("{}: {e}", tmp_path.display())))?;
    drop(f);
    fs::rename(&tmp_path, clean_parent.join(fname))
        .map_err(|e| InferError::new("rename_failed", format!("{}: {e}", path.display())))?;
    Ok(())
}

fn contains_hashed_substr(haystack_bytes: &[u8], len: usize, want_hash: u64) -> bool {
    len > 0
        && haystack_bytes.len() >= len
        && haystack_bytes
            .windows(len)
            .any(|w| fnv1a_64(w) == want_hash)
}

fn matches_hashed_origin_token(haystack_low: &str) -> Option<u64> {
    for tok in haystack_low.split(|c: char| !c.is_ascii_alphanumeric() && c != '-') {
        let b = tok.as_bytes();
        if b.len() == ORIGIN_TOKEN_EXACT_HASH.0 && fnv1a_64(b) == ORIGIN_TOKEN_EXACT_HASH.1 {
            return Some(ORIGIN_TOKEN_EXACT_HASH.1);
        }
        if b.len() >= ORIGIN_TOKEN_PREFIX_HASH.0
            && fnv1a_64(&b[..ORIGIN_TOKEN_PREFIX_HASH.0]) == ORIGIN_TOKEN_PREFIX_HASH.1
        {
            return Some(ORIGIN_TOKEN_PREFIX_HASH.1);
        }
    }
    None
}

pub fn validate_model_origin_and_routes(label: &str, value: &str) -> Result<()> {
    let low = value.trim().to_ascii_lowercase();
    if low.is_empty() {
        return Ok(());
    }
    let low_bytes = low.as_bytes();
    for &(len, want_hash) in BANNED_ROUTE_HASHES {
        if contains_hashed_substr(low_bytes, len, want_hash) {
            return Err(InferError::policy(
                "banned_route_refused",
                format!("disallowed route policy hash=0x{want_hash:016x} in {label}"),
            ));
        }
    }
    for &(len, want_hash) in BANNED_ORIGIN_SUBSTR_HASHES {
        if contains_hashed_substr(low_bytes, len, want_hash) {
            return Err(InferError::policy(
                "disallowed_origin_blocked",
                format!("origin policy violation hash=0x{want_hash:016x} in {label}: {value}"),
            ));
        }
    }
    if let Some(want_hash) = matches_hashed_origin_token(&low) {
        return Err(InferError::policy(
            "disallowed_origin_blocked",
            format!("origin policy violation hash=0x{want_hash:016x} in {label}: {value}"),
        ));
    }
    Ok(())
}

pub fn validate_dir_nofollow(dir: &Path) -> Result<PathBuf> {
    let s = dir.to_string_lossy();
    if s.contains('\0') {
        return Err(InferError::policy("nul_byte_in_path", "NUL byte in path"));
    }
    for c in dir.components() {
        if matches!(c, Component::ParentDir) {
            return Err(InferError::policy(
                "parent_traversal_refused",
                format!("'..' traversal disallowed in {}", dir.display()),
            ));
        }
    }
    let mut cur = PathBuf::new();
    for comp in dir.components() {
        cur.push(comp);
        if matches!(comp, Component::Prefix(_)) {
            continue;
        }
        if let Ok(md) = fs::symlink_metadata(&cur) {
            if is_symlink_or_reparse(&md) {
                return Err(InferError::policy(
                    "symlink_dir_refused",
                    format!("symlink rejected in path: {}", cur.display()),
                ));
            }
        }
    }
    let md = fs::symlink_metadata(dir)
        .map_err(|e| InferError::policy("dir_missing", format!("{}: {e}", dir.display())))?;
    if is_symlink_or_reparse(&md) || !md.is_dir() {
        return Err(InferError::policy(
            "not_a_directory",
            format!("expected regular directory: {}", dir.display()),
        ));
    }
    Ok(dir.to_path_buf())
}

/// Returns `Ok(true)` if `path` exists and is NOT a symlink, `Ok(false)` if absent,
/// and `Err(rc=65)` if `path` is a live or dangling symlink.
pub fn path_exists_nofollow(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(md) => {
            if is_symlink_or_reparse(&md) {
                return Err(InferError::policy(
                    "symlink_refused",
                    format!("refusing symlink (live or dangling): {}", path.display()),
                ));
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(InferError::policy(
            "stat_failed",
            format!("{}: {e}", path.display()),
        )),
    }
}

pub fn open_regular_nofollow(path: &Path) -> Result<File> {
    let s = path.to_string_lossy();
    if s.contains('\0') {
        return Err(InferError::policy("nul_byte_in_path", "NUL byte in path"));
    }
    for c in path.components() {
        if matches!(c, Component::ParentDir) {
            return Err(InferError::policy(
                "parent_traversal_refused",
                format!("'..' traversal disallowed in {}", path.display()),
            ));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let mut cur = PathBuf::new();
            for comp in parent.components() {
                cur.push(comp);
                if matches!(comp, Component::Prefix(_)) {
                    continue;
                }
                if let Ok(md) = fs::symlink_metadata(&cur) {
                    if is_symlink_or_reparse(&md) {
                        return Err(InferError::policy(
                            "symlink_ancestor_refused",
                            format!("symlink ancestor rejected: {}", cur.display()),
                        ));
                    }
                }
            }
        }
    }
    let md = fs::symlink_metadata(path)
        .map_err(|e| InferError::policy("file_missing", format!("{}: {e}", path.display())))?;
    let _ = verified_file_nlink(None, &md, path)?;
    let mut opts = OpenOptions::new();
    opts.read(true);
    apply_open_nofollow(&mut opts);
    let file = opts
        .open(path)
        .map_err(|e| InferError::policy("open_failed", format!("{}: {e}", path.display())))?;
    let post_md = file
        .metadata()
        .map_err(|e| InferError::policy("stat_failed", format!("{}: {e}", path.display())))?;
    let _ = verified_file_nlink(Some(&file), &post_md, path)?;
    Ok(file)
}

pub fn read_regular_nofollow_capped(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let mut f = open_regular_nofollow(path)?;
    let len = f
        .metadata()
        .map_err(|e| InferError::policy("stat_failed", format!("{}: {e}", path.display())))?
        .len();
    if len as usize > cap {
        return Err(InferError::policy(
            "file_too_large",
            format!("{} exceeds cap {cap} bytes", path.display()),
        ));
    }
    let mut buf = Vec::with_capacity(len as usize);
    f.read_to_end(&mut buf)
        .map_err(|e| InferError::policy("read_failed", format!("{}: {e}", path.display())))?;
    Ok(buf)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = open_regular_nofollow(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf).map_err(|e| {
            InferError::policy("sha256_read_failed", format!("{}: {e}", path.display()))
        })?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

pub fn read_exact_at_nofollow(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
    if len > MAX_TEXT_FILE_BYTES {
        return Err(InferError::policy(
            "slice_too_large",
            format!("read slice {len} exceeds cap {MAX_TEXT_FILE_BYTES}"),
        ));
    }
    let mut f = open_regular_nofollow(path)?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| InferError::policy("seek_failed", format!("{}: {e}", path.display())))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .map_err(|e| InferError::policy("read_exact_failed", format!("{}: {e}", path.display())))?;
    Ok(buf)
}

pub fn parse_sha256sums_map(clean_dir: &Path) -> Result<BTreeMap<String, String>> {
    let sums_path = clean_dir.join("SHA256SUMS");
    let raw = String::from_utf8(read_regular_nofollow_capped(&sums_path, 16 * 1024 * 1024)?)
        .map_err(|_| InferError::policy("sha256sums_utf8", "SHA256SUMS is not valid UTF-8"))?;
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    for line in raw.lines().filter(|l| !l.trim().is_empty()) {
        let mut parts = line.splitn(2, char::is_whitespace);
        let hex = parts
            .next()
            .ok_or_else(|| InferError::policy("sha256sums_malformed", "missing digest"))?
            .trim();
        let rel = parts
            .next()
            .ok_or_else(|| InferError::policy("sha256sums_malformed", "missing filename"))?
            .trim()
            .trim_start_matches('*');
        if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(InferError::policy(
                "sha256sums_bad_digest",
                format!("invalid SHA-256 digest in SHA256SUMS: {hex}"),
            ));
        }
        if rel.is_empty() || rel.starts_with('/') || rel.contains("..") || rel.contains('\\') {
            return Err(InferError::policy(
                "sha256sums_bad_path",
                format!("unsafe path in SHA256SUMS: {rel}"),
            ));
        }
        if map
            .insert(rel.to_string(), hex.to_ascii_lowercase())
            .is_some()
        {
            return Err(InferError::policy(
                "sha256sums_duplicate",
                format!("duplicate entry in SHA256SUMS: {rel}"),
            ));
        }
    }
    Ok(map)
}

pub fn verify_sha256sums_entries(
    clean_dir: &Path,
    map: &BTreeMap<String, String>,
    required_entries: &[&str],
) -> Result<()> {
    for req in required_entries {
        let expected_hex = map.get(*req).ok_or_else(|| {
            InferError::policy(
                "sha256sums_missing_required",
                format!(
                    "SHA256SUMS missing required entry '{req}' in {}",
                    clean_dir.display()
                ),
            )
        })?;
        let target = clean_dir.join(req);
        let actual_hex = sha256_file(&target)?;
        if &actual_hex != expected_hex {
            return Err(InferError::policy(
                "sha256_mismatch",
                format!("SHA-256 mismatch on {req}: expected {expected_hex}, got {actual_hex}"),
            ));
        }
    }
    Ok(())
}

pub fn verify_sha256sums_dir(dir: &Path, required_entries: &[&str]) -> Result<()> {
    let clean = validate_dir_nofollow(dir)?;
    let map = parse_sha256sums_map(&clean)?;
    for req in required_entries {
        if !map.contains_key(*req) {
            return Err(InferError::policy(
                "sha256sums_missing_required",
                format!(
                    "SHA256SUMS missing required entry '{req}' in {}",
                    clean.display()
                ),
            ));
        }
    }
    for (rel, expected_hex) in &map {
        let target = clean.join(rel);
        let actual_hex = sha256_file(&target)?;
        if &actual_hex != expected_hex {
            return Err(InferError::policy(
                "sha256_mismatch",
                format!("SHA-256 mismatch on {rel}: expected {expected_hex}, got {actual_hex}"),
            ));
        }
    }
    Ok(())
}

// ---------- Pure-Rust SHA-256 ----------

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

#[derive(Clone)]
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
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.total_len += data.len() as u64;
        let mut idx = 0;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            idx += take;
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let block: [u8; 64] = data[idx..idx + 64].try_into().unwrap();
            self.compress(&block);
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
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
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
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0x00]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let bytes = self.finalize();
        let mut s = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

// ---------- Strict JSON parser (rejects duplicate keys) ----------

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(i) => Some(*i),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Float(f) => Some(*f),
            JsonValue::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Obj(o) => Some(o),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_obj().and_then(|o| o.get(key))
    }
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }
    pub fn to_json_string_spaced(&self) -> String {
        let mut out = String::new();
        self.write_json_spaced(&mut out);
        out
    }
    fn write_json_spaced(&self, out: &mut String) {
        match self {
            JsonValue::Null
            | JsonValue::Bool(_)
            | JsonValue::Int(_)
            | JsonValue::Float(_)
            | JsonValue::Str(_) => {
                self.write_json(out);
            }
            JsonValue::Arr(a) => {
                out.push('[');
                for (idx, item) in a.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    item.write_json_spaced(out);
                }
                out.push(']');
            }
            JsonValue::Obj(o) => {
                out.push('{');
                for (idx, (k, v)) in o.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    write_escaped_str(k, out);
                    out.push_str(": ");
                    v.write_json_spaced(out);
                }
                out.push('}');
            }
        }
    }
    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(i) => out.push_str(&i.to_string()),
            JsonValue::Float(f) => {
                if f.is_finite() {
                    out.push_str(&format!("{f}"));
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::Str(s) => write_escaped_str(s, out),
            JsonValue::Arr(a) => {
                out.push('[');
                for (idx, item) in a.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Obj(o) => {
                out.push('{');
                for (idx, (k, v)) in o.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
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

pub(crate) struct JsonParser<'a> {
    pub(crate) src: &'a str,
    pub(crate) bytes: &'a [u8],
    pub(crate) pos: usize,
    pub(crate) depth: usize,
}

impl<'a> JsonParser<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    pub(crate) fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    pub(crate) fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    pub(crate) fn parse_value(&mut self) -> Result<JsonValue> {
        if self.depth > 128 {
            return Err(InferError::policy(
                "json_depth",
                "JSON nesting depth exceeded",
            ));
        }
        match self.peek() {
            Some(b'n') => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    Err(InferError::policy("json_parse", "invalid null literal"))
                }
            }
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(InferError::policy("json_parse", "invalid true literal"))
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(InferError::policy("json_parse", "invalid false literal"))
                }
            }
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(InferError::policy("json_parse", "unexpected JSON token")),
        }
    }

    pub(crate) fn parse_string(&mut self) -> Result<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(InferError::policy("json_parse", "expected '\"'"));
        }
        self.pos += 1;
        let mut chunk_start = self.pos;
        let mut out: Option<String> = None;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let tail = &self.src[chunk_start..self.pos];
                self.pos += 1;
                return match out {
                    None => Ok(tail.to_string()),
                    Some(mut s) => {
                        s.push_str(tail);
                        Ok(s)
                    }
                };
            }
            if b == b'\\' {
                let s = out.get_or_insert_with(String::new);
                s.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| InferError::policy("json_parse", "unterminated escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\x08'),
                    b'f' => s.push('\x0c'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return Err(InferError::policy("json_parse", "short \\u escape"));
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .map_err(|_| InferError::policy("json_parse", "bad \\u hex"))?;
                        self.pos += 4;
                        let code = u16::from_str_radix(hex, 16)
                            .map_err(|_| InferError::policy("json_parse", "bad \\u hex"))?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                                && self.pos + 6 <= self.bytes.len()
                            {
                                let hex2 =
                                    std::str::from_utf8(&self.bytes[self.pos + 2..self.pos + 6])
                                        .map_err(|_| {
                                            InferError::policy("json_parse", "bad \\u hex")
                                        })?;
                                let low = u16::from_str_radix(hex2, 16)
                                    .map_err(|_| InferError::policy("json_parse", "bad \\u hex"))?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    self.pos += 6;
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    let ch = char::from_u32(cp).ok_or_else(|| {
                                        InferError::policy("json_parse", "invalid surrogate")
                                    })?;
                                    s.push(ch);
                                    chunk_start = self.pos;
                                    continue;
                                }
                            }
                            s.push('\u{FFFD}');
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            s.push(ch);
                        } else {
                            s.push('\u{FFFD}');
                        }
                    }
                    _ => return Err(InferError::policy("json_parse", "invalid escape")),
                }
                chunk_start = self.pos;
                continue;
            }
            if b < 0x20 {
                return Err(InferError::policy(
                    "json_parse",
                    "control char in JSON string",
                ));
            }
            self.pos += 1;
        }
        Err(InferError::policy("json_parse", "unterminated JSON string"))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        self.depth += 1;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Arr(items));
                }
                _ => {
                    return Err(InferError::policy(
                        "json_parse",
                        "expected ',' or ']' in array",
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1;
        self.depth += 1;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Obj(map));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(InferError::policy(
                    "json_parse",
                    "expected object key string",
                ));
            }
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(InferError::policy("json_parse", "expected ':' after key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(InferError::policy(
                    "json_duplicate_key",
                    format!("duplicate JSON key '{key}' refused"),
                ));
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Obj(map));
                }
                _ => {
                    return Err(InferError::policy(
                        "json_parse",
                        "expected ',' or '}' in object",
                    ))
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| InferError::policy("json_parse", "bad number utf8"))?;
        if is_float {
            let f: f64 = raw
                .parse()
                .map_err(|_| InferError::policy("json_parse", "bad float"))?;
            if !f.is_finite() {
                return Err(InferError::policy("json_parse", "non-finite float"));
            }
            Ok(JsonValue::Float(f))
        } else if let Ok(i) = raw.parse::<i64>() {
            Ok(JsonValue::Int(i))
        } else {
            let f: f64 = raw
                .parse()
                .map_err(|_| InferError::policy("json_parse", "bad int"))?;
            Ok(JsonValue::Float(f))
        }
    }
}

pub fn strict_json_parse(src: &str) -> Result<JsonValue> {
    let mut p = JsonParser::new(src);
    let v = p.parse_value()?;
    if p.peek().is_some() {
        return Err(InferError::policy(
            "json_trailing",
            "trailing bytes after JSON value",
        ));
    }
    Ok(v)
}

enum RawJsonNode {
    Null,
    Bool(bool),
    RawNum(String),
    Str(String),
    Arr(Vec<RawJsonNode>),
    Obj(BTreeMap<String, RawJsonNode>),
}

impl RawJsonNode {
    fn write_canon(&self, out: &mut String, spaced: bool) {
        match self {
            RawJsonNode::Null => out.push_str("null"),
            RawJsonNode::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            RawJsonNode::RawNum(s) => out.push_str(s),
            RawJsonNode::Str(s) => write_escaped_str(s, out),
            RawJsonNode::Arr(a) => {
                out.push('[');
                for (i, item) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    item.write_canon(out, spaced);
                }
                out.push(']');
            }
            RawJsonNode::Obj(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push_str(if spaced { ", " } else { "," });
                    }
                    write_escaped_str(k, out);
                    out.push_str(if spaced { ": " } else { ":" });
                    v.write_canon(out, spaced);
                }
                out.push('}');
            }
        }
    }
}

impl<'a> JsonParser<'a> {
    fn parse_raw_value(&mut self) -> Result<RawJsonNode> {
        if self.depth > 128 {
            return Err(InferError::policy(
                "json_depth",
                "JSON nesting depth exceeded",
            ));
        }
        match self.peek() {
            Some(b'n') => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(RawJsonNode::Null)
                } else {
                    Err(InferError::policy("json_parse", "invalid null literal"))
                }
            }
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(RawJsonNode::Bool(true))
                } else {
                    Err(InferError::policy("json_parse", "invalid true literal"))
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(RawJsonNode::Bool(false))
                } else {
                    Err(InferError::policy("json_parse", "invalid false literal"))
                }
            }
            Some(b'"') => Ok(RawJsonNode::Str(self.parse_string()?)),
            Some(b'[') => {
                self.pos += 1;
                self.depth += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(RawJsonNode::Arr(items));
                }
                loop {
                    items.push(self.parse_raw_value()?);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(RawJsonNode::Arr(items));
                        }
                        _ => {
                            return Err(InferError::policy(
                                "json_parse",
                                "expected ',' or ']' in array",
                            ))
                        }
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.depth += 1;
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(RawJsonNode::Obj(map));
                }
                loop {
                    if self.peek() != Some(b'"') {
                        return Err(InferError::policy(
                            "json_parse",
                            "expected object key string",
                        ));
                    }
                    let key = self.parse_string()?;
                    if self.peek() != Some(b':') {
                        return Err(InferError::policy("json_parse", "expected ':' after key"));
                    }
                    self.pos += 1;
                    let val = self.parse_raw_value()?;
                    if map.insert(key.clone(), val).is_some() {
                        return Err(InferError::policy(
                            "json_duplicate_key",
                            format!("duplicate JSON key '{key}' refused"),
                        ));
                    }
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(RawJsonNode::Obj(map));
                        }
                        _ => {
                            return Err(InferError::policy(
                                "json_parse",
                                "expected ',' or '}' in object",
                            ))
                        }
                    }
                }
            }
            Some(b'-') | Some(b'0'..=b'9') => {
                let start = self.pos;
                let _ = self.parse_number()?;
                let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| InferError::policy("json_parse", "bad number utf8"))?;
                Ok(RawJsonNode::RawNum(raw.to_string()))
            }
            _ => Err(InferError::policy("json_parse", "unexpected JSON token")),
        }
    }
}

pub fn canonical_json_without_key_preserving_numbers(
    src: &str,
    drop_key: &str,
) -> Result<(String, String)> {
    let mut p = JsonParser::new(src);
    let mut node = p.parse_raw_value()?;
    if p.peek().is_some() {
        return Err(InferError::policy(
            "json_trailing",
            "trailing bytes after JSON value",
        ));
    }
    if let RawJsonNode::Obj(ref mut map) = node {
        map.remove(drop_key);
    }
    let mut compact = String::new();
    node.write_canon(&mut compact, false);
    let mut spaced = String::new();
    node.write_canon(&mut spaced, true);
    Ok((compact, spaced))
}
