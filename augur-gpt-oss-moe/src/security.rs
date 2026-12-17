// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Zero-dependency security primitives: SHA-256, O_NOFOLLOW/symlink guards,
//! strict JSON parser/emitter, `AUGUR_READ_ONLY=1` enforcement, and origin checks.

use crate::{InferError, Result, ALLOWED_GPT_OSS_MODELS};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(target_arch = "aarch64")]
pub const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(not(target_arch = "aarch64"))]
pub const O_NOFOLLOW_FLAG: i32 = 0o400_000;

pub const MAX_TEXT_FILE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_JSONL_FILE_BYTES: usize = 64 * 1024 * 1024;

const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01B3;

// Precomputed FNV-1a-64 (len, hash) pairs for policy enforcement with zero plaintext .rodata strings.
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
const YI_TOKEN_EXACT_HASH: u64 = 0x08ed_5b07_b58a_16a7;
const YI_TOKEN_PREFIX_HASH: u64 = 0xb568_3819_79a4_4c7e;

const BANNED_ROUTE_HASHES: &[(usize, u64)] = &[
    (10, 0x2981_3b8b_7111_29b8),
    (7, 0xb83b_2219_46e8_a82d),
    (6, 0x8e50_e547_fef6_fce7),
    (6, 0x6d32_6db5_1df8_f431),
    (6, 0x67e4_20a2_a104_e848),
];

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

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn contains_hashed_substr(hay_bytes: &[u8], targets: &[(usize, u64)]) -> bool {
    for &(len, expected) in targets {
        if hay_bytes.len() < len {
            continue;
        }
        if hay_bytes.windows(len).any(|w| fnv1a64(w) == expected) {
            return true;
        }
    }
    false
}

fn contains_banned_origin(haystack_low: &str) -> bool {
    let hay_bytes = haystack_low.as_bytes();
    if contains_hashed_substr(hay_bytes, BANNED_ORIGIN_SUBSTR_HASHES) {
        return true;
    }
    haystack_low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .any(|tok| {
            let b = tok.as_bytes();
            (b.len() == 2 && fnv1a64(b) == YI_TOKEN_EXACT_HASH)
                || (b.len() >= 3 && fnv1a64(&b[..3]) == YI_TOKEN_PREFIX_HASH)
        })
}

pub fn validate_model_origin_and_routes(label: &str, value: &str) -> Result<()> {
    let low = value.trim().to_ascii_lowercase();
    if low.is_empty() {
        return Ok(());
    }
    if contains_hashed_substr(low.as_bytes(), BANNED_ROUTE_HASHES) {
        return Err(InferError::policy(
            "banned_route_refused",
            format!("disallowed route in {label}"),
        ));
    }
    if contains_banned_origin(&low) {
        return Err(InferError::policy(
            "disallowed_origin_blocked",
            format!("disallowed origin policy violation in {label}: {value}"),
        ));
    }
    Ok(())
}

/// Strictly enforces the model allowlist for `gpt-oss` bundles.
pub fn validate_gpt_oss_origin(model_id: &str, license: Option<&str>) -> Result<()> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(InferError::policy(
            "missing_model_id",
            "manifest missing required model_id",
        ));
    }
    validate_model_origin_and_routes("model_id", trimmed)?;
    let low = trimmed.to_ascii_lowercase();
    if !ALLOWED_GPT_OSS_MODELS.iter().any(|allowed| *allowed == low) {
        return Err(InferError::policy(
            "origin_not_allowlisted",
            format!(
                "refusing non-allowlisted model '{trimmed}' (allowed: {})",
                ALLOWED_GPT_OSS_MODELS.join(", ")
            ),
        ));
    }
    if let Some(lic) = license {
        validate_model_origin_and_routes("license", lic)?;
        let lic_low = lic.trim().to_ascii_lowercase();
        if lic_low != "apache-2.0" {
            return Err(InferError::policy(
                "license_not_apache2",
                format!("refusing non-Apache-2.0 license '{lic}' for {trimmed}"),
            ));
        }
    }
    Ok(())
}

fn check_path_no_symlinks_prefix(p: &Path, code: &'static str) -> Result<()> {
    let s = p.to_string_lossy();
    if s.contains('\0') {
        return Err(InferError::policy("nul_byte_in_path", "NUL byte in path"));
    }
    let mut cur = PathBuf::new();
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(InferError::policy(
                "parent_traversal_refused",
                format!("'..' traversal disallowed in {}", p.display()),
            ));
        }
        cur.push(comp);
        if let Ok(md) = fs::symlink_metadata(&cur) {
            if md.file_type().is_symlink() {
                return Err(InferError::policy(
                    code,
                    format!("symlink rejected in path: {}", cur.display()),
                ));
            }
        }
    }
    Ok(())
}

/// Validates relative paths against a symlinked `PWD` before resolving via `current_dir()`.
pub fn resolve_nofollow_path(path: &Path) -> Result<PathBuf> {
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
    if path.is_relative() {
        if let Some(pwd) = std::env::var_os("PWD") {
            let pwd_p = Path::new(&pwd);
            if pwd_p.is_absolute() {
                check_path_no_symlinks_prefix(pwd_p, "symlink_pwd_refused")?;
            }
        }
        let cwd = std::env::current_dir()
            .map_err(|e| InferError::policy("invalid_cwd", format!("current_dir failed: {e}")))?;
        check_path_no_symlinks_prefix(&cwd, "symlink_cwd_refused")?;
        Ok(cwd.join(path))
    } else {
        Ok(path.to_path_buf())
    }
}

pub fn validate_dir_nofollow(dir: &Path) -> Result<PathBuf> {
    let resolved = resolve_nofollow_path(dir)?;
    check_path_no_symlinks_prefix(&resolved, "symlink_dir_refused")?;
    let md = fs::symlink_metadata(&resolved)
        .map_err(|e| InferError::policy("dir_missing", format!("{}: {e}", resolved.display())))?;
    if md.file_type().is_symlink() || !md.is_dir() {
        return Err(InferError::policy(
            "not_a_directory",
            format!("expected regular directory: {}", resolved.display()),
        ));
    }
    Ok(resolved)
}

pub fn path_exists_nofollow(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(md) => {
            if md.file_type().is_symlink() {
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
    let resolved = resolve_nofollow_path(path)?;
    if let Some(parent) = resolved.parent() {
        if !parent.as_os_str().is_empty() {
            check_path_no_symlinks_prefix(parent, "symlink_ancestor_refused")?;
        }
    }
    let md = fs::symlink_metadata(&resolved)
        .map_err(|e| InferError::policy("file_missing", format!("{}: {e}", resolved.display())))?;
    if md.file_type().is_symlink() || !md.is_file() {
        return Err(InferError::policy(
            "symlink_or_nonregular_refused",
            format!(
                "refusing symlink or non-regular file: {}",
                resolved.display()
            ),
        ));
    }
    if md.nlink() != 1 {
        return Err(InferError::policy(
            "hardlink_refused",
            format!(
                "refusing hardlinked file (nlink={}): {}",
                md.nlink(),
                resolved.display()
            ),
        ));
    }
    OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&resolved)
        .map_err(|e| InferError::policy("open_failed", format!("{}: {e}", resolved.display())))
}

struct AtomicTempGuard {
    path: Option<PathBuf>,
}

impl Drop for AtomicTempGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn atomic_write_nofollow(path: &Path, bytes: &[u8]) -> Result<()> {
    enforce_readonly_gate()?;
    let resolved = resolve_nofollow_path(path)?;
    let parent = resolved
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let clean_parent = validate_dir_nofollow(parent)?;
    let _ = path_exists_nofollow(&resolved)?;
    let fname = resolved
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| InferError::policy("bad_filename", "invalid output file name"))?;

    let pid = std::process::id();
    let (mut f, tmp_path) = {
        let mut opened = None;
        let mut last_err = None;
        for _ in 0..64u32 {
            let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_name = format!(".{fname}.tmp.{pid}.{seq}");
            let candidate = clean_parent.join(tmp_name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .custom_flags(O_NOFOLLOW_FLAG)
                .open(&candidate)
            {
                Ok(file) => {
                    opened = Some((file, candidate));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    last_err = Some(InferError::new(
                        "write_open_failed",
                        format!("{}: {e}", candidate.display()),
                    ));
                    break;
                }
            }
        }
        match opened {
            Some(pair) => pair,
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    InferError::new("write_open_failed", "exhausted atomic temp file names")
                }));
            }
        }
    };
    let mut guard = AtomicTempGuard {
        path: Some(tmp_path.clone()),
    };
    f.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|e| InferError::new("chmod_failed", format!("{}: {e}", tmp_path.display())))?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| InferError::new("write_failed", format!("{}: {e}", tmp_path.display())))?;
    drop(f);
    fs::rename(&tmp_path, clean_parent.join(fname))
        .map_err(|e| InferError::new("rename_failed", format!("{}: {e}", resolved.display())))?;
    guard.path = None;
    Ok(())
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
            format!("{}: {len} bytes exceeds cap {cap}", path.display()),
        ));
    }
    let mut buf = Vec::with_capacity(len as usize);
    std::io::Read::by_ref(&mut f)
        .take((cap as u64) + 1)
        .read_to_end(&mut buf)
        .map_err(|e| InferError::policy("read_failed", format!("{}: {e}", path.display())))?;
    if buf.len() > cap {
        return Err(InferError::policy(
            "file_too_large",
            format!("{}: read exceeded cap {cap}", path.display()),
        ));
    }
    Ok(buf)
}

pub fn read_exact_at_nofollow(path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
    if len > MAX_TEXT_FILE_BYTES {
        return Err(InferError::policy(
            "slice_too_large",
            "read slice exceeds limit",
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

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = open_regular_nofollow(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| InferError::policy("read_failed", format!("{}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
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

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, w_slot) in w[..16].iter_mut().enumerate() {
            let j = i * 4;
            *w_slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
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
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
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
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[idx..idx + 64]);
            Self::compress(&mut self.state, &block);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let len_bits = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&len_bits.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            for byte in word.to_be_bytes() {
                out.push_str(&format!("{byte:02x}"));
            }
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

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

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        if self.depth > 64 {
            return Err(InferError::policy(
                "json_depth",
                "JSON nesting exceeds limit",
            ));
        }
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(InferError::policy("json_eof", "unexpected EOF in JSON"));
        }
        match self.bytes[self.pos] {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonValue::Null)
                } else {
                    Err(InferError::policy(
                        "json_bad_literal",
                        "invalid null literal",
                    ))
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(InferError::policy(
                        "json_bad_literal",
                        "invalid true literal",
                    ))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(InferError::policy(
                        "json_bad_literal",
                        "invalid false literal",
                    ))
                }
            }
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b'[' => {
                self.pos += 1;
                self.depth += 1;
                let mut arr = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Arr(arr));
                }
                loop {
                    arr.push(self.parse_value()?);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(JsonValue::Arr(arr));
                        }
                        _ => {
                            return Err(InferError::policy(
                                "json_bad_array",
                                "expected ',' or ']'",
                            ));
                        }
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.depth += 1;
                let mut map = BTreeMap::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Obj(map));
                }
                loop {
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b'"') {
                        return Err(InferError::policy("json_bad_key", "expected string key"));
                    }
                    let k = self.parse_string()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err(InferError::policy(
                            "json_bad_colon",
                            "expected ':' after key",
                        ));
                    }
                    self.pos += 1;
                    let v = self.parse_value()?;
                    if map.insert(k.clone(), v).is_some() {
                        return Err(InferError::policy(
                            "json_duplicate_key",
                            format!("duplicate JSON key '{k}' rejected"),
                        ));
                    }
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(JsonValue::Obj(map));
                        }
                        _ => {
                            return Err(InferError::policy(
                                "json_bad_object",
                                "expected ',' or '}'",
                            ));
                        }
                    }
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(InferError::policy(
                "json_unexpected_byte",
                format!("unexpected byte 0x{other:02x} in JSON"),
            )),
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
            if b < 0x20 {
                return Err(InferError::policy(
                    "json_unescaped_ctrl",
                    "unescaped control character in JSON string",
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| InferError::policy("json_bad_escape", "unterminated escape"))?;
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
                        let cp = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(InferError::policy(
                                    "json_lone_surrogate",
                                    "unpaired high surrogate in JSON string",
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(InferError::policy(
                                    "json_bad_surrogate",
                                    "invalid low surrogate in JSON string",
                                ));
                            }
                            let combined =
                                0x10000 + (((cp as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                InferError::policy("json_bad_cp", "invalid unicode scalar")
                            })?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&cp) {
                            return Err(InferError::policy(
                                "json_lone_surrogate",
                                "lone low surrogate in JSON string",
                            ));
                        } else {
                            let ch = char::from_u32(cp as u32).ok_or_else(|| {
                                InferError::policy("json_bad_cp", "invalid unicode scalar")
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(InferError::policy(
                            "json_bad_escape",
                            "invalid string escape",
                        ));
                    }
                }
            } else if b < 0x80 {
                // O(1) contiguous ASCII span scan (avoids O(N^2) suffix UTF-8 validation on large JSON).
                let start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if nb < 0x20 || nb == b'"' || nb == b'\\' || nb >= 0x80 {
                        break;
                    }
                    self.pos += 1;
                }
                let ascii = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| InferError::policy("json_utf8", "invalid UTF-8 in JSON string"))?;
                out.push_str(ascii);
            } else {
                // Decode at most 4 bytes for any UTF-8 multibyte scalar (O(1) bounded work per char).
                let end = (self.pos + 4).min(self.bytes.len());
                let ch = match std::str::from_utf8(&self.bytes[self.pos..end]) {
                    Ok(s) => s.chars().next(),
                    Err(e) if e.valid_up_to() > 0 => {
                        std::str::from_utf8(&self.bytes[self.pos..self.pos + e.valid_up_to()])
                            .ok()
                            .and_then(|s| s.chars().next())
                    }
                    Err(_) => None,
                }
                .ok_or_else(|| InferError::policy("json_utf8", "invalid UTF-8 in JSON string"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(InferError::policy(
            "json_unterminated_str",
            "unterminated JSON string",
        ))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| InferError::policy("json_bad_u_escape", "short \\u escape"))?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| InferError::policy("json_bad_u_escape", "non-UTF8 \\u escape"))?;
        self.pos += 4;
        u16::from_str_radix(s, 16)
            .map_err(|_| InferError::policy("json_bad_u_escape", "non-hex \\u escape"))
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return Err(InferError::policy(
                        "json_leading_zero",
                        "invalid leading zero",
                    ));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(InferError::policy("json_bad_number", "expected digit")),
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(InferError::policy(
                    "json_bad_number",
                    "expected fraction digit",
                ));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(InferError::policy(
                    "json_bad_number",
                    "expected exponent digit",
                ));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| InferError::policy("json_bad_number", "invalid number encoding"))?;
        if !is_float {
            if let Ok(iv) = s.parse::<i64>() {
                return Ok(JsonValue::Int(iv));
            }
        }
        let fv = s
            .parse::<f64>()
            .map_err(|_| InferError::policy("json_bad_number", "invalid float literal"))?;
        if !fv.is_finite() {
            return Err(InferError::policy(
                "json_nonfinite",
                "non-finite JSON number",
            ));
        }
        Ok(JsonValue::Float(fv))
    }
}

pub fn strict_json_parse(src: &str) -> Result<JsonValue> {
    let mut p = JsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(InferError::policy(
            "json_trailing_tokens",
            "trailing tokens after JSON document",
        ));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_sha256_and_strict_json() {
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(strict_json_parse(r#"{"a":1,"a":2}"#).is_err());
        assert!(strict_json_parse(r#"{"a":1} trailing"#).is_err());
        let ok = strict_json_parse(r#"{"k":"v","n":42}"#).unwrap();
        assert_eq!(ok.get("k").and_then(|v| v.as_str()), Some("v"));
        assert_eq!(ok.get("n").and_then(|v| v.as_i64()), Some(42));
    }
}
