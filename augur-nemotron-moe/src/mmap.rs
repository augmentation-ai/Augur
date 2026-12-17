// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! Zero-dependency POSIX `mmap(..., PROT_READ, MAP_SHARED)` RAII wrapper,
//! `fstat(fd)` + `CLOCK_REALTIME_COARSE` same-jiffy settle before SHA-256 + SHA256SUMS,
//! and O(1) expert mmap streamer (`peak_live_expert_mmaps == 1` by default).

use std::collections::BTreeMap;
use std::ffi::{c_long, c_void};
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr;

use crate::security::{open_regular_nofollow, read_regular_nofollow_bounded, InferError, Result};
use crate::sha256::sha256_hex;

const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
const CLOCK_REALTIME_COARSE: i32 = 5;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: c_long,
}

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

pub fn current_coarse_realtime() -> Option<(i64, i64)> {
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` points to valid writable stack memory.
    let rc = unsafe { clock_gettime(CLOCK_REALTIME_COARSE, &mut ts) };
    let nsec = ts.tv_nsec;
    if rc == 0 && (0..1_000_000_000).contains(&nsec) {
        Some((ts.tv_sec, nsec))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStatFingerprint {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
    pub ctime_sec: i64,
    pub ctime_nsec: i64,
}

fn fingerprint_from_meta(meta: &std::fs::Metadata) -> FileStatFingerprint {
    FileStatFingerprint {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.size(),
        mtime_sec: meta.mtime(),
        mtime_nsec: meta.mtime_nsec(),
        ctime_sec: meta.ctime(),
        ctime_nsec: meta.ctime_nsec(),
    }
}

pub fn stat_regular_nofollow(path: &Path) -> Result<FileStatFingerprint> {
    let file = open_regular_nofollow(path)?;
    let meta = file
        .metadata()
        .map_err(|e| InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display())))?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(InferError::policy(
            "mmap_nonregular_or_hardlink",
            format!("{}: must be regular with nlink == 1", path.display()),
        ));
    }
    Ok(fingerprint_from_meta(&meta))
}

pub struct MmapFile {
    ptr: *mut c_void,
    len: usize,
    fingerprint: FileStatFingerprint,
    settled: bool,
}

// SAFETY: `MmapFile` is read-only (`PROT_READ`) and owns its mapping until `Drop`.
unsafe impl Send for MmapFile {}
// SAFETY: Shared immutable access to `PROT_READ` memory is thread-safe.
unsafe impl Sync for MmapFile {}

impl MmapFile {
    /// Opens a regular non-symlink file (`nlink == 1`), waits for `CLOCK_REALTIME_COARSE`
    /// same-jiffy settle if modified in the current coarse jiffy, mmaps it, and re-checks `fstat`.
    pub fn open_readonly_settled(path: &Path) -> Result<Self> {
        let file = open_regular_nofollow(path)?;
        let pre_meta = file.metadata().map_err(|e| {
            InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
        })?;
        if !pre_meta.is_file() || pre_meta.nlink() != 1 {
            return Err(InferError::policy(
                "mmap_nonregular_or_hardlink",
                format!("{}: must be regular with nlink == 1", path.display()),
            ));
        }
        let mut fingerprint = fingerprint_from_meta(&pre_meta);

        // Bounded settle loop: wait until max(mtime, ctime) < CLOCK_REALTIME_COARSE
        let mut settled = false;
        let mut clock_unavailable = false;
        for _ in 0..50 {
            match current_coarse_realtime() {
                Some((sec, nsec)) => {
                    let m_ge = (fingerprint.mtime_sec, fingerprint.mtime_nsec) >= (sec, nsec);
                    let c_ge = (fingerprint.ctime_sec, fingerprint.ctime_nsec) >= (sec, nsec);
                    if !m_ge && !c_ge {
                        settled = true;
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    let settled_meta = file.metadata().map_err(|e| {
                        InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
                    })?;
                    if !settled_meta.is_file() || settled_meta.nlink() != 1 {
                        return Err(InferError::policy(
                            "mmap_nonregular_or_hardlink",
                            format!("{}: changed during settle", path.display()),
                        ));
                    }
                    let next_fp = fingerprint_from_meta(&settled_meta);
                    if next_fp != fingerprint {
                        return Err(InferError::policy(
                            "mmap_stat_race",
                            format!("{}: file metadata changed during settle", path.display()),
                        ));
                    }
                    fingerprint = next_fp;
                }
                None => {
                    clock_unavailable = true;
                    break;
                }
            }
        }
        if !settled && !clock_unavailable {
            return Err(InferError::policy(
                "mmap_clock_skew_or_unsettled",
                format!(
                    "{}: file timestamp did not settle behind coarse clock",
                    path.display()
                ),
            ));
        }

        let len = usize::try_from(fingerprint.size)
            .map_err(|_| InferError::policy("mmap_len_overflow", "file exceeds usize"))?;
        if len == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
                fingerprint,
                settled,
            });
        }

        // SAFETY: `file` is a valid open regular fd, `len > 0`, `offset == 0`.
        let mapped = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == usize::MAX as *mut c_void {
            return Err(InferError::io(
                "mmap_failed",
                format!("mmap failed on {}", path.display()),
            ));
        }

        // Post-map fstat verification
        let post_meta = file.metadata().map_err(|e| {
            // SAFETY: unmap before returning error.
            unsafe {
                let _ = munmap(mapped, len);
            }
            InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
        })?;
        let post_fp = fingerprint_from_meta(&post_meta);
        if post_fp != fingerprint || post_meta.nlink() != 1 {
            // SAFETY: unmap before returning error.
            unsafe {
                let _ = munmap(mapped, len);
            }
            return Err(InferError::policy(
                "mmap_tampered_during_open",
                format!("{} changed during mmap", path.display()),
            ));
        }

        Ok(Self {
            ptr: mapped,
            len,
            fingerprint,
            settled,
        })
    }

    pub fn is_settled(&self) -> bool {
        self.settled
    }

    pub fn as_bytes(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: `self.ptr` is a valid `PROT_READ` mapping of `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    pub fn fingerprint(&self) -> FileStatFingerprint {
        self.fingerprint
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            // SAFETY: `self.ptr` and `self.len` were returned by `mmap`.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }
}

fn validate_safe_rel_path(rel: &str) -> Result<()> {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\\') {
        return Err(InferError::policy(
            "invalid_sha256sums_path",
            format!("unsafe relative path {rel:?} in SHA256SUMS"),
        ));
    }
    let mut has_normal = false;
    for comp in Path::new(rel).components() {
        match comp {
            std::path::Component::Normal(_) => has_normal = true,
            _ => {
                return Err(InferError::policy(
                    "invalid_sha256sums_path",
                    format!("non-normal path component in {rel:?}"),
                ));
            }
        }
    }
    if !has_normal {
        return Err(InferError::policy(
            "invalid_sha256sums_path",
            format!("empty relative path {rel:?} in SHA256SUMS"),
        ));
    }
    Ok(())
}

/// Loads and verifies `SHA256SUMS` (lowercase 64-hex digests, relative regular paths).
pub fn load_sha256sums_manifest(dir: &Path) -> Result<BTreeMap<String, String>> {
    let manifest_path = dir.join("SHA256SUMS");
    let bytes = read_regular_nofollow_bounded(&manifest_path, 1024 * 1024).map_err(|e| {
        if e.exit_code == 1 {
            InferError::policy(
                "missing_sha256sums",
                format!(
                    "missing or unreadable {}: {}",
                    manifest_path.display(),
                    e.message
                ),
            )
        } else {
            e
        }
    })?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| InferError::policy("corrupt_sha256sums", "SHA256SUMS not UTF-8"))?;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (hex, rel) = trimmed
            .split_once("  ")
            .ok_or_else(|| InferError::policy("corrupt_sha256sums", "malformed SHA256SUMS line"))?;
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(InferError::policy(
                "corrupt_sha256sums",
                "invalid digest in SHA256SUMS",
            ));
        }
        validate_safe_rel_path(rel)?;
        if map.insert(rel.to_string(), hex.to_string()).is_some() {
            return Err(InferError::policy(
                "duplicate_sha256sums_entry",
                format!("duplicate entry {rel} in SHA256SUMS"),
            ));
        }
    }
    Ok(map)
}

/// O(1) mmap-streamed expert store (`peak_live_expert_mmaps == 1` by default).
/// Wipes all cached fingerprints/digests on any tamper detection (`rc=65`).
pub struct ExpertMmapRegistry {
    base_dir: PathBuf,
    expected_digests: BTreeMap<String, String>,
    verified_fingerprints: BTreeMap<String, FileStatFingerprint>,
    pub peak_live_expert_mmaps: usize,
    live_expert_mmaps: usize,
}

impl ExpertMmapRegistry {
    pub fn open(base_dir: &Path) -> Result<Self> {
        let expected_digests = load_sha256sums_manifest(base_dir)?;
        Ok(Self {
            base_dir: base_dir.to_path_buf(),
            expected_digests,
            verified_fingerprints: BTreeMap::new(),
            peak_live_expert_mmaps: 0,
            live_expert_mmaps: 0,
        })
    }

    pub fn wipe_caches(&mut self) {
        self.verified_fingerprints.clear();
    }

    pub fn verified_cache_len(&self) -> usize {
        self.verified_fingerprints.len()
    }

    pub fn has_entry(&self, rel_path: &str) -> bool {
        self.expected_digests.contains_key(rel_path)
    }

    pub fn verify_listed_regular_file(&self, rel_path: &str) -> Result<()> {
        validate_safe_rel_path(rel_path)?;
        if !self.has_entry(rel_path) {
            return Err(InferError::policy(
                "missing_expert_sha256sums",
                format!("expert {rel_path} not listed in SHA256SUMS"),
            ));
        }
        let full_path = self.base_dir.join(rel_path);
        let fp = stat_regular_nofollow(&full_path).map_err(|e| {
            if e.exit_code == 1 {
                InferError::policy(
                    "missing_pack_file",
                    format!(
                        "missing or unreadable {}: {}",
                        full_path.display(),
                        e.message
                    ),
                )
            } else {
                e
            }
        })?;
        if fp.size == 0 {
            return Err(InferError::policy(
                "empty_expert_file",
                format!("expert file {} is empty", full_path.display()),
            ));
        }
        Ok(())
    }

    /// Streams one expert shard via mmap (`live_expert_mmaps <= 1`), verifying `fstat` + settle + SHA-256.
    /// On ANY tamper/symlink/nlink!=1/digest mismatch, wipes all caches and returns `rc=65`.
    pub fn with_verified_expert<T, F>(&mut self, rel_path: &str, f: F) -> Result<T>
    where
        F: FnOnce(&[u8]) -> Result<T>,
    {
        if let Err(e) = validate_safe_rel_path(rel_path) {
            self.wipe_caches();
            return Err(e);
        }
        let expected_hex = match self.expected_digests.get(rel_path) {
            Some(h) => h.clone(),
            None => {
                self.wipe_caches();
                return Err(InferError::policy(
                    "missing_expert_sha256sums",
                    format!("expert {rel_path} not listed in SHA256SUMS"),
                ));
            }
        };

        let full_path = self.base_dir.join(rel_path);
        let mapped = match MmapFile::open_readonly_settled(&full_path) {
            Ok(m) => m,
            Err(e) => {
                self.wipe_caches();
                if e.exit_code == 1 {
                    return Err(InferError::policy(
                        "missing_pack_file",
                        format!(
                            "missing or unreadable {}: {}",
                            full_path.display(),
                            e.message
                        ),
                    ));
                }
                return Err(e);
            }
        };

        let fp = mapped.fingerprint();
        match stat_regular_nofollow(&full_path) {
            Ok(cur_fp) if cur_fp == fp => {}
            _ => {
                self.wipe_caches();
                return Err(InferError::policy(
                    "mmap_stat_race",
                    format!("{rel_path} changed before hash verification"),
                ));
            }
        }

        let can_cache = mapped.is_settled();
        let need_hash = !can_cache
            || !matches!(self.verified_fingerprints.get(rel_path), Some(prev) if *prev == fp);

        if need_hash {
            let actual_hex = sha256_hex(mapped.as_bytes());
            if actual_hex != expected_hex {
                self.wipe_caches();
                return Err(InferError::policy(
                    "expert_tamper_detected",
                    format!("SHA-256 mismatch on {rel_path}; wiped all caches"),
                ));
            }
            if can_cache {
                self.verified_fingerprints.insert(rel_path.to_string(), fp);
            }
        }

        self.live_expert_mmaps += 1;
        if self.live_expert_mmaps > self.peak_live_expert_mmaps {
            self.peak_live_expert_mmaps = self.live_expert_mmaps;
        }
        let res = f(mapped.as_bytes());
        self.live_expert_mmaps -= 1;
        drop(mapped);

        // Post-use stat check
        match stat_regular_nofollow(&full_path) {
            Ok(post_fp) if post_fp == fp => {
                if res.is_err() {
                    self.wipe_caches();
                }
                res
            }
            _ => {
                self.wipe_caches();
                Err(InferError::policy(
                    "expert_tamper_post_use",
                    format!("{rel_path} modified during use; wiped all caches"),
                ))
            }
        }
    }
}
