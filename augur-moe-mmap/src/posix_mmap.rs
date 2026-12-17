// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Zero-copy POSIX `mmap` + `madvise` wrapper enforced with `O_RDONLY | O_NOFOLLOW`,
//! `nlink == 1`, ancestor symlink refusal, Android Bionic vs glibc `_SC_PAGESIZE`,
//! page-aligned span math, and strict `AUGUR_READ_ONLY` + atomic 0600 write rails.

use crate::{MoeMmapError, Result, Sha256};
use std::ffi::{c_void, OsStr};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Component, Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;

#[cfg(target_os = "android")]
pub const SC_PAGE_SIZE: i32 = 39; // Android Bionic _SC_PAGESIZE (0x0027)
#[cfg(not(target_os = "android"))]
pub const SC_PAGE_SIZE: i32 = 30; // GNU glibc _SC_PAGESIZE (0x001e)

#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0o400_000;

const MAP_FAILED: *mut c_void = !0usize as *mut c_void;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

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
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn sysconf(name: i32) -> i64;
}

pub fn validate_page_size(raw: i64) -> usize {
    if raw >= 4096 {
        let u = raw as usize;
        if u.is_power_of_two() {
            return u;
        }
    }
    4096
}

pub fn system_page_size() -> usize {
    // SAFETY: sysconf with SC_PAGE_SIZE takes an integer constant and requires no pointers.
    let raw = unsafe { sysconf(SC_PAGE_SIZE) };
    validate_page_size(raw)
}

pub fn is_readonly_gated() -> bool {
    match std::env::var_os("AUGUR_READ_ONLY") {
        None => false,
        Some(v) => !v.is_empty() && v != OsStr::new("0"),
    }
}

pub fn require_write_allowed(op: &str) -> Result<()> {
    if is_readonly_gated() {
        return Err(MoeMmapError::read_only(
            "augur_read_only",
            format!("BLOCKED: AUGUR_READ_ONLY refuses {op} write (rc=64)"),
        ));
    }
    Ok(())
}

pub fn assert_no_symlink_ancestors(path: &Path) -> Result<PathBuf> {
    let raw_bytes = path.as_os_str().as_bytes();
    if raw_bytes.is_empty() || raw_bytes.iter().any(|&b| b < 32 || b == 127) {
        return Err(MoeMmapError::security(
            "control_or_empty_path",
            "Empty or control-byte path refused",
        ));
    }

    let mut cur = if path.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir()
            .map_err(|e| MoeMmapError::io("cwd_failed", format!("getcwd failed: {e}")))?
    };

    for comp in path.components() {
        match comp {
            Component::Prefix(p) => cur.push(p.as_os_str()),
            Component::RootDir => cur.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(MoeMmapError::security(
                    "parent_traversal_refused",
                    format!("Refusing path with '..': {}", path.display()),
                ));
            }
            Component::Normal(part) => {
                cur.push(part);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        return Err(MoeMmapError::security(
                            "symlink_refused",
                            format!("Symlink path component refused: {}", cur.display()),
                        ));
                    }
                }
            }
        }
    }

    let mut probe = cur.clone();
    while !probe.as_os_str().is_empty() && fs::symlink_metadata(&probe).is_err() {
        if let Some(p) = probe.parent() {
            probe = p.to_path_buf();
        } else {
            break;
        }
    }
    if !probe.as_os_str().is_empty() && fs::symlink_metadata(&probe).is_ok() {
        let canon = fs::canonicalize(&probe).map_err(|e| {
            MoeMmapError::security("canonicalize_failed", format!("{}: {e}", probe.display()))
        })?;
        if canon != probe {
            return Err(MoeMmapError::security(
                "canonical_divergence",
                format!(
                    "Canonical path diverged (symlink ancestor): {} -> {}",
                    probe.display(),
                    canon.display()
                ),
            ));
        }
    }
    Ok(cur)
}

pub fn open_verified_readonly(path: &Path, require_non_empty: bool) -> Result<(File, usize)> {
    let clean_path = assert_no_symlink_ancestors(path)?;
    let lmeta = fs::symlink_metadata(&clean_path).map_err(|e| {
        MoeMmapError::security("missing_file", format!("{}: {e}", clean_path.display()))
    })?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return Err(MoeMmapError::security(
            "non_regular_file_refused",
            format!(
                "Refusing non-regular or symlink file: {}",
                clean_path.display()
            ),
        ));
    }

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&clean_path)
        .map_err(|e| {
            MoeMmapError::security(
                "open_nofollow_failed",
                format!("{}: {e}", clean_path.display()),
            )
        })?;

    let meta = file.metadata().map_err(|e| {
        MoeMmapError::security("fstat_failed", format!("{}: {e}", clean_path.display()))
    })?;
    if !meta.file_type().is_file() {
        return Err(MoeMmapError::security(
            "non_regular_file_refused",
            format!("Opened fd is not a regular file: {}", clean_path.display()),
        ));
    }
    if meta.nlink() != 1 {
        return Err(MoeMmapError::security(
            "hardlink_refused",
            format!(
                "Expected nlink==1, got {} for {}",
                meta.nlink(),
                clean_path.display()
            ),
        ));
    }
    let len_u64 = meta.len();
    if require_non_empty && len_u64 == 0 {
        return Err(MoeMmapError::format(
            "empty_file_refused",
            format!("Empty file refused: {}", clean_path.display()),
        ));
    }
    let len = usize::try_from(len_u64).map_err(|_| {
        MoeMmapError::format("file_too_large", "File size overflows platform usize")
    })?;
    Ok((file, len))
}

/// Stream SHA-256 of a verified regular O_NOFOLLOW file in bounded 1 MiB chunks without
/// faulting the full GGUF mapping into RAM.
pub fn sha256_file_streaming(path: &Path) -> Result<String> {
    let (mut file, _) = open_verified_readonly(path, true)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| {
            MoeMmapError::io("stream_sha_read_failed", format!("{}: {e}", path.display()))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

pub fn atomic_write_bytes_0600(dst: &Path, data: &[u8]) -> Result<()> {
    let clean_dst = assert_no_symlink_ancestors(dst)?;
    let parent = clean_dst.parent().ok_or_else(|| {
        MoeMmapError::security(
            "missing_parent",
            format!("Missing parent for {}", dst.display()),
        )
    })?;
    fs::create_dir_all(parent)
        .map_err(|e| MoeMmapError::io("mkdir_failed", format!("{}: {e}", parent.display())))?;
    let name = clean_dst.file_name().ok_or_else(|| {
        MoeMmapError::security(
            "missing_filename",
            format!("Missing filename for {}", dst.display()),
        )
    })?;
    if let Ok(meta) = fs::symlink_metadata(&clean_dst) {
        if meta.file_type().is_symlink() {
            return Err(MoeMmapError::security(
                "symlink_target_refused",
                format!("Refusing symlink destination: {}", clean_dst.display()),
            ));
        }
    }

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".{}.tmp.{}.{}",
        name.to_string_lossy(),
        std::process::id(),
        seq
    ));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&tmp_path)
        .map_err(|e| {
            MoeMmapError::io("create_tmp_failed", format!("{}: {e}", tmp_path.display()))
        })?;

    if let Err(e) = file.write_all(data).and_then(|()| file.sync_all()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(MoeMmapError::io(
            "write_tmp_failed",
            format!("{}: {e}", tmp_path.display()),
        ));
    }
    drop(file);
    fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        MoeMmapError::io("chmod_tmp_failed", format!("{}: {e}", tmp_path.display()))
    })?;
    fs::rename(&tmp_path, &clean_dst).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        MoeMmapError::io("rename_failed", format!("{}: {e}", clean_dst.display()))
    })?;
    Ok(())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MadviseTelemetry {
    pub willneed_calls: u64,
    pub dontneed_calls: u64,
    pub willneed_bytes: u64,
    pub dontneed_bytes: u64,
}

struct AtomicTelemetry {
    willneed_calls: AtomicU64,
    dontneed_calls: AtomicU64,
    willneed_bytes: AtomicU64,
    dontneed_bytes: AtomicU64,
}

impl AtomicTelemetry {
    fn new() -> Self {
        Self {
            willneed_calls: AtomicU64::new(0),
            dontneed_calls: AtomicU64::new(0),
            willneed_bytes: AtomicU64::new(0),
            dontneed_bytes: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> MadviseTelemetry {
        MadviseTelemetry {
            willneed_calls: self.willneed_calls.load(Ordering::Relaxed),
            dontneed_calls: self.dontneed_calls.load(Ordering::Relaxed),
            willneed_bytes: self.willneed_bytes.load(Ordering::Relaxed),
            dontneed_bytes: self.dontneed_bytes.load(Ordering::Relaxed),
        }
    }
}

pub struct MmapRegion {
    ptr: *mut u8,
    len: usize,
    page_size: usize,
    telemetry: AtomicTelemetry,
}

// SAFETY: `ptr` points to a read-only (`PROT_READ | MAP_SHARED`) kernel file mapping owned by `MmapRegion`.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` was returned by `mmap(..., self.len, ...)` and not yet unmapped.
            unsafe {
                let _ = munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

impl MmapRegion {
    pub fn open_readonly(path: &Path) -> Result<Self> {
        let (file, len) = open_verified_readonly(path, true)?;
        let page_size = system_page_size();
        // SAFETY: `file.as_raw_fd()` is an open regular descriptor of exact size `len > 0`.
        let raw_ptr = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw_ptr == MAP_FAILED || raw_ptr.is_null() {
            let err = std::io::Error::last_os_error();
            return Err(MoeMmapError::io(
                "mmap_failed",
                format!("mmap failed on {}: {err}", path.display()),
            ));
        }
        Ok(Self {
            ptr: raw_ptr as *mut u8,
            len,
            page_size,
            telemetry: AtomicTelemetry::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `[self.ptr, self.ptr + self.len)` is valid immutable mapped memory for `&self` lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn slice(&self, offset: usize, size: usize) -> Result<&[u8]> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| MoeMmapError::format("span_overflow", "offset + size overflow"))?;
        if end > self.len {
            return Err(MoeMmapError::format(
                "span_out_of_bounds",
                format!(
                    "Requested [{offset}..{end}) exceeds mapped len {}",
                    self.len
                ),
            ));
        }
        Ok(&self.as_slice()[offset..end])
    }

    fn page_aligned_span(&self, offset: usize, size: usize) -> Result<(usize, usize)> {
        if size == 0 {
            return Err(MoeMmapError::format(
                "empty_madvise_span",
                "madvise size must be > 0",
            ));
        }
        let raw_end = offset
            .checked_add(size)
            .ok_or_else(|| MoeMmapError::format("madvise_overflow", "offset + size overflow"))?;
        if raw_end > self.len {
            return Err(MoeMmapError::format(
                "madvise_out_of_bounds",
                format!(
                    "madvise span [{offset}..{raw_end}) exceeds mapped len {}",
                    self.len
                ),
            ));
        }
        let ps = self.page_size;
        let aligned_start = (offset / ps) * ps;
        let aligned_end = raw_end
            .checked_add(ps - 1)
            .map(|v| (v / ps) * ps)
            .unwrap_or(self.len)
            .min(self.len);
        let aligned_len = aligned_end.saturating_sub(aligned_start).max(1);
        Ok((aligned_start, aligned_len))
    }

    pub fn advise_willneed(&self, offset: usize, size: usize) -> Result<usize> {
        let (aligned_start, aligned_len) = self.page_aligned_span(offset, size)?;
        // SAFETY: `aligned_start + aligned_len <= self.len` and `aligned_start` is page-aligned.
        let rc = unsafe {
            madvise(
                self.ptr.add(aligned_start) as *mut c_void,
                aligned_len,
                MADV_WILLNEED,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            return Err(MoeMmapError::io(
                "madvise_willneed_failed",
                format!("madvise: {err}"),
            ));
        }
        self.telemetry
            .willneed_calls
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .willneed_bytes
            .fetch_add(aligned_len as u64, Ordering::Relaxed);
        Ok(aligned_len)
    }

    pub fn advise_dontneed(&self, offset: usize, size: usize) -> Result<usize> {
        let (aligned_start, aligned_len) = self.page_aligned_span(offset, size)?;
        // SAFETY: `aligned_start + aligned_len <= self.len` and `aligned_start` is page-aligned.
        let rc = unsafe {
            madvise(
                self.ptr.add(aligned_start) as *mut c_void,
                aligned_len,
                MADV_DONTNEED,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            return Err(MoeMmapError::io(
                "madvise_dontneed_failed",
                format!("madvise: {err}"),
            ));
        }
        self.telemetry
            .dontneed_calls
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry
            .dontneed_bytes
            .fetch_add(aligned_len as u64, Ordering::Relaxed);
        Ok(aligned_len)
    }

    pub fn telemetry(&self) -> MadviseTelemetry {
        self.telemetry.snapshot()
    }
}
