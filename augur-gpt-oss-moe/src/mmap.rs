// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Zero-dependency POSIX `mmap(..., PROT_READ, MAP_SHARED)` RAII wrapper and
//! kernel `fstat(fd)` + `CLOCK_REALTIME_COARSE` fingerprint utilities.

use crate::security::open_regular_nofollow;
use crate::{InferError, Result};
use std::ffi::{c_long, c_void};
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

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

/// Reads Linux `CLOCK_REALTIME_COARSE` (`tv_sec`, `tv_nsec`) via `clock_gettime`.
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

/// Kernel `fstat(fd)` fingerprint captured directly from an open regular file descriptor.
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

/// Captures `FileStatFingerprint` via `open_regular_nofollow` + `fstat`, verifying regular `nlink == 1`.
pub fn stat_regular_nofollow(path: &Path) -> Result<FileStatFingerprint> {
    let file = open_regular_nofollow(path)?;
    let meta = file
        .metadata()
        .map_err(|e| InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display())))?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(InferError::policy(
            "mmap_nonregular_or_hardlink",
            format!(
                "{}: packed file must be regular with nlink == 1",
                path.display()
            ),
        ));
    }
    Ok(fingerprint_from_meta(&meta))
}

pub struct MmapFile {
    ptr: *mut c_void,
    len: usize,
    fingerprint: FileStatFingerprint,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open_readonly(path: &Path) -> Result<Self> {
        let file = open_regular_nofollow(path)?;
        let pre_meta = file.metadata().map_err(|e| {
            InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
        })?;
        if !pre_meta.is_file() || pre_meta.nlink() != 1 {
            return Err(InferError::policy(
                "mmap_nonregular_or_hardlink",
                format!(
                    "{}: packed file must be regular with nlink == 1",
                    path.display()
                ),
            ));
        }
        let fingerprint = fingerprint_from_meta(&pre_meta);
        let len = usize::try_from(fingerprint.size)
            .map_err(|_| InferError::policy("mmap_len_overflow", "file exceeds usize"))?;
        if len == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
                fingerprint,
            });
        }
        // SAFETY: `file` is an open regular file descriptor; `len > 0`; `offset = 0`.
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
            return Err(InferError::policy(
                "mmap_failed",
                format!(
                    "mmap failed on {}: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                ),
            ));
        }
        let post_meta = file.metadata().map_err(|e| {
            // SAFETY: `mapped` was just returned by mmap with `len` bytes.
            unsafe {
                let _ = munmap(mapped, len);
            }
            InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
        })?;
        if fingerprint_from_meta(&post_meta) != fingerprint
            || !post_meta.is_file()
            || post_meta.nlink() != 1
        {
            // SAFETY: `mapped` was just returned by mmap with `len` bytes.
            unsafe {
                let _ = munmap(mapped, len);
            }
            return Err(InferError::policy(
                "mmap_stat_race",
                format!("{}: file metadata changed during mmap", path.display()),
            ));
        }
        Ok(Self {
            ptr: mapped,
            len,
            fingerprint,
        })
    }

    pub fn stat_fingerprint(&self) -> FileStatFingerprint {
        self.fingerprint
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            return &[];
        }
        // SAFETY: `self.ptr` was returned by `mmap` and stays valid until `Drop::drop`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn slice(&self, offset: usize, len: usize) -> Result<&[u8]> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| InferError::new("mmap_slice_overflow", "slice offset+len overflow"))?;
        if end > self.len {
            return Err(InferError::new(
                "mmap_slice_oob",
                format!("slice {offset}..{end} exceeds mapped len {}", self.len),
            ));
        }
        Ok(&self.as_slice()[offset..end])
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            // SAFETY: `self.ptr` and `self.len` came from a successful `mmap` call.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }
}
