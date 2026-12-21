// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency POSIX `mmap(..., PROT_READ, MAP_SHARED)` RAII wrapper.

use crate::security::open_regular_nofollow;
use crate::{InferError, Result};
use std::ffi::c_void;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

pub struct MmapFile {
    ptr: *mut c_void,
    len: usize,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open_readonly(path: &Path) -> Result<Self> {
        let file = open_regular_nofollow(path)?;
        let len_u64 = file
            .metadata()
            .map_err(|e| InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display())))?
            .len();
        let len = usize::try_from(len_u64)
            .map_err(|_| InferError::policy("mmap_len_overflow", "file exceeds usize"))?;
        if len == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                len: 0,
            });
        }
        // SAFETY: `file` is an open regular file descriptor; `len > 0`; `offset = 0`.
        let mapped = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
        if mapped == usize::MAX as *mut c_void {
            return Err(InferError::policy(
                "mmap_failed",
                format!("mmap failed on {}: {}", path.display(), std::io::Error::last_os_error()),
            ));
        }
        Ok(Self { ptr: mapped, len })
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
        // SAFETY: `self.ptr` was returned by `mmap(..., self.len, PROT_READ, MAP_SHARED, ..., 0)`
        // and remains valid until `Drop::drop` calls `munmap`.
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
