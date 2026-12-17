// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Zero-dependency cross-platform read-only file mapping RAII wrapper (`mmap`/`madvise` on Unix,
//! `CreateFileMappingW`/`MapViewOfFile`/`PrefetchVirtualMemory` on Windows).

use crate::security::{open_regular_nofollow, verified_file_nlink};
use crate::{InferError, Result};
#[cfg(unix)]
use std::ffi::c_long;
use std::ffi::c_void;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::ptr;

#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const MAP_SHARED: i32 = 1;
pub const MADV_WILLNEED: i32 = 3;

#[cfg(any(target_os = "linux", target_os = "android"))]
const PLATFORM_CLOCK_ID: i32 = 5; // CLOCK_REALTIME_COARSE
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
const PLATFORM_CLOCK_ID: i32 = 0; // CLOCK_REALTIME (macOS/iOS/BSD)

#[cfg(all(
    unix,
    any(target_os = "android", target_os = "linux"),
    target_pointer_width = "32",
    not(target_arch = "x86_64")
))]
type CTimeT = c_long;
#[cfg(all(
    unix,
    not(all(
        any(target_os = "android", target_os = "linux"),
        target_pointer_width = "32",
        not(target_arch = "x86_64")
    ))
))]
type CTimeT = i64;

#[cfg(all(
    unix,
    any(target_os = "android", target_os = "linux"),
    target_pointer_width = "32",
    not(target_arch = "x86_64")
))]
type COffT = c_long;
#[cfg(all(
    unix,
    not(all(
        any(target_os = "android", target_os = "linux"),
        target_pointer_width = "32",
        not(target_arch = "x86_64")
    ))
))]
type COffT = i64;

#[cfg(unix)]
#[repr(C)]
struct Timespec {
    tv_sec: CTimeT,
    tv_nsec: c_long,
}

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: COffT,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

const WIN_UNIX_EPOCH_TICKS: i128 = 116_444_736_000_000_000;

/// Converts a Windows 100ns `FILETIME` (`dwLowDateTime`, `dwHighDateTime`) to Unix `(sec, nsec)`.
pub fn filetime_to_unix_sec_nsec(low: u32, high: u32) -> (i64, i64) {
    let ticks = ((i128::from(high)) << 32) | i128::from(low);
    let rel = ticks - WIN_UNIX_EPOCH_TICKS;
    let sec = rel.div_euclid(10_000_000) as i64;
    let rem_100ns = rel.rem_euclid(10_000_000) as i64;
    (sec, rem_100ns * 100)
}

/// Resolves Windows `FILE_BASIC_INFO.ChangeTime` (100ns ticks) to Unix `(ctime_sec, ctime_nsec)`.
/// Disables cache reuse fail-closed (`(i64::MAX, 999_999_999)`) if handle change time is unavailable.
pub fn resolve_win_change_time_sec_nsec(basic_ok: bool, change_time_100ns: i64) -> (i64, i64) {
    if basic_ok && change_time_100ns > 0 {
        let ticks = change_time_100ns as u64;
        filetime_to_unix_sec_nsec(ticks as u32, (ticks >> 32) as u32)
    } else {
        (i64::MAX, 999_999_999)
    }
}

#[cfg(windows)]
mod win_mmap {
    use super::*;

    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;
    pub const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    pub const FILE_BASIC_INFO_CLASS: u32 = 0;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct WinFileTime {
        pub dw_low_date_time: u32,
        pub dw_high_date_time: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct FileBasicInfo {
        pub creation_time: i64,
        pub last_access_time: i64,
        pub last_write_time: i64,
        pub change_time: i64,
        pub file_attributes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct ByHandleFileInformation {
        pub dw_file_attributes: u32,
        pub ft_creation_time: WinFileTime,
        pub ft_last_access_time: WinFileTime,
        pub ft_last_write_time: WinFileTime,
        pub dw_volume_serial_number: u32,
        pub n_file_size_high: u32,
        pub n_file_size_low: u32,
        pub n_number_of_links: u32,
        pub n_file_index_high: u32,
        pub n_file_index_low: u32,
    }

    #[repr(C)]
    pub struct Win32MemoryRangeEntry {
        pub virtual_address: *mut c_void,
        pub number_of_bytes: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        pub fn CloseHandle(h_object: *mut c_void) -> i32;
        pub fn GetFileInformationByHandle(
            h_file: *mut c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;
        pub fn GetFileInformationByHandleEx(
            h_file: *mut c_void,
            file_information_class: u32,
            lp_file_information: *mut c_void,
            dw_buffer_size: u32,
        ) -> i32;
        pub fn GetSystemTimeAsFileTime(lp_system_time_as_file_time: *mut WinFileTime);
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn PrefetchVirtualMemory(
            h_process: *mut c_void,
            number_of_entries: usize,
            virtual_addresses: *const Win32MemoryRangeEntry,
            flags: u32,
        ) -> i32;
    }

    pub fn query_handle_info(
        file: &std::fs::File,
        path: &Path,
    ) -> Result<(FileStatFingerprint, u64)> {
        let mut info = ByHandleFileInformation::default();
        let rc = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        if rc == 0 {
            return Err(InferError::policy(
                "mmap_stat_failed",
                format!("{}: {}", path.display(), std::io::Error::last_os_error()),
            ));
        }
        if (info.dw_file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(InferError::policy(
                "symlink_or_nonregular_refused",
                format!("{}: reparse point refused", path.display()),
            ));
        }
        let nlink = u64::from(info.n_number_of_links);
        if nlink != 1 {
            return Err(InferError::policy(
                "mmap_nonregular_or_hardlink",
                format!(
                    "{}: packed file must be regular with nlink == 1",
                    path.display()
                ),
            ));
        }
        let (mtime_sec, mtime_nsec) = filetime_to_unix_sec_nsec(
            info.ft_last_write_time.dw_low_date_time,
            info.ft_last_write_time.dw_high_date_time,
        );
        let mut basic = FileBasicInfo::default();
        let basic_rc = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(),
                FILE_BASIC_INFO_CLASS,
                std::ptr::addr_of_mut!(basic).cast::<c_void>(),
                std::mem::size_of::<FileBasicInfo>() as u32,
            )
        };
        let (ctime_sec, ctime_nsec) =
            resolve_win_change_time_sec_nsec(basic_rc != 0, basic.change_time);
        let size = (u64::from(info.n_file_size_high) << 32) | u64::from(info.n_file_size_low);
        let ino = (u64::from(info.n_file_index_high) << 32) | u64::from(info.n_file_index_low);
        let fp = FileStatFingerprint {
            dev: u64::from(info.dw_volume_serial_number),
            ino,
            size,
            mtime_sec,
            mtime_nsec,
            ctime_sec,
            ctime_nsec,
        };
        Ok((fp, nlink))
    }
}

/// Reads platform realtime/coarse clock (`tv_sec`, `tv_nsec`).
pub fn current_coarse_realtime() -> Option<(i64, i64)> {
    #[cfg(unix)]
    {
        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` points to valid writable stack memory.
        let rc = unsafe { clock_gettime(PLATFORM_CLOCK_ID, &mut ts) };
        #[allow(clippy::unnecessary_cast)]
        let sec = ts.tv_sec as i64;
        #[allow(clippy::unnecessary_cast)]
        let nsec = ts.tv_nsec as i64;
        if rc == 0 && (0..1_000_000_000).contains(&nsec) {
            Some((sec, nsec))
        } else {
            None
        }
    }
    #[cfg(windows)]
    {
        let mut ft = win_mmap::WinFileTime::default();
        // SAFETY: `ft` points to valid writable stack memory.
        unsafe { win_mmap::GetSystemTimeAsFileTime(&mut ft) };
        Some(filetime_to_unix_sec_nsec(
            ft.dw_low_date_time,
            ft.dw_high_date_time,
        ))
    }
    #[cfg(not(any(unix, windows)))]
    {
        None
    }
}

/// Captures `FileStatFingerprint` via `open_regular_nofollow` + open-descriptor metadata,
/// verifying regular file with `nlink == 1`.
pub fn stat_regular_nofollow(path: &Path) -> Result<FileStatFingerprint> {
    let file = open_regular_nofollow(path)?;
    let meta = file
        .metadata()
        .map_err(|e| InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display())))?;
    let _ = verified_file_nlink(Some(&file), &meta, path)?;
    #[cfg(unix)]
    {
        Ok(fingerprint_from_meta(&meta))
    }
    #[cfg(windows)]
    {
        let (fp, _) = win_mmap::query_handle_info(&file, path)?;
        Ok(fp)
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(InferError::policy(
            "mmap_unsupported",
            "unsupported platform",
        ))
    }
}

/// Kernel descriptor fingerprint captured directly from an open regular file handle.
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

#[cfg(unix)]
fn fingerprint_from_meta(meta: &std::fs::Metadata) -> FileStatFingerprint {
    #[allow(clippy::unnecessary_cast)]
    FileStatFingerprint {
        dev: meta.dev() as u64,
        ino: meta.ino() as u64,
        size: meta.size() as u64,
        mtime_sec: meta.mtime() as i64,
        mtime_nsec: meta.mtime_nsec() as i64,
        ctime_sec: meta.ctime() as i64,
        ctime_nsec: meta.ctime_nsec() as i64,
    }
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
        #[cfg(unix)]
        {
            let pre_meta = file.metadata().map_err(|e| {
                InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
            })?;
            if !pre_meta.is_file() || verified_file_nlink(Some(&file), &pre_meta, path).is_err() {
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
                // SAFETY: `mapped` was just created with `len` bytes.
                unsafe {
                    let _ = munmap(mapped, len);
                }
                InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
            })?;
            if fingerprint_from_meta(&post_meta) != fingerprint
                || !post_meta.is_file()
                || verified_file_nlink(Some(&file), &post_meta, path).is_err()
            {
                // SAFETY: `mapped` was just created with `len` bytes.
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
        #[cfg(windows)]
        {
            let pre_meta = file.metadata().map_err(|e| {
                InferError::policy("mmap_stat_failed", format!("{}: {e}", path.display()))
            })?;
            let (fingerprint, _) = win_mmap::query_handle_info(&file, path)?;
            let len = usize::try_from(fingerprint.size)
                .map_err(|_| InferError::policy("mmap_len_overflow", "file exceeds usize"))?;
            if len == 0 {
                return Ok(Self {
                    ptr: ptr::null_mut(),
                    len: 0,
                    fingerprint,
                });
            }
            if !pre_meta.is_file() {
                return Err(InferError::policy(
                    "mmap_nonregular_or_hardlink",
                    format!("{}: packed file must be regular", path.display()),
                ));
            }
            let h_map = unsafe {
                win_mmap::CreateFileMappingW(
                    file.as_raw_handle(),
                    ptr::null(),
                    win_mmap::PAGE_READONLY,
                    0,
                    0,
                    ptr::null(),
                )
            };
            if h_map.is_null() {
                return Err(InferError::policy(
                    "mmap_failed",
                    format!(
                        "CreateFileMappingW failed on {}: {}",
                        path.display(),
                        std::io::Error::last_os_error()
                    ),
                ));
            }
            let view =
                unsafe { win_mmap::MapViewOfFile(h_map, win_mmap::FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let os_err = std::io::Error::last_os_error();
                unsafe {
                    let _ = win_mmap::CloseHandle(h_map);
                }
                return Err(InferError::policy(
                    "mmap_failed",
                    format!("MapViewOfFile failed on {}: {os_err}", path.display()),
                ));
            }
            unsafe {
                let _ = win_mmap::CloseHandle(h_map);
            }
            let post_info = win_mmap::query_handle_info(&file, path).inspect_err(|_| unsafe {
                let _ = win_mmap::UnmapViewOfFile(view);
            })?;
            if post_info.0 != fingerprint {
                unsafe {
                    let _ = win_mmap::UnmapViewOfFile(view);
                }
                return Err(InferError::policy(
                    "mmap_stat_race",
                    format!("{}: file metadata changed during mmap", path.display()),
                ));
            }
            Ok(Self {
                ptr: view,
                len,
                fingerprint,
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = file;
            Err(InferError::policy(
                "mmap_unsupported",
                "unsupported platform",
            ))
        }
    }

    /// Returns the kernel file descriptor fingerprint captured when mapped.
    pub fn stat_fingerprint(&self) -> FileStatFingerprint {
        self.fingerprint
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Issues a best-effort asynchronous prefetch hint (`madvise(MADV_WILLNEED)` /
    /// `PrefetchVirtualMemory`) on this read-only mapping.
    pub fn advise_willneed(&self) -> bool {
        if self.len == 0 || self.ptr.is_null() {
            return false;
        }
        #[cfg(unix)]
        {
            // SAFETY: `self.ptr` and `self.len` belong to a live `PROT_READ` mapping held by `self`.
            unsafe { madvise(self.ptr, self.len, MADV_WILLNEED) == 0 }
        }
        #[cfg(windows)]
        {
            let entry = win_mmap::Win32MemoryRangeEntry {
                virtual_address: self.ptr,
                number_of_bytes: self.len,
            };
            unsafe {
                win_mmap::PrefetchVirtualMemory(win_mmap::GetCurrentProcess(), 1, &entry, 0) != 0
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            return &[];
        }
        // SAFETY: `self.ptr` was returned by read-only mapping of `self.len` bytes
        // and remains valid until `Drop::drop` unmaps it.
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
            #[cfg(unix)]
            {
                // SAFETY: `self.ptr` and `self.len` came from a successful `mmap` call.
                unsafe {
                    let _ = munmap(self.ptr, self.len);
                }
            }
            #[cfg(windows)]
            {
                // SAFETY: `self.ptr` came from a successful `MapViewOfFile` call.
                unsafe {
                    let _ = win_mmap::UnmapViewOfFile(self.ptr);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_cross_platform_filetime_and_realtime_clock() {
        // Exact Windows FILETIME for 1970-01-01T00:00:00Z = 116_444_736_000_000_000 (100ns ticks)
        let epoch_ticks = 116_444_736_000_000_000_u64;
        assert_eq!(
            filetime_to_unix_sec_nsec(epoch_ticks as u32, (epoch_ticks >> 32) as u32),
            (0, 0)
        );
        // 1970-01-01T00:00:01.000_000_500Z
        let t1 = epoch_ticks + 10_000_005;
        assert_eq!(
            filetime_to_unix_sec_nsec(t1 as u32, (t1 >> 32) as u32),
            (1, 500)
        );
        // Pre-1970 Euclidean floor (-1s + 500ns)
        let t_neg = epoch_ticks - 10_000_000 + 5;
        assert_eq!(
            filetime_to_unix_sec_nsec(t_neg as u32, (t_neg >> 32) as u32),
            (-1, 500)
        );

        assert_eq!(resolve_win_change_time_sec_nsec(true, t1 as i64), (1, 500));
        assert_eq!(
            resolve_win_change_time_sec_nsec(false, t1 as i64),
            (i64::MAX, 999_999_999)
        );
        assert_eq!(
            resolve_win_change_time_sec_nsec(true, 0),
            (i64::MAX, 999_999_999)
        );

        let now = current_coarse_realtime().expect("platform realtime clock must return Some");
        assert!(now.0 > 1_700_000_000, "unexpected unix epoch sec {}", now.0);
        assert!((0..1_000_000_000).contains(&now.1));

        let expected_nofollow = if cfg!(all(
            unix,
            any(
                target_os = "macos",
                target_os = "ios",
                target_os = "freebsd",
                target_os = "netbsd",
                target_os = "openbsd"
            )
        )) {
            0x0100
        } else if cfg!(all(
            unix,
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k"
            )
        )) {
            0o100_000
        } else if cfg!(all(
            unix,
            any(target_os = "linux", target_os = "android"),
            not(any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k"
            ))
        )) {
            0o400_000
        } else {
            0
        };
        assert_eq!(
            crate::security::o_nofollow_flag_for_platform(),
            expected_nofollow
        );
    }
}
