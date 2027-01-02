// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-copy POSIX `mmap` + `madvise` wrapper enforced with `O_RDONLY | O_NOFOLLOW`,
//! `nlink == 1`, ancestor symlink refusal, Android Bionic vs glibc `_SC_PAGESIZE`,
//! page-aligned span math, and strict `AUG_READONLY_GATE` + atomic 0600 write rails.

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

#[cfg(target_os = "macos")]
const O_NOFOLLOW_FLAG: i32 = 0x0100;
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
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
    match std::env::var_os("AUG_READONLY_GATE") {
        None => false,
        Some(v) => !v.is_empty() && v != OsStr::new("0"),
    }
}

pub fn require_write_allowed(op: &str) -> Result<()> {
    if is_readonly_gated() {
        return Err(MoeMmapError::read_only(
            "aug_readonly_gate",
            format!("BLOCKED: AUG_READONLY_GATE refuses {op} write (rc=64)"),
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
            format!("Refusing non-regular or symlink file: {}", clean_path.display()),
        ));
    }

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(&clean_path)
        .map_err(|e| {
            MoeMmapError::security("open_nofollow_failed", format!("{}: {e}", clean_path.display()))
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
        MoeMmapError::security("missing_parent", format!("Missing parent for {}", dst.display()))
    })?;
    fs::create_dir_all(parent).map_err(|e| {
        MoeMmapError::io("mkdir_failed", format!("{}: {e}", parent.display()))
    })?;
    let name = clean_dst.file_name().ok_or_else(|| {
        MoeMmapError::security("missing_filename", format!("Missing filename for {}", dst.display()))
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
        .map_err(|e| MoeMmapError::io("create_tmp_failed", format!("{}: {e}", tmp_path.display())))?;

    if let Err(e) = file.write_all(data).and_then(|()| file.sync_all()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(MoeMmapError::io("write_tmp_failed", format!("{}: {e}", tmp_path.display())));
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

fn page_aligned_span(
    offset: usize,
    size: usize,
    ps: usize,
    mapped_len: usize,
) -> Result<(usize, usize)> {
    if size == 0 {
        return Err(MoeMmapError::format(
            "empty_madvise_span",
            "madvise size must be > 0",
        ));
    }
    let raw_end = offset
        .checked_add(size)
        .ok_or_else(|| MoeMmapError::format("madvise_overflow", "offset + size overflow"))?;
    if raw_end > mapped_len {
        return Err(MoeMmapError::format(
            "madvise_out_of_bounds",
            format!(
                "madvise span [{offset}..{raw_end}) exceeds mapped len {}",
                mapped_len
            ),
        ));
    }
    let aligned_start = (offset / ps) * ps;
    let aligned_end = raw_end
        .checked_next_multiple_of(ps)
        .unwrap_or(mapped_len)
        .min(mapped_len);
    let aligned_len = aligned_end - aligned_start;
    Ok((aligned_start, aligned_len))
}

/// Byte costs include page padding and bridged gaps, counting each byte once.
/// The last partial page is charged only through the end of the mapping.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefaultBatchReport {
    pub input_spans: usize,
    /// Number of merged ranges before applying the budget.
    pub coalesced_spans: usize,
    /// Number of WILLNEED calls in a successful execution.
    pub advised_spans: usize,
    pub advised_bytes: usize,
    pub skipped_bytes: usize,
    pub budget_capped: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefaultPlan {
    /// Disjoint (offset, length) ranges in ascending order after budgeting.
    pub spans: Vec<(usize, usize)>,
    pub report: PrefaultBatchReport,
}

/// Plan a batch without issuing advice. None bridges gaps up to one page.
/// Some(0) merges only overlapping and adjacent page ranges. The budget
/// takes an address-ordered prefix, stopping at the first page that cannot fit.
pub fn coalesce_prefault_spans(
    spans: &[(usize, usize)],
    page_size: usize,
    mapped_len: usize,
    merge_gap_bytes: Option<usize>,
    max_bytes: usize,
) -> Result<PrefaultPlan> {
    if page_size == 0 {
        return Err(MoeMmapError::format(
            "invalid_page_size",
            "Page size must be positive",
        ));
    }
    let gap = merge_gap_bytes.unwrap_or(page_size);
    let mut ranges = Vec::new();
    ranges.try_reserve_exact(spans.len()).map_err(|_| {
        MoeMmapError::budget("prefault_capacity", "Cannot allocate prefault plan")
    })?;
    for &(offset, size) in spans {
        ranges.push(page_aligned_span(offset, size, page_size, mapped_len)?);
    }
    ranges.sort_unstable();
    // dedup_by passes the later range first. Keep the union in the earlier
    // slot. All ends are bounded by mapped_len, even for usize::MAX gaps.
    ranges.dedup_by(|&mut (start, len), prev| {
        let end = prev.0 + prev.1;
        if start.saturating_sub(end) > gap {
            return false;
        }
        prev.1 = end.max(start + len) - prev.0;
        true
    });
    let coalesced_spans = ranges.len();
    // Disjoint ranges sum to at most mapped_len.
    let total: usize = ranges.iter().map(|&(_, len)| len).sum();
    let mut remaining = max_bytes;
    ranges.retain_mut(|(_, len)| {
        if *len > remaining {
            *len = remaining - remaining % page_size;
            remaining = 0;
        } else {
            remaining -= *len;
        }
        *len != 0
    });
    let advised_bytes = ranges.iter().map(|&(_, len)| len).sum();
    let report = PrefaultBatchReport {
        input_spans: spans.len(),
        coalesced_spans,
        advised_spans: ranges.len(),
        advised_bytes,
        skipped_bytes: total - advised_bytes,
        budget_capped: total > max_bytes,
    };
    Ok(PrefaultPlan {
        spans: ranges,
        report,
    })
}

/// Per-mapping batch counters, separate to preserve MadviseTelemetry literals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefaultTelemetry {
    /// Validated non-empty batches, including zero-budget batches.
    pub prefault_batches: u64,
    /// Merged ranges before budgeting.
    pub prefault_spans_coalesced: u64,
    /// Bytes in successful calls, including any before a syscall error.
    pub prefault_bytes_advised: u64,
    /// Bytes omitted solely because of the budget.
    pub prefault_bytes_capped: u64,
}

#[derive(Default)]
struct AtomicTelemetry {
    prefault_batches: AtomicU64,
    prefault_spans_coalesced: AtomicU64,
    prefault_bytes_advised: AtomicU64,
    prefault_bytes_capped: AtomicU64,

    willneed_calls: AtomicU64,
    dontneed_calls: AtomicU64,
    willneed_bytes: AtomicU64,
    dontneed_bytes: AtomicU64,
}

impl AtomicTelemetry {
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
        let raw_ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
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
            telemetry: AtomicTelemetry::default(),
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
        let end = offset.checked_add(size).ok_or_else(|| {
            MoeMmapError::format("span_overflow", "offset + size overflow")
        })?;
        if end > self.len {
            return Err(MoeMmapError::format(
                "span_out_of_bounds",
                format!("Requested [{offset}..{end}) exceeds mapped len {}", self.len),
            ));
        }
        Ok(&self.as_slice()[offset..end])
    }

    pub fn advise_willneed(&self, offset: usize, size: usize) -> Result<usize> {
        let (aligned_start, aligned_len) = page_aligned_span(offset, size, self.page_size, self.len)?;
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
            return Err(MoeMmapError::io("madvise_willneed_failed", format!("madvise: {err}")));
        }
        self.telemetry.willneed_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry.willneed_bytes.fetch_add(aligned_len as u64, Ordering::Relaxed);
        Ok(aligned_len)
    }

    pub fn advise_dontneed(&self, offset: usize, size: usize) -> Result<usize> {
        let (aligned_start, aligned_len) = page_aligned_span(offset, size, self.page_size, self.len)?;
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
            return Err(MoeMmapError::io("madvise_dontneed_failed", format!("madvise: {err}")));
        }
        self.telemetry.dontneed_calls.fetch_add(1, Ordering::Relaxed);
        self.telemetry.dontneed_bytes.fetch_add(aligned_len as u64, Ordering::Relaxed);
        Ok(aligned_len)
    }

    /// Validate the complete request before issuing any advice. Empty batches
    /// and zero budgets issue no syscalls. On an OS error, stop immediately.
    pub fn advise_willneed_batch(
        &self,
        spans: &[(usize, usize)],
        max_bytes: usize,
        merge_gap_bytes: usize,
    ) -> Result<PrefaultBatchReport> {
        if spans.is_empty() {
            return Ok(PrefaultBatchReport::default());
        }
        let plan = coalesce_prefault_spans(
            spans,
            self.page_size,
            self.len,
            Some(merge_gap_bytes),
            max_bytes,
        )?;
        let t = &self.telemetry;
        t.prefault_batches.fetch_add(1, Ordering::Relaxed);
        t.prefault_spans_coalesced
            .fetch_add(plan.report.coalesced_spans as u64, Ordering::Relaxed);
        t.prefault_bytes_capped
            .fetch_add(plan.report.skipped_bytes as u64, Ordering::Relaxed);
        for (start, len) in plan.spans {
            let advised = self.advise_willneed(start, len)?;
            t.prefault_bytes_advised
                .fetch_add(advised as u64, Ordering::Relaxed);
        }
        Ok(plan.report)
    }

    pub fn prefault_telemetry(&self) -> PrefaultTelemetry {
        let t = &self.telemetry;
        PrefaultTelemetry {
            prefault_batches: t.prefault_batches.load(Ordering::Relaxed),
            prefault_spans_coalesced: t.prefault_spans_coalesced.load(Ordering::Relaxed),
            prefault_bytes_advised: t.prefault_bytes_advised.load(Ordering::Relaxed),
            prefault_bytes_capped: t.prefault_bytes_capped.load(Ordering::Relaxed),
        }
    }

    pub fn telemetry(&self) -> MadviseTelemetry {
        self.telemetry.snapshot()
    }
}

/// Borrow a whole immutable file mapping for the duration of one expert.
pub struct ExpertWindow<'a>(&'a [u8]);
impl<'a> ExpertWindow<'a>{
    /// # Safety
    /// The slice must cover a dedicated read-only file mapping, never heap memory.
    pub unsafe fn enter(bytes:&'a [u8])->std::io::Result<Self>{
        let window=Self(bytes);
        window.hint(MADV_WILLNEED)?;
        Ok(window)
    }
    fn hint(&self,advice:i32)->std::io::Result<()>{
        // SAFETY: enter requires a dedicated mapping which the borrow keeps alive.
        if unsafe{madvise(self.0.as_ptr() as *mut c_void,self.0.len(),advice)}!=0{
            return Err(std::io::Error::last_os_error())
        }
        Ok(())
    }
}
impl Drop for ExpertWindow<'_>{
    fn drop(&mut self){let _=self.hint(MADV_DONTNEED);}
}

#[cfg(test)]
mod prefault_tests {
    use super::*;

    #[test]
    fn rejects_bad_configuration_and_spans_even_past_budget() {
        assert_eq!(
            coalesce_prefault_spans(&[], 0, 1, None, 0)
                .unwrap_err()
                .code,
            "invalid_page_size"
        );
        for (span, code) in [
            ((0, 0), "empty_madvise_span"),
            ((usize::MAX, 1), "madvise_overflow"),
            ((15, 2), "madvise_out_of_bounds"),
        ] {
            for budget in [0, 4, usize::MAX] {
                assert_eq!(
                    coalesce_prefault_spans(&[(0, 4), span], 4, 16, None, budget)
                        .unwrap_err()
                        .code,
                    code
                );
            }
        }
        assert!(coalesce_prefault_spans(&[(0, 1)], 1, 0, None, 1).is_err());
    }

    #[test]
    fn non_power_of_two_page_boundary_near_usize_max() {
        let n = usize::MAX;
        let ps = 10;
        let e = n - n % ps;
        for cap in [n, ps] {
            let plan = coalesce_prefault_spans(&[(e - 1, 1)], ps, n, None, cap).unwrap();
            assert_eq!(plan.spans, [(e - ps, ps)]);
            assert_eq!(plan.report.input_spans, 1);
            assert_eq!(plan.report.coalesced_spans, 1);
            assert_eq!(plan.report.advised_spans, 1);
            assert_eq!(plan.report.advised_bytes, ps);
            assert_eq!(plan.report.skipped_bytes, 0);
            assert!(!plan.report.budget_capped);
        }
        let capped = coalesce_prefault_spans(&[(e - 1, 1)], ps, n, None, ps - 1).unwrap();
        assert_eq!(capped.spans, []);
        assert_eq!(capped.report.advised_bytes, 0);
        assert_eq!(capped.report.skipped_bytes, ps);
        assert!(capped.report.budget_capped);
    }

    #[test]
    fn alignment_and_maximum_gap_cannot_wrap() {
        let n = usize::MAX;
        let inputs = [(n - 1, 1), (3, 1), (n - 1, 1)];
        let separate = coalesce_prefault_spans(&inputs, 4096, n, Some(0), n).unwrap();
        assert_eq!(separate.spans, [(0, 4096), (n - 4095, 4095)]);
        let joined = coalesce_prefault_spans(&inputs, 4096, n, Some(n), n).unwrap();
        assert_eq!(joined.spans, [(0, n)]);
        assert_eq!(joined.report.advised_bytes, n);
        let clipped = coalesce_prefault_spans(&inputs, 4096, n, Some(n), n - 1).unwrap();
        assert_eq!(clipped.spans, [(0, n - 4095)]);
        assert_eq!(clipped.report.skipped_bytes, 4095);
    }

    #[test]
    fn gap_threshold_and_partial_final_page() {
        let inputs = [(25, 1), (1, 3), (7, 4), (2, 1), (18, 1), (9, 2)];
        let separate = coalesce_prefault_spans(&inputs, 4, 26, Some(3), 26).unwrap();
        assert_eq!(separate.spans, [(0, 12), (16, 4), (24, 2)]);
        let default_gap = coalesce_prefault_spans(&inputs, 4, 26, None, 26).unwrap();
        assert_eq!(default_gap.spans, [(0, 26)]);
        assert_eq!(default_gap.report.input_spans, 6);
        for (budget, expected) in [
            (0, 0),
            (3, 0),
            (4, 4),
            (23, 20),
            (25, 24),
            (26, 26),
            (30, 26),
        ] {
            let plan = coalesce_prefault_spans(&inputs, 4, 26, Some(4), budget).unwrap();
            assert_eq!(plan.report.advised_bytes, expected);
            assert_eq!(plan.report.skipped_bytes, 26 - expected);
            assert_eq!(plan.report.budget_capped, budget < 26);
        }
    }

    #[test]
    fn every_subset_of_six_pages_matches_page_by_page_reference() {
        // Odd page size and a short last page exercise non-bitmask alignment.
        for mask in 0..64 {
            let inputs: Vec<_> = (0..6)
                .rev()
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| (i * 3, 1))
                .collect();
            for gap in [0, 2, 3, 6, 15] {
                let mut selected = [false; 6];
                for &(offset, _) in &inputs {
                    selected[offset / 3] = true;
                }
                for i in 0..6 {
                    for j in i + 1..6 {
                        if selected[i] && selected[j] && (j - i - 1) * 3 <= gap {
                            selected[i..=j].fill(true);
                        }
                    }
                }
                let pages: Vec<_> = selected
                    .iter()
                    .enumerate()
                    .filter(|&(_, v)| *v)
                    .map(|(i, _)| (i * 3, if i == 5 { 1 } else { 3 }))
                    .collect();
                let total: usize = pages.iter().map(|x| x.1).sum();
                for budget in 0..=17 {
                    let plan = coalesce_prefault_spans(&inputs, 3, 16, Some(gap), budget).unwrap();
                    let mut expected = Vec::new();
                    for &(start, size) in &pages {
                        if expected.len() + size > budget {
                            break;
                        }
                        expected.extend(start..start + size);
                    }
                    let actual: Vec<_> = plan.spans.iter().flat_map(|&(s, n)| s..s + n).collect();
                    assert_eq!(actual, expected);
                    assert_eq!(plan.report.advised_bytes, actual.len());
                    assert_eq!(plan.report.skipped_bytes, total - actual.len());
                    assert_eq!(plan.report.budget_capped, total > budget);
                    assert!(plan
                        .spans
                        .windows(2)
                        .all(|w| w[0].0 + w[0].1 + gap < w[1].0));
                }
            }
        }
    }
}
