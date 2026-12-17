// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Native zero-copy inference engine consolidating:
//! - POSIX `mmap` / `madvise` with Android Bionic-safe `SC_PAGE_SIZE` (`39` on Android, `>= 4096` guard)
//! - Frustum trajectory-predictive `MADV_WILLNEED` prefetch & `MADV_DONTNEED` eviction
//! - Q4 thin spine byte accounting & quantization
//! - Pass 1 `augur.liquid-ffn-block/1` (1.58-bit ternary T-MAC LUT + Track A int8 LoRA residuals)
//! - Pass 1B `augur.liquid-ffn-base-groups/1` (`liquid_base_groups.jsonl` + `liquid_base_groups.bin`):
//!   group-wise int4 (`base_bits=4`, `(c - 7.0) * scale`) and 2-bit (`base_bits=2`, `if scale > 0 { (c - 1.5) * scale } else { 0 }`),
//!   exact `packed_sha256` & `scales_sha256` verification, row truncation to `cols`, and `W_q = W_base + W_tmac_res + TrackA_LoRA`
//! - Lossless greedy multi-token speculative verification

use crate::security::{
    assert_isolated_store_path, strict_json_parse, JsonValue, Sha256, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result};
use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr;

pub const SCHEMA_LIQUID_BLOCK: &str = "augur.liquid-ffn-block/1";
pub const SCHEMA_LIQUID_BASE_GROUPS: &str = "augur.liquid-ffn-base-groups/1";

const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

#[cfg(target_os = "android")]
const SC_PAGE_SIZE: i32 = 39;
#[cfg(not(target_os = "android"))]
const SC_PAGE_SIZE: i32 = 30;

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

/// Safe OS page size >= 4096 bytes.
pub fn os_page_size() -> usize {
    let raw = unsafe { sysconf(SC_PAGE_SIZE) };
    if raw >= 4096 && (raw as usize).is_power_of_two() {
        raw as usize
    } else {
        4096
    }
}

/// Read-only POSIX mmapped region verified with `O_NOFOLLOW` and `nlink == 1`.
pub struct VerifiedMmap {
    ptr: *mut u8,
    len: usize,
    _file: File,
    pub page_size: usize,
}

unsafe impl Send for VerifiedMmap {}
unsafe impl Sync for VerifiedMmap {}

impl VerifiedMmap {
    pub fn open_readonly(path: &Path) -> Result<Self> {
        let parent = path.parent().unwrap_or(path);
        assert_isolated_store_path(parent)?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(path)
            .map_err(|e| {
                MonolithError::new("mmap_open_failed", format!("{}: {e}", path.display()))
            })?;
        let meta = file
            .metadata()
            .map_err(|e| MonolithError::new("mmap_stat_failed", format!("{e}")))?;
        if !meta.file_type().is_file() || meta.nlink() != 1 || meta.len() == 0 {
            return Err(MonolithError::isolation_blocked(
                "mmap target must be non-empty regular single-link file",
            ));
        }
        let len = meta.len() as usize;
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
        if mapped == MAP_FAILED || mapped.is_null() {
            return Err(MonolithError::new("mmap_failed", "POSIX mmap failed"));
        }
        Ok(Self {
            ptr: mapped as *mut u8,
            len,
            _file: file,
            page_size: os_page_size(),
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Issue frustum prefetch (`MADV_WILLNEED`) over a page-aligned span.
    pub fn prefetch_range(&self, offset: usize, len: usize) -> Result<()> {
        if offset >= self.len || len == 0 {
            return Ok(());
        }
        let end = offset.saturating_add(len).min(self.len);
        let page = self.page_size.max(4096);
        let aligned_start = offset & !(page - 1);
        let aligned_len = end.saturating_sub(aligned_start);
        if aligned_len > 0 {
            let rc = unsafe {
                madvise(
                    self.ptr.add(aligned_start) as *mut c_void,
                    aligned_len,
                    MADV_WILLNEED,
                )
            };
            if rc != 0 {
                return Err(MonolithError::new(
                    "madvise_willneed_failed",
                    "MADV_WILLNEED failed",
                ));
            }
        }
        Ok(())
    }

    /// Evict cold frustum pages (`MADV_DONTNEED`) immediately.
    pub fn evict_range(&self, offset: usize, len: usize) -> Result<()> {
        if offset >= self.len || len == 0 {
            return Ok(());
        }
        let end = offset.saturating_add(len).min(self.len);
        let page = self.page_size.max(4096);
        let aligned_start = offset & !(page - 1);
        let aligned_len = end.saturating_sub(aligned_start);
        if aligned_len > 0 {
            let rc = unsafe {
                madvise(
                    self.ptr.add(aligned_start) as *mut c_void,
                    aligned_len,
                    MADV_DONTNEED,
                )
            };
            if rc != 0 {
                return Err(MonolithError::new(
                    "madvise_dontneed_failed",
                    "MADV_DONTNEED failed",
                ));
            }
        }
        Ok(())
    }
}

impl Drop for VerifiedMmap {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

/// Trajectory-predictive frustum prefetch scheduler tracking active cone IDs vs evicted cold IDs.
#[derive(Debug, Default)]
pub struct FrustumScheduler {
    pub active_blocks: HashSet<String>,
    pub prefetched_count: u64,
    pub evicted_count: u64,
}

impl FrustumScheduler {
    pub fn step_frustum(
        &mut self,
        mmap: &VerifiedMmap,
        spans: &BTreeMap<String, (usize, usize)>,
        cone_ids: &[&str],
    ) -> Result<usize> {
        let want: HashSet<String> = cone_ids.iter().map(|s| (*s).to_string()).collect();
        let to_evict: Vec<String> = self.active_blocks.difference(&want).cloned().collect();
        for id in &to_evict {
            if let Some(&(off, len)) = spans.get(id) {
                mmap.evict_range(off, len)?;
                self.evicted_count += 1;
            }
            self.active_blocks.remove(id);
        }
        for id in &want {
            if !self.active_blocks.contains(id) {
                if let Some(&(off, len)) = spans.get(id) {
                    mmap.prefetch_range(off, len)?;
                    self.prefetched_count += 1;
                }
                self.active_blocks.insert(id.clone());
            }
        }
        Ok(self.active_blocks.len())
    }
}

/// Q4 thin spine byte accounting helper.
#[derive(Debug, Clone)]
pub struct Q4SpineBudget {
    pub max_resident_bytes: usize,
    pub active_spine_bytes: usize,
}

impl Q4SpineBudget {
    pub fn new(max_resident_bytes: usize) -> Self {
        Self {
            max_resident_bytes,
            active_spine_bytes: 0,
        }
    }

    pub fn allocate(&mut self, bytes: usize) -> Result<usize> {
        let next = self.active_spine_bytes.saturating_add(bytes);
        if next > self.max_resident_bytes {
            return Err(MonolithError::new(
                "q4_spine_budget_exceeded",
                format!(
                    "requested {} exceeds ceiling {}",
                    next, self.max_resident_bytes
                ),
            ));
        }
        self.active_spine_bytes = next;
        Ok(next)
    }
}

/// Exact Pass 1B matrix entry schema inside `liquid_base_groups.jsonl` (`augur.liquid-ffn-base-groups/1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BaseGroupMatrixSpec {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub base_bits: u8,
    pub n_groups: usize,
    pub packed_offset: usize,
    pub packed_bytes: usize,
    pub scales_offset: usize,
    pub scales_bytes: usize,
    pub packed_sha256: String,
    pub scales_sha256: String,
}

/// Pass 1B block row parsed from `liquid_base_groups.jsonl`.
#[derive(Debug, Clone)]
pub struct BaseGroupBlockSpec {
    pub schema_version: String,
    pub block_id: String,
    pub layer_index: usize,
    pub group_size: usize,
    pub base_bits: u8,
    pub matrices: BTreeMap<String, BaseGroupMatrixSpec>,
}

fn json_usize(obj: &JsonValue, key: &str) -> Result<usize> {
    let raw = obj.get(key).and_then(|v| v.as_i64()).ok_or_else(|| {
        MonolithError::new("manifest_missing_int", format!("missing integer {key}"))
    })?;
    usize::try_from(raw).map_err(|_| {
        MonolithError::new(
            "manifest_negative_int",
            format!("negative integer {key}: {raw}"),
        )
    })
}

fn json_str(obj: &JsonValue, key: &str) -> Result<String> {
    obj.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| MonolithError::new("manifest_missing_str", format!("missing string {key}")))
}

/// Parse one row from `liquid_base_groups.jsonl` enforcing exact Pass 1B contract.
pub fn parse_base_groups_manifest_row(line: &str) -> Result<BaseGroupBlockSpec> {
    let v = strict_json_parse(line)?;
    let schema_version = json_str(&v, "schema_version")?;
    if schema_version != SCHEMA_LIQUID_BASE_GROUPS {
        return Err(MonolithError::new(
            "manifest_bad_schema",
            format!("expected {SCHEMA_LIQUID_BASE_GROUPS}, got {schema_version}"),
        ));
    }
    let block_id = json_str(&v, "block_id")?;
    let layer_index = json_usize(&v, "layer_index")?;
    let group_size = json_usize(&v, "group_size")?;
    if group_size != 64 && group_size != 128 {
        return Err(MonolithError::new(
            "manifest_bad_group_size",
            format!("group_size must be 64 or 128, got {group_size}"),
        ));
    }
    let base_bits_u = json_usize(&v, "base_bits")?;
    if base_bits_u != 0 && base_bits_u != 2 && base_bits_u != 4 {
        return Err(MonolithError::new(
            "manifest_bad_base_bits",
            format!("base_bits must be 0, 2, or 4, got {base_bits_u}"),
        ));
    }
    let mat_obj = v
        .get("matrices")
        .and_then(|m| m.as_obj())
        .ok_or_else(|| MonolithError::new("manifest_missing_matrices", "missing matrices map"))?;
    let mut matrices = BTreeMap::new();
    for (proj_name, mval) in mat_obj {
        let rows = json_usize(mval, "rows")?;
        let cols = json_usize(mval, "cols")?;
        let m_gs = json_usize(mval, "group_size")?;
        let m_bb = json_usize(mval, "base_bits")?;
        let n_groups = json_usize(mval, "n_groups")?;
        let expected_ng = cols.div_ceil(m_gs).max(1);
        if rows == 0
            || cols == 0
            || (m_gs != 64 && m_gs != 128)
            || (m_bb != 0 && m_bb != 2 && m_bb != 4)
            || n_groups != expected_ng
        {
            return Err(MonolithError::new(
                "manifest_matrix_dim_mismatch",
                format!("invalid matrix dims for {proj_name}"),
            ));
        }
        let packed_offset = json_usize(mval, "packed_offset")?;
        let packed_bytes = json_usize(mval, "packed_bytes")?;
        let scales_offset = json_usize(mval, "scales_offset")?;
        let scales_bytes = json_usize(mval, "scales_bytes")?;
        let packed_sha256 = json_str(mval, "packed_sha256")?;
        let scales_sha256 = json_str(mval, "scales_sha256")?;
        const MAX_TENSOR_ELEMENTS: usize = 1usize << 29;
        let total_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| MonolithError::new("manifest_dim_overflow", "rows*cols overflow"))?;
        if total_elems > MAX_TENSOR_ELEMENTS {
            return Err(MonolithError::new(
                "manifest_dim_too_large",
                "rows*cols exceeds bounded tensor cap",
            ));
        }
        let n_groups_total = rows
            .checked_mul(n_groups)
            .ok_or_else(|| MonolithError::new("manifest_dim_overflow", "rows*n_groups overflow"))?;
        let expected_scales = n_groups_total
            .checked_mul(4)
            .ok_or_else(|| MonolithError::new("manifest_dim_overflow", "scales_bytes overflow"))?;
        if scales_bytes != expected_scales {
            return Err(MonolithError::new(
                "manifest_scales_len_mismatch",
                format!("{proj_name}: scales_bytes={scales_bytes} != expected {expected_scales}"),
            ));
        }
        let cols_padded = n_groups
            .checked_mul(m_gs)
            .ok_or_else(|| MonolithError::new("manifest_dim_overflow", "cols_padded overflow"))?;
        let expected_packed = match m_bb {
            4 => rows.checked_mul(cols_padded / 2).ok_or_else(|| {
                MonolithError::new("manifest_dim_overflow", "packed_bytes 4-bit overflow")
            })?,
            2 => rows.checked_mul(cols_padded / 4).ok_or_else(|| {
                MonolithError::new("manifest_dim_overflow", "packed_bytes 2-bit overflow")
            })?,
            0 => 0,
            _ => unreachable!(),
        };
        if packed_bytes != expected_packed {
            return Err(MonolithError::new(
                "manifest_packed_len_mismatch",
                format!("{proj_name}: packed_bytes={packed_bytes} != expected {expected_packed}"),
            ));
        }
        matrices.insert(
            proj_name.clone(),
            BaseGroupMatrixSpec {
                name: proj_name.clone(),
                rows,
                cols,
                group_size: m_gs,
                base_bits: m_bb as u8,
                n_groups,
                packed_offset,
                packed_bytes,
                scales_offset,
                scales_bytes,
                packed_sha256,
                scales_sha256,
            },
        );
    }
    Ok(BaseGroupBlockSpec {
        schema_version,
        block_id,
        layer_index,
        group_size,
        base_bits: base_bits_u as u8,
        matrices,
    })
}

/// Verify SHA-256 slices in `liquid_base_groups.bin` fail-closed and dequantize `W_base`
/// truncated per row to `spec.cols` (`rows * cols` row-major f32).
pub fn dequantize_base_groups_matrix(bin: &[u8], spec: &BaseGroupMatrixSpec) -> Result<Vec<f32>> {
    let p_end = spec
        .packed_offset
        .checked_add(spec.packed_bytes)
        .ok_or_else(|| MonolithError::new("base_groups_overflow", "packed span overflow"))?;
    let s_end = spec
        .scales_offset
        .checked_add(spec.scales_bytes)
        .ok_or_else(|| MonolithError::new("base_groups_overflow", "scales span overflow"))?;
    if p_end > bin.len() || s_end > bin.len() {
        return Err(MonolithError::new(
            "base_groups_oob",
            "manifest offsets exceed bin length",
        ));
    }
    let packed = &bin[spec.packed_offset..p_end];
    let scales_raw = &bin[spec.scales_offset..s_end];

    let got_p_sha = Sha256::digest_hex(packed);
    if got_p_sha != spec.packed_sha256 {
        return Err(MonolithError::new(
            "base_groups_packed_sha256_mismatch",
            format!(
                "{}: expected {}, got {got_p_sha}",
                spec.name, spec.packed_sha256
            ),
        ));
    }
    let got_s_sha = Sha256::digest_hex(scales_raw);
    if got_s_sha != spec.scales_sha256 {
        return Err(MonolithError::new(
            "base_groups_scales_sha256_mismatch",
            format!(
                "{}: expected {}, got {got_s_sha}",
                spec.name, spec.scales_sha256
            ),
        ));
    }

    let scale_elems = spec
        .rows
        .checked_mul(spec.n_groups)
        .ok_or_else(|| MonolithError::new("base_groups_overflow", "rows*n_groups overflow"))?;
    let out_elems = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| MonolithError::new("base_groups_overflow", "rows*cols overflow"))?;
    let mut scales = Vec::with_capacity(scale_elems);
    for ch in scales_raw.as_chunks::<4>().0 {
        let f = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        if !f.is_finite() {
            return Err(MonolithError::new(
                "base_groups_nan_scale",
                "non-finite f32 scale",
            ));
        }
        scales.push(f);
    }

    let mut out = vec![0.0f32; out_elems];
    if spec.base_bits == 0 {
        return Ok(out);
    }

    let cols_padded = spec
        .n_groups
        .checked_mul(spec.group_size)
        .ok_or_else(|| MonolithError::new("base_groups_overflow", "cols_padded overflow"))?;
    if spec.base_bits == 4 {
        let row_packed_len = cols_padded / 2;
        for r in 0..spec.rows {
            let rp = &packed[r * row_packed_len..(r + 1) * row_packed_len];
            let rs = &scales[r * spec.n_groups..(r + 1) * spec.n_groups];
            for c in 0..spec.cols {
                let g = c / spec.group_size;
                let s = rs[g];
                let b = rp[c / 2];
                let code = if (c & 1) == 0 {
                    b & 0x0f
                } else {
                    (b >> 4) & 0x0f
                };
                out[r * spec.cols + c] = (code as f32 - 7.0) * s;
            }
        }
    } else if spec.base_bits == 2 {
        let row_packed_len = cols_padded / 4;
        for r in 0..spec.rows {
            let rp = &packed[r * row_packed_len..(r + 1) * row_packed_len];
            let rs = &scales[r * spec.n_groups..(r + 1) * spec.n_groups];
            for c in 0..spec.cols {
                let g = c / spec.group_size;
                let s = rs[g];
                let b = rp[c / 4];
                let k = c % 4;
                let code = (b >> (2 * k)) & 0x03;
                out[r * spec.cols + c] = if s > 0.0 {
                    (code as f32 - 1.5) * s
                } else {
                    0.0
                };
            }
        }
    }
    Ok(out)
}

/// Compose `W_q = W_base + W_tmac_res + TrackA_LoRA` (`rows * cols` row-major).
pub fn compose_w_q_residual(
    w_base: &[f32],
    w_tmac_res: Option<&[f32]>,
    track_a_lora: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let n = w_base.len();
    let mut out = w_base.to_vec();
    if let Some(tmac) = w_tmac_res {
        if tmac.len() != n {
            return Err(MonolithError::new(
                "compose_dim_mismatch",
                "w_tmac_res len mismatch",
            ));
        }
        for (dst, &v) in out.iter_mut().zip(tmac.iter()) {
            *dst += v;
        }
    }
    if let Some(lora) = track_a_lora {
        if lora.len() != n {
            return Err(MonolithError::new(
                "compose_dim_mismatch",
                "track_a_lora len mismatch",
            ));
        }
        for (dst, &v) in out.iter_mut().zip(lora.iter()) {
            *dst += v;
        }
    }
    Ok(out)
}

/// Pass 1 1.58-bit ternary T-MAC 256-entry LUT matvec (2 bits/trit: code in {0,1,2} -> {-1,0,+1}).
pub fn eval_tmac_lut_matvec(
    packed: &[u8],
    row_scales: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if cols == 0 || !cols.is_multiple_of(4) || x.len() != cols || row_scales.len() != rows {
        return Err(MonolithError::new(
            "tmac_invalid_dims",
            "tmac dim or scale mismatch",
        ));
    }
    let groups = cols / 4;
    if packed.len() != rows * groups {
        return Err(MonolithError::new(
            "tmac_packed_mismatch",
            "tmac byte buffer length mismatch",
        ));
    }
    let mut lut = vec![0.0f32; groups * 256];
    for g in 0..groups {
        let t0 = [-x[g * 4], 0.0, x[g * 4]];
        let t1 = [-x[g * 4 + 1], 0.0, x[g * 4 + 1]];
        let t2 = [-x[g * 4 + 2], 0.0, x[g * 4 + 2]];
        let t3 = [-x[g * 4 + 3], 0.0, x[g * 4 + 3]];
        let base = g * 256;
        for (c0, v0) in t0.iter().enumerate() {
            for (c1, v1) in t1.iter().enumerate() {
                for (c2, v2) in t2.iter().enumerate() {
                    for (c3, v3) in t3.iter().enumerate() {
                        lut[base + (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6))] =
                            *v0 + *v1 + *v2 + *v3;
                    }
                }
            }
        }
    }
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let s = row_scales[r];
        let mut sum = 0.0f32;
        for (g, &b) in packed[r * groups..(r + 1) * groups].iter().enumerate() {
            if (b & 0x03) == 3
                || ((b >> 2) & 0x03) == 3
                || ((b >> 4) & 0x03) == 3
                || ((b >> 6) & 0x03) == 3
            {
                return Err(MonolithError::new(
                    "tmac_invalid_trit_code",
                    "reserved trit code 3 disallowed",
                ));
            }
            sum += lut[g * 256 + b as usize];
        }
        out[r] = sum * s;
    }
    Ok(out)
}

/// Track A int8 factored micro-LoRA residual `((x @ A^T) * scale_a) @ (B^T * scale_b)`.
#[expect(clippy::too_many_arguments, reason = "preserve public call signature")]
pub fn eval_lora_int8_residual(
    a_i8: &[i8],
    b_i8: &[i8],
    scale_a: f32,
    scale_b: f32,
    x: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> Result<Vec<f32>> {
    if rank == 0 || x.len() != cols || a_i8.len() != rank * cols || b_i8.len() != rows * rank {
        return Err(MonolithError::new(
            "lora_invalid_dims",
            "LoRA dimension mismatch",
        ));
    }
    let mut hidden = vec![0.0f32; rank];
    for k in 0..rank {
        let mut h = 0.0f32;
        for c in 0..cols {
            h += (a_i8[k * cols + c] as f32) * scale_a * x[c];
        }
        hidden[k] = h;
    }
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut y = 0.0f32;
        for k in 0..rank {
            y += (b_i8[r * rank + k] as f32) * scale_b * hidden[k];
        }
        out[r] = y;
    }
    Ok(out)
}

/// Lossless greedy multi-token speculative verification.
pub fn verify_speculative_draft_lossless(
    target_logits_seq: &[Vec<f32>],
    draft_tokens: &[usize],
) -> Result<(Vec<usize>, usize)> {
    if target_logits_seq.len() != draft_tokens.len() + 1 {
        return Err(MonolithError::new(
            "spec_len_mismatch",
            "expected len(target_logits_seq) == len(draft_tokens) + 1",
        ));
    }
    let mut accepted = Vec::with_capacity(draft_tokens.len() + 1);
    let mut matched_drafts = 0usize;
    for (idx, &draft_tok) in draft_tokens.iter().enumerate() {
        let target_tok = argmax_f32(&target_logits_seq[idx])?;
        if target_tok == draft_tok {
            accepted.push(draft_tok);
            matched_drafts += 1;
        } else {
            accepted.push(target_tok);
            return Ok((accepted, matched_drafts));
        }
    }
    let bonus = argmax_f32(&target_logits_seq[draft_tokens.len()])?;
    accepted.push(bonus);
    Ok((accepted, matched_drafts))
}

pub fn argmax_f32(vals: &[f32]) -> Result<usize> {
    if vals.is_empty() {
        return Err(MonolithError::new("argmax_empty", "empty logits"));
    }
    let mut best_i = 0usize;
    let mut best_v = vals[0];
    if !best_v.is_finite() {
        return Err(MonolithError::new("argmax_nan", "non-finite logit"));
    }
    for (i, &v) in vals.iter().enumerate().skip(1) {
        if !v.is_finite() {
            return Err(MonolithError::new("argmax_nan", "non-finite logit"));
        }
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    Ok(best_i)
}

/// Validate a manifest JSON row matches either `augur.liquid-ffn-block/1` or `augur.liquid-ffn-base-groups/1`.
pub fn parse_liquid_manifest_row(line: &str) -> Result<JsonValue> {
    let v = strict_json_parse(line)?;
    let schema = v
        .get("schema")
        .or_else(|| v.get("schema_version"))
        .and_then(|s| s.as_str())
        .ok_or_else(|| MonolithError::new("manifest_missing_schema", "missing schema"))?;
    if schema != SCHEMA_LIQUID_BLOCK && schema != SCHEMA_LIQUID_BASE_GROUPS {
        return Err(MonolithError::new(
            "manifest_unsupported_schema",
            format!("unsupported schema: {schema}"),
        ));
    }
    Ok(v)
}
