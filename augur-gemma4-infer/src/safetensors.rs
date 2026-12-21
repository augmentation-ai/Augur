// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-copy memory-mapped SafeTensors reader (single-file or `model.safetensors.index.json` sharded)
//! supporting `F32`, `F16`, and `BF16`, plus Gemma-4 `model.language_model.*` / `model.*` lookup.

use crate::mmap::MmapFile;
use crate::security::{
    path_exists_nofollow, read_regular_nofollow_capped, strict_json_parse, validate_dir_nofollow,
};
use crate::{InferError, Result};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
}

impl DType {
    pub fn elem_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            other => Err(InferError::new("unsupported_dtype", format!("unsupported SafeTensors dtype: {other}"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct SafeTensorsStore {
    shards: Vec<MmapFile>,
    tensors: BTreeMap<String, TensorMeta>,
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let mant = (bits as u32) & 0x03ff;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1f {
        let f_mant = mant << 13;
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

impl SafeTensorsStore {
    pub fn open_hf_dir(hf_dir: &Path) -> Result<Self> {
        let dir = validate_dir_nofollow(hf_dir)?;
        let single = dir.join("model.safetensors");
        let index = dir.join("model.safetensors.index.json");

        let shard_names: Vec<String> = if path_exists_nofollow(&single)? {
            vec!["model.safetensors".to_string()]
        } else if path_exists_nofollow(&index)? {
            let raw = String::from_utf8(read_regular_nofollow_capped(&index, 32 * 1024 * 1024)?)
                .map_err(|_| InferError::new("index_utf8", "model.safetensors.index.json not UTF-8"))?;
            let parsed = strict_json_parse(&raw)?;
            let wm = parsed
                .get("weight_map")
                .and_then(|v| v.as_obj())
                .ok_or_else(|| InferError::new("index_missing_weight_map", "missing weight_map"))?;
            let mut set = std::collections::BTreeSet::new();
            for v in wm.values() {
                let s = v
                    .as_str()
                    .ok_or_else(|| InferError::new("index_bad_shard", "non-string shard name"))?;
                if s.contains('/') || s.contains("..") {
                    return Err(InferError::policy("index_unsafe_shard", format!("unsafe shard name: {s}")));
                }
                set.insert(s.to_string());
            }
            if set.is_empty() {
                return Err(InferError::new("index_empty", "weight_map has zero shards"));
            }
            set.into_iter().collect()
        } else {
            return Err(InferError::new(
                "missing_safetensors",
                format!("neither model.safetensors nor model.safetensors.index.json found in {}", dir.display()),
            ));
        };

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors = BTreeMap::new();

        for (shard_idx, rel) in shard_names.iter().enumerate() {
            let mmap = MmapFile::open_readonly(&dir.join(rel))?;
            let bytes = mmap.as_slice();
            if bytes.len() < 8 {
                return Err(InferError::new("safetensors_short", format!("{rel}: < 8 bytes")));
            }
            let hdr_len_u64 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let hdr_len = usize::try_from(hdr_len_u64)
                .map_err(|_| InferError::new("safetensors_hdr_overflow", "header len overflow"))?;
            let data_base = 8usize
                .checked_add(hdr_len)
                .ok_or_else(|| InferError::new("safetensors_hdr_overflow", "header end overflow"))?;
            if data_base > bytes.len() || hdr_len > 64 * 1024 * 1024 {
                return Err(InferError::new("safetensors_bad_hdr_len", format!("{rel}: invalid header len {hdr_len}")));
            }
            let hdr_str = std::str::from_utf8(&bytes[8..data_base])
                .map_err(|_| InferError::new("safetensors_hdr_utf8", format!("{rel}: header not UTF-8")))?;
            let hdr_json = strict_json_parse(hdr_str)?;
            let obj = hdr_json
                .as_obj()
                .ok_or_else(|| InferError::new("safetensors_hdr_not_obj", "header must be JSON object"))?;

            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype_s = val
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| InferError::new("safetensors_missing_dtype", format!("{name}: missing dtype")))?;
                let dtype = DType::from_str(dtype_s)?;
                let shape_arr = val
                    .get("shape")
                    .and_then(|v| v.as_arr())
                    .ok_or_else(|| InferError::new("safetensors_missing_shape", format!("{name}: missing shape")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                let mut elems: usize = 1;
                for dim_v in shape_arr {
                    let d = dim_v
                        .as_u64()
                        .ok_or_else(|| InferError::new("safetensors_bad_dim", format!("{name}: invalid dim")))?
                        as usize;
                    elems = elems
                        .checked_mul(d)
                        .ok_or_else(|| InferError::new("safetensors_shape_overflow", format!("{name}: shape overflow")))?;
                    shape.push(d);
                }
                let offs = val
                    .get("data_offsets")
                    .and_then(|v| v.as_arr())
                    .ok_or_else(|| InferError::new("safetensors_missing_offsets", format!("{name}: missing data_offsets")))?;
                if offs.len() != 2 {
                    return Err(InferError::new("safetensors_bad_offsets", format!("{name}: data_offsets len != 2")));
                }
                let start = offs[0]
                    .as_u64()
                    .ok_or_else(|| InferError::new("safetensors_bad_offsets", format!("{name}: bad start")))?
                    as usize;
                let end = offs[1]
                    .as_u64()
                    .ok_or_else(|| InferError::new("safetensors_bad_offsets", format!("{name}: bad end")))?
                    as usize;
                let expected_bytes = elems
                    .checked_mul(dtype.elem_bytes())
                    .ok_or_else(|| InferError::new("safetensors_bytes_overflow", format!("{name}: bytes overflow")))?;
                if end < start || end - start != expected_bytes {
                    return Err(InferError::new(
                        "safetensors_size_mismatch",
                        format!("{name}: offset span {} != expected {expected_bytes}", end.saturating_sub(start)),
                    ));
                }
                let abs_start = data_base
                    .checked_add(start)
                    .ok_or_else(|| InferError::new("safetensors_offset_overflow", "abs_start overflow"))?;
                let abs_end = data_base
                    .checked_add(end)
                    .ok_or_else(|| InferError::new("safetensors_offset_overflow", "abs_end overflow"))?;
                if abs_end > bytes.len() {
                    return Err(InferError::new(
                        "safetensors_oob",
                        format!("{name}: {abs_end} > file len {}", bytes.len()),
                    ));
                }
                tensors.insert(
                    name.clone(),
                    TensorMeta {
                        shard_idx,
                        dtype,
                        shape,
                        data_start: abs_start,
                        data_end: abs_end,
                    },
                );
            }
            shards.push(mmap);
        }

        Ok(Self { shards, tensors })
    }

    pub fn resolve_name(&self, candidates: &[&str]) -> Result<&str> {
        for &c in candidates {
            if self.tensors.contains_key(c) {
                return Ok(self.tensors.get_key_value(c).unwrap().0.as_str());
            }
        }
        Err(InferError::new(
            "tensor_not_found",
            format!("none of tensor candidates found: {}", candidates.join(", ")),
        ))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub(crate) fn raw(&self, name: &str) -> Result<&[u8]> {
        let m = self.meta(name)?;
        Ok(&self.shards[m.shard_idx].as_slice()[m.data_start..m.data_end])
    }

    pub(crate) fn fingerprint(&self, sha: &mut crate::security::Sha256) {
        for shard in &self.shards {
            sha.update(&(shard.len() as u64).to_le_bytes());
            sha.update(shard.as_slice());
        }
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| InferError::new("tensor_not_found", format!("missing tensor '{name}'")))
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let raw = &self.shards[m.shard_idx].as_slice()[m.data_start..m.data_end];
        decode_slice_to_f32(raw, m.dtype)
    }

    /// Reads row `row_idx` of a 2D `[rows, cols]` tensor directly from the mmap slice without loading the full matrix.
    pub fn read_row_f32(&self, name: &str, row_idx: usize) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 {
            return Err(InferError::new("tensor_not_2d", format!("{name} shape {:?} is not 2D", m.shape)));
        }
        let rows = m.shape[0];
        let cols = m.shape[1];
        if row_idx >= rows {
            return Err(InferError::new(
                "row_oob",
                format!("{name}: row {row_idx} >= rows {rows}"),
            ));
        }
        let eb = m.dtype.elem_bytes();
        let row_bytes = cols * eb;
        let start = m.data_start + row_idx * row_bytes;
        let end = start + row_bytes;
        let raw = &self.shards[m.shard_idx].as_slice()[start..end];
        decode_slice_to_f32(raw, m.dtype)
    }

    /// Reads a 2D `[expected_rows, expected_cols]` tensor and validates its exact shape and length.
    pub fn read_checked_2d_f32(
        &self,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 || m.shape[0] != expected_rows || m.shape[1] != expected_cols {
            return Err(InferError::new(
                "tensor_shape_mismatch",
                format!(
                    "{name}: shape {:?} != expected [{expected_rows}, {expected_cols}]",
                    m.shape
                ),
            ));
        }
        let expected_len = expected_rows
            .checked_mul(expected_cols)
            .ok_or_else(|| InferError::new("tensor_len_overflow", "rows*cols overflow"))?;
        let vals = self.read_f32_vec(name)?;
        if vals.len() != expected_len {
            return Err(InferError::new(
                "tensor_len_mismatch",
                format!("{name}: len {} != expected {expected_len}", vals.len()),
            ));
        }
        Ok(vals)
    }

    /// Computes `y = W * x` where `W` is `[expected_rows, x.len()]` directly over the mmap slice.
    pub fn matvec_checked_f32(
        &self,
        name: &str,
        x: &[f32],
        expected_rows: usize,
    ) -> Result<Vec<f32>> {
        self.matvec_checked_f32_threads(name, x, expected_rows, 1)
    }

    /// Multi-threaded row-chunked `y = W * x` (`per-row reduction order identical across threads`).
    pub fn matvec_checked_f32_threads(
        &self,
        name: &str,
        x: &[f32],
        expected_rows: usize,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 || m.shape[0] != expected_rows {
            return Err(InferError::new(
                "matvec_rows_mismatch",
                format!(
                    "{name}: shape {:?} expected rows == {expected_rows}",
                    m.shape
                ),
            ));
        }
        self.matvec_f32_threads(name, x, threads)
    }

    /// Computes `y = W * x` where `W` is `[rows, cols]` directly over the mmap slice (O(cols) temp RAM).
    pub fn matvec_f32(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.matvec_f32_threads(name, x, 1)
    }

    /// Multi-threaded row-chunked `y = W * x` (`per-row reduction order identical across threads`).
    pub fn matvec_f32_threads(&self, name: &str, x: &[f32], threads: usize) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 {
            return Err(InferError::new("tensor_not_2d", format!("{name} shape {:?} is not 2D", m.shape)));
        }
        let rows = m.shape[0];
        let cols = m.shape[1];
        if x.len() != cols {
            return Err(InferError::new(
                "matvec_dim_mismatch",
                format!("{name}: expected x.len() == {cols}, got {}", x.len()),
            ));
        }
        let raw = &self.shards[m.shard_idx].as_slice()[m.data_start..m.data_end];
        let mut out = vec![0.0f32; rows];
        let eff_threads = threads.clamp(1, 64).min(rows.max(1));
        if eff_threads > 1 && rows >= 32 {
            let chunk_rows = rows.div_ceil(eff_threads);
            let dtype = m.dtype;
            let queue = std::sync::Mutex::new(out.chunks_mut(chunk_rows).enumerate());
            std::thread::scope(|s| {
                for _ in 1..eff_threads {
                    let _ = std::thread::Builder::new().spawn_scoped(s, || {
                        loop {
                            let next = { queue.lock().unwrap().next() };
                            let Some((chunk_idx, chunk)) = next else { break };
                            matvec_rows_slice(raw, dtype, cols, x, chunk_idx * chunk_rows, chunk);
                        }
                    });
                }
                loop {
                    let next = { queue.lock().unwrap().next() };
                    let Some((chunk_idx, chunk)) = next else { break };
                    matvec_rows_slice(raw, dtype, cols, x, chunk_idx * chunk_rows, chunk);
                }
            });
        } else {
            matvec_rows_slice(raw, m.dtype, cols, x, 0, &mut out);
        }
        Ok(out)
    }
}

pub(crate) fn matvec_rows_slice(
    raw: &[u8],
    dtype: DType,
    cols: usize,
    x: &[f32],
    start_row: usize,
    out: &mut [f32],
) {
    match dtype {
        DType::F32 => {
            let row_bytes = cols * 4;
            for (local_r, out_slot) in out.iter_mut().enumerate() {
                let r = start_row + local_r;
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                *out_slot = dot_f32_bytes(row, x);
            }
        }
        DType::BF16 => {
            let row_bytes = cols * 2;
            for (local_r, out_slot) in out.iter_mut().enumerate() {
                let r = start_row + local_r;
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                *out_slot = dot_bf16_bytes(row, x);
            }
        }
        DType::F16 => {
            let row_bytes = cols * 2;
            for (local_r, out_slot) in out.iter_mut().enumerate() {
                let r = start_row + local_r;
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                *out_slot = dot_f16_bytes(row, x);
            }
        }
    }
}

#[inline]
pub fn dot_f32_bytes(row: &[u8], x: &[f32]) -> f32 {
    let expected = x.len().checked_mul(4).expect("dot_f32_bytes size overflow");
    assert_eq!(
        row.len(),
        expected,
        "dot_f32_bytes length mismatch: row={} expected={expected}",
        row.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_bytes_avx2(row, x) };
        }
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        let w0 = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap());
        let w1 = f32::from_le_bytes(row[c * 4 + 4..c * 4 + 8].try_into().unwrap());
        let w2 = f32::from_le_bytes(row[c * 4 + 8..c * 4 + 12].try_into().unwrap());
        let w3 = f32::from_le_bytes(row[c * 4 + 12..c * 4 + 16].try_into().unwrap());
        a0 += w0 * x[c];
        a1 += w1 * x[c + 1];
        a2 += w2 * x[c + 2];
        a3 += w3 * x[c + 3];
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
        let w = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap());
        acc += w * xv;
    }
    acc
}

#[inline]
pub fn dot_bf16_bytes(row: &[u8], x: &[f32]) -> f32 {
    let expected = x.len().checked_mul(2).expect("dot_bf16_bytes size overflow");
    assert_eq!(
        row.len(),
        expected,
        "dot_bf16_bytes length mismatch: row={} expected={expected}",
        row.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_bf16_bytes_avx2(row, x) };
        }
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        let b = c * 2;
        a0 += bf16_to_f32(u16::from_le_bytes([row[b], row[b + 1]])) * x[c];
        a1 += bf16_to_f32(u16::from_le_bytes([row[b + 2], row[b + 3]])) * x[c + 1];
        a2 += bf16_to_f32(u16::from_le_bytes([row[b + 4], row[b + 5]])) * x[c + 2];
        a3 += bf16_to_f32(u16::from_le_bytes([row[b + 6], row[b + 7]])) * x[c + 3];
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        acc += bf16_to_f32(bits) * xv;
    }
    acc
}

#[inline]
pub fn dot_f16_bytes(row: &[u8], x: &[f32]) -> f32 {
    let expected = x.len().checked_mul(2).expect("dot_f16_bytes size overflow");
    assert_eq!(
        row.len(),
        expected,
        "dot_f16_bytes length mismatch: row={} expected={expected}",
        row.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f16_bytes_avx2(row, x) };
        }
    }
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        let b = c * 2;
        a0 += f16_to_f32(u16::from_le_bytes([row[b], row[b + 1]])) * x[c];
        a1 += f16_to_f32(u16::from_le_bytes([row[b + 2], row[b + 3]])) * x[c + 1];
        a2 += f16_to_f32(u16::from_le_bytes([row[b + 4], row[b + 5]])) * x[c + 2];
        a3 += f16_to_f32(u16::from_le_bytes([row[b + 6], row[b + 7]])) * x[c + 3];
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        acc += f16_to_f32(bits) * xv;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let sum = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(sum)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc = _mm256_setzero_ps();
        let rp = row.as_ptr() as *const f32;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let w = _mm256_loadu_ps(rp.add(off));
            let xv = _mm256_loadu_ps(xp.add(off));
            acc = _mm256_fmadd_ps(w, xv, acc);
        }
        hsum256_ps(acc)
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let w = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap());
        sum += w * xv;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc = _mm256_setzero_ps();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let v16 = _mm_loadu_si128(rp.add(i));
            let v32 = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v16));
            let w = _mm256_castsi256_ps(v32);
            let xv = _mm256_loadu_ps(xp.add(off));
            acc = _mm256_fmadd_ps(w, xv, acc);
        }
        hsum256_ps(acc)
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += bf16_to_f32(bits) * xv;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc = _mm256_setzero_ps();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let v16 = _mm_loadu_si128(rp.add(i));
            let w = _mm256_cvtph_ps(v16);
            let xv = _mm256_loadu_ps(xp.add(off));
            acc = _mm256_fmadd_ps(w, xv, acc);
        }
        hsum256_ps(acc)
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += f16_to_f32(bits) * xv;
    }
    sum
}

fn decode_slice_to_f32(raw: &[u8], dtype: DType) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            let (chunks, _) = raw.as_chunks::<4>();
            Ok(chunks.iter().map(|ch| f32::from_le_bytes(*ch)).collect())
        }
        DType::BF16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            Ok(chunks.iter().map(|ch| bf16_to_f32(u16::from_le_bytes(*ch))).collect())
        }
        DType::F16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            Ok(chunks.iter().map(|ch| f16_to_f32(u16::from_le_bytes(*ch))).collect())
        }
    }
}
