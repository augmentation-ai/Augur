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
    pub(crate) q4_full: bool,
    index: Option<dense::Index>,
    packed: BTreeMap<String, dense::Matrix>,
    vectors: BTreeMap<String, std::sync::Arc<[f32]>>,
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
    pub(crate) fn release_source_maps(&mut self) {
        if self.index.is_some() {
            self.shards.clear();
        }
    }
    pub(crate) fn detached(&self) -> bool {
        self.shards.is_empty()
    }

    pub(crate) fn bind_shards(&self, hash: &mut crate::security::Sha256) {
        for shard in &self.shards {
            hash.update(&(shard.len() as u64).to_le_bytes());
            hash.update(shard.as_slice());
        }
    }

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

        Ok(Self {
            shards,
            tensors,
            q4_full: false,
            index: None,
            packed: BTreeMap::new(),
            vectors: BTreeMap::new(),
        })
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

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| InferError::new("tensor_not_found", format!("missing tensor '{name}'")))
    }

    fn source_bytes(&self, m: &TensorMeta) -> Result<&[u8]> {
        self.shards.get(m.shard_idx)
            .and_then(|shard| shard.as_slice().get(m.data_start..m.data_end))
            .ok_or_else(dense::invalid)
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        if self.index.is_some() {
            return self
                .vectors
                .get(name)
                .map(|v| v.to_vec())
                .ok_or_else(dense::invalid);
        }
        let m = self.meta(name)?;
        let raw = self.source_bytes(m)?;
        decode_slice_to_f32(raw, m.dtype)
    }

    /// Reads row `row_idx` of a 2D `[rows, cols]` tensor directly from the mmap slice without loading the full matrix.
    pub fn read_row_f32(&self, name: &str, row_idx: usize) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.read_row_into(name, row_idx, &mut out)?;
        Ok(out)
    }
    pub(crate) fn read_row_into(
        &self,
        name: &str,
        row_idx: usize,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 {
            return Err(InferError::new(
                "tensor_not_2d",
                format!("{name} shape {:?} is not 2D", m.shape),
            ));
        }
        let rows = m.shape[0];
        let cols = m.shape[1];
        if row_idx >= rows {
            return Err(InferError::new(
                "row_oob",
                format!("{name}: row {row_idx} >= rows {rows}"),
            ));
        }
        if let Some(index) = &self.index {
            let matrix = self.packed.get(name).ok_or_else(dense::invalid)?;
            let id = if name == index.name {
                index.reverse[row_idx]
            } else {
                row_idx
            };
            matrix.unpack(id, out);
            return Ok(());
        }
        if m.shard_idx == usize::MAX {
            self.packed.get(name).ok_or_else(dense::invalid)?.unpack(row_idx, out);
            return Ok(());
        }
        let eb = m.dtype.elem_bytes();
        let row_bytes = cols * eb;
        let start = row_idx * row_bytes;
        let raw = self.source_bytes(m)?.get(start..start + row_bytes).ok_or_else(dense::invalid)?;
        out.clear();
        out.extend((0..cols).map(|i| dense::read_number(raw, m.dtype, i)));
        Ok(())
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

    /// Persistent-pool row-chunked `y = W * x` (`per-row reduction order identical across threads`).
    pub fn matvec_checked_f32_with_pool(
        &self,
        name: &str,
        x: &[f32],
        expected_rows: usize,
        pool: Option<&crate::WorkerPool>,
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
        self.matvec_f32_with_pool(name, x, pool, threads)
    }

    /// Computes `outs[t] = W * xs[t]` across a batch of vectors sharing `W` in L1/L2 cache
    /// with lock-free atomic row-chunk partitioning and bit-exact per-row equivalence.
    pub fn matvec_checked_batch_f32_with_pool(
        &self,
        name: &str,
        xs: &[&[f32]],
        expected_rows: usize,
        expected_cols: usize,
        pool: Option<&crate::WorkerPool>,
        threads: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 || m.shape[0] != expected_rows || m.shape[1] != expected_cols {
            return Err(InferError::new(
                "matvec_rows_mismatch",
                format!(
                    "{name}: shape {:?} != [{expected_rows}, {expected_cols}]",
                    m.shape
                ),
            ));
        }
        for (bi, x) in xs.iter().enumerate() {
            if x.len() != expected_cols {
                return Err(InferError::new(
                    "matvec_dim_mismatch",
                    format!(
                        "{name}: batch[{bi}] expected len {expected_cols}, got {}",
                        x.len()
                    ),
                ));
            }
        }
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(index) = &self.index {
            let m = self.packed.get(name).ok_or_else(dense::invalid)?;
            let mut rows = m.batch(xs, pool, threads)?;
            if name == index.name {
                for row in &mut rows {
                    index.restore(row);
                }
            }
            return Ok(rows);
        }
        if self.q4_full {
            if let Some(matrix) = self.packed.get(name) {
                let mut ys = matrix.batch(xs, pool, threads)?;
                if matrix.head {
                    let raw = self.source_bytes(m)?;
                    for (x, y) in xs.iter().zip(&mut ys) {
                        matrix.refine(raw, m.dtype, x, y);
                    }
                }
                return Ok(ys);
            }
        }
        if self.packed.get(name).is_some_and(dense::Matrix::useful) {
            let mut a = Activation::default();
            return xs
                .iter()
                .map(|x| {
                    let mut out = Vec::new();
                    self.project_into(name, x, expected_rows, pool, threads, &mut a, &mut out)?;
                    Ok(out)
                })
                .collect();
        }
        if xs.len() == 1 {
            return Ok(vec![self.matvec_f32_with_pool(name, xs[0], pool, threads)?]);
        }
        let rows = m.shape[0];
        let cols = m.shape[1];
        let raw = self.source_bytes(m)?;
        let dtype = m.dtype;
        let row_bytes = match dtype {
            DType::F32 => cols * 4,
            DType::BF16 | DType::F16 => cols * 2,
        };
        let mut outs: Vec<Vec<f32>> = xs.iter().map(|_| vec![0.0f32; rows]).collect();
        let out_ptrs: Vec<crate::SyncMutF32Ptr> = outs
            .iter_mut()
            .map(|o| crate::SyncMutF32Ptr::from_slice(o))
            .collect();
        let eff = pool
            .map(|p| p.effective_threads())
            .unwrap_or(threads)
            .clamp(1, 64);
        let chunk_rows = rows.div_ceil(eff * 4).clamp(16, 64);
        crate::parallel_for_row_chunks(rows, chunk_rows, pool, threads, |start, end| {
            for r in start..end {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                if matches!(dtype, DType::BF16) {
                    let mut first = 0;
                    while first < xs.len() {
                        macro_rules! run {
                            ($b:literal) => {{
                                let values = crate::liquid::tile_dot::<
                                    $b,
                                    { crate::liquid::BFLOAT },
                                >(row, &xs[first..], 0, cols)?;
                                for (j, val) in values.into_iter().enumerate() {
                                    // SAFETY: workers own disjoint output row ranges.
                                    (unsafe { out_ptrs[first + j].slice_mut(start, end) })
                                        [r - start] = val as f32;
                                }
                                first += $b;
                            }};
                        }
                        match xs.len() - first {
                            8.. => run!(8),
                            4.. => run!(4),
                            2.. => run!(2),
                            _ => run!(1),
                        }
                    }
                    continue;
                }
                let d_fn = match dtype {
                    DType::F32 => dot_f32_bytes,
                    DType::BF16 => dot_bf16_bytes,
                    DType::F16 => dot_f16_bytes,
                };
                for (bi, x) in xs.iter().enumerate() {
                    let val = d_fn(row, x);
                    // SAFETY: `[start..end)` is disjoint per worker claim from `parallel_for_row_chunks`.
                    let slice = unsafe { out_ptrs[bi].slice_mut(start, end) };
                    slice[r - start] = val;
                }
            }
            Ok(())
        })?;
        Ok(outs)
    }

    /// Computes `y = W * x` where `W` is `[rows, cols]` directly over the mmap slice (O(cols) temp RAM).
    pub fn matvec_f32(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.matvec_f32_threads(name, x, 1)
    }

    /// Multi-threaded row-chunked `y = W * x` (`per-row reduction order identical across threads`).
    pub fn matvec_f32_threads(&self, name: &str, x: &[f32], threads: usize) -> Result<Vec<f32>> {
        self.matvec_f32_with_pool(name, x, None, threads)
    }

    /// Row-chunked `y = W * x` reusing a persistent `WorkerPool` when supplied.
    pub fn matvec_f32_with_pool(
        &self,
        name: &str,
        x: &[f32],
        pool: Option<&crate::WorkerPool>,
        threads: usize,
    ) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        if m.shape.len() != 2 {
            return Err(InferError::new(
                "tensor_not_2d",
                format!("{name} shape {:?} is not 2D", m.shape),
            ));
        }
        let rows = m.shape[0];
        let cols = m.shape[1];
        if x.len() != cols {
            return Err(InferError::new(
                "matvec_dim_mismatch",
                format!("{name}: expected x.len() == {cols}, got {}", x.len()),
            ));
        }
        let mut out = Vec::new();
        self.project_into(
            name,
            x,
            rows,
            pool,
            threads,
            &mut Activation::default(),
            &mut out,
        )?;
        Ok(out)
    }

    pub(crate) fn layer_names(&self, count: usize) -> Vec<BTreeMap<String, String>> {
        let mut names = vec![BTreeMap::new(); count];
        for prefix in ["model.layers.", "model.language_model.layers."] {
            for name in self.tensors.keys() {
                let Some((num, suffix)) = name.strip_prefix(prefix).and_then(|s| s.split_once('.'))
                else {
                    continue;
                };
                let Ok(l) = num.parse::<usize>() else {
                    continue;
                };
                if l < count && num == l.to_string() {
                    names[l].insert(suffix.to_owned(), name.clone());
                }
            }
        }
        names
    }

    pub(crate) fn prepare_vectors(&mut self) -> Result<()> {
        for (name, meta) in &self.tensors {
            if meta.shape.len() == 1 && meta.shape[0] <= 65536 {
                self.vectors
                    .insert(name.clone(), self.read_f32_vec(name)?.into());
            }
        }
        Ok(())
    }
    pub(crate) fn vector(&self, name: &str) -> Result<std::sync::Arc<[f32]>> {
        match self.vectors.get(name) {
            Some(data) => Ok(data.clone()),
            None => Ok(self.read_f32_vec(name)?.into()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_into(
        &self,
        name: &str,
        x: &[f32],
        rows: usize,
        pool: Option<&crate::WorkerPool>,
        threads: usize,
        a: &mut Activation,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let m = self.meta(name)?;
        let cols = x.len();
        if m.shape != [rows, cols] {
            return Err(InferError::new(
                "matvec_rows_mismatch",
                "projection shape mismatch",
            ));
        }
        out.resize(rows, 0.);
        if let Some(index) = &self.index {
            let m = self.packed.get(name).ok_or_else(dense::invalid)?;
            m.project(x, a, out, pool, threads)?;
            if name == index.name {
                index.restore(out);
            }
            return Ok(());
        }
        if let Some(matrix) = self.packed.get(name).filter(|m| self.q4_full || m.useful()) {
            matrix.project(x, a, out, pool, threads)?;
            if matrix.head {
                let raw = self.source_bytes(m)?;
                matrix.refine(raw, m.dtype, x, out);
            }
            return Ok(());
        }
        let raw = self.source_bytes(m)?;
        let dtype = m.dtype;
        let out_ptr = crate::SyncMutF32Ptr::from_slice(out);
        let eff = pool
            .map(|p| p.effective_threads())
            .unwrap_or(threads)
            .clamp(1, 64);
        let chunk_rows = rows.div_ceil(eff * 4).clamp(16, 64);
        crate::parallel_for_row_chunks(rows, chunk_rows, pool, threads, |start, end| {
            // SAFETY: disjoint row ranges are claimed once.
            let chunk = unsafe { out_ptr.slice_mut(start, end) };
            matvec_rows_slice(raw, dtype, cols, x, start, chunk);
            Ok(())
        })
    }
}

fn matvec_rows_slice(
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

/// Returns the fastest runtime-detected dot-product ISA backend on this CPU.
pub fn active_simd_dot_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return "avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return "avx2+fma";
        }
    }
    "scalar"
}

#[inline]
pub fn dot_f32_bytes_scalar(row: &[u8], x: &[f32]) -> f32 {
    let expected = x.len().checked_mul(4).expect("dot_f32_bytes size overflow");
    assert_eq!(
        row.len(),
        expected,
        "dot_f32_bytes length mismatch: row={} expected={expected}",
        row.len()
    );
    dot_f32_bytes_scalar_unchecked(row, x)
}

#[inline]
fn dot_f32_bytes_scalar_unchecked(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        let w0 = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap()) as f64;
        let w1 = f32::from_le_bytes(row[c * 4 + 4..c * 4 + 8].try_into().unwrap()) as f64;
        let w2 = f32::from_le_bytes(row[c * 4 + 8..c * 4 + 12].try_into().unwrap()) as f64;
        let w3 = f32::from_le_bytes(row[c * 4 + 12..c * 4 + 16].try_into().unwrap()) as f64;
        a0 += w0 * (x[c] as f64);
        a1 += w1 * (x[c + 1] as f64);
        a2 += w2 * (x[c + 2] as f64);
        a3 += w3 * (x[c + 3] as f64);
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
        let w = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap()) as f64;
        acc += w * (xv as f64);
    }
    acc as f32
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
        if x.len() >= 16 && std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_bytes_avx512(row, x) };
        }
        if x.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_bytes_avx2(row, x) };
        }
    }
    dot_f32_bytes_scalar_unchecked(row, x)
}

#[inline]
pub fn dot_bf16_bytes_scalar(row: &[u8], x: &[f32]) -> f32 {
    let expected = x.len().checked_mul(2).expect("dot_bf16_bytes size overflow");
    assert_eq!(
        row.len(),
        expected,
        "dot_bf16_bytes length mismatch: row={} expected={expected}",
        row.len()
    );
    dot_bf16_bytes_scalar_unchecked(row, x)
}

#[inline]
fn dot_bf16_bytes_scalar_unchecked(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        let b = c * 2;
        a0 += (bf16_to_f32(u16::from_le_bytes([row[b], row[b + 1]])) as f64) * (x[c] as f64);
        a1 += (bf16_to_f32(u16::from_le_bytes([row[b + 2], row[b + 3]])) as f64)
            * (x[c + 1] as f64);
        a2 += (bf16_to_f32(u16::from_le_bytes([row[b + 4], row[b + 5]])) as f64)
            * (x[c + 2] as f64);
        a3 += (bf16_to_f32(u16::from_le_bytes([row[b + 6], row[b + 7]])) as f64)
            * (x[c + 3] as f64);
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        acc += (bf16_to_f32(bits) as f64) * (xv as f64);
    }
    acc as f32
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
        if x.len() >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return unsafe { dot_bf16_bytes_avx512(row, x) };
        }
        if x.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_bf16_bytes_avx2(row, x) };
        }
    }
    dot_bf16_bytes_scalar_unchecked(row, x)
}

#[inline]
pub fn dot_f16_bytes_scalar(row: &[u8], x: &[f32]) -> f32 {
    let expected = x.len().checked_mul(2).expect("dot_f16_bytes size overflow");
    assert_eq!(
        row.len(),
        expected,
        "dot_f16_bytes length mismatch: row={} expected={expected}",
        row.len()
    );
    dot_f16_bytes_scalar_unchecked(row, x)
}

#[inline]
fn dot_f16_bytes_scalar_unchecked(row: &[u8], x: &[f32]) -> f32 {
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        let b = c * 2;
        a0 += (f16_to_f32(u16::from_le_bytes([row[b], row[b + 1]])) as f64) * (x[c] as f64);
        a1 +=
            (f16_to_f32(u16::from_le_bytes([row[b + 2], row[b + 3]])) as f64) * (x[c + 1] as f64);
        a2 +=
            (f16_to_f32(u16::from_le_bytes([row[b + 4], row[b + 5]])) as f64) * (x[c + 2] as f64);
        a3 +=
            (f16_to_f32(u16::from_le_bytes([row[b + 6], row[b + 7]])) as f64) * (x[c + 3] as f64);
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        acc += (f16_to_f32(bits) as f64) * (xv as f64);
    }
    acc as f32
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
        if x.len() >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f16_bytes_avx512(row, x) };
        }
        if x.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f16_bytes_avx2(row, x) };
        }
    }
    dot_f16_bytes_scalar_unchecked(row, x)
}

#[cfg(target_arch = "x86_64")]
pub fn dot_f32_bytes_avx2_checked(row: &[u8], x: &[f32]) -> Option<f32> {
    let expected = x.len().checked_mul(4).expect("dot_f32_bytes size overflow");
    assert_eq!(row.len(), expected);
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        Some(unsafe { dot_f32_bytes_avx2(row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_bf16_bytes_avx2_checked(row: &[u8], x: &[f32]) -> Option<f32> {
    let expected = x.len().checked_mul(2).expect("dot_bf16_bytes size overflow");
    assert_eq!(row.len(), expected);
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        Some(unsafe { dot_bf16_bytes_avx2(row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_f16_bytes_avx2_checked(row: &[u8], x: &[f32]) -> Option<f32> {
    let expected = x.len().checked_mul(2).expect("dot_f16_bytes size overflow");
    assert_eq!(row.len(), expected);
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        Some(unsafe { dot_f16_bytes_avx2(row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_f32_bytes_avx512_checked(row: &[u8], x: &[f32]) -> Option<f32> {
    let expected = x.len().checked_mul(4).expect("dot_f32_bytes size overflow");
    assert_eq!(row.len(), expected);
    if std::arch::is_x86_feature_detected!("avx512f") {
        Some(unsafe { dot_f32_bytes_avx512(row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_bf16_bytes_avx512_checked(row: &[u8], x: &[f32]) -> Option<f32> {
    let expected = x.len().checked_mul(2).expect("dot_bf16_bytes size overflow");
    assert_eq!(row.len(), expected);
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") {
        Some(unsafe { dot_bf16_bytes_avx512(row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_f16_bytes_avx512_checked(row: &[u8], x: &[f32]) -> Option<f32> {
    let expected = x.len().checked_mul(2).expect("dot_f16_bytes size overflow");
    assert_eq!(row.len(), expected);
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        Some(unsafe { dot_f16_bytes_avx512(row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_bytes_avx512(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 16;
    let mut sum = unsafe {
        let mut acc_lo = _mm512_setzero_pd();
        let mut acc_hi = _mm512_setzero_pd();
        let rp = row.as_ptr() as *const f32;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 16;
            let w_lo = _mm512_cvtps_pd(_mm256_loadu_ps(rp.add(off)));
            let w_hi = _mm512_cvtps_pd(_mm256_loadu_ps(rp.add(off + 8)));
            let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off)));
            let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off + 8)));
            acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi))
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 16) {
        let w = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap()) as f64;
        sum += w * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dot_bf16_bytes_avx512(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 16;
    let mut sum = unsafe {
        let mut acc_lo = _mm512_setzero_pd();
        let mut acc_hi = _mm512_setzero_pd();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 16;
            let v16_lo = _mm_loadu_si128(rp.add(i * 2));
            let v16_hi = _mm_loadu_si128(rp.add(i * 2 + 1));
            let wf_lo = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v16_lo)));
            let wf_hi = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v16_hi)));
            let w_lo = _mm512_cvtps_pd(wf_lo);
            let w_hi = _mm512_cvtps_pd(wf_hi);
            let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off)));
            let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off + 8)));
            acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi))
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 16) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += (bf16_to_f32(bits) as f64) * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,f16c")]
unsafe fn dot_f16_bytes_avx512(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 16;
    let mut sum = unsafe {
        let mut acc_lo = _mm512_setzero_pd();
        let mut acc_hi = _mm512_setzero_pd();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 16;
            let v16_lo = _mm_loadu_si128(rp.add(i * 2));
            let v16_hi = _mm_loadu_si128(rp.add(i * 2 + 1));
            let w_lo = _mm512_cvtps_pd(_mm256_cvtph_ps(v16_lo));
            let w_hi = _mm512_cvtps_pd(_mm256_cvtph_ps(v16_hi));
            let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off)));
            let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off + 8)));
            acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi))
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 16) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += (f16_to_f32(bits) as f64) * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum128 = _mm_add_pd(lo, hi);
        let hi64 = _mm_unpackhi_pd(sum128, sum128);
        _mm_cvtsd_f64(_mm_add_sd(sum128, hi64))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc_lo = _mm256_setzero_pd();
        let mut acc_hi = _mm256_setzero_pd();
        let rp = row.as_ptr() as *const f32;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let w_lo = _mm256_cvtps_pd(_mm_loadu_ps(rp.add(off)));
            let w_hi = _mm256_cvtps_pd(_mm_loadu_ps(rp.add(off + 4)));
            let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off)));
            let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off + 4)));
            acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        hsum256_pd(_mm256_add_pd(acc_lo, acc_hi))
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let w = f32::from_le_bytes(row[c * 4..c * 4 + 4].try_into().unwrap()) as f64;
        sum += w * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc_lo = _mm256_setzero_pd();
        let mut acc_hi = _mm256_setzero_pd();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let v16 = _mm_loadu_si128(rp.add(i));
            let v32 = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(v16));
            let wf = _mm256_castsi256_ps(v32);
            let w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
            let w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(wf));
            let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off)));
            let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off + 4)));
            acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        hsum256_pd(_mm256_add_pd(acc_lo, acc_hi))
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += (bf16_to_f32(bits) as f64) * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc_lo = _mm256_setzero_pd();
        let mut acc_hi = _mm256_setzero_pd();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let v16 = _mm_loadu_si128(rp.add(i));
            let wf = _mm256_cvtph_ps(v16);
            let w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(wf));
            let w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(wf));
            let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off)));
            let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off + 4)));
            acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        hsum256_pd(_mm256_add_pd(acc_lo, acc_hi))
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += (f16_to_f32(bits) as f64) * (xv as f64);
    }
    sum as f32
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

// Each 16 x 64 tile has 16 FP32 scales and eight 64-byte stripes.
// The low/high nibbles hold adjacent groups of four columns. A broadcast
// activation word and one dot instruction update sixteen independent rows.
mod dense {
    use super::*;
    use crate::security::{
        apply_open_nofollow, enforce_readonly_gate, open_regular_nofollow, verified_file_nlink,
        Sha256,
    };
    use std::fs;
    use std::io::{BufReader, BufWriter, Read, Write};
    const WIDTH: usize = 64;
    const ROWS: usize = 16;
    const TILE: usize = 576;
    const WIDE: usize = 1088;
    const MAGIC: &[u8; 8] = b"AUGDQ401";
    pub const CACHE_NAME: &str = "dense-int4-v1.bin";
    const FILE: &str = CACHE_NAME;
    pub(super) fn invalid() -> InferError {
        InferError::policy(
            "dense_invalid",
            "invalid projection cache or model mismatch",
        )
    }
    fn io(_: std::io::Error) -> InferError {
        invalid()
    }

    pub(super) struct Matrix {
        cols: usize,
        rows: usize,
        data: Vec<u8>,
        pub(super) head: bool,
        stride: usize,
    }
    #[derive(Default)]
    pub(crate) struct Activation {
        blocks: Vec<Block>,
    }
    struct Block {
        x: [i8; WIDTH],
        bias: i32,
        scale: f32,
    }
    impl Activation {
        fn prepare(&mut self, x: &[f32]) -> Result<()> {
            self.blocks.clear();
            for part in x.chunks(WIDTH) {
                let mut max = 0f32;
                for &v in part {
                    if !v.is_finite() {
                        return Err(invalid());
                    }
                    max = max.max(v.abs());
                }
                let scale = max / 127.;
                let mut block = Block {
                    x: [0; WIDTH],
                    bias: 0,
                    scale,
                };
                if scale > 0. {
                    for (d, &v) in block.x.iter_mut().zip(part) {
                        *d = (v / scale).round().clamp(-127., 127.) as i8;
                        block.bias -= 8 * i32::from(*d);
                    }
                }
                self.blocks.push(block);
            }
            Ok(())
        }
    }
    pub(super) fn read_number(raw: &[u8], kind: DType, i: usize) -> f32 {
        match kind {
            DType::F32 => f32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()),
            DType::F16 => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
            DType::BF16 => bf16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
        }
    }
    fn pack_tile(tile: &mut [u8], src: &[u8], m: &TensorMeta, index: usize) -> Result<()> {
        let cols = m.shape[1];
        let groups = cols.div_ceil(WIDTH);
        let col = index % groups * WIDTH;
        let first = index / groups * ROWS;
        let n = (cols - col).min(WIDTH);
        let wide = tile.len() == WIDE;
        let lim = if wide { 127. } else { 7. };
        tile[64..].fill(0);
        for r in 0..ROWS.min(m.shape[0] - first) {
            let mut v = [0f32; WIDTH];
            let mut step = 0f32;
            for (c, dst) in v[..n].iter_mut().enumerate() {
                let w = read_number(src, m.dtype, (first + r) * cols + col + c);
                if !w.is_finite() {
                    return Err(invalid());
                }
                step = step.max(w / lim).max(-w / (lim + 1.));
                *dst = w;
            }
            tile[4 * r..4 * r + 4].copy_from_slice(&step.to_le_bytes());
            for (c, &value) in v.iter().enumerate() {
                let q = if step == 0. {
                    0
                } else {
                    (value / step).round().clamp(-lim - 1., lim) as i32
                };
                if wide {
                    tile[64 + 64 * (c / 4) + 4 * r + c % 4] = (q + 128) as u8;
                    continue;
                }
                let offset = 64 + 64 * (c / 8) + 4 * r + c % 4;
                tile[offset] |= ((q + 8) as u8) << ((c / 4 % 2) * 4);
            }
        }
        Ok(())
    }
    fn scalar<const N: usize>(row: &[u8], x: &[Block]) -> [f32; ROWS] {
        let mut y = [0.; ROWS];
        for (tile, block) in row.as_chunks::<N>().0.iter().zip(x) {
            for (r, out) in y.iter_mut().enumerate() {
                let mut sum = if N == WIDE {
                    16 * block.bias
                } else {
                    block.bias
                };
                for (j, &a) in block.x.iter().enumerate() {
                    if N == WIDE {
                        sum += i32::from(tile[64 + (j / 4) * 64 + 4 * r + j % 4]) * i32::from(a);
                        continue;
                    }
                    let pair = tile[64 + (j / 8) * 64 + 4 * r + j % 4];
                    let w = (pair >> ((j / 4 % 2) * 4)) & 15;
                    sum += i32::from(a) * i32::from(w);
                }
                *out += (sum as f32 * read_number(tile, DType::F32, r)) * block.scale;
            }
        }
        y
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn vnni<const N: usize>(row: &[u8], x: &[Block]) -> [f32; ROWS] {
        use std::arch::x86_64::*;
        let mask = _mm512_set1_epi8(15);
        let mut acc = _mm512_setzero_ps();
        assert!(N == TILE || N == WIDE);
        // SAFETY: chunks_exact gives a complete scale vector and 8 or 16 full stripes.
        // Block.x is exactly 64 bytes. All memory operations are unaligned.
        unsafe {
            for (tile, b) in row.as_chunks::<N>().0.iter().zip(x) {
                let mut lanes = _mm512_set1_epi32(if N == WIDE { 16 * b.bias } else { b.bias });
                if N == WIDE {
                    for j in 0..16 {
                        let w = _mm512_loadu_si512(tile.as_ptr().add(64 + j * 64).cast());
                        let p = b.x.as_ptr().add(j * 4).cast::<i32>();
                        lanes =
                            _mm512_dpbusd_epi32(lanes, w, _mm512_set1_epi32(p.read_unaligned()));
                    }
                } else {
                    // Independent integer chains for low and high nibbles.
                    // Even 64 * 15 * 127 fits comfortably in an i32.
                    let mut high = _mm512_setzero_si512();
                    for j in 0..8 {
                        let w = _mm512_loadu_si512(tile.as_ptr().add(64 + j * 64).cast());
                        let p = b.x.as_ptr().add(j * 8).cast::<i32>();
                        lanes = _mm512_dpbusd_epi32(
                            lanes,
                            _mm512_and_si512(w, mask),
                            _mm512_set1_epi32(p.read_unaligned()),
                        );
                        high = _mm512_dpbusd_epi32(
                            high,
                            _mm512_and_si512(_mm512_srli_epi16::<4>(w), mask),
                            _mm512_set1_epi32(p.add(1).read_unaligned()),
                        );
                    }
                    lanes = _mm512_add_epi32(lanes, high);
                }
                let scaled = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(lanes),
                    _mm512_loadu_ps(tile.as_ptr().cast()),
                );
                acc = _mm512_add_ps(acc, _mm512_mul_ps(scaled, _mm512_set1_ps(b.scale)));
            }
            let mut y = [0.; ROWS];
            _mm512_storeu_ps(y.as_mut_ptr(), acc);
            y
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2<const N: usize>(row: &[u8], x: &[Block]) -> [f32; ROWS] {
        use std::arch::x86_64::*;
        let mask = _mm256_set1_epi8(15);
        let mut y = [0.; ROWS];
        assert!(N == TILE || N == WIDE);
        // SAFETY: two 32-byte halves of each stripe, followed by two disjoint
        // eight-float output writes. Pair sums are bounded by 2*128*127 even for the wider codes.
        unsafe {
            for half in 0..2 {
                let mut acc = _mm256_setzero_ps();
                for (tile, b) in row.as_chunks::<N>().0.iter().zip(x) {
                    let mut lanes = _mm256_set1_epi32(if N == WIDE { 0 } else { b.bias });
                    let base = tile.as_ptr().add(half * 32);
                    if N == WIDE {
                        for j in 0..16 {
                            let w = _mm256_xor_si256(
                                _mm256_loadu_si256(base.add(64 + j * 64).cast()),
                                _mm256_set1_epi8(-128),
                            );
                            let a = _mm256_set1_epi32(
                                b.x.as_ptr().add(j * 4).cast::<i32>().read_unaligned(),
                            );
                            let pair =
                                _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
                            lanes = _mm256_add_epi32(
                                lanes,
                                _mm256_madd_epi16(pair, _mm256_set1_epi16(1)),
                            );
                        }
                    } else {
                        for j in 0..8 {
                            let w = _mm256_loadu_si256(base.add(64 + j * 64).cast());
                            let p = b.x.as_ptr().add(j * 8).cast::<i32>();
                            let lo = _mm256_maddubs_epi16(
                                _mm256_and_si256(w, mask),
                                _mm256_set1_epi32(p.read_unaligned()),
                            );
                            let hi = _mm256_maddubs_epi16(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask),
                                _mm256_set1_epi32(p.add(1).read_unaligned()),
                            );
                            lanes = _mm256_add_epi32(
                                lanes,
                                _mm256_madd_epi16(_mm256_add_epi16(lo, hi), _mm256_set1_epi16(1)),
                            );
                        }
                    }
                    let scaled =
                        _mm256_mul_ps(_mm256_cvtepi32_ps(lanes), _mm256_loadu_ps(base.cast()));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(scaled, _mm256_set1_ps(b.scale)));
                }
                _mm256_storeu_ps(y.as_mut_ptr().add(8 * half), acc);
            }
        }
        y
    }

    type Kernel = unsafe fn(&[u8], &[Block]) -> [f32; ROWS];
    fn kernel<const N: usize>() -> Kernel {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                return vnni::<N>;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return avx2::<N>;
            }
        }
        scalar::<N>
    }
    impl Matrix {
        pub(super) fn useful(&self) -> bool {
            // Tiny matrices stay exact: setup and quantization cost more than the saved reads.
            self.rows >= ROWS && self.cols >= WIDTH && self.rows * self.cols >= 65536
        }
        pub(super) fn project(
            &self,
            x: &[f32],
            a: &mut Activation,
            out: &mut [f32],
            pool: Option<&crate::WorkerPool>,
            threads: usize,
        ) -> Result<()> {
            if x.len() != self.cols || out.len() != self.rows {
                return Err(invalid());
            }
            a.prepare(x)?;
            let stride = self.stride * a.blocks.len();
            let k = if self.stride == WIDE {
                kernel::<WIDE>()
            } else {
                kernel::<TILE>()
            };
            let dst = crate::SyncMutF32Ptr::from_slice(out);
            let chunks = self.rows.div_ceil(ROWS);
            let step = chunks.div_ceil(threads.clamp(1, 64) * 4).clamp(2, 64);
            crate::parallel_for_row_chunks(chunks, step, pool, threads, |begin, end| {
                // SAFETY: non-overlapping tile ranges produce non-overlapping output rows.
                let rows = unsafe { dst.slice_mut(begin * ROWS, (end * ROWS).min(self.rows)) };
                for (buf, src) in rows
                    .chunks_mut(ROWS)
                    .zip(self.data[begin * stride..end * stride].chunks_exact(stride))
                {
                    // SAFETY: runtime dispatch checks the ISA before returning the kernel.
                    let y = unsafe { k(src, &a.blocks) };
                    buf.copy_from_slice(&y[..buf.len()]);
                }
                Ok(())
            })
        }

        /// Re-evaluate the highest scoring head rows against the original weights.
        /// Input embedding lookup always uses the source shard as well.
        pub(super) fn refine(&self, src: &[u8], kind: DType, x: &[f32], out: &mut [f32]) {
            if !self.head {
                return;
            }
            let mut ranks = [(f32::NEG_INFINITY, 0usize); 32];
            let mut used = 0;
            for (i, v) in out.iter_mut().enumerate() {
                if v.is_nan() {
                    // A NaN is unordered. Repair it independently of the top-32
                    // budget, even if every candidate slot is already occupied.
                    matvec_rows_slice(src, kind, self.cols, x, i, std::slice::from_mut(v));
                } else if *v > ranks[31].0 {
                    let at = ranks[..used].partition_point(|(s, _)| *s >= *v);
                    ranks.copy_within(at..used.min(31), at + 1);
                    ranks[at] = (*v, i);
                    used = (used + 1).min(32);
                }
            }
            for &(_, i) in &ranks[..used] {
                matvec_rows_slice(src, kind, self.cols, x, i, &mut out[i..=i]);
            }
        }
    }
    fn publish(dir: &Path, header: &[u8], weights: &BTreeMap<String, Matrix>) -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        enforce_readonly_gate()?;
        validate_dir_nofollow(dir)?;
        let dest = dir.join(FILE);
        let temp = dir.join(format!(
            ".dense-{}-{}.tmp",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut opts = fs::OpenOptions::new();
        opts.create_new(true).write(true);
        apply_open_nofollow(&mut opts);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(&temp).map_err(io)?;
        let result = (|| {
            let mut out = BufWriter::new(file);
            let mut sha = Sha256::new();
            sha.update(header);
            out.write_all(header).map_err(io)?;
            for w in weights.values() {
                sha.update(&w.data);
                out.write_all(&w.data).map_err(io)?;
            }
            out.write_all(&sha.finalize()).map_err(io)?;
            out.flush().map_err(io)?;
            let fd = out.get_ref();
            fd.sync_all().map_err(io)?;
            verified_file_nlink(Some(fd), &fd.metadata().map_err(io)?, &temp)?;
            drop(out);
            validate_dir_nofollow(dir)?;
            open_regular_nofollow(&temp)?;
            // Atomic create-if-absent. Never overwrite another writer or a link.
            fs::hard_link(&temp, &dest).map_err(io)
        })();
        fs::remove_file(&temp).map_err(io)?;
        result?;
        open_regular_nofollow(&dest)?;
        Ok(())
    }
    fn directory(dir: &Path) -> Result<()> {
        if !path_exists_nofollow(dir)? {
            let parent = dir.parent().ok_or_else(invalid)?;
            validate_dir_nofollow(if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            })?;
            enforce_readonly_gate()?;
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            #[cfg(not(unix))]
            builder.recursive(false);
            builder.create(dir).map_err(io)?;
        }
        validate_dir_nofollow(dir)?;
        Ok(())
    }

    impl SafeTensorsStore {
        pub(crate) fn prepare_dense(
            &mut self,
            cache: Option<&Path>,
            threads: usize,
            tied: bool,
        ) -> Result<()> {
            let file = if let Some(dir) = cache {
                directory(dir)?;
                let path = dir.join(FILE);
                if path_exists_nofollow(&path)? {
                    Some(open_regular_nofollow(&path)?)
                } else {
                    enforce_readonly_gate()?;
                    None
                }
            } else {
                None
            };
            let head = if self.has_tensor("lm_head.weight") || !tied {
                "lm_head.weight"
            } else if self.has_tensor("model.language_model.embed_tokens.weight") {
                "model.language_model.embed_tokens.weight"
            } else {
                "model.embed_tokens.weight"
            };
            let mut digest = Sha256::new();
            let mut expected = 72u64;
            let mut weights = BTreeMap::new();
            for (name, m) in &self.tensors {
                if name != head
                    && ![
                        ".self_attn.q_proj.weight",
                        ".self_attn.k_proj.weight",
                        ".self_attn.v_proj.weight",
                        ".self_attn.o_proj.weight",
                    ]
                    .iter()
                    .any(|s| name.ends_with(s))
                {
                    continue;
                }
                let [rows, cols] = m.shape[..] else {
                    return Err(invalid());
                };
                if rows == 0 || cols == 0 {
                    return Err(invalid());
                }
                // Use wider codes on FP32 attention weights; tied/explicit heads and BF16 use INT4.
                let stride = if m.dtype == DType::F32 && name != head {
                    WIDE
                } else {
                    TILE
                };
                let len = rows
                    .div_ceil(ROWS)
                    .checked_mul(cols.div_ceil(WIDTH))
                    .and_then(|v| v.checked_mul(stride))
                    .ok_or_else(invalid)?;
                expected = expected.checked_add(len as u64).ok_or_else(invalid)?;
                if cache.is_some() {
                    digest.update(&(name.len() as u64).to_le_bytes());
                    digest.update(name.as_bytes());
                    digest.update(&[m.dtype as u8]);
                    digest.update(&(rows as u64).to_le_bytes());
                    digest.update(&(cols as u64).to_le_bytes());
                    digest.update(self.source_bytes(m)?);
                }
                weights.insert(
                    name.clone(),
                    Matrix {
                        cols,
                        rows,
                        head: name == head,
                        stride,
                        data: Vec::new(),
                    },
                );
            }
            let mut header = [0u8; 40];
            header[..8].copy_from_slice(MAGIC);
            header[8..].copy_from_slice(&digest.finalize());
            let mut reader = file.map(BufReader::new);
            let mut check = Sha256::new();
            if let Some(input) = reader.as_mut() {
                if input.get_ref().metadata().map_err(io)?.len() != expected {
                    return Err(invalid());
                }
                let mut actual = [0; 40];
                input.read_exact(&mut actual).map_err(io)?;
                if actual != header {
                    return Err(invalid());
                }
                check.update(&actual);
            }
            for (name, w) in &mut weights {
                let m = &self.tensors[name];
                let src = self.source_bytes(m)?;
                let stride = w.stride;
                let count = w.rows.div_ceil(ROWS) * w.cols.div_ceil(WIDTH);
                w.data
                    .try_reserve_exact(count * stride)
                    .map_err(|_| invalid())?;
                w.data.resize(count * stride, 0);
                if let Some(input) = reader.as_mut() {
                    input.read_exact(&mut w.data).map_err(io)?;
                    check.update(&w.data);
                    for tile in w.data.chunks_exact(stride) {
                        for scale in tile[..64].as_chunks::<4>().0 {
                            let f = f32::from_le_bytes(*scale);
                            if !f.is_finite() || f < 0. {
                                return Err(invalid());
                            }
                        }
                    }
                } else {
                    let workers = threads.clamp(1, 64).min(count.div_ceil(128));
                    let span = count.div_ceil(workers);
                    std::thread::scope(|scope| -> Result<()> {
                        let mut joins = Vec::new();
                        for (i, dst) in w.data.chunks_mut(span * stride).enumerate() {
                            let mut run = move || -> Result<()> {
                                for (j, tile) in dst.chunks_exact_mut(stride).enumerate() {
                                    pack_tile(tile, src, m, i * span + j)?;
                                }
                                Ok(())
                            };
                            if workers == 1 {
                                run()?;
                            } else {
                                joins.push(
                                    std::thread::Builder::new()
                                        .spawn_scoped(scope, run)
                                        .map_err(io)?,
                                );
                            }
                        }
                        for join in joins {
                            join.join().map_err(|_| invalid())??;
                        }
                        Ok(())
                    })?;
                }
            }
            if let Some(mut input) = reader {
                let mut saved = [0; 32];
                input.read_exact(&mut saved).map_err(io)?;
                if saved != check.finalize() || input.read(&mut [0]).map_err(io)? != 0 {
                    return Err(invalid());
                }
            } else if let Some(dir) = cache {
                publish(dir, &header, &weights)?;
            }
            self.packed = weights;
            Ok(())
        }
    }
    // One stripe is 16 rows. The bucket directory is addressed by a fixed
    // twelve-bit sign signature, independent of how many tokens are stored.
    const KEYS: usize = 4096;
    const STRIPES: usize = 128;
    const LANES: usize = 9;
    fn signature(x: &[f32]) -> usize {
        let mut sums = [0f32; 12];
        for (i, &v) in x.iter().enumerate() {
            sums[i % 12] += if i & 16 == 0 { v } else { -v };
        }
        sums.iter()
            .enumerate()
            .fold(0, |k, (i, &v)| k | (usize::from(v > 0.) << i))
    }
    // Second-stage filter: score at most 32K binary sketches, never a full
    // vocabulary matrix. Two query bitplanes weight the most salient signs.
    const CANDIDATES: usize = 2048;
    type Bits = [u64; 8];
    fn sketch(row: &[f32]) -> (Bits, Bits) {
        let mut v = [0.; 512];
        for (i, &w) in row.iter().enumerate() {
            v[i % 512] += w;
        }
        let rms = (v.iter().map(|x| x * x).sum::<f32>() / row.len().min(512) as f32).sqrt();
        let mut sign = [0; 8];
        let mut heavy = [0; 8];
        for (i, &x) in v.iter().enumerate() {
            let mask = 1u64 << (i % 64);
            if x > 0. {
                sign[i / 64] |= mask;
            }
            if x.abs() > rms {
                heavy[i / 64] |= mask;
            }
        }
        (sign, heavy)
    }
    #[inline(always)]
    fn best_match(rows: &[Bits], query: &(Bits, Bits)) -> u32 {
        let mut best = u32::MAX;
        for v in rows {
            let mut distance = 0;
            for ((&w, &q), &heavy) in v.iter().zip(&query.0).zip(&query.1) {
                let diff = w ^ q;
                distance += diff.count_ones() + 2 * (diff & heavy).count_ones();
            }
            best = best.min(distance);
        }
        best
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "popcnt")]
    unsafe fn best_hw(rows: &[Bits], query: &(Bits, Bits)) -> u32 {
        best_match(rows, query)
    }
    pub(super) struct Index {
        hints: Vec<Bits>,
        pub(super) name: String,
        ids: Vec<u32>,
        pub(super) reverse: Vec<usize>,
        offsets: Vec<usize>,
        probes: Vec<usize>,
        mandatory: Vec<usize>,
        exact: Option<Vec<f32>>,
    }
    impl Index {
        pub(super) fn restore(&self, row: &mut Vec<f32>) {
            *row = self.reverse.iter().map(|&i| row[i]).collect();
        }
        fn build(
            name: String,
            m: &mut Matrix,
            eos: &[u32],
            exact: Option<Vec<f32>>,
        ) -> Result<Self> {
            if m.rows > u32::MAX as usize || m.stride != TILE {
                return Err(invalid());
            }
            let mut keys = Vec::with_capacity(m.rows);
            let mut row = Vec::new();
            for id in 0..m.rows {
                m.unpack(id, &mut row);
                keys.push((signature(&row), id as u32));
            }
            keys.sort_unstable();
            let ids: Vec<u32> = keys.iter().map(|p| p.1).collect();
            let mut reverse = vec![0; m.rows];
            let mut sorted = vec![0; m.data.len()];
            let stride = m.span();
            let mut offsets = vec![0usize; KEYS + 1];
            for (dst, &(key, id)) in keys.iter().enumerate() {
                if dst % ROWS == 0 {
                    offsets[key + 1] += 1;
                }
                let src = id as usize;
                reverse[src] = dst;
                let from = &m.data[src / ROWS * stride..][..stride];
                let to = &mut sorted[dst / ROWS * stride..][..stride];
                for (a, b) in from
                    .as_chunks::<64>()
                    .0
                    .iter()
                    .zip(to.as_chunks_mut::<64>().0)
                {
                    let i = 4 * (src % ROWS);
                    let j = 4 * (dst % ROWS);
                    b[j..j + 4].copy_from_slice(&a[i..i + 4]);
                }
            }
            for i in 1..offsets.len() {
                offsets[i] += offsets[i - 1];
            }
            m.data = sorted;
            let mut probes: Vec<_> = (0..KEYS).collect();
            probes.sort_unstable_by_key(|i| (i.count_ones(), *i));
            let mut mandatory = Vec::new();
            for &id in eos {
                let Some(&loc) = reverse.get(id as usize) else {
                    continue;
                };
                mandatory.push(loc / ROWS);
            }
            mandatory.sort_unstable();
            mandatory.dedup();
            if mandatory.len() >= STRIPES {
                return Err(invalid());
            }
            let mut hints = Vec::new();
            if exact.is_none() && m.rows > STRIPES * ROWS {
                hints.reserve(m.rows);
                for i in 0..m.rows {
                    m.unpack(i, &mut row);
                    hints.push(sketch(&row).0);
                }
            }
            Ok(Self {
                name,
                ids,
                reverse,
                offsets,
                probes,
                mandatory,
                exact,
                hints,
            })
        }
        fn select(&self, x: &[f32], stripes: &mut Vec<usize>, ranks: &mut Vec<(u32, usize)>) {
            stripes.clear();
            let n = self.ids.len().div_ceil(ROWS);
            if n <= STRIPES {
                stripes.extend(0..n);
                return;
            }
            stripes.extend(&self.mandatory);
            ranks.clear();
            let key = signature(x);
            let q = sketch(x);
            let score: unsafe fn(&[Bits], &(Bits, Bits)) -> u32 = best_match;
            #[cfg(target_arch = "x86_64")]
            let score: unsafe fn(&[Bits], &(Bits, Bits)) -> u32 =
                if std::arch::is_x86_feature_detected!("popcnt") {
                    best_hw
                } else {
                    score
                };
            'outer: for &mask in &self.probes {
                let bucket = key ^ mask;
                for s in self.offsets[bucket]..self.offsets[bucket + 1] {
                    if self.mandatory.binary_search(&s).is_err() {
                        let hints = &self.hints[s * ROWS..((s + 1) * ROWS).min(self.hints.len())];
                        // SAFETY: POPCNT dispatch checks the CPU first.
                        ranks.push((unsafe { score(hints, &q) }, s));
                    }
                    if ranks.len() == CANDIDATES {
                        break 'outer;
                    }
                }
            }
            let need = STRIPES - stripes.len();
            if need < ranks.len() {
                ranks.select_nth_unstable(need);
            }
            stripes.extend(ranks[..need].iter().map(|p| p.1));
        }
    }

    // Unpack each 64-byte vector once, broadcasting each query into the
    // corresponding accumulator. Reduction order matches the scalar kernel.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn batch_vnni(
        raw: &[u8],
        acts: &[Activation],
        which: &[usize],
        out: &mut [[f32; ROWS]; LANES],
    ) {
        use std::arch::x86_64::*;
        let n = which.len();
        let mask = _mm512_set1_epi8(15);
        let mut acc = [_mm512_setzero_ps(); LANES];
        // SAFETY: every tile contains 64 scale bytes then eight vectors.
        // Each activation block contains 64 bytes. All loads are unaligned.
        unsafe {
            for (c, tile) in raw.as_chunks::<TILE>().0.iter().enumerate() {
                let mut sum = [_mm512_setzero_si512(); LANES];
                for i in 0..n {
                    sum[i] = _mm512_set1_epi32(acts[which[i]].blocks[c].bias);
                }
                for j in 0..8 {
                    let w = _mm512_loadu_si512(tile.as_ptr().add(64 + j * 64).cast());
                    let lo = _mm512_and_si512(w, mask);
                    let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(w), mask);
                    for i in 0..n {
                        let p = acts[which[i]].blocks[c].x.as_ptr().add(j * 8).cast::<i32>();
                        let a =
                            _mm512_dpbusd_epi32(sum[i], lo, _mm512_set1_epi32(p.read_unaligned()));
                        sum[i] = _mm512_dpbusd_epi32(
                            a,
                            hi,
                            _mm512_set1_epi32(p.add(1).read_unaligned()),
                        );
                    }
                }
                let scales = _mm512_loadu_ps(tile.as_ptr().cast());
                for i in 0..n {
                    let v = _mm512_mul_ps(_mm512_cvtepi32_ps(sum[i]), scales);
                    acc[i] = _mm512_add_ps(
                        acc[i],
                        _mm512_mul_ps(v, _mm512_set1_ps(acts[which[i]].blocks[c].scale)),
                    );
                }
            }
            for i in 0..n {
                _mm512_storeu_ps(out[i].as_mut_ptr(), acc[i]);
            }
        }
    }
    fn stripe(raw: &[u8], acts: &[Activation], which: &[usize]) -> [[f32; ROWS]; LANES] {
        let mut out = [[0.; ROWS]; LANES];
        #[cfg(target_arch = "x86_64")]
        if which.len() > 1
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: all three required extensions detected.
            unsafe {
                batch_vnni(raw, acts, which, &mut out);
            }
            return out;
        }
        let k = kernel::<TILE>();
        for (row, &i) in out.iter_mut().zip(which) {
            // SAFETY: runtime dispatch checks the ISA.
            *row = unsafe { k(raw, &acts[i].blocks) };
        }
        out
    }
    impl Matrix {
        fn span(&self) -> usize {
            self.cols.div_ceil(WIDTH) * TILE
        }
        fn bytes(&self, s: usize) -> &[u8] {
            &self.data[s * self.span()..][..self.span()]
        }
        pub(super) fn unpack(&self, id: usize, out: &mut Vec<f32>) {
            out.clear();
            let lane = id % ROWS;
            for tile in self.bytes(id / ROWS).as_chunks::<TILE>().0 {
                let scale = read_number(tile, DType::F32, lane);
                for i in 0..WIDTH {
                    let v = tile[64 + (i / 8) * 64 + 4 * lane + i % 4];
                    let code = (v >> ((i / 4 % 2) * 4)) & 15;
                    out.push((code as f32 - 8.) * scale);
                }
            }
            out.truncate(self.cols);
        }
        fn compile(raw: &[u8], meta: &TensorMeta) -> Result<Self> {
            let [rows, cols] = meta.shape[..] else {
                return Err(invalid());
            };
            if rows == 0 || cols == 0 {
                return Err(invalid());
            }
            let size = rows
                .div_ceil(ROWS)
                .checked_mul(cols.div_ceil(WIDTH))
                .and_then(|n| n.checked_mul(TILE))
                .ok_or_else(invalid)?;
            let mut data = Vec::new();
            data.try_reserve_exact(size).map_err(|_| invalid())?;
            data.resize(size, 0);
            for (idx, dst) in data.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
                pack_tile(dst, raw, meta, idx)?;
            }
            Ok(Self {
                cols,
                rows,
                head: false,
                stride: TILE,
                data,
            })
        }
        pub(super) fn batch(
            &self,
            xs: &[&[f32]],
            pool: Option<&crate::WorkerPool>,
            threads: usize,
        ) -> Result<Vec<Vec<f32>>> {
            if self.stride != TILE || xs.iter().any(|x| x.len() != self.cols) {
                return Err(invalid());
            }
            let mut out = Vec::with_capacity(xs.len());
            let mut acts: [Activation; LANES] = std::array::from_fn(|_| Activation::default());
            for chunk in xs.chunks(LANES) {
                for (a, x) in acts.iter_mut().zip(chunk) {
                    a.prepare(x)?;
                }
                let mut ys = vec![vec![0.; self.rows]; chunk.len()];
                let dst: Vec<_> = ys
                    .iter_mut()
                    .map(|v| crate::SyncMutF32Ptr::from_slice(v))
                    .collect();
                let ids: [usize; LANES] = std::array::from_fn(|i| i);
                let groups = self.rows.div_ceil(ROWS);
                let step = groups.div_ceil(threads.clamp(1, 64) * 4).clamp(2, 64);
                crate::parallel_for_row_chunks(groups, step, pool, threads, |begin, end| {
                    for s in begin..end {
                        let rows = stripe(self.bytes(s), &acts, &ids[..chunk.len()]);
                        for (d, row) in dst.iter().zip(rows) {
                            // SAFETY: stripe assignments are disjoint for every output.
                            let dest =
                                unsafe { d.slice_mut(s * ROWS, ((s + 1) * ROWS).min(self.rows)) };
                            dest.copy_from_slice(&row[..dest.len()]);
                        }
                    }
                    Ok(())
                })?;
                out.extend(ys);
            }
            Ok(out)
        }
    }
    #[derive(Default)]
    pub(crate) struct HeadScratch {
        acts: [Activation; LANES],
        stripes: Vec<usize>,
        ranks: Vec<(u32, usize)>,
        jobs: Vec<(usize, usize)>,
        pub(crate) scores: [Vec<(u32, f32)>; LANES],
    }
    impl SafeTensorsStore {
        pub(crate) fn scores(&self, xs: &[Vec<f32>], scratch: &mut HeadScratch) -> Result<()> {
            let index = self.index.as_ref().ok_or_else(invalid)?;
            let m = &self.packed[&index.name];
            if xs.len() > LANES {
                return Err(invalid());
            }
            scratch.jobs.clear();
            for (i, x) in xs.iter().enumerate() {
                if x.len() != m.cols {
                    return Err(invalid());
                }
                let out = &mut scratch.scores[i];
                out.clear();
                if let Some(exact) = &index.exact {
                    for (id, row) in exact.chunks_exact(m.cols).enumerate() {
                        out.push((id as u32, row.iter().zip(x).map(|(a, b)| a * b).sum()));
                    }
                    continue;
                }
                scratch.acts[i].prepare(x)?;
                index.select(x, &mut scratch.stripes, &mut scratch.ranks);
                scratch.jobs.extend(scratch.stripes.iter().map(|&s| (s, i)));
            }
            scratch.jobs.sort_unstable();
            for job in scratch.jobs.chunk_by(|a, b| a.0 == b.0) {
                let s = job[0].0;
                let mut lanes = [0; LANES];
                for (idx, &(_, i)) in job.iter().enumerate() {
                    lanes[idx] = i;
                }
                let rows = stripe(m.bytes(s), &scratch.acts, &lanes[..job.len()]);
                for (&(_, lane), row) in job.iter().zip(rows) {
                    scratch.scores[lane].extend(index.ids[s * ROWS..].iter().copied().zip(row));
                }
            }
            for scores in &mut scratch.scores[..xs.len()] {
                if index.exact.is_none() {
                    scores.sort_unstable_by_key(|p| p.0);
                }
            }
            Ok(())
        }
        pub(crate) fn compile_full(
            &mut self,
            cfg: &crate::model::Gemma4MoeConfig,
            spine: Option<&crate::liquid::DenseLiquidBundle>,
        ) -> Result<()> {
            let head = self.packed.values().find(|m| m.head).ok_or_else(invalid)?;
            if (head.rows, head.cols, head.stride) != (cfg.vocab_size, cfg.hidden_size, TILE) {
                return Err(invalid());
            }
            // Keep the original token order and mmap for exact refinement.
            self.q4_full = true;
            self.compile_body(spine)
        }

        fn compile_body(&mut self, spine: Option<&crate::liquid::DenseLiquidBundle>) -> Result<()> {
            for (name, meta) in &self.tensors {
                if (meta.shape.len() <= 1 || name.ends_with(".layer_scalar"))
                    && !self.vectors.contains_key(name)
                {
                    self.vectors
                        .insert(name.clone(), self.read_f32_vec(name)?.into());
                }
                if meta.shape.len() != 2
                    || !(name.starts_with("model.layers.")
                        || name.starts_with("model.language_model.")
                        || name.starts_with("model.embed_tokens")
                        || name == "model.per_layer_model_projection.weight")
                {
                    continue;
                }
                // Keep lookup rows and the small, routing-sensitive gate at source precision.
                if self.q4_full && (name.ends_with("embed_tokens.weight")
                    || name.ends_with("embed_tokens_per_layer.weight")
                    || name.ends_with(".router.proj.weight"))
                {
                    continue;
                }
                if name.contains(".experts.")
                    || name.contains(".mlp.") && spine.is_some()
                    || self.packed.get(name).is_some_and(|m| m.stride == TILE)
                {
                    continue;
                }
                let raw = self.source_bytes(meta)?;
                self.packed
                    .insert(name.clone(), Matrix::compile(raw, meta)?);
            }
            if let Some(bundle) = spine {
                for (l, spec) in bundle.layers.iter().enumerate() {
                    for (key, proj) in [
                        ("gate", &spec.gate_proj),
                        ("up", &spec.up_proj),
                        ("down", &spec.down_proj),
                    ] {
                        let name = format!("model.language_model.layers.{l}.mlp.{key}_proj.weight");
                        let values = crate::liquid::dequantize_proj_from_slices(
                            proj,
                            bundle.base_mmap.as_slice(),
                            bundle.blocks_mmap.as_slice(),
                        )?;
                        let bytes: Vec<u8> =
                            values.into_iter().flat_map(f32::to_le_bytes).collect();
                        let meta = TensorMeta {
                            shard_idx: usize::MAX, // Packed only, no source shard.
                            dtype: DType::F32,
                            shape: vec![proj.rows, proj.cols],
                            data_start: 0,
                            data_end: bytes.len(),
                        };
                        self.packed
                            .insert(name.clone(), Matrix::compile(&bytes, &meta)?);
                        self.tensors.insert(name, meta);
                    }
                }
            }
            Ok(())
        }

        pub(crate) fn compile_blocks(
            &mut self,
            cfg: &crate::model::Gemma4MoeConfig,
            spine: Option<&crate::liquid::DenseLiquidBundle>,
            exact: bool,
        ) -> Result<u64> {
            let head = self
                .packed
                .iter()
                .find(|(_, m)| m.head)
                .map(|(k, _)| k.clone())
                .ok_or_else(invalid)?;
            let shape = &self.meta(&head)?.shape;
            if shape != &[cfg.vocab_size, cfg.hidden_size] {
                return Err(invalid());
            }
            let full = if exact {
                Some(self.read_f32_vec(&head)?)
            } else {
                None
            };
            self.compile_body(spine)?;
            let mut active = 0u64;
            for v in self.vectors.values() {
                active = active.checked_add(v.len() as u64 * 4).ok_or_else(invalid)?;
            }
            for (name, m) in &self.packed {
                if m.stride != TILE {
                    return Err(invalid());
                }
                let lookup = name.ends_with("embed_tokens.weight")
                    || name.ends_with("embed_tokens_per_layer.weight");
                let charge = if m.head {
                    if exact {
                        m.rows * m.cols * 4
                    } else {
                        m.rows.div_ceil(ROWS).min(STRIPES) * m.span()
                    }
                } else if lookup {
                    0
                } else {
                    m.data.len()
                };
                active = active.checked_add(charge as u64).ok_or_else(invalid)?;
                if lookup {
                    active = active.checked_add(m.span() as u64).ok_or_else(invalid)?;
                }
            }
            let m = self.packed.get_mut(&head).ok_or_else(invalid)?;
            if !exact && m.rows > STRIPES * ROWS {
                let charge =
                    CANDIDATES.min(m.rows.div_ceil(ROWS)) * ROWS * std::mem::size_of::<Bits>();
                active = active.checked_add(charge as u64).ok_or_else(invalid)?;
            }
            self.index = Some(Index::build(head, m, &cfg.eos_token_ids, full)?);
            Ok(active)
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn refine_sparse_logits() {
            let matrix = Matrix { rows: 70, cols: 64, head: true, data: Vec::new(), stride: TILE };
            let src = 0x3f80u16.to_le_bytes().repeat(70 * 64);
            let mut out = [f32::NEG_INFINITY; 70];
            out[32] = f32::NAN;
            out[55] = 2.;
            matrix.refine(&src, DType::BF16, &[1.; 64], &mut out);
            assert_eq!(out[32], 64.);
            assert_eq!(out[55], 64.);
            assert_eq!(out.iter().filter(|v| v.is_finite()).count(), 2);
            assert_eq!(out[0], f32::NEG_INFINITY);
            out.fill(f32::NEG_INFINITY);
            matrix.refine(&src, DType::BF16, &[1.; 64], &mut out);
            assert!(out.iter().all(|v| *v == f32::NEG_INFINITY));
            out[..36].fill(f32::NAN);
            out[36..].fill(1.);
            matrix.refine(&src, DType::BF16, &[1.; 64], &mut out);
            assert_eq!(&out[..68], &[64.; 68]);
            assert_eq!(&out[68..], &[1.; 2]);
        }

        #[test]
        fn packed_head_missing_source() {
            let meta = TensorMeta {
                shard_idx: usize::MAX,
                dtype: DType::BF16,
                shape: vec![33, 64],
                data_start: 0,
                data_end: 33 * 64 * 2,
            };
            let mut matrix = Matrix::compile(&vec![0; meta.data_end], &meta).unwrap();
            matrix.head = true;
            let name = "lm_head.weight";
            let store = SafeTensorsStore {
                shards: Vec::new(),
                tensors: BTreeMap::from([(name.into(), meta)]),
                vectors: BTreeMap::new(),
                packed: BTreeMap::from([(name.into(), matrix)]),
                q4_full: true,
                index: None,
            };
            let x = [1.; 64];
            assert!(store.matvec_f32(name, &x).is_err());
            assert!(store.matvec_checked_batch_f32_with_pool(name, &[&x, &x], 33, 64, None, 1).is_err());
        }

        #[test]
        fn shortlist_quality() {
            // No shards exist in this test. Any fallback to a raw weight fails.
            let (rows, cols) = (8213usize, 129usize);
            let mut rng = 110396u64;
            let source: Vec<f32> = (0..rows * cols)
                .map(|_| {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    (rng >> 40) as f32 / 8388608. - 1.
                })
                .collect();
            let raw: Vec<_> = source.iter().copied().flat_map(f32::to_le_bytes).collect();
            let meta = TensorMeta {
                shard_idx: 0,
                dtype: DType::F32,
                shape: vec![rows, cols],
                data_start: 0,
                data_end: raw.len(),
            };
            let mut matrix = Matrix::compile(&raw, &meta).unwrap();
            let name = "lm_head.weight".to_owned();
            let index = Index::build(name.clone(), &mut matrix, &[2], None).unwrap();
            let store = SafeTensorsStore {
                shards: Vec::new(),
                tensors: BTreeMap::from([(name.clone(), meta)]),
                vectors: BTreeMap::new(),
                packed: BTreeMap::from([(name.clone(), matrix)]),
                q4_full: false,
                index: Some(index),
            };
            let mut batch = HeadScratch::default();
            let mut one = HeadScratch::default();
            let mut found = 0;
            for k in 0..4 {
                let ids: Vec<usize> = (0..9).map(|i| (k * 1777 + i * 773 + 82) % rows).collect();
                let queries: Vec<_> = ids
                    .iter()
                    .map(|&id| source[id * cols..][..cols].to_vec())
                    .collect();
                store.scores(&queries, &mut batch).unwrap();
                for (i, &id) in ids.iter().enumerate() {
                    let scores = &batch.scores[i];
                    assert!((2033..=2048).contains(&scores.len()));
                    assert!(scores.windows(2).all(|p| p[0].0 < p[1].0));
                    assert!(scores.iter().any(|p| p.0 == 2));
                    store.scores(&queries[i..=i], &mut one).unwrap();
                    assert_eq!(&one.scores[0], scores);
                    let best = scores.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
                    let exact = source
                        .chunks_exact(cols)
                        .enumerate()
                        .map(|(r, w)| {
                            (
                                r,
                                w.iter().zip(&queries[i]).map(|(a, b)| a * b).sum::<f32>(),
                            )
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap()
                        .0;
                    assert_eq!(exact, id);
                    found += usize::from(best as usize == exact);
                    let embedded = store.read_row_f32(&name, id).unwrap();
                    assert!(embedded
                        .iter()
                        .zip(&queries[i])
                        .all(|(a, b)| (a - b).abs() < 0.08));
                }
            }
            eprintln!("known-row queries {found}/36");
            assert!(found >= 34);
        }
        fn compare<const N: usize>(dtype: DType) {
            let rows = 19;
            let cols = 141;
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| ((i * 97 % 137) as f32 - 68.) / 64.)
                .collect();
            let raw: Vec<u8> = if dtype == DType::F32 {
                data.iter().flat_map(|x| x.to_le_bytes()).collect()
            } else {
                data.iter()
                    .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            };
            let m = TensorMeta {
                shard_idx: 0,
                dtype,
                shape: vec![rows, cols],
                data_start: 0,
                data_end: raw.len(),
            };
            let mut matrix = Matrix {
                cols,
                rows,
                head: false,
                stride: N,
                data: vec![0; 6 * N],
            };
            for (i, tile) in matrix.data.chunks_mut(N).enumerate() {
                pack_tile(tile, &raw, &m, i).unwrap();
            }
            let input: Vec<f32> = (0..cols)
                .map(|i| ((i * 37 % 255) as f32 - 127.) / 127.)
                .collect();
            let mut a = Activation::default();
            let mut output = vec![0.; rows];
            matrix
                .project(&input, &mut a, &mut output, None, 1)
                .unwrap();
            let mut expected = vec![0.; rows];
            matvec_rows_slice(&raw, dtype, cols, &input, 0, &mut expected);
            let mut err = 0.;
            let mut energy = 0.;
            for (r, (&got, &exact)) in output.iter().zip(&expected).enumerate() {
                err += (got - exact).powi(2);
                energy += exact.powi(2);
                let weights = &matrix.data[r / 16 * 3 * N..(r / 16 + 1) * 3 * N];
                let reference = scalar::<N>(weights, &a.blocks);
                assert_eq!(got.to_bits(), reference[r % 16].to_bits());
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: ISA checked here, N is either TILE or WIDE.
                    assert_eq!(unsafe { avx2::<N>(weights, &a.blocks) }, reference);
                }
            }
            let relative = (err / energy).sqrt();
            eprintln!("stripe bytes={N} relative_l2={relative}");
            assert!(relative < if N == TILE { 0.04 } else { 0.01 });
            let cap = a.blocks.as_ptr();
            matrix
                .project(&vec![0.; cols], &mut a, &mut output, None, 1)
                .unwrap();
            assert!(output.iter().all(|&x| x == 0.));
            assert_eq!(cap, a.blocks.as_ptr());
            assert!(a.prepare(&[f32::NAN]).is_err());
        }
        #[test]
        fn turbo_stripes() {
            compare::<TILE>(DType::BF16);
            compare::<WIDE>(DType::F32);
        }
    }
}
pub use dense::CACHE_NAME;
pub(crate) use dense::{Activation, HeadScratch};
