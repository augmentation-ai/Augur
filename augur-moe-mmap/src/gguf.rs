// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Pure-Rust GGUF v3 header, metadata, and tensor directory parser with strict checked
//! arithmetic, alignment verification, duplicate-name refusal, and non-overlapping span checks.

use crate::posix_mmap::MmapRegion;
use crate::{MoeMmapError, Result};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
pub const MAX_GGUF_TENSORS: u64 = 262_144;
pub const MAX_GGUF_KV: u64 = 65_536;
pub const MAX_GGUF_STR_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_GGUF_ARRAY_LEN: u64 = 1_048_576;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq4Nl = 20,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Bf16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(GgmlType::F32),
            1 => Ok(GgmlType::F16),
            2 => Ok(GgmlType::Q4_0),
            3 => Ok(GgmlType::Q4_1),
            6 => Ok(GgmlType::Q5_0),
            7 => Ok(GgmlType::Q5_1),
            8 => Ok(GgmlType::Q8_0),
            9 => Ok(GgmlType::Q8_1),
            10 => Ok(GgmlType::Q2K),
            11 => Ok(GgmlType::Q3K),
            12 => Ok(GgmlType::Q4K),
            13 => Ok(GgmlType::Q5K),
            14 => Ok(GgmlType::Q6K),
            15 => Ok(GgmlType::Q8K),
            20 => Ok(GgmlType::Iq4Nl),
            23 => Ok(GgmlType::Iq4Xs),
            24 => Ok(GgmlType::I8),
            25 => Ok(GgmlType::I16),
            26 => Ok(GgmlType::I32),
            27 => Ok(GgmlType::I64),
            28 => Ok(GgmlType::F64),
            30 => Ok(GgmlType::Bf16),
            _ => Err(MoeMmapError::format(
                "unsupported_ggml_type",
                format!("Unsupported GGML tensor type id: {v}"),
            )),
        }
    }

    /// Returns `(block_elements, block_byte_size)` per GGML tensor layout specification.
    pub fn block_layout(self) -> (u64, u64) {
        match self {
            GgmlType::F32 | GgmlType::I32 => (1, 4),
            GgmlType::F16 | GgmlType::Bf16 | GgmlType::I16 => (1, 2),
            GgmlType::I8 => (1, 1),
            GgmlType::I64 | GgmlType::F64 => (1, 8),
            GgmlType::Q4_0 => (32, 18), // 2B f16 scale + 16B nibbles
            GgmlType::Q4_1 => (32, 20), // 2B scale + 2B min + 16B nibbles
            GgmlType::Q5_0 => (32, 22),
            GgmlType::Q5_1 => (32, 24),
            GgmlType::Q8_0 => (32, 34),
            GgmlType::Q8_1 => (32, 36),
            GgmlType::Q2K => (256, 84),
            GgmlType::Q3K => (256, 110),
            GgmlType::Q4K => (256, 144),
            GgmlType::Q5K => (256, 176),
            GgmlType::Q6K => (256, 210),
            GgmlType::Q8K => (256, 292),
            GgmlType::Iq4Nl => (32, 18),
            GgmlType::Iq4Xs => (256, 136),
        }
    }

    pub fn byte_size(self, dims: &[u64]) -> Result<u64> {
        if dims.is_empty() {
            return Err(MoeMmapError::format(
                "empty_dims",
                "Tensor must have >= 1 dimension",
            ));
        }
        let ne0 = dims[0];
        if ne0 == 0 {
            return Err(MoeMmapError::format(
                "zero_dim",
                "Tensor dim[0] cannot be zero",
            ));
        }
        let (blck_size, type_size) = self.block_layout();
        if !ne0.is_multiple_of(blck_size) {
            return Err(MoeMmapError::format(
                "unaligned_block_dim",
                format!("Tensor dim[0]={ne0} is not a multiple of block size {blck_size}"),
            ));
        }
        let row_blocks = ne0 / blck_size;
        let row_bytes = row_blocks.checked_mul(type_size).ok_or_else(|| {
            MoeMmapError::format("tensor_size_overflow", "Row byte size overflow")
        })?;
        let mut outer_elems: u64 = 1;
        for &d in &dims[1..] {
            if d == 0 {
                return Err(MoeMmapError::format(
                    "zero_dim",
                    "Outer tensor dim cannot be zero",
                ));
            }
            outer_elems = outer_elems.checked_mul(d).ok_or_else(|| {
                MoeMmapError::format("tensor_dims_overflow", "Outer dim product overflow")
            })?;
        }
        row_bytes.checked_mul(outer_elems).ok_or_else(|| {
            MoeMmapError::format("tensor_bytes_overflow", "Total tensor bytes overflow")
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetaVal {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufMetaVal>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetaVal {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufMetaVal::Uint8(v) => Some(*v as u64),
            GgufMetaVal::Uint16(v) => Some(*v as u64),
            GgufMetaVal::Uint32(v) => Some(*v as u64),
            GgufMetaVal::Uint64(v) => Some(*v),
            GgufMetaVal::Int32(v) if *v >= 0 => Some(*v as u64),
            GgufMetaVal::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufMetaVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    PinnedSpine,
    RoutedExpert { layer: usize, expert_id: usize },
    PackedExperts { layer: usize, expert_count: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub abs_offset: usize,
    pub byte_size: usize,
    pub role: TensorRole,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArchSummary {
    pub architecture: String,
    pub alignment: u64,
    pub block_count: usize,
    pub embedding_length: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub tensor_data_offset: usize,
}

pub struct GgufModelFile {
    pub mmap: MmapRegion,
    pub version: u32,
    pub metadata: BTreeMap<String, GgufMetaVal>,
    pub tensors: Vec<GgufTensorInfo>,
    pub tensor_index: BTreeMap<String, usize>,
    pub arch: ModelArchSummary,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            MoeMmapError::format("cursor_overflow", "GGUF reader cursor overflow")
        })?;
        if end > self.buf.len() {
            return Err(MoeMmapError::format(
                "truncated_gguf",
                format!("Unexpected EOF at offset {} requesting {n} bytes", self.pos),
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16_le(&mut self) -> Result<u16> {
        let b: [u8; 2] = self.take(2)?.try_into().expect("2 bytes");
        Ok(u16::from_le_bytes(b))
    }

    fn u32_le(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn u64_le(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn i32_le(&mut self) -> Result<i32> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(i32::from_le_bytes(b))
    }

    fn i64_le(&mut self) -> Result<i64> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        Ok(i64::from_le_bytes(b))
    }

    fn f32_le(&mut self) -> Result<f32> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        let v = f32::from_le_bytes(b);
        if !v.is_finite() {
            return Err(MoeMmapError::format(
                "non_finite_gguf_f32",
                "Non-finite f32 in GGUF metadata",
            ));
        }
        Ok(v)
    }

    fn f64_le(&mut self) -> Result<f64> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        let v = f64::from_le_bytes(b);
        if !v.is_finite() {
            return Err(MoeMmapError::format(
                "non_finite_gguf_f64",
                "Non-finite f64 in GGUF metadata",
            ));
        }
        Ok(v)
    }

    fn gguf_string(&mut self) -> Result<String> {
        let len_u64 = self.u64_le()?;
        if len_u64 > MAX_GGUF_STR_BYTES {
            return Err(MoeMmapError::format(
                "gguf_str_too_large",
                format!("GGUF string length {len_u64} exceeds ceiling"),
            ));
        }
        let len = len_u64 as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|e| {
                MoeMmapError::format("invalid_gguf_utf8", format!("Invalid UTF-8 in GGUF: {e}"))
            })
    }

    fn meta_val_by_type(&mut self, tid: u32, depth: usize) -> Result<GgufMetaVal> {
        if depth > 8 {
            return Err(MoeMmapError::format(
                "gguf_array_depth",
                "GGUF nested array depth exceeded",
            ));
        }
        match tid {
            0 => Ok(GgufMetaVal::Uint8(self.u8()?)),
            1 => Ok(GgufMetaVal::Int8(self.u8()? as i8)),
            2 => Ok(GgufMetaVal::Uint16(self.u16_le()?)),
            3 => Ok(GgufMetaVal::Int16(self.u16_le()? as i16)),
            4 => Ok(GgufMetaVal::Uint32(self.u32_le()?)),
            5 => Ok(GgufMetaVal::Int32(self.i32_le()?)),
            6 => Ok(GgufMetaVal::Float32(self.f32_le()?)),
            7 => {
                let b = self.u8()?;
                match b {
                    0 => Ok(GgufMetaVal::Bool(false)),
                    1 => Ok(GgufMetaVal::Bool(true)),
                    _ => Err(MoeMmapError::format(
                        "invalid_gguf_bool",
                        format!("Invalid GGUF bool byte {b}"),
                    )),
                }
            }
            8 => Ok(GgufMetaVal::Str(self.gguf_string()?)),
            9 => {
                let elem_tid = self.u32_le()?;
                let arr_len = self.u64_le()?;
                if arr_len > MAX_GGUF_ARRAY_LEN {
                    return Err(MoeMmapError::format(
                        "gguf_array_too_large",
                        format!("GGUF array len {arr_len} exceeds ceiling"),
                    ));
                }
                let mut out = Vec::with_capacity((arr_len as usize).min(1024));
                for _ in 0..arr_len {
                    out.push(self.meta_val_by_type(elem_tid, depth + 1)?);
                }
                Ok(GgufMetaVal::Array(out))
            }
            10 => Ok(GgufMetaVal::Uint64(self.u64_le()?)),
            11 => Ok(GgufMetaVal::Int64(self.i64_le()?)),
            12 => Ok(GgufMetaVal::Float64(self.f64_le()?)),
            _ => Err(MoeMmapError::format(
                "unknown_gguf_meta_type",
                format!("Unknown GGUF metadata type id: {tid}"),
            )),
        }
    }
}

fn classify_tensor_role(name: &str, dims: &[u64]) -> TensorRole {
    // Pattern 1: split routed experts `blk.<L>.ffn_{gate,up,gate_up,down}.<E>.weight`
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() >= 5 && parts[0] == "blk" {
        if let Ok(layer) = parts[1].parse::<usize>() {
            if matches!(parts[2], "ffn_gate" | "ffn_up" | "ffn_gate_up" | "ffn_down") {
                if let Ok(exp_id) = parts[3].parse::<usize>() {
                    return TensorRole::RoutedExpert {
                        layer,
                        expert_id: exp_id,
                    };
                }
            }
        }
    }
    // Pattern 2: packed 3D routed experts `blk.<L>.ffn_{gate,up,gate_up,down}_exps.weight`
    // (dims: [cols, rows, expert_count]) or per-expert scale tensors matching `_exps`.
    if parts.len() >= 4 && parts[0] == "blk" {
        if let Ok(layer) = parts[1].parse::<usize>() {
            if matches!(
                parts[2],
                "ffn_gate_exps" | "ffn_up_exps" | "ffn_gate_up_exps" | "ffn_down_exps"
            ) && (dims.len() >= 3
                || (parts.get(3).copied() == Some("scale") && !dims.is_empty()))
            {
                let ec = dims[dims.len() - 1] as usize;
                if ec > 0 {
                    return TensorRole::PackedExperts {
                        layer,
                        expert_count: ec,
                    };
                }
            }
        }
    }
    TensorRole::PinnedSpine
}

impl GgufModelFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = MmapRegion::open_readonly(path)?;
        let file_len = mmap.len() as u64;
        let mut cur = Cursor::new(mmap.as_slice());

        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(MoeMmapError::format(
                "invalid_gguf_magic",
                "File does not begin with GGUF magic",
            ));
        }
        let version = cur.u32_le()?;
        if version != GGUF_VERSION {
            return Err(MoeMmapError::format(
                "unsupported_gguf_version",
                format!("Expected GGUF v{GGUF_VERSION}, got v{version}"),
            ));
        }

        let tensor_count = cur.u64_le()?;
        let kv_count = cur.u64_le()?;
        if tensor_count > MAX_GGUF_TENSORS {
            return Err(MoeMmapError::format(
                "too_many_tensors",
                format!("tensor_count={tensor_count} exceeds ceiling"),
            ));
        }
        if kv_count > MAX_GGUF_KV {
            return Err(MoeMmapError::format(
                "too_many_kv",
                format!("kv_count={kv_count} exceeds ceiling"),
            ));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = cur.gguf_string()?;
            let tid = cur.u32_le()?;
            let val = cur.meta_val_by_type(tid, 0)?;
            if metadata.insert(key.clone(), val).is_some() {
                return Err(MoeMmapError::format(
                    "duplicate_gguf_key",
                    format!("Duplicate GGUF metadata key: {key}"),
                ));
            }
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufMetaVal::as_u64)
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(MoeMmapError::format(
                "invalid_gguf_alignment",
                format!("general.alignment={alignment} must be a non-zero power of two"),
            ));
        }

        let architecture = metadata
            .get("general.architecture")
            .and_then(GgufMetaVal::as_str)
            .unwrap_or("gemma4")
            .to_string();

        let block_count = metadata
            .get(&format!("{architecture}.block_count"))
            .and_then(GgufMetaVal::as_u64)
            .unwrap_or(1) as usize;
        let embedding_length = metadata
            .get(&format!("{architecture}.embedding_length"))
            .and_then(GgufMetaVal::as_u64)
            .unwrap_or(64) as usize;
        let expert_count = metadata
            .get(&format!("{architecture}.expert_count"))
            .and_then(GgufMetaVal::as_u64)
            .unwrap_or(8) as usize;
        let expert_used_count = metadata
            .get(&format!("{architecture}.expert_used_count"))
            .and_then(GgufMetaVal::as_u64)
            .unwrap_or(2) as usize;

        struct RawTensorEntry {
            name: String,
            dims: Vec<u64>,
            ggml_type: GgmlType,
            rel_offset: u64,
            byte_size_u64: u64,
        }

        let mut raw_entries = Vec::with_capacity((tensor_count as usize).min(4096));
        let mut seen_names = HashSet::new();
        for _ in 0..tensor_count {
            let name = cur.gguf_string()?;
            if name.is_empty() {
                return Err(MoeMmapError::format(
                    "empty_tensor_name",
                    "Empty tensor name in GGUF",
                ));
            }
            if !seen_names.insert(name.clone()) {
                return Err(MoeMmapError::format(
                    "duplicate_tensor_name",
                    format!("Duplicate GGUF tensor name: {name}"),
                ));
            }
            let n_dims = cur.u32_le()?;
            if n_dims == 0 || n_dims > 4 {
                return Err(MoeMmapError::format(
                    "invalid_n_dims",
                    format!("Tensor {name} has n_dims={n_dims} outside 1..=4"),
                ));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.u64_le()?);
            }
            let ggml_type = GgmlType::from_u32(cur.u32_le()?)?;
            let rel_offset = cur.u64_le()?;
            if rel_offset % alignment != 0 {
                return Err(MoeMmapError::format(
                    "unaligned_tensor_offset",
                    format!("Tensor {name} rel_offset={rel_offset} not aligned to {alignment}"),
                ));
            }
            let byte_size_u64 = ggml_type.byte_size(&dims)?;
            raw_entries.push(RawTensorEntry {
                name,
                dims,
                ggml_type,
                rel_offset,
                byte_size_u64,
            });
        }

        // Compute aligned tensor_data_offset via checked arithmetic.
        let pos_u64 = cur.pos as u64;
        let align_mask = alignment - 1;
        let data_offset_u64 = pos_u64
            .checked_add(align_mask)
            .map(|v| v & !align_mask)
            .ok_or_else(|| {
                MoeMmapError::format("data_offset_overflow", "tensor_data_offset overflow")
            })?;
        if data_offset_u64 > file_len {
            return Err(MoeMmapError::format(
                "header_past_eof",
                format!("Aligned tensor data offset {data_offset_u64} exceeds file len {file_len}"),
            ));
        }

        // Verify all tensor spans lie inside file and do NOT overlap.
        let mut span_check: Vec<(u64, u64, usize)> = Vec::with_capacity(raw_entries.len());
        let mut tensors = Vec::with_capacity(raw_entries.len());
        let mut tensor_index = BTreeMap::new();

        for (idx, ent) in raw_entries.into_iter().enumerate() {
            let abs_u64 = data_offset_u64.checked_add(ent.rel_offset).ok_or_else(|| {
                MoeMmapError::format("tensor_abs_overflow", "Tensor abs offset overflow")
            })?;
            let end_u64 = abs_u64.checked_add(ent.byte_size_u64).ok_or_else(|| {
                MoeMmapError::format("tensor_end_overflow", "Tensor end offset overflow")
            })?;
            if end_u64 > file_len {
                return Err(MoeMmapError::format(
                    "tensor_out_of_bounds",
                    format!(
                        "Tensor {} span [{}..{}) exceeds file len {}",
                        ent.name, abs_u64, end_u64, file_len
                    ),
                ));
            }
            let abs_offset = usize::try_from(abs_u64).map_err(|_| {
                MoeMmapError::format("offset_usize_overflow", "abs_offset overflow")
            })?;
            let byte_size = usize::try_from(ent.byte_size_u64)
                .map_err(|_| MoeMmapError::format("size_usize_overflow", "byte_size overflow"))?;
            let role = classify_tensor_role(&ent.name, &ent.dims);
            span_check.push((abs_u64, end_u64, idx));
            tensor_index.insert(ent.name.clone(), idx);
            tensors.push(GgufTensorInfo {
                name: ent.name,
                dims: ent.dims,
                ggml_type: ent.ggml_type,
                rel_offset: ent.rel_offset,
                abs_offset,
                byte_size,
                role,
            });
        }

        span_check.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for w in span_check.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(MoeMmapError::format(
                    "overlapping_tensor_spans",
                    format!(
                        "Corrupt GGUF tensor overlap: {} ends at {} > {} starts at {}",
                        tensors[w[0].2].name, w[0].1, tensors[w[1].2].name, w[1].0
                    ),
                ));
            }
        }

        let arch = ModelArchSummary {
            architecture,
            alignment,
            block_count,
            embedding_length,
            expert_count,
            expert_used_count,
            tensor_data_offset: data_offset_u64 as usize,
        };

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            tensor_index,
            arch,
        })
    }

    pub fn tensor_by_name(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensor_slice(&self, info: &GgufTensorInfo) -> Result<&[u8]> {
        self.mmap.slice(info.abs_offset, info.byte_size)
    }
}

/// Convert IEEE 754 binary16 (f16) bits to finite f32 without external crates.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        0 // clamp NaN/Inf safely to 0.0 for defensive inference
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    let f = f32::from_bits(out_bits);
    if f.is_finite() {
        f
    } else {
        0.0
    }
}

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Evaluate matrix-vector dot products directly on mapped GGUF tensor bytes (`F32` or `Q4_0` or `Q4_K` blocks).
pub fn eval_tensor_matvec(
    ggml_type: GgmlType,
    bytes: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>> {
    if input.len() != cols || rows == 0 || cols == 0 {
        return Err(MoeMmapError::format(
            "matvec_dim_mismatch",
            format!(
                "Expected input len {cols}, got {} (rows={rows})",
                input.len()
            ),
        ));
    }
    let mut out = vec![0.0_f32; rows];
    match ggml_type {
        GgmlType::F32 => {
            let expected = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| MoeMmapError::format("f32_size_overflow", "F32 span overflow"))?;
            if bytes.len() < expected {
                return Err(MoeMmapError::format("f32_truncated", "F32 slice too small"));
            }
            for (r, out_val) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                let base = r * cols * 4;
                for (c, &xv) in input.iter().enumerate() {
                    let off = base + c * 4;
                    let w = f32::from_le_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                    ]);
                    acc += w * xv;
                }
                *out_val = acc;
            }
        }
        GgmlType::Q4_0 => {
            if !cols.is_multiple_of(32) {
                return Err(MoeMmapError::format(
                    "q4_0_cols_unaligned",
                    "Q4_0 requires cols % 32 == 0",
                ));
            }
            let blocks_per_row = cols / 32;
            let row_bytes = blocks_per_row.checked_mul(18).ok_or_else(|| {
                MoeMmapError::format("q4_0_size_overflow", "Q4_0 row_bytes overflow")
            })?;
            let total_bytes = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| MoeMmapError::format("q4_0_size_overflow", "Q4_0 span overflow"))?;
            if bytes.len() < total_bytes {
                return Err(MoeMmapError::format(
                    "q4_0_truncated",
                    "Q4_0 slice too small",
                ));
            }
            for (r, out_val) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                let rbase = r * row_bytes;
                for b in 0..blocks_per_row {
                    let b_off = rbase + b * 18;
                    let d = f16_to_f32(u16::from_le_bytes([bytes[b_off], bytes[b_off + 1]]));
                    let xbase = b * 32;
                    for j in 0..16 {
                        let q = bytes[b_off + 2 + j];
                        let q0 = ((q & 0x0f) as i32) - 8;
                        let q1 = (((q >> 4) & 0x0f) as i32) - 8;
                        acc += d
                            * ((q0 as f32) * input[xbase + j]
                                + (q1 as f32) * input[xbase + j + 16]);
                    }
                }
                *out_val = acc;
            }
        }
        GgmlType::Q4K => {
            if !cols.is_multiple_of(256) {
                return Err(MoeMmapError::format(
                    "q4_k_cols_unaligned",
                    "Q4_K requires cols % 256 == 0",
                ));
            }
            let blocks_per_row = cols / 256;
            let row_bytes = blocks_per_row.checked_mul(144).ok_or_else(|| {
                MoeMmapError::format("q4_k_size_overflow", "Q4_K row_bytes overflow")
            })?;
            let total_bytes = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| MoeMmapError::format("q4_k_size_overflow", "Q4_K span overflow"))?;
            if bytes.len() < total_bytes {
                return Err(MoeMmapError::format(
                    "q4_k_truncated",
                    "Q4_K slice too small",
                ));
            }
            for (r, out_val) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                let rbase = r * row_bytes;
                for b in 0..blocks_per_row {
                    let b_off = rbase + b * 144;
                    let d = f16_to_f32(u16::from_le_bytes([bytes[b_off], bytes[b_off + 1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([bytes[b_off + 2], bytes[b_off + 3]]));
                    let scales = &bytes[b_off + 4..b_off + 16];
                    let qs = &bytes[b_off + 16..b_off + 144];
                    let xbase = b * 256;
                    for sb in 0..4 {
                        let is = sb * 2;
                        let (sc0_u, mn0_u) = get_scale_min_k4(is, scales);
                        let (sc1_u, mn1_u) = get_scale_min_k4(is + 1, scales);
                        let sc0 = (sc0_u as f32) * d;
                        let mn0 = (mn0_u as f32) * dmin;
                        let sc1 = (sc1_u as f32) * d;
                        let mn1 = (mn1_u as f32) * dmin;
                        let q_off = sb * 32;
                        for l in 0..32 {
                            let qbyte = qs[q_off + l];
                            let w0 = sc0 * ((qbyte & 0x0f) as f32) - mn0;
                            let w1 = sc1 * (((qbyte >> 4) & 0x0f) as f32) - mn1;
                            acc += w0 * input[xbase + sb * 64 + l]
                                + w1 * input[xbase + sb * 64 + 32 + l];
                        }
                    }
                }
                *out_val = acc;
            }
        }
        other => {
            return Err(MoeMmapError::format(
                "eval_type_unsupported",
                format!("Direct matvec unsupported for {:?}", other),
            ));
        }
    }
    Ok(out)
}
