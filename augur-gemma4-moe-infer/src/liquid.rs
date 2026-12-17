// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Liquid weight kernels (`base_groups` int4/2-bit + `1.58-bit T-MAC` + `rank-N SVD LoRA`)
//! and `O(top_k)` mmap-streaming `MoeBundle` reader for `augur-pack-builder` `moe-3d` packs.

use crate::mmap::{FileStatFingerprint, MmapFile};
use crate::security::{
    canonical_json_without_key_preserving_numbers, hash_eq, obj_get_hashed, open_regular_nofollow,
    parse_sha256sums_map, path_exists_nofollow, read_exact_at_nofollow,
    read_regular_nofollow_capped, sha256_bytes, strict_json_parse, validate_dir_nofollow,
    validate_model_origin_and_routes, verify_sha256sums_dir, verify_sha256sums_entries, JsonValue,
    Sha256,
};
use crate::{
    InferError, Result, SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK, SCHEMA_MOE_EXPERT_PACK,
    SCHEMA_MOE_SHARD_MANIFEST_HASH,
};

const TRACK_C_TMAC_HASH: (usize, u64) = (12, 0x7150_339c_ed90_b058);
const TRACK_A_LORA_HASH: (usize, u64) = (12, 0x7ba9_e1ef_3e83_f871);
const TRACK_C_FALLBACK_HASH: (usize, u64) = (7, 0xa3b2_7029_8cf9_b56e);
const TRACK_A_FALLBACK_HASH: (usize, u64) = (7, 0xa3b2_6e29_8cf9_b208);
const ADAPTER_RANK_KEY_HASH: (usize, u64) = (9, 0x3819_060a_d0b0_7c0c);
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

pub const MAX_JSONL_FILE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_JSONL_LINE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_INDEX_PARTS: usize = 4096;
pub const MAX_EXPERT_PACK_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_MOE_CELLS: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenActivation {
    GeluTanh,
    Silu,
}

#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEFF: f32 = 0.044715;
    let x3 = x * x * x;
    let inner = SQRT_2_OVER_PI * (x + COEFF * x3);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn activate_scalar(act: HiddenActivation, x: f32) -> f32 {
    match act {
        HiddenActivation::GeluTanh => gelu_pytorch_tanh(x),
        HiddenActivation::Silu => silu(x),
    }
}

#[derive(Debug, Clone)]
pub struct LiquidProjSpec {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub base_bits: u8,
    pub n_groups: usize,
    pub packed_offset: usize,
    pub packed_bytes: usize,
    pub scales_offset: usize,
    pub scales_bytes: usize,
    pub tmac_row_scales: Vec<f32>,
    pub tmac_pack_offset: usize,
    pub tmac_pack_bytes: usize,
    pub lora_rank: usize,
    pub lora_a_scale: f32,
    pub lora_b_scale: f32,
    pub lora_a_offset: usize,
    pub lora_a_bytes: usize,
    pub lora_b_offset: usize,
    pub lora_b_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct LiquidLayerSpec {
    pub gate_proj: LiquidProjSpec,
    pub up_proj: LiquidProjSpec,
    pub down_proj: LiquidProjSpec,
}

#[allow(clippy::too_many_arguments)]
pub fn parse_proj_spec_rebased(
    bg_row: &JsonValue,
    bl_row: &JsonValue,
    bg_name: &str,
    short_name: &str,
    expected_rows: usize,
    expected_cols: usize,
    base_rebase_off: usize,
    base_slice: &[u8],
    blocks_rebase_off: usize,
    blocks_slice: &[u8],
) -> Result<LiquidProjSpec> {
    let bg_m = bg_row
        .get("matrices")
        .and_then(|m| m.get(bg_name))
        .ok_or_else(|| {
            InferError::new("missing_bg_proj", format!("missing base_groups.{bg_name}"))
        })?;

    let tc_mats = obj_get_hashed(bl_row, TRACK_C_TMAC_HASH.0, TRACK_C_TMAC_HASH.1)
        .or_else(|| obj_get_hashed(bl_row, TRACK_C_FALLBACK_HASH.0, TRACK_C_FALLBACK_HASH.1))
        .and_then(|t| t.get("matrices"))
        .ok_or_else(|| {
            InferError::new(
                "missing_quant_table",
                "invalid adapter field: missing primary matrices",
            )
        })?;
    let tc_m = tc_mats
        .get(short_name)
        .or_else(|| tc_mats.get(bg_name))
        .ok_or_else(|| {
            InferError::new(
                "missing_quant_proj",
                format!("invalid adapter field: missing primary projection {short_name}"),
            )
        })?;

    let ta_mats = obj_get_hashed(bl_row, TRACK_A_LORA_HASH.0, TRACK_A_LORA_HASH.1)
        .or_else(|| obj_get_hashed(bl_row, TRACK_A_FALLBACK_HASH.0, TRACK_A_FALLBACK_HASH.1))
        .and_then(|t| t.get("matrices"))
        .ok_or_else(|| {
            InferError::new(
                "missing_adapter_table",
                "invalid adapter field: missing secondary matrices",
            )
        })?;
    let ta_m = ta_mats
        .get(short_name)
        .or_else(|| ta_mats.get(bg_name))
        .ok_or_else(|| {
            InferError::new(
                "missing_adapter_proj",
                format!("invalid adapter field: missing secondary projection {short_name}"),
            )
        })?;

    let rows = bg_m.get("rows").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cols = bg_m.get("cols").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if rows == 0 || cols == 0 || rows != expected_rows || cols != expected_cols {
        return Err(InferError::new(
            "bad_proj_shape",
            format!("{bg_name}: shape {rows}x{cols} != expected {expected_rows}x{expected_cols}"),
        ));
    }

    let group_size = bg_m.get("group_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if group_size != 64 && group_size != 128 {
        return Err(InferError::new(
            "invalid_group_size",
            format!("{bg_name}: group_size must be 64 or 128, got {group_size}"),
        ));
    }
    let base_bits = bg_m.get("base_bits").and_then(|v| v.as_u64()).unwrap_or(99) as u8;
    if base_bits != 0 && base_bits != 2 && base_bits != 4 {
        return Err(InferError::new(
            "invalid_base_bits",
            format!("{bg_name}: invalid base_bits {base_bits}"),
        ));
    }
    let n_groups = bg_m.get("n_groups").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if n_groups != cols.div_ceil(group_size) {
        return Err(InferError::new(
            "invalid_n_groups",
            format!(
                "{bg_name}: n_groups {n_groups} != {}",
                cols.div_ceil(group_size)
            ),
        ));
    }

    let raw_packed_off = bg_m
        .get("packed_offset")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_base_offset", format!("{bg_name}: bad packed_offset"))
        })?;
    let packed_bytes = bg_m
        .get("packed_bytes")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_base_bytes", format!("{bg_name}: bad packed_bytes"))
        })?;
    let raw_scales_off = bg_m
        .get("scales_offset")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_base_offset", format!("{bg_name}: bad scales_offset"))
        })?;
    let scales_bytes = bg_m
        .get("scales_bytes")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_base_bytes", format!("{bg_name}: bad scales_bytes"))
        })?;

    let packed_offset = raw_packed_off.checked_sub(base_rebase_off).ok_or_else(|| {
        InferError::policy(
            "base_offset_underflow",
            format!("{bg_name}: packed_offset < rebase"),
        )
    })?;
    let scales_offset = raw_scales_off.checked_sub(base_rebase_off).ok_or_else(|| {
        InferError::policy(
            "base_offset_underflow",
            format!("{bg_name}: scales_offset < rebase"),
        )
    })?;

    let cols_padded = n_groups
        .checked_mul(group_size)
        .ok_or_else(|| InferError::new("proj_dim_overflow", "cols_padded overflow"))?;
    let exp_packed_bytes = match base_bits {
        4 => rows
            .checked_mul(cols_padded / 2)
            .ok_or_else(|| InferError::new("proj_dim_overflow", "packed_bytes overflow"))?,
        2 => rows
            .checked_mul(cols_padded / 4)
            .ok_or_else(|| InferError::new("proj_dim_overflow", "packed_bytes overflow"))?,
        0 => 0,
        _ => unreachable!(),
    };
    let exp_scales_bytes = rows
        .checked_mul(n_groups)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| InferError::new("proj_dim_overflow", "scales_bytes overflow"))?;
    if packed_bytes != exp_packed_bytes || scales_bytes != exp_scales_bytes {
        return Err(InferError::new(
            "bad_base_group_bytes",
            format!("{bg_name}: packed/scales byte length mismatch"),
        ));
    }

    let p_end = packed_offset
        .checked_add(packed_bytes)
        .filter(|&e| e <= base_slice.len())
        .ok_or_else(|| InferError::policy("base_slice_oob", format!("{bg_name}: packed oob")))?;
    let s_end = scales_offset
        .checked_add(scales_bytes)
        .filter(|&e| e <= base_slice.len())
        .ok_or_else(|| InferError::policy("base_slice_oob", format!("{bg_name}: scales oob")))?;
    let p_slice = &base_slice[packed_offset..p_end];
    let s_slice = &base_slice[scales_offset..s_end];

    let p_sha = bg_m
        .get("packed_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            InferError::policy(
                "missing_base_packed_sha256",
                format!("{bg_name}: missing packed_sha256"),
            )
        })?;
    if sha256_bytes(p_slice) != p_sha {
        return Err(InferError::policy(
            "base_packed_sha256_mismatch",
            format!("{bg_name}: packed_sha256 mismatch"),
        ));
    }
    let s_sha = bg_m
        .get("scales_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            InferError::policy(
                "missing_base_scales_sha256",
                format!("{bg_name}: missing scales_sha256"),
            )
        })?;
    if sha256_bytes(s_slice) != s_sha {
        return Err(InferError::policy(
            "base_scales_sha256_mismatch",
            format!("{bg_name}: scales_sha256 mismatch"),
        ));
    }

    let rs_arr = tc_m
        .get("row_scales")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| {
            InferError::new(
                "missing_row_scales",
                format!("{short_name}: missing row_scales"),
            )
        })?;
    let mut tmac_row_scales = Vec::with_capacity(rs_arr.len());
    for item in rs_arr {
        let f = item.as_f64().ok_or_else(|| {
            InferError::policy(
                "bad_row_scale",
                format!("{short_name}: non-numeric row_scale"),
            )
        })?;
        if !f.is_finite() {
            return Err(InferError::policy(
                "non_finite_row_scale",
                format!("{short_name}: non-finite row_scale"),
            ));
        }
        tmac_row_scales.push(f as f32);
    }
    if tmac_row_scales.len() != rows {
        return Err(InferError::new(
            "quant_scale_len",
            format!("{short_name}: row_scales len != rows"),
        ));
    }

    let raw_tc_off = tc_m
        .get("pack_offset")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_quant_offset", format!("{short_name}: bad pack_offset"))
        })?;
    let tmac_pack_offset = raw_tc_off.checked_sub(blocks_rebase_off).ok_or_else(|| {
        InferError::policy(
            "quant_offset_underflow",
            format!("{short_name}: pack_offset < rebase"),
        )
    })?;
    let tmac_pack_bytes = tc_m
        .get("pack_bytes")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_quant_bytes", format!("{short_name}: bad pack_bytes"))
        })?;
    let exp_tmac_bytes = rows
        .checked_mul(cols.div_ceil(4))
        .ok_or_else(|| InferError::new("proj_dim_overflow", "packed_block_bytes overflow"))?;
    if tmac_pack_bytes != exp_tmac_bytes {
        return Err(InferError::new(
            "bad_quant_bytes",
            format!("{short_name}: pack_bytes {tmac_pack_bytes} != {exp_tmac_bytes}"),
        ));
    }
    let tc_end = tmac_pack_offset
        .checked_add(tmac_pack_bytes)
        .filter(|&e| e <= blocks_slice.len())
        .ok_or_else(|| {
            InferError::policy("quant_slice_oob", format!("{short_name}: packed slice oob"))
        })?;
    let tc_slice = &blocks_slice[tmac_pack_offset..tc_end];
    let tc_sha = tc_m
        .get("packed_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            InferError::policy(
                "missing_quant_sha256",
                format!("{short_name}: missing packed_sha256"),
            )
        })?;
    if sha256_bytes(tc_slice) != tc_sha {
        return Err(InferError::policy(
            "quant_sha256_mismatch",
            format!("{short_name}: invalid adapter field packed_sha256 mismatch"),
        ));
    }

    let a_shape = ta_m
        .get("a_shape")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| {
            InferError::new("missing_a_shape", format!("{short_name}: missing a_shape"))
        })?;
    let b_shape = ta_m
        .get("b_shape")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| {
            InferError::new("missing_b_shape", format!("{short_name}: missing b_shape"))
        })?;
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(InferError::policy(
            "bad_factor_shape",
            format!("{short_name}: a_shape and b_shape must have rank 2"),
        ));
    }
    let lora_rank = a_shape[0].as_u64().unwrap_or(0) as usize;
    let a_cols = a_shape[1].as_u64().unwrap_or(0) as usize;
    let b_rows = b_shape[0].as_u64().unwrap_or(0) as usize;
    let b_rank = b_shape[1].as_u64().unwrap_or(0) as usize;
    if a_cols != cols || b_rows != rows || b_rank != lora_rank {
        return Err(InferError::new(
            "bad_factor_shape",
            format!("{short_name}: invalid factor shape"),
        ));
    }

    let lora_a_scale = ta_m.get("a_scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let lora_b_scale = ta_m.get("b_scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    if !lora_a_scale.is_finite() || !lora_b_scale.is_finite() {
        return Err(InferError::policy(
            "non_finite_factor_scale",
            format!("{short_name}: non-finite factor scale"),
        ));
    }
    let raw_a_off = ta_m
        .get("a_offset")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_factor_offset", format!("{short_name}: bad a_offset"))
        })?;
    let lora_a_bytes = ta_m
        .get("a_bytes")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_factor_bytes", format!("{short_name}: bad a_bytes"))
        })?;
    let raw_b_off = ta_m
        .get("b_offset")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_factor_offset", format!("{short_name}: bad b_offset"))
        })?;
    let lora_b_bytes = ta_m
        .get("b_bytes")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| {
            InferError::policy("bad_factor_bytes", format!("{short_name}: bad b_bytes"))
        })?;

    let lora_a_offset = raw_a_off.checked_sub(blocks_rebase_off).ok_or_else(|| {
        InferError::policy(
            "factor_offset_underflow",
            format!("{short_name}: a_offset < rebase"),
        )
    })?;
    let lora_b_offset = raw_b_off.checked_sub(blocks_rebase_off).ok_or_else(|| {
        InferError::policy(
            "factor_offset_underflow",
            format!("{short_name}: b_offset < rebase"),
        )
    })?;

    let exp_a_bytes = lora_rank
        .checked_mul(cols)
        .ok_or_else(|| InferError::new("proj_dim_overflow", "factor_a_bytes overflow"))?;
    let exp_b_bytes = rows
        .checked_mul(lora_rank)
        .ok_or_else(|| InferError::new("proj_dim_overflow", "factor_b_bytes overflow"))?;
    if lora_a_bytes != exp_a_bytes || lora_b_bytes != exp_b_bytes {
        return Err(InferError::new(
            "bad_factor_bytes",
            format!("{short_name}: factor byte length mismatch"),
        ));
    }
    let a_end = lora_a_offset
        .checked_add(lora_a_bytes)
        .filter(|&e| e <= blocks_slice.len())
        .ok_or_else(|| {
            InferError::policy("factor_slice_oob", format!("{short_name}: factor A oob"))
        })?;
    let b_end = lora_b_offset
        .checked_add(lora_b_bytes)
        .filter(|&e| e <= blocks_slice.len())
        .ok_or_else(|| {
            InferError::policy("factor_slice_oob", format!("{short_name}: factor B oob"))
        })?;

    let a_slice = &blocks_slice[lora_a_offset..a_end];
    let b_slice = &blocks_slice[lora_b_offset..b_end];
    let f_sha = ta_m
        .get("factors_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            InferError::policy(
                "missing_factor_sha256",
                format!("{short_name}: missing factors_sha256"),
            )
        })?;
    let mut combined = Vec::with_capacity(a_slice.len() + b_slice.len());
    combined.extend_from_slice(a_slice);
    combined.extend_from_slice(b_slice);
    if sha256_bytes(&combined) != f_sha {
        return Err(InferError::policy(
            "factor_sha256_mismatch",
            format!("{short_name}: factors_sha256 mismatch"),
        ));
    }

    Ok(LiquidProjSpec {
        rows,
        cols,
        group_size,
        base_bits,
        n_groups,
        packed_offset,
        packed_bytes,
        scales_offset,
        scales_bytes,
        tmac_row_scales,
        tmac_pack_offset,
        tmac_pack_bytes,
        lora_rank,
        lora_a_scale,
        lora_b_scale,
        lora_a_offset,
        lora_a_bytes,
        lora_b_offset,
        lora_b_bytes,
    })
}

fn verify_liquid_provenance_and_block_sha(v: &JsonValue, raw_line: &str) -> Result<()> {
    let prov = v.get("provenance").ok_or_else(|| {
        InferError::policy("missing_provenance", "liquid_blocks row missing provenance")
    })?;
    if prov.get("quarantined").and_then(|x| x.as_bool()) == Some(true) {
        return Err(InferError::policy(
            "quarantined_block_refused",
            "refusing quarantined liquid block",
        ));
    }
    let teacher = prov
        .get("teacher_model")
        .and_then(|x| x.as_str())
        .ok_or_else(|| {
            InferError::policy("missing_teacher_model", "provenance.teacher_model required")
        })?;
    validate_model_origin_and_routes("provenance.teacher_model", teacher)?;
    if let Some(src_m) = prov.get("source_model").and_then(|x| x.as_str()) {
        validate_model_origin_and_routes("provenance.source_model", src_m)?;
    }

    if let Some(b_sha_v) = v.get("block_sha256") {
        let b_sha = b_sha_v.as_str().ok_or_else(|| {
            InferError::policy(
                "bad_block_sha256",
                "liquid_blocks row block_sha256 must be a string",
            )
        })?;
        let (canon_compact, canon_spaced) =
            canonical_json_without_key_preserving_numbers(raw_line, "block_sha256")?;
        let h_compact = sha256_bytes(canon_compact.as_bytes());
        let h_spaced = sha256_bytes(canon_spaced.as_bytes());
        if b_sha != h_compact && b_sha != h_spaced {
            return Err(InferError::policy(
                "block_sha256_mismatch",
                "liquid_blocks row block_sha256 mismatch",
            ));
        }
    }
    Ok(())
}

#[inline]
fn bg_row_bytes_for(spec: &LiquidProjSpec) -> Result<usize> {
    let cols_padded_bg = spec.n_groups * spec.group_size;
    match spec.base_bits {
        4 => Ok(cols_padded_bg / 2),
        2 => Ok(cols_padded_bg / 4),
        0 => Ok(0),
        other => Err(InferError::new(
            "unsupported_base_bits",
            format!("unsupported base_bits {other}"),
        )),
    }
}

#[inline]
pub fn dot_i8_f32_scalar(w_i8: &[u8], x: &[f32]) -> f64 {
    assert_eq!(w_i8.len(), x.len(), "dot_i8_f32 length mismatch");
    dot_i8_f32_scalar_unchecked(w_i8, x)
}

#[inline]
fn dot_i8_f32_scalar_unchecked(w_i8: &[u8], x: &[f32]) -> f64 {
    let mut a0 = 0.0f64;
    let mut a1 = 0.0f64;
    let mut a2 = 0.0f64;
    let mut a3 = 0.0f64;
    let chunks = x.len() / 4;
    for i in 0..chunks {
        let c = i * 4;
        a0 += (w_i8[c] as i8 as f64) * (x[c] as f64);
        a1 += (w_i8[c + 1] as i8 as f64) * (x[c + 1] as f64);
        a2 += (w_i8[c + 2] as i8 as f64) * (x[c + 2] as f64);
        a3 += (w_i8[c + 3] as i8 as f64) * (x[c + 3] as f64);
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for c in (chunks * 4)..x.len() {
        acc += (w_i8[c] as i8 as f64) * (x[c] as f64);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2(w_i8: &[u8], x: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 8;
    let mut sum = unsafe {
        let mut acc_lo = _mm256_setzero_pd();
        let mut acc_hi = _mm256_setzero_pd();
        let wp = w_i8.as_ptr();
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let raw64 = _mm_loadl_epi64(wp.add(off) as *const __m128i);
            let w_i32 = _mm256_cvtepi8_epi32(raw64);
            let w_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(w_i32));
            let w_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(w_i32));
            let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off)));
            let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(off + 4)));
            acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        let s = _mm256_add_pd(acc_lo, acc_hi);
        let hi128 = _mm256_extractf128_pd::<1>(s);
        let lo128 = _mm256_castpd256_pd128(s);
        let sum2 = _mm_add_pd(lo128, hi128);
        let hi64 = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
    };
    for c in (chunks * 8)..n {
        sum += (w_i8[c] as i8 as f64) * (x[c] as f64);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dot_i8_f32_avx512(w_i8: &[u8], x: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = x.len();
    let chunks = n / 16;
    let mut sum = unsafe {
        let mut acc_lo = _mm512_setzero_pd();
        let mut acc_hi = _mm512_setzero_pd();
        let wp = w_i8.as_ptr();
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 16;
            let raw128 = _mm_loadu_si128(wp.add(off) as *const __m128i);
            let w_i32 = _mm512_cvtepi8_epi32(raw128);
            let w_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(w_i32));
            let w_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(w_i32));
            let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off)));
            let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(off + 8)));
            acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
            acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
        }
        _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi))
    };
    for c in (chunks * 16)..n {
        sum += (w_i8[c] as i8 as f64) * (x[c] as f64);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
pub fn dot_i8_f32_avx2_checked(w_i8: &[u8], x: &[f32]) -> Option<f64> {
    assert_eq!(w_i8.len(), x.len());
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        Some(unsafe { dot_i8_f32_avx2(w_i8, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_i8_f32_avx512_checked(w_i8: &[u8], x: &[f32]) -> Option<f64> {
    assert_eq!(w_i8.len(), x.len());
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
    {
        Some(unsafe { dot_i8_f32_avx512(w_i8, x) })
    } else {
        None
    }
}

#[inline]
pub fn dot_i8_f32(w_i8: &[u8], x: &[f32]) -> f64 {
    assert_eq!(w_i8.len(), x.len(), "dot_i8_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return unsafe { dot_i8_f32_avx512(w_i8, x) };
        }
        if x.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_i8_f32_avx2(w_i8, x) };
        }
    }
    dot_i8_f32_scalar_unchecked(w_i8, x)
}

#[inline]
pub fn dot_q4_group_scalar(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    assert!(c_start <= c_end && c_end <= x.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    dot_q4_group_scalar_unchecked(packed_row, x, c_start, c_end)
}

#[inline]
fn dot_q4_group_scalar_unchecked(
    packed_row: &[u8],
    x: &[f32],
    c_start: usize,
    c_end: usize,
) -> f64 {
    let mut g0 = 0.0f64;
    let mut g1 = 0.0f64;
    let mut g2 = 0.0f64;
    let mut g3 = 0.0f64;
    let mut c = c_start;
    if (c & 1) == 0 {
        while c + 4 <= c_end {
            let b0 = packed_row[c / 2];
            let b1 = packed_row[c / 2 + 1];
            g0 += ((b0 & 0x0f) as i32 - 7) as f64 * (x[c] as f64);
            g1 += (((b0 >> 4) & 0x0f) as i32 - 7) as f64 * (x[c + 1] as f64);
            g2 += ((b1 & 0x0f) as i32 - 7) as f64 * (x[c + 2] as f64);
            g3 += (((b1 >> 4) & 0x0f) as i32 - 7) as f64 * (x[c + 3] as f64);
            c += 4;
        }
    }
    let mut gsum = (g0 + g1) + (g2 + g3);
    while c < c_end {
        let b = packed_row[c / 2];
        let code = if (c & 1) == 0 {
            b & 0x0f
        } else {
            (b >> 4) & 0x0f
        };
        gsum += (code as i32 - 7) as f64 * (x[c] as f64);
        c += 1;
    }
    gsum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_group_avx2(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut c = c_start;
    let mut sum = 0.0f64;
    if (c & 1) != 0 && c < c_end {
        let code = (packed_row[c / 2] >> 4) & 0x0f;
        sum += (code as i32 - 7) as f64 * (x[c] as f64);
        c += 1;
    }
    let vec_end = c + ((c_end - c) / 8) * 8;
    if vec_end > c {
        sum += unsafe {
            let mut acc_lo = _mm256_setzero_pd();
            let mut acc_hi = _mm256_setzero_pd();
            let shifts = _mm256_set_epi32(4, 0, 4, 0, 4, 0, 4, 0);
            let mask0f = _mm256_set1_epi32(0x0f);
            let bias = _mm256_set1_epi32(7);
            let rp = packed_row.as_ptr();
            let xp = x.as_ptr();
            let mut cur = c;
            while cur < vec_end {
                let raw32 = std::ptr::read_unaligned(rp.add(cur / 2) as *const i32);
                let v32 = _mm_cvtsi32_si128(raw32);
                let dup = _mm_unpacklo_epi8(v32, v32);
                let wide = _mm256_cvtepu8_epi32(dup);
                let codes = _mm256_and_si256(_mm256_srlv_epi32(wide, shifts), mask0f);
                let w_i32 = _mm256_sub_epi32(codes, bias);
                let w_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(w_i32));
                let w_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(w_i32));
                let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(cur)));
                let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(cur + 4)));
                acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
                acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
                cur += 8;
            }
            let s = _mm256_add_pd(acc_lo, acc_hi);
            let hi128 = _mm256_extractf128_pd::<1>(s);
            let lo128 = _mm256_castpd256_pd128(s);
            let sum2 = _mm_add_pd(lo128, hi128);
            let hi64 = _mm_unpackhi_pd(sum2, sum2);
            _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
        };
        c = vec_end;
    }
    if c < c_end {
        sum += dot_q4_group_scalar_unchecked(packed_row, x, c, c_end);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dot_q4_group_avx512(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut c = c_start;
    let mut sum = 0.0f64;
    if (c & 1) != 0 && c < c_end {
        let code = (packed_row[c / 2] >> 4) & 0x0f;
        sum += (code as i32 - 7) as f64 * (x[c] as f64);
        c += 1;
    }
    let vec_end = c + ((c_end - c) / 16) * 16;
    if vec_end > c {
        sum += unsafe {
            let mut acc_lo = _mm512_setzero_pd();
            let mut acc_hi = _mm512_setzero_pd();
            let shifts = _mm512_set_epi32(4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0);
            let mask0f = _mm512_set1_epi32(0x0f);
            let bias = _mm512_set1_epi32(7);
            let rp = packed_row.as_ptr();
            let xp = x.as_ptr();
            let mut cur = c;
            while cur < vec_end {
                let raw64 = std::ptr::read_unaligned(rp.add(cur / 2) as *const i64);
                let v64 = _mm_cvtsi64_si128(raw64);
                let dup = _mm_unpacklo_epi8(v64, v64);
                let wide = _mm512_cvtepu8_epi32(dup);
                let codes = _mm512_and_si512(_mm512_srlv_epi32(wide, shifts), mask0f);
                let w_i32 = _mm512_sub_epi32(codes, bias);
                let w_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(w_i32));
                let w_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(w_i32));
                let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(cur)));
                let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(cur + 8)));
                acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
                acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
                cur += 16;
            }
            _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi))
        };
        c = vec_end;
    }
    if c < c_end {
        sum += dot_q4_group_scalar_unchecked(packed_row, x, c, c_end);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q4_group_avx2_checked(
    packed_row: &[u8],
    x: &[f32],
    c_start: usize,
    c_end: usize,
) -> Option<f64> {
    assert!(c_start <= c_end && c_end <= x.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        Some(unsafe { dot_q4_group_avx2(packed_row, x, c_start, c_end) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q4_group_avx512_checked(
    packed_row: &[u8],
    x: &[f32],
    c_start: usize,
    c_end: usize,
) -> Option<f64> {
    assert!(c_start <= c_end && c_end <= x.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
    {
        Some(unsafe { dot_q4_group_avx512(packed_row, x, c_start, c_end) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512f,avx512bw,avx2")]
unsafe fn dot_q4_i8_group_avx512vnni(
    packed_row: &[u8],
    x_i8: &[i8],
    c_start: usize,
    c_end: usize,
) -> i64 {
    use std::arch::x86_64::*;
    let mut c = c_start;
    let mut sum = 0_i64;
    if (c & 1) != 0 && c < c_end {
        let code = (packed_row[c / 2] >> 4) & 0x0f;
        sum += i64::from(code as i32 - 7) * i64::from(x_i8[c]);
        c += 1;
    }
    let vec_end = c + ((c_end - c) / 64) * 64;
    if vec_end > c {
        const CHUNK_ELEMS_VNNI: usize = 65_536;
        let rp = packed_row.as_ptr();
        let xp = x_i8.as_ptr();
        let mut cur = c;
        while cur < vec_end {
            let block_end = (cur + CHUNK_ELEMS_VNNI).min(vec_end);
            sum += unsafe {
                let mut acc_prod = _mm512_setzero_si512();
                let mut acc_sumx = _mm512_setzero_si512();
                let mask0f = _mm256_set1_epi8(0x0f);
                let ones_u8 = _mm512_set1_epi8(1);
                while cur < block_end {
                    let r0 = _mm256_loadu_si256(rp.add(cur / 2) as *const __m256i);
                    let lo = _mm256_and_si256(r0, mask0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask0f);
                    let u_lo = _mm256_unpacklo_epi8(lo, hi);
                    let u_hi = _mm256_unpackhi_epi8(lo, hi);
                    let c_0_31 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                    let c_32_63 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
                    let w_u8 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(c_0_31), c_32_63);
                    let x_vec = _mm512_loadu_si512(xp.add(cur) as *const __m512i);
                    acc_prod = _mm512_dpbusd_epi32(acc_prod, w_u8, x_vec);
                    acc_sumx = _mm512_dpbusd_epi32(acc_sumx, ones_u8, x_vec);
                    cur += 64;
                }
                let mut prod_lanes = [0_i32; 16];
                let mut sumx_lanes = [0_i32; 16];
                _mm512_storeu_si512(prod_lanes.as_mut_ptr() as *mut __m512i, acc_prod);
                _mm512_storeu_si512(sumx_lanes.as_mut_ptr() as *mut __m512i, acc_sumx);
                let sum_cx: i64 = prod_lanes.iter().map(|&v| i64::from(v)).sum();
                let sum_x: i64 = sumx_lanes.iter().map(|&v| i64::from(v)).sum();
                sum_cx - 7 * sum_x
            };
        }
        c = vec_end;
    }
    while c < c_end {
        let b = packed_row[c / 2];
        let code = if (c & 1) == 0 {
            b & 0x0f
        } else {
            (b >> 4) & 0x0f
        };
        sum += i64::from(code as i32 - 7) * i64::from(x_i8[c]);
        c += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_i8_group_avx2(
    packed_row: &[u8],
    x_i8: &[i8],
    c_start: usize,
    c_end: usize,
) -> i64 {
    use std::arch::x86_64::*;
    let mut c = c_start;
    let mut sum = 0_i64;
    if (c & 1) != 0 && c < c_end {
        let code = (packed_row[c / 2] >> 4) & 0x0f;
        sum += i64::from(code as i32 - 7) * i64::from(x_i8[c]);
        c += 1;
    }
    let vec_end = c + ((c_end - c) / 32) * 32;
    if vec_end > c {
        const CHUNK_ELEMS_AVX2: usize = 65_536;
        let rp = packed_row.as_ptr();
        let xp = x_i8.as_ptr();
        let mut cur = c;
        while cur < vec_end {
            let block_end = (cur + CHUNK_ELEMS_AVX2).min(vec_end);
            sum += unsafe {
                let mut acc_prod = _mm256_setzero_si256();
                let mut acc_sumx = _mm256_setzero_si256();
                let mask0f_128 = _mm_set1_epi8(0x0f);
                let ones_u8 = _mm256_set1_epi8(1);
                let ones_i16 = _mm256_set1_epi16(1);
                while cur < block_end {
                    let r0 = _mm_loadu_si128(rp.add(cur / 2) as *const __m128i);
                    let lo = _mm_and_si128(r0, mask0f_128);
                    let hi = _mm_and_si128(_mm_srli_epi16(r0, 4), mask0f_128);
                    let c_0_15 = _mm_unpacklo_epi8(lo, hi);
                    let c_16_31 = _mm_unpackhi_epi8(lo, hi);
                    let w_u8 =
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(c_0_15), c_16_31);
                    let x_vec = _mm256_loadu_si256(xp.add(cur) as *const __m256i);
                    let p16 = _mm256_maddubs_epi16(w_u8, x_vec);
                    let s16 = _mm256_maddubs_epi16(ones_u8, x_vec);
                    acc_prod = _mm256_add_epi32(acc_prod, _mm256_madd_epi16(p16, ones_i16));
                    acc_sumx = _mm256_add_epi32(acc_sumx, _mm256_madd_epi16(s16, ones_i16));
                    cur += 32;
                }
                let mut prod_lanes = [0_i32; 8];
                let mut sumx_lanes = [0_i32; 8];
                _mm256_storeu_si256(prod_lanes.as_mut_ptr() as *mut __m256i, acc_prod);
                _mm256_storeu_si256(sumx_lanes.as_mut_ptr() as *mut __m256i, acc_sumx);
                let sum_cx: i64 = prod_lanes.iter().map(|&v| i64::from(v)).sum();
                let sum_x: i64 = sumx_lanes.iter().map(|&v| i64::from(v)).sum();
                sum_cx - 7 * sum_x
            };
        }
        c = vec_end;
    }
    while c < c_end {
        let b = packed_row[c / 2];
        let code = if (c & 1) == 0 {
            b & 0x0f
        } else {
            (b >> 4) & 0x0f
        };
        sum += i64::from(code as i32 - 7) * i64::from(x_i8[c]);
        c += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
unsafe fn dot_q4_i8_group_i8mm(
    packed_row: &[u8],
    x_i8: &[i8],
    c_start: usize,
    c_end: usize,
) -> i64 {
    let mut c = c_start;
    let mut sum = 0_i64;
    if (c & 1) != 0 && c < c_end {
        let code = (packed_row[c / 2] >> 4) & 0x0f;
        sum += i64::from(code as i32 - 7) * i64::from(x_i8[c]);
        c += 1;
    }
    while c + 16 <= c_end {
        let mut w_buf = [0u8; 16];
        for i in 0..8 {
            let b = unsafe { *packed_row.as_ptr().add(c / 2 + i) };
            w_buf[i * 2] = b & 0x0f;
            w_buf[i * 2 + 1] = (b >> 4) & 0x0f;
        }
        let x_ptr = unsafe { x_i8.as_ptr().add(c) };
        let ones = [1u8; 16];
        let mut acc_p = [0i32; 4];
        let mut acc_x = [0i32; 4];
        unsafe {
            std::arch::asm!(
                "ld1 {{v0.16b}}, [{w}]",
                "ld1 {{v1.16b}}, [{x}]",
                "ld1 {{v2.16b}}, [{o}]",
                "movi v3.4s, #0",
                "movi v4.4s, #0",
                "usdot v3.4s, v0.16b, v1.16b",
                "usdot v4.4s, v2.16b, v1.16b",
                "st1 {{v3.4s}}, [{ap}]",
                "st1 {{v4.4s}}, [{ax}]",
                w = in(reg) w_buf.as_ptr(),
                x = in(reg) x_ptr,
                o = in(reg) ones.as_ptr(),
                ap = in(reg) acc_p.as_mut_ptr(),
                ax = in(reg) acc_x.as_mut_ptr(),
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                options(nostack),
            );
        }
        let sp =
            i64::from(acc_p[0]) + i64::from(acc_p[1]) + i64::from(acc_p[2]) + i64::from(acc_p[3]);
        let sx =
            i64::from(acc_x[0]) + i64::from(acc_x[1]) + i64::from(acc_x[2]) + i64::from(acc_x[3]);
        sum += sp - 7 * sx;
        c += 16;
    }
    while c < c_end {
        let b = packed_row[c / 2];
        let code = if (c & 1) == 0 {
            b & 0x0f
        } else {
            (b >> 4) & 0x0f
        };
        sum += i64::from(code as i32 - 7) * i64::from(x_i8[c]);
        c += 1;
    }
    sum
}

/// Scalar `f64`-exact reference for quantized `int8 x int4` group dot product.
pub fn dot_q4_i8_group_scalar(packed_row: &[u8], x_i8: &[i8], c_start: usize, c_end: usize) -> i64 {
    assert!(c_start <= c_end && c_end <= x_i8.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    let mut sum = 0_i64;
    for (c, &xv) in x_i8.iter().enumerate().take(c_end).skip(c_start) {
        let b = packed_row[c / 2];
        let code = if (c & 1) == 0 {
            b & 0x0f
        } else {
            (b >> 4) & 0x0f
        };
        sum += i64::from(code as i32 - 7) * i64::from(xv);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q4_i8_group_avx512vnni_checked(
    packed_row: &[u8],
    x_i8: &[i8],
    c_start: usize,
    c_end: usize,
) -> Option<i64> {
    assert!(c_start <= c_end && c_end <= x_i8.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    if std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx2")
    {
        Some(unsafe { dot_q4_i8_group_avx512vnni(packed_row, x_i8, c_start, c_end) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q4_i8_group_avx2_checked(
    packed_row: &[u8],
    x_i8: &[i8],
    c_start: usize,
    c_end: usize,
) -> Option<i64> {
    assert!(c_start <= c_end && c_end <= x_i8.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    if std::arch::is_x86_feature_detected!("avx2") {
        Some(unsafe { dot_q4_i8_group_avx2(packed_row, x_i8, c_start, c_end) })
    } else {
        None
    }
}

#[cfg(target_arch = "aarch64")]
pub fn dot_q4_i8_group_i8mm_checked(
    packed_row: &[u8],
    x_i8: &[i8],
    c_start: usize,
    c_end: usize,
) -> Option<i64> {
    assert!(c_start <= c_end && c_end <= x_i8.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        Some(unsafe { dot_q4_i8_group_i8mm(packed_row, x_i8, c_start, c_end) })
    } else {
        None
    }
}

pub fn active_quant_i8_dot_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return "avx512vnni";
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return "avx512f";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            return "aarch64_i8mm";
        }
    }
    "scalar"
}

pub fn dot_q4_i8_group(packed_row: &[u8], x_i8: &[i8], c_start: usize, c_end: usize) -> i64 {
    assert!(c_start <= c_end && c_end <= x_i8.len());
    assert!(packed_row.len() >= c_end.div_ceil(2));
    #[cfg(target_arch = "x86_64")]
    {
        if c_end.saturating_sub(c_start) >= 64
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return unsafe { dot_q4_i8_group_avx512vnni(packed_row, x_i8, c_start, c_end) };
        }
        if c_end.saturating_sub(c_start) >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_q4_i8_group_avx2(packed_row, x_i8, c_start, c_end) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if c_end.saturating_sub(c_start) >= 16 && std::arch::is_aarch64_feature_detected!("i8mm") {
            return unsafe { dot_q4_i8_group_i8mm(packed_row, x_i8, c_start, c_end) };
        }
    }
    dot_q4_i8_group_scalar(packed_row, x_i8, c_start, c_end)
}

/// Symmetrically quantizes an `f32` activation slice to `(Vec<i8>, scale_f64)`.
pub fn quantize_activations_sym_i8(x: &[f32]) -> (Vec<i8>, f64) {
    let mut max_abs = 0.0_f64;
    for &v in x {
        let a = f64::from(v).abs();
        if a.is_finite() && a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return (vec![0_i8; x.len()], 0.0);
    }
    let scale = max_abs / 127.0_f64;
    let inv = 1.0_f64 / scale;
    let q = x
        .iter()
        .map(|&v| (f64::from(v) * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

/// Parallel row-partitioned quantized `int8 x int4` matvec using VNNI / ARM `i8mm` / AVX2 / scalar
/// with deterministic per-row reduction order (`--threads 1 == --threads 4` bit-for-bit).
#[allow(clippy::too_many_arguments)]
pub fn matvec_q4_i8_base_with_pool(
    rows: usize,
    cols: usize,
    group_size: usize,
    packed_base: &[u8],
    group_scales_f32: &[f32],
    x_i8: &[i8],
    x_scale: f64,
    pool: Option<&crate::WorkerPool>,
    threads: usize,
) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 || (group_size != 64 && group_size != 128) || x_i8.len() != cols {
        return Err(InferError::new(
            "bad_q4_i8_shape",
            "invalid quantized matvec dimensions",
        ));
    }
    let n_groups = cols.div_ceil(group_size);
    let row_bytes = cols.div_ceil(2);
    if packed_base.len() < rows.saturating_mul(row_bytes)
        || group_scales_f32.len() < rows.saturating_mul(n_groups)
    {
        return Err(InferError::new(
            "bad_q4_i8_buf",
            "quantized matvec buffer too small",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    let out_ptr = crate::SyncMutF32Ptr::from_slice(&mut out);
    let eff = pool
        .map(|p| p.effective_threads())
        .unwrap_or(threads)
        .clamp(1, 64);
    let chunk_rows = rows.div_ceil(eff * 4).clamp(8, 32);
    crate::parallel_for_row_chunks(rows, chunk_rows, pool, threads, |start, end| {
        // SAFETY: `[start..end)` is disjoint per worker from `parallel_for_row_chunks`.
        let out_slice = unsafe { out_ptr.slice_mut(start, end) };
        for (local_r, slot) in out_slice.iter_mut().enumerate() {
            let r = start + local_r;
            let row = &packed_base[r * row_bytes..(r + 1) * row_bytes];
            let gs_row = &group_scales_f32[r * n_groups..(r + 1) * n_groups];
            let mut acc = 0.0_f64;
            for (g, &gs) in gs_row.iter().enumerate() {
                let cs = g * group_size;
                let ce = (cs + group_size).min(cols);
                let ig = dot_q4_i8_group(row, x_i8, cs, ce);
                acc += (ig as f64) * f64::from(gs) * x_scale;
            }
            *slot = acc as f32;
        }
        Ok(())
    })?;
    Ok(out)
}

/// Scalar `f64` reference for quantized `int8 x int4` row matvec (parity oracle).
pub fn matvec_q4_i8_base_scalar(
    rows: usize,
    cols: usize,
    group_size: usize,
    packed_base: &[u8],
    group_scales_f32: &[f32],
    x_i8: &[i8],
    x_scale: f64,
) -> Result<Vec<f32>> {
    if rows == 0 || cols == 0 || (group_size != 64 && group_size != 128) || x_i8.len() != cols {
        return Err(InferError::new(
            "bad_q4_i8_shape",
            "invalid quantized matvec dimensions",
        ));
    }
    let n_groups = cols.div_ceil(group_size);
    let row_bytes = cols.div_ceil(2);
    if packed_base.len() < rows.saturating_mul(row_bytes)
        || group_scales_f32.len() < rows.saturating_mul(n_groups)
    {
        return Err(InferError::new(
            "bad_q4_i8_buf",
            "quantized matvec buffer too small",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &packed_base[r * row_bytes..(r + 1) * row_bytes];
        let gs_row = &group_scales_f32[r * n_groups..(r + 1) * n_groups];
        let mut acc = 0.0_f64;
        for (g, &gs) in gs_row.iter().enumerate() {
            let cs = g * group_size;
            let ce = (cs + group_size).min(cols);
            let ig = dot_q4_i8_group_scalar(row, x_i8, cs, ce);
            acc += (ig as f64) * f64::from(gs) * x_scale;
        }
        *slot = acc as f32;
    }
    Ok(out)
}

#[inline]
fn dot_q4_group(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if c_end.saturating_sub(c_start) >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return unsafe { dot_q4_group_avx512(packed_row, x, c_start, c_end) };
        }
        if c_end.saturating_sub(c_start) >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_q4_group_avx2(packed_row, x, c_start, c_end) };
        }
    }
    dot_q4_group_scalar_unchecked(packed_row, x, c_start, c_end)
}

#[inline]
pub fn dot_q2_group_scalar(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    assert!(c_start <= c_end && c_end <= x.len());
    assert!(packed_row.len() >= c_end.div_ceil(4));
    dot_q2_group_scalar_unchecked(packed_row, x, c_start, c_end)
}

#[inline]
fn dot_q2_group_scalar_unchecked(
    packed_row: &[u8],
    x: &[f32],
    c_start: usize,
    c_end: usize,
) -> f64 {
    let mut g0 = 0.0f64;
    let mut g1 = 0.0f64;
    let mut g2 = 0.0f64;
    let mut g3 = 0.0f64;
    let mut c = c_start;
    if (c & 3) == 0 {
        while c + 4 <= c_end {
            let b = packed_row[c / 4];
            g0 += (((b & 0x03) as i32 * 2 - 3) as f64) * 0.5 * (x[c] as f64);
            g1 += ((((b >> 2) & 0x03) as i32 * 2 - 3) as f64) * 0.5 * (x[c + 1] as f64);
            g2 += ((((b >> 4) & 0x03) as i32 * 2 - 3) as f64) * 0.5 * (x[c + 2] as f64);
            g3 += ((((b >> 6) & 0x03) as i32 * 2 - 3) as f64) * 0.5 * (x[c + 3] as f64);
            c += 4;
        }
    }
    let mut gsum = (g0 + g1) + (g2 + g3);
    while c < c_end {
        let b = packed_row[c / 4];
        let code = (b >> (2 * (c % 4))) & 0x03;
        gsum += (((code as i32 * 2 - 3) as f64) * 0.5) * (x[c] as f64);
        c += 1;
    }
    gsum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_group_avx2(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut c = c_start;
    let mut sum = 0.0f64;
    while (c & 3) != 0 && c < c_end {
        let code = (packed_row[c / 4] >> (2 * (c % 4))) & 0x03;
        sum += (((code as i32 * 2 - 3) as f64) * 0.5) * (x[c] as f64);
        c += 1;
    }
    let vec_end = c + ((c_end - c) / 8) * 8;
    if vec_end > c {
        sum += unsafe {
            let mut acc_lo = _mm256_setzero_pd();
            let mut acc_hi = _mm256_setzero_pd();
            let shifts = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
            let mask03 = _mm256_set1_epi32(0x03);
            let bias3 = _mm256_set1_epi32(3);
            let rp = packed_row.as_ptr();
            let xp = x.as_ptr();
            let mut cur = c;
            while cur < vec_end {
                let raw16 = std::ptr::read_unaligned(rp.add(cur / 4) as *const i16);
                let v = _mm_cvtsi32_si128(raw16 as i32);
                let v2 = _mm_unpacklo_epi8(v, v);
                let v4 = _mm_unpacklo_epi16(v2, v2);
                let wide = _mm256_cvtepu8_epi32(v4);
                let codes = _mm256_and_si256(_mm256_srlv_epi32(wide, shifts), mask03);
                let w_i32 = _mm256_sub_epi32(_mm256_slli_epi32(codes, 1), bias3);
                let w_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(w_i32));
                let w_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(w_i32));
                let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(cur)));
                let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(cur + 4)));
                acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
                acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
                cur += 8;
            }
            let s = _mm256_add_pd(acc_lo, acc_hi);
            let hi128 = _mm256_extractf128_pd::<1>(s);
            let lo128 = _mm256_castpd256_pd128(s);
            let sum2 = _mm_add_pd(lo128, hi128);
            let hi64 = _mm_unpackhi_pd(sum2, sum2);
            _mm_cvtsd_f64(_mm_add_sd(sum2, hi64)) * 0.5
        };
        c = vec_end;
    }
    if c < c_end {
        sum += dot_q2_group_scalar_unchecked(packed_row, x, c, c_end);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dot_q2_group_avx512(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut c = c_start;
    let mut sum = 0.0f64;
    while (c & 3) != 0 && c < c_end {
        let code = (packed_row[c / 4] >> (2 * (c % 4))) & 0x03;
        sum += (((code as i32 * 2 - 3) as f64) * 0.5) * (x[c] as f64);
        c += 1;
    }
    let vec_end = c + ((c_end - c) / 16) * 16;
    if vec_end > c {
        sum += unsafe {
            let mut acc_lo = _mm512_setzero_pd();
            let mut acc_hi = _mm512_setzero_pd();
            let shifts = _mm512_set_epi32(6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0);
            let mask03 = _mm512_set1_epi32(0x03);
            let bias3 = _mm512_set1_epi32(3);
            let rp = packed_row.as_ptr();
            let xp = x.as_ptr();
            let mut cur = c;
            while cur < vec_end {
                let raw32 = std::ptr::read_unaligned(rp.add(cur / 4) as *const i32);
                let v = _mm_cvtsi32_si128(raw32);
                let v2 = _mm_unpacklo_epi8(v, v);
                let v4 = _mm_unpacklo_epi16(v2, v2);
                let wide = _mm512_cvtepu8_epi32(v4);
                let codes = _mm512_and_si512(_mm512_srlv_epi32(wide, shifts), mask03);
                let w_i32 = _mm512_sub_epi32(_mm512_slli_epi32(codes, 1), bias3);
                let w_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(w_i32));
                let w_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(w_i32));
                let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(cur)));
                let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(cur + 8)));
                acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
                acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
                cur += 16;
            }
            _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi)) * 0.5
        };
        c = vec_end;
    }
    if c < c_end {
        sum += dot_q2_group_scalar_unchecked(packed_row, x, c, c_end);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q2_group_avx2_checked(
    packed_row: &[u8],
    x: &[f32],
    c_start: usize,
    c_end: usize,
) -> Option<f64> {
    assert!(c_start <= c_end && c_end <= x.len());
    assert!(packed_row.len() >= c_end.div_ceil(4));
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        Some(unsafe { dot_q2_group_avx2(packed_row, x, c_start, c_end) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_q2_group_avx512_checked(
    packed_row: &[u8],
    x: &[f32],
    c_start: usize,
    c_end: usize,
) -> Option<f64> {
    assert!(c_start <= c_end && c_end <= x.len());
    assert!(packed_row.len() >= c_end.div_ceil(4));
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
    {
        Some(unsafe { dot_q2_group_avx512(packed_row, x, c_start, c_end) })
    } else {
        None
    }
}

#[inline]
fn dot_q2_group(packed_row: &[u8], x: &[f32], c_start: usize, c_end: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if c_end.saturating_sub(c_start) >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return unsafe { dot_q2_group_avx512(packed_row, x, c_start, c_end) };
        }
        if c_end.saturating_sub(c_start) >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_q2_group_avx2(packed_row, x, c_start, c_end) };
        }
    }
    dot_q2_group_scalar_unchecked(packed_row, x, c_start, c_end)
}

#[inline]
pub fn dot_tmac_row_scalar(tmac_row: &[u8], x: &[f32]) -> Result<f64> {
    assert!(tmac_row.len() >= x.len().div_ceil(4));
    dot_tmac_row_scalar_range(tmac_row, x, 0)
}

#[inline]
fn dot_tmac_row_scalar_range(tmac_row: &[u8], x: &[f32], start_col: usize) -> Result<f64> {
    let cols = x.len();
    let full_bytes = cols / 4;
    let start_byte = start_col / 4;
    let mut t0 = 0.0f64;
    let mut t1 = 0.0f64;
    let mut t2 = 0.0f64;
    let mut t3 = 0.0f64;
    if (start_col & 3) == 0 {
        for (rel_bi, &byte) in tmac_row[start_byte..full_bytes].iter().enumerate() {
            if (byte & (byte >> 1) & 0x55) != 0 {
                return Err(InferError::new(
                    "invalid_quant_code",
                    "invalid quantized weight code",
                ));
            }
            let c = (start_byte + rel_bi) * 4;
            t0 += ((byte & 0x03) as i32 - 1) as f64 * (x[c] as f64);
            t1 += (((byte >> 2) & 0x03) as i32 - 1) as f64 * (x[c + 1] as f64);
            t2 += (((byte >> 4) & 0x03) as i32 - 1) as f64 * (x[c + 2] as f64);
            t3 += (((byte >> 6) & 0x03) as i32 - 1) as f64 * (x[c + 3] as f64);
        }
    }
    let mut acc = (t0 + t1) + (t2 + t3);
    let tail_start = if (start_col & 3) == 0 {
        full_bytes * 4
    } else {
        start_col
    };
    for (idx, &xv) in x.iter().enumerate().skip(tail_start) {
        let byte = tmac_row[idx / 4];
        let code = (byte >> (2 * (idx % 4))) & 0x03;
        if code == 3 {
            return Err(InferError::new(
                "invalid_quant_code",
                "invalid quantized weight code",
            ));
        }
        acc += (code as i32 - 1) as f64 * (xv as f64);
    }
    Ok(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_tmac_row_avx2(tmac_row: &[u8], x: &[f32]) -> Result<f64> {
    use std::arch::x86_64::*;
    let cols = x.len();
    let chunks = cols / 8;
    let mut sum = if chunks > 0 {
        unsafe {
            let mut acc_lo = _mm256_setzero_pd();
            let mut acc_hi = _mm256_setzero_pd();
            let shifts = _mm256_set_epi32(6, 4, 2, 0, 6, 4, 2, 0);
            let mask03 = _mm256_set1_epi32(0x03);
            let bias1 = _mm256_set1_epi32(1);
            let tp = tmac_row.as_ptr();
            let xp = x.as_ptr();
            for i in 0..chunks {
                let c = i * 8;
                let raw16 = std::ptr::read_unaligned(tp.add(c / 4) as *const u16);
                if (raw16 & (raw16 >> 1) & 0x5555) != 0 {
                    return Err(InferError::new(
                        "invalid_quant_code",
                        "invalid quantized weight code",
                    ));
                }
                let v = _mm_cvtsi32_si128(raw16 as i32);
                let v2 = _mm_unpacklo_epi8(v, v);
                let v4 = _mm_unpacklo_epi16(v2, v2);
                let wide = _mm256_cvtepu8_epi32(v4);
                let codes = _mm256_and_si256(_mm256_srlv_epi32(wide, shifts), mask03);
                let w_i32 = _mm256_sub_epi32(codes, bias1);
                let w_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(w_i32));
                let w_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(w_i32));
                let x_lo = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(c)));
                let x_hi = _mm256_cvtps_pd(_mm_loadu_ps(xp.add(c + 4)));
                acc_lo = _mm256_fmadd_pd(w_lo, x_lo, acc_lo);
                acc_hi = _mm256_fmadd_pd(w_hi, x_hi, acc_hi);
            }
            let s = _mm256_add_pd(acc_lo, acc_hi);
            let hi128 = _mm256_extractf128_pd::<1>(s);
            let lo128 = _mm256_castpd256_pd128(s);
            let sum2 = _mm_add_pd(lo128, hi128);
            let hi64 = _mm_unpackhi_pd(sum2, sum2);
            _mm_cvtsd_f64(_mm_add_sd(sum2, hi64))
        }
    } else {
        0.0
    };
    if chunks * 8 < cols {
        sum += dot_tmac_row_scalar_range(tmac_row, x, chunks * 8)?;
    }
    Ok(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dot_tmac_row_avx512(tmac_row: &[u8], x: &[f32]) -> Result<f64> {
    use std::arch::x86_64::*;
    let cols = x.len();
    let chunks = cols / 16;
    let mut sum = if chunks > 0 {
        unsafe {
            let mut acc_lo = _mm512_setzero_pd();
            let mut acc_hi = _mm512_setzero_pd();
            let shifts = _mm512_set_epi32(6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0);
            let mask03 = _mm512_set1_epi32(0x03);
            let bias1 = _mm512_set1_epi32(1);
            let tp = tmac_row.as_ptr();
            let xp = x.as_ptr();
            for i in 0..chunks {
                let c = i * 16;
                let raw32 = std::ptr::read_unaligned(tp.add(c / 4) as *const u32);
                if (raw32 & (raw32 >> 1) & 0x5555_5555) != 0 {
                    return Err(InferError::new(
                        "invalid_quant_code",
                        "invalid quantized weight code",
                    ));
                }
                let v = _mm_cvtsi32_si128(raw32 as i32);
                let v2 = _mm_unpacklo_epi8(v, v);
                let v4 = _mm_unpacklo_epi16(v2, v2);
                let wide = _mm512_cvtepu8_epi32(v4);
                let codes = _mm512_and_si512(_mm512_srlv_epi32(wide, shifts), mask03);
                let w_i32 = _mm512_sub_epi32(codes, bias1);
                let w_lo = _mm512_cvtepi32_pd(_mm512_castsi512_si256(w_i32));
                let w_hi = _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(w_i32));
                let x_lo = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(c)));
                let x_hi = _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(c + 8)));
                acc_lo = _mm512_fmadd_pd(w_lo, x_lo, acc_lo);
                acc_hi = _mm512_fmadd_pd(w_hi, x_hi, acc_hi);
            }
            _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi))
        }
    } else {
        0.0
    };
    if chunks * 16 < cols {
        sum += dot_tmac_row_scalar_range(tmac_row, x, chunks * 16)?;
    }
    Ok(sum)
}

#[cfg(target_arch = "x86_64")]
pub fn dot_tmac_row_avx2_checked(tmac_row: &[u8], x: &[f32]) -> Option<Result<f64>> {
    assert!(tmac_row.len() >= x.len().div_ceil(4));
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        Some(unsafe { dot_tmac_row_avx2(tmac_row, x) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn dot_tmac_row_avx512_checked(tmac_row: &[u8], x: &[f32]) -> Option<Result<f64>> {
    assert!(tmac_row.len() >= x.len().div_ceil(4));
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
    {
        Some(unsafe { dot_tmac_row_avx512(tmac_row, x) })
    } else {
        None
    }
}

#[inline]
fn dot_tmac_row(tmac_row: &[u8], x: &[f32]) -> Result<f64> {
    #[cfg(target_arch = "x86_64")]
    {
        if x.len() >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return unsafe { dot_tmac_row_avx512(tmac_row, x) };
        }
        if x.len() >= 8
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_tmac_row_avx2(tmac_row, x) };
        }
    }
    dot_tmac_row_scalar_range(tmac_row, x, 0)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn matvec_proj_single_row(
    spec: &LiquidProjSpec,
    x: &[f32],
    h_lora: &[f32],
    base_packed: &[u8],
    base_scales: &[u8],
    tmac_packed: &[u8],
    b_bytes: &[u8],
    bg_row_bytes: usize,
    tmac_row_bytes: usize,
    r: usize,
    force_scalar: bool,
) -> Result<f32> {
    let mut acc_base = 0.0f64;
    if spec.base_bits == 4 {
        let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
        let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
        for g in 0..spec.n_groups {
            let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap()) as f64;
            let c_start = g * spec.group_size;
            let c_end = (c_start + spec.group_size).min(spec.cols);
            let gsum = if force_scalar {
                dot_q4_group_scalar_unchecked(rp, x, c_start, c_end)
            } else {
                dot_q4_group(rp, x, c_start, c_end)
            };
            acc_base += gsum * s;
        }
    } else if spec.base_bits == 2 {
        let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
        let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
        for g in 0..spec.n_groups {
            let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap()) as f64;
            if s <= 0.0 {
                continue;
            }
            let c_start = g * spec.group_size;
            let c_end = (c_start + spec.group_size).min(spec.cols);
            let gsum = if force_scalar {
                dot_q2_group_scalar_unchecked(rp, x, c_start, c_end)
            } else {
                dot_q2_group(rp, x, c_start, c_end)
            };
            acc_base += gsum * s;
        }
    }

    let tp = &tmac_packed[r * tmac_row_bytes..(r + 1) * tmac_row_bytes];
    let t_scale = spec.tmac_row_scales[r] as f64;
    let acc_tmac = if force_scalar {
        dot_tmac_row_scalar_range(tp, x, 0)?
    } else {
        dot_tmac_row(tp, x)?
    };

    let mut acc_lora = 0.0f64;
    if spec.lora_rank > 0 {
        let brow = &b_bytes[r * spec.lora_rank..(r + 1) * spec.lora_rank];
        let lsum = if force_scalar {
            dot_i8_f32_scalar_unchecked(brow, h_lora)
        } else {
            dot_i8_f32(brow, h_lora)
        };
        acc_lora = lsum * (spec.lora_b_scale as f64);
    }

    Ok((acc_base + acc_tmac * t_scale + acc_lora) as f32)
}

#[allow(clippy::too_many_arguments)]
fn matvec_proj_rows_slice(
    spec: &LiquidProjSpec,
    x: &[f32],
    h_lora: &[f32],
    base_packed: &[u8],
    base_scales: &[u8],
    tmac_packed: &[u8],
    b_bytes: &[u8],
    bg_row_bytes: usize,
    tmac_row_bytes: usize,
    start_row: usize,
    out: &mut [f32],
    force_scalar: bool,
) -> Result<()> {
    for (local_r, out_slot) in out.iter_mut().enumerate() {
        *out_slot = matvec_proj_single_row(
            spec,
            x,
            h_lora,
            base_packed,
            base_scales,
            tmac_packed,
            b_bytes,
            bg_row_bytes,
            tmac_row_bytes,
            start_row + local_r,
            force_scalar,
        )?;
    }
    Ok(())
}

fn compute_lora_h(
    spec: &LiquidProjSpec,
    blocks_slice: &[u8],
    x: &[f32],
    force_scalar: bool,
) -> Vec<f32> {
    let mut h_lora = vec![0.0f32; spec.lora_rank];
    fill_adapter(spec, blocks_slice, x, force_scalar, &mut h_lora);
    h_lora
}

fn fill_adapter(
    spec: &LiquidProjSpec,
    blocks_slice: &[u8],
    x: &[f32],
    force_scalar: bool,
    h_lora: &mut Vec<f32>,
) {
    h_lora.resize(spec.lora_rank, 0.);
    if spec.lora_rank > 0 {
        let a_bytes = &blocks_slice[spec.lora_a_offset..spec.lora_a_offset + spec.lora_a_bytes];
        for (k, slot) in h_lora.iter_mut().enumerate() {
            let row = &a_bytes[k * spec.cols..(k + 1) * spec.cols];
            let acc = if force_scalar {
                dot_i8_f32_scalar_unchecked(row, x)
            } else {
                dot_i8_f32(row, x)
            };
            *slot = (acc as f32) * spec.lora_a_scale;
        }
    }
}

/// Scalar-only liquid matvec reference for direct AVX-512F / AVX2 / scalar parity testing.
pub fn matvec_proj_from_slices_scalar(
    spec: &LiquidProjSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    x: &[f32],
) -> Result<Vec<f32>> {
    if x.len() != spec.cols {
        return Err(InferError::new(
            "liquid_matvec_dim",
            format!("expected x.len() == {}, got {}", spec.cols, x.len()),
        ));
    }
    let h_lora = compute_lora_h(spec, blocks_slice, x, true);
    let base_packed = &base_slice[spec.packed_offset..spec.packed_offset + spec.packed_bytes];
    let base_scales = &base_slice[spec.scales_offset..spec.scales_offset + spec.scales_bytes];
    let tmac_packed =
        &blocks_slice[spec.tmac_pack_offset..spec.tmac_pack_offset + spec.tmac_pack_bytes];
    let b_bytes = &blocks_slice[spec.lora_b_offset..spec.lora_b_offset + spec.lora_b_bytes];
    let bg_row_bytes = bg_row_bytes_for(spec)?;
    let tmac_row_bytes = spec.cols.div_ceil(4);
    let mut out = vec![0.0f32; spec.rows];
    matvec_proj_rows_slice(
        spec,
        x,
        &h_lora,
        base_packed,
        base_scales,
        tmac_packed,
        b_bytes,
        bg_row_bytes,
        tmac_row_bytes,
        0,
        &mut out,
        true,
    )?;
    Ok(out)
}

/// Computes `y = (W_base + W_tmac + B_lora * A_lora) * x` from mmap base and block slices
/// using `std::thread::scope` with safe thread clamping (`1..=64`) and inline fallback.
pub fn matvec_proj_from_slices(
    spec: &LiquidProjSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    x: &[f32],
    threads: usize,
) -> Result<Vec<f32>> {
    matvec_proj_from_slices_with_pool(spec, base_slice, blocks_slice, x, None, threads)
}

/// Computes `y = (W_base + W_tmac + B_lora * A_lora) * x` reusing a persistent `WorkerPool`
/// with lock-free atomic row-chunk partitioning and AVX-512F/AVX2 kernels.
pub fn matvec_proj_from_slices_with_pool(
    spec: &LiquidProjSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    x: &[f32],
    pool: Option<&crate::WorkerPool>,
    threads: usize,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    projection_into(
        spec,
        base_slice,
        blocks_slice,
        x,
        pool,
        threads,
        &mut Vec::new(),
        &mut out,
    )?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn projection_into(
    spec: &LiquidProjSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    x: &[f32],
    pool: Option<&crate::WorkerPool>,
    threads: usize,
    h_lora: &mut Vec<f32>,
    out: &mut Vec<f32>,
) -> Result<()> {
    if x.len() != spec.cols {
        return Err(InferError::new(
            "liquid_matvec_dim",
            format!("expected x.len() == {}, got {}", spec.cols, x.len()),
        ));
    }
    fill_adapter(spec, blocks_slice, x, false, h_lora);
    let base_packed = &base_slice[spec.packed_offset..spec.packed_offset + spec.packed_bytes];
    let base_scales = &base_slice[spec.scales_offset..spec.scales_offset + spec.scales_bytes];
    let tmac_packed =
        &blocks_slice[spec.tmac_pack_offset..spec.tmac_pack_offset + spec.tmac_pack_bytes];
    let b_bytes = &blocks_slice[spec.lora_b_offset..spec.lora_b_offset + spec.lora_b_bytes];

    let bg_row_bytes = bg_row_bytes_for(spec)?;
    let tmac_row_bytes = spec.cols.div_ceil(4);

    out.resize(spec.rows, 0.);
    let out_ptr = crate::SyncMutF32Ptr::from_slice(out);
    let eff = pool
        .map(|p| p.effective_threads())
        .unwrap_or(threads)
        .clamp(1, 64);
    let chunk_rows = spec.rows.div_ceil(eff * 4).clamp(16, 64);
    crate::parallel_for_row_chunks(spec.rows, chunk_rows, pool, threads, |start, end| {
        // SAFETY: `[start..end)` is disjoint per worker claim via AtomicUsize.
        let chunk = unsafe { out_ptr.slice_mut(start, end) };
        matvec_proj_rows_slice(
            spec,
            x,
            h_lora,
            base_packed,
            base_scales,
            tmac_packed,
            b_bytes,
            bg_row_bytes,
            tmac_row_bytes,
            start,
            chunk,
            false,
        )
    })?;
    Ok(())
}

#[derive(Default)]
pub(crate) struct MlpBuffers {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    adapter: Vec<f32>,
}
impl MlpBuffers {
    pub(crate) fn run(
        &mut self,
        spec: &LiquidLayerSpec,
        base: &[u8],
        blocks: &[u8],
        x: &[f32],
        act: HiddenActivation,
        pool: &crate::WorkerPool,
    ) -> Result<()> {
        let threads = pool.effective_threads();
        projection_into(
            &spec.gate_proj,
            base,
            blocks,
            x,
            Some(pool),
            threads,
            &mut self.adapter,
            &mut self.gate,
        )?;
        projection_into(
            &spec.up_proj,
            base,
            blocks,
            x,
            Some(pool),
            threads,
            &mut self.adapter,
            &mut self.up,
        )?;
        for (g, u) in self.gate.iter_mut().zip(&self.up) {
            *g = activate_scalar(act, *g) * u;
        }
        projection_into(
            &spec.down_proj,
            base,
            blocks,
            &self.gate,
            Some(pool),
            threads,
            &mut self.adapter,
            &mut self.down,
        )
    }
}

// The group boundaries and lane reductions mirror the single-vector kernels.
// A tile reuses decoded weights in registers, never a dense expanded matrix.
const BASE4: u8 = 4;
const BASE2: u8 = 2;
const RESIDUAL: u8 = 1;
pub(crate) const BFLOAT: u8 = 16;

#[inline]
fn tile_weight<const KIND: u8>(row: &[u8], c: usize) -> Result<f64> {
    if KIND == BFLOAT {
        return Ok(
            crate::safetensors::bf16_to_f32(u16::from_le_bytes([row[2 * c], row[2 * c + 1]]))
                as f64,
        );
    }
    if KIND == BASE4 {
        return Ok(((row[c / 2] >> (4 * (c % 2))) & 15) as f64 - 7.);
    }
    let code = (row[c / 4] >> (2 * (c % 4))) & 3;
    if KIND == RESIDUAL && code == 3 {
        return Err(InferError::new(
            "invalid_quant_code",
            "invalid quantized weight code",
        ));
    }
    Ok(code as f64 - if KIND == BASE2 { 1.5 } else { 1. })
}

#[inline]
fn add_column<const B: usize, const KIND: u8>(
    row: &[u8],
    xs: &[&[f32]],
    c: usize,
    sum: &mut [f64; B],
) -> Result<()> {
    let w = tile_weight::<KIND>(row, c)?;
    for b in 0..B {
        sum[b] += w * xs[b][c] as f64;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn tile512<const B: usize, const KIND: u8>(
    row: &[u8],
    xs: &[&[f32]],
    start: usize,
    end: usize,
) -> Result<[f64; B]> {
    use std::arch::x86_64::*;
    let mut lo = [_mm512_setzero_pd(); B];
    let mut hi = lo;
    // SAFETY: tile_dot checks every row extent and vector before dispatch.
    // start is packing-aligned and each iteration consumes 16 full columns.
    unsafe {
        for c in (start..end).step_by(16) {
            let (wl, wh) = if KIND == BFLOAT {
                let p = row.as_ptr().add(2 * c).cast::<__m128i>();
                let a = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p)));
                let b = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p.add(1))));
                (
                    _mm512_cvtps_pd(_mm256_castsi256_ps(a)),
                    _mm512_cvtps_pd(_mm256_castsi256_ps(b)),
                )
            } else {
                let codes = if KIND == BASE4 {
                    let v =
                        _mm_cvtsi64_si128(row.as_ptr().add(c / 2).cast::<i64>().read_unaligned());
                    let wide = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(v, v));
                    let shift = _mm512_set_epi32(4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0);
                    _mm512_sub_epi32(
                        _mm512_and_si512(_mm512_srlv_epi32(wide, shift), _mm512_set1_epi32(15)),
                        _mm512_set1_epi32(7),
                    )
                } else {
                    let raw = row.as_ptr().add(c / 4).cast::<u32>().read_unaligned();
                    if KIND == RESIDUAL && raw & (raw >> 1) & 0x5555_5555 != 0 {
                        return Err(InferError::new(
                            "invalid_quant_code",
                            "invalid quantized weight code",
                        ));
                    }
                    let v = _mm_cvtsi32_si128(raw as i32);
                    let d = _mm_unpacklo_epi8(v, v);
                    let wide = _mm512_cvtepu8_epi32(_mm_unpacklo_epi16(d, d));
                    let shift = _mm512_set_epi32(6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0);
                    let code =
                        _mm512_and_si512(_mm512_srlv_epi32(wide, shift), _mm512_set1_epi32(3));
                    if KIND == BASE2 {
                        _mm512_sub_epi32(_mm512_slli_epi32::<1>(code), _mm512_set1_epi32(3))
                    } else {
                        _mm512_sub_epi32(code, _mm512_set1_epi32(1))
                    }
                };
                (
                    _mm512_cvtepi32_pd(_mm512_castsi512_si256(codes)),
                    _mm512_cvtepi32_pd(_mm512_extracti64x4_epi64::<1>(codes)),
                )
            };
            for b in 0..B {
                let xp = xs[b].as_ptr().add(c);
                lo[b] = _mm512_fmadd_pd(wl, _mm512_cvtps_pd(_mm256_loadu_ps(xp)), lo[b]);
                hi[b] = _mm512_fmadd_pd(wh, _mm512_cvtps_pd(_mm256_loadu_ps(xp.add(8))), hi[b]);
            }
        }
        Ok(std::array::from_fn(|b| {
            _mm512_reduce_add_pd(_mm512_add_pd(lo[b], hi[b])) * if KIND == BASE2 { 0.5 } else { 1. }
        }))
    }
}

#[inline]
pub(crate) fn tile_dot<const B: usize, const KIND: u8>(
    row: &[u8],
    xs: &[&[f32]],
    mut c: usize,
    end: usize,
) -> Result<[f64; B]> {
    let packing = match KIND {
        BASE4 => 2,
        BFLOAT => 1,
        _ => 4,
    };
    assert!(c <= end && xs.len() >= B && xs[..B].iter().all(|x| x.len() >= end));
    assert!(if KIND == BFLOAT {
        end <= row.len() / 2
    } else {
        end.div_ceil(packing) <= row.len()
    });
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut sum = [0.; B];
    #[cfg(target_arch = "x86_64")]
    if end - c >= 8 {
        let wide = end - c >= 16
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2");
        let narrow = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        if wide || narrow {
            while c < end && !c.is_multiple_of(packing) {
                add_column::<B, KIND>(row, xs, c, &mut sum)?;
                c += 1;
            }
            if wide {
                let stop = c + (end - c) / 16 * 16;
                // SAFETY: checked sizes, aligned start and ISA above.
                let partial = unsafe { tile512::<B, KIND>(row, xs, c, stop) }?;
                for b in 0..B {
                    sum[b] += partial[b];
                }
                c = stop;
            } else {
                // Same four low and four high accumulators as the AVX2 path.
                let mut lanes = [[0.; B]; 8];
                while c + 8 <= end {
                    for lane in &mut lanes {
                        add_column::<B, KIND>(row, xs, c, lane)?;
                        c += 1;
                    }
                }
                for b in 0..B {
                    let a = |j: usize| lanes[j][b] + lanes[j + 4][b];
                    sum[b] += (a(0) + a(2)) + (a(1) + a(3));
                }
            }
        }
    }
    let mut tail = [0.; B];
    if KIND == BFLOAT && c != 0 {
        tail = sum;
    } else {
        let mut lanes = [[0.; B]; 4];
        if c.is_multiple_of(packing) {
            while c + 4 <= end {
                for lane in &mut lanes {
                    add_column::<B, KIND>(row, xs, c, lane)?;
                    c += 1;
                }
            }
        }
        for b in 0..B {
            tail[b] = (lanes[0][b] + lanes[1][b]) + (lanes[2][b] + lanes[3][b]);
        }
    }
    while c < end {
        add_column::<B, KIND>(row, xs, c, &mut tail)?;
        c += 1;
    }
    if KIND == BFLOAT {
        Ok(tail)
    } else {
        Ok(std::array::from_fn(|b| sum[b] + tail[b]))
    }
}

struct ProjectionRow<'a> {
    spec: &'a LiquidProjSpec,
    packed: &'a [u8],
    scales: &'a [u8],
    residual: &'a [u8],
    adapter: &'a [u8],
    row: usize,
}

impl ProjectionRow<'_> {
    // Keep the ISA dispatch outside the scale loop for the common 64-column
    // case. Every call to tile512 here covers exactly four full vectors.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn groups64<const B: usize>(&self, xs: &[&[f32]]) -> Result<[f64; B]> {
        let mut acc = [0.; B];
        for (g, bytes) in self.scales.as_chunks::<4>().0.iter().enumerate() {
            let scale = f32::from_le_bytes(*bytes) as f64;
            // SAFETY: caller validated full group count and all row extents.
            let dot = unsafe { tile512::<B, BASE4>(self.packed, xs, 64 * g, 64 * g + 64) }?;
            for b in 0..B {
                acc[b] += dot[b] * scale;
            }
        }
        Ok(acc)
    }

    #[inline]
    fn tile<const B: usize>(&self, xs: &[&[f32]], hs: &[Vec<f32>]) -> Result<[f32; B]> {
        let spec = self.spec;
        let generic = || -> Result<[f64; B]> {
            let mut acc = [0.; B];
            for (g, bytes) in self.scales.as_chunks::<4>().0.iter().enumerate() {
                let scale = f32::from_le_bytes(*bytes) as f64;
                let start = g * spec.group_size;
                let end = (start + spec.group_size).min(spec.cols);
                let dot = match spec.base_bits {
                    BASE4 => tile_dot::<B, BASE4>(self.packed, xs, start, end)?,
                    BASE2 if scale > 0. => tile_dot::<B, BASE2>(self.packed, xs, start, end)?,
                    _ => continue,
                };
                for b in 0..B {
                    acc[b] += dot[b] * scale;
                }
            }
            Ok(acc)
        };
        #[cfg(target_arch = "x86_64")]
        let acc = if spec.base_bits == BASE4
            && spec.group_size == 64
            && spec.cols.is_multiple_of(64)
            && spec.n_groups == spec.cols / 64
            && self.packed.len() >= spec.cols / 2
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: verified geometry and ISA. The batch entry point has
            // already checked all B input lengths against spec.cols.
            unsafe { self.groups64::<B>(xs) }?
        } else {
            generic()?
        };
        #[cfg(not(target_arch = "x86_64"))]
        let acc = generic()?;
        let residual = tile_dot::<B, RESIDUAL>(self.residual, xs, 0, spec.cols)?;
        let scale = spec.tmac_row_scales[self.row] as f64;
        Ok(std::array::from_fn(|b| {
            let l = if self.adapter.is_empty() {
                0.
            } else {
                dot_i8_f32(self.adapter, &hs[b]) * spec.lora_b_scale as f64
            };
            (acc[b] + residual[b] * scale + l) as f32
        }))
    }
}

/// Computes `outs[t] = (W_base + W_tmac + B_lora * A_lora) * xs[t]` across a batch of tokens
/// sharing row weights in L1 cache and claiming row chunks via lock-free atomics.
pub fn matvec_proj_batch_from_slices_with_pool(
    spec: &LiquidProjSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    xs: &[&[f32]],
    pool: Option<&crate::WorkerPool>,
    threads: usize,
) -> Result<Vec<Vec<f32>>> {
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    if xs.len() == 1 {
        return Ok(vec![matvec_proj_from_slices_with_pool(
            spec,
            base_slice,
            blocks_slice,
            xs[0],
            pool,
            threads,
        )?]);
    }
    for (bi, x) in xs.iter().enumerate() {
        if x.len() != spec.cols {
            return Err(InferError::new(
                "liquid_matvec_dim",
                format!(
                    "batch[{bi}] expected x.len() == {}, got {}",
                    spec.cols,
                    x.len()
                ),
            ));
        }
    }
    let h_loras: Vec<Vec<f32>> = xs
        .iter()
        .map(|x| compute_lora_h(spec, blocks_slice, x, false))
        .collect();
    let base_packed = &base_slice[spec.packed_offset..spec.packed_offset + spec.packed_bytes];
    let base_scales = &base_slice[spec.scales_offset..spec.scales_offset + spec.scales_bytes];
    let tmac_packed =
        &blocks_slice[spec.tmac_pack_offset..spec.tmac_pack_offset + spec.tmac_pack_bytes];
    let b_bytes = &blocks_slice[spec.lora_b_offset..spec.lora_b_offset + spec.lora_b_bytes];
    let bg_row_bytes = bg_row_bytes_for(spec)?;
    let tmac_row_bytes = spec.cols.div_ceil(4);

    let mut outs: Vec<Vec<f32>> = xs.iter().map(|_| vec![0.0f32; spec.rows]).collect();
    let out_ptrs: Vec<crate::SyncMutF32Ptr> = outs
        .iter_mut()
        .map(|o| crate::SyncMutF32Ptr::from_slice(o))
        .collect();
    let eff = pool
        .map(|p| p.effective_threads())
        .unwrap_or(threads)
        .clamp(1, 64);
    let chunk_rows = spec.rows.div_ceil(eff * 4).clamp(16, 64);
    crate::parallel_for_row_chunks(spec.rows, chunk_rows, pool, threads, |start, end| {
        for r in start..end {
            let span = |width: usize| r * width..(r + 1) * width;
            let row = ProjectionRow {
                spec,
                packed: &base_packed[span(bg_row_bytes)],
                scales: &base_scales[span(spec.n_groups * 4)],
                residual: &tmac_packed[span(tmac_row_bytes)],
                adapter: &b_bytes[span(spec.lora_rank)],
                row: r,
            };
            let mut first = 0;
            while first < xs.len() {
                macro_rules! run {
                    ($b:literal) => {{
                        let values = row.tile::<$b>(&xs[first..], &h_loras[first..])?;
                        for (j, val) in values.into_iter().enumerate() {
                            // SAFETY: workers own disjoint output row ranges.
                            (unsafe { out_ptrs[first + j].slice_mut(start, end) })[r - start] = val;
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
        }
        Ok(())
    })?;
    Ok(outs)
}

/// Dequantizes a liquid projection matrix to dense row-major `[rows, cols]` `f32` (used by naive parity reference).
pub fn dequantize_proj_from_slices(
    spec: &LiquidProjSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
) -> Result<Vec<f32>> {
    let base_packed = &base_slice[spec.packed_offset..spec.packed_offset + spec.packed_bytes];
    let base_scales = &base_slice[spec.scales_offset..spec.scales_offset + spec.scales_bytes];
    let tmac_packed =
        &blocks_slice[spec.tmac_pack_offset..spec.tmac_pack_offset + spec.tmac_pack_bytes];
    let a_bytes = &blocks_slice[spec.lora_a_offset..spec.lora_a_offset + spec.lora_a_bytes];
    let b_bytes = &blocks_slice[spec.lora_b_offset..spec.lora_b_offset + spec.lora_b_bytes];

    let bg_row_bytes = bg_row_bytes_for(spec)?;
    let tmac_row_bytes = spec.cols.div_ceil(4);
    let mut dense = vec![0.0f32; spec.rows * spec.cols];

    for r in 0..spec.rows {
        let row_out = &mut dense[r * spec.cols..(r + 1) * spec.cols];
        if spec.base_bits == 4 {
            let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
            let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
            for (c, slot) in row_out.iter_mut().enumerate() {
                let g = c / spec.group_size;
                let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                let b = rp[c / 2];
                let code = if (c & 1) == 0 {
                    b & 0x0f
                } else {
                    (b >> 4) & 0x0f
                };
                *slot = (code as f32 - 7.0) * s;
            }
        } else if spec.base_bits == 2 {
            let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
            let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
            for (c, slot) in row_out.iter_mut().enumerate() {
                let g = c / spec.group_size;
                let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                let b = rp[c / 4];
                let k = c % 4;
                let code = (b >> (2 * k)) & 0x03;
                *slot = if s > 0.0 {
                    (code as f32 - 1.5) * s
                } else {
                    0.0
                };
            }
        }

        let tp = &tmac_packed[r * tmac_row_bytes..(r + 1) * tmac_row_bytes];
        let t_scale = spec.tmac_row_scales[r];
        for (c, slot) in row_out.iter_mut().enumerate() {
            let byte = tp[c / 4];
            let code = (byte >> (2 * (c % 4))) & 0x03;
            if code == 3 {
                return Err(InferError::new(
                    "invalid_quant_code",
                    "invalid quantized weight code",
                ));
            }
            let trit = code as i32 - 1;
            *slot += (trit as f32) * t_scale;
        }

        if spec.lora_rank > 0 {
            let brow = &b_bytes[r * spec.lora_rank..(r + 1) * spec.lora_rank];
            let ab_scale = spec.lora_a_scale * spec.lora_b_scale;
            for (c, slot) in row_out.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for k in 0..spec.lora_rank {
                    let bq = brow[k] as i8 as f32;
                    let aq = a_bytes[k * spec.cols + c] as i8 as f32;
                    acc += bq * aq;
                }
                *slot += acc * ab_scale;
            }
        }
    }
    Ok(dense)
}

/// Run SwiGLU / GeGLU liquid MLP `down(act(gate(x)) * up(x))` using shared mmap slices.
pub fn run_liquid_mlp_from_slices(
    spec: &LiquidLayerSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    x: &[f32],
    activation: HiddenActivation,
    threads: usize,
) -> Result<Vec<f32>> {
    run_liquid_mlp_from_slices_with_pool(
        spec,
        base_slice,
        blocks_slice,
        x,
        activation,
        None,
        threads,
    )
}

/// Run SwiGLU / GeGLU liquid MLP `down(act(gate(x)) * up(x))` reusing a persistent `WorkerPool`.
pub fn run_liquid_mlp_from_slices_with_pool(
    spec: &LiquidLayerSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    x: &[f32],
    activation: HiddenActivation,
    pool: Option<&crate::WorkerPool>,
    threads: usize,
) -> Result<Vec<f32>> {
    let mut gate = matvec_proj_from_slices_with_pool(
        &spec.gate_proj,
        base_slice,
        blocks_slice,
        x,
        pool,
        threads,
    )?;
    let up = matvec_proj_from_slices_with_pool(
        &spec.up_proj,
        base_slice,
        blocks_slice,
        x,
        pool,
        threads,
    )?;
    for i in 0..gate.len() {
        gate[i] = activate_scalar(activation, gate[i]) * up[i];
    }
    matvec_proj_from_slices_with_pool(
        &spec.down_proj,
        base_slice,
        blocks_slice,
        &gate,
        pool,
        threads,
    )
}

/// Runs batched SwiGLU / GeGLU liquid MLP across multiple tokens sharing the same expert/layer weights.
pub fn run_liquid_mlp_batch_from_slices_with_pool(
    spec: &LiquidLayerSpec,
    base_slice: &[u8],
    blocks_slice: &[u8],
    xs: &[&[f32]],
    activation: HiddenActivation,
    pool: Option<&crate::WorkerPool>,
    threads: usize,
) -> Result<Vec<Vec<f32>>> {
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    if xs.len() == 1 {
        return Ok(vec![run_liquid_mlp_from_slices_with_pool(
            spec,
            base_slice,
            blocks_slice,
            xs[0],
            activation,
            pool,
            threads,
        )?]);
    }
    let mut gates = matvec_proj_batch_from_slices_with_pool(
        &spec.gate_proj,
        base_slice,
        blocks_slice,
        xs,
        pool,
        threads,
    )?;
    let ups = matvec_proj_batch_from_slices_with_pool(
        &spec.up_proj,
        base_slice,
        blocks_slice,
        xs,
        pool,
        threads,
    )?;
    for (g, u) in gates.iter_mut().zip(ups.iter()) {
        for i in 0..g.len() {
            g[i] = activate_scalar(activation, g[i]) * u[i];
        }
    }
    let gate_refs: Vec<&[f32]> = gates.iter().map(|v| v.as_slice()).collect();
    matvec_proj_batch_from_slices_with_pool(
        &spec.down_proj,
        base_slice,
        blocks_slice,
        &gate_refs,
        pool,
        threads,
    )
}

// ---------- Dense Liquid Spine Bundle (optional companion for shared dense MLPs) ----------

pub struct DenseLiquidBundle {
    pub base_mmap: MmapFile,
    pub blocks_mmap: MmapFile,
    pub layers: Vec<LiquidLayerSpec>,
}

impl DenseLiquidBundle {
    pub fn open_verified(
        bundle_dir: &Path,
        num_hidden_layers: usize,
        hidden_size: usize,
        layer_intermediates: &[usize],
    ) -> Result<Self> {
        let clean = validate_dir_nofollow(bundle_dir)?;
        let manifest_path = clean.join("shard_manifest.json");
        let has_manifest = path_exists_nofollow(&manifest_path)?;
        let mut required = vec![
            "liquid_base_groups.bin",
            "liquid_base_groups.jsonl",
            "liquid_blocks.bin",
            "liquid_blocks.jsonl",
        ];
        if has_manifest {
            required.push("shard_manifest.json");
        }
        verify_sha256sums_dir(&clean, &required)?;

        if has_manifest {
            let m_raw = String::from_utf8(read_regular_nofollow_capped(
                &manifest_path,
                4 * 1024 * 1024,
            )?)
            .map_err(|_| InferError::policy("manifest_utf8", "shard_manifest.json not UTF-8"))?;
            let m_json = strict_json_parse(&m_raw)?;
            let mid = m_json
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    InferError::policy(
                        "manifest_missing_model_id",
                        "shard_manifest.json missing model_id",
                    )
                })?;
            validate_model_origin_and_routes("shard_manifest.model_id", mid)?;
            let ls = m_json
                .get("layer_start")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| InferError::policy("manifest_bad_layers", "missing layer_start"))?;
            let le = m_json
                .get("layer_end")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| InferError::policy("manifest_bad_layers", "missing layer_end"))?;
            if ls != 0 || le != num_hidden_layers as u64 {
                return Err(InferError::policy(
                    "manifest_layer_range_mismatch",
                    format!(
                        "dense shard_manifest layer range {ls}..{le} != 0..{num_hidden_layers}"
                    ),
                ));
            }
        }

        let base_mmap = MmapFile::open_readonly(&clean.join("liquid_base_groups.bin"))?;
        let blocks_mmap = MmapFile::open_readonly(&clean.join("liquid_blocks.bin"))?;
        let base_jsonl = String::from_utf8(read_regular_nofollow_capped(
            &clean.join("liquid_base_groups.jsonl"),
            MAX_JSONL_FILE_BYTES,
        )?)
        .map_err(|_| InferError::new("base_jsonl_utf8", "liquid_base_groups.jsonl not UTF-8"))?;
        let blocks_jsonl = String::from_utf8(read_regular_nofollow_capped(
            &clean.join("liquid_blocks.jsonl"),
            MAX_JSONL_FILE_BYTES,
        )?)
        .map_err(|_| InferError::new("blocks_jsonl_utf8", "liquid_blocks.jsonl not UTF-8"))?;

        let mut base_rows: BTreeMap<usize, JsonValue> = BTreeMap::new();
        for line in base_jsonl.lines().filter(|l| !l.trim().is_empty()) {
            let v = strict_json_parse(line)?;
            if v.get("schema_version").and_then(|x| x.as_str()) != Some(SCHEMA_LIQUID_BASE_GROUPS) {
                return Err(InferError::new(
                    "bad_base_schema",
                    "bad liquid_base_groups schema_version",
                ));
            }
            let l_idx = v
                .get("layer_index")
                .and_then(|x| x.as_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| InferError::policy("missing_layer_index", "missing layer_index"))?;
            if base_rows.insert(l_idx, v).is_some() {
                return Err(InferError::policy(
                    "duplicate_layer_index",
                    format!("duplicate liquid_base_groups layer_index {l_idx}"),
                ));
            }
        }

        let mut block_rows: BTreeMap<usize, JsonValue> = BTreeMap::new();
        for line in blocks_jsonl.lines().filter(|l| !l.trim().is_empty()) {
            let v = strict_json_parse(line)?;
            if v.get("schema_version").and_then(|x| x.as_str()) != Some(SCHEMA_LIQUID_BLOCK) {
                return Err(InferError::new(
                    "bad_block_schema",
                    "bad liquid_blocks schema_version",
                ));
            }
            if let Some(mid) = v.get("model_id").and_then(|x| x.as_str()) {
                validate_model_origin_and_routes("liquid_blocks.model_id", mid)?;
            }
            verify_liquid_provenance_and_block_sha(&v, line)?;
            let l_idx = v
                .get("layer_index")
                .and_then(|x| x.as_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| InferError::policy("missing_layer_index", "missing layer_index"))?;
            if block_rows.insert(l_idx, v).is_some() {
                return Err(InferError::policy(
                    "duplicate_layer_index",
                    format!("duplicate liquid_blocks layer_index {l_idx}"),
                ));
            }
        }

        let base_slice = base_mmap.as_slice();
        let blocks_slice = blocks_mmap.as_slice();
        let mut layers = Vec::with_capacity(num_hidden_layers);
        for (l_idx, &exp_inter) in layer_intermediates
            .iter()
            .enumerate()
            .take(num_hidden_layers)
        {
            let bg = base_rows.get(&l_idx).ok_or_else(|| {
                InferError::new(
                    "missing_layer",
                    format!("liquid_base_groups missing layer {l_idx}"),
                )
            })?;
            let bl = block_rows.get(&l_idx).ok_or_else(|| {
                InferError::new(
                    "missing_layer",
                    format!("liquid_blocks missing layer {l_idx}"),
                )
            })?;
            let dims = bl.get("dims").ok_or_else(|| {
                InferError::new("missing_dims", format!("layer {l_idx}: missing dims"))
            })?;
            let p_off = dims
                .get("pack_offset")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| {
                    InferError::policy("missing_pack_offset", "missing dims.pack_offset")
                })? as usize;
            let p_bytes = dims
                .get("pack_bytes")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| {
                    InferError::policy("missing_pack_bytes", "missing dims.pack_bytes")
                })? as usize;
            let p_sha = bl
                .get("payload_sha256")
                .and_then(|x| x.as_str())
                .ok_or_else(|| {
                    InferError::policy("missing_payload_sha256", "missing payload_sha256")
                })?;
            let pay = blocks_mmap.slice(p_off, p_bytes)?;
            if sha256_bytes(pay) != p_sha {
                return Err(InferError::policy(
                    "payload_sha256_mismatch",
                    format!("layer {l_idx}: payload mismatch"),
                ));
            }
            layers.push(LiquidLayerSpec {
                gate_proj: parse_proj_spec_rebased(
                    bg,
                    bl,
                    "gate_proj",
                    "gate",
                    exp_inter,
                    hidden_size,
                    0,
                    base_slice,
                    0,
                    blocks_slice,
                )?,
                up_proj: parse_proj_spec_rebased(
                    bg,
                    bl,
                    "up_proj",
                    "up",
                    exp_inter,
                    hidden_size,
                    0,
                    base_slice,
                    0,
                    blocks_slice,
                )?,
                down_proj: parse_proj_spec_rebased(
                    bg,
                    bl,
                    "down_proj",
                    "down",
                    hidden_size,
                    exp_inter,
                    0,
                    base_slice,
                    0,
                    blocks_slice,
                )?,
            });
        }

        Ok(Self {
            base_mmap,
            blocks_mmap,
            layers,
        })
    }

    pub fn forward_layer(
        &self,
        layer_idx: usize,
        x: &[f32],
        act: HiddenActivation,
        threads: usize,
    ) -> Result<Vec<f32>> {
        self.forward_layer_with_pool(layer_idx, x, act, None, threads)
    }

    pub fn forward_layer_with_pool(
        &self,
        layer_idx: usize,
        x: &[f32],
        act: HiddenActivation,
        pool: Option<&crate::WorkerPool>,
        threads: usize,
    ) -> Result<Vec<f32>> {
        run_liquid_mlp_from_slices_with_pool(
            &self.layers[layer_idx],
            self.base_mmap.as_slice(),
            self.blocks_mmap.as_slice(),
            x,
            act,
            pool,
            threads,
        )
    }

    pub fn forward_layer_batch_with_pool(
        &self,
        layer_idx: usize,
        xs: &[&[f32]],
        act: HiddenActivation,
        pool: Option<&crate::WorkerPool>,
        threads: usize,
    ) -> Result<Vec<Vec<f32>>> {
        run_liquid_mlp_batch_from_slices_with_pool(
            &self.layers[layer_idx],
            self.base_mmap.as_slice(),
            self.blocks_mmap.as_slice(),
            xs,
            act,
            pool,
            threads,
        )
    }
}

// ---------- Streaming O(top_k) MoE-3D Bundle ----------

#[derive(Debug, Clone, Copy)]
struct JsonlLineLoc {
    part_idx: usize,
    offset: u64,
    len: usize,
}

#[derive(Debug, Clone)]
struct ExpertIndexEntry {
    pack_rel: String,
    pack_bytes: usize,
    pack_sha256: String,
    block_sha256: String,
    base_offset: usize,
    base_bytes: usize,
    blocks_offset: usize,
    blocks_bytes: usize,
    moe_inter: usize,
    hidden: usize,
    base_loc: Option<JsonlLineLoc>,
    base_line_sha256: Option<String>,
    block_loc: Option<JsonlLineLoc>,
    block_line_sha256: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct MoeRunTelemetry {
    pub selected_experts: Vec<(usize, usize, f32)>,
    pub opened_pack_paths: Vec<String>,
    pub unique_packs_opened: BTreeSet<String>,
    pub peak_live_expert_mmaps: usize,
    pub verified_cache_hits: usize,
    pub verified_cache_misses: usize,
    pub expert_mmap_lru_hits: usize,
    pub expert_mmap_lru_misses: usize,
    pub prefix_cache_hits: usize,
    pub prefetch_hints_issued: usize,
    pub kv_pages_stitched: usize,
    pub kv_tokens_stitched: usize,
    /// Conservative active weight payload charged per target position.
    pub active_bytes_per_step: u64,
    pub head_rows: usize,
    pub verification_batches: usize,
    pub decode_positions: usize,
    pub rolled_back_positions: usize,
    pub trie_drafted_tokens: usize,
    pub trie_accepted_tokens: usize,
    pub selected_pack_fingerprints: Vec<(usize, usize, FileStatFingerprint)>,
}

impl MoeRunTelemetry {
    pub fn emit_shortlist_stats(&self, out: &mut BTreeMap<String, JsonValue>) {
        if self.active_bytes_per_step == 0 {
            return;
        }
        for (key, n) in [
            ("active_bytes_per_token", self.active_bytes_per_step),
            ("head_rows", self.head_rows as u64),
            ("verification_batches", self.verification_batches as u64),
            ("decode_positions", self.decode_positions as u64),
            ("rolled_back_positions", self.rolled_back_positions as u64),
            ("trie_drafted_tokens", self.trie_drafted_tokens as u64),
            ("trie_accepted_tokens", self.trie_accepted_tokens as u64),
        ] {
            out.insert(key.into(), JsonValue::Int(n as i64));
        }
    }
}
fn jsonl_part_relpath(prefix: &str, part_idx: usize) -> String {
    if part_idx == 0 {
        format!("{prefix}.jsonl")
    } else {
        format!("{prefix}.part{part_idx:04}.jsonl")
    }
}

fn moe_expert_pack_relpath(layer_idx: usize, expert_idx: usize) -> String {
    format!("experts/L{layer_idx:04}_E{expert_idx:04}.moe.bin")
}

fn stream_parted_jsonl_lines<F>(
    clean_dir: &Path,
    prefix: &str,
    num_parts: usize,
    sums_map: &BTreeMap<String, String>,
    mut on_line: F,
) -> Result<String>
where
    F: FnMut(usize, u64, usize, &str) -> Result<()>,
{
    if num_parts == 0 || num_parts > MAX_INDEX_PARTS {
        return Err(InferError::policy(
            "bad_index_part_count",
            format!("{prefix}: invalid part count {num_parts}"),
        ));
    }
    let mut stream_hasher = Sha256::new();
    let mut read_buf = [0u8; 65536];
    let mut line_buf: Vec<u8> = Vec::with_capacity(8192);

    for part_idx in 0..num_parts {
        let rel = jsonl_part_relpath(prefix, part_idx);
        let want_part_sha = sums_map.get(&rel).ok_or_else(|| {
            InferError::policy(
                "sha256sums_missing_required",
                format!("SHA256SUMS missing JSONL file '{rel}'"),
            )
        })?;
        let f = open_regular_nofollow(&clean_dir.join(&rel))?;
        let mut br = BufReader::with_capacity(64 * 1024, f);
        let mut part_hasher = Sha256::new();
        let mut file_off: u64 = 0;
        let mut line_start_off: u64 = 0;
        line_buf.clear();

        loop {
            let n = br
                .read(&mut read_buf)
                .map_err(|e| InferError::new("jsonl_read_failed", format!("{rel}: {e}")))?;
            if n == 0 {
                break;
            }
            part_hasher.update(&read_buf[..n]);
            stream_hasher.update(&read_buf[..n]);

            for &b in &read_buf[..n] {
                if b == b'\n' {
                    let raw_len = line_buf.len();
                    let trimmed = if raw_len > 0 && line_buf[raw_len - 1] == b'\r' {
                        &line_buf[..raw_len - 1]
                    } else {
                        &line_buf[..]
                    };
                    if !trimmed.iter().all(|c| c.is_ascii_whitespace()) {
                        let line_str = std::str::from_utf8(trimmed).map_err(|_| {
                            InferError::policy("jsonl_utf8", format!("{rel}: invalid UTF-8"))
                        })?;
                        on_line(part_idx, line_start_off, trimmed.len(), line_str)?;
                    }
                    line_buf.clear();
                    file_off += 1;
                    line_start_off = file_off;
                } else {
                    if line_buf.len() >= MAX_JSONL_LINE_BYTES {
                        return Err(InferError::policy(
                            "jsonl_line_too_long",
                            format!("{rel}: JSONL line exceeds {MAX_JSONL_LINE_BYTES} bytes"),
                        ));
                    }
                    line_buf.push(b);
                    file_off += 1;
                }
            }
        }
        if !line_buf.is_empty() && !line_buf.iter().all(|c| c.is_ascii_whitespace()) {
            let raw_len = line_buf.len();
            let trimmed = if raw_len > 0 && line_buf[raw_len - 1] == b'\r' {
                &line_buf[..raw_len - 1]
            } else {
                &line_buf[..]
            };
            let line_str = std::str::from_utf8(trimmed)
                .map_err(|_| InferError::policy("jsonl_utf8", format!("{rel}: invalid UTF-8")))?;
            on_line(part_idx, line_start_off, trimmed.len(), line_str)?;
        }
        let actual_part_sha = part_hasher.finalize_hex();
        if &actual_part_sha != want_part_sha {
            return Err(InferError::policy(
                "sha256_mismatch",
                format!(
                    "SHA-256 mismatch on {rel}: expected {want_part_sha}, got {actual_part_sha}"
                ),
            ));
        }
    }
    Ok(stream_hasher.finalize_hex())
}

#[derive(Debug, Clone)]
struct VerifiedExpertCacheEntry {
    fingerprint: FileStatFingerprint,
    base_bytes: usize,
    blocks_bytes: usize,
    spec: Arc<LiquidLayerSpec>,
}

struct ExpertMmapLruEntry {
    seq: u64,
    bytes: usize,
    mmap: Arc<MmapFile>,
}

struct ExpertMmapLru {
    max_bytes: usize,
    cur_bytes: usize,
    seq: u64,
    by_slot: BTreeMap<usize, ExpertMmapLruEntry>,
    lru_order: BTreeSet<(u64, usize)>,
}

impl ExpertMmapLru {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cur_bytes: 0,
            seq: 0,
            by_slot: BTreeMap::new(),
            lru_order: BTreeSet::new(),
        }
    }

    fn clear(&mut self) {
        self.by_slot.clear();
        self.lru_order.clear();
        self.cur_bytes = 0;
    }

    fn evict_slot(&mut self, slot: usize) -> bool {
        if let Some(old) = self.by_slot.remove(&slot) {
            self.lru_order.remove(&(old.seq, slot));
            self.cur_bytes = self.cur_bytes.saturating_sub(old.bytes);
            true
        } else {
            false
        }
    }

    fn get_and_touch(&mut self, slot: usize) -> Option<(Arc<MmapFile>, usize)> {
        if self.max_bytes == 0 {
            return None;
        }
        let mut entry = self.by_slot.remove(&slot)?;
        self.lru_order.remove(&(entry.seq, slot));
        self.seq = self.seq.wrapping_add(1);
        entry.seq = self.seq;
        let mmap = Arc::clone(&entry.mmap);
        self.lru_order.insert((entry.seq, slot));
        self.by_slot.insert(slot, entry);
        Some((mmap, self.by_slot.len()))
    }

    fn peek_mmap(&self, slot: usize) -> Option<&MmapFile> {
        if self.max_bytes == 0 {
            return None;
        }
        self.by_slot.get(&slot).map(|e| e.mmap.as_ref())
    }

    fn live_count_with_candidate(&self, slot: usize) -> usize {
        if self.by_slot.contains_key(&slot) {
            self.by_slot.len()
        } else {
            self.by_slot.len() + 1
        }
    }

    fn insert_or_bypass(&mut self, slot: usize, mmap: Arc<MmapFile>) -> (usize, Vec<usize>) {
        let mut evicted_victims = Vec::new();
        self.evict_slot(slot);
        let bytes = mmap.len();
        if self.max_bytes == 0 || bytes > self.max_bytes {
            return (self.by_slot.len() + 1, evicted_victims);
        }
        while self.cur_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(&(old_seq, old_slot)) = self.lru_order.iter().next() else {
                break;
            };
            self.lru_order.remove(&(old_seq, old_slot));
            if let Some(popped) = self.by_slot.remove(&old_slot) {
                self.cur_bytes = self.cur_bytes.saturating_sub(popped.bytes);
                evicted_victims.push(old_slot);
            }
        }
        self.seq = self.seq.wrapping_add(1);
        self.lru_order.insert((self.seq, slot));
        self.cur_bytes = self.cur_bytes.saturating_add(bytes);
        self.by_slot.insert(
            slot,
            ExpertMmapLruEntry {
                seq: self.seq,
                bytes,
                mmap,
            },
        );
        (self.by_slot.len(), evicted_victims)
    }
}

pub const DEFAULT_EXPERT_PREFETCH_K: usize = 4;
pub const MAX_EXPERT_PREFETCH_K: usize = 16;
const PREFETCH_COOCCUR_SLOTS: usize = 16;

#[derive(Debug, Clone, Copy)]
struct CoOccurCell {
    slots: [(usize, u64); PREFETCH_COOCCUR_SLOTS],
    len: usize,
}

impl Default for CoOccurCell {
    fn default() -> Self {
        Self {
            slots: [(0, 0); PREFETCH_COOCCUR_SLOTS],
            len: 0,
        }
    }
}

impl CoOccurCell {
    fn bump(&mut self, dst_expert: usize) {
        if let Some(pos) = self.slots[..self.len]
            .iter()
            .position(|&(e, _)| e == dst_expert)
        {
            self.slots[pos].1 = self.slots[pos].1.saturating_add(1);
        } else if self.len < PREFETCH_COOCCUR_SLOTS {
            self.slots[self.len] = (dst_expert, 1);
            self.len += 1;
        } else {
            let mut min_idx = 0usize;
            for idx in 1..self.len {
                let (e_cur, c_cur) = self.slots[idx];
                let (e_min, c_min) = self.slots[min_idx];
                if (c_cur, std::cmp::Reverse(e_cur)) < (c_min, std::cmp::Reverse(e_min)) {
                    min_idx = idx;
                }
            }
            let min_cnt = self.slots[min_idx].1;
            self.slots[min_idx] = (dst_expert, min_cnt.saturating_add(1));
        }
        self.slots[..self.len].sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
}

#[derive(Debug, Clone)]
pub struct ExpertPrefetchTable {
    num_hidden_layers: usize,
    num_experts: usize,
    cells: Vec<CoOccurCell>,
}

impl ExpertPrefetchTable {
    pub fn new(num_hidden_layers: usize, num_experts: usize, enabled: bool) -> Self {
        if !enabled || num_hidden_layers <= 1 || num_experts == 0 {
            return Self {
                num_hidden_layers,
                num_experts,
                cells: Vec::new(),
            };
        }
        let total = (num_hidden_layers - 1).saturating_mul(num_experts);
        Self {
            num_hidden_layers,
            num_experts,
            cells: vec![CoOccurCell::default(); total],
        }
    }

    fn dedup_valid(&self, experts: &[usize]) -> Vec<usize> {
        let mut out = Vec::with_capacity(experts.len());
        for &e in experts {
            if e < self.num_experts && !out.contains(&e) {
                out.push(e);
            }
        }
        out
    }

    pub fn record_transition(
        &mut self,
        src_layer: usize,
        src_experts: &[usize],
        dst_experts: &[usize],
    ) {
        if self.cells.is_empty() || src_layer + 1 >= self.num_hidden_layers {
            return;
        }
        let srcs = self.dedup_valid(src_experts);
        let dsts = self.dedup_valid(dst_experts);
        if srcs.is_empty() || dsts.is_empty() {
            return;
        }
        let base = src_layer * self.num_experts;
        for &se in &srcs {
            if let Some(cell) = self.cells.get_mut(base + se) {
                for &de in &dsts {
                    cell.bump(de);
                }
            }
        }
    }

    pub fn predict_next(
        &self,
        src_layer: usize,
        src_experts: &[usize],
        top_n: usize,
    ) -> Vec<usize> {
        if self.cells.is_empty() || top_n == 0 || src_layer + 1 >= self.num_hidden_layers {
            return Vec::new();
        }
        let srcs = self.dedup_valid(src_experts);
        if srcs.is_empty() {
            return Vec::new();
        }
        let base = src_layer * self.num_experts;
        let mut scores: Vec<(usize, u64)> = Vec::new();
        for &se in &srcs {
            if let Some(cell) = self.cells.get(base + se) {
                for &(de, cnt) in &cell.slots[..cell.len] {
                    if let Some(pos) = scores.iter().position(|&(e, _)| e == de) {
                        scores[pos].1 = scores[pos].1.saturating_add(cnt);
                    } else {
                        scores.push((de, cnt));
                    }
                }
            }
        }
        scores.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(top_n.min(self.num_experts));
        scores.into_iter().map(|(e, _)| e).collect()
    }
}

pub struct MoeBundle {
    pub dir: PathBuf,
    pub model_id: String,
    pub num_hidden_layers: usize,
    pub num_experts: usize,
    pub base_bits: u8,
    pub group_size: usize,
    pub lora_rank: usize,
    base_parts: usize,
    blocks_parts: usize,
    expert_cache_mb: usize,
    max_lru_bytes: usize,
    expert_prefetch_k: usize,
    cells: Vec<ExpertIndexEntry>,
    verified_cache: RwLock<Vec<Option<VerifiedExpertCacheEntry>>>,
    mmap_lru: Mutex<ExpertMmapLru>,
    prefetch_table: Mutex<ExpertPrefetchTable>,
    cache_epoch: AtomicU64,
}

pub type ExpertF32Weights = (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize);

impl MoeBundle {
    pub(crate) fn expert_budget(&self, k: usize) -> Result<u64> {
        self.cells
            .chunks(self.num_experts)
            .try_fold(0u64, |sum, layer| {
                let biggest = layer
                    .iter()
                    .map(|cell| cell.pack_bytes as u64)
                    .max()
                    .unwrap_or_default();
                biggest
                    .checked_mul(k as u64)
                    .and_then(|v| sum.checked_add(v))
                    .ok_or_else(|| InferError::policy("active_budget", "expert budget exceeded"))
            })
    }
    /// Opens an assembled `augur.cpu-ripper-moe-shard/1` bundle lazily:
    /// verifies `SHA256SUMS`, `shard_manifest.json`, origin/provenance, and parted JSONL
    /// metadata indices while opening **zero** `experts/layer_XXXX/expert_XXXX.bin` files upfront.
    pub fn open_verified(
        bundle_dir: &Path,
        expected_layers: usize,
        expected_experts: usize,
        expected_hidden: usize,
        expected_moe_inter: usize,
    ) -> Result<Self> {
        Self::open_verified_with_cache_mb(
            bundle_dir,
            expected_layers,
            expected_experts,
            expected_hidden,
            expected_moe_inter,
            0,
        )
    }

    /// Opens a verified `MoeBundle` with an optional bounded expert `MmapFile` LRU budget (`N` MiB).
    /// `expert_cache_mb == 0` preserves strict `peak_live_expert_mmaps == 1`.
    pub fn open_verified_with_cache_mb(
        bundle_dir: &Path,
        expected_layers: usize,
        expected_experts: usize,
        expected_hidden: usize,
        expected_moe_inter: usize,
        expert_cache_mb: usize,
    ) -> Result<Self> {
        Self::open_verified_with_options(
            bundle_dir,
            expected_layers,
            expected_experts,
            expected_hidden,
            expected_moe_inter,
            expert_cache_mb,
            0,
        )
    }

    /// Opens a verified `MoeBundle` with bounded expert mmap LRU and optional deterministic prefetch cascade `K`.
    pub fn open_verified_with_options(
        bundle_dir: &Path,
        expected_layers: usize,
        expected_experts: usize,
        expected_hidden: usize,
        expected_moe_inter: usize,
        expert_cache_mb: usize,
        expert_prefetch_k: usize,
    ) -> Result<Self> {
        if expert_prefetch_k > MAX_EXPERT_PREFETCH_K {
            return Err(InferError::usage(
                "invalid_expert_prefetch_k",
                format!(
                    "--expert-prefetch-k {expert_prefetch_k} exceeds bound {MAX_EXPERT_PREFETCH_K}"
                ),
            ));
        }
        let max_lru_bytes = expert_cache_mb.checked_mul(1024 * 1024).ok_or_else(|| {
            InferError::usage(
                "invalid_expert_cache_mb",
                format!("--expert-cache-mb {expert_cache_mb} overflows usize byte budget"),
            )
        })?;
        let clean = validate_dir_nofollow(bundle_dir)?;
        let sums_map = parse_sha256sums_map(&clean)?;
        verify_sha256sums_entries(&clean, &sums_map, &["shard_manifest.json"])?;

        let man_bytes =
            read_regular_nofollow_capped(&clean.join("shard_manifest.json"), 1024 * 1024)?;
        let man_str = std::str::from_utf8(&man_bytes)
            .map_err(|_| InferError::policy("manifest_utf8", "shard_manifest.json not UTF-8"))?;
        let man = strict_json_parse(man_str)?;

        let schema_ok = man
            .get("schema_version")
            .and_then(|v| v.as_str())
            .is_some_and(|s| {
                hash_eq(
                    s,
                    SCHEMA_MOE_SHARD_MANIFEST_HASH.0,
                    SCHEMA_MOE_SHARD_MANIFEST_HASH.1,
                )
            });
        if !schema_ok {
            return Err(InferError::policy(
                "bad_moe_manifest_schema",
                "unsupported shard_manifest.schema_version",
            ));
        }

        let model_id = man
            .get("model_id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| InferError::policy("manifest_missing_model_id", "missing model_id"))?
            .to_string();
        validate_model_origin_and_routes("shard_manifest.model_id", &model_id)?;
        if let Some(prov) = man.get("provenance").and_then(|v| v.as_obj()) {
            for (k, v) in prov {
                if let Some(s) = v.as_str() {
                    validate_model_origin_and_routes(&format!("shard_manifest.provenance.{k}"), s)?;
                }
            }
        }

        let req_u = |k: &str| -> Result<usize> {
            man.get(k)
                .and_then(|v| v.as_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    InferError::policy("manifest_bad_field", format!("invalid/missing {k}"))
                })
        };
        let req_u_hashed = |len: usize, want_hash: u64, label: &str| -> Result<usize> {
            obj_get_hashed(&man, len, want_hash)
                .and_then(|v| v.as_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    InferError::policy("manifest_bad_field", format!("invalid/missing {label}"))
                })
        };
        let nhl = req_u("num_hidden_layers")?;
        let ls = req_u("layer_start")?;
        let le = req_u("layer_end")?;
        let ne = req_u("num_experts")?;
        let es = req_u("expert_start")?;
        let ee = req_u("expert_end")?;
        if ls != 0 || le != expected_layers || nhl != expected_layers {
            return Err(InferError::policy(
                "manifest_layer_range_mismatch",
                format!("layer range {ls}..{le} (nhl={nhl}) != 0..{expected_layers}"),
            ));
        }
        if es != 0 || ee != expected_experts || ne != expected_experts || ne == 0 {
            return Err(InferError::policy(
                "manifest_expert_range_mismatch",
                format!("expert range {es}..{ee} (ne={ne}) != 0..{expected_experts}"),
            ));
        }
        let total_cells = nhl
            .checked_mul(ne)
            .filter(|&c| c > 0 && c <= MAX_MOE_CELLS)
            .ok_or_else(|| {
                InferError::policy("moe_grid_too_large", "MoE cell count out of bounds")
            })?;

        let group_size = req_u("group_size")?;
        if group_size != 64 && group_size != 128 {
            return Err(InferError::policy(
                "invalid_group_size",
                format!("bad group_size {group_size}"),
            ));
        }
        let base_bits_u = req_u("base_bits")?;
        if base_bits_u != 0 && base_bits_u != 2 && base_bits_u != 4 {
            return Err(InferError::policy(
                "invalid_base_bits",
                format!("bad base_bits {base_bits_u}"),
            ));
        }
        let lora_rank = req_u_hashed(
            ADAPTER_RANK_KEY_HASH.0,
            ADAPTER_RANK_KEY_HASH.1,
            "adapter_rank",
        )?;

        let want_moe_sha = man
            .get("moe_experts_sha256")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                InferError::policy("missing_moe_experts_sha", "missing moe_experts_sha256")
            })?;
        let parse_opt_part_count = |k: &str| -> Result<usize> {
            match man.get(k) {
                None | Some(JsonValue::Null) => Ok(1),
                Some(v) => v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| (1..=MAX_INDEX_PARTS).contains(&n))
                    .ok_or_else(|| {
                        InferError::policy("manifest_bad_part_count", format!("invalid {k}"))
                    }),
            }
        };
        let base_parts = parse_opt_part_count("base_groups_parts")?;
        let blocks_parts = parse_opt_part_count("blocks_parts")?;
        let moe_parts = parse_opt_part_count("moe_experts_parts")?;

        let mut grid: Vec<Option<ExpertIndexEntry>> = vec![None; total_cells];
        let actual_moe_sha = stream_parted_jsonl_lines(
            &clean,
            "moe_experts",
            moe_parts,
            &sums_map,
            |_, _, _, line| {
                let v = strict_json_parse(line)?;
                if v.get("schema_version").and_then(|x| x.as_str()) != Some(SCHEMA_MOE_EXPERT_PACK)
                {
                    return Err(InferError::policy(
                        "bad_moe_pack_schema",
                        "bad moe_experts schema_version",
                    ));
                }
                let l = v
                    .get("layer_index")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("moe_row_invalid", "missing layer_index"))?;
                let e = v
                    .get("expert_index")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("moe_row_invalid", "missing expert_index"))?;
                if l >= nhl || e >= ne {
                    return Err(InferError::policy(
                        "moe_cell_oob",
                        format!("cell ({l},{e}) out of bounds {nhl}x{ne}"),
                    ));
                }
                let hidden = v.get("hidden").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let moe_inter = v.get("moe_inter").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                if hidden != expected_hidden || moe_inter != expected_moe_inter {
                    return Err(InferError::policy(
                    "moe_dims_mismatch",
                    format!("cell ({l},{e}) dims ({hidden}x{moe_inter}) != ({expected_hidden}x{expected_moe_inter})"),
                ));
                }
                let pack_rel = v.get("pack_file").and_then(|x| x.as_str()).ok_or_else(|| {
                    InferError::policy("moe_missing_pack_file", "missing pack_file")
                })?;
                let exp_rel = moe_expert_pack_relpath(l, e);
                if pack_rel != exp_rel {
                    return Err(InferError::policy(
                        "moe_pack_relpath_mismatch",
                        format!("unexpected pack_file '{pack_rel}', expected '{exp_rel}'"),
                    ));
                }
                let pack_bytes = v
                    .get("pack_bytes")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::policy("moe_bad_pack_bytes", "invalid pack_bytes")
                    })?;
                if pack_bytes > MAX_EXPERT_PACK_BYTES {
                    return Err(InferError::policy(
                        "moe_pack_too_large",
                        "pack_bytes exceeds limit",
                    ));
                }
                let base_offset = v
                    .get("base_offset")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("moe_bad_offset", "invalid base_offset"))?;
                let base_bytes = v
                    .get("base_bytes")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("moe_bad_bytes", "invalid base_bytes"))?;
                let blocks_offset = v
                    .get("blocks_offset")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("moe_bad_offset", "invalid blocks_offset"))?;
                let blocks_bytes = v
                    .get("blocks_bytes")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("moe_bad_bytes", "invalid blocks_bytes"))?;
                if base_bytes == 0
                    || blocks_bytes == 0
                    || base_bytes.checked_add(blocks_bytes) != Some(pack_bytes)
                {
                    return Err(InferError::policy(
                        "moe_pack_size_mismatch",
                        "base_bytes + blocks_bytes != pack_bytes",
                    ));
                }
                let pack_sha256 = v
                    .get("pack_sha256")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| {
                        InferError::policy("moe_missing_pack_sha", "missing pack_sha256")
                    })?
                    .to_string();
                let block_sha256 = v
                    .get("block_sha256")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| {
                        InferError::policy("moe_missing_block_sha", "missing block_sha256")
                    })?
                    .to_string();
                let sums_pack_sha = sums_map.get(pack_rel).ok_or_else(|| {
                    InferError::policy(
                        "sha256sums_missing_expert",
                        format!("SHA256SUMS missing entry '{pack_rel}'"),
                    )
                })?;
                if sums_pack_sha != &pack_sha256 {
                    return Err(InferError::policy(
                        "moe_pack_sums_mismatch",
                        format!("{pack_rel}: moe_experts pack_sha256 != SHA256SUMS"),
                    ));
                }
                let slot = l * ne + e;
                if grid[slot].is_some() {
                    return Err(InferError::policy(
                        "moe_duplicate_cell",
                        format!("duplicate moe_experts row for ({l},{e})"),
                    ));
                }
                grid[slot] = Some(ExpertIndexEntry {
                    pack_rel: pack_rel.to_string(),
                    pack_bytes,
                    pack_sha256,
                    block_sha256,
                    base_offset,
                    base_bytes,
                    blocks_offset,
                    blocks_bytes,
                    moe_inter,
                    hidden,
                    base_loc: None,
                    base_line_sha256: None,
                    block_loc: None,
                    block_line_sha256: None,
                });
                Ok(())
            },
        )?;
        if actual_moe_sha != want_moe_sha {
            return Err(InferError::policy(
                "moe_experts_sha_mismatch",
                "moe_experts.jsonl stream sha256 != shard_manifest.moe_experts_sha256",
            ));
        }

        // Index liquid_base_groups line offsets without keeping JSON ASTs in RAM.
        stream_parted_jsonl_lines(
            &clean,
            "liquid_base_groups",
            base_parts,
            &sums_map,
            |part_idx, off, len, line| {
                let v = strict_json_parse(line)?;
                if v.get("schema_version").and_then(|x| x.as_str())
                    != Some(SCHEMA_LIQUID_BASE_GROUPS)
                {
                    return Err(InferError::policy(
                        "bad_base_schema",
                        "bad liquid_base_groups schema_version",
                    ));
                }
                let l = v
                    .get("layer_index")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::policy("missing_layer_index", "base_groups missing layer_index")
                    })?;
                let e = v
                    .get("expert_index")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::policy(
                            "missing_expert_index",
                            "base_groups missing expert_index",
                        )
                    })?;
                if l >= nhl || e >= ne {
                    return Err(InferError::policy(
                        "moe_cell_oob",
                        format!("base_groups ({l},{e}) oob"),
                    ));
                }
                let slot = l * ne + e;
                let entry = grid[slot].as_mut().ok_or_else(|| {
                    InferError::policy(
                        "moe_missing_cell",
                        format!("missing moe_experts entry for ({l},{e})"),
                    )
                })?;
                if entry.base_loc.is_some() {
                    return Err(InferError::policy(
                        "moe_duplicate_cell",
                        format!("duplicate base_groups ({l},{e})"),
                    ));
                }
                entry.base_loc = Some(JsonlLineLoc {
                    part_idx,
                    offset: off,
                    len,
                });
                entry.base_line_sha256 = Some(sha256_bytes(line.as_bytes()));
                Ok(())
            },
        )?;

        // Index liquid_blocks line offsets and verify provenance upfront.
        stream_parted_jsonl_lines(
            &clean,
            "liquid_blocks",
            blocks_parts,
            &sums_map,
            |part_idx, off, len, line| {
                let v = strict_json_parse(line)?;
                if v.get("schema_version").and_then(|x| x.as_str()) != Some(SCHEMA_LIQUID_BLOCK) {
                    return Err(InferError::policy(
                        "bad_block_schema",
                        "bad liquid_blocks schema_version",
                    ));
                }
                if let Some(mid) = v.get("model_id").and_then(|x| x.as_str()) {
                    validate_model_origin_and_routes("liquid_blocks.model_id", mid)?;
                }
                verify_liquid_provenance_and_block_sha(&v, line)?;
                let l = v
                    .get("layer_index")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::policy("missing_layer_index", "blocks missing layer_index")
                    })?;
                let e = v
                    .get("expert_index")
                    .and_then(|x| x.as_u64())
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        InferError::policy("missing_expert_index", "blocks missing expert_index")
                    })?;
                if l >= nhl || e >= ne {
                    return Err(InferError::policy(
                        "moe_cell_oob",
                        format!("blocks ({l},{e}) oob"),
                    ));
                }
                let slot = l * ne + e;
                let entry = grid[slot].as_mut().ok_or_else(|| {
                    InferError::policy(
                        "moe_missing_cell",
                        format!("missing moe_experts entry for ({l},{e})"),
                    )
                })?;
                if entry.block_loc.is_some() {
                    return Err(InferError::policy(
                        "moe_duplicate_cell",
                        format!("duplicate blocks ({l},{e})"),
                    ));
                }
                entry.block_loc = Some(JsonlLineLoc {
                    part_idx,
                    offset: off,
                    len,
                });
                entry.block_line_sha256 = Some(sha256_bytes(line.as_bytes()));
                Ok(())
            },
        )?;

        let mut cells = Vec::with_capacity(total_cells);
        for (slot, cell_opt) in grid.into_iter().enumerate() {
            let l = slot / ne;
            let e = slot % ne;
            let cell = cell_opt.ok_or_else(|| {
                InferError::policy("moe_missing_cell", format!("missing expert cell ({l},{e})"))
            })?;
            if cell.base_loc.is_none() || cell.block_loc.is_none() {
                return Err(InferError::policy(
                    "moe_incomplete_cell",
                    format!("cell ({l},{e}) missing base_groups or liquid_blocks row"),
                ));
            }
            cells.push(cell);
        }

        let total_cache_slots = cells.len();
        Ok(Self {
            dir: clean,
            model_id,
            num_hidden_layers: nhl,
            num_experts: ne,
            base_bits: base_bits_u as u8,
            group_size,
            lora_rank,
            base_parts,
            blocks_parts,
            expert_cache_mb,
            max_lru_bytes,
            expert_prefetch_k,
            cells,
            verified_cache: RwLock::new(vec![None; total_cache_slots]),
            mmap_lru: Mutex::new(ExpertMmapLru::new(max_lru_bytes)),
            prefetch_table: Mutex::new(ExpertPrefetchTable::new(nhl, ne, expert_prefetch_k > 0)),
            cache_epoch: AtomicU64::new(1),
        })
    }

    pub fn expert_prefetch_k(&self) -> usize {
        self.expert_prefetch_k
    }

    /// Deterministically updates the `(L-1 -> L)` expert co-occurrence counter table and,
    /// when enabled with resident LRU-cached mappings, issues non-blocking `madvise(MADV_WILLNEED)`
    /// hints for top-`K` predicted layer `L+1` experts without altering LRU order, budget, or logits.
    pub fn record_and_prefetch_cascade(
        &self,
        layer_idx: usize,
        prev_layer_experts: Option<&[usize]>,
        curr_layer_experts: &[usize],
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<()> {
        if self.expert_prefetch_k == 0 {
            return Ok(());
        }
        let preds = {
            let mut table = self.prefetch_table.lock().map_err(|_| {
                InferError::policy(
                    "moe_prefetch_lock_poisoned",
                    "expert prefetch table lock poisoned",
                )
            })?;
            if layer_idx > 0 {
                if let Some(prev) = prev_layer_experts {
                    table.record_transition(layer_idx - 1, prev, curr_layer_experts);
                }
            }
            if layer_idx + 1 < self.num_hidden_layers {
                table.predict_next(layer_idx, curr_layer_experts, self.expert_prefetch_k)
            } else {
                Vec::new()
            }
        };
        if preds.is_empty() || self.max_lru_bytes == 0 || layer_idx + 1 >= self.num_hidden_layers {
            return Ok(());
        }
        let next_layer = layer_idx + 1;
        let coarse_now = crate::mmap::current_coarse_realtime();
        let mut to_evict: Vec<usize> = Vec::new();
        {
            let v_guard = self.verified_cache.read().map_err(|_| {
                InferError::policy(
                    "moe_cache_lock_poisoned",
                    "expert verified cache lock poisoned",
                )
            })?;
            let lru = self.mmap_lru.lock().map_err(|_| {
                InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
            })?;
            for dst_expert in preds {
                if dst_expert >= self.num_experts {
                    continue;
                }
                let dst_slot = next_layer * self.num_experts + dst_expert;
                let Some(verified) = v_guard.get(dst_slot).and_then(|e| e.as_ref()) else {
                    continue;
                };
                let Some(mmap) = lru.peek_mmap(dst_slot) else {
                    continue;
                };
                if verified.fingerprint != mmap.stat_fingerprint() {
                    to_evict.push(dst_slot);
                    continue;
                }
                let pack_path = self.dir.join(&self.cells[dst_slot].pack_rel);
                let Ok(disk_fp) = crate::mmap::stat_regular_nofollow(&pack_path) else {
                    to_evict.push(dst_slot);
                    continue;
                };
                if disk_fp != verified.fingerprint {
                    to_evict.push(dst_slot);
                    continue;
                }
                let coarse_ok = matches!(
                    coarse_now,
                    Some(coarse) if (disk_fp.ctime_sec, disk_fp.ctime_nsec) < coarse
                );
                if !coarse_ok {
                    continue;
                }
                if mmap.advise_willneed() {
                    telemetry.prefetch_hints_issued += 1;
                }
            }
        }
        for bad_slot in to_evict {
            self.evict_slot_and_bump_epoch(bad_slot)?;
        }
        Ok(())
    }

    pub fn cache_epoch(&self) -> u64 {
        self.cache_epoch.load(Ordering::Acquire)
    }

    pub fn expert_cache_mb(&self) -> usize {
        self.expert_cache_mb
    }

    pub fn expert_cache_max_bytes(&self) -> usize {
        self.max_lru_bytes
    }

    pub fn mmap_lru_count(&self) -> Result<usize> {
        let guard = self.mmap_lru.lock().map_err(|_| {
            InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
        })?;
        Ok(guard.by_slot.len())
    }

    pub fn mmap_lru_bytes(&self) -> Result<usize> {
        let guard = self.mmap_lru.lock().map_err(|_| {
            InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
        })?;
        Ok(guard.cur_bytes)
    }

    /// Returns the number of expert slots currently holding a verified cache entry.
    pub fn verified_cache_populated_count(&self) -> Result<usize> {
        let guard = self.verified_cache.read().map_err(|_| {
            InferError::policy(
                "moe_cache_lock_poisoned",
                "expert verified cache lock poisoned",
            )
        })?;
        Ok(guard.iter().filter(|e| e.is_some()).count())
    }

    /// Atomically evicts all entries from both the verified expert pack cache and mmap LRU,
    /// bumping the cache epoch before releasing locks.
    pub fn clear_verified_cache(&self) -> Result<()> {
        let mut guard = self.verified_cache.write().map_err(|_| {
            InferError::policy(
                "moe_cache_lock_poisoned",
                "expert verified cache lock poisoned",
            )
        })?;
        let mut lru = self.mmap_lru.lock().map_err(|_| {
            InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
        })?;
        for slot in guard.iter_mut() {
            *slot = None;
        }
        lru.clear();
        self.cache_epoch.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn evict_slot_and_bump_epoch(&self, slot: usize) -> Result<()> {
        let mut guard = self.verified_cache.write().map_err(|_| {
            InferError::policy(
                "moe_cache_lock_poisoned",
                "expert verified cache lock poisoned",
            )
        })?;
        let mut lru = self.mmap_lru.lock().map_err(|_| {
            InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
        })?;
        if let Some(entry) = guard.get_mut(slot) {
            *entry = None;
        }
        lru.evict_slot(slot);
        self.cache_epoch.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn invalidate_on_integrity_failure(&self, slot: usize) -> Result<()> {
        if self.max_lru_bytes > 0 {
            self.clear_verified_cache()
        } else {
            self.evict_slot_and_bump_epoch(slot)
        }
    }

    fn commit_verified_and_lru(
        &self,
        slot: usize,
        entry_opt: Option<VerifiedExpertCacheEntry>,
        lru_mmap: Option<Arc<MmapFile>>,
    ) -> Result<usize> {
        let mut guard = self.verified_cache.write().map_err(|_| {
            InferError::policy(
                "moe_cache_lock_poisoned",
                "expert verified cache lock poisoned",
            )
        })?;
        let mut lru = self.mmap_lru.lock().map_err(|_| {
            InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
        })?;
        if let Some(cache_entry) = entry_opt {
            guard[slot] = Some(cache_entry);
        }
        if self.max_lru_bytes > 0 {
            if let Some(mmap) = lru_mmap {
                // Decoupled Hot-Mmap LRU: byte-budget capacity eviction drops ONLY the victim's
                // mmap handle, preserving verified_cache[victim] and Prefix KV cache_epoch.
                let (live, _evicted_victims) = lru.insert_or_bypass(slot, mmap);
                return Ok(live);
            }
        }
        Ok(1)
    }

    /// Re-validates all `(layer_idx, expert_idx)` dependencies of a cached prefix KV snapshot
    /// via `stat_regular_nofollow` + `CLOCK_REALTIME_COARSE` safety before prefix reuse.
    /// Returns `Ok(true)` if all dependencies still match cleanly; `Ok(false)` (after evicting
    /// caches & bumping epoch) if any dependency changed or failed stat.
    pub fn verify_prefix_dependencies(
        &self,
        deps: &BTreeMap<(usize, usize), FileStatFingerprint>,
    ) -> Result<bool> {
        let coarse_now = crate::mmap::current_coarse_realtime();
        let v_guard = self.verified_cache.read().map_err(|_| {
            InferError::policy(
                "moe_cache_lock_poisoned",
                "expert verified cache lock poisoned",
            )
        })?;
        for (&(layer_idx, expert_idx), &exp_fp) in deps {
            if layer_idx >= self.num_hidden_layers || expert_idx >= self.num_experts {
                drop(v_guard);
                self.clear_verified_cache()?;
                return Ok(false);
            }
            let slot = layer_idx * self.num_experts + expert_idx;
            let verified_matches = matches!(
                v_guard.get(slot).and_then(|e| e.as_ref()),
                Some(cached) if cached.fingerprint == exp_fp
            );
            if !verified_matches {
                drop(v_guard);
                self.clear_verified_cache()?;
                return Ok(false);
            }
            let pack_path = self.dir.join(&self.cells[slot].pack_rel);
            let Ok(disk_fp) = crate::mmap::stat_regular_nofollow(&pack_path) else {
                drop(v_guard);
                self.clear_verified_cache()?;
                return Ok(false);
            };
            let coarse_ok = matches!(
                coarse_now,
                Some(coarse) if (disk_fp.ctime_sec, disk_fp.ctime_nsec) < coarse
            );
            if disk_fp != exp_fp || !coarse_ok {
                drop(v_guard);
                self.clear_verified_cache()?;
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn verify_and_parse_cold_slot(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        pack_path: &Path,
        mmap: &MmapFile,
        fp: FileStatFingerprint,
    ) -> Result<(Arc<LiquidLayerSpec>, bool)> {
        let slot = layer_idx * self.num_experts + expert_idx;
        let entry = &self.cells[slot];
        let base_loc = entry.base_loc.expect("validated at open");
        let block_loc = entry.block_loc.expect("validated at open");
        if mmap.len() != entry.pack_bytes {
            return Err(InferError::policy(
                "moe_pack_len_mismatch",
                format!(
                    "{}: len {} != {}",
                    entry.pack_rel,
                    mmap.len(),
                    entry.pack_bytes
                ),
            ));
        }

        // Same-jiffy ctime barrier BEFORE hashing: Linux ext4/tmpfs stamps inode ctime from
        // CLOCK_REALTIME_COARSE (~4ms tick). Wait until coarse clock strictly exceeds fp.ctime
        // and re-stat BEFORE hashing the mmap stream, so any concurrent overwrite during settle
        // either triggers mmap_stat_race or mutates pages checked by sha256_bytes below.
        let ctime_tup = (fp.ctime_sec, fp.ctime_nsec);
        let cache_safe = match crate::mmap::current_coarse_realtime() {
            Some(coarse) if ctime_tup < coarse => true,
            Some(coarse) if ctime_tup == coarse => {
                let mut advanced = false;
                for _ in 0..16 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    match crate::mmap::current_coarse_realtime() {
                        Some(now) if ctime_tup < now => {
                            advanced = true;
                            break;
                        }
                        Some(_) => {}
                        None => break,
                    }
                }
                if advanced {
                    match crate::mmap::stat_regular_nofollow(pack_path) {
                        Ok(re_fp) if re_fp == fp => true,
                        _ => {
                            self.evict_slot_and_bump_epoch(slot)?;
                            return Err(InferError::policy(
                                "mmap_stat_race",
                                format!("{}: file changed during ctime settle", entry.pack_rel),
                            ));
                        }
                    }
                } else {
                    false
                }
            }
            _ => false,
        };

        if sha256_bytes(mmap.as_slice()) != entry.pack_sha256 {
            return Err(InferError::policy(
                "moe_pack_sha_mismatch",
                format!("{}: SHA-256 mismatch on mmap stream", entry.pack_rel),
            ));
        }

        let base_line_bytes = read_exact_at_nofollow(
            &self
                .dir
                .join(jsonl_part_relpath("liquid_base_groups", base_loc.part_idx)),
            base_loc.offset,
            base_loc.len,
        )?;
        let block_line_bytes = read_exact_at_nofollow(
            &self
                .dir
                .join(jsonl_part_relpath("liquid_blocks", block_loc.part_idx)),
            block_loc.offset,
            block_loc.len,
        )?;

        let want_base_line_sha = entry.base_line_sha256.as_deref().ok_or_else(|| {
            InferError::policy(
                "moe_missing_base_line_sha",
                "missing pinned base_line_sha256",
            )
        })?;
        if sha256_bytes(&base_line_bytes) != want_base_line_sha {
            return Err(InferError::policy(
                "base_line_sha256_mismatch",
                format!(
                    "cell ({layer_idx},{expert_idx}): liquid_base_groups row modified after open"
                ),
            ));
        }
        let want_block_line_sha = entry.block_line_sha256.as_deref().ok_or_else(|| {
            InferError::policy(
                "moe_missing_block_line_sha",
                "missing pinned block_line_sha256",
            )
        })?;
        if sha256_bytes(&block_line_bytes) != want_block_line_sha {
            return Err(InferError::policy(
                "block_line_sha256_mismatch",
                format!("cell ({layer_idx},{expert_idx}): liquid_blocks row modified after open"),
            ));
        }

        let base_line = std::str::from_utf8(&base_line_bytes)
            .map_err(|_| InferError::policy("base_utf8", "non-UTF8 base row"))?;
        let block_line = std::str::from_utf8(&block_line_bytes)
            .map_err(|_| InferError::policy("block_utf8", "non-UTF8 block row"))?;

        let bg = strict_json_parse(base_line)?;
        let bl = strict_json_parse(block_line)?;
        verify_liquid_provenance_and_block_sha(&bl, block_line)?;
        let bsha = bl
            .get("block_sha256")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if bsha != entry.block_sha256 {
            return Err(InferError::policy(
                "moe_block_sha_mismatch",
                format!("cell ({layer_idx},{expert_idx}): block_sha256 mismatch"),
            ));
        }

        let dims = bl
            .get("dims")
            .ok_or_else(|| InferError::policy("missing_dims", "missing dims"))?;
        let p_off = dims
            .get("pack_offset")
            .and_then(|x| x.as_u64())
            .unwrap_or(usize::MAX as u64) as usize;
        let p_bytes = dims.get("pack_bytes").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        if p_off != entry.blocks_offset || p_bytes != entry.blocks_bytes {
            return Err(InferError::policy(
                "moe_pack_span_mismatch",
                format!(
                    "cell ({layer_idx},{expert_idx}): blocks span {p_off}+{p_bytes} != expected"
                ),
            ));
        }
        let base_slice = mmap.slice(0, entry.base_bytes)?;
        let blocks_slice = mmap.slice(entry.base_bytes, entry.blocks_bytes)?;
        let want_pay_sha = bl
            .get("payload_sha256")
            .and_then(|x| x.as_str())
            .ok_or_else(|| {
                InferError::policy("missing_payload_sha256", "missing payload_sha256")
            })?;
        if sha256_bytes(blocks_slice) != want_pay_sha {
            return Err(InferError::policy(
                "moe_payload_sha_mismatch",
                format!("cell ({layer_idx},{expert_idx}): blocks payload_sha256 mismatch"),
            ));
        }

        let spec = Arc::new(LiquidLayerSpec {
            gate_proj: parse_proj_spec_rebased(
                &bg,
                &bl,
                "gate_proj",
                "gate",
                entry.moe_inter,
                entry.hidden,
                entry.base_offset,
                base_slice,
                entry.blocks_offset,
                blocks_slice,
            )?,
            up_proj: parse_proj_spec_rebased(
                &bg,
                &bl,
                "up_proj",
                "up",
                entry.moe_inter,
                entry.hidden,
                entry.base_offset,
                base_slice,
                entry.blocks_offset,
                blocks_slice,
            )?,
            down_proj: parse_proj_spec_rebased(
                &bg,
                &bl,
                "down_proj",
                "down",
                entry.hidden,
                entry.moe_inter,
                entry.base_offset,
                base_slice,
                entry.blocks_offset,
                blocks_slice,
            )?,
        });
        Ok((spec, cache_safe))
    }

    pub(crate) fn load_verified_expert_pack(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<(Arc<MmapFile>, usize, usize, Arc<LiquidLayerSpec>)> {
        if layer_idx >= self.num_hidden_layers || expert_idx >= self.num_experts {
            return Err(InferError::new(
                "expert_idx_oob",
                format!("expert ({layer_idx},{expert_idx}) out of bounds"),
            ));
        }
        let slot = layer_idx * self.num_experts + expert_idx;
        let entry = &self.cells[slot];
        let base_loc = entry.base_loc.expect("validated at open");
        let block_loc = entry.block_loc.expect("validated at open");
        if base_loc.part_idx >= self.base_parts || block_loc.part_idx >= self.blocks_parts {
            return Err(InferError::policy(
                "moe_part_oob",
                "expert JSONL part index out of bounds",
            ));
        }

        let pack_path = self.dir.join(&entry.pack_rel);

        if self.max_lru_bytes > 0 {
            let lru_candidate = {
                let mut lru = self.mmap_lru.lock().map_err(|_| {
                    InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
                })?;
                lru.get_and_touch(slot)
            };
            if let Some((lru_mmap, lru_live)) = lru_candidate {
                let disk_fp = match crate::mmap::stat_regular_nofollow(&pack_path) {
                    Ok(fp) => fp,
                    Err(err) => {
                        self.invalidate_on_integrity_failure(slot)?;
                        return Err(err);
                    }
                };
                let coarse_ok = matches!(
                    crate::mmap::current_coarse_realtime(),
                    Some(coarse) if (disk_fp.ctime_sec, disk_fp.ctime_nsec) < coarse
                );
                let cached_spec = if coarse_ok
                    && disk_fp == lru_mmap.stat_fingerprint()
                    && lru_mmap.len() == entry.pack_bytes
                {
                    let guard = self.verified_cache.read().map_err(|_| {
                        InferError::policy(
                            "moe_cache_lock_poisoned",
                            "expert verified cache lock poisoned",
                        )
                    })?;
                    match guard.get(slot).and_then(|e| e.as_ref()) {
                        Some(cached)
                            if cached.fingerprint == disk_fp
                                && cached.base_bytes == entry.base_bytes
                                && cached.blocks_bytes == entry.blocks_bytes
                                && cached.base_bytes.checked_add(cached.blocks_bytes)
                                    == Some(lru_mmap.len()) =>
                        {
                            Some((
                                cached.base_bytes,
                                cached.blocks_bytes,
                                Arc::clone(&cached.spec),
                            ))
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some((base_bytes, blocks_bytes, spec)) = cached_spec {
                    let _ = lru_mmap.slice(0, base_bytes)?;
                    let _ = lru_mmap.slice(base_bytes, blocks_bytes)?;
                    telemetry.opened_pack_paths.push(entry.pack_rel.clone());
                    telemetry.unique_packs_opened.insert(entry.pack_rel.clone());
                    telemetry.peak_live_expert_mmaps =
                        telemetry.peak_live_expert_mmaps.max(lru_live);
                    telemetry.verified_cache_hits += 1;
                    telemetry.expert_mmap_lru_hits += 1;
                    telemetry
                        .selected_pack_fingerprints
                        .push((layer_idx, expert_idx, disk_fp));
                    return Ok((lru_mmap, base_bytes, blocks_bytes, spec));
                }
                // Any fingerprint mismatch, clock/jiffy ambiguity, or verified-cache mismatch:
                // invalidate cleanly before full SHA-256 verification.
                self.invalidate_on_integrity_failure(slot)?;
            }
        }

        let mmap = Arc::new(match MmapFile::open_readonly(&pack_path) {
            Ok(m) => m,
            Err(err) => {
                self.invalidate_on_integrity_failure(slot)?;
                return Err(err);
            }
        });
        if self.max_lru_bytes > 0 {
            telemetry.expert_mmap_lru_misses += 1;
        }
        let fp = mmap.stat_fingerprint();
        telemetry.opened_pack_paths.push(entry.pack_rel.clone());
        telemetry.unique_packs_opened.insert(entry.pack_rel.clone());
        let pre_live = if self.max_lru_bytes > 0 {
            let lru = self.mmap_lru.lock().map_err(|_| {
                InferError::policy("moe_cache_lock_poisoned", "expert mmap LRU lock poisoned")
            })?;
            lru.live_count_with_candidate(slot)
        } else {
            1
        };
        telemetry.peak_live_expert_mmaps = telemetry.peak_live_expert_mmaps.max(pre_live);

        let (cache_hit, had_stale) = {
            let guard = self.verified_cache.read().map_err(|_| {
                InferError::policy(
                    "moe_cache_lock_poisoned",
                    "expert verified cache lock poisoned",
                )
            })?;
            match guard.get(slot).and_then(|e| e.as_ref()) {
                Some(cached)
                    if cached.fingerprint == fp
                        && cached.base_bytes == entry.base_bytes
                        && cached.blocks_bytes == entry.blocks_bytes
                        && mmap.len() == entry.pack_bytes
                        && cached.base_bytes.checked_add(cached.blocks_bytes)
                            == Some(mmap.len()) =>
                {
                    (
                        Some((
                            cached.base_bytes,
                            cached.blocks_bytes,
                            Arc::clone(&cached.spec),
                        )),
                        false,
                    )
                }
                Some(_) => (None, true),
                None => (None, false),
            }
        };
        if let Some((base_bytes, blocks_bytes, spec)) = cache_hit {
            let _ = mmap.slice(0, base_bytes)?;
            let _ = mmap.slice(base_bytes, blocks_bytes)?;
            if self.max_lru_bytes > 0 {
                let coarse_ok = matches!(
                    crate::mmap::current_coarse_realtime(),
                    Some(coarse) if (fp.ctime_sec, fp.ctime_nsec) < coarse
                );
                if coarse_ok {
                    let live = self.commit_verified_and_lru(slot, None, Some(Arc::clone(&mmap)))?;
                    telemetry.peak_live_expert_mmaps = telemetry.peak_live_expert_mmaps.max(live);
                }
            }
            telemetry.verified_cache_hits += 1;
            telemetry
                .selected_pack_fingerprints
                .push((layer_idx, expert_idx, fp));
            return Ok((mmap, base_bytes, blocks_bytes, spec));
        }
        if had_stale {
            self.invalidate_on_integrity_failure(slot)?;
        }
        telemetry.verified_cache_misses += 1;

        let (spec, cache_safe) =
            match self.verify_and_parse_cold_slot(layer_idx, expert_idx, &pack_path, &mmap, fp) {
                Ok(v) => v,
                Err(err) => {
                    self.invalidate_on_integrity_failure(slot)?;
                    return Err(err);
                }
            };

        if cache_safe {
            match crate::mmap::stat_regular_nofollow(&pack_path) {
                Ok(re_fp) if re_fp == fp => {}
                _ => {
                    self.invalidate_on_integrity_failure(slot)?;
                    return Err(InferError::policy(
                        "mmap_stat_race",
                        format!("{}: file changed before cache commit", entry.pack_rel),
                    ));
                }
            }
            let live = self.commit_verified_and_lru(
                slot,
                Some(VerifiedExpertCacheEntry {
                    fingerprint: fp,
                    base_bytes: entry.base_bytes,
                    blocks_bytes: entry.blocks_bytes,
                    spec: Arc::clone(&spec),
                }),
                if self.max_lru_bytes > 0 {
                    Some(Arc::clone(&mmap))
                } else {
                    None
                },
            )?;
            if self.max_lru_bytes > 0 {
                telemetry.peak_live_expert_mmaps = telemetry.peak_live_expert_mmaps.max(live);
            }
        } else {
            self.evict_slot_and_bump_epoch(slot)?;
        }
        telemetry
            .selected_pack_fingerprints
            .push((layer_idx, expert_idx, fp));
        Ok((mmap, entry.base_bytes, entry.blocks_bytes, spec))
    }

    /// Streams ONLY the requested `(layer_idx, expert_idx)` pack via `mmap`, verifies its SHA-256 &
    /// matrix payloads, runs its liquid MLP, and drops the mapping immediately when `expert_cache_mb == 0`.
    pub fn compute_expert_mlp(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        x: &[f32],
        act: HiddenActivation,
        threads: usize,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<Vec<f32>> {
        self.compute_expert_mlp_with_pool(layer_idx, expert_idx, x, act, None, threads, telemetry)
    }

    /// Runs verified expert MLP reusing a persistent `WorkerPool` when provided.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_expert_mlp_with_pool(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        x: &[f32],
        act: HiddenActivation,
        pool: Option<&crate::WorkerPool>,
        threads: usize,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<Vec<f32>> {
        let (mmap, base_bytes, blocks_bytes, spec) =
            self.load_verified_expert_pack(layer_idx, expert_idx, telemetry)?;
        let base_slice = mmap.slice(0, base_bytes)?;
        let blocks_slice = mmap.slice(base_bytes, blocks_bytes)?;
        run_liquid_mlp_from_slices_with_pool(&spec, base_slice, blocks_slice, x, act, pool, threads)
    }

    /// Loads & verifies `(layer_idx, expert_idx)` ONCE and runs its liquid MLP across a batch of tokens.
    /// Returns `(batch_outputs, verified_stat_fingerprint)` so every token records its pack dependency.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_expert_group_mlp_with_pool(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        xs: &[&[f32]],
        act: HiddenActivation,
        pool: Option<&crate::WorkerPool>,
        threads: usize,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<(Vec<Vec<f32>>, crate::mmap::FileStatFingerprint)> {
        let (mmap, base_bytes, blocks_bytes, spec) =
            self.load_verified_expert_pack(layer_idx, expert_idx, telemetry)?;
        let fp = mmap.stat_fingerprint();
        let base_slice = mmap.slice(0, base_bytes)?;
        let blocks_slice = mmap.slice(base_bytes, blocks_bytes)?;
        let outs = run_liquid_mlp_batch_from_slices_with_pool(
            &spec,
            base_slice,
            blocks_slice,
            xs,
            act,
            pool,
            threads,
        )?;
        Ok((outs, fp))
    }

    /// Loads & dequantizes ONE expert to naive row-major `f32` matrices for independent reference parity checks.
    pub fn dequantize_expert_f32(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<ExpertF32Weights> {
        let (mmap, base_bytes, blocks_bytes, spec) =
            self.load_verified_expert_pack(layer_idx, expert_idx, telemetry)?;
        let base_slice = mmap.slice(0, base_bytes)?;
        let blocks_slice = mmap.slice(base_bytes, blocks_bytes)?;
        let g = dequantize_proj_from_slices(&spec.gate_proj, base_slice, blocks_slice)?;
        let u = dequantize_proj_from_slices(&spec.up_proj, base_slice, blocks_slice)?;
        let d = dequantize_proj_from_slices(&spec.down_proj, base_slice, blocks_slice)?;
        Ok((g, u, d, spec.gate_proj.rows, spec.gate_proj.cols))
    }
}

#[cfg(test)]
mod tests {
    use super::ExpertMmapLru;
    use crate::mmap::MmapFile;
    use std::fs;
    use std::sync::Arc;

    #[test]
    fn unit_expert_mmap_lru_strict_byte_budget_and_oversized_bypass() {
        let dir = std::env::temp_dir().join(format!("augur_lru_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let make_mmap = |name: &str, size: usize| -> Arc<MmapFile> {
            let p = dir.join(name);
            fs::write(&p, vec![0x11u8; size]).unwrap();
            Arc::new(MmapFile::open_readonly(&p).unwrap())
        };

        let mut lru = ExpertMmapLru::new(100);
        let (live0, ev0) = lru.insert_or_bypass(0, make_mmap("p0.bin", 60));
        assert_eq!(live0, 1);
        assert!(ev0.is_empty());
        assert_eq!(lru.cur_bytes, 60);

        // Touch slot 0 before inserting slot 1 (total 120 > 100 -> evicts slot 0 cleanly)
        let _ = lru.get_and_touch(0);
        let (live1, ev1) = lru.insert_or_bypass(1, make_mmap("p1.bin", 60));
        assert_eq!(live1, 1);
        assert_eq!(ev1, vec![0]);
        assert!(lru.cur_bytes <= 100);
        assert!(lru.by_slot.contains_key(&1));
        assert!(!lru.by_slot.contains_key(&0));

        // Insert 30-byte pack: total 90 <= 100 (both slot 1 & slot 2 retained)
        let (live2, ev2) = lru.insert_or_bypass(2, make_mmap("p2.bin", 30));
        assert_eq!(live2, 2);
        assert!(ev2.is_empty());
        assert_eq!(lru.cur_bytes, 90);

        // Single pack larger than budget (150 > 100): works transiently without exceeding budget permanently
        let (live_big, ev_big) = lru.insert_or_bypass(3, make_mmap("big.bin", 150));
        assert_eq!(live_big, 3);
        assert!(ev_big.is_empty());
        assert_eq!(lru.cur_bytes, 90);
        assert!(!lru.by_slot.contains_key(&3));

        // Verify MoeBundle::commit_verified_and_lru preserves victim verified_cache and cache_epoch on capacity eviction
        let dummy_proj = super::LiquidProjSpec {
            rows: 1,
            cols: 1,
            group_size: 64,
            base_bits: 4,
            n_groups: 1,
            packed_offset: 0,
            packed_bytes: 0,
            scales_offset: 0,
            scales_bytes: 0,
            tmac_row_scales: vec![0.0],
            tmac_pack_offset: 0,
            tmac_pack_bytes: 0,
            lora_rank: 0,
            lora_a_scale: 0.0,
            lora_b_scale: 0.0,
            lora_a_offset: 0,
            lora_a_bytes: 0,
            lora_b_offset: 0,
            lora_b_bytes: 0,
        };
        let dummy_spec = Arc::new(super::LiquidLayerSpec {
            gate_proj: dummy_proj.clone(),
            up_proj: dummy_proj.clone(),
            down_proj: dummy_proj,
        });
        let bundle = super::MoeBundle {
            dir: dir.clone(),
            model_id: "google/gemma-4-26B-A4B-it".to_string(),
            num_hidden_layers: 1,
            num_experts: 2,
            base_bits: 4,
            group_size: 64,
            lora_rank: 0,
            base_parts: 1,
            blocks_parts: 1,
            expert_cache_mb: 1,
            max_lru_bytes: 100,
            expert_prefetch_k: 0,
            cells: Vec::new(),
            verified_cache: std::sync::RwLock::new(vec![None; 2]),
            mmap_lru: std::sync::Mutex::new(ExpertMmapLru::new(100)),
            prefetch_table: std::sync::Mutex::new(super::ExpertPrefetchTable::new(1, 2, false)),
            cache_epoch: std::sync::atomic::AtomicU64::new(1),
        };
        let m0 = make_mmap("b0.bin", 60);
        let m1 = make_mmap("b1.bin", 60);
        let e0 = super::VerifiedExpertCacheEntry {
            fingerprint: m0.stat_fingerprint(),
            base_bytes: 0,
            blocks_bytes: 60,
            spec: Arc::clone(&dummy_spec),
        };
        let e1 = super::VerifiedExpertCacheEntry {
            fingerprint: m1.stat_fingerprint(),
            base_bytes: 0,
            blocks_bytes: 60,
            spec: dummy_spec,
        };
        let ep0 = bundle.cache_epoch();
        bundle
            .commit_verified_and_lru(0, Some(e0), Some(m0))
            .unwrap();
        assert_eq!(bundle.cache_epoch(), ep0);
        assert_eq!(bundle.verified_cache_populated_count().unwrap(), 1);
        bundle
            .commit_verified_and_lru(1, Some(e1), Some(m1))
            .unwrap();
        assert_eq!(
            bundle.cache_epoch(),
            ep0,
            "decoupled capacity LRU eviction must NOT bump cache_epoch"
        );
        assert_eq!(bundle.mmap_lru_count().unwrap(), 1);
        assert_eq!(
            bundle.verified_cache_populated_count().unwrap(),
            2,
            "decoupled capacity LRU eviction must preserve verified_cache[victim]"
        );
        // Tamper / integrity failure must STILL wipe ALL caches and bump cache_epoch
        bundle.invalidate_on_integrity_failure(1).unwrap();
        assert!(
            bundle.cache_epoch() > ep0,
            "integrity failure must bump cache_epoch"
        );
        assert_eq!(bundle.mmap_lru_count().unwrap(), 0);
        assert_eq!(bundle.verified_cache_populated_count().unwrap(), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unit_liquid_simd_avx512_avx2_scalar_parity_all_kernels() {
        for &n in &[256usize, 2816usize, 4096usize] {
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.23).sin() * 0.75).collect();
            let q4_bytes: Vec<u8> = (0..n.div_ceil(2))
                .map(|i| (((i * 7 + 3) & 0x0f) | (((i * 11 + 5) & 0x0f) << 4)) as u8)
                .collect();
            let q2_bytes: Vec<u8> = (0..n.div_ceil(4))
                .map(|i| {
                    let c0 = (i * 3) & 0x03;
                    let c1 = (i * 3 + 1) & 0x03;
                    let c2 = (i * 3 + 2) & 0x03;
                    let c3 = (i * 3 + 3) & 0x03;
                    (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)) as u8
                })
                .collect();
            let tmac_bytes: Vec<u8> = (0..n.div_ceil(4))
                .map(|i| {
                    let c0 = (i * 5) % 3;
                    let c1 = (i * 5 + 1) % 3;
                    let c2 = (i * 5 + 2) % 3;
                    let c3 = (i * 5 + 1) % 3;
                    (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)) as u8
                })
                .collect();
            let i8_bytes: Vec<u8> = (0..n)
                .map(|i| ((i as i32 * 13 % 251) - 125) as i8 as u8)
                .collect();

            let s_q4 = super::dot_q4_group_scalar(&q4_bytes, &x, 0, n);
            let s_q2 = super::dot_q2_group_scalar(&q2_bytes, &x, 0, n);
            let s_tm = super::dot_tmac_row_scalar(&tmac_bytes, &x).unwrap();
            let s_i8 = super::dot_i8_f32_scalar(&i8_bytes, &x);
            assert!(
                s_q4.is_finite() && s_q2.is_finite() && s_tm.is_finite() && s_i8.is_finite(),
                "scalar references must remain finite at width={n}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if let Some(v) = super::dot_q4_group_avx2_checked(&q4_bytes, &x, 0, n) {
                    assert!(
                        (s_q4 - v).abs() <= 1e-5,
                        "q4 avx2 diff width={n}: {s_q4} vs {v}"
                    );
                }
                if let Some(v) = super::dot_q4_group_avx512_checked(&q4_bytes, &x, 0, n) {
                    assert!(
                        (s_q4 - v).abs() <= 1e-5,
                        "q4 avx512 diff width={n}: {s_q4} vs {v}"
                    );
                }
                if let Some(v) = super::dot_q2_group_avx2_checked(&q2_bytes, &x, 0, n) {
                    assert!(
                        (s_q2 - v).abs() <= 1e-5,
                        "q2 avx2 diff width={n}: {s_q2} vs {v}"
                    );
                }
                if let Some(v) = super::dot_q2_group_avx512_checked(&q2_bytes, &x, 0, n) {
                    assert!(
                        (s_q2 - v).abs() <= 1e-5,
                        "q2 avx512 diff width={n}: {s_q2} vs {v}"
                    );
                }
                if let Some(res) = super::dot_tmac_row_avx2_checked(&tmac_bytes, &x) {
                    let v = res.unwrap();
                    assert!(
                        (s_tm - v).abs() <= 1e-5,
                        "tmac avx2 diff width={n}: {s_tm} vs {v}"
                    );
                }
                if let Some(res) = super::dot_tmac_row_avx512_checked(&tmac_bytes, &x) {
                    let v = res.unwrap();
                    assert!(
                        (s_tm - v).abs() <= 1e-5,
                        "tmac avx512 diff width={n}: {s_tm} vs {v}"
                    );
                }
                if let Some(v) = super::dot_i8_f32_avx2_checked(&i8_bytes, &x) {
                    assert!(
                        (s_i8 - v).abs() <= 1e-5,
                        "i8 avx2 diff width={n}: {s_i8} vs {v}"
                    );
                }
                if let Some(v) = super::dot_i8_f32_avx512_checked(&i8_bytes, &x) {
                    assert!(
                        (s_i8 - v).abs() <= 1e-5,
                        "i8 avx512 diff width={n}: {s_i8} vs {v}"
                    );
                }
            }
            // Reserved trit 3 must still fail closed on all backends
            let mut bad_tmac = tmac_bytes.clone();
            bad_tmac[0] |= 0x03;
            assert_eq!(
                super::dot_tmac_row_scalar(&bad_tmac, &x).unwrap_err().code,
                "invalid_quant_code"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(res) = super::dot_tmac_row_avx2_checked(&bad_tmac, &x) {
                    assert_eq!(res.unwrap_err().code, "invalid_quant_code");
                }
                if let Some(res) = super::dot_tmac_row_avx512_checked(&bad_tmac, &x) {
                    assert_eq!(res.unwrap_err().code, "invalid_quant_code");
                }
            }
        }
    }

    #[test]
    fn unit_expert_prefetch_cooccur_table_deterministic_bounded() {
        let mut disabled = super::ExpertPrefetchTable::new(4, 32, false);
        disabled.record_transition(0, &[1], &[2, 3]);
        assert!(disabled.predict_next(0, &[1], 4).is_empty());

        let mut table = super::ExpertPrefetchTable::new(4, 32, true);
        table.record_transition(0, &[1, 2], &[5, 7]);
        table.record_transition(0, &[1], &[7]);
        // Expert 7 appeared twice (count=2), expert 5 once (count=1)
        assert_eq!(table.predict_next(0, &[1], 1), vec![7]);
        assert_eq!(table.predict_next(0, &[1], 2), vec![7, 5]);
        assert_eq!(table.predict_next(0, &[1], 0), Vec::<usize>::new());

        // Tie break deterministically ascending by expert index when counts are equal
        let mut tie_table = super::ExpertPrefetchTable::new(2, 8, true);
        tie_table.record_transition(0, &[0], &[6, 2, 4]);
        assert_eq!(tie_table.predict_next(0, &[0], 3), vec![2, 4, 6]);

        // Bounded capacity <= PREFETCH_COOCCUR_SLOTS even when distinct dst experts > 16
        for dst in 0..24 {
            table.record_transition(1, &[0], &[dst]);
        }
        assert!(table.cells[table.num_experts].len <= super::PREFETCH_COOCCUR_SLOTS);
        assert!(table.predict_next(1, &[0], 4).len() <= 4);
    }

    #[test]
    fn unit_quant_i8_x_i4_vnni_and_scalar_parity_all_widths() {
        let _backend = super::active_quant_i8_dot_backend();
        for &n in &[1usize, 15, 16, 31, 32, 33, 63, 64, 65, 129, 256, 2816, 4096] {
            let x_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.27).sin() * 0.8).collect();
            let (mut x_i8, x_scale) = super::quantize_activations_sym_i8(&x_f32);
            if n >= 64 {
                x_i8[0] = -128;
                x_i8[63] = 127;
            }
            let packed: Vec<u8> = (0..n.div_ceil(2))
                .map(|i| (((i * 7 + 3) % 16) as u8) | ((((i * 11 + 5) % 16) as u8) << 4))
                .collect();
            for &c_start in &[0usize, 1, 7] {
                if c_start >= n {
                    continue;
                }
                let s_ref = super::dot_q4_i8_group_scalar(&packed, &x_i8, c_start, n);
                let s_disp = super::dot_q4_i8_group(&packed, &x_i8, c_start, n);
                assert_eq!(s_ref, s_disp, "dispatch mismatch width={n} start={c_start}");
                #[cfg(target_arch = "x86_64")]
                {
                    if let Some(v) =
                        super::dot_q4_i8_group_avx512vnni_checked(&packed, &x_i8, c_start, n)
                    {
                        assert_eq!(s_ref, v, "avx512vnni mismatch width={n} start={c_start}");
                    }
                    if let Some(v) = super::dot_q4_i8_group_avx2_checked(&packed, &x_i8, c_start, n)
                    {
                        assert_eq!(s_ref, v, "avx2 i8 mismatch width={n} start={c_start}");
                    }
                }
                #[cfg(target_arch = "aarch64")]
                {
                    if let Some(v) = super::dot_q4_i8_group_i8mm_checked(&packed, &x_i8, c_start, n)
                    {
                        assert_eq!(s_ref, v, "aarch64 i8mm mismatch width={n} start={c_start}");
                    }
                }
            }
            if n == 256 || n == 2816 || n == 4096 {
                let rows = 16usize;
                let gs = 64usize;
                let row_bytes = n.div_ceil(2);
                let n_groups = n.div_ceil(gs);
                let mut mat = Vec::with_capacity(rows * row_bytes);
                let mut scales = Vec::with_capacity(rows * n_groups);
                for r in 0..rows {
                    for i in 0..row_bytes {
                        mat.push(((r * 13 + i * 7) % 256) as u8);
                    }
                    for g in 0..n_groups {
                        scales.push(0.01 + ((r + g) % 5) as f32 * 0.005);
                    }
                }
                let y_ref =
                    super::matvec_q4_i8_base_scalar(rows, n, gs, &mat, &scales, &x_i8, x_scale)
                        .unwrap();
                let y_t1 = super::matvec_q4_i8_base_with_pool(
                    rows, n, gs, &mat, &scales, &x_i8, x_scale, None, 1,
                )
                .unwrap();
                let pool = crate::WorkerPool::new(4);
                let y_t4 = super::matvec_q4_i8_base_with_pool(
                    rows,
                    n,
                    gs,
                    &mat,
                    &scales,
                    &x_i8,
                    x_scale,
                    Some(&pool),
                    4,
                )
                .unwrap();
                for i in 0..rows {
                    assert!(
                        (y_ref[i] - y_t1[i]).abs() <= 1e-5,
                        "matvec i8x4 parity width={n} row={i}: {} vs {}",
                        y_ref[i],
                        y_t1[i]
                    );
                    assert_eq!(
                        y_t1[i].to_bits(),
                        y_t4[i].to_bits(),
                        "matvec i8x4 thread parity width={n} row={i}"
                    );
                }
            }
        }
        // Long-group i64 accumulation regression test (2.4M & 3.0M elements must not wrap i32)
        for long_n in [2_400_000usize, 3_000_000usize] {
            let b = vec![0xee_u8; long_n / 2];
            let x = vec![127_i8; long_n];
            let expected = (long_n as i64) * 7 * 127;
            assert_eq!(super::dot_q4_i8_group_scalar(&b, &x, 0, long_n), expected);
            assert_eq!(super::dot_q4_i8_group(&b, &x, 0, long_n), expected);
            #[cfg(target_arch = "x86_64")]
            {
                if let Some(v) = super::dot_q4_i8_group_avx512vnni_checked(&b, &x, 0, long_n) {
                    assert_eq!(v, expected, "vnni long-group overflow at n={long_n}");
                }
                if let Some(v) = super::dot_q4_i8_group_avx2_checked(&b, &x, 0, long_n) {
                    assert_eq!(v, expected, "avx2 long-group overflow at n={long_n}");
                }
            }
        }
    }
}

#[test]
fn tiled_dot_parity() {
    let v: Vec<Vec<f32>> = (0..8)
        .map(|b| {
            (0..131)
                .map(|i| ((17 * i + 7 * b) % 31) as f32 * 0.0625 - 1.)
                .collect()
        })
        .collect();
    let q: Vec<_> = (0..66).map(|i| (i * 37) as u8).collect();
    let mut residual = vec![0x92u8; 33];
    let dense: Vec<_> = v[0]
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    for n in [1, 4, 7, 8, 15, 16, 29, 64, 65, 131] {
        let xs: Vec<_> = v.iter().map(|x| &x[..n]).collect();
        let bf = tile_dot::<8, BFLOAT>(&dense, &xs, 0, n).unwrap();
        let res = tile_dot::<8, RESIDUAL>(&residual, &xs, 0, n).unwrap();
        for (i, &x) in xs.iter().enumerate() {
            assert_eq!(
                (bf[i] as f32).to_bits(),
                crate::safetensors::dot_bf16_bytes(&dense[..2 * n], x).to_bits()
            );
            assert_eq!(res[i], dot_tmac_row(&residual, x).unwrap());
        }
        for start in 0..n.min(5) {
            let a = tile_dot::<8, BASE4>(&q, &xs, start, n).unwrap();
            let b = tile_dot::<8, BASE2>(&q, &xs, start, n).unwrap();
            for (i, &x) in xs.iter().enumerate() {
                assert_eq!(a[i], dot_q4_group(&q, x, start, n));
                assert_eq!(b[i], dot_q2_group(&q, x, start, n));
            }
        }
        residual[0] |= 3;
        assert!(tile_dot::<2, RESIDUAL>(&residual, &xs, 0, n).is_err());
        residual[0] = 0x92;
    }
}
