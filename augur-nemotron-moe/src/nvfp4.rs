// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Native NVFP4 (4-bit E2M1 + 16-elem block FP8 E4M3 scales + FP32 global scale)
//! with checked_mul byte-length enforcement, runtime-detected x86_64 AVX-512F / AVX2+FMA+F16C /
//! scalar f64-accumulated parity <= 1e-5, and bit-exact multi-threaded row-chunked matvec.

use crate::security::{InferError, Result};

pub const MAX_THREADS: usize = 64;
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_THREADS)
}

pub const NVFP4_BLOCK_ELEMS: usize = 16;
pub const NVFP4_PACKED_DATA_BYTES: usize = 8;
pub const NVFP4_BLOCK_BYTES: usize = 9; // 8 packed E2M1 nibble bytes + 1 FP8 E4M3 scale byte

pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4SimdTier {
    Avx512Vnni,
    Avx512F,
    Avx2FmaF16c,
    ArmI8mm,
    Scalar,
}

impl Nvfp4SimdTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Nvfp4SimdTier::Avx512Vnni => "avx512vnni",
            Nvfp4SimdTier::Avx512F => "avx512f",
            Nvfp4SimdTier::Avx2FmaF16c => "avx2+fma+f16c",
            Nvfp4SimdTier::ArmI8mm => "arm-i8mm",
            Nvfp4SimdTier::Scalar => "scalar",
        }
    }
}

pub fn detected_nvfp4_tier() -> Nvfp4SimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return Nvfp4SimdTier::Avx512Vnni;
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            return Nvfp4SimdTier::Avx512F;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return Nvfp4SimdTier::Avx2FmaF16c;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            return Nvfp4SimdTier::ArmI8mm;
        }
    }
    Nvfp4SimdTier::Scalar
}

#[inline]
pub fn fp8_e4m3_to_f32_checked(byte: u8) -> Result<f32> {
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 15 && mant == 7 {
        return Err(InferError::policy(
            "invalid_fp8_nan_scale",
            format!("reserved FP8 E4M3 NaN scale byte 0x{byte:02x}"),
        ));
    }
    Ok(fp8_e4m3_to_f32(byte))
}

#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 15 && mant == 7 {
        return 0.0; // NaN mapped to 0.0 for safe deterministic decode
    }
    if exp == 0 {
        if mant == 0 {
            return 0.0 * sign;
        }
        return sign * (2.0_f32).powi(-6) * ((mant as f32) / 8.0);
    }
    let e_unbiased = (exp as i32) - 7;
    sign * (2.0_f32).powi(e_unbiased) * (1.0 + (mant as f32) / 8.0)
}

#[inline]
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign = if val < 0.0 { 0x80_u8 } else { 0 };
    let abs_v = val.abs().clamp(2.0_f32.powi(-9), 448.0);
    let mut best_byte = 0_u8;
    let mut best_err = f32::INFINITY;
    for exp in 0_u8..=15 {
        for mant in 0_u8..=7 {
            if exp == 15 && mant == 7 {
                continue;
            }
            let cand = fp8_e4m3_to_f32(exp << 3 | mant);
            let err = (cand - abs_v).abs();
            if err < best_err {
                best_err = err;
                best_byte = (exp << 3) | mant;
            }
        }
    }
    sign | best_byte
}

#[inline]
fn quantize_e2m1(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign_bit = if val < 0.0 { 8_u8 } else { 0_u8 };
    let a = val.abs();
    let mag_code = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign_bit | mag_code
}

pub fn nvfp4_row_bytes(cols: usize) -> Result<usize> {
    if cols == 0 || !cols.is_multiple_of(NVFP4_BLOCK_ELEMS) {
        return Err(InferError::policy(
            "invalid_nvfp4_cols",
            format!("cols={cols} must be a non-zero multiple of {NVFP4_BLOCK_ELEMS}"),
        ));
    }
    let blocks = cols / NVFP4_BLOCK_ELEMS;
    blocks
        .checked_mul(NVFP4_BLOCK_BYTES)
        .ok_or_else(|| InferError::policy("nvfp4_size_overflow", "row byte length overflow"))
}

pub fn nvfp4_matrix_bytes(rows: usize, cols: usize) -> Result<usize> {
    let row_bytes = nvfp4_row_bytes(cols)?;
    rows.checked_mul(row_bytes)
        .ok_or_else(|| InferError::policy("nvfp4_size_overflow", "matrix byte length overflow"))
}

/// Quantizes an `f32` matrix `[rows, cols]` into packed NVFP4 bytes + FP32 global scale.
pub fn quantize_f32_to_nvfp4(weights: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, f32)> {
    let expected_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| InferError::policy("nvfp4_size_overflow", "weight element overflow"))?;
    if weights.len() != expected_elems {
        return Err(InferError::policy(
            "nvfp4_shape_mismatch",
            format!("weights len {} != {rows}*{cols}", weights.len()),
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(InferError::policy(
            "non_finite_weight",
            "NVFP4 weights must be finite",
        ));
    }
    let total_bytes = nvfp4_matrix_bytes(rows, cols)?;
    let max_abs = weights
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0_f32, f32::max);
    let tensor_scale = if max_abs > 0.0 {
        max_abs / (6.0 * 448.0)
    } else {
        1.0
    };
    let mut packed = Vec::with_capacity(total_bytes);

    for row in weights.chunks_exact(cols) {
        for block in row.as_chunks::<NVFP4_BLOCK_ELEMS>().0 {
            let b_max = block.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
            let desired_scale = if b_max > 0.0 {
                b_max / (6.0 * tensor_scale)
            } else {
                0.0
            };
            let scale_byte = f32_to_fp8_e4m3(desired_scale);
            let eff_scale = fp8_e4m3_to_f32(scale_byte) * tensor_scale;
            for pair in block.as_chunks::<2>().0 {
                let q0 = if eff_scale > 0.0 {
                    quantize_e2m1(pair[0] / eff_scale)
                } else {
                    0
                };
                let q1 = if eff_scale > 0.0 {
                    quantize_e2m1(pair[1] / eff_scale)
                } else {
                    0
                };
                packed.push((q1 << 4) | (q0 & 0x0F));
            }
            packed.push(scale_byte);
        }
    }
    Ok((packed, tensor_scale))
}

pub fn dequantize_nvfp4_row(row_bytes: &[u8], cols: usize, tensor_scale: f32) -> Result<Vec<f32>> {
    if !tensor_scale.is_finite() {
        return Err(InferError::policy(
            "non_finite_nvfp4_scale",
            format!("non-finite NVFP4 tensor_scale={tensor_scale}"),
        ));
    }
    let expected = nvfp4_row_bytes(cols)?;
    if row_bytes.len() != expected {
        return Err(InferError::policy(
            "nvfp4_row_len_mismatch",
            format!("row bytes {} != expected {expected}", row_bytes.len()),
        ));
    }
    let mut out = Vec::with_capacity(cols);
    for blk in row_bytes.as_chunks::<NVFP4_BLOCK_BYTES>().0 {
        let scale = fp8_e4m3_to_f32_checked(blk[NVFP4_PACKED_DATA_BYTES])? * tensor_scale;
        if !scale.is_finite() {
            return Err(InferError::policy(
                "non_finite_nvfp4_scale",
                "NVFP4 effective block scale overflowed to non-finite",
            ));
        }
        for &packed_pair in &blk[..NVFP4_PACKED_DATA_BYTES] {
            let q0 = (packed_pair & 0x0F) as usize;
            let q1 = ((packed_pair >> 4) & 0x0F) as usize;
            out.push(E2M1_LUT[q0] * scale);
            out.push(E2M1_LUT[q1] * scale);
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(InferError::policy(
            "non_finite_nvfp4_output",
            "NVFP4 matvec produced non-finite output",
        ));
    }
    Ok(out)
}

#[inline]
pub fn nvfp4_dot_scalar_f64(row_bytes: &[u8], x: &[f32], tensor_scale: f32) -> f32 {
    let mut acc = 0.0_f64;
    let t_scale = f64::from(tensor_scale);
    for (blk, x_blk) in row_bytes
        .as_chunks::<NVFP4_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<NVFP4_BLOCK_ELEMS>().0.iter())
    {
        let b_scale = f64::from(fp8_e4m3_to_f32(blk[NVFP4_PACKED_DATA_BYTES])) * t_scale;
        let mut blk_sum = 0.0_f64;
        for (j, &packed_pair) in blk[..NVFP4_PACKED_DATA_BYTES].iter().enumerate() {
            let q0 = (packed_pair & 0x0F) as usize;
            let q1 = ((packed_pair >> 4) & 0x0F) as usize;
            blk_sum += f64::from(E2M1_LUT[q0]) * f64::from(x_blk[j * 2]);
            blk_sum += f64::from(E2M1_LUT[q1]) * f64::from(x_blk[j * 2 + 1]);
        }
        acc += blk_sum * b_scale;
    }
    acc as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn nvfp4_dot_avx2_f64(row_bytes: &[u8], x: &[f32], tensor_scale: f32) -> f32 {
    use std::arch::x86_64::{
        _mm256_castpd256_pd128, _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_setzero_pd, _mm_add_pd, _mm_cvtsd_f64, _mm_loadu_ps,
        _mm_unpackhi_pd,
    };

    let mut acc = 0.0_f64;
    let t_scale = f64::from(tensor_scale);

    for (blk, x_blk) in row_bytes
        .as_chunks::<NVFP4_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<NVFP4_BLOCK_ELEMS>().0.iter())
    {
        let b_scale = f64::from(fp8_e4m3_to_f32(blk[NVFP4_PACKED_DATA_BYTES])) * t_scale;
        let mut w_buf = [0.0_f64; NVFP4_BLOCK_ELEMS];
        for (j, &packed_pair) in blk[..NVFP4_PACKED_DATA_BYTES].iter().enumerate() {
            w_buf[j * 2] = f64::from(E2M1_LUT[(packed_pair & 0x0F) as usize]);
            w_buf[j * 2 + 1] = f64::from(E2M1_LUT[((packed_pair >> 4) & 0x0F) as usize]);
        }

        let mut vsum = _mm256_setzero_pd();
        for chunk in 0..4 {
            let off = chunk * 4;
            // SAFETY: `x_blk` is `[f32; 16]` (`off + 4 <= 16`) and `w_buf` is `[f64; 16]`.
            let x_ps = unsafe { _mm_loadu_ps(x_blk.as_ptr().add(off)) };
            let x_pd = _mm256_cvtps_pd(x_ps);
            let w_pd = unsafe { _mm256_loadu_pd(w_buf.as_ptr().add(off)) };
            vsum = _mm256_fmadd_pd(w_pd, x_pd, vsum);
        }

        let hi = _mm256_extractf128_pd(vsum, 1);
        let lo = _mm256_castpd256_pd128(vsum);
        let sum2 = _mm_add_pd(lo, hi);
        let sum1 = _mm_add_pd(sum2, _mm_unpackhi_pd(sum2, sum2));
        let blk_sum = _mm_cvtsd_f64(sum1);

        acc += blk_sum * b_scale;
    }
    acc as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn nvfp4_dot_avx512_f64(row_bytes: &[u8], x: &[f32], tensor_scale: f32) -> f32 {
    use std::arch::x86_64::{
        _mm256_loadu_ps, _mm512_cvtps_pd, _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_reduce_add_pd,
        _mm512_setzero_pd,
    };

    let mut acc = 0.0_f64;
    let t_scale = f64::from(tensor_scale);

    for (blk, x_blk) in row_bytes
        .as_chunks::<NVFP4_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<NVFP4_BLOCK_ELEMS>().0.iter())
    {
        let b_scale = f64::from(fp8_e4m3_to_f32(blk[NVFP4_PACKED_DATA_BYTES])) * t_scale;
        let mut w_buf = [0.0_f64; NVFP4_BLOCK_ELEMS];
        for (j, &packed_pair) in blk[..NVFP4_PACKED_DATA_BYTES].iter().enumerate() {
            w_buf[j * 2] = f64::from(E2M1_LUT[(packed_pair & 0x0F) as usize]);
            w_buf[j * 2 + 1] = f64::from(E2M1_LUT[((packed_pair >> 4) & 0x0F) as usize]);
        }

        let mut vsum = _mm512_setzero_pd();
        for chunk in 0..2 {
            let off = chunk * 8;
            // SAFETY: `x_blk` is `[f32; 16]` (`off + 8 <= 16`) and `w_buf` is `[f64; 16]`.
            let x_ps = unsafe { _mm256_loadu_ps(x_blk.as_ptr().add(off)) };
            let x_pd = _mm512_cvtps_pd(x_ps);
            let w_pd = unsafe { _mm512_loadu_pd(w_buf.as_ptr().add(off)) };
            vsum = _mm512_fmadd_pd(w_pd, x_pd, vsum);
        }

        let blk_sum = _mm512_reduce_add_pd(vsum);
        acc += blk_sum * b_scale;
    }
    acc as f32
}

const E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `x86_64` AVX-512 VNNI (`vpdpbusd`) NVFP4 row dot product with 28-bit fixed-point
/// activation decomposition and `f64` block accumulation (`<= 1e-5` parity vs scalar `f64`).
///
/// # Safety
/// Caller must ensure CPU supports `avx512vnni` and `avx512f`, and `row_bytes`/`x` bounds match.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512f")]
pub unsafe fn nvfp4_dot_avx512_vnni(row_bytes: &[u8], x: &[f32], tensor_scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let blocks = row_bytes.len() / NVFP4_BLOCK_BYTES;
    let mut acc = 0.0_f64;
    let mut err_bound = 0.0_f64;
    let t_scale = tensor_scale as f64;
    for blk in 0..blocks {
        let base = blk * NVFP4_BLOCK_BYTES;
        let b_scale = (fp8_e4m3_to_f32(row_bytes[base + NVFP4_PACKED_DATA_BYTES]) as f64) * t_scale;
        let x_slice = &x[blk * NVFP4_BLOCK_ELEMS..(blk + 1) * NVFP4_BLOCK_ELEMS];
        let mut x_max = 0.0_f64;
        let mut sum_abs_w = 0.0_f64;
        for j in 0..NVFP4_PACKED_DATA_BYTES {
            let b = row_bytes[base + j];
            let n0 = b & 0x0F;
            let n1 = (b >> 4) & 0x0F;
            let xv0 = x_slice[j * 2];
            let xv1 = x_slice[j * 2 + 1];
            if !xv0.is_finite() || !xv1.is_finite() {
                return f32::NAN;
            }
            if (n0 & 0x07) != 0 {
                x_max = x_max.max((xv0 as f64).abs());
                sum_abs_w += (E2M1_LUT[n0 as usize] as f64).abs();
            }
            if (n1 & 0x07) != 0 {
                x_max = x_max.max((xv1 as f64).abs());
                sum_abs_w += (E2M1_LUT[n1 as usize] as f64).abs();
            }
        }
        if x_max == 0.0 || sum_abs_w == 0.0 {
            continue;
        }
        let x_step = x_max / 268_435_455.0_f64;
        if 0.5_f64 * x_step * sum_abs_w * b_scale.abs() * (blocks.max(1) as f64) > 5.0e-6_f64 {
            let mut blk_sum = 0.0_f64;
            for j in 0..NVFP4_PACKED_DATA_BYTES {
                let b = row_bytes[base + j];
                let e0 = j * 2;
                let e1 = e0 + 1;
                blk_sum += (E2M1_LUT[(b & 0x0F) as usize] as f64) * (x_slice[e0] as f64);
                blk_sum += (E2M1_LUT[((b >> 4) & 0x0F) as usize] as f64) * (x_slice[e1] as f64);
            }
            acc += blk_sum * b_scale;
            continue;
        }
        let x_step = x_max / 268_435_455.0_f64;
        let inv_step = 1.0_f64 / x_step;
        let mut u0_arr = [0u8; 64];
        let mut u1_arr = [0u8; 64];
        let mut u2_arr = [0u8; 64];
        let mut u3_arr = [0u8; 64];
        let mut w_arr = [0i8; 64];

        for j in 0..NVFP4_PACKED_DATA_BYTES {
            let b = row_bytes[base + j];
            let n0 = b & 0x0F;
            let n1 = (b >> 4) & 0x0F;
            let e0 = j * 2;
            let e1 = e0 + 1;
            let x0 = if (n0 & 0x07) != 0 { x_slice[e0] as f64 } else { 0.0 };
            let x1 = if (n1 & 0x07) != 0 { x_slice[e1] as f64 } else { 0.0 };
            let q0 = (x0.abs() * inv_step).round() as u32;
            let q1 = (x1.abs() * inv_step).round() as u32;
            u0_arr[e0] = (q0 & 0x7F) as u8;
            u1_arr[e0] = ((q0 >> 7) & 0x7F) as u8;
            u2_arr[e0] = ((q0 >> 14) & 0x7F) as u8;
            u3_arr[e0] = ((q0 >> 21) & 0x7F) as u8;
            u0_arr[e1] = (q1 & 0x7F) as u8;
            u1_arr[e1] = ((q1 >> 7) & 0x7F) as u8;
            u2_arr[e1] = ((q1 >> 14) & 0x7F) as u8;
            u3_arr[e1] = ((q1 >> 21) & 0x7F) as u8;
            let w0 = E2M1_X2_I8[n0 as usize];
            let w1 = E2M1_X2_I8[n1 as usize];
            w_arr[e0] = if x0 < 0.0 { -w0 } else { w0 };
            w_arr[e1] = if x1 < 0.0 { -w1 } else { w1 };
        }

        // SAFETY: All 64-byte buffers are stack-initialized and `avx512vnni,avx512f` is enabled.
        let (acc0, acc1, acc2, acc3) = unsafe {
            let zero = _mm512_setzero_si512();
            let wv = _mm512_loadu_si512(w_arr.as_ptr() as *const __m512i);
            let v0 = _mm512_loadu_si512(u0_arr.as_ptr() as *const __m512i);
            let v1 = _mm512_loadu_si512(u1_arr.as_ptr() as *const __m512i);
            let v2 = _mm512_loadu_si512(u2_arr.as_ptr() as *const __m512i);
            let v3 = _mm512_loadu_si512(u3_arr.as_ptr() as *const __m512i);
            (
                _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v0, wv)),
                _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v1, wv)),
                _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v2, wv)),
                _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero, v3, wv)),
            )
        };
        let blk_sum = ((acc0 as f64)
            + 128.0_f64 * (acc1 as f64)
            + 16_384.0_f64 * (acc2 as f64)
            + 2_097_152.0_f64 * (acc3 as f64))
            * (0.5_f64 * x_step);
        acc += blk_sum * b_scale;
        err_bound += 0.5_f64 * x_step * sum_abs_w * b_scale.abs();
    }
    let margin = err_bound + 1e-12_f64 * acc.abs() + 1e-15_f64;
    let lo = (acc - margin) as f32;
    let hi = (acc + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5_f32 {
        return nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale);
    }
    acc as f32
}

/// `aarch64` ARM `i8mm` (`vdotq_s32`) NVFP4 row dot product with 28-bit fixed-point
/// activation decomposition and `f64` block accumulation.
///
/// # Safety
/// Caller must ensure CPU supports `i8mm`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
pub unsafe fn nvfp4_dot_aarch64_i8mm(row_bytes: &[u8], x: &[f32], tensor_scale: f32) -> f32 {
    use std::arch::aarch64::*;
    let blocks = row_bytes.len() / NVFP4_BLOCK_BYTES;
    let mut acc = 0.0_f64;
    let mut err_bound = 0.0_f64;
    let t_scale = tensor_scale as f64;
    for blk in 0..blocks {
        let base = blk * NVFP4_BLOCK_BYTES;
        let b_scale = (fp8_e4m3_to_f32(row_bytes[base + NVFP4_PACKED_DATA_BYTES]) as f64) * t_scale;
        let x_slice = &x[blk * NVFP4_BLOCK_ELEMS..(blk + 1) * NVFP4_BLOCK_ELEMS];
        let mut x_max = 0.0_f64;
        let mut sum_abs_w = 0.0_f64;
        for j in 0..NVFP4_PACKED_DATA_BYTES {
            let b = row_bytes[base + j];
            let n0 = b & 0x0F;
            let n1 = (b >> 4) & 0x0F;
            let xv0 = x_slice[j * 2];
            let xv1 = x_slice[j * 2 + 1];
            if !xv0.is_finite() || !xv1.is_finite() {
                return f32::NAN;
            }
            if (n0 & 0x07) != 0 {
                x_max = x_max.max((xv0 as f64).abs());
                sum_abs_w += (E2M1_LUT[n0 as usize] as f64).abs();
            }
            if (n1 & 0x07) != 0 {
                x_max = x_max.max((xv1 as f64).abs());
                sum_abs_w += (E2M1_LUT[n1 as usize] as f64).abs();
            }
        }
        if x_max == 0.0 || sum_abs_w == 0.0 {
            continue;
        }
        let x_step = x_max / 268_435_455.0_f64;
        if 0.5_f64 * x_step * sum_abs_w * b_scale.abs() * (blocks.max(1) as f64) > 5.0e-6_f64 {
            let mut blk_sum = 0.0_f64;
            for j in 0..NVFP4_PACKED_DATA_BYTES {
                let b = row_bytes[base + j];
                let e0 = j * 2;
                let e1 = e0 + 1;
                blk_sum += (E2M1_LUT[(b & 0x0F) as usize] as f64) * (x_slice[e0] as f64);
                blk_sum += (E2M1_LUT[((b >> 4) & 0x0F) as usize] as f64) * (x_slice[e1] as f64);
            }
            acc += blk_sum * b_scale;
            continue;
        }
        let x_step = x_max / 268_435_455.0_f64;
        let inv_step = 1.0_f64 / x_step;
        let mut u0_arr = [0i8; 16];
        let mut u1_arr = [0i8; 16];
        let mut u2_arr = [0i8; 16];
        let mut u3_arr = [0i8; 16];
        let mut w_arr = [0i8; 16];

        for j in 0..NVFP4_PACKED_DATA_BYTES {
            let b = row_bytes[base + j];
            let e0 = j * 2;
            let e1 = e0 + 1;
            let x0 = x_slice[e0] as f64;
            let x1 = x_slice[e1] as f64;
            let q0 = (x0.abs() * inv_step).round() as u32;
            let q1 = (x1.abs() * inv_step).round() as u32;
            u0_arr[e0] = (q0 & 0x7F) as i8;
            u1_arr[e0] = ((q0 >> 7) & 0x7F) as i8;
            u2_arr[e0] = ((q0 >> 14) & 0x7F) as i8;
            u3_arr[e0] = ((q0 >> 21) & 0x7F) as i8;
            u0_arr[e1] = (q1 & 0x7F) as i8;
            u1_arr[e1] = ((q1 >> 7) & 0x7F) as i8;
            u2_arr[e1] = ((q1 >> 14) & 0x7F) as i8;
            u3_arr[e1] = ((q1 >> 21) & 0x7F) as i8;
            let w0 = E2M1_X2_I8[(b & 0x0F) as usize];
            let w1 = E2M1_X2_I8[((b >> 4) & 0x0F) as usize];
            w_arr[e0] = if x0 < 0.0 { -w0 } else { w0 };
            w_arr[e1] = if x1 < 0.0 { -w1 } else { w1 };
        }
        let (acc0, acc1, acc2, acc3) = unsafe {
            let zero = vdupq_n_s32(0);
            let wv = vld1q_s8(w_arr.as_ptr());
            let d0 = vdotq_s32(zero, vld1q_s8(u0_arr.as_ptr()), wv);
            let d1 = vdotq_s32(zero, vld1q_s8(u1_arr.as_ptr()), wv);
            let d2 = vdotq_s32(zero, vld1q_s8(u2_arr.as_ptr()), wv);
            let d3 = vdotq_s32(zero, vld1q_s8(u3_arr.as_ptr()), wv);
            (
                vaddvq_s32(d0),
                vaddvq_s32(d1),
                vaddvq_s32(d2),
                vaddvq_s32(d3),
            )
        };
        let blk_sum = ((acc0 as f64)
            + 128.0_f64 * (acc1 as f64)
            + 16_384.0_f64 * (acc2 as f64)
            + 2_097_152.0_f64 * (acc3 as f64))
            * (0.5_f64 * x_step);
        acc += blk_sum * b_scale;
        err_bound += 0.5_f64 * x_step * sum_abs_w * b_scale.abs();
    }
    let margin = err_bound + 1e-12_f64 * acc.abs() + 1e-15_f64;
    let lo = (acc - margin) as f32;
    let hi = (acc + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5_f32 {
        return nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale);
    }
    acc as f32
}

pub fn nvfp4_dot_dispatch(
    row_bytes: &[u8],
    x: &[f32],
    tensor_scale: f32,
    tier: Nvfp4SimdTier,
) -> f32 {
    let blocks = row_bytes.len() / NVFP4_BLOCK_BYTES;
    if x.iter().any(|v| !v.is_finite()) {
        return f32::NAN;
    }
    if !row_bytes.len().is_multiple_of(NVFP4_BLOCK_BYTES)
        || x.len() < blocks.saturating_mul(NVFP4_BLOCK_ELEMS)
    {
        return nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale);
    }
    match tier {
        #[cfg(target_arch = "x86_64")]
        Nvfp4SimdTier::Avx512Vnni => {
            if std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                // SAFETY: `avx512vnni+avx512f` verified at runtime and bounds checked above.
                unsafe { nvfp4_dot_avx512_vnni(row_bytes, x, tensor_scale) }
            } else {
                nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale)
            }
        }
        #[cfg(target_arch = "x86_64")]
        Nvfp4SimdTier::Avx512F => {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: `avx512f` verified at runtime and `row_bytes`/`x` bounds checked above.
                unsafe { nvfp4_dot_avx512_f64(row_bytes, x, tensor_scale) }
            } else {
                nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale)
            }
        }
        #[cfg(target_arch = "x86_64")]
        Nvfp4SimdTier::Avx2FmaF16c => {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                // SAFETY: `avx2+fma+f16c` verified at runtime and `row_bytes`/`x` bounds checked above.
                unsafe { nvfp4_dot_avx2_f64(row_bytes, x, tensor_scale) }
            } else {
                nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale)
            }
        }
        #[cfg(target_arch = "aarch64")]
        Nvfp4SimdTier::ArmI8mm => {
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                // SAFETY: `i8mm` verified at runtime and bounds checked above.
                unsafe { nvfp4_dot_aarch64_i8mm(row_bytes, x, tensor_scale) }
            } else {
                nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale)
            }
        }
        _ => nvfp4_dot_scalar_f64(row_bytes, x, tensor_scale),
    }
}

use std::ops::Range;
use std::sync::{mpsc, Mutex, OnceLock};

struct Matrix<'a> {
    packed: &'a [u8],
    stride: usize,
    products: Vec<[f64; 16]>,
    tensor_scale: f32,
}

impl<'a> Matrix<'a> {
    fn prepare(packed: &'a [u8], stride: usize, x: &[f32], tensor_scale: f32) -> Self {
        #[cfg(test)]
        PREPARATIONS.set(PREPARATIONS.get() + 1);
        // All 16 representable products per activation. Avoid weight-dependent
        // fixed-point rounding and retain the reference FP64 summation order.
        let products = x
            .iter()
            .map(|&v| E2M1_LUT.map(|w| f64::from(w) * f64::from(v)))
            .collect();
        Self {
            packed,
            stride,
            products,
            tensor_scale,
        }
    }

    fn compute(&self, range: Range<usize>) -> Result<Vec<f32>> {
        static SCALES: OnceLock<[f32; 256]> = OnceLock::new();
        let lut = SCALES.get_or_init(|| std::array::from_fn(|b| fp8_e4m3_to_f32(b as u8)));
        let mut out = Vec::with_capacity(range.len());
        let bytes = &self.packed[range.start * self.stride..range.end * self.stride];
        for row in bytes.chunks_exact(self.stride) {
            let mut acc = 0.0_f64;
            for (blk, table) in row
                .as_chunks::<9>()
                .0
                .iter()
                .zip(self.products.as_chunks::<16>().0)
            {
                let code = blk[8];
                if code & 0x7f == 0x7f {
                    return Err(InferError::policy(
                        "invalid_fp8_nan_scale",
                        "reserved block scale",
                    ));
                }
                let scale = lut[code as usize];
                if !(scale * self.tensor_scale).is_finite() {
                    return Err(InferError::policy(
                        "non_finite_nvfp4_scale",
                        "effective scale overflow",
                    ));
                }
                let mut dot = 0.0_f64;
                for (&pair, ab) in blk[..8].iter().zip(table.as_chunks::<2>().0) {
                    dot += ab[0][usize::from(pair & 15)];
                    dot += ab[1][usize::from(pair >> 4)];
                }
                acc += dot * (f64::from(scale) * f64::from(self.tensor_scale));
            }
            out.push(acc as f32);
        }
        Ok(out)
    }
}

// One process-wide pool. Each worker owns a dedicated reply channel and
// accepts at most one borrowed job. The caller computes the first partition.
struct Worker {
    submit: mpsc::SyncSender<Job>,
    reply: mpsc::Receiver<Result<Vec<f32>>>,
}

struct Job {
    matrix: *const (),
    range: Range<usize>,
}

// SAFETY: only Batch::run submits jobs. Matrix is Sync, immutable, and
// borrowed until every successful send has a matching reply or disconnect.
unsafe impl Send for Job {}

impl Worker {
    fn spawn() -> std::io::Result<Self> {
        #[cfg(test)]
        SPAWNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (submit, jobs) = mpsc::sync_channel::<Job>(1);
        let (done, reply) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("nvfp4".into())
            .spawn(move || {
                while let Ok(job) = jobs.recv() {
                    // SAFETY: Batch holds the borrow while compute runs. The
                    // result owns its storage. No borrowed data crosses the reply.
                    let result = unsafe { (&*job.matrix.cast::<Matrix<'_>>()).compute(job.range) };
                    if done.send(result).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self { submit, reply })
    }
}

struct Batch<'a> {
    matrix: &'a Matrix<'a>,
    pending: &'a [Worker],
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        // Drain even on validation failure or unwinding, before releasing the
        // global lock or the caller's mmap. Only the worker owns its sender.
        for worker in self.pending {
            let _ = worker.reply.recv();
        }
    }
}

static POOL: Mutex<Vec<Worker>> = Mutex::new(Vec::new());

impl Batch<'_> {
    fn run(matrix: &Matrix<'_>, rows: usize, threads: usize) -> Result<Vec<f32>> {
        // Amortize channel wakeups over roughly 48 KiB of packed data per partition.
        let count = threads
            .min(MAX_THREADS)
            .min(rows)
            .min(matrix.packed.len().div_ceil(49_152));
        if count <= 1 {
            return matrix.compute(0..rows);
        }
        let mut workers = POOL.lock().unwrap_or_else(|e| e.into_inner());
        while workers.len() < count - 1 {
            let Ok(worker) = Worker::spawn() else { break };
            workers.push(worker);
        }
        let n = count.min(workers.len() + 1);
        let mut batch = Batch {
            matrix,
            pending: &workers[..0],
        };
        let stopped = || InferError::io("worker_stopped", "matrix worker unavailable");
        for i in 1..n {
            let range = i * rows / n..(i + 1) * rows / n;
            workers[i - 1]
                .submit
                .send(Job {
                    matrix: std::ptr::from_ref(batch.matrix).cast(),
                    range,
                })
                .map_err(|_| stopped())?;
            batch.pending = &workers[..i];
        }
        let mut out = matrix.compute(0..rows / n)?;
        while let Some((worker, rest)) = batch.pending.split_first() {
            let result = worker.reply.recv();
            batch.pending = rest;
            out.extend(result.map_err(|_| stopped())??);
        }
        Ok(out)
    }
}

#[cfg(test)]
thread_local! {
    // Preparation runs synchronously on the caller. Other tests may also
    // submit inference to the shared worker pool while this caller counts.
    static PREPARATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Deterministic multi-threaded NVFP4 matvec (`--threads 1 == --threads N` bit-exact).
pub fn nvfp4_matvec(
    packed_weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    tensor_scale: f32,
    threads: usize,
) -> Result<Vec<f32>> {
    if threads == 0 {
        return Err(InferError::usage("--threads must be >= 1"));
    }
    if !tensor_scale.is_finite() {
        return Err(InferError::policy(
            "non_finite_nvfp4_scale",
            format!("non-finite NVFP4 tensor_scale={tensor_scale}"),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(InferError::policy(
            "non_finite_input",
            "NVFP4 matvec input vector contains non-finite value",
        ));
    }
    if x.len() != cols {
        return Err(InferError::policy(
            "nvfp4_x_len_mismatch",
            format!("x len {} != cols {cols}", x.len()),
        ));
    }
    let row_bytes_len = nvfp4_row_bytes(cols)?;
    let expected_total = nvfp4_matrix_bytes(rows, cols)?;
    if packed_weights.len() != expected_total {
        return Err(InferError::policy(
            "nvfp4_weight_len_mismatch",
            format!(
                "packed_weights len {} != expected {expected_total}",
                packed_weights.len()
            ),
        ));
    }
    let matrix = Matrix::prepare(packed_weights, row_bytes_len, x, tensor_scale);
    let out = Batch::run(&matrix, rows, threads)?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err(InferError::policy(
            "non_finite_nvfp4_output",
            "NVFP4 matvec produced non-finite output",
        ));
    }
    Ok(out)
}

#[cfg(test)]
static SPAWNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
#[test]
fn pooled_exact_products() {
    use std::sync::atomic::Ordering::Relaxed;
    let (rows, cols) = (133, 2816);
    let x = (0..cols)
        .map(|i| (i % 41) as f32 * 0.035 - 0.7)
        .collect::<Vec<_>>();
    let stride = nvfp4_row_bytes(cols).unwrap();
    let mut packed = (0..stride * rows)
        .map(|i| (37 * i + i / 11) as u8)
        .collect::<Vec<_>>();
    for block in packed.as_chunks_mut::<9>().0 {
        block[8] = 0x36;
    }
    let gold: Vec<_> = packed
        .chunks_exact(stride)
        .map(|row| nvfp4_dot_scalar_f64(row, &x, 0.07))
        .collect();
    let run = |bytes: &[u8], n| nvfp4_matvec(bytes, rows, cols, &x, 0.07, n);
    let start = PREPARATIONS.get();
    std::thread::scope(|scope| {
        // Force a second caller into the measured interval even in serial runs.
        scope.spawn(|| assert_eq!(run(&packed, 1).unwrap(), gold));
        for n in [4, 1, 2, 4] {
            assert_eq!(run(&packed, n).unwrap(), gold);
        }
    });
    assert_eq!(PREPARATIONS.get() - start, 4);
    assert_eq!(SPAWNS.load(Relaxed), 3);
    for row in [0, 40, 132] {
        let mut bad = packed.clone();
        bad[row * stride + 8] = 0xff;
        assert_eq!(run(&bad, 4).unwrap_err().code, "invalid_fp8_nan_scale");
        assert_eq!(run(&packed, 4).unwrap(), gold);
    }
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| assert_eq!(run(&packed, 4).unwrap(), gold));
        }
    });
    assert_eq!(SPAWNS.load(Relaxed), 3);
    assert!(nvfp4_matvec(&[0x7e; 9], 1, 16, &[0.; 16], f32::MAX, 1).is_err());
    assert!(nvfp4_matvec(&[0; 9], 1, 16, &[f32::NAN; 16], 1., 1).is_err());
}
