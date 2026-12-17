// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Runtime-dispatched x86_64 AVX-512F, AVX2+FMA+F16C, and portable scalar dot-product kernels
//! using `f64` accumulation across ALL tiers so model-width (2880+) dot products agree within `<= 1e-5`.

pub use crate::mxfp4::{decode_mxfp4_row, e8m0_to_f32};
use crate::mxfp4::{mxfp4_row_bytes, E2M1_MAGS, E2M1_TABLE, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_ELEMS};
use crate::{InferError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    Avx512Vnni,
    Avx512F,
    Avx2FmaF16c,
    ArmI8mm,
    Scalar,
}

impl SimdTier {
    pub fn as_str(self) -> &'static str {
        match self {
            SimdTier::Avx512Vnni => "avx512vnni",
            SimdTier::Avx512F => "avx512f",
            SimdTier::Avx2FmaF16c => "avx2+fma+f16c",
            SimdTier::ArmI8mm => "i8mm",
            SimdTier::Scalar => "scalar",
        }
    }
}

/// Detects the highest supported runtime SIMD backend tier.
pub fn detected_simd_tier() -> SimdTier {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return SimdTier::Avx512Vnni;
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            return SimdTier::Avx512F;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return SimdTier::Avx2FmaF16c;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            return SimdTier::ArmI8mm;
        }
    }
    SimdTier::Scalar
}

/// Converts IEEE binary16 (`f16`) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        let f_exp = ((exp as i32 - 15 + 127) as u32) << 23;
        sign | f_exp | (frac << 13)
    };
    f32::from_bits(f_bits)
}

/// Converts `bf16` bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Runtime-dispatched MXFP4 row dot product with `f64` accumulation across all tiers.
pub fn dot_mxfp4_row(encoded_row: &[u8], x: &[f32]) -> Result<f32> {
    let expected = mxfp4_row_bytes(x.len())?;
    if encoded_row.len() != expected {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            format!(
                "dot_mxfp4_row byte len {} != expected {expected} for {} cols",
                encoded_row.len(),
                x.len()
            ),
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: `avx512vnni` + `avx512f` checked above and `encoded_row.len() == expected` verified.
            return unsafe { dot_mxfp4_row_avx512vnni(encoded_row, x) };
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: `avx512f` checked above and `encoded_row.len() == expected` verified above.
            return unsafe { dot_mxfp4_row_avx512f(encoded_row, x) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: `avx2` + `fma` checked above and `encoded_row.len() == expected` verified.
            return unsafe { dot_mxfp4_row_avx2(encoded_row, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            // SAFETY: `i8mm` checked above and `encoded_row.len() == expected` verified.
            return unsafe { dot_mxfp4_row_aarch64_i8mm(encoded_row, x) };
        }
    }
    dot_mxfp4_row_scalar(encoded_row, x)
}

/// Portable scalar MXFP4 row dot product accumulating in `f64`.
pub fn dot_mxfp4_row_scalar(encoded_row: &[u8], x: &[f32]) -> Result<f32> {
    let expected = mxfp4_row_bytes(x.len())?;
    if encoded_row.len() != expected {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            format!(
                "dot_mxfp4_row_scalar byte len {} != expected {expected}",
                encoded_row.len()
            ),
        ));
    }
    let n_blocks = x.len().div_ceil(MXFP4_BLOCK_ELEMS);
    for &xv in x {
        if !xv.is_finite() {
            return Err(InferError::policy(
                "mxfp4_nonfinite_input",
                "non-finite activation in dot_mxfp4_row_scalar",
            ));
        }
    }
    let mut total = 0.0f64;
    for blk_idx in 0..n_blocks {
        let base = blk_idx * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_start = blk_idx * MXFP4_BLOCK_ELEMS;
        let remain = (x.len() - x_start).min(MXFP4_BLOCK_ELEMS);
        let mut blk_sum = 0.0f64;
        for elem in 0..remain {
            let byte = encoded_row[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let xv = x[x_start + elem];
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_scalar",
                ));
            }
            blk_sum += (E2M1_TABLE[nib as usize] as f64) * (xv as f64);
        }
        total += blk_sum * scale;
    }
    check_finite_f32_dot(total, "dot_mxfp4_row_scalar")
}

#[inline]
fn check_finite_f32_dot(val: f64, ctx: &str) -> Result<f32> {
    let out = val as f32;
    if !val.is_finite() || !out.is_finite() {
        return Err(InferError::policy(
            "mxfp4_nonfinite_output",
            format!("non-finite dot product in {ctx}"),
        ));
    }
    Ok(out)
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_pd(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let hi1 = _mm_unpackhi_pd(sum2, sum2);
    _mm_cvtsd_f64(_mm_add_sd(sum2, hi1))
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmadd_f32x8_into_pd(
    acc_pd: &mut std::arch::x86_64::__m256d,
    w: std::arch::x86_64::__m256,
    xv: std::arch::x86_64::__m256,
) {
    use std::arch::x86_64::*;
    let w_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(w));
    let x_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(xv));
    let w_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(w));
    let x_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(xv));
    *acc_pd = _mm256_fmadd_pd(w_lo, x_lo, *acc_pd);
    *acc_pd = _mm256_fmadd_pd(w_hi, x_hi, *acc_pd);
}

/// Direct `x86_64` AVX2+FMA MXFP4 row dot product accumulating in `f64`.
///
/// # Safety
/// Caller must ensure the CPU supports `avx2` and `fma` (`is_x86_feature_detected!`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_mxfp4_row_avx2(encoded_row: &[u8], x: &[f32]) -> Result<f32> {
    use std::arch::x86_64::*;
    let expected = mxfp4_row_bytes(x.len())?;
    if encoded_row.len() != expected {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            "dot_mxfp4_row_avx2 len mismatch",
        ));
    }
    let full_blocks = x.len() / MXFP4_BLOCK_ELEMS;
    for &xv in x {
        if !xv.is_finite() {
            return Err(InferError::policy(
                "mxfp4_nonfinite_input",
                "non-finite activation in dot_mxfp4_row_avx2",
            ));
        }
    }
    let mut total = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mag_lut = unsafe { _mm256_loadu_ps(E2M1_MAGS.as_ptr()) };

    for blk_idx in 0..full_blocks {
        let base = blk_idx * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_ptr = unsafe { x.as_ptr().add(blk_idx * MXFP4_BLOCK_ELEMS) };
        let nib_ptr = &encoded_row[base + 1..base + MXFP4_BLOCK_BYTES];
        let mut blk_acc = _mm256_setzero_pd();
        let mut blk_max_x = 0.0f64;
        for half in 0..2 {
            let b_off = half * 8;
            let mut lo_idx = [0i32; 8];
            let mut lo_sgn = [0i32; 8];
            let mut hi_idx = [0i32; 8];
            let mut hi_sgn = [0i32; 8];
            for j in 0..8 {
                let b = nib_ptr[b_off + j];
                let q0 = b & 0x0F;
                let q1 = (b >> 4) & 0x0F;
                lo_idx[j] = (q0 & 0x07) as i32;
                lo_sgn[j] = if (q0 & 0x08) != 0 { i32::MIN } else { 0 };
                hi_idx[j] = (q1 & 0x07) as i32;
                hi_sgn[j] = if (q1 & 0x08) != 0 { i32::MIN } else { 0 };
            }
            let mut even_pack = [0.0f32; 8];
            let mut odd_pack = [0.0f32; 8];
            for j in 0..8 {
                // SAFETY: `j < 8`, `half < 2`, `blk_idx < x.len() / 32`.
                unsafe {
                    even_pack[j] = *x_ptr.add(half * 16 + j * 2);
                    odd_pack[j] = *x_ptr.add(half * 16 + j * 2 + 1);
                }
                blk_max_x = blk_max_x
                    .max((even_pack[j] as f64).abs())
                    .max((odd_pack[j] as f64).abs());
            }
            // SAFETY: Local initialized 8-lane arrays; AVX2+FMA enabled.
            let (idx0, sgn0, xv0, idx1, sgn1, xv1) = unsafe {
                (
                    _mm256_loadu_si256(lo_idx.as_ptr() as *const __m256i),
                    _mm256_castsi256_ps(_mm256_loadu_si256(lo_sgn.as_ptr() as *const __m256i)),
                    _mm256_loadu_ps(even_pack.as_ptr()),
                    _mm256_loadu_si256(hi_idx.as_ptr() as *const __m256i),
                    _mm256_castsi256_ps(_mm256_loadu_si256(hi_sgn.as_ptr() as *const __m256i)),
                    _mm256_loadu_ps(odd_pack.as_ptr()),
                )
            };
            let w0 = _mm256_or_ps(_mm256_permutevar8x32_ps(mag_lut, idx0), sgn0);
            let w1 = _mm256_or_ps(_mm256_permutevar8x32_ps(mag_lut, idx1), sgn1);
            unsafe {
                fmadd_f32x8_into_pd(&mut blk_acc, w0, xv0);
                fmadd_f32x8_into_pd(&mut blk_acc, w1, xv1);
            }
        }
        total += unsafe { hsum256_pd(blk_acc) } * scale;
        abs_sum += 192.0f64 * blk_max_x * scale;
    }

    if full_blocks * MXFP4_BLOCK_ELEMS < x.len() {
        let base = full_blocks * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_start = full_blocks * MXFP4_BLOCK_ELEMS;
        let remain = x.len() - x_start;
        let mut blk_sum = 0.0f64;
        let mut tail_abs = 0.0f64;
        for elem in 0..remain {
            let byte = encoded_row[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let xv = x[x_start + elem];
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_scalar",
                ));
            }
            blk_sum += (E2M1_TABLE[nib as usize] as f64) * (xv as f64);
            tail_abs += 6.0f64 * (xv as f64).abs();
        }
        total += blk_sum * scale;
        abs_sum += tail_abs * scale;
    }
    let margin = abs_sum * 1e-12f64 + 1e-12f64 * total.abs() + 1e-15f64;
    let lo = (total - margin) as f32;
    let hi = (total + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5f32 {
        return dot_mxfp4_row_scalar(encoded_row, x);
    }
    check_finite_f32_dot(total, "dot_mxfp4_row_avx2")
}

/// `2 * E2M1` exact signed integer table (`-12..=12`) for VNNI / `i8mm` integer dot products.
const E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Direct `x86_64` AVX-512 VNNI (`vpdpbusd`) MXFP4 row dot product with 21-bit fixed-point
/// activation decomposition and `f64` block accumulation (`<= 1e-5` parity vs scalar `f64`).
///
/// # Safety
/// Caller must ensure the CPU supports `avx512vnni` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512f")]
pub unsafe fn dot_mxfp4_row_avx512vnni(encoded_row: &[u8], x: &[f32]) -> Result<f32> {
    use std::arch::x86_64::*;
    let expected = mxfp4_row_bytes(x.len())?;
    if encoded_row.len() != expected {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            "dot_mxfp4_row_avx512vnni len mismatch",
        ));
    }
    let full_blocks = x.len() / MXFP4_BLOCK_ELEMS;
    let mut total = 0.0f64;
    let mut err_bound = 0.0f64;

    for blk_idx in 0..full_blocks {
        let base = blk_idx * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_slice = &x[blk_idx * MXFP4_BLOCK_ELEMS..(blk_idx + 1) * MXFP4_BLOCK_ELEMS];
        let mut x_max = 0.0f64;
        for &xv in x_slice {
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_avx512vnni",
                ));
            }
            x_max = x_max.max((xv as f64).abs());
        }
        if x_max == 0.0 {
            continue;
        }
        let x_step = x_max / 268_435_455.0f64;
        if 96.0f64 * x_step * scale * (full_blocks.max(1) as f64) > 2e-6f64 {
            let mut blk_sum = 0.0f64;
            for elem in 0..MXFP4_BLOCK_ELEMS {
                let byte = encoded_row[base + 1 + elem / 2];
                let nib = if (elem & 1) == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                blk_sum += (E2M1_TABLE[nib as usize] as f64) * (x_slice[elem] as f64);
            }
            total += blk_sum * scale;
            continue;
        }
        let inv_step = 1.0f64 / x_step;
        let nib_ptr = &encoded_row[base + 1..base + MXFP4_BLOCK_BYTES];

        let mut u0_arr = [0u8; 64];
        let mut u1_arr = [0u8; 64];
        let mut u2_arr = [0u8; 64];
        let mut u3_arr = [0u8; 64];
        let mut w_arr = [0i8; 64];

        for (j, &b) in nib_ptr.iter().enumerate() {
            let e0 = j * 2;
            let e1 = e0 + 1;
            let x0 = x_slice[e0] as f64;
            let x1 = x_slice[e1] as f64;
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
            let w0 = E2M1_X2_I8[(b & 0x0F) as usize];
            let w1 = E2M1_X2_I8[((b >> 4) & 0x0F) as usize];
            w_arr[e0] = if x0 < 0.0 { -w0 } else { w0 };
            w_arr[e1] = if x1 < 0.0 { -w1 } else { w1 };
        }

        // SAFETY: All 64-byte arrays are stack-initialized and AVX-512VNNI+F is verified.
        let (acc0, acc1, acc2, acc3) = unsafe {
            let zero = _mm512_setzero_si512();
            let wv = _mm512_loadu_si512(w_arr.as_ptr() as *const __m512i);
            let v0 = _mm512_loadu_si512(u0_arr.as_ptr() as *const __m512i);
            let v1 = _mm512_loadu_si512(u1_arr.as_ptr() as *const __m512i);
            let v2 = _mm512_loadu_si512(u2_arr.as_ptr() as *const __m512i);
            let v3 = _mm512_loadu_si512(u3_arr.as_ptr() as *const __m512i);
            let d0 = _mm512_dpbusd_epi32(zero, v0, wv);
            let d1 = _mm512_dpbusd_epi32(zero, v1, wv);
            let d2 = _mm512_dpbusd_epi32(zero, v2, wv);
            let d3 = _mm512_dpbusd_epi32(zero, v3, wv);
            (
                _mm512_reduce_add_epi32(d0),
                _mm512_reduce_add_epi32(d1),
                _mm512_reduce_add_epi32(d2),
                _mm512_reduce_add_epi32(d3),
            )
        };
        let blk_sum = ((acc0 as f64)
            + 128.0f64 * (acc1 as f64)
            + 16_384.0f64 * (acc2 as f64)
            + 2_097_152.0f64 * (acc3 as f64))
            * (0.5f64 * x_step);
        total += blk_sum * scale;
        err_bound += 96.0f64 * x_step * scale;
    }

    if full_blocks * MXFP4_BLOCK_ELEMS < x.len() {
        let base = full_blocks * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_start = full_blocks * MXFP4_BLOCK_ELEMS;
        let remain = x.len() - x_start;
        let mut blk_sum = 0.0f64;
        for elem in 0..remain {
            let byte = encoded_row[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let xv = x[x_start + elem];
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_scalar",
                ));
            }
            blk_sum += (E2M1_TABLE[nib as usize] as f64) * (xv as f64);
        }
        total += blk_sum * scale;
    }
    let margin = err_bound + 1e-12f64 * total.abs() + 1e-15f64;
    let lo = (total - margin) as f32;
    let hi = (total + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5f32 {
        return dot_mxfp4_row_scalar(encoded_row, x);
    }
    Ok(total as f32)
}

/// Direct `aarch64` `i8mm` (`vdotq_s32`) MXFP4 row dot product.
///
/// # Safety
/// Caller must ensure the CPU supports `i8mm`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
pub unsafe fn dot_mxfp4_row_aarch64_i8mm(encoded_row: &[u8], x: &[f32]) -> Result<f32> {
    use std::arch::aarch64::*;
    let expected = mxfp4_row_bytes(x.len())?;
    if encoded_row.len() != expected {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            "dot_mxfp4_row_aarch64_i8mm len mismatch",
        ));
    }
    let full_blocks = x.len() / MXFP4_BLOCK_ELEMS;
    let mut total = 0.0f64;
    let mut err_bound = 0.0f64;

    for blk_idx in 0..full_blocks {
        let base = blk_idx * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_slice = &x[blk_idx * MXFP4_BLOCK_ELEMS..(blk_idx + 1) * MXFP4_BLOCK_ELEMS];
        let mut x_max = 0.0f64;
        for &xv in x_slice {
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_aarch64_i8mm",
                ));
            }
            x_max = x_max.max((xv as f64).abs());
        }
        if x_max == 0.0 {
            continue;
        }
        let x_step = x_max / 1_048_575.0f64;
        if 96.0f64 * x_step * scale * (full_blocks.max(1) as f64) > 2e-6f64 {
            let mut blk_sum = 0.0f64;
            for elem in 0..MXFP4_BLOCK_ELEMS {
                let byte = encoded_row[base + 1 + elem / 2];
                let nib = if (elem & 1) == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                blk_sum += (E2M1_TABLE[nib as usize] as f64) * (x_slice[elem] as f64);
            }
            total += blk_sum * scale;
            continue;
        }
        let inv_step = 1.0f64 / x_step;
        let nib_ptr = &encoded_row[base + 1..base + MXFP4_BLOCK_BYTES];

        let mut u0_arr = [0i8; 32];
        let mut u1_arr = [0i8; 32];
        let mut u2_arr = [0i8; 32];
        let mut w_arr = [0i8; 32];

        for (j, &b) in nib_ptr.iter().enumerate() {
            let e0 = j * 2;
            let e1 = e0 + 1;
            let x0 = x_slice[e0] as f64;
            let x1 = x_slice[e1] as f64;
            let q0 = (x0.abs() * inv_step).round() as u32;
            let q1 = (x1.abs() * inv_step).round() as u32;
            u0_arr[e0] = (q0 & 0x7F) as i8;
            u1_arr[e0] = ((q0 >> 7) & 0x7F) as i8;
            u2_arr[e0] = ((q0 >> 14) & 0x7F) as i8;
            u0_arr[e1] = (q1 & 0x7F) as i8;
            u1_arr[e1] = ((q1 >> 7) & 0x7F) as i8;
            u2_arr[e1] = ((q1 >> 14) & 0x7F) as i8;
            let w0 = E2M1_X2_I8[(b & 0x0F) as usize];
            let w1 = E2M1_X2_I8[((b >> 4) & 0x0F) as usize];
            w_arr[e0] = if x0 < 0.0 { -w0 } else { w0 };
            w_arr[e1] = if x1 < 0.0 { -w1 } else { w1 };
        }

        // SAFETY: 32-byte arrays initialized; i8mm enabled.
        let (acc0, acc1, acc2) = unsafe {
            let mut s0 = vdupq_n_s32(0);
            let mut s1 = vdupq_n_s32(0);
            let mut s2 = vdupq_n_s32(0);
            for half in 0..2 {
                let off = half * 16;
                let wv = vld1q_s8(w_arr.as_ptr().add(off));
                s0 = vdotq_s32(s0, vld1q_s8(u0_arr.as_ptr().add(off)), wv);
                s1 = vdotq_s32(s1, vld1q_s8(u1_arr.as_ptr().add(off)), wv);
                s2 = vdotq_s32(s2, vld1q_s8(u2_arr.as_ptr().add(off)), wv);
            }
            (vaddvq_s32(s0), vaddvq_s32(s1), vaddvq_s32(s2))
        };
        let blk_sum = ((acc0 as f64) + 128.0f64 * (acc1 as f64) + 16384.0f64 * (acc2 as f64))
            * (0.5f64 * x_step);
        total += blk_sum * scale;
        err_bound += 96.0f64 * x_step * scale;
    }

    if full_blocks * MXFP4_BLOCK_ELEMS < x.len() {
        let base = full_blocks * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_start = full_blocks * MXFP4_BLOCK_ELEMS;
        let remain = x.len() - x_start;
        let mut blk_sum = 0.0f64;
        for elem in 0..remain {
            let byte = encoded_row[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let xv = x[x_start + elem];
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_scalar",
                ));
            }
            blk_sum += (E2M1_TABLE[nib as usize] as f64) * (xv as f64);
        }
        total += blk_sum * scale;
    }
    let margin = err_bound + 1e-12f64 * total.abs() + 1e-15f64;
    let lo = (total - margin) as f32;
    let hi = (total + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5f32 {
        return dot_mxfp4_row_scalar(encoded_row, x);
    }
    Ok(total as f32)
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fmadd_f32x16_into_pd(
    acc_pd: &mut std::arch::x86_64::__m512d,
    w: std::arch::x86_64::__m512,
    xv: std::arch::x86_64::__m512,
) {
    use std::arch::x86_64::*;
    let w_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(w));
    let x_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(xv));
    let w_hi_ps = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(w)));
    let x_hi_ps = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(xv)));
    let w_hi = _mm512_cvtps_pd(w_hi_ps);
    let x_hi = _mm512_cvtps_pd(x_hi_ps);
    *acc_pd = _mm512_fmadd_pd(w_lo, x_lo, *acc_pd);
    *acc_pd = _mm512_fmadd_pd(w_hi, x_hi, *acc_pd);
}

/// Direct `x86_64` AVX-512 (`avx512f`) MXFP4 row dot product accumulating in `f64`.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512f` (`is_x86_feature_detected!("avx512f")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_mxfp4_row_avx512f(encoded_row: &[u8], x: &[f32]) -> Result<f32> {
    use std::arch::x86_64::*;
    let expected = mxfp4_row_bytes(x.len())?;
    if encoded_row.len() != expected {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            "dot_mxfp4_row_avx512f len mismatch",
        ));
    }
    let full_blocks = x.len() / MXFP4_BLOCK_ELEMS;
    for &xv in x {
        if !xv.is_finite() {
            return Err(InferError::policy(
                "mxfp4_nonfinite_input",
                "non-finite activation in dot_mxfp4_row_avx512f",
            ));
        }
    }
    let mut total = 0.0f64;
    let mut abs_sum = 0.0f64;
    let full_lut = unsafe { _mm512_loadu_ps(E2M1_TABLE.as_ptr()) };

    for blk_idx in 0..full_blocks {
        let base = blk_idx * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_base = blk_idx * MXFP4_BLOCK_ELEMS;
        let nib_slice = &encoded_row[base + 1..base + MXFP4_BLOCK_BYTES];
        let mut even_idx = [0i32; 16];
        let mut odd_idx = [0i32; 16];
        let mut even_x = [0.0f32; 16];
        let mut odd_x = [0.0f32; 16];
        let mut blk_max_x = 0.0f64;
        for j in 0..16 {
            let b = nib_slice[j];
            even_idx[j] = (b & 0x0F) as i32;
            odd_idx[j] = ((b >> 4) & 0x0F) as i32;
            even_x[j] = x[x_base + j * 2];
            odd_x[j] = x[x_base + j * 2 + 1];
            blk_max_x = blk_max_x
                .max((even_x[j] as f64).abs())
                .max((odd_x[j] as f64).abs());
        }
        let blk_sum = {
            let (iv0, iv1, xv0, xv1) = unsafe {
                (
                    _mm512_loadu_si512(even_idx.as_ptr() as *const __m512i),
                    _mm512_loadu_si512(odd_idx.as_ptr() as *const __m512i),
                    _mm512_loadu_ps(even_x.as_ptr()),
                    _mm512_loadu_ps(odd_x.as_ptr()),
                )
            };
            let w0 = _mm512_permutexvar_ps(iv0, full_lut);
            let w1 = _mm512_permutexvar_ps(iv1, full_lut);
            let mut acc_pd = _mm512_setzero_pd();
            unsafe {
                fmadd_f32x16_into_pd(&mut acc_pd, w0, xv0);
                fmadd_f32x16_into_pd(&mut acc_pd, w1, xv1);
            }
            _mm512_reduce_add_pd(acc_pd)
        };
        total += blk_sum * scale;
        abs_sum += 192.0f64 * blk_max_x * scale;
    }

    if full_blocks * MXFP4_BLOCK_ELEMS < x.len() {
        let base = full_blocks * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let x_start = full_blocks * MXFP4_BLOCK_ELEMS;
        let remain = x.len() - x_start;
        let mut blk_sum = 0.0f64;
        let mut tail_abs = 0.0f64;
        for elem in 0..remain {
            let byte = encoded_row[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let xv = x[x_start + elem];
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in dot_mxfp4_row_scalar",
                ));
            }
            blk_sum += (E2M1_TABLE[nib as usize] as f64) * (xv as f64);
            tail_abs += 6.0f64 * (xv as f64).abs();
        }
        total += blk_sum * scale;
        abs_sum += tail_abs * scale;
    }
    let margin = abs_sum * 1e-12f64 + 1e-12f64 * total.abs() + 1e-15f64;
    let lo = (total - margin) as f32;
    let hi = (total + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5f32 {
        return dot_mxfp4_row_scalar(encoded_row, x);
    }
    check_finite_f32_dot(total, "dot_mxfp4_row_avx512f")
}

/// Pre-prepared even/odd `f64` activation vectors for zero-overhead AVX-512F MXFP4 matvec.
#[derive(Debug, Clone)]
pub struct PreparedMxfp4X {
    cols: usize,
    full_blocks: usize,
    even_lo: Vec<[f64; 8]>,
    even_hi: Vec<[f64; 8]>,
    odd_lo: Vec<[f64; 8]>,
    odd_hi: Vec<[f64; 8]>,
    max_abs_x: Vec<f64>,
    tail: Vec<f32>,
    x_raw: Vec<f32>,
}

impl PreparedMxfp4X {
    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn full_blocks(&self) -> usize {
        self.full_blocks
    }

    pub fn new(x: &[f32]) -> Result<Self> {
        for &xv in x {
            if !xv.is_finite() {
                return Err(InferError::policy(
                    "mxfp4_nonfinite_input",
                    "non-finite activation in PreparedMxfp4X",
                ));
            }
        }
        let full_blocks = x.len() / MXFP4_BLOCK_ELEMS;
        let mut even_lo = Vec::with_capacity(full_blocks);
        let mut even_hi = Vec::with_capacity(full_blocks);
        let mut odd_lo = Vec::with_capacity(full_blocks);
        let mut odd_hi = Vec::with_capacity(full_blocks);
        let mut max_abs_x = Vec::with_capacity(full_blocks);
        for blk_idx in 0..full_blocks {
            let base = blk_idx * MXFP4_BLOCK_ELEMS;
            let mut el = [0.0f64; 8];
            let mut eh = [0.0f64; 8];
            let mut ol = [0.0f64; 8];
            let mut oh = [0.0f64; 8];
            let mut m = 0.0f64;
            for j in 0..8 {
                el[j] = x[base + j * 2] as f64;
                ol[j] = x[base + j * 2 + 1] as f64;
                eh[j] = x[base + (j + 8) * 2] as f64;
                oh[j] = x[base + (j + 8) * 2 + 1] as f64;
                m = m
                    .max(el[j].abs())
                    .max(ol[j].abs())
                    .max(eh[j].abs())
                    .max(oh[j].abs());
            }
            even_lo.push(el);
            even_hi.push(eh);
            odd_lo.push(ol);
            odd_hi.push(oh);
            max_abs_x.push(m);
        }
        let tail = x[full_blocks * MXFP4_BLOCK_ELEMS..].to_vec();
        Ok(Self {
            cols: x.len(),
            full_blocks,
            even_lo,
            even_hi,
            odd_lo,
            odd_hi,
            max_abs_x,
            tail,
            x_raw: x.to_vec(),
        })
    }
}

/// Pre-prepared `x86_64` AVX-512 (`avx512f`) MXFP4 row dot product accumulating in `f64`.
///
/// # Safety
/// Caller must ensure the CPU supports `avx512f` (`is_x86_feature_detected!("avx512f")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn dot_mxfp4_row_prepared_avx512f(
    encoded_row: &[u8],
    prep: &PreparedMxfp4X,
) -> Result<f32> {
    use std::arch::x86_64::*;
    let expected = mxfp4_row_bytes(prep.cols)?;
    if encoded_row.len() != expected
        || prep.even_lo.len() != prep.full_blocks
        || prep.even_hi.len() != prep.full_blocks
        || prep.odd_lo.len() != prep.full_blocks
        || prep.odd_hi.len() != prep.full_blocks
        || prep.max_abs_x.len() != prep.full_blocks
        || encoded_row.len() < prep.full_blocks * MXFP4_BLOCK_BYTES
    {
        return Err(InferError::policy(
            "mxfp4_dot_len_mismatch",
            "dot_mxfp4_row_prepared_avx512f len mismatch",
        ));
    }
    let mut total = 0.0f64;
    let mut abs_sum = 0.0f64;
    // SAFETY: Caller guarantees `avx512f` and `encoded_row` has exact `expected` bytes.
    unsafe {
        let full_lut = _mm512_loadu_ps(E2M1_TABLE.as_ptr());
        let mask_0f = _mm512_set1_epi32(0x0F);

        for blk_idx in 0..prep.full_blocks {
            let base = blk_idx * MXFP4_BLOCK_BYTES;
            let scale = e8m0_to_f32(encoded_row[base])? as f64;
            abs_sum += 192.0f64 * prep.max_abs_x[blk_idx] * scale;
            let raw128 = _mm_loadu_si128(encoded_row.as_ptr().add(base + 1) as *const __m128i);
            let b32 = _mm512_cvtepu8_epi32(raw128);
            let iv0 = _mm512_and_epi32(b32, mask_0f);
            let iv1 = _mm512_srli_epi32::<4>(b32);
            let w0 = _mm512_permutexvar_ps(iv0, full_lut);
            let w1 = _mm512_permutexvar_ps(iv1, full_lut);

            let w0_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(w0));
            let w0_hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(
                _mm512_castps_pd(w0),
            )));
            let w1_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(w1));
            let w1_hi = _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(
                _mm512_castps_pd(w1),
            )));

            let mut acc_pd = _mm512_setzero_pd();
            acc_pd = _mm512_fmadd_pd(
                w0_lo,
                _mm512_loadu_pd(prep.even_lo[blk_idx].as_ptr()),
                acc_pd,
            );
            acc_pd = _mm512_fmadd_pd(
                w0_hi,
                _mm512_loadu_pd(prep.even_hi[blk_idx].as_ptr()),
                acc_pd,
            );
            acc_pd = _mm512_fmadd_pd(
                w1_lo,
                _mm512_loadu_pd(prep.odd_lo[blk_idx].as_ptr()),
                acc_pd,
            );
            acc_pd = _mm512_fmadd_pd(
                w1_hi,
                _mm512_loadu_pd(prep.odd_hi[blk_idx].as_ptr()),
                acc_pd,
            );
            total += _mm512_reduce_add_pd(acc_pd) * scale;
        }
    }

    if !prep.tail.is_empty() {
        let base = prep.full_blocks * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded_row[base])? as f64;
        let mut blk_sum = 0.0f64;
        let mut tail_abs = 0.0f64;
        for (elem, &xv) in prep.tail.iter().enumerate() {
            let byte = encoded_row[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            let xf = xv as f64;
            tail_abs += 6.0f64 * xf.abs();
            blk_sum += (E2M1_TABLE[nib as usize] as f64) * xf;
        }
        abs_sum += tail_abs * scale;
        total += blk_sum * scale;
    }
    let margin = abs_sum * 1e-12f64 + 1e-12f64 * total.abs() + 1e-15f64;
    let lo = (total - margin) as f32;
    let hi = (total + margin) as f32;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > 1e-5f32 {
        return dot_mxfp4_row_scalar(encoded_row, &prep.x_raw);
    }
    check_finite_f32_dot(total, "dot_mxfp4_row_prepared_avx512f")
}

/// Dispatches MXFP4 row dot product using pre-prepared `PreparedMxfp4X` on AVX-512F hosts.
pub fn dot_mxfp4_row_prepared(encoded_row: &[u8], prep: &PreparedMxfp4X) -> Result<f32> {
    let res = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: runtime check confirms `avx512f`.
                unsafe { dot_mxfp4_row_prepared_avx512f(encoded_row, prep) }
            } else {
                dot_mxfp4_row(encoded_row, &prep.x_raw)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            dot_mxfp4_row(encoded_row, &prep.x_raw)
        }
    }?;
    if !res.is_finite() {
        return Err(InferError::policy(
            "mxfp4_nonfinite_output",
            "non-finite dot product in dot_mxfp4_row_prepared",
        ));
    }
    Ok(res)
}

/// Runtime-dispatched `f32` byte-slice dot product with `checked_mul` length assertion and `f64` accumulation.
pub fn dot_f32_bytes(row: &[u8], x: &[f32]) -> Result<f32> {
    let expected = x
        .len()
        .checked_mul(4)
        .ok_or_else(|| InferError::policy("dot_f32_overflow", "dot_f32_bytes size overflow"))?;
    if row.len() != expected {
        return Err(InferError::policy(
            "dot_f32_len_mismatch",
            format!("dot_f32_bytes len {} != {expected}", row.len()),
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: `avx512f` checked and `row.len() == x.len() * 4`.
            return Ok(unsafe { dot_f32_bytes_avx512f(row, x) });
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: `avx2+fma` checked and `row.len() == x.len() * 4`.
            return Ok(unsafe { dot_f32_bytes_avx2(row, x) });
        }
    }
    Ok(dot_f32_bytes_scalar(row, x))
}

pub fn dot_f32_bytes_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (c, &xv) in x.iter().enumerate() {
        let w = f32::from_le_bytes([row[c * 4], row[c * 4 + 1], row[c * 4 + 2], row[c * 4 + 3]]);
        sum += (w as f64) * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_bytes_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let chunks = x.len() / 8;
    let mut sum = {
        let mut acc_pd = _mm256_setzero_pd();
        let rp = row.as_ptr() as *const f32;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 8;
            let (wv, xv) = unsafe { (_mm256_loadu_ps(rp.add(off)), _mm256_loadu_ps(xp.add(off))) };
            unsafe { fmadd_f32x8_into_pd(&mut acc_pd, wv, xv) };
        }
        unsafe { hsum256_pd(acc_pd) }
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let w = f32::from_le_bytes([row[c * 4], row[c * 4 + 1], row[c * 4 + 2], row[c * 4 + 3]]);
        sum += (w as f64) * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_bytes_avx512f(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let chunks = x.len() / 16;
    let mut sum = {
        let mut acc_pd = _mm512_setzero_pd();
        let rp = row.as_ptr() as *const f32;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let off = i * 16;
            let (wv, xv) = unsafe { (_mm512_loadu_ps(rp.add(off)), _mm512_loadu_ps(xp.add(off))) };
            unsafe { fmadd_f32x16_into_pd(&mut acc_pd, wv, xv) };
        }
        _mm512_reduce_add_pd(acc_pd)
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 16) {
        let w = f32::from_le_bytes([row[c * 4], row[c * 4 + 1], row[c * 4 + 2], row[c * 4 + 3]]);
        sum += (w as f64) * (xv as f64);
    }
    sum as f32
}

/// Runtime-dispatched `f16` byte-slice dot product with `AVX2+FMA+F16C` and `f64` accumulation.
pub fn dot_f16_bytes(row: &[u8], x: &[f32]) -> Result<f32> {
    let expected = x
        .len()
        .checked_mul(2)
        .ok_or_else(|| InferError::policy("dot_f16_overflow", "dot_f16_bytes size overflow"))?;
    if row.len() != expected {
        return Err(InferError::policy(
            "dot_f16_len_mismatch",
            format!("dot_f16_bytes len {} != {expected}", row.len()),
        ));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            // SAFETY: `avx2+fma+f16c` checked and `row.len() == x.len() * 2`.
            return Ok(unsafe { dot_f16_bytes_avx2_f16c(row, x) });
        }
    }
    Ok(dot_f16_bytes_scalar(row, x))
}

pub fn dot_f16_bytes_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (c, &xv) in x.iter().enumerate() {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += (f16_to_f32(bits) as f64) * (xv as f64);
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_bytes_avx2_f16c(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let chunks = x.len() / 8;
    let mut sum = {
        let mut acc_pd = _mm256_setzero_pd();
        let rp = row.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        for i in 0..chunks {
            let (v16, xv) = unsafe { (_mm_loadu_si128(rp.add(i)), _mm256_loadu_ps(xp.add(i * 8))) };
            let w = _mm256_cvtph_ps(v16);
            unsafe { fmadd_f32x8_into_pd(&mut acc_pd, w, xv) };
        }
        unsafe { hsum256_pd(acc_pd) }
    };
    for (c, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let bits = u16::from_le_bytes([row[c * 2], row[c * 2 + 1]]);
        sum += (f16_to_f32(bits) as f64) * (xv as f64);
    }
    sum as f32
}
