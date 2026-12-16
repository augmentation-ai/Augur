// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! RoPE-Rebased KV-Page Stitcher: exact f64 cos/sin rotation by delta_pos,
//! Standard, Gemma-4 Proportional, and YaRN frequency-ramp scaling with
//! runtime-detected AVX-512F / AVX2 / scalar parity <= 1e-6.

use std::f64::consts::PI;

use crate::security::{MemCodecError, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeMode {
    Standard {
        theta_base: f64,
    },
    YarnProportional {
        theta_base: f64,
        factor: f64,
        partial_rotary_factor: f64,
    },
    Yarn {
        theta_base: f64,
        factor: f64,
        original_max_position_embeddings: f64,
        beta_fast: f64,
        beta_slow: f64,
        truncate: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    Avx512f,
    Avx2,
    Scalar,
}

pub fn active_simd_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return SimdBackend::Avx512f;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return SimdBackend::Avx2;
        }
    }
    SimdBackend::Scalar
}

struct ResolvedRopeSpec {
    head_dim: usize,
    rope_angles: usize,
    theta_base: f64,
    factor: f64,
    yarn: Option<(f64, f64, f64, bool)>, // (ompe, beta_fast, beta_slow, truncate)
}

fn validate_rope_params(
    k_cache: &[f32],
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    mode: RopeMode,
) -> Result<ResolvedRopeSpec> {
    if seq_len == 0 || num_kv_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(MemCodecError::policy(
            "invalid_rope_shape",
            format!("invalid seq_len={seq_len} num_kv_heads={num_kv_heads} head_dim={head_dim}"),
        ));
    }
    let expected = seq_len
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| MemCodecError::policy("rope_shape_overflow", "tensor size overflow"))?;
    if k_cache.len() != expected {
        return Err(MemCodecError::policy(
            "rope_len_mismatch",
            format!("k_cache len {} != expected {expected}", k_cache.len()),
        ));
    }
    if k_cache.iter().any(|x| !x.is_finite()) {
        return Err(MemCodecError::policy(
            "non_finite_k_cache",
            "k_cache contains NaN or Inf",
        ));
    }
    let half = head_dim / 2;
    match mode {
        RopeMode::Standard { theta_base } => {
            if !theta_base.is_finite() || theta_base <= 1.0 {
                return Err(MemCodecError::policy(
                    "invalid_theta_base",
                    format!("invalid theta_base={theta_base}"),
                ));
            }
            Ok(ResolvedRopeSpec {
                head_dim,
                rope_angles: half,
                theta_base,
                factor: 1.0,
                yarn: None,
            })
        }
        RopeMode::YarnProportional {
            theta_base,
            factor,
            partial_rotary_factor,
        } => {
            if !theta_base.is_finite()
                || theta_base <= 1.0
                || !factor.is_finite()
                || factor < 1.0
                || !partial_rotary_factor.is_finite()
                || partial_rotary_factor <= 0.0
                || partial_rotary_factor > 1.0
            {
                return Err(MemCodecError::policy(
                    "invalid_yarn_params",
                    "invalid YaRN/proportional RoPE parameters",
                ));
            }
            let rope_angles = (((head_dim as f64) * partial_rotary_factor).floor() as usize / 2).min(half);
            let yarn = if factor > 1.0 {
                Some((4096.0, 32.0, 1.0, false))
            } else {
                None
            };
            Ok(ResolvedRopeSpec {
                head_dim,
                rope_angles,
                theta_base,
                factor,
                yarn,
            })
        }
        RopeMode::Yarn {
            theta_base,
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
            truncate,
        } => {
            if !theta_base.is_finite()
                || theta_base <= 1.0
                || !factor.is_finite()
                || factor < 1.0
                || !original_max_position_embeddings.is_finite()
                || original_max_position_embeddings <= 0.0
                || !beta_fast.is_finite()
                || beta_fast <= 0.0
                || !beta_slow.is_finite()
                || beta_slow <= 0.0
            {
                return Err(MemCodecError::policy(
                    "invalid_yarn_params",
                    "invalid YaRN RoPE parameters",
                ));
            }
            Ok(ResolvedRopeSpec {
                head_dim,
                rope_angles: half,
                theta_base,
                factor,
                yarn: Some((
                    original_max_position_embeddings,
                    beta_fast,
                    beta_slow,
                    truncate,
                )),
            })
        }
    }
}

fn compute_cos_sin_tables(spec: &ResolvedRopeSpec, delta_pos: i64) -> (Vec<f64>, Vec<f64>) {
    let half = spec.head_dim / 2;
    let mut cos_t = vec![1.0_f64; half];
    let mut sin_t = vec![0.0_f64; half];
    let dpos = delta_pos as f64;
    let denom_dim = spec.head_dim as f64;

    if let Some((ompe, beta_fast, beta_slow, truncate)) = spec.yarn {
        let find_correction_dim = |num_rotations: f64| -> f64 {
            (denom_dim * (ompe / (num_rotations * 2.0 * PI)).ln())
                / (2.0 * spec.theta_base.ln())
        };
        let mut low = find_correction_dim(beta_fast);
        let mut high = find_correction_dim(beta_slow);
        if truncate {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.0);
        high = high.min((spec.head_dim - 1) as f64);
        let span = if (high - low).abs() < 1e-12 {
            0.001
        } else {
            high - low
        };

        for i in 0..spec.rope_angles {
            let pos_freq = spec.theta_base.powf((2 * i) as f64 / denom_dim);
            let inv_extrapolation = 1.0 / pos_freq;
            let inv_interpolation = 1.0 / (spec.factor * pos_freq);
            let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            let inv_freq =
                inv_interpolation * (1.0 - extrap_factor) + inv_extrapolation * extrap_factor;
            let angle = dpos * inv_freq;
            cos_t[i] = angle.cos();
            sin_t[i] = angle.sin();
        }
    } else {
        for i in 0..spec.rope_angles {
            let exp = (2 * i) as f64 / denom_dim;
            let inv_freq = 1.0_f64 / spec.theta_base.powf(exp);
            let angle = dpos * inv_freq;
            cos_t[i] = angle.cos();
            sin_t[i] = angle.sin();
        }
    }

    (cos_t, sin_t)
}

/// Scalar f64 reference RoPE rebase (half-split pairing: (x[i], x[i + head_dim/2])).
pub fn rebase_k_cache_scalar(
    k_cache: &[f32],
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    delta_pos: i64,
    mode: RopeMode,
) -> Result<Vec<f32>> {
    let spec = validate_rope_params(k_cache, seq_len, num_kv_heads, head_dim, mode)?;
    if delta_pos == 0 {
        return Ok(k_cache.to_vec());
    }
    let (cos_t, sin_t) = compute_cos_sin_tables(&spec, delta_pos);
    let half = head_dim / 2;
    let mut out = k_cache.to_vec();

    for t in 0..seq_len {
        for h in 0..num_kv_heads {
            let base = (t * num_kv_heads + h) * head_dim;
            for i in 0..spec.rope_angles {
                let x0 = f64::from(k_cache[base + i]);
                let x1 = f64::from(k_cache[base + i + half]);
                let c = cos_t[i];
                let s = sin_t[i];
                out[base + i] = (x0 * c - x1 * s) as f32;
                out[base + i + half] = (x0 * s + x1 * c) as f32;
            }
        }
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rebase_head_avx2(
    src: *const f32,
    dst: *mut f32,
    cos_t: &[f64],
    sin_t: &[f64],
    half: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_sub_pd, _mm_loadu_ps, _mm_storeu_ps,
    };

    let mut i = 0_usize;
    while i + 4 <= half {
        // SAFETY: caller guarantees `i + 4 <= half` and valid `src`/`dst` slices of length >= 2*half.
        let x0_ps = unsafe { _mm_loadu_ps(src.add(i)) };
        let x1_ps = unsafe { _mm_loadu_ps(src.add(i + half)) };
        let x0 = _mm256_cvtps_pd(x0_ps);
        let x1 = _mm256_cvtps_pd(x1_ps);
        let c = unsafe { _mm256_loadu_pd(cos_t.as_ptr().add(i)) };
        let s = unsafe { _mm256_loadu_pd(sin_t.as_ptr().add(i)) };

        let r0 = _mm256_sub_pd(_mm256_mul_pd(x0, c), _mm256_mul_pd(x1, s));
        let r1 = _mm256_add_pd(_mm256_mul_pd(x0, s), _mm256_mul_pd(x1, c));

        unsafe {
            _mm_storeu_ps(dst.add(i), _mm256_cvtpd_ps(r0));
            _mm_storeu_ps(dst.add(i + half), _mm256_cvtpd_ps(r1));
        }
        i += 4;
    }
    while i < half {
        // SAFETY: `i < half` within valid slice bounds.
        let x0 = f64::from(unsafe { *src.add(i) });
        let x1 = f64::from(unsafe { *src.add(i + half) });
        let c = cos_t[i];
        let s = sin_t[i];
        unsafe {
            *dst.add(i) = (x0 * c - x1 * s) as f32;
            *dst.add(i + half) = (x0 * s + x1 * c) as f32;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rebase_head_avx512f(
    src: *const f32,
    dst: *mut f32,
    cos_t: &[f64],
    sin_t: &[f64],
    half: usize,
) {
    use std::arch::x86_64::{
        _mm256_loadu_ps, _mm256_storeu_ps, _mm512_add_pd, _mm512_cvtpd_ps, _mm512_cvtps_pd,
        _mm512_loadu_pd, _mm512_mul_pd, _mm512_sub_pd,
    };

    let mut i = 0_usize;
    while i + 8 <= half {
        // SAFETY: caller guarantees `i + 8 <= half` and valid `src`/`dst` slices of length >= 2*half.
        let x0_ps = unsafe { _mm256_loadu_ps(src.add(i)) };
        let x1_ps = unsafe { _mm256_loadu_ps(src.add(i + half)) };
        let x0 = _mm512_cvtps_pd(x0_ps);
        let x1 = _mm512_cvtps_pd(x1_ps);
        let c = unsafe { _mm512_loadu_pd(cos_t.as_ptr().add(i)) };
        let s = unsafe { _mm512_loadu_pd(sin_t.as_ptr().add(i)) };

        let r0 = _mm512_sub_pd(_mm512_mul_pd(x0, c), _mm512_mul_pd(x1, s));
        let r1 = _mm512_add_pd(_mm512_mul_pd(x0, s), _mm512_mul_pd(x1, c));

        unsafe {
            _mm256_storeu_ps(dst.add(i), _mm512_cvtpd_ps(r0));
            _mm256_storeu_ps(dst.add(i + half), _mm512_cvtpd_ps(r1));
        }
        i += 8;
    }
    while i < half {
        // SAFETY: `i < half` within valid slice bounds.
        let x0 = f64::from(unsafe { *src.add(i) });
        let x1 = f64::from(unsafe { *src.add(i + half) });
        let c = cos_t[i];
        let s = sin_t[i];
        unsafe {
            *dst.add(i) = (x0 * c - x1 * s) as f32;
            *dst.add(i + half) = (x0 * s + x1 * c) as f32;
        }
        i += 1;
    }
}

/// Runtime-dispatched RoPE rebase (AVX-512F / AVX2 / Scalar) with f64 accumulation.
pub fn rebase_k_cache(
    k_cache: &[f32],
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    delta_pos: i64,
    mode: RopeMode,
) -> Result<(Vec<f32>, SimdBackend)> {
    let spec = validate_rope_params(k_cache, seq_len, num_kv_heads, head_dim, mode)?;
    let backend = active_simd_backend();
    if delta_pos == 0 {
        return Ok((k_cache.to_vec(), backend));
    }
    let (cos_t, sin_t) = compute_cos_sin_tables(&spec, delta_pos);
    let half = head_dim / 2;
    let mut out = k_cache.to_vec();

    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512f => {
            for t in 0..seq_len {
                for h in 0..num_kv_heads {
                    let base = (t * num_kv_heads + h) * head_dim;
                    // SAFETY: `active_simd_backend()` verified `avx512f` and `base + 2*half <= len`.
                    unsafe {
                        rebase_head_avx512f(
                            k_cache.as_ptr().add(base),
                            out.as_mut_ptr().add(base),
                            &cos_t,
                            &sin_t,
                            half,
                        );
                    }
                }
            }
            Ok((out, backend))
        }
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2 => {
            for t in 0..seq_len {
                for h in 0..num_kv_heads {
                    let base = (t * num_kv_heads + h) * head_dim;
                    // SAFETY: `active_simd_backend()` verified `avx2` and `base + 2*half <= len`.
                    unsafe {
                        rebase_head_avx2(
                            k_cache.as_ptr().add(base),
                            out.as_mut_ptr().add(base),
                            &cos_t,
                            &sin_t,
                            half,
                        );
                    }
                }
            }
            Ok((out, backend))
        }
        _ => {
            let scalar = rebase_k_cache_scalar(
                k_cache,
                seq_len,
                num_kv_heads,
                head_dim,
                delta_pos,
                mode,
            )?;
            Ok((scalar, SimdBackend::Scalar))
        }
    }
}
