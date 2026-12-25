// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Clean-room AGPL-3.0-only Mixed-Precision Sub-2-Bit MoE Quantization & Hadamard Kernels.
//!
//! - Fast Walsh-Hadamard Transform (`H_32`) + deterministic orthogonal Rademacher sign flips
//! - `WhtQ1_75` (`1.75 bpw`, 56 B / 256 weights): 5-trit/byte base-243 ternary in WHT domain + 4x64 sub-scales
//! - `WhtQ2_25` (`2.25 bpw`, 72 B / 256 weights): non-uniform 2-bit Gaussian Lloyd-Max codebook in WHT domain
//! - `Q4_0` baseline (`4.50 bpw`, 144 B / 256 weights) for hot experts / dense / attention
//! - Activation-weighted calibration (`CalibStats`) + hot/cold expert tiering (`MixedPrecisionMoeLayer`)

use crate::f16::{f16_to_f32, f32_to_f16};

pub const WHT_BLOCK: usize = 32;
pub const SUPER_BLOCK: usize = 256;

/// Symmetric 2-bit Gaussian optimal Lloyd-Max centroids (normalized variance 1.0).
pub const LLOYD_MAX_2BIT: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];

/// Precomputed powers of 3 for base-243 5-trit decoding (`trit in {0, 1, 2} -> {-1, 0, +1}`).
pub const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Clean-room 64-entry 4D spherical/D4 lattice VQ codebook (`6 bits per 4 weights = 1.50 bpw` payload):
/// - 16 vertices of normalized `(+/-1, +/-1, +/-1, +/-1)` (radius sqrt(4)=2 -> norm 1.0 scaled by 0.82)
/// -  8 axis vertices `(+-2, 0, 0, 0)` & permutations (outliers along axes)
/// - 40 half-shifted shells (`+-1.5, +-0.5, +-0.5, +-0.5` weighted to unit rms)
const fn build_vq4_64_codebook() -> [[f32; 4]; 64] {
    let mut cb = [[0.0f32; 4]; 64];
    let mut idx = 0usize;
    // 0..16: (+/-0.82, +/-0.82, +/-0.82, +/-0.82)
    let mut m = 0usize;
    while m < 16 {
        let mut d = 0usize;
        while d < 4 {
            cb[idx][d] = if (m >> d) & 1 == 1 { 0.82 } else { -0.82 };
            d += 1;
        }
        idx += 1;
        m += 1;
    }
    // 16..24: 8 axis peaks (+/-1.85 on one coordinate)
    let mut axis = 0usize;
    while axis < 4 {
        let mut s = 0usize;
        while s < 2 {
            let mut v = [0.0f32; 4];
            v[axis] = if s == 0 { 1.85 } else { -1.85 };
            cb[idx] = v;
            idx += 1;
            s += 1;
        }
        axis += 1;
    }
    // 24..64: 40 asymmetric 1-heavy shells: pick dominant coord (0..4) + sign of heavy (+-1.55) +
    // Subset of 5 opposite/aligned minor patterns (+/-0.55)
    let minor: [[f32; 3]; 5] = [
        [0.55, 0.55, 0.55],
        [-0.55, -0.55, -0.55],
        [0.55, -0.55, 0.55],
        [-0.55, 0.55, -0.55],
        [0.55, 0.55, -0.55],
    ];
    let mut dom = 0usize;
    while dom < 4 {
        let mut s = 0usize;
        while s < 2 {
            let heavy = if s == 0 { 1.55 } else { -1.55 };
            let mut p = 0usize;
            while p < 5 {
                let mut v = [0.0f32; 4];
                let mut mi = 0usize;
                let mut d = 0usize;
                while d < 4 {
                    if d == dom {
                        v[d] = heavy;
                    } else {
                        v[d] = minor[p][mi];
                        mi += 1;
                    }
                    d += 1;
                }
                cb[idx] = v;
                idx += 1;
                p += 1;
            }
            s += 1;
        }
        dom += 1;
    }
    cb
}

const LUT_VQ4_64: [[f32; 4]; 64] = build_vq4_64_codebook();

/// Precomputed 256-entry 5-trit decode table (`byte -> [t0, t1, t2, t3, t4]` in `{-1, 0, +1}`).
const LUT_BASE243: [[f32; 5]; 256] = {
    let mut t = [[0.0f32; 5]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut rem = b;
        let mut k = 0usize;
        while k < 5 {
            t[b][k] = ((rem % 3) as i32 - 1) as f32;
            rem /= 3;
            k += 1;
        }
        b += 1;
    }
    t
};

const LUT_LLOYD2: [[f32; 4]; 256] = {
    let mut t = [[0.0f32; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut k = 0usize;
        while k < 4 {
            t[b][k] = LLOYD_MAX_2BIT[(b >> (k * 2)) & 3];
            k += 1;
        }
        b += 1;
    }
    t
};

#[inline]
fn dot_wht175_superblock(bytes52: &[u8], qs: [f64; 4], sup: f64, x_sb: &[f32]) -> f64 {
    let mut trits_padded = [0.0f32; 260];
    for (b_i, &byte) in bytes52.iter().take(52).enumerate() {
        let vals = LUT_BASE243[byte as usize];
        let base = b_i * 5;
        trits_padded[base] = vals[0];
        trits_padded[base + 1] = vals[1];
        trits_padded[base + 2] = vals[2];
        trits_padded[base + 3] = vals[3];
        trits_padded[base + 4] = vals[4];
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_wht175_sb_avx2(&trits_padded, &qs, sup, x_sb) };
        }
    }
    let mut total = 0.0f64;
    for g in 0..4 {
        if qs[g] > 0.0 {
            let start = g * 64;
            let mut gsum = 0.0f32;
            let mut k = 0usize;
            while k < 64 {
                gsum += trits_padded[start + k] * x_sb[start + k]
                    + trits_padded[start + k + 1] * x_sb[start + k + 1]
                    + trits_padded[start + k + 2] * x_sb[start + k + 2]
                    + trits_padded[start + k + 3] * x_sb[start + k + 3];
                k += 4;
            }
            total += (gsum as f64) * sup * qs[g];
        }
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_wht175_sb_avx2(trits_padded: &[f32; 260], qs: &[f64; 4], sup: f64, x_sb: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let tp = trits_padded.as_ptr();
        let xp = x_sb.as_ptr();
        let mut total = 0.0f64;
        for g in 0..4 {
            if qs[g] == 0.0 {
                continue;
            }
            let mut acc = _mm256_setzero_ps();
            let off = g * 64;
            for k in 0..8 {
                let wv = _mm256_loadu_ps(tp.add(off + k * 8));
                let xv = _mm256_loadu_ps(xp.add(off + k * 8));
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            let hi = _mm256_extractf128_ps(acc, 1);
            let lo = _mm256_castps256_ps128(acc);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            let shuf2 = _mm_movehl_ps(s2, s2);
            let s1 = _mm_add_ss(s2, shuf2);
            total += (_mm_cvtss_f32(s1) as f64) * sup * qs[g];
        }
        total
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantTier {
    Q4_0,
    WhtQ2_25,
    WhtQ1_75,
    WhtQ1_56,
}

impl QuantTier {
    pub fn nominal_bpw(self) -> f64 {
        match self {
            QuantTier::Q4_0 => 4.5,
            QuantTier::WhtQ2_25 => 2.25,
            QuantTier::WhtQ1_75 => 1.75,
            QuantTier::WhtQ1_56 => 1.5625,
        }
    }
}

#[inline]
pub fn rademacher_sign(block_seed: u64, idx: usize) -> f32 {
    let mut z = block_seed
        .wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    if (z & 1) == 0 { 1.0 } else { -1.0 }
}

/// Orthogonal normalized Fast Walsh-Hadamard Transform over 32 floats with Rademacher signs.
/// Because `D H_32` applied as `H_32 (D x)` is orthogonal (`||y|| == ||x||` and `<Hx, Hw> == <x, w>`),
/// calling `fwht_block_32` with the exact same `block_seed` transforms BOTH activations and weights into
/// the shared incoherent Hadamard domain.
#[inline]
pub fn fwht_block_32(v: &mut [f32], block_seed: u64) {
    assert!(v.len() >= 32);
    for i in 0..32 {
        v[i] *= rademacher_sign(block_seed, i);
    }
    let mut h = 1;
    while h < 32 {
        let step = h * 2;
        let mut i = 0;
        while i < 32 {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    const INV_SQRT_32: f32 = 0.176_776_7; // 1 / sqrt(32)
    for x in v.iter_mut() {
        *x *= INV_SQRT_32;
    }
}

/// Transform an activation vector into coherent `SUPER_BLOCK`-aligned WHT domain.
pub fn fwht_transform_vec(x: &[f32], row_seed: u64) -> Vec<f32> {
    let active_blocks = x.len().div_ceil(WHT_BLOCK) * WHT_BLOCK;
    let padded = x.len().div_ceil(SUPER_BLOCK) * SUPER_BLOCK;
    let mut out = vec![0.0f32; padded];
    out[..x.len()].copy_from_slice(x);
    for (blk_idx, chunk) in out[..active_blocks].as_chunks_mut::<WHT_BLOCK>().0.iter_mut().enumerate() {
        fwht_block_32(chunk, row_seed.wrapping_add(blk_idx as u64));
    }
    out
}

/// Calibration stats gathered from Augur tool/reasoning activation traces.
#[derive(Debug, Clone)]
pub struct CalibStats {
    pub expert_hits: Vec<Vec<u64>>,
    pub col_energy: Vec<f64>,
    pub samples: u64,
}

impl CalibStats {
    pub fn new(num_layers: usize, num_experts: usize, hidden: usize) -> Self {
        Self {
            expert_hits: vec![vec![0; num_experts]; num_layers],
            col_energy: vec![1.0; hidden],
            samples: 0,
        }
    }

    pub fn observe_trace(&mut self, layer: usize, chosen_experts: &[usize], x: &[f32]) {
        if layer < self.expert_hits.len() {
            for &eid in chosen_experts {
                if eid < self.expert_hits[layer].len() {
                    self.expert_hits[layer][eid] += 1;
                }
            }
        }
        let n = self.col_energy.len().min(x.len());
        if self.samples == 0 {
            for v in self.col_energy.iter_mut() {
                *v = 0.0;
            }
        }
        self.samples += 1;
        for i in 0..n {
            let val = x[i] as f64;
            self.col_energy[i] += val * val;
        }
    }

    /// Assign hot experts (top `hot_fraction` by routed hit count) to `Q4_0`, remainder to `cold_tier`.
    pub fn assign_expert_tiers(&self, layer: usize, hot_fraction: f64, cold_tier: QuantTier) -> Vec<QuantTier> {
        let n = self.expert_hits.get(layer).map_or(0, Vec::len);
        if n == 0 {
            return Vec::new();
        }
        let hot_count = ((n as f64) * hot_fraction.clamp(0.0, 1.0)).ceil() as usize;
        let mut order: Vec<(usize, u64)> = self.expert_hits[layer]
            .iter()
            .copied()
            .enumerate()
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut tiers = vec![cold_tier; n];
        for &(eid, hits) in order.iter().take(hot_count) {
            if hits > 0 {
                tiers[eid] = QuantTier::Q4_0;
            }
        }
        tiers
    }

    pub fn diag_weights(&self, cols: usize) -> Vec<f32> {
        let denom = self.samples.max(1) as f64;
        (0..cols)
            .map(|c| {
                let e = *self.col_energy.get(c).unwrap_or(&1.0) / denom;
                (e.max(1e-6) as f32).sqrt()
            })
            .collect()
    }
}

/// 50-byte superblock (`1.5625 bpw` = 50 * 8 / 256) encoding 256 Hadamard-domain sparse binary weights:
/// `[0..2)`: f16 super_scale, `[2..34)`: 32 bytes sign bits (+1 / -1), `[34..50)`: 16 bytes pairwise
/// active mask (128 pairs: 1 = keep pair in `{-1, +1}`, 0 = zero pruned pair).
pub const WHT_Q1_56_BLOCK_BYTES: usize = 50;

/// 56-byte superblock (`1.75 bpw`) encoding 256 Hadamard-domain ternary weights:
/// `[0..2)`: f16 super_scale, `[2..4)`: four 4-bit unsigned sub-block scales (per 64 weights),
/// `[4..56)`: 52 base-243 bytes (`5` trits/byte -> `260` capacity >= `256` trits in `{-1, 0, +1}`).
pub const WHT_Q1_75_BLOCK_BYTES: usize = 56;

/// 72-byte superblock (`2.25 bpw`) encoding 256 Hadamard-domain 2-bit Lloyd-Max weights:
/// `[0..2)`: f16 super_scale, `[2..8)`: 48 bits (`8 x 6-bit` unsigned sub-scales per 32 weights),
/// `[8..72)`: 64 bytes (`4` 2-bit codes/byte).
pub const WHT_Q2_25_BLOCK_BYTES: usize = 72;

/// 18-byte `Q4_0` block per 32 weights (`4.5 bpw`).
pub const Q4_0_BLOCK_BYTES: usize = 18;

#[derive(Debug, Clone)]
pub struct PackedQuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_cols: usize,
    pub tier: QuantTier,
    pub row_seed: u64,
    pub data: Vec<u8>,
}

impl PackedQuantMatrix {
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    pub fn effective_bpw(&self) -> f64 {
        let n = (self.rows * self.cols).max(1) as f64;
        (self.data.len() as f64 * 8.0) / n
    }
}

fn encode_base243_256_trits(trits: &[i8; 256], out52: &mut [u8]) {
    debug_assert_eq!(out52.len(), 52);
    for g in 0..51 {
        let base = g * 5;
        let mut b = 0u16;
        for k in 0..5 {
            let u = (trits[base + k] + 1) as u16; // {-1,0,1} -> {0,1,2}
            b += u * (POW3[k] as u16);
        }
        out52[g] = b as u8;
    }
    // Final 1 trit at index 255
    out52[51] = (trits[255] + 1) as u8;
}

#[inline]
fn decode_base243_trit(bytes52: &[u8], idx: usize) -> f32 {
    let g = idx / 5;
    let k = idx % 5;
    let b = bytes52[g];
    let digit = (b / POW3[k]) % 3;
    (digit as i32 - 1) as f32
}

/// Quantize a weight matrix (`rows x cols`) cleanly into the target tier with optional activation weights.
pub fn quantize_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    tier: QuantTier,
    row_seed: u64,
    calib_col_weights: Option<&[f32]>,
) -> PackedQuantMatrix {
    assert_eq!(weights.len(), rows * cols);
    let align = match tier {
        QuantTier::Q4_0 => WHT_BLOCK,
        QuantTier::WhtQ2_25 | QuantTier::WhtQ1_75 | QuantTier::WhtQ1_56 => SUPER_BLOCK,
    };
    let padded_cols = cols.div_ceil(align) * align;
    let sb_count = padded_cols / align;
    let block_bytes = match tier {
        QuantTier::Q4_0 => Q4_0_BLOCK_BYTES,
        QuantTier::WhtQ2_25 => WHT_Q2_25_BLOCK_BYTES,
        QuantTier::WhtQ1_75 => WHT_Q1_75_BLOCK_BYTES,
        QuantTier::WhtQ1_56 => WHT_Q1_56_BLOCK_BYTES,
    };
    let mut data = vec![0u8; rows * sb_count * block_bytes];

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        match tier {
            QuantTier::Q4_0 => {
                let mut buf = [0.0f32; 32];
                for b in 0..sb_count {
                    let start = b * 32;
                    let end = (start + 32).min(cols);
                    buf.fill(0.0);
                    if start < end {
                        buf[..(end - start)].copy_from_slice(&row[start..end]);
                    }
                    let mut amax = 0.0f32;
                    for &v in &buf {
                        amax = amax.max(v.abs());
                    }
                    let d = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    let off = (r * sb_count + b) * Q4_0_BLOCK_BYTES;
                    let d16 = f32_to_f16(d);
                    data[off..off + 2].copy_from_slice(&d16.to_le_bytes());
                    let mut q = [0u8; 32];
                    for i in 0..32 {
                        let qi = (buf[i] * inv_d).round().clamp(-8.0, 7.0) as i32;
                        q[i] = (qi + 8) as u8;
                    }
                    for j in 0..16 {
                        data[off + 2 + j] = (q[2 * j] & 0x0f) | ((q[2 * j + 1] & 0x0f) << 4);
                    }
                }
            }
            QuantTier::WhtQ1_75 => {
                let mut sb_buf = [0.0f32; 256];
                let mut act_w = [1.0f32; 256];
                for sb in 0..sb_count {
                    let start = sb * 256;
                    let end = (start + 256).min(cols);
                    sb_buf.fill(0.0);
                    act_w.fill(1.0);
                    if start < end {
                        sb_buf[..(end - start)].copy_from_slice(&row[start..end]);
                        if let Some(cw) = calib_col_weights {
                            // H_32 mixes all 32 elements uniformly inside each 32-block, so preserve
                            // block-level activation sensitivity by taking RMS weight per 32-block.
                            for sub in 0..8 {
                                let b0 = start + sub * 32;
                                let b1 = (b0 + 32).min(cols);
                                let blk_w = if b0 < b1 {
                                    let sum_sq: f32 = (b0..b1)
                                        .map(|idx| {
                                            let wv = cw.get(idx).copied().unwrap_or(1.0);
                                            wv * wv
                                        })
                                        .sum();
                                    (sum_sq / ((b1 - b0) as f32)).sqrt().max(0.1)
                                } else {
                                    1.0
                                };
                                for j in 0..32 {
                                    act_w[sub * 32 + j] = blk_w;
                                }
                            }
                        }
                    }
                    // Apply WHT per 32-element subblock
                    for sub in 0..8 {
                        let blk_id = sb * 8 + sub;
                        fwht_block_32(
                            &mut sb_buf[sub * 32..(sub + 1) * 32],
                            row_seed.wrapping_add(blk_id as u64),
                        );
                    }
                    // Activation-weighted optimal scales for 4 sub-groups of 64 weights
                    let mut sub_scales = [0.0f32; 4];
                    let mut max_sub = 0.0f32;
                    let mut trits = [0i8; 256];
                    for g in 0..4 {
                        let gslice = &sb_buf[g * 64..(g + 1) * 64];
                        let wslice = &act_w[g * 64..(g + 1) * 64];
                        // Weighted absmax + mean ternary threshold search
                        let mut amax = 0.0f32;
                        let mut wsum = 0.0f64;
                        let mut norm = 0.0f64;
                        for idx in 0..64 {
                            let val = gslice[idx];
                            let wt = wslice[idx] as f64;
                            amax = amax.max(val.abs());
                            wsum += wt * (val.abs() as f64);
                            norm += wt;
                        }
                        let base_t = if amax > 0.0 {
                            ((wsum / norm.max(1e-6)) as f32 * 0.65).max(amax * 0.30)
                        } else {
                            0.0
                        };
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for idx in 0..64 {
                            let v = gslice[idx];
                            let wt = (wslice[idx] * wslice[idx]) as f64;
                            let t: i8 = if v > base_t { 1 } else if v < -base_t { -1 } else { 0 };
                            trits[g * 64 + idx] = t;
                            if t != 0 {
                                num += wt * (v as f64) * (t as f64);
                                den += wt;
                            }
                        }
                        let s = if den > 0.0 { (num / den).max(0.0) as f32 } else { 0.0 };
                        sub_scales[g] = s;
                        max_sub = max_sub.max(s);
                    }
                    let super_scale = if max_sub > 0.0 { max_sub / 15.0 } else { 0.0 };
                    let inv_sup = if super_scale > 0.0 { 1.0 / super_scale } else { 0.0 };
                    let mut q_scales = [0u8; 4];
                    for g in 0..4 {
                        let qs = (sub_scales[g] * inv_sup).round().clamp(0.0, 15.0) as u8;
                        q_scales[g] = qs;
                    }
                    let off = (r * sb_count + sb) * WHT_Q1_75_BLOCK_BYTES;
                    let s16 = f32_to_f16(super_scale);
                    data[off..off + 2].copy_from_slice(&s16.to_le_bytes());
                    data[off + 2] = (q_scales[0] & 0x0f) | ((q_scales[1] & 0x0f) << 4);
                    data[off + 3] = (q_scales[2] & 0x0f) | ((q_scales[3] & 0x0f) << 4);
                    encode_base243_256_trits(&trits, &mut data[off + 4..off + 56]);
                }
            }
            QuantTier::WhtQ2_25 => {
                let mut sb_buf = [0.0f32; 256];
                for sb in 0..sb_count {
                    let start = sb * 256;
                    let end = (start + 256).min(cols);
                    sb_buf.fill(0.0);
                    if start < end {
                        sb_buf[..(end - start)].copy_from_slice(&row[start..end]);
                    }
                    for sub in 0..8 {
                        let blk_id = sb * 8 + sub;
                        fwht_block_32(
                            &mut sb_buf[sub * 32..(sub + 1) * 32],
                            row_seed.wrapping_add(blk_id as u64),
                        );
                    }
                    let mut sub_scales = [0.0f32; 8];
                    let mut max_sub = 0.0f32;
                    let mut codes = [0u8; 256];
                    for sub in 0..8 {
                        let sl = &sb_buf[sub * 32..(sub + 1) * 32];
                        let rms = (sl.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
                        sub_scales[sub] = rms;
                        max_sub = max_sub.max(rms);
                    }
                    let super_scale = if max_sub > 0.0 { max_sub / 63.0 } else { 0.0 };
                    let inv_sup = if super_scale > 0.0 { 1.0 / super_scale } else { 0.0 };
                    let mut q_scales = [0u8; 8];
                    for sub in 0..8 {
                        let qs = (sub_scales[sub] * inv_sup).round().clamp(1.0, 63.0) as u8;
                        let qs = if max_sub == 0.0 { 0 } else { qs };
                        q_scales[sub] = qs;
                        let eff_s = super_scale * (qs as f32);
                        let inv_s = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
                        for i in 0..32 {
                            let val = sl_at(&sb_buf, sub * 32 + i) * inv_s;
                            // Nearest Lloyd-Max centroid of {-1.5104, -0.4528, 0.4528, 1.5104}
                            let c: u8 = if val < -0.9816 {
                                0
                            } else if val < 0.0 {
                                1
                            } else if val < 0.9816 {
                                2
                            } else {
                                3
                            };
                            codes[sub * 32 + i] = c;
                        }
                    }
                    let off = (r * sb_count + sb) * WHT_Q2_25_BLOCK_BYTES;
                    data[off..off + 2].copy_from_slice(&f32_to_f16(super_scale).to_le_bytes());
                    // Pack 8 x 6-bit scales = 48 bits into data[off+2..off+8]
                    let mut acc: u64 = 0;
                    for (sub, &qs) in q_scales.iter().enumerate() {
                        acc |= ((qs & 0x3f) as u64) << (sub * 6);
                    }
                    data[off + 2..off + 8].copy_from_slice(&acc.to_le_bytes()[..6]);
                    for j in 0..64 {
                        let b = (codes[4 * j] & 3)
                            | ((codes[4 * j + 1] & 3) << 2)
                            | ((codes[4 * j + 2] & 3) << 4)
                            | ((codes[4 * j + 3] & 3) << 6);
                        data[off + 8 + j] = b;
                    }
                }
            }
            QuantTier::WhtQ1_56 => {
                // 50 bytes / 256 weights = 1.5625 bpw:
                // [0..2): f16 super_scale, [2..50): 48 bytes packing 64 x 6-bit VQ4 codebook indices
                let mut sb_buf = [0.0f32; 256];
                for sb in 0..sb_count {
                    let start = sb * 256;
                    let end = (start + 256).min(cols);
                    sb_buf.fill(0.0);
                    if start < end {
                        sb_buf[..(end - start)].copy_from_slice(&row[start..end]);
                    }
                    for sub in 0..8 {
                        let blk_id = sb * 8 + sub;
                        fwht_block_32(
                            &mut sb_buf[sub * 32..(sub + 1) * 32],
                            row_seed.wrapping_add(blk_id as u64),
                        );
                    }
                    let rms = (sb_buf.iter().map(|v| v * v).sum::<f32>() / 256.0).sqrt();
                    let inv_rms = if rms > 0.0 { 1.0 / rms } else { 0.0 };
                    let mut idxs = [0u8; 64];
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for v_i in 0..64 {
                        let x0 = sb_buf[v_i * 4] * inv_rms;
                        let x1 = sb_buf[v_i * 4 + 1] * inv_rms;
                        let x2 = sb_buf[v_i * 4 + 2] * inv_rms;
                        let x3 = sb_buf[v_i * 4 + 3] * inv_rms;
                        let mut best_c = 0usize;
                        let mut best_err = f32::INFINITY;
                        for (c_i, c) in LUT_VQ4_64.iter().enumerate() {
                            let d0 = x0 - c[0];
                            let d1 = x1 - c[1];
                            let d2 = x2 - c[2];
                            let d3 = x3 - c[3];
                            let err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                            if err < best_err {
                                best_err = err;
                                best_c = c_i;
                            }
                        }
                        idxs[v_i] = best_c as u8;
                        let cw = LUT_VQ4_64[best_c];
                        // In H_32 Hadamard space each 32-block shares activation variance uniformly;
                        // compute unweighted least-squares scale in transformed coordinates so scale is exact.
                        for k in 0..4 {
                            let orig_v = sb_buf[v_i * 4 + k] as f64;
                            let code_v = cw[k] as f64;
                            num += orig_v * code_v;
                            den += code_v * code_v;
                        }
                    }
                    let opt_scale = if den > 0.0 { (num / den).max(0.0) as f32 } else { rms };
                    let off = (r * sb_count + sb) * WHT_Q1_56_BLOCK_BYTES;
                    data[off..off + 2].copy_from_slice(&f32_to_f16(opt_scale).to_le_bytes());
                    // Pack 64 x 6-bit values = 48 bytes (groups of 4 indices -> 3 bytes)
                    for g in 0..16 {
                        let c0 = (idxs[4 * g] & 0x3f) as u32;
                        let c1 = (idxs[4 * g + 1] & 0x3f) as u32;
                        let c2 = (idxs[4 * g + 2] & 0x3f) as u32;
                        let c3 = (idxs[4 * g + 3] & 0x3f) as u32;
                        let word = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
                        data[off + 2 + g * 3] = (word & 0xff) as u8;
                        data[off + 2 + g * 3 + 1] = ((word >> 8) & 0xff) as u8;
                        data[off + 2 + g * 3 + 2] = ((word >> 16) & 0xff) as u8;
                    }
                }
            }
        }
    }

    PackedQuantMatrix {
        rows,
        cols,
        padded_cols,
        tier,
        row_seed,
        data,
    }
}

#[inline]
fn sl_at(buf: &[f32; 256], i: usize) -> f32 {
    buf[i]
}

/// Dequantize any PackedQuantMatrix back to dense `rows * cols` `f32` (used for parity & error checks).
pub fn dequantize_matrix(mat: &PackedQuantMatrix) -> Vec<f32> {
    let mut out = vec![0.0f32; mat.rows * mat.cols];
    let align = match mat.tier {
        QuantTier::Q4_0 => WHT_BLOCK,
        QuantTier::WhtQ2_25 | QuantTier::WhtQ1_75 | QuantTier::WhtQ1_56 => SUPER_BLOCK,
    };
    let sb_count = mat.padded_cols / align;
    let block_bytes = match mat.tier {
        QuantTier::Q4_0 => Q4_0_BLOCK_BYTES,
        QuantTier::WhtQ2_25 => WHT_Q2_25_BLOCK_BYTES,
        QuantTier::WhtQ1_75 => WHT_Q1_75_BLOCK_BYTES,
        QuantTier::WhtQ1_56 => WHT_Q1_56_BLOCK_BYTES,
    };

    for r in 0..mat.rows {
        match mat.tier {
            QuantTier::Q4_0 => {
                for b in 0..sb_count {
                    let off = (r * sb_count + b) * block_bytes;
                    let d = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]]));
                    for j in 0..16 {
                        let byte = mat.data[off + 2 + j];
                        let q0 = ((byte & 0x0f) as i32) - 8;
                        let q1 = (((byte >> 4) & 0x0f) as i32) - 8;
                        let c0 = b * 32 + 2 * j;
                        let c1 = c0 + 1;
                        if c0 < mat.cols {
                            out[r * mat.cols + c0] = (q0 as f32) * d;
                        }
                        if c1 < mat.cols {
                            out[r * mat.cols + c1] = (q1 as f32) * d;
                        }
                    }
                }
            }
            QuantTier::WhtQ1_75 => {
                let mut sb_buf = [0.0f32; 256];
                for sb in 0..sb_count {
                    let off = (r * sb_count + sb) * block_bytes;
                    let sup = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]]));
                    let qs = [
                        mat.data[off + 2] & 0x0f,
                        (mat.data[off + 2] >> 4) & 0x0f,
                        mat.data[off + 3] & 0x0f,
                        (mat.data[off + 3] >> 4) & 0x0f,
                    ];
                    let bytes52 = &mat.data[off + 4..off + 56];
                    for g in 0..4 {
                        let eff_s = sup * (qs[g] as f32);
                        for k in 0..64 {
                            let i = g * 64 + k;
                            sb_buf[i] = decode_base243_trit(bytes52, i) * eff_s;
                        }
                    }
                    for sub in 0..8 {
                        let arr = &mut sb_buf[sub * 32..(sub + 1) * 32];
                        // Inverse = H_32 then D.
                        const INV_SQRT_32: f32 = 0.176_776_7;
                        let mut h = 1;
                        while h < 32 {
                            let step = h * 2;
                            let mut i = 0;
                            while i < 32 {
                                for j in i..i + h {
                                    let a = arr[j];
                                    let b = arr[j + h];
                                    arr[j] = a + b;
                                    arr[j + h] = a - b;
                                }
                                i += step;
                            }
                            h = step;
                        }
                        let seed = mat.row_seed.wrapping_add((sb * 8 + sub) as u64);
                        for i in 0..32 {
                            arr[i] *= INV_SQRT_32 * rademacher_sign(seed, i);
                        }
                    }
                    let start = sb * 256;
                    let end = (start + 256).min(mat.cols);
                    if start < end {
                        out[r * mat.cols + start..r * mat.cols + end]
                            .copy_from_slice(&sb_buf[..(end - start)]);
                    }
                }
            }
            QuantTier::WhtQ2_25 => {
                let mut sb_buf = [0.0f32; 256];
                for sb in 0..sb_count {
                    let off = (r * sb_count + sb) * block_bytes;
                    let sup = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]]));
                    let mut le8 = [0u8; 8];
                    le8[..6].copy_from_slice(&mat.data[off + 2..off + 8]);
                    let acc = u64::from_le_bytes(le8);
                    for sub in 0..8 {
                        let qs = ((acc >> (sub * 6)) & 0x3f) as f32;
                        let eff_s = sup * qs;
                        for j in 0..8 {
                            let b = mat.data[off + 8 + sub * 8 + j];
                            for k in 0..4 {
                                let c = ((b >> (k * 2)) & 3) as usize;
                                sb_buf[sub * 32 + j * 4 + k] = LLOYD_MAX_2BIT[c] * eff_s;
                            }
                        }
                    }
                    for sub in 0..8 {
                        let arr = &mut sb_buf[sub * 32..(sub + 1) * 32];
                        const INV_SQRT_32: f32 = 0.176_776_7;
                        let mut h = 1;
                        while h < 32 {
                            let step = h * 2;
                            let mut i = 0;
                            while i < 32 {
                                for j in i..i + h {
                                    let a = arr[j];
                                    let b = arr[j + h];
                                    arr[j] = a + b;
                                    arr[j + h] = a - b;
                                }
                                i += step;
                            }
                            h = step;
                        }
                        let seed = mat.row_seed.wrapping_add((sb * 8 + sub) as u64);
                        for i in 0..32 {
                            arr[i] *= INV_SQRT_32 * rademacher_sign(seed, i);
                        }
                    }
                    let start = sb * 256;
                    let end = (start + 256).min(mat.cols);
                    if start < end {
                        out[r * mat.cols + start..r * mat.cols + end]
                            .copy_from_slice(&sb_buf[..(end - start)]);
                    }
                }
            }
            QuantTier::WhtQ1_56 => {
                let mut sb_buf = [0.0f32; 256];
                for sb in 0..sb_count {
                    let off = (r * sb_count + sb) * block_bytes;
                    let scale = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]]));
                    let pk = &mat.data[off + 2..off + 50];
                    for g in 0..16 {
                        let word = (pk[g * 3] as u32)
                            | ((pk[g * 3 + 1] as u32) << 8)
                            | ((pk[g * 3 + 2] as u32) << 16);
                        for j in 0..4 {
                            let ci = ((word >> (j * 6)) & 0x3f) as usize;
                            let v = LUT_VQ4_64[ci];
                            let dst = (g * 4 + j) * 4;
                            sb_buf[dst] = v[0] * scale;
                            sb_buf[dst + 1] = v[1] * scale;
                            sb_buf[dst + 2] = v[2] * scale;
                            sb_buf[dst + 3] = v[3] * scale;
                        }
                    }
                    for sub in 0..8 {
                        let arr = &mut sb_buf[sub * 32..(sub + 1) * 32];
                        const INV_SQRT_32: f32 = 0.176_776_7;
                        let mut h = 1;
                        while h < 32 {
                            let step = h * 2;
                            let mut i = 0;
                            while i < 32 {
                                for j in i..i + h {
                                    let a = arr[j];
                                    let b = arr[j + h];
                                    arr[j] = a + b;
                                    arr[j + h] = a - b;
                                }
                                i += step;
                            }
                            h = step;
                        }
                        let seed = mat.row_seed.wrapping_add((sb * 8 + sub) as u64);
                        for i in 0..32 {
                            arr[i] *= INV_SQRT_32 * rademacher_sign(seed, i);
                        }
                    }
                    let start = sb * 256;
                    let end = (start + 256).min(mat.cols);
                    if start < end {
                        out[r * mat.cols + start..r * mat.cols + end]
                            .copy_from_slice(&sb_buf[..(end - start)]);
                    }
                }
            }
        }
    }
    out
}

/// Fast SIMD-capable matvec computing `y = W * x` directly from compressed representation.
/// For `WhtQ1_75` and `WhtQ2_25`, applies `fwht_transform_vec` ONCE to `x` and operates in the
/// Hadamard domain with ZERO runtime inverse-WHT on weight tensors.
pub fn matvec_packed(mat: &PackedQuantMatrix, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), mat.cols);
    let mut y = vec![0.0f32; mat.rows];
    match mat.tier {
        QuantTier::Q4_0 => {
            let mut xp = vec![0.0f32; mat.padded_cols];
            xp[..x.len()].copy_from_slice(x);
            let sb_count = mat.padded_cols / WHT_BLOCK;
            for r in 0..mat.rows {
                let mut sum = 0.0f64;
                for b in 0..sb_count {
                    let off = (r * sb_count + b) * Q4_0_BLOCK_BYTES;
                    let d = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]])) as f64;
                    let xblk = &xp[b * 32..(b + 1) * 32];
                    let bsum = dot_q4_32(&mat.data[off + 2..off + 18], xblk);
                    sum += bsum * d;
                }
                y[r] = sum as f32;
            }
        }
        QuantTier::WhtQ1_75 => {
            let x_wht = fwht_transform_vec(x, mat.row_seed);
            let sb_count = mat.padded_cols / SUPER_BLOCK;
            for r in 0..mat.rows {
                let mut sum = 0.0f64;
                for sb in 0..sb_count {
                    let off = (r * sb_count + sb) * WHT_Q1_75_BLOCK_BYTES;
                    let sup = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]])) as f64;
                    if sup == 0.0 {
                        continue;
                    }
                    let qs = [
                        (mat.data[off + 2] & 0x0f) as f64,
                        ((mat.data[off + 2] >> 4) & 0x0f) as f64,
                        (mat.data[off + 3] & 0x0f) as f64,
                        ((mat.data[off + 3] >> 4) & 0x0f) as f64,
                    ];
                    let bytes52 = &mat.data[off + 4..off + 56];
                    let x_sb = &x_wht[sb * 256..(sb + 1) * 256];
                    sum += dot_wht175_superblock(bytes52, qs, sup, x_sb);
                }
                y[r] = sum as f32;
            }
        }
        QuantTier::WhtQ2_25 => {
            let x_wht = fwht_transform_vec(x, mat.row_seed);
            let sb_count = mat.padded_cols / SUPER_BLOCK;
            for r in 0..mat.rows {
                let mut sum = 0.0f64;
                for sb in 0..sb_count {
                    let off = (r * sb_count + sb) * WHT_Q2_25_BLOCK_BYTES;
                    let sup = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]])) as f64;
                    if sup == 0.0 {
                        continue;
                    }
                    let mut le8 = [0u8; 8];
                    le8[..6].copy_from_slice(&mat.data[off + 2..off + 8]);
                    let acc = u64::from_le_bytes(le8);
                    let x_sb = &x_wht[sb * 256..(sb + 1) * 256];
                    sum += dot_wht225_superblock(&mat.data[off + 8..off + 72], acc, sup, x_sb);
                }
                y[r] = sum as f32;
            }
        }
        QuantTier::WhtQ1_56 => {
            let x_wht = fwht_transform_vec(x, mat.row_seed);
            let sb_count = mat.padded_cols / SUPER_BLOCK;
            for r in 0..mat.rows {
                let mut sum = 0.0f64;
                for sb in 0..sb_count {
                    let off = (r * sb_count + sb) * WHT_Q1_56_BLOCK_BYTES;
                    let scale = f16_to_f32(u16::from_le_bytes([mat.data[off], mat.data[off + 1]])) as f64;
                    if scale == 0.0 {
                        continue;
                    }
                    let x_sb = &x_wht[sb * 256..(sb + 1) * 256];
                    sum += dot_wht156_superblock(
                        &mat.data[off + 2..off + 50],
                        scale,
                        x_sb,
                    );
                }
                y[r] = sum as f32;
            }
        }
    }
    y
}

#[inline]
fn dot_wht156_superblock(pk48: &[u8], scale: f64, x_sb: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_wht156_sb_avx2(pk48, scale, x_sb) };
        }
    }
    let mut acc = 0.0f32;
    for g in 0..16 {
        let word = (pk48[g * 3] as u32)
            | ((pk48[g * 3 + 1] as u32) << 8)
            | ((pk48[g * 3 + 2] as u32) << 16);
        let xbase = g * 16;
        for j in 0..4 {
            let v = LUT_VQ4_64[((word >> (j * 6)) & 0x3f) as usize];
            let xp = &x_sb[xbase + j * 4..xbase + j * 4 + 4];
            acc += v[0] * xp[0] + v[1] * xp[1] + v[2] * xp[2] + v[3] * xp[3];
        }
    }
    (acc as f64) * scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_wht156_sb_avx2(pk48: &[u8], scale: f64, x_sb: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let xp = x_sb.as_ptr();
        for g in 0..16 {
            let word = (*pk48.get_unchecked(g * 3) as u32)
                | ((*pk48.get_unchecked(g * 3 + 1) as u32) << 8)
                | ((*pk48.get_unchecked(g * 3 + 2) as u32) << 16);
            let c0 = LUT_VQ4_64.get_unchecked((word & 0x3f) as usize);
            let c1 = LUT_VQ4_64.get_unchecked(((word >> 6) & 0x3f) as usize);
            let c2 = LUT_VQ4_64.get_unchecked(((word >> 12) & 0x3f) as usize);
            let c3 = LUT_VQ4_64.get_unchecked(((word >> 18) & 0x3f) as usize);
            let w01 = _mm256_set_m128(_mm_loadu_ps(c1.as_ptr()), _mm_loadu_ps(c0.as_ptr()));
            let w23 = _mm256_set_m128(_mm_loadu_ps(c3.as_ptr()), _mm_loadu_ps(c2.as_ptr()));
            let x01 = _mm256_loadu_ps(xp.add(g * 16));
            let x23 = _mm256_loadu_ps(xp.add(g * 16 + 8));
            acc = _mm256_fmadd_ps(w01, x01, acc);
            acc = _mm256_fmadd_ps(w23, x23, acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(s2, s2);
        let s1 = _mm_add_ss(s2, shuf2);
        (_mm_cvtss_f32(s1) as f64) * scale
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_wht225_sb_avx2(bytes64: &[u8], acc_scales: u64, sup: f64, x_sb: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let mut unpacked = [0.0f32; 256];
        for (j, &b) in bytes64.iter().take(64).enumerate() {
            let vals = LUT_LLOYD2[b as usize];
            let base = j * 4;
            *unpacked.get_unchecked_mut(base) = vals[0];
            *unpacked.get_unchecked_mut(base + 1) = vals[1];
            *unpacked.get_unchecked_mut(base + 2) = vals[2];
            *unpacked.get_unchecked_mut(base + 3) = vals[3];
        }
        let up = unpacked.as_ptr();
        let xp = x_sb.as_ptr();
        let mut total = 0.0f64;
        for sub in 0..8 {
            let qs = ((acc_scales >> (sub * 6)) & 0x3f) as f64;
            if qs == 0.0 {
                continue;
            }
            let mut acc = _mm256_setzero_ps();
            let off = sub * 32;
            for k in 0..4 {
                let wv = _mm256_loadu_ps(up.add(off + k * 8));
                let xv = _mm256_loadu_ps(xp.add(off + k * 8));
                acc = _mm256_fmadd_ps(wv, xv, acc);
            }
            let hi = _mm256_extractf128_ps(acc, 1);
            let lo = _mm256_castps256_ps128(acc);
            let s4 = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, shuf);
            let shuf2 = _mm_movehl_ps(s2, s2);
            let s1 = _mm_add_ss(s2, shuf2);
            total += (_mm_cvtss_f32(s1) as f64) * sup * qs;
        }
        total
    }
}

#[inline]
fn dot_wht225_superblock(bytes64: &[u8], acc_scales: u64, sup: f64, x_sb: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_wht225_sb_avx2(bytes64, acc_scales, sup, x_sb) };
        }
    }
    let mut total = 0.0f64;
    for sub in 0..8 {
        let qs = ((acc_scales >> (sub * 6)) & 0x3f) as f64;
        if qs == 0.0 {
            continue;
        }
        let mut ssum = 0.0f64;
        for j in 0..8 {
            let vals = LUT_LLOYD2[bytes64[sub * 8 + j] as usize];
            let xb = &x_sb[sub * 32 + j * 4..sub * 32 + j * 4 + 4];
            ssum += (vals[0] * xb[0] + vals[1] * xb[1] + vals[2] * xb[2] + vals[3] * xb[3]) as f64;
        }
        total += ssum * sup * qs;
    }
    total
}

#[inline]
fn dot_q4_32(q16: &[u8], x32: &[f32]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_q4_32_avx2(q16, x32) };
        }
    }
    let mut sum = 0.0f64;
    for j in 0..16 {
        let byte = q16[j];
        let w0 = ((byte & 0x0f) as i32 - 8) as f64;
        let w1 = (((byte >> 4) & 0x0f) as i32 - 8) as f64;
        sum += w0 * (x32[2 * j] as f64) + w1 * (x32[2 * j + 1] as f64);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_q4_32_avx2(q16: &[u8], x32: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let mut unpacked = [0.0f32; 32];
        for j in 0..16 {
            let byte = *q16.get_unchecked(j);
            *unpacked.get_unchecked_mut(2 * j) = ((byte & 0x0f) as i32 - 8) as f32;
            *unpacked.get_unchecked_mut(2 * j + 1) = (((byte >> 4) & 0x0f) as i32 - 8) as f32;
        }
        let mut acc = _mm256_setzero_ps();
        let wp = unpacked.as_ptr();
        let xp = x32.as_ptr();
        for k in 0..4 {
            let wv = _mm256_loadu_ps(wp.add(k * 8));
            let xv = _mm256_loadu_ps(xp.add(k * 8));
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
        let hi = _mm256_extractf128_ps(acc, 1);
        let lo = _mm256_castps256_ps128(acc);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(s2, s2);
        let s1 = _mm_add_ss(s2, shuf2);
        _mm_cvtss_f32(s1) as f64
    }
}
