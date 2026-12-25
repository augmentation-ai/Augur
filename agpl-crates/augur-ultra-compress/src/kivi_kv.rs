// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Sub-4-bit KIVI Asymmetric KV-Cache Compression with FP16 Attention Sinks,
//! range unpacking (`unpack_range`), and exact `truncate`.
//!
//! - Keys: Per-channel group quantization (`group = 64` tokens along sequence axis).
//! - Values: Per-token quantization (`along kv_dim` axis) at 2 or 4 bits.
//! - Attention Sinks + Residual Tail remain in unquantized IEEE binary16.

use crate::f16::{f16_to_f32, f32_to_f16};
use crate::ModelGeometry26B;

pub const KIVI_GROUP_TOKENS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    Fp16,
    Q8_0,
    KiviQ4,
    KiviQ2,
}

impl KvQuantMode {
    pub fn bits_per_elem(self) -> f64 {
        match self {
            KvQuantMode::Fp16 => 16.0,
            KvQuantMode::Q8_0 => 8.5,
            KvQuantMode::KiviQ4 => 4.25,
            KvQuantMode::KiviQ2 => 2.125,
        }
    }
}

#[derive(Debug, Clone)]
struct KChannelChunk {
    k_scales_f16: Vec<u16>,
    k_zeros_f16: Vec<u16>,
    k_codes: Vec<u8>,
    v_scales_f16: Vec<u16>,
    v_zeros_f16: Vec<u16>,
    v_codes: Vec<u8>,
    bits: u8,
}

impl KChannelChunk {
    fn byte_len(&self) -> usize {
        (self.k_scales_f16.len() + self.k_zeros_f16.len() + self.v_scales_f16.len() + self.v_zeros_f16.len())
            * 2
            + self.k_codes.len()
            + self.v_codes.len()
    }
}

#[derive(Debug, Clone)]
pub struct KiviLayerCache {
    pub kv_dim: usize,
    pub sink_len: usize,
    pub mode: KvQuantMode,
    sink_k_f16: Vec<u16>,
    sink_v_f16: Vec<u16>,
    sink_count: usize,
    chunks: Vec<KChannelChunk>,
    res_k_f16: Vec<u16>,
    res_v_f16: Vec<u16>,
    res_count: usize,
    pub total_tokens: usize,
}

impl KiviLayerCache {
    pub fn new(kv_dim: usize, sink_len: usize, mode: KvQuantMode) -> Self {
        Self {
            kv_dim,
            sink_len,
            mode,
            sink_k_f16: Vec::new(),
            sink_v_f16: Vec::new(),
            sink_count: 0,
            chunks: Vec::new(),
            res_k_f16: Vec::new(),
            res_v_f16: Vec::new(),
            res_count: 0,
            total_tokens: 0,
        }
    }

    pub fn memory_bytes(&self) -> usize {
        let fp16_elems = self.sink_k_f16.len()
            + self.sink_v_f16.len()
            + self.res_k_f16.len()
            + self.res_v_f16.len();
        let chunk_bytes: usize = self.chunks.iter().map(KChannelChunk::byte_len).sum();
        fp16_elems * 2 + chunk_bytes
    }

    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        assert_eq!(k.len(), self.kv_dim);
        assert_eq!(v.len(), self.kv_dim);
        if self.sink_count < self.sink_len {
            self.sink_k_f16.extend(k.iter().copied().map(f32_to_f16));
            self.sink_v_f16.extend(v.iter().copied().map(f32_to_f16));
            self.sink_count += 1;
            self.total_tokens += 1;
            return;
        }
        self.res_k_f16.extend(k.iter().copied().map(f32_to_f16));
        self.res_v_f16.extend(v.iter().copied().map(f32_to_f16));
        self.res_count += 1;
        self.total_tokens += 1;

        if self.mode != KvQuantMode::Fp16 && self.res_count == KIVI_GROUP_TOKENS {
            self.compact_residual();
        }
    }

    fn compact_residual(&mut self) {
        let d = self.kv_dim;
        let bits: u8 = match self.mode {
            KvQuantMode::KiviQ2 => 2,
            KvQuantMode::KiviQ4 => 4,
            KvQuantMode::Q8_0 => 8,
            KvQuantMode::Fp16 => return,
        };
        let qmax = ((1u32 << bits) - 1) as f32;

        let mut k_scales = Vec::with_capacity(d);
        let mut k_zeros = Vec::with_capacity(d);
        let k_bytes_per_ch = (KIVI_GROUP_TOKENS * (bits as usize)).div_ceil(8);
        let mut k_codes = vec![0u8; d * k_bytes_per_ch];

        for c in 0..d {
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for t in 0..KIVI_GROUP_TOKENS {
                let x = f16_to_f32(self.res_k_f16[t * d + c]);
                vmin = vmin.min(x);
                vmax = vmax.max(x);
            }
            let scale = if vmax > vmin { (vmax - vmin) / qmax } else { 0.0 };
            let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            k_scales.push(f32_to_f16(scale));
            k_zeros.push(f32_to_f16(vmin));

            let ch_off = c * k_bytes_per_ch;
            let eff_min = f16_to_f32(k_zeros[c]);
            for t in 0..KIVI_GROUP_TOKENS {
                let x = f16_to_f32(self.res_k_f16[t * d + c]);
                let q = ((x - eff_min) * inv_s).round().clamp(0.0, qmax) as u8;
                pack_code(&mut k_codes[ch_off..ch_off + k_bytes_per_ch], t, q, bits);
            }
        }

        let mut v_scales = Vec::with_capacity(KIVI_GROUP_TOKENS);
        let mut v_zeros = Vec::with_capacity(KIVI_GROUP_TOKENS);
        let v_bytes_per_tok = (d * (bits as usize)).div_ceil(8);
        let mut v_codes = vec![0u8; KIVI_GROUP_TOKENS * v_bytes_per_tok];

        for t in 0..KIVI_GROUP_TOKENS {
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for c in 0..d {
                let x = f16_to_f32(self.res_v_f16[t * d + c]);
                vmin = vmin.min(x);
                vmax = vmax.max(x);
            }
            let scale = if vmax > vmin { (vmax - vmin) / qmax } else { 0.0 };
            let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            v_scales.push(f32_to_f16(scale));
            v_zeros.push(f32_to_f16(vmin));

            let t_off = t * v_bytes_per_tok;
            let eff_min = f16_to_f32(v_zeros[t]);
            for c in 0..d {
                let x = f16_to_f32(self.res_v_f16[t * d + c]);
                let q = ((x - eff_min) * inv_s).round().clamp(0.0, qmax) as u8;
                pack_code(&mut v_codes[t_off..t_off + v_bytes_per_tok], c, q, bits);
            }
        }

        self.chunks.push(KChannelChunk {
            k_scales_f16: k_scales,
            k_zeros_f16: k_zeros,
            k_codes,
            v_scales_f16: v_scales,
            v_zeros_f16: v_zeros,
            v_codes,
            bits,
        });
        self.res_k_f16.clear();
        self.res_v_f16.clear();
        self.res_count = 0;
    }

    pub fn unpack_range(&self, start: usize, end: usize) -> (Vec<f32>, Vec<f32>) {
        let hi = end.min(self.total_tokens);
        let lo = start.min(hi);
        let count = hi - lo;
        let mut ks = Vec::with_capacity(count * self.kv_dim);
        let mut vs = Vec::with_capacity(count * self.kv_dim);
        for pos in lo..hi {
            let (k, v) = self.get_token_kv(pos);
            ks.extend_from_slice(&k);
            vs.extend_from_slice(&v);
        }
        (ks, vs)
    }

    pub fn truncate(&mut self, keep: usize) {
        if keep >= self.total_tokens {
            return;
        }
        let d = self.kv_dim;
        if keep <= self.sink_count {
            self.sink_k_f16.truncate(keep * d);
            self.sink_v_f16.truncate(keep * d);
            self.sink_count = keep;
            self.chunks.clear();
            self.res_k_f16.clear();
            self.res_v_f16.clear();
            self.res_count = 0;
            self.total_tokens = keep;
            return;
        }
        let body_keep = keep - self.sink_count;
        let full_chunks_keep = body_keep / KIVI_GROUP_TOKENS;
        if full_chunks_keep < self.chunks.len() {
            let chunk_start_pos = self.sink_count + full_chunks_keep * KIVI_GROUP_TOKENS;
            let mut new_rk = Vec::with_capacity((keep - chunk_start_pos) * d);
            let mut new_rv = Vec::with_capacity((keep - chunk_start_pos) * d);
            for pos in chunk_start_pos..keep {
                let (k, v) = self.get_token_kv(pos);
                new_rk.extend(k.into_iter().map(f32_to_f16));
                new_rv.extend(v.into_iter().map(f32_to_f16));
            }
            self.chunks.truncate(full_chunks_keep);
            self.res_k_f16 = new_rk;
            self.res_v_f16 = new_rv;
            self.res_count = keep - chunk_start_pos;
        } else {
            let keep_res = body_keep - self.chunks.len() * KIVI_GROUP_TOKENS;
            self.res_k_f16.truncate(keep_res * d);
            self.res_v_f16.truncate(keep_res * d);
            self.res_count = keep_res;
        }
        self.total_tokens = keep;
    }

    pub fn get_token_kv(&self, pos: usize) -> (Vec<f32>, Vec<f32>) {
        assert!(pos < self.total_tokens);
        let d = self.kv_dim;
        if pos < self.sink_count {
            let off = pos * d;
            let k = self.sink_k_f16[off..off + d].iter().copied().map(f16_to_f32).collect();
            let v = self.sink_v_f16[off..off + d].iter().copied().map(f16_to_f32).collect();
            return (k, v);
        }
        let body_pos = pos - self.sink_count;
        let chunk_toks = self.chunks.len() * KIVI_GROUP_TOKENS;
        if body_pos < chunk_toks {
            let chunk = &self.chunks[body_pos / KIVI_GROUP_TOKENS];
            let t = body_pos % KIVI_GROUP_TOKENS;
            let k_bpc = (KIVI_GROUP_TOKENS * (chunk.bits as usize)).div_ceil(8);
            let v_bpt = (d * (chunk.bits as usize)).div_ceil(8);

            let mut k = vec![0.0f32; d];
            for c in 0..d {
                let s = f16_to_f32(chunk.k_scales_f16[c]);
                let z = f16_to_f32(chunk.k_zeros_f16[c]);
                let q = unpack_code(&chunk.k_codes[c * k_bpc..(c + 1) * k_bpc], t, chunk.bits) as f32;
                k[c] = z + q * s;
            }
            let vs = f16_to_f32(chunk.v_scales_f16[t]);
            let vz = f16_to_f32(chunk.v_zeros_f16[t]);
            let vslice = &chunk.v_codes[t * v_bpt..(t + 1) * v_bpt];
            let mut v = vec![0.0f32; d];
            for c in 0..d {
                let q = unpack_code(vslice, c, chunk.bits) as f32;
                v[c] = vz + q * vs;
            }
            return (k, v);
        }
        let r_idx = (body_pos - chunk_toks) * d;
        let k = self.res_k_f16[r_idx..r_idx + d].iter().copied().map(f16_to_f32).collect();
        let v = self.res_v_f16[r_idx..r_idx + d].iter().copied().map(f16_to_f32).collect();
        (k, v)
    }

    pub fn attention(&self, q: &[f32]) -> Vec<f32> {
        let d = self.kv_dim;
        assert_eq!(q.len(), d);
        if self.total_tokens == 0 {
            return vec![0.0f32; d];
        }
        let inv_sqrt = 1.0 / (d as f32).sqrt();
        let mut scores = Vec::with_capacity(self.total_tokens);
        let mut vals = Vec::with_capacity(self.total_tokens);
        for pos in 0..self.total_tokens {
            let (k, v) = self.get_token_kv(pos);
            let mut dot = 0.0f32;
            for i in 0..d {
                dot += q[i] * k[i];
            }
            scores.push(dot * inv_sqrt);
            vals.push(v);
        }
        let mut max_s = f32::NEG_INFINITY;
        for &s in &scores {
            max_s = max_s.max(s);
        }
        let mut exps = Vec::with_capacity(scores.len());
        let mut sum_e = 0.0f32;
        for s in scores {
            let e = (s - max_s).exp();
            exps.push(e);
            sum_e += e;
        }
        let mut out = vec![0.0f32; d];
        let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 1.0 };
        for (w, v) in exps.into_iter().zip(vals) {
            let p = w * inv;
            for c in 0..d {
                out[c] += p * v[c];
            }
        }
        out
    }
}

#[inline]
fn pack_code(buf: &mut [u8], idx: usize, code: u8, bits: u8) {
    match bits {
        2 => {
            let b = idx / 4;
            let sh = (idx % 4) * 2;
            buf[b] |= (code & 3) << sh;
        }
        4 => {
            let b = idx / 2;
            let sh = (idx % 2) * 4;
            buf[b] |= (code & 0x0f) << sh;
        }
        8 => buf[idx] = code,
        _ => unreachable!(),
    }
}

#[inline]
fn unpack_code(buf: &[u8], idx: usize, bits: u8) -> u8 {
    match bits {
        2 => (buf[idx / 4] >> ((idx % 4) * 2)) & 3,
        4 => (buf[idx / 2] >> ((idx % 2) * 4)) & 0x0f,
        8 => buf[idx],
        _ => unreachable!(),
    }
}

/// Analytical KV memory footprint for Gemma-4-26B-A4B geometry at `seq_len`.
pub fn kv_footprint_bytes_for_26b(
    geom: &ModelGeometry26B,
    seq_len: usize,
    mode: KvQuantMode,
    respect_sliding_window: bool,
) -> u64 {
    let eff_sliding_tokens = if respect_sliding_window {
        seq_len.min(geom.sliding_window)
    } else {
        seq_len
    };
    let sliding_elems = (geom.sliding_layers as u64)
        * (eff_sliding_tokens as u64)
        * (geom.sliding_kv_heads as u64)
        * (geom.sliding_head_dim as u64)
        * 2;
    let full_elems = (geom.full_layers as u64)
        * (seq_len as u64)
        * (geom.full_kv_heads as u64)
        * (geom.full_head_dim as u64)
        * 2;
    let total_elems = sliding_elems + full_elems;
    ((total_elems as f64) * (mode.bits_per_elem() / 8.0)) as u64
}
