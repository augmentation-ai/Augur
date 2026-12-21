// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Per-layer sparse FFN row predictor and gated SwiGLU/GeGLU matrix-vector execution engine.

use crate::format::{IndexError, IndexView, Result};
use std::cmp::Ordering;

/// Gated FFN nonlinearity variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationKind {
    SwiGlu,
    GeGlu,
}

#[inline]
fn activate(kind: ActivationKind, x: f32) -> f32 {
    match kind {
        ActivationKind::SwiGlu => x / (1.0 + (-x).exp()),
        ActivationKind::GeGlu => {
            // Fast standard tanh-approximation GeLU matching transformer FFN inference.
            let c = 0.797_884_6_f32; // sqrt(2 / pi)
            let inner = c * (x + 0.044_715_f32 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }
    }
}

/// Borrowed row-major gated FFN weights shaped `[ffn_dim][hidden_dim]` per projection.
///
/// Storing `w_down_t` transposed by neuron row allows sparse evaluation to touch only the
/// predicted active rows sequentially across `w_gate`, `w_up`, and `w_down_t`.
#[derive(Clone, Copy, Debug)]
pub struct FfnWeightsRef<'a> {
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub w_gate: &'a [f32],
    pub w_up: &'a [f32],
    pub w_down_t: &'a [f32],
}

impl<'a> FfnWeightsRef<'a> {
    /// Validates matrix dimensions and returns a weight view.
    pub fn new(
        hidden_dim: usize,
        ffn_dim: usize,
        w_gate: &'a [f32],
        w_up: &'a [f32],
        w_down_t: &'a [f32],
    ) -> Result<Self> {
        let expected = hidden_dim
            .checked_mul(ffn_dim)
            .ok_or(IndexError::TooLarge)?;
        if hidden_dim == 0
            || ffn_dim == 0
            || w_gate.len() != expected
            || w_up.len() != expected
            || w_down_t.len() != expected
        {
            return Err(IndexError::InvalidFormat("FFN weight slice length mismatch"));
        }
        Ok(Self {
            hidden_dim,
            ffn_dim,
            w_gate,
            w_up,
            w_down_t,
        })
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (chunks_a, rem_a) = a.as_chunks::<4>();
    let (chunks_b, rem_b) = b.as_chunks::<4>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut rem = 0.0f32;
    for (&xa, &xb) in rem_a.iter().zip(rem_b.iter()) {
        rem += xa * xb;
    }
    (s0 + s1) + (s2 + s3) + rem
}

#[inline]
fn saxpy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    let (chunks_d, rem_d) = dst.as_chunks_mut::<4>();
    let (chunks_s, rem_s) = src.as_chunks::<4>();
    for (cd, cs) in chunks_d.iter_mut().zip(chunks_s.iter()) {
        cd[0] += cs[0] * scale;
        cd[1] += cs[1] * scale;
        cd[2] += cs[2] * scale;
        cd[3] += cs[3] * scale;
    }
    for (d, &s) in rem_d.iter_mut().zip(rem_s.iter()) {
        *d += s * scale;
    }
}

/// Predicts active FFN neuron row indices for `(layer, domain_id, x)` bounded to `min_active..=max_active`.
///
/// Combines quantized low-rank predictor scores with domain hot-neuron bitmasks, selects top rows
/// deterministically (`(score desc, row asc)`), and returns active indices sorted ascending.
pub fn predict_active_rows(
    view: IndexView<'_>,
    layer: usize,
    domain_id: u32,
    x: &[f32],
    min_active: usize,
    max_active: usize,
) -> Result<Vec<usize>> {
    let hdr = view.header();
    if layer >= hdr.num_layers as usize {
        return Err(IndexError::InvalidArgs("layer out of bounds"));
    }
    let hidden = hdr.hidden_dim as usize;
    let ffn_dim = hdr.ffn_dim as usize;
    let rank = hdr.rank as usize;
    if x.len() != hidden || x.iter().any(|v| !v.is_finite()) {
        return Err(IndexError::InvalidArgs("invalid input hidden vector"));
    }
    if min_active == 0 || min_active > max_active || max_active > ffn_dim {
        return Err(IndexError::InvalidArgs("invalid min_active/max_active bounds"));
    }
    if min_active == ffn_dim {
        return Ok((0..ffn_dim).collect());
    }

    // Step 1: z[r] = down_scale * sum_i(P_down[r][i] * x[i]) in f64 to avoid intermediate f32 overflow.
    let down_scale = f64::from(view.down_scale(layer));
    let mut z = vec![0.0f64; rank];
    for (r, zr) in z.iter_mut().enumerate() {
        let row = view
            .p_down_row(layer, r)
            .ok_or(IndexError::InvalidFormat("missing p_down row"))?;
        let mut acc = 0.0f64;
        for (&w_byte, &xv) in row.iter().zip(x.iter()) {
            let w_i8 = w_byte as i8;
            acc += f64::from(w_i8) * f64::from(xv);
        }
        let val = acc * down_scale;
        if !val.is_finite() {
            return Err(IndexError::InvalidArgs("non-finite predictor intermediate"));
        }
        *zr = val;
    }

    // Step 2: score[j] = up_scale * sum_r(z[r] * P_up[r][j]) + domain_hot_bonus(j)
    let up_scale = f64::from(view.up_scale(layer));
    let mut scores = vec![0.0f64; ffn_dim];
    for (r, &zr) in z.iter().enumerate() {
        let zr_scaled = zr * up_scale;
        let p_up = view
            .p_up_row(layer, r)
            .ok_or(IndexError::InvalidFormat("missing p_up row"))?;
        for (sc, &w_byte) in scores.iter_mut().zip(p_up.iter()) {
            let w_i8 = w_byte as i8;
            *sc += zr_scaled * f64::from(w_i8);
        }
    }

    let mut max_score = 0.0f64;
    for &s in &scores {
        if !s.is_finite() {
            return Err(IndexError::InvalidArgs("non-finite predictor score"));
        }
        if s > max_score {
            max_score = s;
        }
    }
    let hot_bonus = max_score.max(1.0) * 16.0;
    if !hot_bonus.is_finite() {
        return Err(IndexError::InvalidArgs("non-finite hot bonus"));
    }

    if let Some(dom_slot) = view.find_domain_slot(domain_id) {
        if let Some(mask) = view.bitmask_bytes(layer, dom_slot) {
            for (word_idx, &chunk) in mask.as_chunks::<8>().0.iter().enumerate() {
                let mut word = u64::from_le_bytes(chunk);
                let base_row = word_idx * 64;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    let row = base_row + tz;
                    if row < ffn_dim {
                        scores[row] += hot_bonus;
                        if !scores[row].is_finite() {
                            return Err(IndexError::InvalidArgs("non-finite predictor score"));
                        }
                    }
                    word &= word - 1;
                }
            }
        }
    }

    // Step 3: deterministic O(N) top-K selection with (score desc, row asc) tie-breaker.
    let mut scored: Vec<(f64, usize)> = scores
        .iter()
        .enumerate()
        .map(|(idx, &sc)| (sc, idx))
        .collect();
    let cmp_desc = |a: &(f64, usize), b: &(f64, usize)| -> Ordering {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    };
    if max_active < ffn_dim {
        scored.select_nth_unstable_by(max_active, cmp_desc);
        scored.truncate(max_active);
    }
    scored.sort_unstable_by(cmp_desc);

    let mut keep = min_active;
    while keep < scored.len() && scored[keep].0 > 0.0 {
        keep += 1;
    }
    let mut active: Vec<usize> = scored[..keep].iter().map(|&(_, idx)| idx).collect();
    active.sort_unstable();
    Ok(active)
}

/// Evaluates exact dense gated FFN over all rows into `out` (`len == hidden_dim`).
pub fn ffn_dense_into(
    weights: &FfnWeightsRef<'_>,
    x: &[f32],
    kind: ActivationKind,
    out: &mut [f32],
) -> Result<()> {
    let h = weights.hidden_dim;
    if x.len() != h || out.len() != h {
        return Err(IndexError::InvalidArgs("vector length mismatch with hidden_dim"));
    }
    out.fill(0.0);
    for row in 0..weights.ffn_dim {
        let off = row * h;
        let g = dot_f32(&weights.w_gate[off..off + h], x);
        let u = dot_f32(&weights.w_up[off..off + h], x);
        let coeff = activate(kind, g) * u;
        saxpy_f32(out, &weights.w_down_t[off..off + h], coeff);
    }
    Ok(())
}

/// Evaluates sparse gated FFN over `active_rows` only into `out` (`len == hidden_dim`).
pub fn ffn_sparse_into(
    weights: &FfnWeightsRef<'_>,
    x: &[f32],
    active_rows: &[usize],
    kind: ActivationKind,
    out: &mut [f32],
) -> Result<()> {
    let h = weights.hidden_dim;
    if x.len() != h || out.len() != h {
        return Err(IndexError::InvalidArgs("vector length mismatch with hidden_dim"));
    }
    out.fill(0.0);
    for &row in active_rows {
        if row >= weights.ffn_dim {
            return Err(IndexError::InvalidArgs("active row index out of ffn_dim bounds"));
        }
        let off = row * h;
        let g = dot_f32(&weights.w_gate[off..off + h], x);
        let u = dot_f32(&weights.w_up[off..off + h], x);
        let coeff = activate(kind, g) * u;
        saxpy_f32(out, &weights.w_down_t[off..off + h], coeff);
    }
    Ok(())
}

/// Computes cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() || a.is_empty() {
        return Err(IndexError::InvalidArgs("cosine_similarity length mismatch"));
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(IndexError::InvalidArgs("non-finite element in cosine_similarity"));
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        return Ok(if na == 0.0 && nb == 0.0 { 1.0 } else { 0.0 });
    }
    Ok((dot / denom) as f32)
}

/// Computes maximum elementwise absolute difference between two equal-length vectors.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(IndexError::InvalidArgs("max_abs_diff length mismatch"));
    }
    let mut max_d = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(IndexError::InvalidArgs("non-finite element in max_abs_diff"));
        }
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
    }
    Ok(max_d)
}
