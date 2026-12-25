// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Hybrid Nemotron-H (nemotron_h) forward engine:
//! - Mamba-2 SSM layer: O(1) constant-size recurrent state (conv1d_state + ssm_state)
//! - GQA Attention layer: RoPE (standard + YaRN with exact f64 cos/sin) + KV cache
//! - Latent / Sparse MoE layer: top-k router + shared expert + O(1) mmap-streamed routed experts
//! - Exact naive f32 reference forward + centered f64 sampling (T=1e-38/1e-39 safe).

#[path = "neuron_fastpath.rs"]
pub mod neuron_fastpath;
use neuron_fastpath::{Expert, Runtime};

// Static dispatch keeps index lookups and all instrumentation out of the
// default dense layer and expert loops, including the reference kernel.
pub(crate) trait Kernel {
    fn selected(&mut self, _layer: usize, _expert: usize) {}
    fn sparse_hit(&self) {}
    fn reference(&self) -> bool { false }
    fn fast(&mut self) -> Option<&mut Runtime> { None }
}

/// Only installed for calibration. Selection counts are independent of
/// router weight, shared experts, prefetch hints and cached prefix state.
#[derive(Default)]
pub(crate) struct RoutingCounts(std::collections::BTreeMap<(usize, usize), u64>);

impl RoutingCounts {
    fn observe(&mut self, layer: usize, expert: usize) {
        let n = self.0.entry((layer, expert)).or_default();
        *n = n.saturating_add(1);
    }

    pub(crate) fn ranked(self) -> Vec<(usize, usize)> {
        let mut pairs: Vec<_> = self.0.into_iter().collect();
        pairs.sort_unstable_by_key(|&(key, n)| (std::cmp::Reverse(n), key));
        pairs.into_iter().take(256).map(|(key, _)| key).collect()
    }
}

#[test]
fn routing_counts_sort_by_frequency_then_pair_and_bound_output() {
    let mut counts = RoutingCounts::default();
    for i in (0..300).rev() {
        counts.observe(i / 100, i % 100);
    }
    counts.observe(2, 99);
    counts.observe(1, 80);
    counts.observe(2, 99);
    let ranked = counts.ranked();
    assert_eq!(ranked.len(), 256);
    assert_eq!(&ranked[..4], &[(2, 99), (1, 80), (0, 0), (0, 1)]);
    assert_eq!(ranked.last(), Some(&(2, 54)));
}

/// TRACE is chosen once per request. Untraced kernels have no per-expert
/// trace checks and the ordinary dense request path remains unchanged.
pub(crate) struct Observed<'a, const TRACE: bool> {
    pub runtime: Option<&'a mut Runtime>,
    pub sparse_hits: &'a std::sync::atomic::AtomicU64,
    pub counts: Option<&'a mut RoutingCounts>,
}

impl<const TRACE: bool> Kernel for Observed<'_, TRACE> {
    fn fast(&mut self) -> Option<&mut Runtime> {
        self.runtime.as_deref_mut()
    }

    fn selected(&mut self, layer: usize, expert: usize) {
        if TRACE {
            if let Some(counts) = &mut self.counts {
                counts.observe(layer, expert);
            }
        }
    }

    fn sparse_hit(&self) {
        self.sparse_hits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

struct Dense(bool);

impl Kernel for Dense {
    fn reference(&self) -> bool { self.0 }
}

impl Kernel for Runtime {
    fn fast(&mut self) -> Option<&mut Runtime> { Some(self) }
}

use std::f64::consts::PI;
use std::path::Path;

use crate::json::strict_json_parse;
use crate::mmap::ExpertMmapRegistry;
use crate::nvfp4::{dequantize_nvfp4_row, nvfp4_matvec, nvfp4_row_bytes, quantize_f32_to_nvfp4};
use crate::security::{validate_nvidia_nemotron_provenance, InferError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridBlockKind {
    Mamba2,
    Attention,
    Moe,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeScaling {
    Standard {
        theta_base: f64,
    },
    Yarn {
        theta_base: f64,
        factor: f64,
        original_max_position_embeddings: f64,
        beta_fast: f64,
        beta_slow: f64,
    },
}

#[derive(Debug, Clone)]
pub struct NemotronConfig {
    pub model_type: String,
    pub model_name: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub hybrid_override_pattern: String,
    // Mamba-2 SSM
    pub mamba_d_conv: usize,
    pub mamba_d_state: usize,
    // GQA Attention
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rope: RopeScaling,
    // Latent / Sparse MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
}

impl NemotronConfig {
    pub fn tiny_synthetic() -> Self {
        Self {
            model_type: "nemotron_h".to_string(),
            model_name: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4".to_string(),
            hidden_size: 32,
            vocab_size: 16,
            rms_norm_eps: 1e-5,
            hybrid_override_pattern: "MAE".to_string(),
            mamba_d_conv: 3,
            mamba_d_state: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            max_position_embeddings: 1024,
            rope: RopeScaling::Standard { theta_base: 10_000.0 },
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 32,
        }
    }

    pub fn parse_pattern(&self) -> Result<Vec<HybridBlockKind>> {
        if self.model_type != "nemotron_h" {
            return Err(InferError::policy(
                "invalid_model_type",
                format!("expected model_type='nemotron_h', got '{}'", self.model_type),
            ));
        }
        if self.hybrid_override_pattern.is_empty() {
            return Err(InferError::policy(
                "empty_hybrid_pattern",
                "hybrid_override_pattern must be non-empty",
            ));
        }
        let mut blocks = Vec::with_capacity(self.hybrid_override_pattern.len());
        for ch in self.hybrid_override_pattern.chars() {
            match ch {
                'M' => blocks.push(HybridBlockKind::Mamba2),
                'A' | '*' => blocks.push(HybridBlockKind::Attention),
                'E' => blocks.push(HybridBlockKind::Moe),
                other => {
                    return Err(InferError::policy(
                        "invalid_hybrid_block",
                        format!("unsupported hybrid_override_pattern char '{other}'"),
                    ));
                }
            }
        }
        Ok(blocks)
    }

    pub fn validate(&self) -> Result<Vec<HybridBlockKind>> {
        let blocks = self.parse_pattern()?;
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(16) {
            return Err(InferError::policy(
                "invalid_hidden_size",
                "hidden_size must be a non-zero multiple of 16 for NVFP4",
            ));
        }
        if self.vocab_size == 0
            || self.mamba_d_conv == 0
            || self.mamba_d_state == 0
            || self.max_position_embeddings == 0
        {
            return Err(InferError::policy(
                "invalid_dimensions",
                "vocab_size, mamba_d_conv, mamba_d_state, max_position_embeddings must be > 0",
            ));
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || self.num_attention_heads.checked_mul(self.head_dim) != Some(self.hidden_size)
        {
            return Err(InferError::policy(
                "invalid_gqa_config",
                "invalid GQA head dimensions",
            ));
        }
        if self.num_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.num_experts
            || self.moe_intermediate_size == 0
            || !self.moe_intermediate_size.is_multiple_of(16)
        {
            return Err(InferError::policy(
                "invalid_moe_config",
                "invalid MoE dimensions",
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(InferError::policy(
                "invalid_rms_norm_eps",
                format!("rms_norm_eps={} must be finite and > 0", self.rms_norm_eps),
            ));
        }
        match self.rope {
            RopeScaling::Standard { theta_base } => {
                if !theta_base.is_finite() || theta_base <= 1.0 {
                    return Err(InferError::policy(
                        "invalid_rope_config",
                        format!("theta_base={theta_base} must be finite and > 1"),
                    ));
                }
            }
            RopeScaling::Yarn {
                theta_base,
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            } => {
                if !theta_base.is_finite()
                    || theta_base <= 1.0
                    || !factor.is_finite()
                    || factor <= 0.0
                    || !original_max_position_embeddings.is_finite()
                    || original_max_position_embeddings <= 0.0
                    || !beta_fast.is_finite()
                    || beta_fast <= 0.0
                    || !beta_slow.is_finite()
                    || beta_slow <= 0.0
                {
                    return Err(InferError::policy(
                        "invalid_rope_config",
                        "invalid YaRN RoPE scaling parameters",
                    ));
                }
            }
        }
        Ok(blocks)
    }
}

#[derive(Debug, Clone)]
pub struct Nvfp4Linear {
    pub packed: Vec<u8>,
    pub scale: f32,
    pub rows: usize,
    pub cols: usize,
}

impl Nvfp4Linear {
    pub fn from_f32(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        let (packed, scale) = quantize_f32_to_nvfp4(weights, rows, cols)?;
        Ok(Self {
            packed,
            scale,
            rows,
            cols,
        })
    }

    pub fn forward(&self, x: &[f32], threads: usize) -> Result<Vec<f32>> {
        nvfp4_matvec(&self.packed, self.rows, self.cols, x, self.scale, threads)
    }

    pub fn forward_naive_f32(&self, x: &[f32]) -> Result<Vec<f32>> {
        if !self.scale.is_finite() {
            return Err(InferError::policy(
                "non_finite_nvfp4_scale",
                format!("non-finite NVFP4 scale={}", self.scale),
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(InferError::policy(
                "non_finite_input",
                "NVFP4 naive forward input contains non-finite value",
            ));
        }
        if x.len() != self.cols {
            return Err(InferError::policy(
                "nvfp4_x_len_mismatch",
                format!("x len {} != cols {}", x.len(), self.cols),
            ));
        }
        let rb = nvfp4_row_bytes(self.cols)?;
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = dequantize_nvfp4_row(&self.packed[r * rb..(r + 1) * rb], self.cols, self.scale)?;
            let mut acc = 0.0_f64;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += f64::from(w) * f64::from(xv);
            }
            out.push(acc as f32);
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(InferError::policy(
                "non_finite_nvfp4_output",
                "NVFP4 naive forward produced non-finite output",
            ));
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct Mamba2Weights {
    pub in_proj: Nvfp4Linear,
    pub b_proj: Nvfp4Linear,   // [d_state, hidden_size]
    pub c_proj: Nvfp4Linear,   // [d_state, hidden_size]
    pub dt_proj: Nvfp4Linear,  // [hidden_size, hidden_size]
    pub conv_weight: Vec<f32>, // [hidden_size, d_conv]
    pub a_log: Vec<f32>,       // [hidden_size]
    pub dt_bias: Vec<f32>,     // [hidden_size]
    pub d_skip: Vec<f32>,      // [hidden_size]
    pub norm_weight: Vec<f32>, // [hidden_size]
    pub out_proj: Nvfp4Linear,
}

#[derive(Debug, Clone)]
pub struct AttentionWeights {
    pub q_proj: Nvfp4Linear,
    pub k_proj: Nvfp4Linear,
    pub v_proj: Nvfp4Linear,
    pub o_proj: Nvfp4Linear,
}

#[derive(Debug, Clone)]
pub struct MoeWeights {
    pub router: Vec<f32>, // [num_experts, hidden_size]
    pub shared_up: Nvfp4Linear,
    pub shared_down: Nvfp4Linear,
    pub latent_down: Option<Nvfp4Linear>, // [latent_dim, hidden_size]
    pub latent_up: Option<Nvfp4Linear>,   // [hidden_size, latent_dim]
    pub routed_scaling_factor: f32,
    pub n_group: usize,
    pub topk_group: usize,
    pub norm_topk_prob: bool,
    pub e_score_correction_bias: Option<Vec<f32>>,
    pub expert_rel_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum BlockWeights {
    Mamba2(Mamba2Weights),
    Attention(AttentionWeights),
    Moe(MoeWeights),
}

#[derive(Debug, Clone)]
pub struct Mamba2State {
    pub conv_buf: Vec<f32>,   // [d_conv, hidden_size]
    pub b_conv_buf: Vec<f32>, // [d_conv, d_state]
    pub c_conv_buf: Vec<f32>, // [d_conv, d_state]
    pub ssm_state: Vec<f32>,  // [hidden_size, d_state]
    pub(crate) bound_pos: usize,
    pub(crate) bound_kv_digest: Option<String>,
    pub(crate) bound_state_digest: Option<String>,
}

pub(crate) fn compute_mamba_state_digest(st: &Mamba2State) -> String {
    let mut buf = Vec::with_capacity(
        (st.conv_buf.len() + st.b_conv_buf.len() + st.c_conv_buf.len() + st.ssm_state.len()) * 4
            + 32,
    );
    for slice in [
        st.conv_buf.as_slice(),
        st.b_conv_buf.as_slice(),
        st.c_conv_buf.as_slice(),
        st.ssm_state.as_slice(),
    ] {
        buf.extend_from_slice(&(slice.len() as u64).to_le_bytes());
        for &v in slice {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    crate::sha256::sha256_hex(&buf)
}

#[derive(Debug, Clone)]
pub struct KvCacheLayer {
    pub k_cache: Vec<f32>, // [seq, num_kv_heads * head_dim]
    pub v_cache: Vec<f32>, // [seq, num_kv_heads * head_dim]
}

#[derive(Debug, Clone)]
pub struct HybridState {
    pub pos: usize,
    pub mamba_states: Vec<Option<Mamba2State>>,
    pub kv_caches: Vec<Option<KvCacheLayer>>,
}

impl HybridState {
    pub fn new(cfg: &NemotronConfig, blocks: &[HybridBlockKind]) -> Self {
        let mut mamba_states = Vec::with_capacity(blocks.len());
        let mut kv_caches = Vec::with_capacity(blocks.len());
        for kind in blocks {
            match kind {
                HybridBlockKind::Mamba2 => {
                    mamba_states.push(Some(Mamba2State {
                        conv_buf: vec![0.0_f32; cfg.mamba_d_conv * cfg.hidden_size],
                        b_conv_buf: vec![0.0_f32; cfg.mamba_d_conv * cfg.mamba_d_state],
                        c_conv_buf: vec![0.0_f32; cfg.mamba_d_conv * cfg.mamba_d_state],
                        ssm_state: vec![0.0_f32; cfg.hidden_size * cfg.mamba_d_state],
                        bound_pos: 0,
                        bound_kv_digest: None,
                        bound_state_digest: None,
                    }));
                    kv_caches.push(None);
                }
                HybridBlockKind::Attention => {
                    mamba_states.push(None);
                    kv_caches.push(Some(KvCacheLayer {
                        k_cache: Vec::new(),
                        v_cache: Vec::new(),
                    }));
                }
                HybridBlockKind::Moe => {
                    mamba_states.push(None);
                    kv_caches.push(None);
                }
            }
        }
        Self {
            pos: 0,
            mamba_states,
            kv_caches,
        }
    }
}

pub struct NemotronModel {
    pub cfg: NemotronConfig,
    pub block_kinds: Vec<HybridBlockKind>,
    pub embed_tokens: Vec<f32>, // [vocab_size, hidden_size]
    pub norm_weights: Vec<Vec<f32>>,
    pub blocks: Vec<BlockWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: Nvfp4Linear,
    pub expert_registry: Option<ExpertMmapRegistry>,
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut sum_sq = 0.0_f64;
    for &v in x {
        sum_sq += f64::from(v) * f64::from(v);
    }
    let inv = (sum_sq / (x.len() as f64) + f64::from(eps)).sqrt().recip();
    x.iter()
        .zip(weight.iter())
        .map(|(&xv, &wv)| (f64::from(xv) * inv * f64::from(wv)) as f32)
        .collect()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

pub fn compute_rope_cos_sin_f64(
    head_dim: usize,
    pos: usize,
    rope: RopeScaling,
) -> (Vec<f64>, Vec<f64>) {
    compute_rope_cos_sin(head_dim, pos, rope)
}

fn compute_rope_cos_sin(head_dim: usize, pos: usize, rope: RopeScaling) -> (Vec<f64>, Vec<f64>) {
    let half = head_dim / 2;
    let mut cos_v = Vec::with_capacity(half);
    let mut sin_v = Vec::with_capacity(half);
    let p = pos as f64;
    let denom = head_dim as f64;

    match rope {
        RopeScaling::Standard { theta_base } => {
            for i in 0..half {
                let freq = 1.0_f64 / theta_base.powf((2 * i) as f64 / denom);
                let ang = p * freq;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
        RopeScaling::Yarn {
            theta_base,
            factor,
            original_max_position_embeddings,
            beta_fast,
            beta_slow,
        } => {
            let find_dim = |rot: f64| -> f64 {
                (denom * (original_max_position_embeddings / (rot * 2.0 * PI)).ln())
                    / (2.0 * theta_base.ln())
            };
            let low = find_dim(beta_fast).floor().max(0.0);
            let high = find_dim(beta_slow).ceil().min((head_dim - 1) as f64);
            let span = if (high - low).abs() < 1e-12 {
                0.001
            } else {
                high - low
            };
            for i in 0..half {
                let pos_freq = theta_base.powf((2 * i) as f64 / denom);
                let inv_extrap = 1.0 / pos_freq;
                let inv_interp = 1.0 / (factor * pos_freq);
                let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
                let extrap_factor = 1.0 - ramp;
                let freq = inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor;
                let ang = p * freq;
                cos_v.push(ang.cos());
                sin_v.push(ang.sin());
            }
        }
    }
    (cos_v, sin_v)
}

fn apply_rope_inplace(vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, rope: RopeScaling) {
    let half = head_dim / 2;
    let (cos_v, sin_v) = compute_rope_cos_sin(head_dim, pos, rope);
    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = f64::from(vec[base + i]);
            let x1 = f64::from(vec[base + i + half]);
            let c = cos_v[i];
            let s = sin_v[i];
            vec[base + i] = (x0 * c - x1 * s) as f32;
            vec[base + i + half] = (x0 * s + x1 * c) as f32;
        }
    }
}

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_v = logits
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f64> = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (f64::from(v) - f64::from(max_v)).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 {
        for e in &mut exps {
            *e /= sum;
        }
    }
    exps
}

/// Centered f64 sampling: handles ultra-small temperatures (T=1e-38 / 1e-39) cleanly without Inf/NaN.
pub fn sample_token_centered(logits: &[f32], temperature: f64, u_unit: f64) -> Result<usize> {
    if logits.is_empty() {
        return Err(InferError::policy("empty_logits", "cannot sample from empty logits"));
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::policy(
            "invalid_temperature",
            format!("invalid temperature={temperature}"),
        ));
    }
    if !u_unit.is_finite() {
        return Err(InferError::policy(
            "invalid_u_unit",
            format!("invalid non-finite u_unit={u_unit}"),
        ));
    }
    if temperature == 0.0 {
        // Greedy argmax only at exact temperature == 0.0
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return Ok(best_idx);
    }

    let max_l = logits
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        return Err(InferError::policy(
            "no_finite_logits",
            "cannot sample when all logits are non-finite",
        ));
    }
    let max_f64 = f64::from(max_l);

    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &l in logits {
        let diff = f64::from(l) - max_f64;
        let scaled = diff / temperature;
        let p = if scaled < -745.0 { 0.0 } else { scaled.exp() };
        probs.push(p);
        sum += p;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return sample_token_centered(logits, 0.0, u_unit);
    }
    let target = u_unit.clamp(0.0, 0.999999999999) * sum;
    let mut cdf = 0.0_f64;
    let mut last_nonzero = 0_usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i;
        }
        cdf += p;
        if p > 0.0 && cdf > target {
            return Ok(i);
        }
    }
    Ok(last_nonzero)
}

#[derive(Debug, Clone)]
pub struct SimpleTokenizer {
    pub vocab: Vec<String>,
}

/// The pack stores ordered literal tokens. Narrow a sorted ID range by
/// successive UTF-8 bytes, retaining the longest complete token.
pub(crate) struct PackIndex<'a> {
    pub tokenizer: &'a SimpleTokenizer,
    ids: Vec<usize>,
    unknown: Option<usize>,
    pub chat_markers: bool,
}

impl<'a> PackIndex<'a> {
    pub fn new(tokenizer: &'a SimpleTokenizer) -> Self {
        let v = &tokenizer.vocab;
        let mut ids: Vec<_> = (0..v.len()).filter(|&i| !v[i].is_empty()).collect();
        ids.sort_unstable_by(|&a, &b| v[a].cmp(&v[b]).then(a.cmp(&b)));
        let find = |s: &str| v.iter().position(|t| t == s);
        Self {
            tokenizer,
            ids,
            unknown: find("<unk>"),
            chat_markers: find("<|im_start|>").is_some() && find("<|im_end|>").is_some(),
        }
    }

    pub fn encode(&self, mut rest: &str, limit: usize) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        let vocab = &self.tokenizer.vocab;
        while !rest.is_empty() {
            if out.len() >= limit {
                return Err(context_error());
            }
            let mut range = self.ids.as_slice();
            let mut best = None;
            for (i, byte) in rest.bytes().enumerate() {
                let key = |&id: &usize| vocab[id].as_bytes().get(i).copied();
                let lo = range.partition_point(|id| key(id) < Some(byte));
                let hi = range.partition_point(|id| key(id) <= Some(byte));
                range = &range[lo..hi];
                let Some(&first) = range.first() else { break };
                if vocab[first].len() == i + 1 {
                    best = Some((first, i + 1));
                    if range.len() == 1 {
                        break;
                    }
                }
            }
            let (id, used) = match best {
                Some(pair) => pair,
                None => (
                    self.unknown.ok_or_else(|| {
                        InferError::policy("unencodable_prompt", "text outside pack vocabulary")
                    })?,
                    rest.chars().next().unwrap().len_utf8(),
                ),
            };
            out.push(id);
            rest = &rest[used..];
        }
        Ok(out)
    }
}

pub(crate) fn context_error() -> InferError {
    InferError::policy(
        "context_length_exceeded",
        "prompt and completion must fit the remaining context",
    )
}

impl SimpleTokenizer {
    pub fn try_encode(&self, text: &str) -> Result<Vec<usize>> {
        PackIndex::new(self).encode(text, usize::MAX)
    }

    /// Compatibility helper. Inference uses checked tokenization.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.try_encode(text).unwrap_or_default()
    }

    pub fn decode(&self, tokens: &[usize]) -> String {
        if self.vocab.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for &id in tokens {
            if let Some(tok) = self.vocab.get(id) {
                out.push_str(tok);
            }
        }
        out
    }
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn read_u32(&mut self) -> Result<u32> {
        let slice = self
            .buf
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| InferError::policy("corrupt_pack_weights", "unexpected EOF"))?;
        self.pos += 4;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let bits = self.read_u32()?;
        let val = f32::from_bits(bits);
        if !val.is_finite() {
            return Err(InferError::policy(
                "non_finite_pack_weight",
                "non-finite f32 weight in pack",
            ));
        }
        Ok(val)
    }

    fn read_f32_vec(&mut self, expected_len: usize) -> Result<Vec<f32>> {
        let len = self.read_u32()? as usize;
        if len != expected_len {
            return Err(InferError::policy(
                "pack_dim_mismatch",
                format!("weight vec len {len} != expected {expected_len}"),
            ));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }

    fn read_nvfp4(&mut self, expected_rows: usize, expected_cols: usize) -> Result<Nvfp4Linear> {
        let rows = self.read_u32()? as usize;
        let cols = self.read_u32()? as usize;
        if rows != expected_rows || cols != expected_cols {
            return Err(InferError::policy(
                "pack_dim_mismatch",
                format!("Nvfp4Linear [{rows},{cols}] != [{expected_rows},{expected_cols}]"),
            ));
        }
        let scale = self.read_f32()?;
        let packed_len = self.read_u32()? as usize;
        let expected_bytes = crate::nvfp4::nvfp4_matrix_bytes(rows, cols)?;
        if packed_len != expected_bytes {
            return Err(InferError::policy(
                "pack_dim_mismatch",
                format!("Nvfp4Linear packed len {packed_len} != expected {expected_bytes}"),
            ));
        }
        let packed = self
            .buf
            .get(self.pos..self.pos + packed_len)
            .ok_or_else(|| InferError::policy("corrupt_pack_weights", "truncated NVFP4 bytes"))?
            .to_vec();
        self.pos += packed_len;
        Ok(Nvfp4Linear {
            packed,
            scale,
            rows,
            cols,
        })
    }
}

pub fn encode_nvfp4_into(buf: &mut Vec<u8>, lin: &Nvfp4Linear) {
    buf.extend_from_slice(&(lin.rows as u32).to_le_bytes());
    buf.extend_from_slice(&(lin.cols as u32).to_le_bytes());
    buf.extend_from_slice(&lin.scale.to_le_bytes());
    buf.extend_from_slice(&(lin.packed.len() as u32).to_le_bytes());
    buf.extend_from_slice(&lin.packed);
}

pub fn encode_f32_vec_into(buf: &mut Vec<u8>, v: &[f32]) {
    buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

impl NemotronModel {
    pub fn load_verified_pack(pack_dir: &Path, expected_model: &str) -> Result<(Self, SimpleTokenizer)> {
        let mut reg = ExpertMmapRegistry::open(pack_dir)?;
        let (cfg, block_kinds, tokenizer) =
            reg.with_verified_expert("manifest.json", |manifest_bytes| {
                if manifest_bytes.len() > 4 * 1024 * 1024 {
                    return Err(InferError::policy(
                        "manifest_too_large",
                        "manifest.json exceeds 4 MiB",
                    ));
                }
                let parsed = strict_json_parse(manifest_bytes)?;
                let obj = parsed.as_obj().ok_or_else(|| {
                    InferError::policy("invalid_manifest", "manifest must be JSON object")
                })?;
                let origin = obj
                    .get("origin")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| InferError::policy("missing_origin", "missing string origin"))?;
                if origin != expected_model {
                    return Err(InferError::policy(
                        "pack_model_mismatch",
                        format!("pack origin {origin:?} != requested model {expected_model:?}"),
                    ));
                }
                let license = obj.get("license").and_then(|v| v.as_str());
                validate_nvidia_nemotron_provenance(origin, license)?;

                let cfg_obj = obj
                    .get("config")
                    .and_then(|v| v.as_obj())
                    .ok_or_else(|| InferError::policy("missing_config", "missing config object"))?;
                let req_usize = |k: &str| -> Result<usize> {
                    let n = cfg_obj.get(k).and_then(|v| v.as_i64()).ok_or_else(|| {
                        InferError::policy("invalid_config", format!("missing int {k}"))
                    })?;
                    usize::try_from(n)
                        .map_err(|_| InferError::policy("invalid_config", format!("negative {k}")))
                };
                let req_f32 = |k: &str| -> Result<f32> {
                    cfg_obj
                        .get(k)
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32)
                        .ok_or_else(|| {
                            InferError::policy("invalid_config", format!("missing float {k}"))
                        })
                };
                let pattern = cfg_obj
                    .get("hybrid_override_pattern")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        InferError::policy("invalid_config", "missing hybrid_override_pattern")
                    })?
                    .to_string();

                let cfg = NemotronConfig {
                    model_type: "nemotron_h".to_string(),
                    model_name: origin.to_string(),
                    hidden_size: req_usize("hidden_size")?,
                    vocab_size: req_usize("vocab_size")?,
                    rms_norm_eps: req_f32("rms_norm_eps")?,
                    hybrid_override_pattern: pattern,
                    mamba_d_conv: req_usize("mamba_d_conv")?,
                    mamba_d_state: req_usize("mamba_d_state")?,
                    num_attention_heads: req_usize("num_attention_heads")?,
                    num_key_value_heads: req_usize("num_key_value_heads")?,
                    head_dim: req_usize("head_dim")?,
                    max_position_embeddings: req_usize("max_position_embeddings")?,
                    rope: RopeScaling::Standard {
                        theta_base: 10_000.0,
                    },
                    num_experts: req_usize("num_experts")?,
                    num_experts_per_tok: req_usize("num_experts_per_tok")?,
                    moe_intermediate_size: req_usize("moe_intermediate_size")?,
                };
                let block_kinds = cfg.validate()?;

                let vocab_arr = obj
                    .get("vocab")
                    .and_then(|v| v.as_arr())
                    .ok_or_else(|| InferError::policy("missing_vocab", "missing vocab array"))?;
                if vocab_arr.len() != cfg.vocab_size {
                    return Err(InferError::policy(
                        "vocab_size_mismatch",
                        format!("vocab len {} != vocab_size {}", vocab_arr.len(), cfg.vocab_size),
                    ));
                }
                let mut vocab = Vec::with_capacity(vocab_arr.len());
                for item in vocab_arr {
                    let s = item.as_str().ok_or_else(|| {
                        InferError::policy("invalid_vocab_item", "vocab entry not string")
                    })?;
                    vocab.push(s.to_string());
                }
                Ok((cfg, block_kinds, SimpleTokenizer { vocab }))
            })?;

        let d = cfg.hidden_size;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.moe_intermediate_size;
        let d_state = cfg.mamba_d_state;
        let d_conv = cfg.mamba_d_conv;

        let (embed_tokens, blocks, norm_weights, final_norm, lm_head) = reg.with_verified_expert(
            "weights.bin",
            |bytes| {
                if bytes.get(0..4) != Some(b"ANM1") {
                    return Err(InferError::policy(
                        "corrupt_pack_weights",
                        "invalid weights.bin magic",
                    ));
                }
                let mut cur = ByteCursor { buf: bytes, pos: 4 };
                let embed_len = cfg
                    .vocab_size
                    .checked_mul(d)
                    .ok_or_else(|| InferError::policy("pack_dim_overflow", "embed_tokens len overflow"))?;
                let embed_tokens = cur.read_f32_vec(embed_len)?;
                let mut blocks = Vec::with_capacity(block_kinds.len());
                let mut norm_weights = Vec::with_capacity(block_kinds.len());
                for (b_idx, &kind) in block_kinds.iter().enumerate() {
                    norm_weights.push(cur.read_f32_vec(d)?);
                    match kind {
                        HybridBlockKind::Mamba2 => {
                            let in_proj = cur.read_nvfp4(2 * d, d)?;
                            let b_proj = cur.read_nvfp4(d_state, d)?;
                            let c_proj = cur.read_nvfp4(d_state, d)?;
                            let dt_proj = cur.read_nvfp4(d, d)?;
                            let conv_len_peek = cur
                                .buf
                                .get(cur.pos..cur.pos + 4)
                                .ok_or_else(|| {
                                    InferError::policy("corrupt_pack_weights", "unexpected EOF")
                                })
                                .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)?;
                            let shared_conv = d.checked_mul(d_conv).ok_or_else(|| {
                                InferError::policy("pack_dim_overflow", "conv_weight len overflow")
                            })?;
                            let full_conv = d
                                .checked_add(2 * d_state)
                                .and_then(|c| c.checked_mul(d_conv))
                                .ok_or_else(|| {
                                    InferError::policy("pack_dim_overflow", "conv_weight len overflow")
                                })?;
                            let expected_conv = if conv_len_peek == full_conv {
                                full_conv
                            } else if d_state <= d {
                                shared_conv
                            } else {
                                return Err(InferError::policy(
                                    "mamba_weight_dim_mismatch",
                                    "d_state > hidden_size requires independent conv_weight channels",
                                ));
                            };
                            let conv_weight = cur.read_f32_vec(expected_conv)?;
                            blocks.push(BlockWeights::Mamba2(Mamba2Weights {
                                in_proj,
                                b_proj,
                                c_proj,
                                dt_proj,
                                conv_weight,
                                a_log: cur.read_f32_vec(d)?,
                                dt_bias: cur.read_f32_vec(d)?,
                                d_skip: cur.read_f32_vec(d)?,
                                norm_weight: cur.read_f32_vec(d)?,
                                out_proj: cur.read_nvfp4(d, d)?,
                            }));
                        }
                        HybridBlockKind::Attention => {
                            blocks.push(BlockWeights::Attention(AttentionWeights {
                                q_proj: cur.read_nvfp4(d, d)?,
                                k_proj: cur.read_nvfp4(kv_w, d)?,
                                v_proj: cur.read_nvfp4(kv_w, d)?,
                                o_proj: cur.read_nvfp4(d, d)?,
                            }));
                        }
                        HybridBlockKind::Moe => {
                            let router_len = cfg.num_experts.checked_mul(d).ok_or_else(|| {
                                InferError::policy("pack_dim_overflow", "router len overflow")
                            })?;
                            let router = cur.read_f32_vec(router_len)?;
                            let shared_up = cur.read_nvfp4(inter, d)?;
                            let shared_down = cur.read_nvfp4(d, inter)?;
                            let mut expert_rel_paths = Vec::with_capacity(cfg.num_experts);
                            for e in 0..cfg.num_experts {
                                expert_rel_paths.push(format!("expert_{b_idx}_{e}.bin"));
                            }
                            blocks.push(BlockWeights::Moe(MoeWeights {
                                router,
                                shared_up,
                                shared_down,
                                latent_down: None,
                                latent_up: None,
                                routed_scaling_factor: 1.0,
                                n_group: 1,
                                topk_group: 1,
                                norm_topk_prob: true,
                                e_score_correction_bias: None,
                                expert_rel_paths,
                            }));
                        }
                    }
                }
                let final_norm = cur.read_f32_vec(d)?;
                let lm_head = cur.read_nvfp4(cfg.vocab_size, d)?;
                if cur.pos != bytes.len() {
                    return Err(InferError::policy(
                        "corrupt_pack_weights",
                        "trailing bytes in weights.bin",
                    ));
                }
                Ok((embed_tokens, blocks, norm_weights, final_norm, lm_head))
            },
        )?;

        for block in &blocks {
            if let BlockWeights::Moe(m) = block {
                for rel in &m.expert_rel_paths {
                    reg.verify_listed_regular_file(rel)?;
                }
            }
        }

        Ok((
            Self {
                cfg,
                block_kinds,
                embed_tokens,
                blocks,
                norm_weights,
                final_norm,
                lm_head,
                expert_registry: Some(reg),
            },
            tokenizer,
        ))
    }

    pub fn build_test_fixture_model(model_name: &str) -> Result<Self> {
        let mut cfg = NemotronConfig::tiny_synthetic();
        cfg.model_name = model_name.to_string();
        cfg.hybrid_override_pattern = "MA".to_string();
        let kinds = cfg.validate()?;
        let block_kinds = kinds.clone();
        let d = cfg.hidden_size;
        let d_state = cfg.mamba_d_state;
        let synth = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 23 + seed * 11) % 83) as f32 - 41.0) * 0.025)
                .collect()
        };
        let mut blocks = Vec::with_capacity(kinds.len());
        let mut norm_weights = Vec::with_capacity(kinds.len());
        for (idx, kind) in kinds.into_iter().enumerate() {
            norm_weights.push(vec![1.0_f32; d]);
            match kind {
                HybridBlockKind::Mamba2 => {
                    blocks.push(BlockWeights::Mamba2(Mamba2Weights {
                        in_proj: Nvfp4Linear::from_f32(&synth(2 * d, d, idx + 1), 2 * d, d)?,
                        b_proj: Nvfp4Linear::from_f32(&synth(d_state, d, idx + 2), d_state, d)?,
                        c_proj: Nvfp4Linear::from_f32(&synth(d_state, d, idx + 3), d_state, d)?,
                        dt_proj: Nvfp4Linear::from_f32(&synth(d, d, idx + 4), d, d)?,
                        conv_weight: synth(d, cfg.mamba_d_conv, idx + 5),
                        a_log: vec![-1.0_f32; d],
                        dt_bias: vec![0.1_f32; d],
                        d_skip: vec![0.25_f32; d],
                        norm_weight: vec![1.0_f32; d],
                        out_proj: Nvfp4Linear::from_f32(&synth(d, d, idx + 6), d, d)?,
                    }));
                }
                HybridBlockKind::Attention => {
                    let kv_w = cfg.num_key_value_heads * cfg.head_dim;
                    blocks.push(BlockWeights::Attention(AttentionWeights {
                        q_proj: Nvfp4Linear::from_f32(&synth(d, d, idx + 7), d, d)?,
                        k_proj: Nvfp4Linear::from_f32(&synth(kv_w, d, idx + 8), kv_w, d)?,
                        v_proj: Nvfp4Linear::from_f32(&synth(kv_w, d, idx + 9), kv_w, d)?,
                        o_proj: Nvfp4Linear::from_f32(&synth(d, d, idx + 10), d, d)?,
                    }));
                }
                HybridBlockKind::Moe => {}
            }
        }
        Ok(Self {
            block_kinds,
            embed_tokens: synth(cfg.vocab_size, d, 31),
            blocks,
            norm_weights,
            final_norm: vec![1.0_f32; d],
            lm_head: Nvfp4Linear::from_f32(&synth(cfg.vocab_size, d, 97), cfg.vocab_size, d)?,
            cfg,
            expert_registry: None,
        })
    }

    pub fn new_state(&self) -> HybridState {
        HybridState::new(&self.cfg, &self.block_kinds)
    }

    fn prompt_ids(
        &self,
        prompt: &str,
        tok: &SimpleTokenizer,
        pos: usize,
        output: usize,
    ) -> Result<Vec<usize>> {
        let budget = self
            .cfg
            .max_position_embeddings
            .checked_sub(pos)
            .and_then(|n| n.checked_sub(output))
            .ok_or_else(context_error)?;
        let ids = PackIndex::new(tok).encode(prompt, budget)?;
        if ids.is_empty() || tok.vocab.len() != self.cfg.vocab_size {
            return Err(InferError::policy(
                "invalid_prompt",
                "empty prompt or incompatible vocabulary",
            ));
        }
        Ok(ids)
    }

    pub fn generate_text(
        &mut self,
        prompt: &str,
        tokenizer: &SimpleTokenizer,
        max_new_tokens: usize,
    ) -> Result<String> {
        let mut state = self.new_state();
        self.generate_streaming_with_state(
            prompt,
            tokenizer,
            max_new_tokens,
            crate::nvfp4::default_threads(),
            &mut state,
            |_, _| Ok(()),
        )
    }

    pub fn generate_streaming_with_state<F>(
        &mut self,
        prompt: &str,
        tokenizer: &SimpleTokenizer,
        max_new_tokens: usize,
        threads: usize,
        state: &mut HybridState,
        on_token: F,
    ) -> Result<String>
    where
        F: FnMut(usize, &str) -> std::result::Result<(), ()>,
    {
        let ids = self.prompt_ids(prompt, tokenizer, state.pos, max_new_tokens)?;
        self.generate_ids(&ids, tokenizer, max_new_tokens, threads, state, on_token)
    }

    /// Consume the exact preflight IDs. Restore the entire hybrid state on abort.
    pub(crate) fn generate_ids<F>(
        &mut self,
        ids: &[usize],
        tokenizer: &SimpleTokenizer,
        max_new_tokens: usize,
        threads: usize,
        state: &mut HybridState,
        mut on_token: F,
    ) -> Result<String>
    where
        F: FnMut(usize, &str) -> std::result::Result<(), ()>,
    {
        if tokenizer.vocab.len() != self.cfg.vocab_size {
            return Err(InferError::policy(
                "vocab_size_mismatch",
                "incompatible vocabulary",
            ));
        }
        let saved = state.clone();
        let result = (|| {
            let mut logits = Vec::new();
            for &id in ids {
                logits = self.forward_token(id, state, threads, false)?;
            }
            let mut text = String::new();
            for _ in 0..max_new_tokens {
                let id = sample_token_centered(&logits, 0.0, 0.5)?;
                let piece = &tokenizer.vocab[id];
                on_token(id, piece).map_err(|_| {
                    InferError::io("stream_aborted", "client disconnected during SSE stream")
                })?;
                text.push_str(piece);
                logits = self.forward_token(id, state, threads, false)?;
            }
            Ok(text)
        })();
        if result.is_err() {
            *state = saved;
        }
        result
    }

    /// Deterministic lossless `MemoryTrie` speculative drafting matching `generate_text`
    /// 100% token-for-token with `(drafted, accepted)` telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative_with_state(
        &mut self,
        prompt: &str,
        tokenizer: &SimpleTokenizer,
        max_new_tokens: usize,
        threads: usize,
        state: &mut HybridState,
        trie: &mut crate::kv_page::MemoryTrie,
        max_draft: usize,
    ) -> Result<(String, crate::kv_page::SpeculativeTelemetry)> {
        let prompt_tokens = self.prompt_ids(prompt, tokenizer, state.pos, max_new_tokens)?;
        let mut context = Vec::new();
        let mut last_logits = Vec::new();
        for tid in prompt_tokens {
            context.push(tid);
            last_logits = self.forward_token(tid, state, threads, false)?;
        }
        trie.insert(&context);

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut tel = crate::kv_page::SpeculativeTelemetry::default();
        while generated.len() < max_new_tokens && state.pos < self.cfg.max_position_embeddings {
            let remaining = (max_new_tokens - generated.len())
                .min(self.cfg.max_position_embeddings - state.pos);
            let draft_tokens = if max_draft > 0 {
                trie.draft(&context, max_draft.min(remaining))
            } else {
                Vec::new()
            };

            if draft_tokens.is_empty() {
                let next_tok = sample_token_centered(&last_logits, 0.0, 0.5)?;
                generated.push(next_tok);
                context.push(next_tok);
                last_logits = self.forward_token(next_tok, state, threads, false)?;
                trie.insert(&context);
            } else {
                tel.drafted += draft_tokens.len();
                for d in draft_tokens {
                    if generated.len() >= max_new_tokens
                        || state.pos >= self.cfg.max_position_embeddings
                    {
                        break;
                    }
                    let target_tok = sample_token_centered(&last_logits, 0.0, 0.5)?;
                    if target_tok == d {
                        tel.accepted += 1;
                        generated.push(target_tok);
                        context.push(target_tok);
                        last_logits = self.forward_token(target_tok, state, threads, false)?;
                    } else {
                        generated.push(target_tok);
                        context.push(target_tok);
                        last_logits = self.forward_token(target_tok, state, threads, false)?;
                        trie.insert(&context);
                        break;
                    }
                }
            }
        }
        Ok((tokenizer.decode(&generated), tel))
    }

    pub fn generate_tokens(&mut self, prompt: &str, max_new_tokens: usize) -> Result<Vec<usize>> {
        let mut state = self.new_state();
        if prompt.len().max(1)
            > self
                .cfg
                .max_position_embeddings
                .checked_sub(max_new_tokens)
                .ok_or_else(context_error)?
        {
            return Err(context_error());
        }
        let prompt_tokens: Vec<usize> = if prompt.is_empty() {
            vec![1]
        } else {
            prompt
                .bytes()
                .map(|b| (b as usize) % self.cfg.vocab_size)
                .collect()
        };
        let mut last_logits = Vec::new();
        for tok in prompt_tokens {
            if state.pos >= self.cfg.max_position_embeddings {
                break;
            }
            last_logits = self.forward_token(tok, &mut state, 1, false)?;
        }
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            if state.pos >= self.cfg.max_position_embeddings {
                break;
            }
            let next_tok = sample_token_centered(&last_logits, 0.0, 0.5)?;
            generated.push(next_tok);
            last_logits = self.forward_token(next_tok, &mut state, 1, false)?;
        }
        Ok(generated)
    }

    pub fn forward_token(
        &mut self,
        token_id: usize,
        state: &mut HybridState,
        threads: usize,
        naive_ref: bool,
    ) -> Result<Vec<f32>> {
        let saved = state.clone();
        let result = self.forward_inner(token_id, state, threads, &mut Dense(naive_ref), true, &|| Ok(()));
        if result.is_err() {
            *state = saved;
        } else {
            let kv_width = self.cfg.num_key_value_heads * self.cfg.head_dim;
            let kv_digest =
                crate::kv_page::compute_kv_caches_digest(&state.kv_caches, state.pos, kv_width);
            for st in state.mamba_states.iter_mut().flatten() {
                st.bound_pos = state.pos;
                st.bound_kv_digest = Some(kv_digest.clone());
                st.bound_state_digest = Some(compute_mamba_state_digest(st));
            }
        }
        result
    }

    /// The server owns this state exclusively and drops it on any error.
    /// No public page attachment, so avoid copying and hashing all prior KV
    /// on every token. Only the last prefill position needs vocabulary logits.
    pub(crate) fn request_step(
        &mut self,
        id: usize,
        state: &mut HybridState,
        threads: usize,
        logits: bool,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<f32>> {
        self.forward_inner(id, state, threads, &mut Dense(false), logits, check)
    }

    pub(crate) fn planned_step(
        &mut self,
        id: usize,
        state: &mut HybridState,
        threads: usize,
        logits: bool,
        check: &dyn Fn() -> Result<()>,
        runtime: &mut impl Kernel,
    ) -> Result<Vec<f32>> {
        self.forward_inner(id, state, threads, runtime, logits, check)
    }

    fn forward_inner(
        &mut self,
        token_id: usize,
        state: &mut HybridState,
        threads: usize,
        kernel: &mut impl Kernel,
        need_logits: bool,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<f32>> {
        if token_id >= self.cfg.vocab_size {
            return Err(InferError::policy(
                "token_out_of_range",
                format!("token_id={token_id} >= vocab_size={}", self.cfg.vocab_size),
            ));
        }
        if state.pos >= self.cfg.max_position_embeddings {
            return Err(InferError::policy(
                "context_limit_exceeded",
                format!(
                    "state.pos={} >= max_position_embeddings={}",
                    state.pos, self.cfg.max_position_embeddings
                ),
            ));
        }
        if state.mamba_states.len() != self.blocks.len()
            || state.kv_caches.len() != self.blocks.len()
        {
            return Err(InferError::policy(
                "state_length_mismatch",
                "HybridState block count mismatch",
            ));
        }
        let expected_kv_len = state
            .pos
            .checked_mul(self.cfg.num_key_value_heads * self.cfg.head_dim)
            .ok_or_else(|| InferError::policy("kv_len_overflow", "KV cache length overflow"))?;
        for (idx, block) in self.blocks.iter().enumerate() {
            match block {
                BlockWeights::Mamba2(_) => {
                    let st = state.mamba_states[idx]
                        .as_ref()
                        .ok_or_else(|| InferError::policy("state_mismatch", "missing mamba state"))?;
                    if st.conv_buf.len() != self.cfg.mamba_d_conv * self.cfg.hidden_size
                        || st.b_conv_buf.len() != self.cfg.mamba_d_conv * self.cfg.mamba_d_state
                        || st.c_conv_buf.len() != self.cfg.mamba_d_conv * self.cfg.mamba_d_state
                        || st.ssm_state.len() != self.cfg.hidden_size * self.cfg.mamba_d_state
                    {
                        return Err(InferError::policy(
                            "mamba_state_dim_mismatch",
                            "Mamba2State dimension mismatch",
                        ));
                    }
                }
                BlockWeights::Attention(_) => {
                    let kv = state.kv_caches[idx]
                        .as_ref()
                        .ok_or_else(|| InferError::policy("state_mismatch", "missing kv cache"))?;
                    if kv.k_cache.len() != expected_kv_len || kv.v_cache.len() != expected_kv_len {
                        return Err(InferError::policy(
                            "kv_cache_len_mismatch",
                            "KV cache length does not match state.pos",
                        ));
                    }
                }
                BlockWeights::Moe(_) => {}
            }
        }

        let d = self.cfg.hidden_size;
        let mut x = self.embed_tokens[token_id * d..(token_id + 1) * d].to_vec();

        let naive_ref = kernel.reference();
        // Request state is private until delivery. Stop even inside a long token.
        for idx in 0..self.blocks.len() {
            check()?;
            let normed = rms_norm(&x, &self.norm_weights[idx], self.cfg.rms_norm_eps);
            let delta = match &self.blocks[idx] {
                BlockWeights::Mamba2(m) => {
                    let st = state.mamba_states[idx]
                        .as_mut()
                        .ok_or_else(|| InferError::io("state_mismatch", "missing mamba state"))?;
                    Self::forward_mamba2_block(&self.cfg, m, &normed, st, threads, naive_ref)?
                }
                BlockWeights::Attention(a) => {
                    let kv = state.kv_caches[idx]
                        .as_mut()
                        .ok_or_else(|| InferError::io("state_mismatch", "missing kv cache"))?;
                    Self::forward_attention_block(
                        &self.cfg, a, &normed, state.pos, kv, threads, naive_ref,
                    )?
                }
                BlockWeights::Moe(e) => Self::moe_inner(
                    &self.cfg,
                    e,
                    &normed,
                    self.expert_registry.as_mut(),
                    threads,
                    idx,
                    kernel,
                )?,
            };
            for (dst, &dv) in x.iter_mut().zip(delta.iter()) {
                *dst += dv;
            }
            if need_logits {
                if let Some(run) = kernel.fast() {
                    if let Some(margin) = run.exit_margin(idx + 1) {
                        check()?;
                        let h = rms_norm(&x, &self.final_norm, self.cfg.rms_norm_eps);
                        // Exit confidence always uses the entire vocabulary.
                        if let Ok(scores) = self.lm_head.forward(&h, threads) {
                            if neuron_fastpath::confident(&scores, margin) {
                                state.pos += 1;
                                run.metrics.exits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                return Ok(scores);
                            }
                        }
                    }
                }
            }
        }

        if !need_logits {
            if x.iter().any(|v| !v.is_finite()) {
                return Err(InferError::policy("non_finite_hidden", "invalid prefill state"));
            }
            state.pos += 1;
            return Ok(Vec::new());
        }
        check()?;
        let final_h = rms_norm(&x, &self.final_norm, self.cfg.rms_norm_eps);
        let logits = if naive_ref {
            self.lm_head.forward_naive_f32(&final_h)?
        } else if let Some(run) = kernel.fast() {
            run.project(&self.lm_head, &final_h, threads)?
        } else {
            self.lm_head.forward(&final_h, threads)?
        };
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(InferError::policy(
                "non_finite_logits",
                "forward_token produced non-finite logits",
            ));
        }
        state.pos += 1;
        Ok(logits)
    }

    fn forward_mamba2_block(
        cfg: &NemotronConfig,
        w: &Mamba2Weights,
        x: &[f32],
        st: &mut Mamba2State,
        threads: usize,
        naive_ref: bool,
    ) -> Result<Vec<f32>> {
        let d = cfg.hidden_size;
        let d_conv = cfg.mamba_d_conv;
        let d_state = cfg.mamba_d_state;
        let shared_conv_len = d * d_conv;
        let full_conv_len = (d + 2 * d_state) * d_conv;
        if (w.conv_weight.len() != full_conv_len
            && !(w.conv_weight.len() == shared_conv_len && d_state <= d))
            || w.a_log.len() != d
            || w.dt_bias.len() != d
            || w.d_skip.len() != d
            || w.norm_weight.len() != d
        {
            return Err(InferError::policy(
                "mamba_weight_dim_mismatch",
                "Mamba2Weights vector length mismatch",
            ));
        }
        let proj = if naive_ref {
            w.in_proj.forward_naive_f32(x)?
        } else {
            w.in_proj.forward(x, threads)?
        };
        if proj.len() != 2 * d {
            return Err(InferError::policy(
                "mamba_proj_dim_mismatch",
                format!("Mamba2 in_proj output len {} != {}", proj.len(), 2 * d),
            ));
        }
        // proj has 2*d: [z (gate), u (ssm input)]; B, C, dt also projected from x before conv
        let z = &proj[..d];
        let u_cur = &proj[d..2 * d];
        let b_cur = if naive_ref {
            w.b_proj.forward_naive_f32(x)?
        } else {
            w.b_proj.forward(x, threads)?
        };
        let c_cur = if naive_ref {
            w.c_proj.forward_naive_f32(x)?
        } else {
            w.c_proj.forward(x, threads)?
        };
        let dt_raw = if naive_ref {
            w.dt_proj.forward_naive_f32(x)?
        } else {
            w.dt_proj.forward(x, threads)?
        };
        if b_cur.len() != d_state || c_cur.len() != d_state || dt_raw.len() != d {
            return Err(InferError::policy(
                "mamba_proj_dim_mismatch",
                "Mamba2 B/C/dt projection length mismatch",
            ));
        }

        // Shift O(1) conv1d buffers for u, B, C and insert current projections at tail
        for slot in 0..(d_conv - 1) {
            let dst_off = slot * d;
            let src_off = (slot + 1) * d;
            st.conv_buf.copy_within(src_off..src_off + d, dst_off);
            let s_dst = slot * d_state;
            let s_src = (slot + 1) * d_state;
            st.b_conv_buf
                .copy_within(s_src..s_src + d_state, s_dst);
            st.c_conv_buf
                .copy_within(s_src..s_src + d_state, s_dst);
        }
        st.conv_buf[(d_conv - 1) * d..d_conv * d].copy_from_slice(u_cur);
        st.b_conv_buf[(d_conv - 1) * d_state..d_conv * d_state].copy_from_slice(&b_cur);
        st.c_conv_buf[(d_conv - 1) * d_state..d_conv * d_state].copy_from_slice(&c_cur);

        // Causal depthwise conv1d + SiLU on u, B, C
        let mut u_act = vec![0.0_f32; d];
        for (c, dst) in u_act.iter_mut().enumerate() {
            let mut conv_acc = 0.0_f64;
            for k in 0..d_conv {
                conv_acc +=
                    f64::from(st.conv_buf[k * d + c]) * f64::from(w.conv_weight[c * d_conv + k]);
            }
            *dst = silu(conv_acc as f32);
        }
        let (b_conv_w, c_conv_w) = if w.conv_weight.len() == full_conv_len {
            let b_start = d * d_conv;
            let c_start = b_start + d_state * d_conv;
            (&w.conv_weight[b_start..c_start], &w.conv_weight[c_start..])
        } else {
            (&w.conv_weight[..d_state * d_conv], &w.conv_weight[..d_state * d_conv])
        };
        let mut b_act = vec![0.0_f32; d_state];
        let mut c_act = vec![0.0_f32; d_state];
        for s in 0..d_state {
            let mut b_acc = 0.0_f64;
            let mut c_acc = 0.0_f64;
            for k in 0..d_conv {
                b_acc += f64::from(st.b_conv_buf[k * d_state + s])
                    * f64::from(b_conv_w[s * d_conv + k]);
                c_acc += f64::from(st.c_conv_buf[k * d_state + s])
                    * f64::from(c_conv_w[s * d_conv + k]);
            }
            b_act[s] = silu(b_acc as f32);
            c_act[s] = silu(c_acc as f32);
        }

        // O(1) SSM selective scan with convolved u, B, C and unconvolved dt + D skip
        let mut ssm_y = vec![0.0_f32; d];
        for c in 0..d {
            let dt = softplus(dt_raw[c] + w.dt_bias[c]);
            let decay = (-dt * w.a_log[c].exp()).exp();

            let mut y_acc = f64::from(w.d_skip[c]) * f64::from(u_act[c]);
            for s in 0..d_state {
                let idx = c * d_state + s;
                let h_new = st.ssm_state[idx] * decay + dt * b_act[s] * u_act[c];
                st.ssm_state[idx] = h_new;
                y_acc += f64::from(c_act[s]) * f64::from(h_new);
            }
            ssm_y[c] = (y_acc as f32) * silu(z[c]);
        }

        let normed = rms_norm(&ssm_y, &w.norm_weight, cfg.rms_norm_eps);
        if naive_ref {
            w.out_proj.forward_naive_f32(&normed)
        } else {
            w.out_proj.forward(&normed, threads)
        }
    }

    fn forward_attention_block(
        cfg: &NemotronConfig,
        w: &AttentionWeights,
        x: &[f32],
        pos: usize,
        kv: &mut KvCacheLayer,
        threads: usize,
        naive_ref: bool,
    ) -> Result<Vec<f32>> {
        let mut q = if naive_ref {
            w.q_proj.forward_naive_f32(x)?
        } else {
            w.q_proj.forward(x, threads)?
        };
        let mut k = if naive_ref {
            w.k_proj.forward_naive_f32(x)?
        } else {
            w.k_proj.forward(x, threads)?
        };
        let v = if naive_ref {
            w.v_proj.forward_naive_f32(x)?
        } else {
            w.v_proj.forward(x, threads)?
        };

        apply_rope_inplace(&mut q, cfg.num_attention_heads, cfg.head_dim, pos, cfg.rope);
        apply_rope_inplace(&mut k, cfg.num_key_value_heads, cfg.head_dim, pos, cfg.rope);

        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        kv.k_cache.extend_from_slice(&k);
        kv.v_cache.extend_from_slice(&v);
        let seq_len = kv.k_cache.len() / kv_width;
        let groups = cfg.num_attention_heads / cfg.num_key_value_heads;
        let inv_sqrt_d = 1.0_f64 / (cfg.head_dim as f64).sqrt();

        let mut attn_out = vec![0.0_f32; cfg.hidden_size];
        for h in 0..cfg.num_attention_heads {
            let kvh = h / groups;
            let q_slice = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut scores = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let k_off = t * kv_width + kvh * cfg.head_dim;
                let k_slice = &kv.k_cache[k_off..k_off + cfg.head_dim];
                let mut dot = 0.0_f64;
                for (&qv, &kv_v) in q_slice.iter().zip(k_slice.iter()) {
                    dot += f64::from(qv) * f64::from(kv_v);
                }
                scores.push((dot * inv_sqrt_d) as f32);
            }
            let probs = softmax_f64(&scores);
            let out_slice = &mut attn_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            for (t, &p) in probs.iter().enumerate() {
                let v_off = t * kv_width + kvh * cfg.head_dim;
                let v_slice = &kv.v_cache[v_off..v_off + cfg.head_dim];
                for (dst, &vv) in out_slice.iter_mut().zip(v_slice.iter()) {
                    *dst += (p * f64::from(vv)) as f32;
                }
            }
        }

        if naive_ref {
            w.o_proj.forward_naive_f32(&attn_out)
        } else {
            w.o_proj.forward(&attn_out, threads)
        }
    }

    pub fn forward_moe_block(
        cfg: &NemotronConfig,
        w: &MoeWeights,
        x: &[f32],
        expert_reg: Option<&mut ExpertMmapRegistry>,
        threads: usize,
        naive_ref: bool,
    ) -> Result<Vec<f32>> {
        Self::moe_inner(cfg, w, x, expert_reg, threads, 0, &mut Dense(naive_ref))
    }

    fn moe_inner(
        cfg: &NemotronConfig,
        w: &MoeWeights,
        x: &[f32],
        expert_reg: Option<&mut ExpertMmapRegistry>,
        threads: usize,
        layer: usize,
        kernel: &mut impl Kernel,
    ) -> Result<Vec<f32>> {
        let naive_ref = kernel.reference();
        let d = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        if x.len() != d || x.iter().any(|v| !v.is_finite()) {
            return Err(InferError::policy(
                "invalid_moe_input",
                "MoE input length mismatch or non-finite value",
            ));
        }
        if w.router.len() != cfg.num_experts * d || w.expert_rel_paths.len() != cfg.num_experts {
            return Err(InferError::policy(
                "invalid_moe_router",
                "MoE router or expert_rel_paths length mismatch",
            ));
        }
        if !w.routed_scaling_factor.is_finite()
            || w.n_group == 0
            || !cfg.num_experts.is_multiple_of(w.n_group)
            || w.topk_group == 0
            || w.topk_group > w.n_group
        {
            return Err(InferError::policy(
                "invalid_moe_group_config",
                "invalid MoE group or scaling configuration",
            ));
        }
        if let Some(bias) = &w.e_score_correction_bias {
            if bias.len() != cfg.num_experts || bias.iter().any(|v| !v.is_finite()) {
                return Err(InferError::policy(
                    "invalid_moe_bias",
                    "invalid MoE e_score_correction_bias",
                ));
            }
        }
        let latent_dim = match (&w.latent_down, &w.latent_up) {
            (Some(down), Some(up)) => {
                if down.cols != d || up.rows != d || down.rows != up.cols || down.rows == 0 {
                    return Err(InferError::policy(
                        "invalid_moe_latent_dims",
                        "LatentMoE down/up projection dimensions mismatch",
                    ));
                }
                down.rows
            }
            (None, None) => d,
            _ => {
                return Err(InferError::policy(
                    "invalid_moe_latent_pair",
                    "LatentMoE requires both latent_down and latent_up or neither",
                ));
            }
        };

        // Sigmoid routing + group selection + normalized top-k weights (Nemotron-H)
        let mut sig_scores = Vec::with_capacity(cfg.num_experts);
        let mut sel_scores = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            let row = &w.router[e * d..(e + 1) * d];
            let mut dot = 0.0_f64;
            for (&rw, &xv) in row.iter().zip(x.iter()) {
                dot += f64::from(rw) * f64::from(xv);
            }
            let sig = 1.0_f64 / (1.0_f64 + (-dot).exp());
            let bias = w
                .e_score_correction_bias
                .as_ref()
                .map_or(0.0_f64, |b| f64::from(b[e]));
            sig_scores.push(sig);
            sel_scores.push(sig + bias);
        }

        let group_size = cfg.num_experts / w.n_group;
        let mut group_ranked: Vec<(usize, f64)> = (0..w.n_group)
            .map(|g| {
                let start = g * group_size;
                let end = start + group_size;
                let mut vals: Vec<f64> = sel_scores[start..end].to_vec();
                vals.sort_by(|a, b| b.total_cmp(a));
                let g_score: f64 = vals.into_iter().take(2).sum();
                (g, g_score)
            })
            .collect();
        group_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut allowed = vec![false; cfg.num_experts];
        for &(g, _) in group_ranked.iter().take(w.topk_group) {
            let start = g * group_size;
            for slot in &mut allowed[start..start + group_size] {
                *slot = true;
            }
        }

        let mut ranked: Vec<(usize, f64, f64)> = (0..cfg.num_experts)
            .filter(|&e| allowed[e])
            .map(|e| (e, sel_scores[e], sig_scores[e]))
            .collect();
        if ranked.len() < cfg.num_experts_per_tok {
            return Err(InferError::policy(
                "invalid_moe_topk",
                "fewer eligible group experts than num_experts_per_tok",
            ));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_k = &ranked[..cfg.num_experts_per_tok];
        let weight_sum: f64 = top_k.iter().map(|(_, _, sig)| *sig).sum();
        let norm_div = if w.norm_topk_prob {
            weight_sum + 1e-20
        } else {
            1.0
        };

        // Shared expert contribution
        let sh_up = if naive_ref {
            w.shared_up.forward_naive_f32(x)?
        } else {
            w.shared_up.forward(x, threads)?
        };
        let sh_act: Vec<f32> = sh_up.into_iter().map(silu).collect();
        let mut out = if naive_ref {
            w.shared_down.forward_naive_f32(&sh_act)?
        } else {
            w.shared_down.forward(&sh_act, threads)?
        };

        // Optional LatentMoE down projection
        let routed_in: Vec<f32> = if let Some(down) = &w.latent_down {
            if naive_ref {
                down.forward_naive_f32(x)?
            } else {
                down.forward(x, threads)?
            }
        } else {
            x.to_vec()
        };

        // Top-k mmap-streamed routed experts (peak_live_expert_mmaps == 1)
        let reg = expert_reg.ok_or_else(|| {
            InferError::policy("missing_expert_registry", "MoE block requires ExpertMmapRegistry")
        })?;
        let up_bytes = nvfp4_row_bytes(latent_dim)? * inter;
        let down_bytes = nvfp4_row_bytes(inter)? * latent_dim;
        let expected_expert_bytes = 8 + up_bytes + down_bytes;

        let mut routed_acc = vec![0.0_f32; latent_dim];
        for &(exp_idx, _, sig) in top_k {
            kernel.selected(layer, exp_idx);
            let rel = &w.expert_rel_paths[exp_idx];
            let weight = (sig / norm_div) * f64::from(w.routed_scaling_factor);
            let exp_out = reg.with_verified_expert(rel, |bytes| {
                if bytes.len() != expected_expert_bytes {
                    return Err(InferError::policy(
                        "expert_blob_size_mismatch",
                        format!("{rel} len {} != expected {expected_expert_bytes}", bytes.len()),
                    ));
                }
                let up_scale = f32::from_le_bytes(bytes[0..4].try_into().unwrap_or([0; 4]));
                let down_scale = f32::from_le_bytes(bytes[4..8].try_into().unwrap_or([0; 4]));
                if !up_scale.is_finite() || !down_scale.is_finite() {
                    return Err(InferError::policy(
                        "non_finite_expert_scale",
                        format!("{rel} contains non-finite scale"),
                    ));
                }
                let up_packed = &bytes[8..8 + up_bytes];
                let down_packed = &bytes[8 + up_bytes..];
                if let Some(run) = kernel.fast() {
                    if run.active(layer).is_some() {
                        let expert = Expert {
                            up: up_packed, down: down_packed, up_scale, down_scale, inter,
                        };
                        let output = run.sparse(layer, expert, &routed_in, threads)?;
                        kernel.sparse_hit();
                        return Ok(output);
                    }
                }

                let h = if naive_ref {
                    let up_lin = Nvfp4Linear {
                        packed: up_packed.to_vec(),
                        scale: up_scale,
                        rows: inter,
                        cols: latent_dim,
                    };
                    up_lin.forward_naive_f32(&routed_in)?
                } else {
                    nvfp4_matvec(up_packed, inter, latent_dim, &routed_in, up_scale, threads)?
                };
                let act: Vec<f32> = h.into_iter().map(silu).collect();
                if let Some(run) = kernel.fast() {
                    run.observe(layer, &act);
                }
                if naive_ref {
                    let down_lin = Nvfp4Linear {
                        packed: down_packed.to_vec(),
                        scale: down_scale,
                        rows: latent_dim,
                        cols: inter,
                    };
                    down_lin.forward_naive_f32(&act)
                } else {
                    nvfp4_matvec(down_packed, latent_dim, inter, &act, down_scale, threads)
                }
            })?;

            for (dst, &ev) in routed_acc.iter_mut().zip(exp_out.iter()) {
                *dst += (f64::from(ev) * weight) as f32;
            }
        }

        // Optional LatentMoE up projection
        let routed_full = if let Some(up) = &w.latent_up {
            if naive_ref {
                up.forward_naive_f32(&routed_acc)?
            } else {
                up.forward(&routed_acc, threads)?
            }
        } else {
            routed_acc
        };
        for (dst, &rv) in out.iter_mut().zip(routed_full.iter()) {
            *dst += rv;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(InferError::policy(
                "non_finite_nvfp4_output",
                "NVFP4 naive forward produced non-finite output",
            ));
        }
        Ok(out)
    }
}
