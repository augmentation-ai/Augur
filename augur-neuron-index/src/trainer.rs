// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Offline deterministic heatmap and lightweight low-rank predictor trainer (`AUGNIDX1`).

use crate::format::{
    DomainInput, IndexError, LayerPredictorInput, NeuronIndex, Result,
    MAX_DOMAINS, MAX_FFN_DIM, MAX_HIDDEN_DIM, MAX_LAYERS, MAX_RANK, MAX_SHORTLIST_K,
    MAX_VOCAB_SIZE,
};
use std::collections::BTreeMap;

/// Deterministic statistical trainer accumulating per-domain activation heatmaps and vocab counts.
///
/// Zero randomness, zero network or LLM calls, and canonical sorting tie-breakers ensure
/// byte-identical `AUGNIDX1` builds across runs.
#[derive(Clone, Debug)]
pub struct HeatmapTrainer {
    model_sha256: [u8; 32],
    num_layers: u32,
    hidden_dim: u32,
    ffn_dim: u32,
    vocab_size: u32,
    rank: u32,
    max_shortlist_k: u32,
    hot_fraction_pct: u32,
    activation_threshold: f32,
    /// Fixed deterministic ±127 low-rank projection basis per layer: `[rank * hidden_dim]`.
    basis_down: Vec<Vec<i8>>,
    /// Accumulated signed cross-correlation energy per layer: `[rank * ffn_dim]`.
    up_accum: Vec<Vec<f64>>,
    /// Per-layer global FFN neuron activation magnitude accumulator.
    global_energy: Vec<Vec<f64>>,
    /// Per-domain, per-layer neuron hit counts and cumulative magnitudes.
    domain_ffn: BTreeMap<u32, Vec<Vec<f64>>>,
    /// Per-domain token frequency counts.
    domain_tokens: BTreeMap<u32, BTreeMap<u32, u64>>,
}

impl HeatmapTrainer {
    /// Creates a deterministic trainer bound to `model_sha256`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_sha256: [u8; 32],
        num_layers: u32,
        hidden_dim: u32,
        ffn_dim: u32,
        vocab_size: u32,
        rank: u32,
        max_shortlist_k: u32,
        hot_fraction_pct: u32,
        activation_threshold: f32,
    ) -> Result<Self> {
        if !(1..=MAX_LAYERS).contains(&num_layers)
            || !(1..=MAX_HIDDEN_DIM).contains(&hidden_dim)
            || !(1..=MAX_FFN_DIM).contains(&ffn_dim)
            || !(1..=MAX_VOCAB_SIZE).contains(&vocab_size)
            || !(1..=MAX_RANK).contains(&rank)
            || max_shortlist_k > MAX_SHORTLIST_K
            || max_shortlist_k > vocab_size
        {
            return Err(IndexError::InvalidArgs("trainer dimension out of range"));
        }
        if !(1..=100).contains(&hot_fraction_pct)
            || !activation_threshold.is_finite()
            || activation_threshold < 0.0
        {
            return Err(IndexError::InvalidArgs("invalid hot_fraction_pct or threshold"));
        }

        let r_usize = rank as usize;
        let h_usize = hidden_dim as usize;
        let f_usize = ffn_dim as usize;
        let l_usize = num_layers as usize;

        // Deterministic Rademacher basis scaled to +-127 so each latent coordinate tracks input slices cleanly.
        let mut basis_down = Vec::with_capacity(l_usize);
        for l in 0..l_usize {
            let mut mat = vec![0i8; r_usize * h_usize];
            for r in 0..r_usize {
                for i in 0..h_usize {
                    let mut mix = ((l as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                        ^ ((r as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                        ^ ((i as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb));
                    mix ^= mix >> 30;
                    mix = mix.wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    mix ^= mix >> 27;
                    mat[r * h_usize + i] = if (mix & 1) == 0 { 127 } else { -127 };
                }
            }
            basis_down.push(mat);
        }

        Ok(Self {
            model_sha256,
            num_layers,
            hidden_dim,
            ffn_dim,
            vocab_size,
            rank,
            max_shortlist_k,
            hot_fraction_pct,
            activation_threshold,
            basis_down,
            up_accum: vec![vec![0.0f64; r_usize * f_usize]; l_usize],
            global_energy: vec![vec![0.0f64; f_usize]; l_usize],
            domain_ffn: BTreeMap::new(),
            domain_tokens: BTreeMap::new(),
        })
    }

    /// Records one FFN activation observation for `(domain_id, layer)`.
    pub fn observe_ffn(
        &mut self,
        domain_id: u32,
        layer: usize,
        input: &[f32],
        gate_acts: &[f32],
    ) -> Result<()> {
        if layer >= self.num_layers as usize {
            return Err(IndexError::InvalidArgs("layer out of bounds"));
        }
        if input.len() != self.hidden_dim as usize
            || gate_acts.len() != self.ffn_dim as usize
            || input.iter().any(|v| !v.is_finite())
            || gate_acts.iter().any(|v| !v.is_finite())
        {
            return Err(IndexError::InvalidArgs("invalid FFN observation shapes or non-finite values"));
        }

        self.ensure_domain_capacity(domain_id)?;
        if !self.domain_ffn.contains_key(&domain_id) {
            self.domain_ffn.insert(
                domain_id,
                vec![vec![0.0f64; self.ffn_dim as usize]; self.num_layers as usize],
            );
        }

        let r_usize = self.rank as usize;
        let h_usize = self.hidden_dim as usize;
        let f_usize = self.ffn_dim as usize;

        let mut z = vec![0.0f64; r_usize];
        let down = &self.basis_down[layer];
        for (r, zr) in z.iter_mut().enumerate() {
            let row = &down[r * h_usize..(r + 1) * h_usize];
            let mut acc = 0.0f64;
            for (&w, &xv) in row.iter().zip(input.iter()) {
                acc += f64::from(w) * f64::from(xv);
            }
            *zr = acc;
        }

        let dom_layers = self
            .domain_ffn
            .get_mut(&domain_id)
            .expect("inserted above");
        let dom_acc = &mut dom_layers[layer];
        let glob_acc = &mut self.global_energy[layer];
        let up_acc = &mut self.up_accum[layer];

        for (j, &act) in gate_acts.iter().enumerate() {
            let mag = f64::from(act.abs());
            if mag > f64::from(self.activation_threshold) {
                dom_acc[j] += mag + 1e-6;
                glob_acc[j] += mag + 1e-6;
                for (r, &zr) in z.iter().enumerate() {
                    up_acc[r * f_usize + j] += zr * mag;
                }
            }
        }
        Ok(())
    }

    fn ensure_domain_capacity(&self, domain_id: u32) -> Result<()> {
        if self.domain_ffn.contains_key(&domain_id) || self.domain_tokens.contains_key(&domain_id) {
            return Ok(());
        }
        let extra_token_domains = self
            .domain_tokens
            .keys()
            .filter(|id| !self.domain_ffn.contains_key(id))
            .count();
        if self.domain_ffn.len() + extra_token_domains >= MAX_DOMAINS as usize {
            return Err(IndexError::TooLarge);
        }
        Ok(())
    }

    /// Records an observed output token for `domain_id`.
    pub fn observe_token(&mut self, domain_id: u32, token_id: u32) -> Result<()> {
        if token_id >= self.vocab_size {
            return Err(IndexError::InvalidArgs("token_id out of vocab_size bounds"));
        }
        self.ensure_domain_capacity(domain_id)?;
        let counts = self.domain_tokens.entry(domain_id).or_default();
        let entry = counts.entry(token_id).or_insert(0);
        *entry = entry.saturating_add(1);
        Ok(())
    }

    /// Compiles accumulated statistics deterministically into a signed `NeuronIndex`.
    pub fn build(&self) -> Result<NeuronIndex> {
        let mut domain_ids: Vec<u32> = self
            .domain_ffn
            .keys()
            .chain(self.domain_tokens.keys())
            .copied()
            .collect();
        domain_ids.sort_unstable();
        domain_ids.dedup();
        if domain_ids.is_empty() {
            // Ensure at least domain 0 exists when trained on token/FFN empty edge calls.
            domain_ids.push(0);
        }
        if domain_ids.len() > MAX_DOMAINS as usize {
            return Err(IndexError::TooLarge);
        }

        let f_usize = self.ffn_dim as usize;
        let r_usize = self.rank as usize;
        let hot_target = ((f_usize * self.hot_fraction_pct as usize) / 100).max(1);

        let mut layers = Vec::with_capacity(self.num_layers as usize);
        for l in 0..self.num_layers as usize {
            let up_acc = &self.up_accum[l];
            let max_abs = up_acc
                .iter()
                .map(|v| v.abs())
                .fold(0.0f64, f64::max);
            let mut p_up = vec![0i8; r_usize * f_usize];
            let up_scale = if max_abs > 0.0 {
                for (dst, &val) in p_up.iter_mut().zip(up_acc.iter()) {
                    let q = (val / max_abs * 127.0).round().clamp(-127.0, 127.0);
                    *dst = q as i8;
                }
                (max_abs / 127.0) as f32
            } else {
                1.0f32
            };
            layers.push(LayerPredictorInput {
                down_scale: 1.0 / 127.0,
                up_scale: if up_scale.is_finite() && up_scale > 0.0 {
                    up_scale
                } else {
                    1.0
                },
                p_down: self.basis_down[l].clone(),
                p_up,
            });
        }

        let mut domains = Vec::with_capacity(domain_ids.len());
        for &dom_id in &domain_ids {
            let mut hot_rows_per_layer = Vec::with_capacity(self.num_layers as usize);
            for l in 0..self.num_layers as usize {
                let slice = self
                    .domain_ffn
                    .get(&dom_id)
                    .and_then(|v| v.get(l))
                    .map(Vec::as_slice)
                    .unwrap_or(&self.global_energy[l]);
                let mut ranked: Vec<(f64, usize)> = slice
                    .iter()
                    .enumerate()
                    .filter(|&(_, &score)| score > 0.0)
                    .map(|(idx, &score)| (score, idx))
                    .collect();
                ranked.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                ranked.truncate(hot_target);
                let mut chosen: Vec<usize> = ranked.into_iter().map(|(_, idx)| idx).collect();
                chosen.sort_unstable();
                hot_rows_per_layer.push(chosen);
            }

            let mut shortlist_tokens = Vec::new();
            if let Some(tok_map) = self.domain_tokens.get(&dom_id) {
                let mut ranked: Vec<(u64, u32)> = tok_map
                    .iter()
                    .map(|(&tok, &cnt)| (cnt, tok))
                    .collect();
                ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                ranked.truncate(self.max_shortlist_k as usize);
                shortlist_tokens = ranked.into_iter().map(|(_, tok)| tok).collect();
                shortlist_tokens.sort_unstable();
            }

            domains.push(DomainInput {
                domain_id: dom_id,
                hot_rows_per_layer,
                shortlist_tokens,
            });
        }

        NeuronIndex::build(
            self.model_sha256,
            self.num_layers,
            self.hidden_dim,
            self.ffn_dim,
            self.vocab_size,
            self.rank,
            self.max_shortlist_k,
            &layers,
            &domains,
        )
    }
}
