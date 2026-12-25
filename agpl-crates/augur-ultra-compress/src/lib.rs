// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! AGPL-3.0-only compression & KV-cache crate for Augur:
//! - AWHT156 (`WhtQ1_56`) orthogonal Walsh-Hadamard cold MoE expert compression (`AWHT156\x01`)
//! - KIVI 2-bit / 4-bit asymmetric per-channel Key / per-token Value cache (`KiviLayerCache`)

pub mod awht156;
pub mod f16;
pub mod kivi_kv;
pub mod quant_moe;
pub mod sha256;

#[derive(Debug, Clone)]
pub struct ModelGeometry26B {
    pub num_hidden_layers: usize,
    pub sliding_layers: usize,
    pub full_layers: usize,
    pub hidden_size: usize,
    pub shared_intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub num_attention_heads: usize,
    pub sliding_kv_heads: usize,
    pub sliding_head_dim: usize,
    pub full_kv_heads: usize,
    pub full_head_dim: usize,
    pub sliding_window: usize,
    pub vocab_size: usize,
}

impl ModelGeometry26B {
    pub fn gemma4_26b_a4b() -> Self {
        Self {
            num_hidden_layers: 30,
            sliding_layers: 25,
            full_layers: 5,
            hidden_size: 2816,
            shared_intermediate_size: 2112,
            moe_intermediate_size: 704,
            num_experts: 128,
            top_k: 8,
            num_attention_heads: 16,
            sliding_kv_heads: 8,
            sliding_head_dim: 256,
            full_kv_heads: 2,
            full_head_dim: 512,
            sliding_window: 1024,
            vocab_size: 262_144,
        }
    }

    pub fn embedding_params(&self) -> u64 {
        (self.vocab_size as u64) * (self.hidden_size as u64)
    }

    pub fn dense_and_attn_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let per_sliding_attn =
            h * ((self.num_attention_heads * self.sliding_head_dim) as u64 * 2
                + (self.sliding_kv_heads * self.sliding_head_dim) as u64 * 2);
        let per_full_attn =
            h * ((self.num_attention_heads * self.full_head_dim) as u64 * 2
                + (self.full_kv_heads * self.full_head_dim) as u64 * 2);
        let shared_mlp_per_layer = 3 * h * (self.shared_intermediate_size as u64);
        let router_per_layer = h * (self.num_experts as u64);
        let norms_per_layer = 8 * h;

        (self.sliding_layers as u64) * per_sliding_attn
            + (self.full_layers as u64) * per_full_attn
            + (self.num_hidden_layers as u64) * (shared_mlp_per_layer + router_per_layer + norms_per_layer)
    }

    pub fn routed_expert_params(&self) -> u64 {
        (self.num_hidden_layers as u64)
            * (self.num_experts as u64)
            * 3
            * (self.hidden_size as u64)
            * (self.moe_intermediate_size as u64)
    }

    pub fn total_params(&self) -> u64 {
        self.embedding_params() + self.dense_and_attn_params() + self.routed_expert_params()
    }

    pub fn footprint_bytes_uniform_q4(&self) -> u64 {
        let embed_bytes = (self.embedding_params() * 13) / 16;
        let dense_bytes = (self.dense_and_attn_params() * 9) / 16;
        let expert_bytes = (self.routed_expert_params() * 9) / 16;
        embed_bytes + dense_bytes + expert_bytes
    }

    pub fn footprint_bytes_compressed(
        &self,
        hot_fraction: f64,
        hot_bpw: f64,
        cold_bpw: f64,
        draft_head_bytes: u64,
    ) -> u64 {
        let hf = hot_fraction.clamp(0.0, 1.0);
        let embed_bytes = ((self.embedding_params() as f64) * (4.5 / 8.0)) as u64;
        let dense_bytes = ((self.dense_and_attn_params() as f64) * (3.5 / 8.0)) as u64;
        let experts_p = self.routed_expert_params() as f64;
        let hot_bytes = (experts_p * hf * (hot_bpw / 8.0)) as u64;
        let cold_bytes = (experts_p * (1.0 - hf) * (cold_bpw / 8.0)) as u64;
        embed_bytes + dense_bytes + hot_bytes + cold_bytes + draft_head_bytes
    }
}
