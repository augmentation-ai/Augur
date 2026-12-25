// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust KV-cached `Gemma4TextModel` / `Gemma4ForCausalLM` forward-pass engine over
//! mmap'd SafeTensors + `augur-cpu-ripper` liquid bundles (`liquid_base_groups.bin` + `liquid_blocks.bin`).

#[path = "kv_q8.rs"]
mod kv_q8;
#[path = "packed.rs"]
pub mod packed;
use crate::security::obj_get_hashed;
use crate::mmap::MmapFile;
use crate::safetensors::SafeTensorsStore;
use crate::security::{
    canonical_json_without_key_preserving_numbers, path_exists_nofollow,
    read_regular_nofollow_capped, sha256_bytes, strict_json_parse, validate_dir_nofollow,
    validate_model_origin_and_routes, verify_sha256sums_dir, JsonValue, MAX_JSONL_FILE_BYTES,
};
use crate::{InferError, Result, SCHEMA_LIQUID_BASE_GROUPS, SCHEMA_LIQUID_BLOCK};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenActivation {
    GeluTanh,
    Silu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    pub proportional: bool,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
}

#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub num_global_key_value_heads: usize,
    pub per_layer_head_dim: Vec<usize>,
    pub per_layer_kv_heads: Vec<usize>,
    pub sliding_window: Option<usize>,
    pub layer_types: Vec<LayerType>,
    pub sliding_rope: RopeParams,
    pub full_rope: RopeParams,
    pub attention_k_eq_v: bool,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub hidden_activation: HiddenActivation,
    pub final_logit_softcapping: Option<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

impl Gemma4Config {
    pub fn from_hf_dir(hf_dir: &Path) -> Result<Self> {
        let dir = validate_dir_nofollow(hf_dir)?;
        let cfg_path = dir.join("config.json");
        let raw = String::from_utf8(read_regular_nofollow_capped(&cfg_path, 4 * 1024 * 1024)?)
            .map_err(|_| InferError::new("config_utf8", "config.json not UTF-8"))?;
        let root = strict_json_parse(&raw)?;

        for key in ["model_type", "_name_or_path"] {
            if let Some(s) = root.get(key).and_then(|v| v.as_str()) {
                validate_model_origin_and_routes(key, s)?;
            }
        }
        if let Some(archs) = root.get("architectures").and_then(|v| v.as_arr()) {
            for a in archs {
                if let Some(s) = a.as_str() {
                    validate_model_origin_and_routes("architectures", s)?;
                }
            }
        }

        let tc = root.get("text_config").unwrap_or(&root);
        for key in ["model_type", "_name_or_path"] {
            if let Some(s) = tc.get(key).and_then(|v| v.as_str()) {
                validate_model_origin_and_routes("text_config", s)?;
            }
        }

        if tc.get("enable_moe_block").and_then(|v| v.as_bool()) == Some(true)
            || root.get("enable_moe_block").and_then(|v| v.as_bool()) == Some(true)
        {
            return Err(InferError::policy(
                "unsupported_moe_block",
                "enable_moe_block=true is not supported by this dense/liquid runtime",
            ));
        }
        if tc.get("attention_bias").and_then(|v| v.as_bool()) == Some(true)
            || root.get("attention_bias").and_then(|v| v.as_bool()) == Some(true)
        {
            return Err(InferError::policy(
                "unsupported_attention_bias",
                "attention_bias=true is not supported",
            ));
        }
        for bidir in [
            tc.get("use_bidirectional_attention"),
            root.get("use_bidirectional_attention"),
        ]
        .into_iter()
        .flatten()
        {
            match bidir {
                JsonValue::Null => {}
                JsonValue::Str(s) if s == "none" || s == "vision" => {}
                other => {
                    return Err(InferError::policy(
                        "unsupported_bidirectional_attention",
                        format!("unsupported use_bidirectional_attention={}", other.to_json_string()),
                    ));
                }
            }
        }

        let hidden_size = tc
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| InferError::new("config_missing", "missing hidden_size"))?
            as usize;
        let intermediate_size = tc
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| InferError::new("config_missing", "missing intermediate_size"))?
            as usize;
        let num_hidden_layers = tc
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| InferError::new("config_missing", "missing num_hidden_layers"))?
            as usize;
        let num_attention_heads = tc
            .get("num_attention_heads")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| InferError::new("config_missing", "missing num_attention_heads"))?
            as usize;
        let num_key_value_heads = tc
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(num_attention_heads as u64) as usize;
        let head_dim = tc
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        let global_head_dim = tc
            .get("global_head_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(num_key_value_heads);
        let sliding_window = match tc.get("sliding_window") {
            None | Some(JsonValue::Null) => Some(512),
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| InferError::new("config_bad_sliding_window", "sliding_window must be a non-negative integer"))?
                    as usize,
            ),
        };

        let layer_types = if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            if arr.len() != num_hidden_layers {
                return Err(InferError::new(
                    "config_bad_layer_types",
                    format!("layer_types len {} != num_hidden_layers {num_hidden_layers}", arr.len()),
                ));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_str() {
                    Some("sliding_attention") => out.push(LayerType::SlidingAttention),
                    Some("full_attention") => out.push(LayerType::FullAttention),
                    Some(other) => {
                        return Err(InferError::new(
                            "config_unsupported_layer_type",
                            format!("unsupported layer_type '{other}'"),
                        ))
                    }
                    None => return Err(InferError::new("config_bad_layer_types", "non-string layer_type")),
                }
            }
            out
        } else {
            // Match Gemma4TextConfig 5:1 sliding/full default (final layer is full_attention)
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(6) || i + 1 == num_hidden_layers {
                        LayerType::FullAttention
                    } else {
                        LayerType::SlidingAttention
                    }
                })
                .collect()
        };

        let has_sliding = layer_types.contains(&LayerType::SlidingAttention);
        if has_sliding && sliding_window == Some(0) {
            return Err(InferError::policy(
                "invalid_sliding_window",
                "sliding_window=0 is invalid with sliding_attention layers",
            ));
        }

        let base_rope_theta = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0) as f32;

        let parse_rope = |key: &str, default_theta: f32, default_prop: bool, default_factor: f32| -> Result<RopeParams> {
            let sub = tc
                .get("rope_parameters")
                .and_then(|v| v.get(key).or_else(|| if v.get("rope_type").is_some() { Some(v) } else { None }));
            if let Some(rp) = sub {
                let default_type = if default_prop { "proportional" } else { "default" };
                let rtype = match rp.get("rope_type") {
                    None | Some(JsonValue::Null) => default_type,
                    Some(v) => v.as_str().ok_or_else(|| {
                        InferError::policy("unsupported_rope_config", "rope_type must be a string")
                    })?,
                };
                if rtype != "default" && rtype != "proportional" {
                    return Err(InferError::policy(
                        "unsupported_rope_config",
                        format!("unsupported rope_type '{rtype}'"),
                    ));
                }
                if let Some(fv) = rp.get("factor") {
                    if !matches!(fv, JsonValue::Null) {
                        let f = fv.as_f64().ok_or_else(|| {
                            InferError::policy("unsupported_rope_config", "rope_parameters.factor must be numeric")
                        })?;
                        if !f.is_finite() || (f - 1.0).abs() > 1e-6 {
                            return Err(InferError::policy(
                                "unsupported_rope_config",
                                format!("unsupported rope_parameters.factor={f}"),
                            ));
                        }
                    }
                }
                let proportional = rtype == "proportional";
                let theta = match rp.get("rope_theta") {
                    None | Some(JsonValue::Null) => default_theta,
                    Some(v) => v.as_f64().ok_or_else(|| {
                        InferError::policy("unsupported_rope_config", "rope_theta must be numeric")
                    })? as f32,
                };
                if !theta.is_finite() || theta <= 0.0 {
                    return Err(InferError::policy(
                        "unsupported_rope_config",
                        format!("invalid rope_theta={theta}"),
                    ));
                }
                let factor = match rp.get("partial_rotary_factor") {
                    None | Some(JsonValue::Null) => {
                        if proportional { 0.25 } else { 1.0 }
                    }
                    Some(v) => v.as_f64().ok_or_else(|| {
                        InferError::policy("unsupported_rope_config", "partial_rotary_factor must be numeric")
                    })? as f32,
                };
                if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
                    return Err(InferError::policy(
                        "unsupported_rope_config",
                        format!("invalid partial_rotary_factor={factor}"),
                    ));
                }
                Ok(RopeParams {
                    proportional,
                    rope_theta: theta,
                    partial_rotary_factor: factor,
                })
            } else {
                Ok(RopeParams {
                    proportional: default_prop,
                    rope_theta: default_theta,
                    partial_rotary_factor: default_factor,
                })
            }
        };

        let sliding_rope = parse_rope("sliding_attention", base_rope_theta, false, 1.0)?;
        let full_rope = parse_rope("full_attention", 1_000_000.0, true, 0.25)?;

        let attention_k_eq_v = tc
            .get("attention_k_eq_v")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let num_kv_shared_layers = tc
            .get("num_kv_shared_layers")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let use_double_wide_mlp = tc
            .get("use_double_wide_mlp")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hidden_size_per_layer_input = tc
            .get("hidden_size_per_layer_input")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let vocab_size = tc
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| InferError::new("config_missing", "missing vocab_size"))?
            as usize;
        let vocab_size_per_layer_input = tc
            .get("vocab_size_per_layer_input")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(vocab_size);

        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .or_else(|| root.get("tie_word_embeddings").and_then(|v| v.as_bool()))
            .unwrap_or(true);
        let final_logit_softcapping = tc
            .get("final_logit_softcapping")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let act_s = tc
            .get("hidden_activation")
            .or_else(|| tc.get("hidden_act"))
            .and_then(|v| v.as_str())
            .unwrap_or("gelu_pytorch_tanh");
        let hidden_activation = match act_s {
            "silu" | "swish" => HiddenActivation::Silu,
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => HiddenActivation::GeluTanh,
            other => {
                return Err(InferError::policy(
                    "unsupported_hidden_activation",
                    format!("unsupported hidden_activation '{other}'"),
                ));
            }
        };

        let bos_token_id = tc
            .get("bos_token_id")
            .and_then(|v| v.as_u64())
            .or_else(|| root.get("bos_token_id").and_then(|v| v.as_u64()))
            .map(|v| v as u32);

        let eos_source = match root.get("eos_token_id") {
            Some(v) if !matches!(v, JsonValue::Null) => Some(v),
            _ => tc.get("eos_token_id"),
        };
        let mut eos_token_ids = Vec::new();
        if let Some(ev) = eos_source {
            match ev {
                JsonValue::Int(i) if *i >= 0 => {
                    let id = *i as u32;
                    if !eos_token_ids.contains(&id) {
                        eos_token_ids.push(id);
                    }
                }
                JsonValue::Arr(arr) => {
                    for x in arr {
                        if let Some(id) = x.as_u64() {
                            let id_u = id as u32;
                            if !eos_token_ids.contains(&id_u) {
                                eos_token_ids.push(id_u);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if hidden_size == 0
            || hidden_size > 32768
            || intermediate_size == 0
            || intermediate_size > 131072
            || num_hidden_layers == 0
            || num_hidden_layers > 256
            || vocab_size == 0
            || vocab_size > 1_048_576
            || num_attention_heads == 0
            || num_key_value_heads == 0
            || num_global_key_value_heads == 0
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
            || !num_attention_heads.is_multiple_of(num_global_key_value_heads)
            || head_dim == 0
            || head_dim % 2 != 0
            || global_head_dim == 0
            || global_head_dim % 2 != 0
        {
            return Err(InferError::new(
                "config_invalid_dims",
                "invalid Gemma4Config dimensions or head counts",
            ));
        }

        if num_kv_shared_layers > 0 {
            if num_kv_shared_layers >= num_hidden_layers {
                return Err(InferError::policy(
                    "kv_shared_no_source",
                    format!("num_kv_shared_layers ({num_kv_shared_layers}) >= num_hidden_layers ({num_hidden_layers})"),
                ));
            }
            let first_shared = num_hidden_layers - num_kv_shared_layers;
            for l in first_shared..num_hidden_layers {
                let lt = layer_types[l];
                if !layer_types[..first_shared].contains(&lt) {
                    return Err(InferError::policy(
                        "kv_shared_no_source",
                        format!("layer {l}: shared KV type {lt:?} has no preceding non-shared source layer"),
                    ));
                }
            }
        }

        let mut per_layer_head_dim = Vec::with_capacity(num_hidden_layers);
        let mut per_layer_kv_heads = Vec::with_capacity(num_hidden_layers);
        for (idx, &lt) in layer_types.iter().enumerate() {
            let lt_str = match lt {
                LayerType::SlidingAttention => "sliding_attention",
                LayerType::FullAttention => "full_attention",
            };
            let mut l_hd = match lt {
                LayerType::SlidingAttention => head_dim,
                LayerType::FullAttention => global_head_dim,
            };
            let mut l_kvh = match lt {
                LayerType::SlidingAttention => num_key_value_heads,
                LayerType::FullAttention => {
                    if attention_k_eq_v {
                        num_global_key_value_heads
                    } else {
                        num_key_value_heads
                    }
                }
            };
            if let Some(plc) = tc.get("per_layer_config") {
                for key in [lt_str, &idx.to_string()] {
                    if let Some(sub) = plc.get(key) {
                        if let Some(v) = sub.get("head_dim").and_then(|x| x.as_u64()) {
                            l_hd = v as usize;
                        }
                        if let Some(v) = sub.get("num_key_value_heads").and_then(|x| x.as_u64()) {
                            l_kvh = v as usize;
                        }
                    }
                }
            }
            if l_hd == 0 || l_hd % 2 != 0 || l_kvh == 0 || !num_attention_heads.is_multiple_of(l_kvh) {
                return Err(InferError::new(
                    "config_invalid_per_layer_dims",
                    format!("layer {idx}: invalid head_dim={l_hd} or kv_heads={l_kvh}"),
                ));
            }
            per_layer_head_dim.push(l_hd);
            per_layer_kv_heads.push(l_kvh);
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            global_head_dim,
            num_global_key_value_heads,
            per_layer_head_dim,
            per_layer_kv_heads,
            sliding_window,
            layer_types,
            sliding_rope,
            full_rope,
            attention_k_eq_v,
            num_kv_shared_layers,
            use_double_wide_mlp,
            hidden_size_per_layer_input,
            vocab_size_per_layer_input,
            rms_norm_eps,
            vocab_size,
            tie_word_embeddings,
            hidden_activation,
            final_logit_softcapping,
            bos_token_id,
            eos_token_ids,
        })
    }

    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        self.per_layer_head_dim[layer_idx]
    }

    pub fn layer_kv_heads(&self, layer_idx: usize) -> usize {
        self.per_layer_kv_heads[layer_idx]
    }

    pub fn layer_rope(&self, layer_idx: usize) -> RopeParams {
        match self.layer_types[layer_idx] {
            LayerType::SlidingAttention => self.sliding_rope,
            LayerType::FullAttention => self.full_rope,
        }
    }

    pub fn is_kv_shared_layer(&self, layer_idx: usize) -> bool {
        if self.num_kv_shared_layers == 0 {
            return false;
        }
        let first_shared = self.num_hidden_layers.saturating_sub(self.num_kv_shared_layers);
        layer_idx >= first_shared
    }

    pub fn layer_intermediate_size(&self, layer_idx: usize) -> usize {
        if self.use_double_wide_mlp && self.is_kv_shared_layer(layer_idx) {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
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

pub struct LiquidBundle {
    pub base_mmap: MmapFile,
    pub blocks_mmap: MmapFile,
    pub layers: Vec<LiquidLayerSpec>,
}

impl LiquidBundle {
    pub fn open_verified(bundle_dir: &Path, config: &Gemma4Config) -> Result<Self> {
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

        // the origin policy & layer-range validation on shard_manifest.json when present
        if has_manifest {
            let m_raw = String::from_utf8(read_regular_nofollow_capped(&manifest_path, 4 * 1024 * 1024)?)
                .map_err(|_| InferError::policy("manifest_utf8", "shard_manifest.json not UTF-8"))?;
            let m_json = strict_json_parse(&m_raw)?;
            let mid = m_json
                .get("model_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    InferError::policy("manifest_missing_model_id", "shard_manifest.json missing non-empty model_id")
                })?;
            validate_model_origin_and_routes("shard_manifest.model_id", mid)?;
            if let Some(prov) = m_json.get("provenance").and_then(|v| v.as_obj()) {
                for (k, v) in prov {
                    if let Some(s) = v.as_str() {
                        validate_model_origin_and_routes(&format!("shard_manifest.provenance.{k}"), s)?;
                    }
                }
            }
            let ls = m_json
                .get("layer_start")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| InferError::policy("manifest_bad_layers", "shard_manifest.json missing layer_start"))?;
            let le = m_json
                .get("layer_end")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| InferError::policy("manifest_bad_layers", "shard_manifest.json missing layer_end"))?;
            if ls != 0 || le != config.num_hidden_layers as u64 {
                return Err(InferError::policy(
                    "manifest_layer_range_mismatch",
                    format!("shard_manifest layer range {ls}..{le} != 0..{}", config.num_hidden_layers),
                ));
            }
            if let Some(nhl_v) = m_json.get("num_hidden_layers") {
                let nhl = nhl_v.as_u64().ok_or_else(|| {
                    InferError::policy(
                        "manifest_num_layers_mismatch",
                        "shard_manifest num_hidden_layers must be a non-negative integer",
                    )
                })?;
                if nhl != config.num_hidden_layers as u64 {
                    return Err(InferError::policy(
                        "manifest_num_layers_mismatch",
                        format!("shard_manifest num_hidden_layers {nhl} != {}", config.num_hidden_layers),
                    ));
                }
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
                return Err(InferError::new("bad_base_schema", "bad liquid_base_groups schema_version"));
            }
            let l_idx = v
                .get("layer_index")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| InferError::new("missing_layer_index", "missing layer_index"))?
                as usize;
            base_rows.insert(l_idx, v);
        }

        let mut block_rows: BTreeMap<usize, JsonValue> = BTreeMap::new();
        for line in blocks_jsonl.lines().filter(|l| !l.trim().is_empty()) {
            let v = strict_json_parse(line)?;
            if v.get("schema_version").and_then(|x| x.as_str()) != Some(SCHEMA_LIQUID_BLOCK) {
                return Err(InferError::new("bad_block_schema", "bad liquid_blocks schema_version"));
            }
            if let Some(mid) = v.get("model_id").and_then(|x| x.as_str()) {
                validate_model_origin_and_routes("liquid_blocks.model_id", mid)?;
            }
            // Enforce the origin policy on provenance (teacher_model required, source_model checked, quarantined refused)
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

            // Verify block_sha256 when present (preserving raw JSON numeric spellings)
            if let Some(b_sha_v) = v.get("block_sha256") {
                let b_sha = b_sha_v.as_str().ok_or_else(|| {
                    InferError::policy("bad_block_sha256", "liquid_blocks row block_sha256 must be a string")
                })?;
                let (canon_compact, canon_spaced) =
                    canonical_json_without_key_preserving_numbers(line, "block_sha256")?;
                let h_compact = sha256_bytes(canon_compact.as_bytes());
                let h_spaced = sha256_bytes(canon_spaced.as_bytes());
                if b_sha != h_compact && b_sha != h_spaced {
                    return Err(InferError::policy(
                        "block_sha256_mismatch",
                        "liquid_blocks row block_sha256 mismatch",
                    ));
                }
            }

            let l_idx = v
                .get("layer_index")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| InferError::new("missing_layer_index", "missing layer_index"))?
                as usize;
            block_rows.insert(l_idx, v);
        }

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l_idx in 0..config.num_hidden_layers {
            let bg = base_rows.get(&l_idx).ok_or_else(|| {
                InferError::new("missing_layer", format!("liquid_base_groups missing layer {l_idx}"))
            })?;
            let bl = block_rows.get(&l_idx).ok_or_else(|| {
                InferError::new("missing_layer", format!("liquid_blocks missing layer {l_idx}"))
            })?;

            // Validate dims & mandatory block payload_sha256
            let exp_inter = config.layer_intermediate_size(l_idx);
            let dims = bl
                .get("dims")
                .ok_or_else(|| InferError::new("missing_dims", format!("layer {l_idx}: missing dims")))?;
            let d_model = dims.get("d_model").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            let d_ff_cluster = dims.get("d_ff_cluster").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            if d_model != config.hidden_size || d_ff_cluster != exp_inter {
                return Err(InferError::new(
                    "liquid_dims_mismatch",
                    format!(
                        "layer {l_idx}: dims ({d_model}x{d_ff_cluster}) != config ({}x{exp_inter})",
                        config.hidden_size
                    ),
                ));
            }
            let p_off = dims
                .get("pack_offset")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| InferError::policy("missing_pack_offset", format!("layer {l_idx}: missing dims.pack_offset")))?
                as usize;
            let p_bytes = dims
                .get("pack_bytes")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| InferError::policy("missing_pack_bytes", format!("layer {l_idx}: missing dims.pack_bytes")))?
                as usize;
            let p_sha = bl
                .get("payload_sha256")
                .and_then(|x| x.as_str())
                .ok_or_else(|| InferError::policy("missing_payload_sha256", format!("layer {l_idx}: missing payload_sha256")))?;
            let slice = blocks_mmap.slice(p_off, p_bytes)?;
            let actual = sha256_bytes(slice);
            if actual != p_sha {
                return Err(InferError::policy(
                    "payload_sha256_mismatch",
                    format!("layer {l_idx}: payload_sha256 mismatch"),
                ));
            }

            let gate_proj = parse_proj_spec(
                bg,
                bl,
                "gate_proj",
                "gate",
                exp_inter,
                config.hidden_size,
                &base_mmap,
                &blocks_mmap,
            )?;
            let up_proj = parse_proj_spec(
                bg,
                bl,
                "up_proj",
                "up",
                exp_inter,
                config.hidden_size,
                &base_mmap,
                &blocks_mmap,
            )?;
            let down_proj = parse_proj_spec(
                bg,
                bl,
                "down_proj",
                "down",
                config.hidden_size,
                exp_inter,
                &base_mmap,
                &blocks_mmap,
            )?;
            layers.push(LiquidLayerSpec {
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        Ok(Self {
            base_mmap,
            blocks_mmap,
            layers,
        })
    }

    /// Computes `y = (W_base + W_tmac + B_lora * A_lora) * x` directly from mmap slices.
    pub fn matvec_proj(&self, spec: &LiquidProjSpec, x: &[f32]) -> Result<Vec<f32>> {
        self.matvec_proj_threads(spec, x, 1)
    }

    /// Sparse row-skip `y[i] = (W_base + W_tmac + B_lora * A_lora)[active_rows[i]] * x`.
    /// Computes ONLY the indexed rows, returning a vector of length `active_rows.len()`.
    pub fn matvec_proj_sparse_rows(
        &self,
        spec: &LiquidProjSpec,
        x: &[f32],
        active_rows: &[u32],
    ) -> Result<Vec<f32>> {
        if x.len() != spec.cols {
            return Err(InferError::new(
                "liquid_matvec_dim",
                format!("expected x.len() == {}, got {}", spec.cols, x.len()),
            ));
        }
        let mut h_lora = vec![0.0f32; spec.lora_rank];
        if spec.lora_rank > 0 {
            let a_bytes = self.blocks_mmap.slice(spec.lora_a_offset, spec.lora_a_bytes)?;
            for (k, h_slot) in h_lora.iter_mut().enumerate() {
                let row = &a_bytes[k * spec.cols..(k + 1) * spec.cols];
                let mut acc = 0.0f32;
                for (c, &xv) in x.iter().enumerate() {
                    acc += (row[c] as i8 as f32) * xv;
                }
                *h_slot = acc * spec.lora_a_scale;
            }
        }

        let base_packed = self.base_mmap.slice(spec.packed_offset, spec.packed_bytes)?;
        let base_scales = self.base_mmap.slice(spec.scales_offset, spec.scales_bytes)?;
        let tmac_packed = self.blocks_mmap.slice(spec.tmac_pack_offset, spec.tmac_pack_bytes)?;
        let b_bytes = self.blocks_mmap.slice(spec.lora_b_offset, spec.lora_b_bytes)?;

        let cols_padded_bg = spec.n_groups * spec.group_size;
        let bg_row_bytes = match spec.base_bits {
            4 => cols_padded_bg / 2,
            2 => cols_padded_bg / 4,
            0 => 0,
            other => {
                return Err(InferError::new(
                    "unsupported_base_bits",
                    format!("unsupported base_bits {other}"),
                ))
            }
        };
        let tmac_row_bytes = spec.cols.div_ceil(4);
        let mut out = vec![0.0f32; active_rows.len()];
        let mut single = [0.0f32; 1];
        for (idx, &row_u32) in active_rows.iter().enumerate() {
            let r = row_u32 as usize;
            if r >= spec.rows {
                return Err(InferError::policy(
                    "nidx_row_oob",
                    format!("active row {r} >= spec.rows {}", spec.rows),
                ));
            }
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
                r,
                &mut single,
            )?;
            out[idx] = single[0];
        }
        Ok(out)
    }

    /// Sparse column-gather `y = (W_base + W_tmac + B_lora * A_lora)[:, active_cols] * active_vals`.
    /// Skips all inactive columns completely for exact mathematical parity with a zero-masked dense vector.
    pub fn matvec_proj_sparse_cols(
        &self,
        spec: &LiquidProjSpec,
        active_vals: &[f32],
        active_cols: &[u32],
    ) -> Result<Vec<f32>> {
        if active_vals.len() != active_cols.len() {
            return Err(InferError::new(
                "liquid_sparse_dim",
                "active_vals and active_cols length mismatch",
            ));
        }
        for &c in active_cols {
            if (c as usize) >= spec.cols {
                return Err(InferError::policy(
                    "nidx_col_oob",
                    format!("active col {c} >= spec.cols {}", spec.cols),
                ));
            }
        }

        let mut h_lora = vec![0.0f32; spec.lora_rank];
        if spec.lora_rank > 0 {
            let a_bytes = self.blocks_mmap.slice(spec.lora_a_offset, spec.lora_a_bytes)?;
            for (k, h_slot) in h_lora.iter_mut().enumerate() {
                let row = &a_bytes[k * spec.cols..(k + 1) * spec.cols];
                let mut acc = 0.0f32;
                for (&c_u32, &xv) in active_cols.iter().zip(active_vals.iter()) {
                    acc += (row[c_u32 as usize] as i8 as f32) * xv;
                }
                *h_slot = acc * spec.lora_a_scale;
            }
        }

        let base_packed = self.base_mmap.slice(spec.packed_offset, spec.packed_bytes)?;
        let base_scales = self.base_mmap.slice(spec.scales_offset, spec.scales_bytes)?;
        let tmac_packed = self.blocks_mmap.slice(spec.tmac_pack_offset, spec.tmac_pack_bytes)?;
        let b_bytes = self.blocks_mmap.slice(spec.lora_b_offset, spec.lora_b_bytes)?;

        let cols_padded_bg = spec.n_groups * spec.group_size;
        let bg_row_bytes = match spec.base_bits {
            4 => cols_padded_bg / 2,
            2 => cols_padded_bg / 4,
            0 => 0,
            other => {
                return Err(InferError::new(
                    "unsupported_base_bits",
                    format!("unsupported base_bits {other}"),
                ))
            }
        };
        let tmac_row_bytes = spec.cols.div_ceil(4);
        let mut out = vec![0.0f32; spec.rows];

        // Precompute (group_idx, col, val) runs only for groups containing active columns.
        for (r, out_slot) in out.iter_mut().enumerate() {
            let mut acc_base = 0.0f32;
            if spec.base_bits == 4 && spec.group_size > 0 {
                let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
                let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
                let mut cur_g = usize::MAX;
                let mut gsum = 0.0f32;
                let mut cur_s = 0.0f32;
                for (&c_u32, &xv) in active_cols.iter().zip(active_vals.iter()) {
                    let c = c_u32 as usize;
                    let g = c / spec.group_size;
                    if g != cur_g {
                        if cur_g != usize::MAX {
                            acc_base += gsum * cur_s;
                        }
                        cur_g = g;
                        cur_s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                        gsum = 0.0f32;
                    }
                    let b = rp[c / 2];
                    let code = if (c & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f };
                    gsum += (code as f32 - 7.0) * xv;
                }
                if cur_g != usize::MAX {
                    acc_base += gsum * cur_s;
                }
            } else if spec.base_bits == 2 && spec.group_size > 0 {
                let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
                let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
                let mut cur_g = usize::MAX;
                let mut gsum = 0.0f32;
                let mut cur_s = 0.0f32;
                for (&c_u32, &xv) in active_cols.iter().zip(active_vals.iter()) {
                    let c = c_u32 as usize;
                    let g = c / spec.group_size;
                    if g != cur_g {
                        if cur_g != usize::MAX {
                            acc_base += gsum * cur_s;
                        }
                        cur_g = g;
                        cur_s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                        gsum = 0.0f32;
                    }
                    if cur_s > 0.0 {
                        let b = rp[c / 4];
                        let code = (b >> (2 * (c % 4))) & 0x03;
                        gsum += (code as f32 - 1.5) * xv;
                    }
                }
                if cur_g != usize::MAX {
                    acc_base += gsum * cur_s;
                }
            }

            let tp = &tmac_packed[r * tmac_row_bytes..(r + 1) * tmac_row_bytes];
            let t_scale = spec.tmac_row_scales[r];
            let mut acc_tmac = 0.0f32;
            for (&c_u32, &xv) in active_cols.iter().zip(active_vals.iter()) {
                let c = c_u32 as usize;
                let byte = tp[c / 4];
                let code = (byte >> (2 * (c % 4))) & 0x03;
                if code == 3 {
                    return Err(InferError::new(
                        "residual_reserved_code_3",
                        "reserved projection code 3 disallowed",
                    ));
                }
                acc_tmac += ((code as i32 - 1) as f32) * xv;
            }

            let mut acc_lora = 0.0f32;
            if spec.lora_rank > 0 {
                let brow = &b_bytes[r * spec.lora_rank..(r + 1) * spec.lora_rank];
                for (k, &hk) in h_lora.iter().enumerate() {
                    acc_lora += (brow[k] as i8 as f32) * hk;
                }
                acc_lora *= spec.lora_b_scale;
            }
            *out_slot = acc_base + acc_tmac * t_scale + acc_lora;
        }
        Ok(out)
    }

    /// Multi-threaded row-chunked `y = (W_base + W_tmac + B_lora * A_lora) * x`.
    pub fn matvec_proj_threads(
        &self,
        spec: &LiquidProjSpec,
        x: &[f32],
        threads: usize,
    ) -> Result<Vec<f32>> {
        if x.len() != spec.cols {
            return Err(InferError::new(
                "liquid_matvec_dim",
                format!("expected x.len() == {}, got {}", spec.cols, x.len()),
            ));
        }

        let mut h_lora = vec![0.0f32; spec.lora_rank];
        if spec.lora_rank > 0 {
            let a_bytes = self.blocks_mmap.slice(spec.lora_a_offset, spec.lora_a_bytes)?;
            for (k, h_slot) in h_lora.iter_mut().enumerate() {
                let row = &a_bytes[k * spec.cols..(k + 1) * spec.cols];
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let chunks = spec.cols / 4;
                for i in 0..chunks {
                    let c = i * 4;
                    a0 += (row[c] as i8 as f32) * x[c];
                    a1 += (row[c + 1] as i8 as f32) * x[c + 1];
                    a2 += (row[c + 2] as i8 as f32) * x[c + 2];
                    a3 += (row[c + 3] as i8 as f32) * x[c + 3];
                }
                let mut acc = (a0 + a1) + (a2 + a3);
                for (c, &xv) in x.iter().enumerate().skip(chunks * 4) {
                    acc += (row[c] as i8 as f32) * xv;
                }
                *h_slot = acc * spec.lora_a_scale;
            }
        }

        let base_packed = self.base_mmap.slice(spec.packed_offset, spec.packed_bytes)?;
        let base_scales = self.base_mmap.slice(spec.scales_offset, spec.scales_bytes)?;
        let tmac_packed = self.blocks_mmap.slice(spec.tmac_pack_offset, spec.tmac_pack_bytes)?;
        let b_bytes = self.blocks_mmap.slice(spec.lora_b_offset, spec.lora_b_bytes)?;

        let cols_padded_bg = spec.n_groups * spec.group_size;
        let bg_row_bytes = match spec.base_bits {
            4 => cols_padded_bg / 2,
            2 => cols_padded_bg / 4,
            0 => 0,
            other => {
                return Err(InferError::new(
                    "unsupported_base_bits",
                    format!("unsupported base_bits {other}"),
                ))
            }
        };
        let tmac_row_bytes = spec.cols.div_ceil(4);

        let mut out = vec![0.0f32; spec.rows];
        let eff_threads = threads.clamp(1, 64).min(spec.rows.max(1));
        if eff_threads > 1 && spec.rows >= 32 {
            let chunk_rows = spec.rows.div_ceil(eff_threads);
            let h_lora_ref = &h_lora;
            let queue = std::sync::Mutex::new(out.chunks_mut(chunk_rows).enumerate());
            let mut results: Vec<Result<()>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(eff_threads.saturating_sub(1));
                for _ in 1..eff_threads {
                    if let Ok(h) = std::thread::Builder::new().spawn_scoped(s, || -> Result<()> {
                        loop {
                            let next = { queue.lock().unwrap().next() };
                            let Some((chunk_idx, chunk)) = next else { break };
                            matvec_proj_rows_slice(
                                spec,
                                x,
                                h_lora_ref,
                                base_packed,
                                base_scales,
                                tmac_packed,
                                b_bytes,
                                bg_row_bytes,
                                tmac_row_bytes,
                                chunk_idx * chunk_rows,
                                chunk,
                            )?;
                        }
                        Ok(())
                    }) {
                        handles.push(h);
                    }
                }
                let mut out_res = Vec::with_capacity(handles.len() + 1);
                let main_res: Result<()> = (|| {
                    loop {
                        let next = { queue.lock().unwrap().next() };
                        let Some((chunk_idx, chunk)) = next else { break };
                        matvec_proj_rows_slice(
                            spec,
                            x,
                            h_lora_ref,
                            base_packed,
                            base_scales,
                            tmac_packed,
                            b_bytes,
                            bg_row_bytes,
                            tmac_row_bytes,
                            chunk_idx * chunk_rows,
                            chunk,
                        )?;
                    }
                    Ok(())
                })();
                out_res.push(main_res);
                for h in handles {
                    out_res.push(h.join().unwrap_or_else(|_| {
                        Err(InferError::new("worker_panicked", "liquid matvec worker panicked"))
                    }));
                }
                out_res
            });
            for res in results.drain(..) {
                res?;
            }
        } else {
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
            )?;
        }
        Ok(out)
    }

    pub fn dequantize_dense(&self, spec: &LiquidProjSpec) -> Result<Vec<f32>> {
        let base_packed = self.base_mmap.slice(spec.packed_offset, spec.packed_bytes)?;
        let base_scales = self.base_mmap.slice(spec.scales_offset, spec.scales_bytes)?;
        let tmac_packed = self.blocks_mmap.slice(spec.tmac_pack_offset, spec.tmac_pack_bytes)?;
        let a_bytes = self.blocks_mmap.slice(spec.lora_a_offset, spec.lora_a_bytes)?;
        let b_bytes = self.blocks_mmap.slice(spec.lora_b_offset, spec.lora_b_bytes)?;

        let cols_padded_bg = spec.n_groups * spec.group_size;
        let bg_row_bytes = match spec.base_bits {
            4 => cols_padded_bg / 2,
            2 => cols_padded_bg / 4,
            0 => 0,
            _ => return Err(InferError::new("unsupported_base_bits", "bad base_bits")),
        };
        let tmac_row_bytes = spec.cols.div_ceil(4);

        let mut out = vec![0.0f32; spec.rows * spec.cols];
        for r in 0..spec.rows {
            let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
            let tp = &tmac_packed[r * tmac_row_bytes..(r + 1) * tmac_row_bytes];
            let t_scale = spec.tmac_row_scales[r];
            let brow = &b_bytes[r * spec.lora_rank..(r + 1) * spec.lora_rank];
            for c in 0..spec.cols {
                let mut w = 0.0f32;
                if spec.base_bits == 4 {
                    let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
                    let g = c / spec.group_size;
                    let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                    let b = rp[c / 2];
                    let code = if (c & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f };
                    w += (code as f32 - 7.0) * s;
                } else if spec.base_bits == 2 {
                    let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
                    let g = c / spec.group_size;
                    let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                    let b = rp[c / 4];
                    let k = c % 4;
                    let code = (b >> (2 * k)) & 0x03;
                    w += if s > 0.0 { (code as f32 - 1.5) * s } else { 0.0 };
                }
                let code = (tp[c / 4] >> (2 * (c % 4))) & 0x03;
                if code == 3 {
                    return Err(InferError::new("residual_reserved_code_3", "reserved projection code 3 disallowed"));
                }
                let trit = code as i32 - 1;
                w += (trit as f32) * t_scale;
                let mut lora = 0.0f32;
                for k in 0..spec.lora_rank {
                    let bv = (brow[k] as i8 as f32) * spec.lora_b_scale;
                    let av = (a_bytes[k * spec.cols + c] as i8 as f32) * spec.lora_a_scale;
                    lora += bv * av;
                }
                out[r * spec.cols + c] = w + lora;
            }
        }
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_proj_spec(
    bg_row: &JsonValue,
    bl_row: &JsonValue,
    bg_name: &str,
    short_name: &str,
    expected_rows: usize,
    expected_cols: usize,
    base_mmap: &MmapFile,
    blocks_mmap: &MmapFile,
) -> Result<LiquidProjSpec> {
    let bg_m = bg_row
        .get("matrices")
        .and_then(|m| m.get(bg_name))
        .ok_or_else(|| InferError::new("missing_bg_proj", format!("missing base_groups.{bg_name}")))?;

    // Canonical augur.liquid-ffn-block/1 uses track_c_tmac.matrices.{gate,up,down} & track_a_lora.matrices.{gate,up,down}
    let tc_mats = obj_get_hashed(bl_row, 12, 0x7150_339c_ed90_b058)
        .or_else(|| obj_get_hashed(bl_row, 7, 0xa3b2_7029_8cf9_b56e))
        .and_then(|t| t.get("matrices"))
        .ok_or_else(|| InferError::new("missing_residual", "missing residual.matrices"))?;
    let tc_m = tc_mats
        .get(short_name)
        .or_else(|| tc_mats.get(bg_name))
        .ok_or_else(|| InferError::new("missing_tc_proj", format!("missing residual.{short_name}")))?;

    let ta_mats = obj_get_hashed(bl_row, 12, 0x7ba9_e1ef_3e83_f871)
        .or_else(|| obj_get_hashed(bl_row, 7, 0xa3b2_6e29_8cf9_b208))
        .and_then(|t| t.get("matrices"))
        .ok_or_else(|| InferError::new("missing_adapter", "missing adapter.matrices"))?;
    let ta_m = ta_mats
        .get(short_name)
        .or_else(|| ta_mats.get(bg_name))
        .ok_or_else(|| InferError::new("missing_ta_proj", format!("missing adapter.{short_name}")))?;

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
            format!("{bg_name}: n_groups {n_groups} != {}", cols.div_ceil(group_size)),
        ));
    }

    let packed_offset = bg_m.get("packed_offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let packed_bytes = bg_m.get("packed_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let scales_offset = bg_m.get("scales_offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let scales_bytes = bg_m.get("scales_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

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

    let p_slice = base_mmap.slice(packed_offset, packed_bytes)?;
    let s_slice = base_mmap.slice(scales_offset, scales_bytes)?;
    let p_sha = bg_m
        .get("packed_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| InferError::policy("missing_base_packed_sha256", format!("{bg_name}: missing packed_sha256")))?;
    if sha256_bytes(p_slice) != p_sha {
        return Err(InferError::policy(
            "base_packed_sha256_mismatch",
            format!("{bg_name}: packed_sha256 mismatch"),
        ));
    }
    let s_sha = bg_m
        .get("scales_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| InferError::policy("missing_base_scales_sha256", format!("{bg_name}: missing scales_sha256")))?;
    if sha256_bytes(s_slice) != s_sha {
        return Err(InferError::policy(
            "base_scales_sha256_mismatch",
            format!("{bg_name}: scales_sha256 mismatch"),
        ));
    }

    let rs_arr = tc_m
        .get("row_scales")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| InferError::new("missing_row_scales", format!("{short_name}: missing row_scales")))?;
    let mut tmac_row_scales = Vec::with_capacity(rs_arr.len());
    for item in rs_arr {
        tmac_row_scales.push(item.as_f64().unwrap_or(0.0) as f32);
    }
    if tmac_row_scales.len() != rows {
        return Err(InferError::new("residual_scale_len", format!("{short_name}: row_scales len != rows")));
    }
    let tmac_pack_offset = tc_m.get("pack_offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let tmac_pack_bytes = tc_m.get("pack_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let exp_tmac_bytes = rows
        .checked_mul(cols.div_ceil(4))
        .ok_or_else(|| InferError::new("proj_dim_overflow", "residual_pack_bytes overflow"))?;
    if tmac_pack_bytes != exp_tmac_bytes {
        return Err(InferError::new(
            "bad_residual_bytes",
            format!("{short_name}: residual pack_bytes {tmac_pack_bytes} != {exp_tmac_bytes}"),
        ));
    }
    let tc_slice = blocks_mmap.slice(tmac_pack_offset, tmac_pack_bytes)?;
    let tc_sha = tc_m
        .get("packed_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| InferError::policy("missing_residual_sha256", format!("{short_name}: missing packed_sha256")))?;
    if sha256_bytes(tc_slice) != tc_sha {
        return Err(InferError::policy(
            "residual_sha256_mismatch",
            format!("{short_name}: residual packed_sha256 mismatch"),
        ));
    }

    let a_shape = ta_m
        .get("a_shape")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| InferError::new("missing_a_shape", format!("{short_name}: missing a_shape")))?;
    let b_shape = ta_m
        .get("b_shape")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| InferError::new("missing_b_shape", format!("{short_name}: missing b_shape")))?;
    let lora_rank = a_shape.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let a_cols = a_shape.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let b_rows = b_shape.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let b_rank = b_shape.get(1).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if lora_rank == 0 || a_cols != cols || b_rows != rows || b_rank != lora_rank {
        return Err(InferError::new(
            "bad_adapter_shape",
            format!("{short_name}: invalid adapter shape"),
        ));
    }

    let lora_a_scale = ta_m.get("a_scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let lora_b_scale = ta_m.get("b_scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let lora_a_offset = ta_m.get("a_offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let lora_a_bytes = ta_m.get("a_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let lora_b_offset = ta_m.get("b_offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let lora_b_bytes = ta_m.get("b_bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let exp_a_bytes = lora_rank
        .checked_mul(cols)
        .ok_or_else(|| InferError::new("proj_dim_overflow", "adapter_a_bytes overflow"))?;
    let exp_b_bytes = rows
        .checked_mul(lora_rank)
        .ok_or_else(|| InferError::new("proj_dim_overflow", "adapter_b_bytes overflow"))?;
    if lora_a_bytes != exp_a_bytes || lora_b_bytes != exp_b_bytes {
        return Err(InferError::new(
            "bad_adapter_bytes",
            format!("{short_name}: adapter byte length mismatch"),
        ));
    }
    let a_slice = blocks_mmap.slice(lora_a_offset, lora_a_bytes)?;
    let b_slice = blocks_mmap.slice(lora_b_offset, lora_b_bytes)?;
    let f_sha = ta_m
        .get("factors_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| InferError::policy("missing_adapter_sha256", format!("{short_name}: missing factors_sha256")))?;
    let mut combined = Vec::with_capacity(a_slice.len() + b_slice.len());
    combined.extend_from_slice(a_slice);
    combined.extend_from_slice(b_slice);
    if sha256_bytes(&combined) != f_sha {
        return Err(InferError::policy(
            "adapter_sha256_mismatch",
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

#[derive(Clone)]
pub struct KvCache {
    q8: Option<Vec<kv_q8::Layer>>,
    pub k_layers: Vec<Vec<f32>>,
    pub v_layers: Vec<Vec<f32>>,
    pub kv_dims: Vec<usize>,
    pub seq_len: usize,
    pub(crate) layer_positions: Vec<Vec<usize>>,
}

impl KvCache {
    /// Reconstruct one materialized key/value head in a caller-owned Q8 cache.
    /// Layer-local token indices exclude steps skipped by early exit.
    pub fn dequantize_q8_head(&self, layer: usize, t: usize, head: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        self.q8.as_ref()?.get(layer)?.unpack(t, head)
    }

    fn enable_q8(&mut self, c: &Gemma4Config, prefix: usize, compact: bool) {
        self.q8 = Some((0..c.num_hidden_layers).map(|l| {
            let window = if compact && c.layer_types[l] == LayerType::SlidingAttention {
                c.sliding_window
            } else {
                None
            };
            kv_q8::Layer::new(c.layer_kv_heads(l), c.layer_head_dim(l), prefix, window)
        }).collect());
    }

    fn push(&mut self, l: usize, pos: usize, k: &[f32], v: &[f32]) {
        self.layer_positions[l].push(pos);
        if let Some(layers) = &mut self.q8 {
            layers[l].push(k, v);
        } else {
            self.k_layers[l].extend_from_slice(k);
            self.v_layers[l].extend_from_slice(v);
        }
    }

    fn layer_len(&self, l: usize, dim: usize) -> usize {
        self.q8.as_ref().map_or_else(|| self.k_layers[l].len() / dim, |layers| layers[l].len)
    }

    pub fn truncate_to(&mut self, len: usize) {
        if len >= self.seq_len {
            return;
        }
        self.truncate_unchecked(len);
    }

    pub(crate) fn truncate_unchecked(&mut self, len: usize) {
        for (l, &dim) in self.kv_dims.iter().enumerate() {
            let token_keep = if let Some(positions) = self.layer_positions.get_mut(l) {
                let keep = positions.partition_point(|&p| p < len);
                positions.truncate(keep);
                keep
            } else {
                len
            };
            if let Some(layers) = &mut self.q8 {
                // A skipped position has no Q8 row, even when later tokens do.
                layers[l].truncate(token_keep);
            }
            let n = token_keep.saturating_mul(dim);
            self.k_layers[l].truncate(n);
            self.v_layers[l].truncate(n);
        }
        self.seq_len = len;
    }

    pub fn new_for_config(config: &Gemma4Config) -> Self {
        let kv_dims: Vec<usize> = (0..config.num_hidden_layers)
            .map(|l| config.layer_kv_heads(l) * config.layer_head_dim(l))
            .collect();
        Self {
            q8: None,
            k_layers: vec![Vec::new(); config.num_hidden_layers],
            v_layers: vec![Vec::new(); config.num_hidden_layers],
            kv_dims,
            seq_len: 0,
            layer_positions: vec![Vec::new(); config.num_hidden_layers],
        }
    }

    pub fn new(num_layers: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let kv_dim = num_kv_heads * head_dim;
        Self {
            q8: None,
            k_layers: vec![Vec::new(); num_layers],
            v_layers: vec![Vec::new(); num_layers],
            kv_dims: vec![kv_dim; num_layers],
            seq_len: 0,
            layer_positions: vec![Vec::new(); num_layers],
        }
    }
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
) -> Result<()> {
    let full_tmac_bytes = spec.cols / 4;
    let tail_tmac_start = full_tmac_bytes * 4;
    for (local_r, out_slot) in out.iter_mut().enumerate() {
        let r = start_row + local_r;
        let mut acc_base = 0.0f32;
        if spec.base_bits == 4 {
            let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
            let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
            for g in 0..spec.n_groups {
                let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                let c_start = g * spec.group_size;
                let c_end = (c_start + spec.group_size).min(spec.cols);
                let mut g0 = 0.0f32;
                let mut g1 = 0.0f32;
                let mut g2 = 0.0f32;
                let mut g3 = 0.0f32;
                let mut c = c_start;
                while c + 4 <= c_end {
                    let b0 = rp[c / 2];
                    let b1 = rp[c / 2 + 1];
                    g0 += ((b0 & 0x0f) as f32 - 7.0) * x[c];
                    g1 += (((b0 >> 4) & 0x0f) as f32 - 7.0) * x[c + 1];
                    g2 += ((b1 & 0x0f) as f32 - 7.0) * x[c + 2];
                    g3 += (((b1 >> 4) & 0x0f) as f32 - 7.0) * x[c + 3];
                    c += 4;
                }
                let mut gsum = (g0 + g1) + (g2 + g3);
                while c < c_end {
                    let b = rp[c / 2];
                    let code = if (c & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f };
                    gsum += (code as f32 - 7.0) * x[c];
                    c += 1;
                }
                acc_base += gsum * s;
            }
        } else if spec.base_bits == 2 {
            let rp = &base_packed[r * bg_row_bytes..(r + 1) * bg_row_bytes];
            let rs_bytes = &base_scales[r * spec.n_groups * 4..(r + 1) * spec.n_groups * 4];
            for g in 0..spec.n_groups {
                let s = f32::from_le_bytes(rs_bytes[g * 4..g * 4 + 4].try_into().unwrap());
                if s <= 0.0 {
                    continue;
                }
                let c_start = g * spec.group_size;
                let c_end = (c_start + spec.group_size).min(spec.cols);
                let mut g0 = 0.0f32;
                let mut g1 = 0.0f32;
                let mut g2 = 0.0f32;
                let mut g3 = 0.0f32;
                let mut c = c_start;
                while c + 4 <= c_end {
                    let b = rp[c / 4];
                    g0 += ((b & 0x03) as f32 - 1.5) * x[c];
                    g1 += (((b >> 2) & 0x03) as f32 - 1.5) * x[c + 1];
                    g2 += (((b >> 4) & 0x03) as f32 - 1.5) * x[c + 2];
                    g3 += (((b >> 6) & 0x03) as f32 - 1.5) * x[c + 3];
                    c += 4;
                }
                let mut gsum = (g0 + g1) + (g2 + g3);
                while c < c_end {
                    let b = rp[c / 4];
                    let code = (b >> (2 * (c % 4))) & 0x03;
                    gsum += (code as f32 - 1.5) * x[c];
                    c += 1;
                }
                acc_base += gsum * s;
            }
        }

        let tp = &tmac_packed[r * tmac_row_bytes..(r + 1) * tmac_row_bytes];
        let t_scale = spec.tmac_row_scales[r];
        let mut t0 = 0.0f32;
        let mut t1 = 0.0f32;
        let mut t2 = 0.0f32;
        let mut t3 = 0.0f32;
        for (bi, &byte) in tp[..full_tmac_bytes].iter().enumerate() {
            if (byte & (byte >> 1) & 0x55) != 0 {
                return Err(InferError::new("residual_reserved_code_3", "reserved projection code 3 disallowed"));
            }
            let c = bi * 4;
            t0 += (((byte & 0x03) as i32 - 1) as f32) * x[c];
            t1 += ((((byte >> 2) & 0x03) as i32 - 1) as f32) * x[c + 1];
            t2 += ((((byte >> 4) & 0x03) as i32 - 1) as f32) * x[c + 2];
            t3 += ((((byte >> 6) & 0x03) as i32 - 1) as f32) * x[c + 3];
        }
        let mut acc_tmac = (t0 + t1) + (t2 + t3);
        for c in tail_tmac_start..spec.cols {
            let byte = tp[c / 4];
            let code = (byte >> (2 * (c % 4))) & 0x03;
            if code == 3 {
                return Err(InferError::new("residual_reserved_code_3", "reserved projection code 3 disallowed"));
            }
            let trit = code as i32 - 1;
            acc_tmac += (trit as f32) * x[c];
        }

        let mut acc_lora = 0.0f32;
        if spec.lora_rank > 0 {
            let brow = &b_bytes[r * spec.lora_rank..(r + 1) * spec.lora_rank];
            let l_chunks = spec.lora_rank / 4;
            let mut l0 = 0.0f32;
            let mut l1 = 0.0f32;
            let mut l2 = 0.0f32;
            let mut l3 = 0.0f32;
            for i in 0..l_chunks {
                let k = i * 4;
                l0 += (brow[k] as i8 as f32) * h_lora[k];
                l1 += (brow[k + 1] as i8 as f32) * h_lora[k + 1];
                l2 += (brow[k + 2] as i8 as f32) * h_lora[k + 2];
                l3 += (brow[k + 3] as i8 as f32) * h_lora[k + 3];
            }
            acc_lora = (l0 + l1) + (l2 + l3);
            for k in (l_chunks * 4)..spec.lora_rank {
                acc_lora += (brow[k] as i8 as f32) * h_lora[k];
            }
            acc_lora *= spec.lora_b_scale;
        }

        *out_slot = acc_base + acc_tmac * t_scale + acc_lora;
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "android", test))]
fn physical_count(list: &str, mut siblings: impl FnMut(usize) -> Option<String>) -> Option<usize> {
    let mut cores = std::collections::BTreeSet::new();
    for range in list.trim().split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let first = first.parse::<usize>().ok()?;
        let last = last.parse::<usize>().ok()?;
        if first > last || last > 65535 {
            return None;
        }
        for cpu in first..=last {
            let key = siblings(cpu)?;
            if key.trim().is_empty() {
                return None;
            }
            cores.insert(key.trim().to_owned());
        }
    }
    Some(cores.len())
}

pub fn default_threads() -> usize {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Some(count) = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let list = status
                .lines()
                .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))?;
            physical_count(list, |cpu| {
                std::fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
                ))
                .ok()
            })
        })
    {
        return count.min(available).clamp(1, 8);
    }
    available.clamp(1, 8)
}
#[test]
fn turbo_physical() {
    let siblings = |cpu| Some(format!("{},{}", cpu % 8, cpu % 8 + 8));
    assert_eq!(physical_count("0-15", siblings), Some(8));
    assert_eq!(physical_count("2-4,10,15", siblings), Some(4));
    assert_eq!(physical_count("0-15", |_| None), None);
    assert_eq!(physical_count("5-2", siblings), None);
}

const PREFIX_KV_MAX_ENTRIES: usize = 4;
const PREFIX_KV_MAX_TOTAL_TOKENS: usize = 4096;

struct PrefixKvEntry {
    tokens: Vec<u32>,
    kv: KvCache,
}

pub(crate) struct PendingPrefixKvCommit {
    matched_tokens: Option<Vec<u32>>,
    new_prefix: Option<(Vec<u32>, KvCache)>,
}

pub struct Gemma4Engine {
    pub config: Gemma4Config,
    pub safetensors: SafeTensorsStore,
    pub liquid: LiquidBundle,
    pub threads: usize,
    q8_kv: bool,
    turbo: Option<packed::Turbo>,
    neuron_fastpath: Option<crate::neuron_fastpath::NeuronFastpathState>,
    prefix_kv_cache: std::sync::Mutex<Vec<PrefixKvEntry>>,
    aborted_disconnects: std::sync::atomic::AtomicUsize,
    sse_disconnect_aborts: std::sync::atomic::AtomicUsize,
    sparse_ffn_hits: std::sync::atomic::AtomicU64,
    early_exit_policy_off_requests: std::sync::atomic::AtomicU64,
}

impl Gemma4Engine {
    pub fn load(hf_dir: &Path, liquid_bundle_dir: &Path) -> Result<Self> {
        Self::load_with_threads(hf_dir, liquid_bundle_dir, default_threads())
    }

    pub fn load_with_threads(
        hf_dir: &Path,
        liquid_bundle_dir: &Path,
        threads: usize,
    ) -> Result<Self> {
        if threads == 0 {
            return Err(InferError::usage("invalid_threads", "--threads must be >= 1"));
        }
        let clean_hf = validate_dir_nofollow(hf_dir)?;
        if path_exists_nofollow(&clean_hf.join("SHA256SUMS"))? {
            verify_sha256sums_dir(&clean_hf, &["config.json", "tokenizer.json"])?;
        }
        let config = Gemma4Config::from_hf_dir(&clean_hf)?;
        let safetensors = SafeTensorsStore::open_hf_dir(&clean_hf)?;
        let liquid = LiquidBundle::open_verified(liquid_bundle_dir, &config)?;
        Ok(Self {
            config,
            safetensors,
            liquid,
            threads,
            q8_kv: false,
            turbo: None,
            neuron_fastpath: None,
            prefix_kv_cache: std::sync::Mutex::new(Vec::new()),
            aborted_disconnects: std::sync::atomic::AtomicUsize::new(0),
            sse_disconnect_aborts: std::sync::atomic::AtomicUsize::new(0),
            sparse_ffn_hits: std::sync::atomic::AtomicU64::new(0),
            early_exit_policy_off_requests: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Attaches verified Neuron Index fastpath configuration (default OFF when omitted).
    pub fn with_neuron_fastpath(
        mut self,
        state: crate::neuron_fastpath::NeuronFastpathState,
    ) -> Result<Self> {
        if let Some(idx) = &state.index {
            idx.validate_for_config(&self.config)?;
        }
        if state.early_exit_margin.is_some()
            && state.early_exit_min_layer >= self.config.num_hidden_layers
        {
            return Err(InferError::usage(
                "invalid_early_exit_min_layer",
                format!(
                    "--early-exit-min-layer {} must be < num_hidden_layers {}",
                    state.early_exit_min_layer, self.config.num_hidden_layers
                ),
            ));
        }
        if let Some(profiler) = &state.profiler {
            profiler
                .lock()
                .map_err(|_| InferError::new("profiler_poisoned", "profiler mutex poisoned"))?
                .configure_layers(&self.config)?;
        }
        if let Some(t) = &mut self.turbo {
            t.prepare_neurons(&self.config, &state)?;
        }
        // Prefix keys contain only tokens, so they cannot distinguish FFN masks.
        self.clear_prefix_kv_cache();
        self.neuron_fastpath = Some(state);
        Ok(self)
    }

    /// Appends additive Neuron Index fastpath telemetry fields without touching existing keys.
    pub fn neuron_fastpath_metrics(&self, obj: &mut BTreeMap<String, JsonValue>) {
        let (loaded, skipped, hits, fallbacks, early_exits) =
            if let Some(ref fp) = self.neuron_fastpath {
                let (s, h, f, e) = fp.stats.snapshot();
                (fp.index.is_some(), s, h, f, e)
            } else {
                (false, 0, 0, 0, 0)
            };
        obj.insert("neuron_index_loaded".to_string(), JsonValue::Bool(loaded));
        obj.insert(
            "sparse_ffn_rows_skipped".to_string(),
            JsonValue::Int(skipped.min(i64::MAX as u64) as i64),
        );
        obj.insert(
            "shortlist_hits".to_string(),
            JsonValue::Int(hits.min(i64::MAX as u64) as i64),
        );
        obj.insert(
            "shortlist_fallbacks".to_string(),
            JsonValue::Int(fallbacks.min(i64::MAX as u64) as i64),
        );
        obj.insert(
            "early_exit_tokens".to_string(),
            JsonValue::Int(early_exits.min(i64::MAX as u64) as i64),
        );
    }

    /// Exports accumulated profiler statistics atomically as `AUGNIDX1`, if profiling is active.
    pub fn export_neuron_profile(&self, path: &Path, ffn_top_k: usize, shortlist_k: usize) -> Result<()> {
        let Some(ref fp) = self.neuron_fastpath else {
            return Err(InferError::usage("profiler_inactive", "neuron profiler is not enabled"));
        };
        let Some(ref prof) = fp.profiler else {
            return Err(InferError::usage("profiler_inactive", "neuron profiler is not enabled"));
        };
        let guard = prof
            .lock()
            .map_err(|_| InferError::new("profiler_poisoned", "profiler mutex poisoned"))?;
        let idx = guard.export_index(ffn_top_k, shortlist_k);
        idx.save_atomic(path)
    }

    fn compute_lm_head_logits(&self, x_final: &[f32]) -> Result<Vec<f32>> {
        self.compute_lm_head_logits_ex(x_final).map(|(logits, _)| logits)
    }

    fn try_shortlist_lm_head_logits(
        &self,
        lm_head_name: &str,
        x_final: &[f32],
        fp: &crate::neuron_fastpath::NeuronFastpathState,
    ) -> Result<Option<Vec<f32>>> {
        let Some(ref idx) = fp.index else {
            return Ok(None);
        };
        let Some(short) = idx.shortlist().filter(|v| v.len() >= 2) else {
            return Ok(None);
        };
        let m = self.safetensors.meta(lm_head_name)?;
        // Let the checked dense path report any shape mismatch.
        let cols = x_final.len();
        if m.shape.as_slice() != [self.config.vocab_size, cols] {
            return Ok(None);
        }
        let raw = self.safetensors.raw(lm_head_name)?;
        let mut short_vals = Vec::with_capacity(short.len());
        let mut single = [0.0f32; 1];
        for &tok in short {
            crate::safetensors::matvec_rows_slice(
                raw,
                m.dtype,
                cols,
                x_final,
                tok as usize,
                &mut single,
            );
            let mut v = single[0];
            // Reject non-finite raw projections before softcapping can map +/-inf to +/-cap.
            if !v.is_finite() {
                return Ok(None);
            }
            if let Some(cap) = self.config.final_logit_softcapping {
                if cap > 0.0 {
                    v = (v / cap).tanh() * cap;
                }
            }
            short_vals.push(v);
        }
        if let Some(margin) = crate::neuron_fastpath::top1_top2_margin(&short_vals) {
            if margin >= fp.shortlist_margin {
                let mut full = vec![f32::NEG_INFINITY; self.config.vocab_size];
                for (&tok, &val) in short.iter().zip(short_vals.iter()) {
                    full[tok as usize] = val;
                }
                return Ok(Some(full));
            }
        }
        Ok(None)
    }

    fn compute_lm_head_logits_ex(&self, x_final: &[f32]) -> Result<(Vec<f32>, bool)> {
        let lm_head_name = if self.config.tie_word_embeddings {
            self.safetensors.resolve_name(&[
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])?
        } else {
            self.safetensors.resolve_name(&["lm_head.weight"])?
        };
        if let Some(ref fp) = self.neuron_fastpath {
            let has_shortlist = fp
                .index
                .as_ref()
                .and_then(|i| i.shortlist())
                .is_some_and(|v| v.len() >= 2);
            if has_shortlist {
                if let Some(full) = self.try_shortlist_lm_head_logits(lm_head_name, x_final, fp)? {
                    fp.stats
                        .shortlist_hits
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Ok((full, true));
                }
                fp.stats
                    .shortlist_fallbacks
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let mut logits = self.safetensors.matvec_checked_f32_threads(
            lm_head_name,
            x_final,
            self.config.vocab_size,
            self.threads,
        )?;
        // Reject non-finite raw dense projections before softcapping can map +/-inf to +/-cap.
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(InferError::new(
                "non_finite_logits",
                "lm_head scoring produced non-finite raw logit",
            ));
        }
        if let Some(cap) = self.config.final_logit_softcapping {
            if cap > 0.0 {
                for v in &mut logits {
                    *v = (*v / cap).tanh() * cap;
                }
            }
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(InferError::new(
                "non_finite_logits",
                "lm_head scoring produced non-finite logit",
            ));
        }
        Ok((logits, false))
    }

    pub fn aborted_disconnects(&self) -> usize {
        self.aborted_disconnects
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn sse_disconnect_aborts(&self) -> usize {
        self.sse_disconnect_aborts
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn sparse_ffn_hits(&self) -> u64 {
        self.sparse_ffn_hits
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn early_exit_policy_off_requests(&self) -> u64 {
        self.early_exit_policy_off_requests
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn early_exit_tokens(&self) -> u64 {
        self.neuron_fastpath
            .as_ref()
            .map(|fp| fp.stats.snapshot().3)
            .unwrap_or(0)
    }

    pub fn prefix_kv_cache_tokens(&self) -> usize {
        self.prefix_kv_cache
            .lock()
            .map(|g| g.iter().map(|e| e.tokens.len()).sum())
            .unwrap_or(0)
    }

    /// Enable Q8 KV storage independently of weight packing.
    pub fn with_q8_kv(mut self) -> Self {
        self.clear_prefix_kv_cache();
        self.q8_kv = true;
        self
    }

    pub fn clear_prefix_kv_cache(&self) {
        if let Ok(mut g) = self.prefix_kv_cache.lock() {
            g.clear();
        }
    }

    pub(crate) fn checkout_prefix_kv_readonly(
        &self,
        prefix: &[u32],
    ) -> (KvCache, usize, Option<Vec<u32>>) {
        let pinned = prefix.len().min(PREFIX_KV_MAX_TOTAL_TOKENS);
        let fresh = || {
            let mut kv = KvCache::new_for_config(&self.config);
            if self.q8_kv {
                kv.enable_q8(&self.config, pinned, true);
            }
            kv
        };
        if prefix.is_empty() {
            return (fresh(), 0, None);
        }
        let Ok(guard) = self.prefix_kv_cache.lock() else {
            return (fresh(), 0, None);
        };
        let mut best_idx: Option<usize> = None;
        let mut best_lcp = 0usize;
        for (idx, entry) in guard.iter().enumerate() {
            let lcp = entry
                .tokens
                .iter()
                .zip(prefix.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if lcp > best_lcp {
                best_lcp = lcp;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let entry = &guard[idx];
            let mut kv = entry.kv.clone();
            let matched = entry.tokens.clone();
            kv.truncate_to(best_lcp);
            // Cached prompts fit entirely in the pinned region, so no
            // circular slots have been populated in this snapshot.
            if let Some(layers) = &mut kv.q8 {
                for layer in layers {
                    layer.prefix = pinned;
                }
            }
            return (kv, best_lcp, Some(matched));
        }
        (fresh(), 0, None)
    }

    pub(crate) fn stage_prefix_kv_commit(
        &self,
        matched_tokens: Option<Vec<u32>>,
        prefix: &[u32],
        kv: &KvCache,
    ) -> Option<PendingPrefixKvCommit> {
        let new_prefix = if !prefix.is_empty()
            && prefix.len() <= PREFIX_KV_MAX_TOTAL_TOKENS
            && kv.seq_len == prefix.len()
        {
            Some((prefix.to_vec(), kv.clone()))
        } else {
            None
        };
        if matched_tokens.is_none() && new_prefix.is_none() {
            return None;
        }
        Some(PendingPrefixKvCommit {
            matched_tokens,
            new_prefix,
        })
    }

    pub(crate) fn commit_prefix_kv(&self, pending: PendingPrefixKvCommit) {
        let Ok(mut guard) = self.prefix_kv_cache.lock() else {
            return;
        };
        if let Some(matched) = pending.matched_tokens {
            if let Some(pos) = guard.iter().position(|e| e.tokens == matched) {
                let entry = guard.remove(pos);
                guard.push(entry);
            }
        }
        if let Some((prefix, kv)) = pending.new_prefix {
            if prefix.is_empty()
                || prefix.len() > PREFIX_KV_MAX_TOTAL_TOKENS
                || kv.seq_len != prefix.len()
            {
                return;
            }
            if let Some(pos) = guard.iter().position(|e| e.tokens.as_slice() == prefix) {
                let existing = guard.remove(pos);
                guard.push(existing);
                return;
            }
            guard.push(PrefixKvEntry { tokens: prefix, kv });
            while guard.len() > PREFIX_KV_MAX_ENTRIES {
                guard.remove(0);
            }
            while guard.iter().map(|e| e.tokens.len()).sum::<usize>() > PREFIX_KV_MAX_TOTAL_TOKENS
                && guard.len() > 1
            {
                guard.remove(0);
            }
        }
    }

    fn resolve_layer_tensor(&self, layer: usize, suffix: &str) -> Result<&str> {
        let lm = format!("model.language_model.layers.{layer}.{suffix}");
        let std_name = format!("model.layers.{layer}.{suffix}");
        if self.safetensors.has_tensor(&lm) {
            Ok(self.safetensors.resolve_name(&[lm.as_str()])?)
        } else {
            Ok(self.safetensors.resolve_name(&[std_name.as_str()])?)
        }
    }

    fn read_checked_norm(&self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        let w = self.safetensors.read_f32_vec(name)?;
        if w.len() != expected_len {
            return Err(InferError::new(
                "norm_shape_mismatch",
                format!("{name}: len {} != expected {expected_len}", w.len()),
            ));
        }
        Ok(w)
    }

    fn compute_ple_for_token(&self, token_id: u32, inputs_embeds: &[f32]) -> Result<Vec<f32>> {
        let ple_dim = self.config.hidden_size_per_layer_input;
        let total_ple = self
            .config
            .num_hidden_layers
            .checked_mul(ple_dim)
            .ok_or_else(|| InferError::new("ple_dim_overflow", "num_hidden_layers*ple_dim overflow"))?;
        if token_id as usize >= self.config.vocab_size_per_layer_input {
            return Err(InferError::new(
                "ple_token_oob",
                format!("token_id {token_id} >= vocab_size_per_layer_input {}", self.config.vocab_size_per_layer_input),
            ));
        }
        let ple_embed_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens_per_layer.weight",
            "model.embed_tokens_per_layer.weight",
        ])?;
        let mut tok_ple = self.safetensors.read_row_f32(ple_embed_name, token_id as usize)?;
        if tok_ple.len() != total_ple {
            return Err(InferError::new("ple_embed_dim", "embed_tokens_per_layer dim mismatch"));
        }
        let tok_scale = (ple_dim as f32).sqrt();
        for v in &mut tok_ple {
            *v *= tok_scale;
        }

        let proj_name = self.safetensors.resolve_name(&[
            "model.language_model.per_layer_model_projection.weight",
            "model.per_layer_model_projection.weight",
        ])?;
        let mut proj = self
            .safetensors
            .matvec_checked_f32_threads(proj_name, inputs_embeds, total_ple, self.threads)?;
        let model_proj_scale = 1.0f32 / (self.config.hidden_size as f32).sqrt();
        for v in &mut proj {
            *v *= model_proj_scale;
        }

        let norm_name = self.safetensors.resolve_name(&[
            "model.language_model.per_layer_projection_norm.weight",
            "model.per_layer_projection_norm.weight",
        ])?;
        let norm_w = self.read_checked_norm(norm_name, ple_dim)?;
        let inv_sqrt2 = 1.0f32 / 2.0f32.sqrt();
        let mut out = vec![0.0f32; total_ple];
        for l in 0..self.config.num_hidden_layers {
            let s = l * ple_dim;
            let normed = rms_norm(&proj[s..s + ple_dim], &norm_w, self.config.rms_norm_eps)?;
            for d in 0..ple_dim {
                out[s + d] = (normed[d] + tok_ple[s + d]) * inv_sqrt2;
            }
        }
        Ok(out)
    }

    pub fn forward_token(&self, token_id: u32, pos: usize, kv: &mut KvCache) -> Result<Vec<f32>> {
        self.forward_token_with_logits(token_id, pos, kv, true)
    }

    pub fn forward_token_with_logits(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        compute_logits: bool,
    ) -> Result<Vec<f32>> {
        self.forward_token_with_logits_and_policy(token_id, pos, kv, compute_logits, true)
    }

    pub fn forward_token_with_logits_and_policy(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        compute_logits: bool,
        allow_early_exit: bool,
    ) -> Result<Vec<f32>> {
        if self.q8_kv && kv.q8.is_none() && pos == 0 && kv.seq_len == 0 {
            // Caller-owned caches support arbitrary truncate_to. Only the
            // generation path knows the prefix and rewind bounds.
            kv.enable_q8(&self.config, 0, false);
        }
        if self.q8_kv != kv.q8.is_some() || kv.q8.as_ref().is_some_and(|layers| {
            pos != kv.seq_len || layers.len() != self.config.num_hidden_layers
                || layers.iter().enumerate().any(|(l, layer)| {
                    !layer.matches(self.config.layer_kv_heads(l), self.config.layer_head_dim(l))
                })
        }) {
            return Err(InferError::new("kv_mode", "KV mode or position mismatch"));
        }
        if let Some(t) = &self.turbo {
            if pos != kv.seq_len {
                return Err(packed::invalid());
            }
            return t.batch(self, &[token_id], kv, compute_logits, allow_early_exit)
                .map(|mut v| v.pop().unwrap_or_default());
        }
        if (token_id as usize) >= self.config.vocab_size {
            return Err(InferError::new(
                "token_id_oob",
                format!("token_id {token_id} >= vocab_size {}", self.config.vocab_size),
            ));
        }
        if kv.k_layers.len() != self.config.num_hidden_layers
            || kv.v_layers.len() != self.config.num_hidden_layers
            || kv.layer_positions.len() != self.config.num_hidden_layers
        {
            return Err(InferError::new("kv_cache_layers", "KvCache layer count mismatch"));
        }
        let embed_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ])?;
        let mut x = self.safetensors.read_row_f32(embed_name, token_id as usize)?;
        let h_dim = self.config.hidden_size;
        if x.len() != h_dim {
            return Err(InferError::new(
                "embed_dim_mismatch",
                format!("embed row len {} != hidden_size {h_dim}", x.len()),
            ));
        }
        // Gemma4TextScaledWordEmbedding: multiply by sqrt(hidden_size)
        let embed_scale = (h_dim as f32).sqrt();
        for v in &mut x {
            *v *= embed_scale;
        }

        let ple_all = if self.config.hidden_size_per_layer_input > 0 {
            Some(self.compute_ple_for_token(token_id, &x)?)
        } else {
            None
        };

        let n_heads = self.config.num_attention_heads;
        let first_kv_shared = self
            .config
            .num_hidden_layers
            .saturating_sub(self.config.num_kv_shared_layers);
        let mut last_non_shared_by_type: BTreeMap<LayerType, usize> = BTreeMap::new();

        for l in 0..self.config.num_hidden_layers {
            let l_type = self.config.layer_types[l];
            let hd = self.config.layer_head_dim(l);
            let n_kv = self.config.layer_kv_heads(l);
            let kv_dim = n_kv * hd;
            let gqa_group = n_heads / n_kv;
            let rope = self.config.layer_rope(l);
            let is_sliding = l_type == LayerType::SlidingAttention;
            let is_kv_shared = self.config.num_kv_shared_layers > 0 && l >= first_kv_shared;

            let residual = x.clone();
            let in_norm_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "input_layernorm.weight")?,
                h_dim,
            )?;
            let x_norm = rms_norm(&x, &in_norm_w, self.config.rms_norm_eps)?;

            let q_name = self.resolve_layer_tensor(l, "self_attn.q_proj.weight")?;
            let o_name = self.resolve_layer_tensor(l, "self_attn.o_proj.weight")?;
            let qn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "self_attn.q_norm.weight")?,
                hd,
            )?;

            let mut q = self.safetensors.matvec_checked_f32_threads(
                q_name,
                &x_norm,
                n_heads * hd,
                self.threads,
            )?;
            for h in 0..n_heads {
                let s = h * hd;
                let normed = rms_norm(&q[s..s + hd], &qn_w, self.config.rms_norm_eps)?;
                q[s..s + hd].copy_from_slice(&normed);
            }
            apply_rope_params(&mut q, n_heads, hd, pos, rope);

            let kv_source_layer = if is_kv_shared {
                *last_non_shared_by_type.get(&l_type).ok_or_else(|| {
                    InferError::new("kv_shared_no_source", format!("layer {l}: no source KV layer"))
                })?
            } else {
                let k_name = self.resolve_layer_tensor(l, "self_attn.k_proj.weight")?;
                let kn_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "self_attn.k_norm.weight")?,
                    hd,
                )?;
                let k_raw = self.safetensors.matvec_checked_f32_threads(
                    k_name,
                    &x_norm,
                    kv_dim,
                    self.threads,
                )?;
                let use_alt_attn = self.config.attention_k_eq_v && !is_sliding;
                let mut v = if !use_alt_attn {
                    let v_name = self.resolve_layer_tensor(l, "self_attn.v_proj.weight")?;
                    self.safetensors
                        .matvec_checked_f32_threads(v_name, &x_norm, kv_dim, self.threads)?
                } else {
                    k_raw.clone()
                };
                let mut k = k_raw;
                for h in 0..n_kv {
                    let s = h * hd;
                    let kn = rms_norm(&k[s..s + hd], &kn_w, self.config.rms_norm_eps)?;
                    k[s..s + hd].copy_from_slice(&kn);
                    let vn = rms_norm_no_scale(&v[s..s + hd], self.config.rms_norm_eps);
                    v[s..s + hd].copy_from_slice(&vn);
                }
                apply_rope_params(&mut k, n_kv, hd, pos, rope);
                kv.push(l, pos, &k, &v);
                last_non_shared_by_type.insert(l_type, l);
                l
            };

            let avail_t = kv.layer_len(kv_source_layer, kv_dim);
            let t_end = (pos + 1).min(avail_t);
            let t_start = if is_sliding {
                match self.config.sliding_window {
                    Some(sw) => {
                        let cutoff = (pos + 1).saturating_sub(sw);
                        kv.layer_positions[kv_source_layer][..t_end]
                            .partition_point(|&p| p < cutoff)
                    }
                    None => 0,
                }
            } else {
                0
            };
            let attn_len = t_end - t_start;
            let mut attn_out = vec![0.0f32; n_heads * hd];
            if attn_len > 0 {
                let mut scratch = Vec::new();
                for h in 0..n_heads {
                    let kv_h = h / gqa_group;
                    let q_head = &q[h * hd..(h + 1) * hd];
                    if let Some(layers) = &kv.q8 {
                        layers[kv_source_layer].attend(t_start..t_end, kv_h, q_head,
                            &mut attn_out[h * hd..(h + 1) * hd], &mut scratch);
                        continue;
                    }
                    let mut scores = vec![0.0f32; attn_len];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let k_off = t * kv_dim + kv_h * hd;
                        let k_head = &kv.k_layers[kv_source_layer][k_off..k_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_head[d] * k_head[d];
                        }
                        // Gemma4TextAttention: scaling = 1.0
                        scores[si] = dot;
                    }
                    softmax_inplace(&mut scores);
                    let out_head = &mut attn_out[h * hd..(h + 1) * hd];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let w = scores[si];
                        let v_off = t * kv_dim + kv_h * hd;
                        let v_head = &kv.v_layers[kv_source_layer][v_off..v_off + hd];
                        for d in 0..hd {
                            out_head[d] += w * v_head[d];
                        }
                    }
                }
            }

            let proj_out = self
                .safetensors
                .matvec_checked_f32_threads(o_name, &attn_out, h_dim, self.threads)?;
            let post_attn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_attention_layernorm.weight")?,
                h_dim,
            )?;
            let attn_normed = rms_norm(&proj_out, &post_attn_w, self.config.rms_norm_eps)?;
            for i in 0..h_dim {
                x[i] = residual[i] + attn_normed[i];
            }

            // 4-norm sandwich MLP block: pre_feedforward_layernorm -> MLP -> post_feedforward_layernorm -> + residual
            let residual2 = x.clone();
            let pre_ffn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "pre_feedforward_layernorm.weight")?,
                h_dim,
            )?;
            let mlp_in = rms_norm(&x, &pre_ffn_w, self.config.rms_norm_eps)?;

            let spec = &self.liquid.layers[l];
            let width = self.config.layer_intermediate_size(l);
            let sparse_rows = self
                .neuron_fastpath
                .as_ref()
                .and_then(|fp| fp.index.as_ref())
                .and_then(|idx| idx.sparse_rows_for_width(l, width));
            let mlp_raw = if let Some(active_rows) = sparse_rows {
                let mut gate = self
                    .liquid
                    .matvec_proj_sparse_rows(&spec.gate_proj, &mlp_in, active_rows)?;
                let up = self
                    .liquid
                    .matvec_proj_sparse_rows(&spec.up_proj, &mlp_in, active_rows)?;
                for i in 0..gate.len() {
                    let g = match self.config.hidden_activation {
                        HiddenActivation::GeluTanh => gelu_pytorch_tanh(gate[i]),
                        HiddenActivation::Silu => silu(gate[i]),
                    };
                    gate[i] = g * up[i];
                }
                self.sparse_ffn_hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Some(ref fp) = self.neuron_fastpath {
                    let skipped = width - active_rows.len();
                    fp.stats
                        .sparse_ffn_rows_skipped
                        .fetch_add(skipped as u64, std::sync::atomic::Ordering::Relaxed);
                    if let Some(ref prof) = fp.profiler {
                        let mut dense_act = vec![0.0f32; width];
                        for (&r, &val) in active_rows.iter().zip(gate.iter()) {
                            dense_act[r as usize] = val;
                        }
                        if let Ok(mut pg) = prof.lock() {
                            pg.record_ffn(l, &dense_act);
                        }
                    }
                }
                self.liquid
                    .matvec_proj_sparse_cols(&spec.down_proj, &gate, active_rows)?
            } else {
                let mut gate =
                    self.liquid
                        .matvec_proj_threads(&spec.gate_proj, &mlp_in, self.threads)?;
                let up =
                    self.liquid
                        .matvec_proj_threads(&spec.up_proj, &mlp_in, self.threads)?;
                for i in 0..gate.len() {
                    let g = match self.config.hidden_activation {
                        HiddenActivation::GeluTanh => gelu_pytorch_tanh(gate[i]),
                        HiddenActivation::Silu => silu(gate[i]),
                    };
                    gate[i] = g * up[i];
                }
                if let Some(ref fp) = self.neuron_fastpath {
                    if let Some(ref prof) = fp.profiler {
                        if let Ok(mut pg) = prof.lock() {
                            pg.record_ffn(l, &gate);
                        }
                    }
                }
                self.liquid
                    .matvec_proj_threads(&spec.down_proj, &gate, self.threads)?
            };
            let post_ffn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_feedforward_layernorm.weight")?,
                h_dim,
            )?;
            let mlp_normed = rms_norm(&mlp_raw, &post_ffn_w, self.config.rms_norm_eps)?;
            for i in 0..h_dim {
                x[i] = residual2[i] + mlp_normed[i];
            }

            if let Some(ref ple) = ple_all {
                let ple_dim = self.config.hidden_size_per_layer_input;
                let ple_l = &ple[l * ple_dim..(l + 1) * ple_dim];
                let residual3 = x.clone();
                let gate_name = self.resolve_layer_tensor(l, "per_layer_input_gate.weight")?;
                let mut g = self.safetensors.matvec_checked_f32_threads(
                    gate_name,
                    &x,
                    ple_dim,
                    self.threads,
                )?;
                for d in 0..ple_dim {
                    let act = match self.config.hidden_activation {
                        HiddenActivation::GeluTanh => gelu_pytorch_tanh(g[d]),
                        HiddenActivation::Silu => silu(g[d]),
                    };
                    g[d] = act * ple_l[d];
                }
                let p_name = self.resolve_layer_tensor(l, "per_layer_projection.weight")?;
                let p_out = self
                    .safetensors
                    .matvec_checked_f32_threads(p_name, &g, h_dim, self.threads)?;
                let post_ple_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "post_per_layer_input_norm.weight")?,
                    h_dim,
                )?;
                let p_normed = rms_norm(&p_out, &post_ple_w, self.config.rms_norm_eps)?;
                for i in 0..h_dim {
                    x[i] = residual3[i] + p_normed[i];
                }
            }

            if let Ok(ls_name) = self.resolve_layer_tensor(l, "layer_scalar") {
                let ls = self.safetensors.read_f32_vec(ls_name)?;
                if ls.len() != 1 {
                    return Err(InferError::new(
                        "layer_scalar_shape",
                        format!("{ls_name}: len {} != 1", ls.len()),
                    ));
                }
                let scalar = ls[0];
                for v in &mut x {
                    *v *= scalar;
                }
            }

            // Optional confidence early-exit (strictly disabled by default, during profiling, and when request policy is off).
            // Intermediate probes ONLY evaluate the compact shortlist; never fall back to full vocab head.
            if allow_early_exit && compute_logits && l + 1 < self.config.num_hidden_layers {
                if let Some(ref fp) = self.neuron_fastpath {
                    let has_shortlist = fp
                        .index
                        .as_ref()
                        .and_then(|i| i.shortlist())
                        .is_some_and(|v| v.len() >= 2);
                    if has_shortlist && fp.profiler.is_none() && l >= fp.early_exit_min_layer {
                        if let Some(margin_thresh) = fp.early_exit_margin {
                            let lm_head_name = if self.config.tie_word_embeddings {
                                self.safetensors.resolve_name(&[
                                    "lm_head.weight",
                                    "model.language_model.embed_tokens.weight",
                                    "model.embed_tokens.weight",
                                ])?
                            } else {
                                self.safetensors.resolve_name(&["lm_head.weight"])?
                            };
                            let final_norm_w = self.read_checked_norm(
                                self.safetensors.resolve_name(&[
                                    "model.language_model.norm.weight",
                                    "model.norm.weight",
                                ])?,
                                h_dim,
                            )?;
                            let x_tentative =
                                rms_norm(&x, &final_norm_w, self.config.rms_norm_eps)?;
                            if let Some(logits) =
                                self.try_shortlist_lm_head_logits(lm_head_name, &x_tentative, fp)?
                            {
                                if crate::neuron_fastpath::top1_top2_margin_allowing_masked(&logits)
                                    .is_some_and(|margin| margin >= margin_thresh)
                                {
                                    fp.stats
                                        .shortlist_hits
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    fp.stats
                                        .early_exit_tokens
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    kv.seq_len = pos + 1;
                                    return Ok(logits);
                                }
                            }
                        }
                    }
                }
            }
        }
        kv.seq_len = pos + 1;

        if !compute_logits {
            return Ok(Vec::new());
        }

        let final_norm_w = self.read_checked_norm(
            self.safetensors
                .resolve_name(&["model.language_model.norm.weight", "model.norm.weight"])?,
            h_dim,
        )?;
        let x_final = rms_norm(&x, &final_norm_w, self.config.rms_norm_eps)?;

        let logits = self.compute_lm_head_logits(&x_final)?;
        if let Some(ref fp) = self.neuron_fastpath {
            if let Some(ref prof) = fp.profiler {
                if let Ok(mut pg) = prof.lock() {
                    pg.record_logits(&logits);
                }
            }
        }
        Ok(logits)
    }

    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        self.generate_streaming(prompt_tokens, max_tokens, temperature, top_p, seed, |_| true)
            .map(|(toks, _)| toks)
    }

    pub fn generate_streaming<F>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        on_token: F,
    ) -> Result<(Vec<u32>, usize)>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_streaming_cancellable(
            prompt_tokens,
            max_tokens,
            temperature,
            top_p,
            seed,
            || true,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_cancellable<C, F>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        should_continue: C,
        on_token: F,
    ) -> Result<(Vec<u32>, usize)>
    where
        C: FnMut() -> bool,
        F: FnMut(u32) -> bool,
    {
        let (generated, cache_hits, pending) = self.generate_streaming_staged(
            prompt_tokens,
            max_tokens,
            temperature,
            top_p,
            seed,
            should_continue,
            on_token,
        )?;
        if let Some(commit) = pending {
            self.commit_prefix_kv(commit);
        }
        Ok((generated, cache_hits))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_staged<C, F>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        should_continue: C,
        on_token: F,
    ) -> Result<(Vec<u32>, usize, Option<PendingPrefixKvCommit>)>
    where
        C: FnMut() -> bool,
        F: FnMut(u32) -> bool,
    {
        self.generate_streaming_staged_with_policy(
            prompt_tokens,
            max_tokens,
            temperature,
            top_p,
            seed,
            true,
            should_continue,
            on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_streaming_staged_with_policy<C, F>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        allow_early_exit: bool,
        mut should_continue: C,
        mut on_token: F,
    ) -> Result<(Vec<u32>, usize, Option<PendingPrefixKvCommit>)>
    where
        C: FnMut() -> bool,
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(InferError::new("empty_prompt", "prompt produced zero tokens"));
        }
        if !should_continue() {
            return Ok((Vec::new(), 0, None));
        }
        if let Some(t) = &self.turbo {
            return t.generate_streaming_staged(
                self,
                prompt_tokens,
                packed::GenParams {
                    allow_early_exit,
                    max: max_tokens,
                    temp: temperature,
                    top: top_p,
                    seed,
                },
                should_continue,
                on_token,
            );
        }
        let last_prompt_idx = prompt_tokens.len() - 1;
        let prefix = &prompt_tokens[..last_prompt_idx];
        let (mut kv, cache_hits, matched_tokens) = self.checkout_prefix_kv_readonly(prefix);
        for (offset, &tok) in prefix[cache_hits..].iter().enumerate() {
            if !should_continue() {
                return Ok((Vec::new(), 0, None));
            }
            let _ = self.forward_token_with_logits(tok, cache_hits + offset, &mut kv, false)?;
        }
        if !should_continue() {
            return Ok((Vec::new(), 0, None));
        }
        let pending = self.stage_prefix_kv_commit(matched_tokens, prefix, &kv);
        let mut logits = self.forward_token_with_logits_and_policy(
            prompt_tokens[last_prompt_idx],
            last_prompt_idx,
            &mut kv,
            true,
            allow_early_exit,
        )?;

        let mut rng_state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        let mut generated = Vec::with_capacity(max_tokens);
        let mut next_pos = prompt_tokens.len();
        let mut aborted = false;

        for _ in 0..max_tokens {
            if !should_continue() {
                aborted = true;
                break;
            }
            let next_tok = sample_token(&logits, temperature, top_p, &mut rng_state)?;
            generated.push(next_tok);
            let keep_going = on_token(next_tok);
            if !should_continue() {
                aborted = true;
                break;
            }
            if !keep_going || self.config.eos_token_ids.contains(&next_tok) {
                break;
            }
            if generated.len() < max_tokens {
                logits = self.forward_token_with_logits_and_policy(
                    next_tok,
                    next_pos,
                    &mut kv,
                    true,
                    allow_early_exit,
                )?;
                next_pos += 1;
            }
        }
        if !aborted && !should_continue() {
            aborted = true;
        }
        Ok((generated, cache_hits, if aborted { None } else { pending }))
    }

    /// Naive uncached dense-f32 reference forward pass over `tokens[0..len]` matching `Gemma4TextModel`.
    pub fn forward_naive_f32_reference(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let embed_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ])?;
        let seq_len = tokens.len();
        let h_dim = self.config.hidden_size;
        let embed_scale = (h_dim as f32).sqrt();
        let mut hidden: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        let mut ple_seq: Vec<Vec<f32>> = Vec::with_capacity(seq_len);
        for &tok in tokens {
            if (tok as usize) >= self.config.vocab_size {
                return Err(InferError::new(
                    "token_id_oob",
                    format!("token_id {tok} >= vocab_size {}", self.config.vocab_size),
                ));
            }
            let mut row = self.safetensors.read_row_f32(embed_name, tok as usize)?;
            for v in &mut row {
                *v *= embed_scale;
            }
            if self.config.hidden_size_per_layer_input > 0 {
                ple_seq.push(self.compute_ple_for_token(tok, &row)?);
            }
            hidden.push(row);
        }

        let n_heads = self.config.num_attention_heads;
        let first_kv_shared = self
            .config
            .num_hidden_layers
            .saturating_sub(self.config.num_kv_shared_layers);
        type SharedKvSeqMap = BTreeMap<LayerType, (Vec<Vec<f32>>, Vec<Vec<f32>>)>;
        let mut shared_kv_by_type: SharedKvSeqMap = BTreeMap::new();

        for l in 0..self.config.num_hidden_layers {
            let l_type = self.config.layer_types[l];
            let hd = self.config.layer_head_dim(l);
            let n_kv = self.config.layer_kv_heads(l);
            let gqa_group = n_heads / n_kv;
            let rope = self.config.layer_rope(l);
            let is_sliding = l_type == LayerType::SlidingAttention;
            let is_kv_shared = self.config.num_kv_shared_layers > 0 && l >= first_kv_shared;

            let in_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "input_layernorm.weight")?,
                h_dim,
            )?;
            let q_w = self.safetensors.read_checked_2d_f32(
                self.resolve_layer_tensor(l, "self_attn.q_proj.weight")?,
                n_heads * hd,
                h_dim,
            )?;
            let o_w = self.safetensors.read_checked_2d_f32(
                self.resolve_layer_tensor(l, "self_attn.o_proj.weight")?,
                h_dim,
                n_heads * hd,
            )?;
            let qn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "self_attn.q_norm.weight")?,
                hd,
            )?;

            let mut qs = Vec::with_capacity(seq_len);
            let (ks, vs): (Vec<Vec<f32>>, Vec<Vec<f32>>) = if is_kv_shared {
                for (pos, h_vec) in hidden.iter().enumerate() {
                    let xn = rms_norm(h_vec, &in_w, self.config.rms_norm_eps)?;
                    let mut q = dense_matvec(&q_w, n_heads * hd, h_dim, &xn);
                    for h in 0..n_heads {
                        let s = h * hd;
                        let normed = rms_norm(&q[s..s + hd], &qn_w, self.config.rms_norm_eps)?;
                        q[s..s + hd].copy_from_slice(&normed);
                    }
                    apply_rope_params(&mut q, n_heads, hd, pos, rope);
                    qs.push(q);
                }
                shared_kv_by_type
                    .get(&l_type)
                    .ok_or_else(|| {
                        InferError::new(
                            "kv_shared_no_source",
                            format!("layer {l}: shared KV has no prior non-shared source"),
                        )
                    })?
                    .clone()
            } else {
                let k_w = self.safetensors.read_checked_2d_f32(
                    self.resolve_layer_tensor(l, "self_attn.k_proj.weight")?,
                    n_kv * hd,
                    h_dim,
                )?;
                let kn_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "self_attn.k_norm.weight")?,
                    hd,
                )?;
                let use_alt = self.config.attention_k_eq_v && !is_sliding;
                let v_w = if !use_alt {
                    Some(self.safetensors.read_checked_2d_f32(
                        self.resolve_layer_tensor(l, "self_attn.v_proj.weight")?,
                        n_kv * hd,
                        h_dim,
                    )?)
                } else {
                    None
                };
                let mut k_seq = Vec::with_capacity(seq_len);
                let mut v_seq = Vec::with_capacity(seq_len);
                for (pos, h_vec) in hidden.iter().enumerate() {
                    let xn = rms_norm(h_vec, &in_w, self.config.rms_norm_eps)?;
                    let mut q = dense_matvec(&q_w, n_heads * hd, h_dim, &xn);
                    let k_raw = dense_matvec(&k_w, n_kv * hd, h_dim, &xn);
                    let mut v = match &v_w {
                        Some(vw) => dense_matvec(vw, n_kv * hd, h_dim, &xn),
                        None => k_raw.clone(),
                    };
                    let mut k = k_raw;
                    for h in 0..n_heads {
                        let s = h * hd;
                        let normed = rms_norm(&q[s..s + hd], &qn_w, self.config.rms_norm_eps)?;
                        q[s..s + hd].copy_from_slice(&normed);
                    }
                    for h in 0..n_kv {
                        let s = h * hd;
                        let kn = rms_norm(&k[s..s + hd], &kn_w, self.config.rms_norm_eps)?;
                        k[s..s + hd].copy_from_slice(&kn);
                        let vn = rms_norm_no_scale(&v[s..s + hd], self.config.rms_norm_eps);
                        v[s..s + hd].copy_from_slice(&vn);
                    }
                    apply_rope_params(&mut q, n_heads, hd, pos, rope);
                    apply_rope_params(&mut k, n_kv, hd, pos, rope);
                    qs.push(q);
                    k_seq.push(k);
                    v_seq.push(v);
                }
                shared_kv_by_type.insert(l_type, (k_seq.clone(), v_seq.clone()));
                (k_seq, v_seq)
            };

            let post_attn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_attention_layernorm.weight")?,
                h_dim,
            )?;
            let pre_ffn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "pre_feedforward_layernorm.weight")?,
                h_dim,
            )?;
            let post_ffn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_feedforward_layernorm.weight")?,
                h_dim,
            )?;
            let spec = &self.liquid.layers[l];
            let gate_w = self.liquid.dequantize_dense(&spec.gate_proj)?;
            let up_w = self.liquid.dequantize_dense(&spec.up_proj)?;
            let down_w = self.liquid.dequantize_dense(&spec.down_proj)?;

            for pos in 0..seq_len {
                let t_start = if is_sliding {
                    match self.config.sliding_window {
                        Some(sw) => (pos + 1).saturating_sub(sw),
                        None => 0,
                    }
                } else {
                    0
                };
                let t_end = pos + 1;
                let mut attn_out = vec![0.0f32; n_heads * hd];
                for h in 0..n_heads {
                    let kv_h = h / gqa_group;
                    let q_head = &qs[pos][h * hd..(h + 1) * hd];
                    let mut scores = vec![0.0f32; t_end - t_start];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let k_head = &ks[t][kv_h * hd..(kv_h + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_head[d] * k_head[d];
                        }
                        scores[si] = dot;
                    }
                    softmax_inplace(&mut scores);
                    let out_head = &mut attn_out[h * hd..(h + 1) * hd];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let v_head = &vs[t][kv_h * hd..(kv_h + 1) * hd];
                        for d in 0..hd {
                            out_head[d] += scores[si] * v_head[d];
                        }
                    }
                }
                let o_proj = dense_matvec(&o_w, h_dim, n_heads * hd, &attn_out);
                let o_normed = rms_norm(&o_proj, &post_attn_w, self.config.rms_norm_eps)?;
                for i in 0..h_dim {
                    hidden[pos][i] += o_normed[i];
                }
                let mlp_in = rms_norm(&hidden[pos], &pre_ffn_w, self.config.rms_norm_eps)?;
                let mut gate = dense_matvec(&gate_w, spec.gate_proj.rows, spec.gate_proj.cols, &mlp_in);
                let up = dense_matvec(&up_w, spec.up_proj.rows, spec.up_proj.cols, &mlp_in);
                for i in 0..gate.len() {
                    let g = match self.config.hidden_activation {
                        HiddenActivation::GeluTanh => gelu_pytorch_tanh(gate[i]),
                        HiddenActivation::Silu => silu(gate[i]),
                    };
                    gate[i] = g * up[i];
                }
                let down = dense_matvec(&down_w, spec.down_proj.rows, spec.down_proj.cols, &gate);
                let down_normed = rms_norm(&down, &post_ffn_w, self.config.rms_norm_eps)?;
                for i in 0..h_dim {
                    hidden[pos][i] += down_normed[i];
                }

                if self.config.hidden_size_per_layer_input > 0 {
                    let ple_dim = self.config.hidden_size_per_layer_input;
                    let ple_l = &ple_seq[pos][l * ple_dim..(l + 1) * ple_dim];
                    let g_w = self.safetensors.read_checked_2d_f32(
                        self.resolve_layer_tensor(l, "per_layer_input_gate.weight")?,
                        ple_dim,
                        h_dim,
                    )?;
                    let p_w = self.safetensors.read_checked_2d_f32(
                        self.resolve_layer_tensor(l, "per_layer_projection.weight")?,
                        h_dim,
                        ple_dim,
                    )?;
                    let post_ple_w = self.read_checked_norm(
                        self.resolve_layer_tensor(l, "post_per_layer_input_norm.weight")?,
                        h_dim,
                    )?;
                    let mut g = dense_matvec(&g_w, ple_dim, h_dim, &hidden[pos]);
                    for d in 0..ple_dim {
                        let act = match self.config.hidden_activation {
                            HiddenActivation::GeluTanh => gelu_pytorch_tanh(g[d]),
                            HiddenActivation::Silu => silu(g[d]),
                        };
                        g[d] = act * ple_l[d];
                    }
                    let p_out = dense_matvec(&p_w, h_dim, ple_dim, &g);
                    let p_normed = rms_norm(&p_out, &post_ple_w, self.config.rms_norm_eps)?;
                    for i in 0..h_dim {
                        hidden[pos][i] += p_normed[i];
                    }
                }
                if let Ok(ls_name) = self.resolve_layer_tensor(l, "layer_scalar") {
                    let ls = self.safetensors.read_f32_vec(ls_name)?;
                    if ls.len() != 1 {
                        return Err(InferError::new(
                            "layer_scalar_shape",
                            format!("{ls_name}: len {} != 1", ls.len()),
                        ));
                    }
                    let scalar = ls[0];
                    for v in &mut hidden[pos] {
                        *v *= scalar;
                    }
                }
            }
        }

        let final_w = self.read_checked_norm(
            self.safetensors
                .resolve_name(&["model.language_model.norm.weight", "model.norm.weight"])?,
            h_dim,
        )?;
        let x_final = rms_norm(&hidden[seq_len - 1], &final_w, self.config.rms_norm_eps)?;
        let lm_head_name = if self.config.tie_word_embeddings {
            self.safetensors.resolve_name(&[
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])?
        } else {
            self.safetensors.resolve_name(&["lm_head.weight"])?
        };
        let lm_w = self
            .safetensors
            .read_checked_2d_f32(lm_head_name, self.config.vocab_size, h_dim)?;
        let mut logits = dense_matvec(&lm_w, self.config.vocab_size, h_dim, &x_final);
        if let Some(cap) = self.config.final_logit_softcapping {
            if cap > 0.0 {
                for v in &mut logits {
                    *v = (*v / cap).tanh() * cap;
                }
            }
        }
        Ok(logits)
    }
}

fn dense_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    if x.len() != weight.len() || x.is_empty() {
        return Err(InferError::new(
            "rms_norm_len_mismatch",
            format!("rms_norm len mismatch: x={} weight={}", x.len(), weight.len()),
        ));
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(x[i] * inv * weight[i]);
    }
    Ok(out)
}

pub fn rms_norm_no_scale(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    x.iter().map(|&v| v * inv).collect()
}

pub fn apply_rope(vecs: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, rope_theta: f32) {
    apply_rope_params(
        vecs,
        num_heads,
        head_dim,
        pos,
        RopeParams {
            proportional: false,
            rope_theta,
            partial_rotary_factor: 1.0,
        },
    );
}

pub fn apply_rope_params(
    vecs: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope: RopeParams,
) {
    let half = head_dim / 2;
    let rope_angles = if rope.proportional {
        ((rope.partial_rotary_factor * head_dim as f32) / 2.0).floor() as usize
    } else {
        half
    }
    .min(half);

    for h in 0..num_heads {
        let base = h * head_dim;
        for i in 0..rope_angles {
            let freq = 1.0f32 / rope.rope_theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = vecs[base + i];
            let x1 = vecs[base + half + i];
            vecs[base + i] = x0 * cos_a - x1 * sin_a;
            vecs[base + half + i] = x0 * sin_a + x1 * cos_a;
        }
    }
}

#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let inner = k * (x + 0.044715f32 * x * x * x);
    0.5f32 * x * (1.0f32 + inner.tanh())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

pub fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0f32 / sum;
        for v in vals.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn sample_token(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> Result<u32> {
    if logits.is_empty() {
        return Err(InferError::new("empty_logits", "cannot sample from empty logits"));
    }
    if temperature <= 0.0 {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = idx;
            }
        }
        return Ok(best_id as u32);
    }

    let inv_t = 1.0f32 / temperature;
    let mut probs: Vec<f32> = logits.iter().map(|&v| v * inv_t).collect();
    softmax_inplace(&mut probs);

    let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let p_cap = top_p.clamp(1e-6, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &ranked {
        cum += p;
        keep += 1;
        if cum >= p_cap {
            break;
        }
    }
    let slice = &ranked[..keep.max(1)];
    let total: f32 = slice.iter().map(|&(_, p)| p).sum();

    let mut x = *rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let u = (((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 11) as f64) / ((1u64 << 53) as f64);
    let target = (u as f32) * total;

    let mut run = 0.0f32;
    for &(id, p) in slice {
        run += p;
        if run >= target {
            return Ok(id as u32);
        }
    }
    Ok(slice[0].0 as u32)
}

pub const MAX_DAEMON_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_DAEMON_TOKENS: usize = 4096;
pub const MAX_CONCURRENT_CLIENTS: usize = 32;

pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 107;

pub struct SocketGuard {
    pub path: std::path::PathBuf,
    pub dev: u64,
    pub ino: u64,
    pub _lock_file: std::fs::File,
}

impl Drop for SocketGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        if let Ok(meta) = std::fs::symlink_metadata(&self.path) {
            if meta.file_type().is_socket() && meta.dev() == self.dev && meta.ino() == self.ino {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}

pub fn bind_unix_listener_0600(
    sock_path: &Path,
) -> Result<(std::os::unix::net::UnixListener, SocketGuard)> {
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};

    if sock_path.as_os_str().is_empty() || sock_path.to_string_lossy().ends_with('/') {
        return Err(InferError::policy(
            "invalid_socket_path",
            "socket path must not be empty or end with '/'",
        ));
    }
    let abs_sock = if sock_path.is_relative() {
        if let Some(pwd) = std::env::var_os("PWD") {
            let pwd_p = Path::new(&pwd);
            if pwd_p.is_absolute() {
                let _ = validate_dir_nofollow(pwd_p)?;
            }
        }
        let cwd = std::env::current_dir().map_err(|e| {
            InferError::policy("invalid_socket_path", format!("current_dir failed: {e}"))
        })?;
        cwd.join(sock_path)
    } else {
        sock_path.to_path_buf()
    };

    let parent = abs_sock.parent().ok_or_else(|| {
        InferError::policy("invalid_socket_path", "socket path missing parent directory")
    })?;
    let clean_parent = validate_dir_nofollow(parent)?;
    let fname = abs_sock.file_name().ok_or_else(|| {
        InferError::policy("invalid_socket_path", "socket path missing file name")
    })?;
    let canon_sock = clean_parent.join(fname);
    if canon_sock.as_os_str().len() > MAX_UNIX_SOCKET_PATH_BYTES {
        return Err(InferError::policy(
            "invalid_socket_path",
            format!(
                "socket path length {} exceeds {MAX_UNIX_SOCKET_PATH_BYTES}-byte sun_path limit",
                canon_sock.as_os_str().len()
            ),
        ));
    }
    let lock_path = clean_parent.join(format!("{}.lock", fname.to_string_lossy()));

    if let Ok(lmeta) = std::fs::symlink_metadata(&lock_path) {
        if lmeta.file_type().is_symlink() {
            return Err(InferError::policy(
                "socket_lock_symlink_refused",
                format!("refusing symlink lock path {}", lock_path.display()),
            ));
        }
    }
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(crate::security::O_NOFOLLOW_FLAG)
        .open(&lock_path)
        .map_err(|e| {
            InferError::new(
                "socket_lock_open_failed",
                format!("open lock {}: {e}", lock_path.display()),
            )
        })?;
    if let Err(e) = lock_file.try_lock() {
        return Err(InferError::policy(
            "socket_already_locked",
            format!("daemon already holds lock on {}: {e}", lock_path.display()),
        ));
    }

    match std::fs::symlink_metadata(&canon_sock) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(InferError::policy(
                    "socket_symlink_refused",
                    format!("refusing symlink socket path {}", canon_sock.display()),
                ));
            }
            if meta.file_type().is_socket() {
                if UnixStream::connect(&canon_sock).is_ok() {
                    return Err(InferError::policy(
                        "socket_already_active",
                        format!("active daemon already listening at {}", canon_sock.display()),
                    ));
                }
                std::fs::remove_file(&canon_sock).map_err(|e| {
                    InferError::new("socket_cleanup_failed", format!("remove stale socket: {e}"))
                })?;
            } else {
                return Err(InferError::policy(
                    "socket_path_exists",
                    format!("refusing non-socket path {}", canon_sock.display()),
                ));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(InferError::policy(
                "socket_stat_failed",
                format!("stat {}: {e}", canon_sock.display()),
            ));
        }
    }

    use std::os::unix::io::AsRawFd;
    let fname_str = fname.to_string_lossy();
    let mut created_tmp_dir: Option<std::path::PathBuf> = None;
    for attempt in 0..64u32 {
        let stage_name = format!(".augd_{}_{attempt}", std::process::id());
        if stage_name == fname_str.as_ref() {
            continue;
        }
        let candidate = clean_parent.join(&stage_name);
        match std::fs::DirBuilder::new().mode(0o700).create(&candidate) {
            Ok(()) => {
                created_tmp_dir = Some(candidate);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(InferError::new(
                    "socket_bind_failed",
                    format!("create private socket dir {}: {e}", candidate.display()),
                ));
            }
        }
    }

    let tmp_dir = created_tmp_dir.ok_or_else(|| {
        InferError::new(
            "socket_staging_exhausted",
            "unable to allocate private socket staging directory",
        )
    })?;
    let dir_file = match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(crate::security::O_NOFOLLOW_FLAG)
        .open(&tmp_dir)
    {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_dir(&tmp_dir);
            return Err(InferError::new(
                "socket_bind_failed",
                format!("open staging dir {}: {e}", tmp_dir.display()),
            ));
        }
    };
    let proc_sock = format!("/proc/self/fd/{}/s", dir_file.as_raw_fd());
    let tmp_sock = tmp_dir.join("s");
    let listener = match UnixListener::bind(&proc_sock) {
        Ok(l) => l,
        Err(e) => {
            drop(dir_file);
            let _ = std::fs::remove_file(&tmp_sock);
            let _ = std::fs::remove_dir(&tmp_dir);
            return Err(InferError::new(
                "socket_bind_failed",
                format!("bind {proc_sock}: {e}"),
            ));
        }
    };
    if let Err(e) = std::fs::set_permissions(&proc_sock, std::fs::Permissions::from_mode(0o600)) {
        drop(dir_file);
        let _ = std::fs::remove_file(&tmp_sock);
        let _ = std::fs::remove_dir(&tmp_dir);
        return Err(InferError::new(
            "socket_chmod_failed",
            format!("chmod 0600 {proc_sock}: {e}"),
        ));
    }
    if let Err(e) = std::fs::rename(&tmp_sock, &canon_sock) {
        drop(dir_file);
        let _ = std::fs::remove_file(&tmp_sock);
        let _ = std::fs::remove_dir(&tmp_dir);
        return Err(InferError::new(
            "socket_bind_failed",
            format!("rename {} -> {}: {e}", tmp_sock.display(), canon_sock.display()),
        ));
    }
    drop(dir_file);
    let _ = std::fs::remove_dir(&tmp_dir);

    let bound_meta = std::fs::symlink_metadata(&canon_sock).map_err(|e| {
        let _ = std::fs::remove_file(&canon_sock);
        InferError::new("socket_stat_failed", format!("stat bound socket: {e}"))
    })?;
    let guard = SocketGuard {
        path: canon_sock,
        dev: bound_meta.dev(),
        ino: bound_meta.ino(),
        _lock_file: lock_file,
    };
    Ok((listener, guard))
}

pub fn read_bounded_line<R: std::io::BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    let mut pending = Vec::new();
    read_bounded_line_buf(reader, &mut pending, max_bytes)
}

pub fn read_bounded_line_buf<R: std::io::BufRead>(
    reader: &mut R,
    pending: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<Option<String>> {
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            if pending.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            if pending.len() + nl > max_bytes {
                pending.clear();
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "request_too_large",
                ));
            }
            pending.extend_from_slice(&avail[..nl]);
            reader.consume(nl + 1);
            break;
        }
        if pending.len() + avail.len() > max_bytes {
            pending.clear();
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "request_too_large",
            ));
        }
        let n = avail.len();
        pending.extend_from_slice(avail);
        reader.consume(n);
    }
    let mut buf = std::mem::take(pending);
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid_utf8"))
}

fn daemon_err_json(id_val: Option<&JsonValue>, code: &str, msg: &str) -> String {
    let mut obj = BTreeMap::new();
    if let Some(id) = id_val {
        obj.insert("id".to_string(), id.clone());
    }
    obj.insert("ok".to_string(), JsonValue::Bool(false));
    obj.insert("code".to_string(), JsonValue::Str(code.to_string()));
    obj.insert("error".to_string(), JsonValue::Str(msg.to_string()));
    JsonValue::Obj(obj).to_json_string()
}

pub fn handle_daemon_line(
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
    line: &str,
) -> (String, bool) {
    handle_daemon_line_with_lock(engine, tokenizer, line, None)
}

pub fn handle_daemon_line_with_lock(
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
    line: &str,
    infer_lock: Option<&std::sync::Mutex<()>>,
) -> (String, bool) {
    let val = match strict_json_parse(line) {
        Ok(v) => v,
        Err(e) => return (daemon_err_json(None, e.code, &e.message), false),
    };
    let Some(req) = val.as_obj() else {
        return (
            daemon_err_json(None, "invalid_request", "request must be a JSON object"),
            false,
        );
    };
    let id_val = req.get("id");
    let op = match req.get("op") {
        None => "infer",
        Some(v) => match v.as_str() {
            Some(s) => s,
            None => {
                return (
                    daemon_err_json(id_val, "invalid_op", "op must be a string"),
                    false,
                )
            }
        },
    };

    match op {
        "health" => {
            let mut obj = BTreeMap::new();
            if let Some(id) = id_val {
                obj.insert("id".to_string(), id.clone());
            }
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            obj.insert("op".to_string(), JsonValue::Str("health".to_string()));
            engine.metrics(&mut obj);
            obj.insert(
                "vocab_size".to_string(),
                JsonValue::Int(engine.config.vocab_size as i64),
            );
            (JsonValue::Obj(obj).to_json_string(), false)
        }
        "shutdown" => {
            let mut obj = BTreeMap::new();
            if let Some(id) = id_val {
                obj.insert("id".to_string(), id.clone());
            }
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            obj.insert("op".to_string(), JsonValue::Str("shutdown".to_string()));
            (JsonValue::Obj(obj).to_json_string(), true)
        }
        "infer" => {
            let Some(prompt) = req.get("prompt").and_then(|v| v.as_str()) else {
                return (
                    daemon_err_json(id_val, "missing_prompt", "infer request requires string prompt"),
                    false,
                );
            };
            let max_tokens = match req.get("max_tokens") {
                None => 16usize,
                Some(v) => match v.as_u64() {
                    Some(n) if n <= MAX_DAEMON_TOKENS as u64 => n as usize,
                    _ => {
                        return (
                            daemon_err_json(
                                id_val,
                                "invalid_max_tokens",
                                "max_tokens must be integer <= 4096",
                            ),
                            false,
                        )
                    }
                },
            };
            let temperature = match req.get("temperature") {
                None => 0.0f32,
                Some(v) => match v.as_f64() {
                    Some(f) if (f as f32).is_finite() && f >= 0.0 => f as f32,
                    _ => {
                        return (
                            daemon_err_json(
                                id_val,
                                "invalid_temperature",
                                "temperature must be finite >= 0",
                            ),
                            false,
                        )
                    }
                },
            };
            let top_p = match req.get("top_p") {
                None => 0.95f32,
                Some(v) => match v.as_f64() {
                    Some(f) if (f as f32).is_finite() && (f as f32) > 0.0 && f <= 1.0 => f as f32,
                    _ => {
                        return (
                            daemon_err_json(id_val, "invalid_top_p", "top_p must be in (0, 1]"),
                            false,
                        )
                    }
                },
            };
            let seed = match req.get("seed") {
                None => 1u64,
                Some(v) => match v.as_u64() {
                    Some(s) => s,
                    None => {
                        return (
                            daemon_err_json(id_val, "invalid_seed", "seed must be uint"),
                            false,
                        )
                    }
                },
            };
            let prompt_ids = tokenizer.encode(prompt, true);
            let gen_ids = {
                let _infer_guard = infer_lock.map(|m| m.lock().unwrap());
                match engine.generate(&prompt_ids, max_tokens, temperature, top_p, seed) {
                    Ok(g) => g,
                    Err(e) => return (daemon_err_json(id_val, e.code, &e.message), false),
                }
            };
            let reply = tokenizer.decode(&gen_ids);
            let mut obj = BTreeMap::new();
            if let Some(id) = id_val {
                obj.insert("id".to_string(), id.clone());
            }
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            obj.insert(
                "prompt_tokens".to_string(),
                JsonValue::Arr(
                    prompt_ids
                        .iter()
                        .map(|&id| JsonValue::Int(id as i64))
                        .collect(),
                ),
            );
            obj.insert(
                "generated_tokens".to_string(),
                JsonValue::Arr(
                    gen_ids
                        .iter()
                        .map(|&id| JsonValue::Int(id as i64))
                        .collect(),
                ),
            );
            obj.insert("reply".to_string(), JsonValue::Str(reply));
            (JsonValue::Obj(obj).to_json_string(), false)
        }
        other => (
            daemon_err_json(id_val, "unknown_op", &format!("unsupported op '{other}'")),
            false,
        ),
    }
}

pub fn serve_unix_socket(
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
    sock_path: &Path,
) -> Result<()> {
    serve_daemon(engine, tokenizer, Some(sock_path), None)
}

pub fn validate_http_bind_addr(raw: &str) -> Result<std::net::SocketAddr> {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InferError::policy("http_bind_refused", "empty --http-bind"));
    }
    let addr: SocketAddr = if let Some(port_str) = trimmed.strip_prefix("localhost:") {
        let port: u16 = port_str.parse().map_err(|_| {
            InferError::policy("http_bind_refused", format!("invalid --http-bind '{trimmed}'"))
        })?;
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
    } else {
        trimmed.parse().map_err(|_| {
            InferError::policy("http_bind_refused", format!("invalid --http-bind '{trimmed}'"))
        })?
    };
    if let SocketAddr::V6(v6) = addr {
        if v6.scope_id() != 0 {
            return Err(InferError::policy(
                "http_bind_refused",
                "scoped IPv6 address refused for --http-bind",
            ));
        }
    }
    let allowed = match addr.ip() {
        IpAddr::V4(v4) => !v4.is_unspecified() && (v4.is_loopback() || v4.is_private()),
        IpAddr::V6(v6) => !v6.is_unspecified() && (v6.is_loopback() || v6.is_unique_local()),
    };
    if !allowed {
        return Err(InferError::policy(
            "http_bind_refused",
            format!("non-private --http-bind refused: '{trimmed}'"),
        ));
    }
    Ok(addr)
}

pub fn bind_http_listener(raw: &str) -> Result<std::net::TcpListener> {
    crate::security::enforce_readonly_gate()?;
    let addr = validate_http_bind_addr(raw)?;
    std::net::TcpListener::bind(addr)
        .map_err(|e| InferError::new("http_bind_failed", format!("bind {addr}: {e}")))
}

fn http_err_json(code: &str, msg: &str) -> String {
    let mut inner = BTreeMap::new();
    inner.insert("message".to_string(), JsonValue::Str(msg.to_string()));
    inner.insert("type".to_string(), JsonValue::Str("invalid_request_error".to_string()));
    inner.insert("code".to_string(), JsonValue::Str(code.to_string()));
    let mut root = BTreeMap::new();
    root.insert("error".to_string(), JsonValue::Obj(inner));
    JsonValue::Obj(root).to_json_string()
}

const CHAT_DECODE_MARKERS: &[&str] = &[
    "<|channel>",
    "<channel|>",
    "<|thought>",
    "<thought|>",
    "<|thought|>",
    "<|think|>",
    "<|turn>",
    "<turn|>",
    "<|tool>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<end_of_turn>",
    "<eos>",
    "</s>",
    "<bos>",
];

const CONTROL_MARKERS: &[(&str, usize)] = &[
    ("<|channel>", 2),
    ("<|thought>", 2),
    ("<|thought|>", 2),
    ("<|think|>", 2),
    ("<|turn>", 2),
    ("<|tool>", 2),
    ("<|tool_call>", 2),
    ("<|tool_response>", 2),
    ("</s>", 3),
    ("<turn|>", 4),
    ("<channel|>", 4),
    ("<thought|>", 4),
    ("<tool|>", 4),
    ("<tool_call|>", 4),
    ("<tool_response|>", 4),
    ("<end_of_turn>", 4),
    ("<eos>", 4),
    ("<bos>", 4),
];

const STRAY_CONTROL_TAGS: &[&str] = &[
    "<|channel>",
    "<channel|>",
    "<|thought|>",
    "<|thought>",
    "<thought|>",
    "<|think|>",
    "<|turn>",
    "<|tool>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<bos>",
];

fn strip_chat_markers_fixed_point(input: &str) -> String {
    let mut cur = input.to_string();
    loop {
        let mut changed = false;
        let mut next = String::with_capacity(cur.len());
        let mut i = 0usize;
        while i < cur.len() {
            let rest = &cur[i..];
            if let Some(&(m, _)) = CONTROL_MARKERS.iter().find(|&&(m, _)| rest.starts_with(m)) {
                i += m.len();
                changed = true;
            } else if let Some(ch) = rest.chars().next() {
                next.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
        if !changed {
            return next;
        }
        cur = next;
    }
}

fn collect_stop_token_ids(
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
) -> Vec<u32> {
    const STOP_MARKERS: &[&str] = &["<turn|>", "<end_of_turn>", "<eos>", "</s>"];
    let mut stop_ids = engine.config.eos_token_ids.clone();
    for marker in STOP_MARKERS {
        let ids = tokenizer.encode(marker, false);
        if ids.len() == 1 {
            let id = ids[0];
            if Some(id) != tokenizer.bos_id && Some(id) != tokenizer.unk_id {
                let dec = tokenizer.decode(&[id]);
                if (dec.is_empty() || dec.contains(marker)) && !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
    }
    stop_ids
}

fn trim_stop_markers(raw: &str) -> (String, bool) {
    const STOP_MARKERS: &[&str] = &["<turn|>", "<end_of_turn>", "<eos>", "</s>"];
    let mut cut = raw.len();
    let mut hit = false;
    for m in STOP_MARKERS {
        if let Some(pos) = raw[..cut].find(m) {
            cut = pos;
            hit = true;
        }
    }
    (raw[..cut].to_string(), hit)
}

fn strip_nested_span(input: &str, open: &str, close: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < input.len() {
        let rest = &input[i..];
        if rest.starts_with(open) {
            depth += 1;
            i += open.len();
        } else if depth > 0 && rest.starts_with(close) {
            depth -= 1;
            i += close.len();
        } else if let Some(ch) = rest.chars().next() {
            if depth == 0 {
                out.push(ch);
            }
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn strip_tags_linear(input: &str, tags: &[&str]) -> (String, bool) {
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut removed = false;
    while i < input.len() {
        let rest = &input[i..];
        if let Some(&tag) = tags.iter().find(|&&t| rest.starts_with(t)) {
            i += tag.len();
            removed = true;
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    (out, removed)
}

fn trim_trailing_control_prefix(input: &str, streaming: bool) -> &str {
    let mut cur = input;
    loop {
        if streaming {
            let trimmed = cur.trim_end_matches('\u{FFFD}');
            if trimmed.len() != cur.len() {
                cur = trimmed;
                continue;
            }
        }
        let mut cut = 0usize;
        for &(marker, min_final_len) in CONTROL_MARKERS {
            let min_len = if streaming { 1 } else { min_final_len };
            let max_k = marker.len().saturating_sub(1).min(cur.len());
            if max_k < min_len {
                continue;
            }
            for k in (min_len..=max_k).rev() {
                if cur.is_char_boundary(cur.len() - k) && cur.ends_with(&marker[..k]) {
                    cut = cut.max(k);
                    break;
                }
            }
        }
        if cut == 0 {
            return cur;
        }
        cur = &cur[..cur.len() - cut];
    }
}

fn safe_sse_prefix_end(decoded: &str) -> usize {
    trim_trailing_control_prefix(decoded, true).len()
}

fn strip_thought_channel_inner(
    raw: &str,
    hold_partial_thought_label: bool,
    hold_streaming_markers: bool,
) -> String {
    let mut cur = raw.to_string();
    loop {
        let mut next = strip_nested_span(&cur, "<|channel>thought", "<channel|>");
        next = strip_nested_span(&next, "<|thought>", "<thought|>");
        if next != cur {
            cur = next;
            continue;
        }
        if hold_streaming_markers {
            let end = safe_sse_prefix_end(&next);
            if end != next.len() {
                next.truncate(end);
                cur = next;
                continue;
            }
        } else if hold_partial_thought_label {
            let safe = trim_trailing_control_prefix(&next, false);
            if safe.len() != next.len() {
                cur = safe.to_string();
                continue;
            }
        }
        if hold_partial_thought_label {
            if let Some(pos) = next.rfind("<|channel>") {
                let after = &next[pos + "<|channel>".len()..];
                if after.len() < "thought".len() && "thought".starts_with(after) {
                    next.truncate(pos);
                    cur = next;
                    continue;
                }
            }
        }
        let (after_stray, removed) = strip_tags_linear(&next, STRAY_CONTROL_TAGS);
        if !removed {
            return after_stray;
        }
        cur = after_stray;
    }
}

pub fn strip_thought_channel(raw: &str) -> String {
    strip_thought_channel_inner(raw, false, false)
}

pub fn strip_thought_channel_streaming(raw: &str) -> String {
    strip_thought_channel_inner(raw, true, true)
}

pub fn streaming_chat_visible_text(decoded: &str) -> (String, bool) {
    let (trimmed, hit_stop) = trim_stop_markers(decoded);
    let visible = strip_thought_channel_inner(&trimmed, true, true);
    (visible, hit_stop)
}

pub fn finalize_chat_visible_text(decoded: &str) -> (String, bool) {
    let (trimmed, hit_stop) = trim_stop_markers(decoded);
    let visible = strip_thought_channel_inner(&trimmed, true, false);
    (visible, hit_stop)
}

fn format_sse_chat_chunk(
    req_id: u64,
    content: Option<&str>,
    include_role: bool,
    finish_reason: Option<&str>,
) -> String {
    let mut delta_obj = BTreeMap::new();
    if include_role {
        delta_obj.insert("role".to_string(), JsonValue::Str("assistant".to_string()));
    }
    if let Some(c) = content {
        delta_obj.insert("content".to_string(), JsonValue::Str(c.to_string()));
    }
    let mut ch = BTreeMap::new();
    ch.insert("index".to_string(), JsonValue::Int(0));
    ch.insert("delta".to_string(), JsonValue::Obj(delta_obj));
    ch.insert(
        "finish_reason".to_string(),
        match finish_reason {
            Some(r) => JsonValue::Str(r.to_string()),
            None => JsonValue::Null,
        },
    );
    let mut ev = BTreeMap::new();
    ev.insert("id".to_string(), JsonValue::Str(format!("augur-e4b-{req_id}")));
    ev.insert(
        "object".to_string(),
        JsonValue::Str("chat.completion.chunk".to_string()),
    );
    ev.insert("model".to_string(), JsonValue::Str("gemma-4-e4b".to_string()));
    ev.insert("choices".to_string(), JsonValue::Arr(vec![JsonValue::Obj(ch)]));
    format!("data: {}\n\n", JsonValue::Obj(ev).to_json_string())
}

struct ParsedHttpChat {
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    stream: bool,
}

fn parse_http_chat_request(
    body: &[u8],
    tokenizer: &crate::tokenizer::Tokenizer,
) -> std::result::Result<ParsedHttpChat, (u16, String)> {
    if body.len() > 1024 * 1024 {
        return Err((
            413,
            http_err_json("payload_too_large", "request body exceeds 1 MiB"),
        ));
    }
    let raw_str = std::str::from_utf8(body)
        .map_err(|_| (400, http_err_json("invalid_utf8", "body must be UTF-8")))?;
    let root = strict_json_parse(raw_str).map_err(|e| (400, http_err_json(e.code, &e.message)))?;
    if root
        .get("image_rgb")
        .is_some_and(|v| !matches!(v, JsonValue::Null))
    {
        return Err((
            400,
            http_err_json(
                "unsupported_image_input",
                "image_rgb is not supported by gemma-4-e4b",
            ),
        ));
    }
    let stream = match root.get("stream") {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| (400, http_err_json("invalid_stream", "stream must be bool")))?,
    };
    let max_tokens = match root.get("max_tokens") {
        None => 64usize,
        Some(v) => match v.as_u64() {
            Some(n) if (1..=MAX_DAEMON_TOKENS as u64).contains(&n) => n as usize,
            _ => {
                return Err((
                    400,
                    http_err_json("invalid_max_tokens", "invalid max_tokens"),
                ))
            }
        },
    };
    let temperature = match root.get("temperature") {
        None => 0.0f32,
        Some(v) => match v.as_f64() {
            Some(f) if (f as f32).is_finite() && f >= 0.0 => f as f32,
            _ => {
                return Err((
                    400,
                    http_err_json("invalid_temperature", "invalid temperature"),
                ))
            }
        },
    };
    let top_p = match root.get("top_p") {
        None => 0.95f32,
        Some(v) => match v.as_f64() {
            Some(f) if (f as f32).is_finite() && (f as f32) > 0.0 && f <= 1.0 => f as f32,
            _ => return Err((400, http_err_json("invalid_top_p", "invalid top_p"))),
        },
    };
    let seed = match root.get("seed") {
        None => 1u64,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| (400, http_err_json("invalid_seed", "invalid seed")))?,
    };
    let Some(msgs) = root.get("messages").and_then(|v| v.as_arr()) else {
        return Err((
            400,
            http_err_json("invalid_messages", "messages array required"),
        ));
    };
    if msgs.is_empty() {
        return Err((
            400,
            http_err_json("invalid_messages", "messages must be non-empty"),
        ));
    }
    let mut system_parts: Vec<String> = Vec::new();
    let mut turns: Vec<(&str, String)> = Vec::new();
    for m in msgs {
        let Some(role) = m.get("role").and_then(|v| v.as_str()) else {
            return Err((400, http_err_json("invalid_role", "message role required")));
        };
        let content = match m.get("content") {
            Some(JsonValue::Str(s)) => s.clone(),
            Some(JsonValue::Arr(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                        if !joined.is_empty() {
                            joined.push('\n');
                        }
                        joined.push_str(txt);
                    }
                }
                if joined.is_empty() && role != "assistant" {
                    return Err((
                        400,
                        http_err_json("invalid_content", "message content required"),
                    ));
                }
                joined
            }
            Some(JsonValue::Null) if role == "assistant" => String::new(),
            _ => {
                return Err((
                    400,
                    http_err_json("invalid_content", "message content required"),
                ))
            }
        };
        let clean = strip_chat_markers_fixed_point(&content);
        match role {
            "system" => {
                if !clean.is_empty() {
                    system_parts.push(clean);
                }
            }
            "user" => turns.push(("user", clean)),
            "assistant" => turns.push(("model", clean)),
            _ => return Err((400, http_err_json("invalid_role", "unsupported role"))),
        }
    }
    let mut prompt_buf = String::new();
    if !system_parts.is_empty() {
        prompt_buf.push_str("<|turn>system\n");
        prompt_buf.push_str(&system_parts.join("\n\n"));
        prompt_buf.push_str("<turn|>\n");
    }
    for (role, body_text) in turns {
        prompt_buf.push_str("<|turn>");
        prompt_buf.push_str(role);
        prompt_buf.push('\n');
        prompt_buf.push_str(&body_text);
        prompt_buf.push_str("<turn|>\n");
    }
    prompt_buf.push_str("<|turn>model\n");

    let prompt_ids = tokenizer.encode(&prompt_buf, true);
    if prompt_ids.is_empty() {
        return Err((
            400,
            http_err_json("empty_prompt", "formatted prompt tokenized to zero tokens"),
        ));
    }
    Ok(ParsedHttpChat {
        prompt_ids,
        max_tokens,
        temperature,
        top_p,
        seed,
        stream,
    })
}

pub fn handle_http_request(
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
    method: &str,
    path: &str,
    body: &[u8],
    infer_lock: Option<&std::sync::Mutex<()>>,
    req_seq: &std::sync::atomic::AtomicU64,
) -> (u16, String, bool) {
    use std::sync::atomic::Ordering;
    match (method, path) {
        ("GET", "/health") => {
            let mut obj = BTreeMap::new();
            obj.insert("status".to_string(), JsonValue::Str("ok".to_string()));
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            obj.insert("ready".to_string(), JsonValue::Bool(true));
            obj.insert("healthy".to_string(), JsonValue::Bool(true));
            obj.insert("busy".to_string(), JsonValue::Bool(false));
            obj.insert("model".to_string(), JsonValue::Str("gemma-4-e4b".to_string()));
            obj.insert("model_id".to_string(), JsonValue::Str("gemma-4-e4b".to_string()));
            obj.insert(
                "runtime".to_string(),
                JsonValue::Str("pure-rust-gemma4-e4b".to_string()),
            );
            obj.insert(
                "prefix_kv_cache_tokens".to_string(),
                JsonValue::Int(engine.prefix_kv_cache_tokens() as i64),
            );
            let aborted_disconnects = engine.aborted_disconnects() as i64;
            obj.insert(
                "aborted_disconnects".to_string(),
                JsonValue::Int(aborted_disconnects),
            );
            obj.insert(
                "sse_disconnect_aborts".to_string(),
                JsonValue::Int(engine.sse_disconnect_aborts() as i64),
            );
            engine.metrics(&mut obj);
            engine.neuron_fastpath_metrics(&mut obj);
            // Additive telemetry parity keys matching sibling engines (existing keys preserved).
            obj.insert(
                "sparse_ffn_hits".to_string(),
                JsonValue::Int(engine.sparse_ffn_hits().min(i64::MAX as u64) as i64),
            );
            let early_exits = obj
                .get("early_exit_tokens")
                .cloned()
                .unwrap_or_else(|| {
                    JsonValue::Int(engine.early_exit_tokens().min(i64::MAX as u64) as i64)
                });
            obj.insert("early_exits".to_string(), early_exits);
            obj.insert(
                "early_exit_policy_off_requests".to_string(),
                JsonValue::Int(
                    engine
                        .early_exit_policy_off_requests()
                        .min(i64::MAX as u64) as i64,
                ),
            );
            obj.insert(
                "disconnect_aborts".to_string(),
                JsonValue::Int(aborted_disconnects),
            );
            (200, JsonValue::Obj(obj).to_json_string(), false)
        }
        ("POST", "/v1/chat/completions") => {
            let parsed = match parse_http_chat_request(body, tokenizer) {
                Ok(p) => p,
                Err((code, msg)) => return (code, msg, false),
            };
            let stop_ids = collect_stop_token_ids(engine, tokenizer);
            let mut stopped_early = false;
            let (gen_ids, cache_hits) = {
                let _guard = infer_lock.map(|m| m.lock().unwrap());
                match engine.generate_streaming(
                    &parsed.prompt_ids,
                    parsed.max_tokens,
                    parsed.temperature,
                    parsed.top_p,
                    parsed.seed,
                    |tok| {
                        if stop_ids.contains(&tok) {
                            stopped_early = true;
                            return false;
                        }
                        true
                    },
                ) {
                    Ok(res) => res,
                    Err(e) => return (500, http_err_json(e.code, &e.message), false),
                }
            };
            let stop_pos = gen_ids.iter().position(|id| stop_ids.contains(id));
            let decode_slice = match stop_pos {
                Some(pos) => &gen_ids[..pos],
                None => &gen_ids[..],
            };
            let decoded = tokenizer.decode_preserving_markers(decode_slice, CHAT_DECODE_MARKERS);
            let (reply, hit_stop_str) = finalize_chat_visible_text(&decoded);
            let req_id = req_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let finish_reason =
                if stopped_early || stop_pos.is_some() || hit_stop_str || gen_ids.len() < parsed.max_tokens {
                    "stop"
                } else {
                    "length"
                };

            if parsed.stream {
                let sse = format!(
                    "{}{}data: [DONE]\n\n",
                    format_sse_chat_chunk(req_id, Some(&reply), true, None),
                    format_sse_chat_chunk(req_id, None, false, Some(finish_reason)),
                );
                (200, sse, true)
            } else {
                let mut msg_obj = BTreeMap::new();
                msg_obj.insert("role".to_string(), JsonValue::Str("assistant".to_string()));
                msg_obj.insert("content".to_string(), JsonValue::Str(reply));
                let mut choice_obj = BTreeMap::new();
                choice_obj.insert("index".to_string(), JsonValue::Int(0));
                choice_obj.insert("message".to_string(), JsonValue::Obj(msg_obj));
                choice_obj.insert(
                    "finish_reason".to_string(),
                    JsonValue::Str(finish_reason.to_string()),
                );
                let mut usage_obj = BTreeMap::new();
                usage_obj.insert(
                    "prompt_tokens".to_string(),
                    JsonValue::Int(parsed.prompt_ids.len() as i64),
                );
                usage_obj.insert(
                    "completion_tokens".to_string(),
                    JsonValue::Int(gen_ids.len() as i64),
                );
                usage_obj.insert(
                    "total_tokens".to_string(),
                    JsonValue::Int((parsed.prompt_ids.len() + gen_ids.len()) as i64),
                );
                usage_obj.insert(
                    "prefix_cache_hits".to_string(),
                    JsonValue::Int(cache_hits as i64),
                );
                let mut root_obj = BTreeMap::new();
                root_obj.insert("id".to_string(), JsonValue::Str(format!("augur-e4b-{req_id}")));
                root_obj.insert(
                    "object".to_string(),
                    JsonValue::Str("chat.completion".to_string()),
                );
                root_obj.insert("model".to_string(), JsonValue::Str("gemma-4-e4b".to_string()));
                root_obj.insert(
                    "choices".to_string(),
                    JsonValue::Arr(vec![JsonValue::Obj(choice_obj)]),
                );
                root_obj.insert("usage".to_string(), JsonValue::Obj(usage_obj));
                (200, JsonValue::Obj(root_obj).to_json_string(), false)
            }
        }
        _ => (404, http_err_json("not_found", "unknown endpoint"), false),
    }
}

#[cfg(any(test, not(target_os = "linux")))]
fn portable_peer_alive(stream: &std::net::TcpStream) -> bool {
    // SO_ERROR neither waits for request bytes nor changes shared file flags.
    matches!(stream.take_error(), Ok(None))
}

#[cfg(target_os = "linux")]
fn tcp_peer_alive(stream: &std::net::TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    if !matches!(stream.take_error(), Ok(None)) {
        return false;
    }
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 0x0001;
    const POLLERR: i16 = 0x0008;
    const POLLHUP: i16 = 0x0010;
    const POLLNVAL: i16 = 0x0020;
    const MSG_PEEK: i32 = 0x02;
    const MSG_DONTWAIT: i32 = 0x40;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
        fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    let fd = stream.as_raw_fd();
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: pfd points to one initialized PollFd for a live socket descriptor.
    let rc = unsafe { poll(&mut pfd, 1, 0) };
    if rc < 0 {
        return std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
    }
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
        return false;
    }
    if (pfd.revents & POLLIN) == 0 {
        return true;
    }
    let mut b = 0u8;
    // SAFETY: non-blocking 1-byte peek on a live socket descriptor.
    let n = unsafe { recv(fd, &mut b as *mut u8, 1, MSG_PEEK | MSG_DONTWAIT) };
    // A clean FIN only closes the request direction; the reply direction stays usable.
    n >= 0
        || matches!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
        )
}

#[cfg(not(target_os = "linux"))]
fn tcp_peer_alive(stream: &std::net::TcpStream) -> bool {
    portable_peer_alive(stream)
}

#[cfg(target_os = "linux")]
fn tcp_peer_received_fin(stream: &std::net::TcpStream) -> bool {
    use std::os::fd::AsRawFd;
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    const POLLIN: i16 = 0x0001;
    const MSG_PEEK: i32 = 0x02;
    const MSG_DONTWAIT: i32 = 0x40;
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
        fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    let fd = stream.as_raw_fd();
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    // SAFETY: pfd points to one initialized PollFd for a live socket descriptor.
    if unsafe { poll(&mut pfd, 1, 0) } <= 0 || (pfd.revents & POLLIN) == 0 {
        return false;
    }
    let mut b = 0u8;
    // SAFETY: non-blocking 1-byte peek on a live socket descriptor.
    unsafe { recv(fd, &mut b as *mut u8, 1, MSG_PEEK | MSG_DONTWAIT) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn tcp_peer_received_fin(_stream: &std::net::TcpStream) -> bool {
    false
}

fn sse_peer_alive(
    mut probe: &std::net::TcpStream,
    fin_probed: &std::cell::Cell<bool>,
) -> bool {
    use std::io::Write;
    if !tcp_peer_alive(probe) {
        return false;
    }
    if !fin_probed.get() && tcp_peer_received_fin(probe) {
        fin_probed.set(true);
        // Probe an SSE-half-closed client once with a standard comment keepalive
        // so dropped peers trigger RST while valid shutdown(Write) readers stay alive.
        if probe.write_all(b":\n\n").is_err() || probe.flush().is_err() {
            return false;
        }
    }
    true
}

struct DisconnectTracker<'a> {
    engine: &'a Gemma4Engine,
    streaming: bool,
    aborted: std::cell::Cell<bool>,
}

impl<'a> DisconnectTracker<'a> {
    fn new(engine: &'a Gemma4Engine, streaming: bool) -> Self {
        Self {
            engine,
            streaming,
            aborted: std::cell::Cell::new(false),
        }
    }

    fn is_aborted(&self) -> bool {
        self.aborted.get()
    }

    fn abort(&self) {
        if !self.aborted.replace(true) {
            self.engine
                .aborted_disconnects
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.streaming {
                self.engine
                    .sse_disconnect_aborts
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

fn finish_sse(writer: &mut impl std::io::Write, payload: &str) -> std::io::Result<()> {
    writer.write_all(format!("data: {payload}\n\ndata: [DONE]\n\n").as_bytes())?;
    writer.flush()
}

fn acquire_infer_lock_cancellable<'a>(
    infer_lock: &'a std::sync::Mutex<()>,
    mut alive: impl FnMut() -> bool,
) -> Option<std::sync::MutexGuard<'a, ()>> {
    loop {
        if !alive() {
            return None;
        }
        match infer_lock.try_lock() {
            Ok(g) => {
                if !alive() {
                    return None;
                }
                return Some(g);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(std::sync::TryLockError::Poisoned(p)) => {
                let g = p.into_inner();
                if !alive() {
                    return None;
                }
                return Some(g);
            }
        }
    }
}

/// Parses `X-Augur-Early-Exit-Policy` headers case-insensitively.
/// Returns `true` to allow configured early exit (absent or all `"auto"`),
/// or `false` to disable early exit for this request (any `"off"`, conflicting
/// header values, or any unrecognized non-`"auto"` value fails safe to full depth).
pub fn parse_early_exit_policy_headers<'a>(
    headers: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> bool {
    let mut allow_early_exit = true;
    for (k, v) in headers {
        if k.trim_matches(|c: char| c == ' ' || c == '\t')
            .eq_ignore_ascii_case("x-augur-early-exit-policy")
        {
            let val = v.trim_matches(|c: char| c == ' ' || c == '\t');
            if !val.eq_ignore_ascii_case("auto") {
                allow_early_exit = false;
            }
        }
    }
    allow_early_exit
}

pub fn handle_http_tcp_client(
    mut stream: std::net::TcpStream,
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
    infer_lock: &std::sync::Mutex<()>,
    req_seq: &std::sync::atomic::AtomicU64,
) {
    use std::io::{Read, Write};
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let hdr_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > 64 * 1024 {
            let _ = stream.write_all(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
            return;
        }
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    };
    let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]).into_owned();
    let mut lines = hdr_str.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let mut content_len = 0usize;
    let mut header_pairs: Vec<(&str, &str)> = Vec::new();
    for ln in lines {
        if let Some((k, v)) = ln.split_once(':') {
            header_pairs.push((k, v));
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let allow_early_exit = parse_early_exit_policy_headers(header_pairs);
    if content_len > 1024 * 1024 {
        let _ = stream.write_all(b"HTTP/1.1 413 Payload Too Large\r\nConnection: close\r\n\r\n");
        return;
    }
    let body_start = hdr_end + 4;
    while buf.len() < body_start + content_len {
        match stream.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    }
    let body = &buf[body_start..body_start + content_len];
    let parity = engine.o1_budget_ok();
    if method == "POST" && path == "/v1/chat/completions" {
        if let Ok(parsed) = parse_http_chat_request(body, tokenizer) {
            if !allow_early_exit {
                engine
                    .early_exit_policy_off_requests
                    .fetch_add(1, Ordering::Relaxed);
            }
            if parsed.stream {
                let tracker = DisconnectTracker::new(engine, true);
                let fin_probed = std::cell::Cell::new(false);
                if !tcp_peer_alive(&stream) {
                    tracker.abort();
                    return;
                }
                let _ = stream.set_nodelay(true);
                let req_id = req_seq.fetch_add(1, Ordering::Relaxed) + 1;
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nX-Augur-O1-Parity: {parity}\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                );
                if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
                    tracker.abort();
                    return;
                }
                let probe_lock = match stream.try_clone() {
                    Ok(s) => s,
                    Err(_) => {
                        tracker.abort();
                        return;
                    }
                };
                let Some(_guard) = acquire_infer_lock_cancellable(infer_lock, || {
                    sse_peer_alive(&probe_lock, &fin_probed)
                }) else {
                    tracker.abort();
                    return;
                };
                let stop_ids = collect_stop_token_ids(engine, tokenizer);
                let mut emitted_ids: Vec<u32> = Vec::new();
                let mut sent_text = String::new();
                let mut sent_role = false;
                let mut stopped_early = false;
                let peer_probe = match stream.try_clone() {
                    Ok(s) => s,
                    Err(_) => {
                        tracker.abort();
                        return;
                    }
                };
                let gen_res = engine.generate_streaming_staged_with_policy(
                    &parsed.prompt_ids,
                    parsed.max_tokens,
                    parsed.temperature,
                    parsed.top_p,
                    parsed.seed,
                    allow_early_exit,
                    || {
                        if tracker.is_aborted() || !sse_peer_alive(&peer_probe, &fin_probed) {
                            tracker.abort();
                            return false;
                        }
                        true
                    },
                    |tok| {
                        if tracker.is_aborted() || !sse_peer_alive(&peer_probe, &fin_probed) {
                            tracker.abort();
                            return false;
                        }
                        if stop_ids.contains(&tok) {
                            stopped_early = true;
                            return false;
                        }
                        emitted_ids.push(tok);
                        let decoded = tokenizer
                            .decode_preserving_markers(&emitted_ids, CHAT_DECODE_MARKERS);
                        let (visible, hit_stop_str) = streaming_chat_visible_text(&decoded);
                        if let Some(delta) = visible.strip_prefix(sent_text.as_str()) {
                            if !delta.is_empty() {
                                let chunk =
                                    format_sse_chat_chunk(req_id, Some(delta), !sent_role, None);
                                if stream.write_all(chunk.as_bytes()).is_err()
                                    || stream.flush().is_err()
                                {
                                    tracker.abort();
                                    return false;
                                }
                                sent_role = true;
                                sent_text.push_str(delta);
                            }
                        }
                        if hit_stop_str {
                            stopped_early = true;
                            return false;
                        }
                        true
                    },
                );
                if tracker.is_aborted() || !sse_peer_alive(&peer_probe, &fin_probed) {
                    tracker.abort();
                    return;
                }
                match gen_res {
                    Ok((gen_ids, _, pending_commit)) => {
                        let decoded =
                            tokenizer.decode_preserving_markers(&emitted_ids, CHAT_DECODE_MARKERS);
                        let (visible, hit_stop_str) = finalize_chat_visible_text(&decoded);
                        if let Some(delta) = visible.strip_prefix(sent_text.as_str()) {
                            if !delta.is_empty() {
                                let chunk =
                                    format_sse_chat_chunk(req_id, Some(delta), !sent_role, None);
                                if stream.write_all(chunk.as_bytes()).is_err() {
                                    tracker.abort();
                                    return;
                                }
                                sent_role = true;
                            }
                        }
                        if !sent_role {
                            let chunk = format_sse_chat_chunk(req_id, Some(""), true, None);
                            if stream.write_all(chunk.as_bytes()).is_err() {
                                tracker.abort();
                                return;
                            }
                        }
                        let finish_reason = if stopped_early
                            || hit_stop_str
                            || gen_ids.len() < parsed.max_tokens
                        {
                            "stop"
                        } else {
                            "length"
                        };
                        let mut final_choice = BTreeMap::new();
                        final_choice.insert("index".to_string(), JsonValue::Int(0));
                        final_choice.insert("delta".to_string(), JsonValue::Obj(BTreeMap::new()));
                        final_choice.insert(
                            "finish_reason".to_string(),
                            JsonValue::Str(finish_reason.to_string()),
                        );
                        let mut final_ev = BTreeMap::new();
                        final_ev.insert("id".to_string(), JsonValue::Str(format!("augur-e4b-{req_id}")));
                        final_ev.insert(
                            "object".to_string(),
                            JsonValue::Str("chat.completion.chunk".to_string()),
                        );
                        final_ev.insert("model".to_string(), JsonValue::Str("gemma-4-e4b".to_string()));
                        final_ev.insert(
                            "choices".to_string(),
                            JsonValue::Arr(vec![JsonValue::Obj(final_choice)]),
                        );
                        if finish_sse(&mut stream, &JsonValue::Obj(final_ev).to_json_string()).is_err()
                        {
                            tracker.abort();
                            return;
                        }
                        if !tracker.is_aborted() {
                            if let Some(commit) = pending_commit {
                                engine.commit_prefix_kv(commit);
                            }
                        }
                    }
                    Err(e) => {
                        if finish_sse(&mut stream, &http_err_json(e.code, &e.message)).is_err() {
                            tracker.abort();
                        }
                    }
                }
                return;
            }
            let tracker = DisconnectTracker::new(engine, false);
            let probe_lock = match stream.try_clone() {
                Ok(s) => s,
                Err(_) => {
                    tracker.abort();
                    return;
                }
            };
            let Some(_guard) = acquire_infer_lock_cancellable(infer_lock, || {
                tcp_peer_alive(&probe_lock)
            }) else {
                tracker.abort();
                return;
            };
            let peer_probe = match stream.try_clone() {
                Ok(s) => s,
                Err(_) => {
                    tracker.abort();
                    return;
                }
            };
            let stop_ids = collect_stop_token_ids(engine, tokenizer);
            let mut stopped_early = false;
            let gen_res = engine.generate_streaming_staged_with_policy(
                &parsed.prompt_ids,
                parsed.max_tokens,
                parsed.temperature,
                parsed.top_p,
                parsed.seed,
                allow_early_exit,
                || {
                    if tracker.is_aborted() || !tcp_peer_alive(&peer_probe) {
                        tracker.abort();
                        return false;
                    }
                    true
                },
                |tok| {
                    if tracker.is_aborted() || !tcp_peer_alive(&peer_probe) {
                        tracker.abort();
                        return false;
                    }
                    if stop_ids.contains(&tok) {
                        stopped_early = true;
                        return false;
                    }
                    true
                },
            );
            if tracker.is_aborted() || !tcp_peer_alive(&peer_probe) {
                tracker.abort();
                return;
            }
            let (status, resp_body, pending_commit) = match gen_res {
                Ok((gen_ids, cache_hits, pending_commit)) => {
                    let stop_pos = gen_ids.iter().position(|id| stop_ids.contains(id));
                    let decode_slice = match stop_pos {
                        Some(pos) => &gen_ids[..pos],
                        None => &gen_ids[..],
                    };
                    let decoded =
                        tokenizer.decode_preserving_markers(decode_slice, CHAT_DECODE_MARKERS);
                    let (reply, hit_stop_str) = finalize_chat_visible_text(&decoded);
                    let req_id = req_seq.fetch_add(1, Ordering::Relaxed) + 1;
                    let finish_reason = if stopped_early
                        || stop_pos.is_some()
                        || hit_stop_str
                        || gen_ids.len() < parsed.max_tokens
                    {
                        "stop"
                    } else {
                        "length"
                    };
                    let mut msg_obj = BTreeMap::new();
                    msg_obj.insert("role".to_string(), JsonValue::Str("assistant".to_string()));
                    msg_obj.insert("content".to_string(), JsonValue::Str(reply));
                    let mut choice_obj = BTreeMap::new();
                    choice_obj.insert("index".to_string(), JsonValue::Int(0));
                    choice_obj.insert("message".to_string(), JsonValue::Obj(msg_obj));
                    choice_obj.insert(
                        "finish_reason".to_string(),
                        JsonValue::Str(finish_reason.to_string()),
                    );
                    let mut usage_obj = BTreeMap::new();
                    usage_obj.insert(
                        "prompt_tokens".to_string(),
                        JsonValue::Int(parsed.prompt_ids.len() as i64),
                    );
                    usage_obj.insert(
                        "completion_tokens".to_string(),
                        JsonValue::Int(gen_ids.len() as i64),
                    );
                    usage_obj.insert(
                        "total_tokens".to_string(),
                        JsonValue::Int((parsed.prompt_ids.len() + gen_ids.len()) as i64),
                    );
                    usage_obj.insert(
                        "prefix_cache_hits".to_string(),
                        JsonValue::Int(cache_hits as i64),
                    );
                    let mut root_obj = BTreeMap::new();
                    root_obj.insert("id".to_string(), JsonValue::Str(format!("augur-e4b-{req_id}")));
                    root_obj.insert(
                        "object".to_string(),
                        JsonValue::Str("chat.completion".to_string()),
                    );
                    root_obj.insert("model".to_string(), JsonValue::Str("gemma-4-e4b".to_string()));
                    root_obj.insert(
                        "choices".to_string(),
                        JsonValue::Arr(vec![JsonValue::Obj(choice_obj)]),
                    );
                    root_obj.insert("usage".to_string(), JsonValue::Obj(usage_obj));
                    (200u16, JsonValue::Obj(root_obj).to_json_string(), pending_commit)
                }
                Err(e) => (500u16, http_err_json(e.code, &e.message), None),
            };
            let reason = if status == 200 { "OK" } else { "Internal Server Error" };
            let hdr = format!(
                "HTTP/1.1 {status} {reason}\r\nX-Augur-O1-Parity: {parity}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                resp_body.len()
            );
            if stream.write_all(hdr.as_bytes()).is_err()
                || stream.write_all(resp_body.as_bytes()).is_err()
                || stream.flush().is_err()
            {
                tracker.abort();
                return;
            }
            if status == 200 && !tracker.is_aborted() {
                if let Some(commit) = pending_commit {
                    engine.commit_prefix_kv(commit);
                }
            }
            return;
        }
    }
    let (status, resp_body, is_sse) =
        handle_http_request(engine, tokenizer, method, path, body, Some(infer_lock), req_seq);
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    let ctype = if is_sse { "text/event-stream" } else { "application/json" };
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nX-Augur-O1-Parity: {parity}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        resp_body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(resp_body.as_bytes());
    let _ = stream.flush();
}

pub fn serve_daemon(
    engine: &Gemma4Engine,
    tokenizer: &crate::tokenizer::Tokenizer,
    sock_path: Option<&Path>,
    http_bind: Option<&str>,
) -> Result<()> {
    use std::io::{BufReader, ErrorKind, Write};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    if http_bind.is_some() {
        crate::security::enforce_readonly_gate()?;
    }
    if sock_path.is_none() && http_bind.is_none() {
        return Err(InferError::usage(
            "serve_missing_endpoint",
            "at least one of --socket or --http-bind is required",
        ));
    }

    if sock_path.is_none() && engine.neuron_fastpath.as_ref().is_some_and(|fp| fp.profiler.is_some()) {
        return Err(InferError::usage(
            "profile_requires_socket",
            "serve profiling requires --socket for graceful shutdown and export",
        ));
    }

    let http_listener = match http_bind {
        Some(raw) => {
            let l = bind_http_listener(raw)?;
            l.set_nonblocking(true).map_err(|e| {
                InferError::new("http_nonblocking_failed", format!("set_nonblocking: {e}"))
            })?;
            Some(l)
        }
        None => None,
    };

    let unix_pair = match sock_path {
        Some(p) => {
            let (l, g) = bind_unix_listener_0600(p)?;
            l.set_nonblocking(true).map_err(|e| {
                InferError::new("socket_nonblocking_failed", format!("set_nonblocking: {e}"))
            })?;
            Some((l, g))
        }
        None => None,
    };
    let listener = unix_pair.as_ref().map(|(l, _)| l);
    let _guard = unix_pair.as_ref().map(|(_, g)| g);

    let shutdown_flag = AtomicBool::new(false);
    let active_clients = AtomicUsize::new(0);
    let infer_lock = Mutex::new(());
    let req_seq = AtomicU64::new(0);

    std::thread::scope(|s| {
        while !shutdown_flag.load(Ordering::Acquire) {
            let mut did_work = false;
            if let Some(hl) = &http_listener {
                match hl.accept() {
                    Ok((stream, _)) => {
                        did_work = true;
                        let lock_ref = &infer_lock;
                        let seq_ref = &req_seq;
                        let _ = std::thread::Builder::new().spawn_scoped(s, move || {
                            handle_http_tcp_client(stream, engine, tokenizer, lock_ref, seq_ref);
                        });
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                    Err(_) => break,
                }
            }
            if let Some(ul) = listener {
                match ul.accept() {
                    Ok((stream, _)) => {
                        did_work = true;
                        let prev = active_clients.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_CLIENTS {
                            active_clients.fetch_sub(1, Ordering::AcqRel);
                            let mut w = stream;
                            let resp = daemon_err_json(None, "server_busy", "max concurrent clients reached");
                            let _ = writeln!(w, "{resp}");
                            let _ = w.flush();
                            continue;
                        }
                        let shutdown_ref = &shutdown_flag;
                        let clients_ref = &active_clients;
                        let lock_ref = &infer_lock;
                        let spawned = std::thread::Builder::new().spawn_scoped(s, move || {
                            struct ClientDec<'a>(&'a AtomicUsize);
                            impl Drop for ClientDec<'_> {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::AcqRel);
                                }
                            }
                            let _dec = ClientDec(clients_ref);
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
                            let cloned = match stream.try_clone() {
                                Ok(c) => c,
                                Err(_) => return,
                            };
                            let mut reader = BufReader::new(cloned);
                            let mut writer = stream;
                            let mut pending = Vec::new();
                            while !shutdown_ref.load(Ordering::Acquire) {
                                match read_bounded_line_buf(
                                    &mut reader,
                                    &mut pending,
                                    MAX_DAEMON_LINE_BYTES,
                                ) {
                                    Ok(None) => break,
                                    Ok(Some(line)) => {
                                        if line.trim().is_empty() {
                                            continue;
                                        }
                                        let (resp, stop) =
                                            handle_daemon_line_with_lock(engine, tokenizer, &line, Some(lock_ref));
                                        if writeln!(writer, "{resp}").is_err() || writer.flush().is_err() {
                                            break;
                                        }
                                        if stop {
                                            shutdown_ref.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    Err(e)
                                        if matches!(
                                            e.kind(),
                                            ErrorKind::WouldBlock | ErrorKind::TimedOut
                                        ) =>
                                    {
                                        continue;
                                    }
                                    Err(e) => {
                                        let code = if e.to_string().contains("request_too_large") {
                                            "request_too_large"
                                        } else {
                                            "read_error"
                                        };
                                        let resp = daemon_err_json(None, code, &e.to_string());
                                        let _ = writeln!(writer, "{resp}");
                                        let _ = writer.flush();
                                        break;
                                    }
                                }
                            }
                        });
                        if spawned.is_err() {
                            active_clients.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                    Err(_) => break,
                }
            }
            if !did_work {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod client_abort_tests {
    use super::*;
    use std::io::{self, Write};
    use std::net::{Ipv4Addr, Shutdown, TcpListener, TcpStream};

    #[test]
    fn tcp_peer_alive_handles_write_half_close_and_portable_so_error() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();

        client.write_all(b"GET /health").unwrap();
        client.shutdown(Shutdown::Write).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));

        assert!(tcp_peer_alive(&server));
        assert!(portable_peer_alive(&server));
        let mut peek = [0u8; 11];
        assert_eq!(server.peek(&mut peek).unwrap(), 11);
        assert_eq!(&peek, b"GET /health");
        drop(server);
        drop(client);
    }

    #[test]
    fn finish_sse_propagates_write_and_flush_failures() {
        struct Writer {
            fail_write: bool,
            fail_flush: bool,
            wrote: Vec<u8>,
        }
        impl Write for Writer {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.fail_write {
                    return Err(io::Error::new(io::ErrorKind::BrokenPipe, "write broken"));
                }
                self.wrote.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                if self.fail_flush {
                    return Err(io::Error::new(io::ErrorKind::BrokenPipe, "flush broken"));
                }
                Ok(())
            }
        }

        let mut ok = Writer {
            fail_write: false,
            fail_flush: false,
            wrote: Vec::new(),
        };
        finish_sse(&mut ok, r#"{"ok":true}"#).unwrap();
        assert_eq!(ok.wrote, b"data: {\"ok\":true}\n\ndata: [DONE]\n\n");

        let mut w_err = Writer {
            fail_write: true,
            fail_flush: false,
            wrote: Vec::new(),
        };
        assert_eq!(
            finish_sse(&mut w_err, "{}").unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );

        let mut f_err = Writer {
            fail_write: false,
            fail_flush: true,
            wrote: Vec::new(),
        };
        assert_eq!(
            finish_sse(&mut f_err, "{}").unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn acquire_infer_lock_cancellable_aborts_while_contended() {
        let lock = std::sync::Mutex::new(());
        let _held = lock.lock().unwrap();
        let mut checks = 0usize;
        let acquired = acquire_infer_lock_cancellable(&lock, || {
            checks += 1;
            checks < 3
        });
        assert!(acquired.is_none());
        assert_eq!(checks, 3);
    }
}
