// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Pure-Rust `GptOssForCausalLM` sparse MoE streaming engine matching HuggingFace
//! Transformers `GptOssForCausalLM`:
//! - model allowlist (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`)
//! - Strict manifest & config validation (never fabricating missing license, finite positive bounds)
//! - Learned attention sinks, optional Q/K/V/O/router/expert biases, per-layer sliding window / full causal attention
//! - Exact YaRN + default RoPE scaling matching `_compute_yarn_parameters`
//! - `O(1)` `peak_live_expert_mmaps == 1` MXFP4 streaming + full-cache fail-closed eviction on tamper
//! - Clamped `1..=64` thread pool with inline spawn-error fallback & deterministic bit-exact reduction.

use crate::mmap::{current_coarse_realtime, stat_regular_nofollow, FileStatFingerprint, MmapFile};
use crate::mxfp4::{decode_mxfp4_row, mxfp4_matrix_bytes, mxfp4_row_bytes, validate_mxfp4_matrix};
use crate::security::{
    parse_sha256sums_map, read_regular_nofollow_capped, sha256_bytes, strict_json_parse,
    validate_dir_nofollow, validate_gpt_oss_origin, verify_sha256sums_entries, JsonValue,
    MAX_TEXT_FILE_BYTES,
};
use crate::simd::{dot_f32_bytes, dot_mxfp4_row_prepared, PreparedMxfp4X};
use crate::tokenizer::Tokenizer;
use crate::{
    InferError, Result, DEFAULT_TOP_K, SCHEMA_GPT_OSS_EXPERT_PACK, SCHEMA_GPT_OSS_SHARD_MANIFEST,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

pub const EXPERT_PACK_MAGIC: &[u8; 8] = b"AGPXF401";
pub const MAX_EXPERT_PACK_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_SEQ_LEN: usize = 4096;
pub const MAX_WORKERS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerAttnType {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeType {
    Default,
    Yarn,
}

#[derive(Debug, Clone)]
pub struct RopeParams {
    pub rope_type: RopeType,
    pub rope_theta: f32,
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: usize,
    pub truncate: bool,
    pub attention_factor: Option<f32>,
    pub mscale: Option<f32>,
    pub mscale_all_dim: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct GptOssConfig {
    pub model_id: String,
    pub license: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub rms_norm_eps: f32,
    pub rope: RopeParams,
    pub swiglu_alpha: f32,
    pub swiglu_limit: f32,
    pub sliding_window: Option<usize>,
    pub layer_types: Vec<LayerAttnType>,
    pub has_sinks: bool,
    pub attention_bias: bool,
    pub router_bias: bool,
    pub expert_bias: bool,
    pub eos_token_ids: Vec<u32>,
}

fn req_pos_usize(v: &JsonValue, key: &str) -> Result<usize> {
    let raw = v.get(key).and_then(|x| x.as_u64()).ok_or_else(|| {
        InferError::policy(
            "invalid_config_field",
            format!("field '{key}' must be a non-negative integer"),
        )
    })?;
    let val = usize::try_from(raw)
        .map_err(|_| InferError::policy("config_overflow", format!("overflow for '{key}'")))?;
    if val == 0 {
        return Err(InferError::policy(
            "invalid_config_field",
            format!("field '{key}' must be >= 1"),
        ));
    }
    Ok(val)
}

fn opt_bool_field(obj: &BTreeMap<String, JsonValue>, key: &str, default: bool) -> Result<bool> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| {
            InferError::policy(
                "invalid_config_field",
                format!("field '{key}' must be a boolean"),
            )
        }),
    }
}

fn opt_pos_f32_field(obj: &BTreeMap<String, JsonValue>, key: &str, default: f32) -> Result<f32> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => {
            let fv = v.as_f64().ok_or_else(|| {
                InferError::policy(
                    "invalid_config_field",
                    format!("field '{key}' must be a number"),
                )
            })?;
            let f = fv as f32;
            if !fv.is_finite() || !f.is_finite() || f <= 0.0 {
                return Err(InferError::policy(
                    "invalid_config_field",
                    format!("field '{key}' must be a finite number > 0.0"),
                ));
            }
            Ok(f)
        }
    }
}

fn opt_finite_f32_field(obj: &BTreeMap<String, JsonValue>, key: &str, default: f32) -> Result<f32> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => {
            let fv = v.as_f64().ok_or_else(|| {
                InferError::policy(
                    "invalid_config_field",
                    format!("field '{key}' must be a number"),
                )
            })?;
            let f = fv as f32;
            if !fv.is_finite() || !f.is_finite() {
                return Err(InferError::policy(
                    "invalid_config_field",
                    format!("field '{key}' must be finite"),
                ));
            }
            Ok(f)
        }
    }
}

fn opt_some_pos_f32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<f32>> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let fv = v.as_f64().ok_or_else(|| {
                InferError::policy(
                    "invalid_config_field",
                    format!("field '{key}' must be a number"),
                )
            })?;
            let f = fv as f32;
            if !fv.is_finite() || !f.is_finite() || f <= 0.0 {
                return Err(InferError::policy(
                    "invalid_config_field",
                    format!("field '{key}' must be a finite number > 0.0"),
                ));
            }
            Ok(Some(f))
        }
    }
}

impl GptOssConfig {
    pub fn from_json(v: &JsonValue) -> Result<Self> {
        let obj = v.as_obj().ok_or_else(|| {
            InferError::policy("invalid_config", "manifest config must be an object")
        })?;
        let model_id = obj
            .get("model_id")
            .and_then(|x| x.as_str())
            .ok_or_else(|| {
                InferError::policy("missing_model_id", "manifest missing string model_id")
            })?
            .to_string();
        // NEVER fabricate `"Apache-2.0"` when `license` is missing, null, or non-string.
        let license = obj
            .get("license")
            .and_then(|x| x.as_str())
            .ok_or_else(|| {
                InferError::policy(
                    "missing_or_invalid_license",
                    "manifest missing required string 'license' field",
                )
            })?
            .to_string();
        validate_gpt_oss_origin(&model_id, Some(&license))?;

        let vocab_size = req_pos_usize(v, "vocab_size")?;
        let hidden_size = req_pos_usize(v, "hidden_size")?;
        let num_hidden_layers = req_pos_usize(v, "num_hidden_layers")?;
        let num_attention_heads = req_pos_usize(v, "num_attention_heads")?;
        let num_key_value_heads = req_pos_usize(v, "num_key_value_heads")?;
        let head_dim = req_pos_usize(v, "head_dim")?;
        let intermediate_size = req_pos_usize(v, "intermediate_size")?;
        let num_local_experts = req_pos_usize(v, "num_local_experts")?;

        let num_experts_per_tok = match obj.get("num_experts_per_tok") {
            None => DEFAULT_TOP_K,
            Some(raw_k) => {
                let k_u64 = raw_k.as_u64().ok_or_else(|| {
                    InferError::policy(
                        "invalid_config_field",
                        "num_experts_per_tok must be a positive integer",
                    )
                })?;
                usize::try_from(k_u64).map_err(|_| {
                    InferError::policy("config_overflow", "num_experts_per_tok overflow")
                })?
            }
        };

        if !head_dim.is_multiple_of(2)
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
            || num_experts_per_tok == 0
            || num_experts_per_tok > num_local_experts
        {
            return Err(InferError::policy(
                "invalid_gpt_oss_config",
                "invalid GptOssForCausalLM geometry parameters",
            ));
        }

        let rms_norm_eps = opt_pos_f32_field(obj, "rms_norm_eps", 1e-5)?;
        let rope_theta = opt_pos_f32_field(obj, "rope_theta", 150_000.0)?;
        let swiglu_alpha = opt_finite_f32_field(obj, "swiglu_alpha", 1.702)?;
        let swiglu_limit = opt_pos_f32_field(obj, "swiglu_limit", 7.0)?;

        let sliding_window = match obj.get("sliding_window") {
            None => Some(128usize),
            Some(JsonValue::Null) => None,
            Some(sw_val) => {
                let sw = sw_val.as_u64().ok_or_else(|| {
                    InferError::policy(
                        "invalid_config_field",
                        "sliding_window must be a positive integer or null",
                    )
                })?;
                let w = usize::try_from(sw).map_err(|_| {
                    InferError::policy("config_overflow", "sliding_window overflow")
                })?;
                if w == 0 {
                    return Err(InferError::policy(
                        "invalid_config_field",
                        "sliding_window must be >= 1",
                    ));
                }
                Some(w)
            }
        };

        let layer_types = match obj.get("layer_types") {
            None | Some(JsonValue::Null) => (0..num_hidden_layers)
                .map(|i| {
                    if sliding_window.is_some() && (i + 1) % 2 == 1 {
                        LayerAttnType::SlidingAttention
                    } else {
                        LayerAttnType::FullAttention
                    }
                })
                .collect(),
            Some(lt_val) => {
                let arr = lt_val.as_arr().ok_or_else(|| {
                    InferError::policy("invalid_config_field", "layer_types must be an array")
                })?;
                if arr.len() != num_hidden_layers {
                    return Err(InferError::policy(
                        "invalid_config_field",
                        format!(
                            "layer_types len {} != num_hidden_layers {}",
                            arr.len(),
                            num_hidden_layers
                        ),
                    ));
                }
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        InferError::policy(
                            "invalid_config_field",
                            "layer_types elements must be strings",
                        )
                    })?;
                    match s {
                        "sliding_attention" => out.push(LayerAttnType::SlidingAttention),
                        "full_attention" => out.push(LayerAttnType::FullAttention),
                        other => {
                            return Err(InferError::policy(
                                "invalid_config_field",
                                format!("unknown layer_type '{other}'"),
                            ));
                        }
                    }
                }
                out
            }
        };

        let has_sinks = opt_bool_field(obj, "has_sinks", false)?;
        let attention_bias = opt_bool_field(obj, "attention_bias", false)?;
        let router_bias = opt_bool_field(obj, "router_bias", false)?;
        let expert_bias = opt_bool_field(obj, "expert_bias", false)?;

        let mut rope = RopeParams {
            rope_type: RopeType::Default,
            rope_theta,
            factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 4096,
            truncate: false,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
        };
        if let Some(rp_val) = obj.get("rope_parameters") {
            let rp_obj = rp_val.as_obj().ok_or_else(|| {
                InferError::policy("invalid_config_field", "rope_parameters must be an object")
            })?;
            if let Some(rt_val) = rp_obj.get("rope_type") {
                let rt = rt_val.as_str().ok_or_else(|| {
                    InferError::policy("invalid_config_field", "rope_type must be a string")
                })?;
                rope.rope_type = match rt {
                    "default" => RopeType::Default,
                    "yarn" => RopeType::Yarn,
                    other => {
                        return Err(InferError::policy(
                            "invalid_config_field",
                            format!("unsupported rope_type '{other}'"),
                        ));
                    }
                };
            }
            rope.rope_theta = opt_pos_f32_field(rp_obj, "rope_theta", rope.rope_theta)?;
            rope.factor = opt_pos_f32_field(rp_obj, "factor", 32.0)?;
            rope.beta_fast = opt_pos_f32_field(rp_obj, "beta_fast", 32.0)?;
            rope.beta_slow = opt_pos_f32_field(rp_obj, "beta_slow", 1.0)?;
            rope.truncate = opt_bool_field(rp_obj, "truncate", false)?;
            rope.attention_factor = opt_some_pos_f32(rp_obj, "attention_factor")?;
            rope.mscale = opt_some_pos_f32(rp_obj, "mscale")?;
            rope.mscale_all_dim = opt_some_pos_f32(rp_obj, "mscale_all_dim")?;
            if let Some(ompe) = rp_obj.get("original_max_position_embeddings") {
                let n = ompe.as_u64().ok_or_else(|| {
                    InferError::policy(
                        "invalid_config_field",
                        "original_max_position_embeddings must be positive int",
                    )
                })?;
                let val = usize::try_from(n).map_err(|_| {
                    InferError::policy(
                        "config_overflow",
                        "original_max_position_embeddings overflow",
                    )
                })?;
                if val == 0 {
                    return Err(InferError::policy(
                        "invalid_config_field",
                        "original_max_position_embeddings must be >= 1",
                    ));
                }
                rope.original_max_position_embeddings = val;
            }
        }

        let mut eos_token_ids = Vec::new();
        if let Some(eos_val) = obj.get("eos_token_ids") {
            let arr = eos_val.as_arr().ok_or_else(|| {
                InferError::policy("invalid_config_field", "eos_token_ids must be an array")
            })?;
            for item in arr {
                let raw_id = item.as_u64().ok_or_else(|| {
                    InferError::policy(
                        "invalid_config_field",
                        "eos_token_ids elements must be non-negative integers",
                    )
                })?;
                let tid = u32::try_from(raw_id).map_err(|_| {
                    InferError::policy("invalid_config_field", "eos_token_id exceeds u32::MAX")
                })?;
                if (tid as usize) >= vocab_size {
                    return Err(InferError::policy(
                        "invalid_config_field",
                        format!("eos_token_id {tid} >= vocab_size {vocab_size}"),
                    ));
                }
                eos_token_ids.push(tid);
            }
        }

        Ok(Self {
            model_id,
            license,
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            num_local_experts,
            num_experts_per_tok,
            rms_norm_eps,
            rope,
            swiglu_alpha,
            swiglu_limit,
            sliding_window,
            layer_types,
            has_sinks,
            attention_bias,
            router_bias,
            expert_bias,
            eos_token_ids,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GptOssTelemetry {
    pub peak_live_expert_mmaps: usize,
    pub total_expert_calls: usize,
    pub verified_cache_hits: usize,
    pub verified_cache_misses: usize,
    pub tokens_processed: usize,
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub finish_reason: FinishReason,
    pub telemetry: GptOssTelemetry,
}

#[derive(Debug, Clone)]
struct ExpertCellMeta {
    rel_path: String,
    byte_len: usize,
    sha256: String,
}

#[derive(Debug, Clone)]
struct VerifiedExpertCacheEntry {
    rel_path: String,
    byte_len: usize,
    sha256: String,
    fingerprint: FileStatFingerprint,
}

#[derive(Debug, Clone)]
struct DenseLayerSlices {
    input_norm: (usize, usize),
    post_attn_norm: (usize, usize),
    q_proj: (usize, usize),
    k_proj: (usize, usize),
    v_proj: (usize, usize),
    o_proj: (usize, usize),
    q_bias: Option<(usize, usize)>,
    k_bias: Option<(usize, usize)>,
    v_bias: Option<(usize, usize)>,
    o_bias: Option<(usize, usize)>,
    sinks: Option<(usize, usize)>,
    router_w: (usize, usize),
    router_bias: Option<(usize, usize)>,
}

/// Pure-Rust `GptOssForCausalLM` engine loading dense spine + `O(1)` streaming MXFP4 expert packs.
pub struct GptOssEngine {
    pub dir: PathBuf,
    pub config: GptOssConfig,
    dense_mmap: MmapFile,
    embed_range: (usize, usize),
    final_norm_range: (usize, usize),
    lm_head_range: (usize, usize),
    layers: Vec<DenseLayerSlices>,
    expert_cells: Vec<ExpertCellMeta>,
    verified_cache: RwLock<Vec<Option<VerifiedExpertCacheEntry>>>,
}

#[derive(Debug, Clone, Copy)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub threads: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub seed: u64,
}

/// Per-request incremental KV cache for O(1) per-token decode.
#[derive(Debug, Clone)]
pub struct GptOssKvCache {
    pub pos: usize,
    kv_dim: Option<usize>,
    k_caches: Vec<Vec<Vec<f32>>>,
    v_caches: Vec<Vec<Vec<f32>>>,
}

impl GptOssKvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            pos: 0,
            kv_dim: None,
            k_caches: vec![Vec::new(); num_layers],
            v_caches: vec![Vec::new(); num_layers],
        }
    }

    pub fn layer_len(&self, layer: usize) -> usize {
        self.k_caches.get(layer).map_or(0, Vec::len)
    }

    pub fn layer_v_len(&self, layer: usize) -> usize {
        self.v_caches.get(layer).map_or(0, Vec::len)
    }
}

impl GptOssEngine {
    pub fn open_bundle(dir: &Path) -> Result<Self> {
        let clean_dir = validate_dir_nofollow(dir)?;
        let sums_map = parse_sha256sums_map(&clean_dir)?;
        verify_sha256sums_entries(
            &clean_dir,
            &sums_map,
            &[
                "shard_manifest.json",
                "experts_index.json",
                "dense_weights.bin",
                "tokenizer.json",
            ],
        )?;

        let manifest_raw = String::from_utf8(read_regular_nofollow_capped(
            &clean_dir.join("shard_manifest.json"),
            4 * 1024 * 1024,
        )?)
        .map_err(|_| InferError::policy("manifest_utf8", "shard_manifest.json not valid UTF-8"))?;
        let manifest = strict_json_parse(&manifest_raw)?;
        let schema = manifest
            .get("schema")
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if schema != SCHEMA_GPT_OSS_SHARD_MANIFEST {
            return Err(InferError::policy(
                "bad_manifest_schema",
                format!("unexpected manifest schema '{schema}'"),
            ));
        }
        let cfg_val = manifest.get("config").ok_or_else(|| {
            InferError::policy("missing_config", "manifest missing config object")
        })?;
        let config = GptOssConfig::from_json(cfg_val)?;

        // Validate tokenizer metadata strictly against vocab size (`rc=65` on mismatch).
        let tok_check = Tokenizer::from_json_path(&clean_dir.join("tokenizer.json"))?;
        if tok_check.vocab_size() > config.vocab_size {
            return Err(InferError::policy(
                "tokenizer_vocab_exceeds_config",
                format!(
                    "tokenizer vocab {} exceeds config.vocab_size {}",
                    tok_check.vocab_size(),
                    config.vocab_size
                ),
            ));
        }

        let h = config.hidden_size;
        let q_dim = config
            .num_attention_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| InferError::policy("dense_layout_overflow", "q_dim overflow"))?;
        let kv_dim = config
            .num_key_value_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| InferError::policy("dense_layout_overflow", "kv_dim overflow"))?;
        let v = config.vocab_size;

        let mut offset = 0usize;
        let mut alloc_f32_slice = |elems: usize| -> Result<(usize, usize)> {
            let bytes = elems.checked_mul(4).ok_or_else(|| {
                InferError::policy("dense_layout_overflow", "dense size overflow")
            })?;
            let end = offset.checked_add(bytes).ok_or_else(|| {
                InferError::policy("dense_layout_overflow", "dense offset overflow")
            })?;
            let pair = (offset, bytes);
            offset = end;
            Ok(pair)
        };

        let vh_elems = v.checked_mul(h).ok_or_else(|| {
            InferError::policy("dense_layout_overflow", "vocab * hidden overflow")
        })?;
        let qh_elems = q_dim.checked_mul(h).ok_or_else(|| {
            InferError::policy("dense_layout_overflow", "q_dim * hidden overflow")
        })?;
        let kvh_elems = kv_dim.checked_mul(h).ok_or_else(|| {
            InferError::policy("dense_layout_overflow", "kv_dim * hidden overflow")
        })?;
        let rh_elems = config.num_local_experts.checked_mul(h).ok_or_else(|| {
            InferError::policy(
                "dense_layout_overflow",
                "num_local_experts * hidden overflow",
            )
        })?;

        let embed_range = alloc_f32_slice(vh_elems)?;
        let final_norm_range = alloc_f32_slice(h)?;
        let lm_head_range = alloc_f32_slice(vh_elems)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            let input_norm = alloc_f32_slice(h)?;
            let post_attn_norm = alloc_f32_slice(h)?;
            let q_proj = alloc_f32_slice(qh_elems)?;
            let k_proj = alloc_f32_slice(kvh_elems)?;
            let v_proj = alloc_f32_slice(kvh_elems)?;
            let o_proj = alloc_f32_slice(qh_elems)?;
            let (q_bias, k_bias, v_bias, o_bias) = if config.attention_bias {
                (
                    Some(alloc_f32_slice(q_dim)?),
                    Some(alloc_f32_slice(kv_dim)?),
                    Some(alloc_f32_slice(kv_dim)?),
                    Some(alloc_f32_slice(h)?),
                )
            } else {
                (None, None, None, None)
            };
            let sinks = if config.has_sinks {
                Some(alloc_f32_slice(config.num_attention_heads)?)
            } else {
                None
            };
            let router_w = alloc_f32_slice(rh_elems)?;
            let router_bias = if config.router_bias {
                Some(alloc_f32_slice(config.num_local_experts)?)
            } else {
                None
            };
            layers.push(DenseLayerSlices {
                input_norm,
                post_attn_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_bias,
                k_bias,
                v_bias,
                o_bias,
                sinks,
                router_w,
                router_bias,
            });
        }

        let dense_mmap = MmapFile::open_readonly(&clean_dir.join("dense_weights.bin"))?;
        if dense_mmap.len() != offset {
            return Err(InferError::policy(
                "dense_weights_len_mismatch",
                format!(
                    "dense_weights.bin len {} != expected {offset}",
                    dense_mmap.len()
                ),
            ));
        }

        let idx_raw = String::from_utf8(read_regular_nofollow_capped(
            &clean_dir.join("experts_index.json"),
            MAX_TEXT_FILE_BYTES,
        )?)
        .map_err(|_| InferError::policy("experts_index_utf8", "experts_index.json not UTF-8"))?;
        let idx_val = strict_json_parse(&idx_raw)?;
        let idx_schema = idx_val.get("schema").and_then(|x| x.as_str()).unwrap_or("");
        if idx_schema != SCHEMA_GPT_OSS_EXPERT_PACK {
            return Err(InferError::policy(
                "bad_experts_index_schema",
                format!("unexpected experts index schema '{idx_schema}'"),
            ));
        }
        let entries = idx_val
            .get("experts")
            .and_then(|x| x.as_arr())
            .ok_or_else(|| InferError::policy("experts_index_schema", "missing experts array"))?;

        let total_cells = config
            .num_hidden_layers
            .checked_mul(config.num_local_experts)
            .ok_or_else(|| InferError::policy("expert_cell_overflow", "cell count overflow"))?;
        let mut cells: Vec<Option<ExpertCellMeta>> = vec![None; total_cells];
        let expected_pack_len = expected_expert_pack_bytes(&config)?;

        for item in entries {
            let layer_raw = item
                .get("layer")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| InferError::policy("expert_index_bad", "missing layer int"))?;
            let expert_raw = item
                .get("expert")
                .and_then(|x| x.as_u64())
                .ok_or_else(|| InferError::policy("expert_index_bad", "missing expert int"))?;
            let layer = usize::try_from(layer_raw)
                .map_err(|_| InferError::policy("expert_index_bad", "layer overflow"))?;
            let expert = usize::try_from(expert_raw)
                .map_err(|_| InferError::policy("expert_index_bad", "expert overflow"))?;
            if layer >= config.num_hidden_layers || expert >= config.num_local_experts {
                return Err(InferError::policy(
                    "expert_index_oob",
                    format!("expert entry ({layer},{expert}) out of range"),
                ));
            }
            let rel_path = item
                .get("rel_path")
                .and_then(|x| x.as_str())
                .ok_or_else(|| InferError::policy("expert_index_bad", "missing rel_path"))?
                .to_string();
            if rel_path.starts_with('/') || rel_path.contains("..") || rel_path.contains('\\') {
                return Err(InferError::policy(
                    "expert_bad_relpath",
                    format!("unsafe expert rel_path '{rel_path}'"),
                ));
            }
            let byte_len = req_pos_usize(item, "byte_len")?;
            if byte_len != expected_pack_len || byte_len > MAX_EXPERT_PACK_BYTES {
                return Err(InferError::policy(
                    "expert_pack_size_mismatch",
                    format!("{rel_path}: byte_len {byte_len} != expected {expected_pack_len}"),
                ));
            }
            let sha256 = item
                .get("sha256")
                .and_then(|x| x.as_str())
                .ok_or_else(|| InferError::policy("expert_index_bad", "missing sha256"))?
                .to_ascii_lowercase();
            if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(InferError::policy(
                    "expert_bad_sha256",
                    format!("invalid sha256 on {rel_path}"),
                ));
            }
            match sums_map.get(&rel_path) {
                Some(pin_hex) if pin_hex == &sha256 => {}
                Some(_) => {
                    return Err(InferError::policy(
                        "expert_sha_index_conflict",
                        format!("{rel_path}: experts_index sha256 disagrees with SHA256SUMS"),
                    ));
                }
                None => {
                    return Err(InferError::policy(
                        "expert_missing_sha256sums",
                        format!("{rel_path}: missing from SHA256SUMS"),
                    ));
                }
            }
            let slot = layer * config.num_local_experts + expert;
            if cells[slot].is_some() {
                return Err(InferError::policy(
                    "duplicate_expert_entry",
                    format!("duplicate expert slot ({layer},{expert})"),
                ));
            }
            cells[slot] = Some(ExpertCellMeta {
                rel_path,
                byte_len,
                sha256,
            });
        }

        let mut finalized = Vec::with_capacity(total_cells);
        for (slot, opt) in cells.into_iter().enumerate() {
            let meta = opt.ok_or_else(|| {
                InferError::policy(
                    "missing_expert_slot",
                    format!("missing expert slot {slot} in experts_index.json"),
                )
            })?;
            finalized.push(meta);
        }

        Ok(Self {
            dir: clean_dir,
            config,
            dense_mmap,
            embed_range,
            final_norm_range,
            lm_head_range,
            layers,
            expert_cells: finalized,
            verified_cache: RwLock::new(vec![None; total_cells]),
        })
    }

    pub fn verify_all_expert_packs(&self) -> Result<()> {
        for meta in &self.expert_cells {
            let pack_path = self.dir.join(&meta.rel_path);
            let mmap = MmapFile::open_readonly(&pack_path)?;
            if mmap.len() != meta.byte_len {
                self.evict_all_verified_cache();
                return Err(InferError::policy(
                    "expert_len_mismatch",
                    format!("{}: len {} != {}", meta.rel_path, mmap.len(), meta.byte_len),
                ));
            }
            if sha256_bytes(mmap.as_slice()) != meta.sha256 {
                self.evict_all_verified_cache();
                return Err(InferError::policy(
                    "expert_sha_mismatch",
                    format!("{}: SHA-256 mismatch", meta.rel_path),
                ));
            }
            if let Err(e) = validate_expert_pack_bytes(&self.config, mmap.as_slice()) {
                self.evict_all_verified_cache();
                return Err(e);
            }
        }
        Ok(())
    }

    fn evict_all_verified_cache(&self) {
        if let Ok(mut guard) = self.verified_cache.write() {
            guard.fill(None);
        }
    }

    /// Returns number of currently cached verified expert slots (used to verify full eviction).
    pub fn verified_cache_populated_count(&self) -> usize {
        self.verified_cache
            .read()
            .map(|g| g.iter().filter(|e| e.is_some()).count())
            .unwrap_or(0)
    }

    fn stream_expert_mlp(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        x: &[f32],
        threads: usize,
        telemetry: &mut GptOssTelemetry,
    ) -> Result<Vec<f32>> {
        let slot = layer_idx * self.config.num_local_experts + expert_idx;
        let meta = self
            .expert_cells
            .get(slot)
            .ok_or_else(|| InferError::policy("expert_oob", "expert index out of range"))?;
        let pack_path = self.dir.join(&meta.rel_path);

        let mmap = match MmapFile::open_readonly(&pack_path) {
            Ok(m) => m,
            Err(e) => {
                self.evict_all_verified_cache();
                return Err(e);
            }
        };
        telemetry.peak_live_expert_mmaps = telemetry.peak_live_expert_mmaps.max(1);
        telemetry.total_expert_calls += 1;

        if mmap.len() != meta.byte_len {
            self.evict_all_verified_cache();
            return Err(InferError::policy(
                "expert_len_mismatch",
                format!("{}: len {} != {}", meta.rel_path, mmap.len(), meta.byte_len),
            ));
        }

        let fp = mmap.stat_fingerprint();
        let mut cache_hit = false;
        if let Ok(guard) = self.verified_cache.read() {
            if let Some(Some(cached)) = guard.get(slot) {
                if cached.fingerprint == fp
                    && cached.rel_path == meta.rel_path
                    && cached.byte_len == meta.byte_len
                    && cached.sha256 == meta.sha256
                {
                    cache_hit = true;
                }
            }
        }

        if cache_hit {
            telemetry.verified_cache_hits += 1;
        } else {
            telemetry.verified_cache_misses += 1;

            let ctime_tup = (fp.ctime_sec, fp.ctime_nsec);
            let cache_safe = match current_coarse_realtime() {
                Some(coarse) if ctime_tup < coarse => true,
                Some(coarse) if ctime_tup == coarse => {
                    let mut advanced = false;
                    for _ in 0..16 {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        match current_coarse_realtime() {
                            Some(now) if ctime_tup < now => {
                                advanced = true;
                                break;
                            }
                            Some(_) => {}
                            None => break,
                        }
                    }
                    if advanced {
                        match stat_regular_nofollow(&pack_path) {
                            Ok(re_fp) if re_fp == fp => true,
                            _ => {
                                self.evict_all_verified_cache();
                                return Err(InferError::policy(
                                    "mmap_stat_race",
                                    format!("{}: file changed during ctime settle", meta.rel_path),
                                ));
                            }
                        }
                    } else {
                        false
                    }
                }
                _ => false,
            };

            if sha256_bytes(mmap.as_slice()) != meta.sha256 {
                self.evict_all_verified_cache();
                return Err(InferError::policy(
                    "expert_sha_mismatch",
                    format!("{}: SHA-256 mismatch on mmap stream", meta.rel_path),
                ));
            }
            if let Err(e) = validate_expert_pack_bytes(&self.config, mmap.as_slice()) {
                self.evict_all_verified_cache();
                return Err(e);
            }
            if cache_safe {
                if let Ok(mut guard) = self.verified_cache.write() {
                    if slot < guard.len() {
                        guard[slot] = Some(VerifiedExpertCacheEntry {
                            rel_path: meta.rel_path.clone(),
                            byte_len: meta.byte_len,
                            sha256: meta.sha256.clone(),
                            fingerprint: fp,
                        });
                    }
                }
            }
        }

        let pack = mmap.as_slice();
        if pack.len() < EXPERT_PACK_MAGIC.len() || &pack[..8] != EXPERT_PACK_MAGIC {
            self.evict_all_verified_cache();
            return Err(InferError::policy(
                "expert_bad_magic",
                format!("{}: bad expert pack magic", meta.rel_path),
            ));
        }

        let h = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        let gate_bytes = mxfp4_matrix_bytes(inter, h)?;
        let up_bytes = mxfp4_matrix_bytes(inter, h)?;
        let down_bytes = mxfp4_matrix_bytes(h, inter)?;

        let gate_off = 8usize;
        let up_off = gate_off + gate_bytes;
        let down_off = up_off + up_bytes;
        let bias_off = down_off + down_bytes;

        let mut gate_act = matvec_mxfp4_parallel(&pack[gate_off..up_off], inter, h, x, threads)?;
        let mut up_act = matvec_mxfp4_parallel(&pack[up_off..down_off], inter, h, x, threads)?;
        if self.config.expert_bias {
            let gb = read_f32_slice(&pack[bias_off..bias_off + inter * 4])?;
            let ub = read_f32_slice(&pack[bias_off + inter * 4..bias_off + inter * 8])?;
            for i in 0..inter {
                gate_act[i] += gb[i];
                up_act[i] += ub[i];
            }
        }
        let mut hidden_mid = vec![0.0f32; inter];
        for i in 0..inter {
            hidden_mid[i] = gpt_oss_swiglu(
                gate_act[i],
                up_act[i],
                self.config.swiglu_alpha,
                self.config.swiglu_limit,
            );
        }
        let mut out =
            matvec_mxfp4_parallel(&pack[down_off..bias_off], h, inter, &hidden_mid, threads)?;
        if self.config.expert_bias {
            let db = read_f32_slice(&pack[bias_off + inter * 8..bias_off + inter * 8 + h * 4])?;
            for (o, &b) in out.iter_mut().zip(db.iter()) {
                *o += b;
            }
        }
        drop(mmap);
        Ok(out)
    }

    pub fn forward_sequence(
        &self,
        tokens: &[u32],
        threads: usize,
    ) -> Result<(Vec<f32>, GptOssTelemetry)> {
        if tokens.is_empty() || tokens.len() > MAX_SEQ_LEN {
            return Err(InferError::policy(
                "invalid_seq_len",
                format!("token sequence length {} out of bounds", tokens.len()),
            ));
        }
        let mut telemetry = GptOssTelemetry {
            tokens_processed: tokens.len(),
            ..Default::default()
        };
        let h = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let n_groups = n_heads / n_kv;
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let (inv_freq, rope_attn_scale) = compute_rope_table(&self.config);

        let seq_len = tokens.len();
        let embed_bytes = self
            .dense_mmap
            .slice(self.embed_range.0, self.embed_range.1)?;
        let mut states = Vec::with_capacity(seq_len);
        for &tok in tokens {
            if (tok as usize) >= self.config.vocab_size {
                return Err(InferError::policy(
                    "token_oob",
                    format!("token {tok} >= vocab_size {}", self.config.vocab_size),
                ));
            }
            let row_off = (tok as usize) * h * 4;
            let row_bytes = &embed_bytes[row_off..row_off + h * 4];
            let mut vec_h = Vec::with_capacity(h);
            for i in 0..h {
                vec_h.push(f32::from_le_bytes([
                    row_bytes[i * 4],
                    row_bytes[i * 4 + 1],
                    row_bytes[i * 4 + 2],
                    row_bytes[i * 4 + 3],
                ]));
            }
            states.push(vec_h);
        }

        for (layer_idx, ls) in self.layers.iter().enumerate() {
            let in_norm_w =
                read_f32_slice(self.dense_mmap.slice(ls.input_norm.0, ls.input_norm.1)?)?;
            let post_norm_w = read_f32_slice(
                self.dense_mmap
                    .slice(ls.post_attn_norm.0, ls.post_attn_norm.1)?,
            )?;
            let q_bytes = self.dense_mmap.slice(ls.q_proj.0, ls.q_proj.1)?;
            let k_bytes = self.dense_mmap.slice(ls.k_proj.0, ls.k_proj.1)?;
            let v_bytes = self.dense_mmap.slice(ls.v_proj.0, ls.v_proj.1)?;
            let o_bytes = self.dense_mmap.slice(ls.o_proj.0, ls.o_proj.1)?;
            let qb = match ls.q_bias {
                Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                None => None,
            };
            let kb = match ls.k_bias {
                Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                None => None,
            };
            let vb = match ls.v_bias {
                Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                None => None,
            };
            let ob = match ls.o_bias {
                Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                None => None,
            };
            let sinks_w = match ls.sinks {
                Some((o, l)) => read_f32_slice(self.dense_mmap.slice(o, l)?)?,
                None => vec![f32::NEG_INFINITY; n_heads],
            };
            let router_bytes = self.dense_mmap.slice(ls.router_w.0, ls.router_w.1)?;
            let rb = match ls.router_bias {
                Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                None => None,
            };

            let mut k_cache = Vec::with_capacity(seq_len);
            let mut v_cache = Vec::with_capacity(seq_len);
            let mut q_seq = Vec::with_capacity(seq_len);

            for (pos, state) in states.iter().enumerate() {
                let normed = rms_norm(state, &in_norm_w, self.config.rms_norm_eps);
                let mut q = matvec_f32_parallel(q_bytes, q_dim, h, &normed, threads)?;
                let mut k = matvec_f32_parallel(k_bytes, kv_dim, h, &normed, threads)?;
                let mut v = matvec_f32_parallel(v_bytes, kv_dim, h, &normed, threads)?;
                if let Some(ref b) = qb {
                    add_bias_in_place(&mut q, b);
                }
                if let Some(ref b) = kb {
                    add_bias_in_place(&mut k, b);
                }
                if let Some(ref b) = vb {
                    add_bias_in_place(&mut v, b);
                }
                apply_rope_with_table(&mut q, n_heads, head_dim, pos, &inv_freq, rope_attn_scale);
                apply_rope_with_table(&mut k, n_kv, head_dim, pos, &inv_freq, rope_attn_scale);
                q_seq.push(q);
                k_cache.push(k);
                v_cache.push(v);
            }

            let ltype = self.config.layer_types[layer_idx];
            if matches!(self.config.sliding_window, Some(0)) {
                return Err(InferError::policy(
                    "invalid_config_field",
                    "sliding_window must be >= 1",
                ));
            }
            for t in 0..seq_len {
                let key_start = match (ltype, self.config.sliding_window) {
                    (LayerAttnType::SlidingAttention, Some(w)) => {
                        t.saturating_sub(w.saturating_sub(1))
                    }
                    _ => 0,
                };
                let mut attn_concat = vec![0.0f32; q_dim];
                let q_t = &q_seq[t];
                for head in 0..n_heads {
                    let kv_h = head / n_groups;
                    let q_head = &q_t[head * head_dim..(head + 1) * head_dim];
                    let sink_logit = sinks_w[head];
                    let mut scores = Vec::with_capacity(t - key_start + 1);
                    for k_row in &k_cache[key_start..=t] {
                        let k_s = &k_row[kv_h * head_dim..(kv_h + 1) * head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += (q_head[d] as f64) * (k_s[d] as f64);
                        }
                        scores.push((dot as f32) * attn_scale);
                    }
                    let probs = softmax_with_sink(&scores, sink_logit);
                    let out_head = &mut attn_concat[head * head_dim..(head + 1) * head_dim];
                    for (idx, v_row) in v_cache[key_start..=t].iter().enumerate() {
                        let p = probs[idx];
                        let v_s = &v_row[kv_h * head_dim..(kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += p * v_s[d];
                        }
                    }
                }
                let mut attn_out = matvec_f32_parallel(o_bytes, h, q_dim, &attn_concat, threads)?;
                if let Some(ref b) = ob {
                    add_bias_in_place(&mut attn_out, b);
                }
                for d in 0..h {
                    states[t][d] += attn_out[d];
                }
            }

            for state in &mut states {
                let normed = rms_norm(state, &post_norm_w, self.config.rms_norm_eps);
                let mut router_logits = matvec_f32_parallel(
                    router_bytes,
                    self.config.num_local_experts,
                    h,
                    &normed,
                    threads,
                )?;
                if let Some(ref b) = rb {
                    add_bias_in_place(&mut router_logits, b);
                }
                let selected = topk_softmax_route(&router_logits, self.config.num_experts_per_tok);
                let mut moe_sum = vec![0.0f32; h];
                for (expert_idx, weight) in selected {
                    let expert_out = self.stream_expert_mlp(
                        layer_idx,
                        expert_idx,
                        &normed,
                        threads,
                        &mut telemetry,
                    )?;
                    for d in 0..h {
                        moe_sum[d] += weight * expert_out[d];
                    }
                }
                for d in 0..h {
                    state[d] += moe_sum[d];
                }
            }
        }

        let last_state = states.last().ok_or_else(|| {
            InferError::new("empty_states", "no hidden states after forward pass")
        })?;
        let final_norm_w = read_f32_slice(
            self.dense_mmap
                .slice(self.final_norm_range.0, self.final_norm_range.1)?,
        )?;
        let normed_final = rms_norm(last_state, &final_norm_w, self.config.rms_norm_eps);
        let lm_head_bytes = self
            .dense_mmap
            .slice(self.lm_head_range.0, self.lm_head_range.1)?;
        let logits = matvec_f32_parallel(
            lm_head_bytes,
            self.config.vocab_size,
            h,
            &normed_final,
            threads,
        )?;
        Ok((logits, telemetry))
    }

    /// Single-token incremental forward pass appending `(k, v)` at `cache.pos` atomically.
    /// Projections, norms, and MoE run in O(1) per token; attention scans only the active window.
    pub fn forward_step_cached(
        &self,
        token_id: u32,
        cache: &mut GptOssKvCache,
        threads: usize,
    ) -> Result<(Vec<f32>, GptOssTelemetry)> {
        if cache.k_caches.len() != self.config.num_hidden_layers
            || cache.v_caches.len() != self.config.num_hidden_layers
        {
            return Err(InferError::policy(
                "kv_cache_layer_mismatch",
                "KV cache layer count does not match model",
            ));
        }
        let pos = cache.pos;
        if pos >= MAX_SEQ_LEN {
            return Err(InferError::policy(
                "seq_too_long",
                "sequence exceeds MAX_SEQ_LEN",
            ));
        }
        let tid = token_id as usize;
        if tid >= self.config.vocab_size {
            return Err(InferError::policy(
                "token_out_of_range",
                format!("token id {tid} >= vocab_size {}", self.config.vocab_size),
            ));
        }
        if matches!(self.config.sliding_window, Some(0)) {
            return Err(InferError::policy(
                "invalid_config_field",
                "sliding_window must be >= 1",
            ));
        }
        for l in 0..self.config.num_hidden_layers {
            if cache.k_caches[l].len() != pos || cache.v_caches[l].len() != pos {
                return Err(InferError::policy(
                    "kv_cache_pos_mismatch",
                    "KV cache length does not match cache.pos",
                ));
            }
        }

        let h = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        if let Some(bound_kv_dim) = cache.kv_dim {
            if bound_kv_dim != kv_dim {
                return Err(InferError::policy(
                    "kv_cache_corrupt",
                    format!("KV cache kv_dim mismatch: cache has {bound_kv_dim}, engine expects {kv_dim}"),
                ));
            }
        }
        let n_heads = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim;
        let n_groups = n_heads / n_kv;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let (inv_freq, rope_attn_scale) = compute_rope_table(&self.config);

        let emb_bytes = self
            .dense_mmap
            .slice(self.embed_range.0, self.embed_range.1)?;
        let mut state = read_f32_slice(&emb_bytes[tid * h * 4..(tid + 1) * h * 4])?;
        let mut telemetry = GptOssTelemetry {
            tokens_processed: 1,
            ..Default::default()
        };

        let step_res = (|| -> Result<Vec<f32>> {
            for layer_idx in 0..self.config.num_hidden_layers {
                let ls = &self.layers[layer_idx];
                let in_norm_w =
                    read_f32_slice(self.dense_mmap.slice(ls.input_norm.0, ls.input_norm.1)?)?;
                let post_norm_w = read_f32_slice(
                    self.dense_mmap
                        .slice(ls.post_attn_norm.0, ls.post_attn_norm.1)?,
                )?;
                let q_bytes = self.dense_mmap.slice(ls.q_proj.0, ls.q_proj.1)?;
                let k_bytes = self.dense_mmap.slice(ls.k_proj.0, ls.k_proj.1)?;
                let v_bytes = self.dense_mmap.slice(ls.v_proj.0, ls.v_proj.1)?;
                let o_bytes = self.dense_mmap.slice(ls.o_proj.0, ls.o_proj.1)?;
                let qb = match ls.q_bias {
                    Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                    None => None,
                };
                let kb = match ls.k_bias {
                    Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                    None => None,
                };
                let vb = match ls.v_bias {
                    Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                    None => None,
                };
                let ob = match ls.o_bias {
                    Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                    None => None,
                };
                let sinks_w = match ls.sinks {
                    Some((o, l)) => read_f32_slice(self.dense_mmap.slice(o, l)?)?,
                    None => vec![f32::NEG_INFINITY; n_heads],
                };
                let router_bytes = self.dense_mmap.slice(ls.router_w.0, ls.router_w.1)?;
                let rb = match ls.router_bias {
                    Some((o, l)) => Some(read_f32_slice(self.dense_mmap.slice(o, l)?)?),
                    None => None,
                };

                let normed = rms_norm(&state, &in_norm_w, self.config.rms_norm_eps);
                let mut q = matvec_f32_parallel(q_bytes, q_dim, h, &normed, threads)?;
                let mut k = matvec_f32_parallel(k_bytes, kv_dim, h, &normed, threads)?;
                let mut v = matvec_f32_parallel(v_bytes, kv_dim, h, &normed, threads)?;
                if let Some(ref b) = qb {
                    add_bias_in_place(&mut q, b);
                }
                if let Some(ref b) = kb {
                    add_bias_in_place(&mut k, b);
                }
                if let Some(ref b) = vb {
                    add_bias_in_place(&mut v, b);
                }
                apply_rope_with_table(&mut q, n_heads, head_dim, pos, &inv_freq, rope_attn_scale);
                apply_rope_with_table(&mut k, n_kv, head_dim, pos, &inv_freq, rope_attn_scale);
                if k.len() != kv_dim
                    || v.len() != kv_dim
                    || k.iter().any(|x| !x.is_finite())
                    || v.iter().any(|x| !x.is_finite())
                {
                    return Err(InferError::policy(
                        "kv_cache_corrupt",
                        "non-finite or invalid KV projection",
                    ));
                }

                cache.k_caches[layer_idx].push(k);
                cache.v_caches[layer_idx].push(v);

                let ltype = self.config.layer_types[layer_idx];
                let key_start = match (ltype, self.config.sliding_window) {
                    (LayerAttnType::SlidingAttention, Some(w)) => {
                        pos.saturating_sub(w.saturating_sub(1))
                    }
                    _ => 0,
                };
                let mut attn_concat = vec![0.0f32; q_dim];
                let k_layer = &cache.k_caches[layer_idx];
                let v_layer = &cache.v_caches[layer_idx];
                for head in 0..n_heads {
                    let kv_h = head / n_groups;
                    let q_head = &q[head * head_dim..(head + 1) * head_dim];
                    let sink_logit = sinks_w[head];
                    let mut scores = Vec::with_capacity(pos - key_start + 1);
                    for k_row in &k_layer[key_start..=pos] {
                        let k_s = &k_row[kv_h * head_dim..(kv_h + 1) * head_dim];
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += (q_head[d] as f64) * (k_s[d] as f64);
                        }
                        scores.push((dot as f32) * attn_scale);
                    }
                    let probs = softmax_with_sink(&scores, sink_logit);
                    let out_head = &mut attn_concat[head * head_dim..(head + 1) * head_dim];
                    for (idx, v_row) in v_layer[key_start..=pos].iter().enumerate() {
                        let p = probs[idx];
                        let v_s = &v_row[kv_h * head_dim..(kv_h + 1) * head_dim];
                        for d in 0..head_dim {
                            out_head[d] += p * v_s[d];
                        }
                    }
                }
                let mut attn_out = matvec_f32_parallel(o_bytes, h, q_dim, &attn_concat, threads)?;
                if let Some(ref b) = ob {
                    add_bias_in_place(&mut attn_out, b);
                }
                for d in 0..h {
                    state[d] += attn_out[d];
                }

                let normed_post = rms_norm(&state, &post_norm_w, self.config.rms_norm_eps);
                let mut router_logits = matvec_f32_parallel(
                    router_bytes,
                    self.config.num_local_experts,
                    h,
                    &normed_post,
                    threads,
                )?;
                if let Some(ref b) = rb {
                    add_bias_in_place(&mut router_logits, b);
                }
                let selected = topk_softmax_route(&router_logits, self.config.num_experts_per_tok);
                let mut moe_sum = vec![0.0f32; h];
                for (expert_idx, weight) in selected {
                    let expert_out = self.stream_expert_mlp(
                        layer_idx,
                        expert_idx,
                        &normed_post,
                        threads,
                        &mut telemetry,
                    )?;
                    for d in 0..h {
                        moe_sum[d] += weight * expert_out[d];
                    }
                }
                for d in 0..h {
                    state[d] += moe_sum[d];
                }
            }

            let final_norm_w = read_f32_slice(
                self.dense_mmap
                    .slice(self.final_norm_range.0, self.final_norm_range.1)?,
            )?;
            let normed_final = rms_norm(&state, &final_norm_w, self.config.rms_norm_eps);
            let lm_head_bytes = self
                .dense_mmap
                .slice(self.lm_head_range.0, self.lm_head_range.1)?;
            matvec_f32_parallel(
                lm_head_bytes,
                self.config.vocab_size,
                h,
                &normed_final,
                threads,
            )
        })();

        match step_res {
            Ok(logits) => {
                cache.pos = pos + 1;
                cache.kv_dim = Some(kv_dim);
                Ok((logits, telemetry))
            }
            Err(e) => {
                for l in 0..self.config.num_hidden_layers {
                    cache.k_caches[l].truncate(pos);
                    cache.v_caches[l].truncate(pos);
                }
                Err(e)
            }
        }
    }

    fn prefill_prompt_kv(
        &self,
        tokens: &[u32],
        cache: &mut GptOssKvCache,
        threads: usize,
        agg: &mut GptOssTelemetry,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(InferError::policy(
                "empty_prompt",
                "cannot prefill empty prompt",
            ));
        }
        let mut last_logits = Vec::new();
        for &tok in tokens {
            let (logits, step_tel) = self.forward_step_cached(tok, cache, threads)?;
            agg.peak_live_expert_mmaps = agg
                .peak_live_expert_mmaps
                .max(step_tel.peak_live_expert_mmaps);
            agg.total_expert_calls += step_tel.total_expert_calls;
            agg.verified_cache_hits += step_tel.verified_cache_hits;
            agg.verified_cache_misses += step_tel.verified_cache_misses;
            last_logits = logits;
        }
        Ok(last_logits)
    }

    pub fn generate(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        max_tokens: usize,
        threads: usize,
    ) -> Result<GenerationOutput> {
        let opts = GenerateOptions {
            max_tokens,
            threads,
            temperature: 0.0,
            top_p: 1.0,
            seed: 0x9E37_79B9_7F4A_7C15,
        };
        self.generate_with_options(tokenizer, prompt, &opts)
    }

    pub fn generate_with_options(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        opts: &GenerateOptions,
    ) -> Result<GenerationOutput> {
        validate_sampling_params(opts.temperature, opts.top_p, opts.max_tokens)?;
        let mut tokens = tokenizer.encode(prompt, false);
        if tokens.is_empty() {
            tokens.push(tokenizer.bos_id.unwrap_or(tokenizer.eos_id));
        }
        let prompt_tokens = tokens.len();
        let mut generated = Vec::new();
        let mut agg = GptOssTelemetry {
            tokens_processed: prompt_tokens,
            ..Default::default()
        };
        let mut rng_state = if opts.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            opts.seed
        };
        let mut finish_reason = FinishReason::Length;
        let mut kv_cache = GptOssKvCache::new(self.config.num_hidden_layers);
        let mut step_logits: Option<Vec<f32>> = if opts.max_tokens > 0 && tokens.len() < MAX_SEQ_LEN
        {
            Some(self.prefill_prompt_kv(&tokens, &mut kv_cache, opts.threads, &mut agg)?)
        } else {
            None
        };

        for _ in 0..opts.max_tokens {
            if tokens.len() >= MAX_SEQ_LEN {
                finish_reason = FinishReason::Length;
                break;
            }
            let logits = match step_logits.take() {
                Some(l) => l,
                None => {
                    let prev_tok = *tokens.last().unwrap();
                    let (l, step_tel) =
                        self.forward_step_cached(prev_tok, &mut kv_cache, opts.threads)?;
                    agg.peak_live_expert_mmaps = agg
                        .peak_live_expert_mmaps
                        .max(step_tel.peak_live_expert_mmaps);
                    agg.total_expert_calls += step_tel.total_expert_calls;
                    agg.verified_cache_hits += step_tel.verified_cache_hits;
                    agg.verified_cache_misses += step_tel.verified_cache_misses;
                    l
                }
            };

            let next_id = if opts.temperature == 0.0 {
                argmax_f32(&logits)?
            } else {
                sample_from_logits(
                    &logits,
                    opts.temperature as f32,
                    opts.top_p as f32,
                    &mut rng_state,
                )?
            };
            if next_id == tokenizer.eos_id || self.config.eos_token_ids.contains(&next_id) {
                finish_reason = FinishReason::Stop;
                break;
            }
            tokens.push(next_id);
            generated.push(next_id);
        }
        let text = tokenizer.decode(&generated);
        Ok(GenerationOutput {
            text,
            token_ids: generated,
            prompt_tokens,
            finish_reason,
            telemetry: agg,
        })
    }

    /// Streams generated tokens one by one to `on_piece(token_id, piece_text)`.
    /// If `on_piece` returns `Err(())` (e.g. client disconnect), generation aborts
    /// immediately and drops any per-request KV state cleanly.
    pub fn generate_streaming<F>(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        opts: &GenerateOptions,
        mut on_piece: F,
    ) -> Result<GenerationOutput>
    where
        F: FnMut(u32, &str) -> std::result::Result<(), ()>,
    {
        validate_sampling_params(opts.temperature, opts.top_p, opts.max_tokens)?;
        let mut tokens = tokenizer.encode(prompt, false);
        if tokens.is_empty() {
            tokens.push(tokenizer.bos_id.unwrap_or(tokenizer.eos_id));
        }
        let prompt_tokens = tokens.len();
        let mut generated = Vec::new();
        let mut agg = GptOssTelemetry {
            tokens_processed: prompt_tokens,
            ..Default::default()
        };
        let mut rng_state = if opts.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            opts.seed
        };
        let mut finish_reason = FinishReason::Length;
        let mut emitted_bytes = 0usize;
        let mut kv_cache = GptOssKvCache::new(self.config.num_hidden_layers);
        let mut step_logits: Option<Vec<f32>> = if opts.max_tokens > 0 && tokens.len() < MAX_SEQ_LEN
        {
            Some(self.prefill_prompt_kv(&tokens, &mut kv_cache, opts.threads, &mut agg)?)
        } else {
            None
        };

        for _ in 0..opts.max_tokens {
            if tokens.len() >= MAX_SEQ_LEN {
                finish_reason = FinishReason::Length;
                break;
            }
            let logits = match step_logits.take() {
                Some(l) => l,
                None => {
                    let prev_tok = *tokens.last().unwrap();
                    let (l, step_tel) =
                        self.forward_step_cached(prev_tok, &mut kv_cache, opts.threads)?;
                    agg.peak_live_expert_mmaps = agg
                        .peak_live_expert_mmaps
                        .max(step_tel.peak_live_expert_mmaps);
                    agg.total_expert_calls += step_tel.total_expert_calls;
                    agg.verified_cache_hits += step_tel.verified_cache_hits;
                    agg.verified_cache_misses += step_tel.verified_cache_misses;
                    l
                }
            };

            let next_id = if opts.temperature == 0.0 {
                argmax_f32(&logits)?
            } else {
                sample_from_logits(
                    &logits,
                    opts.temperature as f32,
                    opts.top_p as f32,
                    &mut rng_state,
                )?
            };
            if next_id == tokenizer.eos_id || self.config.eos_token_ids.contains(&next_id) {
                finish_reason = FinishReason::Stop;
                break;
            }
            generated.push(next_id);
            tokens.push(next_id);
            let decoded = tokenizer.decode(&generated);
            let safe_end = if decoded.ends_with('\u{FFFD}') {
                decoded.len() - '\u{FFFD}'.len_utf8()
            } else {
                decoded.len()
            };
            let piece = if safe_end > emitted_bytes {
                &decoded[emitted_bytes..safe_end]
            } else {
                ""
            };
            if on_piece(next_id, piece).is_err() {
                drop(tokens);
                return Err(InferError::new(
                    "stream_aborted",
                    "client disconnected during streaming generation",
                ));
            }
            emitted_bytes = emitted_bytes.max(safe_end);
        }
        let text = tokenizer.decode(&generated);
        if emitted_bytes < text.len() && on_piece(tokenizer.eos_id, &text[emitted_bytes..]).is_err()
        {
            return Err(InferError::new(
                "stream_aborted",
                "client disconnected during streaming flush",
            ));
        }
        Ok(GenerationOutput {
            text,
            token_ids: generated,
            prompt_tokens,
            finish_reason,
            telemetry: agg,
        })
    }

    /// Lossless deterministic speculative drafting via `MemoryTrie`, verified against exact
    /// model logits so `token_ids` and `text` match `generate_with_options` 100% token-for-token.
    pub fn generate_speculative(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        opts: &GenerateOptions,
        trie: &mut crate::kv_page::MemoryTrie,
        max_draft: usize,
    ) -> Result<(GenerationOutput, crate::kv_page::SpeculativeTelemetry)> {
        validate_sampling_params(opts.temperature, opts.top_p, opts.max_tokens)?;
        let mut tokens = tokenizer.encode(prompt, false);
        if tokens.is_empty() {
            tokens.push(tokenizer.bos_id.unwrap_or(tokenizer.eos_id));
        }
        trie.insert(&tokens);
        let prompt_tokens = tokens.len();
        let mut generated = Vec::new();
        let mut agg = GptOssTelemetry {
            tokens_processed: prompt_tokens,
            ..Default::default()
        };
        let mut spec_tel = crate::kv_page::SpeculativeTelemetry::default();
        let mut rng_state = if opts.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            opts.seed
        };
        let mut finish_reason = FinishReason::Length;

        'outer: while generated.len() < opts.max_tokens {
            if tokens.len() >= MAX_SEQ_LEN {
                finish_reason = FinishReason::Length;
                break;
            }
            let remaining = (opts.max_tokens - generated.len()).min(MAX_SEQ_LEN - tokens.len());
            let draft_tokens = if opts.temperature == 0.0 && max_draft > 0 {
                trie.draft(&tokens, max_draft.min(remaining))
            } else {
                Vec::new()
            };

            if draft_tokens.is_empty() {
                let (logits, step_tel) = self.forward_sequence(&tokens, opts.threads)?;
                agg.peak_live_expert_mmaps = agg
                    .peak_live_expert_mmaps
                    .max(step_tel.peak_live_expert_mmaps);
                agg.total_expert_calls += step_tel.total_expert_calls;
                agg.verified_cache_hits += step_tel.verified_cache_hits;
                agg.verified_cache_misses += step_tel.verified_cache_misses;

                let next_id = if opts.temperature == 0.0 {
                    argmax_f32(&logits)?
                } else {
                    sample_from_logits(
                        &logits,
                        opts.temperature as f32,
                        opts.top_p as f32,
                        &mut rng_state,
                    )?
                };
                if next_id == tokenizer.eos_id || self.config.eos_token_ids.contains(&next_id) {
                    finish_reason = FinishReason::Stop;
                    break;
                }
                tokens.push(next_id);
                generated.push(next_id);
                let w_start = tokens.len().saturating_sub(16);
                trie.insert(&tokens[w_start..]);
            } else {
                spec_tel.drafted += draft_tokens.len();
                for d in draft_tokens {
                    if generated.len() >= opts.max_tokens || tokens.len() >= MAX_SEQ_LEN {
                        finish_reason = FinishReason::Length;
                        break 'outer;
                    }
                    let (logits, step_tel) = self.forward_sequence(&tokens, opts.threads)?;
                    agg.peak_live_expert_mmaps = agg
                        .peak_live_expert_mmaps
                        .max(step_tel.peak_live_expert_mmaps);
                    agg.total_expert_calls += step_tel.total_expert_calls;
                    agg.verified_cache_hits += step_tel.verified_cache_hits;
                    agg.verified_cache_misses += step_tel.verified_cache_misses;

                    let target_next = argmax_f32(&logits)?;
                    if target_next == d {
                        spec_tel.accepted += 1;
                        if target_next == tokenizer.eos_id
                            || self.config.eos_token_ids.contains(&target_next)
                        {
                            finish_reason = FinishReason::Stop;
                            break 'outer;
                        }
                        tokens.push(target_next);
                        generated.push(target_next);
                    } else {
                        if target_next == tokenizer.eos_id
                            || self.config.eos_token_ids.contains(&target_next)
                        {
                            finish_reason = FinishReason::Stop;
                            break 'outer;
                        }
                        tokens.push(target_next);
                        generated.push(target_next);
                        trie.insert(&tokens);
                        break;
                    }
                }
            }
        }
        let text = tokenizer.decode(&generated);
        Ok((
            GenerationOutput {
                text,
                token_ids: generated,
                prompt_tokens,
                finish_reason,
                telemetry: agg,
            },
            spec_tel,
        ))
    }
}

pub fn expected_expert_pack_bytes(cfg: &GptOssConfig) -> Result<usize> {
    let gate_b = mxfp4_matrix_bytes(cfg.intermediate_size, cfg.hidden_size)?;
    let up_b = mxfp4_matrix_bytes(cfg.intermediate_size, cfg.hidden_size)?;
    let down_b = mxfp4_matrix_bytes(cfg.hidden_size, cfg.intermediate_size)?;
    let bias_b = if cfg.expert_bias {
        cfg.intermediate_size
            .checked_mul(8)
            .and_then(|v| {
                cfg.hidden_size
                    .checked_mul(4)
                    .and_then(|d| v.checked_add(d))
            })
            .ok_or_else(|| InferError::policy("expert_pack_overflow", "expert bias overflow"))?
    } else {
        0usize
    };
    8usize
        .checked_add(gate_b)
        .and_then(|v| v.checked_add(up_b))
        .and_then(|v| v.checked_add(down_b))
        .and_then(|v| v.checked_add(bias_b))
        .ok_or_else(|| InferError::policy("expert_pack_overflow", "expert pack size overflow"))
}

pub fn validate_expert_pack_bytes(cfg: &GptOssConfig, bytes: &[u8]) -> Result<()> {
    let want_len = expected_expert_pack_bytes(cfg)?;
    if bytes.len() != want_len {
        return Err(InferError::policy(
            "expert_pack_len_mismatch",
            format!("expert pack len {} != {want_len}", bytes.len()),
        ));
    }
    if &bytes[..8] != EXPERT_PACK_MAGIC {
        return Err(InferError::policy(
            "expert_bad_magic",
            "expert pack header magic mismatch",
        ));
    }
    let gate_b = mxfp4_matrix_bytes(cfg.intermediate_size, cfg.hidden_size)?;
    let up_b = mxfp4_matrix_bytes(cfg.intermediate_size, cfg.hidden_size)?;
    let down_b = mxfp4_matrix_bytes(cfg.hidden_size, cfg.intermediate_size)?;
    let g_off = 8;
    let u_off = g_off + gate_b;
    let d_off = u_off + up_b;
    validate_mxfp4_matrix(&bytes[g_off..u_off], cfg.intermediate_size, cfg.hidden_size)?;
    validate_mxfp4_matrix(&bytes[u_off..d_off], cfg.intermediate_size, cfg.hidden_size)?;
    validate_mxfp4_matrix(
        &bytes[d_off..d_off + down_b],
        cfg.hidden_size,
        cfg.intermediate_size,
    )?;
    Ok(())
}

/// GPT-OSS clamped SwiGLU: `(up + 1) * gate * sigmoid(alpha * gate)`.
#[inline]
pub fn gpt_oss_swiglu(gate: f32, up: f32, alpha: f32, limit: f32) -> f32 {
    let g = gate.min(limit);
    let u = up.clamp(-limit, limit) + 1.0;
    let sig = 1.0 / (1.0 + (-alpha * g).exp());
    (g * sig) * u
}

#[inline]
fn add_bias_in_place(dst: &mut [f32], bias: &[f32]) {
    for (x, &b) in dst.iter_mut().zip(bias.iter()) {
        *x += b;
    }
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0 / (sq / (x.len() as f32) + eps).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push(x[i] * inv * weight[i]);
    }
    out
}

/// Computes `(inv_freq, attention_scaling)` matching HF `GptOssRotaryEmbedding` & `_compute_yarn_parameters`.
pub fn compute_rope_table(cfg: &GptOssConfig) -> (Vec<f32>, f32) {
    let dim = cfg.head_dim;
    let half = dim / 2;
    let base = cfg.rope.rope_theta as f64;
    match cfg.rope.rope_type {
        RopeType::Default => {
            let mut inv_freq = Vec::with_capacity(half);
            for i in 0..half {
                let exp = (2 * i) as f64 / (dim as f64);
                inv_freq.push((1.0 / base.powf(exp)) as f32);
            }
            (inv_freq, 1.0)
        }
        RopeType::Yarn => {
            let factor = cfg.rope.factor as f64;
            let get_mscale = |scale: f64, ms: f64| -> f64 {
                if scale <= 1.0 {
                    1.0
                } else {
                    0.1 * ms * scale.ln() + 1.0
                }
            };
            let attention_factor = if let Some(af) = cfg.rope.attention_factor {
                af as f64
            } else if let (Some(ms), Some(msd)) = (cfg.rope.mscale, cfg.rope.mscale_all_dim) {
                get_mscale(factor, ms as f64) / get_mscale(factor, msd as f64)
            } else {
                get_mscale(factor, 1.0)
            };

            let ompe = cfg.rope.original_max_position_embeddings as f64;
            let find_correction_dim = |num_rotations: f64| -> f64 {
                ((dim as f64) * (ompe / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                    / (2.0 * base.ln())
            };
            let mut low = find_correction_dim(cfg.rope.beta_fast as f64);
            let mut high = find_correction_dim(cfg.rope.beta_slow as f64);
            if cfg.rope.truncate {
                low = low.floor();
                high = high.ceil();
            }
            low = low.max(0.0);
            high = high.min((dim - 1) as f64);
            let span = if (high - low).abs() < 1e-12 {
                0.001
            } else {
                high - low
            };

            let mut inv_freq = Vec::with_capacity(half);
            for i in 0..half {
                let pos_freq = base.powf((2 * i) as f64 / (dim as f64));
                let inv_extrapolation = 1.0 / pos_freq;
                let inv_interpolation = 1.0 / (factor * pos_freq);
                let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
                let extrap_factor = 1.0 - ramp;
                let mixed =
                    inv_interpolation * (1.0 - extrap_factor) + inv_extrapolation * extrap_factor;
                inv_freq.push(mixed as f32);
            }
            (inv_freq, attention_factor as f32)
        }
    }
}

pub fn apply_rope_with_table(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    inv_freq: &[f32],
    attention_scaling: f32,
) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let angle = (pos as f32) * inv_freq[i];
            let (s_raw, c_raw) = angle.sin_cos();
            let c = c_raw * attention_scaling;
            let s = s_raw * attention_scaling;
            let x0 = vec[base + i];
            let x1 = vec[base + half + i];
            vec[base + i] = x0 * c - x1 * s;
            vec[base + half + i] = x1 * c + x0 * s;
        }
    }
}

pub fn softmax_f32(vals: &[f32]) -> Vec<f32> {
    if vals.is_empty() {
        return Vec::new();
    }
    let max_v = vals.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut exps = Vec::with_capacity(vals.len());
    let mut sum = 0.0f32;
    for &v in vals {
        let e = (v - max_v).exp();
        sum += e;
        exps.push(e);
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

/// Computes attention probabilities matching HF `eager_attention_forward` with sink logit in denominator.
pub fn softmax_with_sink(scores: &[f32], sink_logit: f32) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max_v = scores.iter().fold(sink_logit, |a, &b| a.max(b));
    let mut exps = Vec::with_capacity(scores.len());
    let mut sum = (sink_logit - max_v).exp();
    for &v in scores {
        let e = (v - max_v).exp();
        sum += e;
        exps.push(e);
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for e in &mut exps {
        *e *= inv;
    }
    exps
}

pub fn topk_softmax_route(logits: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(top_k);
    let raw_scores: Vec<f32> = pairs.iter().map(|p| p.1).collect();
    let weights = softmax_f32(&raw_scores);
    pairs
        .into_iter()
        .zip(weights)
        .map(|((idx, _), w)| (idx, w))
        .collect()
}

pub fn argmax_f32(vals: &[f32]) -> Result<u32> {
    if vals.is_empty() {
        return Err(InferError::new(
            "empty_logits",
            "cannot take argmax of empty logits",
        ));
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(InferError::policy(
                "nonfinite_logit",
                "non-finite model logit",
            ));
        }
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    Ok(best_idx as u32)
}

pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> Result<u32> {
    if logits.is_empty() {
        return Err(InferError::new(
            "empty_logits",
            "cannot sample empty logits",
        ));
    }
    let temp = temperature as f64;
    if !temp.is_finite() || temp <= 0.0 {
        return argmax_f32(logits);
    }
    let max_idx = argmax_f32(logits)? as usize;
    let max_v = logits[max_idx] as f64;
    let mut exps = Vec::with_capacity(logits.len());
    let mut exp_sum = 0.0f64;
    for &v in logits {
        let e = (((v as f64) - max_v) / temp).exp();
        exp_sum += e;
        exps.push(e);
    }
    if !exp_sum.is_finite() || exp_sum <= 0.0 {
        return Ok(max_idx as u32);
    }
    let inv = 1.0 / exp_sum;
    let mut idx_probs: Vec<(usize, f64)> = exps
        .into_iter()
        .enumerate()
        .map(|(i, e)| (i, e * inv))
        .collect();
    idx_probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let cap = (top_p as f64).clamp(1e-6, 1.0);
    let mut cum = 0.0f64;
    let mut keep = 0usize;
    for &(_, p) in &idx_probs {
        cum += p;
        keep += 1;
        if cum >= cap {
            break;
        }
    }
    let slice = &idx_probs[..keep.max(1)];
    let total: f64 = slice.iter().map(|&(_, p)| p).sum();
    if !total.is_finite() || total <= 0.0 {
        return Ok(max_idx as u32);
    }

    *rng_state ^= *rng_state << 13;
    *rng_state ^= *rng_state >> 7;
    *rng_state ^= *rng_state << 17;
    let u = (*rng_state >> 11) as f64 / ((1u64 << 53) as f64);
    let target = u * total;
    let mut acc = 0.0f64;
    for &(tok, p) in slice {
        acc += p;
        if acc >= target {
            return Ok(tok as u32);
        }
    }
    Ok(slice[0].0 as u32)
}

fn read_f32_slice(raw: &[u8]) -> Result<Vec<f32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(InferError::policy("bad_f32_bytes", "unaligned f32 buffer"));
    }
    let count = raw.len() / 4;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(f32::from_le_bytes([
            raw[i * 4],
            raw[i * 4 + 1],
            raw[i * 4 + 2],
            raw[i * 4 + 3],
        ]));
    }
    Ok(out)
}

/// Deterministic row-partitioned `f32` matvec with clamped `1..=64` workers & spawn fallback.
pub fn matvec_f32_parallel(
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    threads: usize,
) -> Result<Vec<f32>> {
    if x.len() != cols {
        return Err(InferError::policy(
            "matvec_col_mismatch",
            "input len != cols",
        ));
    }
    let row_b = cols
        .checked_mul(4)
        .ok_or_else(|| InferError::policy("matvec_overflow", "row bytes overflow"))?;
    let want_b = rows
        .checked_mul(row_b)
        .ok_or_else(|| InferError::policy("matvec_overflow", "matrix bytes overflow"))?;
    if mat_bytes.len() != want_b {
        return Err(InferError::policy(
            "matvec_len_mismatch",
            format!("matvec_f32 len {} != {want_b}", mat_bytes.len()),
        ));
    }
    let mut out = vec![0.0f32; rows];
    let workers = threads.clamp(1, MAX_WORKERS).min(rows.max(1));
    if workers <= 1 || rows < 8 {
        for r in 0..rows {
            out[r] = dot_f32_bytes(&mat_bytes[r * row_b..(r + 1) * row_b], x)?;
        }
        return Ok(out);
    }
    let chunk_rows = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk_idx in 0..rows.div_ceil(chunk_rows) {
            let start_row = chunk_idx * chunk_rows;
            let end_row = (start_row + chunk_rows).min(rows);
            let n_local = end_row - start_row;
            let slice = &mat_bytes[start_row * row_b..end_row * row_b];
            match std::thread::Builder::new().spawn_scoped(
                scope,
                move || -> Result<(usize, Vec<f32>)> {
                    let mut local = Vec::with_capacity(n_local);
                    for local_r in 0..n_local {
                        local.push(dot_f32_bytes(
                            &slice[local_r * row_b..(local_r + 1) * row_b],
                            x,
                        )?);
                    }
                    Ok((start_row, local))
                },
            ) {
                Ok(h) => handles.push(h),
                Err(_) => {
                    for local_r in 0..n_local {
                        out[start_row + local_r] =
                            dot_f32_bytes(&slice[local_r * row_b..(local_r + 1) * row_b], x)?;
                    }
                }
            }
        }
        for h in handles {
            let (start_row, local) = h
                .join()
                .map_err(|_| InferError::new("worker_panic", "matvec_f32 worker panicked"))??;
            out[start_row..start_row + local.len()].copy_from_slice(&local);
        }
        Ok(())
    })?;
    Ok(out)
}

/// Deterministic row-partitioned MXFP4 matvec with clamped `1..=64` workers & spawn fallback.
pub fn matvec_mxfp4_parallel(
    mat_bytes: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    threads: usize,
) -> Result<Vec<f32>> {
    if x.len() != cols {
        return Err(InferError::policy(
            "matvec_col_mismatch",
            "input len != cols",
        ));
    }
    let row_b = mxfp4_row_bytes(cols)?;
    let want_b = mxfp4_matrix_bytes(rows, cols)?;
    if mat_bytes.len() != want_b {
        return Err(InferError::policy(
            "matvec_mxfp4_len_mismatch",
            format!("matvec_mxfp4 len {} != {want_b}", mat_bytes.len()),
        ));
    }
    let prep = PreparedMxfp4X::new(x)?;
    let mut out = vec![0.0f32; rows];
    let workers = threads.clamp(1, MAX_WORKERS).min(rows.max(1));
    if workers <= 1 || rows < 8 {
        for r in 0..rows {
            out[r] = dot_mxfp4_row_prepared(&mat_bytes[r * row_b..(r + 1) * row_b], &prep)?;
        }
        return Ok(out);
    }
    let chunk_rows = rows.div_ceil(workers);
    let prep_ref = &prep;
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk_idx in 0..rows.div_ceil(chunk_rows) {
            let start_row = chunk_idx * chunk_rows;
            let end_row = (start_row + chunk_rows).min(rows);
            let n_local = end_row - start_row;
            let slice = &mat_bytes[start_row * row_b..end_row * row_b];
            match std::thread::Builder::new().spawn_scoped(
                scope,
                move || -> Result<(usize, Vec<f32>)> {
                    let mut local = Vec::with_capacity(n_local);
                    for local_r in 0..n_local {
                        local.push(dot_mxfp4_row_prepared(
                            &slice[local_r * row_b..(local_r + 1) * row_b],
                            prep_ref,
                        )?);
                    }
                    Ok((start_row, local))
                },
            ) {
                Ok(h) => handles.push(h),
                Err(_) => {
                    for local_r in 0..n_local {
                        out[start_row + local_r] = dot_mxfp4_row_prepared(
                            &slice[local_r * row_b..(local_r + 1) * row_b],
                            prep_ref,
                        )?;
                    }
                }
            }
        }
        for h in handles {
            let (start_row, local) = h
                .join()
                .map_err(|_| InferError::new("worker_panic", "matvec_mxfp4 worker panicked"))??;
            out[start_row..start_row + local.len()].copy_from_slice(&local);
        }
        Ok(())
    })?;
    Ok(out)
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
}

pub fn validate_sampling_params(temperature: f64, top_p: f64, max_tokens: usize) -> Result<()> {
    let tf = temperature as f32;
    let pf = top_p as f32;
    if !temperature.is_finite() || !tf.is_finite() || temperature < 0.0 || temperature > 2.0 {
        return Err(InferError::policy(
            "bad_temperature",
            "temperature must be finite in [0.0, 2.0]",
        ));
    }
    if !top_p.is_finite() || !pf.is_finite() || pf <= 0.0 || top_p <= 0.0 || top_p > 1.0 {
        return Err(InferError::policy(
            "bad_top_p",
            "top_p must be finite in (0.0, 1.0]",
        ));
    }
    if max_tokens == 0 || max_tokens > 4096 {
        return Err(InferError::policy(
            "bad_max_tokens",
            "max_tokens must be in 1..=4096",
        ));
    }
    Ok(())
}

/// Pure naive `f32`/`f64` `GptOssForCausalLM` reference evaluator matching HF `modeling_gpt_oss.py`.
pub fn forward_naive_f32_reference(bundle_dir: &Path, tokens: &[u32]) -> Result<Vec<f32>> {
    let eng = GptOssEngine::open_bundle(bundle_dir)?;
    let h = eng.config.hidden_size;
    let n_heads = eng.config.num_attention_heads;
    let n_kv = eng.config.num_key_value_heads;
    let head_dim = eng.config.head_dim;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let inter = eng.config.intermediate_size;
    let n_groups = n_heads / n_kv;
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let (inv_freq, rope_attn_scale) = compute_rope_table(&eng.config);

    let naive_matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let mut s = 0.0f64;
            for c in 0..cols {
                s += (w[r * cols + c] as f64) * (x[c] as f64);
            }
            out[r] = s as f32;
        }
        out
    };

    let embed_f32 = read_f32_slice(eng.dense_mmap.slice(eng.embed_range.0, eng.embed_range.1)?)?;
    let mut states: Vec<Vec<f32>> = tokens
        .iter()
        .map(|&t| embed_f32[(t as usize) * h..((t as usize) + 1) * h].to_vec())
        .collect();

    for (layer_idx, ls) in eng.layers.iter().enumerate() {
        let in_nw = read_f32_slice(eng.dense_mmap.slice(ls.input_norm.0, ls.input_norm.1)?)?;
        let post_nw = read_f32_slice(
            eng.dense_mmap
                .slice(ls.post_attn_norm.0, ls.post_attn_norm.1)?,
        )?;
        let qw = read_f32_slice(eng.dense_mmap.slice(ls.q_proj.0, ls.q_proj.1)?)?;
        let kw = read_f32_slice(eng.dense_mmap.slice(ls.k_proj.0, ls.k_proj.1)?)?;
        let vw = read_f32_slice(eng.dense_mmap.slice(ls.v_proj.0, ls.v_proj.1)?)?;
        let ow = read_f32_slice(eng.dense_mmap.slice(ls.o_proj.0, ls.o_proj.1)?)?;
        let qb = match ls.q_bias {
            Some((o, l)) => Some(read_f32_slice(eng.dense_mmap.slice(o, l)?)?),
            None => None,
        };
        let kb = match ls.k_bias {
            Some((o, l)) => Some(read_f32_slice(eng.dense_mmap.slice(o, l)?)?),
            None => None,
        };
        let vb = match ls.v_bias {
            Some((o, l)) => Some(read_f32_slice(eng.dense_mmap.slice(o, l)?)?),
            None => None,
        };
        let ob = match ls.o_bias {
            Some((o, l)) => Some(read_f32_slice(eng.dense_mmap.slice(o, l)?)?),
            None => None,
        };
        let sinks_w = match ls.sinks {
            Some((o, l)) => read_f32_slice(eng.dense_mmap.slice(o, l)?)?,
            None => vec![f32::NEG_INFINITY; n_heads],
        };
        let rw = read_f32_slice(eng.dense_mmap.slice(ls.router_w.0, ls.router_w.1)?)?;
        let rb = match ls.router_bias {
            Some((o, l)) => Some(read_f32_slice(eng.dense_mmap.slice(o, l)?)?),
            None => None,
        };

        let seq_len = states.len();
        let mut ks = Vec::with_capacity(seq_len);
        let mut vs = Vec::with_capacity(seq_len);
        let mut qs = Vec::with_capacity(seq_len);
        for (pos, st) in states.iter().enumerate() {
            let x = rms_norm(st, &in_nw, eng.config.rms_norm_eps);
            let mut q = naive_matvec(&qw, q_dim, h, &x);
            let mut k = naive_matvec(&kw, kv_dim, h, &x);
            let mut v = naive_matvec(&vw, kv_dim, h, &x);
            if let Some(ref b) = qb {
                add_bias_in_place(&mut q, b);
            }
            if let Some(ref b) = kb {
                add_bias_in_place(&mut k, b);
            }
            if let Some(ref b) = vb {
                add_bias_in_place(&mut v, b);
            }
            apply_rope_with_table(&mut q, n_heads, head_dim, pos, &inv_freq, rope_attn_scale);
            apply_rope_with_table(&mut k, n_kv, head_dim, pos, &inv_freq, rope_attn_scale);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }

        let ltype = eng.config.layer_types[layer_idx];
        for t in 0..seq_len {
            let key_start = match (ltype, eng.config.sliding_window) {
                (LayerAttnType::SlidingAttention, Some(w)) => t.saturating_sub(w - 1),
                _ => 0,
            };
            let mut concat = vec![0.0f32; q_dim];
            for head in 0..n_heads {
                let kv_h = head / n_groups;
                let mut scores = Vec::with_capacity(t - key_start + 1);
                for k_row in &ks[key_start..=t] {
                    let mut dsum = 0.0f64;
                    for d in 0..head_dim {
                        dsum += (qs[t][head * head_dim + d] as f64)
                            * (k_row[kv_h * head_dim + d] as f64);
                    }
                    scores.push((dsum as f32) * attn_scale);
                }
                let p = softmax_with_sink(&scores, sinks_w[head]);
                for (idx, v_row) in vs[key_start..=t].iter().enumerate() {
                    let wt = p[idx];
                    for d in 0..head_dim {
                        concat[head * head_dim + d] += wt * v_row[kv_h * head_dim + d];
                    }
                }
            }
            let mut attn_out = naive_matvec(&ow, h, q_dim, &concat);
            if let Some(ref b) = ob {
                add_bias_in_place(&mut attn_out, b);
            }
            for d in 0..h {
                states[t][d] += attn_out[d];
            }
        }

        for st in &mut states {
            let x = rms_norm(st, &post_nw, eng.config.rms_norm_eps);
            let mut r_logits = naive_matvec(&rw, eng.config.num_local_experts, h, &x);
            if let Some(ref b) = rb {
                add_bias_in_place(&mut r_logits, b);
            }
            let selected = topk_softmax_route(&r_logits, eng.config.num_experts_per_tok);
            let mut moe_acc = vec![0.0f32; h];
            for (exp_idx, wt) in selected {
                let slot = layer_idx * eng.config.num_local_experts + exp_idx;
                let pack = read_regular_nofollow_capped(
                    &eng.dir.join(&eng.expert_cells[slot].rel_path),
                    MAX_EXPERT_PACK_BYTES,
                )?;
                let gate_b = mxfp4_matrix_bytes(inter, h)?;
                let up_b = mxfp4_matrix_bytes(inter, h)?;
                let down_b = mxfp4_matrix_bytes(h, inter)?;
                let gate_row_b = mxfp4_row_bytes(h)?;
                let down_row_b = mxfp4_row_bytes(inter)?;

                let mut gate_f32 = Vec::with_capacity(inter * h);
                let mut up_f32 = Vec::with_capacity(inter * h);
                for r in 0..inter {
                    gate_f32.extend(decode_mxfp4_row(
                        &pack[8 + r * gate_row_b..8 + (r + 1) * gate_row_b],
                        h,
                    )?);
                    up_f32.extend(decode_mxfp4_row(
                        &pack[8 + gate_b + r * gate_row_b..8 + gate_b + (r + 1) * gate_row_b],
                        h,
                    )?);
                }
                let mut down_f32 = Vec::with_capacity(h * inter);
                for r in 0..h {
                    down_f32.extend(decode_mxfp4_row(
                        &pack[8 + gate_b + up_b + r * down_row_b
                            ..8 + gate_b + up_b + (r + 1) * down_row_b],
                        inter,
                    )?);
                }
                let bias_off = 8 + gate_b + up_b + down_b;
                let mut g_out = naive_matvec(&gate_f32, inter, h, &x);
                let mut u_out = naive_matvec(&up_f32, inter, h, &x);
                if eng.config.expert_bias {
                    let gb = read_f32_slice(&pack[bias_off..bias_off + inter * 4])?;
                    let ub = read_f32_slice(&pack[bias_off + inter * 4..bias_off + inter * 8])?;
                    add_bias_in_place(&mut g_out, &gb);
                    add_bias_in_place(&mut u_out, &ub);
                }
                let mid: Vec<f32> = (0..inter)
                    .map(|i| {
                        gpt_oss_swiglu(
                            g_out[i],
                            u_out[i],
                            eng.config.swiglu_alpha,
                            eng.config.swiglu_limit,
                        )
                    })
                    .collect();
                let mut d_out = naive_matvec(&down_f32, h, inter, &mid);
                if eng.config.expert_bias {
                    let db =
                        read_f32_slice(&pack[bias_off + inter * 8..bias_off + inter * 8 + h * 4])?;
                    add_bias_in_place(&mut d_out, &db);
                }
                for d in 0..h {
                    moe_acc[d] += wt * d_out[d];
                }
            }
            for d in 0..h {
                st[d] += moe_acc[d];
            }
        }
    }

    let final_nw = read_f32_slice(
        eng.dense_mmap
            .slice(eng.final_norm_range.0, eng.final_norm_range.1)?,
    )?;
    let lm_w = read_f32_slice(
        eng.dense_mmap
            .slice(eng.lm_head_range.0, eng.lm_head_range.1)?,
    )?;
    let normed = rms_norm(states.last().unwrap(), &final_nw, eng.config.rms_norm_eps);
    Ok(naive_matvec(&lm_w, eng.config.vocab_size, h, &normed))
}
