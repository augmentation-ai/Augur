// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Gemma-4 MoE forward engine (`google/gemma-4-26B-A4B-it`):
//! router projection + softmax + top-k + per_expert_scale, dual-path shared dense +
//! `O(top_k)` mmap-streamed liquid experts, 4-norm sandwich, RoPE, sliding+full GQA,
//! `layer_scalar`, and logit softcap.

use crate::liquid::{
    activate_scalar, dequantize_proj_from_slices, DenseLiquidBundle, HiddenActivation, MoeBundle,
    MoeRunTelemetry,
};
use crate::mmap::FileStatFingerprint;
use crate::safetensors::SafeTensorsStore;
use crate::security::{
    enforce_readonly_gate, open_regular_nofollow, read_regular_nofollow_capped, sha256_bytes,
    strict_json_parse, validate_dir_nofollow, validate_model_origin_and_routes,
    verified_file_nlink, JsonValue,
};
#[cfg(unix)]
use crate::security::O_NOFOLLOW_FLAG;
use crate::{InferError, Result, WorkerPool};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Mutex;

#[path = "vision.rs"]
pub mod vision;
#[path = "neuron_fastpath.rs"]
pub mod neuron_fastpath;

pub type PackDepList = Vec<(usize, usize, FileStatFingerprint)>;
type GroupedExpertResult = (FileStatFingerprint, Vec<f32>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub proportional: bool,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
}

#[derive(Debug, Clone)]
pub struct Gemma4MoeConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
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

impl Gemma4MoeConfig {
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

        let moe_enabled = tc
            .get("enable_moe_block")
            .and_then(|v| v.as_bool())
            .or_else(|| root.get("enable_moe_block").and_then(|v| v.as_bool()));
        if moe_enabled != Some(true) {
            return Err(InferError::policy(
                "moe_block_disabled",
                "config must set enable_moe_block=true for Gemma-4 MoE inference",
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

        let req_u = |k: &str| -> Result<usize> {
            tc.get(k)
                .or_else(|| root.get(k))
                .and_then(|v| v.as_u64())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| InferError::policy("config_missing", format!("missing {k}")))
        };

        let hidden_size = req_u("hidden_size")?;
        let intermediate_size = req_u("intermediate_size")?;
        let moe_intermediate_size = req_u("moe_intermediate_size")?;
        let num_hidden_layers = req_u("num_hidden_layers")?;
        let num_experts = req_u("num_experts")?;
        let top_k_experts = req_u("top_k_experts")?;
        let num_attention_heads = req_u("num_attention_heads")?;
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

        if num_experts == 0 || top_k_experts == 0 || top_k_experts > num_experts {
            return Err(InferError::policy(
                "config_invalid_moe_routing",
                format!("invalid num_experts={num_experts}, top_k_experts={top_k_experts}"),
            ));
        }

        let sliding_window = match tc.get("sliding_window") {
            None | Some(JsonValue::Null) => Some(512),
            Some(v) => Some(
                v.as_u64()
                    .ok_or_else(|| InferError::policy("config_bad_sliding_window", "bad sliding_window"))?
                    as usize,
            ),
        };

        let layer_types = match tc.get("layer_types") {
            Some(v) => {
                let arr = v.as_arr().ok_or_else(|| {
                    InferError::policy("config_bad_layer_types", "layer_types must be an array")
                })?;
                if arr.len() != num_hidden_layers {
                    return Err(InferError::policy(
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
                            return Err(InferError::policy(
                                "config_unsupported_layer_type",
                                format!("unsupported layer_type '{other}'"),
                            ))
                        }
                        None => return Err(InferError::policy("config_bad_layer_types", "non-string layer_type")),
                    }
                }
                out
            }
            None => (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(6) || i + 1 == num_hidden_layers {
                        LayerType::FullAttention
                    } else {
                        LayerType::SlidingAttention
                    }
                })
                .collect(),
        };

        if layer_types.contains(&LayerType::SlidingAttention) && sliding_window == Some(0) {
            return Err(InferError::policy(
                "invalid_sliding_window",
                "sliding_window=0 invalid with sliding_attention layers",
            ));
        }

        let base_rope_theta = tc
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0) as f32;

        if let Some(rp_root) = tc.get("rope_parameters") {
            if rp_root.as_obj().is_none() {
                return Err(InferError::policy(
                    "unsupported_rope_config",
                    "rope_parameters must be a JSON object",
                ));
            }
        }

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
                            InferError::policy("unsupported_rope_config", "rope factor must be numeric")
                        })?;
                        if !f.is_finite() || (f - 1.0).abs() > 1e-6 {
                            return Err(InferError::policy(
                                "unsupported_rope_config",
                                format!("unsupported rope factor={f}"),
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

        let attention_k_eq_v = tc.get("attention_k_eq_v").and_then(|v| v.as_bool()).unwrap_or(false);
        let num_kv_shared_layers = tc.get("num_kv_shared_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let use_double_wide_mlp = tc.get("use_double_wide_mlp").and_then(|v| v.as_bool()).unwrap_or(false);
        let hidden_size_per_layer_input =
            tc.get("hidden_size_per_layer_input").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let vocab_size = req_u("vocab_size")?;
        let vocab_size_per_layer_input = tc
            .get("vocab_size_per_layer_input")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(vocab_size);
        let rms_norm_eps = match tc.get("rms_norm_eps") {
            None => 1e-6f32,
            Some(v) => v.as_f64().ok_or_else(|| {
                InferError::policy("config_bad_rms_norm_eps", "rms_norm_eps must be numeric")
            })? as f32,
        };
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(InferError::policy(
                "config_bad_rms_norm_eps",
                format!("rms_norm_eps must be finite and > 0.0 (got {rms_norm_eps})"),
            ));
        }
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
            || !(4..=131072).contains(&moe_intermediate_size)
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
            return Err(InferError::policy(
                "config_invalid_dims",
                "invalid Gemma4MoeConfig dimensions or head counts",
            ));
        }

        if num_kv_shared_layers > 0 {
            if num_kv_shared_layers >= num_hidden_layers {
                return Err(InferError::policy(
                    "kv_shared_no_source",
                    "num_kv_shared_layers >= num_hidden_layers",
                ));
            }
            let first_shared = num_hidden_layers - num_kv_shared_layers;
            for lt in &layer_types[first_shared..num_hidden_layers] {
                if !layer_types[..first_shared].contains(lt) {
                    return Err(InferError::policy(
                        "kv_shared_no_source",
                        "KV-shared layer has no preceding non-shared source layer",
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
                return Err(InferError::policy(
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
            moe_intermediate_size,
            num_hidden_layers,
            num_experts,
            top_k_experts,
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
        layer_idx >= self.num_hidden_layers.saturating_sub(self.num_kv_shared_layers)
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
pub struct KvCache {
    pages: Vec<KvPage>,
    pub k_layers: Vec<Vec<f32>>,
    pub v_layers: Vec<Vec<f32>>,
    pub kv_dims: Vec<usize>,
    pub seq_len: usize,
}

#[derive(Debug, Clone)]
struct KvPage {
    start: usize,
    end: usize,
    data: std::sync::Arc<PageData>,
}
#[derive(Debug)]
struct PageData {
    positions: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    fn shared_len(&self) -> usize {
        self.pages.last().map_or(0, |p| p.end)
    }

    /// Keep a private mutable suffix. Immutable pages can end partway through
    /// the backing storage when two requests diverge inside a page.
    fn head(&self, key: bool, l: usize, off: usize, width: usize) -> &[f32] {
        let dim = self.kv_dims[l];
        let base = self.shared_len() * dim;
        let (row, i) = if off >= base {
            (
                if key {
                    &self.k_layers[l]
                } else {
                    &self.v_layers[l]
                },
                off - base,
            )
        } else {
            let p = &self.pages[self.pages.partition_point(|p| p.end * dim <= off)];
            (
                if key { &p.data.k[l] } else { &p.data.v[l] },
                off - p.start * dim,
            )
        };
        &row[i..i + width]
    }

    // Borrow one clipped range per page. Cloning the cursor for another
    // head or the value pass copies only iterator state, never row pointers.
    fn attention_rows(&self, layer: usize, start: usize, end: usize)
        -> impl Iterator<Item = (&[f32], &[f32])> + Clone
    {
        let dim = self.kv_dims[layer];
        let first = self.pages.partition_point(|p| p.end <= start);
        let shared = self.pages[first..].iter()
            .take_while(move |p| p.start < end)
            .map(move |p| (p.start, p.end.min(end), &p.data.k[layer], &p.data.v[layer]));
        let tail = (self.shared_len(), end, &self.k_layers[layer], &self.v_layers[layer]);
        shared.chain(std::iter::once(tail)).flat_map(move |(base, limit, k, v)| {
            let from = start.saturating_sub(base) * dim;
            let to = limit.saturating_sub(base) * dim;
            k[from..to].chunks_exact(dim).zip(v[from..to].chunks_exact(dim))
        })
    }

    /// Split only newly evaluated rows. Never copy a previously shared page.
    fn freeze(mut self, cap: usize) -> Self {
        self.truncate(cap);
        let base = self.shared_len();
        let mut end = self.seq_len;
        let count = self.pages.len();
        while end > base {
            let start = base + (end - base - 1) / 64 * 64;
            let split = |layers: &mut [Vec<f32>]| {
                layers
                    .iter_mut()
                    .zip(&self.kv_dims)
                    .map(|(row, d)| {
                        if start == base {
                            let mut data = std::mem::take(row);
                            data.shrink_to_fit();
                            data
                        } else {
                            row.split_off(((start - base) * d).min(row.len()))
                        }
                    })
                    .collect()
            };
            let data = PageData {
                positions: end - start,
                k: split(&mut self.k_layers),
                v: split(&mut self.v_layers),
            };
            self.pages.push(KvPage {
                start,
                end,
                data: std::sync::Arc::new(data),
            });
            end = start;
        }
        self.pages[count..].reverse();
        self
    }
}
#[test]
fn shared_page_fork() {
    let source = KvCache {
        k_layers: vec![(0..140).map(|i| i as f32).collect()],
        v_layers: vec![vec![3.; 140]],
        seq_len: 70,
        kv_dims: vec![2],
        pages: Vec::new(),
    }
    .freeze(70);
    let mut branch = source.clone_prefix(66);
    assert!(std::sync::Arc::ptr_eq(
        &source.pages[1].data,
        &branch.pages[1].data
    ));
    assert_eq!(branch.head(true, 0, 130, 2), &[130., 131.]);
    branch.k_layers[0].extend([9., 10.]);
    branch.v_layers[0].extend([7., 8.]);
    branch.seq_len += 1;
    let mut branch = branch.freeze(67);
    assert_eq!(branch.head(false, 0, 132, 2), &[7., 8.]);
    assert_eq!(source.head(false, 0, 132, 2), &[3., 3.]);
    branch.truncate(5);
    assert_eq!(branch.shared_len(), 5);
    assert!(std::sync::Arc::ptr_eq(
        &source.pages[0].data,
        &branch.pages[0].data
    ));
}

impl KvCache {
    pub fn new_for_config(config: &Gemma4MoeConfig) -> Self {
        let kv_dims: Vec<usize> = (0..config.num_hidden_layers)
            .map(|l| config.layer_kv_heads(l) * config.layer_head_dim(l))
            .collect();
        Self {
            pages: Vec::new(),
            k_layers: vec![Vec::new(); config.num_hidden_layers],
            v_layers: vec![Vec::new(); config.num_hidden_layers],
            kv_dims,
            seq_len: 0,
        }
    }

    pub fn clone_prefix(&self, prefix_len: usize) -> Self {
        let capped = prefix_len.min(self.seq_len);
        let mut k_layers = Vec::with_capacity(self.k_layers.len());
        let mut v_layers = Vec::with_capacity(self.v_layers.len());
        for ((k, v), &kv_dim) in self
            .k_layers
            .iter()
            .zip(self.v_layers.iter())
            .zip(self.kv_dims.iter())
        {
            if k.is_empty() {
                k_layers.push(Vec::new());
                v_layers.push(Vec::new());
            } else {
                let want = capped.saturating_sub(self.shared_len()).saturating_mul(kv_dim).min(k.len());
                k_layers.push(k[..want].to_vec());
                v_layers.push(v[..want].to_vec());
            }
        }
        Self {
            pages: self.pages.iter().take_while(|p| p.start < capped).cloned().map(|mut p| {
                p.end = p.end.min(capped);
                p
            }).collect(),
            k_layers,
            v_layers,
            kv_dims: self.kv_dims.clone(),
            seq_len: capped,
        }
    }

    pub fn truncate(&mut self, keep_seq_len: usize) {
        let capped = keep_seq_len.min(self.seq_len);
        self.seq_len = capped;
        self.pages.retain(|p| p.start < capped);
        if let Some(p) = self.pages.last_mut() { p.end = p.end.min(capped); }
        let local = capped - self.shared_len();
        for ((k, v), &kv_dim) in self
            .k_layers
            .iter_mut()
            .zip(self.v_layers.iter_mut())
            .zip(self.kv_dims.iter())
        {
            if !k.is_empty() {
                let want = local.saturating_mul(kv_dim);
                if want < k.len() {
                    k.truncate(want);
                    v.truncate(want);
                }
            }
        }
    }
}

enum BatchLogitMode {
    None,
    LastOnly,
    AllTokens,
}

struct KvForwardSnapshot {
    seq_len: usize,
    k_lens: Vec<usize>,
    v_lens: Vec<usize>,
}

fn capture_kv_snapshot(kv: &KvCache) -> KvForwardSnapshot {
    KvForwardSnapshot {
        seq_len: kv.seq_len,
        k_lens: kv.k_layers.iter().map(Vec::len).collect(),
        v_lens: kv.v_layers.iter().map(Vec::len).collect(),
    }
}

fn restore_kv_snapshot(kv: &mut KvCache, snap: &KvForwardSnapshot) {
    kv.seq_len = snap.seq_len;
    for (k, &len) in kv.k_layers.iter_mut().zip(snap.k_lens.iter()) {
        k.truncate(len);
    }
    for (v, &len) in kv.v_layers.iter_mut().zip(snap.v_lens.iter()) {
        v.truncate(len);
    }
}

pub enum SharedDenseSpine {
    Liquid(DenseLiquidBundle),
    SafeTensors,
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
        return count.min(available).clamp(1, 64);
    }
    available.clamp(1, 12)
}
#[test]
fn turbo_physical() {
    let siblings = |cpu| Some(format!("{},{}", cpu % 8, cpu % 8 + 8));
    assert_eq!(physical_count("0-15", siblings), Some(8));
    assert_eq!(physical_count("2-4,10,15", siblings), Some(4));
    assert_eq!(physical_count("0-15", |_| None), None);
    assert_eq!(physical_count("5-2", siblings), None);
}

pub const MAX_PREFIX_CACHE_TOKENS: usize = 4096;

type PackRow = std::sync::Arc<[(usize, usize, FileStatFingerprint)]>;

struct PrefixKvCacheEntry {
    moe_epoch: u64,
    tokens: Vec<u32>,
    token_pack_deps: Vec<PackRow>,
    kv: KvCache,
}

fn prefix_lock_error() -> InferError {
    InferError::policy("prefix_kv_lock_poisoned", "prefix KV cache lock poisoned")
}

struct PendingPrefix {
    entry: PrefixKvCacheEntry,
    prompt_len: usize,
    parent: Option<Vec<u32>>,
}

// Charge the actual allocation once, including any hidden suffix of a
// partially reused page. Preserve the newest branch first. Shortening an
// older entry must shorten its dependencies and visible KV in lockstep.
fn bound_prefix_pages(entries: &mut Vec<PrefixKvCacheEntry>) {
    let mut remaining = MAX_PREFIX_CACHE_TOKENS;
    let mut seen = std::collections::HashSet::new();
    // Oldest first. A successful fork promotes its parent before insertion.
    entries.drain(..entries.len().saturating_sub(4));
    for entry in entries.iter_mut().rev() {
        let mut keep = 0;
        for page in &entry.kv.pages {
            let id = std::sync::Arc::as_ptr(&page.data);
            if !seen.contains(&id) {
                if page.data.positions > remaining {
                    break;
                }
                remaining -= page.data.positions;
                seen.insert(id);
            }
            keep = page.end;
        }
        if keep < entry.tokens.len() {
            entry.kv.truncate(keep);
            entry.tokens.truncate(keep);
            entry.token_pack_deps.truncate(keep);
        }
    }
    entries.retain(|e| !e.tokens.is_empty());
}

#[test]
fn prefix_storage_budget() {
    fn build(n: usize) -> PrefixKvCacheEntry {
        PrefixKvCacheEntry {
            moe_epoch: 0,
            tokens: vec![0; n],
            token_pack_deps: vec![PackRow::from([]); n],
            kv: KvCache {
                pages: Vec::new(), k_layers: vec![vec![1.; n]], v_layers: vec![vec![2.; n]],
                kv_dims: vec![1], seq_len: n,
            }.freeze(n),
        }
    }
    let mut entries = vec![build(2300), build(2111)];
    bound_prefix_pages(&mut entries);
    assert_eq!(entries[0].tokens.len(), 1984);
    assert_eq!(entries[0].token_pack_deps.len(), 1984);
    assert_eq!(entries[0].kv.seq_len, 1984);
    assert_eq!(entries[1].kv.seq_len, 2111);
    let mut entries = vec![build(4096)];
    let mut fork = build(0);
    fork.kv = entries[0].kv.clone_prefix(1);
    fork.tokens.push(0);
    fork.token_pack_deps.push(PackRow::from([]));
    entries.push(fork);
    entries.push(build(4000));
    bound_prefix_pages(&mut entries);
    // A one-position view still pins its full 64-position allocation.
    // The older branch may retain that same page but cannot fit another.
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].tokens.len(), 64);
    assert_eq!(entries[1].tokens.len(), 1);
    assert_eq!(entries[2].tokens.len(), 4000);
    entries.push(build(4096));
    bound_prefix_pages(&mut entries);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].tokens.len(), 4096);
}

/// Per request: no locks across worker dispatches, no scratch shared between clients.
#[derive(Default)]
struct Decode {
    exit: Option<(usize, f32)>,
    approximate: bool,
    a: crate::safetensors::Activation,
    x: Vec<f32>,
    ple: Vec<f32>,
    ple_proj: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    scores: Vec<f32>,
    proj: Vec<f32>,
    norm: Vec<f32>,
    mlp: crate::liquid::MlpBuffers,
    shared: Vec<f32>,
    moe: Vec<f32>,
    route: RouterScratch,
    sampler: SamplingBuffers,
    prev: Vec<usize>,
    curr: Vec<usize>,
}
#[derive(Default)]
struct RouterScratch {
    input: Vec<f32>,
    logits: Vec<f32>,
    ranked: Vec<(usize, f32)>,
}
fn normalize(row: &mut [f32], weight: Option<&[f32]>, eps: f32) {
    let ms = row.iter().map(|&v| v * v).sum::<f32>() / (row.len() as f32);
    let inv = (ms + eps).sqrt().recip();
    match weight {
        Some(w) => {
            assert_eq!(row.len(), w.len());
            for (v, &s) in row.iter_mut().zip(w) {
                *v = *v * inv * s;
            }
        }
        None => {
            for v in row {
                *v *= inv;
            }
        }
    }
}
fn norm_copy(out: &mut Vec<f32>, x: &[f32], w: &[f32], eps: f32) {
    out.clear();
    out.extend_from_slice(x);
    normalize(out, Some(w), eps);
}

/// Hard weight-payload ceiling for a target position, including exact fallback.
pub const MAX_ACTIVE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const MAX_ATTENTION_MACS: u128 = 1 << 35;
pub type DraftHook = std::sync::Arc<dyn Fn(&[u32], usize) -> Vec<u32> + Send + Sync>;
struct ShortlistMode {
    active: u64,
    exact_head: bool,
    draft_k: usize,
    hook: Option<DraftHook>,
}
fn active_budget() -> InferError {
    InferError::policy("active_budget", "active weight budget exceeded")
}
pub struct Gemma4MoeEngine {
    neurons: Option<Box<neuron_fastpath::State>>,
    visual_config: JsonValue,
    shortlist:Option<ShortlistMode>,
    pub config: Gemma4MoeConfig,
    pub safetensors: SafeTensorsStore,
    layer_names: Vec<BTreeMap<String, String>>,
    pub shared_dense: SharedDenseSpine,
    pub moe: MoeBundle,
    #[cfg(unix)]
    mesh: Option<mesh::Mesh>,
    pub threads: usize,
    pub worker_pool: WorkerPool,
    snapshot: Option<Snapshot>,
    hf_root: std::path::PathBuf,
    dense_root: Option<std::path::PathBuf>,
    prefix_kv_cache: Mutex<Vec<PrefixKvCacheEntry>>,
    daemon_trace: Option<Mutex<RoutingCounts>>,
    local_neuron_calls: AtomicUsize,
    aborted_disconnects: AtomicUsize,
    prefill_disconnect_aborts: AtomicUsize,
    prefetch_budget_bytes: usize,
    planner_prefetch: Mutex<PrefetchStats>,
    prefill_chunks_started: AtomicUsize,
    decode_steps_started: AtomicUsize,
    sse_disconnect_aborts: AtomicUsize,
    sse_tokens_streamed: AtomicUsize,
}

impl Gemma4MoeEngine {
    pub fn load(hf_dir: &Path, moe_bundle_dir: &Path, dense_liquid_dir: Option<&Path>) -> Result<Self> {
        Self::load_with_options(hf_dir, moe_bundle_dir, dense_liquid_dir, default_threads(), 0)
    }

    pub fn load_with_threads(
        hf_dir: &Path,
        moe_bundle_dir: &Path,
        dense_liquid_dir: Option<&Path>,
        threads: usize,
    ) -> Result<Self> {
        Self::load_with_options(hf_dir, moe_bundle_dir, dense_liquid_dir, threads, 0)
    }

    pub fn load_with_options(
        hf_dir: &Path,
        moe_bundle_dir: &Path,
        dense_liquid_dir: Option<&Path>,
        threads: usize,
        expert_cache_mb: usize,
    ) -> Result<Self> {
        Self::load_with_prefetch_options(
            hf_dir,
            moe_bundle_dir,
            dense_liquid_dir,
            threads,
            expert_cache_mb,
            0,
        )
    }

    pub fn load_with_prefetch_options(
        hf_dir: &Path,
        moe_bundle_dir: &Path,
        dense_liquid_dir: Option<&Path>,
        threads: usize,
        expert_cache_mb: usize,
        expert_prefetch_k: usize,
    ) -> Result<Self> {
        Self::load_with_dense_cache(
            hf_dir,
            moe_bundle_dir,
            dense_liquid_dir,
            threads,
            expert_cache_mb,
            expert_prefetch_k,
            None,
        )
    }

    pub fn load_with_dense_cache(
        hf_dir: &Path,
        moe_bundle_dir: &Path,
        dense_liquid_dir: Option<&Path>,
        threads: usize,
        expert_cache_mb: usize,
        expert_prefetch_k: usize,
        dense_cache: Option<&Path>,
    ) -> Result<Self> {
        if threads == 0 {
            return Err(InferError::usage(
                "invalid_threads",
                "--threads must be >= 1",
            ));
        }
        if expert_cache_mb.checked_mul(1024 * 1024).is_none() {
            return Err(InferError::usage(
                "invalid_expert_cache_mb",
                format!("--expert-cache-mb {expert_cache_mb} overflows byte budget"),
            ));
        }
        if expert_prefetch_k > crate::liquid::MAX_EXPERT_PREFETCH_K {
            return Err(InferError::usage(
                "invalid_expert_prefetch_k",
                format!(
                    "--expert-prefetch-k {expert_prefetch_k} exceeds bound {}",
                    crate::liquid::MAX_EXPERT_PREFETCH_K
                ),
            ));
        }
        let config = Gemma4MoeConfig::from_hf_dir(hf_dir)?;
        let mut safetensors = SafeTensorsStore::open_hf_dir(hf_dir)?;
        let shared_dense = match dense_liquid_dir {
            Some(dir) => {
                let inters: Vec<usize> = (0..config.num_hidden_layers)
                    .map(|l| config.layer_intermediate_size(l))
                    .collect();
                SharedDenseSpine::Liquid(DenseLiquidBundle::open_verified(
                    dir,
                    config.num_hidden_layers,
                    config.hidden_size,
                    &inters,
                )?)
            }
            None => SharedDenseSpine::SafeTensors,
        };
        let moe = MoeBundle::open_verified_with_options(
            moe_bundle_dir,
            config.num_hidden_layers,
            config.num_experts,
            config.hidden_size,
            config.moe_intermediate_size,
            expert_cache_mb,
            expert_prefetch_k,
        )?;
        let clamped_threads = threads.clamp(1, 64);
        safetensors.prepare_vectors()?;
        safetensors.prepare_dense(dense_cache, clamped_threads, config.tie_word_embeddings)?;
        let worker_pool = WorkerPool::new(clamped_threads);
        Ok(Self {
            shortlist:None,
            layer_names: safetensors.layer_names(config.num_hidden_layers),
            #[cfg(unix)]
            mesh: mesh::Mesh::configured(kind(&config), &moe.sums, config.num_hidden_layers, config.num_experts),
            config,
            safetensors,
            shared_dense,
            moe,
            threads: clamped_threads,
            worker_pool,
            visual_config: strict_json_parse(std::str::from_utf8(
                &read_regular_nofollow_capped(&hf_dir.join("config.json"), 4 * 1024 * 1024)?
            ).map_err(|_| InferError::new("config_utf8", "invalid config"))?)?,
            snapshot: None,
            hf_root: hf_dir.to_owned(),
            dense_root: dense_liquid_dir.map(Path::to_owned),
            prefix_kv_cache: Mutex::new(Vec::new()),
            daemon_trace: None,
            local_neuron_calls: AtomicUsize::new(0),
            aborted_disconnects: AtomicUsize::new(0),
            prefill_disconnect_aborts: AtomicUsize::new(0),
            prefetch_budget_bytes: DEFAULT_PREFETCH_BUDGET_BYTES,
            planner_prefetch: Mutex::default(),
            neurons: None,
            prefill_chunks_started: AtomicUsize::new(0),
            decode_steps_started: AtomicUsize::new(0),
            sse_disconnect_aborts: AtomicUsize::new(0),
            sse_tokens_streamed: AtomicUsize::new(0),
        })
    }

    /// Pack dense projections without a draft model or a vocabulary index.
    pub fn with_q4_full(mut self) -> Result<Self> {
        if self.safetensors.q4_full || self.shortlist.is_some() || self.snapshot.is_some() {
            return Err(InferError::usage("q4_options", "choose one mode before snapshots"));
        }
        let spine = match &self.shared_dense {
            SharedDenseSpine::Liquid(b) => Some(b),
            _ => None,
        };
        self.safetensors.compile_full(&self.config, spine)?;
        self.shared_dense = SharedDenseSpine::SafeTensors;
        self.layer_names = self.safetensors.layer_names(self.config.num_hidden_layers);
        self.clear_prefix_kv_cache();
        Ok(self)
    }

    /// Consume the unserved engine so a failed compile can never leave a
    /// partially switched model in use. A snapshot belongs to one numerical mode.
    pub fn with_packed_shortlist(
        mut self,
        draft_k: usize,
        exact_head: bool,
        budget: u64,
    ) -> Result<Self> {
        if self.shortlist.is_some()
            || self.safetensors.q4_full
            || self.snapshot.is_some()
            || self.neurons.is_some()
            || !(draft_k == 0 || (4..=8).contains(&draft_k))
        {
            return Err(InferError::usage(
                "shortlist_options",
                "enable once before snapshots, draft length 0 or 4..8",
            ));
        }
        let cfg = &self.config;
        let spine = match &self.shared_dense {
            SharedDenseSpine::Liquid(b) => Some(b),
            _ => None,
        };
        // Charge the largest eligible packs per layer, including optional prefetch.
        let experts = self
            .moe
            .expert_budget(cfg.top_k_experts + self.moe.expert_prefetch_k())?;
        let dense = self.safetensors.compile_blocks(cfg, spine, exact_head)?;
        let active = dense.checked_add(experts).ok_or_else(active_budget)?;
        if active > budget.min(MAX_ACTIVE_BYTES) {
            return Err(active_budget());
        }
        self.shared_dense = SharedDenseSpine::SafeTensors;
        self.layer_names = self.safetensors.layer_names(cfg.num_hidden_layers);
        self.clear_prefix_kv_cache();
        self.shortlist = Some(ShortlistMode {
            active,
            exact_head,
            draft_k,
            hook: None,
        });
        Ok(self)
    }
    /// Call after any snapshot binding. CLI and daemon release the source
    /// maps before the first request. The compiled paths never need them.
    pub fn detach_shortlist_sources(&mut self) {
        self.safetensors.release_source_maps();
    }
    pub fn shortlist_sources_detached(&self) -> bool {
        self.safetensors.detached()
    }

    /// The hook proposes IDs only. They are never emitted before verification.
    pub fn set_draft_hook(&mut self, hook: DraftHook) -> Result<()> {
        self.shortlist.as_mut().ok_or_else(active_budget)?.hook = Some(hook);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn shortlist_decode<F: FnMut(u32) -> Result<bool>>(
        &self,
        mode: &ShortlistMode,
        prompt: &[u32],
        max: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        kv: &mut KvCache,
        kv_ids: &mut Vec<u32>,
        deps: &mut Vec<PackRow>,
        tel: &mut MoeRunTelemetry,
        initial: Vec<f32>,
        external: Option<(&MemoryTrieDrafter, usize)>,
        client: &Client<'_>,
        emit: &mut F,
    ) -> Result<Vec<u32>> {
        tel.active_bytes_per_token = mode.active;
        if max == 0 {
            return Ok(Vec::new());
        }
        let mut rng = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        let mut scratch = Decode::default();
        let mut head = crate::safetensors::HeadScratch::default();
        let mut single = vec![initial];
        self.safetensors.scores(&single, &mut head)?;
        tel.head_rows = head.scores[0].len();
        let mut values = Vec::new();
        let mut sampling = SamplingBuffers::default();
        let mut pick =
            |scores: &[(u32, f32)]| -> Result<u32> {
                values.clear();
                values.extend(scores.iter().map(
                    |&(_, v)| match self.config.final_logit_softcapping {
                        Some(c) if c > 0. => (v / c).tanh() * c,
                        _ => v,
                    },
                ));
                let idx = sample_into(&values, temperature, top_p, &mut rng, &mut sampling)?;
                Ok(scores[idx as usize].0)
            };
        let mut generated = Vec::with_capacity(max.min(4096));
        client.check(self)?;
        let mut anchor = pick(&head.scores[0])?;
        generated.push(anchor);
        if !emit(anchor)? || max == 1 || self.config.eos_token_ids.contains(&anchor) {
            return Ok(generated);
        }
        let k = external.map_or(mode.draft_k, |(_, k)| k.min(8));
        let mut trie = MemoryTrieDrafter::new(5)?;
        let mut ctx = prompt[prompt.len().saturating_sub(2048)..].to_vec();
        let local = k > 0 && external.is_none() && mode.hook.is_none();
        if local {
            trie.ingest_span(&ctx);
        }
        let mut seen = 0;
        let mut input = Vec::with_capacity(9);
        let mut rows = Vec::with_capacity(9);
        loop {
            for &id in &generated[seen..] {
                ctx.push(id);
                if local {
                    trie.observe(&ctx);
                }
            }
            seen = generated.len();
            let cap = k.min(max - generated.len() - 1);
            input.clear();
            input.push(anchor);
            if cap > 0 {
                let draft = match (external, &mode.hook) {
                    (Some((t, _)), _) => t.propose_draft(&ctx[ctx.len().saturating_sub(32)..], cap),
                    (_, Some(hook)) => hook(&ctx, cap),
                    _ => trie.propose_draft(&ctx[ctx.len().saturating_sub(5)..], cap),
                };
                for id in draft.into_iter().take(cap) {
                    if id as usize >= self.config.vocab_size {
                        break;
                    }
                    input.push(id);
                    if self.config.eos_token_ids.contains(&id) {
                        break;
                    }
                }
            }
            client.check(self)?;
            self.decode_steps_started.fetch_add(1, AtomicOrdering::Relaxed);
            let pos = kv.seq_len;
            self.validate_kv_for_forward(kv, pos, input.len())?;
            rows.clear();
            tel.decode_positions += input.len();
            let dep_start = tel.selected_pack_fingerprints.len();
            if input.len() == 1 {
                self.forward_token_inner(
                    anchor,
                    pos,
                    kv,
                    true,
                    tel,
                    &mut scratch,
                    &mut single[0],
                    true,
                    Some(client),
                )?;
                self.safetensors.scores(&single, &mut head)?;
            } else {
                tel.verification_batches += 1;
                tel.trie_drafted_tokens += input.len() - 1;
                let states = self.forward_prefill_batch_inner(
                    &input,
                    pos,
                    kv,
                    BatchLogitMode::AllTokens,
                    tel,
                    Some(&mut rows),
                    true,
                    Some(client),
                    None,
                )?;
                self.safetensors.scores(&states, &mut head)?;
            }
            let mut used = 0;
            let mut stop = false;
            for (i, scores) in head.scores.iter().take(input.len()).enumerate() {
                // A verifier batch can emit several tokens without another forward pass.
                client.check(self)?;
                let id = pick(scores)?;
                used += 1;
                let matched = input.get(i + 1) == Some(&id);
                tel.trie_accepted_tokens += usize::from(matched);
                generated.push(id);
                stop =
                    !emit(id)? || self.config.eos_token_ids.contains(&id) || generated.len() == max;
                anchor = id;
                if stop || !matched {
                    break;
                }
            }
            // Each scored position commits its INPUT. The mismatch or bonus
            // output remains the next unprocessed anchor. Discard its draft tail.
            if used < input.len() {
                kv.truncate(pos + used);
                tel.rolled_back_positions += input.len() - used;
            }
            if kv.seq_len != pos + used {
                return Err(InferError::policy("shortlist_kv", "invalid verifier cursor"));
            }
            let retain = used.min(MAX_PREFIX_CACHE_TOKENS - kv_ids.len());
            kv_ids.extend_from_slice(&input[..retain]);
            if retain != 0 && input.len() == 1 {
                deps.push(PackRow::from(&tel.selected_pack_fingerprints[dep_start..]));
            } else {
                deps.extend(rows.drain(..retain).map(PackRow::from));
            }
            if stop {
                break;
            }
        }
        Ok(generated)
    }

    pub fn sse_disconnect_aborts(&self) -> usize {
        self.sse_disconnect_aborts.load(AtomicOrdering::Relaxed)
    }

    pub fn sse_tokens_streamed(&self) -> usize {
        self.sse_tokens_streamed.load(AtomicOrdering::Relaxed)
    }

    fn resolve_layer_tensor(&self, layer_idx: usize, suffix: &str) -> Result<&str> {
        if let Some(name) = self.layer_names[layer_idx].get(suffix) {
            return Ok(name);
        }
        let a = format!("model.language_model.layers.{layer_idx}.{suffix}");
        let b = format!("model.layers.{layer_idx}.{suffix}");
        self.safetensors.resolve_name(&[&a, &b])
    }

    fn read_checked_norm(&self, name: &str, expected_len: usize) -> Result<std::sync::Arc<[f32]>> {
        let w = self.safetensors.vector(name)?;
        if w.len() != expected_len {
            return Err(InferError::new(
                "norm_shape_mismatch",
                format!("{name}: len {} != {expected_len}", w.len()),
            ));
        }
        Ok(w)
    }

    fn run_shared_dense_mlp_batch(&self, layer_idx: usize, mlp_ins: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        if mlp_ins.is_empty() {
            return Ok(Vec::new());
        }
        if mlp_ins.len() == 1 {
            return Ok(vec![self.run_shared_dense_mlp(layer_idx, mlp_ins[0])?]);
        }
        let inter = self.config.layer_intermediate_size(layer_idx);
        match self.shared_dense {
            SharedDenseSpine::Liquid(ref bundle) => bundle.forward_layer_batch_with_pool(
                layer_idx,
                mlp_ins,
                self.config.hidden_activation,
                Some(&self.worker_pool),
                self.threads,
            ),
            SharedDenseSpine::SafeTensors => {
                let g_name = self.resolve_layer_tensor(layer_idx, "mlp.gate_proj.weight")?;
                let u_name = self.resolve_layer_tensor(layer_idx, "mlp.up_proj.weight")?;
                let d_name = self.resolve_layer_tensor(layer_idx, "mlp.down_proj.weight")?;
                let mut gs = self.safetensors.matvec_checked_batch_f32_with_pool(
                    g_name,
                    mlp_ins,
                    inter,
                    self.config.hidden_size,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                let us = self.safetensors.matvec_checked_batch_f32_with_pool(
                    u_name,
                    mlp_ins,
                    inter,
                    self.config.hidden_size,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                for (g, u) in gs.iter_mut().zip(us.iter()) {
                    for i in 0..inter {
                        g[i] = activate_scalar(self.config.hidden_activation, g[i]) * u[i];
                    }
                }
                let g_refs: Vec<&[f32]> = gs.iter().map(|v| v.as_slice()).collect();
                self.safetensors.matvec_checked_batch_f32_with_pool(
                    d_name,
                    &g_refs,
                    self.config.hidden_size,
                    inter,
                    Some(&self.worker_pool),
                    self.threads,
                )
            }
        }
    }

    fn run_shared_dense_mlp(&self, layer_idx: usize, mlp_in: &[f32]) -> Result<Vec<f32>> {
        let inter = self.config.layer_intermediate_size(layer_idx);
        match self.shared_dense {
            SharedDenseSpine::Liquid(ref bundle) => bundle.forward_layer_with_pool(
                layer_idx,
                mlp_in,
                self.config.hidden_activation,
                Some(&self.worker_pool),
                self.threads,
            ),
            SharedDenseSpine::SafeTensors => {
                let g_name = self.resolve_layer_tensor(layer_idx, "mlp.gate_proj.weight")?;
                let u_name = self.resolve_layer_tensor(layer_idx, "mlp.up_proj.weight")?;
                let d_name = self.resolve_layer_tensor(layer_idx, "mlp.down_proj.weight")?;
                let mut g = self.safetensors.matvec_checked_f32_with_pool(
                    g_name,
                    mlp_in,
                    inter,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                let u = self.safetensors.matvec_checked_f32_with_pool(
                    u_name,
                    mlp_in,
                    inter,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                for i in 0..inter {
                    g[i] = activate_scalar(self.config.hidden_activation, g[i]) * u[i];
                }
                self.safetensors.matvec_checked_f32_with_pool(
                    d_name,
                    &g,
                    self.config.hidden_size,
                    Some(&self.worker_pool),
                    self.threads,
                )
            }
        }
    }

    fn route_topk_for_layer(&self, layer_idx: usize, x: &[f32]) -> Result<Vec<(usize, f32)>> {
        let mut r = RouterScratch::default();
        self.route_into(layer_idx, x, &mut r, &mut Default::default())?;
        Ok(r.ranked)
    }
    fn route_into(
        &self,
        layer_idx: usize,
        x: &[f32],
        r: &mut RouterScratch,
        a: &mut crate::safetensors::Activation,
    ) -> Result<()> {
        let h_dim = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let r_in = &mut r.input;
        r_in.clear();
        r_in.extend_from_slice(x);
        normalize(r_in, None, eps);
        let r_scale_name = self.resolve_layer_tensor(layer_idx, "router.scale")?;
        let r_scale = self.read_checked_norm(r_scale_name, h_dim)?;
        let scalar_root = (h_dim as f32).sqrt().recip();
        for i in 0..h_dim {
            r_in[i] = r_in[i] * r_scale[i] * scalar_root;
        }
        let proj_name = self.resolve_layer_tensor(layer_idx, "router.proj.weight")?;
        self.safetensors.project_into(
            proj_name,
            r_in,
            self.config.num_experts,
            Some(&self.worker_pool),
            self.threads,
            a,
            &mut r.logits,
        )?;
        softmax_inplace(&mut r.logits);
        let pe_scale_name = self.resolve_layer_tensor(layer_idx, "router.per_expert_scale")?;
        let pe_scale = self.read_checked_norm(pe_scale_name, self.config.num_experts)?;

        let ranked = &mut r.ranked;
        ranked.clear();
        ranked.extend(r.logits.iter().copied().enumerate());
        ranked.sort_unstable_by(|a, b| match b.1.total_cmp(&a.1) {
            Ordering::Equal => a.0.cmp(&b.0),
            ord => ord,
        });
        ranked.truncate(self.config.top_k_experts);

        let w_sum: f32 = ranked.iter().map(|(_, p)| *p).sum();
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(InferError::new(
                "router_zero_prob_sum",
                "router top-k probability sum <= 0",
            ));
        }
        for (eid, w) in ranked.iter_mut() {
            *w = (*w / w_sum) * pe_scale[*eid];
        }
        Ok(())
    }

    fn compute_ple_for_token(&self, token_id: u32, scaled_embed: &[f32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.ple_into(
            token_id,
            scaled_embed,
            &mut out,
            &mut Vec::new(),
            &mut Default::default(),
        )?;
        Ok(out)
    }
    fn ple_into(
        &self,
        token_id: u32,
        scaled_embed: &[f32],
        ple_tok: &mut Vec<f32>,
        proj: &mut Vec<f32>,
        a: &mut crate::safetensors::Activation,
    ) -> Result<()> {
        let ple_dim = self.config.hidden_size_per_layer_input;
        let total_ple = self.config.num_hidden_layers * ple_dim;
        let ple_emb_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens_per_layer.weight",
            "model.embed_tokens_per_layer.weight",
        ])?;
        if (token_id as usize) >= self.config.vocab_size_per_layer_input {
            return Err(InferError::new(
                "ple_token_oob",
                "token_id >= vocab_size_per_layer_input",
            ));
        }
        self.safetensors
            .read_row_into(ple_emb_name, token_id as usize, ple_tok)?;
        if ple_tok.len() != total_ple {
            return Err(InferError::new("ple_emb_dim", "PLE embedding dim mismatch"));
        }
        let ple_tok_scale = (ple_dim as f32).sqrt();
        for v in ple_tok.iter_mut() {
            *v *= ple_tok_scale;
        }
        let proj_name = self.safetensors.resolve_name(&[
            "model.language_model.per_layer_model_projection.weight",
            "model.per_layer_model_projection.weight",
        ])?;
        self.safetensors.project_into(
            proj_name,
            scaled_embed,
            total_ple,
            Some(&self.worker_pool),
            self.threads,
            a,
            proj,
        )?;
        let proj_scale = (self.config.hidden_size as f32).sqrt().recip();
        for v in proj.iter_mut() {
            *v *= proj_scale;
        }
        let norm_name = self.safetensors.resolve_name(&[
            "model.language_model.per_layer_projection_norm.weight",
            "model.per_layer_projection_norm.weight",
        ])?;
        let norm_w = self.read_checked_norm(norm_name, ple_dim)?;
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for l in 0..self.config.num_hidden_layers {
            let s = l * ple_dim;
            let normed = &mut proj[s..s + ple_dim];
            normalize(normed, Some(&norm_w), self.config.rms_norm_eps);
            for d in 0..ple_dim {
                ple_tok[s + d] = (normed[d] + ple_tok[s + d]) * inv_sqrt_2;
            }
        }
        Ok(())
    }

    fn compute_ple_for_batch(&self, tokens: &[u32], scaled_embeds: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let ple_dim = self.config.hidden_size_per_layer_input;
        let total_ple = self.config.num_hidden_layers * ple_dim;
        let ple_emb_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens_per_layer.weight",
            "model.embed_tokens_per_layer.weight",
        ])?;
        let ple_tok_scale = (ple_dim as f32).sqrt();
        let mut ple_toks = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            if (tok as usize) >= self.config.vocab_size_per_layer_input {
                return Err(InferError::new("ple_token_oob", "token_id >= vocab_size_per_layer_input"));
            }
            let mut ple_tok = self.safetensors.read_row_f32(ple_emb_name, tok as usize)?;
            if ple_tok.len() != total_ple {
                return Err(InferError::new("ple_emb_dim", "PLE embedding dim mismatch"));
            }
            for v in &mut ple_tok {
                *v *= ple_tok_scale;
            }
            ple_toks.push(ple_tok);
        }
        let proj_name = self.safetensors.resolve_name(&[
            "model.language_model.per_layer_model_projection.weight",
            "model.per_layer_model_projection.weight",
        ])?;
        let emb_refs: Vec<&[f32]> = scaled_embeds.iter().map(|v| v.as_slice()).collect();
        let mut projs = self.safetensors.matvec_checked_batch_f32_with_pool(
            proj_name,
            &emb_refs,
            total_ple,
            self.config.hidden_size,
            Some(&self.worker_pool),
            self.threads,
        )?;
        let proj_scale = (self.config.hidden_size as f32).sqrt().recip();
        let norm_name = self.safetensors.resolve_name(&[
            "model.language_model.per_layer_projection_norm.weight",
            "model.per_layer_projection_norm.weight",
        ])?;
        let norm_w = self.read_checked_norm(norm_name, ple_dim)?;
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        for (ti, proj) in projs.iter_mut().enumerate() {
            for v in proj.iter_mut() {
                *v *= proj_scale;
            }
            let ple_tok = &mut ple_toks[ti];
            for l in 0..self.config.num_hidden_layers {
                let s = l * ple_dim;
                let normed = rms_norm(&proj[s..s + ple_dim], &norm_w, self.config.rms_norm_eps)?;
                for d in 0..ple_dim {
                    ple_tok[s + d] = (normed[d] + ple_tok[s + d]) * inv_sqrt_2;
                }
            }
        }
        Ok(ple_toks)
    }

    fn validate_kv_for_forward(
        &self,
        kv: &KvCache,
        start_pos: usize,
        n_tokens: usize,
    ) -> Result<()> {
        let nhl = self.config.num_hidden_layers;
        if kv.k_layers.len() != nhl || kv.v_layers.len() != nhl || kv.kv_dims.len() != nhl {
            return Err(InferError::new(
                "kv_cache_layers",
                format!(
                    "KvCache layer count mismatch: k={} v={} dims={} != {}",
                    kv.k_layers.len(),
                    kv.v_layers.len(),
                    kv.kv_dims.len(),
                    nhl
                ),
            ));
        }
        if start_pos != kv.seq_len {
            return Err(InferError::new(
                "kv_start_pos_mismatch",
                format!("start_pos {start_pos} != kv.seq_len {}", kv.seq_len),
            ));
        }
        let end_pos = start_pos
            .checked_add(n_tokens)
            .ok_or_else(|| InferError::new("kv_pos_overflow", "start_pos + n_tokens overflow"))?;
        if self.shortlist.is_some() {
            // The weight ceiling alone cannot bound causal QK and AV work.
            let dims: u128 = self
                .config
                .per_layer_head_dim
                .iter()
                .map(|&v| v as u128)
                .sum();
            let ops = dims
                .saturating_mul(self.config.num_attention_heads as u128)
                .saturating_mul(end_pos as u128)
                .saturating_mul(2);
            if ops > MAX_ATTENTION_MACS {
                return Err(InferError::policy(
                    "attention_budget",
                    "attention work limit exceeded",
                ));
            }
        }
        let first_kv_shared = nhl.saturating_sub(self.config.num_kv_shared_layers);
        for l in 0..nhl {
            let want_kv_dim = self.config.layer_kv_heads(l) * self.config.layer_head_dim(l);
            if kv.kv_dims[l] != want_kv_dim {
                return Err(InferError::new(
                    "kv_cache_dim",
                    format!(
                        "KvCache layer {l} kv_dim {} != expected {want_kv_dim}",
                        kv.kv_dims[l]
                    ),
                ));
            }
            let is_kv_shared = self.config.num_kv_shared_layers > 0 && l >= first_kv_shared;
            if is_kv_shared {
                if !kv.k_layers[l].is_empty() || !kv.v_layers[l].is_empty() {
                    return Err(InferError::new(
                        "kv_cache_len",
                        format!(
                            "kv-shared layer {l} must have empty buffers (k={}, v={})",
                            kv.k_layers[l].len(),
                            kv.v_layers[l].len()
                        ),
                    ));
                }
            } else {
                let expected_len = start_pos
                    .checked_sub(kv.shared_len())
                    .and_then(|n| n.checked_mul(want_kv_dim))
                    .ok_or_else(|| {
                        InferError::new("kv_cache_overflow", "start_pos * kv_dim overflow")
                    })?;
                let _ = end_pos.checked_mul(want_kv_dim).ok_or_else(|| {
                    InferError::new("kv_cache_overflow", "end_pos * kv_dim overflow")
                })?;
                if kv.k_layers[l].len() != expected_len || kv.v_layers[l].len() != expected_len {
                    return Err(InferError::new(
                        "kv_cache_len",
                        format!(
                            "KvCache layer {l} buffer len k={} v={} != expected {expected_len}",
                            kv.k_layers[l].len(),
                            kv.v_layers[l].len()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Processes multiple prompt prefill tokens in a single batched pass, grouping tokens by
    /// `(layer, expert)` so each expert pack is loaded & computed ONCE across matching batch tokens
    /// while preserving strict causal attention semantics and `KvCache` parity.
    pub fn forward_prefill_batch_with_telemetry(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        compute_logits_last: bool,
        telemetry: &mut MoeRunTelemetry,
        mut per_tok_deps_out: Option<&mut Vec<PackDepList>>,
    ) -> Result<Vec<f32>> {
        self.validate_kv_for_forward(kv, start_pos, tokens.len())?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let snap = capture_kv_snapshot(kv);
        let deps_len = per_tok_deps_out.as_ref().map_or(0, |d| d.len());
        let res = self.forward_prefill_batch_inner(
            tokens,
            start_pos,
            kv,
            if compute_logits_last {
                BatchLogitMode::LastOnly
            } else {
                BatchLogitMode::None
            },
            telemetry,
            per_tok_deps_out.as_deref_mut(),
            false,
            None,
            None,
        );
        if res.is_err() {
            restore_kv_snapshot(kv, &snap);
            if let Some(deps) = per_tok_deps_out {
                deps.truncate(deps_len);
            }
        }
        res.map(|mut v| v.pop().unwrap_or_default())
    }

    /// Batched forward prefill returning logits for EVERY token in `tokens` (`len == tokens.len()`),
    /// bit-identical to sequential token-by-token evaluation and rolled back atomically on error.
    pub fn forward_prefill_batch_all_logits_with_telemetry(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        telemetry: &mut MoeRunTelemetry,
        mut per_tok_deps_out: Option<&mut Vec<PackDepList>>,
    ) -> Result<Vec<Vec<f32>>> {
        self.validate_kv_for_forward(kv, start_pos, tokens.len())?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let snap = capture_kv_snapshot(kv);
        let deps_len = per_tok_deps_out.as_ref().map_or(0, |d| d.len());
        let res = self.forward_prefill_batch_inner(
            tokens,
            start_pos,
            kv,
            BatchLogitMode::AllTokens,
            telemetry,
            per_tok_deps_out.as_deref_mut(),
            false,
            None,
            None,
        );
        if res.is_err() {
            restore_kv_snapshot(kv, &snap);
            if let Some(deps) = per_tok_deps_out {
                deps.truncate(deps_len);
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prefill_batch_inner(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        logit_mode: BatchLogitMode,

        telemetry: &mut MoeRunTelemetry,
        mut per_tok_deps_out: Option<&mut Vec<PackDepList>>,
        states_only: bool,
        client: Option<&Client<'_>>,
        image: Option<&vision::Image>,
    ) -> Result<Vec<Vec<f32>>> {
        const PREFILL_BATCH_CHUNK: usize = 32;
        if tokens.len() > PREFILL_BATCH_CHUNK {
            let mut out = Vec::new();
            let mut offset = 0usize;
            while offset < tokens.len() {
                let mut end = (offset + PREFILL_BATCH_CHUNK).min(tokens.len());
                // Never split a bidirectional visual block between batches.
                if let Some(im) = image {
                    if start_pos + end > im.start && start_pos + end < im.end() {
                        end = im.start - start_pos;
                    }
                }
                let chunk_mode = match logit_mode {
                    BatchLogitMode::None => BatchLogitMode::None,
                    BatchLogitMode::LastOnly => {
                        if end == tokens.len() {
                            BatchLogitMode::LastOnly
                        } else {
                            BatchLogitMode::None
                        }
                    }
                    BatchLogitMode::AllTokens => BatchLogitMode::AllTokens,
                };
                let mut chunk_deps: Option<Vec<PackDepList>> = if per_tok_deps_out.is_some() {
                    Some(Vec::new())
                } else {
                    None
                };
                let chunk_logits = self.forward_prefill_batch_inner(
                    &tokens[offset..end],
                    start_pos + offset,
                    kv,
                    chunk_mode,
                    telemetry,
                    chunk_deps.as_mut(),
                    states_only,
                    client,
                    image,
                )?;
                match logit_mode {
                    BatchLogitMode::None => {}
                    BatchLogitMode::LastOnly => {
                        if end == tokens.len() {
                            out = chunk_logits;
                        }
                    }
                    BatchLogitMode::AllTokens => {
                        out.extend(chunk_logits);
                    }
                }
                if let (Some(dst), Some(src)) = (per_tok_deps_out.as_deref_mut(), chunk_deps) {
                    dst.extend(src);
                }
                offset = end;
            }
            return Ok(out);
        }
        if let Some(client) = client {
            client.check(self)?;
            self.prefill_chunks_started.fetch_add(1, AtomicOrdering::Relaxed);
        }

        let b = tokens.len();
        if b == 1 && image.is_none() {
            let dep_start = telemetry.selected_pack_fingerprints.len();
            let need_logits = !matches!(logit_mode, BatchLogitMode::None);
            let mut out = Vec::new();
            self.forward_token_inner(
                tokens[0], start_pos, kv, need_logits, telemetry,
                &mut Decode::default(), &mut out, states_only, client,
            )?;
            if let Some(dst) = per_tok_deps_out {
                dst.push(telemetry.selected_pack_fingerprints[dep_start..].to_vec());
            }
            return Ok(if need_logits { vec![out] } else { Vec::new() });
        }

        let embed_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ])?;
        let h_dim = self.config.hidden_size;
        let embed_scale = (h_dim as f32).sqrt();
        let mut xs: Vec<Vec<f32>> = Vec::with_capacity(b);
        for (i,&tok) in tokens.iter().enumerate() {
            if let Some(im) = image {
                let pos = start_pos + i;
                if (im.start..im.end()).contains(&pos) {
                    xs.push(im.rows[pos-im.start].clone());
                    continue;
                }
            }
            if (tok as usize) >= self.config.vocab_size {
                return Err(InferError::new(
                    "token_id_oob",
                    format!("token_id {tok} >= vocab_size {}", self.config.vocab_size),
                ));
            }
            let mut row = self.safetensors.read_row_f32(embed_name, tok as usize)?;
            if row.len() != h_dim {
                return Err(InferError::new(
                    "embed_dim_mismatch",
                    format!("embed row len {} != hidden_size {h_dim}", row.len()),
                ));
            }
            for v in &mut row {
                *v *= embed_scale;
            }
            xs.push(row);
        }
        let ple_all = if self.config.hidden_size_per_layer_input > 0 {
            Some(self.compute_ple_for_batch(tokens, &xs)?)
        } else {
            None
        };

        let mut local_deps: Vec<PackDepList> = vec![Vec::new(); b];
        let n_heads = self.config.num_attention_heads;
        let first_kv_shared = self
            .config
            .num_hidden_layers
            .saturating_sub(self.config.num_kv_shared_layers);
        let mut last_non_shared_by_type: BTreeMap<LayerType, usize> = BTreeMap::new();
        let mut prev_layer_experts: Vec<Vec<usize>> = vec![Vec::new(); b];

        for l in 0..self.config.num_hidden_layers {
            if let Some(client) = client {
                client.check(self)?;
            }
            let l_type = self.config.layer_types[l];
            let hd = self.config.layer_head_dim(l);
            let n_kv = self.config.layer_kv_heads(l);
            let kv_dim = n_kv * hd;
            let gqa_group = n_heads / n_kv;
            let rope = self.config.layer_rope(l);
            let is_sliding = l_type == LayerType::SlidingAttention;
            let is_kv_shared = self.config.num_kv_shared_layers > 0 && l >= first_kv_shared;

            let residuals = xs.clone();
            let in_norm_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "input_layernorm.weight")?,
                h_dim,
            )?;
            let mut x_norms: Vec<Vec<f32>> = Vec::with_capacity(b);
            for x in &xs {
                x_norms.push(rms_norm(x, &in_norm_w, self.config.rms_norm_eps)?);
            }
            let x_norm_refs: Vec<&[f32]> = x_norms.iter().map(|v| v.as_slice()).collect();

            let q_name = self.resolve_layer_tensor(l, "self_attn.q_proj.weight")?;
            let o_name = self.resolve_layer_tensor(l, "self_attn.o_proj.weight")?;
            let qn_w = self
                .read_checked_norm(self.resolve_layer_tensor(l, "self_attn.q_norm.weight")?, hd)?;

            let mut qs = self.safetensors.matvec_checked_batch_f32_with_pool(
                q_name,
                &x_norm_refs,
                n_heads * hd,
                h_dim,
                Some(&self.worker_pool),
                self.threads,
            )?;
            for (ti, q) in qs.iter_mut().enumerate() {
                for h in 0..n_heads {
                    let s = h * hd;
                    let normed = rms_norm(&q[s..s + hd], &qn_w, self.config.rms_norm_eps)?;
                    q[s..s + hd].copy_from_slice(&normed);
                }
                apply_rope_params(q, n_heads, hd, start_pos + ti, rope);
            }

            let kv_source_layer = if is_kv_shared {
                *last_non_shared_by_type.get(&l_type).ok_or_else(|| {
                    InferError::new(
                        "kv_shared_no_source",
                        format!("KV-shared layer {l} missing source layer for {:?}", l_type),
                    )
                })?
            } else {
                let k_name = self.resolve_layer_tensor(l, "self_attn.k_proj.weight")?;
                let kn_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "self_attn.k_norm.weight")?,
                    hd,
                )?;
                let mut ks = self.safetensors.matvec_checked_batch_f32_with_pool(
                    k_name,
                    &x_norm_refs,
                    kv_dim,
                    h_dim,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                let mut vs = if !self.config.attention_k_eq_v || is_sliding {
                    let v_name = self.resolve_layer_tensor(l, "self_attn.v_proj.weight")?;
                    self.safetensors.matvec_checked_batch_f32_with_pool(
                        v_name,
                        &x_norm_refs,
                        kv_dim,
                        h_dim,
                        Some(&self.worker_pool),
                        self.threads,
                    )?
                } else {
                    ks.clone()
                };
                for (ti, (k, v)) in ks.iter_mut().zip(vs.iter_mut()).enumerate() {
                    for h in 0..n_kv {
                        let s = h * hd;
                        let kn = rms_norm(&k[s..s + hd], &kn_w, self.config.rms_norm_eps)?;
                        k[s..s + hd].copy_from_slice(&kn);
                        let vn = rms_norm_no_scale(&v[s..s + hd], self.config.rms_norm_eps);
                        v[s..s + hd].copy_from_slice(&vn);
                    }
                    apply_rope_params(k, n_kv, hd, start_pos + ti, rope);
                    kv.k_layers[l].extend_from_slice(k);
                    kv.v_layers[l].extend_from_slice(v);
                }
                last_non_shared_by_type.insert(l_type, l);
                l
            };

            // Resolve each immutable page just once per position and layer. A
            // clipped page can share backing storage, never the divergent tail.
            let first_row = if is_sliding {
                (start_pos + 1).saturating_sub(self.config.sliding_window.unwrap_or(usize::MAX))
            } else {
                0
            };
            let rows: Vec<_> = (first_row..start_pos + b)
                .map(|t| (
                    kv.head(true, kv_source_layer, t * kv_dim, kv_dim),
                    kv.head(false, kv_source_layer, t * kv_dim, kv_dim),
                ))
                .collect();
            // The KV writes above are complete. Each query owns its output,
            // preserving head, position and dot-product order within the row.
            let query = |ti: usize| {
                let q = &qs[ti];
                let pos_t = start_pos + ti;
                let t_end = match image {
                    Some(im) if is_sliding && im.bidirectional && (im.start..im.end()).contains(&pos_t) => im.end(),
                    _ => pos_t + 1,
                };
                let t_start = if is_sliding {
                    match self.config.sliding_window {
                        Some(sw) => (pos_t+1).saturating_sub(sw),
                        None => 0,
                    }
                } else {
                    0
                };
                let attn_len = t_end - t_start;
                let mut attn_out = vec![0.0f32; n_heads * hd];
                let mut scores = vec![0.0f32; attn_len];
                for h in 0..n_heads {
                    let kv_h = h / gqa_group;
                    let q_head = &q[h * hd..(h + 1) * hd];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let k_off = kv_h * hd;
                        let k_head = &rows[t - first_row].0[k_off..k_off + hd];
                        let mut d0 = 0.0f32;
                        let mut d1 = 0.0f32;
                        let mut d2 = 0.0f32;
                        let mut d3 = 0.0f32;
                        let d_chunks = hd / 4;
                        for i in 0..d_chunks {
                            let d = i * 4;
                            d0 += q_head[d] * k_head[d];
                            d1 += q_head[d + 1] * k_head[d + 1];
                            d2 += q_head[d + 2] * k_head[d + 2];
                            d3 += q_head[d + 3] * k_head[d + 3];
                        }
                        let mut dot = (d0 + d1) + (d2 + d3);
                        for d in (d_chunks * 4)..hd {
                            dot += q_head[d] * k_head[d];
                        }
                        scores[si] = dot;
                    }
                    softmax_inplace(&mut scores);
                    let out_head = &mut attn_out[h * hd..(h + 1) * hd];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let w = scores[si];
                        let v_off = kv_h * hd;
                        let v_head = &rows[t - first_row].1[v_off..v_off + hd];
                        for d in 0..hd {
                            out_head[d] += w * v_head[d];
                        }
                    }
                }
                attn_out
            };
            let slots: Vec<_> = (0..b).map(|_| std::sync::OnceLock::new()).collect();
            let next = AtomicUsize::new(0);
            let compute = || loop {
                let ti = next.fetch_add(1, AtomicOrdering::Relaxed);
                if ti >= b {
                    break;
                }
                slots[ti].get_or_init(|| query(ti));
            };
            if b >= 2 && b * n_heads * hd * rows.len() >= 32768 {
                self.worker_pool.dispatch(compute);
            } else {
                compute();
            }
            let attn_refs: Vec<&[f32]> = slots.iter()
                .map(|s| s.get().expect("query completed").as_slice())
                .collect();
            let proj_outs = self.safetensors.matvec_checked_batch_f32_with_pool(
                o_name,
                &attn_refs,
                h_dim,
                n_heads * hd,
                Some(&self.worker_pool),
                self.threads,
            )?;
            let post_attn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_attention_layernorm.weight")?,
                h_dim,
            )?;
            for ti in 0..b {
                let attn_normed = rms_norm(&proj_outs[ti], &post_attn_w, self.config.rms_norm_eps)?;
                for i in 0..h_dim {
                    xs[ti][i] = residuals[ti][i] + attn_normed[i];
                }
            }

            let residuals2 = xs.clone();
            let pre_ffn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "pre_feedforward_layernorm.weight")?,
                h_dim,
            )?;
            let mut mlp_ins_1: Vec<Vec<f32>> = Vec::with_capacity(b);
            for x in &xs {
                mlp_ins_1.push(rms_norm(x, &pre_ffn_w, self.config.rms_norm_eps)?);
            }
            let mlp_in_refs: Vec<&[f32]> = mlp_ins_1.iter().map(|v| v.as_slice()).collect();
            let mlp_outs_1 = self.run_shared_dense_mlp_batch(l, &mlp_in_refs)?;
            let post_ffn_1_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_feedforward_layernorm_1.weight")?,
                h_dim,
            )?;
            let mut hidden_1s: Vec<Vec<f32>> = Vec::with_capacity(b);
            for mo in &mlp_outs_1 {
                hidden_1s.push(rms_norm(mo, &post_ffn_1_w, self.config.rms_norm_eps)?);
            }

            let pre_ffn_2_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "pre_feedforward_layernorm_2.weight")?,
                h_dim,
            )?;
            let mut topks: Vec<Vec<(usize, f32)>> = Vec::with_capacity(b);
            let mut moe_ins: Vec<Vec<f32>> = Vec::with_capacity(b);
            let mut expert_groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
            for ti in 0..b {
                let topk = self.route_topk_for_layer(l, &residuals2[ti])?;
                for &(eid, weight) in &topk {
                    telemetry.selected_experts.push((l, eid, weight));
                }
                if self.moe.expert_prefetch_k() > 0 {
                    let curr_experts: Vec<usize> = topk.iter().map(|&(eid, _)| eid).collect();
                    let prev_opt = if l > 0 {
                        Some(prev_layer_experts[ti].as_slice())
                    } else {
                        None
                    };
                    self.moe
                        .record_and_prefetch_cascade(l, prev_opt, &curr_experts, telemetry)?;
                    prev_layer_experts[ti] = curr_experts;
                }
                for (r_rank, &(eid, _)) in topk.iter().enumerate() {
                    if let Some((_, ref mut members)) =
                        expert_groups.iter_mut().find(|(id, _)| *id == eid)
                    {
                        members.push((ti, r_rank));
                    } else {
                        expert_groups.push((eid, vec![(ti, r_rank)]));
                    }
                }
                topks.push(topk);
                moe_ins.push(rms_norm(
                    &residuals2[ti],
                    &pre_ffn_2_w,
                    self.config.rms_norm_eps,
                )?);
            }

            // Remote experts do not know this process's row mask or calibration state.
            let local = self.neurons.as_ref().filter(|n| n.local(l));
            // Evaluate each grouped (layer, expert) ONCE across all batch tokens routing to it.
            let mut per_tok_expert_outs: Vec<Vec<Option<GroupedExpertResult>>> =
                topks.iter().map(|tk| vec![None; tk.len()]).collect();
            #[cfg(unix)]
            if let Some(mesh) = self.mesh.as_ref().filter(|_| local.is_none()) {
                for ti in 0..b {
                    for (rank, y) in mesh.dispatch(l, &topks[ti], &moe_ins[ti]).into_iter().enumerate() {
                        if let Some(y) = y {
                            let fp = self.moe.dependency(l, topks[ti][rank].0)?;
                            per_tok_expert_outs[ti][rank] = Some((fp, y));
                        }
                    }
                }
            }
            for (eid, mut members) in expert_groups {
                if let Some(client) = client {
                    client.check(self)?;
                }
                members.retain(|&(ti, rank)| per_tok_expert_outs[ti][rank].is_none());
                if members.is_empty() { continue; }
                let group_xs: Vec<&[f32]> =
                    members.iter().map(|&(ti, _)| moe_ins[ti].as_slice()).collect();
                let (group_outs, fp) = if let Some(state) = local {
                    let (pack, base, extra, spec) = self.moe.load_verified_expert_pack(l, eid, telemetry)?;
                    #[cfg(unix)]
                    let _window = crate::liquid::expert_window(&pack)?;
                    let mut buf = crate::liquid::MlpBuffers::default();
                    let mut outs = Vec::with_capacity(members.len());
                    for x in group_xs {
                        if let Some(client) = client { client.check(self)?; }
                        state.expert(self, l, &spec, pack.slice(0, base)?, pack.slice(base, extra)?, x, &mut buf)?;
                        self.local_neuron_calls.fetch_add(1, AtomicOrdering::Relaxed);
                        outs.push(std::mem::take(&mut buf.down));
                    }
                    (outs, pack.stat_fingerprint())
                } else {
                    self.moe.compute_expert_group_mlp_with_pool(
                        l, eid, &group_xs, self.config.hidden_activation,
                        Some(&self.worker_pool), self.threads, telemetry,
                    )?
                };
                for (&(ti, r_rank), out_vec) in members.iter().zip(group_outs) {
                    per_tok_expert_outs[ti][r_rank] = Some((fp, out_vec));
                }
            }

            let post_ffn_2_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_feedforward_layernorm_2.weight")?,
                h_dim,
            )?;
            let post_ffn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_feedforward_layernorm.weight")?,
                h_dim,
            )?;
            for ti in 0..b {
                let mut moe_acc = vec![0.0f32; h_dim];
                for (r_rank, &(_eid, weight)) in topks[ti].iter().enumerate() {
                    let (fp, e_out) = per_tok_expert_outs[ti][r_rank]
                        .as_ref()
                        .expect("grouped expert output populated");
                    local_deps[ti].push((l, topks[ti][r_rank].0, *fp));
                    for i in 0..h_dim {
                        moe_acc[i] += weight * e_out[i];
                    }
                }
                let hidden_2 = rms_norm(&moe_acc, &post_ffn_2_w, self.config.rms_norm_eps)?;
                let mut ffn_combined = vec![0.0f32; h_dim];
                for i in 0..h_dim {
                    ffn_combined[i] = hidden_1s[ti][i] + hidden_2[i];
                }
                let ffn_normed = rms_norm(&ffn_combined, &post_ffn_w, self.config.rms_norm_eps)?;
                for i in 0..h_dim {
                    xs[ti][i] = residuals2[ti][i] + ffn_normed[i];
                }
            }

            if let Some(ref ples) = ple_all {
                let ple_dim = self.config.hidden_size_per_layer_input;
                let gate_name = self.resolve_layer_tensor(l, "per_layer_input_gate.weight")?;
                let p_name = self.resolve_layer_tensor(l, "per_layer_projection.weight")?;
                let post_ple_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "post_per_layer_input_norm.weight")?,
                    h_dim,
                )?;
                let x_refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
                let mut gs = self.safetensors.matvec_checked_batch_f32_with_pool(
                    gate_name,
                    &x_refs,
                    ple_dim,
                    h_dim,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                for (ti, g) in gs.iter_mut().enumerate() {
                    let ple_l = &ples[ti][l * ple_dim..(l + 1) * ple_dim];
                    for d in 0..ple_dim {
                        g[d] = activate_scalar(self.config.hidden_activation, g[d]) * ple_l[d];
                    }
                }
                let g_refs: Vec<&[f32]> = gs.iter().map(|v| v.as_slice()).collect();
                let p_outs = self.safetensors.matvec_checked_batch_f32_with_pool(
                    p_name,
                    &g_refs,
                    h_dim,
                    ple_dim,
                    Some(&self.worker_pool),
                    self.threads,
                )?;
                for ti in 0..b {
                    let p_normed = rms_norm(&p_outs[ti], &post_ple_w, self.config.rms_norm_eps)?;
                    for i in 0..h_dim {
                        xs[ti][i] += p_normed[i];
                    }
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
                for x in &mut xs {
                    for v in x.iter_mut() {
                        *v *= scalar;
                    }
                }
            }
        }
        // A FIN in the last layer must also skip the full-vocabulary projection.
        if let Some(client) = client {
            client.check(self)?;
        }
        kv.seq_len = start_pos + b;
        if let Some(dst) = per_tok_deps_out {
            dst.extend(local_deps);
        }

        if matches!(logit_mode, BatchLogitMode::None) {
            return Ok(Vec::new());
        }

        let final_norm_w = self.read_checked_norm(
            self.resolve_layer_tensor(0, "input_layernorm.weight")
                .and_then(|_| {
                    self.safetensors
                        .resolve_name(&["model.language_model.norm.weight", "model.norm.weight"])
                })?,
            h_dim,
        )?;
        if states_only {
            let start = if matches!(logit_mode, BatchLogitMode::LastOnly) {
                b - 1
            } else {
                0
            };
            return xs[start..]
                .iter()
                .map(|x| rms_norm(x, &final_norm_w, self.config.rms_norm_eps))
                .collect();
        }
        let lm_head_name = if self.config.tie_word_embeddings {
            self.safetensors.resolve_name(&[
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])?
        } else {
            self.safetensors.resolve_name(&["lm_head.weight"])?
        };

        if self.neurons.as_ref().is_some_and(|n| n.has_short()) {
            let start = match logit_mode {
                BatchLogitMode::None => b,
                BatchLogitMode::LastOnly => b - 1,
                BatchLogitMode::AllTokens => 0,
            };
            return xs[start..].iter().map(|x| {
                if let Some(client) = client { client.check(self)?; }
                self.neuron_head(lm_head_name, &rms_norm(x, &final_norm_w, self.config.rms_norm_eps)?)
            }).collect();
        }
        let mut all_logits = match logit_mode {
            BatchLogitMode::None => Vec::new(),
            BatchLogitMode::LastOnly => {
                let x_final = rms_norm(&xs[b - 1], &final_norm_w, self.config.rms_norm_eps)?;
                vec![self.safetensors.matvec_checked_f32_with_pool(
                    lm_head_name,
                    &x_final,
                    self.config.vocab_size,
                    Some(&self.worker_pool),
                    self.threads,
                )?]
            }
            BatchLogitMode::AllTokens => {
                let mut x_finals: Vec<Vec<f32>> = Vec::with_capacity(b);
                for x in &xs {
                    x_finals.push(rms_norm(x, &final_norm_w, self.config.rms_norm_eps)?);
                }
                let x_refs: Vec<&[f32]> = x_finals.iter().map(Vec::as_slice).collect();
                self.safetensors.matvec_checked_batch_f32_with_pool(
                    lm_head_name,
                    &x_refs,
                    self.config.vocab_size,
                    h_dim,
                    Some(&self.worker_pool),
                    self.threads,
                )?
            }
        };
        if let Some(cap) = self.config.final_logit_softcapping {
            if cap > 0.0 {
                for logits in &mut all_logits {
                    for v in logits.iter_mut() {
                        *v = (*v / cap).tanh() * cap;
                    }
                }
            }
        }
        Ok(all_logits)
    }

    pub fn forward_token_with_telemetry(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        compute_logits: bool,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<Vec<f32>> {
        self.validate_kv_for_forward(kv, pos, 1)?;
        let snap = capture_kv_snapshot(kv);
        let mut logits = Vec::new();
        let res = self
            .forward_token_inner(
                token_id,
                pos,
                kv,
                compute_logits,
                telemetry,
                &mut Decode::default(),
                &mut logits,
                false,
                None,
            )
            .map(|()| logits);
        if res.is_err() {
            restore_kv_snapshot(kv, &snap);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_inner(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        compute_logits: bool,
        telemetry: &mut MoeRunTelemetry,
        d: &mut Decode,
        logits: &mut Vec<f32>,
        states_only: bool,
        client: Option<&Client<'_>>,
    ) -> Result<()> {
        if (token_id as usize) >= self.config.vocab_size {
            return Err(InferError::new(
                "token_id_oob",
                format!(
                    "token_id {token_id} >= vocab_size {}",
                    self.config.vocab_size
                ),
            ));
        }
        let embed_name = self.safetensors.resolve_name(&[
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ])?;
        let x = &mut d.x;
        self.safetensors
            .read_row_into(embed_name, token_id as usize, x)?;
        let h_dim = self.config.hidden_size;
        if x.len() != h_dim {
            return Err(InferError::new(
                "embed_dim_mismatch",
                format!("embed row len {} != hidden_size {h_dim}", x.len()),
            ));
        }
        let embed_scale = (h_dim as f32).sqrt();
        for v in x.iter_mut() {
            *v *= embed_scale;
        }
        let ple_dim = self.config.hidden_size_per_layer_input;
        if ple_dim > 0 {
            self.ple_into(token_id, x, &mut d.ple, &mut d.ple_proj, &mut d.a)?;
        }

        let n_heads = self.config.num_attention_heads;
        let first_kv_shared = self
            .config
            .num_hidden_layers
            .saturating_sub(self.config.num_kv_shared_layers);
        let mut exited = false;
        let mut sources = [None; 2];
        for l in 0..self.config.num_hidden_layers {
            if let Some(client) = client {
                client.check(self)?;
            }
            let l_type = self.config.layer_types[l];
            let hd = self.config.layer_head_dim(l);
            let n_kv = self.config.layer_kv_heads(l);
            let kv_dim = n_kv * hd;
            let gqa_group = n_heads / n_kv;
            let rope = self.config.layer_rope(l);
            let is_sliding = l_type == LayerType::SlidingAttention;
            let is_kv_shared = self.config.num_kv_shared_layers > 0 && l >= first_kv_shared;

            let in_norm_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "input_layernorm.weight")?,
                h_dim,
            )?;
            norm_copy(&mut d.norm, x, &in_norm_w, self.config.rms_norm_eps);

            let kv_source_layer = if is_kv_shared {
                sources[usize::from(is_sliding)].ok_or_else(|| {
                    InferError::new(
                        "kv_shared_no_source",
                        format!("layer {l}: no source KV layer"),
                    )
                })?
            } else {
                let k_name = self.resolve_layer_tensor(l, "self_attn.k_proj.weight")?;
                let kn_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "self_attn.k_norm.weight")?,
                    hd,
                )?;
                let (k, v) = (&mut d.k, &mut d.v);
                self.safetensors.project_into(
                    k_name,
                    &d.norm,
                    kv_dim,
                    Some(&self.worker_pool),
                    self.threads,
                    &mut d.a,
                    k,
                )?;
                if self.config.attention_k_eq_v && !is_sliding {
                    v.clone_from(k);
                } else {
                    let v_name = self.resolve_layer_tensor(l, "self_attn.v_proj.weight")?;
                    self.safetensors.project_into(
                        v_name,
                        &d.norm,
                        kv_dim,
                        Some(&self.worker_pool),
                        self.threads,
                        &mut d.a,
                        v,
                    )?;
                }
                for h in 0..n_kv {
                    let s = h * hd;
                    normalize(&mut k[s..s + hd], Some(&kn_w), self.config.rms_norm_eps);
                    normalize(&mut v[s..s + hd], None, self.config.rms_norm_eps);
                }
                apply_rope_params(k, n_kv, hd, pos, rope);
                kv.k_layers[l].extend_from_slice(k);
                kv.v_layers[l].extend_from_slice(v);
                sources[usize::from(is_sliding)] = Some(l);
                l
            };

            // Keep the time axis aligned for a later full-depth step. After
            // exit, only form tail K/V from the frozen residual stream.
            if exited { continue; }
            let q_name = self.resolve_layer_tensor(l, "self_attn.q_proj.weight")?;
            let o_name = self.resolve_layer_tensor(l, "self_attn.o_proj.weight")?;
            let qn_w = self
                .read_checked_norm(self.resolve_layer_tensor(l, "self_attn.q_norm.weight")?, hd)?;

            let q = &mut d.q;
            self.safetensors.project_into(
                q_name,
                &d.norm,
                n_heads * hd,
                Some(&self.worker_pool),
                self.threads,
                &mut d.a,
                q,
            )?;
            for h in 0..n_heads {
                let s = h * hd;
                normalize(&mut q[s..s + hd], Some(&qn_w), self.config.rms_norm_eps);
            }
            apply_rope_params(q, n_heads, hd, pos, rope);

            let t_start = if is_sliding {
                match self.config.sliding_window {
                    Some(sw) => (pos + 1).saturating_sub(sw),
                    None => 0,
                }
            } else {
                0
            };
            let t_end = pos + 1;
            let attn_len = t_end - t_start;
            let attn_out = &mut d.attn;
            attn_out.resize(n_heads * hd, 0.);
            attn_out.fill(0.);
            let scores = &mut d.scores;
            scores.resize(attn_len, 0.);
            let rows = kv.attention_rows(kv_source_layer, t_start, t_end);
            for h in 0..n_heads {
                let kv_h = h / gqa_group;
                let q_head = &q[h * hd..(h + 1) * hd];
                for (si, (k, _)) in rows.clone().enumerate() {
                    let k_head = &k[kv_h * hd..(kv_h + 1) * hd];
                    let mut d0 = 0.0f32;
                    let mut d1 = 0.0f32;
                    let mut d2 = 0.0f32;
                    let mut d3 = 0.0f32;
                    let d_chunks = hd / 4;
                    for i in 0..d_chunks {
                        let d = i * 4;
                        d0 += q_head[d] * k_head[d];
                        d1 += q_head[d + 1] * k_head[d + 1];
                        d2 += q_head[d + 2] * k_head[d + 2];
                        d3 += q_head[d + 3] * k_head[d + 3];
                    }
                    let mut dot = (d0 + d1) + (d2 + d3);
                    for d in (d_chunks * 4)..hd {
                        dot += q_head[d] * k_head[d];
                    }
                    scores[si] = dot;
                }
                softmax_inplace(scores);
                let out_head = &mut attn_out[h * hd..(h + 1) * hd];
                for (&w, (_, v)) in scores.iter().zip(rows.clone()) {
                    let v_head = &v[kv_h * hd..(kv_h + 1) * hd];
                    for d in 0..hd {
                        out_head[d] += w * v_head[d];
                    }
                }
            }

            self.safetensors.project_into(
                o_name,
                attn_out,
                h_dim,
                Some(&self.worker_pool),
                self.threads,
                &mut d.a,
                &mut d.proj,
            )?;
            let post_attn_w = self.read_checked_norm(
                self.resolve_layer_tensor(l, "post_attention_layernorm.weight")?,
                h_dim,
            )?;
            normalize(&mut d.proj, Some(&post_attn_w), self.config.rms_norm_eps);
            for (v, y) in x.iter_mut().zip(&d.proj) {
                *v += y;
            }

            // Dual-path Gemma-4 MoE feed-forward block:
            //   1) Shared dense MLP: pre_feedforward_layernorm -> mlp -> post_feedforward_layernorm_1
            //   2) Sparse MoE branch: router(x) + pre_feedforward_layernorm_2 -> top_k liquid experts -> post_feedforward_layernorm_2
            //   3) Combine: post_feedforward_layernorm(h1 + h2) + residual2
            let eps = self.config.rms_norm_eps;
            let norm = |name| self.read_checked_norm(self.resolve_layer_tensor(l, name)?, h_dim);
            let pre = norm("pre_feedforward_layernorm.weight")?;
            norm_copy(&mut d.norm, x, &pre, eps);
            let act = self.config.hidden_activation;
            let pool = &self.worker_pool;
            let mlp = &mut d.mlp;
            match &self.shared_dense {
                SharedDenseSpine::Liquid(b) => mlp.run(
                    &b.layers[l],
                    b.base_mmap.as_slice(),
                    b.blocks_mmap.as_slice(),
                    &d.norm,
                    act,
                    pool,
                )?,
                SharedDenseSpine::SafeTensors => {
                    let inter = self.config.layer_intermediate_size(l);
                    self.safetensors.project_into(
                        self.resolve_layer_tensor(l, "mlp.gate_proj.weight")?,
                        &d.norm,
                        inter,
                        Some(pool),
                        self.threads,
                        &mut d.a,
                        &mut mlp.gate,
                    )?;
                    self.safetensors.project_into(
                        self.resolve_layer_tensor(l, "mlp.up_proj.weight")?,
                        &d.norm,
                        inter,
                        Some(pool),
                        self.threads,
                        &mut d.a,
                        &mut mlp.up,
                    )?;
                    for (g, u) in mlp.gate.iter_mut().zip(&mlp.up) {
                        *g = activate_scalar(act, *g) * u;
                    }
                    self.safetensors.project_into(
                        self.resolve_layer_tensor(l, "mlp.down_proj.weight")?,
                        &mlp.gate,
                        h_dim,
                        Some(pool),
                        self.threads,
                        &mut d.a,
                        &mut mlp.down,
                    )?;
                }
            }
            norm_copy(
                &mut d.shared,
                &mlp.down,
                &norm("post_feedforward_layernorm_1.weight")?,
                eps,
            );
            self.route_into(l, x, &mut d.route, &mut d.a)?;
            if self.moe.expert_prefetch_k() > 0 {
                d.curr.clear();
                d.curr.extend(d.route.ranked.iter().map(|&(e, _)| e));
                self.moe.record_and_prefetch_cascade(
                    l,
                    (l > 0).then_some(d.prev.as_slice()),
                    &d.curr,
                    telemetry,
                )?;
                std::mem::swap(&mut d.prev, &mut d.curr);
            }
            norm_copy(
                &mut d.norm,
                x,
                &norm("pre_feedforward_layernorm_2.weight")?,
                eps,
            );
            d.moe.resize(h_dim, 0.);
            d.moe.fill(0.);
            let local = self.neurons.as_ref().filter(|n| n.local(l));
            #[cfg(unix)]
            let mut remote = self.mesh.as_ref().filter(|_| local.is_none()).map(|m| m.dispatch(l, &d.route.ranked, &d.norm)).unwrap_or_default().into_iter();
            for &(eid, weight) in &d.route.ranked {
                #[cfg(unix)]
                if let Some(y) = remote.next().flatten() {
                    telemetry.selected_experts.push((l, eid, weight));
                    for (v, y) in d.moe.iter_mut().zip(y) { *v += weight * y; }
                    continue;
                }
                telemetry.selected_experts.push((l, eid, weight));
                let (pack, base, extra, spec) =
                    self.moe.load_verified_expert_pack(l, eid, telemetry)?;
                #[cfg(unix)]
                let _window = crate::liquid::expert_window(&pack)?;
                if let Some(state) = local {
                    state.expert(self, l, &spec, pack.slice(0, base)?, pack.slice(base, extra)?, &d.norm, mlp)?;
                    self.local_neuron_calls.fetch_add(1, AtomicOrdering::Relaxed);
                } else {
                    mlp.run(&spec, pack.slice(0, base)?, pack.slice(base, extra)?, &d.norm, act, pool)?;
                }
                for (v, y) in d.moe.iter_mut().zip(&mlp.down) {
                    *v += weight * y;
                }
            }
            normalize(
                &mut d.moe,
                Some(&norm("post_feedforward_layernorm_2.weight")?),
                eps,
            );
            for (v, m) in d.shared.iter_mut().zip(&d.moe) {
                *v += m;
            }
            normalize(
                &mut d.shared,
                Some(&norm("post_feedforward_layernorm.weight")?),
                eps,
            );
            for (v, y) in x.iter_mut().zip(&d.shared) {
                *v += y;
            }
            if ple_dim > 0 {
                let ple = &d.ple[l * ple_dim..(l + 1) * ple_dim];
                self.safetensors.project_into(
                    self.resolve_layer_tensor(l, "per_layer_input_gate.weight")?,
                    x,
                    ple_dim,
                    Some(pool),
                    self.threads,
                    &mut d.a,
                    &mut mlp.gate,
                )?;
                for (g, p) in mlp.gate.iter_mut().zip(ple) {
                    *g = activate_scalar(act, *g) * p;
                }
                self.safetensors.project_into(
                    self.resolve_layer_tensor(l, "per_layer_projection.weight")?,
                    &mlp.gate,
                    h_dim,
                    Some(pool),
                    self.threads,
                    &mut d.a,
                    &mut d.proj,
                )?;
                normalize(
                    &mut d.proj,
                    Some(&norm("post_per_layer_input_norm.weight")?),
                    eps,
                );
                for (v, y) in x.iter_mut().zip(&d.proj) {
                    *v += y;
                }
            }

            if let Ok(ls_name) = self.resolve_layer_tensor(l, "layer_scalar") {
                let ls = self.safetensors.vector(ls_name)?;
                if ls.len() != 1 {
                    return Err(InferError::new(
                        "layer_scalar_shape",
                        format!("{ls_name}: len {} != 1", ls.len()),
                    ));
                }
                let scalar = ls[0];
                for v in x.iter_mut() {
                    *v *= scalar;
                }
            }
            if let Some((at, threshold)) = d.exit {
                if l == at && l + 1 < self.config.num_hidden_layers {
                    if let Some(client) = client { client.check(self)?; }
                    if let Some(prediction) = self.exit_prediction(x, threshold)? {
                        *logits = prediction;
                        exited = true;
                        d.approximate = true;
                        if let Some(n) = &self.neurons { n.exit_hit(); }
                    }
                }
            }
        }
        // A FIN in the last layer must also skip the full-vocabulary projection.
        if let Some(client) = client {
            client.check(self)?;
        }
        kv.seq_len = pos + 1;
        if exited { return Ok(()); }

        if !compute_logits {
            logits.clear();
            return Ok(());
        }

        let final_norm_w = self.read_checked_norm(
            self.safetensors
                .resolve_name(&["model.language_model.norm.weight", "model.norm.weight"])?,
            h_dim,
        )?;
        if states_only {
            norm_copy(logits, x, &final_norm_w, self.config.rms_norm_eps);
            return Ok(());
        }
        norm_copy(&mut d.norm, x, &final_norm_w, self.config.rms_norm_eps);

        let lm_head_name = if self.config.tie_word_embeddings {
            self.safetensors.resolve_name(&[
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])?
        } else {
            self.safetensors.resolve_name(&["lm_head.weight"])?
        };
        if self.neurons.as_ref().is_some_and(|n| n.has_short()) {
            *logits = self.neuron_head(lm_head_name, &d.norm)?;
            return Ok(());
        }
        self.safetensors.project_into(
            lm_head_name,
            &d.norm,
            self.config.vocab_size,
            Some(&self.worker_pool),
            self.threads,
            &mut d.a,
            logits,
        )?;
        if let Some(cap) = self.config.final_logit_softcapping {
            if cap > 0.0 {
                for v in logits.iter_mut() {
                    *v = (*v / cap).tanh() * cap;
                }
            }
        }
        Ok(())
    }

    /// Clears any cached prompt prefix KV state held inside the engine.
    pub fn clear_prefix_kv_cache(&self) {
        if let Ok(mut guard) = self.prefix_kv_cache.lock() {
            guard.clear();
        }
    }

    fn invalidate_all_caches(&self) {
        self.clear_prefix_kv_cache();
        let _ = self.moe.clear_verified_cache();
    }

    /// Returns cached prefix token length when valid for the current `MoeBundle` cache epoch.
    pub fn prefix_kv_cache_tokens(&self) -> usize {
        let epoch = self.moe.cache_epoch();
        match self.prefix_kv_cache.lock() {
            Ok(guard) => match guard.last() {
                Some(entry) if entry.moe_epoch == epoch => entry.tokens.len(),
                _ => 0,
            },
            Err(_) => 0,
        }
    }

    pub fn generate_with_telemetry(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)> {
        if self.shortlist.is_some() {
            return self.generate_with_prefix_cache_inner(
                prompt_tokens,
                max_new_tokens,
                temperature,
                top_p,
                seed,
                &mut |_| Ok(true),
                &Client::default(),
                None,
                false,
            None,
            );
        }
        let res = self.generate_with_telemetry_inner(
            prompt_tokens,
            max_new_tokens,
            temperature,
            top_p,
            seed,
        );
        if res.is_err() {
            self.invalidate_all_caches();
        }
        res
    }

    fn generate_with_telemetry_inner(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)> {
        validate_sampling_params(temperature, top_p)?;
        if prompt_tokens.is_empty() {
            return Err(InferError::new(
                "empty_prompt",
                "prompt produced zero tokens",
            ));
        }
        let mut kv = KvCache::new_for_config(&self.config);
        let mut telemetry = MoeRunTelemetry::default();
        let mut last_logits = self.forward_prefill_batch_with_telemetry(
            prompt_tokens,
            0,
            &mut kv,
            max_new_tokens > 0,
            &mut telemetry,
            None,
        )?;
        let mut scratch = Decode {
            exit: self.neurons.as_ref().and_then(|n| n.exit_threshold()),
            ..Decode::default()
        };
        let mut generated = Vec::with_capacity(max_new_tokens.min(MAX_PREFIX_CACHE_TOKENS));
        let mut rng_state = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        for (step, pos) in (0..max_new_tokens).zip(prompt_tokens.len()..) {
            let next_tok = sample_into(
                &last_logits,
                temperature,
                top_p,
                &mut rng_state,
                &mut scratch.sampler,
            )?;
            generated.push(next_tok);
            if self.config.eos_token_ids.contains(&next_tok) || step + 1 == max_new_tokens {
                break;
            }
            // Request-local KV is discarded on any failure. Public single-step calls still roll back.
            self.validate_kv_for_forward(&kv, pos, 1)?;
            self.forward_token_inner(
                next_tok,
                pos,
                &mut kv,
                true,
                &mut telemetry,
                &mut scratch,
                &mut last_logits,
                false,
                None,
            )?;
        }
        Ok((generated, telemetry))
    }

    /// Generates tokens while reusing matching leading prompt-prefix KV states across warm turns
    /// (validates all contributing prefix pack fingerprints before reuse, invalidated cleanly on
    /// epoch mismatch, dependency change/tamper, divergence at index 0, or any error).
    pub fn generate_with_prefix_cache(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)> {
        self.generate_with_prefix_cache_streaming(
            prompt_tokens,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            |_| Ok(true),
        )
    }

    /// Generates tokens with Prefix KV-Cache reuse and an incremental per-token callback.
    /// Returning `Ok(false)` stops generation cleanly; returning `Err` aborts immediately and
    /// discards this turn. Q4 retains completed branches after a disconnect.
    pub fn generate_with_prefix_cache_streaming<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        on_token: F,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)>
    where
        F: FnMut(u32) -> Result<bool>,
    {
        self.generate_for_client(
            prompt_tokens, max_new_tokens, temperature, top_p, seed, &Client::default(), on_token,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_for_client<F: FnMut(u32) -> Result<bool>>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        client: &Client<'_>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)> {
        let res = self.generate_with_prefix_cache_inner(
            prompt_tokens,
            max_new_tokens,
            temperature,
            top_p,
            seed,
            &mut on_token,
            client,
            None,
            true,
            None,
        );
        res.inspect_err(|e| self.generation_failed(e, client))
    }

    fn generation_failed(&self, e: &InferError, client: &Client<'_>) {
        if matches!(e.code, "sse_client_disconnected" | "client_disconnected") {
            // HTTP JSON works on private KV until delivery. Keep the legacy
            // non-Q4 streaming and local callback invalidation policy.
            if !self.safetensors.q4_full && (client.http.is_none() || client.streaming.get()) {
                self.clear_prefix_kv_cache();
            }
        } else {
            self.invalidate_all_caches();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_request<F: FnMut(u32) -> Result<bool>>(
        &self, ids: &[u32], visual: Option<&(usize,Vec<f32>)>, max: usize,
        temp: f32, top_p: f32, seed: u64, client:&Client<'_>, mut callback: F,
    ) -> Result<(Vec<u32>,MoeRunTelemetry,usize)> {
        client.prefilling.set(true);
        client.check(self)?;
        let Some((pos,rgb)) = visual else {
            return self.generate_for_client(ids,max,temp,top_p,seed,client,callback)
                .inspect(|(_, run)| self.observe_daemon_run(run))
                .map(|(out, run)| (out, run, ids.len()));
        };
        let mut tokens = ids.to_vec();
        let image = self.prepare_image_controlled(&mut tokens, *pos, rgb, || client.check(self))
            .inspect_err(|e| {
                if client.aborted.get() {
                    self.generation_failed(e, client);
                }
            })?;
        self.generate_with_prefix_cache_inner(
            &tokens, max, temp, top_p, seed, &mut callback, client, None, true, Some(&image),
        )
        .inspect(|(_, run)| self.observe_daemon_run(run))
        .map(|(out, run)| (out, run, tokens.len()))
        .inspect_err(|e| self.generation_failed(e, client))
    }

    /// Expose prefill logits for parity and projector checks without sampling or caching.
    pub fn project_raster(&self, hex:&str)->Result<Vec<Vec<f32>>> {
        let pixels=vision::raster(&JsonValue::Str(hex.to_string()))?;
        Ok(self.prepare_image(&mut Vec::new(),0,&pixels)?.rows)
    }

    pub fn image_logits(&self, tokens:&[u32], position:usize, hex:&str)->Result<Vec<f32>> {
        let mut ids=tokens.to_vec();
        let pixels=vision::raster(&JsonValue::Str(hex.to_string()))?;
        let image=self.prepare_image(&mut ids,position,&pixels)?;
        let mut kv=KvCache::new_for_config(&self.config);
        self.validate_kv_for_forward(&kv,0,ids.len())?;
        let mut rows=self.forward_prefill_batch_inner(&ids,0,&mut kv,BatchLogitMode::LastOnly,
            &mut MoeRunTelemetry::default(),None,false,None,Some(&image))?;
        rows.pop().ok_or_else(||InferError::new("vision_logits","missing logits"))
    }


    #[allow(clippy::too_many_arguments)]
    fn generate_with_prefix_cache_inner<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        on_token: &mut F,
        client: &Client<'_>,
        external: Option<(&MemoryTrieDrafter, usize)>,
        use_cache: bool,
        image: Option<&vision::Image>,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)>
    where
        F: FnMut(u32) -> Result<bool>,
    {
        validate_sampling_params(temperature, top_p)?;
        if prompt_tokens.is_empty() {
            return Err(InferError::new(
                "empty_prompt",
                "prompt produced zero tokens",
            ));
        }
        let start_epoch = self.moe.cache_epoch();
        let mut telemetry = MoeRunTelemetry::default();

        client.check(self)?;
        if let Some(hints) = client.http {
            self.prefetch_planned_experts(client, hints, &mut telemetry)?;
        }
        let mut parent = None;
        // Match only the longest identical token prefix. Completed assistant
        // turns may omit the pending generation marker. Never bridge that gap.
        let candidate = if !use_cache || image.is_some() {
            None
        } else {
            let guard = self.prefix_kv_cache.lock().map_err(|_| prefix_lock_error())?;
            let limit = prompt_tokens
                .len()
                .saturating_sub(1)
                .min(MAX_PREFIX_CACHE_TOKENS);
            guard
                .iter()
                .filter(|e| {
                    e.moe_epoch == start_epoch
                        && e.kv.k_layers.len() == self.config.num_hidden_layers
                        && e.token_pack_deps.len() == e.tokens.len()
                })
                .map(|e| {
                    let len = e
                        .tokens
                        .iter()
                        .zip(prompt_tokens)
                        .take(limit.min(e.kv.seq_len))
                        .take_while(|(a, b)| a == b)
                        .count();
                    (e, len)
                })
                .filter(|(_, len)| *len > 0)
                .max_by_key(|(_, len)| *len)
                .map(|(entry, len)| {
                    parent = Some(entry.tokens.clone());
                    (
                        entry.kv.clone_prefix(len),
                        prompt_tokens[..len].to_vec(),
                        entry.token_pack_deps[..len].to_vec(),
                        len,
                    )
                })
        };

        let (mut kv, mut kv_tokens, mut kv_deps, reuse_len) = match candidate {
            Some((kvc, toks, deps_slice, rlen)) => {
                let mut dep_map = BTreeMap::new();
                for per_tok in &deps_slice {
                    for &(l, e, fp) in per_tok.iter() {
                        dep_map.insert((l, e), fp);
                    }
                }
                if self.moe.verify_prefix_dependencies(&dep_map)? && self.moe.cache_epoch() == start_epoch {
                    (kvc, toks, deps_slice, rlen)
                } else {
                    parent = None;
                    self.clear_prefix_kv_cache();
                    (
                        KvCache::new_for_config(&self.config),
                        Vec::with_capacity(prompt_tokens.len().min(MAX_PREFIX_CACHE_TOKENS)),
                        Vec::with_capacity(prompt_tokens.len().min(MAX_PREFIX_CACHE_TOKENS)),
                        0,
                    )
                }
            }
            None => (
                KvCache::new_for_config(&self.config),
                Vec::with_capacity(prompt_tokens.len().min(MAX_PREFIX_CACHE_TOKENS)),
                Vec::with_capacity(prompt_tokens.len().min(MAX_PREFIX_CACHE_TOKENS)),
                0,
            ),
        };
        telemetry.prefix_cache_hits = reuse_len;
        let run_epoch = if reuse_len == 0 { self.moe.cache_epoch() } else { start_epoch };

        let unskipped = &prompt_tokens[reuse_len..];
        let mut batch_deps: Vec<PackDepList> = Vec::new();
        // Both decoder modes use the same chunk boundary. KV is private until a clean return.
        self.validate_kv_for_forward(&kv, reuse_len, unskipped.len())?;
        let mode = if max_new_tokens > 0 {
            BatchLogitMode::LastOnly
        } else {
            BatchLogitMode::None
        };
        let mut last_logits = self.forward_prefill_batch_inner(
            unskipped,
            reuse_len,
            &mut kv,
            mode,
            &mut telemetry,
            Some(&mut batch_deps),
            self.shortlist.is_some(),
            Some(client),
            image,
        )?.pop().unwrap_or_default();
        client.check(self)?;
        for (&tok, deps) in unskipped.iter().zip(batch_deps) {
            if kv_tokens.len() < MAX_PREFIX_CACHE_TOKENS {
                kv_tokens.push(tok);
                kv_deps.push(PackRow::from(deps));
            }
        }

        client.check(self)?;
        client.prefilling.set(false);
        let generated = if let Some(mode) = &self.shortlist {
            self.shortlist_decode(
                mode,
                prompt_tokens,
                max_new_tokens,
                temperature,
                top_p,
                seed,
                &mut kv,
                &mut kv_tokens,
                &mut kv_deps,
                &mut telemetry,
                last_logits,
                external,
                client,
                on_token,
            )?
        } else {
            // Keep only offsets during decode. Freeze immutable dependency rows once
            // the request succeeds, without allocating a new Vec on each step.
            let room = (MAX_PREFIX_CACHE_TOKENS - kv_tokens.len()).min(max_new_tokens);
            let mut ends = Vec::with_capacity(room);
            kv_tokens.reserve(room);
            let mut begin = telemetry.selected_pack_fingerprints.len();
            let mut scratch = Decode {
                exit: self.neurons.as_ref().and_then(|n| n.exit_threshold())
                    .filter(|_| !client.http.is_some_and(|h| h.force_full)),
                ..Decode::default()
            };
            let mut generated = Vec::with_capacity(max_new_tokens.min(MAX_PREFIX_CACHE_TOKENS));
            let mut rng_state = if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            };
            for (step, pos) in (0..max_new_tokens).zip(prompt_tokens.len()..) {
                client.check(self)?;
                self.decode_steps_started.fetch_add(1, AtomicOrdering::Relaxed);
                let next_tok = sample_into(
                    &last_logits,
                    temperature,
                    top_p,
                    &mut rng_state,
                    &mut scratch.sampler,
                )?;
                client.check(self)?;
                generated.push(next_tok);
                let keep_going = on_token(next_tok)?;
                if !keep_going
                    || self.config.eos_token_ids.contains(&next_tok)
                    || step + 1 == max_new_tokens
                {
                    break;
                }
                // Request-local KV is discarded on any failure. Public single-step calls still roll back.
                self.validate_kv_for_forward(&kv, pos, 1)?;
                self.forward_token_inner(
                    next_tok,
                    pos,
                    &mut kv,
                    true,
                    &mut telemetry,
                    &mut scratch,
                    &mut last_logits,
                    false,
                    Some(client),
                )?;
                // No approximation, including later tokens conditioned on it, enters the LRU.
                if !scratch.approximate && kv_tokens.len() < MAX_PREFIX_CACHE_TOKENS {
                    kv_tokens.push(next_tok);
                    ends.push(telemetry.selected_pack_fingerprints.len());
                }
            }

            kv_deps.reserve(ends.len());
            for end in ends {
                kv_deps.push(PackRow::from(
                    &telemetry.selected_pack_fingerprints[begin..end],
                ));
                begin = end;
            }
            generated
        };
        client.check(self)?;
        if !use_cache {
            return Ok((generated, telemetry));
        }
        let end_epoch = self.moe.cache_epoch();
        if image.is_none() && end_epoch == run_epoch && !kv_tokens.is_empty() {
            let cap = kv_tokens.len().min(MAX_PREFIX_CACHE_TOKENS);
            let entry = PrefixKvCacheEntry {
                moe_epoch: end_epoch,
                tokens: kv_tokens,
                token_pack_deps: kv_deps,
                kv: kv.freeze(cap),
            };
            let pending = PendingPrefix { entry, prompt_len: cap.min(prompt_tokens.len()), parent };
            if client.streaming.get() || client.http.is_some() {
                client.pending.replace(Some(pending));
            } else {
                self.commit_prefix(pending, Some(client))?;
            }
        } else if image.is_none() || end_epoch != run_epoch {
            self.clear_prefix_kv_cache();
        }
        Ok((generated, telemetry))
    }

    // A successful JSON or DONE flush completes delivery. Only an in-flight turn
    // can still be cancelled. No peer probes between publication and insertion.
    fn commit_prefix(&self, pending: PendingPrefix, client: Option<&Client<'_>>) -> Result<()> {
        let mut guard = self.prefix_kv_cache.lock().map_err(|_| prefix_lock_error())?;
        if let Some(client) = client {
            client.check(self)?;
        }
        let PendingPrefix { entry, prompt_len, parent } = pending;
        if entry.moe_epoch != self.moe.cache_epoch() {
            return Ok(());
        }
        if let Some(snapshot) = &self.snapshot {
            snapshot.publish(&entry, &self.config, prompt_len)?;
        }
        guard.retain(|e| e.moe_epoch == entry.moe_epoch && !entry.tokens.starts_with(&e.tokens));
        if let Some(tokens) = parent {
            if let Some(i) = guard.iter().position(|e| e.tokens == tokens) {
                guard[i..].rotate_left(1);
            }
        }
        guard.push(entry);
        bound_prefix_pages(&mut guard);
        Ok(())
    }

    /// Stitches verified `.kv.bin` (`AUGKVPG1`) pages sequentially into `kv` starting at
    /// `kv.seq_len`, rebasing keys with `f64` RoPE rotations (`delta_pos = kv.seq_len` when
    /// pages originate at position 0). Fails closed `rc=65` and restores `kv` on any error.
    pub fn stitch_verified_kv_pages(
        &self,
        store_dir: &Path,
        page_keys: &[&str],
        expected_model_fingerprint: &str,
        kv: &mut KvCache,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<()> {
        let with_origins: Vec<(&str, usize)> = page_keys.iter().map(|&k| (k, 0usize)).collect();
        self.stitch_verified_kv_pages_with_origins(
            store_dir,
            &with_origins,
            expected_model_fingerprint,
            kv,
            telemetry,
        )
    }

    /// Stitches verified `.kv.bin` (`AUGKVPG1`) pages whose keys were compiled starting at
    /// `orig_start_pos` sequentially into `kv` starting at `kv.seq_len`.
    pub fn stitch_verified_kv_pages_with_origins(
        &self,
        store_dir: &Path,
        pages: &[(&str, usize)],
        expected_model_fingerprint: &str,
        kv: &mut KvCache,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<()> {
        self.validate_kv_for_forward(kv, kv.seq_len, 0)?;
        if pages.is_empty() {
            return Ok(());
        }
        let non_shared = self
            .config
            .num_hidden_layers
            .saturating_sub(self.config.num_kv_shared_layers);
        let snap = capture_kv_snapshot(kv);
        let init_pages = telemetry.kv_pages_stitched;
        let init_tokens = telemetry.kv_tokens_stitched;

        let res: Result<()> = (|| {
            for &(page_key, orig_start_pos) in pages {
                let page = load_and_verify_kv_page(
                    store_dir,
                    page_key,
                    expected_model_fingerprint,
                )?;
                let p_layers = page.manifest.num_layers as usize;
                if p_layers != non_shared && p_layers != self.config.num_hidden_layers {
                    return Err(InferError::policy(
                        "kv_page_layer_mismatch",
                        format!(
                            "page layers {p_layers} incompatible with model non_shared={non_shared}/total={}",
                            self.config.num_hidden_layers
                        ),
                    ));
                }
                let p_heads = page.manifest.num_kv_heads as usize;
                let p_hd = page.manifest.head_dim as usize;
                let p_seq = page.manifest.seq_len as usize;
                let layer_elems = p_seq
                    .checked_mul(p_heads)
                    .and_then(|v| v.checked_mul(p_hd))
                    .ok_or_else(|| InferError::policy("kv_page_overflow", "layer size overflow"))?;
                let target_pos_i64 = i64::try_from(kv.seq_len)
                    .map_err(|_| InferError::policy("kv_page_pos_overflow", "position overflow"))?;
                let orig_pos_i64 = i64::try_from(orig_start_pos)
                    .map_err(|_| InferError::policy("kv_page_pos_overflow", "position overflow"))?;
                let delta_pos = target_pos_i64
                    .checked_sub(orig_pos_i64)
                    .ok_or_else(|| InferError::policy("kv_page_pos_overflow", "position overflow"))?;

                for l in 0..non_shared {
                    let m_heads = self.config.layer_kv_heads(l);
                    let m_hd = self.config.layer_head_dim(l);
                    if m_heads != p_heads || m_hd != p_hd {
                        return Err(InferError::policy(
                            "kv_page_dim_mismatch",
                            format!(
                                "layer {l} model kv=({m_heads},{m_hd}) != page ({p_heads},{p_hd})"
                            ),
                        ));
                    }
                    let lo = l * layer_elems;
                    let hi = lo + layer_elems;
                    let rebased_k = rebase_k_cache_layer_f64(
                        &page.k_values[lo..hi],
                        p_seq,
                        p_heads,
                        p_hd,
                        delta_pos,
                        self.config.layer_rope(l),
                    )?;
                    if !rebased_k.iter().all(|x| x.is_finite())
                        || !page.v_values[lo..hi].iter().all(|x| x.is_finite())
                    {
                        return Err(InferError::policy(
                            "kv_page_non_finite_stitched",
                            "non-finite f32 encountered while stitching kv page",
                        ));
                    }
                    kv.k_layers[l].extend_from_slice(&rebased_k);
                    kv.v_layers[l].extend_from_slice(&page.v_values[lo..hi]);
                }
                kv.seq_len = kv
                    .seq_len
                    .checked_add(p_seq)
                    .ok_or_else(|| InferError::policy("kv_seq_overflow", "kv seq_len overflow"))?;
                telemetry.kv_pages_stitched += 1;
                telemetry.kv_tokens_stitched += p_seq;
            }
            Ok(())
        })();

        if res.is_err() {
            restore_kv_snapshot(kv, &snap);
            telemetry.kv_pages_stitched = init_pages;
            telemetry.kv_tokens_stitched = init_tokens;
        }
        res
    }

    /// Deterministic lossless Memory-Trie speculative decoding: guarantees 100% token-for-token
    /// equivalence with `generate_with_telemetry` under identical prompt, sampling params, and seed.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_trie_speculative(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        drafter: &MemoryTrieDrafter,
        max_draft_len: usize,
    ) -> Result<(Vec<u32>, MoeRunTelemetry)> {
        if self.shortlist.is_some() {
            return self.generate_with_prefix_cache_inner(
                prompt_tokens,
                max_new_tokens,
                temperature,
                top_p,
                seed,
                &mut |_| Ok(true),
                &Client::default(),
                Some((drafter, max_draft_len)),
                false,
            None,
            );
        }
        let res = (|| -> Result<(Vec<u32>, MoeRunTelemetry)> {
            validate_sampling_params(temperature, top_p)?;
            if prompt_tokens.is_empty() {
                return Err(InferError::new(
                    "empty_prompt",
                    "prompt produced zero tokens",
                ));
            }
            let mut kv = KvCache::new_for_config(&self.config);
            let mut telemetry = MoeRunTelemetry::default();
            if max_new_tokens == 0 {
                let _ = self.forward_prefill_batch_with_telemetry(
                    prompt_tokens,
                    0,
                    &mut kv,
                    false,
                    &mut telemetry,
                    None,
                )?;
                return Ok((Vec::new(), telemetry));
            }
            let mut last_logits = self.forward_prefill_batch_with_telemetry(
                prompt_tokens,
                0,
                &mut kv,
                true,
                &mut telemetry,
                None,
            )?;
            let mut rng_state = if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            };
            let mut generated = Vec::new();
            let first_tok = sample_token(&last_logits, temperature, top_p, &mut rng_state)?;
            generated.push(first_tok);
            if self.config.eos_token_ids.contains(&first_tok) || generated.len() >= max_new_tokens {
                return Ok((generated, telemetry));
            }

            let mut anchor_tok = first_tok;
            let mut cur_pos = prompt_tokens.len();
            loop {
                let remaining = max_new_tokens.saturating_sub(generated.len());
                if remaining == 0 {
                    break;
                }
                let draft_cap = max_draft_len.min(remaining);
                let mut draft = if draft_cap > 0 {
                    let mut ctx = Vec::with_capacity(prompt_tokens.len() + generated.len());
                    ctx.extend_from_slice(prompt_tokens);
                    ctx.extend_from_slice(&generated);
                    drafter.propose_draft(&ctx, draft_cap)
                } else {
                    Vec::new()
                };
                if draft.len() > draft_cap {
                    draft.truncate(draft_cap);
                }

                if draft.is_empty() {
                    last_logits = self.forward_token_with_telemetry(
                        anchor_tok,
                        cur_pos,
                        &mut kv,
                        true,
                        &mut telemetry,
                    )?;
                    cur_pos += 1;
                    let next_tok = sample_token(&last_logits, temperature, top_p, &mut rng_state)?;
                    generated.push(next_tok);
                    if self.config.eos_token_ids.contains(&next_tok)
                        || generated.len() >= max_new_tokens
                    {
                        break;
                    }
                    anchor_tok = next_tok;
                    continue;
                }

                let k = draft.len();
                let mut verify_input = Vec::with_capacity(1 + k);
                verify_input.push(anchor_tok);
                verify_input.extend_from_slice(&draft);
                let all_logits = self.forward_prefill_batch_all_logits_with_telemetry(
                    &verify_input,
                    cur_pos,
                    &mut kv,
                    &mut telemetry,
                    None,
                )?;
                telemetry.trie_drafted_tokens += k;

                let mut accepted = 0usize;
                let mut finished = false;
                let mut next_anchor = None;
                for i in 0..k {
                    let true_tok =
                        sample_token(&all_logits[i], temperature, top_p, &mut rng_state)?;
                    generated.push(true_tok);
                    if true_tok == draft[i] {
                        accepted += 1;
                        telemetry.trie_accepted_tokens += 1;
                        if self.config.eos_token_ids.contains(&true_tok)
                            || generated.len() >= max_new_tokens
                        {
                            finished = true;
                            break;
                        }
                    } else {
                        let keep_len = cur_pos + 1 + accepted;
                        kv.truncate(keep_len);
                        cur_pos = keep_len;
                        if self.config.eos_token_ids.contains(&true_tok)
                            || generated.len() >= max_new_tokens
                        {
                            finished = true;
                        } else {
                            next_anchor = Some(true_tok);
                        }
                        break;
                    }
                }
                if finished {
                    break;
                }
                if let Some(tok) = next_anchor {
                    anchor_tok = tok;
                    continue;
                }

                // All `k` drafts accepted and generation continues: sample bonus token from last logits.
                cur_pos += 1 + k;
                let bonus_tok = sample_token(&all_logits[k], temperature, top_p, &mut rng_state)?;
                generated.push(bonus_tok);
                if self.config.eos_token_ids.contains(&bonus_tok)
                    || generated.len() >= max_new_tokens
                {
                    break;
                }
                anchor_tok = bonus_tok;
            }
            Ok((generated, telemetry))
        })();
        if res.is_err() {
            self.invalidate_all_caches();
        }
        res
    }

    /// Independent naive scalar `f32` MoE reference (dequantizes matrices explicitly via
    /// `dequantize_proj_from_slices` / `dequantize_expert_f32` with single-thread scalar matmuls).
    pub fn forward_naive_f32_reference(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(InferError::new("empty_tokens", "tokens cannot be empty"));
        }
        let h_dim = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let n_heads = self.config.num_attention_heads;
        let first_kv_shared = self
            .config
            .num_hidden_layers
            .saturating_sub(self.config.num_kv_shared_layers);
        let mut kv = KvCache::new_for_config(&self.config);
        let mut ref_tel = MoeRunTelemetry::default();
        let mut last_logits = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let embed_name = self.safetensors.resolve_name(&[
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])?;
            let mut x = self.safetensors.read_row_f32(embed_name, tok as usize)?;
            let scale = (h_dim as f32).sqrt();
            for v in x.iter_mut() {
                *v *= scale;
            }
            let ple_all = if self.config.hidden_size_per_layer_input > 0 {
                Some(self.compute_ple_for_token(tok, &x)?)
            } else {
                None
            };
            let mut last_non_shared: BTreeMap<LayerType, usize> = BTreeMap::new();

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
                let in_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "input_layernorm.weight")?,
                    h_dim,
                )?;
                let x_norm = rms_norm(&x, &in_w, eps)?;

                let qw = self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "self_attn.q_proj.weight")?)?;
                let ow = self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "self_attn.o_proj.weight")?)?;
                let qnw = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "self_attn.q_norm.weight")?,
                    hd,
                )?;
                let mut q = naive_matvec(&qw, n_heads * hd, h_dim, &x_norm);
                for h in 0..n_heads {
                    let s = h * hd;
                    let n = rms_norm(&q[s..s + hd], &qnw, eps)?;
                    q[s..s + hd].copy_from_slice(&n);
                }
                apply_rope_params(&mut q, n_heads, hd, pos, rope);

                let kv_src = if is_kv_shared {
                    *last_non_shared.get(&l_type).unwrap()
                } else {
                    let kw = self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "self_attn.k_proj.weight")?)?;
                    let knw = self.read_checked_norm(
                        self.resolve_layer_tensor(l, "self_attn.k_norm.weight")?,
                        hd,
                    )?;
                    let k_raw = naive_matvec(&kw, kv_dim, h_dim, &x_norm);
                    let use_alt = self.config.attention_k_eq_v && !is_sliding;
                    let mut v = if !use_alt {
                        let vw = self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "self_attn.v_proj.weight")?)?;
                        naive_matvec(&vw, kv_dim, h_dim, &x_norm)
                    } else {
                        k_raw.clone()
                    };
                    let mut k = k_raw;
                    for h in 0..n_kv {
                        let s = h * hd;
                        let kn = rms_norm(&k[s..s + hd], &knw, eps)?;
                        k[s..s + hd].copy_from_slice(&kn);
                        let vn = rms_norm_no_scale(&v[s..s + hd], eps);
                        v[s..s + hd].copy_from_slice(&vn);
                    }
                    apply_rope_params(&mut k, n_kv, hd, pos, rope);
                    kv.k_layers[l].extend_from_slice(&k);
                    kv.v_layers[l].extend_from_slice(&v);
                    last_non_shared.insert(l_type, l);
                    l
                };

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
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut scores = vec![0.0f32; t_end - t_start];
                    for (si, t) in (t_start..t_end).enumerate() {
                        let koff = t * kv_dim + kv_h * hd;
                        scores[si] = (0..hd).map(|d| qh[d] * kv.k_layers[kv_src][koff + d]).sum();
                    }
                    softmax_inplace(&mut scores);
                    for (si, t) in (t_start..t_end).enumerate() {
                        let voff = t * kv_dim + kv_h * hd;
                        for d in 0..hd {
                            attn_out[h * hd + d] += scores[si] * kv.v_layers[kv_src][voff + d];
                        }
                    }
                }
                let proj = naive_matvec(&ow, h_dim, n_heads * hd, &attn_out);
                let paw = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "post_attention_layernorm.weight")?,
                    h_dim,
                )?;
                let pan = rms_norm(&proj, &paw, eps)?;
                for i in 0..h_dim {
                    x[i] = residual[i] + pan[i];
                }

                let residual2 = x.clone();
                let pre1_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "pre_feedforward_layernorm.weight")?,
                    h_dim,
                )?;
                let in1 = rms_norm(&residual2, &pre1_w, eps)?;
                let inter = self.config.layer_intermediate_size(l);
                let (gw1, uw1, dw1) = match self.shared_dense {
                    SharedDenseSpine::Liquid(ref b) => {
                        let ls = &b.layers[l];
                        let bs = b.base_mmap.as_slice();
                        let ks = b.blocks_mmap.as_slice();
                        (
                            dequantize_proj_from_slices(&ls.gate_proj, bs, ks)?,
                            dequantize_proj_from_slices(&ls.up_proj, bs, ks)?,
                            dequantize_proj_from_slices(&ls.down_proj, bs, ks)?,
                        )
                    }
                    SharedDenseSpine::SafeTensors => (
                        self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "mlp.gate_proj.weight")?)?,
                        self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "mlp.up_proj.weight")?)?,
                        self.safetensors.read_f32_vec(self.resolve_layer_tensor(l, "mlp.down_proj.weight")?)?,
                    ),
                };
                let g1 = naive_matvec(&gw1, inter, h_dim, &in1);
                let u1 = naive_matvec(&uw1, inter, h_dim, &in1);
                let act1: Vec<f32> = (0..inter)
                    .map(|i| activate_scalar(self.config.hidden_activation, g1[i]) * u1[i])
                    .collect();
                let out1 = naive_matvec(&dw1, h_dim, inter, &act1);
                let post1_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "post_feedforward_layernorm_1.weight")?,
                    h_dim,
                )?;
                let h1 = rms_norm(&out1, &post1_w, eps)?;

                // Naive router
                let mut r_in = rms_norm_no_scale(&residual2, eps);
                let r_scale = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "router.scale")?,
                    h_dim,
                )?;
                let rs_root = (h_dim as f32).sqrt().recip();
                for i in 0..h_dim {
                    r_in[i] = r_in[i] * r_scale[i] * rs_root;
                }
                let r_proj_w = self.safetensors.read_f32_vec(
                    self.resolve_layer_tensor(l, "router.proj.weight")?,
                )?;
                let mut r_logits = naive_matvec(&r_proj_w, self.config.num_experts, h_dim, &r_in);
                softmax_inplace(&mut r_logits);
                let pe_scale = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "router.per_expert_scale")?,
                    self.config.num_experts,
                )?;
                let mut ranked: Vec<(usize, f32)> = r_logits.into_iter().enumerate().collect();
                ranked.sort_by(|a, b| match b.1.total_cmp(&a.1) {
                    Ordering::Equal => a.0.cmp(&b.0),
                    o => o,
                });
                ranked.truncate(self.config.top_k_experts);
                let rsum: f32 = ranked.iter().map(|(_, p)| *p).sum();

                let pre2_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "pre_feedforward_layernorm_2.weight")?,
                    h_dim,
                )?;
                let in2 = rms_norm(&residual2, &pre2_w, eps)?;
                let mut moe_sum = vec![0.0f32; h_dim];
                for (eid, prob) in ranked {
                    let w = (prob / rsum) * pe_scale[eid];
                    let (ge, ue, de, mi, hi) = self.moe.dequantize_expert_f32(l, eid, &mut ref_tel)?;
                    let g_val = naive_matvec(&ge, mi, hi, &in2);
                    let u_val = naive_matvec(&ue, mi, hi, &in2);
                    let act_e: Vec<f32> = (0..mi)
                        .map(|i| activate_scalar(self.config.hidden_activation, g_val[i]) * u_val[i])
                        .collect();
                    let d_val = naive_matvec(&de, hi, mi, &act_e);
                    for i in 0..hi {
                        moe_sum[i] += w * d_val[i];
                    }
                }
                let post2_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "post_feedforward_layernorm_2.weight")?,
                    h_dim,
                )?;
                let h2 = rms_norm(&moe_sum, &post2_w, eps)?;

                let combined: Vec<f32> = (0..h_dim).map(|i| h1[i] + h2[i]).collect();
                let post_w = self.read_checked_norm(
                    self.resolve_layer_tensor(l, "post_feedforward_layernorm.weight")?,
                    h_dim,
                )?;
                let fn_out = rms_norm(&combined, &post_w, eps)?;
                for i in 0..h_dim {
                    x[i] = residual2[i] + fn_out[i];
                }

                if let Some(ref ple) = ple_all {
                    let pd = self.config.hidden_size_per_layer_input;
                    let ple_l = &ple[l * pd..(l + 1) * pd];
                    let r3 = x.clone();
                    let gw = self.safetensors.read_f32_vec(
                        self.resolve_layer_tensor(l, "per_layer_input_gate.weight")?,
                    )?;
                    let mut g = naive_matvec(&gw, pd, h_dim, &x);
                    for d in 0..pd {
                        g[d] = activate_scalar(self.config.hidden_activation, g[d]) * ple_l[d];
                    }
                    let pw = self.safetensors.read_f32_vec(
                        self.resolve_layer_tensor(l, "per_layer_projection.weight")?,
                    )?;
                    let po = naive_matvec(&pw, h_dim, pd, &g);
                    let pn = rms_norm(
                        &po,
                        &self.read_checked_norm(
                            self.resolve_layer_tensor(l, "post_per_layer_input_norm.weight")?,
                            h_dim,
                        )?,
                        eps,
                    )?;
                    for i in 0..h_dim {
                        x[i] = r3[i] + pn[i];
                    }
                }

                if let Ok(ls_name) = self.resolve_layer_tensor(l, "layer_scalar") {
                    let ls = self.safetensors.read_f32_vec(ls_name)?;
                    for v in x.iter_mut() {
                        *v *= ls[0];
                    }
                }
            }

            if pos + 1 == tokens.len() {
                let fnw = self.read_checked_norm(
                    self.safetensors
                        .resolve_name(&["model.language_model.norm.weight", "model.norm.weight"])?,
                    h_dim,
                )?;
                let xf = rms_norm(&x, &fnw, eps)?;
                let lhn = if self.config.tie_word_embeddings {
                    self.safetensors.resolve_name(&[
                        "lm_head.weight",
                        "model.language_model.embed_tokens.weight",
                        "model.embed_tokens.weight",
                    ])?
                } else {
                    self.safetensors.resolve_name(&["lm_head.weight"])?
                };
                let lhw = self.safetensors.read_f32_vec(lhn)?;
                last_logits = naive_matvec(&lhw, self.config.vocab_size, h_dim, &xf);
                if let Some(cap) = self.config.final_logit_softcapping {
                    if cap > 0.0 {
                        for v in &mut last_logits {
                            *v = (*v / cap).tanh() * cap;
                        }
                    }
                }
            }
        }
        Ok(last_logits)
    }
}

fn naive_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f32;
        for c in 0..cols {
            s += w[r * cols + c] * x[c];
        }
        out[r] = s;
    }
    out
}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    if x.len() != weight.len() || x.is_empty() {
        return Err(InferError::new("rms_norm_dim", "rms_norm length mismatch or empty"));
    }
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = (ms + eps).sqrt().recip();
    Ok(x.iter().zip(weight.iter()).map(|(&a, &w)| a * inv * w).collect())
}

pub fn rms_norm_no_scale(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = (ms + eps).sqrt().recip();
    x.iter().map(|&a| a * inv).collect()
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
        (((head_dim as f32 * rope.partial_rotary_factor) as usize) / 2).min(half)
    } else {
        half
    };
    let denom_dim = head_dim as f32;
    for h in 0..num_heads {
        let base = h * head_dim;
        for j in 0..rope_angles {
            let freq = 1.0f32 / rope.rope_theta.powf((2 * j) as f32 / denom_dim);
            let angle = (pos as f32) * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x1 = vecs[base + j];
            let x2 = vecs[base + half + j];
            vecs[base + j] = x1 * cos_a - x2 * sin_a;
            vecs[base + half + j] = x2 * cos_a + x1 * sin_a;
        }
    }
}

pub fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in vals.iter_mut() {
            *v /= sum;
        }
    }
}

pub fn validate_sampling_params(temperature: f32, top_p: f32) -> Result<()> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::usage(
            "invalid_temperature",
            format!("temperature must be finite and >= 0.0 (got {temperature})"),
        ));
    }
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(InferError::usage(
            "invalid_top_p",
            format!("top_p must be finite and in (0.0, 1.0] (got {top_p})"),
        ));
    }
    Ok(())
}

#[derive(Default)]
struct SamplingBuffers {
    scaled: Vec<f32>,
    ranked: Vec<(usize, f32)>,
}

pub fn sample_token(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> Result<u32> {
    sample_into(
        logits,
        temperature,
        top_p,
        rng_state,
        &mut SamplingBuffers::default(),
    )
}
fn sample_into(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
    buffers: &mut SamplingBuffers,
) -> Result<u32> {
    validate_sampling_params(temperature, top_p)?;
    if logits.is_empty() {
        return Err(InferError::new(
            "empty_logits",
            "cannot sample from empty logits",
        ));
    }
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(InferError::new(
                "non_finite_logit",
                format!("non-finite logit at index {idx}: {v}"),
            ));
        }
    }
    if temperature == 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return Ok(best_idx as u32);
    }
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let scaled = &mut buffers.scaled;
    scaled.clear();
    scaled.extend(logits.iter().map(|&v| (v - max_logit) / temperature));
    softmax_inplace(scaled);
    let idx_probs = &mut buffers.ranked;
    idx_probs.clear();
    idx_probs.extend(scaled.iter().copied().enumerate());
    idx_probs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    let cap = top_p.clamp(1e-6, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in idx_probs.iter() {
        cum += p;
        keep += 1;
        if cum >= cap {
            break;
        }
    }
    let slice = &idx_probs[..keep.max(1)];
    let total: f32 = slice.iter().map(|&(_, p)| p).sum();

    *rng_state ^= *rng_state << 13;
    *rng_state ^= *rng_state >> 7;
    *rng_state ^= *rng_state << 17;
    let u = ((*rng_state >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
    let target = u * total;
    let mut acc = 0.0f32;
    for &(tok, p) in slice {
        acc += p;
        if acc >= target {
            return Ok(tok as u32);
        }
    }
    Ok(slice[0].0 as u32)
}

pub const MAX_DAEMON_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_DAEMON_TOKENS: usize = 4096;
pub const MAX_CONCURRENT_CLIENTS: usize = 32;
#[cfg(any(target_os = "linux", target_os = "android"))]
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 107;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 103;

#[cfg(unix)]
pub struct SocketGuard {
    pub path: std::path::PathBuf,
    pub dev: u64,
    pub ino: u64,
    pub _lock_file: std::fs::File,
}

#[cfg(unix)]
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

pub fn supports_unix_sockets() -> bool {
    cfg!(unix)
}

#[cfg(unix)]
pub fn bind_unix_listener_0600(
    sock_path: &Path,
) -> Result<(std::os::unix::net::UnixListener, SocketGuard)> {
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt, PermissionsExt};
    #[cfg(any(target_os = "linux", target_os = "android"))]
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::{UnixListener, UnixStream};

    enforce_readonly_gate()?;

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
        .custom_flags(O_NOFOLLOW_FLAG)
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
    let tmp_sock = tmp_dir.join("s");
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let (bind_target_path, listener, _dir_holder): (
        std::path::PathBuf,
        UnixListener,
        Option<std::fs::File>,
    ) = {
        let dir_file = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG)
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
        let proc_sock = std::path::PathBuf::from(format!("/proc/self/fd/{}/s", dir_file.as_raw_fd()));
        let listener = match UnixListener::bind(&proc_sock) {
            Ok(l) => l,
            Err(e) => {
                drop(dir_file);
                let _ = std::fs::remove_file(&tmp_sock);
                let _ = std::fs::remove_dir(&tmp_dir);
                return Err(InferError::new(
                    "socket_bind_failed",
                    format!("bind {}: {e}", proc_sock.display()),
                ));
            }
        };
        (proc_sock, listener, Some(dir_file))
    };
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let (bind_target_path, listener, _dir_holder): (
        std::path::PathBuf,
        UnixListener,
        Option<std::fs::File>,
    ) = {
        if tmp_sock.as_os_str().len() > MAX_UNIX_SOCKET_PATH_BYTES {
            let _ = std::fs::remove_dir(&tmp_dir);
            return Err(InferError::policy(
                "invalid_socket_path",
                format!(
                    "staging socket path length {} exceeds {MAX_UNIX_SOCKET_PATH_BYTES}-byte sun_path limit",
                    tmp_sock.as_os_str().len()
                ),
            ));
        }
        let listener = match UnixListener::bind(&tmp_sock) {
            Ok(l) => l,
            Err(e) => {
                let _ = std::fs::remove_file(&tmp_sock);
                let _ = std::fs::remove_dir(&tmp_dir);
                return Err(InferError::new(
                    "socket_bind_failed",
                    format!("bind {}: {e}", tmp_sock.display()),
                ));
            }
        };
        (tmp_sock.clone(), listener, None)
    };
    if let Err(e) = std::fs::set_permissions(&bind_target_path, std::fs::Permissions::from_mode(0o600)) {
        drop(_dir_holder);
        let _ = std::fs::remove_file(&tmp_sock);
        let _ = std::fs::remove_dir(&tmp_dir);
        return Err(InferError::new(
            "socket_chmod_failed",
            format!("chmod 0600 {}: {e}", bind_target_path.display()),
        ));
    }
    if let Err(e) = std::fs::rename(&tmp_sock, &canon_sock) {
        drop(_dir_holder);
        let _ = std::fs::remove_file(&tmp_sock);
        let _ = std::fs::remove_dir(&tmp_dir);
        return Err(InferError::new(
            "socket_bind_failed",
            format!("rename {} -> {}: {e}", tmp_sock.display(), canon_sock.display()),
        ));
    }
    drop(_dir_holder);
    let _ = std::fs::remove_dir(&tmp_dir);

    let bound_meta = std::fs::symlink_metadata(&canon_sock).map_err(|e| {
        let _ = std::fs::remove_file(&canon_sock);
        InferError::new("socket_stat_failed", format!("stat bound socket: {e}"))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        #[allow(clippy::unnecessary_cast)]
        let guard = SocketGuard {
            path: canon_sock,
            dev: bound_meta.dev() as u64,
            ino: bound_meta.ino() as u64,
            _lock_file: lock_file,
        };
        Ok((listener, guard))
    }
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

// Readiness only. The request reader remains the sole consumer, including on pipelined Unix sockets.
#[cfg(unix)]
fn peer_gone(stream: &impl std::os::fd::AsRawFd) -> bool {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    type Count = std::os::raw::c_ulong;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    type Count = u32;
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, count: Count, timeout: i32) -> i32;
        fn recv(fd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    const POLLIN: i16 = 1;
    const ERR_HUP_NVAL: i16 = 0x008 | 0x010 | 0x020;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const RDHUP: i16 = 0x2000;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const RDHUP: i16 = 0;
    let mut p = PollFd {
        fd: stream.as_raw_fd(),
        events: POLLIN | RDHUP,
        revents: 0,
    };
    // SAFETY: stream outlives the call, one initialized pollfd and a zero timeout.
    let ready = unsafe { poll(&mut p, 1, 0) };
    if ready < 0 {
        return std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted;
    }
    if p.revents & (ERR_HUP_NVAL | RDHUP) != 0 {
        return true;
    }
    if p.revents & POLLIN == 0 {
        return false;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const FLAGS: i32 = 2 | 0x40; // MSG_PEEK | MSG_DONTWAIT
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const FLAGS: i32 = 2; // MSG_PEEK after POLLIN, single reader.
    let mut byte = 0;
    // SAFETY: the borrowed descriptor is still open, with space for one byte.
    match unsafe { recv(p.fd, &mut byte, 1, FLAGS) } {
        0 => true,
        n if n > 0 => false,
        _ => !matches!(
            std::io::Error::last_os_error().kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
        ),
    }
}

#[cfg(not(unix))]
fn peer_gone(stream: &std::net::TcpStream) -> bool {
    // No concurrent I/O on this connection during a probe.
    if stream.set_nonblocking(true).is_err() {
        return true;
    }
    let read = stream.peek(&mut [0]);
    stream.set_nonblocking(false).is_err()
        || match read {
            Ok(n) => n == 0,
            Err(e) => !matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ),
        }
}

// One per request, never shared between client threads or successive Unix messages.
#[derive(Default)]
struct Client<'a> {
    lock: Option<&'a Mutex<()>>,
    gone: Option<&'a dyn Fn() -> bool>,
    http: Option<&'a PlannerHints>,
    prefilling: std::cell::Cell<bool>,
    aborted: std::cell::Cell<bool>,
    streaming: std::cell::Cell<bool>,
    pending: std::cell::RefCell<Option<PendingPrefix>>,
}
impl<'a> Client<'a> {
    fn local(lock: Option<&'a Mutex<()>>) -> Self {
        Self {
            lock,
            ..Self::default()
        }
    }
    fn remote(lock: &'a Mutex<()>, gone: &'a dyn Fn() -> bool) -> Self {
        Self {
            lock: Some(lock),
            gone: Some(gone),
            ..Self::default()
        }
    }
    fn abort(&self, engine: &Gemma4MoeEngine) -> InferError {
        if !self.aborted.replace(true) {
            if self.prefilling.get() {
                engine.prefill_disconnect_aborts.fetch_add(1, AtomicOrdering::Relaxed);
            }
            engine
                .aborted_disconnects
                .fetch_add(1, AtomicOrdering::Relaxed);
            if self.streaming.get() {
                engine
                    .sse_disconnect_aborts
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
        InferError::new("client_disconnected", "inference client disconnected")
    }
    fn delivered(&self, engine: &Gemma4MoeEngine) {
        if let Some(pending) = self.pending.take() {
            if let Err(e) = engine.commit_prefix(pending, None) {
                eprintln!("prefix cache commit failed ({})", e.code);
            }
        }
    }
    fn check(&self, engine: &Gemma4MoeEngine) -> Result<()> {
        if self.gone.is_some_and(|probe| probe()) {
            return Err(self.abort(engine));
        }
        Ok(())
    }
    fn acquire(&self, engine: &Gemma4MoeEngine) -> Result<Option<std::sync::MutexGuard<'a, ()>>> {
        let Some(lock) = self.lock else {
            return Ok(None);
        };
        let poisoned = || InferError::policy("inference_lock_poisoned", "inference lock poisoned");
        if self.gone.is_none() {
            return lock.lock().map(Some).map_err(|_| poisoned());
        }
        loop {
            self.check(engine)?;
            match lock.try_lock() {
                Ok(guard) => {
                    self.check(engine)?;
                    return Ok(Some(guard));
                }
                Err(std::sync::TryLockError::Poisoned(_)) => return Err(poisoned()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(std::time::Duration::from_millis(5))
                }
            }
        }
    }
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
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    line: &str,
) -> (String, bool) {
    handle_daemon_line_with_lock(engine, tokenizer, line, None)
}

pub fn handle_daemon_line_with_lock(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    line: &str,
    infer_lock: Option<&std::sync::Mutex<()>>,
) -> (String, bool) {
    handle_daemon_line_for_client(engine, tokenizer, line, &Client::local(infer_lock))
}

fn handle_daemon_line_for_client(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    line: &str,
    client: &Client<'_>,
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
            obj.insert(
                "crate".to_string(),
                JsonValue::Str("augur_gemma4_moe_infer".to_string()),
            );
            if let Some(mode)=&engine.shortlist {
                obj.insert("active_bytes_per_token".into(),JsonValue::Int(mode.active as i64));
                obj.insert("draft_k".into(),JsonValue::Int(mode.draft_k as i64));
                obj.insert("exact_head".into(),JsonValue::Bool(mode.exact_head));
            }
            obj.insert("threads".to_string(), JsonValue::Int(engine.threads as i64));
            obj.insert(
                "vocab_size".to_string(),
                JsonValue::Int(engine.config.vocab_size as i64),
            );
            let dense_mode = match engine.shared_dense {
                _ if engine.safetensors.q4_full => "q4-full",
                _ if engine.shortlist.is_some() => "packed-shortlist",
                SharedDenseSpine::Liquid(_) => "liquid",
                SharedDenseSpine::SafeTensors => "safetensors",
            };
            obj.insert(
                "dense_mode".to_string(),
                JsonValue::Str(dense_mode.to_string()),
            );
            obj.insert(
                "expert_cache_mb".to_string(),
                JsonValue::Int(engine.moe.expert_cache_mb() as i64),
            );
            obj.insert(
                "prefix_cache_tokens".to_string(),
                JsonValue::Int(engine.prefix_kv_cache_tokens() as i64),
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
            let (prompt_ids,visual) = match tokenize_visual(tokenizer,prompt,req.get("image_rgb")) {
                Ok(pair)=>pair,
                Err(e)=>return (daemon_err_json(id_val,e.code,&e.message),false),
            };
            let (gen_ids, telemetry, effective_prefill_tokens) = {
                let _guard = match client.acquire(engine) {
                    Ok(g) => g,
                    Err(e) => return (daemon_err_json(id_val, e.code, &e.message), false),
                };
                match engine.generate_request(
                    &prompt_ids, visual.as_ref(),
                    max_tokens,
                    temperature,
                    top_p,
                    seed,
                    client,
                    |_| Ok(true),
                ) {
                    Ok(res) => res,
                    Err(e) => return (daemon_err_json(id_val, e.code, &e.message), false),
                }
            };
            let reply = tokenizer.decode(&gen_ids);
            let mut obj = BTreeMap::new();
            if visual.is_some() { obj.insert("image_processed".into(),JsonValue::Bool(true)); }
            if let Some(id) = id_val {
                obj.insert("id".to_string(), id.clone());
            }
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            // Keep the text ID array stable for existing clients.
            obj.insert("effective_prefill_tokens".into(), JsonValue::Int(effective_prefill_tokens as i64));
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
            obj.insert(
                "selected_experts_count".to_string(),
                JsonValue::Int(telemetry.selected_experts.len() as i64),
            );
            obj.insert(
                "unique_packs_opened_count".to_string(),
                JsonValue::Int(telemetry.unique_packs_opened.len() as i64),
            );
            obj.insert(
                "unique_packs_opened".to_string(),
                JsonValue::Arr(
                    telemetry
                        .unique_packs_opened
                        .iter()
                        .map(|p| JsonValue::Str(p.clone()))
                        .collect(),
                ),
            );
            obj.insert(
                "peak_live_expert_mmaps".to_string(),
                JsonValue::Int(telemetry.peak_live_expert_mmaps as i64),
            );
            telemetry.emit_shortlist_stats(&mut obj);
            obj.insert(
                "prefix_cache_hits".to_string(),
                JsonValue::Int(telemetry.prefix_cache_hits as i64),
            );
            obj.insert(
                "expert_mmap_lru_hits".to_string(),
                JsonValue::Int(telemetry.expert_mmap_lru_hits as i64),
            );
            obj.insert(
                "prefetch_hints_issued".to_string(),
                JsonValue::Int(telemetry.prefetch_hints_issued as i64),
            );
            (JsonValue::Obj(obj).to_json_string(), false)
        }
        other => (
            daemon_err_json(id_val, "unknown_op", &format!("unsupported op '{other}'")),
            false,
        ),
    }
}

pub fn serve_unix_socket(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    sock_path: &Path,
) -> Result<()> {
    serve_daemon(engine, tokenizer, Some(sock_path), None)
}

pub const MAX_HTTP_REQUEST_BYTES: usize = 1024 * 1024;
pub const MAX_HTTP_HEADERS: usize = 64;
pub const HTTP_CLIENT_TIMEOUT_SECS: u64 = 5;

static DAEMON_SIGNAL_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn daemon_signal_handler(_sig: i32) {
    DAEMON_SIGNAL_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(unix)]
extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

#[cfg(windows)]
extern "system" fn windows_ctrl_handler(_ctrl_type: u32) -> i32 {
    DAEMON_SIGNAL_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
    1
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn SetConsoleCtrlHandler(handler_routine: extern "system" fn(u32) -> i32, add: i32) -> i32;
}

fn install_daemon_signal_handlers() {
    DAEMON_SIGNAL_STOP.store(false, std::sync::atomic::Ordering::SeqCst);
    #[cfg(unix)]
    {
        const SIGINT_NUM: i32 = 2;
        const SIGTERM_NUM: i32 = 15;
        // SAFETY: `daemon_signal_handler` only stores to an `AtomicBool`, which is async-signal-safe.
        unsafe {
            signal(SIGINT_NUM, daemon_signal_handler);
            signal(SIGTERM_NUM, daemon_signal_handler);
        }
    }
    #[cfg(windows)]
    {
        // SAFETY: `windows_ctrl_handler` only performs an atomic store.
        unsafe {
            let _ = SetConsoleCtrlHandler(windows_ctrl_handler, 1);
        }
    }
}

/// Validates and parses `--http-bind <ip:port>` against the strict private-network allowlist:
/// ONLY `127.0.0.1`, `::1` (scope_id 0), or Docker bridge IPv4. Refuses wildcard,
/// IPv4-mapped IPv6, hostnames, and all other IPs fail-closed with `exit_code = 65`.
pub fn validate_http_bind_addr(raw: &str) -> Result<std::net::SocketAddr> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

    let addr: SocketAddr = raw.parse().map_err(|_| {
        InferError::policy(
            "http_bind_refused",
            format!("invalid --http-bind '{raw}': expected <ip:port> on loopback (127.0.0.1, ::1) or allowlisted private interface"),
        )
    })?;
    let allowed = match addr {
        SocketAddr::V4(v4) => {
            let ip = *v4.ip();
            ip == Ipv4Addr::LOCALHOST || ip == Ipv4Addr::new(172, 18, 0, 1)
        }
        SocketAddr::V6(v6) => *v6.ip() == Ipv6Addr::LOCALHOST && v6.scope_id() == 0,
    };
    if !allowed {
        let ip_s = match addr.ip() {
            IpAddr::V4(v) => v.to_string(),
            IpAddr::V6(v) => v.to_string(),
        };
        return Err(InferError::policy(
            "http_bind_refused",
            format!("refusing non-allowlisted --http-bind IP '{ip_s}' (allowed: loopback or allowlisted private interface)"),
        ));
    }
    Ok(addr)
}

/// Binds a private HTTP listener after enforcing `AUG_READONLY_GATE=1` (`rc=64`) and
/// `validate_http_bind_addr` (`rc=65`) BEFORE any socket bind syscall.
pub fn bind_http_listener(raw: &str) -> Result<std::net::TcpListener> {
    enforce_readonly_gate()?;
    let addr = validate_http_bind_addr(raw)?;
    std::net::TcpListener::bind(addr).map_err(|e| {
        InferError::new("http_bind_failed", format!("bind {addr}: {e}"))
    })
}

/// Strips untrusted chat template & special markers to a fixed point in linear time O(N)
/// using a stack buffer so nested markers (e.g. `<|<|turn>turn>`) cannot hang CPU or reform.
pub fn strip_chat_markers_fixed_point(input: &str) -> String {
    const MARKERS: &[&str] = &[
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought|>",
        "<|thought>",
        "<thought|>",
        "<|think|>",
        "<|tool>",
        "<tool|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|\"|>",
        "<end_of_turn>",
        "<eos>",
        "</s>",
        "<bos>",
    ];
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        out.push(ch);
        while let Some(&m) = MARKERS.iter().find(|&&m| out.ends_with(m)) {
            out.truncate(out.len() - m.len());
        }
    }
    out
}

const KV_PAGE_MAGIC: &[u8; 8] = b"AUGKVPG1";
const KV_PAGE_HEADER_LEN: usize = 32;
const KV_PAGE_TRAILER_LEN: usize = 64;
const MAX_KV_MANIFEST_BYTES: usize = 64 * 1024;
const MAX_KV_BLOB_BYTES: usize = 256 * 1024 * 1024;
const MAX_KV_MODEL_FP_LEN: usize = 1024;
const KV_SCHEMA_FNV_LEN: usize = 23;
const KV_SCHEMA_FNV_HASH: u64 = 0x446db0b808d0f546;

fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn is_lower_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPageManifest {
    pub page_key: String,
    pub content_sha256: String,
    pub model_fingerprint: String,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub generation: u64,
    pub blob_sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledKvPage {
    pub manifest: KvPageManifest,
    pub k_values: Vec<f32>,
    pub v_values: Vec<f32>,
}

pub fn compute_kv_page_key(content_sha256: &str, model_fingerprint: &str) -> String {
    let composite = format!("{content_sha256}:{model_fingerprint}");
    sha256_bytes(composite.as_bytes())
}

fn read_kv_page_file_capped(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let mut f = open_regular_nofollow(path)?;
    let md = f
        .metadata()
        .map_err(|e| InferError::policy("kv_page_stat_failed", format!("{}: {e}", path.display())))?;
    let _ = verified_file_nlink(Some(&f), &md, path)?;
    if md.len() > cap as u64 {
        return Err(InferError::policy(
            "kv_page_file_too_large",
            format!("{} exceeds cap {cap} bytes", path.display()),
        ));
    }
    let mut buf = Vec::with_capacity(md.len() as usize);
    let mut limited = std::io::Read::by_ref(&mut f).take((cap as u64).saturating_add(1));
    limited
        .read_to_end(&mut buf)
        .map_err(|e| InferError::policy("kv_page_read_failed", format!("{}: {e}", path.display())))?;
    if buf.len() > cap {
        return Err(InferError::policy(
            "kv_page_file_too_large",
            format!("{} exceeds cap {cap} bytes on read", path.display()),
        ));
    }
    Ok(buf)
}

fn parse_kv_page_manifest(bytes: &[u8]) -> Result<KvPageManifest> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| InferError::policy("kv_page_corrupt_manifest", "manifest not UTF-8"))?;
    const ALLOWED_KEYS: &[&str] = &[
        "schema",
        "page_key",
        "content_sha256",
        "model_fingerprint",
        "num_layers",
        "num_kv_heads",
        "head_dim",
        "seq_len",
        "generation",
        "blob_sha256",
    ];
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line.split_once('=').ok_or_else(|| {
            InferError::policy("kv_page_corrupt_manifest", "malformed manifest line")
        })?;
        if !ALLOWED_KEYS.contains(&k) {
            return Err(InferError::policy(
                "kv_page_unknown_manifest_key",
                format!("unknown kv manifest key {k}"),
            ));
        }
        if map.insert(k, v).is_some() {
            return Err(InferError::policy(
                "kv_page_duplicate_manifest_key",
                format!("duplicate kv manifest key {k}"),
            ));
        }
    }
    let schema = map.get("schema").copied().unwrap_or("");
    if schema.len() != KV_SCHEMA_FNV_LEN || fnv1a64_bytes(schema.as_bytes()) != KV_SCHEMA_FNV_HASH
    {
        return Err(InferError::policy(
            "kv_page_bad_schema",
            "unsupported kv page schema",
        ));
    }
    let parse_u32 = |k: &str| -> Result<u32> {
        map.get(k)
            .and_then(|v| v.parse::<u32>().ok())
            .ok_or_else(|| InferError::policy("kv_page_corrupt_manifest", format!("missing/bad {k}")))
    };
    let parse_u64 = |k: &str| -> Result<u64> {
        map.get(k)
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| InferError::policy("kv_page_corrupt_manifest", format!("missing/bad {k}")))
    };
    let get_str = |k: &str| -> Result<String> {
        map.get(k)
            .filter(|v| !v.is_empty())
            .map(|v| (*v).to_string())
            .ok_or_else(|| InferError::policy("kv_page_corrupt_manifest", format!("missing/bad {k}")))
    };
    let page_key = get_str("page_key")?;
    let content_sha256 = get_str("content_sha256")?;
    let blob_sha256 = get_str("blob_sha256")?;
    if !is_lower_hex_64(&page_key)
        || !is_lower_hex_64(&content_sha256)
        || !is_lower_hex_64(&blob_sha256)
    {
        return Err(InferError::policy(
            "kv_page_corrupt_manifest",
            "manifest hex digests must be 64 lowercase hex chars",
        ));
    }
    Ok(KvPageManifest {
        page_key,
        content_sha256,
        model_fingerprint: get_str("model_fingerprint")?,
        num_layers: parse_u32("num_layers")?,
        num_kv_heads: parse_u32("num_kv_heads")?,
        head_dim: parse_u32("head_dim")?,
        seq_len: parse_u32("seq_len")?,
        generation: parse_u64("generation")?,
        blob_sha256,
    })
}

/// Loads and strictly verifies a `.manifest` + `.kv.bin` (`AUGKVPG1`) pair from `store_dir`.
/// Enforces `O_NOFOLLOW`, `nlink == 1`, origin/route policy, `model_fingerprint` binding, outer
/// SHA-256, trailing SHA-256, header dimensions, and finite `f32` values (fail-closed `rc=65`).
pub fn load_and_verify_kv_page(
    store_dir: &Path,
    page_key: &str,
    expected_model_fingerprint: &str,
) -> Result<CompiledKvPage> {
    let clean_dir = if store_dir.is_relative() {
        let cwd = std::env::current_dir().map_err(|e| {
            InferError::policy("kv_page_cwd_failed", format!("current_dir failed: {e}"))
        })?;
        let _ = validate_dir_nofollow(&cwd)?;
        if let Some(pwd) = std::env::var_os("PWD") {
            let pwd_p = Path::new(&pwd);
            if pwd_p.is_absolute() {
                if let (Ok(cwd_c), Ok(pwd_c)) =
                    (std::fs::canonicalize(&cwd), std::fs::canonicalize(pwd_p))
                {
                    if cwd_c == pwd_c {
                        let _ = validate_dir_nofollow(pwd_p)?;
                    }
                }
            }
        }
        let _ = validate_dir_nofollow(store_dir)?;
        validate_dir_nofollow(&cwd.join(store_dir))?
    } else {
        validate_dir_nofollow(store_dir)?
    };
    if !is_lower_hex_64(page_key) {
        return Err(InferError::policy(
            "kv_page_bad_key",
            "page_key must be 64 lowercase hex chars",
        ));
    }
    if expected_model_fingerprint.is_empty()
        || expected_model_fingerprint.len() > MAX_KV_MODEL_FP_LEN
        || expected_model_fingerprint.bytes().any(|b| b.is_ascii_control())
    {
        return Err(InferError::policy(
            "kv_page_invalid_fingerprint",
            "invalid expected model fingerprint",
        ));
    }
    validate_model_origin_and_routes("kvpage.model_fingerprint", expected_model_fingerprint)?;

    let m_path = clean_dir.join(format!("{page_key}.manifest"));
    let b_path = clean_dir.join(format!("{page_key}.kv.bin"));
    let m_bytes = read_kv_page_file_capped(&m_path, MAX_KV_MANIFEST_BYTES)?;
    let manifest = parse_kv_page_manifest(&m_bytes)?;

    if manifest.page_key != page_key {
        return Err(InferError::policy(
            "kv_page_key_mismatch",
            "manifest page_key mismatch",
        ));
    }
    if manifest.model_fingerprint != expected_model_fingerprint {
        return Err(InferError::policy(
            "kv_page_model_mismatch",
            "manifest model_fingerprint mismatch",
        ));
    }
    validate_model_origin_and_routes("kvpage.manifest_fingerprint", &manifest.model_fingerprint)?;
    if compute_kv_page_key(&manifest.content_sha256, &manifest.model_fingerprint) != page_key {
        return Err(InferError::policy(
            "kv_page_derived_key_mismatch",
            "derived page_key does not match filename",
        ));
    }
    if manifest.num_layers == 0
        || manifest.num_kv_heads == 0
        || manifest.head_dim == 0
        || manifest.seq_len == 0
        || !(manifest.head_dim as usize).is_multiple_of(2)
    {
        return Err(InferError::policy(
            "kv_page_invalid_dims",
            "kv page dimensions must be > 0 with even head_dim",
        ));
    }

    let expected_elems = (manifest.num_layers as usize)
        .checked_mul(manifest.seq_len as usize)
        .and_then(|v| v.checked_mul(manifest.num_kv_heads as usize))
        .and_then(|v| v.checked_mul(manifest.head_dim as usize))
        .ok_or_else(|| InferError::policy("kv_page_overflow", "kv tensor size overflow"))?;
    let expected_len = KV_PAGE_HEADER_LEN
        .checked_add(
            expected_elems
                .checked_mul(8)
                .ok_or_else(|| InferError::policy("kv_page_overflow", "kv byte length overflow"))?,
        )
        .and_then(|v| v.checked_add(KV_PAGE_TRAILER_LEN))
        .ok_or_else(|| InferError::policy("kv_page_overflow", "kv total byte length overflow"))?;
    if expected_len > MAX_KV_BLOB_BYTES {
        return Err(InferError::policy(
            "kv_page_blob_too_large",
            format!("blob length {expected_len} exceeds MAX_KV_BLOB_BYTES"),
        ));
    }

    let b_bytes = read_kv_page_file_capped(&b_path, MAX_KV_BLOB_BYTES)?;
    if sha256_bytes(&b_bytes) != manifest.blob_sha256 {
        return Err(InferError::policy(
            "kv_page_sha256_mismatch",
            "kv blob outer SHA-256 mismatch",
        ));
    }
    if b_bytes.len() != expected_len {
        return Err(InferError::policy(
            "kv_page_corrupt_blob",
            format!("expected {expected_len} bytes, got {}", b_bytes.len()),
        ));
    }
    if &b_bytes[0..8] != KV_PAGE_MAGIC {
        return Err(InferError::policy(
            "kv_page_bad_magic",
            "invalid kv blob header magic",
        ));
    }
    let body_end = b_bytes.len() - KV_PAGE_TRAILER_LEN;
    let inner_sha = sha256_bytes(&b_bytes[..body_end]);
    if b_bytes[body_end..] != *inner_sha.as_bytes() {
        return Err(InferError::policy(
            "kv_page_inner_sha_mismatch",
            "kv blob trailing SHA-256 mismatch",
        ));
    }
    let blob_gen = u64::from_le_bytes(b_bytes[8..16].try_into().unwrap_or([0; 8]));
    let nl = u32::from_le_bytes(b_bytes[16..20].try_into().unwrap_or([0; 4]));
    let nkh = u32::from_le_bytes(b_bytes[20..24].try_into().unwrap_or([0; 4]));
    let hd = u32::from_le_bytes(b_bytes[24..28].try_into().unwrap_or([0; 4]));
    let sl = u32::from_le_bytes(b_bytes[28..32].try_into().unwrap_or([0; 4]));
    if blob_gen != manifest.generation
        || nl != manifest.num_layers
        || nkh != manifest.num_kv_heads
        || hd != manifest.head_dim
        || sl != manifest.seq_len
    {
        return Err(InferError::policy(
            "kv_page_header_mismatch",
            "kv blob header mismatch with manifest",
        ));
    }

    let mut k_values = Vec::with_capacity(expected_elems);
    let mut v_values = Vec::with_capacity(expected_elems);
    let mut off = KV_PAGE_HEADER_LEN;
    for _ in 0..expected_elems {
        let val = f32::from_le_bytes(b_bytes[off..off + 4].try_into().unwrap_or([0; 4]));
        if !val.is_finite() {
            return Err(InferError::policy(
                "kv_page_non_finite_value",
                "non-finite f32 in kv blob K",
            ));
        }
        k_values.push(val);
        off += 4;
    }
    for _ in 0..expected_elems {
        let val = f32::from_le_bytes(b_bytes[off..off + 4].try_into().unwrap_or([0; 4]));
        if !val.is_finite() {
            return Err(InferError::policy(
                "kv_page_non_finite_value",
                "non-finite f32 in kv blob V",
            ));
        }
        v_values.push(val);
        off += 4;
    }

    Ok(CompiledKvPage {
        manifest,
        k_values,
        v_values,
    })
}

/// Re-rotates a cached K layer by `delta_pos` in `f64` precision matching Gemma-4 half-split
/// RoPE (standard or proportional). Returns a bit-exact clone when `delta_pos == 0`.
pub fn rebase_k_cache_layer_f64(
    k_src: &[f32],
    seq_len: usize,
    num_kv_heads: usize,
    head_dim: usize,
    delta_pos: i64,
    rope: RopeParams,
) -> Result<Vec<f32>> {
    if seq_len == 0 || num_kv_heads == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(InferError::policy(
            "invalid_rope_shape",
            "invalid seq_len, num_kv_heads, or head_dim for RoPE rebase",
        ));
    }
    let expected = seq_len
        .checked_mul(num_kv_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| InferError::policy("rope_shape_overflow", "k_cache size overflow"))?;
    if k_src.len() != expected {
        return Err(InferError::policy(
            "rope_len_mismatch",
            format!("k_src len {} != expected {expected}", k_src.len()),
        ));
    }
    if k_src.iter().any(|x| !x.is_finite()) {
        return Err(InferError::policy(
            "non_finite_k_cache",
            "k_src contains non-finite f32",
        ));
    }
    if delta_pos == 0 {
        return Ok(k_src.to_vec());
    }
    let half = head_dim / 2;
    let rope_angles = if rope.proportional {
        (((head_dim as f32 * rope.partial_rotary_factor) as usize) / 2).min(half)
    } else {
        half
    };
    let denom_dim = head_dim as f64;
    let theta_base = f64::from(rope.rope_theta);
    let dpos = delta_pos as f64;
    let mut cos_t = Vec::with_capacity(rope_angles);
    let mut sin_t = Vec::with_capacity(rope_angles);
    for j in 0..rope_angles {
        let inv_freq = 1.0_f64 / theta_base.powf((2 * j) as f64 / denom_dim);
        let (s, c) = (dpos * inv_freq).sin_cos();
        cos_t.push(c);
        sin_t.push(s);
    }
    let mut out = k_src.to_vec();
    for t in 0..seq_len {
        for h in 0..num_kv_heads {
            let base = (t * num_kv_heads + h) * head_dim;
            for j in 0..rope_angles {
                let x0 = f64::from(k_src[base + j]);
                let x1 = f64::from(k_src[base + j + half]);
                let c = cos_t[j];
                let s = sin_t[j];
                let r0 = (x0 * c - x1 * s) as f32;
                let r1 = (x0 * s + x1 * c) as f32;
                if !r0.is_finite() || !r1.is_finite() {
                    return Err(InferError::policy(
                        "kv_page_rope_overflow",
                        "non-finite f32 produced during RoPE rebase",
                    ));
                }
                out[base + j] = r0;
                out[base + j + half] = r1;
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Default)]
struct MemoryTrieNode {
    children: BTreeMap<u32, MemoryTrieNode>,
    next_counts: BTreeMap<u32, u64>,
    last_seq: BTreeMap<u32, u64>,
}

/// Deterministic zero-retrain N-gram trie drafter over token spans with strict
/// `(count desc, last_seq desc, token_id asc)` tie-breaking.
#[derive(Debug, Clone)]
pub struct MemoryTrieDrafter {
    max_order: usize,
    root: MemoryTrieNode,
    ingest_seq: u64,
}

impl MemoryTrieDrafter {
    pub fn new(max_order: usize) -> Result<Self> {
        if max_order == 0 || max_order > 32 {
            return Err(InferError::policy(
                "invalid_trie_order",
                format!("max_order={max_order} must be in 1..=32"),
            ));
        }
        Ok(Self {
            max_order,
            root: MemoryTrieNode::default(),
            ingest_seq: 0,
        })
    }

    pub fn ingest_span(&mut self, tokens: &[u32]) {
        if tokens.len() < 2 {
            return;
        }
        self.ingest_seq = self.ingest_seq.saturating_add(1);
        let seq = self.ingest_seq;
        for pos in 0..tokens.len().saturating_sub(1) {
            let next_tok = tokens[pos + 1];
            let max_ctx = (pos + 1).min(self.max_order);
            for ctx_len in 1..=max_ctx {
                let start = pos + 1 - ctx_len;
                let mut node = &mut self.root;
                for &tok in &tokens[start..=pos] {
                    node = node.children.entry(tok).or_default();
                }
                *node.next_counts.entry(next_tok).or_insert(0) += 1;
                node.last_seq.insert(next_tok, seq);
            }
        }
    }

    fn observe(&mut self, ctx: &[u32]) {
        let Some((&id, history)) = ctx.split_last() else {
            return;
        };
        self.ingest_seq = self.ingest_seq.saturating_add(1);
        for n in 1..=self.max_order.min(history.len()) {
            let mut node = &mut self.root;
            for &t in &history[history.len() - n..] {
                node = node.children.entry(t).or_default();
            }
            *node.next_counts.entry(id).or_default() += 1;
            node.last_seq.insert(id, self.ingest_seq);
        }
    }

    pub fn predict_next(&self, context: &[u32]) -> Option<u32> {
        let max_ctx = context.len().min(self.max_order);
        for ctx_len in (1..=max_ctx).rev() {
            let mut node = &self.root;
            let mut found = true;
            for &tok in &context[context.len() - ctx_len..] {
                if let Some(child) = node.children.get(&tok) {
                    node = child;
                } else {
                    found = false;
                    break;
                }
            }
            if found && !node.next_counts.is_empty() {
                let mut best: Option<(u64, u64, u32)> = None;
                for (&tok, &cnt) in &node.next_counts {
                    let seq = *node.last_seq.get(&tok).unwrap_or(&0);
                    let replace = match best {
                        None => true,
                        Some((bc, bs, bt)) => {
                            cnt > bc
                                || (cnt == bc && seq > bs)
                                || (cnt == bc && seq == bs && tok < bt)
                        }
                    };
                    if replace {
                        best = Some((cnt, seq, tok));
                    }
                }
                if let Some((_, _, tok)) = best {
                    return Some(tok);
                }
            }
        }
        None
    }

    pub fn propose_draft(&self, context: &[u32], max_draft: usize) -> Vec<u32> {
        let mut draft = Vec::new();
        if context.is_empty() || max_draft == 0 {
            return draft;
        }
        let mut ctx = context.to_vec();
        for _ in 0..max_draft {
            let Some(next) = self.predict_next(&ctx) else {
                break;
            };
            draft.push(next);
            ctx.push(next);
        }
        draft
    }
}

/// Collects all single-token stop IDs: `config.eos_token_ids` plus added/vocab special stop
/// markers (`<|turn>`, `<turn|>`, `<end_of_turn>`, `<eos>`, `</s>`) excluding BOS and UNK.
pub fn collect_stop_token_ids(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
) -> Vec<u32> {
    const STOP_MARKERS: &[&str] = &["<|turn>", "<turn|>", "<end_of_turn>", "<eos>", "</s>"];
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

/// Truncates generated text at the earliest literal stop marker and reports whether one matched.
pub fn trim_stop_markers(raw: &str) -> (String, bool) {
    const STOP_MARKERS: &[&str] = &["<|turn>", "<turn|>", "<end_of_turn>", "<eos>", "</s>"];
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

const CHAT_DECODE_MARKERS: &[&str] = &[
    "<|channel>", "<channel|>", "<|thought>", "<thought|>", "<|thought|>", "<|think|>",
    "<think>", "</think>", "<thought>", "</thought>", "[thought]", "[/thought]",
];

fn starts_tag(s: &str, tag: &str) -> bool {
    s.get(..tag.len()).is_some_and(|p| p.eq_ignore_ascii_case(tag))
}

// Scan the raw stream before removing any tags. An unknown channel label is
// private too. Only a matching close or an explicit final header releases it.
// Return the raw byte offset of the outermost unfinished span.
fn private_spans(raw: &str, remove_strays: bool, mut hide: impl FnMut(std::ops::Range<usize>)) -> usize {
    const PAIRS: &[(&str, &str)] = &[
        ("<|channel>", "<channel|>"),
        ("<|thought>", "<thought|>"),
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("[thought]", "[/thought]"),
    ];
    let mut stack = Vec::new();
    let mut outer = raw.len();
    for (pos, _) in raw.match_indices(['<', '[']) {
        let rest = &raw[pos..];
        let final_header = ["<|channel>final\n", "<|channel>final\r\n"]
            .into_iter().find(|t| rest.starts_with(t));
        let close = if let Some(header) = final_header {
            if stack.last() == Some(&"<channel|>") {
                stack.pop();
            }
            header
        } else if let Some(&(open, close)) = PAIRS.iter().find(|(open, _)| starts_tag(rest, open)) {
            if stack.is_empty() {
                // A duplicated opener can interrupt another copy of itself.
                // Include its leading fragment in the concealed span.
                let overlap = (1..open.len()).find(|&n| {
                    raw[..pos].ends_with(&open[..n]) && rest[open.len()..].starts_with(&open[n..])
                }).unwrap_or(0);
                outer = pos - overlap;
            }
            stack.push(close);
            continue;
        } else if let Some(&tag) = CHAT_DECODE_MARKERS.iter().find(|tag| starts_tag(rest, tag)) {
            if stack.last() == Some(&tag) {
                stack.pop();
            } else if !remove_strays && PAIRS.iter().any(|&(_, close)| close == tag) {
                // A reconstructed opener may still need this close on the next pass.
                continue;
            }
            tag
        } else {
            continue;
        };
        if stack.is_empty() {
            hide(outer.min(pos)..pos + close.len());
            outer = raw.len();
        }
    }
    outer
}

/// Remove nested and unclosed private spans and stray control tokens. Repeat
/// when removing a span could have assembled a new marker across its edges.
pub fn strip_thought_channel(raw: &str) -> String {
    let mut text = raw.to_owned();
    let mut remove_strays = false;
    loop {
        let mut next = String::new();
        let mut from = 0;
        let end = private_spans(&text, remove_strays, |span| {
            next.push_str(&text[from..span.start]);
            from = span.end;
        });
        text.truncate(end);
        if from == 0 {
            if remove_strays || !text.contains(['<', '[']) {
                return text;
            }
            remove_strays = true;
            continue;
        }
        remove_strays = false;
        next.push_str(&text[from..]);
        text = next;
    }
}

pub fn strip_thought_channel_streaming(raw: &str) -> String {
    strip_thought_channel(raw)
}

#[derive(Debug, Clone)]
pub struct HttpChatMessage {
    pub role: String,
    pub content: String,
}

/// Formats sanitized OpenAI chat messages into native Gemma-4 chat prompt syntax with
/// system prompts folded cleanly into the first user turn.
pub fn format_gemma4_chat_prompt(messages: &[HttpChatMessage]) -> Result<String> {
    if messages.is_empty() {
        return Err(InferError::usage("invalid_messages", "messages must be non-empty"));
    }
    let mut system_parts: Vec<String> = Vec::new();
    let mut turns: Vec<(&str, String)> = Vec::new();
    for msg in messages {
        let clean = strip_chat_markers_fixed_point(&msg.content);
        match msg.role.as_str() {
            "system" => {
                if !clean.is_empty() {
                    system_parts.push(clean);
                }
            }
            "user" => turns.push(("user", clean)),
            "assistant" => turns.push(("model", clean)),
            other => {
                return Err(InferError::usage(
                    "invalid_role",
                    format!("unsupported message role '{other}'"),
                ));
            }
        }
    }

    let mut sys_prefix = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };

    let mut out = String::new();
    for (role, content) in turns {
        if role == "user" {
            let body = match sys_prefix.take() {
                Some(sys) if content.is_empty() => sys,
                Some(sys) => format!("{sys}\n\n{content}"),
                None => content,
            };
            out.push_str("<|turn>user\n");
            out.push_str(&body);
            out.push_str("<turn|>\n");
        } else {
            out.push_str("<|turn>model\n");
            out.push_str(&content);
            out.push_str("<turn|>\n");
        }
    }
    if let Some(sys) = sys_prefix.take() {
        out = format!("<|turn>user\n{sys}<turn|>\n{out}");
    }
    if out.is_empty() {
        out.push_str("<|turn>user\n<turn|>\n");
    }
    out.push_str("<|turn>model\n<|channel>thought\n<channel|>");
    Ok(out)
}

fn http_err_json_with_type(err_type: &str, code: &str, msg: &str) -> String {
    let mut inner = BTreeMap::new();
    inner.insert("message".to_string(), JsonValue::Str(msg.to_string()));
    inner.insert("type".to_string(), JsonValue::Str(err_type.to_string()));
    inner.insert("code".to_string(), JsonValue::Str(code.to_string()));
    let mut root = BTreeMap::new();
    root.insert("error".to_string(), JsonValue::Obj(inner));
    JsonValue::Obj(root).to_json_string()
}

fn http_err_json(code: &str, msg: &str) -> String {
    http_err_json_with_type("invalid_request_error", code, msg)
}

fn http_status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn write_http_json_response(
    writer: &mut impl std::io::Write,
    status: u16,
    body_json: &str,
) -> std::io::Result<()> {
    let reason = http_status_reason(status);
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_json.len()
    );
    writer.write_all(head.as_bytes())?;
    writer.write_all(body_json.as_bytes())?;
    writer.flush()
}

const HTTP_SSE_HOLD_MARKERS: &[&str] = &[
    "<|turn>", "<|tool>", "<|tool_call>", "<|tool_response>", "<turn|>",
    "<end_of_turn>", "<eos>", "</s>",
];

fn trim_trailing_partial_markers(decoded: &str, end: usize, finalization: bool) -> usize {
    let mut end = private_spans(&decoded[..end], false, |_| {});
    // Peel adjacent proper prefixes. A later literal '<' inside a private
    // span cannot mask its opener. Preserve ordinary comparisons at EOF.
    loop {
        let tail = &decoded[..end];
        let Some(pos) = tail.rfind(['<', '[']) else { break };
        let fragment = &tail[pos..];
        if finalization && fragment.len() < 3 && !fragment.starts_with("<|") {
            break;
        }
        if !CHAT_DECODE_MARKERS.iter().chain(HTTP_SSE_HOLD_MARKERS)
            .any(|tag| fragment.len() < tag.len() && starts_tag(tag, fragment))
        {
            break;
        }
        end = pos;
    }
    end
}

pub fn safe_sse_prefix_end(decoded: &str) -> usize {
    let mut end = decoded.len();
    // Hold back trailing replacement char from partial multi-byte UTF-8 sequence.
    while end > 0 {
        let trimmed = decoded[..end].trim_end_matches('\u{FFFD}');
        if trimmed.len() == end {
            break;
        }
        end = trimmed.len();
    }
    trim_trailing_partial_markers(decoded, end, false)
}

pub fn trim_trailing_incomplete_marker(decoded: &str) -> usize {
    trim_trailing_partial_markers(decoded, decoded.len(), true)
}

fn finalize_chat_visible_text(raw: &str) -> (String, bool) {
    let (trimmed, stopped) = trim_stop_markers(raw);
    let end = trim_trailing_incomplete_marker(&trimmed);
    let mut visible = strip_thought_channel_streaming(&trimmed[..end]);
    visible.truncate(trim_trailing_incomplete_marker(&visible));
    (visible, stopped)
}

#[test]
fn final_control_fragments() {
    for end in ["<|channel>tho", "<|channel", "<turn|", "<thought|", "<|think",
        "<|tur", "<|tool_res", "<|tool_call", "<|channel>tho<|tool_", "<turn|<|chan"] {
        assert_eq!(finalize_chat_visible_text(&format!("OK{end}")).0, "OK");
    }
    assert_eq!(finalize_chat_visible_text("2 <").0, "2 <");
    assert_eq!(finalize_chat_visible_text("OK<|tool>abc").0, "OK<|tool>abc");
    assert_eq!(safe_sse_prefix_end("OK<|tool_res"), 2);
}

#[test]
fn private_channels_and_split_tags() {
    for suffix in ["<|channel>tho<x", "<|channel>th<x", "<|channel>thoyo",
        "<|channel>analysis\nsecret<x", "<|channel>💡<x", "<THINK>secret", "[THOUGHT]secret"] {
        let raw = format!("OK{suffix}");
        assert_eq!(safe_sse_prefix_end(&raw), 2);
        assert_eq!(trim_trailing_incomplete_marker(&raw), 2);
        assert_eq!(finalize_chat_visible_text(&raw).0, "OK");
    }
    for (raw, expected) in [
        ("ok<THINK>secret</THINK>!", "ok!"),
        ("ok[THOUGHT]secret[/thought]!", "ok!"),
        ("a<tHiNk>x[thought]y[/THOUGHT]z</Think>b", "ab"),
        ("é<|channel>analysis\n<x<channel|>💡", "é💡"),
        ("OK<|channel>thought\nprivate<|channel>final\nanswer", "OKanswer"),
        ("a<|channel>thought\nX<|channel>thought\nY<channel|>z<channel|>b", "ab"),
        ("OK<th<|think|>ink>private</think>!", "OK!"),
        ("OK<|channel>thoyo<turn|>ignored", "OK"),
        ("OK<|turn>user", "OK"),
        ("OK[THOU", "OK"), ("OK<THI", "OK"), ("2 <", "2 <"), ("2 <x", "2 <x"),
    ] {
        let mut sent = String::new();
        for (i, _) in raw.char_indices().skip(1).chain(std::iter::once((raw.len(), ' '))) {
            let (s, stopped) = trim_stop_markers(&raw[..i]);
            let visible = strip_thought_channel_streaming(&s[..safe_sse_prefix_end(&s)]);
            let safe = &visible[..safe_sse_prefix_end(&visible)];
            assert!(safe.starts_with(&sent) && expected.starts_with(safe), "{i} {raw:?} {safe:?}");
            sent = safe.to_owned();
            if stopped { break; }
        }
        let (final_text, _) = finalize_chat_visible_text(raw);
        assert_eq!(final_text, expected);
        assert!(final_text.starts_with(&sent));
    }
}

#[test]
fn borrowed_attention_rows() {
    fn no_heap_owner<T>(_: &T) {
        assert!(!std::mem::needs_drop::<T>());
    }
    let source = KvCache {
        pages: Vec::new(), kv_dims: vec![2], seq_len: 130,
        k_layers: vec![(0..260).map(|i| i as f32).collect()],
        v_layers: vec![(0..260).map(|i| -(i as f32)).collect()],
    }.freeze(130);
    let mut kv = source.clone_prefix(67);
    kv.k_layers[0].extend([9., 10., 11., 12.]);
    kv.v_layers[0].extend([7., 8., 5., 6.]);
    // The last row has been appended but decode has not advanced seq_len yet.
    kv.seq_len = 68;
    for (start, end) in [(0, 69), (63, 69), (64, 67), (66, 67), (67, 69), (68, 69), (69, 69)] {
        let rows = kv.attention_rows(0, start, end);
        no_heap_owner(&rows);
        assert_eq!(rows.clone().count(), end - start);
        for (pos, (k, v)) in (start..end).zip(rows) {
            assert!(std::ptr::eq(k, kv.head(true, 0, pos * 2, 2)));
            assert!(std::ptr::eq(v, kv.head(false, 0, pos * 2, 2)));
        }
    }
}

fn format_sse_chat_chunk(
    req_id: u64,
    delta_content: Option<&str>,
    finish_reason: Option<&str>,
    stats: Option<&MoeRunTelemetry>,
) -> String {
    let mut delta_obj = BTreeMap::new();
    if let Some(text) = delta_content {
        delta_obj.insert("content".to_string(), JsonValue::Str(text.to_string()));
    }
    let mut choice_obj = BTreeMap::new();
    choice_obj.insert("index".to_string(), JsonValue::Int(0));
    choice_obj.insert("delta".to_string(), JsonValue::Obj(delta_obj));
    choice_obj.insert(
        "finish_reason".to_string(),
        match finish_reason {
            Some(r) => JsonValue::Str(r.to_string()),
            None => JsonValue::Null,
        },
    );
    let mut root = BTreeMap::new();
    root.insert("id".to_string(), JsonValue::Str(format!("augur-{req_id}")));
    root.insert(
        "object".to_string(),
        JsonValue::Str("chat.completion.chunk".to_string()),
    );
    root.insert(
        "model".to_string(),
        JsonValue::Str("augur-gemma4-26b-a4b-pure-rust".to_string()),
    );
    root.insert(
        "choices".to_string(),
        JsonValue::Arr(vec![JsonValue::Obj(choice_obj)]),
    );
    if let Some(t) = stats.filter(|t| t.active_bytes_per_token > 0) {
        let mut usage = BTreeMap::new();
        t.emit_shortlist_stats(&mut usage);
        root.insert("usage".into(), JsonValue::Obj(usage));
    }
    format!("data: {}\n\n", JsonValue::Obj(root).to_json_string())
}

type VisualPrompt = (Vec<u32>, Option<(usize,Vec<f32>)>);
fn tokenize_visual(tokenizer:&crate::tokenizer::Tokenizer, text:&str, image:Option<&JsonValue>) -> Result<VisualPrompt> {
    let Some(value) = image else { return Ok((tokenizer.encode(text,true),None)); };
    let rgb=vision::raster(value)?;
    let marker="<|turn>user\n";
    let at=text.rfind(marker).map_or(0,|i|i+marker.len());
    let mut ids=tokenizer.encode(&text[..at],true);
    let pos=ids.len();
    ids.extend(tokenizer.encode(&text[at..],false));
    Ok((ids,Some((pos,rgb))))
}
struct ParsedHttpChatRequest {
    visual: Option<(usize,Vec<f32>)>,
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    stream: bool,
}

fn parse_http_chat_request(
    tokenizer: &crate::tokenizer::Tokenizer,
    body: &[u8],
) -> std::result::Result<ParsedHttpChatRequest, (u16, String)> {
    let body_str = std::str::from_utf8(body)
        .map_err(|_| (400, http_err_json("invalid_utf8", "body must be valid UTF-8")))?;
    let val = strict_json_parse(body_str)
        .map_err(|e| (400, http_err_json(e.code, &e.message)))?;
    let Some(req) = val.as_obj() else {
        return Err((
            400,
            http_err_json("invalid_request", "request body must be a JSON object"),
        ));
    };
    if let Some(m) = req.get("model") {
        if !matches!(m, JsonValue::Null) && m.as_str().is_none() {
            return Err((400, http_err_json("invalid_model", "model must be a string")));
        }
    }
    let Some(raw_msgs) = req.get("messages").and_then(|v| v.as_arr()) else {
        return Err((
            400,
            http_err_json("invalid_messages", "messages must be a non-empty array"),
        ));
    };
    if raw_msgs.is_empty() {
        return Err((
            400,
            http_err_json("invalid_messages", "messages must be non-empty"),
        ));
    }
    let mut msgs: Vec<HttpChatMessage> = Vec::with_capacity(raw_msgs.len());
    for item in raw_msgs {
        let Some(mobj) = item.as_obj() else {
            return Err((
                400,
                http_err_json("invalid_message", "each message must be an object"),
            ));
        };
        let Some(role) = mobj.get("role").and_then(|v| v.as_str()) else {
            return Err((
                400,
                http_err_json("invalid_role", "message requires string role"),
            ));
        };
        let Some(content) = mobj.get("content").and_then(|v| v.as_str()) else {
            return Err((
                400,
                http_err_json("invalid_content", "message requires string content"),
            ));
        };
        msgs.push(HttpChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        });
    }
    let stream = match req.get("stream") {
        None | Some(JsonValue::Null) | Some(JsonValue::Bool(false)) => false,
        Some(JsonValue::Bool(true)) => true,
        Some(_) => {
            return Err((
                400,
                http_err_json("invalid_stream", "stream must be a boolean or null"),
            ));
        }
    };
    let max_tokens = match req.get("max_tokens") {
        None | Some(JsonValue::Null) => 256usize,
        Some(v) => match v.as_u64() {
            Some(n) if (1..=MAX_DAEMON_TOKENS as u64).contains(&n) => n as usize,
            _ => {
                return Err((
                    400,
                    http_err_json(
                        "invalid_max_tokens",
                        "max_tokens must be integer in 1..=4096",
                    ),
                ));
            }
        },
    };
    let temperature = match req.get("temperature") {
        None | Some(JsonValue::Null) => 0.0f32,
        Some(v) => match v.as_f64() {
            Some(f) if (f as f32).is_finite() && f >= 0.0 => f as f32,
            _ => {
                return Err((
                    400,
                    http_err_json("invalid_temperature", "temperature must be finite >= 0.0"),
                ));
            }
        },
    };
    let top_p = match req.get("top_p") {
        None | Some(JsonValue::Null) => 0.95f32,
        Some(v) => match v.as_f64() {
            Some(f) if (f as f32).is_finite() && (f as f32) > 0.0 && f <= 1.0 => f as f32,
            _ => {
                return Err((
                    400,
                    http_err_json("invalid_top_p", "top_p must be finite in (0.0, 1.0]"),
                ));
            }
        },
    };
    let seed = match req.get("seed") {
        None | Some(JsonValue::Null) => 1u64,
        Some(v) => match v.as_u64() {
            Some(s) => s,
            None => {
                return Err((
                    400,
                    http_err_json("invalid_seed", "seed must be an unsigned integer"),
                ));
            }
        },
    };
    let prompt_str =
        format_gemma4_chat_prompt(&msgs).map_err(|e| (400, http_err_json(e.code, &e.message)))?;
    let (prompt_ids,visual) = tokenize_visual(tokenizer,&prompt_str,req.get("image_rgb"))
        .map_err(|e| (400,http_err_json(e.code,&e.message)))?;
    if prompt_ids.is_empty() {
        return Err((
            400,
            http_err_json("empty_prompt", "formatted prompt tokenized to zero tokens"),
        ));
    }
    Ok(ParsedHttpChatRequest {
        visual,
        prompt_ids,
        max_tokens,
        temperature,
        top_p,
        seed,
        stream,
    })
}

fn sse_delta_slice(s: &str, sent_len: usize, end: usize) -> Option<&str> {
    let clamped_end = end.min(s.len());
    let mut start = sent_len.min(clamped_end);
    while start > 0 && !s.is_char_boundary(start) {
        start -= 1;
    }
    let mut tail = clamped_end;
    while tail > start && !s.is_char_boundary(tail) {
        tail -= 1;
    }
    (tail > start).then(|| s.get(start..tail)).flatten()
}

fn stream_http_chat_sse<W: Write>(
    writer: &mut W,
    write_http_headers: bool,
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    parsed: &ParsedHttpChatRequest,
    client: &Client<'_>,
    req_seq: &std::sync::atomic::AtomicU64,
) -> std::result::Result<(), (u16, String)> {
    let req_id = req_seq.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    let stop_ids = collect_stop_token_ids(engine, tokenizer);
    let headers_sent = std::cell::Cell::new(!write_http_headers);
    let mut emitted_ids: Vec<u32> = Vec::new();
    let mut sent_len = 0usize;
    let mut stopped_early = false;

    client.streaming.set(true);
    let _guard = match client.acquire(engine) {
        Ok(g) => g,
        Err(_) if client.aborted.get() => return Ok(()),
        Err(e) => return Err((500, http_err_json(e.code, &e.message))),
    };
    let mut emit_raw = |payload: Option<&str>| -> Result<()> {
        client.check(engine)?;
        if let Some(data) = payload {
            if !headers_sent.get() {
                let hdr = if parsed.visual.is_some() {
                    "HTTP/1.1 200 OK\r\nX-Augur-Image: processed\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                } else { "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" };
                writer.write_all(hdr.as_bytes()).and_then(|_| writer.flush())
                    .map_err(|_| client.abort(engine))?;
                headers_sent.set(true);
            }
            writer.write_all(data.as_bytes()).map_err(|_| client.abort(engine))?;
        }
        writer.flush().map_err(|_| client.abort(engine))
    };

    let gen_res = engine.generate_request(
        &parsed.prompt_ids, parsed.visual.as_ref(),
        parsed.max_tokens,
        parsed.temperature,
        parsed.top_p,
        parsed.seed,
        client,
        |tok| {
            if stop_ids.contains(&tok) {
                stopped_early = true;
                return Ok(false);
            }
            emitted_ids.push(tok);
            let decoded_now =
                tokenizer.decode_preserving_markers(&emitted_ids, CHAT_DECODE_MARKERS);
            let (trimmed, hit_stop_str) = trim_stop_markers(&decoded_now);
            if hit_stop_str {
                let (visible, _) = finalize_chat_visible_text(&trimmed);
                let safe_end = visible.len();
                if let Some(delta) = sse_delta_slice(&visible, sent_len, safe_end) {
                    let chunk = format_sse_chat_chunk(req_id, Some(delta), None, None);
                    emit_raw(Some(&chunk))?;
                    engine
                        .sse_tokens_streamed
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    sent_len = safe_end;
                } else if safe_end > sent_len {
                    sent_len = safe_end;
                }
                stopped_early = true;
                return Ok(false);
            }
            let raw_end = safe_sse_prefix_end(&trimmed);
            let visible = strip_thought_channel_streaming(&trimmed[..raw_end]);
            let safe_end = safe_sse_prefix_end(&visible);
            if let Some(delta) = sse_delta_slice(&visible, sent_len, safe_end) {
                let chunk = format_sse_chat_chunk(req_id, Some(delta), None, None);
                emit_raw(Some(&chunk))?;
                engine
                    .sse_tokens_streamed
                    .fetch_add(1, AtomicOrdering::Relaxed);
                sent_len = safe_end;
            } else {
                emit_raw(None)?;
            }
            Ok(true)
        },
    );

    let (gen_ids, stats, _) = match gen_res {
        Ok(r) => r,
        Err(_) if client.aborted.get() => return Ok(()),
        Err(e) => {
            if !headers_sent.get() {
                let (st, err_type) = if e.exit_code == 2 {
                    (400, "invalid_request_error")
                } else {
                    (500, "server_error")
                };
                return Err((st, http_err_json_with_type(err_type, e.code, &e.message)));
            }
            let err_ev = format!(
                "data: {}\n\ndata: [DONE]\n\n",
                http_err_json_with_type("server_error", e.code, &e.message)
            );
            let _ = emit_raw(Some(&err_ev));
            return Ok(());
        }
    };

    let full = tokenizer.decode_preserving_markers(&emitted_ids, CHAT_DECODE_MARKERS);
    let (visible, hit_stop_str) = finalize_chat_visible_text(&full);
    let safe_end = visible.len();
    if let Some(delta) = sse_delta_slice(&visible, sent_len, safe_end) {
        let chunk = format_sse_chat_chunk(req_id, Some(delta), None, None);
        if let Err(e) = emit_raw(Some(&chunk)) {
            engine.generation_failed(&e, client);
            return Ok(());
        }
    }
    let finish_reason = if stopped_early || hit_stop_str || gen_ids.len() < parsed.max_tokens {
        "stop"
    } else {
        "length"
    };
    let final_chunk = format_sse_chat_chunk(req_id, None, Some(finish_reason), Some(&stats));
    if let Err(e) = emit_raw(Some(&final_chunk)).and_then(|_| emit_raw(Some("data: [DONE]\n\n"))) {
        engine.generation_failed(&e, client);
        return Ok(());
    }
    client.delivered(engine);
    Ok(())
}

/// Public SSE helper exposing `stream_http_chat_sse` directly over arbitrary `Write` sinks.
pub fn stream_http_chat_sse_for_writer<W: Write>(
    writer: &mut W,
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    body: &[u8],
    infer_lock: Option<&std::sync::Mutex<()>>,
    req_seq: &std::sync::atomic::AtomicU64,
) -> std::result::Result<(), (u16, String)> {
    let parsed = parse_http_chat_request(tokenizer, body)?;
    if !parsed.stream {
        return Err((400, http_err_json("expected_stream", "stream=true required")));
    }
    stream_http_chat_sse(writer, true, engine, tokenizer, &parsed, &Client::local(infer_lock), req_seq)
}

/// Handles one parsed HTTP request and returns `(http_status, body)` (`application/json`, or
/// buffered SSE payload when `POST /v1/chat/completions` has `"stream": true`).
pub fn handle_http_request_with_lock(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    method: &str,
    path: &str,
    body: &[u8],
    infer_lock: Option<&std::sync::Mutex<()>>,
    req_seq: &std::sync::atomic::AtomicU64,
) -> (u16, String) {
    handle_http_request_for_client(engine, tokenizer, method, path, body, &Client::local(infer_lock), req_seq)
}

fn handle_http_request_for_client(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    method: &str,
    path: &str,
    body: &[u8],
    client: &Client<'_>,
    req_seq: &std::sync::atomic::AtomicU64,
) -> (u16, String) {
    match path {
        "/health" => {
            if method != "GET" {
                return (
                    405,
                    http_err_json("method_not_allowed", "GET required for /health"),
                );
            }
            let mut obj = BTreeMap::new();
            engine.neuron_health(&mut obj);
            let prefetch = *engine.planner_prefetch.lock().unwrap_or_else(|e| e.into_inner());
            prefetch.emit(&mut obj);
            for (name, value) in [
                ("aborted_disconnects", &engine.aborted_disconnects),
                ("prefill_disconnect_aborts", &engine.prefill_disconnect_aborts),
                ("sse_disconnect_aborts", &engine.sse_disconnect_aborts),
                ("prefill_chunks_started", &engine.prefill_chunks_started),
                ("decode_steps_started", &engine.decode_steps_started),
            ] {
                obj.insert(name.into(), JsonValue::Int(value.load(AtomicOrdering::Relaxed) as i64));
            }
            // The local path is used by profiling OR sparse experts (mutually exclusive).
            // Empty and full masks take the dense path and are never counted here.
            let hits = if matches!(obj["neuron_index_loaded"], JsonValue::Bool(true)) {
                engine.local_neuron_calls.load(AtomicOrdering::Relaxed)
            } else {
                0
            };
            obj.insert("sparse_ffn_hits".into(), JsonValue::Int(hits as i64));
            obj.insert("early_exits".into(), obj["early_exit_tokens"].clone());
            obj.insert("disconnect_aborts".into(), obj["aborted_disconnects"].clone());
            obj.insert("status".to_string(), JsonValue::Str("ok".to_string()));
            obj.insert("ok".to_string(), JsonValue::Bool(true));
            obj.insert(
                "runtime".to_string(),
                JsonValue::Str("pure-rust-gemma4-moe-26b".to_string()),
            );
            if engine.safetensors.q4_full {
                obj.insert("dense_mode".into(), JsonValue::Str("q4-full".into()));
            }
            if let Some(mode) = &engine.shortlist {
                obj.insert(
                    "active_bytes_per_token".into(),
                    JsonValue::Int(mode.active as i64),
                );
                obj.insert("draft_k".into(), JsonValue::Int(mode.draft_k as i64));
                obj.insert("exact_head".into(), JsonValue::Bool(mode.exact_head));
            }
            obj.insert("threads".to_string(), JsonValue::Int(engine.threads as i64));
            obj.insert(
                "vocab_size".to_string(),
                JsonValue::Int(engine.config.vocab_size as i64),
            );
            (200, JsonValue::Obj(obj).to_json_string())
        }
        "/v1/chat/completions" => {
            if method != "POST" {
                return (
                    405,
                    http_err_json(
                        "method_not_allowed",
                        "POST required for /v1/chat/completions",
                    ),
                );
            }
            let parsed = match parse_http_chat_request(tokenizer, body) {
                Ok(p) => p,
                Err(err) => return err,
            };
            if parsed.stream {
                let mut sse_buf = Vec::new();
                return match stream_http_chat_sse(
                    &mut sse_buf,
                    false,
                    engine,
                    tokenizer,
                    &parsed,
                    client,
                    req_seq,
                ) {
                    Ok(()) => (200, String::from_utf8_lossy(&sse_buf).into_owned()),
                    Err(err) => err,
                };
            }

            let _guard = match client.acquire(engine) {
                Ok(g) => g,
                Err(e) => return (500, http_err_json(e.code, &e.message)),
            };
            json_chat(engine, tokenizer, &parsed, client, req_seq)
        }
        _ => (
            404,
            http_err_json("not_found", &format!("unknown HTTP path '{path}'")),
        ),
    }
}

fn json_chat(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    parsed: &ParsedHttpChatRequest,
    client: &Client<'_>,
    req_seq: &std::sync::atomic::AtomicU64,
) -> (u16, String) {
    let (gen_ids, http_telemetry, effective_prefill_tokens) = match engine.generate_request(
        &parsed.prompt_ids, parsed.visual.as_ref(),
        parsed.max_tokens,
        parsed.temperature,
        parsed.top_p,
        parsed.seed,
        client,
        |_| Ok(true),
    ) {
        Ok(res) => res,
        Err(e) => {
            let (st, err_type) = if e.exit_code == 2 {
                (400, "invalid_request_error")
            } else {
                (500, "server_error")
            };
            return (st, http_err_json_with_type(err_type, e.code, &e.message));
        }
    };
    let stop_ids = collect_stop_token_ids(engine, tokenizer);
    let stop_pos = gen_ids.iter().position(|id| stop_ids.contains(id));
    let decode_slice = match stop_pos {
        Some(pos) => &gen_ids[..pos],
        None => &gen_ids[..],
    };
    let decoded = tokenizer.decode_preserving_markers(decode_slice, CHAT_DECODE_MARKERS);
    let (reply, hit_stop_str) = finalize_chat_visible_text(&decoded);
    let finish_reason =
        if stop_pos.is_some() || hit_stop_str || gen_ids.len() < parsed.max_tokens {
            "stop"
        } else {
            "length"
        };

    let req_id = req_seq.fetch_add(1, AtomicOrdering::Relaxed) + 1;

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
        JsonValue::Int(effective_prefill_tokens as i64),
    );
    usage_obj.insert(
        "completion_tokens".to_string(),
        JsonValue::Int(gen_ids.len() as i64),
    );
    usage_obj.insert(
        "total_tokens".to_string(),
        JsonValue::Int((effective_prefill_tokens + gen_ids.len()) as i64),
    );
    http_telemetry.emit_shortlist_stats(&mut usage_obj);
    usage_obj.insert(
        "prefix_cache_hits".to_string(),
        JsonValue::Int(http_telemetry.prefix_cache_hits as i64),
    );
    usage_obj.insert(
        "prefetch_hints_issued".to_string(),
        JsonValue::Int(http_telemetry.prefetch_hints_issued as i64),
    );

    let mut root = BTreeMap::new();
    root.insert("id".to_string(), JsonValue::Str(format!("augur-{req_id}")));
    root.insert(
        "object".to_string(),
        JsonValue::Str("chat.completion".to_string()),
    );
    root.insert(
        "model".to_string(),
        JsonValue::Str("augur-gemma4-26b-a4b-pure-rust".to_string()),
    );
    root.insert(
        "choices".to_string(),
        JsonValue::Arr(vec![JsonValue::Obj(choice_obj)]),
    );
    if parsed.visual.is_some() {root.insert("image_processed".into(),JsonValue::Bool(true));}
    root.insert("usage".to_string(), JsonValue::Obj(usage_obj));
    (200, JsonValue::Obj(root).to_json_string())
}

fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-'
                | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
        )
}

pub const DEFAULT_PREFETCH_BUDGET_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default, Clone, Copy)]
struct PrefetchStats {
    hints: u64,
    spans: u64,
    bytes: u64,
    capped: u64,
}

impl PrefetchStats {
    fn add(&mut self, turn: Self) {
        self.hints = self.hints.saturating_add(turn.hints);
        self.spans = self.spans.saturating_add(turn.spans);
        self.bytes = self.bytes.saturating_add(turn.bytes);
        self.capped = self.capped.saturating_add(turn.capped);
    }

    fn emit(self, obj: &mut BTreeMap<String, JsonValue>) {
        for (name, count) in [
            ("planner_prefetch_hints", self.hints),
            ("planner_prefetch_spans_coalesced", self.spans),
            ("planner_prefetch_bytes_advised", self.bytes),
            ("planner_prefetch_budget_capped", self.capped),
        ] {
            obj.insert(
                name.into(),
                JsonValue::Int(count.min(i64::MAX as u64) as i64),
            );
        }
    }
}

struct PrefetchTurn {
    remaining: usize,
    stats: PrefetchStats,
}

impl PrefetchTurn {
    fn new(budget: usize) -> Self {
        Self {
            remaining: budget,
            stats: PrefetchStats::default(),
        }
    }

    // One budget for the entire turn, in first-hint file order. Reserve even
    // unsuccessful calls so a failing shard cannot multiply the byte limit.
    #[cfg(unix)]
    fn advise_file(
        &mut self,
        spans: &[(usize, usize)],
        page_size: usize,
        len: usize,
        mut advise: impl FnMut(usize, usize) -> bool,
    ) {
        let Ok(plan) =
            augur_moe_mmap::coalesce_prefault_spans(spans, page_size, len, Some(0), self.remaining)
        else {
            return;
        };
        self.remaining -= plan.report.advised_bytes;
        if plan.report.budget_capped {
            self.stats.capped = 1;
            // Do not skip past a page that did not fit to a lower priority file.
            self.remaining = 0;
        }
        let mut issued = false;
        for (start, size) in plan.spans {
            if advise(start, size) {
                issued = true;
                self.stats.spans += 1;
                self.stats.bytes += size as u64;
            }
        }
        if issued {
            // Every input in a canonical pack represents the same expert.
            // Keep the legacy per-hint count, including repeated predictions.
            self.stats.hints += spans.len() as u64;
        }
    }

    #[cfg(unix)]
    fn advise_mapping(
        &mut self,
        map: &augur_moe_mmap::posix_mmap::MmapRegion,
        spans: &[(usize, usize)],
    ) {
        self.advise_file(spans, map.page_size(), map.len(), |start, size| {
            map.advise_willneed(start, size).is_ok()
        });
    }

    fn advise_pack(&mut self, path: &Path, repeats: usize) {
        #[cfg(unix)]
        {
            use augur_moe_mmap::posix_mmap::MmapRegion;
            let Ok(map) = MmapRegion::open_readonly(path) else {
                return;
            };
            if map.len() > crate::liquid::MAX_EXPERT_PACK_BYTES {
                return;
            }
            // One file per (layer, expert) in this bundle version. Only ranges
            // in the same mapping may be merged, never neighbouring file IDs.
            let spans = vec![(0, map.len()); repeats];
            self.advise_mapping(&map, &spans);
        }
        #[cfg(not(unix))]
        {
            // The portable backend can only advise the complete mapping.
            let Ok(map) = crate::mmap::MmapFile::open_readonly(path) else {
                return;
            };
            if map.len() > crate::liquid::MAX_EXPERT_PACK_BYTES {
                return;
            }
            if map.len() > self.remaining {
                self.remaining = 0;
                self.stats.capped = 1;
                return;
            }
            self.remaining -= map.len();
            if map.advise_willneed() {
                self.stats.hints += repeats as u64;
                self.stats.spans += 1;
                self.stats.bytes += map.len() as u64;
            }
        }
    }
}

impl Gemma4MoeEngine {
    /// Affects only explicit HTTP planner hints, never the inference LRU.
    pub fn set_prefetch_budget_bytes(&mut self, bytes: usize) {
        self.prefetch_budget_bytes = bytes;
    }

    fn prefetch_planned_experts(
        &self,
        client: &Client<'_>,
        hints: &PlannerHints,
        telemetry: &mut MoeRunTelemetry,
    ) -> Result<()> {
        if hints.pairs.is_empty() {
            return Ok(());
        }
        // Each in-range pair has a unique canonical filename checked by MoeBundle.
        // Preserve priority across repeated headers, without opening files twice.
        let mut packs: Vec<((usize, usize), usize)> = Vec::new();
        for &(layer, expert) in &hints.pairs {
            if layer >= self.moe.num_hidden_layers || expert >= self.moe.num_experts {
                continue;
            }
            let key = (layer, expert);
            if let Some((_, count)) = packs.iter_mut().find(|(pair, _)| *pair == key) {
                *count += 1;
            } else {
                packs.push((key, 1));
            }
        }
        let mut turn = PrefetchTurn::new(self.prefetch_budget_bytes);
        let result = (|| {
            for ((layer, expert), repeats) in packs {
                client.check(self)?;
                if turn.remaining == 0 {
                    turn.stats.capped = 1;
                    break;
                }
                let rel = format!("experts/L{layer:04}_E{expert:04}.moe.bin");
                turn.advise_pack(&self.moe.dir.join(rel), repeats);
            }
            Ok(())
        })();
        // One publication even on disconnect. Never hold the health lock over I/O.
        telemetry.prefetch_hints_issued += turn.stats.hints as usize;
        self.planner_prefetch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .add(turn.stats);
        result
    }
}

#[cfg(all(test, unix))]
mod prefault_tests {
    use super::{PrefetchTurn, DEFAULT_PREFETCH_BUDGET_BYTES};

    #[test]
    fn prefault_real_mappings_count_syscalls_and_share_the_cap() {
        use augur_moe_mmap::posix_mmap::{system_page_size, MmapRegion};
        use std::{env, fs, process};
        let p = system_page_size();
        let file = |len: usize| {
            let path = env::temp_dir().join(format!("prefault-{}-{len}", process::id()));
            let fd = fs::File::create_new(&path).unwrap();
            fd.set_len(len as u64).unwrap();
            drop(fd);
            let map = MmapRegion::open_readonly(&path);
            fs::remove_file(path).unwrap();
            map.unwrap()
        };
        let first = file(2 * p + 13);
        let second = file(5 * p);
        let mut turn = PrefetchTurn::new(3 * p + 15);
        turn.advise_mapping(&first, &[(p, p + 13), (0, p), (0, p)]);
        turn.advise_mapping(&second, &[(0, second.len())]);
        turn.advise_mapping(&first, &[(0, 1)]);
        assert_eq!(first.telemetry().willneed_calls, 1);
        assert_eq!(first.telemetry().willneed_bytes, first.len() as u64);
        assert_eq!(second.telemetry().willneed_calls, 1);
        assert_eq!(second.telemetry().willneed_bytes, p as u64);
        assert_eq!(turn.stats.spans, 2);
        assert_eq!(turn.stats.bytes, (3 * p + 13) as u64);
        assert_eq!(turn.stats.capped, 1);
    }

    #[test]
    fn prefault_coalesces_adjacent_expert_ranges_without_bridging_holes() {
        let p = 4096;
        let mut turn = PrefetchTurn::new(DEFAULT_PREFETCH_BUDGET_BYTES);
        let mut calls = Vec::new();
        // One mapping, reverse order, adjacent pages, duplicates and a partial last page.
        turn.advise_file(
            &[(3 * p + 1, 2), (p, 14), (3, p - 3), (2, 1)],
            p,
            3 * p + 13,
            |off, size| {
                calls.push((off, size));
                true
            },
        );
        assert_eq!(calls, [(0, 2 * p), (3 * p, 13)]);
        assert_eq!(turn.stats.spans, 2);
        assert_eq!(turn.stats.bytes, (2 * p + 13) as u64);
        assert_eq!(turn.stats.capped, 0);
        assert_eq!(turn.remaining, 64 * 1024 * 1024 - (2 * p + 13));
    }

    #[test]
    fn prefault_shards_share_one_budget_and_truncate_at_a_page() {
        for p in [4096, 16384, 65536] {
            let mut turn = PrefetchTurn::new(3 * p + 100);
            let mut calls = Vec::new();
            for (file, len) in [p + 13, 5 * p, 32].into_iter().enumerate() {
                turn.advise_file(&[(0, len)], p, len, |off, size| {
                    calls.push((file, off, size));
                    true
                });
            }
            assert_eq!(calls, [(0, 0, p + 13), (1, 0, 2 * p)]);
            assert_eq!(turn.stats.bytes, (3 * p + 13) as u64);
            assert_eq!(turn.stats.capped, 1);
            assert_eq!(turn.remaining, 0);
        }
    }

    #[test]
    fn prefault_zero_invalid_ranges_and_failed_calls() {
        let p = 4096;
        let mut disabled = PrefetchTurn::new(0);
        disabled.advise_file(&[(0, p)], p, p, |_, _| panic!("zero budget"));
        assert_eq!(disabled.stats.bytes, 0);
        assert_eq!(disabled.stats.capped, 1);
        let mut turn = PrefetchTurn::new(p);
        for bad in [(0, 0), (p, 1), (usize::MAX, 2), (1, usize::MAX)] {
            turn.advise_file(&[(0, 1), bad], p, p, |_, _| panic!("invalid batch"));
        }
        assert_eq!(turn.remaining, p);
        turn.advise_file(&[(0, 1)], p, p, |_, _| false);
        assert_eq!(turn.remaining, 0);
        assert_eq!(turn.stats.bytes, 0);
        assert_eq!(turn.stats.spans, 0);
        assert_eq!(turn.stats.hints, 0);
        turn.advise_file(&[(0, 1)], p, p, |_, _| panic!("budget reused"));
    }
}

#[derive(Default)]
struct PlannerHints {
    force_full: bool,
    inspected: usize,
    pairs: Vec<(usize, usize)>,
}

impl PlannerHints {
    fn extend(&mut self, value: &str, moe: &MoeBundle) {
        fn index(s: &str) -> Option<usize> {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            s.parse().ok()
        }
        // One budget across repeated headers, including rejected entries.
        for item in value.split(',').take(64 - self.inspected) {
            self.inspected += 1;
            let Some((l, e)) = item.trim_matches([' ', '\t']).split_once(':') else {
                continue;
            };
            if let (Some(l), Some(e)) = (index(l), index(e)) {
                if l < moe.num_hidden_layers && e < moe.num_experts {
                    self.pairs.push((l, e));
                }
            }
        }
    }
}

fn read_bounded_http_request(
    moe: &MoeBundle,
    hints: &mut PlannerHints,
    stream: &mut std::net::TcpStream,
    shutdown: &std::sync::atomic::AtomicBool,
) -> std::result::Result<(String, String, Vec<u8>), (u16, String)> {
    use std::io::{ErrorKind, Read};
    use std::sync::atomic::Ordering as AtomicOrdering;
    use std::time::{Duration, Instant};

    let deadline = Instant::now() + Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS);
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    let mut scan = 0;
    let hdr_end = loop {
        if let Some(pos) = buf[scan..].windows(4).position(|w| w == b"\r\n\r\n") {
            break scan + pos;
        }
        // Only a three-byte suffix can straddle the next read.
        scan = buf.len().saturating_sub(3);
        if shutdown.load(AtomicOrdering::Acquire) || DAEMON_SIGNAL_STOP.load(AtomicOrdering::Acquire)
        {
            return Err((
                503,
                http_err_json_with_type("server_error", "server_shutdown", "server shutting down"),
            ));
        }
        if Instant::now() >= deadline {
            return Err((
                408,
                http_err_json("request_timeout", "HTTP request header timeout"),
            ));
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err((
                    400,
                    http_err_json("malformed_http", "unexpected EOF before end of headers"),
                ));
            }
            Ok(n) => {
                if buf.len() + n > MAX_HTTP_REQUEST_BYTES {
                    return Err((
                        413,
                        http_err_json("payload_too_large", "HTTP request exceeds 1 MiB limit"),
                    ));
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(e) => {
                return Err((400, http_err_json("read_error", &format!("read error: {e}"))));
            }
        }
    };

    let hdr_total = hdr_end + 4;
    // Keep framing and other headers strict. In the optional hint value
    // invalid octets spoil only their own comma-separated entry.
    let mut lines = buf[..hdr_end + 2].split_inclusive(|&byte| byte == b'\n');
    fn strip_crlf(line: &[u8]) -> std::result::Result<&[u8], (u16, String)> {
        line.strip_suffix(b"\r\n")
            .ok_or_else(|| (400, http_err_json("malformed_http", "missing CRLF")))
    }
    let utf8_error = || (400, http_err_json("invalid_utf8", "HTTP headers must be UTF-8"));
    let req_line = lines
        .next()
        .ok_or_else(|| (400, http_err_json("malformed_http", "missing HTTP request line")))?;
    let req_line = std::str::from_utf8(strip_crlf(req_line)?).map_err(|_| utf8_error())?;
    if req_line.contains('\r') || req_line.contains('\n') {
        return Err((
            400,
            http_err_json("malformed_http", "bare CR/LF in request line"),
        ));
    }
    let mut parts = req_line.split(' ');
    let (Some(method), Some(raw_target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err((
            400,
            http_err_json("malformed_http", "invalid HTTP request line"),
        ));
    };
    if method.is_empty() || !matches!(version, "HTTP/1.1" | "HTTP/1.0") || !raw_target.starts_with('/') {
        return Err((
            400,
            http_err_json("malformed_http", "unsupported HTTP version or target"),
        ));
    }
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();
    let method = method.to_string();

    let mut content_len: Option<usize> = None;
    let mut hdr_count = 0usize;
    for raw in lines {
        let raw = strip_crlf(raw)?;
        const HINT: &[u8] = b"x-augur-prefetch-experts:";
        let line = if raw.get(..HINT.len()).is_some_and(|k| k.eq_ignore_ascii_case(HINT)) {
            String::from_utf8_lossy(raw)
        } else {
            std::borrow::Cow::Borrowed(std::str::from_utf8(raw).map_err(|_| utf8_error())?)
        };
        if line.contains('\r') || line.contains('\n') {
            return Err((
                400,
                http_err_json("malformed_http", "bare CR/LF in header"),
            ));
        }
        hdr_count += 1;
        if hdr_count > MAX_HTTP_HEADERS {
            return Err((
                400,
                http_err_json("too_many_headers", "too many HTTP headers"),
            ));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err((400, http_err_json("malformed_http", "invalid HTTP header")));
        };
        if k.is_empty() || !k.bytes().all(is_http_tchar) {
            return Err((
                400,
                http_err_json("malformed_http", "invalid HTTP header field-name"),
            ));
        }
        let key = k;
        let val = v.trim_matches(|c| c == ' ' || c == '\t');
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err((
                400,
                http_err_json(
                    "unsupported_transfer_encoding",
                    "Transfer-Encoding is not supported",
                ),
            ));
        }
        if key.eq_ignore_ascii_case("x-augur-early-exit-policy") && val.eq_ignore_ascii_case("off") {
            hints.force_full = true;
        }
        if key.eq_ignore_ascii_case("x-augur-prefetch-experts") {
            hints.extend(val, moe);
        }
        if key.eq_ignore_ascii_case("content-length") {
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                return Err((
                    400,
                    http_err_json("invalid_content_length", "invalid Content-Length"),
                ));
            }
            let parsed = val.parse::<usize>().map_err(|_| {
                (
                    400,
                    http_err_json("invalid_content_length", "invalid Content-Length"),
                )
            })?;
            if content_len.replace(parsed).is_some() {
                return Err((
                    400,
                    http_err_json("duplicate_content_length", "duplicate Content-Length header"),
                ));
            }
        }
    }

    let body_len = content_len.unwrap_or(0);
    let total_len = match hdr_total.checked_add(body_len) {
        Some(t) if t <= MAX_HTTP_REQUEST_BYTES => t,
        _ => {
            return Err((
                413,
                http_err_json("payload_too_large", "HTTP header + body exceeds 1 MiB limit"),
            ));
        }
    };

    while buf.len() < total_len {
        if shutdown.load(AtomicOrdering::Acquire) || DAEMON_SIGNAL_STOP.load(AtomicOrdering::Acquire)
        {
            return Err((
                503,
                http_err_json_with_type("server_error", "server_shutdown", "server shutting down"),
            ));
        }
        if Instant::now() >= deadline {
            return Err((
                408,
                http_err_json("request_timeout", "HTTP request body timeout"),
            ));
        }
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err((
                    400,
                    http_err_json("truncated_body", "unexpected EOF before Content-Length"),
                ));
            }
            Ok(n) => {
                let need = total_len - buf.len();
                buf.extend_from_slice(&chunk[..n.min(need)]);
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
            Err(e) => {
                return Err((400, http_err_json("read_error", &format!("read error: {e}"))));
            }
        }
    }

    Ok((method, path, buf[hdr_total..total_len].to_vec()))
}

#[cfg(unix)]
fn run_unix_client(
    stream: std::os::unix::net::UnixStream,
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    shutdown: &std::sync::atomic::AtomicBool,
    active_clients: &std::sync::atomic::AtomicUsize,
    infer_lock: &std::sync::Mutex<()>,
) {
    use std::io::{BufReader, ErrorKind, Write};
    use std::sync::atomic::Ordering as AtomicOrdering;
    use std::time::Duration;

    struct ClientDec<'a>(&'a std::sync::atomic::AtomicUsize);
    impl Drop for ClientDec<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, AtomicOrdering::AcqRel);
        }
    }
    let _dec = ClientDec(active_clients);
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut writer = stream;
    let mut pending = Vec::new();
    while !shutdown.load(AtomicOrdering::Acquire) && !DAEMON_SIGNAL_STOP.load(AtomicOrdering::Acquire)
    {
        match read_bounded_line_buf(&mut reader, &mut pending, MAX_DAEMON_LINE_BYTES) {
            Ok(None) => break,
            Ok(Some(line)) => {
                if line.trim().is_empty() {
                    continue;
                }
                let probe = || peer_gone(reader.get_ref());
                let client = Client::remote(infer_lock, &probe);
                let (resp, stop) = handle_daemon_line_for_client(engine, tokenizer, &line, &client);
                if client.aborted.get() {
                    break;
                }
                if writeln!(writer, "{resp}").is_err() || writer.flush().is_err() {
                    break;
                }
                if stop {
                    shutdown.store(true, AtomicOrdering::Release);
                    break;
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => continue,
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
}

fn run_http_client(
    mut stream: std::net::TcpStream,
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    shutdown: &std::sync::atomic::AtomicBool,
    active_clients: &std::sync::atomic::AtomicUsize,
    infer_lock: &std::sync::Mutex<()>,
    req_seq: &std::sync::atomic::AtomicU64,
) {
    use std::sync::atomic::Ordering as AtomicOrdering;
    use std::time::Duration;

    struct ClientDec<'a>(&'a std::sync::atomic::AtomicUsize);
    impl Drop for ClientDec<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, AtomicOrdering::AcqRel);
        }
    }
    let _dec = ClientDec(active_clients);
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(HTTP_CLIENT_TIMEOUT_SECS)));

    let mut hints = PlannerHints::default();
    match read_bounded_http_request(&engine.moe, &mut hints, &mut stream, shutdown) {
        Ok((method, path, req_body)) => {
            // Only probe after the complete body. Connection: close is harmless.
            // A peer write-half-close is indistinguishable from a clean FIN.
            let probe = || peer_gone(&stream);
            let mut client = Client::remote(infer_lock, &probe);
            client.http = Some(&hints);
            if method == "POST" && path == "/v1/chat/completions" {
                match parse_http_chat_request(tokenizer, &req_body) {
                    Ok(parsed) if parsed.stream => {
                        if let Err((st, err_body)) = stream_http_chat_sse(
                            &mut &stream,
                            true,
                            engine,
                            tokenizer,
                            &parsed,
                            &client,
                            req_seq,
                        ) {
                            let _ = write_http_json_response(&mut stream, st, &err_body);
                        }
                        return;
                    }
                    Ok(parsed) => {
                        let _guard = match client.acquire(engine) {
                            Ok(g) => g,
                            Err(_) if client.aborted.get() => return,
                            Err(e) => {
                                let _ = write_http_json_response(&mut &stream, 500, &http_err_json(e.code, &e.message));
                                return;
                            }
                        };
                        let (status, body) = json_chat(engine, tokenizer, &parsed, &client, req_seq);
                        if !client.aborted.get() && client.check(engine).is_ok() {
                            if write_http_json_response(&mut &stream, status, &body).is_err() {
                                client.abort(engine);
                            } else if status == 200 {
                                client.delivered(engine);
                            }
                        }
                        return;
                    }
                    Err((status, body)) => {
                        let _ = write_http_json_response(&mut stream, status, &body);
                        return;
                    }
                }
            }
            let (status, body) = handle_http_request_for_client(
                engine,
                tokenizer,
                &method,
                &path,
                &req_body,
                &client,
                req_seq,
            );
            if !client.aborted.get() {
                let _ = write_http_json_response(&mut stream, status, &body);
            }
        }
        Err((st, err_body)) => {
            let _ = write_http_json_response(&mut stream, st, &err_body);
            // An early 413 may leave part of the header queued. Finish the
            // response first, then discard a bounded amount without waiting
            // for a body. Closing with queued input can otherwise send RST.
            if st == 413 {
                let _ = stream.shutdown(std::net::Shutdown::Write);
                if stream.set_nonblocking(true).is_ok() {
                    let mut discard = [0u8; 4096];
                    for _ in 0..16 {
                        if !matches!(stream.read(&mut discard), Ok(1..)) {
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Serves `--socket` (Unix socket) and/or `--http-bind` (private HTTP/1.1 bridge) concurrently,
/// serializing inference behind a shared `Mutex<()>` and shutting down cleanly on socket `shutdown`
/// or `SIGINT`/`SIGTERM` without leaking threads or mmaps.
pub fn serve_daemon(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    sock_path: Option<&Path>,
    http_bind: Option<&str>,
) -> Result<()> {
    serve_daemon_until(engine, tokenizer, sock_path, http_bind, None)
}

pub fn validate_serve_endpoints(sock_path: Option<&Path>, http_bind: Option<&str>) -> Result<()> {
    if sock_path.is_none() && http_bind.is_none() {
        return Err(InferError::usage(
            "serve_missing_endpoint",
            "at least one of --socket or --http-bind is required for serve",
        ));
    }
    #[cfg(not(unix))]
    if sock_path.is_some() {
        return Err(InferError::usage(
            "unix_socket_unsupported",
            "--socket is unsupported on non-Unix targets; pass --http-bind instead",
        ));
    }
    Ok(())
}

/// Cross-platform daemon runner supporting optional external `stop_flag` (for clean HTTP-only
/// lifecycle shutdown when Unix sockets are absent).
pub fn serve_daemon_until(
    engine: &Gemma4MoeEngine,
    tokenizer: &crate::tokenizer::Tokenizer,
    sock_path: Option<&Path>,
    http_bind: Option<&str>,
    external_stop: Option<&std::sync::atomic::AtomicBool>,
) -> Result<()> {
    use std::io::ErrorKind;
    #[cfg(unix)]
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
    use std::sync::Mutex;
    use std::time::Duration;

    enforce_readonly_gate()?;
    validate_serve_endpoints(sock_path, http_bind)?;

    // Validate HTTP bind allowlist BEFORE binding any socket or acquiring locks.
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

    #[cfg(unix)]
    let unix_pair = match sock_path {
        Some(p) => {
            let (l, guard) = bind_unix_listener_0600(p)?;
            l.set_nonblocking(true).map_err(|e| {
                InferError::new("socket_nonblocking_failed", format!("set_nonblocking: {e}"))
            })?;
            Some((l, guard))
        }
        None => None,
    };
    #[cfg(unix)]
    let unix_listener = unix_pair.as_ref().map(|(l, _)| l);
    #[cfg(unix)]
    let _unix_guard = unix_pair.as_ref().map(|(_, g)| g);

    install_daemon_signal_handlers();

    let shutdown_flag = AtomicBool::new(false);
    let active_clients = AtomicUsize::new(0);
    let infer_lock = Mutex::new(());
    let req_seq = AtomicU64::new(0);

    std::thread::scope(|s| {
        while !shutdown_flag.load(AtomicOrdering::Acquire)
            && !DAEMON_SIGNAL_STOP.load(AtomicOrdering::Acquire)
            && !external_stop.is_some_and(|f| f.load(AtomicOrdering::Acquire))
        {
            let mut did_work = false;

            #[cfg(unix)]
            if let Some(ul) = unix_listener {
                match ul.accept() {
                    Ok((stream, _)) => {
                        did_work = true;
                        let prev = active_clients.fetch_add(1, AtomicOrdering::AcqRel);
                        if prev >= MAX_CONCURRENT_CLIENTS {
                            active_clients.fetch_sub(1, AtomicOrdering::AcqRel);
                            let mut w = stream;
                            let resp =
                                daemon_err_json(None, "server_busy", "max concurrent clients reached");
                            let _ = writeln!(w, "{resp}");
                            let _ = w.flush();
                        } else {
                            let sr = &shutdown_flag;
                            let cr = &active_clients;
                            let lr = &infer_lock;
                            let res = std::thread::Builder::new().spawn_scoped(s, move || {
                                run_unix_client(stream, engine, tokenizer, sr, cr, lr);
                            });
                            if res.is_err() {
                                active_clients.fetch_sub(1, AtomicOrdering::AcqRel);
                            }
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::WouldBlock
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::ConnectionReset
                                | ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
            }

            if let Some(hl) = http_listener.as_ref() {
                match hl.accept() {
                    Ok((mut stream, _)) => {
                        did_work = true;
                        let prev = active_clients.fetch_add(1, AtomicOrdering::AcqRel);
                        if prev >= MAX_CONCURRENT_CLIENTS {
                            active_clients.fetch_sub(1, AtomicOrdering::AcqRel);
                            let _ = write_http_json_response(
                                &mut stream,
                                503,
                                &http_err_json_with_type(
                                    "server_error",
                                    "server_busy",
                                    "max concurrent clients reached",
                                ),
                            );
                        } else {
                            let sr = &shutdown_flag;
                            let cr = &active_clients;
                            let lr = &infer_lock;
                            let qr = &req_seq;
                            let res = std::thread::Builder::new().spawn_scoped(s, move || {
                                run_http_client(stream, engine, tokenizer, sr, cr, lr, qr);
                            });
                            if res.is_err() {
                                active_clients.fetch_sub(1, AtomicOrdering::AcqRel);
                            }
                        }
                    }
                    Err(e)
                        if matches!(
                            e.kind(),
                            ErrorKind::WouldBlock
                                | ErrorKind::ConnectionAborted
                                | ErrorKind::ConnectionReset
                                | ErrorKind::Interrupted
                        ) => {}
                    Err(_) => break,
                }
            }

            if !did_work {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_rms_norm_softmax_and_rope_invariants() {
        let mut vals = vec![1.0f32, 2.0, 2.0, -1.0];
        softmax_inplace(&mut vals);
        let sum: f32 = vals.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((vals[1] - vals[2]).abs() < 1e-6);

        let x = vec![3.0f32, 4.0];
        let xn = rms_norm_no_scale(&x, 1e-6);
        let ms: f32 = xn.iter().map(|&v| v * v).sum::<f32>() / 2.0;
        assert!((ms - 1.0).abs() < 1e-5);

        let mut vecs = vec![1.0f32, 2.0, 3.0, 4.0];
        let orig = vecs.clone();
        apply_rope_params(
            &mut vecs,
            1,
            4,
            0,
            RopeParams {
                proportional: true,
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 0.5,
            },
        );
        assert_eq!(vecs, orig, "RoPE at pos=0 must be identity");
    }

    #[test]
    fn unit_cross_platform_serve_endpoint_and_socket_limit() {
        let err_none = validate_serve_endpoints(None, None).unwrap_err();
        assert_eq!(err_none.exit_code, 2);
        assert!(validate_serve_endpoints(None, Some("127.0.0.1:0")).is_ok());
        #[cfg(unix)]
        assert!(validate_serve_endpoints(Some(Path::new("x.sock")), None).is_ok());
        #[cfg(not(unix))]
        {
            let err_sock = validate_serve_endpoints(Some(Path::new("x.sock")), None).unwrap_err();
            assert_eq!(err_sock.code, "unix_socket_unsupported");
            assert_eq!(err_sock.exit_code, 2);
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert_eq!(MAX_UNIX_SOCKET_PATH_BYTES, 107);
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        assert_eq!(MAX_UNIX_SOCKET_PATH_BYTES, 103);
    }
}
mod prefix_disk {
    use super::*;
    use crate::security::{apply_open_nofollow, path_exists_nofollow, sha256_file, Sha256};
    use std::fs::{self, OpenOptions};
    use std::io::{BufReader, BufWriter};
    use std::path::PathBuf;

    const MAGIC: &[u8; 8] = b"AUGPFX01";
    fn invalid() -> InferError {
        InferError::policy(
            "snapshot_invalid",
            "invalid prefix snapshot or model mismatch",
        )
    }
    fn io(_: std::io::Error) -> InferError {
        invalid()
    }
    fn parent(path: &Path) -> Result<PathBuf> {
        let dir = path.parent().ok_or_else(invalid)?;
        validate_dir_nofollow(if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        })
    }
    pub(super) struct Snapshot {
        path: PathBuf,
        fingerprint: [u8; 32],
        ready: Mutex<bool>,
    }

    impl Gemma4MoeEngine {
        /// Opt in before serving. Only a successful generation may publish a new file.
        /// Existing snapshots are immutable and always verified, even in read-only mode.
        pub fn enable_prefix_snapshot(&mut self, path: &Path) -> Result<()> {
            if self.neurons.is_some() {
                return Err(InferError::usage("snapshot_binding", "neuron mode requires private KV"));
            }
            if self.shortlist_sources_detached() {
                return Err(InferError::policy(
                    "snapshot_binding",
                    "bind before detaching weights",
                ));
            }
            parent(path)?;
            let exists = path_exists_nofollow(path)?;
            if !exists {
                enforce_readonly_gate()?;
            } else {
                open_regular_nofollow(path)?;
            }
            let mut hash = Sha256::new();
            hash.update(MAGIC);
            hash.update(b"dense-int4-v1");
            if self.safetensors.q4_full {
                hash.update(b"q4-full-v1");
            }
            if let Some(mode) = &self.shortlist {
                hash.update(b"shortlist-v1");
                hash.update(&[u8::from(mode.exact_head)]);
            }
            hash.update(crate::safetensors::active_simd_dot_backend().as_bytes());
            for p in [
                self.hf_root.join("config.json"),
                self.hf_root.join("tokenizer.json"),
                self.moe.dir.join("SHA256SUMS"),
            ] {
                hash.update(sha256_file(&p)?.as_bytes());
            }
            self.safetensors.bind_shards(&mut hash);
            if let Some(dir) = &self.dense_root {
                hash.update(sha256_file(&dir.join("SHA256SUMS"))?.as_bytes());
            }
            let snapshot = Snapshot {
                path: path.to_owned(),
                fingerprint: hash.finalize(),
                ready: Mutex::new(exists),
            };
            let cache = if exists {
                Some(snapshot.read(self).map_err(|_| invalid())?)
            } else {
                None
            };
            *self.prefix_kv_cache.get_mut().map_err(|_| invalid())? = cache.into_iter().collect();
            self.snapshot = Some(snapshot);
            Ok(())
        }
    }

    impl Snapshot {
        fn read(&self, engine: &Gemma4MoeEngine) -> Result<PrefixKvCacheEntry> {
            let file = open_regular_nofollow(&self.path)?;
            let len = file.metadata().map_err(io)?.len();
            let mut reader = BufReader::new(file);
            let mut hash = Sha256::new();
            let mut header = [0u8; 44];
            reader.read_exact(&mut header).map_err(io)?;
            hash.update(&header);
            if &header[..8] != MAGIC || header[8..40] != self.fingerprint {
                return Err(invalid());
            }
            let n = u32::from_le_bytes(header[40..].try_into().unwrap()) as usize;
            let cfg = &engine.config;
            if !(1..=MAX_PREFIX_CACHE_TOKENS).contains(&n) {
                return Err(invalid());
            }
            let mut kv = KvCache::new_for_config(cfg);
            let layers = cfg.num_hidden_layers - cfg.num_kv_shared_layers;
            let per = cfg
                .num_hidden_layers
                .checked_mul(cfg.top_k_experts)
                .ok_or_else(invalid)?;
            let words = kv.kv_dims[..layers]
                .iter()
                .try_fold(1usize.checked_add(per).ok_or_else(invalid)?, |sum, d| {
                    sum.checked_add(*d)?.checked_add(*d)
                })
                .ok_or_else(invalid)?;
            if words
                .checked_mul(n)
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| v.checked_add(76))
                .map(|v| v as u64)
                != Some(len)
            {
                return Err(invalid());
            }
            let mut tokens = Vec::with_capacity(n);
            let mut ids = Vec::with_capacity(n * per);
            for _ in 0..n {
                let mut word = [0; 4];
                reader.read_exact(&mut word).map_err(io)?;
                hash.update(&word);
                let tok = u32::from_le_bytes(word);
                if tok as usize >= cfg.vocab_size {
                    return Err(invalid());
                }
                tokens.push(tok);
                for _ in 0..per {
                    reader.read_exact(&mut word).map_err(io)?;
                    hash.update(&word);
                    let id = u32::from_le_bytes(word) as usize;
                    if id >= cfg.num_experts {
                        return Err(invalid());
                    }
                    ids.push(id);
                }
            }
            let mut buf = vec![0; 16384];
            for l in 0..layers {
                for row in [&mut kv.k_layers[l], &mut kv.v_layers[l]] {
                    let total = n * kv.kv_dims[l];
                    while row.len() < total {
                        let bytes = ((total - row.len()) * 4).min(buf.len());
                        reader.read_exact(&mut buf[..bytes]).map_err(io)?;
                        hash.update(&buf[..bytes]);
                        for word in buf[..bytes].as_chunks::<4>().0 {
                            let f = f32::from_le_bytes(*word);
                            if !f.is_finite() {
                                return Err(invalid());
                            }
                            row.push(f);
                        }
                    }
                }
            }
            let mut digest = [0; 32];
            reader.read_exact(&mut digest).map_err(io)?;
            if digest != hash.finalize() || reader.read(&mut [0]).map_err(io)? != 0 {
                return Err(invalid());
            }
            // Never deserialize a 'verified' flag, file identity, or epoch. Reopen
            // and SHA-check each distinct selected expert through the normal loader.
            let mut seen = BTreeMap::new();
            let mut deps = Vec::with_capacity(n);
            let mut telemetry = MoeRunTelemetry::default();
            for group in ids.chunks_exact(per) {
                let mut row = Vec::with_capacity(per);
                for (i, &e) in group.iter().enumerate() {
                    let l = i / cfg.top_k_experts;
                    let fp = match seen.entry((l, e)) {
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            let (pack, _, _, _) =
                                engine.moe.load_verified_expert_pack(l, e, &mut telemetry)?;
                            *slot.insert(pack.stat_fingerprint())
                        }
                        std::collections::btree_map::Entry::Occupied(slot) => *slot.get(),
                    };
                    row.push((l, e, fp));
                }
                deps.push(PackRow::from(row));
            }
            kv.seq_len = n;
            Ok(PrefixKvCacheEntry {
                moe_epoch: engine.moe.cache_epoch(),
                tokens,
                token_pack_deps: deps,
                kv: kv.freeze(n),
            })
        }

        pub(super) fn publish(
            &self,
            entry: &PrefixKvCacheEntry,
            cfg: &Gemma4MoeConfig,
            n: usize,
        ) -> Result<()> {
            let mut ready = self.ready.lock().map_err(|_| invalid())?;
            if *ready {
                return Ok(());
            }
            enforce_readonly_gate()?;
            let dir = parent(&self.path)?;
            if path_exists_nofollow(&self.path)? {
                return Err(invalid());
            }
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let tmp = dir.join(format!(
                ".kv-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, AtomicOrdering::Relaxed)
            ));
            if tmp.file_name() == self.path.file_name() {
                return Err(invalid());
            }
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            apply_open_nofollow(&mut opts);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let file = opts.open(&tmp).map_err(io)?;
            let result = (|| {
                let mut out = BufWriter::new(file);
                let mut hash = Sha256::new();
                let mut emit = |bytes: &[u8]| -> Result<()> {
                    hash.update(bytes);
                    out.write_all(bytes).map_err(io)
                };
                emit(MAGIC)?;
                emit(&self.fingerprint)?;
                emit(&(n as u32).to_le_bytes())?;
                for i in 0..n {
                    emit(&entry.tokens[i].to_le_bytes())?;
                    let row = &entry.token_pack_deps[i];
                    if row.len() != cfg.num_hidden_layers * cfg.top_k_experts {
                        return Err(invalid());
                    }
                    for (j, &(l, e, _)) in row.iter().enumerate() {
                        if l != j / cfg.top_k_experts {
                            return Err(invalid());
                        }
                        emit(&u32::try_from(e).map_err(|_| invalid())?.to_le_bytes())?;
                    }
                }
                let mut buf = Vec::new();
                for l in 0..cfg.num_hidden_layers - cfg.num_kv_shared_layers {
                    let d = entry.kv.kv_dims[l];
                    for key in [true, false] {
                        for pos in 0..n {
                            buf.clear();
                            for f in entry.kv.head(key, l, pos * d, d) {
                                if !f.is_finite() {
                                    return Err(invalid());
                                }
                                buf.extend_from_slice(&f.to_le_bytes());
                            }
                            emit(&buf)?;
                        }
                    }
                }
                out.write_all(&hash.finalize()).map_err(io)?;
                out.flush().map_err(io)?;
                let fd = out.get_ref();
                fd.sync_all().map_err(io)?;
                verified_file_nlink(Some(fd), &fd.metadata().map_err(io)?, &tmp)?;
                drop(out);
                // Publish atomically without replacing a concurrently created file.
                parent(&self.path)?;
                open_regular_nofollow(&tmp)?;
                fs::hard_link(&tmp, &self.path).map_err(io)
            })();
            fs::remove_file(&tmp).map_err(io)?;
            result?;
            open_regular_nofollow(&self.path)?;
            *ready = true;
            Ok(())
        }
    }
}
use prefix_disk::Snapshot;

#[cfg(unix)]
use augur_moe_mmap::mesh;

#[cfg(unix)]
fn kind(c: &Gemma4MoeConfig) -> &'static str {
    match c.hidden_activation {
        crate::liquid::HiddenActivation::GeluTanh => "GEMMA_GELU",
        crate::liquid::HiddenActivation::Silu => "GEMMA_SILU",
    }
}

#[cfg(unix)]
pub fn serve_peer() -> std::io::Result<()> {
    let (addr, dir, limit) = mesh::peer_options()?;
    let hf = std::env::var_os("AUGUR_GEMMA_CONFIG_DIR").ok_or_else(|| std::io::Error::other("missing config dir"))?;
    let c = Gemma4MoeConfig::from_hf_dir(Path::new(&hf)).map_err(|e| std::io::Error::other(e.code))?;
    let moe = MoeBundle::open_verified(&dir, c.num_hidden_layers, c.num_experts, c.hidden_size, c.moe_intermediate_size)
        .map_err(|e| std::io::Error::other(e.code))?;
    mesh::admit(limit, moe.largest_pack())?;
    let server = mesh::Server::bind(addr, mesh::bank(kind(&c), &moe.sums), c.hidden_size, c.num_hidden_layers, c.num_experts)?;
    println!("peer ready {}", server.address()?);
    server.serve(|l, id, x| moe.compute_expert_mlp(l, id, x, c.hidden_activation, 1, &mut Default::default())
        .map_err(|e| std::io::Error::other(e.code)))
}

/// Aggregate only actual router selections. No prompt text, weights or cache replay.
#[derive(Default)]
pub struct RoutingCounts(BTreeMap<(usize, usize), u64>);

impl RoutingCounts {
    pub fn observe(&mut self, run: &MoeRunTelemetry) {
        for &(layer, expert, _) in &run.selected_experts {
            let count = self.0.entry((layer, expert)).or_default();
            *count = count.saturating_add(1);
        }
    }

    pub fn ranked(&self) -> Vec<(usize, usize)> {
        let mut entries: Vec<_> = self.0.iter().collect();
        entries.sort_unstable_by_key(|&(&pair, &count)| (std::cmp::Reverse(count), pair));
        entries
            .into_iter()
            .take(256)
            .map(|(&pair, _)| pair)
            .collect()
    }
}

impl Gemma4MoeEngine {
    pub fn enable_daemon_trace(&mut self) {
        self.daemon_trace = Some(Mutex::default());
    }

    fn observe_daemon_run(&self, run: &MoeRunTelemetry) {
        if let Some(trace) = &self.daemon_trace {
            trace.lock().expect("routing counts").observe(run);
        }
    }

    pub fn daemon_routes(&self) -> Vec<(usize, usize)> {
        self.daemon_trace
            .as_ref()
            .map(|t| t.lock().expect("routing counts").ranked())
            .unwrap_or_default()
    }
}

#[test]
fn routing_counts_rank_real_selections_and_bound_ties() {
    let mut run = MoeRunTelemetry::default();
    run.selected_experts
        .extend((0..300).rev().map(|i| (i / 10, i % 10, 0.1)));
    run.selected_experts.push((29, 9, 0.01));
    let mut counts = RoutingCounts::default();
    counts.observe(&run);
    let ranked = counts.ranked();
    assert_eq!(ranked.len(), 256);
    assert_eq!(&ranked[..3], &[(29, 9), (0, 0), (0, 1)]);
    assert_eq!(ranked[255], (25, 4));
}
