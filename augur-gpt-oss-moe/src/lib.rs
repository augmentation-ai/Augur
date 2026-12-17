// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Pure-Rust zero-dependency `GptOssForCausalLM` MXFP4 sparse MoE inference engine
//! (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`) with O(1) `peak_live_expert_mmaps == 1`
//! streaming, verified expert cache, runtime AVX-512 / AVX2+FMA+F16C / scalar kernels,
//! and hardened Unix + private HTTP serving.

pub mod mmap;
pub mod model;
pub mod mxfp4;
pub mod security;
pub mod server;
pub mod simd;
pub mod tokenizer;

use std::fmt;

pub const SCHEMA_GPT_OSS_SHARD_MANIFEST: &str = "augur.gpt-oss-moe-shard/1";
pub const SCHEMA_GPT_OSS_EXPERT_PACK: &str = "augur.gpt-oss-expert-pack/1";
pub const ALLOWED_GPT_OSS_MODELS: &[&str] = &["openai/gpt-oss-20b", "openai/gpt-oss-120b"];
pub const DEFAULT_TOP_K: usize = 4;

#[derive(Debug, Clone)]
pub struct InferError {
    pub code: &'static str,
    pub message: String,
    pub exit_code: i32,
}

impl InferError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 1,
        }
    }

    pub fn usage(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 2,
        }
    }

    pub fn readonly_gated(message: impl Into<String>) -> Self {
        Self {
            code: "readonly_gated",
            message: message.into(),
            exit_code: 64,
        }
    }

    pub fn policy(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            exit_code: 65,
        }
    }
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for InferError {}

pub type Result<T> = std::result::Result<T, InferError>;

pub mod kv_page {

    use crate::model::{GptOssConfig, RopeType};
    use crate::security::{read_regular_nofollow_capped, sha256_bytes};
    use crate::{InferError, Result};
    use std::collections::BTreeMap;
    use std::path::Path;

    pub const KV_PAGE_MAGIC: &[u8; 8] = b"AUGKVPG1";
    pub const KV_PAGE_HEADER_LEN: usize = 32;
    pub const KV_PAGE_TRAILER_LEN: usize = 64;
    pub const MAX_KV_PAGE_BYTES: usize = 256 * 1024 * 1024;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct KvPageHeader {
        pub generation: u64,
        pub num_layers: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub seq_len: u32,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct KvPage {
        pub header: KvPageHeader,
        pub model_fingerprint: String,
        pub k_values: Vec<f32>,
        pub v_values: Vec<f32>,
        pub file_sha256: String,
    }

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct SpeculativeTelemetry {
        pub drafted: usize,
        pub accepted: usize,
    }

    fn is_lower_64_hex(s: &str) -> bool {
        s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    impl KvPage {
        /// Encodes a signed `AUGKVPG1` `.kv.bin` payload matching `augur-memcodec` layout.
        pub fn encode_signed_bytes(
            header: &KvPageHeader,
            k_values: &[f32],
            v_values: &[f32],
        ) -> Result<Vec<u8>> {
            let elems = (header.num_layers as usize)
                .checked_mul(header.seq_len as usize)
                .and_then(|v| v.checked_mul(header.num_kv_heads as usize))
                .and_then(|v| v.checked_mul(header.head_dim as usize))
                .ok_or_else(|| {
                    InferError::policy("kv_size_overflow", "KV page dimensions overflow")
                })?;
            if elems == 0 || k_values.len() != elems || v_values.len() != elems {
                return Err(InferError::policy(
                    "invalid_kv_page_shape",
                    "KV page tensor length mismatch",
                ));
            }
            for &val in k_values.iter().chain(v_values.iter()) {
                if !val.is_finite() {
                    return Err(InferError::policy(
                        "non_finite_kv_value",
                        "non-finite f32 in KV page",
                    ));
                }
            }
            let payload_bytes = elems.checked_mul(8).ok_or_else(|| {
                InferError::policy("kv_size_overflow", "KV payload size overflow")
            })?;
            let total_bytes = KV_PAGE_HEADER_LEN + payload_bytes + KV_PAGE_TRAILER_LEN;
            let mut out = Vec::with_capacity(total_bytes);
            out.extend_from_slice(KV_PAGE_MAGIC);
            out.extend_from_slice(&header.generation.to_le_bytes());
            out.extend_from_slice(&header.num_layers.to_le_bytes());
            out.extend_from_slice(&header.num_kv_heads.to_le_bytes());
            out.extend_from_slice(&header.head_dim.to_le_bytes());
            out.extend_from_slice(&header.seq_len.to_le_bytes());
            for &x in k_values {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in v_values {
                out.extend_from_slice(&x.to_le_bytes());
            }
            let inner_sha = sha256_bytes(&out);
            out.extend_from_slice(inner_sha.as_bytes());
            Ok(out)
        }

        /// Loads and cryptographically verifies an `AUGKVPG1` `.kv.bin` page with `O_NOFOLLOW`
        /// and `nlink == 1`, rejecting any tamper, symlink, or fingerprint mismatch fail-closed (`rc=65`).
        pub fn open_verified(
            path: &Path,
            expected_sha256: Option<&str>,
            expected_model_fingerprint: &str,
            expected_cfg: Option<&GptOssConfig>,
        ) -> Result<Self> {
            if expected_model_fingerprint.trim().is_empty() {
                return Err(InferError::policy(
                    "missing_model_fingerprint",
                    "expected_model_fingerprint must be non-empty",
                ));
            }
            let bytes = read_regular_nofollow_capped(path, MAX_KV_PAGE_BYTES)?;
            if bytes.len() < KV_PAGE_HEADER_LEN + KV_PAGE_TRAILER_LEN {
                return Err(InferError::policy(
                    "corrupt_kv_blob",
                    format!("KV page too small: {} bytes", bytes.len()),
                ));
            }
            if &bytes[0..8] != KV_PAGE_MAGIC {
                return Err(InferError::policy(
                    "bad_kv_magic",
                    "invalid AUGKVPG1 magic header",
                ));
            }
            let file_sha256 = sha256_bytes(&bytes);
            if let Some(exp) = expected_sha256 {
                if !is_lower_64_hex(exp) || exp != file_sha256 {
                    return Err(InferError::policy(
                        "kv_sha256_mismatch",
                        "KV page SHA-256 does not match expected digest",
                    ));
                }
            }

            let body_end = bytes.len() - KV_PAGE_TRAILER_LEN;
            let expected_inner = sha256_bytes(&bytes[..body_end]);
            if bytes[body_end..] != *expected_inner.as_bytes() {
                return Err(InferError::policy(
                    "corrupt_kv_checksum",
                    "AUGKVPG1 trailing SHA-256 checksum mismatch",
                ));
            }

            let generation = u64::from_le_bytes(bytes[8..16].try_into().unwrap_or([0; 8]));
            let num_layers = u32::from_le_bytes(bytes[16..20].try_into().unwrap_or([0; 4]));
            let num_kv_heads = u32::from_le_bytes(bytes[20..24].try_into().unwrap_or([0; 4]));
            let head_dim = u32::from_le_bytes(bytes[24..28].try_into().unwrap_or([0; 4]));
            let seq_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap_or([0; 4]));

            if num_layers == 0
                || num_kv_heads == 0
                || head_dim == 0
                || seq_len == 0
                || !head_dim.is_multiple_of(2)
            {
                return Err(InferError::policy(
                    "invalid_kv_page_dims",
                    "KV page dimensions must be positive and head_dim even",
                ));
            }

            if let Some(cfg) = expected_cfg {
                if num_layers as usize != cfg.num_hidden_layers
                    || num_kv_heads as usize != cfg.num_key_value_heads
                    || head_dim as usize != cfg.head_dim
                {
                    return Err(InferError::policy(
                        "kv_model_shape_mismatch",
                        format!(
                            "KV page shape ({},{},{}) != model ({},{},{})",
                            num_layers,
                            num_kv_heads,
                            head_dim,
                            cfg.num_hidden_layers,
                            cfg.num_key_value_heads,
                            cfg.head_dim
                        ),
                    ));
                }
                let cfg_fp = format!("{}:{}", cfg.model_id, cfg.license);
                if expected_model_fingerprint != cfg.model_id
                    && expected_model_fingerprint != cfg_fp
                {
                    return Err(InferError::policy(
                        "kv_model_fingerprint_mismatch",
                        "KV page model_fingerprint mismatch",
                    ));
                }
            }

            // Validate sibling augur-memcodec .manifest (mandatory for content-addressed <64hex>.kv.bin pages)
            if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                if let Some(stem) = fname.strip_suffix(".kv.bin") {
                    let manifest_path = path.with_file_name(format!("{stem}.manifest"));
                    let manifest_present = match std::fs::symlink_metadata(&manifest_path) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                                return Err(InferError::policy(
                                    "kv_manifest_symlink_or_nonregular",
                                    "sibling .manifest must be a regular non-symlink file",
                                ));
                            }
                            true
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            if is_lower_64_hex(stem) {
                                return Err(InferError::policy(
                                    "missing_kv_manifest",
                                    "content-addressed .kv.bin page requires sibling .manifest",
                                ));
                            }
                            false
                        }
                        Err(e) => {
                            return Err(InferError::policy(
                                "kv_manifest_stat_failed",
                                format!("{}: {e}", manifest_path.display()),
                            ));
                        }
                    };
                    if manifest_present {
                        let m_bytes = read_regular_nofollow_capped(&manifest_path, 64 * 1024)?;
                        let m_str = std::str::from_utf8(&m_bytes).map_err(|_| {
                            InferError::policy("corrupt_kv_manifest", "manifest must be UTF-8")
                        })?;
                        let mut m_map = BTreeMap::new();
                        for ln in m_str.lines().filter(|l| !l.trim().is_empty()) {
                            let (k, v) = ln.split_once('=').ok_or_else(|| {
                                InferError::policy("corrupt_kv_manifest", "malformed manifest line")
                            })?;
                            if m_map
                                .insert(k.trim().to_string(), v.trim().to_string())
                                .is_some()
                            {
                                return Err(InferError::policy(
                                    "corrupt_kv_manifest",
                                    format!("duplicate manifest key '{}'", k.trim()),
                                ));
                            }
                        }
                        if m_map.get("schema").map(String::as_str)
                            != Some("augur.memcodec.kvpage/1")
                        {
                            return Err(InferError::policy(
                                "corrupt_kv_manifest",
                                "bad manifest schema",
                            ));
                        }
                        let m_fp = m_map
                            .get("model_fingerprint")
                            .map(String::as_str)
                            .unwrap_or("");
                        if m_fp != expected_model_fingerprint {
                            return Err(InferError::policy(
                                "kv_model_fingerprint_mismatch",
                                format!("manifest model_fingerprint '{m_fp}' != '{expected_model_fingerprint}'"),
                            ));
                        }
                        if m_map.get("blob_sha256").map(String::as_str)
                            != Some(file_sha256.as_str())
                        {
                            return Err(InferError::policy(
                                "kv_manifest_digest_mismatch",
                                "manifest blob_sha256 != .kv.bin SHA-256",
                            ));
                        }
                        let c_sha = m_map
                            .get("content_sha256")
                            .map(String::as_str)
                            .unwrap_or("");
                        let derived_key = sha256_bytes(format!("{c_sha}:{m_fp}").as_bytes());
                        if m_map.get("page_key").map(String::as_str) != Some(derived_key.as_str())
                            || stem != derived_key
                        {
                            return Err(InferError::policy(
                                "kv_page_key_mismatch",
                                "manifest page_key mismatch",
                            ));
                        }
                        if m_map.get("num_layers").and_then(|s| s.parse::<u32>().ok())
                            != Some(num_layers)
                            || m_map
                                .get("num_kv_heads")
                                .and_then(|s| s.parse::<u32>().ok())
                                != Some(num_kv_heads)
                            || m_map.get("head_dim").and_then(|s| s.parse::<u32>().ok())
                                != Some(head_dim)
                            || m_map.get("seq_len").and_then(|s| s.parse::<u32>().ok())
                                != Some(seq_len)
                            || m_map.get("generation").and_then(|s| s.parse::<u64>().ok())
                                != Some(generation)
                        {
                            return Err(InferError::policy(
                                "kv_manifest_header_mismatch",
                                "manifest dimensions/generation != AUGKVPG1 header",
                            ));
                        }
                    }
                }
            }

            let elems = (num_layers as usize)
                .checked_mul(seq_len as usize)
                .and_then(|v| v.checked_mul(num_kv_heads as usize))
                .and_then(|v| v.checked_mul(head_dim as usize))
                .ok_or_else(|| {
                    InferError::policy("kv_size_overflow", "KV page element count overflow")
                })?;
            let expected_len = KV_PAGE_HEADER_LEN
                .checked_add(elems.checked_mul(8).ok_or_else(|| {
                    InferError::policy("kv_size_overflow", "KV byte size overflow")
                })?)
                .and_then(|v| v.checked_add(KV_PAGE_TRAILER_LEN))
                .ok_or_else(|| InferError::policy("kv_size_overflow", "KV byte size overflow"))?;
            if bytes.len() != expected_len {
                return Err(InferError::policy(
                    "corrupt_kv_blob",
                    format!("expected {} bytes, got {}", expected_len, bytes.len()),
                ));
            }

            let mut k_values = Vec::with_capacity(elems);
            let mut v_values = Vec::with_capacity(elems);
            let mut off = KV_PAGE_HEADER_LEN;
            for _ in 0..elems {
                let val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap_or([0; 4]));
                if !val.is_finite() {
                    return Err(InferError::policy(
                        "non_finite_kv_value",
                        "non-finite f32 in KV page keys",
                    ));
                }
                k_values.push(val);
                off += 4;
            }
            for _ in 0..elems {
                let val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap_or([0; 4]));
                if !val.is_finite() {
                    return Err(InferError::policy(
                        "non_finite_kv_value",
                        "non-finite f32 in KV page values",
                    ));
                }
                v_values.push(val);
                off += 4;
            }

            Ok(Self {
                header: KvPageHeader {
                    generation,
                    num_layers,
                    num_kv_heads,
                    head_dim,
                    seq_len,
                },
                model_fingerprint: expected_model_fingerprint.to_string(),
                k_values,
                v_values,
                file_sha256,
            })
        }
    }

    /// Computes `f64` RoPE inverse frequencies for `Default` or `Yarn` matching `GptOssConfig`.
    pub fn compute_rope_inv_freq_f64(cfg: &GptOssConfig) -> Result<Vec<f64>> {
        if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(2) {
            return Err(InferError::policy(
                "invalid_head_dim",
                "head_dim must be a positive even integer",
            ));
        }
        let dim = cfg.head_dim;
        let half = dim / 2;
        let base = cfg.rope.rope_theta as f64;
        if !base.is_finite() || base <= 0.0 {
            return Err(InferError::policy(
                "invalid_rope_theta",
                "rope_theta must be finite and positive",
            ));
        }
        match cfg.rope.rope_type {
            RopeType::Default => {
                let mut inv_freq = Vec::with_capacity(half);
                for i in 0..half {
                    let exp = (2 * i) as f64 / (dim as f64);
                    inv_freq.push(1.0 / base.powf(exp));
                }
                Ok(inv_freq)
            }
            RopeType::Yarn => {
                let factor = cfg.rope.factor as f64;
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(InferError::policy(
                        "invalid_rope_factor",
                        "YaRN factor must be finite and positive",
                    ));
                }
                let ompe = cfg.rope.original_max_position_embeddings as f64;
                let beta_fast = cfg.rope.beta_fast as f64;
                let beta_slow = cfg.rope.beta_slow as f64;
                if base <= 1.0
                    || !ompe.is_finite()
                    || ompe <= 0.0
                    || !beta_fast.is_finite()
                    || beta_fast <= 0.0
                    || !beta_slow.is_finite()
                    || beta_slow <= 0.0
                {
                    return Err(InferError::policy(
                        "invalid_yarn_params",
                        "YaRN requires theta > 1, ompe > 0, beta_fast > 0, beta_slow > 0",
                    ));
                }
                let find_correction_dim = |num_rotations: f64| -> f64 {
                    ((dim as f64) * (ompe / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * base.ln())
                };
                let mut low = find_correction_dim(beta_fast);
                let mut high = find_correction_dim(beta_slow);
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
                    let mixed = inv_interpolation * (1.0 - extrap_factor)
                        + inv_extrapolation * extrap_factor;
                    inv_freq.push(mixed);
                }
                Ok(inv_freq)
            }
        }
    }

    /// Rebases a verified `KvPage` from `source_start_pos` to `target_start_pos` using exact `f64`
    /// RoPE relative rotation `R(target_start_pos - source_start_pos)`.
    pub fn stitch_kv_page_with_rope(
        cfg: &GptOssConfig,
        page: &KvPage,
        target_start_pos: usize,
        source_start_pos: usize,
    ) -> Result<KvPage> {
        if page.header.num_layers as usize != cfg.num_hidden_layers
            || page.header.num_kv_heads as usize != cfg.num_key_value_heads
            || page.header.head_dim as usize != cfg.head_dim
            || page.header.seq_len == 0
        {
            return Err(InferError::policy(
                "kv_model_shape_mismatch",
                "KV page dimensions do not match GptOssConfig",
            ));
        }
        let nl = page.header.num_layers as usize;
        let seq = page.header.seq_len as usize;
        let nkh = page.header.num_kv_heads as usize;
        let hd = page.header.head_dim as usize;
        let elems = nl
            .checked_mul(seq)
            .and_then(|v| v.checked_mul(nkh))
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| InferError::policy("kv_size_overflow", "KV page elems overflow"))?;
        if page.k_values.len() != elems || page.v_values.len() != elems {
            return Err(InferError::policy(
                "invalid_kv_page_shape",
                "KV page k_values/v_values length mismatch",
            ));
        }
        for &val in page.k_values.iter().chain(page.v_values.iter()) {
            if !val.is_finite() {
                return Err(InferError::policy(
                    "non_finite_kv_value",
                    "non-finite f32 in KV page",
                ));
            }
        }
        if target_start_pos == source_start_pos {
            return Ok(page.clone());
        }
        let inv_freq = compute_rope_inv_freq_f64(cfg)?;
        let half = hd / 2;
        let delta_pos = (target_start_pos as f64) - (source_start_pos as f64);

        let mut rebased_k = page.k_values.clone();
        let stride_t = nkh * hd;
        let stride_l = seq * stride_t;

        for l in 0..nl {
            for t in 0..seq {
                for h in 0..nkh {
                    let base = l * stride_l + t * stride_t + h * hd;
                    for (i, &freq) in inv_freq.iter().enumerate().take(half) {
                        let angle = delta_pos * freq;
                        let (s, c) = angle.sin_cos();
                        let x0 = rebased_k[base + i] as f64;
                        let x1 = rebased_k[base + half + i] as f64;
                        let r0 = (x0 * c - x1 * s) as f32;
                        let r1 = (x1 * c + x0 * s) as f32;
                        if !r0.is_finite() || !r1.is_finite() {
                            return Err(InferError::policy(
                                "non_finite_rebased_kv",
                                "RoPE rebasing overflowed f32",
                            ));
                        }
                        rebased_k[base + i] = r0;
                        rebased_k[base + half + i] = r1;
                    }
                }
            }
        }

        Ok(KvPage {
            header: page.header.clone(),
            model_fingerprint: page.model_fingerprint.clone(),
            k_values: rebased_k,
            v_values: page.v_values.clone(),
            file_sha256: page.file_sha256.clone(),
        })
    }

    #[derive(Debug, Default, Clone)]
    struct TrieNode {
        children: BTreeMap<u32, usize>,
        counts: BTreeMap<u32, u64>,
    }

    /// Deterministic lossless token-continuation trie for zero-overhead speculative drafting.
    #[derive(Debug, Clone)]
    pub struct MemoryTrie {
        nodes: Vec<TrieNode>,
        max_depth: usize,
    }

    impl Default for MemoryTrie {
        fn default() -> Self {
            Self::new()
        }
    }

    impl MemoryTrie {
        pub fn new() -> Self {
            Self {
                nodes: vec![TrieNode::default()],
                max_depth: 16,
            }
        }

        pub fn with_max_depth(max_depth: usize) -> Self {
            Self {
                nodes: vec![TrieNode::default()],
                max_depth: max_depth.clamp(1, 64),
            }
        }

        /// Inserts all suffix n-grams (up to `max_depth`) from `tokens` into the trie.
        pub fn insert(&mut self, tokens: &[u32]) {
            for start in 0..tokens.len() {
                let mut cur = 0usize;
                let end = (start + self.max_depth).min(tokens.len());
                for &tok in &tokens[start..end] {
                    let count_entry = self.nodes[cur].counts.entry(tok).or_insert(0);
                    *count_entry = count_entry.saturating_add(1);
                    if let Some(&next_idx) = self.nodes[cur].children.get(&tok) {
                        cur = next_idx;
                    } else {
                        let next_idx = self.nodes.len();
                        self.nodes.push(TrieNode::default());
                        self.nodes[cur].children.insert(tok, next_idx);
                        cur = next_idx;
                    }
                }
            }
        }

        /// Drafts up to `max_draft` continuation tokens starting from the longest matching suffix
        /// of `context`. Deterministic: picks the highest-frequency child (ties broken by lowest ID).
        pub fn draft(&self, context: &[u32], max_draft: usize) -> Vec<u32> {
            if max_draft == 0 || context.is_empty() {
                return Vec::new();
            }
            let max_ctx = context.len().min(self.max_depth);
            let mut matched_node: Option<usize> = None;
            for ctx_len in (1..=max_ctx).rev() {
                let slice = &context[context.len() - ctx_len..];
                let mut cur = 0usize;
                let mut ok = true;
                for &tok in slice {
                    if let Some(&next_idx) = self.nodes[cur].children.get(&tok) {
                        cur = next_idx;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && !self.nodes[cur].counts.is_empty() {
                    matched_node = Some(cur);
                    break;
                }
            }
            let mut cur = match matched_node {
                Some(idx) => idx,
                None => return Vec::new(),
            };

            let mut drafted = Vec::with_capacity(max_draft);
            for _ in 0..max_draft {
                let mut best: Option<(u32, u64)> = None;
                for (&tok, &cnt) in &self.nodes[cur].counts {
                    match best {
                        None => best = Some((tok, cnt)),
                        Some((bt, bc)) => {
                            if cnt > bc || (cnt == bc && tok < bt) {
                                best = Some((tok, cnt));
                            }
                        }
                    }
                }
                let Some((next_tok, _)) = best else {
                    break;
                };
                drafted.push(next_tok);
                if let Some(&next_idx) = self.nodes[cur].children.get(&next_tok) {
                    cur = next_idx;
                } else {
                    break;
                }
            }
            drafted
        }
    }
}

pub mod pack_hf {

    use crate::mmap::MmapFile;
    use crate::model::{expected_expert_pack_bytes, GptOssConfig, GptOssEngine, EXPERT_PACK_MAGIC};
    use crate::mxfp4::encode_mxfp4_row;
    use crate::security::{
        atomic_write_nofollow, enforce_readonly_gate, parse_sha256sums_map,
        read_regular_nofollow_capped, resolve_nofollow_path, sha256_bytes, sha256_file,
        strict_json_parse, validate_dir_nofollow, JsonValue, MAX_TEXT_FILE_BYTES, O_NOFOLLOW_FLAG,
    };
    use crate::simd::{bf16_to_f32, f16_to_f32};
    use crate::tokenizer::Tokenizer;
    use crate::{InferError, Result, SCHEMA_GPT_OSS_EXPERT_PACK, SCHEMA_GPT_OSS_SHARD_MANIFEST};
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, DirBuilder, OpenOptions};
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};

    const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

    #[derive(Debug, Clone)]
    pub struct PackHfSummary {
        pub model_id: String,
        pub shards_processed: usize,
        pub shards_deleted: usize,
        pub experts_written: usize,
        pub out_dir: PathBuf,
    }

    #[derive(Default)]
    struct PendingExpert {
        gate: Option<Vec<u8>>,
        up: Option<Vec<u8>>,
        down: Option<Vec<u8>>,
        gate_bias: Option<Vec<u8>>,
        up_bias: Option<Vec<u8>>,
        down_bias: Option<Vec<u8>>,
    }

    fn decode_tensor_to_f32(raw: &[u8], dtype: &str, elems: usize) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(elems);
        match dtype {
            "F32" => {
                if raw.len() != elems * 4 {
                    return Err(InferError::policy(
                        "safetensors_len_mismatch",
                        format!("F32 tensor len {} != {}", raw.len(), elems * 4),
                    ));
                }
                for &c in raw.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(c);
                    if !v.is_finite() {
                        return Err(InferError::policy(
                            "safetensors_nonfinite",
                            "non-finite F32 tensor value",
                        ));
                    }
                    out.push(v);
                }
            }
            "BF16" => {
                if raw.len() != elems * 2 {
                    return Err(InferError::policy(
                        "safetensors_len_mismatch",
                        format!("BF16 tensor len {} != {}", raw.len(), elems * 2),
                    ));
                }
                for &c in raw.as_chunks::<2>().0 {
                    let v = bf16_to_f32(u16::from_le_bytes(c));
                    if !v.is_finite() {
                        return Err(InferError::policy(
                            "safetensors_nonfinite",
                            "non-finite BF16 tensor value",
                        ));
                    }
                    out.push(v);
                }
            }
            "F16" => {
                if raw.len() != elems * 2 {
                    return Err(InferError::policy(
                        "safetensors_len_mismatch",
                        format!("F16 tensor len {} != {}", raw.len(), elems * 2),
                    ));
                }
                for &c in raw.as_chunks::<2>().0 {
                    let v = f16_to_f32(u16::from_le_bytes(c));
                    if !v.is_finite() {
                        return Err(InferError::policy(
                            "safetensors_nonfinite",
                            "non-finite F16 tensor value",
                        ));
                    }
                    out.push(v);
                }
            }
            other => {
                return Err(InferError::policy(
                    "unsupported_safetensors_dtype",
                    format!("unsupported tensor dtype '{other}'"),
                ));
            }
        }
        Ok(out)
    }

    fn encode_f32_matrix_to_mxfp4(vals: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>> {
        if vals.len() != rows * cols {
            return Err(InferError::policy(
                "mxfp4_shape_mismatch",
                format!("tensor len {} != {rows}*{cols}", vals.len()),
            ));
        }
        let mut packed = Vec::new();
        for r in 0..rows {
            let row_bytes = encode_mxfp4_row(&vals[r * cols..(r + 1) * cols])?;
            packed.extend_from_slice(&row_bytes);
        }
        Ok(packed)
    }

    fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[derive(Default)]
    struct PendingStackedLayer {
        gate_up_blocks: Option<Vec<u8>>,
        gate_up_scales: Option<Vec<u8>>,
        down_blocks: Option<Vec<u8>>,
        down_scales: Option<Vec<u8>>,
        gate_up_bias: Option<Vec<f32>>,
        down_bias: Option<Vec<f32>>,
    }

    fn interleave_stacked_mxfp4_pair(
        blocks: &[u8],
        scales: &[u8],
        e: usize,
        inter: usize,
        n_blocks: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let row_bytes = n_blocks * crate::mxfp4::MXFP4_BLOCK_BYTES;
        let mut gate_out = Vec::with_capacity(inter * row_bytes);
        let mut up_out = Vec::with_capacity(inter * row_bytes);
        let exp_rows = 2 * inter;
        for r in 0..inter {
            for (dst, sub_row) in [(&mut gate_out, 2 * r), (&mut up_out, 2 * r + 1)] {
                let row_idx = e * exp_rows + sub_row;
                let s_off = row_idx * n_blocks;
                let b_off = row_idx * n_blocks * 16;
                for blk in 0..n_blocks {
                    dst.push(scales[s_off + blk]);
                    dst.extend_from_slice(&blocks[b_off + blk * 16..b_off + (blk + 1) * 16]);
                }
            }
        }
        (gate_out, up_out)
    }

    fn extract_stacked_down_mxfp4(
        blocks: &[u8],
        scales: &[u8],
        e: usize,
        h: usize,
        n_blocks: usize,
    ) -> Vec<u8> {
        let row_bytes = n_blocks * crate::mxfp4::MXFP4_BLOCK_BYTES;
        let mut out = Vec::with_capacity(h * row_bytes);
        for r in 0..h {
            let row_idx = e * h + r;
            let s_off = row_idx * n_blocks;
            let b_off = row_idx * n_blocks * 16;
            for blk in 0..n_blocks {
                out.push(scales[s_off + blk]);
                out.extend_from_slice(&blocks[b_off + blk * 16..b_off + (blk + 1) * 16]);
            }
        }
        out
    }

    /// Streams SafeTensors shards from `model_dir` one shard at a time into `out_dir`.
    pub fn pack_hf_dir(
        model_dir: &Path,
        out_dir: &Path,
        delete_verified_shards: bool,
    ) -> Result<PackHfSummary> {
        pack_model_dir_with_meta(model_dir, out_dir, delete_verified_shards, None, None)
    }

    /// Streams SafeTensors shards from `model_dir` into `out_dir`, optionally injecting CLI `model_id` / `license`.
    pub fn pack_model_dir_with_meta(
        model_dir: &Path,
        out_dir: &Path,
        delete_verified_shards: bool,
        cli_model_id: Option<&str>,
        cli_license: Option<&str>,
    ) -> Result<PackHfSummary> {
        enforce_readonly_gate()?;

        let clean_hf = validate_dir_nofollow(model_dir)?;
        let abs_out = resolve_nofollow_path(out_dir)?;
        let out_parent = abs_out.parent().ok_or_else(|| {
            InferError::policy("invalid_out_dir", "--out-dir must have a parent directory")
        })?;
        let clean_parent = validate_dir_nofollow(out_parent)?;
        let mut out_existed_empty = false;
        if let Ok(meta) = fs::symlink_metadata(&abs_out) {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(InferError::policy(
                    "invalid_out_dir",
                    "--out-dir must not be a symlink or non-directory",
                ));
            }
            let mut rd = fs::read_dir(&abs_out)
                .map_err(|e| InferError::new("out_readdir_failed", e.to_string()))?;
            if rd.next().is_some() {
                return Err(InferError::policy(
                    "out_dir_occupied",
                    format!(
                        "--out-dir {} already exists and is non-empty",
                        abs_out.display()
                    ),
                ));
            }
            out_existed_empty = true;
        }

        let sums_path = clean_hf.join("SHA256SUMS");
        let hf_sums = match fs::symlink_metadata(&sums_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(InferError::policy(
                        "model_sha256sums_unsafe",
                        "input SHA256SUMS must be a regular non-symlink file",
                    ));
                }
                Some(parse_sha256sums_map(&clean_hf)?)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                return Err(InferError::policy(
                    "model_sha256sums_stat_failed",
                    format!("{}: {e}", sums_path.display()),
                ));
            }
        };

        let cfg_path = clean_hf.join("config.json");
        let cfg_bytes = read_regular_nofollow_capped(&cfg_path, MAX_TEXT_FILE_BYTES)?;
        if let Some(sums) = &hf_sums {
            let exp = sums.get("config.json").ok_or_else(|| {
                InferError::policy(
                    "model_missing_config_sha256",
                    "config.json missing from input SHA256SUMS",
                )
            })?;
            if &sha256_bytes(&cfg_bytes) != exp {
                return Err(InferError::policy(
                    "model_config_sha256_mismatch",
                    "config.json SHA-256 mismatch against input SHA256SUMS",
                ));
            }
        }
        let cfg_str = String::from_utf8(cfg_bytes)
            .map_err(|_| InferError::policy("config_utf8", "config.json must be valid UTF-8"))?;
        let mut cfg_json = strict_json_parse(&cfg_str)?;
        {
            let JsonValue::Obj(ref mut cfg_obj) = cfg_json else {
                return Err(InferError::policy(
                    "invalid_config",
                    "config.json root must be an object",
                ));
            };
            match cfg_obj.get("model_id") {
                None => {
                    if let Some(m_id) = cli_model_id {
                        cfg_obj.insert("model_id".to_string(), JsonValue::Str(m_id.to_string()));
                    }
                }
                Some(JsonValue::Str(existing)) => {
                    if let Some(m_id) = cli_model_id {
                        if existing != m_id {
                            return Err(InferError::policy(
                                "model_id_conflict",
                                format!(
                                    "--model-id '{m_id}' conflicts with config.json '{existing}'"
                                ),
                            ));
                        }
                    }
                }
                Some(_) => {
                    return Err(InferError::policy(
                        "invalid_model_id",
                        "config.json model_id must be a string",
                    ));
                }
            }
            match cfg_obj.get("license") {
                None => {
                    if let Some(lic) = cli_license {
                        cfg_obj.insert("license".to_string(), JsonValue::Str(lic.to_string()));
                    }
                }
                Some(JsonValue::Str(existing)) => {
                    if let Some(lic) = cli_license {
                        if existing != lic {
                            return Err(InferError::policy(
                                "license_conflict",
                                format!(
                                    "--license '{lic}' conflicts with config.json '{existing}'"
                                ),
                            ));
                        }
                    }
                }
                Some(_) => {
                    return Err(InferError::policy(
                        "invalid_license",
                        "config.json license must be a string",
                    ));
                }
            }
        }

        let tok_path = clean_hf.join("tokenizer.json");
        let tok_bytes = read_regular_nofollow_capped(&tok_path, 64 * 1024 * 1024)?;
        if let Some(sums) = &hf_sums {
            let exp = sums.get("tokenizer.json").ok_or_else(|| {
                InferError::policy(
                    "model_missing_tokenizer_sha256",
                    "tokenizer.json missing from input SHA256SUMS",
                )
            })?;
            if &sha256_bytes(&tok_bytes) != exp {
                return Err(InferError::policy(
                    "model_tokenizer_sha256_mismatch",
                    "tokenizer.json SHA-256 mismatch against input SHA256SUMS",
                ));
            }
        }
        let tok_valid = Tokenizer::from_json_bytes(&tok_bytes)?;

        let mut shard_names: Vec<String> = Vec::new();
        for entry in fs::read_dir(&clean_hf)
            .map_err(|e| InferError::new("model_readdir_failed", e.to_string()))?
        {
            let entry = entry.map_err(|e| InferError::new("model_readdir_entry", e.to_string()))?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".safetensors") {
                shard_names.push(name);
            }
        }
        shard_names.sort();
        if shard_names.is_empty() {
            return Err(InferError::policy(
                "no_safetensors_shards",
                format!("no .safetensors shards found in {}", clean_hf.display()),
            ));
        }

        let index_path = clean_hf.join("model.safetensors.index.json");
        let expected_index_map: Option<BTreeMap<String, String>> = match fs::symlink_metadata(
            &index_path,
        ) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(InferError::policy(
                        "model_index_unsafe",
                        "model.safetensors.index.json must be a regular non-symlink file",
                    ));
                }
                let idx_bytes = read_regular_nofollow_capped(&index_path, MAX_TEXT_FILE_BYTES)?;
                if let Some(sums) = &hf_sums {
                    let exp = sums.get("model.safetensors.index.json").ok_or_else(|| {
                        InferError::policy(
                            "model_missing_index_sha256",
                            "model.safetensors.index.json missing from input SHA256SUMS",
                        )
                    })?;
                    if &sha256_bytes(&idx_bytes) != exp {
                        return Err(InferError::policy(
                            "model_index_sha256_mismatch",
                            "model.safetensors.index.json SHA-256 mismatch against input SHA256SUMS",
                        ));
                    }
                }
                let idx_str = String::from_utf8(idx_bytes).map_err(|_| {
                    InferError::policy("index_utf8", "model.safetensors.index.json must be UTF-8")
                })?;
                let idx_json = strict_json_parse(&idx_str)?;
                let wmap = idx_json
                    .get("weight_map")
                    .and_then(|v| v.as_obj())
                    .ok_or_else(|| {
                        InferError::policy(
                            "invalid_index_json",
                            "model.safetensors.index.json missing weight_map object",
                        )
                    })?;
                let shard_set: BTreeSet<&str> = shard_names.iter().map(String::as_str).collect();
                let mut exp_map = BTreeMap::new();
                for (tname, shard_val) in wmap {
                    let sname = shard_val.as_str().ok_or_else(|| {
                        InferError::policy(
                            "invalid_index_json",
                            "weight_map values must be strings",
                        )
                    })?;
                    if !shard_set.contains(sname) {
                        return Err(InferError::policy(
                            "index_missing_shard",
                            format!("index references missing shard '{sname}'"),
                        ));
                    }
                    exp_map.insert(tname.clone(), sname.to_string());
                }
                Some(exp_map)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                return Err(InferError::policy(
                    "model_index_stat_failed",
                    format!("{}: {e}", index_path.display()),
                ));
            }
        };

        // Inspect shard headers to detect omitted optional HF flags (has_sinks / router_bias / expert_bias / attention_bias)
        // and normalize HF rope_scaling -> rope_parameters and eos_token_id -> eos_token_ids
        {
            use std::io::Read;
            let mut saw_sinks = false;
            let mut saw_router_bias = false;
            let mut saw_expert_bias = false;
            let mut saw_attention_bias = false;
            for shard_name in &shard_names {
                let sp = clean_hf.join(shard_name);
                let mut f = crate::security::open_regular_nofollow(&sp)?;
                let mut len_buf = [0u8; 8];
                if f.read_exact(&mut len_buf).is_err() {
                    continue;
                }
                let hlen = u64::from_le_bytes(len_buf) as usize;
                if hlen == 0 || hlen > MAX_SAFETENSORS_HEADER_BYTES {
                    continue;
                }
                let mut hbuf = vec![0u8; hlen];
                if f.read_exact(&mut hbuf).is_err() {
                    continue;
                }
                if let Ok(hs) = std::str::from_utf8(&hbuf) {
                    if let Ok(hj) = strict_json_parse(hs) {
                        if let Some(ho) = hj.as_obj() {
                            for k in ho.keys() {
                                if k.ends_with(".self_attn.sinks") {
                                    saw_sinks = true;
                                } else if k.ends_with(".mlp.router.bias") {
                                    saw_router_bias = true;
                                } else if k.ends_with(".mlp.experts.gate_up_proj_bias")
                                    || k.ends_with(".mlp.experts.down_proj_bias")
                                    || k.ends_with(".gate_proj.bias")
                                    || k.ends_with(".up_proj.bias")
                                    || k.ends_with(".down_proj.bias")
                                {
                                    saw_expert_bias = true;
                                } else if k.ends_with(".self_attn.q_proj.bias")
                                    || k.ends_with(".self_attn.k_proj.bias")
                                    || k.ends_with(".self_attn.v_proj.bias")
                                    || k.ends_with(".self_attn.o_proj.bias")
                                {
                                    saw_attention_bias = true;
                                }
                            }
                        }
                    }
                }
            }
            if let JsonValue::Obj(ref mut cfg_obj) = cfg_json {
                if saw_sinks && !cfg_obj.contains_key("has_sinks") {
                    cfg_obj.insert("has_sinks".to_string(), JsonValue::Bool(true));
                }
                if saw_router_bias && !cfg_obj.contains_key("router_bias") {
                    cfg_obj.insert("router_bias".to_string(), JsonValue::Bool(true));
                }
                if saw_expert_bias && !cfg_obj.contains_key("expert_bias") {
                    cfg_obj.insert("expert_bias".to_string(), JsonValue::Bool(true));
                }
                if saw_attention_bias && !cfg_obj.contains_key("attention_bias") {
                    cfg_obj.insert("attention_bias".to_string(), JsonValue::Bool(true));
                }
                if let Some(rs) = cfg_obj.get("rope_scaling").cloned() {
                    if !matches!(rs, JsonValue::Null) {
                        if let Some(rp) = cfg_obj.get("rope_parameters") {
                            if rp.to_json_string() != rs.to_json_string() {
                                return Err(InferError::policy(
                                    "rope_config_conflict",
                                    "rope_scaling and rope_parameters both set and disagree",
                                ));
                            }
                        } else {
                            cfg_obj.insert("rope_parameters".to_string(), rs);
                        }
                    }
                }
                if !cfg_obj.contains_key("eos_token_ids") {
                    if let Some(eti) = cfg_obj.get("eos_token_id").cloned() {
                        match eti {
                            JsonValue::Int(n) => {
                                cfg_obj.insert(
                                    "eos_token_ids".to_string(),
                                    JsonValue::Arr(vec![JsonValue::Int(n)]),
                                );
                            }
                            JsonValue::Arr(a) => {
                                cfg_obj.insert("eos_token_ids".to_string(), JsonValue::Arr(a));
                            }
                            JsonValue::Null => {}
                            _ => {
                                return Err(InferError::policy(
                                    "invalid_config_field",
                                    "eos_token_id must be integer or array",
                                ));
                            }
                        }
                    }
                }
            }
        }
        let config = GptOssConfig::from_json(&cfg_json)?;
        if tok_valid.vocab_size() > config.vocab_size {
            return Err(InferError::policy(
                "tokenizer_vocab_exceeds_config",
                format!(
                    "tokenizer vocab size {} exceeds config vocab_size {}",
                    tok_valid.vocab_size(),
                    config.vocab_size
                ),
            ));
        }

        static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut stage_dir = PathBuf::new();
        for _ in 0..64 {
            let seq = STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cand =
                clean_parent.join(format!(".aug_gptoss_stage_{}_{}", std::process::id(), seq));
            match DirBuilder::new().mode(0o700).create(&cand) {
                Ok(()) => {
                    stage_dir = cand;
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(InferError::new(
                        "pack_stage_mkdir_failed",
                        format!("{}: {e}", cand.display()),
                    ))
                }
            }
        }
        if stage_dir.as_os_str().is_empty() {
            return Err(InferError::new(
                "pack_stage_mkdir_failed",
                "exhausted staging dir attempts",
            ));
        }
        struct StageCleanup(PathBuf);
        impl Drop for StageCleanup {
            fn drop(&mut self) {
                if self.0.exists() {
                    let _ = fs::remove_dir_all(&self.0);
                }
            }
        }
        let _stage_guard = StageCleanup(stage_dir.clone());

        let tok_out_path = stage_dir.join("tokenizer.json");
        atomic_write_nofollow(&tok_out_path, &tok_bytes)?;

        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let v = config.vocab_size;

        // Precompute exact dense_weights.bin byte offsets & expected shapes matching GptOssEngine::open_bundle
        let mut dense_offsets: BTreeMap<String, (u64, usize, Vec<usize>)> = BTreeMap::new();
        let mut cursor = 0u64;
        let mut reg_dense = |name: String, shape: Vec<usize>| -> Result<()> {
            let elems = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    InferError::policy("dense_shape_overflow", "dense shape overflow")
                })?;
            let bytes = elems
                .checked_mul(4)
                .ok_or_else(|| InferError::policy("dense_byte_overflow", "dense byte overflow"))?;
            dense_offsets.insert(name, (cursor, bytes, shape));
            cursor = cursor.checked_add(bytes as u64).ok_or_else(|| {
                InferError::policy("dense_cursor_overflow", "dense cursor overflow")
            })?;
            Ok(())
        };
        reg_dense("model.embed_tokens.weight".to_string(), vec![v, h])?;
        reg_dense("model.norm.weight".to_string(), vec![h])?;
        reg_dense("lm_head.weight".to_string(), vec![v, h])?;
        for l in 0..config.num_hidden_layers {
            let p = format!("model.layers.{l}");
            reg_dense(format!("{p}.input_layernorm.weight"), vec![h])?;
            reg_dense(format!("{p}.post_attention_layernorm.weight"), vec![h])?;
            reg_dense(format!("{p}.self_attn.q_proj.weight"), vec![q_dim, h])?;
            reg_dense(format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h])?;
            reg_dense(format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h])?;
            reg_dense(format!("{p}.self_attn.o_proj.weight"), vec![h, q_dim])?;
            if config.attention_bias {
                reg_dense(format!("{p}.self_attn.q_proj.bias"), vec![q_dim])?;
                reg_dense(format!("{p}.self_attn.k_proj.bias"), vec![kv_dim])?;
                reg_dense(format!("{p}.self_attn.v_proj.bias"), vec![kv_dim])?;
                reg_dense(format!("{p}.self_attn.o_proj.bias"), vec![h])?;
            }
            if config.has_sinks {
                reg_dense(
                    format!("{p}.self_attn.sinks"),
                    vec![config.num_attention_heads],
                )?;
            }
            reg_dense(
                format!("{p}.mlp.router.weight"),
                vec![config.num_local_experts, h],
            )?;
            if config.router_bias {
                reg_dense(
                    format!("{p}.mlp.router.bias"),
                    vec![config.num_local_experts],
                )?;
            }
        }

        let dense_path = stage_dir.join("dense_weights.bin");
        let mut dense_file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .mode(0o644)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&dense_path)
            .map_err(|e| InferError::new("dense_open_failed", e.to_string()))?;
        dense_file
            .set_len(cursor)
            .map_err(|e| InferError::new("dense_set_len_failed", e.to_string()))?;

        let mut seen_dense: BTreeSet<String> = BTreeSet::new();
        let mut actual_tensor_shards: BTreeMap<String, String> = BTreeMap::new();
        let mut pending_experts: BTreeMap<(usize, usize), PendingExpert> = BTreeMap::new();
        let mut pending_stacked: BTreeMap<usize, PendingStackedLayer> = BTreeMap::new();
        let mut written_experts: BTreeMap<(usize, usize), (String, String)> = BTreeMap::new();
        let mut verified_shard_ids: Vec<(PathBuf, u64, u64, u64)> = Vec::new();
        let expected_exp_len = expected_expert_pack_bytes(&config)?;

        for shard_name in &shard_names {
            let shard_path = clean_hf.join(shard_name);
            let pre_meta = fs::symlink_metadata(&shard_path).map_err(|e| {
                InferError::policy(
                    "shard_stat_failed",
                    format!("{}: {e}", shard_path.display()),
                )
            })?;
            if !pre_meta.file_type().is_file()
                || pre_meta.file_type().is_symlink()
                || pre_meta.nlink() != 1
            {
                return Err(InferError::policy(
                    "shard_nonregular_or_link",
                    format!(
                        "refusing non-regular or linked shard {}",
                        shard_path.display()
                    ),
                ));
            }
            let mapped = MmapFile::open_readonly(&shard_path)?;
            let shard_bytes = mapped.as_slice();
            let actual_shard_hex = sha256_bytes(shard_bytes);
            if let Some(sums) = &hf_sums {
                let want_hex = sums.get(shard_name).ok_or_else(|| {
                    InferError::policy(
                        "missing_shard_sha256",
                        format!("shard '{shard_name}' not listed in SHA256SUMS"),
                    )
                })?;
                if &actual_shard_hex != want_hex {
                    return Err(InferError::policy(
                        "shard_sha256_mismatch",
                        format!("shard '{shard_name}' SHA-256 mismatch"),
                    ));
                }
            }

            if shard_bytes.len() < 8 {
                return Err(InferError::policy("corrupt_safetensors", "shard < 8 bytes"));
            }
            let header_len =
                u64::from_le_bytes(shard_bytes[..8].try_into().unwrap_or([0; 8])) as usize;
            if header_len == 0
                || header_len > MAX_SAFETENSORS_HEADER_BYTES
                || 8usize.saturating_add(header_len) > shard_bytes.len()
            {
                return Err(InferError::policy(
                    "corrupt_safetensors",
                    format!("invalid SafeTensors header length {header_len}"),
                ));
            }
            let header_str = std::str::from_utf8(&shard_bytes[8..8 + header_len])
                .map_err(|_| InferError::policy("corrupt_safetensors", "header not UTF-8"))?;
            let header_json = strict_json_parse(header_str)?;
            let header_obj = header_json.as_obj().ok_or_else(|| {
                InferError::policy("corrupt_safetensors", "header must be object")
            })?;
            let data_base = 8 + header_len;
            let mut covered_ranges: Vec<(usize, usize)> = Vec::new();

            for (tname, tmeta) in header_obj {
                if tname == "__metadata__" {
                    continue;
                }
                if actual_tensor_shards
                    .insert(tname.clone(), shard_name.clone())
                    .is_some()
                {
                    return Err(InferError::policy(
                        "duplicate_tensor",
                        format!("tensor '{tname}' appears in multiple shards"),
                    ));
                }
                let dtype = tmeta
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| InferError::policy("corrupt_safetensors", "missing dtype"))?;
                let shape_arr = tmeta
                    .get("shape")
                    .and_then(|v| v.as_arr())
                    .ok_or_else(|| InferError::policy("corrupt_safetensors", "missing shape"))?;
                let mut elems = 1usize;
                let mut dims = Vec::with_capacity(shape_arr.len());
                for sv in shape_arr {
                    let d_val = sv.as_u64().ok_or_else(|| {
                        InferError::policy("corrupt_safetensors", "shape dim not u64")
                    })? as usize;
                    elems = elems.checked_mul(d_val).ok_or_else(|| {
                        InferError::policy("safetensors_overflow", "tensor elem count overflow")
                    })?;
                    dims.push(d_val);
                }
                let offs = tmeta
                    .get("data_offsets")
                    .and_then(|v| v.as_arr())
                    .ok_or_else(|| {
                        InferError::policy("corrupt_safetensors", "missing data_offsets")
                    })?;
                if offs.len() != 2 {
                    return Err(InferError::policy(
                        "corrupt_safetensors",
                        "bad data_offsets",
                    ));
                }
                let rel_start_u64 = offs[0].as_u64().ok_or_else(|| {
                    InferError::policy("corrupt_safetensors", "data_offsets[0] not u64")
                })?;
                let rel_end_u64 = offs[1].as_u64().ok_or_else(|| {
                    InferError::policy("corrupt_safetensors", "data_offsets[1] not u64")
                })?;
                let rel_start = usize::try_from(rel_start_u64)
                    .map_err(|_| InferError::policy("safetensors_overflow", "offset overflow"))?;
                let rel_end = usize::try_from(rel_end_u64)
                    .map_err(|_| InferError::policy("safetensors_overflow", "offset overflow"))?;
                let abs_start = data_base
                    .checked_add(rel_start)
                    .ok_or_else(|| InferError::policy("safetensors_overflow", "start overflow"))?;
                let abs_end = data_base
                    .checked_add(rel_end)
                    .ok_or_else(|| InferError::policy("safetensors_overflow", "end overflow"))?;
                if rel_start > rel_end || abs_end > shard_bytes.len() {
                    return Err(InferError::policy(
                        "corrupt_safetensors",
                        format!("tensor '{tname}' offsets out of bounds"),
                    ));
                }
                covered_ranges.push((abs_start, abs_end));
                let raw = &shard_bytes[abs_start..abs_end];

                if let Some((file_off, want_bytes, want_shape)) = dense_offsets.get(tname) {
                    if !seen_dense.insert(tname.clone()) {
                        return Err(InferError::policy(
                            "duplicate_tensor",
                            format!("duplicate dense tensor '{tname}'"),
                        ));
                    }
                    if &dims != want_shape {
                        return Err(InferError::policy(
                            "dense_shape_mismatch",
                            format!(
                                "dense tensor '{tname}' shape {:?} != {:?}",
                                dims, want_shape
                            ),
                        ));
                    }
                    let vals = decode_tensor_to_f32(raw, dtype, elems)?;
                    let le = f32_slice_to_le_bytes(&vals);
                    if le.len() != *want_bytes {
                        return Err(InferError::policy(
                            "dense_tensor_len_mismatch",
                            format!("dense tensor '{tname}' len {} != {want_bytes}", le.len()),
                        ));
                    }
                    dense_file
                        .seek(SeekFrom::Start(*file_off))
                        .map_err(|e| InferError::new("dense_seek_failed", e.to_string()))?;
                    dense_file
                        .write_all(&le)
                        .map_err(|e| InferError::new("dense_write_failed", e.to_string()))?;
                    continue;
                }

                if let Some(rest) = tname.strip_prefix("model.layers.") {
                    let parts: Vec<&str> = rest.split('.').collect();
                    if parts.len() == 4 && parts[1] == "mlp" && parts[2] == "experts" {
                        let l_idx: usize = parts[0].parse().map_err(|_| {
                            InferError::policy("corrupt_safetensors", "bad layer index")
                        })?;
                        if l_idx >= config.num_hidden_layers {
                            return Err(InferError::policy(
                                "expert_index_oob",
                                format!("layer {l_idx} out of bounds"),
                            ));
                        }
                        let e_cnt = config.num_local_experts;
                        let inter = config.intermediate_size;
                        let n_blocks_h = h.div_ceil(crate::mxfp4::MXFP4_BLOCK_ELEMS);
                        let n_blocks_i = inter.div_ceil(crate::mxfp4::MXFP4_BLOCK_ELEMS);
                        let checked_prod = |factors: &[usize]| -> Result<usize> {
                            factors
                                .iter()
                                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                                .ok_or_else(|| {
                                    InferError::policy(
                                        "safetensors_overflow",
                                        "stacked expert shape overflow",
                                    )
                                })
                        };
                        let two_inter = checked_prod(&[2, inter])?;
                        let gu_blocks_flat = checked_prod(&[n_blocks_h, 16])?;
                        let down_blocks_flat = checked_prod(&[n_blocks_i, 16])?;
                        let stacked = pending_stacked.entry(l_idx).or_default();
                        match parts[3] {
                            "gate_up_proj_blocks" => {
                                let want_len = checked_prod(&[e_cnt, two_inter, n_blocks_h, 16])?;
                                let valid_shape = dims == [e_cnt, two_inter, n_blocks_h, 16]
                                    || dims == [e_cnt, two_inter, gu_blocks_flat];
                                if dtype != "U8" || !valid_shape || raw.len() != want_len {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid gate_up_proj_blocks",
                                    ));
                                }
                                if stacked.gate_up_blocks.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate gate_up_proj_blocks",
                                    ));
                                }
                                stacked.gate_up_blocks = Some(raw.to_vec());
                            }
                            "gate_up_proj_scales" => {
                                let want_len = checked_prod(&[e_cnt, two_inter, n_blocks_h])?;
                                if dtype != "U8"
                                    || dims != [e_cnt, two_inter, n_blocks_h]
                                    || raw.len() != want_len
                                {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid gate_up_proj_scales",
                                    ));
                                }
                                if raw.contains(&0xFF) {
                                    return Err(InferError::policy(
                                        "mxfp4_nan_scale",
                                        "reserved E8M0 scale 0xFF in gate_up_proj_scales",
                                    ));
                                }
                                if stacked.gate_up_scales.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate gate_up_proj_scales",
                                    ));
                                }
                                stacked.gate_up_scales = Some(raw.to_vec());
                            }
                            "down_proj_blocks" => {
                                let want_len = checked_prod(&[e_cnt, h, n_blocks_i, 16])?;
                                let valid_shape = dims == [e_cnt, h, n_blocks_i, 16]
                                    || dims == [e_cnt, h, down_blocks_flat];
                                if dtype != "U8" || !valid_shape || raw.len() != want_len {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid down_proj_blocks",
                                    ));
                                }
                                if stacked.down_blocks.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate down_proj_blocks",
                                    ));
                                }
                                stacked.down_blocks = Some(raw.to_vec());
                            }
                            "down_proj_scales" => {
                                let want_len = checked_prod(&[e_cnt, h, n_blocks_i])?;
                                if dtype != "U8"
                                    || dims != [e_cnt, h, n_blocks_i]
                                    || raw.len() != want_len
                                {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid down_proj_scales",
                                    ));
                                }
                                if raw.contains(&0xFF) {
                                    return Err(InferError::policy(
                                        "mxfp4_nan_scale",
                                        "reserved E8M0 scale 0xFF in down_proj_scales",
                                    ));
                                }
                                if stacked.down_scales.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate down_proj_scales",
                                    ));
                                }
                                stacked.down_scales = Some(raw.to_vec());
                            }
                            "gate_up_proj_bias" if config.expert_bias => {
                                if dims != [e_cnt, two_inter] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid gate_up_proj_bias",
                                    ));
                                }
                                if stacked.gate_up_bias.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate gate_up_proj_bias",
                                    ));
                                }
                                stacked.gate_up_bias =
                                    Some(decode_tensor_to_f32(raw, dtype, elems)?);
                            }
                            "down_proj_bias" if config.expert_bias => {
                                if dims != [e_cnt, h] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid down_proj_bias",
                                    ));
                                }
                                if stacked.down_bias.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate down_proj_bias",
                                    ));
                                }
                                stacked.down_bias = Some(decode_tensor_to_f32(raw, dtype, elems)?);
                            }
                            _ => {
                                return Err(InferError::policy(
                                    "unsupported_expert_tensor",
                                    format!("unsupported stacked expert tensor '{tname}'"),
                                ));
                            }
                        }

                        if stacked.gate_up_blocks.is_some() && stacked.gate_up_scales.is_some() {
                            let blocks = stacked.gate_up_blocks.take().unwrap();
                            let scales = stacked.gate_up_scales.take().unwrap();
                            for e_idx in 0..e_cnt {
                                if written_experts.contains_key(&(l_idx, e_idx)) {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate stacked gate_up expert",
                                    ));
                                }
                                let (g_mxfp4, u_mxfp4) = interleave_stacked_mxfp4_pair(
                                    &blocks, &scales, e_idx, inter, n_blocks_h,
                                );
                                let entry = pending_experts.entry((l_idx, e_idx)).or_default();
                                if entry.gate.is_some() || entry.up.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "mixed stacked/per-expert gate_up",
                                    ));
                                }
                                entry.gate = Some(g_mxfp4);
                                entry.up = Some(u_mxfp4);
                            }
                        }
                        if stacked.down_blocks.is_some() && stacked.down_scales.is_some() {
                            let blocks = stacked.down_blocks.take().unwrap();
                            let scales = stacked.down_scales.take().unwrap();
                            for e_idx in 0..e_cnt {
                                if written_experts.contains_key(&(l_idx, e_idx)) {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate stacked down expert",
                                    ));
                                }
                                let d_mxfp4 = extract_stacked_down_mxfp4(
                                    &blocks, &scales, e_idx, h, n_blocks_i,
                                );
                                let entry = pending_experts.entry((l_idx, e_idx)).or_default();
                                if entry.down.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "mixed stacked/per-expert down",
                                    ));
                                }
                                entry.down = Some(d_mxfp4);
                            }
                        }
                        if let Some(gub) = stacked.gate_up_bias.take() {
                            for e_idx in 0..e_cnt {
                                if written_experts.contains_key(&(l_idx, e_idx)) {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate stacked gate_up_bias",
                                    ));
                                }
                                let mut g_vals = Vec::with_capacity(inter);
                                let mut u_vals = Vec::with_capacity(inter);
                                for r in 0..inter {
                                    g_vals.push(gub[e_idx * 2 * inter + 2 * r]);
                                    u_vals.push(gub[e_idx * 2 * inter + 2 * r + 1]);
                                }
                                let entry = pending_experts.entry((l_idx, e_idx)).or_default();
                                if entry.gate_bias.is_some() || entry.up_bias.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate gate_up bias",
                                    ));
                                }
                                entry.gate_bias = Some(f32_slice_to_le_bytes(&g_vals));
                                entry.up_bias = Some(f32_slice_to_le_bytes(&u_vals));
                            }
                        }
                        if let Some(db) = stacked.down_bias.take() {
                            for e_idx in 0..e_cnt {
                                if written_experts.contains_key(&(l_idx, e_idx)) {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate stacked down_bias",
                                    ));
                                }
                                let entry = pending_experts.entry((l_idx, e_idx)).or_default();
                                if entry.down_bias.is_some() {
                                    return Err(InferError::policy(
                                        "duplicate_expert_tensor",
                                        "duplicate down bias",
                                    ));
                                }
                                entry.down_bias =
                                    Some(f32_slice_to_le_bytes(&db[e_idx * h..(e_idx + 1) * h]));
                            }
                        }

                        for e_idx in 0..e_cnt {
                            let ready = pending_experts.get(&(l_idx, e_idx)).is_some_and(|entry| {
                                entry.gate.is_some()
                                    && entry.up.is_some()
                                    && entry.down.is_some()
                                    && (!config.expert_bias
                                        || (entry.gate_bias.is_some()
                                            && entry.up_bias.is_some()
                                            && entry.down_bias.is_some()))
                            });
                            if ready {
                                let done = pending_experts.remove(&(l_idx, e_idx)).unwrap();
                                let mut cube = Vec::with_capacity(expected_exp_len);
                                cube.extend_from_slice(EXPERT_PACK_MAGIC);
                                cube.extend_from_slice(done.gate.as_deref().unwrap_or(&[]));
                                cube.extend_from_slice(done.up.as_deref().unwrap_or(&[]));
                                cube.extend_from_slice(done.down.as_deref().unwrap_or(&[]));
                                if config.expert_bias {
                                    cube.extend_from_slice(
                                        done.gate_bias.as_deref().unwrap_or(&[]),
                                    );
                                    cube.extend_from_slice(done.up_bias.as_deref().unwrap_or(&[]));
                                    cube.extend_from_slice(
                                        done.down_bias.as_deref().unwrap_or(&[]),
                                    );
                                }
                                if cube.len() != expected_exp_len {
                                    return Err(InferError::policy(
                                        "expert_pack_size_mismatch",
                                        format!("expert ({l_idx},{e_idx}) cube len {} != {expected_exp_len}", cube.len()),
                                    ));
                                }
                                let rel = format!("expert_{l_idx}_{e_idx}.bin");
                                let exp_out_path = stage_dir.join(&rel);
                                atomic_write_nofollow(&exp_out_path, &cube)?;
                                let cube_hex = sha256_bytes(&cube);
                                written_experts.insert((l_idx, e_idx), (rel, cube_hex));
                            }
                        }
                        continue;
                    }
                    if parts.len() == 6 && parts[1] == "mlp" && parts[2] == "experts" {
                        let l_idx: usize = parts[0].parse().map_err(|_| {
                            InferError::policy("corrupt_safetensors", "bad layer index")
                        })?;
                        let e_idx: usize = parts[3].parse().map_err(|_| {
                            InferError::policy("corrupt_safetensors", "bad expert index")
                        })?;
                        if l_idx >= config.num_hidden_layers || e_idx >= config.num_local_experts {
                            return Err(InferError::policy(
                                "expert_index_oob",
                                format!("expert ({l_idx},{e_idx}) out of bounds"),
                            ));
                        }
                        if written_experts.contains_key(&(l_idx, e_idx)) {
                            return Err(InferError::policy(
                                "duplicate_expert_tensor",
                                format!("duplicate tensor for completed expert ({l_idx},{e_idx})"),
                            ));
                        }
                        let vals = decode_tensor_to_f32(raw, dtype, elems)?;
                        let entry = pending_experts.entry((l_idx, e_idx)).or_default();
                        match (parts[4], parts[5]) {
                            ("gate_proj", "weight") => {
                                if entry.gate.is_some() || dims != [config.intermediate_size, h] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid gate_proj.weight",
                                    ));
                                }
                                entry.gate = Some(encode_f32_matrix_to_mxfp4(
                                    &vals,
                                    config.intermediate_size,
                                    h,
                                )?);
                            }
                            ("up_proj", "weight") => {
                                if entry.up.is_some() || dims != [config.intermediate_size, h] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid up_proj.weight",
                                    ));
                                }
                                entry.up = Some(encode_f32_matrix_to_mxfp4(
                                    &vals,
                                    config.intermediate_size,
                                    h,
                                )?);
                            }
                            ("down_proj", "weight") => {
                                if entry.down.is_some() || dims != [h, config.intermediate_size] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid down_proj.weight",
                                    ));
                                }
                                entry.down = Some(encode_f32_matrix_to_mxfp4(
                                    &vals,
                                    h,
                                    config.intermediate_size,
                                )?);
                            }
                            ("gate_proj", "bias") if config.expert_bias => {
                                if entry.gate_bias.is_some() || dims != [config.intermediate_size] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid gate_proj.bias",
                                    ));
                                }
                                entry.gate_bias = Some(f32_slice_to_le_bytes(&vals));
                            }
                            ("up_proj", "bias") if config.expert_bias => {
                                if entry.up_bias.is_some() || dims != [config.intermediate_size] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid up_proj.bias",
                                    ));
                                }
                                entry.up_bias = Some(f32_slice_to_le_bytes(&vals));
                            }
                            ("down_proj", "bias") if config.expert_bias => {
                                if entry.down_bias.is_some() || dims != [h] {
                                    return Err(InferError::policy(
                                        "expert_shape_or_dup",
                                        "invalid down_proj.bias",
                                    ));
                                }
                                entry.down_bias = Some(f32_slice_to_le_bytes(&vals));
                            }
                            _ => {
                                return Err(InferError::policy(
                                    "unsupported_expert_tensor",
                                    format!("unsupported expert tensor '{tname}'"),
                                ));
                            }
                        }

                        let ready = entry.gate.is_some()
                            && entry.up.is_some()
                            && entry.down.is_some()
                            && (!config.expert_bias
                                || (entry.gate_bias.is_some()
                                    && entry.up_bias.is_some()
                                    && entry.down_bias.is_some()));
                        if ready {
                            let done = pending_experts.remove(&(l_idx, e_idx)).unwrap();
                            let mut cube = Vec::with_capacity(expected_exp_len);
                            cube.extend_from_slice(EXPERT_PACK_MAGIC);
                            cube.extend_from_slice(done.gate.as_deref().unwrap_or(&[]));
                            cube.extend_from_slice(done.up.as_deref().unwrap_or(&[]));
                            cube.extend_from_slice(done.down.as_deref().unwrap_or(&[]));
                            if config.expert_bias {
                                cube.extend_from_slice(done.gate_bias.as_deref().unwrap_or(&[]));
                                cube.extend_from_slice(done.up_bias.as_deref().unwrap_or(&[]));
                                cube.extend_from_slice(done.down_bias.as_deref().unwrap_or(&[]));
                            }
                            if cube.len() != expected_exp_len {
                                return Err(InferError::policy(
                                    "expert_pack_size_mismatch",
                                    format!("expert ({l_idx},{e_idx}) cube len {} != {expected_exp_len}", cube.len()),
                                ));
                            }
                            let rel = format!("expert_{l_idx}_{e_idx}.bin");
                            let exp_out_path = stage_dir.join(&rel);
                            atomic_write_nofollow(&exp_out_path, &cube)?;
                            let cube_hex = sha256_bytes(&cube);
                            written_experts.insert((l_idx, e_idx), (rel, cube_hex));
                        }
                        continue;
                    }
                }
                return Err(InferError::policy(
                    "unsupported_tensor_name",
                    format!("unrecognized or unsupported tensor '{tname}'"),
                ));
            }

            covered_ranges.sort_unstable();
            if covered_ranges.is_empty() {
                return Err(InferError::policy(
                    "unconsumed_shard_bytes",
                    format!("shard '{shard_name}' has no tensor entries"),
                ));
            }
            let mut expected_cursor = data_base;
            for (r_start, r_end) in &covered_ranges {
                if *r_start != expected_cursor {
                    return Err(InferError::policy(
                        "unconsumed_shard_bytes",
                        format!("shard '{shard_name}' has unreferenced gap or overlap at {expected_cursor}"),
                    ));
                }
                expected_cursor = *r_end;
            }
            if expected_cursor != shard_bytes.len() {
                return Err(InferError::policy(
                    "unconsumed_shard_bytes",
                    format!(
                        "shard '{shard_name}' has {} trailing unconsumed bytes",
                        shard_bytes.len() - expected_cursor
                    ),
                ));
            }

            drop(mapped);
            verified_shard_ids.push((shard_path, pre_meta.dev(), pre_meta.ino(), pre_meta.len()));
        }

        dense_file
            .flush()
            .map_err(|e| InferError::new("dense_flush_failed", e.to_string()))?;
        dense_file
            .sync_all()
            .map_err(|e| InferError::new("dense_sync_failed", e.to_string()))?;
        drop(dense_file);

        if let Some(ref exp_map) = expected_index_map {
            if &actual_tensor_shards != exp_map {
                return Err(InferError::policy(
                    "index_weight_map_mismatch",
                    "model.safetensors.index.json weight_map does not match actual shard headers",
                ));
            }
        }

        if seen_dense.len() != dense_offsets.len() {
            let missing: Vec<&str> = dense_offsets
                .keys()
                .filter(|k| !seen_dense.contains(*k))
                .map(String::as_str)
                .take(4)
                .collect();
            return Err(InferError::policy(
                "missing_dense_tensors",
                format!(
                    "missing {} mandatory dense tensor(s), e.g. {:?}",
                    dense_offsets.len() - seen_dense.len(),
                    missing
                ),
            ));
        }

        let total_expected_experts = config.num_hidden_layers * config.num_local_experts;
        let has_incomplete_stacked = pending_stacked.values().any(|s| {
            s.gate_up_blocks.is_some()
                || s.gate_up_scales.is_some()
                || s.down_blocks.is_some()
                || s.down_scales.is_some()
                || s.gate_up_bias.is_some()
                || s.down_bias.is_some()
        });
        if has_incomplete_stacked
            || !pending_experts.is_empty()
            || written_experts.len() != total_expected_experts
        {
            return Err(InferError::policy(
                "missing_packed_experts",
                format!(
                    "packed {} experts != expected {total_expected_experts}",
                    written_experts.len()
                ),
            ));
        }

        // Write shard_manifest.json
        let mut manifest_obj = BTreeMap::new();
        manifest_obj.insert(
            "schema".to_string(),
            JsonValue::Str(SCHEMA_GPT_OSS_SHARD_MANIFEST.to_string()),
        );
        manifest_obj.insert("config".to_string(), cfg_json);
        let manifest_str = JsonValue::Obj(manifest_obj).to_json_string();
        atomic_write_nofollow(
            &stage_dir.join("shard_manifest.json"),
            manifest_str.as_bytes(),
        )?;

        // Write experts_index.json
        let expert_byte_len = expected_exp_len as i64;
        let mut exp_arr = Vec::with_capacity(written_experts.len());
        let mut out_sums_lines = Vec::new();
        for ((l, e), (rel, hex)) in &written_experts {
            let on_disk_hex = sha256_file(&stage_dir.join(rel))?;
            if &on_disk_hex != hex {
                return Err(InferError::policy(
                    "pack_cube_verify_failed",
                    format!("post-write SHA-256 verification failed for {rel}"),
                ));
            }
            let mut item = BTreeMap::new();
            item.insert("layer".to_string(), JsonValue::Int(*l as i64));
            item.insert("expert".to_string(), JsonValue::Int(*e as i64));
            item.insert("rel_path".to_string(), JsonValue::Str(rel.clone()));
            item.insert("byte_len".to_string(), JsonValue::Int(expert_byte_len));
            item.insert("sha256".to_string(), JsonValue::Str(hex.clone()));
            exp_arr.push(JsonValue::Obj(item));
            out_sums_lines.push(format!("{hex}  {rel}"));
        }
        let mut idx_obj = BTreeMap::new();
        idx_obj.insert(
            "schema".to_string(),
            JsonValue::Str(SCHEMA_GPT_OSS_EXPERT_PACK.to_string()),
        );
        idx_obj.insert("experts".to_string(), JsonValue::Arr(exp_arr));
        let idx_str = JsonValue::Obj(idx_obj).to_json_string();
        atomic_write_nofollow(&stage_dir.join("experts_index.json"), idx_str.as_bytes())?;

        for name in [
            "shard_manifest.json",
            "experts_index.json",
            "dense_weights.bin",
            "tokenizer.json",
        ] {
            let digest = sha256_file(&stage_dir.join(name))?;
            out_sums_lines.push(format!("{digest}  {name}"));
        }
        out_sums_lines.sort();
        let sums_txt = out_sums_lines.join("\n") + "\n";
        atomic_write_nofollow(&stage_dir.join("SHA256SUMS"), sums_txt.as_bytes())?;

        // Verify complete staged pack BEFORE promoting to --out-dir or deleting any input shard
        let _ = GptOssEngine::open_bundle(&stage_dir)?;

        let _ = out_existed_empty;
        fs::rename(&stage_dir, &abs_out).map_err(|e| {
            InferError::new("pack_promote_failed", format!("{}: {e}", abs_out.display()))
        })?;
        let clean_out = validate_dir_nofollow(&abs_out)?;
        let _ = GptOssEngine::open_bundle(&clean_out)?;

        // Delete verified input shards ONLY AFTER full staged pack + promotion + verification succeed
        let mut shards_deleted = 0usize;
        if delete_verified_shards {
            for (shard_path, pre_dev, pre_ino, pre_len) in &verified_shard_ids {
                let meta = fs::symlink_metadata(shard_path).map_err(|e| {
                    InferError::policy(
                        "shard_delete_stat_failed",
                        format!("{}: {e}", shard_path.display()),
                    )
                })?;
                if !meta.file_type().is_file()
                    || meta.file_type().is_symlink()
                    || meta.nlink() != 1
                    || meta.dev() != *pre_dev
                    || meta.ino() != *pre_ino
                    || meta.len() != *pre_len
                {
                    return Err(InferError::policy(
                        "shard_delete_identity_changed",
                        format!(
                            "refusing to delete changed or linked shard {}",
                            shard_path.display()
                        ),
                    ));
                }
                if !shard_path.starts_with(&clean_hf) {
                    return Err(InferError::policy(
                        "shard_delete_outside_model_dir",
                        "refusing to delete shard outside --hf-dir",
                    ));
                }
                fs::remove_file(shard_path).map_err(|e| {
                    InferError::new(
                        "shard_delete_failed",
                        format!("{}: {e}", shard_path.display()),
                    )
                })?;
                shards_deleted += 1;
            }
        }

        Ok(PackHfSummary {
            model_id: config.model_id,
            shards_processed: shard_names.len(),
            shards_deleted,
            experts_written: written_experts.len(),
            out_dir: clean_out,
        })
    }
}
