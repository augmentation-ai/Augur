// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! augur-nemotron-moe: Pure-Rust Hybrid Nemotron-H (Mamba-2 SSM + GQA + Latent/Sparse MoE),
//! native NVFP4 SIMD/f64 engine, fast O(1)-per-byte JSON parser, and private HTTP/Unix server.

pub mod json;
pub mod mmap;
pub mod model;
pub mod nvfp4;
pub mod security;
pub mod server;
pub mod sha256;

pub mod kv_page {
    use crate::model::{
        compute_rope_cos_sin_f64, HybridBlockKind, HybridState, KvCacheLayer, NemotronConfig,
    };
    use crate::security::{read_regular_nofollow_bounded, InferError, Result};
    use crate::sha256::sha256_hex;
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
            let payload_bytes = elems
                .checked_mul(8)
                .ok_or_else(|| InferError::policy("kv_size_overflow", "KV payload overflow"))?;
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
            let inner_sha = sha256_hex(&out);
            out.extend_from_slice(inner_sha.as_bytes());
            Ok(out)
        }

        pub fn open_verified(
            path: &Path,
            expected_sha256: Option<&str>,
            expected_model_fingerprint: &str,
            expected_cfg: Option<(&NemotronConfig, &[HybridBlockKind])>,
        ) -> Result<Self> {
            if expected_model_fingerprint.trim().is_empty() {
                return Err(InferError::policy(
                    "missing_model_fingerprint",
                    "expected_model_fingerprint must be non-empty",
                ));
            }
            let bytes = read_regular_nofollow_bounded(path, MAX_KV_PAGE_BYTES)?;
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
            let file_sha256 = sha256_hex(&bytes);
            if let Some(exp) = expected_sha256 {
                if !is_lower_64_hex(exp) || exp != file_sha256 {
                    return Err(InferError::policy(
                        "kv_sha256_mismatch",
                        "KV page SHA-256 does not match expected digest",
                    ));
                }
            }

            let body_end = bytes.len() - KV_PAGE_TRAILER_LEN;
            let expected_inner = sha256_hex(&bytes[..body_end]);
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

            if let Some((cfg, blocks)) = expected_cfg {
                let attn_layers = blocks
                    .iter()
                    .filter(|&&k| k == HybridBlockKind::Attention)
                    .count();
                if num_layers as usize != attn_layers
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
                            attn_layers,
                            cfg.num_key_value_heads,
                            cfg.head_dim
                        ),
                    ));
                }
                if expected_model_fingerprint != cfg.model_name {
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
                        let m_bytes = read_regular_nofollow_bounded(&manifest_path, 64 * 1024)?;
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
                            || m_map.len() != 10
                        {
                            return Err(InferError::policy(
                                "corrupt_kv_manifest",
                                "bad manifest schema or extra keys",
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
                        let derived_key = sha256_hex(format!("{c_sha}:{m_fp}").as_bytes());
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
                .checked_add(
                    elems
                        .checked_mul(8)
                        .ok_or_else(|| InferError::policy("kv_size_overflow", "byte overflow"))?,
                )
                .and_then(|v| v.checked_add(KV_PAGE_TRAILER_LEN))
                .ok_or_else(|| InferError::policy("kv_size_overflow", "byte overflow"))?;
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

    /// Rebases a verified `KvPage` from `source_start_pos` to `target_start_pos` using exact `f64`
    /// RoPE relative rotation `R(target_start_pos - source_start_pos)`.
    pub fn stitch_kv_page_with_rope(
        cfg: &NemotronConfig,
        blocks: &[HybridBlockKind],
        page: &KvPage,
        target_start_pos: usize,
        source_start_pos: usize,
    ) -> Result<KvPage> {
        if page.model_fingerprint != cfg.model_name {
            return Err(InferError::policy(
                "kv_model_fingerprint_mismatch",
                "KV page model_fingerprint mismatch",
            ));
        }
        let attn_layers = blocks
            .iter()
            .filter(|&&k| k == HybridBlockKind::Attention)
            .count();
        if page.header.num_layers as usize != attn_layers
            || page.header.num_kv_heads as usize != cfg.num_key_value_heads
            || page.header.head_dim as usize != cfg.head_dim
        {
            return Err(InferError::policy(
                "kv_model_shape_mismatch",
                "KV page dimensions do not match NemotronConfig",
            ));
        }
        if i64::try_from(target_start_pos).is_err() || i64::try_from(source_start_pos).is_err() {
            return Err(InferError::policy(
                "invalid_rope_position",
                "RoPE position exceeds i64::MAX",
            ));
        }
        if target_start_pos == source_start_pos {
            return Ok(page.clone());
        }
        let nl = page.header.num_layers as usize;
        let seq = page.header.seq_len as usize;
        let nkh = page.header.num_kv_heads as usize;
        let hd = page.header.head_dim as usize;
        let half = hd / 2;
        let (cos_delta, sin_delta) = if target_start_pos >= source_start_pos {
            compute_rope_cos_sin_f64(hd, target_start_pos - source_start_pos, cfg.rope)
        } else {
            let (c, s) =
                compute_rope_cos_sin_f64(hd, source_start_pos - target_start_pos, cfg.rope);
            (c, s.into_iter().map(|v| -v).collect())
        };

        let mut rebased_k = page.k_values.clone();
        let stride_t = nkh * hd;
        let stride_l = seq * stride_t;

        for l in 0..nl {
            for t in 0..seq {
                for h in 0..nkh {
                    let base = l * stride_l + t * stride_t + h * hd;
                    for i in 0..half {
                        let c = cos_delta[i];
                        let s = sin_delta[i];
                        let x0 = rebased_k[base + i] as f64;
                        let x1 = rebased_k[base + half + i] as f64;
                        let r0 = (x0 * c - x1 * s) as f32;
                        let r1 = (x0 * s + x1 * c) as f32;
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

    /// Atomically attaches a verified, RoPE-rebased `KvPage` into `HybridState`'s GQA `KvCacheLayer`s.
    /// Rejects GQA-only attachment on hybrid Mamba-2 models (`rc=65`) unless Mamba-2 state is
    /// also provided via `attach_hybrid_prefix_atomic`.
    pub fn attach_kv_page_atomic(
        cfg: &NemotronConfig,
        blocks: &[HybridBlockKind],
        state: &mut HybridState,
        page: &KvPage,
        target_start_pos: usize,
        source_start_pos: usize,
    ) -> Result<()> {
        if blocks.contains(&HybridBlockKind::Mamba2) {
            return Err(InferError::policy(
                "hybrid_mamba_state_required",
                "GQA-only KV page cannot be attached to hybrid Mamba-2 model without Mamba-2 recurrent/conv state",
            ));
        }
        attach_hybrid_prefix_atomic(
            cfg,
            blocks,
            state,
            page,
            &[],
            target_start_pos,
            source_start_pos,
        )
    }

    pub(crate) fn compute_kv_caches_digest(
        kv_caches: &[Option<KvCacheLayer>],
        seq: usize,
        kv_width: usize,
    ) -> String {
        let mut buf = Vec::new();
        let attn_layers: Vec<&KvCacheLayer> = kv_caches.iter().flatten().collect();
        buf.extend_from_slice(&(attn_layers.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(seq as u64).to_le_bytes());
        buf.extend_from_slice(&(kv_width as u64).to_le_bytes());
        let expected = seq * kv_width;
        for layer in attn_layers {
            for &v in layer.k_cache.iter().take(expected) {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in layer.v_cache.iter().take(expected) {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        sha256_hex(&buf)
    }

    fn compute_kv_page_digest(page: &KvPage) -> String {
        let nl = page.header.num_layers as usize;
        let seq = page.header.seq_len as usize;
        let kv_width = (page.header.num_kv_heads as usize) * (page.header.head_dim as usize);
        let layer_elems = seq * kv_width;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(nl as u64).to_le_bytes());
        buf.extend_from_slice(&(seq as u64).to_le_bytes());
        buf.extend_from_slice(&(kv_width as u64).to_le_bytes());
        for l_idx in 0..nl {
            let start = l_idx * layer_elems;
            let end = start + layer_elems;
            for &v in &page.k_values[start..end] {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in &page.v_values[start..end] {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        sha256_hex(&buf)
    }

    /// Atomically attaches a verified, RoPE-rebased `KvPage` AND matching `Mamba2State`s into `HybridState`.
    pub fn attach_hybrid_prefix_atomic(
        cfg: &NemotronConfig,
        blocks: &[HybridBlockKind],
        state: &mut HybridState,
        page: &KvPage,
        mamba_states: &[Option<crate::model::Mamba2State>],
        target_start_pos: usize,
        source_start_pos: usize,
    ) -> Result<()> {
        if blocks.contains(&HybridBlockKind::Mamba2) && mamba_states.len() != blocks.len() {
            return Err(InferError::policy(
                "hybrid_mamba_state_mismatch",
                "mamba_states length must match hybrid block count",
            ));
        }
        if state.kv_caches.len() != blocks.len() || state.mamba_states.len() != blocks.len() {
            return Err(InferError::policy(
                "kv_state_layout_mismatch",
                "HybridState layout mismatch",
            ));
        }
        let expected_conv_len = cfg.mamba_d_conv * cfg.hidden_size;
        let expected_bc_len = cfg.mamba_d_conv * cfg.mamba_d_state;
        let expected_ssm_len = cfg.hidden_size * cfg.mamba_d_state;
        let rebased =
            stitch_kv_page_with_rope(cfg, blocks, page, target_start_pos, source_start_pos)?;
        let page_kv_digest = compute_kv_page_digest(page);
        let nl = rebased.header.num_layers as usize;
        let seq = rebased.header.seq_len as usize;
        let nkh = rebased.header.num_kv_heads as usize;
        let hd = rebased.header.head_dim as usize;
        let kv_width = nkh * hd;
        let expected_bound_pos = source_start_pos.checked_add(seq).ok_or_else(|| {
            InferError::policy("kv_attach_max_pos_exceeded", "source_start_pos overflow")
        })?;
        for (idx, &k) in blocks.iter().enumerate() {
            if k == HybridBlockKind::Mamba2 {
                let st = mamba_states[idx].as_ref().ok_or_else(|| {
                    InferError::policy(
                        "hybrid_mamba_state_missing",
                        format!("missing Mamba2State for block {idx}"),
                    )
                })?;
                if st.conv_buf.len() != expected_conv_len
                    || st.b_conv_buf.len() != expected_bc_len
                    || st.c_conv_buf.len() != expected_bc_len
                    || st.ssm_state.len() != expected_ssm_len
                {
                    return Err(InferError::policy(
                        "mamba_state_dim_mismatch",
                        format!("Mamba2State dimension mismatch for block {idx}"),
                    ));
                }
                if st.conv_buf.iter().any(|v| !v.is_finite())
                    || st.b_conv_buf.iter().any(|v| !v.is_finite())
                    || st.c_conv_buf.iter().any(|v| !v.is_finite())
                    || st.ssm_state.iter().any(|v| !v.is_finite())
                {
                    return Err(InferError::policy(
                        "mamba_state_non_finite",
                        format!("non-finite Mamba2State value for block {idx}"),
                    ));
                }
                let bound_kv = st.bound_kv_digest.as_ref().ok_or_else(|| {
                    InferError::policy(
                        "hybrid_mamba_unbound_state",
                        format!("Mamba2State for block {idx} is unbound"),
                    )
                })?;
                let bound_st = st.bound_state_digest.as_ref().ok_or_else(|| {
                    InferError::policy(
                        "hybrid_mamba_unbound_state",
                        format!("Mamba2State digest for block {idx} is unbound"),
                    )
                })?;
                if st.bound_pos != expected_bound_pos || *bound_kv != page_kv_digest {
                    return Err(InferError::policy(
                        "hybrid_mamba_prefix_mismatch",
                        format!("Mamba2State prefix mismatch for block {idx}"),
                    ));
                }
                if *bound_st != crate::model::compute_mamba_state_digest(st) {
                    return Err(InferError::policy(
                        "hybrid_mamba_state_tampered",
                        format!("Mamba2State buffers modified after capture for block {idx}"),
                    ));
                }
            }
        }
        if state.pos != target_start_pos {
            return Err(InferError::policy(
                "kv_attach_pos_mismatch",
                format!(
                    "state.pos {} != target_start_pos {target_start_pos}",
                    state.pos
                ),
            ));
        }
        let next_pos = state.pos.checked_add(seq).ok_or_else(|| {
            InferError::policy("kv_attach_max_pos_exceeded", "state.pos overflow")
        })?;
        if next_pos > cfg.max_position_embeddings {
            return Err(InferError::policy(
                "kv_attach_max_pos_exceeded",
                "attached KV page exceeds max_position_embeddings",
            ));
        }

        let mut attn_indices = Vec::new();
        for (idx, &k) in blocks.iter().enumerate() {
            if k == HybridBlockKind::Attention {
                attn_indices.push(idx);
            }
        }
        if attn_indices.len() != nl || state.kv_caches.len() != blocks.len() {
            return Err(InferError::policy(
                "kv_state_layout_mismatch",
                "HybridState kv_caches layout mismatch",
            ));
        }

        // Stage all new KvCacheLayers before mutating state
        let mut staged: Vec<(usize, KvCacheLayer)> = Vec::with_capacity(nl);
        let expected_cur_len = target_start_pos
            .checked_mul(kv_width)
            .ok_or_else(|| InferError::policy("kv_size_overflow", "kv_width overflow"))?;
        for (l_idx, &block_idx) in attn_indices.iter().enumerate() {
            let mut layer_cache = state.kv_caches[block_idx].clone().ok_or_else(|| {
                InferError::policy("kv_state_layout_mismatch", "missing attention kv_cache")
            })?;
            if layer_cache.k_cache.len() != expected_cur_len
                || layer_cache.v_cache.len() != expected_cur_len
            {
                return Err(InferError::policy(
                    "kv_state_len_mismatch",
                    "existing attention kv_cache length does not match state.pos",
                ));
            }
            let offset = l_idx * seq * kv_width;
            let end = offset + seq * kv_width;
            layer_cache
                .k_cache
                .extend_from_slice(&rebased.k_values[offset..end]);
            layer_cache
                .v_cache
                .extend_from_slice(&rebased.v_values[offset..end]);
            staged.push((block_idx, layer_cache));
        }

        for (block_idx, layer_cache) in staged {
            state.kv_caches[block_idx] = Some(layer_cache);
        }
        for (idx, &k) in blocks.iter().enumerate() {
            if k == HybridBlockKind::Mamba2 {
                state.mamba_states[idx] = mamba_states[idx].clone();
            }
        }
        state.pos = target_start_pos + seq;
        Ok(())
    }

    #[derive(Debug, Default, Clone)]
    struct TrieNode {
        children: BTreeMap<usize, usize>,
        counts: BTreeMap<usize, u64>,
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

        pub fn insert(&mut self, tokens: &[usize]) {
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

        pub fn draft(&self, context: &[usize], max_draft: usize) -> Vec<usize> {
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
                let mut best: Option<(usize, u64)> = None;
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
    use crate::json::strict_json_parse;
    use crate::mmap::MmapFile;
    use crate::model::{
        encode_f32_vec_into, encode_nvfp4_into, HybridBlockKind, NemotronConfig, NemotronModel,
        Nvfp4Linear, RopeScaling, SimpleTokenizer,
    };
    use crate::security::{
        atomic_write_0600_nofollow, enforce_readonly_gate, ensure_dir_0700_nofollow,
        read_regular_nofollow_bounded, resolve_abs_path, validate_nvidia_nemotron_provenance,
        validate_path_nofollow, InferError, Result,
    };
    use crate::sha256::sha256_hex;
    use std::collections::BTreeMap;
    use std::fs;
    use std::os::unix::fs::MetadataExt;
    use std::path::{Path, PathBuf};

    #[derive(Debug, Clone)]
    pub struct PackHfSummary {
        pub model_id: String,
        pub shards_processed: usize,
        pub shards_deleted: usize,
        pub experts_written: usize,
        pub out_dir: PathBuf,
    }

    fn f16_to_f32_bits(bits: u16) -> f32 {
        let sign = ((bits as u32) & 0x8000) << 16;
        let exp = (bits >> 10) & 0x1F;
        let mant = bits & 0x03FF;
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let mut m = mant as u32;
                let mut e = -14i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                let exp32 = ((e + 127) as u32) << 23;
                let mant32 = (m & 0x03FF) << 13;
                f32::from_bits(sign | exp32 | mant32)
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7F80_0000 | ((mant as u32) << 13))
        } else {
            let exp32 = ((exp as u32) + 112) << 23;
            let mant32 = (mant as u32) << 13;
            f32::from_bits(sign | exp32 | mant32)
        }
    }

    fn bf16_to_f32_bits(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    fn decode_tensor_f32(
        raw: &[u8],
        dtype: &str,
        shape: &[usize],
    ) -> Result<(Vec<f32>, usize, usize)> {
        let elems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| InferError::policy("safetensors_overflow", "tensor shape overflow"))?;
        let rows = shape.first().copied().unwrap_or(1);
        let cols = if shape.len() >= 2 {
            elems.checked_div(rows).unwrap_or(1)
        } else {
            1
        };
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
                    let v = bf16_to_f32_bits(u16::from_le_bytes(c));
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
                    let v = f16_to_f32_bits(u16::from_le_bytes(c));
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
                    "safetensors_unsupported_dtype",
                    format!("unsupported dtype {other}"),
                ));
            }
        }
        Ok((out, rows, cols))
    }

    fn json_escape_str(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    struct RawTensor {
        vals: Vec<f32>,
        rows: usize,
        cols: usize,
    }

    fn parse_safetensors_shard(shard_bytes: &[u8]) -> Result<BTreeMap<String, RawTensor>> {
        if shard_bytes.len() < 8 {
            return Err(InferError::policy(
                "safetensors_bad_header",
                "file < 8 bytes",
            ));
        }
        let header_len =
            u64::from_le_bytes(shard_bytes[0..8].try_into().unwrap_or([0; 8])) as usize;
        if header_len == 0 || 8 + header_len > shard_bytes.len() || header_len > 64 * 1024 * 1024 {
            return Err(InferError::policy(
                "safetensors_bad_header_len",
                "invalid safetensors header length",
            ));
        }
        let header_json = strict_json_parse(&shard_bytes[8..8 + header_len])?;
        let header_obj = header_json
            .as_obj()
            .ok_or_else(|| InferError::policy("safetensors_bad_header", "header must be object"))?;
        let data_base = 8 + header_len;
        let data_slice = &shard_bytes[data_base..];
        let mut out = BTreeMap::new();
        let mut covered_ranges: Vec<(usize, usize)> = Vec::new();

        for (name, val) in header_obj {
            if name == "__metadata__" {
                continue;
            }
            let t_obj = val.as_obj().ok_or_else(|| {
                InferError::policy("safetensors_bad_entry", format!("bad entry {name}"))
            })?;
            let dtype = t_obj
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| InferError::policy("safetensors_bad_dtype", "missing dtype"))?;
            let shape_arr = t_obj
                .get("shape")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| InferError::policy("safetensors_bad_shape", "missing shape"))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for s in shape_arr {
                let d = s
                    .as_i64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| InferError::policy("safetensors_bad_shape", "bad dim"))?;
                shape.push(d);
            }
            let offsets = t_obj
                .get("data_offsets")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| {
                    InferError::policy("safetensors_bad_offsets", "missing data_offsets")
                })?;
            if offsets.len() != 2 {
                return Err(InferError::policy(
                    "safetensors_bad_offsets",
                    "data_offsets must have 2 elements",
                ));
            }
            let start = offsets[0]
                .as_i64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| InferError::policy("safetensors_bad_offsets", "bad start"))?;
            let end = offsets[1]
                .as_i64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| InferError::policy("safetensors_bad_offsets", "bad end"))?;
            if start > end || end > data_slice.len() {
                return Err(InferError::policy(
                    "safetensors_offsets_oob",
                    format!("{name}: offsets [{start},{end}] > {}", data_slice.len()),
                ));
            }
            covered_ranges.push((start, end));
            let (vals, rows, cols) = decode_tensor_f32(&data_slice[start..end], dtype, &shape)?;
            out.insert(name.clone(), RawTensor { vals, rows, cols });
        }
        covered_ranges.sort_unstable();
        if covered_ranges.is_empty() {
            return Err(InferError::policy(
                "unconsumed_shard_bytes",
                "safetensors shard has no tensor entries",
            ));
        }
        let mut expected_pos = 0usize;
        for (r_start, r_end) in &covered_ranges {
            if *r_start != expected_pos {
                return Err(InferError::policy(
                    "unconsumed_shard_bytes",
                    format!("safetensors shard has unreferenced gap or overlap at {expected_pos}"),
                ));
            }
            expected_pos = *r_end;
        }
        if expected_pos != data_slice.len() {
            return Err(InferError::policy(
                "unconsumed_shard_bytes",
                format!(
                    "safetensors shard has {} trailing unconsumed bytes",
                    data_slice.len() - expected_pos
                ),
            ));
        }
        Ok(out)
    }

    /// Streams raw HF SafeTensors shards one-by-one into a verified `augur-nemotron-moe` pack.
    pub fn pack_hf_dir(
        model_dir: &Path,
        out_dir: &Path,
        delete_verified_shards: bool,
    ) -> Result<PackHfSummary> {
        enforce_readonly_gate()?;
        let clean_hf = resolve_abs_path(model_dir)?;
        let clean_out = resolve_abs_path(out_dir)?;
        validate_path_nofollow(&clean_hf)?;
        validate_path_nofollow(&clean_out)?;
        if clean_hf == clean_out
            || clean_hf.starts_with(&clean_out)
            || clean_out.starts_with(&clean_hf)
        {
            return Err(InferError::policy(
                "model_out_overlap",
                "--hf-dir and --out-dir must not overlap",
            ));
        }
        let out_parent = clean_out.parent().ok_or_else(|| {
            InferError::policy("invalid_out_dir", "--out-dir must have a parent directory")
        })?;
        ensure_dir_0700_nofollow(out_parent)?;
        let mut out_existed_empty = false;
        if let Ok(meta) = fs::symlink_metadata(&clean_out) {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(InferError::policy(
                    "invalid_out_dir",
                    "--out-dir must not be a symlink or non-directory",
                ));
            }
            let mut rd = fs::read_dir(&clean_out)
                .map_err(|e| InferError::io("out_readdir_failed", e.to_string()))?;
            if rd.next().is_some() {
                return Err(InferError::policy(
                    "out_dir_occupied",
                    format!(
                        "--out-dir {} already exists and is non-empty",
                        clean_out.display()
                    ),
                ));
            }
            out_existed_empty = true;
        }
        static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        use std::os::unix::fs::DirBuilderExt;
        let mut stage_dir = PathBuf::new();
        for _ in 0..64 {
            let seq = STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let cand = out_parent.join(format!(".aug_nem_stage_{}_{}", std::process::id(), seq));
            match fs::DirBuilder::new().mode(0o700).create(&cand) {
                Ok(()) => {
                    stage_dir = cand;
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(InferError::io("stage_mkdir_failed", e.to_string())),
            }
        }
        if stage_dir.as_os_str().is_empty() {
            return Err(InferError::io(
                "stage_mkdir_failed",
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

        let sums_path = clean_hf.join("SHA256SUMS");
        let model_sums_opt = match fs::symlink_metadata(&sums_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(InferError::policy(
                        "model_sha256sums_unsafe",
                        "input SHA256SUMS must be a regular non-symlink file",
                    ));
                }
                let sums_raw = read_regular_nofollow_bounded(&sums_path, 16 * 1024 * 1024)?;
                let sums_str = std::str::from_utf8(&sums_raw).map_err(|_| {
                    InferError::policy("sha256sums_utf8", "input SHA256SUMS must be UTF-8")
                })?;
                let mut m = BTreeMap::new();
                for ln in sums_str.lines().filter(|l| !l.trim().is_empty()) {
                    let mut parts = ln.splitn(2, char::is_whitespace);
                    let hex = parts.next().unwrap_or("").trim().to_ascii_lowercase();
                    let rel = parts.next().unwrap_or("").trim().trim_start_matches('*');
                    if hex.len() != 64
                        || !hex.bytes().all(|b| b.is_ascii_hexdigit())
                        || rel.is_empty()
                    {
                        return Err(InferError::policy(
                            "sha256sums_malformed",
                            "malformed input SHA256SUMS",
                        ));
                    }
                    if m.insert(rel.to_string(), hex).is_some() {
                        return Err(InferError::policy(
                            "sha256sums_duplicate",
                            format!("duplicate filename '{rel}' in input SHA256SUMS"),
                        ));
                    }
                }
                Some(m)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                return Err(InferError::policy(
                    "model_sha256sums_stat_failed",
                    format!("{}: {e}", sums_path.display()),
                ));
            }
        };

        let cfg_bytes =
            read_regular_nofollow_bounded(&clean_hf.join("config.json"), 4 * 1024 * 1024)?;
        if let Some(sums) = &model_sums_opt {
            let exp = sums.get("config.json").ok_or_else(|| {
                InferError::policy(
                    "model_missing_config_sha256",
                    "config.json missing from input SHA256SUMS",
                )
            })?;
            if &sha256_hex(&cfg_bytes) != exp {
                return Err(InferError::policy(
                    "model_config_sha256_mismatch",
                    "config.json SHA-256 mismatch",
                ));
            }
        }
        let cfg_json = strict_json_parse(&cfg_bytes)?;
        let cfg_obj = cfg_json.as_obj().ok_or_else(|| {
            InferError::policy("invalid_config", "config.json must be JSON object")
        })?;
        let origin = cfg_obj
            .get("origin")
            .or_else(|| cfg_obj.get("model_id"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| InferError::policy("missing_origin", "missing origin/model_id"))?;
        let license = cfg_obj.get("license").and_then(|v| v.as_str());
        validate_nvidia_nemotron_provenance(origin, license)?;

        let req_usize = |k: &str| -> Result<usize> {
            let n = cfg_obj
                .get(k)
                .and_then(|v| v.as_i64())
                .ok_or_else(|| InferError::policy("invalid_config", format!("missing int {k}")))?;
            usize::try_from(n)
                .map_err(|_| InferError::policy("invalid_config", format!("negative {k}")))
        };
        let req_f32 = |k: &str| -> Result<f32> {
            cfg_obj
                .get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .ok_or_else(|| InferError::policy("invalid_config", format!("missing float {k}")))
        };
        let pattern = cfg_obj
            .get("hybrid_override_pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| InferError::policy("invalid_config", "missing hybrid_override_pattern"))?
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

        let tok_bytes =
            read_regular_nofollow_bounded(&clean_hf.join("tokenizer.json"), 16 * 1024 * 1024)?;
        if let Some(sums) = &model_sums_opt {
            let exp = sums.get("tokenizer.json").ok_or_else(|| {
                InferError::policy(
                    "model_missing_tokenizer_sha256",
                    "tokenizer.json missing from input SHA256SUMS",
                )
            })?;
            if &sha256_hex(&tok_bytes) != exp {
                return Err(InferError::policy(
                    "model_tokenizer_sha256_mismatch",
                    "tokenizer.json SHA-256 mismatch",
                ));
            }
            let idx_path = clean_hf.join("model.safetensors.index.json");
            if let Ok(meta) = fs::symlink_metadata(&idx_path) {
                if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                    return Err(InferError::policy(
                        "model_index_unsafe",
                        "model.safetensors.index.json unsafe",
                    ));
                }
                let idx_bytes = read_regular_nofollow_bounded(&idx_path, 16 * 1024 * 1024)?;
                let idx_exp = sums.get("model.safetensors.index.json").ok_or_else(|| {
                    InferError::policy(
                        "model_missing_index_sha256",
                        "model.safetensors.index.json missing from SHA256SUMS",
                    )
                })?;
                if &sha256_hex(&idx_bytes) != idx_exp {
                    return Err(InferError::policy(
                        "model_index_sha256_mismatch",
                        "model.safetensors.index.json SHA-256 mismatch",
                    ));
                }
            }
        }
        let tok_json = strict_json_parse(&tok_bytes)?;
        let tok_obj = tok_json
            .as_obj()
            .ok_or_else(|| InferError::policy("invalid_tokenizer", "tokenizer must be object"))?;
        let vocab_arr = tok_obj
            .get("vocab")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| InferError::policy("missing_vocab", "missing vocab array"))?;
        if vocab_arr.len() != cfg.vocab_size {
            return Err(InferError::policy(
                "vocab_size_mismatch",
                format!(
                    "vocab len {} != vocab_size {}",
                    vocab_arr.len(),
                    cfg.vocab_size
                ),
            ));
        }
        let mut vocab_strs = Vec::with_capacity(vocab_arr.len());
        for item in vocab_arr {
            let s = item.as_str().ok_or_else(|| {
                InferError::policy("invalid_vocab_item", "vocab entry not string")
            })?;
            vocab_strs.push(s.to_string());
        }
        let _tok_check = SimpleTokenizer {
            vocab: vocab_strs.clone(),
        };

        let mut shard_paths = Vec::new();
        for entry in fs::read_dir(&clean_hf).map_err(|e| {
            InferError::io("read_dir_failed", format!("{}: {e}", clean_hf.display()))
        })? {
            let entry =
                entry.map_err(|e| InferError::io("read_dir_entry_failed", format!("{e}")))?;
            let p = entry.path();
            if p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                let meta = fs::symlink_metadata(&p).map_err(|e| {
                    InferError::policy("shard_stat_failed", format!("{}: {e}", p.display()))
                })?;
                if !meta.file_type().is_file() || meta.file_type().is_symlink() || meta.nlink() != 1
                {
                    return Err(InferError::policy(
                        "shard_nonregular_or_link",
                        format!("unsafe shard file {}", p.display()),
                    ));
                }
                shard_paths.push(p);
            }
        }
        shard_paths.sort();
        if shard_paths.is_empty() {
            return Err(InferError::policy(
                "no_safetensors_shards",
                "no .safetensors shards found in --hf-dir",
            ));
        }

        let mut tensors: BTreeMap<String, RawTensor> = BTreeMap::new();
        let mut expert_parts: BTreeMap<(usize, usize), (Option<RawTensor>, Option<RawTensor>)> =
            BTreeMap::new();
        let mut written_experts: BTreeMap<(usize, usize), (String, String)> = BTreeMap::new();
        let mut verified_shards: Vec<(PathBuf, u64, u64, u64)> = Vec::new();
        let mut shards_processed = 0usize;
        let d = cfg.hidden_size;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.moe_intermediate_size;
        let d_state = cfg.mamba_d_state;
        let d_conv = cfg.mamba_d_conv;
        let exp_bytes = 8
            + crate::nvfp4::nvfp4_matrix_bytes(inter, d)?
            + crate::nvfp4::nvfp4_matrix_bytes(d, inter)?;

        for shard_path in &shard_paths {
            let pre_meta = fs::symlink_metadata(shard_path).map_err(|e| {
                InferError::policy(
                    "shard_stat_failed",
                    format!("{}: {e}", shard_path.display()),
                )
            })?;
            let mapped = MmapFile::open_readonly_settled(shard_path)?;
            if let Some(sums) = &model_sums_opt {
                let fname = shard_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| {
                        InferError::policy("shard_bad_name", "non-UTF8 shard filename")
                    })?;
                let want_hex = sums.get(fname).ok_or_else(|| {
                    InferError::policy(
                        "missing_shard_sha256",
                        format!("shard '{fname}' not in SHA256SUMS"),
                    )
                })?;
                if &sha256_hex(mapped.as_bytes()) != want_hex {
                    return Err(InferError::policy(
                        "shard_sha256_mismatch",
                        format!("shard '{fname}' SHA-256 mismatch"),
                    ));
                }
            }
            let parsed = parse_safetensors_shard(mapped.as_bytes())?;

            for (name, t) in parsed {
                if let Some(rest) = name.strip_prefix("model.layers.") {
                    if let Some((b_str, tail)) = rest.split_once(".mlp.experts.") {
                        if let Ok(b_idx) = b_str.parse::<usize>() {
                            if let Some((e_str, proj)) = tail.split_once('.') {
                                if let Ok(e_idx) = e_str.parse::<usize>() {
                                    if b_idx >= block_kinds.len()
                                        || block_kinds[b_idx] != HybridBlockKind::Moe
                                        || e_idx >= cfg.num_experts
                                    {
                                        return Err(InferError::policy(
                                            "expert_index_oob",
                                            format!(
                                                "expert ({b_idx},{e_idx}) invalid or out of range"
                                            ),
                                        ));
                                    }
                                    if written_experts.contains_key(&(b_idx, e_idx)) {
                                        return Err(InferError::policy(
                                            "duplicate_expert_tensor",
                                            format!(
                                                "duplicate tensor for expert ({b_idx},{e_idx})"
                                            ),
                                        ));
                                    }
                                    let entry =
                                        expert_parts.entry((b_idx, e_idx)).or_insert((None, None));
                                    if proj == "up_proj.weight" {
                                        if entry.0.is_some() || t.rows != inter || t.cols != d {
                                            return Err(InferError::policy(
                                                "expert_shape_or_dup",
                                                format!("invalid up_proj.weight shape ({},{}) != ({inter},{d})", t.rows, t.cols),
                                            ));
                                        }
                                        entry.0 = Some(t);
                                    } else if proj == "down_proj.weight" {
                                        if entry.1.is_some() || t.rows != d || t.cols != inter {
                                            return Err(InferError::policy(
                                                "expert_shape_or_dup",
                                                format!("invalid down_proj.weight shape ({},{}) != ({d},{inter})", t.rows, t.cols),
                                            ));
                                        }
                                        entry.1 = Some(t);
                                    } else {
                                        return Err(InferError::policy(
                                            "unsupported_expert_tensor",
                                            format!("unsupported expert tensor '{name}'"),
                                        ));
                                    }
                                    if entry.0.is_some() && entry.1.is_some() {
                                        let (up_opt, down_opt) =
                                            expert_parts.remove(&(b_idx, e_idx)).unwrap();
                                        let up = up_opt.unwrap();
                                        let down = down_opt.unwrap();
                                        let up_lin =
                                            Nvfp4Linear::from_f32(&up.vals, up.rows, up.cols)?;
                                        let down_lin = Nvfp4Linear::from_f32(
                                            &down.vals, down.rows, down.cols,
                                        )?;
                                        let mut buf = Vec::with_capacity(
                                            8 + up_lin.packed.len() + down_lin.packed.len(),
                                        );
                                        buf.extend_from_slice(&up_lin.scale.to_le_bytes());
                                        buf.extend_from_slice(&down_lin.scale.to_le_bytes());
                                        buf.extend_from_slice(&up_lin.packed);
                                        buf.extend_from_slice(&down_lin.packed);
                                        if buf.len() != exp_bytes {
                                            return Err(InferError::policy(
                                                "expert_blob_size_mismatch",
                                                format!("expert ({b_idx},{e_idx}) len {} != {exp_bytes}", buf.len()),
                                            ));
                                        }
                                        let rel = format!("expert_{b_idx}_{e_idx}.bin");
                                        let hex = sha256_hex(&buf);
                                        atomic_write_0600_nofollow(&stage_dir.join(&rel), &buf)?;
                                        written_experts.insert((b_idx, e_idx), (rel, hex));
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }
                if tensors.contains_key(&name) {
                    return Err(InferError::policy(
                        "duplicate_tensor",
                        format!("duplicate tensor '{name}'"),
                    ));
                }
                tensors.insert(name, t);
            }

            drop(mapped);
            verified_shards.push((
                shard_path.clone(),
                pre_meta.dev(),
                pre_meta.ino(),
                pre_meta.len(),
            ));
            shards_processed += 1;
        }

        // Write weights.bin (ANM1) with strict shape checks
        let take_t = |map: &mut BTreeMap<String, RawTensor>,
                      name: &str,
                      rows: usize,
                      cols: usize|
         -> Result<RawTensor> {
            let t = map.remove(name).ok_or_else(|| {
                InferError::policy("missing_tensor", format!("missing required tensor {name}"))
            })?;
            if t.rows != rows || t.cols != cols || t.vals.len() != rows * cols {
                return Err(InferError::policy(
                    "tensor_shape_mismatch",
                    format!(
                        "{name}: shape ({},{}) != expected ({rows},{cols})",
                        t.rows, t.cols
                    ),
                ));
            }
            Ok(t)
        };
        let mut w_buf = Vec::new();
        w_buf.extend_from_slice(b"ANM1");
        let embed = take_t(&mut tensors, "model.embed_tokens.weight", cfg.vocab_size, d)?;
        encode_f32_vec_into(&mut w_buf, &embed.vals);

        let mut expected_experts = 0usize;
        for (b_idx, &kind) in block_kinds.iter().enumerate() {
            let norm_w = take_t(
                &mut tensors,
                &format!("model.layers.{b_idx}.input_layernorm.weight"),
                d,
                1,
            )?;
            encode_f32_vec_into(&mut w_buf, &norm_w.vals);
            match kind {
                HybridBlockKind::Mamba2 => {
                    for (suffix, r, c) in [
                        ("in_proj.weight", 2 * d, d),
                        ("b_proj.weight", d_state, d),
                        ("c_proj.weight", d_state, d),
                        ("dt_proj.weight", d, d),
                    ] {
                        let t = take_t(
                            &mut tensors,
                            &format!("model.layers.{b_idx}.mixer.{suffix}"),
                            r,
                            c,
                        )?;
                        encode_nvfp4_into(
                            &mut w_buf,
                            &Nvfp4Linear::from_f32(&t.vals, t.rows, t.cols)?,
                        );
                    }
                    let cw_name = format!("model.layers.{b_idx}.mixer.conv_weight");
                    let cw = tensors.remove(&cw_name).ok_or_else(|| {
                        InferError::policy(
                            "missing_tensor",
                            format!("missing required tensor {cw_name}"),
                        )
                    })?;
                    if !((cw.rows == d + 2 * d_state && cw.cols == d_conv)
                        || (cw.rows == d && cw.cols == d_conv))
                    {
                        return Err(InferError::policy(
                            "tensor_shape_mismatch",
                            format!("{cw_name}: shape ({},{}) invalid", cw.rows, cw.cols),
                        ));
                    }
                    encode_f32_vec_into(&mut w_buf, &cw.vals);
                    for suffix in ["a_log", "dt_bias", "d_skip", "norm.weight"] {
                        let t = take_t(
                            &mut tensors,
                            &format!("model.layers.{b_idx}.mixer.{suffix}"),
                            d,
                            1,
                        )?;
                        encode_f32_vec_into(&mut w_buf, &t.vals);
                    }
                    let out_t = take_t(
                        &mut tensors,
                        &format!("model.layers.{b_idx}.mixer.out_proj.weight"),
                        d,
                        d,
                    )?;
                    encode_nvfp4_into(
                        &mut w_buf,
                        &Nvfp4Linear::from_f32(&out_t.vals, out_t.rows, out_t.cols)?,
                    );
                }
                HybridBlockKind::Attention => {
                    for (suffix, r, c) in [
                        ("q_proj.weight", d, d),
                        ("k_proj.weight", kv_w, d),
                        ("v_proj.weight", kv_w, d),
                        ("o_proj.weight", d, d),
                    ] {
                        let t = take_t(
                            &mut tensors,
                            &format!("model.layers.{b_idx}.self_attn.{suffix}"),
                            r,
                            c,
                        )?;
                        encode_nvfp4_into(
                            &mut w_buf,
                            &Nvfp4Linear::from_f32(&t.vals, t.rows, t.cols)?,
                        );
                    }
                }
                HybridBlockKind::Moe => {
                    expected_experts += cfg.num_experts;
                    let r_t = take_t(
                        &mut tensors,
                        &format!("model.layers.{b_idx}.mlp.router.weight"),
                        cfg.num_experts,
                        d,
                    )?;
                    encode_f32_vec_into(&mut w_buf, &r_t.vals);
                    let su_t = take_t(
                        &mut tensors,
                        &format!("model.layers.{b_idx}.mlp.shared_up.weight"),
                        inter,
                        d,
                    )?;
                    encode_nvfp4_into(
                        &mut w_buf,
                        &Nvfp4Linear::from_f32(&su_t.vals, su_t.rows, su_t.cols)?,
                    );
                    let sd_t = take_t(
                        &mut tensors,
                        &format!("model.layers.{b_idx}.mlp.shared_down.weight"),
                        d,
                        inter,
                    )?;
                    encode_nvfp4_into(
                        &mut w_buf,
                        &Nvfp4Linear::from_f32(&sd_t.vals, sd_t.rows, sd_t.cols)?,
                    );
                }
            }
        }
        if !expert_parts.is_empty() || written_experts.len() != expected_experts {
            return Err(InferError::policy(
                "missing_packed_experts",
                format!(
                    "packed {} experts != expected {expected_experts}",
                    written_experts.len()
                ),
            ));
        }

        let fn_t = take_t(&mut tensors, "model.norm.weight", d, 1)?;
        encode_f32_vec_into(&mut w_buf, &fn_t.vals);
        let lm_t = take_t(&mut tensors, "lm_head.weight", cfg.vocab_size, d)?;
        encode_nvfp4_into(
            &mut w_buf,
            &Nvfp4Linear::from_f32(&lm_t.vals, lm_t.rows, lm_t.cols)?,
        );

        if let Some((extra_name, _)) = tensors.iter().next() {
            return Err(InferError::policy(
                "unsupported_tensor_name",
                format!("unrecognized or unexpected tensor '{extra_name}'"),
            ));
        }
        atomic_write_0600_nofollow(&stage_dir.join("weights.bin"), &w_buf)?;

        // Write manifest.json
        let vocab_json_elems: Vec<String> = vocab_strs.iter().map(|s| json_escape_str(s)).collect();
        let eff_license = license.unwrap_or("nvidia-open-model-license");
        let manifest_json = format!(
            "{{\"origin\":{},\"license\":{},\"config\":{{\"hidden_size\":{},\"vocab_size\":{},\"rms_norm_eps\":{},\"hybrid_override_pattern\":{},\"mamba_d_conv\":{},\"mamba_d_state\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"max_position_embeddings\":{},\"num_experts\":{},\"num_experts_per_tok\":{},\"moe_intermediate_size\":{}}},\"vocab\":[{}]}}",
            json_escape_str(&cfg.model_name),
            json_escape_str(eff_license),
            cfg.hidden_size,
            cfg.vocab_size,
            cfg.rms_norm_eps,
            json_escape_str(&cfg.hybrid_override_pattern),
            cfg.mamba_d_conv,
            cfg.mamba_d_state,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            vocab_json_elems.join(",")
        );
        atomic_write_0600_nofollow(&stage_dir.join("manifest.json"), manifest_json.as_bytes())?;

        // Write SHA256SUMS (zero 256 MiB cap via mmap)
        let mut sums_lines = Vec::new();
        for (rel, hex) in written_experts.values() {
            let m_exp = MmapFile::open_readonly_settled(&stage_dir.join(rel))?;
            if &sha256_hex(m_exp.as_bytes()) != hex {
                return Err(InferError::policy(
                    "pack_cube_verify_failed",
                    format!("SHA-256 mismatch for {rel}"),
                ));
            }
            sums_lines.push(format!("{hex}  {rel}"));
        }
        for name in ["manifest.json", "weights.bin"] {
            let m_file = MmapFile::open_readonly_settled(&stage_dir.join(name))?;
            sums_lines.push(format!("{}  {name}", sha256_hex(m_file.as_bytes())));
        }
        sums_lines.sort();
        let sums_str = format!("{}\n", sums_lines.join("\n"));
        atomic_write_0600_nofollow(&stage_dir.join("SHA256SUMS"), sums_str.as_bytes())?;

        // Full verification in staging dir BEFORE promoting to --out-dir or deleting shards
        let _verified_stage = NemotronModel::load_verified_pack(&stage_dir, &cfg.model_name)?;

        // Single atomic directory publication
        if out_existed_empty {
            fs::remove_dir(&clean_out)
                .map_err(|e| InferError::io("out_rmdir_failed", e.to_string()))?;
        }
        fs::rename(&stage_dir, &clean_out).map_err(|e| {
            InferError::io(
                "pack_promote_failed",
                format!("{}: {e}", clean_out.display()),
            )
        })?;
        let _verified_out = NemotronModel::load_verified_pack(&clean_out, &cfg.model_name)?;

        // Delete verified input shards ONLY AFTER full staged pack + promotion + verification succeed
        let mut shards_deleted = 0usize;
        if delete_verified_shards {
            for (shard_path, pre_dev, pre_ino, pre_len) in &verified_shards {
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
                    InferError::io(
                        "shard_delete_failed",
                        format!("{}: {e}", shard_path.display()),
                    )
                })?;
                shards_deleted += 1;
            }
        }

        Ok(PackHfSummary {
            model_id: cfg.model_name,
            shards_processed,
            shards_deleted,
            experts_written: written_experts.len(),
            out_dir: clean_out,
        })
    }
}
