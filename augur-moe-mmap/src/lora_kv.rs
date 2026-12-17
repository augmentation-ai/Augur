// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Additive Pass-1B / Continual Liquid-LoRA Delta Overlay hook + Zero-Copy KV-Cache
//! Snapshot Mmap Save/Load Primitive (for instant memory/skill KV-state restoration).

use crate::posix_mmap::{
    atomic_write_bytes_0600, require_write_allowed, MadviseTelemetry, MmapRegion,
};
use crate::{check_finite_f32, sha256_bytes, sha256_hex, MoeMmapError, Result};
use std::path::Path;

pub const KV_SNAPSHOT_MAGIC: &[u8; 8] = b"AUGKV001";
pub const KV_SNAPSHOT_VERSION: u32 = 1;
pub const KV_SNAPSHOT_HEADER_BYTES: usize = 128;

// ---------------------------------------------------------------------------
// [1] Additive LoRA Delta Overlay Hook (Pass-1B / Continual LoRA compatible)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq)]
pub struct LoraDeltaAdapter {
    pub block_id: String,
    pub layer_index: usize,
    pub expert_id: Option<usize>,
    pub rank: usize,
    pub alpha: f32,
    pub in_dim: usize,
    pub out_dim: usize,
    pub a_mat: Vec<Vec<f32>>, // out_dim x rank
    pub b_mat: Vec<Vec<f32>>, // rank x in_dim
    pub active: bool,
    pub adapter_sha256: String,
}

impl LoraDeltaAdapter {
    pub fn new(
        block_id: impl Into<String>,
        layer_index: usize,
        expert_id: Option<usize>,
        rank: usize,
        alpha: f32,
        a_mat: Vec<Vec<f32>>,
        b_mat: Vec<Vec<f32>>,
    ) -> Result<Self> {
        let bid = block_id.into();
        if bid.trim().is_empty() || bid.len() > 128 {
            return Err(MoeMmapError::format(
                "invalid_lora_id",
                "LoRA block_id invalid",
            ));
        }
        if !matches!(rank, 4 | 8 | 16 | 32) {
            return Err(MoeMmapError::format(
                "invalid_lora_rank",
                format!("LoRA rank must be in {{4,8,16,32}}, got {rank}"),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(MoeMmapError::format(
                "invalid_lora_alpha",
                "LoRA alpha must be finite > 0.0",
            ));
        }
        if a_mat.is_empty() || b_mat.len() != rank || b_mat[0].is_empty() {
            return Err(MoeMmapError::format(
                "invalid_lora_shape",
                "LoRA A/B shape mismatch",
            ));
        }
        let out_dim = a_mat.len();
        let in_dim = b_mat[0].len();
        let mut digest_buf = Vec::new();
        digest_buf.extend_from_slice(bid.as_bytes());
        digest_buf.extend_from_slice(&(layer_index as u64).to_le_bytes());
        digest_buf.extend_from_slice(&(rank as u64).to_le_bytes());
        digest_buf.extend_from_slice(&alpha.to_le_bytes());

        for (r, row) in a_mat.iter().enumerate() {
            if row.len() != rank {
                return Err(MoeMmapError::format(
                    "invalid_lora_a_cols",
                    format!("a_mat[{r}] len {} != rank {rank}", row.len()),
                ));
            }
            check_finite_f32(row, &format!("a_mat[{r}]"))?;
            for &v in row {
                digest_buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for (i, row) in b_mat.iter().enumerate() {
            if row.len() != in_dim {
                return Err(MoeMmapError::format(
                    "invalid_lora_b_cols",
                    format!("b_mat[{i}] len {} != in_dim {in_dim}", row.len()),
                ));
            }
            check_finite_f32(row, &format!("b_mat[{i}]"))?;
            for &v in row {
                digest_buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let adapter_sha256 = sha256_hex(&digest_buf);

        Ok(Self {
            block_id: bid,
            layer_index,
            expert_id,
            rank,
            alpha,
            in_dim,
            out_dim,
            a_mat,
            b_mat,
            active: true,
            adapter_sha256,
        })
    }

    pub fn apply_additive(&self, x: &[f32], acc: &mut [f32]) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        check_finite_f32(x, "lora.x")?;
        if x.len() != self.in_dim || acc.len() != self.out_dim {
            return Err(MoeMmapError::format(
                "lora_apply_dim_mismatch",
                format!(
                    "Adapter {} expects in={} out={}, got in={} out={}",
                    self.block_id,
                    self.in_dim,
                    self.out_dim,
                    x.len(),
                    acc.len()
                ),
            ));
        }
        let mut r_vec = vec![0.0_f32; self.rank];
        for (i, row) in self.b_mat.iter().enumerate() {
            let mut dot = 0.0_f32;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                dot += w * xv;
            }
            r_vec[i] = dot;
        }
        let scale = self.alpha / (self.rank as f32);
        for (out_val, a_row) in acc.iter_mut().zip(self.a_mat.iter()) {
            let mut dot = 0.0_f32;
            for (&w, &rv) in a_row.iter().zip(r_vec.iter()) {
                dot += w * rv;
            }
            *out_val += scale * dot;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct LoraOverlaySet {
    pub adapters: Vec<LoraDeltaAdapter>,
}

impl LoraOverlaySet {
    pub fn new() -> Self {
        Self {
            adapters: Vec::new(),
        }
    }

    pub fn add_adapter(&mut self, adapter: LoraDeltaAdapter) {
        self.adapters.push(adapter);
    }

    pub fn apply_matching_deltas(
        &self,
        layer_index: usize,
        expert_id: Option<usize>,
        x: &[f32],
        acc: &mut [f32],
    ) -> Result<usize> {
        let mut applied = 0usize;
        for ad in &self.adapters {
            if !ad.active || ad.layer_index != layer_index {
                continue;
            }
            if let (Some(filter_eid), Some(cur_eid)) = (ad.expert_id, expert_id) {
                if filter_eid != cur_eid {
                    continue;
                }
            } else if ad.expert_id.is_some() && expert_id.is_none() {
                continue;
            }
            ad.apply_additive(x, acc)?;
            applied += 1;
        }
        Ok(applied)
    }
}

// ---------------------------------------------------------------------------
// [2] Zero-Copy KV-Cache Snapshot Mmap Save/Load Primitive (AUGKV001)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSnapshotHeader {
    pub version: u32,
    pub n_layers: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub prefix_sha256: [u8; 32],
    pub payload_len_bytes: u64,
    pub payload_sha256: [u8; 32],
}

impl KvSnapshotHeader {
    pub fn expected_f32_count(&self) -> Result<usize> {
        let nl = self.n_layers as usize;
        let nh = self.n_kv_heads as usize;
        let hd = self.head_dim as usize;
        let sl = self.seq_len as usize;
        nl.checked_mul(2)
            .and_then(|v| v.checked_mul(nh))
            .and_then(|v| v.checked_mul(sl))
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| {
                MoeMmapError::format("kv_shape_overflow", "KV tensor element count overflow")
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvSaveReceipt {
    pub mode: &'static str,
    pub bytes_written: usize,
    pub payload_sha256_hex: String,
    pub prefix_sha256_hex: String,
}

#[allow(clippy::too_many_arguments)]
pub fn save_kv_snapshot(
    path: &Path,
    n_layers: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    prefix_sha256: [u8; 32],
    kv_f32_data: &[f32],
    go: bool,
) -> Result<KvSaveReceipt> {
    if go {
        require_write_allowed("save_kv_snapshot")?;
    }
    if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || seq_len == 0 {
        return Err(MoeMmapError::format(
            "invalid_kv_dims",
            "All KV dims must be > 0",
        ));
    }
    check_finite_f32(kv_f32_data, "kv_f32_data")?;

    let hdr = KvSnapshotHeader {
        version: KV_SNAPSHOT_VERSION,
        n_layers,
        n_kv_heads,
        head_dim,
        seq_len,
        prefix_sha256,
        payload_len_bytes: (kv_f32_data.len() as u64) * 4,
        payload_sha256: [0u8; 32],
    };
    let expected = hdr.expected_f32_count()?;
    if kv_f32_data.len() != expected {
        return Err(MoeMmapError::format(
            "kv_len_mismatch",
            format!(
                "Expected {expected} f32 elements, got {}",
                kv_f32_data.len()
            ),
        ));
    }

    let mut payload_bytes = Vec::with_capacity(kv_f32_data.len() * 4);
    for &val in kv_f32_data {
        payload_bytes.extend_from_slice(&val.to_le_bytes());
    }
    let payload_hash = sha256_bytes(&payload_bytes);
    let payload_sha256_hex = sha256_hex(&payload_bytes);
    let mut prefix_hex = String::with_capacity(64);
    for b in prefix_sha256 {
        prefix_hex.push_str(&format!("{b:02x}"));
    }

    if !go {
        return Ok(KvSaveReceipt {
            mode: "dry_run",
            bytes_written: 0,
            payload_sha256_hex,
            prefix_sha256_hex: prefix_hex,
        });
    }

    let mut blob = vec![0u8; KV_SNAPSHOT_HEADER_BYTES + payload_bytes.len()];
    blob[0..8].copy_from_slice(KV_SNAPSHOT_MAGIC);
    blob[8..12].copy_from_slice(&KV_SNAPSHOT_VERSION.to_le_bytes());
    blob[12..16].copy_from_slice(&n_layers.to_le_bytes());
    blob[16..20].copy_from_slice(&n_kv_heads.to_le_bytes());
    blob[20..24].copy_from_slice(&head_dim.to_le_bytes());
    blob[24..28].copy_from_slice(&seq_len.to_le_bytes());
    blob[28..60].copy_from_slice(&prefix_sha256);
    blob[60..68].copy_from_slice(&(payload_bytes.len() as u64).to_le_bytes());
    blob[68..100].copy_from_slice(&payload_hash);
    blob[KV_SNAPSHOT_HEADER_BYTES..].copy_from_slice(&payload_bytes);

    atomic_write_bytes_0600(path, &blob)?;
    Ok(KvSaveReceipt {
        mode: "committed",
        bytes_written: blob.len(),
        payload_sha256_hex,
        prefix_sha256_hex: prefix_hex,
    })
}

pub struct KvSnapshotMmap {
    pub mmap: MmapRegion,
    pub header: KvSnapshotHeader,
}

impl KvSnapshotMmap {
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = MmapRegion::open_readonly(path)?;
        if mmap.len() < KV_SNAPSHOT_HEADER_BYTES {
            return Err(MoeMmapError::format(
                "kv_truncated_header",
                "KV snapshot smaller than 128B header",
            ));
        }
        let buf = mmap.as_slice();
        if &buf[0..8] != KV_SNAPSHOT_MAGIC {
            return Err(MoeMmapError::format(
                "kv_bad_magic",
                "Invalid KV snapshot magic",
            ));
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().expect("4B"));
        if version != KV_SNAPSHOT_VERSION {
            return Err(MoeMmapError::format(
                "kv_bad_version",
                format!("Unsupported KV version {version}"),
            ));
        }
        let n_layers = u32::from_le_bytes(buf[12..16].try_into().expect("4B"));
        let n_kv_heads = u32::from_le_bytes(buf[16..20].try_into().expect("4B"));
        let head_dim = u32::from_le_bytes(buf[20..24].try_into().expect("4B"));
        let seq_len = u32::from_le_bytes(buf[24..28].try_into().expect("4B"));
        if n_layers == 0 || n_kv_heads == 0 || head_dim == 0 || seq_len == 0 {
            return Err(MoeMmapError::format(
                "kv_zero_dim",
                "KV snapshot contains zero dimension",
            ));
        }
        let mut prefix_sha256 = [0u8; 32];
        prefix_sha256.copy_from_slice(&buf[28..60]);
        let payload_len_bytes = u64::from_le_bytes(buf[60..68].try_into().expect("8B"));
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&buf[68..100]);

        let header = KvSnapshotHeader {
            version,
            n_layers,
            n_kv_heads,
            head_dim,
            seq_len,
            prefix_sha256,
            payload_len_bytes,
            payload_sha256,
        };
        let expected_elems = header.expected_f32_count()?;
        let expected_bytes = expected_elems
            .checked_mul(4)
            .ok_or_else(|| MoeMmapError::format("kv_bytes_overflow", "KV byte length overflow"))?;
        if payload_len_bytes != expected_bytes as u64 {
            return Err(MoeMmapError::format(
                "kv_header_len_mismatch",
                "KV payload_len != expected shape bytes",
            ));
        }
        if mmap.len() != KV_SNAPSHOT_HEADER_BYTES + expected_bytes {
            return Err(MoeMmapError::format(
                "kv_file_len_mismatch",
                format!(
                    "KV file len {} != expected {}",
                    mmap.len(),
                    KV_SNAPSHOT_HEADER_BYTES + expected_bytes
                ),
            ));
        }

        let payload = mmap.slice(KV_SNAPSHOT_HEADER_BYTES, expected_bytes)?;
        let _ = mmap.advise_willneed(KV_SNAPSHOT_HEADER_BYTES, expected_bytes);
        let actual_hash = sha256_bytes(payload);
        if actual_hash != payload_sha256 {
            return Err(MoeMmapError::security(
                "kv_payload_sha256_mismatch",
                "KV snapshot payload SHA-256 verification failed",
            ));
        }

        // Verify all mapped floats are finite.
        for (idx, chunk) in payload.as_chunks::<4>().0.iter().enumerate() {
            let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !f.is_finite() {
                return Err(MoeMmapError::format(
                    "kv_non_finite",
                    format!("Non-finite float at KV[{idx}]"),
                ));
            }
        }

        Ok(Self { mmap, header })
    }

    pub fn layer_kv_f32(&self, layer: usize) -> Result<Vec<f32>> {
        if layer >= self.header.n_layers as usize {
            return Err(MoeMmapError::format(
                "kv_layer_oob",
                format!("layer {layer} out of range"),
            ));
        }
        let per_layer_elems = 2usize
            .checked_mul(self.header.n_kv_heads as usize)
            .and_then(|v| v.checked_mul(self.header.seq_len as usize))
            .and_then(|v| v.checked_mul(self.header.head_dim as usize))
            .ok_or_else(|| {
                MoeMmapError::format("kv_layer_elems_overflow", "KV layer element overflow")
            })?;
        let per_layer_bytes = per_layer_elems.checked_mul(4).ok_or_else(|| {
            MoeMmapError::format("kv_layer_bytes_overflow", "KV layer byte overflow")
        })?;
        let offset = layer
            .checked_mul(per_layer_bytes)
            .and_then(|v| KV_SNAPSHOT_HEADER_BYTES.checked_add(v))
            .ok_or_else(|| {
                MoeMmapError::format("kv_offset_overflow", "KV snapshot layer offset overflow")
            })?;
        let raw = self.mmap.slice(offset, per_layer_bytes)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    pub fn evict_pages(&self) -> Result<()> {
        let payload_len = self.header.payload_len_bytes as usize;
        if payload_len > 0 {
            let _ = self
                .mmap
                .advise_dontneed(KV_SNAPSHOT_HEADER_BYTES, payload_len)?;
        }
        Ok(())
    }

    pub fn telemetry(&self) -> MadviseTelemetry {
        self.mmap.telemetry()
    }
}
