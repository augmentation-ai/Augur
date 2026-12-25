// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Fail-closed binary pack codec (`AWHT156\x01`) for `WhtQ1_56` cold MoE experts
//! plus deterministic cosine similarity parity verification.

use crate::quant_moe::{dequantize_matrix, quantize_matrix, PackedQuantMatrix, QuantTier, SUPER_BLOCK, WHT_Q1_56_BLOCK_BYTES};
use crate::sha256::sha256_bytes;

pub const AWHT156_MAGIC: &[u8; 8] = b"AWHT156\x01";
const HEADER_BYTES: usize = 48;
const FOOTER_BYTES: usize = 32;
const MAT_HEADER_BYTES: usize = 28;

#[derive(Debug, Clone)]
pub struct DecodedColdExpert {
    pub layer: u32,
    pub expert: u32,
    pub hidden: u32,
    pub moe_inter: u32,
    pub gate: PackedQuantMatrix,
    pub up: PackedQuantMatrix,
    pub down: PackedQuantMatrix,
}

fn push_matrix(out: &mut Vec<u8>, m: &PackedQuantMatrix) {
    out.extend_from_slice(&(m.rows as u32).to_le_bytes());
    out.extend_from_slice(&(m.cols as u32).to_le_bytes());
    out.extend_from_slice(&(m.padded_cols as u32).to_le_bytes());
    out.extend_from_slice(&m.row_seed.to_le_bytes());
    out.extend_from_slice(&(m.data.len() as u64).to_le_bytes());
    out.extend_from_slice(&m.data);
}

fn read_matrix(
    buf: &[u8],
    off: &mut usize,
    want_rows: usize,
    want_cols: usize,
) -> Result<PackedQuantMatrix, &'static str> {
    if *off + MAT_HEADER_BYTES > buf.len() {
        return Err("truncated matrix header");
    }
    let rows = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(buf[*off + 4..*off + 8].try_into().unwrap()) as usize;
    let padded_cols = u32::from_le_bytes(buf[*off + 8..*off + 12].try_into().unwrap()) as usize;
    let row_seed = u64::from_le_bytes(buf[*off + 12..*off + 20].try_into().unwrap());
    let data_len = u64::from_le_bytes(buf[*off + 20..*off + 28].try_into().unwrap()) as usize;
    *off += MAT_HEADER_BYTES;

    if rows != want_rows || cols != want_cols {
        return Err("matrix dimension mismatch");
    }
    let expect_padded = cols.div_ceil(SUPER_BLOCK) * SUPER_BLOCK;
    let expect_len = rows
        .checked_mul(expect_padded / SUPER_BLOCK)
        .and_then(|n| n.checked_mul(WHT_Q1_56_BLOCK_BYTES))
        .ok_or("matrix size overflow")?;
    if padded_cols != expect_padded || data_len != expect_len {
        return Err("invalid WhtQ1_56 padding or payload length");
    }
    if *off + data_len > buf.len() {
        return Err("truncated matrix payload");
    }
    let data = buf[*off..*off + data_len].to_vec();
    *off += data_len;
    Ok(PackedQuantMatrix {
        rows,
        cols,
        padded_cols,
        tier: QuantTier::WhtQ1_56,
        row_seed,
        data,
    })
}

pub fn encode_expert(
    layer: u32,
    expert: u32,
    hidden: u32,
    moe_inter: u32,
    gate: &PackedQuantMatrix,
    up: &PackedQuantMatrix,
    down: &PackedQuantMatrix,
) -> Vec<u8> {
    let body_len = 3 * MAT_HEADER_BYTES + gate.data.len() + up.data.len() + down.data.len();
    let mut out = Vec::with_capacity(HEADER_BYTES + body_len + FOOTER_BYTES);
    out.extend_from_slice(AWHT156_MAGIC);
    out.extend_from_slice(&layer.to_le_bytes());
    out.extend_from_slice(&expert.to_le_bytes());
    out.extend_from_slice(&hidden.to_le_bytes());
    out.extend_from_slice(&moe_inter.to_le_bytes());
    out.extend_from_slice(&(gate.padded_cols as u32).to_le_bytes());
    out.extend_from_slice(&(down.padded_cols as u32).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(body_len as u64).to_le_bytes());
    push_matrix(&mut out, gate);
    push_matrix(&mut out, up);
    push_matrix(&mut out, down);
    let digest = sha256_bytes(&out);
    out.extend_from_slice(&digest);
    out
}

pub fn decode_expert(
    bytes: &[u8],
    expect_hidden: usize,
    expect_inter: usize,
) -> Result<DecodedColdExpert, &'static str> {
    if bytes.len() < HEADER_BYTES + FOOTER_BYTES {
        return Err("truncated AWHT156 pack");
    }
    if &bytes[0..8] != AWHT156_MAGIC {
        return Err("invalid AWHT156 magic");
    }
    let body_end = bytes.len() - FOOTER_BYTES;
    if sha256_bytes(&bytes[..body_end]).as_slice() != &bytes[body_end..] {
        return Err("AWHT156 SHA-256 footer mismatch");
    }
    let layer = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let expert = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let hidden = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let moe_inter = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let payload_bytes = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
    if hidden as usize != expect_hidden || moe_inter as usize != expect_inter {
        return Err("AWHT156 model geometry mismatch");
    }
    if HEADER_BYTES + payload_bytes != body_end {
        return Err("AWHT156 payload length mismatch");
    }
    let mut off = HEADER_BYTES;
    let body = &bytes[..body_end];
    let gate = read_matrix(body, &mut off, expect_inter, expect_hidden)?;
    let up = read_matrix(body, &mut off, expect_inter, expect_hidden)?;
    let down = read_matrix(body, &mut off, expect_hidden, expect_inter)?;
    if off != body_end {
        return Err("trailing bytes inside AWHT156 payload");
    }
    Ok(DecodedColdExpert {
        layer,
        expert,
        hidden,
        moe_inter,
        gate,
        up,
        down,
    })
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    let den = (na * nb).sqrt();
    if den > 0.0 { dot / den } else { 0.0 }
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertPackSpec<'a> {
    pub layer: u32,
    pub expert: u32,
    pub hidden: usize,
    pub moe_inter: usize,
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
}

/// Quantize a `(hidden, moe_inter)` expert triplet into `AWHT156\x01`, verify its footer & decode,
/// and fail closed if reconstructed weight cosine falls below `min_cosine`.
pub fn pack_and_verify_expert_cosine(
    spec: &ExpertPackSpec<'_>,
    min_cosine: f64,
) -> Result<(Vec<u8>, f64), &'static str> {
    let (hidden, moe_inter) = (spec.hidden, spec.moe_inter);
    if spec.gate.len() != moe_inter * hidden
        || spec.up.len() != moe_inter * hidden
        || spec.down.len() != hidden * moe_inter
    {
        return Err("expert weight slice dimension mismatch");
    }
    let base_seed = ((spec.layer as u64) << 16) ^ (spec.expert as u64) ^ 0x4157_4854_3135_3601;
    let pm_g = quantize_matrix(spec.gate, moe_inter, hidden, QuantTier::WhtQ1_56, base_seed ^ 1, None);
    let pm_u = quantize_matrix(spec.up, moe_inter, hidden, QuantTier::WhtQ1_56, base_seed ^ 2, None);
    let pm_d = quantize_matrix(spec.down, hidden, moe_inter, QuantTier::WhtQ1_56, base_seed ^ 3, None);
    let blob = encode_expert(spec.layer, spec.expert, hidden as u32, moe_inter as u32, &pm_g, &pm_u, &pm_d);
    let dec = decode_expert(&blob, hidden, moe_inter)?;
    let cos_g = cosine_similarity(spec.gate, &dequantize_matrix(&dec.gate));
    let cos_u = cosine_similarity(spec.up, &dequantize_matrix(&dec.up));
    let cos_d = cosine_similarity(spec.down, &dequantize_matrix(&dec.down));
    let worst = cos_g.min(cos_u).min(cos_d);
    if !worst.is_finite() || worst < min_cosine {
        return Err("AWHT156 cosine parity below threshold");
    }
    Ok((blob, worst))
}
