// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! OCP Microscaling FP4 (`MXFP4`: `E2M1` 4-bit elements + `E8M0` 8-bit shared
//! exponent per 32-element block) encoding, decoding, and matrix validation.

use crate::{InferError, Result};

pub const MXFP4_BLOCK_ELEMS: usize = 32;
pub const MXFP4_NIBBLE_BYTES: usize = 16;
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// Signed `E2M1` 4-bit LUT for nibble `0..=15` (`bit3 = sign`, `bits2..1 = exp(bias=1)`, `bit0 = mantissa`).
pub const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Positive `E2M1` magnitude LUT for 3-bit code `0..=7`.
pub const E2M1_MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decodes an 8-bit unsigned `E8M0` power-of-two scale (`2^(exp - 127)`).
/// Rejects reserved NaN code `0xFF` fail-closed.
#[inline]
pub fn e8m0_to_f32(exp_u8: u8) -> Result<f32> {
    match exp_u8 {
        0 => Ok(f32::from_bits(0x0040_0000)),
        1..=254 => Ok(f32::from_bits((exp_u8 as u32) << 23)),
        255 => Err(InferError::policy(
            "mxfp4_nan_scale",
            "MXFP4 reserved E8M0 scale 0xFF rejected",
        )),
    }
}

/// Computes packed MXFP4 byte width for one matrix row of `cols` elements (`ceil(cols / 32) * 17`).
pub fn mxfp4_row_bytes(cols: usize) -> Result<usize> {
    let n_blocks = cols.div_ceil(MXFP4_BLOCK_ELEMS);
    n_blocks
        .checked_mul(MXFP4_BLOCK_BYTES)
        .ok_or_else(|| InferError::policy("mxfp4_row_overflow", "MXFP4 row byte size overflow"))
}

/// Computes total packed MXFP4 bytes for a `[rows, cols]` matrix.
pub fn mxfp4_matrix_bytes(rows: usize, cols: usize) -> Result<usize> {
    let row_b = mxfp4_row_bytes(cols)?;
    rows.checked_mul(row_b)
        .ok_or_else(|| InferError::policy("mxfp4_matrix_overflow", "MXFP4 matrix size overflow"))
}

/// Validates packed MXFP4 matrix byte length and verifies every block's `E8M0` scale byte != `0xFF`.
pub fn validate_mxfp4_matrix(data: &[u8], rows: usize, cols: usize) -> Result<()> {
    let expected = mxfp4_matrix_bytes(rows, cols)?;
    if data.len() != expected {
        return Err(InferError::policy(
            "mxfp4_len_mismatch",
            format!(
                "MXFP4 buffer length {} != expected {} ({rows}x{cols})",
                data.len(),
                expected
            ),
        ));
    }
    let blocks_per_row = cols.div_ceil(MXFP4_BLOCK_ELEMS);
    let total_blocks = rows
        .checked_mul(blocks_per_row)
        .ok_or_else(|| InferError::policy("mxfp4_block_overflow", "MXFP4 block count overflow"))?;
    for blk_idx in 0..total_blocks {
        let scale_u8 = data[blk_idx * MXFP4_BLOCK_BYTES];
        if scale_u8 == 0xFF {
            return Err(InferError::policy(
                "mxfp4_nan_scale",
                format!("MXFP4 reserved E8M0 scale 0xFF at block {blk_idx}"),
            ));
        }
    }
    Ok(())
}

/// Encodes one `f32` row vector into packed OCP MXFP4 `[E8M0_u8, 16 nibble bytes]` blocks.
pub fn encode_mxfp4_row(vals: &[f32]) -> Result<Vec<u8>> {
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(InferError::policy(
            "mxfp4_nonfinite_input",
            "cannot encode non-finite f32 into MXFP4",
        ));
    }
    let n_blocks = vals.len().div_ceil(MXFP4_BLOCK_ELEMS);
    let mut out = Vec::with_capacity(n_blocks * MXFP4_BLOCK_BYTES);

    for blk_idx in 0..n_blocks {
        let start = blk_idx * MXFP4_BLOCK_ELEMS;
        let end = (start + MXFP4_BLOCK_ELEMS).min(vals.len());
        let mut block = [0.0f32; MXFP4_BLOCK_ELEMS];
        block[..end - start].copy_from_slice(&vals[start..end]);

        let max_abs = block.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let exp_u8: u8 = if max_abs == 0.0 {
            127u8
        } else {
            let ratio = max_abs / 6.0;
            let raw_exp = ratio.log2().ceil() as i32 + 127;
            raw_exp.clamp(0, 254) as u8
        };
        let scale = e8m0_to_f32(exp_u8)?;
        let inv_scale = 1.0 / scale;

        out.push(exp_u8);
        for pair in 0..MXFP4_NIBBLE_BYTES {
            let q0 = quantize_e2m1(block[pair * 2] * inv_scale);
            let q1 = quantize_e2m1(block[pair * 2 + 1] * inv_scale);
            out.push((q1 << 4) | (q0 & 0x0F));
        }
    }
    Ok(out)
}

#[inline]
fn quantize_e2m1(scaled: f32) -> u8 {
    let sign = if scaled.is_sign_negative() && scaled != 0.0 {
        8u8
    } else {
        0u8
    };
    let mag = scaled.abs();
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &cand) in E2M1_MAGS.iter().enumerate() {
        let err = (mag - cand).abs();
        if err < best_err {
            best_err = err;
            best_code = idx as u8;
        }
    }
    if best_code == 0 {
        0
    } else {
        sign | best_code
    }
}

/// Decodes one packed MXFP4 row of `cols` elements back to `f32`.
pub fn decode_mxfp4_row(encoded: &[u8], cols: usize) -> Result<Vec<f32>> {
    let expected = mxfp4_row_bytes(cols)?;
    if encoded.len() != expected {
        return Err(InferError::policy(
            "mxfp4_len_mismatch",
            format!("MXFP4 row bytes {} != expected {expected}", encoded.len()),
        ));
    }
    let mut out = Vec::with_capacity(cols);
    let n_blocks = cols.div_ceil(MXFP4_BLOCK_ELEMS);
    for blk_idx in 0..n_blocks {
        let base = blk_idx * MXFP4_BLOCK_BYTES;
        let scale = e8m0_to_f32(encoded[base])?;
        let remain = (cols - blk_idx * MXFP4_BLOCK_ELEMS).min(MXFP4_BLOCK_ELEMS);
        for elem in 0..remain {
            let byte = encoded[base + 1 + elem / 2];
            let nib = if (elem & 1) == 0 {
                byte & 0x0F
            } else {
                (byte >> 4) & 0x0F
            };
            out.push(E2M1_TABLE[nib as usize] * scale);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_e2m1_and_e8m0_roundtrip() {
        let mut vals = vec![0.0f32; 32];
        for i in 0..16 {
            vals[i] = E2M1_TABLE[i] * 2.0;
        }
        let packed = encode_mxfp4_row(&vals).unwrap();
        assert_eq!(packed.len(), MXFP4_BLOCK_BYTES);
        let decoded = decode_mxfp4_row(&packed, 32).unwrap();
        for i in 0..32 {
            assert!((vals[i] - decoded[i]).abs() <= 1e-6);
        }
        assert!(encode_mxfp4_row(&[f32::NAN; 32]).is_err());
        assert_eq!(e8m0_to_f32(0).unwrap(), f32::from_bits(0x0040_0000));
        assert_eq!(e8m0_to_f32(255).unwrap_err().exit_code, 65);
    }
}

