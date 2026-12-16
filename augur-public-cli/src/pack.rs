// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::ed25519::{decode_ed25519_public_key_bytes, verify_ed25519};
use crate::security::{
    decode_hex, encode_hex, read_regular_nofollow, sha256_hex, strict_json_parse,
    validate_path_no_symlinks, JsonValue, MAX_BINARY_PACK_BYTES, MAX_JSON_BYTES,
};
use crate::PublicRuntimeError;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const SCHEMA_LIQUID_BASE_GROUPS: &str = "augur.liquid-ffn-base-groups/1";
pub const PINNED_RELEASE_PUBKEYS_HEX: &[&str] = &[];
const MANIFEST_FILE: &str = "manifest.json";
const BASE_GROUPS_INDEX: &str = "liquid_base_groups.jsonl";
const BASE_GROUPS_BIN: &str = "liquid_base_groups.bin";
const MAX_PUBKEY_FILE_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedPackSummary {
    pub schema: String,
    pub pack_id: String,
    pub version: String,
    pub digest_sha256: String,
    pub slice_count: usize,
    pub layers: Vec<usize>,
    pub signature_verified: bool,
}

#[derive(Debug, Clone)]
pub struct BaseGroupSlice {
    pub layer_index: usize,
    pub matrix_name: String,
    pub bits: u8,
    pub group_size: usize,
    pub rows: usize,
    pub cols: usize,
    pub packed_offset: usize,
    pub packed_bytes: usize,
    pub scales_offset: usize,
    pub scales_bytes: usize,
    pub packed_sha256: String,
    pub scales_sha256: String,
}

#[derive(Debug, Clone)]
pub struct LoadedLiquidPack {
    pub summary: VerifiedPackSummary,
    pub slices: Vec<BaseGroupSlice>,
    pub bin_bytes: Vec<u8>,
}

fn parse_pubkey_hex_32(hex_str: &str, label: &str) -> Result<[u8; 32], PublicRuntimeError> {
    let raw = decode_hex(hex_str).map_err(|_| {
        PublicRuntimeError::SignatureInvalid(format!("invalid hex in {label}"))
    })?;
    decode_ed25519_public_key_bytes(&raw)
}

fn validate_sha256_hex(hex_str: &str, label: &str) -> Result<String, PublicRuntimeError> {
    let trimmed = hex_str.trim();
    if trimmed.len() != 64 || decode_hex(trimmed).is_err() {
        return Err(PublicRuntimeError::InvalidPack(format!(
            "invalid sha256 digest in {label}"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

pub fn load_pubkey_file(path: &Path) -> Result<String, PublicRuntimeError> {
    let raw = read_regular_nofollow(path, MAX_PUBKEY_FILE_BYTES)?;
    if let Ok(text) = std::str::from_utf8(&raw) {
        let trimmed = text.trim();
        if (trimmed.len() == 64 || trimmed.len() == 88)
            && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
        {
            let pk = parse_pubkey_hex_32(trimmed, "--pubkey-file")?;
            return Ok(encode_hex(&pk));
        }
    }
    let pk = decode_ed25519_public_key_bytes(&raw)?;
    Ok(encode_hex(&pk))
}

pub fn verify_and_load_pack(
    pack_dir: &Path,
    pubkey_hex: Option<&str>,
) -> Result<LoadedLiquidPack, PublicRuntimeError> {
    verify_and_load_pack_with_roots(pack_dir, pubkey_hex, PINNED_RELEASE_PUBKEYS_HEX)
}

pub fn verify_and_load_pack_with_roots(
    pack_dir: &Path,
    pubkey_hex: Option<&str>,
    pinned_roots_hex: &[&str],
) -> Result<LoadedLiquidPack, PublicRuntimeError> {
    let clean_dir = validate_path_no_symlinks(pack_dir)?;
    let meta = fs::symlink_metadata(&clean_dir)
        .map_err(|e| PublicRuntimeError::InvalidPack(format!("pack dir stat failed: {e}")))?;
    if !meta.is_dir() {
        return Err(PublicRuntimeError::InvalidPack(
            "pack path is not a directory".to_string(),
        ));
    }

    let manifest_path = clean_dir.join(MANIFEST_FILE);
    let manifest_raw = read_regular_nofollow(&manifest_path, MAX_JSON_BYTES)?;
    let manifest_text = std::str::from_utf8(&manifest_raw).map_err(|_| {
        PublicRuntimeError::InvalidPack("manifest.json is not valid utf-8".to_string())
    })?;
    let manifest_json = strict_json_parse(manifest_text)?;
    let mut manifest_map = manifest_json
        .as_object()
        .cloned()
        .ok_or_else(|| PublicRuntimeError::InvalidPack("manifest must be JSON object".to_string()))?;

    let sig_hex = manifest_map
        .remove("ed25519_sig_hex")
        .and_then(|v| v.as_str().map(|s| s.to_string()))
        .ok_or_else(|| {
            PublicRuntimeError::SignatureInvalid(
                "manifest missing required ed25519_sig_hex".to_string(),
            )
        })?;

    let embedded_pk: Option<[u8; 32]> = match manifest_map.get("signer_pubkey_hex") {
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                PublicRuntimeError::SignatureInvalid(
                    "manifest signer_pubkey_hex must be string".to_string(),
                )
            })?;
            Some(parse_pubkey_hex_32(s, "manifest signer_pubkey_hex")?)
        }
        None => None,
    };

    let canonical_payload = JsonValue::Object(manifest_map.clone()).to_canonical_json();
    let sig_bytes = decode_hex(&sig_hex).map_err(|_| {
        PublicRuntimeError::SignatureInvalid("invalid hex in ed25519_sig_hex".to_string())
    })?;

    if let Some(cli_hex) = pubkey_hex {
        let trusted_pk = parse_pubkey_hex_32(cli_hex, "--pubkey-hex")?;
        if let Some(emb) = embedded_pk {
            if emb != trusted_pk {
                return Err(PublicRuntimeError::SignatureInvalid(
                    "manifest signer_pubkey_hex does not match trusted public key".to_string(),
                ));
            }
        }
        verify_ed25519(&trusted_pk, canonical_payload.as_bytes(), &sig_bytes)?;
    } else if !pinned_roots_hex.is_empty() {
        let mut pinned_keys = Vec::with_capacity(pinned_roots_hex.len());
        for root_hex in pinned_roots_hex {
            pinned_keys.push(parse_pubkey_hex_32(root_hex, "pinned release pubkey")?);
        }
        if let Some(emb) = embedded_pk {
            if !pinned_keys.contains(&emb) {
                return Err(PublicRuntimeError::SignatureInvalid(
                    "manifest signer_pubkey_hex is not a pinned release root key".to_string(),
                ));
            }
            verify_ed25519(&emb, canonical_payload.as_bytes(), &sig_bytes)?;
        } else {
            let mut verified = false;
            for pk in &pinned_keys {
                if verify_ed25519(pk, canonical_payload.as_bytes(), &sig_bytes).is_ok() {
                    verified = true;
                    break;
                }
            }
            if !verified {
                return Err(PublicRuntimeError::SignatureInvalid(
                    "signature verification failed against pinned release keys".to_string(),
                ));
            }
        }
    } else {
        return Err(PublicRuntimeError::SignatureInvalid(
            "missing trust anchor: --pubkey-hex or --pubkey-file required".to_string(),
        ));
    }

    let schema = manifest_map
        .get("schema")
        .and_then(|v| v.as_str())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("manifest missing schema".to_string()))?
        .to_string();
    let pack_id = manifest_map
        .get("pack_id")
        .and_then(|v| v.as_str())
        .unwrap_or("unnamed-pack")
        .to_string();
    let version = manifest_map
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("0.0.0")
        .to_string();

    let mut verified_files = BTreeMap::<String, String>::new();
    if let Some(files_val) = manifest_map.get("files_sha256") {
        let files_map = files_val.as_object().ok_or_else(|| {
            PublicRuntimeError::InvalidPack("files_sha256 must be JSON object".to_string())
        })?;
        for (rel_name, expected_val) in files_map {
            let expected_raw = expected_val.as_str().ok_or_else(|| {
                PublicRuntimeError::InvalidPack("files_sha256 entry must be string".to_string())
            })?;
            let expected_hex = validate_sha256_hex(expected_raw, rel_name)?;
            let rel_path = Path::new(rel_name);
            if rel_name.is_empty() || rel_path.is_absolute() {
                return Err(PublicRuntimeError::Isolation(
                    "empty or absolute path inside files_sha256 rejected".to_string(),
                ));
            }
            let full_path = clean_dir.join(rel_path);
            let bytes = read_regular_nofollow(&full_path, MAX_BINARY_PACK_BYTES)?;
            let actual_hex = sha256_hex(&bytes);
            if !actual_hex.eq_ignore_ascii_case(&expected_hex) {
                return Err(PublicRuntimeError::InvalidPack(format!(
                    "checksum mismatch for {rel_name}"
                )));
            }
            verified_files.insert(rel_name.clone(), actual_hex);
        }
    }

    let expected_bin_sha_opt = match manifest_map.get("base_groups_bin_sha256") {
        Some(v) => {
            let s = v.as_str().ok_or_else(|| {
                PublicRuntimeError::InvalidPack(
                    "base_groups_bin_sha256 must be string".to_string(),
                )
            })?;
            Some(validate_sha256_hex(s, "base_groups_bin_sha256")?)
        }
        None => None,
    };

    let index_path = clean_dir.join(BASE_GROUPS_INDEX);
    let bin_path = clean_dir.join(BASE_GROUPS_BIN);
    let index_present = fs::symlink_metadata(&index_path).is_ok();
    let bin_present = fs::symlink_metadata(&bin_path).is_ok();
    let declared_index = verified_files.contains_key(BASE_GROUPS_INDEX);
    let declared_bin =
        verified_files.contains_key(BASE_GROUPS_BIN) || expected_bin_sha_opt.is_some();

    let mut slices = Vec::new();
    let mut bin_bytes = Vec::new();
    let mut layers_set = BTreeMap::<usize, ()>::new();

    if index_present || bin_present || declared_index || declared_bin {
        // Validate symlink safety before reporting missing counterpart so symlink attacks still hit rc=65.
        validate_path_no_symlinks(&index_path)?;
        validate_path_no_symlinks(&bin_path)?;
        if !index_present || !bin_present {
            return Err(PublicRuntimeError::InvalidPack(
                "orphaned base-group file: both liquid_base_groups.jsonl and liquid_base_groups.bin are required".to_string(),
            ));
        }

        let bound_index_sha = verified_files.get(BASE_GROUPS_INDEX).ok_or_else(|| {
            PublicRuntimeError::InvalidPack(
                "manifest files_sha256 missing required liquid_base_groups.jsonl binding"
                    .to_string(),
            )
        })?;
        let bound_bin_sha = verified_files.get(BASE_GROUPS_BIN).ok_or_else(|| {
            PublicRuntimeError::InvalidPack(
                "manifest files_sha256 missing required liquid_base_groups.bin binding".to_string(),
            )
        })?;
        if let Some(expected_bin_sha) = &expected_bin_sha_opt {
            if !expected_bin_sha.eq_ignore_ascii_case(bound_bin_sha) {
                return Err(PublicRuntimeError::InvalidPack(
                    "base_groups_bin_sha256 conflicts with files_sha256 binding".to_string(),
                ));
            }
        }

        let index_raw = read_regular_nofollow(&index_path, MAX_JSON_BYTES)?;
        if !sha256_hex(&index_raw).eq_ignore_ascii_case(bound_index_sha) {
            return Err(PublicRuntimeError::InvalidPack(
                "liquid_base_groups.jsonl checksum changed after manifest verification".to_string(),
            ));
        }
        bin_bytes = read_regular_nofollow(&bin_path, MAX_BINARY_PACK_BYTES)?;
        if !sha256_hex(&bin_bytes).eq_ignore_ascii_case(bound_bin_sha) {
            return Err(PublicRuntimeError::InvalidPack(
                "liquid_base_groups.bin checksum changed after manifest verification".to_string(),
            ));
        }

        let index_text = std::str::from_utf8(&index_raw).map_err(|_| {
            PublicRuntimeError::InvalidPack("liquid_base_groups.jsonl is not utf-8".to_string())
        })?;
        for line in index_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec = strict_json_parse(trimmed)?;
            let slice = parse_slice(&rec, &bin_bytes)?;
            layers_set.insert(slice.layer_index, ());
            slices.push(slice);
        }
        if slices.is_empty() {
            return Err(PublicRuntimeError::InvalidPack(
                "liquid_base_groups.jsonl has zero slices".to_string(),
            ));
        }
    }

    let layers: Vec<usize> = layers_set.keys().copied().collect();
    let summary = VerifiedPackSummary {
        schema,
        pack_id,
        version,
        digest_sha256: sha256_hex(canonical_payload.as_bytes()),
        slice_count: slices.len(),
        layers,
        signature_verified: true,
    };

    Ok(LoadedLiquidPack {
        summary,
        slices,
        bin_bytes,
    })
}

fn parse_slice(rec: &JsonValue, bin_bytes: &[u8]) -> Result<BaseGroupSlice, PublicRuntimeError> {
    let map = rec
        .as_object()
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice record must be object".to_string()))?;
    let schema = map
        .get("schema")
        .and_then(|v| v.as_str())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing schema".to_string()))?;
    if schema != SCHEMA_LIQUID_BASE_GROUPS {
        return Err(PublicRuntimeError::InvalidPack(format!(
            "unsupported slice schema: {schema}"
        )));
    }
    let layer_index = map
        .get("layer_index")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing layer_index".to_string()))?
        as usize;
    let matrix_name = map
        .get("matrix_name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing matrix_name".to_string()))?
        .to_string();
    let bits_u64 = map
        .get("bits")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing bits".to_string()))?;
    if bits_u64 != 2 && bits_u64 != 4 {
        return Err(PublicRuntimeError::InvalidPack(
            "base group bits must be 2 or 4".to_string(),
        ));
    }
    let group_size = map
        .get("group_size")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing group_size".to_string()))?
        as usize;
    let rows = map
        .get("rows")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing rows".to_string()))?
        as usize;
    let cols = map
        .get("cols")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing cols".to_string()))?
        as usize;
    if group_size == 0 || rows == 0 || cols == 0 {
        return Err(PublicRuntimeError::InvalidPack(
            "slice dimensions must be positive".to_string(),
        ));
    }
    let packed_offset = map
        .get("packed_offset")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing packed_offset".to_string()))?
        as usize;
    let packed_bytes = map
        .get("packed_bytes")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing packed_bytes".to_string()))?
        as usize;
    let scales_offset = map
        .get("scales_offset")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing scales_offset".to_string()))?
        as usize;
    let scales_bytes = map
        .get("scales_bytes")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing scales_bytes".to_string()))?
        as usize;
    let packed_sha256 = map
        .get("packed_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing packed_sha256".to_string()))?
        .to_string();
    let scales_sha256 = map
        .get("scales_sha256")
        .and_then(|v| v.as_str())
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice missing scales_sha256".to_string()))?
        .to_string();

    let per_group_bytes = if bits_u64 == 4 {
        group_size.div_ceil(2)
    } else {
        group_size.div_ceil(4)
    };
    let groups_per_row = cols.div_ceil(group_size);
    let expected_packed = rows
        .checked_mul(groups_per_row)
        .and_then(|v| v.checked_mul(per_group_bytes))
        .ok_or_else(|| PublicRuntimeError::InvalidPack("slice size overflow".to_string()))?;
    let expected_scales = rows
        .checked_mul(groups_per_row)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| PublicRuntimeError::InvalidPack("scales size overflow".to_string()))?;
    if packed_bytes != expected_packed || scales_bytes != expected_scales {
        return Err(PublicRuntimeError::InvalidPack(
            "slice byte counts do not match shape".to_string(),
        ));
    }

    let packed_end = packed_offset
        .checked_add(packed_bytes)
        .ok_or_else(|| PublicRuntimeError::InvalidPack("packed span overflow".to_string()))?;
    let scales_end = scales_offset
        .checked_add(scales_bytes)
        .ok_or_else(|| PublicRuntimeError::InvalidPack("scales span overflow".to_string()))?;
    if packed_end > bin_bytes.len() || scales_end > bin_bytes.len() {
        return Err(PublicRuntimeError::InvalidPack(
            "slice offsets out of binary bounds".to_string(),
        ));
    }
    if !sha256_hex(&bin_bytes[packed_offset..packed_end]).eq_ignore_ascii_case(&packed_sha256) {
        return Err(PublicRuntimeError::InvalidPack(format!(
            "packed_sha256 mismatch on layer {layer_index} {matrix_name}"
        )));
    }
    if !sha256_hex(&bin_bytes[scales_offset..scales_end]).eq_ignore_ascii_case(&scales_sha256) {
        return Err(PublicRuntimeError::InvalidPack(format!(
            "scales_sha256 mismatch on layer {layer_index} {matrix_name}"
        )));
    }

    Ok(BaseGroupSlice {
        layer_index,
        matrix_name,
        bits: bits_u64 as u8,
        group_size,
        rows,
        cols,
        packed_offset,
        packed_bytes,
        scales_offset,
        scales_bytes,
        packed_sha256,
        scales_sha256,
    })
}

pub fn infer_pack(
    pack: &LoadedLiquidPack,
    input: &[f64],
    layer_index: Option<usize>,
    matrix_name: Option<&str>,
) -> Result<Vec<f64>, PublicRuntimeError> {
    if pack.slices.is_empty() {
        return Err(PublicRuntimeError::InvalidPack(
            "verified pack contains no inference slices".to_string(),
        ));
    }
    let slice = pack
        .slices
        .iter()
        .find(|s| {
            layer_index.is_none_or(|l| s.layer_index == l)
                && matrix_name.is_none_or(|m| s.matrix_name == m)
        })
        .ok_or_else(|| {
            PublicRuntimeError::InvalidPack("requested slice not found in verified pack".to_string())
        })?;
    if input.len() != slice.cols {
        return Err(PublicRuntimeError::InvalidPack(format!(
            "input length {} != expected cols {}",
            input.len(),
            slice.cols
        )));
    }
    for &x in input {
        if !x.is_finite() {
            return Err(PublicRuntimeError::InvalidPack(
                "non-finite input element rejected".to_string(),
            ));
        }
    }

    let packed = &pack.bin_bytes[slice.packed_offset..slice.packed_offset + slice.packed_bytes];
    let scales = &pack.bin_bytes[slice.scales_offset..slice.scales_offset + slice.scales_bytes];
    let groups_per_row = slice.cols.div_ceil(slice.group_size);
    let per_group_bytes = if slice.bits == 4 {
        slice.group_size.div_ceil(2)
    } else {
        slice.group_size.div_ceil(4)
    };
    let row_packed_bytes = groups_per_row * per_group_bytes;
    let row_scale_bytes = groups_per_row * 4;

    let mut out = vec![0.0f64; slice.rows];
    for r in 0..slice.rows {
        let p_row = &packed[r * row_packed_bytes..(r + 1) * row_packed_bytes];
        let s_row = &scales[r * row_scale_bytes..(r + 1) * row_scale_bytes];
        let mut acc = 0.0f64;
        for g in 0..groups_per_row {
            let s_off = g * 4;
            let scale = f32::from_le_bytes(s_row[s_off..s_off + 4].try_into().unwrap()) as f64;
            if !scale.is_finite() {
                return Err(PublicRuntimeError::InvalidPack(
                    "non-finite scale factor in pack".to_string(),
                ));
            }
            let p_grp = &p_row[g * per_group_bytes..(g + 1) * per_group_bytes];
            let c_start = g * slice.group_size;
            let c_end = (c_start + slice.group_size).min(slice.cols);
            for (k, c) in (c_start..c_end).enumerate() {
                let code = if slice.bits == 4 {
                    let byte = p_grp[k / 2];
                    if k % 2 == 0 {
                        byte & 0x0f
                    } else {
                        (byte >> 4) & 0x0f
                    }
                } else {
                    let byte = p_grp[k / 4];
                    (byte >> ((k % 4) * 2)) & 0x03
                };
                let zero_pt = if slice.bits == 4 { 7.0 } else { 1.5 };
                let w = ((code as f64) - zero_pt) * scale;
                acc += w * input[c];
            }
        }
        if !acc.is_finite() {
            return Err(PublicRuntimeError::InvalidPack(
                "non-finite inference output (overflow)".to_string(),
            ));
        }
        out[r] = acc;
    }
    Ok(out)
}
