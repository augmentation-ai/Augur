// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::crypto::sha256_bytes;
use crate::security::{
    acquire_dir_lock_exclusive, acquire_dir_lock_shared_if_exists, constant_time_eq, encode_hex,
    enforce_writable, ensure_dir_secure, read_regular_nofollow,
    remove_file_nofollow, strict_json_parse, validate_lower_hex_64, validate_path_no_symlinks,
    write_atomic_0600_nofollow, JsonValue, MAX_BLOB_FILE_BYTES, MAX_JSON_BYTES,
};
use crate::{MeshBusError, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const KV_BLOB_MAGIC: &[u8; 8] = b"AUGKV001";
pub const KV_BLOB_VERSION: u32 = 1;
pub const KV_INDEX_SCHEMA: &str = "augur.kv-store.index/1";
pub const STORE_LOCK_NAME: &str = ".store.lock";
pub const MAX_TOKEN_COUNT: usize = 1_048_576;
const KV_HEADER_BYTES: usize = 60;
const KV_TRAILER_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvIndexEntry {
    pub prefix_sha: String,
    pub model_sha256: String,
    pub payload_sha256: String,
    pub blob_sha256: String,
    pub blob_file: String,
    pub blob_bytes: u64,
    pub token_count: u64,
    pub last_used_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvStoreIndex {
    pub max_bytes: u64,
    pub next_seq: u64,
    pub entries: BTreeMap<String, KvIndexEntry>,
}

impl KvStoreIndex {
    pub fn total_bytes(&self) -> u64 {
        self.entries.values().map(|e| e.blob_bytes).sum()
    }

    fn to_json(&self) -> JsonValue {
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            JsonValue::Str(KV_INDEX_SCHEMA.to_string()),
        );
        root.insert(
            "max_bytes".to_string(),
            JsonValue::Int(i64::try_from(self.max_bytes).unwrap_or(i64::MAX)),
        );
        root.insert(
            "next_seq".to_string(),
            JsonValue::Int(i64::try_from(self.next_seq).unwrap_or(i64::MAX)),
        );
        let mut arr = Vec::with_capacity(self.entries.len());
        for e in self.entries.values() {
            let mut obj = BTreeMap::new();
            obj.insert("prefix_sha".to_string(), JsonValue::Str(e.prefix_sha.clone()));
            obj.insert(
                "model_sha256".to_string(),
                JsonValue::Str(e.model_sha256.clone()),
            );
            obj.insert(
                "payload_sha256".to_string(),
                JsonValue::Str(e.payload_sha256.clone()),
            );
            obj.insert(
                "blob_sha256".to_string(),
                JsonValue::Str(e.blob_sha256.clone()),
            );
            obj.insert("blob_file".to_string(), JsonValue::Str(e.blob_file.clone()));
            obj.insert(
                "blob_bytes".to_string(),
                JsonValue::Int(i64::try_from(e.blob_bytes).unwrap_or(i64::MAX)),
            );
            obj.insert(
                "token_count".to_string(),
                JsonValue::Int(i64::try_from(e.token_count).unwrap_or(i64::MAX)),
            );
            obj.insert(
                "last_used_seq".to_string(),
                JsonValue::Int(i64::try_from(e.last_used_seq).unwrap_or(i64::MAX)),
            );
            arr.push(JsonValue::Object(obj));
        }
        root.insert("entries".to_string(), JsonValue::Array(arr));
        JsonValue::Object(root)
    }

    fn from_json(val: &JsonValue) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| MeshBusError::Validation("kv index root must be object".to_string()))?;
        let allowed_root: BTreeSet<&str> = ["schema", "max_bytes", "next_seq", "entries"]
            .into_iter()
            .collect();
        if obj.len() != allowed_root.len()
            || !obj.keys().all(|k| allowed_root.contains(k.as_str()))
        {
            return Err(MeshBusError::Validation(
                "unexpected or missing keys in kv index".to_string(),
            ));
        }
        if obj.get("schema").and_then(JsonValue::as_str) != Some(KV_INDEX_SCHEMA) {
            return Err(MeshBusError::Validation(
                "unsupported kv index schema".to_string(),
            ));
        }
        let max_bytes = obj
            .get("max_bytes")
            .and_then(JsonValue::as_u64)
            .filter(|&v| v > 0)
            .ok_or_else(|| MeshBusError::Validation("invalid max_bytes in kv index".to_string()))?;
        let next_seq = obj
            .get("next_seq")
            .and_then(JsonValue::as_u64)
            .filter(|&v| v >= 1)
            .ok_or_else(|| MeshBusError::Validation("invalid next_seq in kv index".to_string()))?;
        let arr = obj
            .get("entries")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| MeshBusError::Validation("kv index entries must be array".to_string()))?;

        let allowed_entry: BTreeSet<&str> = [
            "prefix_sha",
            "model_sha256",
            "payload_sha256",
            "blob_sha256",
            "blob_file",
            "blob_bytes",
            "token_count",
            "last_used_seq",
        ]
        .into_iter()
        .collect();
        let mut entries = BTreeMap::new();
        let mut seen_files = BTreeSet::new();
        let mut total_bytes = 0u64;
        for item in arr {
            let eobj = item.as_object().ok_or_else(|| {
                MeshBusError::Validation("kv index entry must be object".to_string())
            })?;
            if eobj.len() != allowed_entry.len()
                || !eobj.keys().all(|k| allowed_entry.contains(k.as_str()))
            {
                return Err(MeshBusError::Validation(
                    "malformed keys in kv index entry".to_string(),
                ));
            }
            let prefix_sha = eobj
                .get("prefix_sha")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| MeshBusError::Validation("missing prefix_sha".to_string()))?
                .to_string();
            validate_lower_hex_64(&prefix_sha, "prefix_sha")?;
            let model_sha256 = eobj
                .get("model_sha256")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| MeshBusError::Validation("missing model_sha256".to_string()))?
                .to_string();
            validate_lower_hex_64(&model_sha256, "model_sha256")?;
            let payload_sha256 = eobj
                .get("payload_sha256")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| MeshBusError::Validation("missing payload_sha256".to_string()))?
                .to_string();
            validate_lower_hex_64(&payload_sha256, "payload_sha256")?;
            let blob_sha256 = eobj
                .get("blob_sha256")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| MeshBusError::Validation("missing blob_sha256".to_string()))?
                .to_string();
            validate_lower_hex_64(&blob_sha256, "blob_sha256")?;
            let blob_file = eobj
                .get("blob_file")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| MeshBusError::Validation("missing blob_file".to_string()))?
                .to_string();
            validate_blob_file_name(&blob_file, &prefix_sha)?;
            if !seen_files.insert(blob_file.clone()) {
                return Err(MeshBusError::Validation(
                    "duplicate blob_file in kv index".to_string(),
                ));
            }
            let blob_bytes = eobj
                .get("blob_bytes")
                .and_then(JsonValue::as_u64)
                .filter(|&v| v >= (KV_HEADER_BYTES + KV_TRAILER_BYTES) as u64)
                .ok_or_else(|| MeshBusError::Validation("invalid blob_bytes".to_string()))?;
            let token_count = eobj
                .get("token_count")
                .and_then(JsonValue::as_u64)
                .filter(|&v| v <= MAX_TOKEN_COUNT as u64)
                .ok_or_else(|| MeshBusError::Validation("invalid token_count".to_string()))?;
            let last_used_seq = eobj
                .get("last_used_seq")
                .and_then(JsonValue::as_u64)
                .filter(|&v| v >= 1)
                .ok_or_else(|| MeshBusError::Validation("invalid last_used_seq".to_string()))?;

            total_bytes = total_bytes.checked_add(blob_bytes).ok_or_else(|| {
                MeshBusError::Validation("kv index total_bytes overflow".to_string())
            })?;
            let entry = KvIndexEntry {
                prefix_sha: prefix_sha.clone(),
                model_sha256,
                payload_sha256,
                blob_sha256,
                blob_file,
                blob_bytes,
                token_count,
                last_used_seq,
            };
            if entries.insert(prefix_sha, entry).is_some() {
                return Err(MeshBusError::Validation(
                    "duplicate prefix_sha in kv index".to_string(),
                ));
            }
        }
        if total_bytes > max_bytes {
            return Err(MeshBusError::Validation(format!(
                "corrupt kv index exceeds max_bytes ({total_bytes} > {max_bytes})"
            )));
        }
        Ok(Self {
            max_bytes,
            next_seq,
            entries,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPutReceipt {
    pub prefix_sha: String,
    pub model_sha256: String,
    pub payload_sha256: String,
    pub blob_sha256: String,
    pub blob_file: String,
    pub blob_bytes: u64,
    pub evicted_prefixes: Vec<String>,
    pub total_bytes_used: u64,
    pub max_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvBlobRecord {
    pub prefix_sha: String,
    pub model_sha256: String,
    pub token_ids: Vec<u32>,
    pub payload: Vec<u8>,
    pub payload_sha256: String,
    pub blob_sha256: String,
    pub blob_bytes: u64,
}

pub fn compute_prefix_sha(model_sha256: &[u8; 32], token_ids: &[u32]) -> Result<String> {
    if token_ids.len() > MAX_TOKEN_COUNT {
        return Err(MeshBusError::Validation(
            "token_ids exceeds MAX_TOKEN_COUNT".to_string(),
        ));
    }
    let mut buf = Vec::with_capacity(19 + 32 + 4 + token_ids.len() * 4);
    buf.extend_from_slice(b"augur-kv-prefix-v1\0");
    buf.extend_from_slice(model_sha256);
    buf.extend_from_slice(&(token_ids.len() as u32).to_le_bytes());
    for &t in token_ids {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    Ok(encode_hex(&sha256_bytes(&buf)))
}

pub fn encode_kv_blob(model_sha256: &[u8; 32], token_ids: &[u32], payload: &[u8]) -> Result<Vec<u8>> {
    if token_ids.len() > MAX_TOKEN_COUNT {
        return Err(MeshBusError::Validation(
            "token_ids exceeds MAX_TOKEN_COUNT".to_string(),
        ));
    }
    let total_body = KV_HEADER_BYTES
        .checked_add(token_ids.len() * 4)
        .and_then(|n| n.checked_add(payload.len()))
        .ok_or_else(|| MeshBusError::Validation("kv blob size overflow".to_string()))?;
    let total = total_body
        .checked_add(KV_TRAILER_BYTES)
        .ok_or_else(|| MeshBusError::Validation("kv blob size overflow".to_string()))?;
    if total > MAX_BLOB_FILE_BYTES {
        return Err(MeshBusError::Validation(
            "kv blob exceeds MAX_BLOB_FILE_BYTES".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(KV_BLOB_MAGIC);
    out.extend_from_slice(&KV_BLOB_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(model_sha256);
    out.extend_from_slice(&(token_ids.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    for &t in token_ids {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(payload);
    let trailer = sha256_bytes(&out);
    out.extend_from_slice(&trailer);
    Ok(out)
}

pub fn decode_kv_blob(bytes: &[u8]) -> Result<([u8; 32], Vec<u32>, Vec<u8>)> {
    if bytes.len() < KV_HEADER_BYTES + KV_TRAILER_BYTES {
        return Err(MeshBusError::Validation(
            "kv blob truncated below minimum size".to_string(),
        ));
    }
    if &bytes[0..8] != KV_BLOB_MAGIC {
        return Err(MeshBusError::Validation(
            "kv blob invalid magic header".to_string(),
        ));
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != KV_BLOB_VERSION {
        return Err(MeshBusError::Validation(format!(
            "kv blob unsupported version {version}"
        )));
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if flags != 0 {
        return Err(MeshBusError::Validation(
            "kv blob has unsupported nonzero flags".to_string(),
        ));
    }
    let mut model_sha256 = [0u8; 32];
    model_sha256.copy_from_slice(&bytes[16..48]);
    let token_count = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
    if token_count > MAX_TOKEN_COUNT {
        return Err(MeshBusError::Validation(
            "kv blob token_count exceeds limit".to_string(),
        ));
    }
    let kv_len_u64 = u64::from_le_bytes(bytes[52..60].try_into().unwrap());
    let kv_len = usize::try_from(kv_len_u64).map_err(|_| {
        MeshBusError::Validation("kv blob payload length exceeds addressable size".to_string())
    })?;
    let body_len = KV_HEADER_BYTES
        .checked_add(token_count * 4)
        .and_then(|n| n.checked_add(kv_len))
        .ok_or_else(|| MeshBusError::Validation("kv blob length overflow".to_string()))?;
    let expected_total = body_len
        .checked_add(KV_TRAILER_BYTES)
        .ok_or_else(|| MeshBusError::Validation("kv blob length overflow".to_string()))?;
    if bytes.len() != expected_total {
        return Err(MeshBusError::Validation(format!(
            "kv blob length mismatch (got {}, expected {expected_total})",
            bytes.len()
        )));
    }

    let computed_trailer = sha256_bytes(&bytes[..body_len]);
    let stored_trailer = &bytes[body_len..expected_total];
    if !constant_time_eq(&computed_trailer, stored_trailer) {
        return Err(MeshBusError::Validation(
            "kv blob SHA-256 trailer mismatch".to_string(),
        ));
    }

    let mut token_ids = Vec::with_capacity(token_count);
    let mut off = KV_HEADER_BYTES;
    for _ in 0..token_count {
        token_ids.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        off += 4;
    }
    let payload = bytes[off..body_len].to_vec();
    Ok((model_sha256, token_ids, payload))
}

fn index_path(store_dir: &Path) -> PathBuf {
    store_dir.join("index.json")
}

fn blobs_dir(store_dir: &Path) -> PathBuf {
    store_dir.join("blobs")
}

fn validate_blob_file_name(blob_file: &str, expected_prefix: &str) -> Result<()> {
    let Some(rest) = blob_file.strip_prefix(expected_prefix) else {
        return Err(MeshBusError::Validation(
            "blob_file does not match prefix_sha".to_string(),
        ));
    };
    let Some(gen_part) = rest
        .strip_prefix(".g")
        .and_then(|r| r.strip_suffix(".kv.bin"))
    else {
        return Err(MeshBusError::Validation(
            "blob_file must match <prefix_sha>.g<seq>.kv.bin".to_string(),
        ));
    };
    if gen_part.is_empty() || !gen_part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MeshBusError::Validation(
            "blob_file generation tag must be ASCII digits".to_string(),
        ));
    }
    Ok(())
}

fn is_valid_managed_blob_filename(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".kv.bin") else {
        return false;
    };
    if let Some((prefix, gen_part)) = stem.split_once(".g") {
        validate_lower_hex_64(prefix, "blob stem").is_ok()
            && !gen_part.is_empty()
            && gen_part.bytes().all(|b| b.is_ascii_digit())
    } else {
        validate_lower_hex_64(stem, "legacy blob stem").is_ok()
    }
}

fn load_store_index_unlocked(checked_dir: &Path) -> Result<KvStoreIndex> {
    let blobs = blobs_dir(checked_dir);
    validate_path_no_symlinks(&blobs)?;
    let idx_p = index_path(checked_dir);
    let raw = read_regular_nofollow(&idx_p, MAX_JSON_BYTES)?;
    let txt = std::str::from_utf8(&raw)
        .map_err(|_| MeshBusError::Validation("kv index is not valid UTF-8".to_string()))?;
    let val = strict_json_parse(txt)?;
    KvStoreIndex::from_json(&val)
}

pub fn load_store_index(store_dir: &Path) -> Result<KvStoreIndex> {
    let checked = validate_path_no_symlinks(store_dir)?;
    let _lock = acquire_dir_lock_shared_if_exists(&checked, STORE_LOCK_NAME)?;
    load_store_index_unlocked(&checked)
}

fn save_store_index(store_dir: &Path, index: &KvStoreIndex) -> Result<()> {
    let payload = format!("{}\n", index.to_json().to_canonical_json());
    if payload.len() > MAX_JSON_BYTES {
        return Err(MeshBusError::Validation("index size limit".into()));
    }
    write_atomic_0600_nofollow(&index_path(store_dir), payload.as_bytes())
}

fn reconcile_orphan_blobs_unlocked(checked_dir: &Path, index: &KvStoreIndex) -> Result<()> {
    let blobs = blobs_dir(checked_dir);
    let referenced: BTreeSet<&str> = index.entries.values().map(|e| e.blob_file.as_str()).collect();
    let rd = match fs::read_dir(&blobs) {
        Ok(r) => r,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => {
            return Err(MeshBusError::Io(format!(
                "read_dir {} failed: {e}",
                blobs.display()
            )));
        }
    };
    for ent in rd {
        let ent = ent.map_err(|e| MeshBusError::Io(format!("read_dir entry failed: {e}")))?;
        let fname = ent.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        if is_valid_managed_blob_filename(name_str) && !referenced.contains(name_str) {
            let p = ent.path();
            remove_file_nofollow(&p)?;
        }
    }
    Ok(())
}

pub fn init_store(store_dir: &Path, max_bytes: u64) -> Result<KvStoreIndex> {
    enforce_writable("kv init")?;
    if max_bytes == 0 || max_bytes > MAX_BLOB_FILE_BYTES as u64 {
        return Err(MeshBusError::Validation(
            "max_bytes must be within 1..=MAX_BLOB_FILE_BYTES".to_string(),
        ));
    }
    let checked = ensure_dir_secure(store_dir)?;
    ensure_dir_secure(&blobs_dir(&checked))?;
    let _lock = acquire_dir_lock_exclusive(&checked, STORE_LOCK_NAME)?;
    let idx_p = index_path(&checked);
    if fs::symlink_metadata(&idx_p).is_ok() {
        let mut idx = load_store_index_unlocked(&checked)?;
        reconcile_orphan_blobs_unlocked(&checked, &idx)?;
        if idx.total_bytes() > max_bytes {
            return Err(MeshBusError::Validation(
                "existing store usage exceeds requested max_bytes".to_string(),
            ));
        }
        idx.max_bytes = max_bytes;
        save_store_index(&checked, &idx)?;
        return Ok(idx);
    }
    let idx = KvStoreIndex {
        max_bytes,
        next_seq: 1,
        entries: BTreeMap::new(),
    };
    reconcile_orphan_blobs_unlocked(&checked, &idx)?;
    save_store_index(&checked, &idx)?;
    Ok(idx)
}

pub fn put_kv(
    store_dir: &Path,
    max_bytes_override: Option<u64>,
    model_sha256_hex: &str,
    token_ids: &[u32],
    kv_payload: &[u8],
) -> Result<KvPutReceipt> {
    enforce_writable("kv put")?;
    let model_sha = validate_lower_hex_64(model_sha256_hex, "model_sha256")?;
    let checked_dir = ensure_dir_secure(store_dir)?;
    ensure_dir_secure(&blobs_dir(&checked_dir))?;
    let _lock = acquire_dir_lock_exclusive(&checked_dir, STORE_LOCK_NAME)?;

    let mut index = if fs::symlink_metadata(index_path(&checked_dir)).is_ok() {
        let mut idx = load_store_index_unlocked(&checked_dir)?;
        if let Some(mb) = max_bytes_override {
            if mb == 0 || mb > MAX_BLOB_FILE_BYTES as u64 {
                return Err(MeshBusError::Validation(
                    "max_bytes override out of range".to_string(),
                ));
            }
            idx.max_bytes = mb;
        }
        reconcile_orphan_blobs_unlocked(&checked_dir, &idx)?;
        idx
    } else {
        let mb = max_bytes_override.ok_or_else(|| {
            MeshBusError::Validation(
                "kv store not initialized and --max-bytes not provided".to_string(),
            )
        })?;
        if mb == 0 || mb > MAX_BLOB_FILE_BYTES as u64 {
            return Err(MeshBusError::Validation(
                "max_bytes must be within 1..=MAX_BLOB_FILE_BYTES".to_string(),
            ));
        }
        let empty = KvStoreIndex {
            max_bytes: mb,
            next_seq: 1,
            entries: BTreeMap::new(),
        };
        reconcile_orphan_blobs_unlocked(&checked_dir, &empty)?;
        empty
    };

    let blob = encode_kv_blob(&model_sha, token_ids, kv_payload)?;
    let blob_len = blob.len() as u64;
    if blob_len > index.max_bytes {
        return Err(MeshBusError::Validation(format!(
            "single kv blob ({blob_len} bytes) exceeds store max_bytes ({})",
            index.max_bytes
        )));
    }

    let prefix_sha = compute_prefix_sha(&model_sha, token_ids)?;
    let payload_sha256 = encode_hex(&sha256_bytes(kv_payload));
    let blob_sha256 = encode_hex(&sha256_bytes(&blob));

    // Preserve any superseded generation filename so it stays intact until index.json commits.
    let mut stale_blob_files: Vec<String> = Vec::new();
    if let Some(prev_ent) = index.entries.remove(&prefix_sha) {
        stale_blob_files.push(prev_ent.blob_file);
    }

    let mut evicted_prefixes = Vec::new();
    while index.total_bytes().saturating_add(blob_len) > index.max_bytes {
        let victim_key = index
            .entries
            .values()
            .min_by_key(|e| (e.last_used_seq, e.prefix_sha.clone()))
            .map(|e| e.prefix_sha.clone())
            .ok_or_else(|| {
                MeshBusError::Validation("unable to fit blob within store budget".to_string())
            })?;
        if let Some(vent) = index.entries.remove(&victim_key) {
            stale_blob_files.push(vent.blob_file);
        }
        evicted_prefixes.push(victim_key);
    }

    let seq = index.next_seq;
    index.next_seq = index
        .next_seq
        .checked_add(1)
        .ok_or_else(|| MeshBusError::Validation("kv index sequence overflow".to_string()))?;

    let blob_file = format!("{prefix_sha}.g{seq}.kv.bin");
    index.entries.insert(
        prefix_sha.clone(),
        KvIndexEntry {
            prefix_sha: prefix_sha.clone(),
            model_sha256: model_sha256_hex.to_string(),
            payload_sha256: payload_sha256.clone(),
            blob_sha256: blob_sha256.clone(),
            blob_file: blob_file.clone(),
            blob_bytes: blob_len,
            token_count: token_ids.len() as u64,
            last_used_seq: seq,
        },
    );

    let target_blob = blobs_dir(&checked_dir).join(&blob_file);

    // Commit phase 1: write new unique generation file (previous generation & victims untouched).
    write_atomic_0600_nofollow(&target_blob, &blob)?;

    // Commit phase 2: atomically publish index.json; unlink uncommitted new generation on failure.
    if let Err(err) = save_store_index(&checked_dir, &index) {
        let _ = remove_file_nofollow(&target_blob);
        return Err(err);
    }

    // Commit phase 3: only unlink evicted victim blobs after index.json has succeeded.
    for old_file in &stale_blob_files {
        if old_file != &blob_file {
            remove_file_nofollow(&blobs_dir(&checked_dir).join(old_file))?;
        }
    }

    Ok(KvPutReceipt {
        prefix_sha,
        model_sha256: model_sha256_hex.to_string(),
        payload_sha256,
        blob_sha256,
        blob_file,
        blob_bytes: blob_len,
        evicted_prefixes,
        total_bytes_used: index.total_bytes(),
        max_bytes: index.max_bytes,
    })
}

pub fn verify_and_read_kv(
    store_dir: &Path,
    prefix_sha: &str,
    expected_model_sha256_hex: &str,
    expected_token_ids: &[u32],
    touch_lru: bool,
) -> Result<KvBlobRecord> {
    if touch_lru {
        enforce_writable("kv LRU update")?;
    }
    validate_lower_hex_64(prefix_sha, "prefix_sha")?;
    let expected_model = validate_lower_hex_64(expected_model_sha256_hex, "model_sha256")?;
    let checked_dir = validate_path_no_symlinks(store_dir)?;

    let _write_lock = if touch_lru {
        Some(acquire_dir_lock_exclusive(&checked_dir, STORE_LOCK_NAME)?)
    } else {
        None
    };
    let _read_lock = if !touch_lru {
        acquire_dir_lock_shared_if_exists(&checked_dir, STORE_LOCK_NAME)?
    } else {
        None
    };

    let mut index = load_store_index_unlocked(&checked_dir)?;

    let entry = index
        .entries
        .get(prefix_sha)
        .cloned()
        .ok_or_else(|| MeshBusError::Validation(format!("kv prefix not found: {prefix_sha}")))?;

    if entry.model_sha256 != expected_model_sha256_hex {
        return Err(MeshBusError::Validation(format!(
            "kv index model_sha256 mismatch for {prefix_sha}"
        )));
    }
    if entry.token_count != expected_token_ids.len() as u64 {
        return Err(MeshBusError::Validation(format!(
            "kv index token_count mismatch for {prefix_sha}"
        )));
    }

    let bpath = blobs_dir(&checked_dir).join(&entry.blob_file);
    let max_read = usize::try_from(index.max_bytes.min(MAX_BLOB_FILE_BYTES as u64))
        .unwrap_or(MAX_BLOB_FILE_BYTES);
    let raw = read_regular_nofollow(&bpath, max_read)?;
    if raw.len() as u64 != entry.blob_bytes {
        return Err(MeshBusError::Validation(format!(
            "kv blob size mismatch against index for {prefix_sha}"
        )));
    }
    let actual_blob_sha = encode_hex(&sha256_bytes(&raw));
    if !constant_time_eq(actual_blob_sha.as_bytes(), entry.blob_sha256.as_bytes()) {
        return Err(MeshBusError::Validation(format!(
            "kv blob digest mismatch against index for {prefix_sha}"
        )));
    }

    let (blob_model_sha, blob_tokens, payload) = decode_kv_blob(&raw)?;
    if !constant_time_eq(&blob_model_sha, &expected_model) {
        return Err(MeshBusError::Validation(
            "kv blob model_sha256 mismatch".to_string(),
        ));
    }
    if blob_tokens != expected_token_ids {
        return Err(MeshBusError::Validation(
            "kv blob token_ids mismatch".to_string(),
        ));
    }
    let recomputed_prefix = compute_prefix_sha(&blob_model_sha, &blob_tokens)?;
    if !constant_time_eq(recomputed_prefix.as_bytes(), prefix_sha.as_bytes()) {
        return Err(MeshBusError::Validation(
            "kv blob prefix_sha binding mismatch".to_string(),
        ));
    }
    let payload_sha256 = encode_hex(&sha256_bytes(&payload));
    if !constant_time_eq(payload_sha256.as_bytes(), entry.payload_sha256.as_bytes()) {
        return Err(MeshBusError::Validation(
            "kv payload_sha256 mismatch against index".to_string(),
        ));
    }

    if touch_lru {
        let seq = index.next_seq;
        index.next_seq = index.next_seq.checked_add(1).ok_or_else(|| {
            MeshBusError::Validation("kv index sequence overflow".to_string())
        })?;
        if let Some(ent) = index.entries.get_mut(prefix_sha) {
            ent.last_used_seq = seq;
        }
        save_store_index(&checked_dir, &index)?;
    }

    Ok(KvBlobRecord {
        prefix_sha: prefix_sha.to_string(),
        model_sha256: expected_model_sha256_hex.to_string(),
        token_ids: blob_tokens,
        payload,
        payload_sha256,
        blob_sha256: actual_blob_sha,
        blob_bytes: raw.len() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_blob_header_and_trailer_validation() {
        let model = [0x11u8; 32];
        let mut blob = encode_kv_blob(&model, &[1, 2, 3], b"payload").unwrap();
        assert!(decode_kv_blob(&blob).is_ok());

        // Bad magic
        let mut bad_magic = blob.clone();
        bad_magic[0] = b'X';
        assert_eq!(decode_kv_blob(&bad_magic).unwrap_err().exit_code(), 65);

        // Unsupported version
        let mut bad_ver = blob.clone();
        bad_ver[8] = 2;
        assert_eq!(decode_kv_blob(&bad_ver).unwrap_err().exit_code(), 65);

        // Nonzero flags
        let mut bad_flags = blob.clone();
        bad_flags[12] = 1;
        assert_eq!(decode_kv_blob(&bad_flags).unwrap_err().exit_code(), 65);

        // Trailing garbage
        blob.push(0);
        assert_eq!(decode_kv_blob(&blob).unwrap_err().exit_code(), 65);
    }
}
