// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.
//! Compile-once content-addressed Memory/Library KV-Page store (.kv.bin + manifest).

use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};

use crate::security::{
    acquire_flock_exclusive, atomic_write_0600_nofollow, enforce_readonly_gate,
    ensure_dir_0700_nofollow, open_regular_nofollow_ro, validate_path_nofollow, MemCodecError,
    Result,
};
use crate::sha256::sha256_hex;

const KV_MAGIC: &[u8; 8] = b"AUGKVPG1";
const KV_BLOB_HEADER_LEN: usize = 8 + 8 + 16;
const KV_BLOB_TRAILER_LEN: usize = 64;
const MAX_MODEL_FINGERPRINT_LEN: usize = 1024;
const MAX_MANIFEST_BYTES: usize = 64 * 1024;
const MAX_BLOB_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPageSpec {
    pub content_sha256: String,
    pub model_fingerprint: String,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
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
    pub cache_hit: bool,
}

#[derive(Debug)]
pub struct KvPageStore {
    root_dir: PathBuf,
    lock_path: PathBuf,
}

impl KvPageStore {
    pub fn open_existing(root_dir: impl AsRef<Path>) -> Result<Self> {
        let root = root_dir.as_ref().to_path_buf();
        validate_path_nofollow(&root)?;
        let lock_path = root.join(".kvstore.lock");
        Ok(Self {
            root_dir: root,
            lock_path,
        })
    }

    pub fn open_or_create(root_dir: impl AsRef<Path>) -> Result<Self> {
        let root = root_dir.as_ref().to_path_buf();
        ensure_dir_0700_nofollow(&root)?;
        let lock_path = root.join(".kvstore.lock");
        Ok(Self {
            root_dir: root,
            lock_path,
        })
    }

    pub fn page_key(content_sha256: &str, model_fingerprint: &str) -> String {
        let composite = format!("{content_sha256}:{model_fingerprint}");
        sha256_hex(composite.as_bytes())
    }

    fn manifest_path(&self, page_key: &str) -> PathBuf {
        self.root_dir.join(format!("{page_key}.manifest"))
    }

    fn blob_path(&self, page_key: &str) -> PathBuf {
        self.root_dir.join(format!("{page_key}.kv.bin"))
    }

    pub fn get_if_valid(&self, spec: &KvPageSpec) -> Result<Option<CompiledKvPage>> {
        validate_spec(spec)?;
        let key = Self::page_key(&spec.content_sha256, &spec.model_fingerprint);
        let m_path = self.manifest_path(&key);
        let b_path = self.blob_path(&key);

        let m_exists = check_entry_or_not_found(&m_path)?;
        let b_exists = check_entry_or_not_found(&b_path)?;

        if !m_exists {
            return Ok(None);
        }
        if !b_exists {
            return Err(MemCodecError::policy(
                "missing_kv_blob",
                format!("manifest exists without kv blob for {key}"),
            ));
        }
        let m_bytes = open_regular_nofollow_ro(&m_path, MAX_MANIFEST_BYTES)?;
        let manifest = parse_manifest(&m_bytes)?;
        if manifest.page_key != key
            || manifest.content_sha256 != spec.content_sha256
            || manifest.model_fingerprint != spec.model_fingerprint
            || manifest.num_layers != spec.num_layers
            || manifest.num_kv_heads != spec.num_kv_heads
            || manifest.head_dim != spec.head_dim
            || manifest.seq_len != spec.seq_len
        {
            return Err(MemCodecError::policy(
                "manifest_mismatch",
                format!("kv manifest metadata mismatch for {key}"),
            ));
        }

        let b_bytes = open_regular_nofollow_ro(&b_path, MAX_BLOB_BYTES)?;
        let actual_blob_sha = sha256_hex(&b_bytes);
        if actual_blob_sha != manifest.blob_sha256 {
            return Err(MemCodecError::policy(
                "blob_digest_mismatch",
                format!("kv blob digest mismatch for {key}"),
            ));
        }
        let (blob_gen, k_values, v_values) = decode_kv_blob(&b_bytes, spec)?;
        if blob_gen != manifest.generation {
            return Err(MemCodecError::policy(
                "generation_mismatch",
                format!(
                    "kv blob generation {} != manifest generation {}",
                    blob_gen, manifest.generation
                ),
            ));
        }

        Ok(Some(CompiledKvPage {
            manifest,
            k_values,
            v_values,
            cache_hit: true,
        }))
    }

    pub fn get_or_compile<F>(&self, spec: &KvPageSpec, compile_fn: F) -> Result<CompiledKvPage>
    where
        F: FnOnce(&KvPageSpec) -> Result<(Vec<f32>, Vec<f32>)>,
    {
        validate_spec(spec)?;
        if let Some(hit) = self.get_if_valid(spec)? {
            return Ok(hit);
        }

        enforce_readonly_gate()?;
        let _guard = acquire_flock_exclusive(&self.lock_path)?;

        // Re-check under exclusive flock to guarantee compile-once across concurrent writers
        if let Some(hit) = self.get_if_valid(spec)? {
            return Ok(hit);
        }

        let expected_elems = expected_tensor_len(spec)?;
        let (k_values, v_values) = compile_fn(spec)?;
        if k_values.len() != expected_elems || v_values.len() != expected_elems {
            return Err(MemCodecError::policy(
                "compiled_shape_mismatch",
                format!(
                    "expected {expected_elems} elements per K/V tensor, got k={} v={}",
                    k_values.len(),
                    v_values.len()
                ),
            ));
        }
        if k_values.iter().any(|x| !x.is_finite()) || v_values.iter().any(|x| !x.is_finite()) {
            return Err(MemCodecError::policy(
                "non_finite_kv_value",
                "compiled K/V tensors must contain only finite f32 values",
            ));
        }

        let key = Self::page_key(&spec.content_sha256, &spec.model_fingerprint);
        let generation = 1_u64;
        let blob_bytes = encode_kv_blob(generation, spec, &k_values, &v_values);
        let blob_sha256 = sha256_hex(&blob_bytes);

        let manifest = KvPageManifest {
            page_key: key.clone(),
            content_sha256: spec.content_sha256.clone(),
            model_fingerprint: spec.model_fingerprint.clone(),
            num_layers: spec.num_layers,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            seq_len: spec.seq_len,
            generation,
            blob_sha256,
        };
        let manifest_bytes = serialize_manifest(&manifest);
        if manifest_bytes.len() > MAX_MANIFEST_BYTES || blob_bytes.len() > MAX_BLOB_BYTES {
            return Err(MemCodecError::policy(
                "file_too_large",
                "serialized manifest or blob exceeds size cap",
            ));
        }

        atomic_write_0600_nofollow(&self.blob_path(&key), &blob_bytes)?;
        atomic_write_0600_nofollow(&self.manifest_path(&key), &manifest_bytes)?;

        Ok(CompiledKvPage {
            manifest,
            k_values,
            v_values,
            cache_hit: false,
        })
    }

    pub fn gc_orphans(&self) -> Result<usize> {
        enforce_readonly_gate()?;
        validate_path_nofollow(&self.root_dir)?;
        let _guard = acquire_flock_exclusive(&self.lock_path)?;

        let mut live_blobs = BTreeSet::new();
        let entries = fs::read_dir(&self.root_dir)
            .map_err(|e| MemCodecError::io("readdir_failed", e.to_string()))?;

        let mut names = Vec::new();
        for ent in entries {
            let ent = ent.map_err(|e| MemCodecError::io("readdir_entry_failed", e.to_string()))?;
            let path = ent.path();
            let meta = fs::symlink_metadata(&path)
                .map_err(|e| MemCodecError::io("stat_failed", e.to_string()))?;
            if meta.file_type().is_symlink() {
                return Err(MemCodecError::policy(
                    "symlink_rejected",
                    format!("symlink inside kv store: {}", path.display()),
                ));
            }
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                names.push(name.to_string());
            }
        }
        names.sort();

        // Fail closed on ANY unreadable, corrupt, or semantically inconsistent manifest before deleting anything
        for name in &names {
            if let Some(key) = name.strip_suffix(".manifest") {
                if !is_hex_64(key) {
                    return Err(MemCodecError::policy(
                        "corrupt_manifest",
                        format!("invalid manifest filename key {name}"),
                    ));
                }
                let m_path = self.root_dir.join(name);
                let bytes = open_regular_nofollow_ro(&m_path, MAX_MANIFEST_BYTES)?;
                let m = parse_manifest(&bytes)?;
                if m.page_key != key {
                    return Err(MemCodecError::policy(
                        "corrupt_manifest",
                        format!("manifest key mismatch in {name}"),
                    ));
                }
                let spec = KvPageSpec {
                    content_sha256: m.content_sha256.clone(),
                    model_fingerprint: m.model_fingerprint.clone(),
                    num_layers: m.num_layers,
                    num_kv_heads: m.num_kv_heads,
                    head_dim: m.head_dim,
                    seq_len: m.seq_len,
                };
                validate_spec(&spec)?;
                if Self::page_key(&spec.content_sha256, &spec.model_fingerprint) != m.page_key {
                    return Err(MemCodecError::policy(
                        "manifest_mismatch",
                        format!("manifest derived key mismatch in {name}"),
                    ));
                }
                let b_path = self.blob_path(key);
                if !check_entry_or_not_found(&b_path)? {
                    return Err(MemCodecError::policy(
                        "missing_kv_blob",
                        format!("manifest {name} missing referenced kv blob"),
                    ));
                }
                let b_bytes = open_regular_nofollow_ro(&b_path, MAX_BLOB_BYTES)?;
                if sha256_hex(&b_bytes) != m.blob_sha256 {
                    return Err(MemCodecError::policy(
                        "blob_digest_mismatch",
                        format!("manifest {name} blob_sha256 mismatch"),
                    ));
                }
                let (blob_gen, _, _) = decode_kv_blob(&b_bytes, &spec)?;
                if blob_gen != m.generation {
                    return Err(MemCodecError::policy(
                        "generation_mismatch",
                        format!("manifest {name} generation mismatch"),
                    ));
                }
                live_blobs.insert(format!("{key}.kv.bin"));
            }
        }

        let mut sweep_targets = Vec::new();
        for name in &names {
            if (is_owned_blob_name(name) && !live_blobs.contains(name)) || is_owned_temp_name(name)
            {
                sweep_targets.push(self.root_dir.join(name));
            }
        }

        for p in &sweep_targets {
            fs::remove_file(p).map_err(|e| MemCodecError::io("gc_unlink_failed", e.to_string()))?;
        }
        Ok(sweep_targets.len())
    }
}

fn check_entry_or_not_found(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(MemCodecError::policy(
                    "symlink_rejected",
                    format!("symlink rejected at {}", path.display()),
                ));
            }
            if !meta.is_file() {
                return Err(MemCodecError::policy(
                    "non_regular_file",
                    format!("expected regular file at {}", path.display()),
                ));
            }
            if meta.nlink() != 1 {
                return Err(MemCodecError::policy(
                    "hardlink_rejected",
                    format!("nlink={} != 1 on {}", meta.nlink(), path.display()),
                ));
            }
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(MemCodecError::io("stat_failed", e.to_string())),
    }
}

fn is_hex_64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_owned_blob_name(name: &str) -> bool {
    name.strip_suffix(".kv.bin").is_some_and(is_hex_64)
}

fn is_owned_temp_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('.') else {
        return false;
    };
    let Some((base, suffix)) = rest.split_once(".tmp.") else {
        return false;
    };
    let (pid_s, seq_s) = match suffix.split_once('.') {
        Some(pair) => pair,
        None => return false,
    };
    if pid_s.is_empty()
        || seq_s.is_empty()
        || !pid_s.bytes().all(|b| b.is_ascii_digit())
        || !seq_s.bytes().all(|b| b.is_ascii_digit())
    {
        return false;
    }
    let key_part = base
        .strip_suffix(".kv.bin")
        .or_else(|| base.strip_suffix(".manifest"));
    key_part.is_some_and(is_hex_64)
}

fn validate_spec(spec: &KvPageSpec) -> Result<()> {
    if !is_hex_64(&spec.content_sha256) {
        return Err(MemCodecError::policy(
            "invalid_content_sha256",
            "content_sha256 must be 64 lowercase hex chars",
        ));
    }
    if spec.model_fingerprint.trim().is_empty()
        || spec.model_fingerprint.bytes().any(|b| b < 32 || b == 127)
        || spec.model_fingerprint.len() > MAX_MODEL_FINGERPRINT_LEN
    {
        return Err(MemCodecError::policy(
            "invalid_model_fingerprint",
            format!("model_fingerprint must be 1..={MAX_MODEL_FINGERPRINT_LEN} control-free bytes"),
        ));
    }
    if spec.num_layers == 0 || spec.num_kv_heads == 0 || spec.head_dim == 0 || spec.seq_len == 0 {
        return Err(MemCodecError::policy(
            "invalid_kv_dimensions",
            "kv dimensions must all be > 0",
        ));
    }
    let elems = expected_tensor_len(spec)?;
    let blob_bytes = KV_BLOB_HEADER_LEN
        .checked_add(
            elems
                .checked_mul(8)
                .ok_or_else(|| MemCodecError::policy("kv_size_overflow", "blob size overflow"))?,
        )
        .and_then(|v| v.checked_add(KV_BLOB_TRAILER_LEN))
        .ok_or_else(|| MemCodecError::policy("kv_size_overflow", "blob size overflow"))?;
    if blob_bytes > MAX_BLOB_BYTES {
        return Err(MemCodecError::policy(
            "blob_too_large",
            format!("serialized blob size {blob_bytes} exceeds MAX_BLOB_BYTES={MAX_BLOB_BYTES}"),
        ));
    }
    Ok(())
}

fn expected_tensor_len(spec: &KvPageSpec) -> Result<usize> {
    let total = (spec.num_layers as usize)
        .checked_mul(spec.seq_len as usize)
        .and_then(|v| v.checked_mul(spec.num_kv_heads as usize))
        .and_then(|v| v.checked_mul(spec.head_dim as usize))
        .ok_or_else(|| MemCodecError::policy("kv_size_overflow", "kv tensor size overflow"))?;
    Ok(total)
}

fn encode_kv_blob(generation: u64, spec: &KvPageSpec, k: &[f32], v: &[f32]) -> Vec<u8> {
    let payload_bytes = (k.len() + v.len()) * 4;
    let mut out = Vec::with_capacity(KV_BLOB_HEADER_LEN + payload_bytes + KV_BLOB_TRAILER_LEN);
    out.extend_from_slice(KV_MAGIC);
    out.extend_from_slice(&generation.to_le_bytes());
    out.extend_from_slice(&spec.num_layers.to_le_bytes());
    out.extend_from_slice(&spec.num_kv_heads.to_le_bytes());
    out.extend_from_slice(&spec.head_dim.to_le_bytes());
    out.extend_from_slice(&spec.seq_len.to_le_bytes());
    for &x in k {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    let inner_sha = sha256_hex(&out);
    out.extend_from_slice(inner_sha.as_bytes());
    out
}

fn decode_kv_blob(bytes: &[u8], spec: &KvPageSpec) -> Result<(u64, Vec<f32>, Vec<f32>)> {
    let expected_elems = expected_tensor_len(spec)?;
    let expected_len = KV_BLOB_HEADER_LEN + expected_elems * 8 + KV_BLOB_TRAILER_LEN;
    if bytes.len() != expected_len {
        return Err(MemCodecError::policy(
            "corrupt_kv_blob",
            format!("expected {expected_len} bytes, got {}", bytes.len()),
        ));
    }
    if &bytes[0..8] != KV_MAGIC {
        return Err(MemCodecError::policy(
            "bad_kv_magic",
            "invalid kv blob magic",
        ));
    }
    let body_end = bytes.len() - KV_BLOB_TRAILER_LEN;
    let expected_inner = sha256_hex(&bytes[..body_end]);
    if bytes[body_end..] != *expected_inner.as_bytes() {
        return Err(MemCodecError::policy(
            "corrupt_kv_checksum",
            "kv blob trailing checksum mismatch",
        ));
    }
    let generation = u64::from_le_bytes(bytes[8..16].try_into().unwrap_or([0; 8]));
    let nl = u32::from_le_bytes(bytes[16..20].try_into().unwrap_or([0; 4]));
    let nkh = u32::from_le_bytes(bytes[20..24].try_into().unwrap_or([0; 4]));
    let hd = u32::from_le_bytes(bytes[24..28].try_into().unwrap_or([0; 4]));
    let sl = u32::from_le_bytes(bytes[28..32].try_into().unwrap_or([0; 4]));
    if nl != spec.num_layers
        || nkh != spec.num_kv_heads
        || hd != spec.head_dim
        || sl != spec.seq_len
    {
        return Err(MemCodecError::policy(
            "kv_header_mismatch",
            "kv blob header dimensions mismatch",
        ));
    }

    let mut k = Vec::with_capacity(expected_elems);
    let mut v = Vec::with_capacity(expected_elems);
    let mut off = KV_BLOB_HEADER_LEN;
    for _ in 0..expected_elems {
        let val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap_or([0; 4]));
        if !val.is_finite() {
            return Err(MemCodecError::policy(
                "non_finite_kv_value",
                "non-finite f32 in kv blob",
            ));
        }
        k.push(val);
        off += 4;
    }
    for _ in 0..expected_elems {
        let val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap_or([0; 4]));
        if !val.is_finite() {
            return Err(MemCodecError::policy(
                "non_finite_kv_value",
                "non-finite f32 in kv blob",
            ));
        }
        v.push(val);
        off += 4;
    }
    Ok((generation, k, v))
}

fn serialize_manifest(m: &KvPageManifest) -> Vec<u8> {
    format!(
        "schema=augur.memcodec.kvpage/1\npage_key={}\ncontent_sha256={}\nmodel_fingerprint={}\nnum_layers={}\nnum_kv_heads={}\nhead_dim={}\nseq_len={}\ngeneration={}\nblob_sha256={}\n",
        m.page_key,
        m.content_sha256,
        m.model_fingerprint,
        m.num_layers,
        m.num_kv_heads,
        m.head_dim,
        m.seq_len,
        m.generation,
        m.blob_sha256
    )
    .into_bytes()
}

fn parse_manifest(bytes: &[u8]) -> Result<KvPageManifest> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| MemCodecError::policy("corrupt_manifest", "manifest not UTF-8"))?;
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
    let mut map = std::collections::BTreeMap::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let (k, v) = line
            .split_once('=')
            .ok_or_else(|| MemCodecError::policy("corrupt_manifest", "malformed manifest line"))?;
        if !ALLOWED_KEYS.contains(&k) {
            return Err(MemCodecError::policy(
                "unknown_manifest_key",
                format!("unknown manifest key {k}"),
            ));
        }
        if map.insert(k, v).is_some() {
            return Err(MemCodecError::policy(
                "duplicate_manifest_key",
                format!("duplicate manifest key {k}"),
            ));
        }
    }
    if map.get("schema").copied() != Some("augur.memcodec.kvpage/1") {
        return Err(MemCodecError::policy(
            "bad_manifest_schema",
            "unexpected manifest schema",
        ));
    }
    let parse_u32 = |k: &str| -> Result<u32> {
        map.get(k)
            .and_then(|v| v.parse::<u32>().ok())
            .ok_or_else(|| MemCodecError::policy("corrupt_manifest", format!("missing/bad {k}")))
    };
    let parse_u64 = |k: &str| -> Result<u64> {
        map.get(k)
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| MemCodecError::policy("corrupt_manifest", format!("missing/bad {k}")))
    };
    let get_str = |k: &str| -> Result<String> {
        map.get(k)
            .filter(|v| !v.is_empty())
            .map(|v| (*v).to_string())
            .ok_or_else(|| MemCodecError::policy("corrupt_manifest", format!("missing/bad {k}")))
    };
    let page_key = get_str("page_key")?;
    let content_sha256 = get_str("content_sha256")?;
    let blob_sha256 = get_str("blob_sha256")?;
    if !is_hex_64(&page_key) || !is_hex_64(&content_sha256) || !is_hex_64(&blob_sha256) {
        return Err(MemCodecError::policy(
            "corrupt_manifest",
            "manifest hex digest fields must be 64 lowercase hex chars",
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
