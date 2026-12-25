// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Live Spine Wire-up:
//! - Fail-closed Pass 1B graduated bundle verification matching `real_gpu_imprinter.py`:
//!   `releases/current_run.json == RELEASED`, `SHA256SUMS` + zero unpinned files,
//!   10-prompt embedded graduation gate + `graduation_report.json` parity,
//!   SafeTensors headers (`lm_head`/`embed_tokens` + `model.norm`), `liquid_blocks.{jsonl,bin}`
//!   row count & canonical SHA-256 + Track C/Track A offsets, and `liquid_base_groups`.
//! - Real backend execution (`local-gemma4` HTTP/1.1 client; fail-closed `-32069` when
//!   local autoregressive generation runtime is unavailable, zero prompt echoes).
//! - Cursor-accurate `bus-tap` distillation + real-load shadow-gated `augur_sleep_rsi` cycle.

use crate::bridge::{
    build_identity_correction_prompt_with_dynamic_cap, compile_kv_static_system_prefix_partitioned,
    detect_output_identity_or_ip_leak, extract_recalled_snippets_from_prompt,
    format_cascade, is_kv_static_identity_record, natural_reply,
    sanitize_public_memory_snippet, synthesize_grounded_augur_reply, BuiltPrompt,
    CascadePromptBuildResult, PromptBuildInput, StreamingIpGuard, AUGUR_GROUNDED_IDENTITY_FACT,
};
use crate::memory_cascade::{
    load_docset_records_readonly, resolve_supersession, run_memory_cascade, tokenize_terms,
    CascadeConfig, MemoryRecord,
};
use crate::bus_tap::{
    distill_board_to_corpus_dir, tap_bus_jsonl_readonly_with_cursor,
};
use crate::infer::{
    dequantize_base_groups_matrix, parse_base_groups_manifest_row, BaseGroupBlockSpec,
    VerifiedMmap,
};
use crate::security::{
    assert_isolated_store_path, atomic_write_0600, ensure_isolated_dir, is_readonly_gated,
    now_unix_s, read_regular_nofollow, redact_secrets, require_writable_gate, strict_json_parse,
    validate_endpoint_ssrf_safe, validate_model_identifier_policy_safe, JsonValue, Sha256,
    SovereignFileLock, O_NOFOLLOW_FLAG,
};
use crate::{MonolithError, Result, RECALL_K};
use augur_moe_mmap::gguf::GgufModelFile;
use augur_moe_mmap::multi_moe::MoeModelFamily;
use augur_moe_mmap::posix_mmap::sha256_file_streaming;
use augur_moe_mmap::DeviceRamProfile;
use augur_sleep_rsi::consolidator::{ConsolidationStatus, EpisodeInput, NightlyLiquidLoraConsolidator};
use augur_sleep_rsi::rsi_ratchet::{CategoryResult, RatchetDecision, RsiBenchmarkRatchet};
use augur_sleep_rsi::security::{assert_plane1_bridge_dir, current_loadavg1};
use augur_sleep_rsi::DEFAULT_NAMESPACE_CAP;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

pub const ENV_SPINE_BUNDLE_DIR: &str = "AUGUR_SPINE_BUNDLE_DIR";
pub const ENV_MOE_GGUF_PATH: &str = "AUGUR_MOE_GGUF_PATH";
pub const ENV_MOE_GGUF_SHA256: &str = "AUGUR_MOE_GGUF_SHA256";
pub const ENV_STARTUP_LLM_URL: &str = "AUGUR_STARTUP_LLM_URL";
pub const ENV_INFERENCE_SOCKET: &str = "AUGUR_INFERENCE_SOCKET";
pub const ENV_STARTUP_LLM_MODEL: &str = "AUGUR_STARTUP_LLM_MODEL";
pub const ENV_MONOLITH_TIMEOUT_MS: &str = "AUGUR_MONOLITH_TIMEOUT_MS";
pub const ENV_DOCSET_PATH: &str = "AUGUR_DOCSET_PATH";
pub const ENV_STATE_DIR: &str = "AUGUR_STATE_DIR";
pub const ENV_STARTUP_TEMPERATURE: &str = "AUGUR_STARTUP_TEMPERATURE";
pub const ENV_STARTUP_TOP_P: &str = "AUGUR_STARTUP_TOP_P";
pub const ENV_DYNAMIC_CONTEXT_CHARS: &str = "AUGUR_DYNAMIC_CONTEXT_CHARS";
pub const ENV_STARTUP_MAX_TOKENS: &str = "AUGUR_STARTUP_MAX_TOKENS";
pub const DEFAULT_STARTUP_TEMPERATURE: f64 = 0.7;
pub const DEFAULT_STARTUP_TOP_P: f64 = 0.9;
pub const DEFAULT_DYNAMIC_CONTEXT_CHARS: usize = 480;
pub const MIN_DYNAMIC_CONTEXT_CHARS: usize = 64;
pub const MAX_DYNAMIC_CONTEXT_CHARS: usize = 4096;
pub const DEFAULT_STARTUP_MAX_TOKENS: usize = 2048;
pub const MIN_STARTUP_MAX_TOKENS: usize = 16;
pub const MAX_STARTUP_MAX_TOKENS: usize = 4096;
pub const MAX_INFERENCE_SOCKET_LINE_BYTES: usize = 1024 * 1024;
pub const MAX_UNIX_SOCKET_PATH_BYTES: usize = 107;
pub const HEAVY_QUERY_CHARS_THRESHOLD: usize = 240;

const REQUIRED_CORE_FILES: &[&str] = &[
    "checkpoint.json",
    "graduation_report.json",
    "liquid_blocks.bin",
    "liquid_blocks.jsonl",
    "spine_weights.safetensors",
    "tokenizer.json",
];

const REQUIRED_BASE_GROUP_FILES: &[&str] = &[
    "liquid_base_groups.bin",
    "liquid_base_groups.jsonl",
];

pub struct VerifiedSpineBundle {
    pub bundle_dir: PathBuf,
    pub run_id: String,
    pub source_model: String,
    pub mode: String,
    pub block_count: usize,
    pub sums_sha256: String,
    pub base_group_blocks: Vec<BaseGroupBlockSpec>,
    pub liquid_block_rows: usize,
    pub mmap: Option<VerifiedMmap>,
}

impl std::fmt::Debug for VerifiedSpineBundle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifiedSpineBundle")
            .field("run_id", &self.run_id)
            .field("block_count", &self.block_count)
            .field("sums_sha256", &self.sums_sha256)
            .finish()
    }
}

impl VerifiedSpineBundle {
    /// Hint the OS page cache cleanly for leading spine pages prior to turn inference.
    pub fn warm_head_pages(&self) {
        if let Some(ref m) = self.mmap {
            let warm = m.page_size.min(m.as_slice().len());
            if warm > 0 {
                let _ = m.prefetch_range(0, warm);
            }
        }
    }

    pub fn summary_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("spine_verified".to_string(), JsonValue::Bool(true));
        obj.insert("run_id".to_string(), JsonValue::Str(self.run_id.clone()));
        obj.insert(
            "source_model".to_string(),
            JsonValue::Str(self.source_model.clone()),
        );
        obj.insert("mode".to_string(), JsonValue::Str(self.mode.clone()));
        obj.insert(
            "block_count".to_string(),
            JsonValue::Int(self.block_count as i64),
        );
        obj.insert(
            "base_group_blocks".to_string(),
            JsonValue::Int(self.base_group_blocks.len() as i64),
        );
        obj.insert(
            "liquid_block_rows".to_string(),
            JsonValue::Int(self.liquid_block_rows as i64),
        );
        obj.insert(
            "sums_sha256".to_string(),
            JsonValue::Str(self.sums_sha256.clone()),
        );
        JsonValue::Object(obj)
    }
}

/// Resolve Pass 1B spine directory from CLI flag or `AUGUR_SPINE_BUNDLE_DIR`.
/// Fails closed (`rc=65`) when unconfigured rather than loading unverified weights.
pub fn resolve_configured_spine_dir(cli_opt: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = cli_opt {
        if p.as_os_str().is_empty() {
            return Err(MonolithError::isolation_blocked("empty --spine-dir refused"));
        }
        return assert_isolated_store_path(p);
    }
    match std::env::var(ENV_SPINE_BUNDLE_DIR) {
        Ok(val) if !val.trim().is_empty() => assert_isolated_store_path(Path::new(val.trim())),
        _ => Err(MonolithError::isolation_blocked(format!(
            "Pass 1B spine bundle unconfigured: pass --spine-dir or set {ENV_SPINE_BUNDLE_DIR}"
        ))),
    }
}

fn validate_bundle_relpath(raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\\') || trimmed.contains('\0') {
        return Err(MonolithError::isolation_blocked(format!(
            "invalid bundle relative path: {raw:?}"
        )));
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(MonolithError::isolation_blocked(format!(
            "absolute path refused in SHA256SUMS: {trimmed}"
        )));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => {
                return Err(MonolithError::isolation_blocked(format!(
                    "traversal or root component refused in SHA256SUMS: {trimmed}"
                )));
            }
        }
    }
    Ok(p.to_path_buf())
}

fn sha256_regular_nofollow_streaming(path: &Path) -> Result<String> {
    let meta_pre = fs::symlink_metadata(path)
        .map_err(|e| MonolithError::isolation_blocked(format!("stat {}: {e}", path.display())))?;
    if meta_pre.file_type().is_symlink() || !meta_pre.file_type().is_file() {
        return Err(MonolithError::isolation_blocked(format!(
            "symlink or non-regular file refused: {}",
            path.display()
        )));
    }
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .map_err(|e| MonolithError::new("open_failed", format!("{}: {e}", path.display())))?;
    let meta = f
        .metadata()
        .map_err(|e| MonolithError::new("stat_failed", format!("{}: {e}", path.display())))?;
    if !meta.file_type().is_file() || meta.nlink() != 1 {
        return Err(MonolithError::isolation_blocked(format!(
            "nlink != 1 or non-file refused: {}",
            path.display()
        )));
    }
    let mut h = Sha256::new();
    let mut buf = [0u8; 262_144];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

fn verify_no_symlink_components(root: &Path, rel: &Path) -> Result<PathBuf> {
    let mut cur = root.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        let meta = fs::symlink_metadata(&cur).map_err(|e| {
            MonolithError::isolation_blocked(format!("missing bundle path {}: {e}", cur.display()))
        })?;
        if meta.file_type().is_symlink() {
            return Err(MonolithError::isolation_blocked(format!(
                "symlink refused inside spine bundle: {}",
                cur.display()
            )));
        }
    }
    Ok(cur)
}

fn walk_bundle_refuse_symlinks_and_unpinned(
    bundle_dir: &Path,
    pinned: &BTreeMap<String, String>,
) -> Result<()> {
    let mut stack = vec![(bundle_dir.to_path_buf(), PathBuf::new(), true)];
    while let Some((abs_dir, rel_dir, is_root)) = stack.pop() {
        let entries = fs::read_dir(&abs_dir).map_err(|e| {
            MonolithError::isolation_blocked(format!("read_dir {}: {e}", abs_dir.display()))
        })?;
        for entry_res in entries {
            let entry = entry_res.map_err(|e| {
                MonolithError::isolation_blocked(format!("dir entry error: {e}"))
            })?;
            let fname = entry.file_name();
            let fname_str = fname.to_string_lossy();
            let rel_path = if is_root {
                PathBuf::from(fname_str.as_ref())
            } else {
                rel_dir.join(&fname)
            };
            let rel_posix = rel_path.to_string_lossy().replace('\\', "/");
            if is_root && (fname_str == "releases" || fname_str == "failed") {
                continue;
            }
            let full = entry.path();
            let meta = fs::symlink_metadata(&full).map_err(|e| {
                MonolithError::isolation_blocked(format!("stat {}: {e}", full.display()))
            })?;
            if meta.file_type().is_symlink() {
                return Err(MonolithError::policy_blocked(format!(
                    "symlink refused inside spine bundle: {rel_posix}"
                )));
            }
            if meta.file_type().is_dir() {
                stack.push((full, rel_path, false));
            } else if meta.file_type().is_file() {
                if rel_posix == "SHA256SUMS" {
                    continue;
                }
                if !pinned.contains_key(&rel_posix) {
                    return Err(MonolithError::policy_blocked(format!(
                        "unpinned file inside spine bundle: {rel_posix}"
                    )));
                }
            } else {
                return Err(MonolithError::policy_blocked(format!(
                    "non-regular entry inside spine bundle: {rel_posix}"
                )));
            }
        }
    }
    Ok(())
}

fn inspect_safetensors_header(path: &Path) -> Result<BTreeSet<String>> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| MonolithError::policy_blocked(format!("safetensors stat {}: {e}", path.display())))?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(MonolithError::policy_blocked("safetensors symlink refused"));
    }
    let mut f = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW_FLAG)
        .open(path)
        .map_err(|e| MonolithError::policy_blocked(format!("safetensors open: {e}")))?;
    let fmeta = f.metadata()?;
    if !fmeta.file_type().is_file() || fmeta.nlink() != 1 || fmeta.len() < 10 {
        return Err(MonolithError::policy_blocked("invalid safetensors file size or nlink"));
    }
    let mut hdr_len_bytes = [0u8; 8];
    f.read_exact(&mut hdr_len_bytes)
        .map_err(|_| MonolithError::policy_blocked("safetensors missing 8-byte header length"))?;
    let hdr_len = u64::from_le_bytes(hdr_len_bytes) as usize;
    if !(2..=16 * 1024 * 1024).contains(&hdr_len) || (8 + hdr_len) as u64 > fmeta.len() {
        return Err(MonolithError::policy_blocked("invalid safetensors header bounds"));
    }
    let mut hdr_raw = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_raw)
        .map_err(|_| MonolithError::policy_blocked("truncated safetensors header"))?;
    let hdr_str = String::from_utf8(hdr_raw)
        .map_err(|_| MonolithError::policy_blocked("safetensors header invalid UTF-8"))?;
    let parsed = strict_json_parse(&hdr_str)?;
    let obj = parsed
        .as_obj()
        .ok_or_else(|| MonolithError::policy_blocked("safetensors header is not JSON object"))?;
    let mut keys = BTreeSet::new();
    let mut max_offset: u64 = 0;
    for (k, meta) in obj {
        if k == "__metadata__" {
            continue;
        }
        let m_obj = meta
            .as_obj()
            .ok_or_else(|| MonolithError::policy_blocked(format!("corrupt_safetensor_meta:{k}")))?;
        let dtype = m_obj.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
        if !matches!(dtype, "F32" | "F16" | "BF16") {
            return Err(MonolithError::policy_blocked(format!(
                "unsupported_dtype:{k}:{dtype}"
            )));
        }
        let offsets = m_obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 2)
            .ok_or_else(|| MonolithError::policy_blocked(format!("invalid_offsets:{k}")))?;
        let (_s0, s1) = match (&offsets[0], &offsets[1]) {
            (JsonValue::Int(a), JsonValue::Int(b)) if *a >= 0 && *b >= *a => (*a as u64, *b as u64),
            _ => return Err(MonolithError::policy_blocked(format!("invalid_offsets:{k}"))),
        };
        max_offset = max_offset.max(s1);
        keys.insert(k.clone());
    }
    if keys.is_empty() {
        return Err(MonolithError::policy_blocked("empty safetensors tensor header"));
    }
    let expected_size = (8u64)
        .checked_add(hdr_len as u64)
        .and_then(|n| n.checked_add(max_offset));
    if expected_size != Some(fmeta.len()) {
        return Err(MonolithError::policy_blocked("safetensors_size_mismatch"));
    }
    Ok(keys)
}

const MAX_RAW_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone)]
enum RawJson {
    Null,
    Bool(bool),
    RawNum(String),
    Str(String),
    Array(Vec<RawJson>),
    Object(BTreeMap<String, RawJson>),
}

struct RawJsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> RawJsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_str(&mut self) -> Result<String> {
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
            return Err(MonolithError::policy_blocked("raw json expected string"));
        }
        let start = self.pos;
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\\' {
                if self.pos + 1 >= self.bytes.len() {
                    return Err(MonolithError::policy_blocked("unterminated json string escape"));
                }
                self.pos += 2;
            } else if b == b'"' {
                self.pos += 1;
                let slice = &self.src[start..self.pos];
                let decoded = strict_json_parse(slice)?;
                return decoded
                    .as_str()
                    .map(|s| s.to_string())
                    .ok_or_else(|| MonolithError::policy_blocked("raw json string decode failed"));
            } else {
                self.pos += 1;
            }
        }
        Err(MonolithError::policy_blocked("unterminated raw json string"))
    }

    fn parse_val(&mut self) -> Result<RawJson> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(MonolithError::policy_blocked("unexpected end of raw json"));
        }
        match self.bytes[self.pos] {
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(RawJson::Null)
                } else {
                    Err(MonolithError::policy_blocked("invalid literal in raw json"))
                }
            }
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(RawJson::Bool(true))
                } else {
                    Err(MonolithError::policy_blocked("invalid literal in raw json"))
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(RawJson::Bool(false))
                } else {
                    Err(MonolithError::policy_blocked("invalid literal in raw json"))
                }
            }
            b'"' => Ok(RawJson::Str(self.parse_str()?)),
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && matches!(
                        self.bytes[self.pos],
                        b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
                    )
                {
                    self.pos += 1;
                }
                Ok(RawJson::RawNum(self.src[start..self.pos].to_string()))
            }
            b'[' => {
                self.depth += 1;
                if self.depth > MAX_RAW_JSON_DEPTH {
                    return Err(MonolithError::policy_blocked("raw json max depth exceeded"));
                }
                self.pos += 1;
                self.skip_ws();
                let mut items = Vec::new();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(RawJson::Array(items));
                }
                loop {
                    items.push(self.parse_val()?);
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return Err(MonolithError::policy_blocked("unterminated raw json array"));
                    }
                    match self.bytes[self.pos] {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(RawJson::Array(items));
                        }
                        _ => return Err(MonolithError::policy_blocked("expected comma or ] in raw json array")),
                    }
                }
            }
            b'{' => {
                self.depth += 1;
                if self.depth > MAX_RAW_JSON_DEPTH {
                    return Err(MonolithError::policy_blocked("raw json max depth exceeded"));
                }
                self.pos += 1;
                self.skip_ws();
                let mut map = BTreeMap::new();
                if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(RawJson::Object(map));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                        return Err(MonolithError::policy_blocked("expected : in raw json object"));
                    }
                    self.pos += 1;
                    let v = self.parse_val()?;
                    if map.insert(k, v).is_some() {
                        return Err(MonolithError::policy_blocked("duplicate key in raw json object"));
                    }
                    self.skip_ws();
                    if self.pos >= self.bytes.len() {
                        return Err(MonolithError::policy_blocked("unterminated raw json object"));
                    }
                    match self.bytes[self.pos] {
                        b',' => self.pos += 1,
                        b'}' => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(RawJson::Object(map));
                        }
                        _ => return Err(MonolithError::policy_blocked("expected comma or } in raw json object")),
                    }
                }
            }
            _ => Err(MonolithError::policy_blocked("unexpected byte in raw json")),
        }
    }
}

fn write_py_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) >= 0x7f => {
                use std::fmt::Write;
                let code = c as u32;
                if code <= 0xffff {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let adj = code - 0x10000;
                    let hi = 0xd800 + ((adj >> 10) & 0x3ff);
                    let lo = 0xdc00 + (adj & 0x3ff);
                    let _ = write!(out, "\\u{hi:04x}\\u{lo:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Write Python `json.dumps(..., sort_keys=True, separators=(",", ":"))` compatible canonical JSON,
/// preserving exact raw JSON number lexemes verbatim so CPython float reprs match byte-for-byte.
fn canonical_raw_json_write(val: &RawJson, out: &mut String) {
    match val {
        RawJson::Null => out.push_str("null"),
        RawJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        RawJson::RawNum(raw) => out.push_str(raw),
        RawJson::Str(s) => write_py_escaped_str(s, out),
        RawJson::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical_raw_json_write(item, out);
            }
            out.push(']');
        }
        RawJson::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_py_escaped_str(k, out);
                out.push(':');
                canonical_raw_json_write(v, out);
            }
            out.push('}');
        }
    }
}

fn canonical_py_json_sha256_without_field_raw(
    raw_line: &str,
    omit_key: &str,
) -> Result<String> {
    let mut parser = RawJsonParser {
        src: raw_line,
        bytes: raw_line.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let parsed = parser.parse_val()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(MonolithError::policy_blocked("trailing bytes in raw json line"));
    }
    let RawJson::Object(mut map) = parsed else {
        return Err(MonolithError::policy_blocked("liquid_blocks row must be JSON object"));
    };
    map.remove(omit_key);
    let mut buf = String::new();
    canonical_raw_json_write(&RawJson::Object(map), &mut buf);
    Ok(Sha256::digest_hex(buf.as_bytes()))
}

fn read_json_object_nofollow(path: &Path, label: &str) -> Result<JsonValue> {
    let bytes = read_regular_nofollow(path)?;
    let txt = String::from_utf8(bytes)
        .map_err(|_| MonolithError::policy_blocked(format!("{label} invalid UTF-8")))?;
    let val = strict_json_parse(&txt)?;
    if val.as_obj().is_none() {
        return Err(MonolithError::policy_blocked(format!(
            "{label} must be a JSON object"
        )));
    }
    Ok(val)
}

fn validate_base_groups_matrix_span(
    bin: &[u8],
    spec: &crate::infer::BaseGroupMatrixSpec,
) -> Result<()> {
    if spec.packed_bytes == 0 || spec.scales_bytes == 0 {
        return Err(MonolithError::policy_blocked(format!(
            "invalid_base_group_bounds:{}",
            spec.name
        )));
    }
    let p_end = spec
        .packed_offset
        .checked_add(spec.packed_bytes)
        .ok_or_else(|| MonolithError::policy_blocked("base_groups_overflow: packed span"))?;
    let s_end = spec
        .scales_offset
        .checked_add(spec.scales_bytes)
        .ok_or_else(|| MonolithError::policy_blocked("base_groups_overflow: scales span"))?;
    if p_end > bin.len() || s_end > bin.len() {
        return Err(MonolithError::policy_blocked(format!(
            "base_groups_oob: {} spans exceed bin length {}",
            spec.name,
            bin.len()
        )));
    }
    if spec.packed_sha256.len() != 64 || !spec.packed_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(MonolithError::policy_blocked("base_groups_invalid_packed_sha256"));
    }
    if spec.scales_sha256.len() != 64 || !spec.scales_sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(MonolithError::policy_blocked("base_groups_invalid_scales_sha256"));
    }
    if Sha256::digest_hex(&bin[spec.packed_offset..p_end]) != spec.packed_sha256 {
        return Err(MonolithError::policy_blocked(format!(
            "base_packed_sha256_mismatch:{}",
            spec.name
        )));
    }
    if Sha256::digest_hex(&bin[spec.scales_offset..s_end]) != spec.scales_sha256 {
        return Err(MonolithError::policy_blocked(format!(
            "base_scales_sha256_mismatch:{}",
            spec.name
        )));
    }
    Ok(())
}

fn json_finite_f64(val: &JsonValue, key: &str, label: &str) -> Result<f64> {
    let raw = val
        .get(key)
        .ok_or_else(|| MonolithError::policy_blocked(format!("{label}: missing {key}")))?;
    match raw {
        JsonValue::Int(n) => Ok(*n as f64),
        JsonValue::Float(f) if f.is_finite() => Ok(*f),
        _ => Err(MonolithError::policy_blocked(format!(
            "{label}: non-finite or invalid number {key}"
        ))),
    }
}

struct GraduationPromptSpec {
    id: &'static str,
    domain: &'static str,
    prompt: &'static str,
    anchors: &'static [&'static str],
}

const GRADUATION_PROMPT_SPECS: &[GraduationPromptSpec] = &[
    GraduationPromptSpec {
        id: "eng_prefix_cache",
        domain: "english",
        prompt: "Write a concise explanation of how a prefix cache reduces inference latency:",
        anchors: &["prefix", "cache", "key", "token", "latency", "reuse"],
    },
    GraduationPromptSpec {
        id: "eng_verification",
        domain: "english",
        prompt: "Summarize why reproducible verification matters before deploying updates:",
        anchors: &["verify", "hash", "fail", "check", "regression", "rollback"],
    },
    GraduationPromptSpec {
        id: "logic_transitivity",
        domain: "logic",
        prompt: "Alice finishes before Bob, and Bob finishes before Carol. Who finishes last?",
        anchors: &["carol"],
    },
    GraduationPromptSpec {
        id: "logic_fail_closed",
        domain: "logic",
        prompt: "If both gate A and gate B must pass, and gate B fails, what happens to release promotion?",
        anchors: &["no", "block", "fail", "reject", "stop", "hold"],
    },
    GraduationPromptSpec {
        id: "math_mul_add",
        domain: "arithmetic",
        prompt: "Compute 17 * 6 + 14 step by step and give the final integer:",
        anchors: &["116"],
    },
    GraduationPromptSpec {
        id: "math_rate_time",
        domain: "arithmetic",
        prompt: "A server processes 45 tokens per second for 12 seconds. How many tokens total?",
        anchors: &["540"],
    },
    GraduationPromptSpec {
        id: "code_python_clamp",
        domain: "coding",
        prompt: "Write a Python function def clamp(x: int, lo: int, hi: int) -> int:",
        anchors: &["def", "return", "lo", "hi"],
    },
    GraduationPromptSpec {
        id: "code_rust_even",
        domain: "coding",
        prompt: "Write a Rust function fn is_even(n: u64) -> bool:",
        anchors: &["fn", "bool", "is_even", "0"],
    },
    GraduationPromptSpec {
        id: "mem_status",
        domain: "memory_grounding",
        prompt: "Sovereign memory status:",
        anchors: &["memory", "verified", "record", "isolated", "local", "stored"],
    },
    GraduationPromptSpec {
        id: "mem_abstain",
        domain: "memory_grounding",
        prompt: "When an exact lookup finds no stored record for a query, what should the grounded reply say?",
        anchors: &["no", "not", "found", "missing", "fabricat", "stored"],
    },
];

struct RecomputationMetrics {
    repetition_ratio: f64,
    collapse_detected: bool,
    reason: String,
    max_char_run: usize,
    punct_ratio: f64,
    ngram_repeat_ratio: f64,
}

fn round_py_5(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let r = format!("{x:.5}").parse::<f64>().unwrap_or(x);
    if r == 0.0 { 0.0 } else { r }
}

fn recompute_repetition_metrics_py(text: &str) -> RecomputationMetrics {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let stripped = normalized.trim_matches(is_py_space);
    if stripped.is_empty() {
        return RecomputationMetrics {
            repetition_ratio: 1.0,
            collapse_detected: true,
            reason: "empty".to_string(),
            max_char_run: 0,
            punct_ratio: 1.0,
            ngram_repeat_ratio: 0.0,
        };
    }
    let mut max_run = 0usize;
    let mut cur_non_ws_char: Option<char> = None;
    let mut cur_non_ws_run = 0usize;
    let mut max_ws_horiz_run = 0usize;
    let mut cur_ws_horiz_run = 0usize;
    let mut max_nl_run = 0usize;
    let mut cur_nl_run = 0usize;
    let mut max_any_ws_run = 0usize;
    let mut cur_any_ws_run = 0usize;
    for ch in normalized.chars() {
        if !is_py_space(ch) {
            if cur_non_ws_char == Some(ch) {
                cur_non_ws_run += 1;
            } else {
                cur_non_ws_char = Some(ch);
                cur_non_ws_run = 1;
            }
            max_run = max_run.max(cur_non_ws_run);
            cur_ws_horiz_run = 0;
            cur_nl_run = 0;
            cur_any_ws_run = 0;
        } else if ch == '\n' {
            cur_nl_run += 1;
            max_nl_run = max_nl_run.max(cur_nl_run);
            cur_any_ws_run += 1;
            max_any_ws_run = max_any_ws_run.max(cur_any_ws_run);
            cur_non_ws_char = None;
            cur_non_ws_run = 0;
            cur_ws_horiz_run = 0;
        } else {
            cur_ws_horiz_run += 1;
            max_ws_horiz_run = max_ws_horiz_run.max(cur_ws_horiz_run);
            cur_any_ws_run += 1;
            max_any_ws_run = max_any_ws_run.max(cur_any_ws_run);
            cur_non_ws_char = None;
            cur_non_ws_run = 0;
            cur_nl_run = 0;
        }
    }

    let non_ws: Vec<char> = stripped.chars().filter(|c| !is_py_space(*c)).collect();
    let punct_cnt = non_ws.iter().filter(|c| !is_py_alnum(**c)).count();
    let punct_ratio = if non_ws.is_empty() {
        1.0
    } else {
        (punct_cnt as f64) / (non_ws.len() as f64)
    };

    let mut dom_char_ratio = 0.0f64;
    if !non_ws.is_empty() {
        let mut counts: BTreeMap<char, usize> = BTreeMap::new();
        for ch in &non_ws {
            *counts.entry(*ch).or_insert(0) += 1;
        }
        let max_cnt = counts.values().copied().max().unwrap_or(0);
        dom_char_ratio = (max_cnt as f64) / (non_ws.len() as f64);
    }

    let words: Vec<String> = stripped
        .split(is_py_space)
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect();
    let mut ngram_repeat_ratio = 0.0f64;
    if words.len() >= 4 {
        let mut uniq = BTreeSet::new();
        let total_tri = words.len() - 2;
        for i in 0..total_tri {
            uniq.insert((&words[i], &words[i + 1], &words[i + 2]));
        }
        ngram_repeat_ratio = 1.0 - ((uniq.len() as f64) / (total_tri as f64));
    } else if words.len() >= 2 {
        let mut uniq = BTreeSet::new();
        let total_bi = words.len() - 1;
        for i in 0..total_bi {
            uniq.insert((&words[i], &words[i + 1]));
        }
        ngram_repeat_ratio = (1.0 - ((uniq.len() as f64) / (total_bi as f64))).max(0.0);
    }

    let mut collapse_reasons: Vec<String> = Vec::new();
    if max_run >= 6 {
        collapse_reasons.push(format!("char_run_{max_run}"));
    }
    if max_ws_horiz_run >= 24 {
        collapse_reasons.push(format!("whitespace_flood_{max_ws_horiz_run}"));
    }
    if max_any_ws_run >= 24 {
        collapse_reasons.push(format!("whitespace_any_run_{max_any_ws_run}"));
    }
    if max_nl_run >= 6 {
        collapse_reasons.push(format!("newline_flood_{max_nl_run}"));
    }
    if non_ws.len() >= 8 && punct_ratio > 0.65 {
        collapse_reasons.push("punctuation_flood".to_string());
    }
    if non_ws.len() >= 12 && dom_char_ratio > 0.55 {
        collapse_reasons.push("dominant_char_collapse".to_string());
    }

    let collapse_detected = !collapse_reasons.is_empty();
    let reason = if collapse_detected {
        collapse_reasons.join(",")
    } else {
        "ok".to_string()
    };
    let char_collapse_score = if collapse_detected { 1.0 } else { 0.0 };
    let rep_raw = ngram_repeat_ratio.max(char_collapse_score).min(1.0);
    let rep_ratio = round_py_5(rep_raw);
    let punct_round = round_py_5(punct_ratio);
    let ngram_round = round_py_5(ngram_repeat_ratio);
    RecomputationMetrics {
        repetition_ratio: rep_ratio,
        collapse_detected,
        reason,
        max_char_run: max_run,
        punct_ratio: punct_round,
        ngram_repeat_ratio: ngram_round,
    }
}

const STRICT_NEGATION_WORDS: &[&str] = &[
    "not", "never", "false", "wrong", "incorrect", "invalid", "neither", "nor", "cannot",
    "can't", "won't", "don't", "didn't", "isn't", "aren't", "wasn't", "weren't", "without",
    "none",
];

const NO_ALLOWED_AFTER_ANCHORS: &[&str] = &[
    "no", "not", "stored", "record", "found", "missing", "memory", "fabricat",
];

fn is_anchor_word_byte(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

// Positive str.isalnum() membership table generated from Python 15.1.0 (Unicode 15.1.0), 748 sorted ranges.
const PY_ALNUM_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039), (0x0041, 0x005A), (0x0061, 0x007A), (0x00AA, 0x00AA), (0x00B2, 0x00B3), (0x00B5, 0x00B5),
    (0x00B9, 0x00BA), (0x00BC, 0x00BE), (0x00C0, 0x00D6), (0x00D8, 0x00F6), (0x00F8, 0x02C1), (0x02C6, 0x02D1),
    (0x02E0, 0x02E4), (0x02EC, 0x02EC), (0x02EE, 0x02EE), (0x0370, 0x0374), (0x0376, 0x0377), (0x037A, 0x037D),
    (0x037F, 0x037F), (0x0386, 0x0386), (0x0388, 0x038A), (0x038C, 0x038C), (0x038E, 0x03A1), (0x03A3, 0x03F5),
    (0x03F7, 0x0481), (0x048A, 0x052F), (0x0531, 0x0556), (0x0559, 0x0559), (0x0560, 0x0588), (0x05D0, 0x05EA),
    (0x05EF, 0x05F2), (0x0620, 0x064A), (0x0660, 0x0669), (0x066E, 0x066F), (0x0671, 0x06D3), (0x06D5, 0x06D5),
    (0x06E5, 0x06E6), (0x06EE, 0x06FC), (0x06FF, 0x06FF), (0x0710, 0x0710), (0x0712, 0x072F), (0x074D, 0x07A5),
    (0x07B1, 0x07B1), (0x07C0, 0x07EA), (0x07F4, 0x07F5), (0x07FA, 0x07FA), (0x0800, 0x0815), (0x081A, 0x081A),
    (0x0824, 0x0824), (0x0828, 0x0828), (0x0840, 0x0858), (0x0860, 0x086A), (0x0870, 0x0887), (0x0889, 0x088E),
    (0x08A0, 0x08C9), (0x0904, 0x0939), (0x093D, 0x093D), (0x0950, 0x0950), (0x0958, 0x0961), (0x0966, 0x096F),
    (0x0971, 0x0980), (0x0985, 0x098C), (0x098F, 0x0990), (0x0993, 0x09A8), (0x09AA, 0x09B0), (0x09B2, 0x09B2),
    (0x09B6, 0x09B9), (0x09BD, 0x09BD), (0x09CE, 0x09CE), (0x09DC, 0x09DD), (0x09DF, 0x09E1), (0x09E6, 0x09F1),
    (0x09F4, 0x09F9), (0x09FC, 0x09FC), (0x0A05, 0x0A0A), (0x0A0F, 0x0A10), (0x0A13, 0x0A28), (0x0A2A, 0x0A30),
    (0x0A32, 0x0A33), (0x0A35, 0x0A36), (0x0A38, 0x0A39), (0x0A59, 0x0A5C), (0x0A5E, 0x0A5E), (0x0A66, 0x0A6F),
    (0x0A72, 0x0A74), (0x0A85, 0x0A8D), (0x0A8F, 0x0A91), (0x0A93, 0x0AA8), (0x0AAA, 0x0AB0), (0x0AB2, 0x0AB3),
    (0x0AB5, 0x0AB9), (0x0ABD, 0x0ABD), (0x0AD0, 0x0AD0), (0x0AE0, 0x0AE1), (0x0AE6, 0x0AEF), (0x0AF9, 0x0AF9),
    (0x0B05, 0x0B0C), (0x0B0F, 0x0B10), (0x0B13, 0x0B28), (0x0B2A, 0x0B30), (0x0B32, 0x0B33), (0x0B35, 0x0B39),
    (0x0B3D, 0x0B3D), (0x0B5C, 0x0B5D), (0x0B5F, 0x0B61), (0x0B66, 0x0B6F), (0x0B71, 0x0B77), (0x0B83, 0x0B83),
    (0x0B85, 0x0B8A), (0x0B8E, 0x0B90), (0x0B92, 0x0B95), (0x0B99, 0x0B9A), (0x0B9C, 0x0B9C), (0x0B9E, 0x0B9F),
    (0x0BA3, 0x0BA4), (0x0BA8, 0x0BAA), (0x0BAE, 0x0BB9), (0x0BD0, 0x0BD0), (0x0BE6, 0x0BF2), (0x0C05, 0x0C0C),
    (0x0C0E, 0x0C10), (0x0C12, 0x0C28), (0x0C2A, 0x0C39), (0x0C3D, 0x0C3D), (0x0C58, 0x0C5A), (0x0C5D, 0x0C5D),
    (0x0C60, 0x0C61), (0x0C66, 0x0C6F), (0x0C78, 0x0C7E), (0x0C80, 0x0C80), (0x0C85, 0x0C8C), (0x0C8E, 0x0C90),
    (0x0C92, 0x0CA8), (0x0CAA, 0x0CB3), (0x0CB5, 0x0CB9), (0x0CBD, 0x0CBD), (0x0CDD, 0x0CDE), (0x0CE0, 0x0CE1),
    (0x0CE6, 0x0CEF), (0x0CF1, 0x0CF2), (0x0D04, 0x0D0C), (0x0D0E, 0x0D10), (0x0D12, 0x0D3A), (0x0D3D, 0x0D3D),
    (0x0D4E, 0x0D4E), (0x0D54, 0x0D56), (0x0D58, 0x0D61), (0x0D66, 0x0D78), (0x0D7A, 0x0D7F), (0x0D85, 0x0D96),
    (0x0D9A, 0x0DB1), (0x0DB3, 0x0DBB), (0x0DBD, 0x0DBD), (0x0DC0, 0x0DC6), (0x0DE6, 0x0DEF), (0x0E01, 0x0E30),
    (0x0E32, 0x0E33), (0x0E40, 0x0E46), (0x0E50, 0x0E59), (0x0E81, 0x0E82), (0x0E84, 0x0E84), (0x0E86, 0x0E8A),
    (0x0E8C, 0x0EA3), (0x0EA5, 0x0EA5), (0x0EA7, 0x0EB0), (0x0EB2, 0x0EB3), (0x0EBD, 0x0EBD), (0x0EC0, 0x0EC4),
    (0x0EC6, 0x0EC6), (0x0ED0, 0x0ED9), (0x0EDC, 0x0EDF), (0x0F00, 0x0F00), (0x0F20, 0x0F33), (0x0F40, 0x0F47),
    (0x0F49, 0x0F6C), (0x0F88, 0x0F8C), (0x1000, 0x102A), (0x103F, 0x1049), (0x1050, 0x1055), (0x105A, 0x105D),
    (0x1061, 0x1061), (0x1065, 0x1066), (0x106E, 0x1070), (0x1075, 0x1081), (0x108E, 0x108E), (0x1090, 0x1099),
    (0x10A0, 0x10C5), (0x10C7, 0x10C7), (0x10CD, 0x10CD), (0x10D0, 0x10FA), (0x10FC, 0x1248), (0x124A, 0x124D),
    (0x1250, 0x1256), (0x1258, 0x1258), (0x125A, 0x125D), (0x1260, 0x1288), (0x128A, 0x128D), (0x1290, 0x12B0),
    (0x12B2, 0x12B5), (0x12B8, 0x12BE), (0x12C0, 0x12C0), (0x12C2, 0x12C5), (0x12C8, 0x12D6), (0x12D8, 0x1310),
    (0x1312, 0x1315), (0x1318, 0x135A), (0x1369, 0x137C), (0x1380, 0x138F), (0x13A0, 0x13F5), (0x13F8, 0x13FD),
    (0x1401, 0x166C), (0x166F, 0x167F), (0x1681, 0x169A), (0x16A0, 0x16EA), (0x16EE, 0x16F8), (0x1700, 0x1711),
    (0x171F, 0x1731), (0x1740, 0x1751), (0x1760, 0x176C), (0x176E, 0x1770), (0x1780, 0x17B3), (0x17D7, 0x17D7),
    (0x17DC, 0x17DC), (0x17E0, 0x17E9), (0x17F0, 0x17F9), (0x1810, 0x1819), (0x1820, 0x1878), (0x1880, 0x1884),
    (0x1887, 0x18A8), (0x18AA, 0x18AA), (0x18B0, 0x18F5), (0x1900, 0x191E), (0x1946, 0x196D), (0x1970, 0x1974),
    (0x1980, 0x19AB), (0x19B0, 0x19C9), (0x19D0, 0x19DA), (0x1A00, 0x1A16), (0x1A20, 0x1A54), (0x1A80, 0x1A89),
    (0x1A90, 0x1A99), (0x1AA7, 0x1AA7), (0x1B05, 0x1B33), (0x1B45, 0x1B4C), (0x1B50, 0x1B59), (0x1B83, 0x1BA0),
    (0x1BAE, 0x1BE5), (0x1C00, 0x1C23), (0x1C40, 0x1C49), (0x1C4D, 0x1C7D), (0x1C80, 0x1C88), (0x1C90, 0x1CBA),
    (0x1CBD, 0x1CBF), (0x1CE9, 0x1CEC), (0x1CEE, 0x1CF3), (0x1CF5, 0x1CF6), (0x1CFA, 0x1CFA), (0x1D00, 0x1DBF),
    (0x1E00, 0x1F15), (0x1F18, 0x1F1D), (0x1F20, 0x1F45), (0x1F48, 0x1F4D), (0x1F50, 0x1F57), (0x1F59, 0x1F59),
    (0x1F5B, 0x1F5B), (0x1F5D, 0x1F5D), (0x1F5F, 0x1F7D), (0x1F80, 0x1FB4), (0x1FB6, 0x1FBC), (0x1FBE, 0x1FBE),
    (0x1FC2, 0x1FC4), (0x1FC6, 0x1FCC), (0x1FD0, 0x1FD3), (0x1FD6, 0x1FDB), (0x1FE0, 0x1FEC), (0x1FF2, 0x1FF4),
    (0x1FF6, 0x1FFC), (0x2070, 0x2071), (0x2074, 0x2079), (0x207F, 0x2089), (0x2090, 0x209C), (0x2102, 0x2102),
    (0x2107, 0x2107), (0x210A, 0x2113), (0x2115, 0x2115), (0x2119, 0x211D), (0x2124, 0x2124), (0x2126, 0x2126),
    (0x2128, 0x2128), (0x212A, 0x212D), (0x212F, 0x2139), (0x213C, 0x213F), (0x2145, 0x2149), (0x214E, 0x214E),
    (0x2150, 0x2189), (0x2460, 0x249B), (0x24EA, 0x24FF), (0x2776, 0x2793), (0x2C00, 0x2CE4), (0x2CEB, 0x2CEE),
    (0x2CF2, 0x2CF3), (0x2CFD, 0x2CFD), (0x2D00, 0x2D25), (0x2D27, 0x2D27), (0x2D2D, 0x2D2D), (0x2D30, 0x2D67),
    (0x2D6F, 0x2D6F), (0x2D80, 0x2D96), (0x2DA0, 0x2DA6), (0x2DA8, 0x2DAE), (0x2DB0, 0x2DB6), (0x2DB8, 0x2DBE),
    (0x2DC0, 0x2DC6), (0x2DC8, 0x2DCE), (0x2DD0, 0x2DD6), (0x2DD8, 0x2DDE), (0x2E2F, 0x2E2F), (0x3005, 0x3007),
    (0x3021, 0x3029), (0x3031, 0x3035), (0x3038, 0x303C), (0x3041, 0x3096), (0x309D, 0x309F), (0x30A1, 0x30FA),
    (0x30FC, 0x30FF), (0x3105, 0x312F), (0x3131, 0x318E), (0x3192, 0x3195), (0x31A0, 0x31BF), (0x31F0, 0x31FF),
    (0x3220, 0x3229), (0x3248, 0x324F), (0x3251, 0x325F), (0x3280, 0x3289), (0x32B1, 0x32BF), (0x3400, 0x4DBF),
    (0x4E00, 0xA48C), (0xA4D0, 0xA4FD), (0xA500, 0xA60C), (0xA610, 0xA62B), (0xA640, 0xA66E), (0xA67F, 0xA69D),
    (0xA6A0, 0xA6EF), (0xA717, 0xA71F), (0xA722, 0xA788), (0xA78B, 0xA7CA), (0xA7D0, 0xA7D1), (0xA7D3, 0xA7D3),
    (0xA7D5, 0xA7D9), (0xA7F2, 0xA801), (0xA803, 0xA805), (0xA807, 0xA80A), (0xA80C, 0xA822), (0xA830, 0xA835),
    (0xA840, 0xA873), (0xA882, 0xA8B3), (0xA8D0, 0xA8D9), (0xA8F2, 0xA8F7), (0xA8FB, 0xA8FB), (0xA8FD, 0xA8FE),
    (0xA900, 0xA925), (0xA930, 0xA946), (0xA960, 0xA97C), (0xA984, 0xA9B2), (0xA9CF, 0xA9D9), (0xA9E0, 0xA9E4),
    (0xA9E6, 0xA9FE), (0xAA00, 0xAA28), (0xAA40, 0xAA42), (0xAA44, 0xAA4B), (0xAA50, 0xAA59), (0xAA60, 0xAA76),
    (0xAA7A, 0xAA7A), (0xAA7E, 0xAAAF), (0xAAB1, 0xAAB1), (0xAAB5, 0xAAB6), (0xAAB9, 0xAABD), (0xAAC0, 0xAAC0),
    (0xAAC2, 0xAAC2), (0xAADB, 0xAADD), (0xAAE0, 0xAAEA), (0xAAF2, 0xAAF4), (0xAB01, 0xAB06), (0xAB09, 0xAB0E),
    (0xAB11, 0xAB16), (0xAB20, 0xAB26), (0xAB28, 0xAB2E), (0xAB30, 0xAB5A), (0xAB5C, 0xAB69), (0xAB70, 0xABE2),
    (0xABF0, 0xABF9), (0xAC00, 0xD7A3), (0xD7B0, 0xD7C6), (0xD7CB, 0xD7FB), (0xF900, 0xFA6D), (0xFA70, 0xFAD9),
    (0xFB00, 0xFB06), (0xFB13, 0xFB17), (0xFB1D, 0xFB1D), (0xFB1F, 0xFB28), (0xFB2A, 0xFB36), (0xFB38, 0xFB3C),
    (0xFB3E, 0xFB3E), (0xFB40, 0xFB41), (0xFB43, 0xFB44), (0xFB46, 0xFBB1), (0xFBD3, 0xFD3D), (0xFD50, 0xFD8F),
    (0xFD92, 0xFDC7), (0xFDF0, 0xFDFB), (0xFE70, 0xFE74), (0xFE76, 0xFEFC), (0xFF10, 0xFF19), (0xFF21, 0xFF3A),
    (0xFF41, 0xFF5A), (0xFF66, 0xFFBE), (0xFFC2, 0xFFC7), (0xFFCA, 0xFFCF), (0xFFD2, 0xFFD7), (0xFFDA, 0xFFDC),
    (0x10000, 0x1000B), (0x1000D, 0x10026), (0x10028, 0x1003A), (0x1003C, 0x1003D), (0x1003F, 0x1004D), (0x10050, 0x1005D),
    (0x10080, 0x100FA), (0x10107, 0x10133), (0x10140, 0x10178), (0x1018A, 0x1018B), (0x10280, 0x1029C), (0x102A0, 0x102D0),
    (0x102E1, 0x102FB), (0x10300, 0x10323), (0x1032D, 0x1034A), (0x10350, 0x10375), (0x10380, 0x1039D), (0x103A0, 0x103C3),
    (0x103C8, 0x103CF), (0x103D1, 0x103D5), (0x10400, 0x1049D), (0x104A0, 0x104A9), (0x104B0, 0x104D3), (0x104D8, 0x104FB),
    (0x10500, 0x10527), (0x10530, 0x10563), (0x10570, 0x1057A), (0x1057C, 0x1058A), (0x1058C, 0x10592), (0x10594, 0x10595),
    (0x10597, 0x105A1), (0x105A3, 0x105B1), (0x105B3, 0x105B9), (0x105BB, 0x105BC), (0x10600, 0x10736), (0x10740, 0x10755),
    (0x10760, 0x10767), (0x10780, 0x10785), (0x10787, 0x107B0), (0x107B2, 0x107BA), (0x10800, 0x10805), (0x10808, 0x10808),
    (0x1080A, 0x10835), (0x10837, 0x10838), (0x1083C, 0x1083C), (0x1083F, 0x10855), (0x10858, 0x10876), (0x10879, 0x1089E),
    (0x108A7, 0x108AF), (0x108E0, 0x108F2), (0x108F4, 0x108F5), (0x108FB, 0x1091B), (0x10920, 0x10939), (0x10980, 0x109B7),
    (0x109BC, 0x109CF), (0x109D2, 0x10A00), (0x10A10, 0x10A13), (0x10A15, 0x10A17), (0x10A19, 0x10A35), (0x10A40, 0x10A48),
    (0x10A60, 0x10A7E), (0x10A80, 0x10A9F), (0x10AC0, 0x10AC7), (0x10AC9, 0x10AE4), (0x10AEB, 0x10AEF), (0x10B00, 0x10B35),
    (0x10B40, 0x10B55), (0x10B58, 0x10B72), (0x10B78, 0x10B91), (0x10BA9, 0x10BAF), (0x10C00, 0x10C48), (0x10C80, 0x10CB2),
    (0x10CC0, 0x10CF2), (0x10CFA, 0x10D23), (0x10D30, 0x10D39), (0x10E60, 0x10E7E), (0x10E80, 0x10EA9), (0x10EB0, 0x10EB1),
    (0x10F00, 0x10F27), (0x10F30, 0x10F45), (0x10F51, 0x10F54), (0x10F70, 0x10F81), (0x10FB0, 0x10FCB), (0x10FE0, 0x10FF6),
    (0x11003, 0x11037), (0x11052, 0x1106F), (0x11071, 0x11072), (0x11075, 0x11075), (0x11083, 0x110AF), (0x110D0, 0x110E8),
    (0x110F0, 0x110F9), (0x11103, 0x11126), (0x11136, 0x1113F), (0x11144, 0x11144), (0x11147, 0x11147), (0x11150, 0x11172),
    (0x11176, 0x11176), (0x11183, 0x111B2), (0x111C1, 0x111C4), (0x111D0, 0x111DA), (0x111DC, 0x111DC), (0x111E1, 0x111F4),
    (0x11200, 0x11211), (0x11213, 0x1122B), (0x1123F, 0x11240), (0x11280, 0x11286), (0x11288, 0x11288), (0x1128A, 0x1128D),
    (0x1128F, 0x1129D), (0x1129F, 0x112A8), (0x112B0, 0x112DE), (0x112F0, 0x112F9), (0x11305, 0x1130C), (0x1130F, 0x11310),
    (0x11313, 0x11328), (0x1132A, 0x11330), (0x11332, 0x11333), (0x11335, 0x11339), (0x1133D, 0x1133D), (0x11350, 0x11350),
    (0x1135D, 0x11361), (0x11400, 0x11434), (0x11447, 0x1144A), (0x11450, 0x11459), (0x1145F, 0x11461), (0x11480, 0x114AF),
    (0x114C4, 0x114C5), (0x114C7, 0x114C7), (0x114D0, 0x114D9), (0x11580, 0x115AE), (0x115D8, 0x115DB), (0x11600, 0x1162F),
    (0x11644, 0x11644), (0x11650, 0x11659), (0x11680, 0x116AA), (0x116B8, 0x116B8), (0x116C0, 0x116C9), (0x11700, 0x1171A),
    (0x11730, 0x1173B), (0x11740, 0x11746), (0x11800, 0x1182B), (0x118A0, 0x118F2), (0x118FF, 0x11906), (0x11909, 0x11909),
    (0x1190C, 0x11913), (0x11915, 0x11916), (0x11918, 0x1192F), (0x1193F, 0x1193F), (0x11941, 0x11941), (0x11950, 0x11959),
    (0x119A0, 0x119A7), (0x119AA, 0x119D0), (0x119E1, 0x119E1), (0x119E3, 0x119E3), (0x11A00, 0x11A00), (0x11A0B, 0x11A32),
    (0x11A3A, 0x11A3A), (0x11A50, 0x11A50), (0x11A5C, 0x11A89), (0x11A9D, 0x11A9D), (0x11AB0, 0x11AF8), (0x11C00, 0x11C08),
    (0x11C0A, 0x11C2E), (0x11C40, 0x11C40), (0x11C50, 0x11C6C), (0x11C72, 0x11C8F), (0x11D00, 0x11D06), (0x11D08, 0x11D09),
    (0x11D0B, 0x11D30), (0x11D46, 0x11D46), (0x11D50, 0x11D59), (0x11D60, 0x11D65), (0x11D67, 0x11D68), (0x11D6A, 0x11D89),
    (0x11D98, 0x11D98), (0x11DA0, 0x11DA9), (0x11EE0, 0x11EF2), (0x11F02, 0x11F02), (0x11F04, 0x11F10), (0x11F12, 0x11F33),
    (0x11F50, 0x11F59), (0x11FB0, 0x11FB0), (0x11FC0, 0x11FD4), (0x12000, 0x12399), (0x12400, 0x1246E), (0x12480, 0x12543),
    (0x12F90, 0x12FF0), (0x13000, 0x1342F), (0x13441, 0x13446), (0x14400, 0x14646), (0x16800, 0x16A38), (0x16A40, 0x16A5E),
    (0x16A60, 0x16A69), (0x16A70, 0x16ABE), (0x16AC0, 0x16AC9), (0x16AD0, 0x16AED), (0x16B00, 0x16B2F), (0x16B40, 0x16B43),
    (0x16B50, 0x16B59), (0x16B5B, 0x16B61), (0x16B63, 0x16B77), (0x16B7D, 0x16B8F), (0x16E40, 0x16E96), (0x16F00, 0x16F4A),
    (0x16F50, 0x16F50), (0x16F93, 0x16F9F), (0x16FE0, 0x16FE1), (0x16FE3, 0x16FE3), (0x17000, 0x187F7), (0x18800, 0x18CD5),
    (0x18D00, 0x18D08), (0x1AFF0, 0x1AFF3), (0x1AFF5, 0x1AFFB), (0x1AFFD, 0x1AFFE), (0x1B000, 0x1B122), (0x1B132, 0x1B132),
    (0x1B150, 0x1B152), (0x1B155, 0x1B155), (0x1B164, 0x1B167), (0x1B170, 0x1B2FB), (0x1BC00, 0x1BC6A), (0x1BC70, 0x1BC7C),
    (0x1BC80, 0x1BC88), (0x1BC90, 0x1BC99), (0x1D2C0, 0x1D2D3), (0x1D2E0, 0x1D2F3), (0x1D360, 0x1D378), (0x1D400, 0x1D454),
    (0x1D456, 0x1D49C), (0x1D49E, 0x1D49F), (0x1D4A2, 0x1D4A2), (0x1D4A5, 0x1D4A6), (0x1D4A9, 0x1D4AC), (0x1D4AE, 0x1D4B9),
    (0x1D4BB, 0x1D4BB), (0x1D4BD, 0x1D4C3), (0x1D4C5, 0x1D505), (0x1D507, 0x1D50A), (0x1D50D, 0x1D514), (0x1D516, 0x1D51C),
    (0x1D51E, 0x1D539), (0x1D53B, 0x1D53E), (0x1D540, 0x1D544), (0x1D546, 0x1D546), (0x1D54A, 0x1D550), (0x1D552, 0x1D6A5),
    (0x1D6A8, 0x1D6C0), (0x1D6C2, 0x1D6DA), (0x1D6DC, 0x1D6FA), (0x1D6FC, 0x1D714), (0x1D716, 0x1D734), (0x1D736, 0x1D74E),
    (0x1D750, 0x1D76E), (0x1D770, 0x1D788), (0x1D78A, 0x1D7A8), (0x1D7AA, 0x1D7C2), (0x1D7C4, 0x1D7CB), (0x1D7CE, 0x1D7FF),
    (0x1DF00, 0x1DF1E), (0x1DF25, 0x1DF2A), (0x1E030, 0x1E06D), (0x1E100, 0x1E12C), (0x1E137, 0x1E13D), (0x1E140, 0x1E149),
    (0x1E14E, 0x1E14E), (0x1E290, 0x1E2AD), (0x1E2C0, 0x1E2EB), (0x1E2F0, 0x1E2F9), (0x1E4D0, 0x1E4EB), (0x1E4F0, 0x1E4F9),
    (0x1E7E0, 0x1E7E6), (0x1E7E8, 0x1E7EB), (0x1E7ED, 0x1E7EE), (0x1E7F0, 0x1E7FE), (0x1E800, 0x1E8C4), (0x1E8C7, 0x1E8CF),
    (0x1E900, 0x1E943), (0x1E94B, 0x1E94B), (0x1E950, 0x1E959), (0x1EC71, 0x1ECAB), (0x1ECAD, 0x1ECAF), (0x1ECB1, 0x1ECB4),
    (0x1ED01, 0x1ED2D), (0x1ED2F, 0x1ED3D), (0x1EE00, 0x1EE03), (0x1EE05, 0x1EE1F), (0x1EE21, 0x1EE22), (0x1EE24, 0x1EE24),
    (0x1EE27, 0x1EE27), (0x1EE29, 0x1EE32), (0x1EE34, 0x1EE37), (0x1EE39, 0x1EE39), (0x1EE3B, 0x1EE3B), (0x1EE42, 0x1EE42),
    (0x1EE47, 0x1EE47), (0x1EE49, 0x1EE49), (0x1EE4B, 0x1EE4B), (0x1EE4D, 0x1EE4F), (0x1EE51, 0x1EE52), (0x1EE54, 0x1EE54),
    (0x1EE57, 0x1EE57), (0x1EE59, 0x1EE59), (0x1EE5B, 0x1EE5B), (0x1EE5D, 0x1EE5D), (0x1EE5F, 0x1EE5F), (0x1EE61, 0x1EE62),
    (0x1EE64, 0x1EE64), (0x1EE67, 0x1EE6A), (0x1EE6C, 0x1EE72), (0x1EE74, 0x1EE77), (0x1EE79, 0x1EE7C), (0x1EE7E, 0x1EE7E),
    (0x1EE80, 0x1EE89), (0x1EE8B, 0x1EE9B), (0x1EEA1, 0x1EEA3), (0x1EEA5, 0x1EEA9), (0x1EEAB, 0x1EEBB), (0x1F100, 0x1F10C),
    (0x1FBF0, 0x1FBF9), (0x20000, 0x2A6DF), (0x2A700, 0x2B739), (0x2B740, 0x2B81D), (0x2B820, 0x2CEA1), (0x2CEB0, 0x2EBE0),
    (0x2EBF0, 0x2EE5D), (0x2F800, 0x2FA1D), (0x30000, 0x3134A), (0x31350, 0x323AF),
];

fn is_py_alnum(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    let cp = c as u32;
    PY_ALNUM_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_py_word_char(c: char) -> bool {
    is_py_alnum(c) || c == '_'
}

fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

fn normalize_polarity_text(text: &str) -> String {
    let lowered = text
        .to_lowercase()
        .replace(['\u{2019}', '\u{2018}'], "'");
    let bytes = lowered.as_bytes();
    let mut out = String::with_capacity(lowered.len() + 16);
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_lowercase()
            && !lowered[..i]
                .chars()
                .next_back()
                .is_some_and(is_py_word_char)
        {
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_lowercase() {
                j += 1;
            }
            if j - i >= 2
                && bytes[j - 1] == b'n'
                && j + 2 <= bytes.len()
                && &bytes[j..j + 2] == b"'t"
                && !lowered[j + 2..]
                    .chars()
                    .next()
                    .is_some_and(is_py_word_char)
            {
                let full_word = &lowered[i..j + 2];
                let repl: Option<&str> = match full_word {
                    "won't" => Some("will not"),
                    "can't" => Some("cannot"),
                    "shan't" => Some("shall not"),
                    "ain't" => Some("is not"),
                    _ => None,
                };
                if let Some(fixed) = repl {
                    out.push_str(fixed);
                } else {
                    out.push_str(&lowered[i..j - 1]);
                    out.push_str(" not");
                }
                i = j + 2;
                continue;
            }
        }
        let ch = lowered[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn py_word_token_spans(text: &str) -> Vec<(usize, usize, &str)> {
    let mut tokens = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_py_word_char(ch) {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(s) = cur_start.take() {
            tokens.push((s, idx, &text[s..idx]));
        }
    }
    if let Some(s) = cur_start {
        tokens.push((s, text.len(), &text[s..]));
    }
    tokens
}

fn phrase_token_match_spans(haystack: &str, phrases: &[&[&str]]) -> Vec<(usize, usize)> {
    let tokens = py_word_token_spans(haystack);
    let mut out = Vec::new();
    for phrase in phrases {
        if phrase.is_empty() || tokens.len() < phrase.len() {
            continue;
        }
        for w in 0..=tokens.len() - phrase.len() {
            let mut ok = true;
            for k in 0..phrase.len() {
                let (s, _e, tok) = tokens[w + k];
                if tok != phrase[k] {
                    ok = false;
                    break;
                }
                if k > 0 {
                    let prev_end = tokens[w + k - 1].1;
                    let between = &haystack[prev_end..s];
                    if between.is_empty() || !between.chars().all(is_py_space) {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                out.push((tokens[w].0, tokens[w + phrase.len() - 1].1));
            }
        }
    }
    out
}

fn contains_phrase_tokens(haystack: &str, phrases: &[&[&str]]) -> bool {
    !phrase_token_match_spans(haystack, phrases).is_empty()
}

fn has_meta_negation(seg: &str) -> bool {
    contains_phrase_tokens(
        seg,
        &[
            &["it", "is", "false", "that"],
            &["it", "is", "untrue", "that"],
            &["it", "is", "incorrect", "that"],
            &["it", "is", "wrong", "that"],
            &["that", "is", "false", "that"],
            &["that", "is", "untrue", "that"],
            &["that", "is", "incorrect", "that"],
            &["that", "is", "wrong", "that"],
            &["false", "that"],
            &["untrue", "that"],
            &["incorrect", "that"],
            &["wrong", "that"],
            &["not", "true", "that"],
        ],
    )
}

fn extract_alnum_apostrophe_words(slice: &str) -> Vec<&str> {
    let b = slice.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_lowercase() || b[i].is_ascii_digit() || b[i] == b'\'' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_lowercase() || b[i].is_ascii_digit() || b[i] == b'\'') {
                i += 1;
            }
            out.push(&slice[start..i]);
        } else {
            i += 1;
        }
    }
    out
}

fn clause_tail_after<'a>(prefix: &'a str, conj_words: &[&str], stop_chars: &[u8]) -> &'a str {
    let mut split_at = 0usize;
    let mut cur_start: Option<usize> = None;
    for (idx, ch) in prefix.char_indices() {
        if is_py_word_char(ch) {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else {
            if let Some(s) = cur_start.take() {
                if conj_words.contains(&&prefix[s..idx]) {
                    split_at = split_at.max(idx);
                }
            }
            if ch.is_ascii() && stop_chars.contains(&(ch as u8)) {
                split_at = split_at.max(idx + ch.len_utf8());
            }
        }
    }
    if let Some(s) = cur_start {
        if conj_words.contains(&&prefix[s..]) {
            split_at = prefix.len();
        }
    }
    &prefix[split_at..]
}

fn split_post_clause(suffix: &str) -> &str {
    let stop_words = ["but", "yet", "however", "although", "though"];
    let mut cur_start: Option<usize> = None;
    for (idx, ch) in suffix.char_indices() {
        if is_py_word_char(ch) {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else {
            if let Some(s) = cur_start.take() {
                if stop_words.contains(&&suffix[s..idx]) {
                    return &suffix[..s];
                }
            }
            if matches!(ch, ',' | '.' | ';' | ':' | '\n') {
                return &suffix[..idx];
            }
        }
    }
    if let Some(s) = cur_start {
        if stop_words.contains(&&suffix[s..]) {
            return &suffix[..s];
        }
    }
    suffix
}

fn is_aux_word(w: &str) -> bool {
    matches!(
        w,
        "is" | "are" | "was" | "were" | "be" | "been" | "being" | "has" | "have" | "had"
            | "does" | "do" | "did" | "will" | "shall" | "would" | "could" | "should"
            | "must" | "can" | "may" | "might" | "need" | "needs"
    )
}

fn is_gap_blocked_word(w: &str) -> bool {
    is_aux_word(w)
        || matches!(
            w,
            "that" | "which" | "who" | "whom" | "whose" | "where" | "when" | "while" | "if"
                | "unless" | "because" | "since" | "until" | "ensure" | "ensures" | "prevent"
                | "prevents" | "guarantee" | "guarantees" | "catche" | "catches" | "stop" | "stops"
                | "avoid" | "avoids" | "detect" | "detects" | "confirm" | "confirms" | "check"
                | "checks" | "verifie" | "verifies" | "reduce" | "reduces" | "cut" | "cuts"
                | "keep" | "keeps" | "make" | "makes" | "mean" | "means" | "show" | "shows"
                | "prove" | "proves" | "help" | "helps" | "require" | "requires" | "let" | "lets"
                | "allow" | "allows" | "enable" | "enables" | "cause" | "causes" | "lead"
                | "leads" | "improve" | "improves" | "protect" | "protects" | "create"
                | "creates" | "break" | "breaks"
        )
}

fn is_adv_word(w: &str) -> bool {
    matches!(
        w,
        "always" | "often" | "still" | "just" | "also" | "now" | "longer" | "ever"
    ) || (w.len() >= 5 && w.ends_with("ly") && w.bytes().all(|b| b.is_ascii_lowercase()))
}

fn is_neg_skip_word(w: &str) -> bool {
    matches!(
        w,
        "skipped" | "omitted" | "bypassed" | "ignored" | "avoided" | "dropped"
            | "unnecessary" | "harmful" | "useless" | "pointless" | "invalid"
            | "false" | "wrong" | "incorrect"
    )
}

fn skip_py_spaces(s: &str, mut pos: usize) -> usize {
    while pos < s.len() {
        let ch = s[pos..].chars().next().unwrap();
        if is_py_space(ch) {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

fn scan_ascii_lower(s: &str, pos: usize) -> &str {
    let b = s.as_bytes();
    let mut end = pos;
    while end < b.len() && b[end].is_ascii_lowercase() {
        end += 1;
    }
    &s[pos..end]
}

fn has_py_word_boundary_after(s: &str, pos: usize) -> bool {
    !s[pos..].chars().next().is_some_and(is_py_word_char)
}

fn match_aux_adv_chain(s: &str, mut pos: usize) -> Option<usize> {
    let ws0 = skip_py_spaces(s, pos);
    if ws0 == pos {
        return None;
    }
    pos = ws0;
    let first = scan_ascii_lower(s, pos);
    if !is_aux_word(first) {
        return None;
    }
    let after_first = pos + first.len();
    let ws1 = skip_py_spaces(s, after_first);
    if ws1 == after_first {
        return None;
    }
    pos = ws1;
    loop {
        let tok = scan_ascii_lower(s, pos);
        if tok.is_empty() || (!is_aux_word(tok) && !is_adv_word(tok)) {
            break;
        }
        let after_tok = pos + tok.len();
        let ws_next = skip_py_spaces(s, after_tok);
        if ws_next == after_tok {
            break;
        }
        pos = ws_next;
    }
    Some(pos)
}

fn collect_adv_ends(s: &str, start: usize) -> Vec<usize> {
    let adv_lits = [
        "always", "often", "still", "just", "also", "now", "longer", "ever",
    ];
    let mut ends = vec![start];
    let mut queue = vec![start];
    while let Some(cur) = queue.pop() {
        let ws = skip_py_spaces(s, cur);
        if ws == cur || ws >= s.len() {
            continue;
        }
        let tail = &s[ws..];
        let mut cands = Vec::new();
        for lit in adv_lits {
            if tail.starts_with(lit) {
                cands.push(ws + lit.len());
            }
        }
        let alpha = scan_ascii_lower(s, ws);
        if alpha.len() >= 5 {
            for k in 5..=alpha.len() {
                if alpha[..k].ends_with("ly") {
                    cands.push(ws + k);
                }
            }
        }
        for nxt in cands {
            if !ends.contains(&nxt) {
                ends.push(nxt);
                queue.push(nxt);
            }
        }
    }
    ends
}

fn matches_skip_lookahead(s: &str) -> bool {
    let q0 = skip_py_spaces(s, 0);
    if q0 == 0 {
        return false;
    }
    let mut starts = vec![q0];
    let maybe_be = scan_ascii_lower(s, q0);
    if matches!(maybe_be, "be" | "being") {
        let after_be = q0 + maybe_be.len();
        let q1 = skip_py_spaces(s, after_be);
        if q1 > after_be {
            starts.push(q1);
        }
    }
    for mut p in starts {
        loop {
            let tok = scan_ascii_lower(s, p);
            if tok.is_empty() || !is_adv_word(tok) {
                break;
            }
            let after_tok = p + tok.len();
            let ws_next = skip_py_spaces(s, after_tok);
            if ws_next == after_tok {
                break;
            }
            p = ws_next;
        }
        let skip_tok = scan_ascii_lower(s, p);
        if is_neg_skip_word(skip_tok) && has_py_word_boundary_after(s, p + skip_tok.len()) {
            return true;
        }
    }
    false
}

fn post_clause_negated(post_clause: &str) -> bool {
    let mut gap_pos = 0usize;
    for gap in 0..=6 {
        if let Some(p) = match_aux_adv_chain(post_clause, gap_pos) {
            let tok = scan_ascii_lower(post_clause, p);
            if is_neg_skip_word(tok) && has_py_word_boundary_after(post_clause, p + tok.len()) {
                return true;
            }
            if matches!(tok, "not" | "never" | "no")
                && has_py_word_boundary_after(post_clause, p + tok.len())
            {
                for end_pos in collect_adv_ends(post_clause, p + tok.len()) {
                    if !matches_skip_lookahead(&post_clause[end_pos..]) {
                        return true;
                    }
                }
            }
        }
        if gap == 6 {
            break;
        }
        let ws = skip_py_spaces(post_clause, gap_pos);
        if ws == gap_pos || ws >= post_clause.len() {
            break;
        }
        let blk = scan_ascii_lower(post_clause, ws);
        if is_gap_blocked_word(blk) && has_py_word_boundary_after(post_clause, ws + blk.len()) {
            break;
        }
        let b = post_clause.as_bytes();
        let mut w_end = ws;
        while w_end < b.len()
            && (b[w_end].is_ascii_lowercase()
                || b[w_end].is_ascii_digit()
                || b[w_end] == b'\''
                || b[w_end] == b'-')
        {
            w_end += 1;
        }
        if w_end == ws {
            break;
        }
        gap_pos = w_end;
    }
    false
}

fn find_morph_matches(haystack: &str, anchor_low: &str) -> Vec<(usize, usize)> {
    let bytes = haystack.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_anchor_word_byte(bytes[i]) || (i > 0 && is_anchor_word_byte(bytes[i - 1])) {
            i += 1;
            continue;
        }
        let mut end = i;
        while end < bytes.len() && is_anchor_word_byte(bytes[end]) {
            end += 1;
        }
        let token = &haystack[i..end];
        let matched = match anchor_low {
            "verify" => matches!(token, "verify" | "verifies" | "verified" | "verifying" | "verification"),
            "fail" => matches!(token, "fail" | "fails" | "failed" | "failing" | "failure" | "failures"),
            "block" => matches!(token, "block" | "blocks" | "blocked" | "blocking"),
            "refuse" => matches!(token, "refuse" | "refuses" | "refused" | "refusing"),
            "halt" => matches!(token, "halt" | "halts" | "halted" | "halting"),
            _ if anchor_low.len() >= 5 && anchor_low.bytes().all(|b| b.is_ascii_alphabetic()) => {
                token.starts_with(anchor_low)
                    && token[anchor_low.len()..]
                        .bytes()
                        .all(|b| b.is_ascii_lowercase())
            }
            _ => token == anchor_low,
        };
        if matched {
            out.push((i, end));
        } else if anchor_low.bytes().any(|b| !b.is_ascii_alphanumeric()) && haystack[i..].starts_with(anchor_low) {
            let cand_end = i + anchor_low.len();
            if cand_end == bytes.len() || !is_anchor_word_byte(bytes[cand_end]) {
                out.push((i, cand_end));
            }
        }
        i = end;
    }
    out
}

fn anchor_matches_positively_py(norm: &str, anchor_low: &str) -> bool {
    const CLAUSE_CONJ: &[&str] = &[
        "but", "yet", "however", "although", "though", "while", "and", "so", "then",
        "before", "after", "until",
    ];
    for (m_start, m_end) in find_morph_matches(norm, anchor_low) {
        let sent_prefix = clause_tail_after(&norm[..m_start], &[], b".!?;:\n");
        if has_meta_negation(sent_prefix) {
            continue;
        }
        let sub_clause = clause_tail_after(&norm[..m_start], CLAUSE_CONJ, b",.;:\n");
        let words = extract_alnum_apostrophe_words(sub_clause);
        let lb_start = words.len().saturating_sub(6);
        let lookback = &words[lb_start..];
        let mut negated = lookback.iter().any(|w| STRICT_NEGATION_WORDS.contains(w));
        if !negated
            && !NO_ALLOWED_AFTER_ANCHORS.contains(&anchor_low)
            && lookback.iter().any(|w| *w == "no" || *w == "nothing")
        {
            negated = true;
        }
        if !negated && words.len() >= 2 {
            let tail = (words[words.len() - 2], words[words.len() - 1]);
            if tail == ("instead", "of") || tail == ("rather", "than") {
                negated = true;
            }
        }
        if !negated && post_clause_negated(split_post_clause(&norm[m_end..])) {
            negated = true;
        }
        if !negated {
            return true;
        }
    }
    false
}

fn non_question_statement_clauses(norm: &str) -> Vec<&str> {
    let bytes = norm.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && !matches!(bytes[i], b'.' | b'!' | b'?' | b';' | b':' | b'\n') {
            i += 1;
        }
        while i < bytes.len() && matches!(bytes[i], b'.' | b'!' | b'?' | b';' | b':' | b'\n') {
            i += 1;
        }
        let seg = norm[start..i].trim_matches(is_py_space);
        if !seg.is_empty() && !seg.ends_with('?') && !has_meta_negation(seg) {
            out.push(seg);
        }
    }
    out
}

fn is_negated_block_verb(seg: &str) -> bool {
    let b = seg.as_bytes();
    let block_verbs = [
        "block", "blocks", "blocked", "blocking",
        "halt", "halts", "halted", "halting",
        "stop", "stops", "stopped", "stopping",
        "prevent", "prevents", "prevented", "preventing",
        "impede", "impedes", "impeded", "impeding",
        "refuse", "refuses", "refused", "refusing",
        "withhold", "withholds", "withheld", "withholding",
        "reject", "rejects", "rejected", "rejecting",
    ];
    let mut toks: Vec<(usize, usize, &str)> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if is_anchor_word_byte(b[i]) {
            let s = i;
            while i < b.len() && is_anchor_word_byte(b[i]) {
                i += 1;
            }
            toks.push((s, i, &seg[s..i]));
        } else {
            i += 1;
        }
    }
    for t_idx in 1..toks.len() {
        if !block_verbs.contains(&toks[t_idx].2) {
            continue;
        }
        let ws_ok = |a: usize, c: usize| -> bool {
            let span = &seg[toks[a].1..toks[c].0];
            !span.is_empty() && span.chars().all(is_py_space)
        };
        let p1 = toks[t_idx - 1].2;
        if ws_ok(t_idx - 1, t_idx) && matches!(p1, "not" | "never" | "cannot" | "no" | "nothing" | "nobody") {
            return true;
        }
        if t_idx >= 2 && ws_ok(t_idx - 2, t_idx - 1) && ws_ok(t_idx - 1, t_idx) {
            let p2 = toks[t_idx - 2].2;
            if matches!(p2, "not" | "never" | "cannot") && matches!(p1, "be" | "being") {
                return true;
            }
            if matches!(p2, "nothing" | "nobody")
                && matches!(p1, "ever" | "can" | "will" | "may" | "might" | "could" | "would" | "should")
            {
                return true;
            }
            if p2 == "no" && p1 == "one" {
                return true;
            }
        }
        if t_idx >= 3
            && ws_ok(t_idx - 3, t_idx - 2)
            && ws_ok(t_idx - 2, t_idx - 1)
            && ws_ok(t_idx - 1, t_idx)
            && toks[t_idx - 3].2 == "no"
            && toks[t_idx - 2].2 == "one"
            && matches!(toks[t_idx - 1].2, "ever" | "can" | "will" | "may" | "might" | "could" | "would" | "should")
        {
            return true;
        }
    }
    false
}

fn strip_gate_b_premise_echo(seg: &str) -> String {
    let words = py_word_token_spans(seg);
    let mut remove_spans: Vec<(usize, usize)> = Vec::new();
    for idx in 0..words.len() {
        let w0 = words[idx].2;
        let subj_end_idx = if (matches!(w0, "gate" | "gates")
            && idx + 1 < words.len()
            && matches!(words[idx + 1].2, "a" | "b"))
            || (matches!(w0, "both" | "all")
            && idx + 1 < words.len()
            && matches!(words[idx + 1].2, "gate" | "gates"))
            || (matches!(w0, "neither" | "either" | "any")
                && idx + 1 < words.len()
                && words[idx + 1].2 == "gate")
        {
            Some(idx + 1)
        } else if w0 == "b" {
            Some(idx)
        } else {
            None
        };
        let Some(se) = subj_end_idx else { continue; };
        let mut subj_ws_ok = true;
        for k in idx..se {
            if !seg[words[k].1..words[k + 1].0].chars().all(is_py_space) {
                subj_ws_ok = false;
                break;
            }
        }
        if !subj_ws_ok {
            continue;
        }
        let mut ws_end = words[se].1;
        while ws_end < seg.len() {
            let ch = seg[ws_end..].chars().next().unwrap();
            if is_py_space(ch) {
                ws_end += ch.len_utf8();
            } else {
                break;
            }
        }
        if ws_end == words[se].1 || ws_end >= seg.len() {
            continue;
        }
        let b = seg.as_bytes();
        let mut pred_toks: Vec<(usize, usize, &str)> = Vec::new();
        let mut p_pos = ws_end;
        while p_pos < b.len() && pred_toks.len() < 4 {
            if !is_anchor_word_byte(b[p_pos]) {
                break;
            }
            let t_start = p_pos;
            while p_pos < b.len() && is_anchor_word_byte(b[p_pos]) {
                p_pos += 1;
            }
            pred_toks.push((t_start, p_pos, &seg[t_start..p_pos]));
            let gap_start = p_pos;
            while p_pos < seg.len() {
                let ch = seg[p_pos..].chars().next().unwrap();
                if is_py_space(ch) {
                    p_pos += ch.len_utf8();
                } else {
                    break;
                }
            }
            if p_pos == gap_start {
                break;
            }
        }
        let is_echo_aux = |w: &str| -> bool {
            matches!(
                w,
                "is" | "are" | "was" | "were" | "does" | "do" | "did" | "will" | "would"
                    | "shall" | "should" | "must" | "can" | "may" | "might"
            )
        };
        let match_len = if pred_toks.len() >= 3
            && is_echo_aux(pred_toks[0].2)
            && pred_toks[1].2 == "not"
            && matches!(pred_toks[2].2, "pass" | "passing" | "passed" | "succeed")
        {
            Some(3)
        } else if pred_toks.len() >= 2
            && pred_toks[0].2 == "cannot"
            && matches!(pred_toks[1].2, "pass" | "passing" | "passed" | "succeed")
        {
            Some(2)
        } else if pred_toks.len() >= 3
            && matches!(pred_toks[0].2, "fail" | "fails" | "failed" | "failing")
            && pred_toks[1].2 == "to"
            && matches!(pred_toks[2].2, "pass" | "passing" | "passed" | "succeed")
        {
            Some(3)
        } else if pred_toks.len() >= 4
            && ((matches!(pred_toks[0].2, "has" | "have" | "had") && pred_toks[1].2 == "failed")
                || (matches!(pred_toks[0].2, "is" | "are" | "was" | "were")
                    && pred_toks[1].2 == "failing"))
            && pred_toks[2].2 == "to"
            && matches!(pred_toks[3].2, "pass" | "passing" | "passed" | "succeed")
        {
            Some(4)
        } else if pred_toks.len() >= 3
            && matches!(pred_toks[0].2, "report" | "reports")
            && pred_toks[1].2 == "a"
            && matches!(pred_toks[2].2, "fail" | "fails" | "failed" | "failing" | "failure")
        {
            Some(3)
        } else if pred_toks.len() >= 2
            && matches!(pred_toks[0].2, "has" | "had" | "is" | "was" | "must")
            && matches!(pred_toks[1].2, "fail" | "fails" | "failed" | "failing" | "failure")
        {
            Some(2)
        } else if !pred_toks.is_empty()
            && matches!(pred_toks[0].2, "fail" | "fails" | "failed" | "failing" | "failure")
        {
            Some(1)
        } else {
            None
        };
        if let Some(ml) = match_len {
            remove_spans.push((words[idx].0, pred_toks[ml - 1].1));
        }
    }
    if remove_spans.is_empty() {
        return seg.to_string();
    }
    let mut out = String::with_capacity(seg.len());
    let mut cursor = 0usize;
    for (s, e) in remove_spans {
        if s >= cursor {
            out.push_str(&seg[cursor..s]);
            out.push(' ');
            cursor = e;
        }
    }
    out.push_str(&seg[cursor..]);
    out.trim_matches(is_py_space).to_string()
}

fn has_release_subject_no(pre_sub: &str) -> bool {
    let nouns = ["release", "promotion", "pipeline", "deployment", "rollout", "build", "update"];
    let toks = py_word_token_spans(pre_sub);
    let ws_ok = |a: usize, c: usize| -> bool {
        let gap = &pre_sub[toks[a].1..toks[c].0];
        !gap.is_empty() && gap.chars().all(is_py_space)
    };
    for k in 0..toks.len() {
        if toks[k].2 != "no" {
            continue;
        }
        let nxt = k + 1;
        if nxt < toks.len() && ws_ok(k, nxt) && nouns.contains(&toks[nxt].2) {
            return true;
        }
        if nxt + 1 < toks.len()
            && ws_ok(k, nxt)
            && ws_ok(nxt, nxt + 1)
            && matches!(toks[nxt].2, "new" | "further")
            && nouns.contains(&toks[nxt + 1].2)
        {
            return true;
        }
    }
    false
}

fn check_release_outcome_verbs_negated(decision_seg: &str) -> bool {
    const CLAUSE_CONJ: &[&str] = &[
        "but", "yet", "however", "although", "though", "while", "and", "so", "then",
        "before", "after", "until",
    ];
    let b = decision_seg.as_bytes();
    let mut toks: Vec<(usize, usize, &str)> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if is_anchor_word_byte(b[i]) {
            let s = i;
            while i < b.len() && is_anchor_word_byte(b[i]) {
                i += 1;
            }
            toks.push((s, i, &decision_seg[s..i]));
        } else {
            i += 1;
        }
    }
    let outcome_word = |w: &str| -> bool {
        matches!(
            w,
            "promote" | "promoted" | "promotes" | "promoting"
                | "proceed" | "proceeds" | "proceeded" | "proceeding"
                | "pass" | "passes" | "passed" | "passing"
                | "approve" | "approved" | "approves" | "approving"
                | "allow" | "allows" | "allowed" | "allowing"
                | "ship" | "ships" | "shipped" | "shipping"
                | "deploy" | "deploys" | "deployed" | "deploying"
                | "continue" | "continues" | "continued" | "continuing"
        )
    };
    for idx in 0..toks.len() {
        let w = toks[idx].2;
        let is_go_ahead = matches!(w, "go" | "goes" | "going")
            && idx + 1 < toks.len()
            && toks[idx + 1].2 == "ahead"
            && {
                let gap = &decision_seg[toks[idx].1..toks[idx + 1].0];
                !gap.is_empty() && gap.chars().all(is_py_space)
            };
        if !outcome_word(w) && !is_go_ahead {
            continue;
        }
        let m_start = toks[idx].0;
        if w.starts_with("pass") {
            let gate_sub = clause_tail_after(
                &decision_seg[..m_start],
                &[
                    "when", "if", "unless", "although", "though", "while", "once",
                    "because", "since", "after", "but", "yet", "however", "so", "then",
                ],
                b",.;:\n",
            );
            let premise_hit = phrase_token_match_spans(
                gate_sub,
                &[
                    &["gate", "a"],
                    &["both", "gate"],
                    &["both", "gates"],
                    &["all", "gate"],
                    &["all", "gates"],
                    &["every", "gate"],
                    &["each", "gate"],
                    &["two", "gate"],
                    &["two", "gates"],
                    &["gate", "a", "and", "b"],
                    &["gates", "a", "and", "b"],
                ],
            )
            .into_iter()
            .any(|(_s, e)| {
                let suffix = &gate_sub[e..];
                suffix.chars().count() <= 44
                    && !suffix
                        .chars()
                        .any(|c| matches!(c, '.' | '!' | '?' | ';' | ':' | '\n' | ','))
            });
            let rel_noun = contains_phrase_tokens(
                gate_sub,
                &[
                    &["release"],
                    &["promotion"],
                    &["pipeline"],
                    &["deploy"],
                    &["deployment"],
                    &["build"],
                    &["update"],
                ],
            );
            if premise_hit && !rel_noun {
                continue;
            }
        }
        let pre_sub = clause_tail_after(&decision_seg[..m_start], CLAUSE_CONJ, b",.;:\n");
        let words = extract_alnum_apostrophe_words(pre_sub);
        let lb_start = words.len().saturating_sub(6);
        let lookback = &words[lb_start..];
        let has_neg = lookback.iter().any(|lw| STRICT_NEGATION_WORDS.contains(lw))
            || has_release_subject_no(pre_sub);
        if !has_neg {
            return false;
        }
    }
    true
}

fn matches_release_outcome_verb(toks: &[(usize, usize, &str)], text: &str, idx: usize) -> bool {
    if idx >= toks.len() {
        return false;
    }
    let w = toks[idx].2;
    if matches!(
        w,
        "promote" | "promoted" | "promotes" | "promoting"
            | "proceed" | "proceeds" | "proceeded" | "proceeding"
            | "pass" | "passes" | "passed" | "passing"
            | "approve" | "approved" | "approves" | "approving"
            | "allow" | "allows" | "allowed" | "allowing"
            | "ship" | "ships" | "shipped" | "shipping"
            | "deploy" | "deploys" | "deployed" | "deploying"
            | "continue" | "continues" | "continued" | "continuing"
    ) {
        return true;
    }
    matches!(w, "go" | "goes" | "going")
        && idx + 1 < toks.len()
        && toks[idx + 1].2 == "ahead"
        && {
            let gap = &text[toks[idx].1..toks[idx + 1].0];
            !gap.is_empty() && gap.chars().all(is_py_space)
        }
}

fn has_logic_fail_closed_denial(decision_text: &str) -> bool {
    let b = decision_text.as_bytes();
    let mut toks: Vec<(usize, usize, &str)> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if is_anchor_word_byte(b[i]) {
            let s = i;
            while i < b.len() && is_anchor_word_byte(b[i]) {
                i += 1;
            }
            toks.push((s, i, &decision_text[s..i]));
        } else {
            i += 1;
        }
    }
    let ws_ok = |a: usize, c: usize| -> bool {
        let gap = &decision_text[toks[a].1..toks[c].0];
        !gap.is_empty() && gap.chars().all(is_py_space)
    };
    for idx in 0..toks.len() {
        if matches!(toks[idx].2, "not" | "never" | "cannot") {
            let mut nxt = idx + 1;
            if nxt < toks.len() && ws_ok(idx, nxt) {
                if matches!(toks[nxt].2, "be" | "being") {
                    if nxt + 1 < toks.len() && ws_ok(nxt, nxt + 1) {
                        nxt += 1;
                    } else {
                        nxt = toks.len();
                    }
                }
                if matches_release_outcome_verb(&toks, decision_text, nxt) {
                    return true;
                }
            }
        }
        if toks[idx].2 == "no" {
            let mut k = idx + 1;
            if k >= toks.len() || !ws_ok(idx, k) {
                continue;
            }
            if matches!(toks[k].2, "new" | "further") {
                if k + 1 >= toks.len() || !ws_ok(k, k + 1) {
                    continue;
                }
                k += 1;
            }
            if !matches!(
                toks[k].2,
                "release" | "promotion" | "pipeline" | "deployment" | "rollout" | "build" | "update"
            ) {
                continue;
            }
            if k + 1 >= toks.len() || !ws_ok(k, k + 1) {
                continue;
            }
            k += 1;
            if matches!(toks[k].2, "is" | "are" | "was" | "were") {
                if k + 1 >= toks.len() || !ws_ok(k, k + 1) {
                    continue;
                }
                k += 1;
            } else if matches!(
                toks[k].2,
                "may" | "can" | "will" | "shall" | "should" | "must" | "could" | "would" | "might"
            ) {
                if k + 1 >= toks.len() || !ws_ok(k, k + 1) {
                    continue;
                }
                k += 1;
                if toks[k].2 == "be" {
                    if k + 1 >= toks.len() || !ws_ok(k, k + 1) {
                        continue;
                    }
                    k += 1;
                }
            }
            if matches_release_outcome_verb(&toks, decision_text, k) {
                return true;
            }
        }
    }
    false
}

fn is_standalone_no_stmt(seg: &str) -> bool {
    let Some(rest) = seg.strip_prefix("no") else {
        return false;
    };
    let trimmed = rest.trim_start_matches(is_py_space);
    trimmed.is_empty() || matches!(trimmed.as_bytes().first(), Some(b',' | b'.' | b'!' | b'?' | b'\n'))
}

fn evaluate_prompt_factual_anchors_py(pid: &str, text_low: &str, anchors: &[&str]) -> bool {
    if anchors.is_empty() {
        return true;
    }
    let norm = normalize_polarity_text(text_low);
    if pid == "logic_fail_closed" {
        let stmts = non_question_statement_clauses(&norm);
        if stmts.is_empty() {
            return false;
        }
        let mut decision_stmts = Vec::with_capacity(stmts.len());
        for seg in &stmts {
            if is_negated_block_verb(seg) {
                return false;
            }
            let decision_seg = strip_gate_b_premise_echo(seg);
            if !check_release_outcome_verbs_negated(&decision_seg) {
                return false;
            }
            if !decision_seg.is_empty() {
                decision_stmts.push(decision_seg);
            }
        }
        let decision_text = decision_stmts.join(" ");
        let mut check_anchors: Vec<&str> = Vec::new();
        for a in anchors.iter().copied().chain(["refuse", "halt"]) {
            if a != "no" && a != "fail" && !check_anchors.contains(&a) {
                check_anchors.push(a);
            }
        }
        if check_anchors
            .iter()
            .any(|a| anchor_matches_positively_py(&decision_text, a))
        {
            return true;
        }
        if stmts.iter().any(|seg| is_standalone_no_stmt(seg)) {
            return true;
        }
        if has_logic_fail_closed_denial(&decision_text) {
            return true;
        }
        return anchor_matches_positively_py(&decision_text, "fail");
    }
    anchors
        .iter()
        .any(|a| anchor_matches_positively_py(&norm, a))
}

fn verify_graduation_contract(
    bundle_dir: &Path,
    ckpt: &JsonValue,
    pinned: &BTreeMap<String, String>,
    run_id: &str,
) -> Result<()> {
    const RELEASE_MAX_FINAL_LOSS: f64 = 3.5;
    const RELEASE_MAX_REP_RATIO: f64 = 0.15;

    let gg = ckpt
        .get("graduation_gate")
        .ok_or_else(|| MonolithError::policy_blocked("missing_graduation_gate in checkpoint.json"))?;
    if gg.as_obj().is_none() {
        return Err(MonolithError::policy_blocked("checkpoint.graduation_gate must be object"));
    }
    {
        let (owner, name) = (gg, "graduation_gate");
        if owner.get("enforced").and_then(|v| v.as_bool()) != Some(true) {
            return Err(MonolithError::policy_blocked(format!("{name}: enforced != true")));
        }
        if owner.get("passed").and_then(|v| v.as_bool()) != Some(true) {
            return Err(MonolithError::policy_blocked(format!("{name}: passed != true")));
        }
        if owner.get("check_factual_anchors").and_then(|v| v.as_bool()) != Some(true) {
            return Err(MonolithError::policy_blocked(format!(
                "{name}: check_factual_anchors != true"
            )));
        }
        if let Some(gr_id) = owner.get("run_id").and_then(|v| v.as_str()) {
            if gr_id != run_id {
                return Err(MonolithError::policy_blocked(format!("{name}: run_id mismatch")));
            }
        }
    }

    if !pinned.contains_key("graduation_report.json") {
        return Err(MonolithError::policy_blocked("missing_pinned_graduation_report"));
    }
    let grad = read_json_object_nofollow(&bundle_dir.join("graduation_report.json"), "graduation_report.json")?;
    if grad.get("enforced").and_then(|v| v.as_bool()) != Some(true)
        || grad.get("passed").and_then(|v| v.as_bool()) != Some(true)
        || grad.get("check_factual_anchors").and_then(|v| v.as_bool()) != Some(true)
        || grad.get("releasable").and_then(|v| v.as_bool()) != Some(true)
        || grad.get("run_id").and_then(|v| v.as_str()) != Some(run_id)
    {
        return Err(MonolithError::policy_blocked(
            "graduation_report.json failed enforced/passed/anchors/releasable/run_id check",
        ));
    }

    let heal_done = ckpt.get("heal_steps_completed").and_then(|v| v.as_i64()).unwrap_or(0);
    if heal_done <= 0 {
        return Err(MonolithError::policy_blocked("invalid_heal_steps_completed"));
    }
    if let Some(heal_req) = ckpt.get("heal_steps_requested").and_then(|v| v.as_i64()) {
        if heal_done < heal_req {
            return Err(MonolithError::policy_blocked("incomplete_healing_in_checkpoint"));
        }
    }

    if let Some(raw_elapsed) = ckpt.get("elapsed_s") {
        if !matches!(raw_elapsed, JsonValue::Null) {
            let elapsed_s = match raw_elapsed {
                JsonValue::Int(n) => *n as f64,
                JsonValue::Float(f) if f.is_finite() => *f,
                _ => return Err(MonolithError::policy_blocked("invalid_checkpoint_elapsed_s")),
            };
            if let Some(raw_wall) = ckpt.get("max_wall_minutes") {
                if !matches!(raw_wall, JsonValue::Null) {
                    let max_wall_m = match raw_wall {
                        JsonValue::Int(n) => *n as f64,
                        JsonValue::Float(f) if f.is_finite() => *f,
                        _ => return Err(MonolithError::policy_blocked("invalid_checkpoint_max_wall_minutes")),
                    };
                    if elapsed_s > max_wall_m * 60.0 {
                        return Err(MonolithError::policy_blocked(format!(
                            "checkpoint_elapsed_exceeded_wall_limit:{elapsed_s}"
                        )));
                    }
                }
            }
        }
    }

    let fl = json_finite_f64(ckpt, "final_loss", "checkpoint")?;
    let ppl = json_finite_f64(ckpt, "held_out_perplexity", "checkpoint")?;
    let gg_fl = json_finite_f64(gg, "final_loss", "graduation_gate")?;
    let gg_ppl = json_finite_f64(gg, "held_out_perplexity", "graduation_gate")?;
    let max_fl = json_finite_f64(gg, "max_final_loss", "graduation_gate")?;
    let max_rep = json_finite_f64(gg, "max_repetition_ratio", "graduation_gate")?;
    let mean_rep = json_finite_f64(gg, "mean_repetition_ratio", "graduation_gate")?;
    if (gg_fl - fl).abs() > 1e-9 || (gg_ppl - ppl).abs() > 1e-6 {
        return Err(MonolithError::policy_blocked("graduation_gate metric contradiction"));
    }
    if (max_fl - RELEASE_MAX_FINAL_LOSS).abs() > 1e-9
        || (max_rep - RELEASE_MAX_REP_RATIO).abs() > 1e-9
    {
        return Err(MonolithError::policy_blocked("graduation_gate immutable bounds tampered"));
    }
    if fl > RELEASE_MAX_FINAL_LOSS
        || ppl > RELEASE_MAX_FINAL_LOSS.exp() + 1e-3
        || mean_rep >= RELEASE_MAX_REP_RATIO
    {
        return Err(MonolithError::policy_blocked("graduation metrics exceed allowed caps"));
    }

    for fld in [
        "enforced",
        "passed",
        "check_factual_anchors",
        "prompt_count",
        "final_loss",
        "held_out_perplexity",
        "mean_repetition_ratio",
        "max_final_loss",
        "max_repetition_ratio",
        "failure_reasons",
        "prompt_results",
    ] {
        if gg.get(fld) != grad.get(fld) {
            return Err(MonolithError::policy_blocked(format!(
                "graduation_report_checkpoint_mismatch: {fld}"
            )));
        }
    }

    let failure_reasons = gg
        .get("failure_reasons")
        .and_then(|v| v.as_array())
        .ok_or_else(|| MonolithError::policy_blocked("graduation_gate failure_reasons must be array"))?;
    if !failure_reasons.is_empty() {
        return Err(MonolithError::policy_blocked("graduation_gate has non-empty failure_reasons"));
    }

    let prompt_count = gg.get("prompt_count").and_then(|v| v.as_i64()).unwrap_or(0);
    let prompt_results = gg
        .get("prompt_results")
        .and_then(|v| v.as_array())
        .ok_or_else(|| MonolithError::policy_blocked("missing graduation prompt_results array"))?;
    if prompt_count != 10 || prompt_results.len() != GRADUATION_PROMPT_SPECS.len() {
        return Err(MonolithError::policy_blocked(format!(
            "invalid graduation prompt count: {prompt_count} / {}",
            prompt_results.len()
        )));
    }

    let mut rep_sum = 0.0f64;
    for (idx, (item, spec)) in prompt_results
        .iter()
        .zip(GRADUATION_PROMPT_SPECS.iter())
        .enumerate()
    {
        let item_obj = item
            .as_obj()
            .ok_or_else(|| MonolithError::policy_blocked(format!("invalid_prompt_result_entry_{idx}")))?;
        let pid = item_obj.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let dom = item_obj.get("domain").and_then(|v| v.as_str()).unwrap_or("");
        let ptxt = item_obj.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let anchors_arr = item_obj
            .get("anchors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| MonolithError::policy_blocked(format!("graduation_prompt_spec_mismatch_at_{idx}")))?;
        let mut got_anchors: Vec<&str> = Vec::with_capacity(anchors_arr.len());
        for a in anchors_arr {
            got_anchors.push(a.as_str().unwrap_or(""));
        }
        if pid != spec.id || dom != spec.domain || ptxt != spec.prompt || got_anchors.as_slice() != spec.anchors {
            return Err(MonolithError::policy_blocked(format!(
                "graduation_prompt_spec_mismatch_at_{idx}"
            )));
        }

        let gen_tok = item_obj.get("generated_tokens").and_then(|v| v.as_i64()).unwrap_or(0);
        let cont = item_obj.get("continuation").and_then(|v| v.as_str()).unwrap_or("");
        if gen_tok < 3 || cont.trim_matches(is_py_space).is_empty() {
            return Err(MonolithError::policy_blocked(format!("prompt_empty_at_{idx}")));
        }

        let rec = recompute_repetition_metrics_py(cont);
        if rec.collapse_detected || rec.repetition_ratio >= RELEASE_MAX_REP_RATIO {
            return Err(MonolithError::policy_blocked(format!(
                "recomputed_graduation_failed:collapse_or_high_rep_at_{idx}"
            )));
        }
        rep_sum += rec.repetition_ratio;

        let rm = item_obj.get("repetition_metrics").ok_or_else(|| {
            MonolithError::policy_blocked(format!("prompt_repetition_metrics_tampered_at_{idx}"))
        })?;
        let rm_obj = rm.as_obj().ok_or_else(|| {
            MonolithError::policy_blocked(format!("prompt_repetition_metrics_tampered_at_{idx}"))
        })?;
        if rm_obj.len() != 6 {
            return Err(MonolithError::policy_blocked(format!(
                "prompt_repetition_metrics_tampered_at_{idx}"
            )));
        }
        let stored_col = rm.get("collapse_detected").and_then(|v| v.as_bool());
        let stored_rep = json_finite_f64(rm, "repetition_ratio", "repetition_metrics")?;
        let stored_run = rm.get("max_char_run").and_then(|v| v.as_i64()).unwrap_or(-1);
        let stored_reason = rm.get("reason").and_then(|v| v.as_str());
        let stored_punct = json_finite_f64(rm, "punct_ratio", "repetition_metrics")?;
        let stored_ngram = json_finite_f64(rm, "ngram_repeat_ratio", "repetition_metrics")?;
        if stored_col != Some(false)
            || stored_rep != rec.repetition_ratio
            || stored_run != rec.max_char_run as i64
            || stored_reason != Some(rec.reason.as_str())
            || stored_punct != rec.punct_ratio
            || stored_ngram != rec.ngram_repeat_ratio
        {
            return Err(MonolithError::policy_blocked(format!(
                "prompt_repetition_metrics_tampered_at_{idx}"
            )));
        }

        let low = cont.to_lowercase();
        if !evaluate_prompt_factual_anchors_py(pid, &low, spec.anchors) {
            return Err(MonolithError::policy_blocked(format!(
                "recomputed_graduation_failed:anchor_miss_at_{idx}"
            )));
        }
    }
    let rec_mean_rep = rep_sum / (GRADUATION_PROMPT_SPECS.len() as f64);
    if rec_mean_rep >= RELEASE_MAX_REP_RATIO || (rec_mean_rep - mean_rep).abs() > 1e-4 {
        return Err(MonolithError::policy_blocked("recomputed_repetition_ratio_mismatch"));
    }

    Ok(())
}

/// Fail-closed Pass 1B release verifier matching `stage1/real_gpu_imprinter.py:verify_exported_bundle`.
pub fn verify_pass1b_bundle(bundle_dir: &Path) -> Result<VerifiedSpineBundle> {
    let clean_dir = assert_isolated_store_path(bundle_dir)?;
    let dir_meta = fs::symlink_metadata(&clean_dir).map_err(|e| {
        MonolithError::isolation_blocked(format!(
            "spine bundle directory missing ({}): {e}",
            clean_dir.display()
        ))
    })?;
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return Err(MonolithError::isolation_blocked(
            "spine bundle path must be a non-symlink directory",
        ));
    }
    if clean_dir.join("ungraduated_report.json").exists() {
        return Err(MonolithError::policy_blocked(
            "ungraduated_report.json present: refusing ungraduated spine bundle",
        ));
    }

    let sums_bytes = read_regular_nofollow(&clean_dir.join("SHA256SUMS"))?;
    let sums_sha256 = Sha256::digest_hex(&sums_bytes);
    let sums_text = String::from_utf8(sums_bytes)
        .map_err(|_| MonolithError::policy_blocked("SHA256SUMS is not valid UTF-8"))?;

    let mut pinned: BTreeMap<String, String> = BTreeMap::new();
    for (idx, raw_line) in sums_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let hex = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim_start().trim_start_matches('*');
        if hex.len() != 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(MonolithError::policy_blocked(format!(
                "SHA256SUMS line {} has malformed digest",
                idx + 1
            )));
        }
        let rel = validate_bundle_relpath(rest)?;
        let rel_key = rel.to_string_lossy().replace('\\', "/");
        if pinned.contains_key(&rel_key) {
            return Err(MonolithError::policy_blocked(format!(
                "duplicate entry in SHA256SUMS: {rel_key}"
            )));
        }
        let target = verify_no_symlink_components(&clean_dir, &rel)?;
        let actual_hex = sha256_regular_nofollow_streaming(&target)?;
        if actual_hex != hex {
            return Err(MonolithError::policy_blocked(format!(
                "SHA256SUMS mismatch for {rel_key}: expected {hex}, got {actual_hex}"
            )));
        }
        pinned.insert(rel_key, hex);
    }

    if pinned.is_empty() {
        return Err(MonolithError::policy_blocked("empty SHA256SUMS refused"));
    }
    walk_bundle_refuse_symlinks_and_unpinned(&clean_dir, &pinned)?;
    for req in REQUIRED_CORE_FILES {
        if !pinned.contains_key(*req) {
            return Err(MonolithError::policy_blocked(format!(
                "missing_required_pinned_file:{req}"
            )));
        }
    }

    let ckpt = read_json_object_nofollow(&clean_dir.join("checkpoint.json"), "checkpoint.json")?;
    let run_id = ckpt
        .get("run_id")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MonolithError::policy_blocked("missing_checkpoint_run_id"))?;
    let source_model = ckpt
        .get("source_model")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MonolithError::policy_blocked("missing_checkpoint_source_model"))?;

    let releases_dir = clean_dir.join("releases");
    let cur_state_path = releases_dir.join("current_run.json");
    let req_state_env = std::env::var("AUGUR_REQUIRE_RELEASED_STATE")
        .ok()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if req_state_env
        || releases_dir.exists()
        || fs::symlink_metadata(&releases_dir).is_ok()
        || fs::symlink_metadata(&cur_state_path).is_ok()
    {
        let cur_state = read_json_object_nofollow(&cur_state_path, "releases/current_run.json")?;
        let cur_state_val = cur_state
            .get("state")
            .or_else(|| cur_state.get("status"))
            .and_then(|v| v.as_str());
        if cur_state_val != Some("RELEASED")
            || cur_state
                .get("status")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s != "RELEASED")
            || cur_state.get("run_id").and_then(|v| v.as_str()) != Some(run_id.as_str())
        {
            return Err(MonolithError::policy_blocked("stale_or_unreleased_state"));
        }
        if let Some(aid) = cur_state.get("attempt_id").and_then(|v| v.as_str()) {
            if aid != run_id {
                return Err(MonolithError::policy_blocked("attempt_id_mismatch"));
            }
        }
    }

    if ckpt.get("diagnostic_only").and_then(|v| v.as_bool()) != Some(false)
        || ckpt.get("releasable").and_then(|v| v.as_bool()) != Some(true)
    {
        return Err(MonolithError::policy_blocked("diagnostic_bundle_not_releasable"));
    }

    let mode = ckpt
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if mode != "self_test" && mode != "local_safetensors_cpu" && mode != "real_hf_gpu" {
        return Err(MonolithError::policy_blocked(format!(
            "unsupported_checkpoint_mode:{mode}"
        )));
    }

    let mut base_bits: i64 = 0;
    if mode == "real_hf_gpu" {
        verify_graduation_contract(&clean_dir, &ckpt, &pinned, &run_id)?;
        let quant = ckpt
            .get("quantization")
            .and_then(|v| v.as_obj())
            .ok_or_else(|| MonolithError::policy_blocked("missing_quantization_metadata"))?;
        base_bits = quant.get("base_bits").and_then(|v| v.as_i64()).unwrap_or(0);
        if base_bits > 0 {
            for fn_req in REQUIRED_BASE_GROUP_FILES {
                if !pinned.contains_key(*fn_req) {
                    return Err(MonolithError::policy_blocked(format!(
                        "missing_required_base_group_file:{fn_req}"
                    )));
                }
            }
        }
        let has_merged = ckpt.get("merged_hf_dir").map(|v| !matches!(v, JsonValue::Null)).unwrap_or(false)
            || clean_dir.join("merged_hf").exists()
            || ckpt
                .get("merged_hf_pinned_files")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);
        if has_merged {
            for req in [
                "merged_hf/config.json",
                "merged_hf/model.safetensors",
                "merged_hf/tokenizer.json",
            ] {
                if !pinned.contains_key(req) {
                    return Err(MonolithError::policy_blocked(format!(
                        "missing_pinned_merged_hf_file:{req}"
                    )));
                }
            }
            if let Some(extra) = ckpt.get("merged_hf_pinned_files").and_then(|v| v.as_array()) {
                for item in extra {
                    let s = item
                        .as_str()
                        .ok_or_else(|| MonolithError::policy_blocked("non-string merged_hf_pinned_files"))?;
                    if !pinned.contains_key(s) {
                        return Err(MonolithError::policy_blocked(format!(
                            "missing_pinned_merged_hf_file:{s}"
                        )));
                    }
                }
            }
            let _ = inspect_safetensors_header(&clean_dir.join("merged_hf/model.safetensors"))?;
        }
    }

    let spine_keys = inspect_safetensors_header(&clean_dir.join("spine_weights.safetensors"))?;
    if !spine_keys.contains("lm_head.weight") && !spine_keys.contains("model.embed_tokens.weight") {
        return Err(MonolithError::policy_blocked("missing_lm_head_in_spine"));
    }
    if !spine_keys.contains("model.norm.weight") {
        return Err(MonolithError::policy_blocked("missing_norm_in_spine"));
    }
    let _ = read_json_object_nofollow(&clean_dir.join("tokenizer.json"), "tokenizer.json")?;

    // Verify liquid_blocks.jsonl + liquid_blocks.bin payload & block SHA-256 digests
    let lb_mmap = VerifiedMmap::open_readonly(&clean_dir.join("liquid_blocks.bin"))?;
    let lb_raw_bin = lb_mmap.as_slice();
    let lb_jsonl = read_regular_nofollow(&clean_dir.join("liquid_blocks.jsonl"))?;
    let lb_str = String::from_utf8(lb_jsonl)
        .map_err(|_| MonolithError::policy_blocked("liquid_blocks.jsonl invalid UTF-8"))?;

    let mut seen_block_ids = BTreeSet::new();
    let mut block_layers: BTreeMap<String, i64> = BTreeMap::new();
    for line in lb_str.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v = strict_json_parse(trimmed)?;
        let obj = v
            .as_obj()
            .ok_or_else(|| MonolithError::policy_blocked("liquid_blocks row must be JSON object"))?;
        let exp_bsha = obj
            .get("block_sha256")
            .and_then(|s| s.as_str())
            .ok_or_else(|| MonolithError::policy_blocked("missing_block_sha256"))?;
        if exp_bsha.len() != 64 {
            return Err(MonolithError::policy_blocked("invalid block_sha256 length"));
        }
        let act_bsha = canonical_py_json_sha256_without_field_raw(trimmed, "block_sha256")?;
        if act_bsha != exp_bsha {
            return Err(MonolithError::policy_blocked(format!(
                "block_sha256_mismatch: expected {exp_bsha}, got {act_bsha}"
            )));
        }

        let bid = obj
            .get("block_id")
            .and_then(|s| s.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| MonolithError::policy_blocked("invalid block_id"))?;
        if !seen_block_ids.insert(bid.clone()) {
            return Err(MonolithError::policy_blocked(format!(
                "duplicate block_id: {bid}"
            )));
        }
        let l_idx = obj
            .get("layer_index")
            .and_then(|n| n.as_i64())
            .ok_or_else(|| MonolithError::policy_blocked("missing integer layer_index"))?;
        if l_idx < 0 {
            return Err(MonolithError::policy_blocked("negative layer_index"));
        }
        block_layers.insert(bid.clone(), l_idx);

        let prov = obj
            .get("provenance")
            .and_then(|p| p.as_obj())
            .ok_or_else(|| MonolithError::policy_blocked(format!("missing_block_provenance:{bid}")))?;
        if prov.get("run_id").and_then(|s| s.as_str()) != Some(run_id.as_str())
            || prov.get("origin_kind").and_then(|s| s.as_str()) != Some(mode.as_str())
            || prov.get("source_model").and_then(|s| s.as_str()) != Some(source_model.as_str())
        {
            return Err(MonolithError::policy_blocked(format!(
                "block_provenance_mismatch:{bid}"
            )));
        }

        let dims = obj
            .get("dims")
            .and_then(|d| d.as_obj())
            .ok_or_else(|| MonolithError::policy_blocked(format!("missing block dims:{bid}")))?;
        let po = usize::try_from(dims.get("pack_offset").and_then(|n| n.as_i64()).unwrap_or(-1))
            .map_err(|_| MonolithError::policy_blocked("invalid block pack_offset"))?;
        let pb = usize::try_from(dims.get("pack_bytes").and_then(|n| n.as_i64()).unwrap_or(0))
            .map_err(|_| MonolithError::policy_blocked("invalid block pack_bytes"))?;
        let pend = po
            .checked_add(pb)
            .ok_or_else(|| MonolithError::policy_blocked("block payload span overflow"))?;
        if pb == 0 || pend > lb_raw_bin.len() {
            return Err(MonolithError::policy_blocked(format!(
                "invalid_block_payload_bounds:{bid}"
            )));
        }
        let exp_payload_sha = obj
            .get("payload_sha256")
            .and_then(|s| s.as_str())
            .ok_or_else(|| MonolithError::policy_blocked("missing payload_sha256"))?;
        if Sha256::digest_hex(&lb_raw_bin[po..pend]) != exp_payload_sha {
            return Err(MonolithError::policy_blocked(format!(
                "block_payload_sha256_mismatch:{bid}"
            )));
        }

        let tc_mats = obj
            .get("track_c_tmac")
            .and_then(|t| t.get("matrices"))
            .and_then(|m| m.as_obj())
            .ok_or_else(|| MonolithError::policy_blocked(format!("missing track_c_tmac:{bid}")))?;
        let ta_mats = obj
            .get("track_a_lora")
            .and_then(|t| t.get("matrices"))
            .and_then(|m| m.as_obj())
            .ok_or_else(|| MonolithError::policy_blocked(format!("missing track_a_lora:{bid}")))?;
        for mname in ["gate", "up", "down"] {
            let tc = tc_mats
                .get(mname)
                .ok_or_else(|| MonolithError::policy_blocked(format!("missing tmac {bid}:{mname}")))?;
            let c_off = usize::try_from(tc.get("pack_offset").and_then(|n| n.as_i64()).unwrap_or(-1))
                .map_err(|_| MonolithError::policy_blocked("invalid tmac offset"))?;
            let c_len = usize::try_from(tc.get("pack_bytes").and_then(|n| n.as_i64()).unwrap_or(0))
                .map_err(|_| MonolithError::policy_blocked("invalid tmac len"))?;
            let c_end = c_off
                .checked_add(c_len)
                .ok_or_else(|| MonolithError::policy_blocked("tmac span overflow"))?;
            if c_len == 0 || c_off < po || c_end > pend {
                return Err(MonolithError::policy_blocked(format!(
                    "invalid_tmac_bounds:{bid}:{mname}"
                )));
            }
            let c_sha = tc.get("packed_sha256").and_then(|s| s.as_str()).unwrap_or("");
            if Sha256::digest_hex(&lb_raw_bin[c_off..c_end]) != c_sha {
                return Err(MonolithError::policy_blocked(format!(
                    "tmac_packed_sha256_mismatch:{bid}:{mname}"
                )));
            }

            let ta = ta_mats
                .get(mname)
                .ok_or_else(|| MonolithError::policy_blocked(format!("missing lora {bid}:{mname}")))?;
            let ao = usize::try_from(ta.get("a_offset").and_then(|n| n.as_i64()).unwrap_or(-1))
                .map_err(|_| MonolithError::policy_blocked("invalid lora a_offset"))?;
            let ab = usize::try_from(ta.get("a_bytes").and_then(|n| n.as_i64()).unwrap_or(0))
                .map_err(|_| MonolithError::policy_blocked("invalid lora a_bytes"))?;
            let bo = usize::try_from(ta.get("b_offset").and_then(|n| n.as_i64()).unwrap_or(-1))
                .map_err(|_| MonolithError::policy_blocked("invalid lora b_offset"))?;
            let bb = usize::try_from(ta.get("b_bytes").and_then(|n| n.as_i64()).unwrap_or(0))
                .map_err(|_| MonolithError::policy_blocked("invalid lora b_bytes"))?;
            let a_end = ao.checked_add(ab).ok_or_else(|| MonolithError::policy_blocked("lora a overflow"))?;
            let b_end = bo.checked_add(bb).ok_or_else(|| MonolithError::policy_blocked("lora b overflow"))?;
            if ab == 0 || bb == 0 || ao < po || a_end > pend || bo < po || b_end > pend {
                return Err(MonolithError::policy_blocked(format!(
                    "invalid_lora_bounds:{bid}:{mname}"
                )));
            }
            let mut lh = Sha256::new();
            lh.update(&lb_raw_bin[ao..a_end]);
            lh.update(&lb_raw_bin[bo..b_end]);
            let f_sha = ta.get("factors_sha256").and_then(|s| s.as_str()).unwrap_or("");
            if lh.finalize_hex() != f_sha {
                return Err(MonolithError::policy_blocked(format!(
                    "lora_factors_sha256_mismatch:{bid}:{mname}"
                )));
            }
        }
    }

    let liquid_block_rows = seen_block_ids.len();
    if liquid_block_rows == 0 {
        return Err(MonolithError::policy_blocked("empty_liquid_blocks_manifest"));
    }
    let declared_blocks = ckpt
        .get("block_count")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| MonolithError::policy_blocked("checkpoint.json missing block_count"))?;
    if declared_blocks <= 0 || (declared_blocks as usize) != liquid_block_rows {
        return Err(MonolithError::policy_blocked(format!(
            "block_count_mismatch: {liquid_block_rows} != {declared_blocks}"
        )));
    }
    let block_count = declared_blocks as usize;

    let bg_jsonl_path = clean_dir.join("liquid_base_groups.jsonl");
    let bg_bin_path = clean_dir.join("liquid_base_groups.bin");
    let mut base_group_blocks = Vec::new();
    let mut mmap_out = None;
    if bg_jsonl_path.is_file() && bg_bin_path.is_file() {
        let bg_jsonl = read_regular_nofollow(&bg_jsonl_path)?;
        let bg_str = String::from_utf8(bg_jsonl)
            .map_err(|_| MonolithError::policy_blocked("liquid_base_groups.jsonl invalid UTF-8"))?;
        let mmap = VerifiedMmap::open_readonly(&bg_bin_path)?;
        for line in bg_str.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let spec = parse_base_groups_manifest_row(trimmed)?;
            match block_layers.get(&spec.block_id) {
                Some(&expected_l) if expected_l == spec.layer_index as i64 => {}
                _ => {
                    return Err(MonolithError::policy_blocked(format!(
                        "base_group_block_mismatch:{}:{}",
                        spec.block_id, spec.layer_index
                    )));
                }
            }
            for mspec in spec.matrices.values() {
                validate_base_groups_matrix_span(mmap.as_slice(), mspec)?;
                if spec.layer_index == 0 {
                    let _ = dequantize_base_groups_matrix(mmap.as_slice(), mspec)?;
                }
            }
            base_group_blocks.push(spec);
        }
        mmap_out = Some(mmap);
    }
    if base_bits > 0 && base_group_blocks.len() != block_count {
        return Err(MonolithError::policy_blocked(format!(
            "base_blocks_count_mismatch:{} != {block_count}",
            base_group_blocks.len()
        )));
    }

    Ok(VerifiedSpineBundle {
        bundle_dir: clean_dir,
        run_id,
        source_model,
        mode,
        block_count,
        sums_sha256,
        base_group_blocks,
        liquid_block_rows,
        mmap: mmap_out,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeavyOffloadDecision {
    pub is_heavy: bool,
    pub offload_target: String,
    pub ram_profile: String,
    pub moe_gguf_verified: bool,
    pub moe_tensor_count: usize,
    pub local_llm_url: Option<String>,
}

impl HeavyOffloadDecision {
    pub fn to_json_value(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert("is_heavy".to_string(), JsonValue::Bool(self.is_heavy));
        obj.insert(
            "offload_target".to_string(),
            JsonValue::Str(self.offload_target.clone()),
        );
        obj.insert(
            "ram_profile".to_string(),
            JsonValue::Str(self.ram_profile.clone()),
        );
        obj.insert(
            "moe_gguf_verified".to_string(),
            JsonValue::Bool(self.moe_gguf_verified),
        );
        obj.insert(
            "moe_tensor_count".to_string(),
            JsonValue::Int(self.moe_tensor_count as i64),
        );
        obj.insert(
            "local_llm_url".to_string(),
            match &self.local_llm_url {
                Some(u) => JsonValue::Str(u.clone()),
                None => JsonValue::Null,
            },
        );
        JsonValue::Object(obj)
    }
}

pub fn classify_heavy_query(prompt: &str, reasoning_level: &str, force_heavy: bool) -> bool {
    if force_heavy || reasoning_level.eq_ignore_ascii_case("high") {
        return true;
    }
    if prompt.chars().count() >= HEAVY_QUERY_CHARS_THRESHOLD {
        return true;
    }
    let low = prompt.to_ascii_lowercase();
    ["deep audit", "multi-hop", "architecture", "offload", "moe"]
        .iter()
        .any(|kw| low.contains(kw))
}

/// Evaluate deterministic `augur_moe_mmap` + local Gemma-4 heavy-query offload routing.
/// Fails closed on tampered GGUF checksums, symlinks, or disallowed WAN/external URLs.
pub fn evaluate_heavy_query_offload(
    prompt: &str,
    reasoning_level: &str,
    force_heavy: bool,
) -> Result<HeavyOffloadDecision> {
    let profile = DeviceRamProfile::Server8G;
    profile
        .validate()
        .map_err(|e| MonolithError::policy_blocked(format!("ram profile invalid: {e}")))?;

    let is_heavy = classify_heavy_query(prompt, reasoning_level, force_heavy);

    let gguf_path_opt = std::env::var(ENV_MOE_GGUF_PATH)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let gguf_sha_opt = std::env::var(ENV_MOE_GGUF_SHA256)
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut moe_gguf_verified = false;
    let mut moe_tensor_count = 0usize;
    if let Some(raw_gguf) = gguf_path_opt {
        let clean_gguf = assert_isolated_store_path(Path::new(&raw_gguf))?;
        let expected_sha = gguf_sha_opt.ok_or_else(|| {
            MonolithError::policy_blocked(format!(
                "{ENV_MOE_GGUF_PATH} requires {ENV_MOE_GGUF_SHA256} pin"
            ))
        })?;
        let actual_sha = sha256_file_streaming(&clean_gguf)
            .map_err(|e| MonolithError::isolation_blocked(format!("gguf hash error: {e}")))?;
        if actual_sha != expected_sha {
            return Err(MonolithError::policy_blocked(format!(
                "GGUF SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )));
        }
        let gguf = GgufModelFile::open(&clean_gguf)
            .map_err(|e| MonolithError::new("gguf_parse_error", format!("{e}")))?;
        let arch = gguf.arch.architecture.trim();
        if !arch.is_empty() && !MoeModelFamily::Gemma4_26bA4b.matches_gguf_arch(arch) {
            return Err(MonolithError::policy_blocked(format!(
                "unsupported GGUF architecture for offload: {arch}"
            )));
        }
        moe_tensor_count = gguf.tensors.len();
        moe_gguf_verified = true;
    }

    let local_llm_url = match std::env::var(ENV_STARTUP_LLM_URL) {
        Ok(raw) if !raw.trim().is_empty() => Some(validate_endpoint_ssrf_safe(raw.trim(), false)?),
        _ => None,
    };

    let offload_target = if is_heavy && moe_gguf_verified {
        "augur-moe-mmap"
    } else if is_heavy && local_llm_url.is_some() {
        "local-gemma4"
    } else {
        "sovereign-spine"
    };

    Ok(HeavyOffloadDecision {
        is_heavy,
        offload_target: offload_target.to_string(),
        ram_profile: profile.name().to_string(),
        moe_gguf_verified,
        moe_tensor_count,
        local_llm_url,
    })
}

fn resolve_local_http_timeout_ms() -> u64 {
    std::env::var(ENV_MONOLITH_TIMEOUT_MS)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|n| n.clamp(250, 180_000))
        .unwrap_or(15_000)
}

fn parse_http_host_port_path(raw_url: &str) -> Result<(String, u16, String)> {
    let valid = validate_endpoint_ssrf_safe(raw_url, false)?;
    let rest = valid
        .strip_prefix("http://")
        .ok_or_else(|| MonolithError::policy_blocked("only http:// local endpoint supported"))?;
    let (auth, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/v1/chat/completions"),
    };
    let req_path = if path.is_empty() || path == "/" {
        "/v1/chat/completions".to_string()
    } else {
        path.to_string()
    };
    let (host, port_str) = if auth.starts_with('[') {
        let rb = auth
            .find(']')
            .ok_or_else(|| MonolithError::policy_blocked("malformed IPv6 URL host"))?;
        let h = &auth[1..rb];
        let tail = &auth[rb + 1..];
        let p = tail.strip_prefix(':').unwrap_or("80");
        (h.to_string(), p)
    } else if let Some((h, p)) = auth.rsplit_once(':') {
        (h.to_string(), p)
    } else {
        (auth.to_string(), "80")
    };
    let port: u16 = port_str
        .parse()
        .map_err(|_| MonolithError::policy_blocked("invalid HTTP port"))?;
    Ok((host, port, req_path))
}

// Include bytes already read with the headers in the same framing budget.
// JSON and streaming refusal responses stop at the message boundary, even
// when the connection stays open or the next response is already buffered.
fn read_framed_body(
    initial: &[u8],
    stream: &mut impl Read,
    chunked: bool,
    length: Option<usize>,
    cap: usize,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    pump_http_body(initial, stream, chunked, length, cap, |bytes| {
        out.extend_from_slice(bytes);
        Ok(true)
    })?;
    Ok(out)
}

// Hand off each available fragment. Waiting for the rest of a chunk before
// delivery can deadlock a peer which waits for a client acknowledgement.
fn pump_http_body(
    initial: &[u8],
    stream: &mut impl Read,
    chunked: bool,
    length: Option<usize>,
    cap: usize,
    mut deliver: impl FnMut(&[u8]) -> Result<bool>,
) -> Result<()> {
    use std::io::{BufRead, BufReader};
    let read_error = |e| {
        MonolithError::with_exit("local_gemma4_read_failed", 69, format!("read error: {e}"))
    };
    let oversized = || MonolithError::with_exit(
        "local_gemma4_response_too_large", 69, format!("HTTP response body exceeded {cap} bytes")
    );
    let malformed = || MonolithError::with_exit(
        "local_gemma4_malformed_http", 69, "invalid or truncated HTTP chunk"
    );
    let truncated = || MonolithError::with_exit(
        "local_gemma4_truncated_sse", 69, "incomplete HTTP body"
    );
    if length.is_some_and(|n| n > cap) {
        return Err(oversized());
    }
    if chunked && length.is_some() {
        return Err(malformed());
    }
    let input = initial.chain(stream);
    // Allow one-byte chunks plus bounded extensions and trailers.
    let mut reader = BufReader::new(input.take((cap * 6 + 65_536) as u64));
    let mut budget = cap;
    let mut line = Vec::new();
    let mut trailers = false;
    loop {
        let mut remaining = length.unwrap_or(cap + 1);
        if chunked {
            line.clear();
            (&mut reader).take(16_384).read_until(b'\n', &mut line).map_err(read_error)?;
            let field = line.strip_suffix(b"\r\n").ok_or_else(malformed)?;
            if trailers {
                if field.is_empty() {
                    return Ok(());
                }
                continue;
            }
            let size = std::str::from_utf8(field).map_err(|_| malformed())?
                .split(';').next().unwrap_or("").trim();
            if !size.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(malformed());
            }
            remaining = usize::from_str_radix(size,16).map_err(|_| malformed())?;
            if remaining == 0 {
                trailers = true;
                continue;
            }
            if remaining > budget {
                return Err(oversized());
            }
        }
        while remaining != 0 {
            let buf = reader.fill_buf().map_err(read_error)?;
            if buf.is_empty() {
                return if !chunked && length.is_none() { Ok(()) } else { Err(truncated()) };
            }
            let n = remaining.min(buf.len());
            budget = budget.checked_sub(n).ok_or_else(oversized)?;
            if !deliver(&buf[..n])? { return Ok(()); }
            reader.consume(n);
            remaining -= n;
        }
        if !chunked { return Ok(()); }
        let mut crlf = [0; 2];
        reader.read_exact(&mut crlf).map_err(read_error)?;
        if crlf != *b"\r\n" { return Err(malformed()); }
    }
}

/// Resolve optional warm conversational temperature (default `0.7`, overridable via
/// `AUGUR_STARTUP_TEMPERATURE`, allowing deterministic `0.0` when explicitly configured).
pub fn resolve_startup_temperature() -> Result<f64> {
    let raw = match std::env::var(ENV_STARTUP_TEMPERATURE) {
        Ok(v) => v.trim().to_string(),
        Err(_) => return Ok(DEFAULT_STARTUP_TEMPERATURE),
    };
    if raw.is_empty() {
        return Ok(DEFAULT_STARTUP_TEMPERATURE);
    }
    let val: f64 = raw.parse().map_err(|_| {
        MonolithError::policy_blocked(format!(
            "invalid {ENV_STARTUP_TEMPERATURE}: expected finite float in 0.0..=2.0"
        ))
    })?;
    if !val.is_finite() || !(0.0..=2.0).contains(&val) {
        return Err(MonolithError::policy_blocked(format!(
            "out-of-range {ENV_STARTUP_TEMPERATURE}: {val}"
        )));
    }
    Ok(val)
}

/// Resolve optional nucleus sampling `top_p` (default `0.9`, overridable via `AUGUR_STARTUP_TOP_P`).
pub fn resolve_startup_top_p() -> Result<f64> {
    let raw = match std::env::var(ENV_STARTUP_TOP_P) {
        Ok(v) => v.trim().to_string(),
        Err(_) => return Ok(DEFAULT_STARTUP_TOP_P),
    };
    if raw.is_empty() {
        return Ok(DEFAULT_STARTUP_TOP_P);
    }
    let val: f64 = raw.parse().map_err(|_| {
        MonolithError::policy_blocked(format!(
            "invalid {ENV_STARTUP_TOP_P}: expected finite float in (0.0, 1.0]"
        ))
    })?;
    if !val.is_finite() || val <= 0.0 || val > 1.0 {
        return Err(MonolithError::policy_blocked(format!(
            "out-of-range {ENV_STARTUP_TOP_P}: {val}"
        )));
    }
    Ok(val)
}

/// Resolve bounded dynamic recall character budget (`DEFAULT_DYNAMIC_CONTEXT_CHARS = 480`,
/// configurable via `AUGUR_DYNAMIC_CONTEXT_CHARS` within `[64, 4096]`, fail-closed `rc=65`).
pub fn resolve_dynamic_context_chars() -> Result<usize> {
    let raw = match std::env::var(ENV_DYNAMIC_CONTEXT_CHARS) {
        Ok(v) => v.trim().to_string(),
        Err(_) => return Ok(DEFAULT_DYNAMIC_CONTEXT_CHARS),
    };
    if raw.is_empty() {
        return Ok(DEFAULT_DYNAMIC_CONTEXT_CHARS);
    }
    let val: usize = raw.parse().map_err(|_| {
        MonolithError::policy_blocked(format!(
            "invalid {ENV_DYNAMIC_CONTEXT_CHARS}: expected integer in {MIN_DYNAMIC_CONTEXT_CHARS}..={MAX_DYNAMIC_CONTEXT_CHARS}"
        ))
    })?;
    if !(MIN_DYNAMIC_CONTEXT_CHARS..=MAX_DYNAMIC_CONTEXT_CHARS).contains(&val) {
        return Err(MonolithError::policy_blocked(format!(
            "out-of-range {ENV_DYNAMIC_CONTEXT_CHARS}: {val} (expected {MIN_DYNAMIC_CONTEXT_CHARS}..={MAX_DYNAMIC_CONTEXT_CHARS})"
        )));
    }
    Ok(val)
}

/// Resolve bounded max generation tokens (`DEFAULT_STARTUP_MAX_TOKENS = 2048`,
/// configurable via `AUGUR_STARTUP_MAX_TOKENS` within `[16, 4096]`, fail-closed `rc=65`).
pub fn resolve_startup_max_tokens() -> Result<usize> {
    let raw = match std::env::var(ENV_STARTUP_MAX_TOKENS) {
        Ok(v) => v.trim().to_string(),
        Err(_) => return Ok(DEFAULT_STARTUP_MAX_TOKENS),
    };
    if raw.is_empty() {
        return Ok(DEFAULT_STARTUP_MAX_TOKENS);
    }
    let val: usize = raw.parse().map_err(|_| {
        MonolithError::policy_blocked(format!(
            "invalid {ENV_STARTUP_MAX_TOKENS}: expected integer in {MIN_STARTUP_MAX_TOKENS}..={MAX_STARTUP_MAX_TOKENS}"
        ))
    })?;
    if !(MIN_STARTUP_MAX_TOKENS..=MAX_STARTUP_MAX_TOKENS).contains(&val) {
        return Err(MonolithError::policy_blocked(format!(
            "out-of-range {ENV_STARTUP_MAX_TOKENS}: {val} (expected {MIN_STARTUP_MAX_TOKENS}..={MAX_STARTUP_MAX_TOKENS})"
        )));
    }
    Ok(val)
}

fn extract_http_json_reply(body_raw: &str) -> Result<String> {
    let json_val = strict_json_parse(body_raw.trim()).map_err(|e| {
        MonolithError::with_exit("local_gemma4_bad_json", 69, format!("invalid JSON: {e}"))
    })?;
    json_val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|ch| {
            ch.get("message")
                .and_then(|m| m.get("content"))
                .or_else(|| ch.get("delta").and_then(|d| d.get("content")))
                .or_else(|| ch.get("text"))
        })
        .or_else(|| json_val.get("reply"))
        .or_else(|| json_val.get("content"))
        .or_else(|| json_val.get("text"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            MonolithError::with_exit(
                "local_gemma4_empty_reply",
                69,
                "endpoint returned 200 without answer text",
            )
        })
}

fn extract_sse_delta_token(data_json: &str) -> Result<Option<String>> {
    let json_val = strict_json_parse(data_json).map_err(|e| {
        MonolithError::with_exit("local_gemma4_bad_sse_json", 69, format!("invalid SSE JSON: {e}"))
    })?;
    if let Some(err_val) = json_val.get("error") {
        if !matches!(err_val, JsonValue::Null) {
            return Err(MonolithError::with_exit(
                "local_gemma4_sse_backend_error",
                69,
                format!("SSE stream emitted error event: {}", err_val.to_json_string()),
            ));
        }
    }
    if json_val
        .get("type")
        .and_then(|v| v.as_str())
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("error"))
    {
        return Err(MonolithError::with_exit(
            "local_gemma4_sse_backend_error",
            69,
            format!("SSE stream emitted typed error event: {data_json}"),
        ));
    }
    let tok = json_val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|ch| {
            ch.get("delta")
                .and_then(|d| d.get("content").or_else(|| d.get("text")))
                .or_else(|| ch.get("message").and_then(|m| m.get("content")))
                .or_else(|| ch.get("text"))
        })
        .or_else(|| json_val.get("delta").and_then(|v| v.as_str().map(|_| v)))
        .or_else(|| json_val.get("token"))
        .or_else(|| json_val.get("content"))
        .or_else(|| json_val.get("reply"))
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .filter(|s| !s.is_empty());
    Ok(tok)
}

fn contains_ident_phrase(haystack: &str, phrase: &str) -> bool {
    let hb = haystack.as_bytes();
    let plen = phrase.len();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(phrase) {
        let pos = start + rel;
        let before_ok = pos == 0 || !is_ident(hb[pos - 1]);
        let after_idx = pos + plen;
        let after_ok = after_idx >= hb.len() || !is_ident(hb[after_idx]);
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn is_streaming_unsupported_http_error(decoded_body: &[u8]) -> bool {
    const EXACT_PHRASES: &[&str] = &[
        "streaming_not_supported",
        "stream_not_supported",
        "unsupported_streaming",
        "streaming is not supported",
        "streaming not supported",
        "stream=true is not supported",
        "stream=true unsupported",
        "stream is not supported",
        "does not support streaming",
        "does not support stream",
        "streaming unsupported",
    ];
    let raw_str = String::from_utf8_lossy(decoded_body);
    if let Ok(val) = strict_json_parse(raw_str.trim()) {
        if let Some(obj) = val.as_obj() {
            let err_obj = obj.get("error").and_then(|v| v.as_obj()).unwrap_or(obj);
            let msg_low = err_obj
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if let Some(param) = err_obj.get("param").and_then(|v| v.as_str()) {
                if !param.trim().eq_ignore_ascii_case("stream") {
                    return false;
                }
                if msg_low.contains("not supported")
                    || msg_low.contains("unsupported")
                    || msg_low.contains("not support")
                {
                    return true;
                }
            }
            if let Some(code) = err_obj.get("code").and_then(|v| v.as_str()) {
                let clow = code.trim().to_ascii_lowercase();
                if matches!(
                    clow.as_str(),
                    "streaming_not_supported" | "stream_not_supported" | "unsupported_streaming"
                ) {
                    return true;
                }
            }
            return EXACT_PHRASES
                .iter()
                .any(|p| contains_ident_phrase(&msg_low, p));
        }
    }
    let low = raw_str.to_ascii_lowercase();
    EXACT_PHRASES
        .iter()
        .any(|p| contains_ident_phrase(&low, p))
}

// Filter raw model controls before either the display callback or the final
// reply sees them. Preserve an unfinished prefix across erased spans so a
// second marker formed by stripping the first is recognized too.
#[derive(Default)]
struct StreamControls {
    pending: String,
    hidden: Vec<(&'static str, String)>,
}

impl StreamControls {
    const BLOCKS: &'static [(&'static str, &'static str)] = &[
        ("<|channel>", "<channel|>"),
        ("<|tool_call>", "<tool_call|>"),
        ("<|tool_response>", "<tool_response|>"),
        ("[THOUGHT]", "[/THOUGHT]"),
        ("<think>", "</think>"),
    ];
    const STRIP: &'static [&'static str] = &[
        "<|turn>model\n", "<|turn>model\r\n", "<turn|>", "<end_of_turn>", "<eos>", "</s>",
    ];

    fn push(&mut self, text: &str) -> Result<String> {
        let mut visible = String::new();
        for ch in text.chars() {
            if self.pending.is_empty() && !matches!(ch, '<' | '[') {
                if self.hidden.is_empty() {
                    visible.push(ch);
                }
                continue;
            }
            self.pending.push(ch);
            if self.pending.len() > 512 {
                return Err(MonolithError::with_exit(
                    "local_gemma4_invalid_controls", 69, "excessive control nesting",
                ));
            }
            let start = self.pending.rfind(['<', '[']).unwrap_or(0);
            let candidate = &self.pending[start..];
            if let Some(&(_, end)) = Self::BLOCKS.iter().find(|&&(open, _)| open == candidate) {
                self.pending.truncate(start);
                if self.hidden.len() >= 32 {
                    return Err(MonolithError::with_exit(
                        "local_gemma4_invalid_controls", 69, "excessive control nesting",
                    ));
                }
                self.hidden.push((end, std::mem::take(&mut self.pending)));
            } else if Self::BLOCKS.iter().any(|&(_, end)| end == candidate) {
                if self.hidden.last().is_some_and(|&(end, _)| end == candidate) {
                    self.pending = self.hidden.pop().unwrap().1;
                } else {
                    self.pending.truncate(start);
                }
            } else if Self::STRIP.contains(&candidate) {
                self.pending.truncate(start);
            } else if !Self::STRIP.iter().any(|m| m.starts_with(candidate))
                && !Self::BLOCKS.iter().any(|(a, b)| a.starts_with(candidate) || b.starts_with(candidate))
            {
                if self.hidden.is_empty() {
                    visible.push_str(&self.pending);
                }
                self.pending.clear();
            }
        }
        Ok(visible)
    }

    fn finish(&self) -> &str {
        // Do not publish unfinished private spans or partial control names.
        if self.hidden.is_empty() && matches!(self.pending.as_str(), "<" | "[") {
            &self.pending
        } else {
            ""
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn feed_sse_decoded_bytes<F>(
    utf8_carry: &mut Vec<u8>,
    sse_buf: &mut String,
    current_sse_event: &mut Option<String>,
    current_sse_data: &mut Vec<String>,
    bytes: &[u8],
    saw_done: &mut bool,
    aborted_by_guard: &mut bool,
    on_token: &mut F,
) -> Result<()>
where
    F: FnMut(&str) -> Result<bool>,
{
    let mut combined = Vec::with_capacity(utf8_carry.len() + bytes.len());
    combined.extend_from_slice(utf8_carry);
    combined.extend_from_slice(bytes);
    utf8_carry.clear();

    match std::str::from_utf8(&combined) {
        Ok(text) => sse_buf.push_str(text),
        Err(e) => {
            if e.error_len().is_some() {
                return Err(MonolithError::with_exit(
                    "local_gemma4_invalid_utf8",
                    69,
                    "SSE chunk not valid UTF-8",
                ));
            }
            let valid_len = e.valid_up_to();
            if valid_len > 0 {
                if let Ok(valid_prefix) = std::str::from_utf8(&combined[..valid_len]) {
                    sse_buf.push_str(valid_prefix);
                }
            }
            utf8_carry.extend_from_slice(&combined[valid_len..]);
        }
    }

    while let Some(nl) = sse_buf.find('\n') {
        let mut line: String = sse_buf.drain(..=nl).collect();
        if line.ends_with('\n') {
            line.pop();
        }
        if line.ends_with('\r') {
            line.pop();
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            let ev_name = current_sse_event.take();
            let data_lines = std::mem::take(current_sse_data);
            if *saw_done || (data_lines.is_empty() && ev_name.is_none()) {
                continue;
            }
            if ev_name.as_deref() == Some("error") {
                return Err(MonolithError::with_exit(
                    "local_gemma4_sse_backend_error",
                    69,
                    format!(
                        "SSE stream emitted named error event: {}",
                        data_lines.join("\n")
                    ),
                ));
            }
            let non_empty_data: Vec<&str> = data_lines
                .iter()
                .map(String::as_str)
                .filter(|s| !s.is_empty())
                .collect();
            if non_empty_data.is_empty() {
                continue;
            }
            let joined = non_empty_data.join("\n");
            if joined == "[DONE]" {
                *saw_done = true;
                continue;
            }
            if let Some(tok) = extract_sse_delta_token(&joined)? {
                if !on_token(&tok)? {
                    *aborted_by_guard = true;
                    return Ok(());
                }
            }
            continue;
        }
        if trimmed.starts_with(':') || *saw_done {
            continue;
        }
        if let Some(ev) = trimmed.strip_prefix("event:") {
            *current_sse_event = Some(ev.trim().to_ascii_lowercase());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("data:") {
            current_sse_data.push(rest.trim().to_string());
        }
    }
    Ok(())
}

// Poll for foreground disconnects and idle wakeups during stalled inference.
struct InterruptibleReader<'a> {
    stream: TcpStream,
    resume: Option<&'a dyn Fn() -> bool>,
    deadline: std::time::Instant,
}
impl Read for InterruptibleReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let Some(resume) = self.resume else {
            return self.stream.read(buf);
        };
        loop {
            if !resume() || std::time::Instant::now() >= self.deadline {
                return Err(std::io::ErrorKind::TimedOut.into());
            }
            match self.stream.read(buf) {
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                    ) =>
                {
                    continue
                }
                other => return other,
            }
        }
    }
}

/// Admit only the resident HTTP origin and its standard chat path. Never resolve a name.
pub fn validate_idle_url(url: &str) -> Result<()> {
    let origin = url.strip_suffix("/v1/chat/completions").unwrap_or(url);
    crate::daemon::validate_voice_url(origin)
}

// The cancellation callback enforces the shorter configured batch deadline.
// The provider enforces the absolute turn wall across transport changes.
// All foreground inference attempts in a streaming agent share this local ceiling.
#[derive(Clone, Copy)]
pub(crate) enum Lane {
    Standard,
    Idle,
    Agent(std::time::Instant),
}
impl Lane {
    fn budget(self) -> Result<Duration> {
        match self {
            Self::Idle => Ok(Duration::from_secs(180)),
            Self::Standard => Ok(Duration::from_millis(resolve_local_http_timeout_ms())),
            Self::Agent(end) => end.checked_duration_since(std::time::Instant::now())
                .filter(|d| !d.is_zero())
                .ok_or_else(|| MonolithError::with_exit("turn_wall", 69, "AUGUR_TURN_WALL_TIMEOUT")),
        }
    }
}

/// Per-request transport data. Never concatenate headers into model text or prompts.
#[derive(Debug, Clone, Default)]
pub struct RouterTelemetry {
    pub weight_selected: Option<String>,
    pub route_reason: Option<String>,
    pub failover: Option<bool>,
    pub ttft_ms: Option<i64>,
}

impl RouterTelemetry {
    fn header(&mut self, name: &str, value: &str) {
        let label = || {
            (!value.is_empty() && value.len() <= 96
                && value.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                && redact_secrets(value).1 == 0)
                .then(|| value.to_owned())
        };
        match name {
            "x-augur-weight-selected" => self.weight_selected = label(),
            "x-augur-route-reason" => self.route_reason = label(),
            "x-augur-failover" => self.failover = value.parse().ok(),
            _ => {}
        }
    }

    pub fn to_json_value(&self) -> Option<JsonValue> {
        let mut fields = BTreeMap::new();
        if let Some(v) = &self.weight_selected {
            fields.insert("weight_selected".into(), JsonValue::Str(v.clone()));
        }
        if let Some(v) = &self.route_reason {
            fields.insert("route_reason".into(), JsonValue::Str(v.clone()));
        }
        if let Some(v) = self.failover {
            fields.insert("failover".into(), JsonValue::Bool(v));
        }
        if let Some(v) = self.ttft_ms {
            fields.insert("ttft_ms".into(), JsonValue::Int(v));
        }
        (!fields.is_empty()).then_some(JsonValue::Object(fields))
    }
}

fn invoke_local_gemma4_http_streaming<F>(
    url: &str,
    built: &BuiltPrompt,
    stream_sse: bool,
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
    router: &mut RouterTelemetry,
    mut on_token: F,
) -> Result<String>
where
    F: FnMut(&str) -> bool,
{
    let started = std::time::Instant::now();
    *router = RouterTelemetry::default();
    let (host, port, req_path) = parse_http_host_port_path(url)?;
    let addr_ip: std::net::IpAddr = if host.eq_ignore_ascii_case("localhost") {
        std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
    } else {
        host.parse()
            .map_err(|_| MonolithError::policy_blocked("literal IP or localhost required"))?
    };
    if matches!(lane, Lane::Idle) {
        validate_idle_url(url)?;
    }
    let sock_addr = SocketAddr::new(addr_ip, port);
    let timeout = lane.budget()?;

    let raw_model_alias = std::env::var(ENV_STARTUP_LLM_MODEL)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "gemma-4-26b-a4b-qat".to_string());
    let model_alias = validate_model_identifier_policy_safe(&raw_model_alias)?;

    let msgs_json: Vec<JsonValue> = built
        .messages
        .iter()
        .map(|(role, content)| {
            let mut m = BTreeMap::new();
            m.insert("role".to_string(), JsonValue::Str(role.clone()));
            m.insert("content".to_string(), JsonValue::Str(content.clone()));
            JsonValue::Object(m)
        })
        .collect();
    let temp = resolve_startup_temperature()?;
    let top_p = resolve_startup_top_p()?;
    let mut max_tokens = resolve_startup_max_tokens()?;
    if matches!(lane, Lane::Idle) {
        max_tokens = max_tokens.min(512);
    }
    let mut payload_obj = BTreeMap::new();
    let visual = crate::sandbox::minds_eye::attach(&mut payload_obj);
    payload_obj.insert("model".to_string(), JsonValue::Str(model_alias));
    payload_obj.insert("messages".to_string(), JsonValue::Array(msgs_json));
    payload_obj.insert("stream".to_string(), JsonValue::Bool(stream_sse));
    payload_obj.insert("max_tokens".to_string(), JsonValue::Int(max_tokens as i64));
    payload_obj.insert("temperature".to_string(), JsonValue::Float(temp));
    payload_obj.insert("top_p".to_string(), JsonValue::Float(top_p));
    let body = JsonValue::Object(payload_obj).to_json_string();

    let host_hdr = if addr_ip.is_ipv6() {
        format!("[{addr_ip}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let accept_hdr = if stream_sse {
        "text/event-stream, application/json"
    } else {
        "application/json"
    };
    let http_req = format!(
        "POST {req_path} HTTP/1.1\r\nHost: {host_hdr}\r\nAccept: {accept_hdr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );

    check_resume(resume)?;
    let slice = if resume.is_some() {
        timeout.min(Duration::from_millis(10))
    } else {
        timeout
    };
    let connect_budget = if matches!(lane, Lane::Idle) {
        slice
    } else if resume.is_some() {
        timeout.min(Duration::from_millis(250))
    } else {
        timeout
    };
    let mut stream = TcpStream::connect_timeout(&sock_addr, connect_budget).map_err(|e| {
        MonolithError::with_exit(
            "local_gemma4_unavailable",
            69,
            format!("connect {sock_addr} failed: {e}"),
        )
    })?;
    stream.set_read_timeout(Some(slice))?;
    stream.set_write_timeout(Some(connect_budget))?;
    stream.write_all(http_req.as_bytes()).map_err(|e| {
        MonolithError::with_exit("local_gemma4_write_failed", 69, format!("write error: {e}"))
    })?;
    stream.flush().map_err(|e| {
        MonolithError::with_exit("local_gemma4_flush_failed", 69, format!("flush error: {e}"))
    })?;

    let mut stream = InterruptibleReader {
        stream,
        resume,
        deadline: std::time::Instant::now() + timeout,
    };
    const MAX_RESP_BYTES: usize = 2 * 1024 * 1024;
    const MAX_HEADER_BYTES: usize = 16 * 1024;

    let mut hdr_buf = Vec::new();
    let mut sep_pos_opt = None;
    let mut tmp = [0u8; 4096];
    while hdr_buf.len() <= MAX_HEADER_BYTES {
        let n = stream.read(&mut tmp).map_err(|e| {
            MonolithError::with_exit("local_gemma4_read_failed", 69, format!("read error: {e}"))
        })?;
        if n == 0 {
            break;
        }
        hdr_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = hdr_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            sep_pos_opt = Some(pos);
            break;
        }
    }
    let sep_pos = sep_pos_opt.ok_or_else(|| {
        MonolithError::with_exit(
            "local_gemma4_malformed_http",
            69,
            "endpoint closed without complete HTTP response",
        )
    })?;
    if sep_pos > MAX_HEADER_BYTES {
        return Err(MonolithError::with_exit(
            "local_gemma4_malformed_http",
            69,
            "HTTP response headers exceeded 16 KiB limit",
        ));
    }
    let head = std::str::from_utf8(&hdr_buf[..sep_pos]).map_err(|_| {
        MonolithError::with_exit("local_gemma4_invalid_utf8", 69, "HTTP header not valid UTF-8")
    })?;
    let status_line = head.lines().next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let mut is_chunked = false;
    let mut content_type_sse = false;
    let mut content_type_json = false;
    let mut declared_content_length: Option<usize> = None;
    for line in head.lines().skip(1) {
        if let Some((name, val)) = line.split_once(':') {
            let nlow = name.trim().to_ascii_lowercase();
            let vtrim = val.trim();
            router.header(&nlow, vtrim);
            if nlow == "transfer-encoding" {
                for enc in vtrim.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
                    if enc.eq_ignore_ascii_case("chunked") {
                        is_chunked = true;
                    } else if !enc.eq_ignore_ascii_case("identity") {
                        return Err(MonolithError::with_exit(
                            "local_gemma4_malformed_http",
                            69,
                            format!("unsupported Transfer-Encoding: {enc}"),
                        ));
                    }
                }
            } else if nlow == "content-length" {
                let parsed = vtrim.parse::<usize>().map_err(|_| {
                    MonolithError::with_exit(
                        "local_gemma4_malformed_http",
                        69,
                        format!("invalid Content-Length header: '{vtrim}'"),
                    )
                })?;
                if let Some(prev) = declared_content_length {
                    if prev != parsed {
                        return Err(MonolithError::with_exit(
                            "local_gemma4_malformed_http",
                            69,
                            "conflicting duplicate Content-Length headers",
                        ));
                    }
                }
                declared_content_length = Some(parsed);
            } else if nlow == "content-type" {
                let vlow = vtrim.to_ascii_lowercase();
                if vlow.contains("text/event-stream") {
                    content_type_sse = true;
                } else if vlow.contains("application/json") {
                    content_type_json = true;
                }
            }
        }
    }

    if status_code != 200 {
        if stream_sse && matches!(status_code, 400 | 404 | 415 | 422 | 501) {
            let err_decoded = read_framed_body(&hdr_buf[sep_pos + 4..], &mut stream,
                is_chunked, declared_content_length, 65_536)?;
            if is_streaming_unsupported_http_error(&err_decoded) {
                return Err(MonolithError::with_exit(
                    "local_gemma4_streaming_not_supported",
                    69,
                    format!("HTTP {status_code} streaming_not_supported from {req_path}"),
                ));
            }
        }
        return Err(MonolithError::with_exit(
            "local_gemma4_http_error",
            69,
            format!("HTTP status {status_code} from {req_path}"),
        ));
    }

    let initial_body = &hdr_buf[sep_pos + 4..];
    let sniff_sse = !content_type_json
        && (initial_body.starts_with(b"data:")
            || initial_body.starts_with(b"event:")
            || initial_body.starts_with(b":"));
    let use_sse = stream_sse && (content_type_sse || sniff_sse);
    if visual && use_sse && !head.lines().any(|v| v.eq_ignore_ascii_case("X-Augur-Image: processed")) {
        return Err(MonolithError::policy_blocked("image support unconfirmed"));
    }

    if visual && use_sse { crate::sandbox::minds_eye::confirm_stream(); }
    if use_sse {
        // Timestamp the first nonempty content event, before any presentation
        // holdback. Role-only events, keepalives and [DONE] are not tokens.
        let mut controls = StreamControls::default();
        let mut full_reply = String::new();
        let mut project = |token: &str| {
            router.ttft_ms.get_or_insert_with(|| started.elapsed().as_millis() as i64);
            let visible = controls.push(token)?;
            full_reply.push_str(&visible);
            Ok(visible.is_empty() || on_token(&visible))
        };
        let mut utf8_carry: Vec<u8> = Vec::new();
        let mut sse_buf = String::new();
        let mut current_sse_event: Option<String> = None;
        let mut current_sse_data: Vec<String> = Vec::new();
        let mut saw_done = false;
        let mut aborted_by_guard = false;
        pump_http_body(initial_body, &mut stream, is_chunked, declared_content_length,
            MAX_RESP_BYTES, |bytes| {
                feed_sse_decoded_bytes(
                    &mut utf8_carry, &mut sse_buf, &mut current_sse_event, &mut current_sse_data,
                    bytes, &mut saw_done, &mut aborted_by_guard, &mut project,
                )?;
                // Explicit frames must finish even after [DONE]. EOF-framed
                // responses can stop at that event without waiting for close.
                Ok(!aborted_by_guard && (is_chunked || declared_content_length.is_some() || !saw_done))
            })?;
        if !aborted_by_guard {
            if !utf8_carry.is_empty() {
                return Err(MonolithError::with_exit(
                    "local_gemma4_invalid_utf8",
                    69,
                    "incomplete UTF-8 sequence at end of SSE stream",
                ));
            }
            if !sse_buf.trim().is_empty()
                || (!saw_done && (!current_sse_data.is_empty() || current_sse_event.is_some()))
            {
                return Err(MonolithError::with_exit(
                    "local_gemma4_truncated_sse",
                    69,
                    "SSE stream closed with incomplete trailing event line",
                ));
            }
            if !saw_done {
                return Err(MonolithError::with_exit(
                    "local_gemma4_truncated_sse",
                    69,
                    "SSE stream closed before [DONE] completion marker",
                ));
            }
        }
        if !aborted_by_guard && !controls.finish().is_empty() {
            full_reply.push_str(controls.finish());
            on_token(controls.finish());
        }
        let cleaned = full_reply.trim().to_string();
        if cleaned.is_empty() {
            return Err(MonolithError::with_exit(
                "local_gemma4_empty_reply",
                69,
                "SSE stream completed without answer text",
            ));
        }
        return Ok(cleaned);
    }

    // Legacy non-streaming JSON fallback
    let decoded_body = read_framed_body(initial_body, &mut stream, is_chunked,
        declared_content_length, MAX_RESP_BYTES)?;
    let body_raw = String::from_utf8(decoded_body).map_err(|_| {
        MonolithError::with_exit("local_gemma4_invalid_utf8", 69, "response body not valid UTF-8")
    })?;
    if visual {
        crate::sandbox::minds_eye::require_ack(true, &strict_json_parse(&body_raw)?)?;
    }
    let extracted = extract_http_json_reply(&body_raw)?;
    // JSON has no token boundaries. The full answer is the first available content.
    router.ttft_ms = Some(started.elapsed().as_millis() as i64);
    let _ = on_token(&extracted);
    Ok(extracted)
}

fn invoke_local_gemma4_http(url: &str, built: &BuiltPrompt, resume: Option<&dyn Fn() -> bool>) -> Result<String> {
    invoke_local_gemma4_http_streaming(url, built, false, Lane::Standard, resume, &mut RouterTelemetry::default(), |_| true)
}

#[derive(Debug, Clone)]
pub struct TurnExecutionOutcome {
    pub router: RouterTelemetry,
    pub reply: String,
    pub backend_used: String,
    pub offload: HeavyOffloadDecision,
}

/// Validate inference Unix socket path fail-closed (no symlinks, socket type, 0600-safe mode, owner uid).
pub fn validate_inference_socket_path(sock_path: &Path) -> Result<PathBuf> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    if sock_path.as_os_str().is_empty() || sock_path.to_string_lossy().ends_with('/') {
        return Err(MonolithError::policy_blocked(
            "inference socket path must not be empty or end with '/'",
        ));
    }
    if sock_path.is_relative() {
        if let Some(pwd) = std::env::var_os("PWD") {
            let pwd_p = Path::new(&pwd);
            if pwd_p.is_absolute() {
                let _ = assert_isolated_store_path(pwd_p)?;
            }
        }
    }
    let canon = assert_isolated_store_path(sock_path)?;
    if canon.as_os_str().len() > MAX_UNIX_SOCKET_PATH_BYTES {
        return Err(MonolithError::policy_blocked(format!(
            "inference socket path length {} exceeds {MAX_UNIX_SOCKET_PATH_BYTES}-byte sun_path limit",
            canon.as_os_str().len()
        )));
    }
    let meta = fs::symlink_metadata(&canon).map_err(|e| {
        MonolithError::isolation_blocked(format!(
            "inference socket stat failed {}: {e}",
            canon.display()
        ))
    })?;
    if meta.file_type().is_symlink() {
        return Err(MonolithError::isolation_blocked(format!(
            "refusing symlink inference socket: {}",
            canon.display()
        )));
    }
    if !meta.file_type().is_socket() {
        return Err(MonolithError::isolation_blocked(format!(
            "inference path is not a Unix socket: {}",
            canon.display()
        )));
    }
    if (meta.mode() & 0o777) != 0o600 {
        return Err(MonolithError::isolation_blocked(format!(
            "refusing non-0600 inference socket (mode {:04o}): {}",
            meta.mode() & 0o777,
            canon.display()
        )));
    }
    if let Ok(self_meta) = fs::metadata("/proc/self") {
        let self_uid = self_meta.uid();
        if self_uid != 0 && meta.uid() != self_uid {
            return Err(MonolithError::isolation_blocked(format!(
                "refusing inference socket owned by uid {} (expected {self_uid})",
                meta.uid()
            )));
        }
    }
    Ok(canon)
}

/// Format a `BuiltPrompt` using Gemma-4 chat turn markers (`<|turn>role\n...<turn|>\n<|turn>model\n`).
pub fn format_gemma4_chat_prompt(built: &BuiltPrompt) -> String {
    let mut out = String::new();
    for (role, content) in &built.messages {
        let mapped = match role.as_str() {
            "assistant" | "model" => "model",
            "system" => "system",
            _ => "user",
        };
        let mut sanitized = content.to_string();
        loop {
            let mut next = sanitized.clone();
            for marker in ["<|turn>", "<turn|>", "<end_of_turn>", "<eos>", "</s>", "<bos>"] {
                next = next.replace(marker, "");
            }
            if next == sanitized {
                break;
            }
            sanitized = next;
        }
        out.push_str("<|turn>");
        out.push_str(mapped);
        out.push('\n');
        out.push_str(sanitized.trim_end_matches('\n'));
        out.push_str("<turn|>\n");
    }
    out.push_str("<|turn>model\n");
    out
}

/// Trim trailing Gemma-4 / EOS stop tokens from daemon model output.
pub fn trim_gemma4_stop_tokens(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    loop {
        let mut changed = false;
        for tok in ["<turn|>", "<end_of_turn>", "<eos>", "</s>"] {
            if let Some(stripped) = s.strip_suffix(tok) {
                s = stripped.trim_end().to_string();
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

fn connect_unix_stream_with_deadline(
    canon: &Path,
    deadline: std::time::Instant,
    resume: Option<&dyn Fn() -> bool>,
) -> Result<std::os::unix::net::UnixStream> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::FromRawFd;
    use std::os::unix::net::UnixStream;

    #[repr(C)]
    struct SockAddrUn {
        sun_family: u16,
        sun_path: [u8; 108],
    }
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    extern "C" {
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn connect(fd: i32, addr: *const SockAddrUn, len: u32) -> i32;
        fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
        fn getsockopt(
            fd: i32,
            level: i32,
            optname: i32,
            optval: *mut i32,
            optlen: *mut u32,
        ) -> i32;
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        fn close(fd: i32) -> i32;
    }
    struct FdGuard(i32);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                unsafe {
                    let _ = close(self.0);
                }
            }
        }
    }

    const AF_UNIX: i32 = 1;
    const SOCK_STREAM: i32 = 1;
    const SOCK_NONBLOCK: i32 = 0o4000;
    const SOCK_CLOEXEC: i32 = 0o2000000;
    const SOL_SOCKET: i32 = 1;
    const SO_ERROR: i32 = 4;
    const POLLOUT: i16 = 0x0004;
    const F_GETFL: i32 = 3;
    const F_SETFL: i32 = 4;
    const EINPROGRESS: i32 = 115;
    const EAGAIN: i32 = 11;
    const EINTR: i32 = 4;

    let path_bytes = canon.as_os_str().as_bytes();
    if path_bytes.len() > MAX_UNIX_SOCKET_PATH_BYTES {
        return Err(MonolithError::policy_blocked(format!(
            "inference socket path length {} exceeds {MAX_UNIX_SOCKET_PATH_BYTES}-byte sun_path limit",
            path_bytes.len()
        )));
    }
    let mut addr = SockAddrUn {
        sun_family: AF_UNIX as u16,
        sun_path: [0u8; 108],
    };
    addr.sun_path[..path_bytes.len()].copy_from_slice(path_bytes);
    let addr_len = (2 + path_bytes.len() + 1) as u32;

    let fd = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
    if fd < 0 {
        let e = std::io::Error::last_os_error();
        return Err(MonolithError::with_exit(
            "inference_socket_unreachable",
            69,
            format!("socket {}: {e}", canon.display()),
        ));
    }
    let mut guard = FdGuard(fd);

    loop {
        check_resume(resume)?;
        let rc = unsafe { connect(fd, &addr as *const SockAddrUn, addr_len) };
        if rc == 0 {
            break;
        }
        let e = std::io::Error::last_os_error();
        if e.raw_os_error() == Some(EAGAIN) || e.raw_os_error() == Some(EINTR) {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                return Err(MonolithError::with_exit(
                    "inference_socket_timeout",
                    69,
                    format!("connect deadline exceeded: {}", canon.display()),
                ));
            }
            if e.raw_os_error() == Some(EAGAIN) {
                std::thread::sleep(rem.min(Duration::from_millis(5)));
            }
            continue;
        }
        if e.raw_os_error() == Some(EINPROGRESS) {
            loop {
                let rem = deadline.saturating_duration_since(std::time::Instant::now());
                if rem.is_zero() {
                    return Err(MonolithError::with_exit(
                        "inference_socket_timeout",
                        69,
                        format!("connect deadline exceeded: {}", canon.display()),
                    ));
                }
                check_resume(resume)?;
                let ms = rem.as_millis().clamp(
                    1,
                    if resume.is_some() {
                        10
                    } else {
                        i32::MAX as u128
                    },
                ) as i32;
                let mut pfd = PollFd {
                    fd,
                    events: POLLOUT,
                    revents: 0,
                };
                let prc = unsafe { poll(&mut pfd as *mut PollFd, 1, ms) };
                if prc == 0 && resume.is_some() {
                    continue;
                }
                if prc == 0 {
                    return Err(MonolithError::with_exit(
                        "inference_socket_timeout",
                        69,
                        format!("connect poll timeout: {}", canon.display()),
                    ));
                }
                if prc < 0 {
                    let pe = std::io::Error::last_os_error();
                    if pe.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(MonolithError::with_exit(
                        "inference_socket_unreachable",
                        69,
                        format!("connect poll {}: {pe}", canon.display()),
                    ));
                }
                let mut so_err: i32 = 0;
                let mut opt_len: u32 = std::mem::size_of::<i32>() as u32;
                let grc = unsafe {
                    getsockopt(
                        fd,
                        SOL_SOCKET,
                        SO_ERROR,
                        &mut so_err as *mut i32,
                        &mut opt_len as *mut u32,
                    )
                };
                if grc < 0 {
                    let ge = std::io::Error::last_os_error();
                    return Err(MonolithError::with_exit(
                        "inference_socket_unreachable",
                        69,
                        format!("getsockopt {}: {ge}", canon.display()),
                    ));
                }
                if so_err != 0 {
                    let se = std::io::Error::from_raw_os_error(so_err);
                    return Err(MonolithError::with_exit(
                        "inference_socket_unreachable",
                        69,
                        format!("connect {}: {se}", canon.display()),
                    ));
                }
                break;
            }
            break;
        }
        return Err(MonolithError::with_exit(
            "inference_socket_unreachable",
            69,
            format!("connect {}: {e}", canon.display()),
        ));
    }

    let flags = unsafe { fcntl(fd, F_GETFL, 0) };
    if flags < 0 || unsafe { fcntl(fd, F_SETFL, flags & !SOCK_NONBLOCK) } < 0 {
        let fe = std::io::Error::last_os_error();
        return Err(MonolithError::with_exit(
            "inference_socket_unreachable",
            69,
            format!("fcntl {}: {fe}", canon.display()),
        ));
    }
    let raw_fd = guard.0;
    guard.0 = -1;
    Ok(unsafe { UnixStream::from_raw_fd(raw_fd) })
}

fn check_resume(resume: Option<&dyn Fn() -> bool>) -> Result<()> {
    if resume.is_some_and(|f| !f()) {
        return Err(MonolithError::new("idle_preempted", "idle work preempted"));
    }
    Ok(())
}

fn send_unix_socket_json_line(
    sock_path: &Path,
    expected_id: i64,
    req_json: &str,
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
) -> Result<JsonValue> {
    use std::io::{Read, Write};
    use std::time::Instant;

    if req_json.len() > MAX_INFERENCE_SOCKET_LINE_BYTES {
        return Err(MonolithError::policy_blocked(
            "inference socket request exceeded 1 MiB cap",
        ));
    }
    let canon = validate_inference_socket_path(sock_path)?;
    let budget = lane.budget()?;
    let deadline = Instant::now() + budget;

    let mut stream = connect_unix_stream_with_deadline(&canon, deadline, resume)?;

    let mut wire = req_json.to_string();
    wire.push('\n');
    let wire_bytes = wire.as_bytes();
    let mut written = 0usize;
    while written < wire_bytes.len() {
        check_resume(resume)?;
        let rem_write = deadline.saturating_duration_since(Instant::now());
        if rem_write.is_zero() {
            return Err(MonolithError::with_exit(
                "inference_socket_timeout",
                69,
                format!("inference socket deadline exceeded during write: {}", canon.display()),
            ));
        }
        stream
            .set_write_timeout(Some(if resume.is_some() {
                rem_write.min(Duration::from_millis(10))
            } else {
                rem_write
            }))
            .map_err(|e| {
                MonolithError::with_exit(
                    "inference_socket_timeout_config_failed",
                    69,
                    format!("set_write_timeout {}: {e}", canon.display()),
                )
            })?;
        let n = stream.write(&wire_bytes[written..]).map_err(|e| {
            MonolithError::with_exit(
                "inference_socket_write_failed",
                69,
                format!("write {}: {e}", canon.display()),
            )
        })?;
        if n == 0 {
            return Err(MonolithError::with_exit(
                "inference_socket_write_failed",
                69,
                format!("write zero bytes to {}", canon.display()),
            ));
        }
        written += n;
    }
    let rem_flush = deadline.saturating_duration_since(Instant::now());
    if rem_flush.is_zero() {
        return Err(MonolithError::with_exit(
            "inference_socket_timeout",
            69,
            format!("inference socket deadline exceeded before flush: {}", canon.display()),
        ));
    }
    stream.set_write_timeout(Some(rem_flush)).map_err(|e| {
        MonolithError::with_exit(
            "inference_socket_timeout_config_failed",
            69,
            format!("set_write_timeout {}: {e}", canon.display()),
        )
    })?;
    stream.flush().map_err(|e| {
        MonolithError::with_exit(
            "inference_socket_write_failed",
            69,
            format!("flush {}: {e}", canon.display()),
        )
    })?;

    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut saw_newline = false;
    loop {
        let rem_read = deadline.saturating_duration_since(Instant::now());
        if rem_read.is_zero() {
            return Err(MonolithError::with_exit(
                "inference_socket_timeout",
                69,
                format!("inference socket deadline exceeded during read: {}", canon.display()),
            ));
        }
        check_resume(resume)?;
        stream
            .set_read_timeout(Some(if resume.is_some() {
                rem_read.min(Duration::from_millis(10))
            } else {
                rem_read
            }))
            .map_err(|e| {
                MonolithError::with_exit(
                    "inference_socket_timeout_config_failed",
                    69,
                    format!("set_read_timeout {}: {e}", canon.display()),
                )
            })?;
        let n = match stream.read(&mut chunk) {
            Ok(n) => n,
            Err(e)
                if resume.is_some()
                    && matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
            {
                continue
            }
            Err(e) => {
                return Err(MonolithError::with_exit(
                    "inference_socket_read_failed",
                    69,
                    format!("read {}: {e}", canon.display()),
                ))
            }
        };
        if n == 0 {
            break;
        }
        if let Some(pos) = chunk[..n].iter().position(|&b| b == b'\n') {
            buf.extend_from_slice(&chunk[..=pos]);
            saw_newline = true;
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_INFERENCE_SOCKET_LINE_BYTES + 2 {
            return Err(MonolithError::policy_blocked(
                "inference socket response exceeded 1 MiB cap",
            ));
        }
    }
    if buf.is_empty() {
        return Err(MonolithError::with_exit(
            "inference_socket_eof",
            69,
            "inference socket closed without response",
        ));
    }
    if !saw_newline || buf.last() != Some(&b'\n') {
        return Err(MonolithError::with_exit(
            "inference_socket_incomplete_frame",
            69,
            "inference socket response missing trailing newline",
        ));
    }
    let line = String::from_utf8(buf)
        .map_err(|_| MonolithError::policy_blocked("inference socket response not valid UTF-8"))?;
    let payload = line.trim_end_matches('\n').trim_end_matches('\r');
    if payload.len() > MAX_INFERENCE_SOCKET_LINE_BYTES {
        return Err(MonolithError::policy_blocked(
            "inference socket response exceeded 1 MiB cap",
        ));
    }
    let val = strict_json_parse(payload.trim())?;
    if val.get("id").and_then(|v| v.as_i64()) != Some(expected_id) {
        return Err(MonolithError::with_exit(
            "inference_socket_id_mismatch",
            69,
            format!("inference socket response id mismatch (expected {expected_id})"),
        ));
    }
    let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    if !ok {
        let code = val
            .get("code")
            .and_then(|v| v.as_str())
            .unwrap_or("daemon_error");
        let err = val
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("inference daemon returned error");
        return Err(MonolithError::with_exit(
            "inference_socket_daemon_error",
            69,
            format!("{code}: {err}"),
        ));
    }
    Ok(val)
}

pub fn invoke_unix_socket_health(sock_path: &Path) -> Result<JsonValue> {
    let mut req = BTreeMap::new();
    req.insert("id".to_string(), JsonValue::Int(1));
    req.insert("op".to_string(), JsonValue::Str("health".to_string()));
    send_unix_socket_json_line(sock_path, 1, &JsonValue::Object(req).to_json_string(), Lane::Standard, None)
}

pub fn invoke_unix_socket_shutdown(sock_path: &Path) -> Result<JsonValue> {
    require_writable_gate("inference socket shutdown")?;
    let mut req = BTreeMap::new();
    req.insert("id".to_string(), JsonValue::Int(1));
    req.insert("op".to_string(), JsonValue::Str("shutdown".to_string()));
    send_unix_socket_json_line(sock_path, 1, &JsonValue::Object(req).to_json_string(), Lane::Standard, None)
}

pub fn invoke_unix_socket_infer(
    sock_path: &Path,
    built: &BuiltPrompt,
    max_tokens: usize,
    temperature: f64,
) -> Result<String> {
    infer_socket(sock_path, built, max_tokens, temperature, None)
}

// Only the configured local socket or a validated resident endpoint. No paid route.
pub(crate) fn idle_turn(
    socket: Option<&Path>,
    built: &BuiltPrompt,
    resume: &dyn Fn() -> bool,
) -> Result<TurnExecutionOutcome> {
    check_resume(Some(resume))?;
    let offload = evaluate_heavy_query_offload("Continue task", "low", false)?;
    let mut router = RouterTelemetry::default();
    let reply = if let Some(sock) = socket {
        socket_request(sock, built, 512, 0.2, Lane::Idle, Some(resume))?
    } else if let Some(url) = offload.local_llm_url.as_deref() {
        invoke_local_gemma4_http_streaming(url, built, false, Lane::Idle, Some(resume), &mut router, |_| true)?
    } else {
        return Err(MonolithError::policy_blocked(
            "idle work requires local inference",
        ));
    };
    Ok(TurnExecutionOutcome {
        reply,
        offload,
        backend_used: "local-idle".into(),
        router,
    })
}

fn infer_socket(
    sock_path: &Path,
    built: &BuiltPrompt,
    max_tokens: usize,
    temperature: f64,
    resume: Option<&dyn Fn() -> bool>,
) -> Result<String> {
    socket_request(sock_path, built, max_tokens, temperature, Lane::Standard, resume)
}

fn socket_request(
    sock_path: &Path,
    built: &BuiltPrompt,
    max_tokens: usize,
    temperature: f64,
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
) -> Result<String> {
    let top_p = resolve_startup_top_p()?;
    let chat_prompt = format_gemma4_chat_prompt(built);
    let mut req = BTreeMap::new();
    req.insert("id".to_string(), JsonValue::Int(1));
    req.insert("op".to_string(), JsonValue::Str("infer".to_string()));
    req.insert("prompt".to_string(), JsonValue::Str(chat_prompt));
    req.insert("max_tokens".to_string(), JsonValue::Int(max_tokens as i64));
    req.insert("temperature".to_string(), JsonValue::Float(temperature));
    req.insert("top_p".to_string(), JsonValue::Float(top_p));
    req.insert("seed".to_string(), JsonValue::Int(1));

    let visual = crate::sandbox::minds_eye::attach(&mut req);
    let resp = send_unix_socket_json_line(
        sock_path,
        1,
        &JsonValue::Object(req).to_json_string(),
        lane,
        resume,
    )?;
    crate::sandbox::minds_eye::require_ack(visual, &resp)?;
    let raw_reply = resp.get("reply").and_then(|v| v.as_str()).ok_or_else(|| {
        MonolithError::new("inference_socket_missing_reply", "response missing reply")
    })?;
    let cleaned = trim_gemma4_stop_tokens(raw_reply);
    if cleaned.is_empty() {
        return Err(MonolithError::with_exit(
            "inference_socket_empty_reply",
            69,
            "inference socket returned empty reply",
        ));
    }
    Ok(cleaned)
}

/// Execute turn on the selected verified inference backend, failing closed when unavailable (zero prompt echoes).
pub fn execute_sovereign_turn(
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
) -> Result<TurnExecutionOutcome> {
    let env_sock = std::env::var(ENV_INFERENCE_SOCKET)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    execute_sovereign_turn_with_socket(
        spine,
        built,
        prompt_text,
        model,
        reasoning_level,
        force_heavy,
        env_sock.as_deref(),
    )
}

fn guard_and_retry_reply<F>(
    raw_reply: String,
    built: &BuiltPrompt,
    prompt_text: &str,
    retry_fn: F,
) -> String
where
    F: FnOnce(&BuiltPrompt) -> Result<String>,
{
    let Some(leak_reason) = detect_output_identity_or_ip_leak(&raw_reply) else {
        return natural_reply(&raw_reply);
    };
    let dyn_cap = resolve_dynamic_context_chars().unwrap_or(DEFAULT_DYNAMIC_CONTEXT_CHARS);
    let retry_built =
        build_identity_correction_prompt_with_dynamic_cap(built, prompt_text, leak_reason, dyn_cap);
    if let Ok(retried) = retry_fn(&retry_built) {
        if detect_output_identity_or_ip_leak(&retried).is_none() {
            return natural_reply(&retried);
        }
    }
    guarded_fallback(built, prompt_text)
}

fn guarded_fallback(built: &BuiltPrompt, prompt_text: &str) -> String {
    if built.messages.get(1).is_some_and(|(role, s)| {
        role == "system" && s.contains("[Internal Endocrine & Affective State]")
    }) {
        return "I couldn't verify that answer. I'll leave it open.".to_owned();
    }
    let recalled = extract_recalled_snippets_from_prompt(built);
    synthesize_grounded_augur_reply(prompt_text, &recalled)
}

/// Check if a raw `JsonValue` object matches a key, returning `true` when `is_true` or string equals one of `vals`.
fn row_has_telemetry_marker(obj: &BTreeMap<String, JsonValue>, text: &str) -> bool {
    for flag_key in ["synthetic", "is_probe", "is_telemetry"] {
        if obj.get(flag_key).and_then(|v| v.as_bool()) == Some(true) {
            return true;
        }
    }
    for meta_key in ["kind", "tier", "source"] {
        if let Some(val) = obj.get(meta_key).and_then(|v| v.as_str()) {
            let vlow = val.trim().to_ascii_lowercase();
            if matches!(
                vlow.as_str(),
                "telemetry" | "online_check" | "probe" | "health_check" | "stage2_check"
            ) {
                return true;
            }
        }
    }
    let low = text.to_ascii_lowercase();
    for pat in [
        "augur stage 2 online check",
        "stage 2 online check",
        "report sovereign state",
        "cycle 1 readiness",
        "online check:",
        "synthetic_probe",
        "synthetic probe",
        "branching_sigma_mle",
        "alpha_mle",
        "unwired_sensors",
    ] {
        if low.contains(pat) {
            return true;
        }
    }
    low.contains("criticality=")
        && (low.contains("tick=") || low.contains("drives=") || low.contains("cycle:"))
}

pub fn is_technical_or_engineering_query(query: &str) -> bool {
    let low = query.to_ascii_lowercase();
    for phrase in ["messagebus", "augur-monolith", "bus tap", "prefix cache", "kv cache"] {
        if low.contains(phrase) {
            return true;
        }
    }
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_') {
        if matches!(
            tok,
            "code"
                | "coding"
                | "rust"
                | "cargo"
                | "python"
                | "python3"
                | "clippy"
                | "compile"
                | "compiler"
                | "build"
                | "builds"
                | "deploy"
                | "deployed"
                | "deployment"
                | "architecture"
                | "messagebus"
                | "message_bus"
                | "augur-monolith"
                | "distill"
                | "skill"
                | "skills"
                | "catalog"
                | "repo"
                | "git"
                | "commit"
                | "branch"
                | "patch"
                | "bundle"
                | "script"
                | "scripts"
                | "tool"
                | "tools"
                | "bug"
                | "debug"
                | "fix"
                | "error"
                | "panic"
                | "timeout"
                | "latency"
                | "sse"
                | "stream"
                | "streaming"
                | "cache"
                | "kv"
                | "prefill"
                | "token"
                | "tokens"
                | "worker"
                | "rpc"
                | "json"
                | "jsonl"
                | "daemon"
                | "socket"
                | "http"
                | "endpoint"
                | "server"
                | "api"
                | "sdk"
                | "cli"
                | "schema"
                | "docset"
                | "sandbox"
                | "canary"
                | "rollback"
                | "benchmark"
                | "test"
                | "tests"
                | "mutant"
                | "mutants"
                | "linux"
                | "ssh"
                | "crate"
                | "module"
                | "fn"
                | "struct"
        ) {
            return true;
        }
    }
    false
}

/// Run deterministic IP & identity guard with 1x bounded corrective retry + grounded failover.
#[allow(clippy::too_many_arguments)]
pub fn finalize_sovereign_reply(
    spine: Option<&VerifiedSpineBundle>,
    raw_reply: String,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> String {
    finalize_controlled(Lane::Standard, None, spine, raw_reply, built, prompt_text, model, reasoning_level, force_heavy, inference_socket)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_controlled(
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
    spine: Option<&VerifiedSpineBundle>,
    raw_reply: String,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> String {
    guard_and_retry_reply(raw_reply, built, prompt_text, |rb| {
        raw_turn_controlled(
            lane,
            resume,
            spine,
            rb,
            prompt_text,
            model,
            reasoning_level,
            force_heavy,
            inference_socket,
        )
        .map(|o| o.reply)
    })
}

/// Execute one raw inference turn on the configured backend WITHOUT running identity-failover retry yet.
#[allow(clippy::too_many_arguments)]
pub fn execute_raw_turn_on_backend(
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> Result<TurnExecutionOutcome> {
    raw_turn_controlled(Lane::Standard, None, spine, built, prompt_text, model, reasoning_level, force_heavy, inference_socket)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_turn_controlled(
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> Result<TurnExecutionOutcome> {
    raw_turn_with_preview(lane, resume, spine, built, prompt_text, model, reasoning_level,
        force_heavy, inference_socket, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_turn_with_preview(
    lane: Lane,
    resume: Option<&dyn Fn() -> bool>,
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
    mut preview: Option<&mut dyn FnMut(&str)>,
) -> Result<TurnExecutionOutcome> {
    if let Some(m) = model {
        validate_model_identifier_policy_safe(m)?;
    }
    if let Ok(env_model) = std::env::var(ENV_STARTUP_LLM_MODEL) {
        let trimmed = env_model.trim();
        if !trimmed.is_empty() {
            validate_model_identifier_policy_safe(trimmed)?;
        }
    }
    let offload = evaluate_heavy_query_offload(prompt_text, reasoning_level, force_heavy)?;
    let requires_pass1b = model == Some("augur-monolith-pass1b") || model == Some("augur-sovereign-q4");
    if requires_pass1b && spine.is_none() {
        return Err(MonolithError::isolation_blocked(
            "unverified_pass1b_spine: Pass 1B model requires verified AUGUR_SPINE_BUNDLE_DIR",
        ));
    }
    let max_tokens = resolve_startup_max_tokens()?;
    if let Some(sock_path) = inference_socket {
        if let Some(sp) = spine {
            sp.warm_head_pages();
        }
        let temp = resolve_startup_temperature()?;
        let reply = socket_request(sock_path, built, max_tokens, temp, lane, resume)?;
        let backend_used = if spine.is_some() {
            "pure-rust-unix-socket+pass1b-verified".to_string()
        } else {
            "pure-rust-unix-socket".to_string()
        };
        return Ok(TurnExecutionOutcome {
            router: RouterTelemetry::default(),
            reply,
            backend_used,
            offload,
        });
    }

    if offload.offload_target == "augur-moe-mmap" {
        let sp = spine.ok_or_else(|| {
            MonolithError::isolation_blocked(
                "unverified_pass1b_spine: augur-moe-mmap offload requires verified spine bundle",
            )
        })?;
        sp.warm_head_pages();
        return Err(MonolithError::with_exit(
            "moe_mmap_generation_runtime_unavailable",
            69,
            format!(
                "augur-moe-mmap native autoregressive token generator unavailable offline (gguf_tensors={}, spine_run_id={})",
                offload.moe_tensor_count, sp.run_id
            ),
        ));
    }

    if let Some(ref url) = offload.local_llm_url {
        if let Some(sp) = spine {
            sp.warm_head_pages();
        }
        let mut router = RouterTelemetry::default();
        let stream = preview.is_some();
        let attempt = invoke_local_gemma4_http_streaming(url, built, stream, lane, resume, &mut router, |text| {
            if let Some(show) = preview.as_mut() { show(text); }
            true
        });
        let reply = match attempt {
            Err(e) if stream && e.code == "local_gemma4_streaming_not_supported" => {
                invoke_local_gemma4_http_streaming(url, built, false, lane, resume, &mut router, |_| true)?
            }
            result => result?,
        };
        let backend_used = if offload.offload_target == "local-gemma4" {
            "local-gemma4".to_string()
        } else if spine.is_some() {
            "local-gemma4+pass1b-verified".to_string()
        } else {
            "local-gemma4".to_string()
        };
        return Ok(TurnExecutionOutcome {
            router,
            reply,
            backend_used,
            offload,
        });
    }

    if let Some(sp) = spine {
        sp.warm_head_pages();
        return Err(MonolithError::with_exit(
            "pass1b_generation_runtime_unavailable",
            69,
            format!(
                "Pass 1B spine verified (run_id={}) but native offline autoregressive decoder unavailable and no AUGUR_STARTUP_LLM_URL configured",
                sp.run_id
            ),
        ));
    }

    Err(MonolithError::with_exit(
        "inference_runtime_unavailable",
        69,
        "native offline autoregressive decoder unavailable and no AUGUR_STARTUP_LLM_URL configured",
    ))
}

pub fn execute_sovereign_turn_with_socket(
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> Result<TurnExecutionOutcome> {
    execute_sovereign_turn_with_stream(
        spine,
        built,
        prompt_text,
        model,
        reasoning_level,
        force_heavy,
        inference_socket,
        false,
        |_, _, _| {},
    )
}

#[allow(clippy::too_many_arguments)]
pub fn execute_sovereign_turn_with_stream<F>(
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
    stream_deltas: bool,
    on_delta: F,
) -> Result<TurnExecutionOutcome>
where
    F: FnMut(&str, &str, bool),
{
    stream_controlled(None, spine, built, prompt_text, model, reasoning_level, force_heavy, inference_socket, stream_deltas, on_delta)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_controlled<F>(
    resume: Option<&dyn Fn() -> bool>,
    spine: Option<&VerifiedSpineBundle>,
    built: &BuiltPrompt,
    prompt_text: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
    stream_deltas: bool,
    mut on_delta: F,
) -> Result<TurnExecutionOutcome>
where
    F: FnMut(&str, &str, bool),
{
    if inference_socket.is_some() || !stream_deltas {
        let mut outcome = raw_turn_controlled(
            Lane::Standard,
            resume,
            spine,
            built,
            prompt_text,
            model,
            reasoning_level,
            force_heavy,
            inference_socket,
        )?;
        outcome.reply = finalize_controlled(
            Lane::Standard,
            resume,
            spine,
            outcome.reply,
            built,
            prompt_text,
            model,
            reasoning_level,
            force_heavy,
            inference_socket,
        );
        if stream_deltas {
            on_delta(&outcome.reply, &outcome.reply, false);
        }
        return Ok(outcome);
    }

    if let Some(m) = model {
        validate_model_identifier_policy_safe(m)?;
    }
    if let Ok(env_model) = std::env::var(ENV_STARTUP_LLM_MODEL) {
        let trimmed = env_model.trim();
        if !trimmed.is_empty() {
            validate_model_identifier_policy_safe(trimmed)?;
        }
    }
    let offload = evaluate_heavy_query_offload(prompt_text, reasoning_level, force_heavy)?;
    let requires_pass1b = model == Some("augur-monolith-pass1b") || model == Some("augur-sovereign-q4");
    if requires_pass1b && spine.is_none() {
        return Err(MonolithError::isolation_blocked(
            "unverified_pass1b_spine: Pass 1B model requires verified AUGUR_SPINE_BUNDLE_DIR",
        ));
    }
    let _max_tokens = resolve_startup_max_tokens()?;

    if offload.offload_target == "augur-moe-mmap" {
        let sp = spine.ok_or_else(|| {
            MonolithError::isolation_blocked(
                "unverified_pass1b_spine: augur-moe-mmap offload requires verified spine bundle",
            )
        })?;
        sp.warm_head_pages();
        return Err(MonolithError::with_exit(
            "moe_mmap_generation_runtime_unavailable",
            69,
            format!(
                "augur-moe-mmap native autoregressive token generator unavailable offline (gguf_tensors={}, spine_run_id={})",
                offload.moe_tensor_count, sp.run_id
            ),
        ));
    }

    if let Some(ref url) = offload.local_llm_url {
        if let Some(sp) = spine {
            sp.warm_head_pages();
        }
        let mut guard = StreamingIpGuard::new();
        // Keep the original leak guard authoritative, then project safe cumulative text.
        let mut visible = String::new();
        let mut present = |text: &str| {
            let clean = natural_reply(text);
            if clean == visible || clean == "I didn’t give you a useful answer there." {
                return;
            }
            if let Some(delta) = clean.strip_prefix(&visible) {
                on_delta(delta, &clean, false);
            } else {
                on_delta(&clean, &clean, true);
            }
            visible = clean;
        };
        let mut leak_reason_opt: Option<&'static str> = None;
        let mut router = RouterTelemetry::default();
        let sse_attempt = invoke_local_gemma4_http_streaming(url, built, true, Lane::Standard, resume, &mut router, |tok| {
            match guard.push_token(tok) {
                Ok(chunks) => {
                    if !chunks.is_empty() {
                        present(guard.flushed_text());
                    }
                    true
                }
                Err(reason) => {
                    leak_reason_opt = Some(reason);
                    false
                }
            }
        });
        let reply = match sse_attempt {
            Err(e)
                if !guard.had_flushed()
                    && e.code == "local_gemma4_streaming_not_supported" =>
            {
                let raw_reply = invoke_local_gemma4_http_streaming(
                    url, built, false, Lane::Standard, resume, &mut router, |_| true,
                )?;
                let clean_final = guard_and_retry_reply(raw_reply, built, prompt_text, |rb| {
                    invoke_local_gemma4_http(url, rb, resume)
                });
                on_delta(&clean_final, &clean_final, false);
                clean_final
            }
            Err(e) => return Err(e),
            Ok(raw_res) => {
                if leak_reason_opt.is_none() {
                    match guard.finish() {
                        Ok(Some(_)) => present(guard.flushed_text()),
                        Ok(None) => {}
                        Err(reason) => leak_reason_opt = Some(reason),
                    }
                }
                if let Some(leak_reason) = leak_reason_opt {
                    let had_prior_flush = guard.had_flushed();
                    let dyn_cap = resolve_dynamic_context_chars()
                        .unwrap_or(DEFAULT_DYNAMIC_CONTEXT_CHARS);
                    let retry_built = build_identity_correction_prompt_with_dynamic_cap(
                        built,
                        prompt_text,
                        leak_reason,
                        dyn_cap,
                    );
                    let clean_final = match invoke_local_gemma4_http(url, &retry_built, resume) {
                        Ok(retried) if detect_output_identity_or_ip_leak(&retried).is_none() => {
                            natural_reply(&retried)
                        }
                        _ => {
                            guarded_fallback(built, prompt_text)
                        }
                    };
                    on_delta(&clean_final, &clean_final, had_prior_flush);
                    clean_final
                } else {
                    let flushed = guard.flushed_text().to_string();
                    let clean = natural_reply(if flushed.trim().is_empty() { &raw_res } else { &flushed });
                    if clean != visible {
                        on_delta(&clean, &clean, !visible.is_empty());
                    }
                    clean
                }
            }
        };
        let backend_used = if offload.offload_target == "local-gemma4" {
            "local-gemma4".to_string()
        } else if spine.is_some() {
            "local-gemma4+pass1b-verified".to_string()
        } else {
            "local-gemma4".to_string()
        };
        return Ok(TurnExecutionOutcome {
            router,
            reply,
            backend_used,
            offload,
        });
    }

    if let Some(sp) = spine {
        sp.warm_head_pages();
        return Err(MonolithError::with_exit(
            "pass1b_generation_runtime_unavailable",
            69,
            format!(
                "Pass 1B spine verified (run_id={}) but native offline autoregressive decoder unavailable and no AUGUR_STARTUP_LLM_URL configured",
                sp.run_id
            ),
        ));
    }

    Err(MonolithError::with_exit(
        "inference_runtime_unavailable",
        69,
        "native offline autoregressive decoder unavailable and no AUGUR_STARTUP_LLM_URL configured",
    ))
}

/// Resolve optional docset override or `AUGUR_DOCSET_PATH` environment variable.
pub fn resolve_docset_path(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    std::env::var(ENV_DOCSET_PATH)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Load read-only docset records (when configured via override or `AUGUR_DOCSET_PATH`),
/// merge any caller-supplied `extra_records`, and build a cascade-ranked prompt with fail-closed
/// validation and `[ABSTAIN_IF_UNVERIFIED]` guard support.
pub fn prepare_live_cascade_prompt(
    base_input: &PromptBuildInput,
    docset_path_override: Option<&Path>,
    extra_records: &[MemoryRecord],
    offline_fallback: bool,
) -> Result<CascadePromptBuildResult> {
    let mut records = extra_records.to_vec();
    if let Some(path) = resolve_docset_path(docset_path_override) {
        let checked = reject_forbidden_state_path(&path)?;
        records.extend(load_docset_records_readonly(&checked)?);
    }
    Ok(crate::bridge::format_sovereign_prompt_with_cascade(
        base_input,
        &records,
        &CascadeConfig::default(),
        offline_fallback,
    ))
}

#[derive(Debug, Clone, Default)]
pub struct LoadedStateContext {
    pub state_dir: Option<PathBuf>,
    pub self_episodes: Vec<String>,
    pub workspace_facts_ro: Vec<String>,
    pub identity_records: Vec<MemoryRecord>,
    pub(crate) raw_identity_records: Vec<MemoryRecord>,
    pub factory_context_ro: Vec<String>,
    pub recent_turns: Vec<(String, String)>,
}

fn reject_forbidden_state_path(path: &Path) -> Result<PathBuf> {
    let checked = assert_isolated_store_path(path)?;
    let low = checked.to_string_lossy().to_ascii_lowercase();
    if low.contains("messagebus") || low.contains("board.jsonl") {
        return Err(MonolithError::isolation_blocked(
            "direct messagebus/board.jsonl access prohibited inside worker state_dir",
        ));
    }
    if path.is_relative() {
        if let Some(pwd_os) = std::env::var_os("PWD") {
            let pwd_p = PathBuf::from(&pwd_os);
            if pwd_p.is_absolute() {
                let _ = assert_isolated_store_path(&pwd_p)?;
            }
        }
    }
    Ok(checked)
}

/// Resolve isolated `--state-dir`, `AUGUR_STATE_DIR`, or `$HOME/.local/state/augur` fail-closed.
pub fn resolve_worker_state_dir(
    explicit: Option<&Path>,
    allow_nonexistent_explicit: bool,
) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit {
        let checked = reject_forbidden_state_path(p)?;
        match fs::symlink_metadata(&checked) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return Err(MonolithError::isolation_blocked(format!(
                        "state_dir is symlink or non-directory: {}",
                        checked.display()
                    )));
                }
                return Ok(Some(checked));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if allow_nonexistent_explicit {
                    return Ok(Some(checked));
                }
                return Ok(Some(checked));
            }
            Err(e) => {
                return Err(MonolithError::isolation_blocked(format!(
                    "state_dir stat failed {}: {e}",
                    checked.display()
                )));
            }
        }
    }

    if let Ok(env_sd) = std::env::var(ENV_STATE_DIR) {
        let trimmed = env_sd.trim();
        if !trimmed.is_empty() {
            return resolve_worker_state_dir(Some(Path::new(trimmed)), allow_nonexistent_explicit);
        }
    }

    if let Ok(home_raw) = std::env::var("HOME") {
        let trimmed = home_raw.trim();
        if !trimmed.is_empty() {
            let cand = PathBuf::from(trimmed).join(".local").join("state").join("augur");
            let checked = reject_forbidden_state_path(&cand)?;
            match fs::symlink_metadata(&checked) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                        return Err(MonolithError::isolation_blocked(format!(
                            "default state_dir is symlink or non-directory: {}",
                            checked.display()
                        )));
                    }
                    return Ok(Some(checked));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(if allow_nonexistent_explicit {
                        Some(checked)
                    } else {
                        None
                    });
                }
                Err(e) => {
                    return Err(MonolithError::isolation_blocked(format!(
                        "default state_dir stat failed {}: {e}",
                        checked.display()
                    )));
                }
            }
        }
    }

    Ok(None)
}

fn read_jsonl_objects_if_present(path: &Path) -> Result<Vec<BTreeMap<String, JsonValue>>> {
    let checked = reject_forbidden_state_path(path)?;
    match fs::symlink_metadata(&checked) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(MonolithError::isolation_blocked(format!(
                "state file stat failed {}: {e}",
                checked.display()
            )));
        }
    }
    let bytes = read_regular_nofollow(&checked).map_err(|e| {
        if e.exit_code == 65 {
            e
        } else {
            MonolithError::with_exit(e.code, 65, e.detail)
        }
    })?;
    let text = String::from_utf8(bytes)
        .map_err(|_| MonolithError::with_exit("corrupt_state_jsonl", 65, "non-UTF8 state JSONL"))?;
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let val = strict_json_parse(t).map_err(|e| {
            MonolithError::with_exit(
                "corrupt_state_jsonl",
                65,
                format!("invalid JSONL {} line {}: {}", checked.display(), idx + 1, e.detail),
            )
        })?;
        let obj = val.as_obj().ok_or_else(|| {
            MonolithError::with_exit(
                "corrupt_state_jsonl",
                65,
                format!("non-object JSONL {} line {}", checked.display(), idx + 1),
            )
        })?;
        rows.push(obj.clone());
    }
    Ok(rows)
}

fn score_text_overlap(query_terms: &BTreeSet<String>, text: &str) -> usize {
    if query_terms.is_empty() {
        return 0;
    }
    let terms = tokenize_terms(text);
    terms.iter().filter(|t| query_terms.contains(*t)).count()
}

fn extract_thread_alias(obj: &BTreeMap<String, JsonValue>) -> Option<String> {
    obj.get("thread_id")
        .or_else(|| obj.get("threadId"))
        .or_else(|| obj.get("session_id"))
        .or_else(|| obj.get("sessionId"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn extract_turn_pair(obj: &BTreeMap<String, JsonValue>) -> Option<(String, String, String)> {
    let tid = extract_thread_alias(obj).unwrap_or_else(|| "default".to_string());
    let user = obj
        .get("user_prompt")
        .or_else(|| obj.get("prompt"))
        .or_else(|| obj.get("user"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)?;
    let assistant = obj
        .get("assistant_reply")
        .or_else(|| obj.get("reply"))
        .or_else(|| obj.get("assistant"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)?;
    Some((tid, user, assistant))
}

type LoadedEpisodesAndTurns = (Vec<String>, Vec<(String, String)>);

fn committed_turn_key(obj: &BTreeMap<String, JsonValue>) -> Option<(String, String)> {
    let tid = extract_thread_alias(obj)?;
    let turn_id = obj
        .get("turn_id")
        .or_else(|| obj.get("turnId"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)?;
    Some((tid, turn_id))
}

fn is_tracked_commit_row(obj: &BTreeMap<String, JsonValue>) -> bool {
    obj.get("schema_version")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s == "augur.turn/1")
}

fn load_episodes_and_turns(
    dir: &Path,
    thread_id: &str,
    query: &str,
) -> Result<LoadedEpisodesAndTurns> {
    let wt_rows = read_jsonl_objects_if_present(&dir.join("worker_turns.jsonl"))?;
    let ep_rows = read_jsonl_objects_if_present(&dir.join("episodes.jsonl"))?;
    let turn_rows = read_jsonl_objects_if_present(&dir.join("turns.jsonl"))?;
    let query_terms: BTreeSet<String> = tokenize_terms(query).into_iter().collect();

    let wt_keys: BTreeSet<(String, String)> =
        wt_rows.iter().filter_map(committed_turn_key).collect();
    let t_keys: BTreeSet<(String, String)> =
        turn_rows.iter().filter_map(committed_turn_key).collect();
    let e_keys: BTreeSet<(String, String)> =
        ep_rows.iter().filter_map(committed_turn_key).collect();
    let row_commit_visible = |obj: &BTreeMap<String, JsonValue>| -> bool {
        if !is_tracked_commit_row(obj) {
            return true;
        }
        let Some(key) = committed_turn_key(obj) else {
            return false;
        };
        wt_keys.contains(&key) && t_keys.contains(&key) && e_keys.contains(&key)
    };

    let mut raw_episodes: Vec<(usize, u64, String)> = Vec::new();
    for (idx, obj) in ep_rows.iter().enumerate() {
        if !row_commit_visible(obj) {
            continue;
        }
        let kind = obj.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        if !kind.is_empty() && kind != "episode_event" && kind != "turn" {
            continue;
        }
        // Strictly scope every turn-derived episode to exact thread_id; allow non-turn ambient/consolidated bootstrap or shared episodes.
        let ep_tid = extract_thread_alias(obj);
        let is_turn_derived = obj.get("turn_id").or_else(|| obj.get("turnId")).is_some()
            || kind == "turn"
            || extract_turn_pair(obj).is_some();
        if is_turn_derived {
            if ep_tid.as_deref() != Some(thread_id) {
                continue;
            }
        } else {
            let explicit_shared = obj
                .get("scope")
                .and_then(|v| v.as_str())
                .is_some_and(|s| {
                    s.eq_ignore_ascii_case("shared") || s.eq_ignore_ascii_case("global")
                });
            let bootstrap_tier = obj
                .get("tier")
                .and_then(|v| v.as_str())
                .is_some_and(|s| {
                    s.eq_ignore_ascii_case("ambient") || s.eq_ignore_ascii_case("consolidated")
                });
            let allowed = ep_tid.is_none()
                || ep_tid.as_deref() == Some(thread_id)
                || explicit_shared
                || bootstrap_tier;
            if !allowed {
                continue;
            }
        }
        let text = if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
            sanitize_public_memory_snippet(t)
        } else if let Some((_, u, a)) = extract_turn_pair(obj) {
            sanitize_public_memory_snippet(&format!("User: {u} | Augur: {a}"))
        } else {
            continue;
        };
        if text.is_empty()
            || row_has_telemetry_marker(obj, &text)
            || detect_output_identity_or_ip_leak(&text).is_some()
        {
            continue;
        }
        let seq_ts = obj
            .get("seq")
            .or_else(|| obj.get("event_ts"))
            .or_else(|| obj.get("ts"))
            .and_then(|v| v.as_i64())
            .unwrap_or(idx as i64)
            .max(0) as u64;
        let overlap = score_text_overlap(&query_terms, &text);
        raw_episodes.push((overlap, seq_ts, text));
    }

    let mut recent_turns: Vec<(String, String)> = Vec::new();
    for (idx, obj) in turn_rows.iter().enumerate() {
        if !row_commit_visible(obj) {
            continue;
        }
        let Some((tid, u, a)) = extract_turn_pair(obj) else {
            continue;
        };
        if tid != thread_id {
            continue;
        }
        let cu = sanitize_public_memory_snippet(&u);
        let ca = sanitize_public_memory_snippet(&a);
        if cu.is_empty()
            || ca.is_empty()
            || row_has_telemetry_marker(obj, &u)
            || row_has_telemetry_marker(obj, &a)
        {
            continue;
        }
        recent_turns.push(("user".to_string(), cu.clone()));
        recent_turns.push(("assistant".to_string(), ca.clone()));
        let summary = format!("User: {cu} | Augur: {ca}");
        if detect_output_identity_or_ip_leak(&summary).is_none() {
            let ts = obj
                .get("ts")
                .or_else(|| obj.get("seq"))
                .and_then(|v| v.as_i64())
                .unwrap_or(idx as i64)
                .max(0) as u64;
            let overlap = score_text_overlap(&query_terms, &summary);
            raw_episodes.push((overlap, ts, summary));
        }
    }
    if recent_turns.len() > 16 {
        recent_turns = recent_turns.split_off(recent_turns.len() - 16);
    }

    // Prioritize relevant matches plus newest episodes within RECALL_K (50).
    let mut relevant: Vec<(usize, u64, String)> =
        raw_episodes.iter().filter(|(ov, _, _)| *ov > 0).cloned().collect();
    relevant.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let mut out_eps: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (_, _, t) in relevant.into_iter().take(RECALL_K / 2) {
        if seen.insert(t.clone()) {
            out_eps.push(t);
        }
    }
    for (_, _, t) in raw_episodes.into_iter().rev() {
        if out_eps.len() >= RECALL_K {
            break;
        }
        if seen.insert(t.clone()) {
            out_eps.push(t);
        }
    }
    Ok((out_eps, recent_turns))
}

fn load_factory_lessons_ranked(dir: &Path, query: &str) -> Result<Vec<String>> {
    if !is_technical_or_engineering_query(query) {
        return Ok(Vec::new());
    }
    let unified_rows = read_jsonl_objects_if_present(&dir.join("unified_messagebus_distill.jsonl"))?;
    let distill_rows = read_jsonl_objects_if_present(&dir.join("distill_corpus.jsonl"))?;
    let mut records: Vec<MemoryRecord> = Vec::new();
    let mut latest_clean: Vec<String> = Vec::new();

    for (idx, obj) in unified_rows.iter().enumerate() {
        let rid = obj
            .get("record_id")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("ubd_{idx}"));
        let polarity = obj.get("polarity").and_then(|v| v.as_str()).unwrap_or("prefer");
        if polarity.eq_ignore_ascii_case("avoid") {
            continue;
        }
        if obj.get("verified").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        let target = obj
            .get("target")
            .or_else(|| obj.get("summary"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let prompt = obj.get("prompt").and_then(|v| v.as_str()).unwrap_or("").trim();
        let combined = if target.is_empty() {
            prompt.to_string()
        } else if prompt.is_empty() {
            target.to_string()
        } else {
            format!("[{polarity}] {prompt} -> {target}")
        };
        let mut tags: Vec<String> = Vec::new();
        for key in ["context_tags", "skills"] {
            if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        let t = s.trim();
                        if !t.is_empty() {
                            tags.push(t.to_string());
                        }
                    }
                }
            }
        }
        let clean = sanitize_public_memory_snippet(&combined);
        if clean.is_empty() || detect_output_identity_or_ip_leak(&clean).is_some() {
            continue;
        }
        let seq = obj.get("seq").and_then(|v| v.as_i64()).unwrap_or(0).max(0) as u64;
        latest_clean.push(clean.clone());
        records.push(
            MemoryRecord::workspace(rid, clean)
                .with_tags(tags)
                .with_updated_at(seq)
                .with_verified(true),
        );
    }

    for (idx, obj) in distill_rows.iter().enumerate() {
        if obj
            .get("polarity")
            .and_then(|v| v.as_str())
            .is_some_and(|p| p.eq_ignore_ascii_case("avoid"))
        {
            continue;
        }
        if obj.get("verified").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        let prompt = obj.get("prompt").and_then(|v| v.as_str()).unwrap_or("").trim();
        let reply = obj
            .get("spoken_reply")
            .or_else(|| obj.get("summary"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let combined = if reply.is_empty() {
            prompt.to_string()
        } else if prompt.is_empty() {
            reply.to_string()
        } else {
            format!("{prompt} -> {reply}")
        };
        let clean = sanitize_public_memory_snippet(&combined);
        if clean.is_empty() || detect_output_identity_or_ip_leak(&clean).is_some() {
            continue;
        }
        let ts = obj
            .get("logical_ts")
            .or_else(|| obj.get("cycle"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
            .max(0) as u64;
        latest_clean.push(clean.clone());
        records.push(
            MemoryRecord::workspace(format!("distill_{idx}"), clean)
                .with_updated_at(ts)
                .with_verified(true),
        );
    }

    if records.is_empty() {
        return Ok(Vec::new());
    }
    let ranked = run_memory_cascade(
        query,
        &records,
        &CascadeConfig {
            max_results: 4,
            max_context_chars: 600,
            min_score_milli: 0,
            abstention_enabled: false,
        },
    );
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for hit in ranked.hits {
        if !hit.record.verified {
            continue;
        }
        let t = hit.record.text;
        if seen.insert(t.clone()) {
            out.push(t);
        }
    }
    for item in latest_clean.into_iter().rev() {
        if out.len() >= 4 {
            break;
        }
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    Ok(out)
}

fn filter_and_sanitize_verified_active(records: Vec<MemoryRecord>) -> Vec<MemoryRecord> {
    let mut out = Vec::new();
    for mut rec in records {
        let clean = sanitize_public_memory_snippet(&rec.text);
        if clean.is_empty() || detect_output_identity_or_ip_leak(&clean).is_some() {
            continue;
        }
        rec.text = clean;
        out.push(rec);
    }
    out
}

#[allow(clippy::type_complexity)]
fn identity_winner_rank_key(
    rec: &MemoryRecord,
) -> (
    bool,
    u64,
    u16,
    &str,
    u8,
    &str,
    &str,
    &str,
    &str,
    &[String],
) {
    (
        rec.verified,
        rec.updated_at_unix,
        rec.confidence_milli,
        rec.id.as_str(),
        rec.plane.priority(),
        rec.text.as_str(),
        rec.canonical_key.as_deref().unwrap_or(""),
        rec.docset_id.as_deref().unwrap_or(""),
        rec.supersedes_id.as_deref().unwrap_or(""),
        rec.tags.as_slice(),
    )
}

fn resolve_and_filter_verified_active(records: &[MemoryRecord]) -> Vec<MemoryRecord> {
    let mut by_id: BTreeMap<String, MemoryRecord> = BTreeMap::new();
    for rec in records {
        if rec.id.trim().is_empty() {
            continue;
        }
        match by_id.get(&rec.id) {
            Some(existing) if identity_winner_rank_key(existing) >= identity_winner_rank_key(rec) => {}
            _ => {
                by_id.insert(rec.id.clone(), rec.clone());
            }
        }
    }
    let mut contracted_verified: Vec<MemoryRecord> = Vec::new();
    for (id, rec) in &by_id {
        if !rec.verified {
            continue;
        }
        let mut visited: BTreeSet<String> = BTreeSet::new();
        visited.insert(id.clone());
        let mut cur_parent = rec.supersedes_id.as_deref().map(str::trim);
        let mut effective_parent: Option<String> = None;
        while let Some(next_id) = cur_parent {
            if next_id.is_empty() {
                break;
            }
            if next_id == id.as_str() {
                effective_parent = None;
                break;
            }
            if !visited.insert(next_id.to_string()) {
                effective_parent = None;
                break;
            }
            let Some(next_rec) = by_id.get(next_id) else {
                break;
            };
            if next_rec.verified {
                effective_parent = Some(next_id.to_string());
                break;
            }
            cur_parent = next_rec.supersedes_id.as_deref().map(str::trim);
        }
        let mut cloned = rec.clone();
        cloned.supersedes_id = effective_parent;
        contracted_verified.push(cloned);
    }
    let resolved = resolve_supersession(&contracted_verified);
    filter_and_sanitize_verified_active(resolved.active)
}

fn load_identity_records(dir: &Path) -> Result<Vec<MemoryRecord>> {
    let id_path = dir.join("identity-docset.jsonl");
    let checked = reject_forbidden_state_path(&id_path)?;
    match fs::symlink_metadata(&checked) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(MonolithError::isolation_blocked(format!(
                "identity docset stat failed {}: {e}",
                checked.display()
            )));
        }
    }
    load_docset_records_readonly(&checked)
}

fn load_identity_workspace_facts(records: &[MemoryRecord], query: &str) -> Vec<String> {
    if records.is_empty() {
        return Vec::new();
    }
    let active = resolve_and_filter_verified_active(records);
    let ranked = run_memory_cascade(
        query,
        &active,
        &CascadeConfig {
            max_results: RECALL_K,
            max_context_chars: 2600,
            min_score_milli: 0,
            abstention_enabled: false,
        },
    );
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for hit in ranked.hits {
        if hit.record.verified && seen.insert(hit.record.text.clone()) {
            out.push(hit.record.text);
        }
    }
    out
}

fn clip_clean_text(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let mut clipped: String = text.chars().take(max_chars - 3).collect();
    if let Some(ws) = clipped.rfind(char::is_whitespace) {
        if ws >= (max_chars / 2) {
            clipped.truncate(ws);
        }
    }
    clipped = clipped.trim_end().to_string();
    clipped.push_str("...");
    clipped
}

fn cap_plane_items(
    items: Vec<String>,
    max_items: usize,
    max_chars: usize,
    per_item_chars: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut used = 0usize;
    let item_cap = per_item_chars.min(max_chars.saturating_sub(4));
    for item in items {
        if out.len() >= max_items {
            break;
        }
        let clipped = clip_clean_text(&item, item_cap);
        if clipped.is_empty() {
            continue;
        }
        let len = clipped.chars().count().saturating_add(4);
        if used.saturating_add(len) > max_chars {
            let rem = max_chars.saturating_sub(used).saturating_sub(4);
            if out.is_empty() && rem >= 16 {
                let first_fit = clip_clean_text(&clipped, rem);
                if !first_fit.is_empty() {
                    out.push(first_fit);
                }
            }
            break;
        }
        used = used.saturating_add(len);
        out.push(clipped);
    }
    out
}

fn cap_recent_turns(
    turns: Vec<(String, String)>,
    max_entries: usize,
    max_chars: usize,
    per_entry_chars: usize,
) -> Vec<(String, String)> {
    let start = turns.len().saturating_sub(max_entries);
    let mut kept = Vec::new();
    let mut used = 0usize;
    for (role, text) in turns.into_iter().skip(start).rev() {
        let clipped = clip_clean_text(&text, per_entry_chars);
        let cost = role.chars().count() + clipped.chars().count() + 6;
        if used.saturating_add(cost) > max_chars {
            break;
        }
        used = used.saturating_add(cost);
        kept.push((role, clipped));
    }
    kept.reverse();
    kept
}

fn plane_char_total(items: &[String]) -> usize {
    items.iter().map(|s| s.chars().count() + 4).sum()
}

fn turns_char_total(turns: &[(String, String)]) -> usize {
    turns
        .iter()
        .map(|(r, t)| r.chars().count() + t.chars().count() + 6)
        .sum()
}

/// Load Plane 1 episodes, per-thread turns, distilled factory lessons, and verified identity
/// facts from an isolated state dir (`--state-dir` / `AUGUR_STATE_DIR` / `$HOME/.local/state/augur`),
/// strictly bounded by `AUGUR_DYNAMIC_CONTEXT_CHARS` (default `480`).
pub fn load_state_memory_context(
    explicit_state_dir: Option<&Path>,
    thread_id: &str,
    query: &str,
) -> Result<LoadedStateContext> {
    let dyn_budget = resolve_dynamic_context_chars()?;
    let mut ctx = LoadedStateContext::default();
    ctx.workspace_facts_ro
        .push(AUGUR_GROUNDED_IDENTITY_FACT.to_string());

    let Some(dir) = resolve_worker_state_dir(explicit_state_dir, false)? else {
        return Ok(ctx);
    };
    ctx.state_dir = Some(dir.clone());
    if !dir.exists() {
        return Ok(ctx);
    }

    let id_records = load_identity_records(&dir)?;
    let active_id_records = resolve_and_filter_verified_active(&id_records);
    let static_candidates: Vec<MemoryRecord> = active_id_records
        .iter()
        .filter(|r| is_kv_static_identity_record(r))
        .cloned()
        .collect();
    let (_, included_static, overflow_static) =
        compile_kv_static_system_prefix_partitioned(&static_candidates);
    let has_static_identity = !included_static.is_empty();
    let mut dynamic_id_records: Vec<MemoryRecord> = active_id_records
        .iter()
        .filter(|r| !is_kv_static_identity_record(r))
        .cloned()
        .collect();
    for rec in overflow_static {
        if !dynamic_id_records.iter().any(|existing| existing.id == rec.id) {
            dynamic_id_records.push(rec);
        }
    }
    let id_facts = load_identity_workspace_facts(&dynamic_id_records, query);
    ctx.identity_records = active_id_records;
    ctx.raw_identity_records = id_records;

    if has_static_identity {
        ctx.workspace_facts_ro.clear();
    } else if id_facts.iter().any(|f| {
        let low = f.to_ascii_lowercase();
        low.contains("augur") && low.contains("augmentation ai")
    }) {
        // Explicit verified identity record already supplies grounded Augur/Augmentation AI wording;
        // avoid duplicating AUGUR_GROUNDED_IDENTITY_FACT inside the compact 480-char dynamic budget.
        ctx.workspace_facts_ro.clear();
    }
    for f in id_facts {
        if ctx.workspace_facts_ro.len() >= RECALL_K {
            break;
        }
        if !ctx.workspace_facts_ro.contains(&f) {
            ctx.workspace_facts_ro.push(f);
        }
    }

    let (eps, turns) = load_episodes_and_turns(&dir, thread_id, query)?;
    let factory = load_factory_lessons_ranked(&dir, query)?;

    let non_empty_other =
        usize::from(!turns.is_empty()) + usize::from(!eps.is_empty()) + usize::from(!factory.is_empty());
    let raw_wf = ctx.workspace_facts_ro.clone();
    let wf_cap = if non_empty_other == 0 {
        dyn_budget
    } else {
        (dyn_budget / 2).max(252.min(dyn_budget))
    };
    ctx.workspace_facts_ro = cap_plane_items(raw_wf.clone(), 4, wf_cap, wf_cap);
    let wf_used = plane_char_total(&ctx.workspace_facts_ro);
    let rem_after_wf = dyn_budget.saturating_sub(wf_used);

    let share = rem_after_wf.checked_div(non_empty_other).unwrap_or(0);

    ctx.recent_turns = cap_recent_turns(turns.clone(), 4, share, 160);
    ctx.self_episodes = cap_plane_items(eps.clone(), 3, share, 160);
    ctx.factory_context_ro = cap_plane_items(factory.clone(), 2, share, 180);

    // Redistribute any unused share from compact planes while strictly preserving sum <= dyn_budget.
    let used_other = turns_char_total(&ctx.recent_turns)
        + plane_char_total(&ctx.self_episodes)
        + plane_char_total(&ctx.factory_context_ro);
    let mut spare = rem_after_wf.saturating_sub(used_other);
    if spare > 0 && !turns.is_empty() {
        let cur = turns_char_total(&ctx.recent_turns);
        let budget = cur.saturating_add(spare);
        ctx.recent_turns = cap_recent_turns(turns, 4, budget, 180);
        let new_used = turns_char_total(&ctx.recent_turns);
        spare = budget.saturating_sub(new_used);
    }
    if spare > 0 && !raw_wf.is_empty() {
        let cur = plane_char_total(&ctx.workspace_facts_ro);
        let budget = cur.saturating_add(spare);
        ctx.workspace_facts_ro = cap_plane_items(raw_wf, 4, budget, 260);
        let new_used = plane_char_total(&ctx.workspace_facts_ro);
        spare = budget.saturating_sub(new_used);
    }
    if spare > 0 && !factory.is_empty() {
        let cur = plane_char_total(&ctx.factory_context_ro);
        let budget = cur.saturating_add(spare);
        ctx.factory_context_ro = cap_plane_items(factory, 2, budget, 180);
        let new_used = plane_char_total(&ctx.factory_context_ro);
        spare = budget.saturating_sub(new_used);
    }
    if spare > 0 && !eps.is_empty() {
        let cur = plane_char_total(&ctx.self_episodes);
        let budget = cur.saturating_add(spare);
        ctx.self_episodes = cap_plane_items(eps, 3, budget, 180);
    }
    Ok(ctx)
}

struct StateJsonlPreflight {
    path: PathBuf,
    existed: bool,
    orig_len: u64,
    orig_mode: u32,
    needs_leading_newline: bool,
    rows: Vec<BTreeMap<String, JsonValue>>,
    file: Option<File>,
}

struct StateTxnRollback {
    path: PathBuf,
    created_new: bool,
    orig_len: u64,
    orig_mode: u32,
}

fn row_matches_thread_turn(
    obj: &BTreeMap<String, JsonValue>,
    thread_id: &str,
    turn_id: &str,
) -> bool {
    let same_turn = obj
        .get("turn_id")
        .or_else(|| obj.get("turnId"))
        .and_then(|v| v.as_str())
        == Some(turn_id);
    if !same_turn {
        return false;
    }
    extract_thread_alias(obj).as_deref() == Some(thread_id)
}

fn preflight_state_jsonl_for_append(path: &Path) -> Result<StateJsonlPreflight> {
    let checked = reject_forbidden_state_path(path)?;
    match fs::symlink_metadata(&checked) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                return Err(MonolithError::isolation_blocked(format!(
                    "symlink or non-regular state JSONL refused: {}",
                    checked.display()
                )));
            }
            if meta.nlink() != 1 {
                return Err(MonolithError::isolation_blocked(format!(
                    "hardlinked state JSONL refused (nlink={}): {}",
                    meta.nlink(),
                    checked.display()
                )));
            }
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(O_NOFOLLOW_FLAG)
                .open(&checked)
                .map_err(|e| {
                    MonolithError::with_exit(
                        "persist_open_failed",
                        65,
                        format!("cannot open state JSONL {} for rw: {e}", checked.display()),
                    )
                })?;
            let fmeta = file.metadata().map_err(|e| {
                MonolithError::with_exit("persist_stat_failed", 65, format!("fstat failed: {e}"))
            })?;
            if fmeta.file_type().is_symlink()
                || !fmeta.file_type().is_file()
                || fmeta.nlink() != 1
                || fmeta.ino() != meta.ino()
            {
                return Err(MonolithError::isolation_blocked(format!(
                    "opened state JSONL failed descriptor link/inode check: {}",
                    checked.display()
                )));
            }
            let mut buf = Vec::new();
            file.read_to_end(&mut buf).map_err(|e| {
                MonolithError::with_exit(
                    "persist_read_failed",
                    65,
                    format!("failed reading state JSONL {}: {e}", checked.display()),
                )
            })?;
            let text = String::from_utf8(buf).map_err(|_| {
                MonolithError::with_exit("corrupt_state_jsonl", 65, "non-UTF8 state JSONL")
            })?;
            let mut rows = Vec::new();
            for (idx, line) in text.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let val = strict_json_parse(t).map_err(|e| {
                    MonolithError::with_exit(
                        "corrupt_state_jsonl",
                        65,
                        format!("invalid JSONL {} line {}: {}", checked.display(), idx + 1, e.detail),
                    )
                })?;
                let obj = val.as_obj().ok_or_else(|| {
                    MonolithError::with_exit(
                        "corrupt_state_jsonl",
                        65,
                        format!("non-object JSONL {} line {}", checked.display(), idx + 1),
                    )
                })?;
                rows.push(obj.clone());
            }
            let orig_len = text.len() as u64;
            let needs_leading_newline = !text.is_empty() && !text.ends_with('\n');
            Ok(StateJsonlPreflight {
                path: checked,
                existed: true,
                orig_len,
                orig_mode: meta.mode() & 0o777,
                needs_leading_newline,
                rows,
                file: Some(file),
            })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(StateJsonlPreflight {
            path: checked,
            existed: false,
            orig_len: 0,
            orig_mode: 0o600,
            needs_leading_newline: false,
            rows: Vec::new(),
            file: None,
        }),
        Err(e) => Err(MonolithError::with_exit(
            "persist_stat_failed",
            65,
            format!("state JSONL stat failed {}: {e}", checked.display()),
        )),
    }
}

fn rollback_state_txn(entries: Vec<StateTxnRollback>) {
    for entry in entries.into_iter().rev() {
        if entry.created_new {
            let _ = fs::remove_file(&entry.path);
        } else if let Ok(f) = OpenOptions::new()
            .write(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&entry.path)
        {
            let _ = f.set_len(entry.orig_len);
            let _ = f.sync_all();
            let _ = f.set_permissions(fs::Permissions::from_mode(entry.orig_mode));
        }
    }
}

fn apply_state_jsonl_append(
    mut pre: StateJsonlPreflight,
    line: &str,
    applied: &mut Vec<StateTxnRollback>,
) -> Result<()> {
    let mut payload = Vec::with_capacity(line.len() + 2);
    if pre.needs_leading_newline {
        payload.push(b'\n');
    }
    payload.extend_from_slice(line.as_bytes());
    payload.push(b'\n');

    if pre.existed {
        let mut f = pre.file.take().ok_or_else(|| {
            MonolithError::with_exit("persist_open_failed", 65, "missing preopened file handle")
        })?;
        f.seek(SeekFrom::End(0)).map_err(|e| {
            MonolithError::with_exit("persist_write_failed", 65, format!("seek failed: {e}"))
        })?;
        applied.push(StateTxnRollback {
            path: pre.path.clone(),
            created_new: false,
            orig_len: pre.orig_len,
            orig_mode: pre.orig_mode,
        });
        f.write_all(&payload)
            .and_then(|_| {
                f.set_permissions(fs::Permissions::from_mode(0o600))?;
                f.sync_all()
            })
            .map_err(|e| {
                MonolithError::with_exit(
                    "persist_write_failed",
                    65,
                    format!("write/sync failed {}: {e}", pre.path.display()),
                )
            })?;
    } else {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .mode(0o600)
            .open(&pre.path)
            .map_err(|e| {
                MonolithError::with_exit(
                    "persist_open_failed",
                    65,
                    format!("create failed {}: {e}", pre.path.display()),
                )
            })?;
        applied.push(StateTxnRollback {
            path: pre.path.clone(),
            created_new: true,
            orig_len: 0,
            orig_mode: 0o600,
        });
        let fmeta = f.metadata().map_err(|e| {
            MonolithError::with_exit("persist_stat_failed", 65, format!("fstat failed: {e}"))
        })?;
        if fmeta.nlink() != 1 || !fmeta.file_type().is_file() {
            return Err(MonolithError::isolation_blocked(format!(
                "created state JSONL failed descriptor link check: {}",
                pre.path.display()
            )));
        }
        f.write_all(&payload)
            .and_then(|_| {
                f.set_permissions(fs::Permissions::from_mode(0o600))?;
                f.sync_all()
            })
            .map_err(|e| {
                MonolithError::with_exit(
                    "persist_write_failed",
                    65,
                    format!("write/sync failed {}: {e}", pre.path.display()),
                )
            })?;
    }
    Ok(())
}

fn extract_structured_turn_payload(
    rows: &[BTreeMap<String, JsonValue>],
    thread_id: &str,
    turn_id: &str,
) -> Option<(String, String)> {
    for obj in rows {
        if !row_matches_thread_turn(obj, thread_id, turn_id) {
            continue;
        }
        // Keep exact persisted user_prompt / assistant_reply distinct from display trimming.
        if let (Some(u), Some(a)) = (
            obj.get("user_prompt")
                .or_else(|| obj.get("prompt"))
                .and_then(|v| v.as_str()),
            obj.get("assistant_reply")
                .or_else(|| obj.get("reply"))
                .and_then(|v| v.as_str()),
        ) {
            return Some((u.to_string(), a.to_string()));
        }
    }
    None
}

fn extract_existing_turn_payload(
    rows: &[BTreeMap<String, JsonValue>],
    thread_id: &str,
    turn_id: &str,
    authoritative: Option<&(String, String)>,
) -> Option<(String, String)> {
    if let Some(pair) = extract_structured_turn_payload(rows, thread_id, turn_id) {
        return Some(pair);
    }
    for obj in rows {
        if !row_matches_thread_turn(obj, thread_id, turn_id) {
            continue;
        }
        if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
            if let Some((auth_u, auth_a)) = authoritative {
                let expected = format!("User: {auth_u} | Augur: {auth_a}");
                if t == expected {
                    return Some((auth_u.clone(), auth_a.clone()));
                }
                return Some((t.to_string(), String::new()));
            }
            if let Some(rest) = t.strip_prefix("User: ") {
                if let Some((u, a)) = rest.rsplit_once(" | Augur: ") {
                    return Some((u.to_string(), a.to_string()));
                }
            }
        }
    }
    None
}

struct TurnReconcileState {
    has_w: bool,
    has_t: bool,
    has_e: bool,
    clean_prompt: String,
    canonical_pair: Option<(String, String)>,
}

/// Read-only preflight result for `worker turn/run` before emitting checkpoints or calling inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnPreflightStatus {
    New { },
    PartialMatch,
    AlreadyCommitted { reply: String },
}

// Keep workspace identity separate from text used by retrieval and display.
#[derive(Clone, Copy)]
pub(crate) struct DurableInput<'a> {
    pub prompt: &'a str,
    pub workspace_sha256: Option<&'a str>,
}

fn reconcile_existing_turn_records(
    w_rows: &[BTreeMap<String, JsonValue>],
    t_rows: &[BTreeMap<String, JsonValue>],
    e_rows: &[BTreeMap<String, JsonValue>],
    thread_id: &str,
    turn_id: &str,
    input: DurableInput<'_>,
) -> Result<TurnReconcileState> {
    // Check even partial or duplicate rows before replay or interrupted-turn repair.
    for row in w_rows.iter().chain(t_rows).chain(e_rows) {
        if row_matches_thread_turn(row, thread_id, turn_id) {
            let matches = match (row.get("workspace_sha256"), input.workspace_sha256) {
                (None, None) => true,
                (Some(JsonValue::Str(saved)), Some(expected)) => saved == expected,
                _ => false,
            };
            if !matches {
                return Err(MonolithError::with_exit(
                    "turn_id_workspace_conflict", 65, "workspace differs from committed turn",
                ));
            }
        }
    }
    let user_prompt = input.prompt;
    let has_w = w_rows
        .iter()
        .any(|o| row_matches_thread_turn(o, thread_id, turn_id));
    let has_t = t_rows
        .iter()
        .any(|o| row_matches_thread_turn(o, thread_id, turn_id));
    let has_e = e_rows
        .iter()
        .any(|o| row_matches_thread_turn(o, thread_id, turn_id));

    let (clean_prompt, _) = redact_secrets(user_prompt);

    let mut struct_payloads = Vec::new();
    for s_opt in [
        extract_structured_turn_payload(w_rows, thread_id, turn_id),
        extract_structured_turn_payload(t_rows, thread_id, turn_id),
        extract_structured_turn_payload(e_rows, thread_id, turn_id),
    ]
    .into_iter()
    .flatten()
    {
        struct_payloads.push(s_opt);
    }
    let authoritative = if let Some(first) = struct_payloads.first() {
        for other in &struct_payloads[1..] {
            if other != first {
                return Err(MonolithError::with_exit(
                    "turn_id_payload_conflict",
                    65,
                    "existing partial records disagree on canonical turn payload",
                ));
            }
        }
        Some(first.clone())
    } else {
        None
    };

    let mut existing_payloads = Vec::new();
    for p_opt in [
        extract_existing_turn_payload(w_rows, thread_id, turn_id, authoritative.as_ref()),
        extract_existing_turn_payload(t_rows, thread_id, turn_id, authoritative.as_ref()),
        extract_existing_turn_payload(e_rows, thread_id, turn_id, authoritative.as_ref()),
    ]
    .into_iter()
    .flatten()
    {
        existing_payloads.push(p_opt);
    }

    let canonical_pair = if let Some((canon_u, canon_a)) = existing_payloads.first().cloned() {
        for (other_u, other_a) in &existing_payloads {
            if other_u != &canon_u || other_a != &canon_a {
                return Err(MonolithError::with_exit(
                    "turn_id_payload_conflict",
                    65,
                    "existing partial records disagree on canonical turn payload",
                ));
            }
        }
        if canon_u != clean_prompt {
            return Err(MonolithError::with_exit(
                "turn_id_prompt_conflict",
                65,
                format!("turn_id '{turn_id}' already bound to a different user prompt"),
            ));
        }
        Some((canon_u, canon_a))
    } else {
        None
    };

    Ok(TurnReconcileState {
        has_w,
        has_t,
        has_e,
        clean_prompt,
        canonical_pair,
    })
}

/// Read-only preflight of all 3 durable turn logs before streaming checkpoints or invoking inference.
pub fn preflight_existing_turn_commit_readonly(
    explicit_state_dir: Option<&Path>,
    thread_id: &str,
    turn_id: &str,
    user_prompt: &str,
) -> Result<TurnPreflightStatus> {
    preflight_bound_turn(
        explicit_state_dir, thread_id, turn_id,
        DurableInput { prompt: user_prompt, workspace_sha256: None },
    )
}

pub(crate) fn preflight_bound_turn(
    explicit_state_dir: Option<&Path>,
    thread_id: &str,
    turn_id: &str,
    input: DurableInput<'_>,
) -> Result<TurnPreflightStatus> {
    let Some(raw_dir) = resolve_worker_state_dir(explicit_state_dir, true)? else {
        return Ok(TurnPreflightStatus::New {});
    };
    let checked_dir = reject_forbidden_state_path(&raw_dir)?;
    match fs::symlink_metadata(&checked_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(MonolithError::isolation_blocked(format!(
                    "state_dir is symlink or non-directory: {}",
                    checked_dir.display()
                )));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(TurnPreflightStatus::New {});
        }
        Err(e) => {
            return Err(MonolithError::isolation_blocked(format!(
                "state_dir stat failed {}: {e}",
                checked_dir.display()
            )));
        }
    }

    let w_rows = read_jsonl_objects_if_present(&checked_dir.join("worker_turns.jsonl"))?;
    let t_rows = read_jsonl_objects_if_present(&checked_dir.join("turns.jsonl"))?;
    let e_rows = read_jsonl_objects_if_present(&checked_dir.join("episodes.jsonl"))?;
    let rec =
        reconcile_existing_turn_records(&w_rows, &t_rows, &e_rows, thread_id, turn_id, input)?;
    let status = if rec.has_w && rec.has_t && rec.has_e {
        if let Some((_, existing_reply)) = rec.canonical_pair {
            return Ok(TurnPreflightStatus::AlreadyCommitted {
                reply: existing_reply,
            });
        }
        TurnPreflightStatus::PartialMatch
    } else if rec.has_w || rec.has_t || rec.has_e {
        TurnPreflightStatus::PartialMatch
    } else {
        TurnPreflightStatus::New {}
    };
    let dir_meta = fs::symlink_metadata(&checked_dir).map_err(|e| {
        MonolithError::isolation_blocked(format!(
            "state_dir stat failed {}: {e}",
            checked_dir.display()
        ))
    })?;
    if dir_meta.permissions().readonly() {
        return Err(MonolithError::with_exit(
            "persist_dir_readonly",
            65,
            format!("state_dir is read-only: {}", checked_dir.display()),
        ));
    }
    for fname in ["worker_turns.jsonl", "turns.jsonl", "episodes.jsonl"] {
        let _ = preflight_state_jsonl_for_append(&checked_dir.join(fname))?;
    }
    Ok(status)
}

/// Persist a completed worker turn atomically (`0600 O_NOFOLLOW` + file lock + all-3 preflight,
/// canonical interrupted-turn recovery, and rollback) returning the canonical assistant reply.
pub fn persist_completed_turn_canonical(
    explicit_state_dir: Option<&Path>,
    thread_id: &str,
    turn_id: &str,
    user_prompt: &str,
    assistant_reply: &str,
    kv_prefix_sha256: &str,
    prompt_chars: usize,
) -> Result<String> {
    persist_bound_turn(
        explicit_state_dir, thread_id, turn_id,
        DurableInput { prompt: user_prompt, workspace_sha256: None },
        assistant_reply, kv_prefix_sha256, prompt_chars,
    )
}

pub(crate) fn persist_bound_turn(
    explicit_state_dir: Option<&Path>,
    thread_id: &str,
    turn_id: &str,
    input: DurableInput<'_>,
    assistant_reply: &str,
    kv_prefix_sha256: &str,
    prompt_chars: usize,
) -> Result<String> {
    require_writable_gate("worker turn persistence")?;
    let Some(raw_dir) = resolve_worker_state_dir(explicit_state_dir, true)? else {
        return Ok(assistant_reply.to_string());
    };
    let dir = ensure_isolated_dir(&raw_dir)?;
    let _lock = SovereignFileLock::acquire(&dir, false)?;

    // Preflight all three target files BEFORE writing any byte to any file.
    let pre_w = preflight_state_jsonl_for_append(&dir.join("worker_turns.jsonl"))?;
    let pre_t = preflight_state_jsonl_for_append(&dir.join("turns.jsonl"))?;
    let pre_e = preflight_state_jsonl_for_append(&dir.join("episodes.jsonl"))?;

    let rec = reconcile_existing_turn_records(
        &pre_w.rows,
        &pre_t.rows,
        &pre_e.rows,
        thread_id,
        turn_id,
        input,
    )?;
    let has_w = rec.has_w;
    let has_t = rec.has_t;
    let has_e = rec.has_e;
    let clean_prompt = rec.clean_prompt;
    let (clean_reply, _) = redact_secrets(assistant_reply);

    let canonical_reply = rec
        .canonical_pair
        .as_ref()
        .map(|(_, a)| a.clone())
        .unwrap_or_else(|| clean_reply.clone());

    if has_w && has_t && has_e {
        if canonical_reply != clean_reply {
            return Err(MonolithError::with_exit(
                "turn_id_reply_conflict",
                65,
                format!("turn_id '{turn_id}' already committed with a different reply"),
            ));
        }
        return Ok(canonical_reply);
    }

    let write_w = !has_w;
    let write_t = !has_t;
    let write_e = !has_e;

    let ts = now_unix_s();

    let mut w_obj = BTreeMap::new();
    if let Some(hash) = input.workspace_sha256 {
        w_obj.insert("workspace_sha256".into(), JsonValue::Str(hash.into()));
    }
    w_obj.insert(
        "schema_version".to_string(),
        JsonValue::Str("augur.turn/1".to_string()),
    );
    w_obj.insert("ts".to_string(), JsonValue::Int(ts as i64));
    w_obj.insert("turn_id".to_string(), JsonValue::Str(turn_id.to_string()));
    w_obj.insert("thread_id".to_string(), JsonValue::Str(thread_id.to_string()));
    w_obj.insert(
        "user_prompt".to_string(),
        JsonValue::Str(clean_prompt.clone()),
    );
    w_obj.insert(
        "assistant_reply".to_string(),
        JsonValue::Str(canonical_reply.clone()),
    );
    w_obj.insert(
        "kv_prefix_sha256".to_string(),
        JsonValue::Str(kv_prefix_sha256.to_string()),
    );
    w_obj.insert("prompt_chars".to_string(), JsonValue::Int(prompt_chars as i64));
    let w_line = JsonValue::Object(w_obj).to_json_string();

    let mut t_obj = BTreeMap::new();
    if let Some(hash) = input.workspace_sha256 {
        t_obj.insert("workspace_sha256".into(), JsonValue::Str(hash.into()));
    }
    t_obj.insert(
        "schema_version".to_string(),
        JsonValue::Str("augur.turn/1".to_string()),
    );
    t_obj.insert("ts".to_string(), JsonValue::Int(ts as i64));
    t_obj.insert("turn_id".to_string(), JsonValue::Str(turn_id.to_string()));
    t_obj.insert("thread_id".to_string(), JsonValue::Str(thread_id.to_string()));
    t_obj.insert(
        "user_prompt".to_string(),
        JsonValue::Str(clean_prompt.clone()),
    );
    t_obj.insert(
        "assistant_reply".to_string(),
        JsonValue::Str(canonical_reply.clone()),
    );
    t_obj.insert(
        "kv_prefix_sha256".to_string(),
        JsonValue::Str(kv_prefix_sha256.to_string()),
    );
    t_obj.insert("prompt_chars".to_string(), JsonValue::Int(prompt_chars as i64));
    let t_line = JsonValue::Object(t_obj).to_json_string();

    let next_seq = pre_e
        .rows
        .iter()
        .filter_map(|o| o.get("seq").and_then(|v| v.as_i64()))
        .max()
        .unwrap_or(0)
        + 1;
    let mut ep_obj = BTreeMap::new();
    if let Some(hash) = input.workspace_sha256 {
        ep_obj.insert("workspace_sha256".into(), JsonValue::Str(hash.into()));
    }
    ep_obj.insert(
        "schema_version".to_string(),
        JsonValue::Str("augur.turn/1".to_string()),
    );
    ep_obj.insert(
        "kind".to_string(),
        JsonValue::Str("episode_event".to_string()),
    );
    ep_obj.insert("seq".to_string(), JsonValue::Int(next_seq));
    ep_obj.insert(
        "session_id".to_string(),
        JsonValue::Str(thread_id.to_string()),
    );
    ep_obj.insert("event_ts".to_string(), JsonValue::Int(ts as i64));
    ep_obj.insert("turn_id".to_string(), JsonValue::Str(turn_id.to_string()));
    ep_obj.insert(
        "user_prompt".to_string(),
        JsonValue::Str(clean_prompt.clone()),
    );
    ep_obj.insert(
        "assistant_reply".to_string(),
        JsonValue::Str(canonical_reply.clone()),
    );
    ep_obj.insert(
        "text".to_string(),
        JsonValue::Str(format!("User: {clean_prompt} | Augur: {canonical_reply}")),
    );
    let e_line = JsonValue::Object(ep_obj).to_json_string();

    let mut applied: Vec<StateTxnRollback> = Vec::new();
    if write_w {
        if let Err(e) = apply_state_jsonl_append(pre_w, &w_line, &mut applied) {
            rollback_state_txn(applied);
            return Err(e);
        }
    }
    if write_t {
        if let Err(e) = apply_state_jsonl_append(pre_t, &t_line, &mut applied) {
            rollback_state_txn(applied);
            return Err(e);
        }
    }
    if write_e {
        if let Err(e) = apply_state_jsonl_append(pre_e, &e_line, &mut applied) {
            rollback_state_txn(applied);
            return Err(e);
        }
    }

    Ok(canonical_reply)
}

/// Persist a completed worker turn atomically (`0600 O_NOFOLLOW` + file lock + all-3 preflight & rollback).
pub fn persist_completed_turn_nofollow(
    explicit_state_dir: Option<&Path>,
    thread_id: &str,
    turn_id: &str,
    user_prompt: &str,
    assistant_reply: &str,
    kv_prefix_sha256: &str,
    prompt_chars: usize,
) -> Result<()> {
    let _ = persist_completed_turn_canonical(
        explicit_state_dir,
        thread_id,
        turn_id,
        user_prompt,
        assistant_reply,
        kv_prefix_sha256,
        prompt_chars,
    )?;
    Ok(())
}

/// Load external docset records read-only after enforcing store/bus/symlink isolation.
pub fn load_isolated_docset_records(path: &Path) -> Result<Vec<MemoryRecord>> {
    let checked = reject_forbidden_state_path(path)?;
    load_docset_records_readonly(&checked)
}

/// Public wrapper over deterministic supersession resolution + sanitization for scripted tools.
pub fn resolve_verified_active_records(records: &[MemoryRecord]) -> Vec<MemoryRecord> {
    resolve_and_filter_verified_active(records)
}

#[derive(Debug, Clone)]
pub struct AgentTurnContext {
    pub base_input: PromptBuildInput,
    pub static_identity_records: Vec<MemoryRecord>,
    pub dynamic_cascade_records: Vec<MemoryRecord>,
    pub dynamic_cap: usize,
    pub initial_cascade: CascadePromptBuildResult,
    pub(crate) voice: Option<String>,
}

/// Merge local identity records and optional external docset records, resolve supersession
/// once, compile structured identity records into the KV-cached static system prefix (`messages[0]`),
/// enforce `AUGUR_DYNAMIC_CONTEXT_CHARS`, and return reusable base context for bounded agent steps.
pub fn prepare_live_state_agent_context(
    docset_path_override: Option<&Path>,
    state_dir_override: Option<&Path>,
    thread_id: &str,
    prompt_text: &str,
) -> Result<AgentTurnContext> {
    let dyn_budget = resolve_dynamic_context_chars()?;
    let loaded = load_state_memory_context(state_dir_override, thread_id, prompt_text)?;
    // A standalone caller may inherit a pre-resident home directory. Never
    // project invalid data. Explicit state (including the resident) is strict.
    let voice = match loaded.state_dir.as_deref() {
        Some(dir) if state_dir_override.is_some() || std::env::var_os(ENV_STATE_DIR).is_some() =>
            crate::daemon::feeling(dir)?,
        Some(dir) => crate::daemon::feeling(dir).unwrap_or(None),
        None => None,
    };
    let mut merged = loaded.raw_identity_records;
    if let Some(ext_path) = resolve_docset_path(docset_path_override) {
        merged.extend(load_isolated_docset_records(&ext_path)?);
    }
    let active_records = resolve_and_filter_verified_active(&merged);

    let static_candidates: Vec<MemoryRecord> = active_records
        .iter()
        .filter(|r| is_kv_static_identity_record(r))
        .cloned()
        .collect();
    let (_, static_identity_records, overflow_static) =
        compile_kv_static_system_prefix_partitioned(&static_candidates);
    let mut dynamic_cascade_records: Vec<MemoryRecord> = active_records
        .iter()
        .filter(|r| !is_kv_static_identity_record(r))
        .cloned()
        .collect();
    for rec in overflow_static {
        if !dynamic_cascade_records.iter().any(|existing| existing.id == rec.id) {
            dynamic_cascade_records.push(rec);
        }
    }

    let mut wf: Vec<String> = Vec::new();
    for rec in &dynamic_cascade_records {
        let include_general = rec.canonical_key.is_none();
        if include_general && !wf.contains(&rec.text) {
            wf.push(rec.text.clone());
        }
    }
    if static_identity_records.is_empty() {
        let id_line = if wf.is_empty() && dynamic_cascade_records.is_empty() {
            AUGUR_GROUNDED_IDENTITY_FACT
        } else {
            "I am Augur, created by Augmentation AI — a persistent, locally running assistant."
        };
        if !wf.iter().any(|s| s.contains("Augmentation AI")) {
            wf.push(id_line.to_string());
        }
    }
    let wf_budget = dyn_budget
        .saturating_sub(
            plane_char_total(&loaded.self_episodes)
                + plane_char_total(&loaded.factory_context_ro)
                + turns_char_total(&loaded.recent_turns),
        )
        .max(dyn_budget / 3);
    let wf = cap_plane_items(wf, RECALL_K, wf_budget, 200);
    let input = PromptBuildInput {
        self_episodes: loaded.self_episodes,
        workspace_facts_ro: wf,
        factory_context_ro: loaded.factory_context_ro,
        recent_turns: loaded.recent_turns,
        user_prompt: prompt_text.to_string(),
    };
    let cascade_cfg = CascadeConfig {
        max_context_chars: dyn_budget,
        ..CascadeConfig::default()
    };
    let mut initial_cascade = format_cascade(
        &input,
        &dynamic_cascade_records,
        &static_identity_records,
        &cascade_cfg,
        true,
        Some(dyn_budget),
        voice.as_deref(),
    );
    if prompt_text.starts_with("Spatial checks ") || prompt_text.starts_with("Image digest ") {
        // Reserve wire framing even when no agent contract is present.
        let built = &mut initial_cascade.built;
        let overflow = format_gemma4_chat_prompt(built).chars().count()
            .saturating_sub(crate::MAX_STARTUP_PROMPT_CHARS);
        let question = &mut built.messages.last_mut().ok_or_else(||
            MonolithError::policy_blocked("missing visual prompt"))?.1;
        let keep = question.chars().count().saturating_sub(overflow);
        if overflow > 0 {
            if keep < 512 { return Err(MonolithError::policy_blocked("visual budget")); }
            *question = question.chars().take(keep).collect();
            built.total_chars -= overflow;
        }
    }
    Ok(AgentTurnContext {
        voice,
        base_input: input,
        static_identity_records,
        dynamic_cascade_records,
        dynamic_cap: dyn_budget,
        initial_cascade,
    })
}

/// Merge local identity records and optional external docset records, resolve supersession
/// once, compile structured identity records into the KV-cached static system prefix (`messages[0]`),
/// enforce `AUGUR_DYNAMIC_CONTEXT_CHARS` (default `480`) across dynamic context, and return `CascadePromptBuildResult`.
pub fn prepare_live_state_cascade_prompt(
    docset_path_override: Option<&Path>,
    state_dir_override: Option<&Path>,
    thread_id: &str,
    prompt_text: &str,
) -> Result<CascadePromptBuildResult> {
    Ok(prepare_live_state_agent_context(
        docset_path_override,
        state_dir_override,
        thread_id,
        prompt_text,
    )?
    .initial_cascade)
}

#[allow(clippy::too_many_arguments)]
pub fn execute_sovereign_turn_with_cascade_and_stream<F>(
    spine: Option<&VerifiedSpineBundle>,
    prompt_text: &str,
    docset_path_override: Option<&Path>,
    state_dir_override: Option<&Path>,
    thread_id: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
    stream_deltas: bool,
    on_delta: F,
) -> Result<(CascadePromptBuildResult, TurnExecutionOutcome)>
where
    F: FnMut(&str, &str, bool),
{
    cascade_controlled(None, spine, prompt_text, docset_path_override, state_dir_override, thread_id, model, reasoning_level, force_heavy, inference_socket, stream_deltas, on_delta)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cascade_controlled<F>(
    resume: Option<&dyn Fn() -> bool>,
    spine: Option<&VerifiedSpineBundle>,
    prompt_text: &str,
    docset_path_override: Option<&Path>,
    state_dir_override: Option<&Path>,
    thread_id: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
    stream_deltas: bool,
    on_delta: F,
) -> Result<(CascadePromptBuildResult, TurnExecutionOutcome)>
where
    F: FnMut(&str, &str, bool),
{
    let cascade_res = prepare_live_state_cascade_prompt(
        docset_path_override,
        state_dir_override,
        thread_id,
        prompt_text,
    )?;
    let outcome = stream_controlled(
        resume,
        spine,
        &cascade_res.built,
        prompt_text,
        model,
        reasoning_level,
        force_heavy,
        inference_socket,
        stream_deltas,
        on_delta,
    )?;
    Ok((cascade_res, outcome))
}

/// Build the cascade-aware prompt (loading optional `docset_path_override` / `AUGUR_DOCSET_PATH`
/// and optional `state_dir_override` / `AUGUR_STATE_DIR` / `$HOME/.local/state/augur`)
/// and execute a sovereign turn on the selected backend.
#[allow(clippy::too_many_arguments)]
pub fn execute_sovereign_turn_with_cascade_and_state(
    spine: Option<&VerifiedSpineBundle>,
    prompt_text: &str,
    docset_path_override: Option<&Path>,
    state_dir_override: Option<&Path>,
    thread_id: &str,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> Result<(CascadePromptBuildResult, TurnExecutionOutcome)> {
    execute_sovereign_turn_with_cascade_and_stream(
        spine,
        prompt_text,
        docset_path_override,
        state_dir_override,
        thread_id,
        model,
        reasoning_level,
        force_heavy,
        inference_socket,
        false,
        |_, _, _| {},
    )
}

/// Build the cascade-aware prompt (loading optional `docset_path_override` / `AUGUR_DOCSET_PATH`
/// plus live state-dir memory planes & grounded identity) and execute on the selected backend.
pub fn execute_sovereign_turn_with_cascade(
    spine: Option<&VerifiedSpineBundle>,
    prompt_text: &str,
    docset_path_override: Option<&Path>,
    model: Option<&str>,
    reasoning_level: &str,
    force_heavy: bool,
    inference_socket: Option<&Path>,
) -> Result<(CascadePromptBuildResult, TurnExecutionOutcome)> {
    execute_sovereign_turn_with_cascade_and_state(
        spine,
        prompt_text,
        docset_path_override,
        None,
        "default",
        model,
        reasoning_level,
        force_heavy,
        inference_socket,
    )
}

fn lessons_to_episodes(
    lessons: &[crate::bus_tap::DistilledLesson],
    now_ts: i64,
) -> Vec<EpisodeInput> {
    let mut seen = BTreeSet::new();
    let mut eps = Vec::new();
    for lesson in lessons.iter().take(RECALL_K) {
        if !seen.insert(lesson.lesson_id.clone()) {
            continue;
        }
        eps.push(EpisodeInput {
            event_id: lesson.lesson_id.clone(),
            text: lesson.summary.clone(),
            surprise: if lesson.polarity == "avoid" { 0.85 } else { 0.62 },
            need: if lesson.approval_scope == "verified_2_of_2" { 0.80 } else { 0.55 },
            reps: 1,
            stability_days: Some(3.0),
            last_review_ts: Some(now_ts),
            group_id: lesson.workstream.clone(),
            feature_vector: None,
            origin_kind: "message_bus".to_string(),
            ..EpisodeInput::default()
        });
    }
    eps
}

fn read_bus_cursor_seq(state_dir: &Path) -> Result<u64> {
    let cursor_path = state_dir.join("bus_tap_cursor.json");
    if !cursor_path.exists() && fs::symlink_metadata(&cursor_path).is_err() {
        return Ok(0);
    }
    let raw = read_regular_nofollow(&cursor_path)?;
    let txt = String::from_utf8(raw)
        .map_err(|e| MonolithError::with_exit("cursor_utf8_invalid", 65, format!("bad cursor: {e}")))?;
    let val = strict_json_parse(&txt)?;
    Ok(val
        .get("after_seq")
        .and_then(|v| v.as_i64())
        .filter(|&s| s >= 0)
        .map(|s| s as u64)
        .unwrap_or(0))
}

#[derive(Debug, Clone)]
pub struct SpineCycleConfig {
    pub board_path: PathBuf,
    pub state_dir: PathBuf,
    pub spine_dir: PathBuf,
    pub limit: usize,
    pub apply: bool,
    pub shadow_only: bool,
    pub eval_results_path: Option<PathBuf>,
}

fn load_real_eval_results(path: &Path) -> Result<(BTreeMap<String, CategoryResult>, f64)> {
    let obj = read_json_object_nofollow(path, "eval_results")?;
    let sham_delta = obj
        .get("sham_delta")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .ok_or_else(|| MonolithError::policy_blocked("eval_results missing finite sham_delta"))?;
    let cats_obj = obj
        .get("categories")
        .and_then(|v| v.as_obj())
        .ok_or_else(|| MonolithError::policy_blocked("eval_results missing categories map"))?;
    let mut cats = BTreeMap::new();
    for (k, v) in cats_obj {
        let b = json_finite_f64(v, "baseline_score", k)?;
        let c = json_finite_f64(v, "candidate_score", k)?;
        cats.insert(
            k.clone(),
            CategoryResult::Scores {
                baseline_score: b,
                candidate_score: c,
            },
        );
    }
    if cats.is_empty() {
        return Err(MonolithError::policy_blocked("eval_results categories cannot be empty"));
    }
    Ok((cats, sham_delta))
}

/// Run periodic read-only `messagebus` distillation + cursor-advancing shadow-gated `augur_sleep_rsi` cycle.
pub fn run_spine_learning_cycle(cfg: &SpineCycleConfig) -> Result<JsonValue> {
    let clean_board = assert_isolated_store_path(&cfg.board_path)?;
    let clean_state = assert_isolated_store_path(&cfg.state_dir)?;
    let verified_spine = verify_pass1b_bundle(&cfg.spine_dir)?;

    if cfg.apply {
        require_writable_gate("spine-cycle --apply")?;
    }

    // Validate promotion prerequisites upfront BEFORE reading/consuming cursor or modifying state_dir.
    let loaded_eval = if cfg.apply && !cfg.shadow_only {
        let eval_path = cfg.eval_results_path.as_deref().ok_or_else(|| {
            MonolithError::policy_blocked(
                "--promote-shadow requires --eval-results <json> (zero invented scores)",
            )
        })?;
        Some(load_real_eval_results(eval_path)?)
    } else {
        None
    };

    let now_ts = now_unix_s() as i64;
    let cursor_before = if clean_state.exists() {
        read_bus_cursor_seq(&clean_state)?
    } else {
        0
    };

    let mut episodes: Vec<EpisodeInput> = Vec::new();
    let mut scan_seq = cursor_before;
    if clean_board.exists() {
        let (lessons, sseq) =
            tap_bus_jsonl_readonly_with_cursor(&clean_board, cursor_before, cfg.limit)?;
        scan_seq = sseq;
        episodes = lessons_to_episodes(&lessons, now_ts);
    }

    let lessons_tapped = episodes.len();
    let mut corpus_appended = 0usize;
    let mut corpus_skipped = 0usize;
    let mut cursor_after = cursor_before;
    let mut did_distill = false;

    let sleep_dir = clean_state.join("sleep_shadow");
    let host_loadavg1 = current_loadavg1();
    let cpu_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let host_max_loadavg = (cpu_count as f64).max(4.0);
    let (sleep_status, shadow_passed_opt, candidate_sha, evaluated, eval_loadavg, mode_str) =
        if episodes.is_empty() {
            (
                "idle_no_new_lessons".to_string(),
                None,
                String::new(),
                false,
                host_loadavg1,
                "idle_no_new_lessons".to_string(),
            )
        } else if !cfg.apply {
            cursor_after = scan_seq;
            (
                "dry_preview".to_string(),
                None,
                String::new(),
                false,
                host_loadavg1,
                "dry_run".to_string(),
            )
        } else if let Some((cats, sham_delta)) = loaded_eval {
            ensure_isolated_dir(&clean_state)?;
            ensure_isolated_dir(&sleep_dir)?;
            let clean_sleep = assert_plane1_bridge_dir(&sleep_dir).map_err(|e| {
                MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
            })?;
            let mut cons = NightlyLiquidLoraConsolidator::new(&clean_sleep).map_err(|e| {
                MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
            })?;
            cons.vec_dim = 32;
            cons.max_loadavg = host_max_loadavg;
            let co = cons
                .run_consolidation_cycle(
                    &episodes,
                    "spine_cycle_promote",
                    now_ts,
                    None,
                    true,
                    None,
                    None,
                    true,
                )
                .map_err(|e| {
                    MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
                })?;
            let cand = co.candidate_block_sha256.unwrap_or_default();
            let deferred = co.status == ConsolidationStatus::Preempted
                || co.status == ConsolidationStatus::ShadowDeferred
                || co.shadow_eval.deferred_due_to_load
                || co.candidate_manifest.is_none();
            if deferred {
                let st_str = if co.status == ConsolidationStatus::Preempted {
                    "preempted"
                } else {
                    "shadow_deferred"
                };
                (
                    st_str.to_string(),
                    Some(co.shadow_eval.shadow_passed),
                    cand,
                    true,
                    co.shadow_eval.loadavg1,
                    st_str.to_string(),
                )
            } else {
                let manifest = co.candidate_manifest.as_ref().expect("checked above");
                let ratchet =
                    RsiBenchmarkRatchet::new(&clean_sleep, "rsi_ratchet", DEFAULT_NAMESPACE_CAP, 0.05)
                        .map_err(|e| {
                            MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
                        })?;
                let rat_outcome = ratchet
                    .evaluate_and_commit(
                        manifest,
                        &cats,
                        sham_delta,
                        &[(0.92, true), (0.88, true), (0.79, false), (0.94, true)],
                        &[(
                            "alpha consolidation axis".to_string(),
                            "distinct heldout verification outcome".to_string(),
                        )],
                        "nightly_lora_synthesizer_v1",
                        "frozen_rsi_oracle_v1",
                        "synthesizer_family",
                        "oracle_family",
                        true,
                        "heldout_rsi_v1",
                        0.0,
                        Some(&co.shadow_eval),
                        false,
                        true,
                    )
                    .map_err(|e| {
                        MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
                    })?;
                let status_str = match rat_outcome.decision {
                    RatchetDecision::Promoted => "PROMOTED",
                    RatchetDecision::RolledBack => "ROLLED_BACK",
                };
                let distill_res =
                    distill_board_to_corpus_dir(&clean_board, &clean_state, cfg.limit)?;
                corpus_appended = distill_res.appended;
                corpus_skipped = distill_res.records.len().saturating_sub(distill_res.appended);
                cursor_after = distill_res.high_seq;
                did_distill = true;
                let out_mode = if status_str == "PROMOTED" {
                    "ratchet_committed".to_string()
                } else {
                    "ratchet_rejected".to_string()
                };
                (
                    status_str.to_string(),
                    Some(co.shadow_eval.shadow_passed),
                    cand,
                    true,
                    co.shadow_eval.loadavg1,
                    out_mode,
                )
            }
        } else {
            ensure_isolated_dir(&clean_state)?;
            ensure_isolated_dir(&sleep_dir)?;
            let mut cons = NightlyLiquidLoraConsolidator::new(&sleep_dir).map_err(|e| {
                MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
            })?;
            cons.vec_dim = 32;
            cons.max_loadavg = host_max_loadavg;
            let co = cons
                .run_consolidation_cycle(
                    &episodes,
                    "spine_cycle_shadow",
                    now_ts,
                    None,
                    true,
                    None,
                    None,
                    false,
                )
                .map_err(|e| {
                    MonolithError::with_exit("sleep_rsi_error", e.exit_code(), format!("{e}"))
                })?;
            let cand = co.candidate_block_sha256.unwrap_or_default();
            let deferred = co.shadow_eval.status == "shadow_deferred";
            if !deferred {
                let distill_res =
                    distill_board_to_corpus_dir(&clean_board, &clean_state, cfg.limit)?;
                corpus_appended = distill_res.appended;
                corpus_skipped = distill_res.records.len().saturating_sub(distill_res.appended);
                cursor_after = distill_res.high_seq;
                did_distill = true;
            }
            let out_mode = if deferred {
                "shadow_deferred".to_string()
            } else {
                "shadow_gated".to_string()
            };
            (
                co.shadow_eval.status.clone(),
                Some(co.shadow_eval.shadow_passed),
                cand,
                true,
                co.shadow_eval.loadavg1,
                out_mode,
            )
        };

    let mut receipt = BTreeMap::new();
    receipt.insert("ok".to_string(), JsonValue::Bool(true));
    receipt.insert("mode".to_string(), JsonValue::Str(mode_str));
    receipt.insert(
        "readonly_gated".to_string(),
        JsonValue::Bool(is_readonly_gated()),
    );
    receipt.insert("board_mutated".to_string(), JsonValue::Bool(false));
    receipt.insert("live_spine_mutated".to_string(), JsonValue::Bool(false));
    receipt.insert("shadow_only".to_string(), JsonValue::Bool(cfg.shadow_only));
    receipt.insert("evaluated".to_string(), JsonValue::Bool(evaluated));
    receipt.insert(
        "shadow_passed".to_string(),
        match shadow_passed_opt {
            Some(b) => JsonValue::Bool(b),
            None => JsonValue::Null,
        },
    );
    receipt.insert("sleep_status".to_string(), JsonValue::Str(sleep_status));
    receipt.insert("loadavg1".to_string(), JsonValue::Float(eval_loadavg));
    receipt.insert("candidate_block_sha256".to_string(), JsonValue::Str(candidate_sha));
    receipt.insert("spine_run_id".to_string(), JsonValue::Str(verified_spine.run_id));
    receipt.insert("after_seq_before".to_string(), JsonValue::Int(cursor_before as i64));
    receipt.insert("after_seq_after".to_string(), JsonValue::Int(cursor_after as i64));
    receipt.insert("lessons_tapped".to_string(), JsonValue::Int(lessons_tapped as i64));
    receipt.insert("did_distill".to_string(), JsonValue::Bool(did_distill));
    receipt.insert("corpus_appended".to_string(), JsonValue::Int(corpus_appended as i64));
    receipt.insert("corpus_skipped".to_string(), JsonValue::Int(corpus_skipped as i64));
    receipt.insert("ts".to_string(), JsonValue::Int(now_ts));

    let receipt_val = JsonValue::Object(receipt);
    if cfg.apply {
        let mut payload = receipt_val.to_json_string();
        payload.push('\n');
        atomic_write_0600(&clean_state.join("sleep_cycle_last.json"), payload.as_bytes())?;
    }

    Ok(receipt_val)
}

#[cfg(test)]
mod transport_tests {
    use super::*;

    #[test]
    fn split_controls_never_reach_visible_text() {
        for (raw, expected) in [
            ("<|channel>thought\nprivate<channel|>Answer", "Answer"),
            ("<|turn>model\nHello<turn|>", "Hello"),
            ("<|tool_call>call:foo{}<tool_call|>Hello", "Hello"),
            ("[THOUGHT]internal[/THOUGHT]Public", "Public"),
            ("Hello<end_of_turn><eos></s>", "Hello"),
            ("<|chan<eos>nel>thought\nprivate<channel|>Hi", "Hi"),
            ("[THO<|tool_call>private<tool_call|>UGHT]hidden[/THOUGHT]OK", "OK"),
            ("A[THOUGHT]one[THOUGHT]two[/THOUGHT]three[/THOUGHT]B", "AB"),
            ("Safe<|channel>thought\nunfinished", "Safe"),
            ("Safe[THOUG", "Safe"),
            ("2 < 3 and [link](url)", "2 < 3 and [link](url)"),
        ] {
            for step in [1, 2, raw.len()] {
                let mut filter = StreamControls::default();
                let mut shown = String::new();
                for chunk in raw.as_bytes().chunks(step) {
                    shown.push_str(&filter.push(std::str::from_utf8(chunk).unwrap()).unwrap());
                    assert!(expected.starts_with(&shown), "unexpected intermediate delta");
                }
                shown.push_str(filter.finish());
                assert_eq!(shown, expected);
            }
        }
    }

    #[test]
    fn excessive_nesting_fails_at_open() {
        let mut filter = StreamControls::default();
        assert_eq!(filter.push(&"<think>".repeat(32)).unwrap(), "");
        assert_eq!(filter.push("<think>").unwrap_err().code, "local_gemma4_invalid_controls");
    }

    #[test]
    fn framed_body_obeys_boundaries_and_caps() {
        struct NoRead;
        impl Read for NoRead {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                panic!("read past complete HTTP response")
            }
        }
        let fixed = |len| read_framed_body(b"abcEXTRA", &mut NoRead, false, Some(len), 3);
        assert_eq!(fixed(3).unwrap(), b"abc");
        let bad = |line: &[u8]| read_framed_body(line, &mut NoRead, true, None, 3);
        assert!(bad(b"4\r\n").is_err());
        assert!(bad(format!("1;{}", "x".repeat(16_384)).as_bytes()).is_err());
        assert!(bad(format!("0\r\nX: {}", "x".repeat(16_384)).as_bytes()).is_err());
        assert_eq!(fixed(0).unwrap(), b"");
        assert_eq!(fixed(4).unwrap_err().code, "local_gemma4_response_too_large");
        let body = b"1;x=1\r\na\r\n2\r\nbc\r\n0\r\nX-End: yes\r\n\r\n";
        for i in 0..=body.len() {
            let mut rest = &body[i..];
            assert_eq!(read_framed_body(&body[..i], &mut rest, true, None, 3).unwrap(), b"abc");
            if i < body.len() {
                assert!(read_framed_body(&body[..i], &mut std::io::empty(), true, None, 3).is_err());
            }
        }
        assert_eq!(read_framed_body(body, &mut NoRead, true, None, 3).unwrap(), b"abc");
        assert!(read_framed_body(b"abc", &mut std::io::empty(), false, Some(4), 4).is_err());
    }
}
