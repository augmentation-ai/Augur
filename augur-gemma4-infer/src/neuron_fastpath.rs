// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency `AUGNIDX1` binary neuron index loader, deterministic
//! activation profiler, and runtime fastpath configuration/telemetry for
//! `augur-gemma4-infer` (sparse FFN row-skip + `lm_head` shortlist +
//! confidence early-exit).

use crate::model::Gemma4Config;
use crate::security::{open_regular_nofollow, Sha256, O_NOFOLLOW_FLAG};
use crate::{InferError, Result};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn sha256_raw(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub const AUGNIDX1_MAGIC: &[u8; 8] = b"AUGNIDX1";
pub const AUGNIDX1_VERSION: u32 = 1;
pub const AUGNIDX1_HEADER_BYTES: usize = 32;
pub const AUGNIDX1_FOOTER_BYTES: usize = 32;
pub const AUGNIDX1_MAX_BYTES: usize = 64 * 1024 * 1024;
pub const AUGNIDX1_FLAG_HAS_SHORTLIST: u32 = 1 << 0;

/// Verified immutable `AUGNIDX1` table loaded from disk or exported by `NeuronProfiler`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NeuronIndex {
    pub num_layers: usize,
    /// AUGNIDX1 stores one upper bound. New mixed-width exports use the widest layer.
    pub intermediate_size: usize,
    pub vocab_size: usize,
    /// Per-layer strictly ascending unique active FFN row indices (`< intermediate_size`).
    pub layer_rows: Vec<Vec<u32>>,
    /// Optional strictly ascending unique `lm_head` shortlist token IDs (`< vocab_size`).
    pub shortlist_tokens: Vec<u32>,
}

fn max_width(config: &Gemma4Config) -> usize {
    (0..config.num_hidden_layers)
        .map(|l| config.layer_intermediate_size(l))
        .max()
        .unwrap_or(config.intermediate_size)
}

impl NeuronIndex {
    /// Returns the active FFN row indices for `layer` iff sparse execution applies
    /// (`1 <= count < intermediate_size`). Returns `None` when empty or 100% dense so
    /// callers take the exact dense fallback path.
    pub fn sparse_rows(&self, layer: usize) -> Option<&[u32]> {
        self.sparse_rows_for_width(layer, self.intermediate_size)
    }

    /// Mixed-width models must use the layer width for the dense fallback.
    pub fn sparse_rows_for_width(&self, layer: usize, width: usize) -> Option<&[u32]> {
        let rows = self.layer_rows.get(layer)?;
        if rows.is_empty() || rows.len() >= width {
            None
        } else {
            Some(rows.as_slice())
        }
    }

    /// Returns the `lm_head` shortlist slice iff non-empty and strictly smaller than `vocab_size`.
    pub fn shortlist(&self) -> Option<&[u32]> {
        if self.shortlist_tokens.is_empty() || self.shortlist_tokens.len() >= self.vocab_size {
            None
        } else {
            Some(self.shortlist_tokens.as_slice())
        }
    }

    /// Serializes this index into canonical `AUGNIDX1` bytes with a 32-byte SHA-256 footer.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate_internal()?;
        let num_layers_u32 = u32::try_from(self.num_layers)
            .map_err(|_| InferError::new("nidx_overflow", "num_layers exceeds u32"))?;
        let inter_u32 = u32::try_from(self.intermediate_size)
            .map_err(|_| InferError::new("nidx_overflow", "intermediate_size exceeds u32"))?;
        let vocab_u32 = u32::try_from(self.vocab_size)
            .map_err(|_| InferError::new("nidx_overflow", "vocab_size exceeds u32"))?;
        let short_u32 = u32::try_from(self.shortlist_tokens.len())
            .map_err(|_| InferError::new("nidx_overflow", "shortlist_len exceeds u32"))?;
        let flags = if self.shortlist_tokens.is_empty() {
            0u32
        } else {
            AUGNIDX1_FLAG_HAS_SHORTLIST
        };

        let mut total_bytes = AUGNIDX1_HEADER_BYTES + AUGNIDX1_FOOTER_BYTES;
        for rows in &self.layer_rows {
            total_bytes = total_bytes
                .checked_add(4)
                .and_then(|v| v.checked_add(rows.len().saturating_mul(4)))
                .ok_or_else(|| InferError::new("nidx_overflow", "index byte length overflow"))?;
        }
        total_bytes = total_bytes
            .checked_add(self.shortlist_tokens.len().saturating_mul(4))
            .ok_or_else(|| InferError::new("nidx_overflow", "index byte length overflow"))?;
        if total_bytes > AUGNIDX1_MAX_BYTES {
            return Err(InferError::policy(
                "nidx_too_large",
                format!("serialized AUGNIDX1 ({total_bytes} B) exceeds cap {AUGNIDX1_MAX_BYTES}"),
            ));
        }

        let mut buf = Vec::with_capacity(total_bytes);
        buf.extend_from_slice(AUGNIDX1_MAGIC);
        buf.extend_from_slice(&AUGNIDX1_VERSION.to_le_bytes());
        buf.extend_from_slice(&num_layers_u32.to_le_bytes());
        buf.extend_from_slice(&inter_u32.to_le_bytes());
        buf.extend_from_slice(&vocab_u32.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&short_u32.to_le_bytes());

        for rows in &self.layer_rows {
            let cnt = u32::try_from(rows.len())
                .map_err(|_| InferError::new("nidx_overflow", "layer row count exceeds u32"))?;
            buf.extend_from_slice(&cnt.to_le_bytes());
            for &r in rows {
                buf.extend_from_slice(&r.to_le_bytes());
            }
        }
        for &tok in &self.shortlist_tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }

        let digest = sha256_raw(&buf);
        buf.extend_from_slice(&digest);
        Ok(buf)
    }

    pub(crate) fn validate_for_config(&self, config: &Gemma4Config) -> Result<()> {
        // Accept legacy base-width masks as well as full-range mixed-width exports.
        if self.num_layers != config.num_hidden_layers
            || self.vocab_size != config.vocab_size
            || (self.intermediate_size != config.intermediate_size
                && self.intermediate_size != max_width(config))
        {
            return Err(InferError::policy("nidx_dim_mismatch", "index dimensions do not match model"));
        }
        // Public fields also allow callers to construct an index without parsing a file.
        self.validate_internal()?;
        for (layer, rows) in self.layer_rows.iter().enumerate() {
            let width = config.layer_intermediate_size(layer);
            if rows.last().is_some_and(|&row| row as usize >= width) {
                return Err(InferError::policy(
                    "nidx_row_oob",
                    format!("layer {layer}: active row exceeds layer width {width}"),
                ));
            }
        }
        Ok(())
    }

    fn validate_internal(&self) -> Result<()> {
        if self.num_layers == 0 || self.intermediate_size == 0 || self.vocab_size == 0 {
            return Err(InferError::policy(
                "nidx_invalid_dims",
                "num_layers, intermediate_size, and vocab_size must be > 0",
            ));
        }
        if self.layer_rows.len() != self.num_layers {
            return Err(InferError::policy(
                "nidx_layer_count_mismatch",
                format!(
                    "layer_rows.len() {} != num_layers {}",
                    self.layer_rows.len(),
                    self.num_layers
                ),
            ));
        }
        for (l, rows) in self.layer_rows.iter().enumerate() {
            if rows.len() > self.intermediate_size {
                return Err(InferError::policy(
                    "nidx_row_count_oob",
                    format!(
                        "layer {l}: row count {} > intermediate_size {}",
                        rows.len(),
                        self.intermediate_size
                    ),
                ));
            }
            let mut prev: Option<u32> = None;
            for &r in rows {
                if (r as usize) >= self.intermediate_size {
                    return Err(InferError::policy(
                        "nidx_row_oob",
                        format!("layer {l}: row {r} >= intermediate_size {}", self.intermediate_size),
                    ));
                }
                if let Some(p) = prev {
                    if r <= p {
                        return Err(InferError::policy(
                            "nidx_row_order",
                            format!("layer {l}: row indices must be strictly ascending unique"),
                        ));
                    }
                }
                prev = Some(r);
            }
        }
        if self.shortlist_tokens.len() > self.vocab_size {
            return Err(InferError::policy(
                "nidx_shortlist_oob",
                format!(
                    "shortlist len {} > vocab_size {}",
                    self.shortlist_tokens.len(),
                    self.vocab_size
                ),
            ));
        }
        let mut prev: Option<u32> = None;
        for &tok in &self.shortlist_tokens {
            if (tok as usize) >= self.vocab_size {
                return Err(InferError::policy(
                    "nidx_token_oob",
                    format!("shortlist token {tok} >= vocab_size {}", self.vocab_size),
                ));
            }
            if let Some(p) = prev {
                if tok <= p {
                    return Err(InferError::policy(
                        "nidx_shortlist_order",
                        "shortlist token IDs must be strictly ascending unique",
                    ));
                }
            }
            prev = Some(tok);
        }
        Ok(())
    }

    /// Parses and validates an `AUGNIDX1` byte slice against expected model dimensions.
    pub fn from_bytes(
        data: &[u8],
        expected_num_layers: usize,
        expected_intermediate_size: usize,
        expected_vocab_size: usize,
    ) -> Result<Self> {
        Self::parse(data, expected_num_layers, &[expected_intermediate_size], expected_vocab_size)
    }

    fn parse(
        data: &[u8],
        expected_num_layers: usize,
        allowed_widths: &[usize],
        expected_vocab_size: usize,
    ) -> Result<Self> {
        if data.len() < AUGNIDX1_HEADER_BYTES + AUGNIDX1_FOOTER_BYTES {
            return Err(InferError::policy(
                "nidx_truncated",
                format!(
                    "AUGNIDX1 file too short ({} bytes < minimum {})",
                    data.len(),
                    AUGNIDX1_HEADER_BYTES + AUGNIDX1_FOOTER_BYTES
                ),
            ));
        }
        if data.len() > AUGNIDX1_MAX_BYTES {
            return Err(InferError::policy(
                "nidx_too_large",
                format!("AUGNIDX1 size {} exceeds cap {AUGNIDX1_MAX_BYTES}", data.len()),
            ));
        }
        let payload_end = data.len() - AUGNIDX1_FOOTER_BYTES;
        let payload = &data[..payload_end];
        let footer = &data[payload_end..];
        let actual_digest = sha256_raw(payload);
        if actual_digest.as_slice() != footer {
            return Err(InferError::policy(
                "nidx_checksum_mismatch",
                "AUGNIDX1 SHA-256 footer mismatch",
            ));
        }
        if &payload[0..8] != AUGNIDX1_MAGIC {
            return Err(InferError::policy(
                "nidx_bad_magic",
                "AUGNIDX1 header magic mismatch",
            ));
        }

        let read_u32 = |off: usize| -> Result<u32> {
            let end = off
                .checked_add(4)
                .ok_or_else(|| InferError::policy("nidx_truncated", "offset overflow"))?;
            if end > payload_end {
                return Err(InferError::policy(
                    "nidx_truncated",
                    "unexpected EOF reading AUGNIDX1 field",
                ));
            }
            let bytes: [u8; 4] = payload[off..end]
                .try_into()
                .map_err(|_| InferError::policy("nidx_truncated", "short u32 field"))?;
            Ok(u32::from_le_bytes(bytes))
        };

        let version = read_u32(8)?;
        if version != AUGNIDX1_VERSION {
            return Err(InferError::policy(
                "nidx_bad_version",
                format!("unsupported AUGNIDX1 version {version} (expected {AUGNIDX1_VERSION})"),
            ));
        }
        let num_layers = read_u32(12)? as usize;
        let intermediate_size = read_u32(16)? as usize;
        let vocab_size = read_u32(20)? as usize;
        let flags = read_u32(24)?;
        let shortlist_len = read_u32(28)? as usize;

        if (flags & !AUGNIDX1_FLAG_HAS_SHORTLIST) != 0 {
            return Err(InferError::policy(
                "nidx_unknown_flags",
                format!("unsupported AUGNIDX1 flags {flags:#x}"),
            ));
        }
        let has_shortlist = (flags & AUGNIDX1_FLAG_HAS_SHORTLIST) != 0;
        if (!has_shortlist && shortlist_len != 0) || (has_shortlist && shortlist_len == 0) {
            return Err(InferError::policy(
                "nidx_shortlist_flag_mismatch",
                "AUGNIDX1 HAS_SHORTLIST flag inconsistent with shortlist_len",
            ));
        }
        if num_layers != expected_num_layers
            || !allowed_widths.contains(&intermediate_size)
            || vocab_size != expected_vocab_size
        {
            return Err(InferError::policy(
                "nidx_dim_mismatch",
                format!(
                    "AUGNIDX1 dims ({num_layers}, {intermediate_size}, {vocab_size}) != model ({expected_num_layers}, {allowed_widths:?}, {expected_vocab_size})"
                ),
            ));
        }
        if shortlist_len > vocab_size {
            return Err(InferError::policy(
                "nidx_shortlist_oob",
                format!("shortlist_len {shortlist_len} > vocab_size {vocab_size}"),
            ));
        }

        let mut cursor = AUGNIDX1_HEADER_BYTES;
        let mut layer_rows = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let count = read_u32(cursor)? as usize;
            cursor += 4;
            if count > intermediate_size {
                return Err(InferError::policy(
                    "nidx_row_count_oob",
                    format!("layer {l}: row count {count} > intermediate_size {intermediate_size}"),
                ));
            }
            let bytes_needed = count
                .checked_mul(4)
                .ok_or_else(|| InferError::policy("nidx_truncated", "row bytes overflow"))?;
            if cursor.checked_add(bytes_needed).is_none_or(|e| e > payload_end) {
                return Err(InferError::policy(
                    "nidx_truncated",
                    format!("layer {l}: truncated active row list"),
                ));
            }
            let mut rows = Vec::with_capacity(count);
            let mut prev: Option<u32> = None;
            for _ in 0..count {
                let r = read_u32(cursor)?;
                cursor += 4;
                if (r as usize) >= intermediate_size {
                    return Err(InferError::policy(
                        "nidx_row_oob",
                        format!("layer {l}: row {r} >= intermediate_size {intermediate_size}"),
                    ));
                }
                if let Some(p) = prev {
                    if r <= p {
                        return Err(InferError::policy(
                            "nidx_row_order",
                            format!("layer {l}: row indices must be strictly ascending unique"),
                        ));
                    }
                }
                prev = Some(r);
                rows.push(r);
            }
            layer_rows.push(rows);
        }

        let shortlist_bytes = shortlist_len
            .checked_mul(4)
            .ok_or_else(|| InferError::policy("nidx_truncated", "shortlist bytes overflow"))?;
        if cursor.checked_add(shortlist_bytes).is_none_or(|e| e > payload_end) {
            return Err(InferError::policy(
                "nidx_truncated",
                "truncated shortlist token list",
            ));
        }
        let mut shortlist_tokens = Vec::with_capacity(shortlist_len);
        let mut prev_tok: Option<u32> = None;
        for _ in 0..shortlist_len {
            let tok = read_u32(cursor)?;
            cursor += 4;
            if (tok as usize) >= vocab_size {
                return Err(InferError::policy(
                    "nidx_token_oob",
                    format!("shortlist token {tok} >= vocab_size {vocab_size}"),
                ));
            }
            if let Some(p) = prev_tok {
                if tok <= p {
                    return Err(InferError::policy(
                        "nidx_shortlist_order",
                        "shortlist token IDs must be strictly ascending unique",
                    ));
                }
            }
            prev_tok = Some(tok);
            shortlist_tokens.push(tok);
        }
        if cursor != payload_end {
            return Err(InferError::policy(
                "nidx_trailing_bytes",
                format!("unexpected {} trailing bytes in AUGNIDX1", payload_end - cursor),
            ));
        }

        Ok(Self {
            num_layers,
            intermediate_size,
            vocab_size,
            layer_rows,
            shortlist_tokens,
        })
    }

    /// Loads and verifies an `AUGNIDX1` file strictly enforcing `O_NOFOLLOW`, regular file,
    /// `nlink == 1`, ownership/read-only permissions, `<= 64 MiB` size cap, SHA-256 footer,
    /// and exact model dimensions.
    pub fn load_verified(
        path: &Path,
        expected_num_layers: usize,
        expected_intermediate_size: usize,
        expected_vocab_size: usize,
    ) -> Result<Self> {
        let buf = Self::read_file(path)?;
        Self::from_bytes(
            &buf,
            expected_num_layers,
            expected_intermediate_size,
            expected_vocab_size,
        )
    }

    /// Verify the file and enforce each layer's actual bounds before inference.
    pub fn load_for_config(path: &Path, config: &Gemma4Config) -> Result<Self> {
        let buf = Self::read_file(path)?;
        let idx = Self::parse(
            &buf,
            config.num_hidden_layers,
            &[config.intermediate_size, max_width(config)],
            config.vocab_size,
        )?;
        idx.validate_for_config(config)?;
        Ok(idx)
    }

    fn read_file(path: &Path) -> Result<Vec<u8>> {
        let mut f = open_regular_nofollow(path)?;
        let md = f
            .metadata()
            .map_err(|e| InferError::policy("nidx_stat_failed", format!("{}: {e}", path.display())))?;
        let euid = current_euid();
        let mode = md.mode() & 0o777;
        let is_owner = md.uid() == euid;
        let is_readonly_non_writable = (mode & 0o022) == 0;
        if !is_owner && !is_readonly_non_writable {
            return Err(InferError::policy(
                "nidx_unsafe_permissions",
                format!(
                    "{}: must be caller-owned or non-group/world-writable (uid={} mode={mode:#o})",
                    path.display(),
                    md.uid()
                ),
            ));
        }
        if md.len() > AUGNIDX1_MAX_BYTES as u64 {
            return Err(InferError::policy(
                "nidx_too_large",
                format!("{} exceeds cap {AUGNIDX1_MAX_BYTES} bytes", path.display()),
            ));
        }
        let mut buf = Vec::with_capacity(md.len() as usize);
        std::io::Read::by_ref(&mut f)
            .take((AUGNIDX1_MAX_BYTES + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| InferError::policy("nidx_read_failed", format!("{}: {e}", path.display())))?;
        if buf.len() > AUGNIDX1_MAX_BYTES {
            return Err(InferError::policy(
                "nidx_too_large",
                format!("{} grew past cap {AUGNIDX1_MAX_BYTES} bytes", path.display()),
            ));
        }
        Ok(buf)
    }

    /// Writes this index atomically (`O_NOFOLLOW`, `0600`, temp + `sync_all` + rename + dir sync).
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        validate_output_path_nofollow(path)?;
        let bytes = self.to_bytes()?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .ok_or_else(|| InferError::policy("nidx_invalid_path", "output path has no filename"))?;
        let dir_f = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(parent)
            .map_err(|e| {
                InferError::new(
                    "nidx_dir_open_failed",
                    format!(
                        "failed to open parent directory {} before publication: {e}",
                        parent.display()
                    ),
                )
            })?;
        if !dir_f
            .metadata()
            .map_err(|e| {
                InferError::new(
                    "nidx_dir_open_failed",
                    format!(
                        "failed to stat parent directory {} before publication: {e}",
                        parent.display()
                    ),
                )
            })?
            .is_dir()
        {
            return Err(InferError::policy(
                "nidx_dir_open_failed",
                format!("parent path is not a directory: {}", parent.display()),
            ));
        }

        let mut salt = Sha256::new();
        salt.update(&std::process::id().to_le_bytes());
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        salt.update(&nanos.to_le_bytes());
        salt.update(file_name.as_bytes());
        let tag = salt.finalize_hex();
        let tmp_name = format!(".{}.tmp.{}", file_name.to_string_lossy(), &tag[..16]);
        let tmp_path: PathBuf = parent.join(tmp_name);

        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(O_NOFOLLOW_FLAG)
            .open(&tmp_path)
            .map_err(|e| InferError::new("nidx_tmp_create_failed", format!("{}: {e}", tmp_path.display())))?;

        let write_res = (|| -> std::io::Result<()> {
            tmp_file.write_all(&bytes)?;
            tmp_file.sync_all()?;
            Ok(())
        })();
        drop(tmp_file);
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(InferError::new(
                "nidx_tmp_write_failed",
                format!("{}: {e}", tmp_path.display()),
            ));
        }

        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(InferError::new(
                "nidx_rename_failed",
                format!("{} -> {}: {e}", tmp_path.display(), path.display()),
            ));
        }

        if let Err(e) = dir_f.sync_all() {
            return Err(InferError::new(
                "nidx_dir_sync_failed",
                format!(
                    "rename already occurred ({} -> {}), but directory sync failed on {}: {e}",
                    tmp_path.display(),
                    path.display(),
                    parent.display()
                ),
            ));
        }
        Ok(())
    }
}

fn validate_output_path_nofollow(path: &Path) -> Result<()> {
    let s = path.to_string_lossy();
    if s.is_empty() || s.contains('\0') {
        return Err(InferError::policy("nidx_invalid_path", "invalid empty or NUL output path"));
    }
    for c in path.components() {
        if matches!(c, Component::ParentDir) {
            return Err(InferError::policy(
                "parent_traversal_refused",
                format!("'..' traversal disallowed in {}", path.display()),
            ));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let mut cur = PathBuf::new();
            for comp in parent.components() {
                cur.push(comp);
                if let Ok(md) = fs::symlink_metadata(&cur) {
                    if md.file_type().is_symlink() {
                        return Err(InferError::policy(
                            "symlink_ancestor_refused",
                            format!("symlink ancestor rejected: {}", cur.display()),
                        ));
                    }
                }
            }
        }
    }
    if let Ok(md) = fs::symlink_metadata(path) {
        if md.file_type().is_symlink() || !md.is_file() {
            return Err(InferError::policy(
                "symlink_or_nonregular_refused",
                format!("refusing symlink or non-regular output path: {}", path.display()),
            ));
        }
    }
    Ok(())
}

fn current_euid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: `geteuid` takes no arguments and cannot fail.
    unsafe { geteuid() }
}

/// Deterministic zero-LLM calibration profiler recording per-layer FFN activation
/// magnitudes/counts and output logit scores for export as `AUGNIDX1`.
#[derive(Debug, Clone)]
pub struct NeuronProfiler {
    pub num_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub ffn_abs_sum: Vec<Vec<f64>>,
    pub ffn_samples: Vec<u64>,
    pub vocab_score_sum: Vec<f64>,
    pub vocab_samples: u64,
    layout_bound: bool,
}

impl NeuronProfiler {
    pub fn new(num_layers: usize, intermediate_size: usize, vocab_size: usize) -> Self {
        Self {
            num_layers,
            intermediate_size,
            vocab_size,
            ffn_abs_sum: vec![vec![0.0f64; intermediate_size]; num_layers],
            ffn_samples: vec![0u64; num_layers],
            vocab_score_sum: vec![0.0f64; vocab_size],
            vocab_samples: 0,
            layout_bound: false,
        }
    }

    /// Expand a fresh uniform profiler once. Never reshape existing samples or
    /// shrink buffers held by another engine sharing this profiler.
    pub(crate) fn configure_layers(&mut self, config: &Gemma4Config) -> Result<()> {
        if self.num_layers != config.num_hidden_layers
            || self.intermediate_size != config.intermediate_size
            || self.vocab_size != config.vocab_size
            || self.ffn_abs_sum.len() != self.num_layers
            || self.ffn_samples.len() != self.num_layers
            || self.vocab_score_sum.len() != self.vocab_size
        {
            return Err(InferError::policy("profiler_dim_mismatch", "profiler dimensions do not match model"));
        }
        for (l, sums) in self.ffn_abs_sum.iter().enumerate() {
            if sums.len() != config.layer_intermediate_size(l)
                && (self.layout_bound || sums.len() != self.intermediate_size || self.ffn_samples[l] != 0)
            {
                return Err(InferError::policy(
                    "profiler_dim_mismatch",
                    format!("layer {l}: incompatible profiler width"),
                ));
            }
        }
        for (l, sums) in self.ffn_abs_sum.iter_mut().enumerate() {
            sums.resize(config.layer_intermediate_size(l), 0.0);
        }
        self.layout_bound = true;
        Ok(())
    }

    pub fn record_ffn(&mut self, layer: usize, activations: &[f32]) {
        if layer >= self.num_layers || activations.len() != self.ffn_abs_sum[layer].len() {
            return;
        }
        let sums = &mut self.ffn_abs_sum[layer];
        for (slot, &v) in sums.iter_mut().zip(activations.iter()) {
            if v.is_finite() {
                *slot += (v as f64).abs();
            }
        }
        self.ffn_samples[layer] = self.ffn_samples[layer].saturating_add(1);
    }

    pub fn record_logits(&mut self, logits: &[f32]) {
        if logits.len() != self.vocab_size {
            return;
        }
        // Accumulate shifted positive magnitude (softmax-free deterministic proxy)
        let max_v = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max_v.is_finite() {
            return;
        }
        for (slot, &v) in self.vocab_score_sum.iter_mut().zip(logits.iter()) {
            if v.is_finite() {
                *slot += ((v - max_v) as f64).exp();
            }
        }
        self.vocab_samples = self.vocab_samples.saturating_add(1);
    }

    /// Exports a deterministic `AUGNIDX1` index selecting the top `ffn_top_k` rows per layer
    /// and top `shortlist_k` vocab tokens (tie-breaking by lower index for exact reproducibility).
    pub fn export_index(&self, ffn_top_k: usize, shortlist_k: usize) -> NeuronIndex {
        let mut layer_rows = Vec::with_capacity(self.num_layers);
        for l in 0..self.num_layers {
            let sums = &self.ffn_abs_sum[l];
            let keep_ffn = ffn_top_k.min(sums.len());
            if self.ffn_samples[l] == 0 || keep_ffn == 0 {
                layer_rows.push(Vec::new());
                continue;
            }
            if keep_ffn == sums.len() {
                layer_rows.push((0..sums.len() as u32).collect());
                continue;
            }
            let mut order: Vec<usize> = (0..sums.len()).collect();
            order.sort_by(|&a, &b| sums[b].total_cmp(&sums[a]).then_with(|| a.cmp(&b)));
            order.truncate(keep_ffn);
            order.sort_unstable();
            layer_rows.push(order.into_iter().map(|i| i as u32).collect());
        }

        let keep_vocab = shortlist_k.min(self.vocab_size);
        let shortlist_tokens = if self.vocab_samples == 0 || keep_vocab == 0 {
            Vec::new()
        } else if keep_vocab >= self.vocab_size {
            (0..self.vocab_size as u32).collect()
        } else {
            let mut order: Vec<usize> = (0..self.vocab_size).collect();
            order.sort_by(|&a, &b| {
                self.vocab_score_sum[b]
                    .total_cmp(&self.vocab_score_sum[a])
                    .then_with(|| a.cmp(&b))
            });
            order.truncate(keep_vocab);
            order.sort_unstable();
            order.into_iter().map(|i| i as u32).collect()
        };

        NeuronIndex {
            num_layers: self.num_layers,
            intermediate_size: self.ffn_abs_sum.iter().map(Vec::len).max().unwrap_or(self.intermediate_size),
            vocab_size: self.vocab_size,
            layer_rows,
            shortlist_tokens,
        }
    }
}

/// Lock-free telemetry counters exposed on `/health` and CLI `--json`.
#[derive(Debug, Default)]
pub struct NeuronFastpathStats {
    pub sparse_ffn_rows_skipped: AtomicU64,
    pub shortlist_hits: AtomicU64,
    pub shortlist_fallbacks: AtomicU64,
    pub early_exit_tokens: AtomicU64,
}

impl NeuronFastpathStats {
    pub fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.sparse_ffn_rows_skipped.load(Ordering::Relaxed),
            self.shortlist_hits.load(Ordering::Relaxed),
            self.shortlist_fallbacks.load(Ordering::Relaxed),
            self.early_exit_tokens.load(Ordering::Relaxed),
        )
    }
}

/// Attached runtime configuration & profiler state on `Gemma4Engine`.
pub struct NeuronFastpathState {
    pub index: Option<Arc<NeuronIndex>>,
    pub shortlist_margin: f32,
    pub early_exit_margin: Option<f32>,
    pub early_exit_min_layer: usize,
    pub profiler: Option<Arc<Mutex<NeuronProfiler>>>,
    pub stats: NeuronFastpathStats,
}

impl NeuronFastpathState {
    pub fn new(
        index: Option<Arc<NeuronIndex>>,
        shortlist_margin: f32,
        early_exit_margin: Option<f32>,
        early_exit_min_layer: usize,
        profiler: Option<Arc<Mutex<NeuronProfiler>>>,
    ) -> Result<Self> {
        if !shortlist_margin.is_finite() || shortlist_margin < 0.0 {
            return Err(InferError::usage(
                "invalid_shortlist_margin",
                "--shortlist-margin must be finite and >= 0.0",
            ));
        }
        if let Some(m) = early_exit_margin {
            if !m.is_finite() || m <= 0.0 {
                return Err(InferError::usage(
                    "invalid_early_exit_margin",
                    "--early-exit-margin must be finite and > 0.0",
                ));
            }
        }
        Ok(Self {
            index,
            shortlist_margin,
            early_exit_margin,
            early_exit_min_layer,
            profiler,
            stats: NeuronFastpathStats::default(),
        })
    }
}

/// Computes `top1 - top2` when every score in `logits` is finite (and >= 2 scores).
/// Returns `None` if any value is non-finite (`NaN`, `+inf`, `-inf`) or if the margin overflows.
pub fn top1_top2_margin(logits: &[f32]) -> Option<f32> {
    if logits.len() < 2 {
        return None;
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for &v in logits {
        if !v.is_finite() {
            return None;
        }
        if v > top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    let margin = top1 - top2;
    margin.is_finite().then_some(margin)
}

/// Computes `top1 - top2` when entries outside a verified shortlist are intentionally
/// masked to exact `f32::NEG_INFINITY`, while rejecting any `NaN` or `+inf` score.
pub fn top1_top2_margin_allowing_masked(logits: &[f32]) -> Option<f32> {
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    let mut seen = 0usize;
    for &v in logits {
        if v == f32::NEG_INFINITY {
            continue;
        }
        if !v.is_finite() {
            return None;
        }
        seen += 1;
        if v > top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
    }
    if seen >= 2 {
        let margin = top1 - top2;
        margin.is_finite().then_some(margin)
    } else {
        None
    }
}
