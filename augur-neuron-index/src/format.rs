// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Binary `AUGNIDX1` zero-copy neuron index format, fail-closed safe loader, and atomic writer.

use crate::checksum::{crc32, digest_eq, sha256};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Fixed 8-byte format magic (`AUGNIDX1`).
pub const MAGIC: [u8; 8] = *b"AUGNIDX1";
/// Supported binary schema version.
pub const SCHEMA_VERSION: u32 = 1;
/// Hard upper bound on serialized index size (64 MiB).
pub const MAX_INDEX_BYTES: usize = 64 * 1024 * 1024;
/// Serialized header length in bytes (8-byte aligned).
pub const HEADER_BYTES: usize = 88;
/// Serialized trailer length in bytes (CRC32 + pad + SHA-256).
pub const TRAILER_BYTES: usize = 40;

pub const MAX_LAYERS: u32 = 512;
pub const MAX_HIDDEN_DIM: u32 = 65_536;
pub const MAX_FFN_DIM: u32 = 262_144;
pub const MAX_VOCAB_SIZE: u32 = 1_048_576;
pub const MAX_RANK: u32 = 256;
pub const MAX_DOMAINS: u32 = 4_096;
pub const MAX_SHORTLIST_K: u32 = 65_536;

static ATOMIC_SEQ: AtomicU64 = AtomicU64::new(0);

/// Error type for index construction, validation, I/O, and CLI operations.
#[derive(Debug)]
pub enum IndexError {
    Io(io::Error),
    InvalidFormat(&'static str),
    TooLarge,
    IntegrityMismatch(&'static str),
    ModelBindingMismatch,
    SymlinkOrLinkRejected(&'static str),
    InvalidArgs(&'static str),
}

impl fmt::Display for IndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::InvalidFormat(msg) => write!(f, "invalid AUGNIDX1 format: {msg}"),
            Self::TooLarge => write!(f, "index exceeds 64 MiB limit"),
            Self::IntegrityMismatch(msg) => write!(f, "integrity verification failed: {msg}"),
            Self::ModelBindingMismatch => write!(f, "model SHA-256 binding mismatch"),
            Self::SymlinkOrLinkRejected(msg) => write!(f, "unsafe file rejected: {msg}"),
            Self::InvalidArgs(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for IndexError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for IndexError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub type Result<T> = std::result::Result<T, IndexError>;

/// Validated metadata header from an `AUGNIDX1` binary artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexHeader {
    pub version: u32,
    pub flags: u32,
    pub model_sha256: [u8; 32],
    pub num_layers: u32,
    pub hidden_dim: u32,
    pub ffn_dim: u32,
    pub vocab_size: u32,
    pub rank: u32,
    pub num_domains: u32,
    pub max_shortlist_k: u32,
    pub bitmask_words: u32,
}

#[derive(Clone, Copy, Debug)]
struct LayoutOffsets {
    bitmasks_start: usize,
    bitmasks_len: usize,
    down_scales_start: usize,
    up_scales_start: usize,
    p_down_start: usize,
    p_up_start: usize,
    shortlists_start: usize,
    shortlist_record_bytes: usize,
    body_end: usize,
    total_len: usize,
}

fn align8(v: usize) -> Result<usize> {
    v.checked_add(7)
        .map(|n| n & !7usize)
        .ok_or(IndexError::TooLarge)
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32> {
    let end = off
        .checked_add(4)
        .ok_or(IndexError::InvalidFormat("truncated u32"))?;
    let slice = buf
        .get(off..end)
        .ok_or(IndexError::InvalidFormat("truncated u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64> {
    let end = off
        .checked_add(8)
        .ok_or(IndexError::InvalidFormat("truncated u64"))?;
    let slice = buf
        .get(off..end)
        .ok_or(IndexError::InvalidFormat("truncated u64"))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_f32_le(buf: &[u8], off: usize) -> Result<f32> {
    let bits = read_u32_le(buf, off)?;
    Ok(f32::from_bits(bits))
}

fn validate_dims(
    num_layers: u32,
    hidden_dim: u32,
    ffn_dim: u32,
    vocab_size: u32,
    rank: u32,
    num_domains: u32,
    max_shortlist_k: u32,
) -> Result<()> {
    if !(1..=MAX_LAYERS).contains(&num_layers) {
        return Err(IndexError::InvalidFormat("num_layers out of range"));
    }
    if !(1..=MAX_HIDDEN_DIM).contains(&hidden_dim) {
        return Err(IndexError::InvalidFormat("hidden_dim out of range"));
    }
    if !(1..=MAX_FFN_DIM).contains(&ffn_dim) {
        return Err(IndexError::InvalidFormat("ffn_dim out of range"));
    }
    if !(1..=MAX_VOCAB_SIZE).contains(&vocab_size) {
        return Err(IndexError::InvalidFormat("vocab_size out of range"));
    }
    if !(1..=MAX_RANK).contains(&rank) {
        return Err(IndexError::InvalidFormat("rank out of range"));
    }
    if !(1..=MAX_DOMAINS).contains(&num_domains) {
        return Err(IndexError::InvalidFormat("num_domains out of range"));
    }
    if max_shortlist_k > MAX_SHORTLIST_K || max_shortlist_k > vocab_size {
        return Err(IndexError::InvalidFormat("max_shortlist_k exceeds vocab bounds"));
    }
    Ok(())
}

fn compute_layout(hdr: &IndexHeader) -> Result<LayoutOffsets> {
    let layers = hdr.num_layers as usize;
    let domains = hdr.num_domains as usize;
    let words = hdr.bitmask_words as usize;
    let rank = hdr.rank as usize;
    let hidden = hdr.hidden_dim as usize;
    let ffn = hdr.ffn_dim as usize;
    let max_k = hdr.max_shortlist_k as usize;

    let bitmasks_start = HEADER_BYTES;
    let bitmasks_len = layers
        .checked_mul(domains)
        .and_then(|v| v.checked_mul(words))
        .and_then(|v| v.checked_mul(8))
        .ok_or(IndexError::TooLarge)?;

    let down_scales_start = align8(
        bitmasks_start
            .checked_add(bitmasks_len)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let scales_bytes = layers.checked_mul(4).ok_or(IndexError::TooLarge)?;
    let up_scales_start = align8(
        down_scales_start
            .checked_add(scales_bytes)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let p_down_start = align8(
        up_scales_start
            .checked_add(scales_bytes)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let p_down_bytes = layers
        .checked_mul(rank)
        .and_then(|v| v.checked_mul(hidden))
        .ok_or(IndexError::TooLarge)?;
    let p_up_start = align8(
        p_down_start
            .checked_add(p_down_bytes)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let p_up_bytes = layers
        .checked_mul(rank)
        .and_then(|v| v.checked_mul(ffn))
        .ok_or(IndexError::TooLarge)?;
    let shortlists_start = align8(
        p_up_start
            .checked_add(p_up_bytes)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let shortlist_record_bytes = align8(
        8usize
            .checked_add(max_k.checked_mul(4).ok_or(IndexError::TooLarge)?)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let shortlists_bytes = domains
        .checked_mul(shortlist_record_bytes)
        .ok_or(IndexError::TooLarge)?;
    let body_end = align8(
        shortlists_start
            .checked_add(shortlists_bytes)
            .ok_or(IndexError::TooLarge)?,
    )?;
    let total_len = body_end
        .checked_add(TRAILER_BYTES)
        .ok_or(IndexError::TooLarge)?;
    if total_len > MAX_INDEX_BYTES {
        return Err(IndexError::TooLarge);
    }

    Ok(LayoutOffsets {
        bitmasks_start,
        bitmasks_len,
        down_scales_start,
        up_scales_start,
        p_down_start,
        p_up_start,
        shortlists_start,
        shortlist_record_bytes,
        body_end,
        total_len,
    })
}

/// Zero-copy validated borrow view over an `AUGNIDX1` byte buffer.
#[derive(Clone, Copy, Debug)]
pub struct IndexView<'a> {
    data: &'a [u8],
    header: IndexHeader,
    offsets: LayoutOffsets,
}

impl<'a> IndexView<'a> {
    /// Parses and cryptographically validates an `AUGNIDX1` buffer in place.
    pub fn parse(data: &'a [u8], expected_model_sha256: Option<[u8; 32]>) -> Result<Self> {
        if data.len() > MAX_INDEX_BYTES {
            return Err(IndexError::TooLarge);
        }
        if data.len() < HEADER_BYTES + TRAILER_BYTES {
            return Err(IndexError::InvalidFormat("file smaller than minimum envelope"));
        }
        if data[..8] != MAGIC {
            return Err(IndexError::InvalidFormat("bad AUGNIDX1 magic"));
        }
        let header_crc_stored = read_u32_le(data, 84)?;
        let header_crc_calc = crc32(&data[..84]);
        if header_crc_stored != header_crc_calc {
            return Err(IndexError::IntegrityMismatch("header CRC-32 mismatch"));
        }

        let version = read_u32_le(data, 8)?;
        if version != SCHEMA_VERSION {
            return Err(IndexError::InvalidFormat("unsupported schema version"));
        }
        let flags = read_u32_le(data, 12)?;
        if flags != 0 {
            return Err(IndexError::InvalidFormat("non-zero reserved flags"));
        }
        let mut model_sha256 = [0u8; 32];
        model_sha256.copy_from_slice(&data[16..48]);
        if let Some(expected) = expected_model_sha256 {
            if !digest_eq(&model_sha256, &expected) {
                return Err(IndexError::ModelBindingMismatch);
            }
        }

        let num_layers = read_u32_le(data, 48)?;
        let hidden_dim = read_u32_le(data, 52)?;
        let ffn_dim = read_u32_le(data, 56)?;
        let vocab_size = read_u32_le(data, 60)?;
        let rank = read_u32_le(data, 64)?;
        let num_domains = read_u32_le(data, 68)?;
        let max_shortlist_k = read_u32_le(data, 72)?;
        let bitmask_words = read_u32_le(data, 76)?;
        let reserved = read_u32_le(data, 80)?;
        if reserved != 0 {
            return Err(IndexError::InvalidFormat("non-zero reserved header field"));
        }
        validate_dims(
            num_layers,
            hidden_dim,
            ffn_dim,
            vocab_size,
            rank,
            num_domains,
            max_shortlist_k,
        )?;
        let expected_words = ffn_dim.div_ceil(64);
        if bitmask_words != expected_words {
            return Err(IndexError::InvalidFormat("bitmask word count mismatch"));
        }

        let header = IndexHeader {
            version,
            flags,
            model_sha256,
            num_layers,
            hidden_dim,
            ffn_dim,
            vocab_size,
            rank,
            num_domains,
            max_shortlist_k,
            bitmask_words,
        };
        let offsets = compute_layout(&header)?;
        if data.len() != offsets.total_len {
            return Err(IndexError::InvalidFormat("file length mismatch (truncated or trailing bytes)"));
        }

        let body_crc_stored = read_u32_le(data, offsets.body_end)?;
        let trailer_pad = read_u32_le(data, offsets.body_end + 4)?;
        if trailer_pad != 0 {
            return Err(IndexError::InvalidFormat("non-zero trailer pad"));
        }
        let body_crc_calc = crc32(&data[HEADER_BYTES..offsets.body_end]);
        if body_crc_stored != body_crc_calc {
            return Err(IndexError::IntegrityMismatch("body CRC-32 mismatch"));
        }

        let sha_off = offsets.body_end + 8;
        let stored_sha: [u8; 32] = data[sha_off..sha_off + 32]
            .try_into()
            .map_err(|_| IndexError::InvalidFormat("missing sha256 trailer"))?;
        let calc_sha = sha256(&data[..sha_off]);
        if !digest_eq(&stored_sha, &calc_sha) {
            return Err(IndexError::IntegrityMismatch("SHA-256 trailer mismatch"));
        }

        for layer in 0..num_layers as usize {
            let ds = read_f32_le(data, offsets.down_scales_start + layer * 4)?;
            let us = read_f32_le(data, offsets.up_scales_start + layer * 4)?;
            if !ds.is_finite() || ds <= 0.0 || !us.is_finite() || us <= 0.0 {
                return Err(IndexError::InvalidFormat("non-positive or non-finite predictor scale"));
            }
        }

        // Validate domain ordering and shortlist bounds.
        let mut prev_domain: Option<u32> = None;
        for d in 0..num_domains as usize {
            let rec_off = offsets.shortlists_start + d * offsets.shortlist_record_bytes;
            let domain_id = read_u32_le(data, rec_off)?;
            if let Some(prev) = prev_domain {
                if domain_id <= prev {
                    return Err(IndexError::InvalidFormat("domain IDs must be strictly ascending"));
                }
            }
            prev_domain = Some(domain_id);

            let count = read_u32_le(data, rec_off + 4)?;
            if count > max_shortlist_k {
                return Err(IndexError::InvalidFormat("shortlist count exceeds max_shortlist_k"));
            }
            let mut prev_tok: Option<u32> = None;
            for j in 0..count as usize {
                let tok = read_u32_le(data, rec_off + 8 + j * 4)?;
                if tok >= vocab_size {
                    return Err(IndexError::InvalidFormat("shortlist token ID out of vocab range"));
                }
                if let Some(pt) = prev_tok {
                    if tok <= pt {
                        return Err(IndexError::InvalidFormat(
                            "shortlist token IDs must be strictly ascending",
                        ));
                    }
                }
                prev_tok = Some(tok);
            }
        }

        Ok(Self {
            data,
            header,
            offsets,
        })
    }

    pub fn header(&self) -> &IndexHeader {
        &self.header
    }

    pub fn as_bytes(&self) -> &'a [u8] {
        self.data
    }

    pub fn total_bytes(&self) -> usize {
        self.offsets.total_len
    }

    /// Looks up the dense domain table index by `domain_id` via binary search.
    pub fn find_domain_slot(&self, domain_id: u32) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = self.header.num_domains as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec_off = mid
                .checked_mul(self.offsets.shortlist_record_bytes)
                .and_then(|v| self.offsets.shortlists_start.checked_add(v))?;
            let mid_id = read_u32_le(self.data, rec_off).ok()?;
            match mid_id.cmp(&domain_id) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Returns the domain ID at slot `slot`.
    pub fn domain_id_at(&self, slot: usize) -> Option<u32> {
        if slot >= self.header.num_domains as usize {
            return None;
        }
        let rec_off = slot
            .checked_mul(self.offsets.shortlist_record_bytes)
            .and_then(|v| self.offsets.shortlists_start.checked_add(v))?;
        read_u32_le(self.data, rec_off).ok()
    }

    /// Zero-copy slice of little-endian bitmask bytes for `(layer, domain_slot)`.
    pub fn bitmask_bytes(&self, layer: usize, domain_slot: usize) -> Option<&'a [u8]> {
        if layer >= self.header.num_layers as usize
            || domain_slot >= self.header.num_domains as usize
        {
            return None;
        }
        let per_entry = (self.header.bitmask_words as usize).checked_mul(8)?;
        let slot = layer
            .checked_mul(self.header.num_domains as usize)
            .and_then(|v| v.checked_add(domain_slot))?;
        let start = slot
            .checked_mul(per_entry)
            .and_then(|v| self.offsets.bitmasks_start.checked_add(v))?;
        let end = start.checked_add(per_entry)?;
        debug_assert!(end <= self.offsets.bitmasks_start + self.offsets.bitmasks_len);
        self.data.get(start..end)
    }

    /// Checks whether neuron row `row` is marked hot for `(layer, domain_slot)`.
    pub fn is_hot_neuron(&self, layer: usize, domain_slot: usize, row: usize) -> bool {
        if row >= self.header.ffn_dim as usize {
            return false;
        }
        let Some(words) = self.bitmask_bytes(layer, domain_slot) else {
            return false;
        };
        let word_idx = row / 64;
        let bit_idx = row % 64;
        let Some(byte_off) = word_idx.checked_mul(8) else {
            return false;
        };
        let Ok(word) = read_u64_le(words, byte_off) else {
            return false;
        };
        ((word >> bit_idx) & 1) == 1
    }

    pub fn down_scale(&self, layer: usize) -> f32 {
        if layer >= self.header.num_layers as usize {
            return 1.0;
        }
        let Some(off) = layer
            .checked_mul(4)
            .and_then(|v| self.offsets.down_scales_start.checked_add(v))
        else {
            return 1.0;
        };
        read_f32_le(self.data, off).unwrap_or(1.0)
    }

    pub fn up_scale(&self, layer: usize) -> f32 {
        if layer >= self.header.num_layers as usize {
            return 1.0;
        }
        let Some(off) = layer
            .checked_mul(4)
            .and_then(|v| self.offsets.up_scales_start.checked_add(v))
        else {
            return 1.0;
        };
        read_f32_le(self.data, off).unwrap_or(1.0)
    }

    /// Zero-copy quantized `i8` bytes for `P_down[layer][r][0..hidden_dim]`.
    pub fn p_down_row(&self, layer: usize, r: usize) -> Option<&'a [u8]> {
        let rank = self.header.rank as usize;
        let hidden = self.header.hidden_dim as usize;
        if layer >= self.header.num_layers as usize || r >= rank {
            return None;
        }
        let row_idx = layer.checked_mul(rank)?.checked_add(r)?;
        let off = self
            .offsets
            .p_down_start
            .checked_add(row_idx.checked_mul(hidden)?)?;
        let end = off.checked_add(hidden)?;
        self.data.get(off..end)
    }

    /// Zero-copy quantized `i8` bytes for `P_up[layer][r][0..ffn_dim]`.
    pub fn p_up_row(&self, layer: usize, r: usize) -> Option<&'a [u8]> {
        let rank = self.header.rank as usize;
        let ffn = self.header.ffn_dim as usize;
        if layer >= self.header.num_layers as usize || r >= rank {
            return None;
        }
        let row_idx = layer.checked_mul(rank)?.checked_add(r)?;
        let off = self
            .offsets
            .p_up_start
            .checked_add(row_idx.checked_mul(ffn)?)?;
        let end = off.checked_add(ffn)?;
        self.data.get(off..end)
    }

    /// Returns the zero-copy raw shortlist entry `(count, &[u8])` of packed LE `u32` token IDs.
    pub fn shortlist_raw(&self, domain_id: u32) -> Option<(usize, &'a [u8])> {
        let slot = self.find_domain_slot(domain_id)?;
        let rec_off = slot
            .checked_mul(self.offsets.shortlist_record_bytes)
            .and_then(|v| self.offsets.shortlists_start.checked_add(v))?;
        let count_u32 = read_u32_le(self.data, rec_off.checked_add(4)?).ok()?;
        if count_u32 > self.header.max_shortlist_k {
            return None;
        }
        let count = count_u32 as usize;
        let tok_start = rec_off.checked_add(8)?;
        let tok_end = tok_start.checked_add(count.checked_mul(4)?)?;
        let bytes = self.data.get(tok_start..tok_end)?;
        Some((count, bytes))
    }

    /// Collects domain shortlist token IDs for `domain_id`, if present and non-empty.
    pub fn domain_shortlist(&self, domain_id: u32) -> Option<Vec<u32>> {
        let (count, raw) = self.shortlist_raw(domain_id)?;
        if count == 0 {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Some(out)
    }
}

/// Owned, validated in-RAM neuron index backed by a single canonical `AUGNIDX1` byte buffer.
#[derive(Clone, Debug)]
pub struct NeuronIndex {
    bytes: Vec<u8>,
}

/// Structured input for serializing a valid `AUGNIDX1` index.
#[derive(Clone, Debug)]
pub struct DomainInput {
    pub domain_id: u32,
    /// Per-layer hot-neuron indices (`layer -> sorted/unsorted row indices`).
    pub hot_rows_per_layer: Vec<Vec<usize>>,
    /// Ordered candidate vocabulary token IDs (`count <= max_shortlist_k`).
    pub shortlist_tokens: Vec<u32>,
}

/// Layer low-rank predictor input matrices for serialization.
#[derive(Clone, Debug)]
pub struct LayerPredictorInput {
    pub down_scale: f32,
    pub up_scale: f32,
    /// `[rank * hidden_dim]` row-major `i8`.
    pub p_down: Vec<i8>,
    /// `[rank * ffn_dim]` row-major `i8`.
    pub p_up: Vec<i8>,
}

impl NeuronIndex {
    /// Builds and validates a canonical `AUGNIDX1` byte-backed index.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        model_sha256: [u8; 32],
        num_layers: u32,
        hidden_dim: u32,
        ffn_dim: u32,
        vocab_size: u32,
        rank: u32,
        max_shortlist_k: u32,
        layers: &[LayerPredictorInput],
        domains: &[DomainInput],
    ) -> Result<Self> {
        let num_domains = u32::try_from(domains.len()).map_err(|_| IndexError::TooLarge)?;
        validate_dims(
            num_layers,
            hidden_dim,
            ffn_dim,
            vocab_size,
            rank,
            num_domains,
            max_shortlist_k,
        )?;
        if layers.len() != num_layers as usize {
            return Err(IndexError::InvalidFormat("layers vector length mismatch"));
        }

        let bitmask_words = ffn_dim.div_ceil(64);
        let header = IndexHeader {
            version: SCHEMA_VERSION,
            flags: 0,
            model_sha256,
            num_layers,
            hidden_dim,
            ffn_dim,
            vocab_size,
            rank,
            num_domains,
            max_shortlist_k,
            bitmask_words,
        };
        let offsets = compute_layout(&header)?;
        let mut buf = vec![0u8; offsets.total_len];

        // Header
        buf[..8].copy_from_slice(&MAGIC);
        buf[8..12].copy_from_slice(&SCHEMA_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&0u32.to_le_bytes());
        buf[16..48].copy_from_slice(&model_sha256);
        buf[48..52].copy_from_slice(&num_layers.to_le_bytes());
        buf[52..56].copy_from_slice(&hidden_dim.to_le_bytes());
        buf[56..60].copy_from_slice(&ffn_dim.to_le_bytes());
        buf[60..64].copy_from_slice(&vocab_size.to_le_bytes());
        buf[64..68].copy_from_slice(&rank.to_le_bytes());
        buf[68..72].copy_from_slice(&num_domains.to_le_bytes());
        buf[72..76].copy_from_slice(&max_shortlist_k.to_le_bytes());
        buf[76..80].copy_from_slice(&bitmask_words.to_le_bytes());
        buf[80..84].copy_from_slice(&0u32.to_le_bytes());
        let h_crc = crc32(&buf[..84]);
        buf[84..88].copy_from_slice(&h_crc.to_le_bytes());

        // Sort domain references deterministically by domain_id
        let mut sorted_domains: Vec<&DomainInput> = domains.iter().collect();
        sorted_domains.sort_by_key(|d| d.domain_id);
        for pair in sorted_domains.windows(2) {
            if pair[0].domain_id == pair[1].domain_id {
                return Err(IndexError::InvalidFormat("duplicate domain_id"));
            }
        }

        // Bitmasks
        let per_entry = bitmask_words as usize * 8;
        for (layer_idx, dom_slot) in (0..num_layers as usize).flat_map(|l| {
            (0..sorted_domains.len()).map(move |d| (l, d))
        }) {
            let dom = sorted_domains[dom_slot];
            if dom.hot_rows_per_layer.len() != num_layers as usize {
                return Err(IndexError::InvalidFormat("domain layer bitmask count mismatch"));
            }
            let base = offsets.bitmasks_start + (layer_idx * sorted_domains.len() + dom_slot) * per_entry;
            for &row in &dom.hot_rows_per_layer[layer_idx] {
                if row >= ffn_dim as usize {
                    return Err(IndexError::InvalidFormat("hot row index out of ffn_dim bounds"));
                }
                let word_off = base + (row / 64) * 8;
                let mut word = u64::from_le_bytes(buf[word_off..word_off + 8].try_into().unwrap());
                word |= 1u64 << (row % 64);
                buf[word_off..word_off + 8].copy_from_slice(&word.to_le_bytes());
            }
        }

        // Scales & predictors
        let expected_down_len = (rank as usize) * (hidden_dim as usize);
        let expected_up_len = (rank as usize) * (ffn_dim as usize);
        for (layer_idx, lp) in layers.iter().enumerate() {
            if !lp.down_scale.is_finite()
                || lp.down_scale <= 0.0
                || !lp.up_scale.is_finite()
                || lp.up_scale <= 0.0
            {
                return Err(IndexError::InvalidFormat("predictor scales must be finite and positive"));
            }
            if lp.p_down.len() != expected_down_len || lp.p_up.len() != expected_up_len {
                return Err(IndexError::InvalidFormat("predictor matrix dimension mismatch"));
            }
            buf[offsets.down_scales_start + layer_idx * 4..offsets.down_scales_start + (layer_idx + 1) * 4]
                .copy_from_slice(&lp.down_scale.to_le_bytes());
            buf[offsets.up_scales_start + layer_idx * 4..offsets.up_scales_start + (layer_idx + 1) * 4]
                .copy_from_slice(&lp.up_scale.to_le_bytes());

            let d_off = offsets.p_down_start + layer_idx * expected_down_len;
            for (dst, &val) in buf[d_off..d_off + expected_down_len].iter_mut().zip(&lp.p_down) {
                *dst = val as u8;
            }
            let u_off = offsets.p_up_start + layer_idx * expected_up_len;
            for (dst, &val) in buf[u_off..u_off + expected_up_len].iter_mut().zip(&lp.p_up) {
                *dst = val as u8;
            }
        }

        // Shortlists
        for (slot, dom) in sorted_domains.iter().enumerate() {
            let rec_off = offsets.shortlists_start + slot * offsets.shortlist_record_bytes;
            let count = u32::try_from(dom.shortlist_tokens.len()).map_err(|_| IndexError::TooLarge)?;
            if count > max_shortlist_k {
                return Err(IndexError::InvalidFormat("domain shortlist exceeds max_shortlist_k"));
            }
            buf[rec_off..rec_off + 4].copy_from_slice(&dom.domain_id.to_le_bytes());
            buf[rec_off + 4..rec_off + 8].copy_from_slice(&count.to_le_bytes());
            let mut prev_tok: Option<u32> = None;
            for (j, &tok) in dom.shortlist_tokens.iter().enumerate() {
                if tok >= vocab_size {
                    return Err(IndexError::InvalidFormat("shortlist token ID out of vocab_size bounds"));
                }
                if let Some(pt) = prev_tok {
                    if tok <= pt {
                        return Err(IndexError::InvalidFormat(
                            "shortlist token IDs must be strictly ascending",
                        ));
                    }
                }
                prev_tok = Some(tok);
                let t_off = rec_off + 8 + j * 4;
                buf[t_off..t_off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }

        // Body CRC-32 & trailing SHA-256
        let body_crc = crc32(&buf[HEADER_BYTES..offsets.body_end]);
        buf[offsets.body_end..offsets.body_end + 4].copy_from_slice(&body_crc.to_le_bytes());
        buf[offsets.body_end + 4..offsets.body_end + 8].copy_from_slice(&0u32.to_le_bytes());
        let sha_off = offsets.body_end + 8;
        let digest = sha256(&buf[..sha_off]);
        buf[sha_off..sha_off + 32].copy_from_slice(&digest);

        Self::from_bytes(buf, Some(model_sha256))
    }

    /// Validates an owned `AUGNIDX1` byte buffer and returns a `NeuronIndex`.
    pub fn from_bytes(bytes: Vec<u8>, expected_model_sha256: Option<[u8; 32]>) -> Result<Self> {
        let _ = IndexView::parse(&bytes, expected_model_sha256)?;
        Ok(Self { bytes })
    }

    /// Zero-copy view over the validated internal `AUGNIDX1` buffer.
    pub fn view(&self) -> IndexView<'_> {
        // Already validated at construction.
        IndexView::parse(&self.bytes, None).expect("validated NeuronIndex remains valid")
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn file_sha256(&self) -> [u8; 32] {
        let off = self.bytes.len() - 32;
        self.bytes[off..].try_into().expect("validated trailer")
    }
}

fn open_nofollow_flag() -> i32 {
    #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
    {
        0o400000 // O_NOFOLLOW on Linux x86/x86_64
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        0o100000 // O_NOFOLLOW on Linux aarch64
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64"))))]
    {
        0
    }
}

/// Rejects symlinks, non-regular files, multi-hardlink files, and >64 MiB files before parsing.
pub fn load_index_file(
    path: &Path,
    expected_model_sha256: Option<[u8; 32]>,
) -> Result<NeuronIndex> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(IndexError::SymlinkOrLinkRejected("not a non-symlink regular file"));
    }
    if meta.nlink() != 1 {
        return Err(IndexError::SymlinkOrLinkRejected("hardlink count != 1"));
    }
    if meta.len() > MAX_INDEX_BYTES as u64 {
        return Err(IndexError::TooLarge);
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    let nofollow = open_nofollow_flag();
    if nofollow != 0 {
        opts.custom_flags(nofollow);
    }
    let mut file = opts.open(path)?;
    let fmeta = file.metadata()?;
    if !fmeta.file_type().is_file() || fmeta.nlink() != 1 {
        return Err(IndexError::SymlinkOrLinkRejected("opened file failed regular/nlink check"));
    }
    if (fmeta.dev(), fmeta.ino()) != (meta.dev(), meta.ino()) {
        return Err(IndexError::SymlinkOrLinkRejected("file replaced during open"));
    }
    if fmeta.len() > MAX_INDEX_BYTES as u64 {
        return Err(IndexError::TooLarge);
    }

    let mut buf = Vec::with_capacity((fmeta.len() as usize).min(MAX_INDEX_BYTES));
    (&mut file)
        .take((MAX_INDEX_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    if buf.len() > MAX_INDEX_BYTES {
        return Err(IndexError::TooLarge);
    }
    let post_fmeta = file.metadata()?;
    let post_meta = fs::symlink_metadata(path)?;
    if (post_fmeta.dev(), post_fmeta.ino()) != (fmeta.dev(), fmeta.ino())
        || (post_meta.dev(), post_meta.ino()) != (fmeta.dev(), fmeta.ino())
    {
        return Err(IndexError::SymlinkOrLinkRejected("file replaced during read"));
    }
    if !post_fmeta.file_type().is_file()
        || post_fmeta.nlink() != 1
        || post_meta.file_type().is_symlink()
        || !post_meta.file_type().is_file()
        || post_meta.nlink() != 1
    {
        return Err(IndexError::SymlinkOrLinkRejected("hardlink count or file type changed during read"));
    }
    drop(file);

    NeuronIndex::from_bytes(buf, expected_model_sha256)
}

/// Atomically writes `index` to `path` via same-directory temp file, `0600` mode, `sync_all`, rename, and dir sync.
pub fn write_index_atomic(path: &Path, index: &NeuronIndex) -> Result<()> {
    let parent: PathBuf = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let parent_meta = fs::symlink_metadata(&parent)?;
    if parent_meta.file_type().is_symlink() || !parent_meta.file_type().is_dir() {
        return Err(IndexError::SymlinkOrLinkRejected("parent directory is symlink or non-dir"));
    }
    if let Ok(dest_meta) = fs::symlink_metadata(path) {
        if dest_meta.file_type().is_symlink() {
            return Err(IndexError::SymlinkOrLinkRejected("refusing to overwrite symlink"));
        }
    }

    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(IndexError::InvalidArgs("invalid destination filename"))?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);

    for attempt in 0..8u32 {
        let tmp_path = parent.join(format!(".{fname}.tmp.{}.{}.{}.{}", process::id(), nanos, seq, attempt));
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true).mode(0o600);
        match opts.open(&tmp_path) {
            Ok(mut tmp_file) => {
                let res = (|| -> Result<()> {
                    tmp_file.set_permissions(fs::Permissions::from_mode(0o600))?;
                    tmp_file.write_all(index.as_bytes())?;
                    tmp_file.sync_all()?;
                    fs::rename(&tmp_path, path)?;
                    let dir_file = File::open(&parent)?;
                    dir_file.sync_all()?;
                    Ok(())
                })();
                if res.is_err() {
                    let _ = fs::remove_file(&tmp_path);
                }
                return res;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(IndexError::Io(e)),
        }
    }
    Err(IndexError::Io(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "unable to allocate unique temp filename",
    )))
}
