// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency native Rust MoE GGUF v3 parser, POSIX mmap/madvise expert frustum
//! streamer (supporting server host & Android mid-range mobile 8GB / a high-memory mobile handset 12GB budgets),
//! additive Pass-1B/LoRA delta overlay, and zero-copy KV-cache snapshot loader.

#[expect(clippy::useless_conversion, clippy::unnecessary_cast, reason = "existing expert zip and phase cast in pinned frustum")]
pub mod frustum;
#[expect(clippy::manual_is_multiple_of, reason = "existing block-size check in pinned gguf")]
pub mod gguf;
#[expect(clippy::chunks_exact_to_as_chunks, reason = "existing overlay byte decoders in pinned lora_kv")]
pub mod lora_kv;
pub mod multi_moe;
pub mod posix_mmap;

pub use posix_mmap::{
    coalesce_prefault_spans, PrefaultBatchReport, PrefaultPlan, PrefaultTelemetry,
};

use std::fmt;

pub const SCHEMA_GGUF_MMAP_META: &str = "augur.moe-mmap/1";
pub const SCHEMA_KV_SNAPSHOT: &str = "augur.kv-snapshot/1";
pub const SCHEMA_LORA_OVERLAY: &str = "augur.lora-overlay/1";
pub const RECALL_K: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceRamProfile {
    /// Android mid-range mobile (8 GB total RAM): strict 2.5 GiB MoE expert budget + 640 MiB pinned spine.
    MidRangeMobile,
    /// Android a high-memory mobile handset (12 GB total RAM + UFS 4.0): strict 4.5 GiB MoE expert budget + 1.2 GiB pinned spine.
    HighMemoryMobile,
    /// Desktop/Server host profile: 8.0 GiB expert cache + 4.0 GiB pinned spine.
    Server8G,
    /// Custom bounded RAM budget.
    Custom {
        max_expert_bytes: usize,
        max_pinned_bytes: usize,
        prefetch_top_k: usize,
    },
}

impl DeviceRamProfile {
    pub fn name(&self) -> &'static str {
        match self {
            DeviceRamProfile::MidRangeMobile => "midrange_8gb",
            DeviceRamProfile::HighMemoryMobile => "high_memory_mobile_12gb",
            DeviceRamProfile::Server8G => "server_8g",
            DeviceRamProfile::Custom { .. } => "custom",
        }
    }

    pub fn max_expert_bytes(&self) -> usize {
        match self {
            DeviceRamProfile::MidRangeMobile => 2_684_354_560,        // 2.5 GiB
            DeviceRamProfile::HighMemoryMobile => 4_831_838_208,      // 4.5 GiB
            DeviceRamProfile::Server8G => 8 * 1024 * 1024 * 1024, // 8.0 GiB
            DeviceRamProfile::Custom { max_expert_bytes, .. } => *max_expert_bytes,
        }
    }

    pub fn max_pinned_bytes(&self) -> usize {
        match self {
            DeviceRamProfile::MidRangeMobile => 640 * 1024 * 1024,
            DeviceRamProfile::HighMemoryMobile => 1228 * 1024 * 1024,
            DeviceRamProfile::Server8G => 4 * 1024 * 1024 * 1024,
            DeviceRamProfile::Custom { max_pinned_bytes, .. } => *max_pinned_bytes,
        }
    }

    pub fn prefetch_top_k(&self) -> usize {
        match self {
            DeviceRamProfile::MidRangeMobile => 4,
            DeviceRamProfile::HighMemoryMobile => 8,
            DeviceRamProfile::Server8G => 16,
            DeviceRamProfile::Custom { prefetch_top_k, .. } => *prefetch_top_k,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.max_expert_bytes() == 0 || self.max_pinned_bytes() == 0 {
            return Err(MoeMmapError::budget(
                "invalid_ram_profile",
                "RAM budgets must be non-zero",
            ));
        }
        if self.prefetch_top_k() == 0 || self.prefetch_top_k() > RECALL_K {
            return Err(MoeMmapError::budget(
                "invalid_prefetch_k",
                format!("prefetch_top_k must be in 1..={RECALL_K}"),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    ReadOnlyGate,
    SecurityIsolation,
    FormatError,
    MemoryBudget,
    Io,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeMmapError {
    pub kind: ErrorKind,
    pub code: &'static str,
    pub message: String,
}

impl MoeMmapError {
    pub fn read_only(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::ReadOnlyGate,
            code,
            message: message.into(),
        }
    }

    pub fn security(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::SecurityIsolation,
            code,
            message: message.into(),
        }
    }

    pub fn format(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::FormatError,
            code,
            message: message.into(),
        }
    }

    pub fn budget(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::MemoryBudget,
            code,
            message: message.into(),
        }
    }

    pub fn io(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Io,
            code,
            message: message.into(),
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self.kind {
            ErrorKind::ReadOnlyGate => 64,
            ErrorKind::SecurityIsolation => 65,
            ErrorKind::FormatError | ErrorKind::MemoryBudget | ErrorKind::Io => 2,
        }
    }
}

impl fmt::Display for MoeMmapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{} rc={}] {}", self.code, self.exit_code(), self.message)
    }
}

impl std::error::Error for MoeMmapError {}

pub type Result<T> = std::result::Result<T, MoeMmapError>;

pub fn check_finite_f32(vals: &[f32], label: &str) -> Result<()> {
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(MoeMmapError::format(
                "non_finite_float",
                format!("{label}[{i}] is not finite: {v}"),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------
const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut idx = 0;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            idx += take;
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let blk: [u8; 64] = data[idx..idx + 64].try_into().expect("64 bytes");
            self.compress(&blk);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let j = i * 4;
            *word = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K256[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        let zero_pad = if self.buf_len <= 56 { 56 - self.buf_len } else { 64 - self.buf_len + 56 };
        let zeros = [0u8; 64];
        self.update(&zeros[..zero_pad]);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(data: &[u8]) -> String {
    let d = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in d {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Pure-Rust RFC 2104 HMAC-SHA256 returning lowercase 64-char hex tag.
pub fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let kh = sha256_bytes(key);
        k_block[..32].copy_from_slice(&kh);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha256::new();
    inner.update(&ipad);
    inner.update(msg);
    let i_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(&opad);
    outer.update(&i_hash);
    let o_hash = outer.finalize();

    let mut out = String::with_capacity(64);
    for b in o_hash {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[expect(clippy::chunks_exact_to_as_chunks, reason = "existing mesh byte decoder in pinned mesh")]
pub mod mesh;
