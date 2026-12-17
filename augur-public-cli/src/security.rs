// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

use crate::PublicRuntimeError;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const READONLY_ENV: &str = "AUGUR_READ_ONLY";
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW_FLAG: i32 = 0o100_000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW_FLAG: i32 = 0o400_000;

pub const MAX_JSON_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_BINARY_PACK_BYTES: usize = 256 * 1024 * 1024;

pub fn is_readonly_gate() -> bool {
    match std::env::var_os(READONLY_ENV) {
        None => false,
        Some(v) => !matches!(v.to_str(), Some("" | "0")),
    }
}

pub fn enforce_writable(op: &str) -> Result<(), PublicRuntimeError> {
    if is_readonly_gate() {
        return Err(PublicRuntimeError::ReadOnlyGate(format!(
            "{op} blocked while {READONLY_ENV} gate active"
        )));
    }
    Ok(())
}

pub fn validate_path_no_symlinks(path: &Path) -> Result<PathBuf, PublicRuntimeError> {
    let raw = path.to_string_lossy();
    if raw.is_empty() || raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(PublicRuntimeError::Isolation(
            "path contains empty or control bytes".to_string(),
        ));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(PublicRuntimeError::Isolation(
                "parent traversal '..' rejected".to_string(),
            ));
        }
    }
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp.as_os_str());
        if cur.as_os_str() == "/" {
            continue;
        }
        if let Ok(meta) = fs::symlink_metadata(&cur) {
            if meta.file_type().is_symlink() {
                return Err(PublicRuntimeError::Isolation(
                    "symlink path component rejected".to_string(),
                ));
            }
        }
    }
    Ok(path.to_path_buf())
}

pub fn read_regular_nofollow(path: &Path, max_bytes: usize) -> Result<Vec<u8>, PublicRuntimeError> {
    let checked = validate_path_no_symlinks(path)?;
    let mut opts = OpenOptions::new();
    opts.read(true).custom_flags(O_NOFOLLOW_FLAG);
    let file = opts
        .open(&checked)
        .map_err(|e| PublicRuntimeError::Io(format!("open failed: {e}")))?;
    let meta = file
        .metadata()
        .map_err(|e| PublicRuntimeError::Io(format!("fstat failed: {e}")))?;
    if !meta.file_type().is_file() {
        return Err(PublicRuntimeError::Isolation(
            "target is not a regular file".to_string(),
        ));
    }
    if meta.nlink() != 1 {
        return Err(PublicRuntimeError::Isolation(format!(
            "refusing hardlinked file (nlink={})",
            meta.nlink()
        )));
    }
    let len = usize::try_from(meta.len()).unwrap_or(usize::MAX);
    if len > max_bytes {
        return Err(PublicRuntimeError::InvalidPack(format!(
            "file exceeds max size ({len} > {max_bytes})"
        )));
    }
    let mut out = Vec::with_capacity(len);
    let mut handle = file.take((max_bytes as u64).saturating_add(1));
    handle
        .read_to_end(&mut out)
        .map_err(|e| PublicRuntimeError::Io(format!("read failed: {e}")))?;
    if out.len() > max_bytes {
        return Err(PublicRuntimeError::InvalidPack(
            "file size changed while reading".to_string(),
        ));
    }
    Ok(out)
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

pub fn write_output_nofollow(path: &Path, bytes: &[u8]) -> Result<(), PublicRuntimeError> {
    enforce_writable("output write")?;
    let checked = validate_path_no_symlinks(path)?;
    if let Some(parent) = checked.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| PublicRuntimeError::Io(format!("mkdir failed: {e}")))?;
            validate_path_no_symlinks(parent)?;
        }
    }
    let pid = std::process::id();
    let file_name = checked
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| PublicRuntimeError::Isolation("invalid output filename".to_string()))?;

    let mut opened: Option<(PathBuf, fs::File)> = None;
    for _ in 0..16 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate = checked.with_file_name(format!(".{file_name}.tmp.{pid}.{nanos}.{seq}"));
        let mut opts = OpenOptions::new();
        opts.write(true)
            .create_new(true)
            .custom_flags(O_NOFOLLOW_FLAG)
            .mode(0o600);
        match opts.open(&candidate) {
            Ok(f) => {
                opened = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(PublicRuntimeError::Io(format!("temp create failed: {e}")));
            }
        }
    }
    let (tmp, mut f) = opened.ok_or_else(|| {
        PublicRuntimeError::Io("temp create exhausted unique candidate names".to_string())
    })?;
    let mut guard = TempFileGuard {
        path: Some(tmp.clone()),
    };

    f.write_all(bytes)
        .map_err(|e| PublicRuntimeError::Io(format!("temp write failed: {e}")))?;
    f.sync_all()
        .map_err(|e| PublicRuntimeError::Io(format!("temp fsync failed: {e}")))?;
    drop(f);
    fs::rename(&tmp, &checked)
        .map_err(|e| PublicRuntimeError::Io(format!("atomic rename failed: {e}")))?;
    guard.disarm();
    Ok(())
}

pub fn decode_hex(hex: &str) -> Result<Vec<u8>, PublicRuntimeError> {
    let trimmed = hex.trim();
    if !trimmed.len().is_multiple_of(2) {
        return Err(PublicRuntimeError::InvalidPack(
            "odd-length hex string".to_string(),
        ));
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])?;
        let lo = hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Result<u8, PublicRuntimeError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(PublicRuntimeError::InvalidPack(
            "invalid hex character".to_string(),
        )),
    }
}

pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 32];
    for (idx, word) in h.iter().enumerate() {
        out[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    encode_hex(&sha256_bytes(data))
}

pub fn sha512_bytes(data: &[u8]) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22,
        0x7137449123ef65cd,
        0xb5c0fbcfec4d3b2f,
        0xe9b5dba58189dbbc,
        0x3956c25bf348b538,
        0x59f111f1b605d019,
        0x923f82a4af194f9b,
        0xab1c5ed5da6d8118,
        0xd807aa98a3030242,
        0x12835b0145706fbe,
        0x243185be4ee4b28c,
        0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f,
        0x80deb1fe3b1696b1,
        0x9bdc06a725c71235,
        0xc19bf174cf692694,
        0xe49b69c19ef14ad2,
        0xefbe4786384f25e3,
        0x0fc19dc68b8cd5b5,
        0x240ca1cc77ac9c65,
        0x2de92c6f592b0275,
        0x4a7484aa6ea6e483,
        0x5cb0a9dcbd41fbd4,
        0x76f988da831153b5,
        0x983e5152ee66dfab,
        0xa831c66d2db43210,
        0xb00327c898fb213f,
        0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2,
        0xd5a79147930aa725,
        0x06ca6351e003826f,
        0x142929670a0e6e70,
        0x27b70a8546d22ffc,
        0x2e1b21385c26c926,
        0x4d2c6dfc5ac42aed,
        0x53380d139d95b3df,
        0x650a73548baf63de,
        0x766a0abb3c77b2a8,
        0x81c2c92e47edaee6,
        0x92722c851482353b,
        0xa2bfe8a14cf10364,
        0xa81a664bbc423001,
        0xc24b8b70d0f89791,
        0xc76c51a30654be30,
        0xd192e819d6ef5218,
        0xd69906245565a910,
        0xf40e35855771202a,
        0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8,
        0x1e376c085141ab53,
        0x2748774cdf8eeb99,
        0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63,
        0x4ed8aa4ae3418acb,
        0x5b9cca4f7763e373,
        0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc,
        0x78a5636f43172f60,
        0x84c87814a1f0ab72,
        0x8cc702081a6439ec,
        0x90befffa23631e28,
        0xa4506cebde82bde9,
        0xbef9a3f7b2c67915,
        0xc67178f2e372532b,
        0xca273eceea26619c,
        0xd186b8c721c0c207,
        0xeada7dd6cde0eb1e,
        0xf57d4f7fee6ed178,
        0x06f067aa72176fba,
        0x0a637dc5a2c898a6,
        0x113f9804bef90dae,
        0x1b710b35131c471b,
        0x28db77f523047d84,
        0x32caab7b40c72493,
        0x3c9ebe0a15c9bebc,
        0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6,
        0x597f299cfc657e2a,
        0x5fcb6fab3ad6faec,
        0x6c44198c4a475817,
    ];
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908,
        0xbb67ae8584caa73b,
        0x3c6ef372fe94f82b,
        0xa54ff53a5f1d36f1,
        0x510e527fade682d1,
        0x9b05688c2b3e6c1f,
        0x1f83d9abfb41bd6b,
        0x5be0cd19137e2179,
    ];
    let bit_len = (data.len() as u128).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 128 != 112 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for block in padded.as_chunks::<128>().0 {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }
    let mut out = [0u8; 64];
    for (idx, word) in h.iter().enumerate() {
        out[idx * 8..idx * 8 + 8].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Int(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    pub fn to_canonical_json(&self) -> String {
        let mut out = String::new();
        self.write_canonical(&mut out);
        out
    }

    fn write_canonical(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(v) => out.push_str(&v.to_string()),
            Self::Float(v) => {
                if !v.is_finite() {
                    out.push_str("null");
                } else if v.fract() == 0.0 && v.abs() < 1e15 {
                    out.push_str(&format!("{v:.1}"));
                } else if v.abs() >= 1e15 || (v.abs() > 0.0 && v.abs() < 1e-4) {
                    out.push_str(&format!("{v:e}"));
                } else {
                    out.push_str(&v.to_string());
                }
            }
            Self::Str(s) => write_escaped_json_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_canonical(out);
                }
                out.push(']');
            }
            Self::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_json_str(k, out);
                    out.push(':');
                    v.write_canonical(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn strict_json_parse(raw: &str) -> Result<JsonValue, PublicRuntimeError> {
    if raw.len() > MAX_JSON_BYTES {
        return Err(PublicRuntimeError::InvalidPack(
            "json input too large".to_string(),
        ));
    }
    let mut parser = JsonParser {
        bytes: raw.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(PublicRuntimeError::InvalidPack(
            "trailing bytes after json value".to_string(),
        ));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, PublicRuntimeError> {
        if depth > 64 {
            return Err(PublicRuntimeError::InvalidPack(
                "json nesting too deep".to_string(),
            ));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(PublicRuntimeError::InvalidPack(
                "unexpected json token".to_string(),
            )),
        }
    }

    fn parse_literal(
        &mut self,
        lit: &[u8],
        val: JsonValue,
    ) -> Result<JsonValue, PublicRuntimeError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(PublicRuntimeError::InvalidPack(
                "invalid json literal".to_string(),
            ))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, PublicRuntimeError> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(PublicRuntimeError::InvalidPack(
                    "expected json object key".to_string(),
                ));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(PublicRuntimeError::InvalidPack(
                    "expected ':' after key".to_string(),
                ));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(PublicRuntimeError::InvalidPack(
                    "duplicate json object key rejected".to_string(),
                ));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(PublicRuntimeError::InvalidPack(
                        "expected ',' or '}' in json object".to_string(),
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, PublicRuntimeError> {
        self.pos += 1;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => {
                    return Err(PublicRuntimeError::InvalidPack(
                        "expected ',' or ']' in json array".to_string(),
                    ));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, PublicRuntimeError> {
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or_else(|| {
                    PublicRuntimeError::InvalidPack("unterminated json escape".to_string())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let cp = self.parse_hex_u16()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(PublicRuntimeError::InvalidPack(
                                    "lone high surrogate in json".to_string(),
                                ));
                            }
                            self.pos += 2;
                            let lo = self.parse_hex_u16()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(PublicRuntimeError::InvalidPack(
                                    "invalid low surrogate in json".to_string(),
                                ));
                            }
                            let combined =
                                0x10000 + (((cp as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            let ch = char::from_u32(combined).ok_or_else(|| {
                                PublicRuntimeError::InvalidPack(
                                    "invalid unicode scalar".to_string(),
                                )
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(cp as u32).ok_or_else(|| {
                                PublicRuntimeError::InvalidPack(
                                    "invalid unicode scalar".to_string(),
                                )
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(PublicRuntimeError::InvalidPack(
                            "unsupported json escape".to_string(),
                        ));
                    }
                }
                continue;
            }
            if b < 0x20 {
                return Err(PublicRuntimeError::InvalidPack(
                    "unescaped control byte in json string".to_string(),
                ));
            }
            let s = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| {
                PublicRuntimeError::InvalidPack("invalid utf-8 in json string".to_string())
            })?;
            let ch = s.chars().next().ok_or_else(|| {
                PublicRuntimeError::InvalidPack("unexpected end of json string".to_string())
            })?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(PublicRuntimeError::InvalidPack(
            "unterminated json string".to_string(),
        ))
    }

    fn parse_hex_u16(&mut self) -> Result<u16, PublicRuntimeError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(PublicRuntimeError::InvalidPack(
                "truncated unicode escape".to_string(),
            ));
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            val = (val << 4) | (hex_nibble(b)? as u16);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, PublicRuntimeError> {
        let start = self.pos;
        let mut is_float = false;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        if self.peek() == Some(b'0') {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(PublicRuntimeError::InvalidPack(
                    "leading zero in json number".to_string(),
                ));
            }
        } else if matches!(self.peek(), Some(b'1'..=b'9')) {
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        } else {
            return Err(PublicRuntimeError::InvalidPack(
                "invalid json number".to_string(),
            ));
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(PublicRuntimeError::InvalidPack(
                    "missing fractional digits in json number".to_string(),
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(PublicRuntimeError::InvalidPack(
                    "missing exponent digits in json number".to_string(),
                ));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            PublicRuntimeError::InvalidPack("invalid utf-8 in json number".to_string())
        })?;
        if is_float {
            let v: f64 = slice.parse().map_err(|_| {
                PublicRuntimeError::InvalidPack("invalid float literal".to_string())
            })?;
            if !v.is_finite() {
                return Err(PublicRuntimeError::InvalidPack(
                    "non-finite float rejected".to_string(),
                ));
            }
            Ok(JsonValue::Float(v))
        } else {
            let v: i64 = slice.parse().map_err(|_| {
                PublicRuntimeError::InvalidPack("integer overflow in json".to_string())
            })?;
            Ok(JsonValue::Int(v))
        }
    }
}
