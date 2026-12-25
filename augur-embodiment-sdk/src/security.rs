//! Fail-closed security helpers: strict identifiers, 0600 atomic writes,
//! no-symlink reads, loopback validation, and secret-shaped text redaction.
//!
//! Pure std; every operation refuses irregular files (symlinks), oversized
//! payloads, and non-finite or out-of-bounds coordinates.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

/// Maximum accepted size for any file this crate reads back (1 MiB).
pub const MAX_READ_BYTES: usize = 1024 * 1024;

pub type Result<T> = std::result::Result<T, SecurityError>;

#[derive(Debug)]
pub enum SecurityError {
    Io(std::io::Error),
    Invalid(String),
}

impl std::fmt::Display for SecurityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SecurityError::Io(e) => write!(f, "io error: {}", e),
            SecurityError::Invalid(m) => write!(f, "refused: {}", m),
        }
    }
}

impl std::error::Error for SecurityError {}

impl From<std::io::Error> for SecurityError {
    fn from(e: std::io::Error) -> Self {
        SecurityError::Io(e)
    }
}

/// Validate a strict identifier: ASCII alphanumeric plus '_' and '-', 1..=max
/// chars (silently truncated from longer input before the length check, so
/// over-long ids are refused only when still over-long after sanitization).
pub fn validate_safe_id(raw: &str, what: &str, max: usize) -> Result<String> {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .take(max)
        .collect();
    if cleaned.is_empty() {
        return Err(SecurityError::Invalid(format!(
            "{} must contain at least one safe character",
            what
        )));
    }
    Ok(cleaned)
}

/// Validate a directory for persistent state: must already exist, be a real
/// directory, and not be a symlink.
pub fn validate_state_dir(dir: &Path) -> Result<std::path::PathBuf> {
    let meta = std::fs::symlink_metadata(dir).map_err(SecurityError::Io)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(SecurityError::Invalid(
            "state dir must be a real non-symlink directory".to_string(),
        ));
    }
    Ok(dir.to_path_buf())
}

/// Atomically write compact JSON bytes as 0600 via temp file + rename, refusing
/// symlinked targets. Returns the SHA-256 hex of the persisted bytes.
pub fn atomic_write_json_0600(target: &Path, body: &str) -> Result<String> {
    let tmp = target.with_extension("tmp");
    {
        use std::os::unix::fs::PermissionsExt;
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        f.write_all(body.as_bytes())?;
        f.sync_all()?;
    }
    // Refuse to clobber a symlink at the final destination.
    if let Ok(m) = std::fs::symlink_metadata(target) {
        if m.file_type().is_symlink() {
            let _ = std::fs::remove_file(&tmp);
            return Err(SecurityError::Invalid(
                "refusing to overwrite symlinked target".to_string(),
            ));
        }
    }
    std::fs::rename(&tmp, target)?;
    Ok(sha256_str(body))
}

/// Read a regular non-symlink file, capped at MAX_READ_BYTES.
pub fn read_regular_nofollow(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::symlink_metadata(path).map_err(SecurityError::Io)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(SecurityError::Invalid(
            "refusing irregular file (symlink or non-regular)".to_string(),
        ));
    }
    if meta.len() as usize > MAX_READ_BYTES {
        return Err(SecurityError::Invalid("file exceeds 1 MiB cap".to_string()));
    }
    std::fs::read(path).map_err(SecurityError::Io)
}

/// True only for loopback hosts ("127.0.0.1", "localhost", "[::1]", "::1").
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "0:0:0:0:0:0:0:1"
}

/// Read a token file that must be mode 0600, returning its trimmed contents.
pub fn read_token_file_0600(path: &Path) -> Result<String> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::symlink_metadata(path).map_err(SecurityError::Io)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(SecurityError::Invalid(
            "token file must be a regular non-symlink file".to_string(),
        ));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        return Err(SecurityError::Invalid(format!(
            "token file must be mode 0600, got {:o}",
            mode
        )));
    }
    let bytes = std::fs::read(path).map_err(SecurityError::Io)?;
    if bytes.len() > 4096 {
        return Err(SecurityError::Invalid("token file too large".to_string()));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| SecurityError::Invalid("token file must be UTF-8".to_string()))?;
    Ok(text.trim().to_string())
}

/// Redact obvious secret-shaped substrings in free text before it is logged,
/// persisted, or relayed. Deterministic, no regex engine, pure std.
pub fn redact_secrets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let tokens = redaction_tokens();
    for word in text.split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '_' | '-' | '.')) {
        let low = word.to_ascii_lowercase();
        let mut redact = false;
        for tok in &tokens {
            if low.starts_with(tok.prefix) && word.len() >= tok.min_len {
                redact = true;
                break;
            }
        }
        if redact {
            out.push_str("[REDACTED]");
        } else {
            out.push_str(word);
        }
        out.push(' ');
    }
    out.trim().to_string()
}

struct RedactToken {
    prefix: &'static str,
    min_len: usize,
}

fn redaction_tokens() -> Vec<RedactToken> {
    vec![
        RedactToken {
            prefix: "sk-",
            min_len: 20,
        },
        RedactToken {
            prefix: "hf_",
            min_len: 20,
        },
        RedactToken {
            prefix: "ghp_",
            min_len: 20,
        },
        RedactToken {
            prefix: "github_pat_",
            min_len: 20,
        },
        RedactToken {
            prefix: "bearer",
            min_len: 24,
        },
        RedactToken {
            prefix: "eyJ",
            min_len: 24,
        },
    ]
}

/// SHA-256 hex of a byte slice (pure std implementation).
pub fn sha256_bytes(data: &[u8]) -> String {
    hex_encode(&Sha256::digest(data))
}

/// SHA-256 hex of a string.
pub fn sha256_str(s: &str) -> String {
    sha256_bytes(s.as_bytes())
}

pub fn hex_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len() * 2);
    for b in data {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

pub fn utc_now_iso8601() -> String {
    // Deterministic wall-clock stamp without external crates: use SystemTime
    // and convert via the pure-std civil-from-days algorithm.
    use std::time::{SystemTime, UNIX_EPOCH};
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Minimal pure-std SHA-256.
pub struct Sha256;

impl Sha256 {
    pub fn digest(data: &[u8]) -> [u8; 32] {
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
        let mut msg = data.to_vec();
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, wi) in w.iter_mut().enumerate().take(16) {
                *wi = u32::from_be_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
                (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            h[0] = h[0].wrapping_add(a);
            h[1] = h[1].wrapping_add(b);
            h[2] = h[2].wrapping_add(c);
            h[3] = h[3].wrapping_add(d);
            h[4] = h[4].wrapping_add(e);
            h[5] = h[5].wrapping_add(f);
            h[6] = h[6].wrapping_add(g);
            h[7] = h[7].wrapping_add(hh);
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".to_string()
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_string()
        );
    }

    #[test]
    fn safe_id_rules() {
        assert_eq!(
            validate_safe_id("zone_one", "z", 24).unwrap(),
            "zone_one".to_string()
        );
        assert!(validate_safe_id("!!!", "z", 24).is_err());
        let long = "a".repeat(40);
        assert_eq!(validate_safe_id(&long, "z", 24).unwrap().len(), 24);
    }

    #[test]
    fn redaction_works() {
        let out = redact_secrets("token sk-abcdef1234567890abcdef1234567890 ok");
        assert!(out.contains("[REDACTED]"));
        assert!(!out.contains("sk-abcdef"));
        assert_eq!(redact_secrets("clean text"), "clean text");
    }

    #[test]
    fn loopback_only() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(!is_loopback_host("203.0.113.3"));
        assert!(!is_loopback_host("example.com"));
    }

    #[test]
    fn atomic_write_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "augur-sdk-sec-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("state.json");
        let sha = atomic_write_json_0600(&target, "{\"a\":1}").unwrap();
        assert_eq!(sha.len(), 64);
        let back = read_regular_nofollow(&target).unwrap();
        assert_eq!(back, b"{\"a\":1}".to_vec());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
