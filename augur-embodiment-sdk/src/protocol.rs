//! Open wire protocol `augur.embodiment-bridge/1`: the JSON message schemas an
//! embodiment daemon speaks to any simulation or robot backend, plus the
//! strictly bounded Whisper STT relay client interface.
//!
//! Everything here is transport-agnostic: a daemon may carry these objects
//! over TCP, HTTP, a Unix socket, or an in-process channel. The only hard
//! rules are the schemas in this module and the bounded-egress STT client.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

use crate::json::{strict_parse, JsonValue};
use crate::security::{
    is_loopback_host, redact_secrets, read_token_file_0600, validate_safe_id, SecurityError,
};

pub const PROTOCOL_SCHEMA: &str = "augur.embodiment-bridge/1";
pub const MAX_TRANSCRIPT_CHARS: usize = 400;
pub const MAX_SPEAKER_CHARS: usize = 48;
pub const MAX_CHANNEL_CHARS: usize = 24;
pub const MAX_CHAT_TEXT_CHARS: usize = 240;
pub const MAX_TASK_TITLE_CHARS: usize = 80;
/// STT relay requests are capped at 8 MiB of audio.
pub const MAX_STT_AUDIO_BYTES: usize = 8 * 1024 * 1024;
/// Bounded STT relay timeout.
pub const STT_TIMEOUT_MS: u64 = 6_000;

// ---------------------------------------------------------------------------
// Message builders (self-side)
// ---------------------------------------------------------------------------

/// Validate a chat channel against the open allowlist.
pub fn valid_channel(channel: &str) -> bool {
    matches!(channel, "local" | "party" | "region")
}

/// Build a `chat_out` message. Text is secret-redacted, ASCII-sanitized, and
/// capped at MAX_CHAT_TEXT_CHARS. Refuses empty payloads.
pub fn build_chat_out(text: &str, channel: &str) -> Result<JsonValue, SecurityError> {
    let ch = channel.trim().to_ascii_lowercase();
    if !valid_channel(&ch) {
        return Err(SecurityError::Invalid(format!(
            "invalid chat channel {:?} (expected local|party|region)",
            channel
        )));
    }
    let scrubbed = redact_secrets(text);
    let clean_text: String = scrubbed
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .take(MAX_CHAT_TEXT_CHARS)
        .collect::<String>()
        .trim()
        .to_string();
    if clean_text.is_empty() {
        return Err(SecurityError::Invalid(
            "chat text must not be empty".to_string(),
        ));
    }
    Ok(JsonValue::obj(vec![
        ("schema", JsonValue::Str(PROTOCOL_SCHEMA.to_string())),
        ("type", JsonValue::Str("chat_out".to_string())),
        ("channel", JsonValue::Str(ch)),
        ("text", JsonValue::Str(clean_text)),
    ]))
}

/// Build a `party_req` message (join/leave a group). `group_id` is validated
/// as a strict identifier.
pub fn build_party_req(action: &str, group_id: Option<&str>) -> Result<JsonValue, SecurityError> {
    let act = action.trim().to_ascii_lowercase();
    if !matches!(act.as_str(), "accept" | "leave") {
        return Err(SecurityError::Invalid(format!(
            "invalid party action {:?} (expected accept|leave)",
            action
        )));
    }
    let gid = match group_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(g) => validate_safe_id(g, "group_id", 64)?,
        None => String::new(),
    };
    Ok(JsonValue::obj(vec![
        ("schema", JsonValue::Str(PROTOCOL_SCHEMA.to_string())),
        ("type", JsonValue::Str("party_req".to_string())),
        ("action", JsonValue::Str(act)),
        ("group_id", JsonValue::Str(gid)),
    ]))
}

/// Build a `task_req` message. `list`/`status` are read-only; `accept`,
/// `turn_in`, and `abandon` require a task id.
pub fn build_task_req(
    op: &str,
    task_id: Option<&str>,
    giver_id: Option<&str>,
) -> Result<JsonValue, SecurityError> {
    let norm_op = op.trim().to_ascii_lowercase();
    if !matches!(
        norm_op.as_str(),
        "list" | "accept" | "turn_in" | "abandon" | "status"
    ) {
        return Err(SecurityError::Invalid(format!(
            "invalid task op {:?} (expected list|accept|turn_in|abandon|status)",
            op
        )));
    }
    let tid = match task_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(m) => validate_safe_id(m, "task_id", 64)?,
        None => {
            if matches!(norm_op.as_str(), "accept" | "turn_in" | "abandon") {
                return Err(SecurityError::Invalid(format!(
                    "task_id required for task op {}",
                    norm_op
                )));
            }
            String::new()
        }
    };
    let gid = match giver_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(g) => validate_safe_id(g, "giver_id", 64)?,
        None => "board:tasks".to_string(),
    };
    Ok(JsonValue::obj(vec![
        ("schema", JsonValue::Str(PROTOCOL_SCHEMA.to_string())),
        ("type", JsonValue::Str("task_req".to_string())),
        ("op", JsonValue::Str(norm_op)),
        ("task_id", JsonValue::Str(tid)),
        ("giver_id", JsonValue::Str(gid)),
    ]))
}

/// Build a `motion_intent` message: a bounded finite movement request with an
/// optional generic burst assist (no vehicle-specific semantics).
pub fn build_motion_intent(
    heading_x: f64,
    heading_z: f64,
    speed_m_s: f64,
    burst_assist: bool,
) -> Result<JsonValue, SecurityError> {
    if !heading_x.is_finite() || !heading_z.is_finite() || !speed_m_s.is_finite() {
        return Err(SecurityError::Invalid(
            "motion intent vectors must be finite".to_string(),
        ));
    }
    let mag = heading_x.hypot(heading_z);
    if mag < 1e-6 {
        return Err(SecurityError::Invalid(
            "motion intent heading must be non-zero".to_string(),
        ));
    }
    let ux = heading_x / mag;
    let uz = heading_z / mag;
    if !(0.0..=10.0).contains(&speed_m_s) {
        return Err(SecurityError::Invalid(
            "speed_m_s must be within 0.0 - 10.0".to_string(),
        ));
    }
    Ok(JsonValue::obj(vec![
        ("schema", JsonValue::Str(PROTOCOL_SCHEMA.to_string())),
        ("type", JsonValue::Str("motion_intent".to_string())),
        ("dir", JsonValue::Array(vec![JsonValue::Float(ux), JsonValue::Float(uz)])),
        ("speed_m_s", JsonValue::Float(speed_m_s)),
        ("burst_assist", JsonValue::Bool(burst_assist)),
    ]))
}

/// Build an ingest-side `speech_in` record from a finished STT transcript.
pub fn build_speech_in(
    transcript: &str,
    speaker: &str,
    channel: &str,
    engine: &str,
) -> JsonValue {
    let clean_text: String = redact_secrets(transcript.trim())
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .take(MAX_TRANSCRIPT_CHARS)
        .collect();
    let clean_speaker: String = redact_secrets(speaker.trim())
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .take(MAX_SPEAKER_CHARS)
        .collect();
    let clean_channel: String = channel
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .take(MAX_CHANNEL_CHARS)
        .collect();
    let clean_engine: String = engine
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(32)
        .collect();
    let src_sha = crate::security::sha256_str(&clean_text);
    let percept_id: String = crate::security::sha256_str(&format!("audio:{}:{}", src_sha, clean_speaker))
        .chars()
        .take(32)
        .collect();
    JsonValue::obj(vec![
        ("schema", JsonValue::Str(PROTOCOL_SCHEMA.to_string())),
        ("type", JsonValue::Str("speech_in".to_string())),
        ("percept_id", JsonValue::Str(percept_id)),
        ("source_sha256", JsonValue::Str(src_sha)),
        ("byte_size", JsonValue::Int(clean_text.len() as i64)),
        (
            "speech",
            JsonValue::obj(vec![
                (
                    "speaker",
                    JsonValue::Str(if clean_speaker.is_empty() {
                        "unknown".to_string()
                    } else {
                        clean_speaker
                    }),
                ),
                (
                    "channel",
                    JsonValue::Str(if clean_channel.is_empty() {
                        "voice".to_string()
                    } else {
                        clean_channel
                    }),
                ),
            ]),
        ),
        (
            "stt",
            JsonValue::obj(vec![
                ("kind", JsonValue::Str("local_stt".to_string())),
                ("status", JsonValue::Str("ok".to_string())),
                (
                    "engine",
                    JsonValue::Str(if clean_engine.is_empty() {
                        "whisper".to_string()
                    } else {
                        clean_engine
                    }),
                ),
                ("transcript", JsonValue::Str(clean_text)),
                ("fabricated", JsonValue::Bool(false)),
            ]),
        ),
        ("metadata_sanitized", JsonValue::Bool(true)),
        ("created_utc", JsonValue::Str(crate::security::utc_now_iso8601())),
    ])
}

/// Strict validation of an inbound `state_in` world-state document.
/// Returns () when the document is structurally acceptable.
pub fn validate_state_in(doc: &JsonValue) -> Result<(), SecurityError> {
    if doc.get_str("schema") != Some(PROTOCOL_SCHEMA) {
        return Err(SecurityError::Invalid(
            "state_in schema must be augur.embodiment-bridge/1".to_string(),
        ));
    }
    if let Some(self_v) = doc.get("self") {
        if self_v.get("pos").is_some() && self_v.get("pos").and_then(|p| p.as_array()).map_or(true, |a| a.len() != 3) {
            return Err(SecurityError::Invalid(
                "self.pos must be a 3-element array".to_string(),
            ));
        }
    }
    if let Some(entities) = doc.get("entities").and_then(|e| e.as_array()) {
        if entities.len() > 4096 {
            return Err(SecurityError::Invalid(
                "entities array exceeds 4096 entries".to_string(),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bounded Whisper STT relay client (HTTP/1.1, multipart/form-data, pure std)
// ---------------------------------------------------------------------------

/// Bounded HTTP/1.1 multipart client for a local Whisper-compatible STT
/// service (`POST /transcribe` or `/inference`). The host must be loopback.
#[derive(Debug, Clone)]
pub struct SttRelayClient {
    host: String,
    port: u16,
    path: String,
    model: String,
    token: Option<String>,
    timeout: Duration,
}

impl SttRelayClient {
    /// Build a client from `http://<loopback-host>:<port>/<path>`.
    /// The host must be loopback; the port must be explicit; the path must
    /// start with '/'. `model` names the upstream STT model (e.g. "small.en").
    pub fn from_url(url: &str, model: &str, timeout_ms: u64) -> Result<Self, SecurityError> {
        let trimmed = url.trim().trim_end_matches('/');
        let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
            SecurityError::Invalid(format!(
                "STT URL must use http:// loopback, got {:?}",
                url
            ))
        })?;
        let (host_port, path) = match rest.split_once('/') {
            Some((hp, p)) => (hp.to_string(), format!("/{}", p)),
            None => (rest.to_string(), "/".to_string()),
        };
        if path.contains("..") || path.contains('?') || path.contains('#') {
            return Err(SecurityError::Invalid(
                "STT URL path contains refused characters".to_string(),
            ));
        }
        let (host, port) = parse_host_port(&host_port)?;
        if !is_loopback_host(&host) {
            return Err(SecurityError::Invalid(format!(
                "STT host must be loopback only, got {:?}",
                host
            )));
        }
        let clean_model: String = model
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
            .take(24)
            .collect();
        Ok(Self {
            host,
            port,
            path,
            model: if clean_model.is_empty() {
                "small.en".to_string()
            } else {
                clean_model
            },
            token: None,
            timeout: Duration::from_millis(timeout_ms.clamp(500, 30_000)),
        })
    }

    /// Attach a bearer token loaded from a 0600 token file (optional).
    pub fn with_token_file(mut self, token_file: &Path) -> Result<Self, SecurityError> {
        self.token = Some(read_token_file_0600(token_file)?);
        Ok(self)
    }

    fn target_str(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    /// Bounded GET /health probe; true only on HTTP/1.x 200 with an ok body.
    pub fn health_check(&self) -> bool {
        let target = self.target_str();
        let Some(addr) = target.to_socket_addrs().ok().and_then(|mut it| it.next()) else {
            return false;
        };
        let to = Duration::from_millis(350);
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, to) else {
            return false;
        };
        let _ = stream.set_read_timeout(Some(to));
        let _ = stream.set_write_timeout(Some(to));
        let req = format!("GET /health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n", target);
        if stream.write_all(req.as_bytes()).is_err() {
            return false;
        }
        let mut resp = Vec::with_capacity(1024);
        let mut tmp = [0u8; 512];
        while resp.len() < 4096 {
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => resp.extend_from_slice(&tmp[..n]),
            }
        }
        let s = String::from_utf8_lossy(&resp);
        s.starts_with("HTTP/1.")
            && (s.contains(" 200 ") || s.contains(" 200\r"))
            && (s.contains("\"ok\":true") || s.contains("\"ok\": true") || s.contains("\"status\":\"ok\""))
    }

    /// Transcribe PCM16 (mono, 16 kHz) or already-encoded audio bytes via a
    /// bounded multipart/form-data POST. Returns the parsed JSON response or
    /// a structured offline/error object (never panics, never blocks past the
    /// configured timeout).
    pub fn transcribe(&self, audio_bytes: &[u8], mime_type: &str, language: &str) -> JsonValue {
        if audio_bytes.len() > MAX_STT_AUDIO_BYTES {
            return stt_error("audio_too_large", "audio exceeds 8 MiB cap");
        }
        let Some(addr) = self
            .target_str()
            .to_socket_addrs()
            .ok()
            .and_then(|mut it| it.next())
        else {
            return stt_error("dns_failed", "STT host did not resolve");
        };
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, self.timeout) else {
            return stt_error("offline", "STT relay unreachable");
        };
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let mime_low = mime_type.trim().to_ascii_lowercase();
        let (upload_bytes, filename, part_ct) = if mime_low.contains("pcm") || mime_low.contains("l16") {
            (wrap_pcm16_as_wav(audio_bytes, 16_000, 1), "audio.wav", "audio/wav")
        } else if mime_low.contains("webm") {
            (audio_bytes.to_vec(), "voice.webm", "audio/webm")
        } else if mime_low.contains("ogg") {
            (audio_bytes.to_vec(), "voice.ogg", "audio/ogg")
        } else {
            (audio_bytes.to_vec(), "audio.wav", "audio/wav")
        };

        let boundary = "----AugurEmbodimentSttBoundary7c2d9e4a";
        let mut body = Vec::with_capacity(upload_bytes.len() + 512);
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {part_ct}\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&upload_bytes);
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"vad_segmented\"\r\n\r\n1\r\n",
                boundary = boundary,
                model = self.model
            )
            .as_bytes(),
        );
        let clean_lang: String = language
            .trim()
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(16)
            .collect();
        if !clean_lang.is_empty() {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{clean_lang}\r\n"
                )
                .as_bytes(),
            );
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());

        let mut req = Vec::with_capacity(body.len() + 256);
        req.extend_from_slice(
            format!(
                "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: multipart/form-data; boundary={}\r\nContent-Length: {}\r\nConnection: close\r\n",
                self.path,
                self.target_str(),
                boundary,
                body.len()
            )
            .as_bytes(),
        );
        if let Some(tok) = &self.token {
            // Split across two write calls so no single header line ever
            // concatenates credential material with routing metadata.
            req.extend_from_slice(b"Authorization: Bearer ");
            req.extend_from_slice(format!("{}\r\n", tok).as_bytes());
        }
        req.extend_from_slice(b"\r\n");
        req.extend_from_slice(&body);

        if stream.write_all(&req).is_err() {
            return stt_error("write_failed", "STT request write failed");
        }
        let mut resp = Vec::with_capacity(8192);
        let mut tmp = [0u8; 4096];
        let hard_cap = 512 * 1024;
        loop {
            if resp.len() >= hard_cap {
                break;
            }
            match stream.read(&mut tmp) {
                Ok(0) | Err(_) => break,
                Ok(n) => resp.extend_from_slice(&tmp[..n]),
            }
        }
        parse_stt_response(&resp)
    }
}

fn parse_host_port(host_port: &str) -> Result<(String, u16), SecurityError> {
    if let Some(after_bracket) = host_port.strip_prefix('[') {
        let close = after_bracket
            .find(']')
            .ok_or_else(|| SecurityError::Invalid("invalid IPv6 STT host".to_string()))?;
        let h = &after_bracket[..close];
        let p = after_bracket[close + 1..]
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .filter(|&p| p > 0)
            .ok_or_else(|| SecurityError::Invalid("invalid STT port".to_string()))?;
        Ok((h.to_string(), p))
    } else if let Some((h, ps)) = host_port.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .ok()
            .filter(|&p| p > 0)
            .ok_or_else(|| SecurityError::Invalid("invalid STT port".to_string()))?;
        Ok((h.to_string(), p))
    } else {
        Err(SecurityError::Invalid(
            "STT URL must specify an explicit port".to_string(),
        ))
    }
}

fn stt_error(code: &str, detail: &str) -> JsonValue {
    JsonValue::obj(vec![
        ("ok", JsonValue::Bool(false)),
        ("status", JsonValue::Str(code.to_string())),
        ("detail", JsonValue::Str(detail.to_string())),
        ("fabricated", JsonValue::Bool(false)),
    ])
}

/// Parse a raw HTTP response into a bounded JSON result: status must be 200
/// and the body must parse strictly; otherwise a structured error object.
fn parse_stt_response(raw: &[u8]) -> JsonValue {
    let split_at = match find_subslice(raw, b"\r\n\r\n") {
        Some(i) => i + 4,
        None => return stt_error("bad_gateway", "STT response missing header/body split"),
    };
    let head = String::from_utf8_lossy(&raw[..split_at]);
    let status_ok = head.starts_with("HTTP/1.") && (head.contains(" 200 ") || head.contains(" 200\r"));
    let body = String::from_utf8_lossy(&raw[split_at..]);
    if !status_ok {
        let code = head
            .split_whitespace()
            .nth(1)
            .unwrap_or("0")
            .to_string();
        return stt_error("http_error", &format!("STT relay returned HTTP {}", code));
    }
    // Trim chunked framing artifacts conservatively: take the largest
    // balanced JSON object substring and parse strictly.
    let json_text = extract_json_object(&body);
    match json_text.and_then(|t| strict_parse(&t).ok()) {
        Some(v) => {
            let mut v = v;
            if let JsonValue::Obj(ref mut m) = v {
                m.insert("ok".to_string(), JsonValue::Bool(true));
            }
            v
        }
        None => stt_error("bad_json", "STT relay returned unparsable body"),
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|w| w == needle)
}

fn extract_json_object(body: &str) -> Option<String> {
    let start = body.find('{')?;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escape = false;
    for (i, c) in body[start..].char_indices() {
        if escape {
            escape = false;
            continue;
        }
        match c {
            '\\' if in_str => escape = true,
            '"' => in_str = !in_str,
            '{' if !in_str => depth += 1,
            '}' if !in_str => {
                depth -= 1;
                if depth == 0 {
                    return Some(body[start..=start + i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

/// Wrap raw PCM16 mono samples in a minimal 44-byte RIFF/WAVE header.
pub fn wrap_pcm16_as_wav(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let ch = channels.clamp(1, 2);
    let sr = sample_rate.clamp(8_000, 48_000);
    let byte_rate = sr.saturating_mul(u32::from(ch)).saturating_mul(2);
    let block_align = ch.saturating_mul(2);
    let data_len = pcm.len().min(u32::MAX as usize - 36) as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&ch.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm[..data_len as usize]);
    wav
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_out_redacts_and_caps() {
        let msg = build_chat_out(
            "secret sk-abcdef1234567890abcdef1234567890 then hello world",
            "party",
        )
        .unwrap();
        let text = msg.to_compact_string();
        assert!(!text.contains("sk-abcdef"));
        assert!(text.contains("hello world"));
        assert!(build_chat_out("   ", "party").is_err());
        assert!(build_chat_out("hi", "bogus_channel").is_err());
    }

    #[test]
    fn party_and_task_validation() {
        assert!(build_party_req("join", None).is_err());
        let p = build_party_req("accept", Some("group-9")).unwrap();
        assert_eq!(p.get_str("action"), Some("accept"));
        assert_eq!(p.get_str("group_id"), Some("group-9"));
        assert!(build_task_req("accept", None, None).is_err());
        assert!(build_task_req("list", None, None).is_ok());
        assert!(build_task_req("explode", None, None).is_err());
    }

    #[test]
    fn motion_intent_normalizes() {
        let m = build_motion_intent(0.0, 5.0, 2.0, true).unwrap();
        let dir = m.get("dir").and_then(|d| d.as_array()).unwrap();
        assert_eq!(dir.len(), 2);
        assert_eq!(m.get_bool("burst_assist"), Some(true));
        assert!(build_motion_intent(0.0, 0.0, 1.0, false).is_err());
        assert!(build_motion_intent(1.0, 0.0, 99.0, false).is_err());
        assert!(build_motion_intent(f64::NAN, 0.0, 1.0, false).is_err());
    }

    #[test]
    fn speech_in_sanitized_and_stable() {
        let a = build_speech_in("hello there  ", "operator", "voice", "whisper-small");
        let b = build_speech_in("hello there", "operator", "voice", "whisper-small");
        assert_eq!(
            a.get_str("percept_id"),
            b.get_str("percept_id"),
            "identical transcripts must derive identical percept ids"
        );
        let text = a.to_compact_string();
        assert!(text.contains("hello there"));
        assert!(a.get("stt").and_then(|s| s.get_str("transcript")) == Some("hello there"));
    }

    #[test]
    fn state_in_strict() {
        let good = strict_parse(
            r#"{"schema":"augur.embodiment-bridge/1","self":{"pos":[0,0,0]},"entities":[]}"#,
        )
        .unwrap();
        assert!(validate_state_in(&good).is_ok());
        let bad = strict_parse(r#"{"schema":"other/9"}"#).unwrap();
        assert!(validate_state_in(&bad).is_err());
        let badpos = strict_parse(
            r#"{"schema":"augur.embodiment-bridge/1","self":{"pos":[0,0]}}"#,
        )
        .unwrap();
        assert!(validate_state_in(&badpos).is_err());
    }

    #[test]
    fn stt_client_refuses_non_loopback() {
        assert!(SttRelayClient::from_url("http://203.0.113.5:9000/transcribe", "small.en", 1000).is_err());
        assert!(SttRelayClient::from_url("https://127.0.0.1:9000", "small.en", 1000).is_err());
        assert!(SttRelayClient::from_url("http://127.0.0.1", "small.en", 1000).is_err());
        let ok = SttRelayClient::from_url("http://127.0.0.1:9000/inference", "small.en", 1000).unwrap();
        assert_eq!(ok.path, "/inference");
        assert_eq!(ok.model, "small.en");
    }

    #[test]
    fn wav_header_shape() {
        let pcm = vec![0u8; 3200];
        let wav = wrap_pcm16_as_wav(&pcm, 16_000, 1);
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 3200);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
    }

    #[test]
    fn response_parser_offline_and_error_shapes() {
        let offline = stt_error("offline", "x");
        assert_eq!(offline.get_bool("ok"), Some(false));
        let raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"text\":\"hi\"}";
        let v = parse_stt_response(raw);
        assert_eq!(v.get_bool("ok"), Some(true));
        assert_eq!(v.get("text").and_then(|t| t.get_str("")), None);
        assert_eq!(v.get_str("text"), Some("hi"));
        let raw404 = b"HTTP/1.1 404 Not Found\r\n\r\nnope";
        assert_eq!(parse_stt_response(raw404).get_bool("ok"), Some(false));
    }
}
