// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Augmentation AI

//! Generic, hardware-agnostic HMAC Mesh Capability Registry & Telemetry Validator.
//! Enforces SSRF host restrictions, pinned peer validation, constant-time HMAC-SHA256
//! (`X-Augur-Signature-256`) verification, and bounded telemetry checks.

use crate::crypto::{hmac_sha256_hex, verify_hmac_hex};
use std::collections::BTreeMap;
use std::net::Ipv4Addr;

pub const SCHEMA_CAPABILITY_CARD: &str = "augur.mesh-capability-card/1";
pub const HEADER_SIGNATURE_256: &str = "X-Augur-Signature-256";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRole {
    Coordinator,
    Contributor,
    EdgeNpu,
    VisualRender,
}

impl MeshRole {
    pub fn as_str(self) -> &'static str {
        match self {
            MeshRole::Coordinator => "coordinator",
            MeshRole::Contributor => "contributor",
            MeshRole::EdgeNpu => "edge_npu",
            MeshRole::VisualRender => "visual_render",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityCard {
    pub node_id: String,
    pub role: MeshRole,
    pub endpoint_url: String,
    pub max_qps: u32,
    pub capabilities: Vec<String>,
    pub offload_allowed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PerfTelemetry {
    pub fps: f64,
    pub gpu_frame_ms: f64,
    pub dispatch_latency_ms: f64,
}

fn is_rfc5737_doc_ipv4(ip: Ipv4Addr) -> bool {
    let oct = ip.octets();
    (oct[0] == 192 && oct[1] == 0 && oct[2] == 2)
        || (oct[0] == 198 && oct[1] == 51 && oct[2] == 100)
        || (oct[0] == 203 && oct[1] == 0 && oct[2] == 113)
}

pub fn validate_endpoint_ssrf_safe(raw_url: &str, allow_http_doc_range: bool) -> Result<String, &'static str> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed.bytes().any(|b| b < 32 || b == 127 || b.is_ascii_whitespace())
        || trimmed.contains('@')
    {
        return Err("invalid control character, whitespace, or userinfo in endpoint URL");
    }
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else {
        return Err("endpoint scheme must be http:// or https://");
    };
    let host_port = rest.split('/').next().unwrap_or("");
    if host_port.is_empty() {
        return Err("missing endpoint host");
    }
    let host = host_port.rsplit_once(':').map_or(host_port, |(h, _)| h);
    if host == "localhost" {
        return Ok(trimmed.to_string());
    }
    if let Ok(ip) = host.parse::<Ipv4Addr>() {
        if ip.is_loopback() {
            return Ok(trimmed.to_string());
        }
        if allow_http_doc_range && is_rfc5737_doc_range_ok(ip, scheme) {
            return Ok(trimmed.to_string());
        }
        return Err("refusing non-loopback / private IPv4 offload target");
    }
    if scheme != "https" || !host.contains('.') {
        return Err("public hostnames must use https:// and include a valid domain");
    }
    Ok(trimmed.to_string())
}

#[inline]
fn is_rfc5737_doc_range_ok(ip: Ipv4Addr, _scheme: &str) -> bool {
    is_rfc5737_doc_ipv4(ip)
}

#[derive(Debug, Default)]
pub struct MeshRegistry {
    cards: BTreeMap<String, CapabilityCard>,
}

impl MeshRegistry {
    pub fn register_edge_node(
        &mut self,
        node_id: &str,
        role: MeshRole,
        endpoint_url: &str,
        pinned_host: Option<&str>,
        max_qps: u32,
        capabilities: &[&str],
    ) -> Result<CapabilityCard, &'static str> {
        let clean_id = node_id.trim();
        if clean_id.is_empty()
            || clean_id.len() > 64
            || !clean_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err("invalid mesh node_id");
        }
        if max_qps == 0 || max_qps > 10_000 {
            return Err("max_qps out of range (1..=10000)");
        }
        let validated = validate_endpoint_ssrf_safe(endpoint_url, pinned_host.is_some())?;
        if let Some(pin) = pinned_host {
            let host_port = validated
                .strip_prefix("http://")
                .or_else(|| validated.strip_prefix("https://"))
                .unwrap_or(&validated)
                .split('/')
                .next()
                .unwrap_or("");
            let host = host_port.rsplit_once(':').map_or(host_port, |(h, _)| h);
            if host != pin {
                return Err("endpoint host does not match pinned mesh peer host");
            }
        }
        let card = CapabilityCard {
            node_id: clean_id.to_string(),
            role,
            endpoint_url: validated,
            max_qps,
            capabilities: capabilities.iter().map(|s| (*s).to_string()).collect(),
            offload_allowed: true,
        };
        self.cards.insert(card.node_id.clone(), card.clone());
        Ok(card)
    }

    pub fn get(&self, node_id: &str) -> Option<&CapabilityCard> {
        self.cards.get(node_id)
    }

    pub fn len(&self) -> usize {
        self.cards.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cards.is_empty()
    }
}

pub fn sign_request_header(key: &[u8], body: &[u8]) -> Result<String, &'static str> {
    if !(16..=256).contains(&key.len()) {
        return Err("HMAC key length must be 16..=256 bytes");
    }
    Ok(hmac_sha256_hex(key, body))
}

pub fn verify_request_header(key: &[u8], body: &[u8], sig_hex: &str) -> Result<bool, &'static str> {
    if !(16..=256).contains(&key.len()) {
        return Err("HMAC key length must be 16..=256 bytes");
    }
    Ok(verify_hmac_hex(key, body, sig_hex))
}

pub fn validate_perf_telemetry(
    fps: f64,
    gpu_frame_ms: f64,
    dispatch_latency_ms: f64,
) -> Result<PerfTelemetry, &'static str> {
    if !fps.is_finite()
        || !gpu_frame_ms.is_finite()
        || !dispatch_latency_ms.is_finite()
        || !(0.0..=240.0).contains(&fps)
        || !(0.0..=5000.0).contains(&gpu_frame_ms)
        || !(0.0..=5000.0).contains(&dispatch_latency_ms)
    {
        return Err("perf telemetry metrics out of bounds");
    }
    Ok(PerfTelemetry {
        fps,
        gpu_frame_ms,
        dispatch_latency_ms,
    })
}
