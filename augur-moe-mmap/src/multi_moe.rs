// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Multi-MoE HotExpertRegistry and Remote Mesh Expert Routing Hook:
//! - Hot-mount and hot-unmount multiple HMAC-SHA256-signed, SHA-256-verified MoE GGUF banks
//!   (Gemma-4-26B-A4B, Mixtral, OLMoE, custom specialist LoRA-MoE packs) at runtime with zero restart.
//! - Uses bounded 1 MiB streaming SHA-256 verification and model architecture parity validation on mount.
//! - Strictly enforces global device RAM ceilings (pinned spine + streamed expert cache) across ALL
//!   concurrently mounted MoE banks via global LRU MADV_DONTNEED eviction while protecting active steps.
//! - Clean fail-closed RemoteMeshExpertClient trait with VPQN CGNAT (IPv4/10) + loopback endpoint
//!   allowlist, bounded max_rtt_ms enforcement, and (layer, expert_id, input_sha256) HMAC binding.

use crate::frustum::{
    compute_top_k_routes, deterministic_fallback_router, ExpertRoute, MoeExpertFrustumStreamer,
    MoeStepOutcome,
};
use crate::gguf::{eval_tensor_matvec, GgmlType, GgufModelFile};
use crate::lora_kv::LoraOverlaySet;
use crate::posix_mmap::sha256_file_streaming;
use crate::{
    check_finite_f32, constant_time_eq, hmac_sha256_hex, sha256_hex, DeviceRamProfile,
    MoeMmapError, Result, RECALL_K,
};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MoeModelFamily {
    Gemma4_26bA4b,
    Mixtral,
    OLMoE,
    CustomSpecialistLoraMoe,
}

impl MoeModelFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            MoeModelFamily::Gemma4_26bA4b => "gemma4_26b_a4b",
            MoeModelFamily::Mixtral => "mixtral",
            MoeModelFamily::OLMoE => "olmoe",
            MoeModelFamily::CustomSpecialistLoraMoe => "custom_specialist_lora_moe",
        }
    }

    pub fn matches_gguf_arch(&self, raw_arch: &str) -> bool {
        let low = raw_arch.trim().to_ascii_lowercase();
        match self {
            MoeModelFamily::Gemma4_26bA4b => low.starts_with("gemma"),
            MoeModelFamily::Mixtral => low.contains("mixtral") || low == "llama",
            MoeModelFamily::OLMoE => low.contains("olmoe"),
            MoeModelFamily::CustomSpecialistLoraMoe => !low.is_empty(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PeerNodeKind {
    Pixel7,
    S25Ultra,
    ServerHost,
    WorkstationHost,
}

impl PeerNodeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            PeerNodeKind::Pixel7 => "pixel7",
            PeerNodeKind::S25Ultra => "s25_ultra",
            PeerNodeKind::ServerHost => "server_host",
            PeerNodeKind::WorkstationHost => "workstation_host",
        }
    }
}

pub fn check_safe_identifier(raw: &str, label: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        || trimmed.contains("..")
    {
        return Err(MoeMmapError::security(
            "invalid_identifier",
            format!("Invalid safe identifier for {label}: {raw:?}"),
        ));
    }
    Ok(trimmed.to_string())
}

pub fn check_hex64_str(raw: &str, label: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64
        || !trimmed
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(MoeMmapError::security(
            "invalid_sha256_hex",
            format!("{label} must be 64 lowercase hex chars"),
        ));
    }
    Ok(trimmed.to_string())
}

/// Strict fail-closed allowlist for remote mesh endpoints: ONLY VPQN CGNAT (IPv4/10)
/// or explicit loopback (`IPv4/8`, `[loopback]`) `<ip>:<port>` endpoints with port >= 1.
pub fn validate_mesh_addr(raw: &str) -> Result<()> {
    let s = raw.trim();
    if s.is_empty()
        || s != raw
        || s.contains("://")
        || s.contains('/')
        || s.contains("..")
        || s.bytes()
            .any(|b| b < 32 || b == 127 || b.is_ascii_whitespace())
    {
        return Err(MoeMmapError::security(
            "untrusted_mesh_addr",
            format!("Malformed or unsafe mesh address: {raw:?}"),
        ));
    }

    let (host, port_str) = if s.starts_with('[') {
        let Some((h, p)) = s.rsplit_once("]:") else {
            return Err(MoeMmapError::security(
                "untrusted_mesh_addr",
                "Invalid bracketed IPv6 endpoint",
            ));
        };
        (&h[1..], p)
    } else {
        let Some((h, p)) = s.rsplit_once(':') else {
            return Err(MoeMmapError::security(
                "untrusted_mesh_addr",
                "Endpoint must include :port",
            ));
        };
        (h, p)
    };

    let port: u16 = port_str
        .parse()
        .map_err(|_| MoeMmapError::security("untrusted_mesh_addr", "Invalid endpoint port"))?;
    if port == 0 {
        return Err(MoeMmapError::security(
            "untrusted_mesh_addr",
            "Endpoint port must be >= 1",
        ));
    }

    if s.starts_with('[') {
        let v6: Ipv6Addr = host
            .parse()
            .map_err(|_| MoeMmapError::security("untrusted_mesh_addr", "Invalid IPv6 host"))?;
        if !v6.is_loopback() {
            return Err(MoeMmapError::security(
                "untrusted_mesh_addr",
                format!("Refusing non-loopback IPv6 endpoint {v6}"),
            ));
        }
        return Ok(());
    }

    let v4: Ipv4Addr = host.parse().map_err(|_| {
        MoeMmapError::security(
            "untrusted_mesh_addr",
            format!("Host {host:?} must be numeric VPQN/loopback IP"),
        )
    })?;
    let oct = v4.octets();
    let is_vpqn_cgnat = oct[0] == 100 && (64..=127).contains(&oct[1]);
    let is_loopback = v4.is_loopback();
    if !is_vpqn_cgnat && !is_loopback {
        return Err(MoeMmapError::security(
            "untrusted_mesh_addr",
            format!("Refusing non-VPQN non-loopback IPv4 endpoint {v4}"),
        ));
    }
    Ok(())
}

pub fn hash_f32_slice(vals: &[f32]) -> String {
    let mut raw = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        raw.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&raw)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedMoeBankManifest {
    pub bank_id: String,
    pub family: MoeModelFamily,
    pub gguf_path: PathBuf,
    pub file_sha256_hex: String,
    pub signer_key_id: String,
    pub hmac_sha256_hex: String,
    pub layer_count: usize,
    pub expert_count: usize,
}

impl SignedMoeBankManifest {
    pub fn signing_payload(&self) -> String {
        format!(
            "augur.moe-bank/1|{}|{}|{}|{}|{}|{}",
            self.bank_id,
            self.family.as_str(),
            self.file_sha256_hex,
            self.signer_key_id,
            self.layer_count,
            self.expert_count
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sign_with_key(
        bank_id: &str,
        family: MoeModelFamily,
        gguf_path: PathBuf,
        file_sha256_hex: &str,
        signer_key_id: &str,
        signing_key: &[u8],
        layer_count: usize,
        expert_count: usize,
    ) -> Result<Self> {
        let bid = check_safe_identifier(bank_id, "bank_id")?;
        let kid = check_safe_identifier(signer_key_id, "signer_key_id")?;
        let fsha = check_hex64_str(file_sha256_hex, "file_sha256_hex")?;
        if signing_key.len() < 16 {
            return Err(MoeMmapError::security(
                "weak_signing_key",
                "Bank signing key must be at least 16 bytes",
            ));
        }
        let mut m = Self {
            bank_id: bid,
            family,
            gguf_path,
            file_sha256_hex: fsha,
            signer_key_id: kid,
            hmac_sha256_hex: String::new(),
            layer_count,
            expert_count,
        };
        m.hmac_sha256_hex = hmac_sha256_hex(signing_key, m.signing_payload().as_bytes());
        Ok(m)
    }

    pub fn verify_signature(&self, trusted_keys: &BTreeMap<String, Vec<u8>>) -> Result<()> {
        check_safe_identifier(&self.bank_id, "bank_id")?;
        check_safe_identifier(&self.signer_key_id, "signer_key_id")?;
        check_hex64_str(&self.file_sha256_hex, "file_sha256_hex")?;
        check_hex64_str(&self.hmac_sha256_hex, "manifest.hmac_sha256_hex")?;

        let key = trusted_keys.get(&self.signer_key_id).ok_or_else(|| {
            MoeMmapError::security(
                "untrusted_signer_key",
                format!("Unknown bank signer_key_id: {}", self.signer_key_id),
            )
        })?;
        let expected_sig = hmac_sha256_hex(key, self.signing_payload().as_bytes());
        if !constant_time_eq(&expected_sig, &self.hmac_sha256_hex) {
            return Err(MoeMmapError::security(
                "invalid_bank_signature",
                format!("HMAC verification failed for bank {}", self.bank_id),
            ));
        }
        Ok(())
    }
}

pub struct MountedMoeBank {
    pub manifest: SignedMoeBankManifest,
    pub streamer: MoeExpertFrustumStreamer,
    pub mount_seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedRouterGate {
    pub layer: usize,
    pub ggml_type: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub bytes: Vec<u8>,
    pub tensor_sha256_hex: String,
}

impl PinnedRouterGate {
    pub fn from_raw(
        layer: usize,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        bytes: Vec<u8>,
    ) -> Self {
        let tensor_sha256_hex = sha256_hex(&bytes);
        Self {
            layer,
            ggml_type,
            rows,
            cols,
            bytes,
            tensor_sha256_hex,
        }
    }

    pub fn validate(&self, layer_count: usize, expert_count: usize) -> Result<()> {
        if self.layer >= layer_count {
            return Err(MoeMmapError::format(
                "unsupported_routing_policy",
                format!(
                    "Pinned router layer {} >= layer_count {}",
                    self.layer, layer_count
                ),
            ));
        }
        if self.rows < expert_count || self.cols == 0 || self.bytes.is_empty() {
            return Err(MoeMmapError::format(
                "unsupported_routing_policy",
                format!(
                    "Invalid router gate dims ({},{}) for expert_count={expert_count}",
                    self.cols, self.rows
                ),
            ));
        }
        check_hex64_str(&self.tensor_sha256_hex, "router.tensor_sha256_hex")?;
        let actual = sha256_hex(&self.bytes);
        if !constant_time_eq(&actual, &self.tensor_sha256_hex) {
            return Err(MoeMmapError::security(
                "untrusted_router_gate",
                format!("Router gate SHA-256 mismatch at layer {}", self.layer),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteRoutingPolicy {
    /// Strictly restricted to banks explicitly configured without learned router tensors.
    DeterministicFallback,
    /// Evaluates pinned SHA-256-verified per-layer `blk.<L>.ffn_gate_inp.weight` tensors locally.
    PinnedLearnedGates(BTreeMap<usize, PinnedRouterGate>),
    /// Delegates full layer routing and weighted expert combination to the peer (`dispatch_layer`).
    PeerDelegatedLayer,
}

impl RemoteRoutingPolicy {
    /// Inspect a verified local GGUF bank matching `expected_sha256_hex` and bind ALL
    /// `blk.<L>.ffn_gate_inp.weight` router gates (or `DeterministicFallback` only if none exist).
    pub fn from_pinned_gguf(gguf_path: &Path, expected_sha256_hex: &str) -> Result<Self> {
        let actual_sha = sha256_file_streaming(gguf_path)?;
        if !constant_time_eq(&actual_sha, expected_sha256_hex) {
            return Err(MoeMmapError::security(
                "bank_sha256_mismatch",
                format!("GGUF SHA-256 mismatch while binding routers: {actual_sha} != {expected_sha256_hex}"),
            ));
        }
        let model = GgufModelFile::open(gguf_path)?;
        let mut gates = BTreeMap::new();
        for t in &model.tensors {
            if let Some(rest) = t.name.strip_prefix("blk.") {
                if let Some((l_str, suffix)) = rest.split_once('.') {
                    if suffix == "ffn_gate_inp.weight" {
                        if let Ok(layer) = l_str.parse::<usize>() {
                            let cols = t.dims.first().copied().unwrap_or(0) as usize;
                            let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
                            let raw = model.tensor_slice(t)?.to_vec();
                            gates.insert(
                                layer,
                                PinnedRouterGate::from_raw(layer, t.ggml_type, rows, cols, raw),
                            );
                        }
                    }
                }
            }
        }
        if gates.is_empty() {
            Ok(RemoteRoutingPolicy::DeterministicFallback)
        } else {
            Ok(RemoteRoutingPolicy::PinnedLearnedGates(gates))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerDeviceEndpoint {
    pub peer_id: String,
    pub node_kind: PeerNodeKind,
    pub mesh_addr: String,
    pub bank_id: String,
    pub family: MoeModelFamily,
    pub pinned_bank_sha256_hex: String,
    pub expected_signer_key_id: String,
    pub max_rtt_ms: u64,
    pub layer_count: usize,
    pub expert_count: usize,
    pub routing_policy: RemoteRoutingPolicy,
}

impl PeerDeviceEndpoint {
    pub fn validate(&self, trusted_keys: &BTreeMap<String, Vec<u8>>) -> Result<()> {
        check_safe_identifier(&self.peer_id, "peer_id")?;
        check_safe_identifier(&self.bank_id, "peer.bank_id")?;
        check_safe_identifier(&self.expected_signer_key_id, "peer.expected_signer_key_id")?;
        check_hex64_str(&self.pinned_bank_sha256_hex, "pinned_bank_sha256_hex")?;
        validate_mesh_addr(&self.mesh_addr)?;
        if self.max_rtt_ms == 0 {
            return Err(MoeMmapError::security(
                "invalid_max_rtt",
                "Peer max_rtt_ms must be > 0",
            ));
        }
        if self.layer_count == 0 || self.expert_count == 0 {
            return Err(MoeMmapError::security(
                "invalid_peer_topology",
                "Peer layer_count and expert_count must be > 0",
            ));
        }
        if let RemoteRoutingPolicy::PinnedLearnedGates(gates) = &self.routing_policy {
            if gates.is_empty() {
                return Err(MoeMmapError::format(
                    "unsupported_routing_policy",
                    "PinnedLearnedGates map cannot be empty",
                ));
            }
            for (&k_layer, gate) in gates {
                if k_layer != gate.layer {
                    return Err(MoeMmapError::format(
                        "unsupported_routing_policy",
                        format!("Router map key {k_layer} != gate.layer {}", gate.layer),
                    ));
                }
                gate.validate(self.layer_count, self.expert_count)?;
            }
        }
        if !trusted_keys.contains_key(&self.expected_signer_key_id) {
            return Err(MoeMmapError::security(
                "untrusted_peer_signer",
                format!(
                    "Peer {} signer {} not trusted",
                    self.peer_id, self.expected_signer_key_id
                ),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteExpertRequest {
    pub request_id: String,
    pub bank_id: String,
    pub pinned_bank_sha256_hex: String,
    pub layer: usize,
    pub expert_id: usize,
    pub top_k: usize,
    pub input_sha256_hex: String,
    pub hidden: Vec<f32>,
    pub weight: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteExpertResponse {
    pub request_id: String,
    pub peer_id: String,
    pub bank_id: String,
    pub bank_sha256_hex: String,
    pub layer: usize,
    pub expert_id: usize,
    pub top_k: usize,
    pub weight: f32,
    pub input_sha256_hex: String,
    pub signer_key_id: String,
    pub output: Vec<f32>,
    pub hmac_sha256_hex: String,
    pub rtt_ms: u64,
}

impl RemoteExpertResponse {
    pub fn canonical_sig_payload(&self) -> String {
        let mut flat = String::new();
        for (i, &v) in self.output.iter().enumerate() {
            if i > 0 {
                flat.push(',');
            }
            flat.push_str(&format!("{:08x}", v.to_bits()));
        }
        format!(
            "augur.mesh-resp/3|{}|{}|{}|{}|{}|{}|{}|{:08x}|{}|{}|{}",
            self.request_id,
            self.peer_id,
            self.bank_id,
            self.bank_sha256_hex,
            self.layer,
            self.expert_id,
            self.top_k,
            self.weight.to_bits(),
            self.input_sha256_hex,
            self.signer_key_id,
            flat
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sign_for_peer(
        request_id: &str,
        peer_id: &str,
        bank_id: &str,
        bank_sha256_hex: &str,
        layer: usize,
        expert_id: usize,
        top_k: usize,
        weight: f32,
        input_sha256_hex: &str,
        signer_key_id: &str,
        signing_key: &[u8],
        output: Vec<f32>,
        rtt_ms: u64,
    ) -> Self {
        let mut resp = Self {
            request_id: request_id.to_string(),
            peer_id: peer_id.to_string(),
            bank_id: bank_id.to_string(),
            bank_sha256_hex: bank_sha256_hex.to_string(),
            layer,
            expert_id,
            top_k,
            weight,
            input_sha256_hex: input_sha256_hex.to_string(),
            signer_key_id: signer_key_id.to_string(),
            output,
            hmac_sha256_hex: String::new(),
            rtt_ms,
        };
        resp.hmac_sha256_hex =
            hmac_sha256_hex(signing_key, resp.canonical_sig_payload().as_bytes());
        resp
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteLayerRequest {
    pub request_id: String,
    pub bank_id: String,
    pub pinned_bank_sha256_hex: String,
    pub layer: usize,
    pub top_k: usize,
    pub input_sha256_hex: String,
    pub hidden: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteLayerResponse {
    pub request_id: String,
    pub peer_id: String,
    pub bank_id: String,
    pub bank_sha256_hex: String,
    pub layer: usize,
    pub top_k: usize,
    pub input_sha256_hex: String,
    pub selected: Vec<ExpertRoute>,
    pub output: Vec<f32>,
    pub signer_key_id: String,
    pub hmac_sha256_hex: String,
    pub rtt_ms: u64,
}

impl RemoteLayerResponse {
    pub fn canonical_sig_payload(&self) -> String {
        let mut sel_s = String::new();
        for (i, rt) in self.selected.iter().enumerate() {
            if i > 0 {
                sel_s.push(';');
            }
            sel_s.push_str(&format!(
                "{}:{}:{:08x}:{:08x}",
                rt.layer,
                rt.expert_id,
                rt.score.to_bits(),
                rt.weight.to_bits()
            ));
        }
        let mut flat = String::new();
        for (i, &v) in self.output.iter().enumerate() {
            if i > 0 {
                flat.push(',');
            }
            flat.push_str(&format!("{:08x}", v.to_bits()));
        }
        format!(
            "augur.mesh-layer/1|{}|{}|{}|{}|{}|{}|{}|[{}]|{}|{}",
            self.request_id,
            self.peer_id,
            self.bank_id,
            self.bank_sha256_hex,
            self.layer,
            self.top_k,
            self.input_sha256_hex,
            sel_s,
            self.signer_key_id,
            flat
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sign_for_peer(
        request_id: &str,
        peer_id: &str,
        bank_id: &str,
        bank_sha256_hex: &str,
        layer: usize,
        top_k: usize,
        input_sha256_hex: &str,
        selected: Vec<ExpertRoute>,
        output: Vec<f32>,
        signer_key_id: &str,
        signing_key: &[u8],
        rtt_ms: u64,
    ) -> Self {
        let mut resp = Self {
            request_id: request_id.to_string(),
            peer_id: peer_id.to_string(),
            bank_id: bank_id.to_string(),
            bank_sha256_hex: bank_sha256_hex.to_string(),
            layer,
            top_k,
            input_sha256_hex: input_sha256_hex.to_string(),
            selected,
            output,
            signer_key_id: signer_key_id.to_string(),
            hmac_sha256_hex: String::new(),
            rtt_ms,
        };
        resp.hmac_sha256_hex =
            hmac_sha256_hex(signing_key, resp.canonical_sig_payload().as_bytes());
        resp
    }
}

pub trait RemoteMeshExpertClient {
    fn dispatch_expert(
        &self,
        peer: &PeerDeviceEndpoint,
        req: &RemoteExpertRequest,
    ) -> Result<RemoteExpertResponse>;

    fn dispatch_layer(
        &self,
        peer: &PeerDeviceEndpoint,
        _req: &RemoteLayerRequest,
    ) -> Result<RemoteLayerResponse> {
        Err(MoeMmapError::format(
            "peer_layer_dispatch_unsupported",
            format!(
                "Peer {} client does not implement full-layer delegation",
                peer.peer_id
            ),
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum HybridRouteOutcome {
    Local(MoeStepOutcome),
    Remote {
        bank_id: String,
        peer_id: String,
        node_kind: PeerNodeKind,
        layer: usize,
        selected: Vec<ExpertRoute>,
        output: Vec<f32>,
        rtt_ms: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryTelemetry {
    pub mounted_banks: usize,
    pub total_pinned_bytes: usize,
    pub max_pinned_bytes: usize,
    pub total_expert_bytes: usize,
    pub max_expert_bytes: usize,
    pub global_evictions: u64,
    pub local_dispatches: u64,
    pub remote_dispatches: u64,
    pub remote_rejections: u64,
}

pub struct HotExpertRegistry {
    global_profile: DeviceRamProfile,
    trusted_keys: BTreeMap<String, Vec<u8>>,
    banks: BTreeMap<String, MountedMoeBank>,
    mesh_peers: BTreeMap<String, PeerDeviceEndpoint>,
    global_expert_lru: VecDeque<(String, usize, usize)>,
    next_mount_seq: u64,
    next_req_seq: u64,
    global_evictions: u64,
    local_dispatches: u64,
    remote_dispatches: u64,
    remote_rejections: u64,
}

impl HotExpertRegistry {
    pub fn new(global_profile: DeviceRamProfile) -> Result<Self> {
        global_profile.validate()?;
        Ok(Self {
            global_profile,
            trusted_keys: BTreeMap::new(),
            banks: BTreeMap::new(),
            mesh_peers: BTreeMap::new(),
            global_expert_lru: VecDeque::new(),
            next_mount_seq: 1,
            next_req_seq: 1,
            global_evictions: 0,
            local_dispatches: 0,
            remote_dispatches: 0,
            remote_rejections: 0,
        })
    }

    pub fn add_trusted_key(&mut self, key_id: impl Into<String>, key: Vec<u8>) -> Result<()> {
        let kid = check_safe_identifier(&key_id.into(), "trusted_key_id")?;
        if key.len() < 16 {
            return Err(MoeMmapError::security(
                "weak_signing_key",
                "Trusted key must be at least 16 bytes",
            ));
        }
        self.trusted_keys.insert(kid, key);
        Ok(())
    }

    pub fn total_pinned_bytes(&self) -> usize {
        self.banks
            .values()
            .map(|b| b.streamer.pinned_spine_bytes)
            .sum()
    }

    pub fn total_expert_bytes(&self) -> usize {
        self.banks
            .values()
            .map(|b| b.streamer.resident_expert_bytes())
            .sum()
    }

    pub fn mounted_bank_ids(&self) -> Vec<String> {
        self.banks.keys().cloned().collect()
    }

    pub fn telemetry(&self) -> RegistryTelemetry {
        RegistryTelemetry {
            mounted_banks: self.banks.len(),
            total_pinned_bytes: self.total_pinned_bytes(),
            max_pinned_bytes: self.global_profile.max_pinned_bytes(),
            total_expert_bytes: self.total_expert_bytes(),
            max_expert_bytes: self.global_profile.max_expert_bytes(),
            global_evictions: self.global_evictions,
            local_dispatches: self.local_dispatches,
            remote_dispatches: self.remote_dispatches,
            remote_rejections: self.remote_rejections,
        }
    }

    /// Hot-mount a signed, streaming-SHA-256-verified MoE GGUF bank with zero restart.
    pub fn hot_mount_bank(&mut self, manifest: SignedMoeBankManifest) -> Result<()> {
        manifest.verify_signature(&self.trusted_keys)?;
        if self.banks.contains_key(&manifest.bank_id) {
            return Err(MoeMmapError::format(
                "bank_already_mounted",
                format!("Bank {} is already hot-mounted", manifest.bank_id),
            ));
        }

        // Verify SHA-256 over a bounded 1 MiB streaming buffer without faulting the full GGUF mapping into RAM.
        let actual_sha = sha256_file_streaming(&manifest.gguf_path)?;
        if !constant_time_eq(&actual_sha, &manifest.file_sha256_hex) {
            return Err(MoeMmapError::security(
                "bank_sha256_mismatch",
                format!(
                    "GGUF SHA-256 mismatch for {}: expected {}, got {}",
                    manifest.bank_id, manifest.file_sha256_hex, actual_sha
                ),
            ));
        }

        let model = GgufModelFile::open(&manifest.gguf_path)?;
        if !manifest.family.matches_gguf_arch(&model.arch.architecture) {
            return Err(MoeMmapError::format(
                "bank_arch_mismatch",
                format!(
                    "GGUF arch {:?} incompatible with manifest family {}",
                    model.arch.architecture,
                    manifest.family.as_str()
                ),
            ));
        }
        if model.arch.block_count > 0 && model.arch.block_count != manifest.layer_count {
            return Err(MoeMmapError::format(
                "bank_arch_mismatch",
                format!(
                    "GGUF block_count {} != manifest layer_count {}",
                    model.arch.block_count, manifest.layer_count
                ),
            ));
        }
        if model.arch.expert_count > 0 && model.arch.expert_count != manifest.expert_count {
            return Err(MoeMmapError::format(
                "bank_arch_mismatch",
                format!(
                    "GGUF expert_count {} != manifest expert_count {}",
                    model.arch.expert_count, manifest.expert_count
                ),
            ));
        }

        let tensor_span = model
            .mmap
            .len()
            .saturating_sub(model.arch.tensor_data_offset);
        if tensor_span > 0 {
            let _ = model
                .mmap
                .advise_dontneed(model.arch.tensor_data_offset, tensor_span);
        }

        let streamer = MoeExpertFrustumStreamer::new(model, self.global_profile)?;
        let new_total_pinned = self
            .total_pinned_bytes()
            .checked_add(streamer.pinned_spine_bytes)
            .ok_or_else(|| MoeMmapError::budget("pinned_overflow", "Global pinned overflow"))?;
        if new_total_pinned > self.global_profile.max_pinned_bytes() {
            return Err(MoeMmapError::budget(
                "global_pinned_budget_exceeded",
                format!(
                    "Mounting {} pushes global pinned spine {}B > ceiling {}B",
                    manifest.bank_id,
                    new_total_pinned,
                    self.global_profile.max_pinned_bytes()
                ),
            ));
        }

        let mount_seq = self.next_mount_seq;
        self.next_mount_seq += 1;
        let bid = manifest.bank_id.clone();
        self.banks.insert(
            bid,
            MountedMoeBank {
                manifest,
                streamer,
                mount_seq,
            },
        );
        Ok(())
    }

    /// Hot-unmount an active MoE bank at runtime, issuing MADV_DONTNEED and freeing RAM ceiling.
    pub fn hot_unmount_bank(&mut self, bank_id: &str) -> Result<usize> {
        let mut bank = self.banks.remove(bank_id).ok_or_else(|| {
            MoeMmapError::format(
                "bank_not_mounted",
                format!("Unknown mounted bank: {bank_id}"),
            )
        })?;
        let freed_experts = bank.streamer.evict_all_experts()?;
        let freed_total = freed_experts + bank.streamer.pinned_spine_bytes;
        self.global_expert_lru.retain(|(b, _, _)| b != bank_id);
        Ok(freed_total)
    }

    pub fn register_mesh_peer(&mut self, peer: PeerDeviceEndpoint) -> Result<()> {
        peer.validate(&self.trusted_keys)?;
        self.mesh_peers.insert(peer.bank_id.clone(), peer);
        Ok(())
    }

    fn ensure_global_headroom(
        &mut self,
        extra_bytes: usize,
        protected: &HashSet<(String, usize, usize)>,
    ) -> Result<()> {
        let budget = self.global_profile.max_expert_bytes();
        while self
            .total_expert_bytes()
            .checked_add(extra_bytes)
            .ok_or_else(|| {
                MoeMmapError::budget("expert_bytes_overflow", "Global expert sum overflow")
            })?
            > budget
        {
            let pos = self
                .global_expert_lru
                .iter()
                .position(|k| !protected.contains(k));
            let Some(victim_idx) = pos else {
                return Err(MoeMmapError::budget(
                    "global_eviction_exhausted",
                    "Cannot reclaim non-active global expert RAM across mounted banks",
                ));
            };
            let (old_bank, old_layer, old_eid) = self
                .global_expert_lru
                .remove(victim_idx)
                .expect("valid idx");
            if let Some(b) = self.banks.get_mut(&old_bank) {
                let freed = b.streamer.evict_expert(old_layer, old_eid)?;
                if freed > 0 {
                    self.global_evictions += 1;
                }
            }
        }
        Ok(())
    }

    pub fn step_local_bank(
        &mut self,
        bank_id: &str,
        layer: usize,
        hidden: &[f32],
        top_k: usize,
        overlay: Option<&LoraOverlaySet>,
    ) -> Result<MoeStepOutcome> {
        let selected: Vec<ExpertRoute>;
        let mut missing_bytes = 0usize;
        let mut total_selected_bytes = 0usize;
        let mut protected = HashSet::new();
        {
            let bank = self.banks.get(bank_id).ok_or_else(|| {
                MoeMmapError::format("bank_not_mounted", format!("Bank {bank_id} not mounted"))
            })?;
            selected = bank.streamer.route_top_k(layer, hidden, top_k)?;
            for rt in &selected {
                protected.insert((bank_id.to_string(), rt.layer, rt.expert_id));
                if let Some(sz) = bank.streamer.expert_bytes(rt.layer, rt.expert_id) {
                    total_selected_bytes =
                        total_selected_bytes.checked_add(sz).ok_or_else(|| {
                            MoeMmapError::budget(
                                "expert_bytes_overflow",
                                "Selected expert bytes overflow",
                            )
                        })?;
                    if !bank.streamer.is_expert_resident(rt.layer, rt.expert_id) {
                        missing_bytes = missing_bytes.checked_add(sz).ok_or_else(|| {
                            MoeMmapError::budget(
                                "expert_bytes_overflow",
                                "Missing expert bytes overflow",
                            )
                        })?;
                    }
                }
            }
        }

        let budget = self.global_profile.max_expert_bytes();
        if total_selected_bytes > budget {
            return Err(MoeMmapError::budget(
                "step_exceeds_global_expert_budget",
                format!("Active step experts require {total_selected_bytes}B > global ceiling {budget}B"),
            ));
        }

        if missing_bytes > 0 {
            self.ensure_global_headroom(missing_bytes, &protected)?;
        }

        let bank = self.banks.get_mut(bank_id).ok_or_else(|| {
            MoeMmapError::format("bank_not_mounted", format!("Bank {bank_id} disappeared"))
        })?;
        let res = bank.streamer.step_layer(layer, hidden, top_k, overlay);
        // Reconcile global_expert_lru with the bank's true residency regardless of Ok/Err
        // so partial admission/eviction state can never drift out of the global LRU.
        let current_keys: Vec<(usize, usize)> = bank.streamer.resident_keys();
        let current_set: HashSet<(String, usize, usize)> = current_keys
            .iter()
            .map(|&(l, e)| (bank_id.to_string(), l, e))
            .collect();
        self.global_expert_lru
            .retain(|k| k.0 != bank_id || current_set.contains(k));
        for (l, e) in current_keys {
            let k = (bank_id.to_string(), l, e);
            if !self.global_expert_lru.contains(&k) {
                self.global_expert_lru.push_back(k);
            }
        }
        let outcome = res?;
        for rt in &outcome.selected {
            let k = (bank_id.to_string(), rt.layer, rt.expert_id);
            self.global_expert_lru.retain(|x| x != &k);
            self.global_expert_lru.push_back(k);
        }
        self.local_dispatches += 1;
        Ok(outcome)
    }

    /// Execute locally if `bank_id` is hot-mounted, or transparently dispatch the full `top_k`
    /// layer routing across a verified pinned peer (failing closed on overlays or bad peer digests).
    pub fn route_with_mesh_fallback<C: RemoteMeshExpertClient>(
        &mut self,
        bank_id: &str,
        layer: usize,
        hidden: &[f32],
        top_k: usize,
        overlay: Option<&LoraOverlaySet>,
        client: &C,
    ) -> Result<HybridRouteOutcome> {
        check_finite_f32(hidden, "mesh.hidden")?;
        if hidden.is_empty() {
            return Err(MoeMmapError::format(
                "empty_hidden",
                "Hidden vector cannot be empty",
            ));
        }
        if top_k == 0 || top_k > RECALL_K {
            return Err(MoeMmapError::format(
                "invalid_top_k",
                format!("Invalid top_k={top_k}"),
            ));
        }

        if self.banks.contains_key(bank_id) {
            let out = self.step_local_bank(bank_id, layer, hidden, top_k, overlay)?;
            return Ok(HybridRouteOutcome::Local(out));
        }

        if overlay.is_some() {
            self.remote_rejections += 1;
            return Err(MoeMmapError::format(
                "remote_overlay_unsupported",
                format!("LoRA overlay is unsupported when dispatching remote bank {bank_id}"),
            ));
        }

        let peer = self.mesh_peers.get(bank_id).cloned().ok_or_else(|| {
            self.remote_rejections += 1;
            MoeMmapError::security(
                "unregistered_mesh_bank",
                format!(
                    "Bank {bank_id} neither mounted locally nor registered on any trusted peer"
                ),
            )
        })?;

        if let Err(e) = peer.validate(&self.trusted_keys) {
            self.remote_rejections += 1;
            return Err(e);
        }
        if layer >= peer.layer_count {
            self.remote_rejections += 1;
            return Err(MoeMmapError::format(
                "no_experts_for_layer",
                format!(
                    "Layer {layer} out of range for peer {} (layers={})",
                    peer.peer_id, peer.layer_count
                ),
            ));
        }

        let input_sha = hash_f32_slice(hidden);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        if matches!(peer.routing_policy, RemoteRoutingPolicy::PeerDelegatedLayer) {
            let req_id = format!(
                "layer_req_{}_{}_{}_{}",
                peer.peer_id,
                std::process::id(),
                nanos,
                self.next_req_seq
            );
            self.next_req_seq += 1;
            let req = RemoteLayerRequest {
                request_id: req_id,
                bank_id: peer.bank_id.clone(),
                pinned_bank_sha256_hex: peer.pinned_bank_sha256_hex.clone(),
                layer,
                top_k,
                input_sha256_hex: input_sha,
                hidden: hidden.to_vec(),
            };
            let resp = match client.dispatch_layer(&peer, &req) {
                Ok(r) => r,
                Err(e) => {
                    self.remote_rejections += 1;
                    return Err(e);
                }
            };
            if resp.rtt_ms > peer.max_rtt_ms {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "remote_rtt_exceeded",
                    format!(
                        "Remote peer {} RTT {}ms > max_rtt_ms {}ms",
                        peer.peer_id, resp.rtt_ms, peer.max_rtt_ms
                    ),
                ));
            }
            if resp.request_id != req.request_id
                || resp.peer_id != peer.peer_id
                || resp.bank_id != peer.bank_id
                || resp.layer != req.layer
                || resp.top_k != req.top_k
                || !constant_time_eq(&resp.input_sha256_hex, &req.input_sha256_hex)
                || !constant_time_eq(&resp.bank_sha256_hex, &peer.pinned_bank_sha256_hex)
            {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "untrusted_peer_digest",
                    format!(
                        "Remote peer {} layer response failed identity/SHA-256 pin check",
                        peer.peer_id
                    ),
                ));
            }
            if resp.signer_key_id != peer.expected_signer_key_id {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "peer_signer_mismatch",
                    format!(
                        "Expected signer {}, got {}",
                        peer.expected_signer_key_id, resp.signer_key_id
                    ),
                ));
            }
            let key = self
                .trusted_keys
                .get(&peer.expected_signer_key_id)
                .ok_or_else(|| {
                    self.remote_rejections += 1;
                    MoeMmapError::security("untrusted_signer_key", "Missing trusted peer key")
                })?;
            let expected_sig = hmac_sha256_hex(key, resp.canonical_sig_payload().as_bytes());
            if !constant_time_eq(&expected_sig, &resp.hmac_sha256_hex) {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "invalid_remote_layer_sig",
                    format!(
                        "Remote layer response HMAC failed from peer {}",
                        peer.peer_id
                    ),
                ));
            }
            let want_routes = top_k.min(peer.expert_count);
            if resp.selected.is_empty() || resp.selected.len() != want_routes {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "invalid_remote_route",
                    format!(
                        "Remote selected count {} != expected {}",
                        resp.selected.len(),
                        want_routes
                    ),
                ));
            }
            let mut seen_eids = HashSet::new();
            let mut w_sum = 0.0_f32;
            for rt in &resp.selected {
                if rt.layer != layer
                    || rt.expert_id >= peer.expert_count
                    || !seen_eids.insert(rt.expert_id)
                    || !rt.score.is_finite()
                    || !rt.weight.is_finite()
                    || rt.weight < 0.0
                {
                    self.remote_rejections += 1;
                    return Err(MoeMmapError::security(
                        "invalid_remote_route",
                        format!(
                            "Invalid remote route entry {:?} from peer {}",
                            rt, peer.peer_id
                        ),
                    ));
                }
                w_sum += rt.weight;
            }
            if (w_sum - 1.0).abs() > 1e-3 {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "invalid_remote_route",
                    format!("Remote route weights sum {} != 1.0", w_sum),
                ));
            }
            if resp.output.len() != hidden.len() {
                self.remote_rejections += 1;
                return Err(MoeMmapError::format(
                    "remote_output_dim_mismatch",
                    format!("Expected len {}, got {}", hidden.len(), resp.output.len()),
                ));
            }
            check_finite_f32(&resp.output, "mesh.remote_output")?;
            self.remote_dispatches += 1;
            return Ok(HybridRouteOutcome::Remote {
                bank_id: peer.bank_id,
                peer_id: peer.peer_id,
                node_kind: peer.node_kind,
                layer,
                selected: resp.selected,
                output: resp.output,
                rtt_ms: resp.rtt_ms,
            });
        }

        let avail: Vec<usize> = (0..peer.expert_count).collect();
        let raw_scores: Vec<(usize, f32)> = match &peer.routing_policy {
            RemoteRoutingPolicy::DeterministicFallback => {
                deterministic_fallback_router(&avail, layer, hidden)
            }
            RemoteRoutingPolicy::PinnedLearnedGates(gates) => {
                let gate = gates.get(&layer).ok_or_else(|| {
                    self.remote_rejections += 1;
                    MoeMmapError::format(
                        "unsupported_routing_policy",
                        format!("No pinned router gate configured for layer {layer}"),
                    )
                })?;
                if gate.cols != hidden.len() || gate.rows < avail.len() {
                    self.remote_rejections += 1;
                    return Err(MoeMmapError::format(
                        "unsupported_routing_policy",
                        format!(
                            "Pinned router gate dims ({},{}) incompatible with hidden={} experts={}",
                            gate.cols,
                            gate.rows,
                            hidden.len(),
                            avail.len()
                        ),
                    ));
                }
                let all_scores =
                    eval_tensor_matvec(gate.ggml_type, &gate.bytes, gate.rows, gate.cols, hidden)?;
                avail
                    .iter()
                    .map(|&eid| (eid, *all_scores.get(eid).unwrap_or(&0.0)))
                    .collect()
            }
            RemoteRoutingPolicy::PeerDelegatedLayer => unreachable!("handled above"),
        };

        let routes = compute_top_k_routes(raw_scores, layer, top_k);
        let mut combined_out = vec![0.0_f32; hidden.len()];
        let mut max_rtt = 0u64;

        for rt in &routes {
            let req_id = format!(
                "req_{}_{}_{}_{}",
                peer.peer_id,
                std::process::id(),
                nanos,
                self.next_req_seq
            );
            self.next_req_seq += 1;
            let req = RemoteExpertRequest {
                request_id: req_id,
                bank_id: peer.bank_id.clone(),
                pinned_bank_sha256_hex: peer.pinned_bank_sha256_hex.clone(),
                layer,
                expert_id: rt.expert_id,
                top_k,
                input_sha256_hex: input_sha.clone(),
                hidden: hidden.to_vec(),
                weight: rt.weight,
            };

            let resp = match client.dispatch_expert(&peer, &req) {
                Ok(r) => r,
                Err(e) => {
                    self.remote_rejections += 1;
                    return Err(e);
                }
            };

            if resp.rtt_ms > peer.max_rtt_ms {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "remote_rtt_exceeded",
                    format!(
                        "Remote peer {} RTT {}ms > max_rtt_ms {}ms",
                        peer.peer_id, resp.rtt_ms, peer.max_rtt_ms
                    ),
                ));
            }

            if resp.request_id != req.request_id
                || resp.peer_id != peer.peer_id
                || resp.bank_id != peer.bank_id
                || resp.layer != req.layer
                || resp.expert_id != req.expert_id
                || resp.top_k != req.top_k
                || resp.weight.to_bits() != req.weight.to_bits()
                || !constant_time_eq(&resp.input_sha256_hex, &req.input_sha256_hex)
                || !constant_time_eq(&resp.bank_sha256_hex, &peer.pinned_bank_sha256_hex)
            {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "untrusted_peer_digest",
                    format!(
                        "Remote peer {} response failed identity/routing/SHA-256 pin check",
                        peer.peer_id
                    ),
                ));
            }
            if resp.signer_key_id != peer.expected_signer_key_id {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "peer_signer_mismatch",
                    format!(
                        "Expected signer {}, got {}",
                        peer.expected_signer_key_id, resp.signer_key_id
                    ),
                ));
            }
            let key = self
                .trusted_keys
                .get(&peer.expected_signer_key_id)
                .ok_or_else(|| {
                    self.remote_rejections += 1;
                    MoeMmapError::security("untrusted_signer_key", "Missing trusted peer key")
                })?;
            let expected_sig = hmac_sha256_hex(key, resp.canonical_sig_payload().as_bytes());
            if !constant_time_eq(&expected_sig, &resp.hmac_sha256_hex) {
                self.remote_rejections += 1;
                return Err(MoeMmapError::security(
                    "invalid_remote_expert_sig",
                    format!(
                        "Remote expert response HMAC failed from peer {}",
                        peer.peer_id
                    ),
                ));
            }
            if resp.output.len() != hidden.len() {
                self.remote_rejections += 1;
                return Err(MoeMmapError::format(
                    "remote_output_dim_mismatch",
                    format!("Expected len {}, got {}", hidden.len(), resp.output.len()),
                ));
            }
            check_finite_f32(&resp.output, "mesh.remote_output")?;

            for (dst, &src) in combined_out.iter_mut().zip(resp.output.iter()) {
                *dst += rt.weight * src;
            }
            max_rtt = max_rtt.max(resp.rtt_ms);
            self.remote_dispatches += 1;
        }

        Ok(HybridRouteOutcome::Remote {
            bank_id: peer.bank_id,
            peer_id: peer.peer_id,
            node_kind: peer.node_kind,
            layer,
            selected: routes,
            output: combined_out,
            rtt_ms: max_rtt,
        })
    }
}
