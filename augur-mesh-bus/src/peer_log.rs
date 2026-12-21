// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

use crate::crypto::{
    decode_ed25519_public_key_bytes, ed25519_public_key_from_seed, sha256_bytes, sign_ed25519,
    verify_ed25519,
};
use crate::kv_store::verify_and_read_kv;
use crate::security::{
    acquire_dir_lock_exclusive, acquire_dir_lock_shared_if_exists, constant_time_eq, decode_hex,
    encode_hex, enforce_writable, ensure_dir_secure, read_regular_nofollow, remove_file_nofollow,
    strict_json_parse, validate_lower_hex_64, validate_path_no_symlinks, write_atomic_0600_nofollow,
    JsonValue, MAX_JSON_BYTES,
};
use crate::{MeshBusError, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const PEERS_SCHEMA: &str = "augur.mesh-bus.peers/1";
pub const EVENT_SCHEMA: &str = "augur.mesh-bus.event/1";
pub const LOG_ENTRY_SCHEMA: &str = "augur.mesh-bus.log-entry/1";
pub const LOG_STATE_SCHEMA: &str = "augur.mesh-bus.log-state/1";
pub const EVENT_SIGN_DOMAIN: &[u8] = b"augur-mesh-bus-event-v1\n";
pub const LOG_CHAIN_DOMAIN: &[u8] = b"augur-mesh-bus-log-v1\n";
pub const GENESIS_HASH_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";
pub const MESH_LOCK_NAME: &str = ".mesh.lock";

#[cfg(test)]
std::thread_local! {
    static TEST_ABORT_AFTER_EVENTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    KvSnapshot,
    SkillDelta,
    DocsetAttach,
    ComputeShardReady,
}

impl EventKind {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "kv_snapshot" => Ok(Self::KvSnapshot),
            "skill_delta" => Ok(Self::SkillDelta),
            "docset_attach" => Ok(Self::DocsetAttach),
            "compute_shard_ready" => Ok(Self::ComputeShardReady),
            _ => Err(MeshBusError::Validation(format!(
                "unsupported mesh event kind: {raw}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::KvSnapshot => "kv_snapshot",
            Self::SkillDelta => "skill_delta",
            Self::DocsetAttach => "docset_attach",
            Self::ComputeShardReady => "compute_shard_ready",
        }
    }
}

pub fn validate_peer_id(peer_id: &str) -> Result<()> {
    if peer_id.is_empty() || peer_id.len() > 64 || peer_id == "." || peer_id == ".." {
        return Err(MeshBusError::Validation(
            "invalid peer_id length or dot name".to_string(),
        ));
    }
    if !peer_id
        .bytes()
        .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
    {
        return Err(MeshBusError::Validation(
            "peer_id contains disallowed characters".to_string(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrustedPeers {
    pub peers: BTreeMap<String, String>,
}

impl TrustedPeers {
    pub fn to_json(&self) -> JsonValue {
        let mut peers_obj = BTreeMap::new();
        for (k, v) in &self.peers {
            peers_obj.insert(k.clone(), JsonValue::Str(v.clone()));
        }
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            JsonValue::Str(PEERS_SCHEMA.to_string()),
        );
        root.insert("peers".to_string(), JsonValue::Object(peers_obj));
        JsonValue::Object(root)
    }

    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| MeshBusError::Validation("peers registry must be object".to_string()))?;
        let allowed: BTreeSet<&str> = ["schema", "peers"].into_iter().collect();
        if obj.len() != allowed.len() || !obj.keys().all(|k| allowed.contains(k.as_str())) {
            return Err(MeshBusError::Validation(
                "unexpected keys in peers registry".to_string(),
            ));
        }
        if obj.get("schema").and_then(JsonValue::as_str) != Some(PEERS_SCHEMA) {
            return Err(MeshBusError::Validation(
                "unsupported peers registry schema".to_string(),
            ));
        }
        let pmap = obj
            .get("peers")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| MeshBusError::Validation("peers field must be object".to_string()))?;
        let mut peers = BTreeMap::new();
        for (peer_id, pk_val) in pmap {
            validate_peer_id(peer_id)?;
            let pk_hex = pk_val.as_str().ok_or_else(|| {
                MeshBusError::Validation("peer pubkey must be hex string".to_string())
            })?;
            validate_lower_hex_64(pk_hex, "peer pubkey_hex")?;
            let pk_bytes = decode_hex(pk_hex)?;
            decode_ed25519_public_key_bytes(&pk_bytes)?;
            peers.insert(peer_id.clone(), pk_hex.to_string());
        }
        Ok(Self { peers })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SignedPeerEvent {
    pub peer_id: String,
    pub seq: u64,
    pub kind: EventKind,
    pub timestamp_ns: u64,
    pub payload: BTreeMap<String, JsonValue>,
    pub payload_sha256: String,
    pub pubkey_hex: String,
    pub signature_hex: String,
}

impl SignedPeerEvent {
    pub fn canonical_signing_bytes(&self) -> Vec<u8> {
        let mut body = BTreeMap::new();
        body.insert(
            "kind".to_string(),
            JsonValue::Str(self.kind.as_str().to_string()),
        );
        body.insert("payload".to_string(), JsonValue::Object(self.payload.clone()));
        body.insert(
            "payload_sha256".to_string(),
            JsonValue::Str(self.payload_sha256.clone()),
        );
        body.insert("peer_id".to_string(), JsonValue::Str(self.peer_id.clone()));
        body.insert(
            "pubkey_hex".to_string(),
            JsonValue::Str(self.pubkey_hex.clone()),
        );
        body.insert(
            "schema".to_string(),
            JsonValue::Str(EVENT_SCHEMA.to_string()),
        );
        body.insert(
            "seq".to_string(),
            JsonValue::Int(i64::try_from(self.seq).unwrap_or(i64::MAX)),
        );
        body.insert(
            "timestamp_ns".to_string(),
            JsonValue::Int(i64::try_from(self.timestamp_ns).unwrap_or(i64::MAX)),
        );
        let json = JsonValue::Object(body).to_canonical_json();
        let mut out = Vec::with_capacity(EVENT_SIGN_DOMAIN.len() + json.len());
        out.extend_from_slice(EVENT_SIGN_DOMAIN);
        out.extend_from_slice(json.as_bytes());
        out
    }

    pub fn sign_new(
        seed: &[u8; 32],
        peer_id: &str,
        seq: u64,
        kind: EventKind,
        timestamp_ns: u64,
        payload: BTreeMap<String, JsonValue>,
    ) -> Result<Self> {
        validate_peer_id(peer_id)?;
        if seq == 0 || seq > i64::MAX as u64 || timestamp_ns > i64::MAX as u64 {
            return Err(MeshBusError::Validation(
                "event seq must be >= 1 and integers within i64".to_string(),
            ));
        }
        if kind == EventKind::KvSnapshot {
            let _ = parse_kv_snapshot_payload_schema(&payload)?;
        }
        let payload_json = JsonValue::Object(payload.clone()).to_canonical_json();
        let payload_sha256 = encode_hex(&sha256_bytes(payload_json.as_bytes()));
        let pub_raw = ed25519_public_key_from_seed(seed);
        let pubkey_hex = encode_hex(&pub_raw);
        let mut ev = Self {
            peer_id: peer_id.to_string(),
            seq,
            kind,
            timestamp_ns,
            payload,
            payload_sha256,
            pubkey_hex,
            signature_hex: String::new(),
        };
        let msg = ev.canonical_signing_bytes();
        let sig = sign_ed25519(seed, &msg);
        ev.signature_hex = encode_hex(&sig);
        Ok(ev)
    }

    pub fn to_json(&self) -> JsonValue {
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            JsonValue::Str(EVENT_SCHEMA.to_string()),
        );
        root.insert("peer_id".to_string(), JsonValue::Str(self.peer_id.clone()));
        root.insert("seq".to_string(), JsonValue::Int(self.seq as i64));
        root.insert(
            "kind".to_string(),
            JsonValue::Str(self.kind.as_str().to_string()),
        );
        root.insert(
            "timestamp_ns".to_string(),
            JsonValue::Int(self.timestamp_ns as i64),
        );
        root.insert(
            "payload".to_string(),
            JsonValue::Object(self.payload.clone()),
        );
        root.insert(
            "payload_sha256".to_string(),
            JsonValue::Str(self.payload_sha256.clone()),
        );
        root.insert(
            "pubkey_hex".to_string(),
            JsonValue::Str(self.pubkey_hex.clone()),
        );
        root.insert(
            "signature_hex".to_string(),
            JsonValue::Str(self.signature_hex.clone()),
        );
        JsonValue::Object(root)
    }

    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| MeshBusError::Validation("event root must be object".to_string()))?;
        let allowed: BTreeSet<&str> = [
            "schema",
            "peer_id",
            "seq",
            "kind",
            "timestamp_ns",
            "payload",
            "payload_sha256",
            "pubkey_hex",
            "signature_hex",
        ]
        .into_iter()
        .collect();
        if obj.len() != allowed.len() || !obj.keys().all(|k| allowed.contains(k.as_str())) {
            return Err(MeshBusError::Validation(
                "missing or unexpected keys in signed event".to_string(),
            ));
        }
        if obj.get("schema").and_then(JsonValue::as_str) != Some(EVENT_SCHEMA) {
            return Err(MeshBusError::Validation(
                "unsupported event schema".to_string(),
            ));
        }
        let peer_id = obj
            .get("peer_id")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing peer_id".to_string()))?;
        validate_peer_id(peer_id)?;
        let seq = obj
            .get("seq")
            .and_then(JsonValue::as_u64)
            .filter(|&v| v >= 1)
            .ok_or_else(|| MeshBusError::Validation("event seq must be >= 1".to_string()))?;
        let kind_str = obj
            .get("kind")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing event kind".to_string()))?;
        let kind = EventKind::parse(kind_str)?;
        let timestamp_ns = obj
            .get("timestamp_ns")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| MeshBusError::Validation("invalid timestamp_ns".to_string()))?;
        let payload = obj
            .get("payload")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| MeshBusError::Validation("event payload must be object".to_string()))?
            .clone();
        if kind == EventKind::KvSnapshot {
            let _ = parse_kv_snapshot_payload_schema(&payload)?;
        }
        let payload_sha256 = obj
            .get("payload_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing payload_sha256".to_string()))?;
        validate_lower_hex_64(payload_sha256, "payload_sha256")?;
        let pubkey_hex = obj
            .get("pubkey_hex")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing pubkey_hex".to_string()))?;
        validate_lower_hex_64(pubkey_hex, "pubkey_hex")?;
        let signature_hex = obj
            .get("signature_hex")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing signature_hex".to_string()))?;
        if signature_hex.len() != 128
            || !signature_hex
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(MeshBusError::Validation(
                "signature_hex must be 128 lowercase hex chars".to_string(),
            ));
        }

        let expected_payload_sha = encode_hex(&sha256_bytes(
            JsonValue::Object(payload.clone())
                .to_canonical_json()
                .as_bytes(),
        ));
        if !constant_time_eq(expected_payload_sha.as_bytes(), payload_sha256.as_bytes()) {
            return Err(MeshBusError::Validation(
                "event payload_sha256 mismatch".to_string(),
            ));
        }

        Ok(Self {
            peer_id: peer_id.to_string(),
            seq,
            kind,
            timestamp_ns,
            payload,
            payload_sha256: payload_sha256.to_string(),
            pubkey_hex: pubkey_hex.to_string(),
            signature_hex: signature_hex.to_string(),
        })
    }

    pub fn verify_against_peers(&self, peers: &TrustedPeers) -> Result<()> {
        let trusted_hex = peers.peers.get(&self.peer_id).ok_or_else(|| {
            MeshBusError::Validation(format!("unknown or untrusted peer: {}", self.peer_id))
        })?;
        if !constant_time_eq(trusted_hex.as_bytes(), self.pubkey_hex.as_bytes()) {
            return Err(MeshBusError::Validation(format!(
                "event pubkey_hex does not match trusted registry for {}",
                self.peer_id
            )));
        }
        let pub_bytes = decode_hex(trusted_hex)?;
        let sig_bytes = decode_hex(&self.signature_hex)?;
        let signing_msg = self.canonical_signing_bytes();
        verify_ed25519(&pub_bytes, &signing_msg, &sig_bytes)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogEntry {
    pub log_seq: u64,
    pub prev_entry_sha256: String,
    pub entry_sha256: String,
    pub event: SignedPeerEvent,
}

impl LogEntry {
    fn compute_hash(log_seq: u64, prev_entry_sha256: &str, event: &SignedPeerEvent) -> String {
        let mut pre = BTreeMap::new();
        pre.insert("event".to_string(), event.to_json());
        pre.insert("log_seq".to_string(), JsonValue::Int(log_seq as i64));
        pre.insert(
            "prev_entry_sha256".to_string(),
            JsonValue::Str(prev_entry_sha256.to_string()),
        );
        pre.insert(
            "schema".to_string(),
            JsonValue::Str(LOG_ENTRY_SCHEMA.to_string()),
        );
        let canon = JsonValue::Object(pre).to_canonical_json();
        let mut msg = Vec::with_capacity(LOG_CHAIN_DOMAIN.len() + canon.len());
        msg.extend_from_slice(LOG_CHAIN_DOMAIN);
        msg.extend_from_slice(canon.as_bytes());
        encode_hex(&sha256_bytes(&msg))
    }

    pub fn to_json(&self) -> JsonValue {
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            JsonValue::Str(LOG_ENTRY_SCHEMA.to_string()),
        );
        root.insert("log_seq".to_string(), JsonValue::Int(self.log_seq as i64));
        root.insert(
            "prev_entry_sha256".to_string(),
            JsonValue::Str(self.prev_entry_sha256.clone()),
        );
        root.insert(
            "entry_sha256".to_string(),
            JsonValue::Str(self.entry_sha256.clone()),
        );
        root.insert("event".to_string(), self.event.to_json());
        JsonValue::Object(root)
    }

    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| MeshBusError::Validation("log entry must be object".to_string()))?;
        let allowed: BTreeSet<&str> = [
            "schema",
            "log_seq",
            "prev_entry_sha256",
            "entry_sha256",
            "event",
        ]
        .into_iter()
        .collect();
        if obj.len() != allowed.len() || !obj.keys().all(|k| allowed.contains(k.as_str())) {
            return Err(MeshBusError::Validation(
                "missing or unexpected keys in log entry".to_string(),
            ));
        }
        if obj.get("schema").and_then(JsonValue::as_str) != Some(LOG_ENTRY_SCHEMA) {
            return Err(MeshBusError::Validation(
                "unsupported log entry schema".to_string(),
            ));
        }
        let log_seq = obj
            .get("log_seq")
            .and_then(JsonValue::as_u64)
            .filter(|&v| v >= 1)
            .ok_or_else(|| MeshBusError::Validation("log_seq must be >= 1".to_string()))?;
        let prev_entry_sha256 = obj
            .get("prev_entry_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing prev_entry_sha256".to_string()))?;
        validate_lower_hex_64(prev_entry_sha256, "prev_entry_sha256")?;
        let entry_sha256 = obj
            .get("entry_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing entry_sha256".to_string()))?;
        validate_lower_hex_64(entry_sha256, "entry_sha256")?;
        let ev_val = obj
            .get("event")
            .ok_or_else(|| MeshBusError::Validation("missing event in log entry".to_string()))?;
        let event = SignedPeerEvent::from_json(ev_val)?;
        let expected_hash = Self::compute_hash(log_seq, prev_entry_sha256, &event);
        if !constant_time_eq(expected_hash.as_bytes(), entry_sha256.as_bytes()) {
            return Err(MeshBusError::Validation(
                "log entry hash chain mismatch".to_string(),
            ));
        }
        Ok(Self {
            log_seq,
            prev_entry_sha256: prev_entry_sha256.to_string(),
            entry_sha256: entry_sha256.to_string(),
            event,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogState {
    pub entry_count: u64,
    pub head_entry_sha256: String,
    pub peer_last_seq: BTreeMap<String, u64>,
}

impl Default for LogState {
    fn default() -> Self {
        Self {
            entry_count: 0,
            head_entry_sha256: GENESIS_HASH_HEX.to_string(),
            peer_last_seq: BTreeMap::new(),
        }
    }
}

impl LogState {
    pub fn to_json(&self) -> JsonValue {
        let mut seqs = BTreeMap::new();
        for (k, &v) in &self.peer_last_seq {
            seqs.insert(k.clone(), JsonValue::Int(v as i64));
        }
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_string(),
            JsonValue::Str(LOG_STATE_SCHEMA.to_string()),
        );
        root.insert(
            "entry_count".to_string(),
            JsonValue::Int(self.entry_count as i64),
        );
        root.insert(
            "head_entry_sha256".to_string(),
            JsonValue::Str(self.head_entry_sha256.clone()),
        );
        root.insert("peer_last_seq".to_string(), JsonValue::Object(seqs));
        JsonValue::Object(root)
    }

    pub fn from_json(val: &JsonValue) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| MeshBusError::Validation("log_state must be object".to_string()))?;
        let allowed: BTreeSet<&str> = [
            "schema",
            "entry_count",
            "head_entry_sha256",
            "peer_last_seq",
        ]
        .into_iter()
        .collect();
        if obj.len() != allowed.len() || !obj.keys().all(|k| allowed.contains(k.as_str())) {
            return Err(MeshBusError::Validation(
                "unexpected keys in log_state".to_string(),
            ));
        }
        if obj.get("schema").and_then(JsonValue::as_str) != Some(LOG_STATE_SCHEMA) {
            return Err(MeshBusError::Validation(
                "unsupported log_state schema".to_string(),
            ));
        }
        let entry_count = obj
            .get("entry_count")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| MeshBusError::Validation("invalid entry_count".to_string()))?;
        let head_entry_sha256 = obj
            .get("head_entry_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MeshBusError::Validation("missing head_entry_sha256".to_string()))?;
        validate_lower_hex_64(head_entry_sha256, "head_entry_sha256")?;
        let pmap = obj
            .get("peer_last_seq")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                MeshBusError::Validation("peer_last_seq must be object".to_string())
            })?;
        let mut peer_last_seq = BTreeMap::new();
        for (pid, s_val) in pmap {
            validate_peer_id(pid)?;
            let s = s_val
                .as_u64()
                .filter(|&v| v >= 1)
                .ok_or_else(|| MeshBusError::Validation("invalid peer last seq".to_string()))?;
            peer_last_seq.insert(pid.clone(), s);
        }
        Ok(Self {
            entry_count,
            head_entry_sha256: head_entry_sha256.to_string(),
            peer_last_seq,
        })
    }
}

fn peers_path(bus_dir: &Path) -> PathBuf {
    bus_dir.join("peers.json")
}

fn events_log_path(bus_dir: &Path) -> PathBuf {
    bus_dir.join("events.jsonl")
}

fn log_state_path(bus_dir: &Path) -> PathBuf {
    bus_dir.join("log_state.json")
}

fn load_trusted_peers_unlocked(checked_dir: &Path) -> Result<TrustedPeers> {
    let p = peers_path(checked_dir);
    if fs::symlink_metadata(&p).is_err() {
        validate_path_no_symlinks(&p)?;
        return Ok(TrustedPeers::default());
    }
    let raw = read_regular_nofollow(&p, MAX_JSON_BYTES)?;
    let txt = std::str::from_utf8(&raw)
        .map_err(|_| MeshBusError::Validation("peers.json not valid UTF-8".to_string()))?;
    TrustedPeers::from_json(&strict_json_parse(txt)?)
}

pub fn load_trusted_peers(bus_dir: &Path) -> Result<TrustedPeers> {
    let checked = validate_path_no_symlinks(bus_dir)?;
    let _lock = acquire_dir_lock_shared_if_exists(&checked, MESH_LOCK_NAME)?;
    load_trusted_peers_unlocked(&checked)
}

pub fn register_peer(bus_dir: &Path, peer_id: &str, pubkey_hex_or_spki: &str) -> Result<String> {
    enforce_writable("peer register")?;
    validate_peer_id(peer_id)?;
    let pk_raw_bytes = decode_hex(pubkey_hex_or_spki)?;
    let pk_32 = decode_ed25519_public_key_bytes(&pk_raw_bytes)?;
    let canonical_hex = encode_hex(&pk_32);

    let checked = ensure_dir_secure(bus_dir)?;
    let _lock = acquire_dir_lock_exclusive(&checked, MESH_LOCK_NAME)?;
    let mut reg = load_trusted_peers_unlocked(&checked)?;
    if let Some(existing_pk) = reg.peers.get(peer_id) {
        if constant_time_eq(existing_pk.as_bytes(), canonical_hex.as_bytes()) {
            return Ok(canonical_hex);
        }
        return Err(MeshBusError::Validation(format!(
            "conflicting pubkey_hex re-registration refused for existing peer {peer_id}"
        )));
    }
    reg.peers.insert(peer_id.to_string(), canonical_hex.clone());
    let payload = format!("{}\n", reg.to_json().to_canonical_json());
    if payload.len() > MAX_JSON_BYTES {
        return Err(MeshBusError::Validation("peer registry size limit".into()));
    }
    write_atomic_0600_nofollow(&peers_path(&checked), payload.as_bytes())?;
    Ok(canonical_hex)
}

fn load_and_verify_log_unlocked(
    checked: &Path,
) -> Result<(TrustedPeers, Vec<LogEntry>, LogState, bool)> {
    let peers = load_trusted_peers_unlocked(checked)?;
    let ev_p = events_log_path(checked);
    let st_p = log_state_path(checked);

    let ev_exists = fs::symlink_metadata(&ev_p).is_ok();
    let st_exists = fs::symlink_metadata(&st_p).is_ok();
    validate_path_no_symlinks(&ev_p)?;
    validate_path_no_symlinks(&st_p)?;

    if !ev_exists && !st_exists {
        return Ok((peers, Vec::new(), LogState::default(), false));
    }
    if ev_exists && !st_exists {
        return Err(MeshBusError::Validation(
            "events.jsonl exists without log_state.json".to_string(),
        ));
    }
    if !ev_exists && st_exists {
        let st_raw = read_regular_nofollow(&st_p, MAX_JSON_BYTES)?;
        let st_txt = std::str::from_utf8(&st_raw)
            .map_err(|_| MeshBusError::Validation("log_state not UTF-8".to_string()))?;
        let st = LogState::from_json(&strict_json_parse(st_txt)?)?;
        if st.entry_count != 0 || st.head_entry_sha256 != GENESIS_HASH_HEX {
            return Err(MeshBusError::Validation(
                "log_state indicates non-empty log but events.jsonl missing".to_string(),
            ));
        }
        return Ok((peers, Vec::new(), st, false));
    }

    let ev_raw = read_regular_nofollow(&ev_p, MAX_JSON_BYTES)?;
    let ev_txt = std::str::from_utf8(&ev_raw)
        .map_err(|_| MeshBusError::Validation("events.jsonl not valid UTF-8".to_string()))?;
    let st_raw = read_regular_nofollow(&st_p, MAX_JSON_BYTES)?;
    let st_txt = std::str::from_utf8(&st_raw)
        .map_err(|_| MeshBusError::Validation("log_state.json not valid UTF-8".to_string()))?;
    let recorded_state = LogState::from_json(&strict_json_parse(st_txt)?)?;

    let mut entries = Vec::new();
    let mut expected_prev = GENESIS_HASH_HEX.to_string();
    let mut expected_seq = 1u64;
    let mut derived_peer_seq: BTreeMap<String, u64> = BTreeMap::new();
    let mut prefix_head_at_k: Option<String> = if recorded_state.entry_count == 0 {
        Some(GENESIS_HASH_HEX.to_string())
    } else {
        None
    };
    let mut prefix_peer_seq_at_k: Option<BTreeMap<String, u64>> =
        if recorded_state.entry_count == 0 {
            Some(BTreeMap::new())
        } else {
            None
        };

    for line in ev_txt.lines() {
        if line.is_empty() {
            continue;
        }
        let entry = LogEntry::from_json(&strict_json_parse(line)?)?;
        if entry.log_seq != expected_seq {
            return Err(MeshBusError::Validation(format!(
                "log_seq discontinuity: expected {expected_seq}, got {}",
                entry.log_seq
            )));
        }
        if !constant_time_eq(entry.prev_entry_sha256.as_bytes(), expected_prev.as_bytes()) {
            return Err(MeshBusError::Validation(
                "log prev_entry_sha256 discontinuity".to_string(),
            ));
        }
        entry.event.verify_against_peers(&peers)?;
        let last_p = derived_peer_seq
            .get(&entry.event.peer_id)
            .copied()
            .unwrap_or(0);
        if entry.event.seq <= last_p {
            return Err(MeshBusError::Validation(format!(
                "replayed or out-of-order seq {} for peer {}",
                entry.event.seq, entry.event.peer_id
            )));
        }
        derived_peer_seq.insert(entry.event.peer_id.clone(), entry.event.seq);
        expected_prev = entry.entry_sha256.clone();
        expected_seq = expected_seq
            .checked_add(1)
            .ok_or_else(|| MeshBusError::Validation("log_seq overflow".to_string()))?;
        entries.push(entry);
        if (entries.len() as u64) == recorded_state.entry_count {
            prefix_head_at_k = Some(expected_prev.clone());
            prefix_peer_seq_at_k = Some(derived_peer_seq.clone());
        }
    }

    if recorded_state.entry_count == entries.len() as u64
        && constant_time_eq(
            recorded_state.head_entry_sha256.as_bytes(),
            expected_prev.as_bytes(),
        )
        && recorded_state.peer_last_seq == derived_peer_seq
    {
        return Ok((peers, entries, recorded_state, false));
    }

    // Reconcile ONLY single-entry in-flight lag matching an exact committed prefix.
    if recorded_state.entry_count.saturating_add(1) == entries.len() as u64 {
        if let (Some(p_head), Some(p_seq)) = (prefix_head_at_k, prefix_peer_seq_at_k) {
            if constant_time_eq(
                recorded_state.head_entry_sha256.as_bytes(),
                p_head.as_bytes(),
            ) && recorded_state.peer_last_seq == p_seq
            {
                let reconciled = LogState {
                    entry_count: entries.len() as u64,
                    head_entry_sha256: expected_prev,
                    peer_last_seq: derived_peer_seq,
                };
                return Ok((peers, entries, reconciled, true));
            }
        }
    }

    Err(MeshBusError::Validation(
        "events.jsonl does not match recorded log_state.json".to_string(),
    ))
}

pub fn load_and_verify_log(bus_dir: &Path) -> Result<(TrustedPeers, Vec<LogEntry>, LogState)> {
    let checked = validate_path_no_symlinks(bus_dir)?;
    let _lock = acquire_dir_lock_shared_if_exists(&checked, MESH_LOCK_NAME)?;
    let (peers, entries, state, _) = load_and_verify_log_unlocked(&checked)?;
    Ok((peers, entries, state))
}

pub fn unix_time_ns() -> Result<u64> {
    std::time::UNIX_EPOCH.elapsed().ok()
        .and_then(|d| u64::try_from(d.as_nanos()).ok())
        .filter(|&ns| ns <= i64::MAX as u64)
        .ok_or_else(|| MeshBusError::Validation("invalid system time".into()))
}

// Check wall time only at admission. Historical signatures remain verifiable.
fn check_freshness(event: &SignedPeerEvent) -> Result<()> {
    const SKEW_NS: u64 = 300_000_000_000;
    if unix_time_ns()?.abs_diff(event.timestamp_ns) > SKEW_NS {
        return Err(MeshBusError::Validation("event outside five minute clock window".into()));
    }
    Ok(())
}

pub fn append_signed_event(bus_dir: &Path, event: &SignedPeerEvent) -> Result<LogEntry> {
    enforce_writable("event append")?;
    check_freshness(event)?;
    if event.seq == 0 || event.seq > i64::MAX as u64 {
        return Err(MeshBusError::Validation("invalid event sequence".into()));
    }
    let checked = ensure_dir_secure(bus_dir)?;
    let _lock = acquire_dir_lock_exclusive(&checked, MESH_LOCK_NAME)?;
    let (peers, mut entries, mut state, needs_reconcile) =
        load_and_verify_log_unlocked(&checked)?;

    if needs_reconcile {
        let rec_payload = format!("{}\n", state.to_json().to_canonical_json());
        write_atomic_0600_nofollow(&log_state_path(&checked), rec_payload.as_bytes())?;
    }

    event.verify_against_peers(&peers)?;
    check_freshness(event)?;
    let prev_seq = state.peer_last_seq.get(&event.peer_id).copied().unwrap_or(0);
    if event.seq <= prev_seq {
        return Err(MeshBusError::Validation(format!(
            "replay rejected for peer {}: seq {} <= last {}",
            event.peer_id, event.seq, prev_seq
        )));
    }

    let next_log_seq = state
        .entry_count
        .checked_add(1)
        .ok_or_else(|| MeshBusError::Validation("log entry_count overflow".to_string()))?;
    let prev_hash = state.head_entry_sha256.clone();
    let entry_sha256 = LogEntry::compute_hash(next_log_seq, &prev_hash, event);
    let new_entry = LogEntry {
        log_seq: next_log_seq,
        prev_entry_sha256: prev_hash,
        entry_sha256: entry_sha256.clone(),
        event: event.clone(),
    };
    entries.push(new_entry.clone());

    let ev_p = events_log_path(&checked);
    let prev_events_bytes = if fs::symlink_metadata(&ev_p).is_ok() {
        Some(read_regular_nofollow(&ev_p, MAX_JSON_BYTES)?)
    } else {
        None
    };

    let mut log_bytes = String::new();
    for item in &entries {
        log_bytes.push_str(&item.to_json().to_canonical_json());
        log_bytes.push('\n');
    }
    state.entry_count = next_log_seq;
    state.head_entry_sha256 = entry_sha256;
    state
        .peer_last_seq
        .insert(event.peer_id.clone(), event.seq);
    let st_payload = format!("{}\n", state.to_json().to_canonical_json());
    if log_bytes.len() > MAX_JSON_BYTES || st_payload.len() > MAX_JSON_BYTES {
        return Err(MeshBusError::Validation("event log size limit".into()));
    }
    let st_p = log_state_path(&checked);
    if fs::symlink_metadata(&st_p).is_err() {
        let genesis_st = format!("{}\n", LogState::default().to_json().to_canonical_json());
        write_atomic_0600_nofollow(&st_p, genesis_st.as_bytes())?;
    }

    write_atomic_0600_nofollow(&ev_p, log_bytes.as_bytes())?;
    #[cfg(test)]
    if TEST_ABORT_AFTER_EVENTS.with(std::cell::Cell::get) {
        return Err(MeshBusError::Io(
            "injected test stop after events.jsonl".to_string(),
        ));
    }

    if let Err(err) = write_atomic_0600_nofollow(&log_state_path(&checked), st_payload.as_bytes()) {
        if let Some(orig) = prev_events_bytes {
            let _ = write_atomic_0600_nofollow(&ev_p, &orig);
        } else {
            let _ = remove_file_nofollow(&ev_p);
        }
        return Err(err);
    }

    Ok(new_entry)
}

pub fn parse_kv_snapshot_payload_schema(
    payload: &BTreeMap<String, JsonValue>,
) -> Result<(String, String, Vec<u32>, Option<String>)> {
    let prefix_sha = payload
        .get("prefix_sha")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            MeshBusError::Validation("kv_snapshot payload missing string prefix_sha".to_string())
        })?;
    validate_lower_hex_64(prefix_sha, "kv_snapshot.prefix_sha")?;

    let model_sha = payload
        .get("model_sha256")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            MeshBusError::Validation("kv_snapshot payload missing string model_sha256".to_string())
        })?;
    validate_lower_hex_64(model_sha, "kv_snapshot.model_sha256")?;

    let tok_arr = payload
        .get("token_ids")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            MeshBusError::Validation("kv_snapshot payload missing token_ids array".to_string())
        })?;
    if tok_arr.is_empty() {
        return Err(MeshBusError::Validation(
            "kv_snapshot payload token_ids must not be empty".to_string(),
        ));
    }
    let mut token_ids = Vec::with_capacity(tok_arr.len());
    for item in tok_arr {
        let v = item
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| {
                MeshBusError::Validation("invalid u32 token_id in kv_snapshot".to_string())
            })?;
        token_ids.push(v);
    }

    let blob_payload_sha = if let Some(val) = payload.get("blob_payload_sha256") {
        let s = val.as_str().ok_or_else(|| {
            MeshBusError::Validation(
                "kv_snapshot blob_payload_sha256 must be a string when present".to_string(),
            )
        })?;
        validate_lower_hex_64(s, "kv_snapshot.blob_payload_sha256")?;
        Some(s.to_string())
    } else {
        None
    };

    Ok((
        prefix_sha.to_string(),
        model_sha.to_string(),
        token_ids,
        blob_payload_sha,
    ))
}

pub fn verify_kv_snapshot_payload(store_dir: &Path, event: &SignedPeerEvent) -> Result<()> {
    if event.kind != EventKind::KvSnapshot {
        return Ok(());
    }
    let (prefix_sha, model_sha, token_ids, exp_payload_sha_opt) =
        parse_kv_snapshot_payload_schema(&event.payload)?;
    let blob = verify_and_read_kv(store_dir, &prefix_sha, &model_sha, &token_ids, false)?;
    if let Some(exp_payload_sha) = exp_payload_sha_opt {
        if !constant_time_eq(
            blob.payload_sha256.as_bytes(),
            exp_payload_sha.as_bytes(),
        ) {
            return Err(MeshBusError::Validation(
                "kv_snapshot blob_payload_sha256 mismatch".to_string(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_peer_id_kind_and_event_schema_checks() {
        assert!(validate_peer_id("node-1.prod_01").is_ok());
        assert_eq!(validate_peer_id("").unwrap_err().exit_code(), 65);
        assert_eq!(validate_peer_id("..").unwrap_err().exit_code(), 65);
        assert_eq!(validate_peer_id("a/b").unwrap_err().exit_code(), 65);

        assert_eq!(EventKind::parse("kv_snapshot").unwrap(), EventKind::KvSnapshot);
        assert_eq!(EventKind::parse("skill_delta").unwrap(), EventKind::SkillDelta);
        assert_eq!(EventKind::parse("docset_attach").unwrap(), EventKind::DocsetAttach);
        assert_eq!(
            EventKind::parse("compute_shard_ready").unwrap(),
            EventKind::ComputeShardReady
        );
        assert_eq!(EventKind::parse("bad_kind").unwrap_err().exit_code(), 65);

        let bad_ev = strict_json_parse("{}").unwrap();
        assert_eq!(SignedPeerEvent::from_json(&bad_ev).unwrap_err().exit_code(), 65);
    }

    #[test]
    fn unit_first_append_interruption_recovers_via_genesis_checkpoint() {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let bus = base.join(format!("augur_first_append_{}", std::process::id()));
        let _ = fs::remove_dir_all(&bus);
        fs::create_dir_all(&bus).unwrap();

        let prev_gate = std::env::var_os("AUG_READONLY_GATE");
        std::env::remove_var("AUG_READONLY_GATE");

        let seed = [0x42u8; 32];
        let pk_hex = encode_hex(&ed25519_public_key_from_seed(&seed));
        register_peer(&bus, "alpha", &pk_hex).unwrap();
        let ev1 = SignedPeerEvent::sign_new(
            &seed,
            "alpha",
            1,
            EventKind::SkillDelta,
            unix_time_ns().unwrap(),
            BTreeMap::new(),
        )
        .unwrap();
        let ev2 = SignedPeerEvent::sign_new(
            &seed,
            "alpha",
            2,
            EventKind::SkillDelta,
            unix_time_ns().unwrap(),
            BTreeMap::new(),
        )
        .unwrap();

        TEST_ABORT_AFTER_EVENTS.with(|f| f.set(true));
        let stop_res = append_signed_event(&bus, &ev1);
        TEST_ABORT_AFTER_EVENTS.with(|f| f.set(false));
        assert!(stop_res.is_err());

        // Read-only verify passes & preserves genesis checkpoint + event 1
        std::env::set_var("AUG_READONLY_GATE", "1");
        let (_, ro_entries, ro_state) = load_and_verify_log(&bus).unwrap();
        assert_eq!(ro_entries.len(), 1);
        assert_eq!(ro_state.entry_count, 1);

        // Retry ev1 reconciles checkpoint -> refuses duplicate seq=1 cleanly rc=65, then ev2 succeeds
        std::env::remove_var("AUG_READONLY_GATE");
        assert_eq!(append_signed_event(&bus, &ev1).unwrap_err().exit_code(), 65);
        append_signed_event(&bus, &ev2).unwrap();
        let (_, final_entries, _) = load_and_verify_log(&bus).unwrap();
        assert_eq!(final_entries.len(), 2);

        // Unexplained missing log_state.json on an existing log still fails closed rc=65
        fs::remove_file(bus.join("log_state.json")).unwrap();
        assert_eq!(load_and_verify_log(&bus).unwrap_err().exit_code(), 65);

        match prev_gate {
            Some(v) => std::env::set_var("AUG_READONLY_GATE", v),
            None => std::env::remove_var("AUG_READONLY_GATE"),
        }
        let _ = fs::remove_dir_all(&bus);
    }
}
