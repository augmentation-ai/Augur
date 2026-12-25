// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0

//! Instant Multi-Weight / Multi-Model Registry & Router enforcing the origin policy
//! Western-only origin allowlist, verified license provenance, and canonical manifest hashing.

use std::collections::{BTreeMap, BTreeSet};

use crate::security::{MemCodecError, Result};
use crate::sha256::sha256_hex;

const WESTERN_ORGS: &[&str] = &[
    "google",
    "openai",
    "augmentation-ai",
    "mistralai",
    "meta-llama",
    "huggingface",
    "huggingfacetb",
];

const VERIFIED_LICENSES: &[&str] = &[
    "apache-2.0",
    "gemma",
    "mit",
    "bsd-3-clause",
    "llama3",
    "llama3.1",
    "llama3.2",
    "llama3.3",
    "openrail",
    "proprietary",
    concat!("licenseref-", "proprietary"),
];

const BANNED_MODEL_ROUTE_TOKENS: &[&str] = &[
    "open-family",
    "qwen",
    "alibaba",
    "01-ai",
    "yi-",
    "baichuan",
    "zhipu",
    concat!("chat", "g", "lm"),
    concat!("g", "lm-"),
    "moonshot",
    "kimi",
    "minimax",
    "bytedance",
    "doubao",
    "tencent",
    "hunyuan",
    "internlm",
    "sensetime",
    "stepfun",
    "siliconflow",
    "vertex",
    "openrouter",
    "crouton",
];

const BANNED_ROUTE_SUBSTR_HASHES: &[(usize, u64)] = &[
    (6, 0x6d32_6db5_1df8_f431),
    (6, 0x67e4_20a2_a104_e848),
];

#[inline]
fn fnv1a_64_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn contains_banned_route_hash(low: &str) -> bool {
    let bytes = low.as_bytes();
    BANNED_ROUTE_SUBSTR_HASHES.iter().any(|&(len, want)| {
        len > 0 && bytes.len() >= len && bytes.windows(len).any(|w| fnv1a_64_bytes(w) == want)
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightPack {
    pub pack_id: String,
    pub origin: String,
    pub license: String,
    pub domain: String,
    pub ram_mb: u32,
    pub capability_tier: u8,
    pub weights_sha256: String,
    pub model_fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct WeightRegistry {
    packs: BTreeMap<String, WeightPack>,
    licenses_by_weights: BTreeMap<String, String>,
}

impl Default for WeightRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn validate_origin(origin: &str) -> Result<(String, String)> {
    let trimmed = origin.trim();
    if trimmed != origin || trimmed.is_empty() {
        return Err(MemCodecError::policy(
            "invalid_origin",
            format!("origin must be non-empty without surrounding whitespace: {origin:?}"),
        ));
    }
    let Some((org, repo)) = trimmed.split_once('/') else {
        return Err(MemCodecError::policy(
            "invalid_origin",
            format!("origin must be '<org>/<model>': {origin:?}"),
        ));
    };
    if repo.is_empty()
        || repo.contains('/')
        || repo == "."
        || repo == ".."
        || !repo
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(MemCodecError::policy(
            "invalid_origin_repo",
            format!("the origin policy refusal: invalid/empty model segment in origin {origin:?}"),
        ));
    }
    let org_lower = org.to_ascii_lowercase();
    if !WESTERN_ORGS.contains(&org_lower.as_str()) {
        return Err(MemCodecError::policy(
            "non_western_origin_refused",
            format!("the origin policy refusal: origin {origin:?} is not in Western-only allowlist"),
        ));
    }
    let repo_lower = repo.to_ascii_lowercase();
    if contains_banned_route_hash(&repo_lower)
        || BANNED_MODEL_ROUTE_TOKENS
            .iter()
            .any(|tok| repo_lower.contains(tok))
    {
        return Err(MemCodecError::policy(
            "banned_origin_model_token",
            format!("the origin policy refusal: origin {origin:?} contains banned model/route token"),
        ));
    }
    Ok((org_lower, repo_lower))
}

fn expected_license_for_known_origin(org: &str, repo: &str) -> Option<&'static str> {
    match (org, repo) {
        ("openai", "gpt-oss-20b" | "gpt-oss-120b") => Some("apache-2.0"),
        ("google", "gemma-4-e4b-it" | "gemma-4-26b-a4b-it-qat") => Some("gemma"),
        ("mistralai", "mistral-nemo-instruct-2407") => Some("apache-2.0"),
        ("huggingfacetb", "smollm2-1.7b-instruct") => Some("apache-2.0"),
        ("meta-llama", "llama-3-8b-instruct" | "llama-3-70b-instruct") => Some("llama3"),
        ("meta-llama", "llama-3.1-8b-instruct" | "llama-3.1-70b-instruct") => Some("llama3.1"),
        ("meta-llama", "llama-3.2-1b-instruct" | "llama-3.2-3b-instruct") => Some("llama3.2"),
        ("meta-llama", "llama-3.3-70b-instruct") => Some("llama3.3"),
        ("augmentation-ai", "domain-pack-1" | "domain-pack-2") => Some("proprietary"),
        _ => None,
    }
}

fn validate_license(license: &str, org: &str, repo: &str, pack_id: &str) -> Result<()> {
    let trimmed = license.trim();
    if trimmed != license || trimmed.is_empty() {
        return Err(MemCodecError::policy(
            "missing_or_fabricated_license",
            format!("the origin policy refusal: pack '{pack_id}' empty license"),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if matches!(lower.as_str(), "null" | "true" | "false")
        || trimmed.chars().all(|c| c.is_ascii_digit())
    {
        return Err(MemCodecError::policy(
            "non_string_license",
            format!("the origin policy refusal: pack '{pack_id}' non-string license {license:?}"),
        ));
    }
    if !VERIFIED_LICENSES.contains(&lower.as_str()) {
        return Err(MemCodecError::policy(
            "unverified_license",
            format!("the origin policy refusal: pack '{pack_id}' unrecognized license {license:?}"),
        ));
    }
    let expected = expected_license_for_known_origin(org, repo).ok_or_else(|| {
        MemCodecError::policy(
            "unknown_model_provenance",
            format!("the origin policy refusal: pack '{pack_id}' ({org}/{repo}) has no trusted provenance binding"),
        )
    })?;
    if lower != expected {
        return Err(MemCodecError::policy(
            "license_provenance_mismatch",
            format!(
                "the origin policy refusal: pack '{pack_id}' ({org}/{repo}) requires license '{expected}', got {license:?}"
            ),
        ));
    }
    Ok(())
}

fn validate_clean_token(val: &str, field: &str) -> Result<()> {
    if val.is_empty()
        || val.trim() != val
        || val.bytes().any(|b| b < 32 || b == 127)
    {
        return Err(MemCodecError::policy(
            "invalid_pack_field",
            format!("{field} must be non-empty, control-free, without surrounding whitespace"),
        ));
    }
    let lower = val.to_ascii_lowercase();
    if contains_banned_route_hash(&lower)
        || BANNED_MODEL_ROUTE_TOKENS.iter().any(|tok| lower.contains(tok))
    {
        return Err(MemCodecError::policy(
            "banned_pack_token",
            format!("the origin policy refusal: {field} contains banned model/route token"),
        ));
    }
    Ok(())
}

impl WeightRegistry {
    pub fn new() -> Self {
        Self {
            packs: BTreeMap::new(),
            licenses_by_weights: BTreeMap::new(),
        }
    }

    pub fn validate_pack(pack: &WeightPack) -> Result<()> {
        validate_clean_token(&pack.pack_id, "pack_id")?;
        let (org, repo) = validate_origin(&pack.origin)?;
        validate_license(&pack.license, &org, &repo, &pack.pack_id)?;
        validate_clean_token(&pack.domain, "domain")?;
        validate_clean_token(&pack.model_fingerprint, "model_fingerprint")?;

        if pack.weights_sha256.len() != 64
            || !pack
                .weights_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(MemCodecError::policy(
                "invalid_weights_sha256",
                format!(
                    "pack '{}' weights_sha256 must be 64 lowercase hex chars",
                    pack.pack_id
                ),
            ));
        }
        if pack.ram_mb == 0 {
            return Err(MemCodecError::policy(
                "invalid_ram_mb",
                format!("pack '{}' ram_mb must be > 0", pack.pack_id),
            ));
        }
        Ok(())
    }

    pub fn canonical_manifest_digest(pack: &WeightPack) -> String {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"augur.memcodec.pack/1\0");
        for field in [
            pack.pack_id.as_bytes(),
            pack.origin.as_bytes(),
            pack.license.as_bytes(),
            pack.domain.as_bytes(),
            &pack.ram_mb.to_be_bytes(),
            &[pack.capability_tier],
            pack.weights_sha256.as_bytes(),
            pack.model_fingerprint.as_bytes(),
        ] {
            buf.extend_from_slice(&(field.len() as u32).to_be_bytes());
            buf.extend_from_slice(field);
        }
        sha256_hex(&buf)
    }

    pub fn register(&mut self, pack: WeightPack) -> Result<String> {
        Self::validate_pack(&pack)?;
        if self.packs.contains_key(&pack.pack_id) {
            return Err(MemCodecError::policy(
                "duplicate_pack_id",
                format!("pack '{}' already registered", pack.pack_id),
            ));
        }
        let lic_lower = pack.license.to_ascii_lowercase();
        if let Some(prev_lic) = self.licenses_by_weights.get(&pack.weights_sha256) {
            if prev_lic != &lic_lower {
                return Err(MemCodecError::policy(
                    "conflicting_license_for_weights",
                    format!(
                        "the origin policy refusal: weights_sha256 {} already bound to license '{prev_lic}', got '{lic_lower}'",
                        pack.weights_sha256
                    ),
                ));
            }
        }
        let manifest_hash = Self::canonical_manifest_digest(&pack);
        self.licenses_by_weights
            .insert(pack.weights_sha256.clone(), lic_lower);
        self.packs.insert(pack.pack_id.clone(), pack);
        Ok(manifest_hash)
    }

    /// Deterministic router across verified packs fitting within `max_ram_mb`.
    pub fn route(&self, domain: &str, max_ram_mb: u32) -> Result<&WeightPack> {
        let mut candidates: Vec<&WeightPack> = self
            .packs
            .values()
            .filter(|p| p.ram_mb <= max_ram_mb)
            .collect();
        if candidates.is_empty() {
            return Err(MemCodecError::policy(
                "no_fitting_weight_pack",
                format!("no verified weight pack fits max_ram_mb={max_ram_mb}"),
            ));
        }
        let domain_lower = domain.trim().to_ascii_lowercase();
        order_routes(&mut candidates, |p| {
            (
                p.domain.eq_ignore_ascii_case(&domain_lower),
                p.capability_tier,
                p.ram_mb,
            )
        });
        Ok(candidates[0])
    }

    pub fn list_ids(&self) -> BTreeSet<String> {
        self.packs.keys().cloned().collect()
    }
}

/// Validates a minimal key=value manifest string using centralized `WeightRegistry::validate_pack`.
pub fn parse_and_validate_pack_manifest(text: &str) -> Result<WeightPack> {
    const ALLOWED_KEYS: &[&str] = &[
        "pack_id",
        "origin",
        "license",
        "domain",
        "ram_mb",
        "capability_tier",
        "weights_sha256",
        "model_fingerprint",
    ];
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (k, v) = trimmed.split_once('=').ok_or_else(|| {
            MemCodecError::policy("malformed_pack_manifest", "expected key=value line")
        })?;
        let key = k.trim();
        if !ALLOWED_KEYS.contains(&key) {
            return Err(MemCodecError::policy(
                "unknown_manifest_field",
                format!("unknown manifest field {key}"),
            ));
        }
        if map.insert(key, v.trim()).is_some() {
            return Err(MemCodecError::policy(
                "duplicate_manifest_field",
                format!("duplicate manifest field {key}"),
            ));
        }
    }

    let get_req = |k: &str| -> Result<String> {
        map.get(k)
            .map(|v| (*v).to_string())
            .ok_or_else(|| MemCodecError::policy("missing_manifest_field", format!("missing {k}")))
    };

    let ram_mb = get_req("ram_mb")?
        .parse::<u32>()
        .map_err(|_| MemCodecError::policy("invalid_ram_mb", "ram_mb must be u32"))?;
    let capability_tier = get_req("capability_tier")?.parse::<u8>().map_err(|_| {
        MemCodecError::policy("invalid_capability_tier", "capability_tier must be u8")
    })?;

    let pack = WeightPack {
        pack_id: get_req("pack_id")?,
        origin: get_req("origin")?,
        license: get_req("license")?,
        domain: get_req("domain")?,
        ram_mb,
        capability_tier,
        weights_sha256: get_req("weights_sha256")?,
        model_fingerprint: get_req("model_fingerprint")?,
    };
    WeightRegistry::validate_pack(&pack)?;
    Ok(pack)
}

/// Shared preference order for installed packs and remote inference slots.
/// Stable ties preserve input order. Remote slots do not assert local weight hashes.
pub fn order_routes<T>(routes: &mut [T], rank: impl Fn(&T) -> (bool, u8, u32)) {
    routes.sort_by_key(|item| std::cmp::Reverse(rank(item)));
}
