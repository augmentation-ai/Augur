// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Elastic N-node VPQN / KV Bus / AugShell capability card registry,
//! contributor vs viewer_only role enforcement, and SSRF endpoint verification.

use crate::security::{redact_secrets, validate_endpoint_ssrf_safe, JsonValue};
use crate::{MonolithError, Result};
use std::collections::BTreeMap;

pub const SCHEMA_CAPABILITY_CARD: &str = "augur.mesh-capability-card/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRole {
    Contributor,
    ViewerOnly,
}

impl MeshRole {
    pub fn as_str(self) -> &'static str {
        match self {
            MeshRole::Contributor => "contributor",
            MeshRole::ViewerOnly => "viewer_only",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CapabilityCard {
    pub node_id: String,
    pub role: MeshRole,
    pub endpoint_url: String,
    pub max_qps: u32,
    pub kv_write_allowed: bool,
    pub offload_allowed: bool,
}

#[derive(Debug, Default)]
pub struct MeshRegistry {
    pub cards: BTreeMap<String, CapabilityCard>,
}

impl MeshRegistry {
    /// Register a peer card enforcing SSRF rails, secret scrubbing, and strict viewer_only isolation.
    pub fn register_card(
        &mut self,
        node_id: &str,
        role: MeshRole,
        endpoint_url: &str,
        max_qps: u32,
        kv_write_requested: bool,
        offload_requested: bool,
    ) -> Result<CapabilityCard> {
        let (clean_id, red) = redact_secrets(node_id.trim());
        if clean_id.is_empty() || red > 0 {
            return Err(MonolithError::policy_blocked(
                "invalid or secret-containing node_id",
            ));
        }
        let validated_url = validate_endpoint_ssrf_safe(endpoint_url, false)?;

        // viewer_only nodes strictly receive ZERO compute offload and ZERO KV writes
        let (kv_write_allowed, offload_allowed) = match role {
            MeshRole::Contributor => (kv_write_requested, offload_requested),
            MeshRole::ViewerOnly => (false, false),
        };
        let card = CapabilityCard {
            node_id: clean_id.clone(),
            role,
            endpoint_url: validated_url,
            max_qps: if role == MeshRole::ViewerOnly {
                0
            } else {
                max_qps
            },
            kv_write_allowed,
            offload_allowed,
        };
        self.cards.insert(clean_id, card.clone());
        Ok(card)
    }

    pub fn contributors(&self) -> Vec<&CapabilityCard> {
        self.cards
            .values()
            .filter(|c| c.role == MeshRole::Contributor && c.offload_allowed)
            .collect()
    }

    pub fn summary_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "schema".to_string(),
            JsonValue::Str(SCHEMA_CAPABILITY_CARD.to_string()),
        );
        obj.insert(
            "total_nodes".to_string(),
            JsonValue::Int(self.cards.len() as i64),
        );
        obj.insert(
            "contributor_nodes".to_string(),
            JsonValue::Int(self.contributors().len() as i64),
        );
        JsonValue::Object(obj)
    }
}
