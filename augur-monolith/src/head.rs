// Copyright 2026 Augmentation AI
// SPDX-License-Identifier: Apache-2.0
// Modified for the public distribution.

//! Native Pixel 7 / S25 sovereign head core: Panksepp drives, criticality regulation,
//! bounded living tick, and jailed read-only tool policy refusing raw shell metachars & symlinks.

use crate::security::assert_isolated_store_path;
use crate::{MonolithError, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub const SCHEMA_HEAD_TICK: &str = "augur.head-tick/1";

const SHELL_METACHARS: &[char] = &[
    '|', '&', ';', '$', '`', '>', '<', '(', ')', '{', '}', '\n', '\r',
];
const ALLOWED_RO_COMMANDS: &[&str] = &[
    "status", "health", "recall", "bus-tap", "devices", "inspect",
];

#[derive(Debug, Clone)]
pub struct PankseppDrives {
    pub seeking: f32,
    pub care: f32,
    pub play: f32,
    pub fear: f32,
}

impl Default for PankseppDrives {
    fn default() -> Self {
        Self {
            seeking: 0.62,
            care: 0.58,
            play: 0.44,
            fear: 0.14,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SovereignHeadState {
    pub cycle: u64,
    pub criticality: f32,
    pub drives: PankseppDrives,
}

impl Default for SovereignHeadState {
    fn default() -> Self {
        Self {
            cycle: 0,
            criticality: 1.0,
            drives: PankseppDrives::default(),
        }
    }
}

impl SovereignHeadState {
    pub fn living_tick(&mut self, stimulus_norm: f32) -> Result<()> {
        if !stimulus_norm.is_finite() {
            return Err(MonolithError::new("head_non_finite", "non-finite stimulus"));
        }
        self.cycle = self.cycle.saturating_add(1);
        let clamped = stimulus_norm.clamp(0.0, 2.0);
        // Regulated critical homeostasis around 1.0
        self.criticality =
            (0.85 * self.criticality + 0.15 * (0.9 + 0.1 * clamped)).clamp(0.75, 1.25);
        self.drives.seeking = (0.9 * self.drives.seeking + 0.1 * clamped.min(1.0)).clamp(0.1, 0.95);
        self.drives.care = (self.drives.care * 0.98 + 0.012).clamp(0.2, 0.95);
        Ok(())
    }
}

/// Jailed read-only policy check refusing raw shell metacharacters, unallowlisted commands,
/// traversal `..`, or symlink paths.
pub fn check_jailed_ro_action(
    command: &str,
    args: &[&str],
    target_path: Option<&Path>,
) -> Result<()> {
    let cmd = command.trim();
    if cmd.is_empty() || !ALLOWED_RO_COMMANDS.contains(&cmd) {
        return Err(MonolithError::policy_blocked(format!(
            "unallowlisted read-only command refused: {cmd}"
        )));
    }
    if cmd.chars().any(|c| SHELL_METACHARS.contains(&c)) {
        return Err(MonolithError::policy_blocked(
            "shell metacharacter in command refused",
        ));
    }
    for arg in args {
        if arg.contains("..") || arg.chars().any(|c| SHELL_METACHARS.contains(&c)) {
            return Err(MonolithError::policy_blocked(
                "unsafe traversal or shell metachar in args",
            ));
        }
    }
    if let Some(p) = target_path {
        assert_isolated_store_path(p)?;
    }
    Ok(())
}

pub fn head_status_map(st: &SovereignHeadState) -> BTreeMap<String, crate::security::JsonValue> {
    use crate::security::JsonValue;
    let mut m = BTreeMap::new();
    m.insert(
        "schema".to_string(),
        JsonValue::Str(SCHEMA_HEAD_TICK.to_string()),
    );
    m.insert("cycle".to_string(), JsonValue::Int(st.cycle as i64));
    m.insert(
        "criticality".to_string(),
        JsonValue::Float(st.criticality as f64),
    );
    m.insert(
        "seeking".to_string(),
        JsonValue::Float(st.drives.seeking as f64),
    );
    m.insert("care".to_string(), JsonValue::Float(st.drives.care as f64));
    m
}
