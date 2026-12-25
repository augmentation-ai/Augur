//! `augur-embodiment-sdk` -- the open, game-agnostic embodiment layer for
//! Augur: everything an agent daemon needs to inhabit a simulation, robot, or
//! virtual world over the open `augur.embodiment-bridge/1` protocol.
//!
//! Modules:
//! - [`protocol`]: wire schemas (`chat_out`, `party_req`, `task_req`,
//!   `motion_intent`, `speech_in`, `state_in`) plus the bounded Whisper STT
//!   relay client (loopback-only HTTP/1.1 multipart, pure std).
//! - [`sight`]: deterministic 192x192 RGB egocentric sight-frame encoder with
//!   hex/PNG/SHA-256 derived views (zero GPU, zero crates).
//! - [`spatial_map`]: persistent 2m x 2m XZ-grid hazard & safe-corridor
//!   learning map with proactive repulsion/lookahead steering.
//! - [`json`]: strict, depth- and size-capped JSON parsing and compact
//!   7-bit-ASCII serialization.
//! - [`security`]: fail-closed file modes, strict ids, loopback checks,
//!   secret redaction, and a pure-std SHA-256.
//!
//! Design rules (enforced by tests, not documentation):
//! 1. Pure std only -- the crate must compile with `cargo build --offline`
//!    on a bare toolchain with no registry access.
//! 2. Fail-closed on security boundaries (non-loopback egress, symlinked
//!    files, non-0600 token files, oversized payloads).
//! 3. Fail-open on learned-state startup (a corrupt or missing spatial map
//!    yields an empty map, never a crash).
//! 4. Zero simulation-specific semantics: world and zone names, entity kinds,
//!    and movement actions are caller-supplied strings, never hard-coded.

pub mod json;
pub mod protocol;
pub mod security;
pub mod sight;
pub mod spatial_map;

/// Crate-level protocol identity, reported by daemons in `/health` payloads.
pub const SDK_NAME: &str = "augur-embodiment-sdk";
pub const SDK_VERSION: &str = "0.5.0";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_identity_is_ascii() {
        assert!(SDK_NAME.is_ascii());
        assert!(SDK_VERSION.is_ascii());
        assert!(protocol::PROTOCOL_SCHEMA.is_ascii());
    }
}
