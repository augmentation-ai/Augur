# ADR 0007: Portable Encrypted Signed Soul Export & Governed Morph Safety Boundary

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `soul-export-spec`, `owner-approval signature requirement`

## Context
Augur must be body-agnostic (`x86_64` desktop/server, a high-memory mobile handset ARM64, macOS, Windows, or air-gapped hosts) with zero cloud lock-in, while ensuring self-modification ("morphing") and migration never propagate unverified code or escape the maintainer's hardware.

## Decision
1. **Single Self-Contained Soul Export Bundle (`soul-export-spec`):**
   - Captures `memory store` additive liquid store, compiled `micro-LoRA` / `PKM` / `T-MAC LUT` weight blocks, Skills & Mechanical Ratchet suites, Mind's Eye persistent spatial/scene state, and the exact 7-Panksepp + 6-hormone endocrine continuity snapshot.
   - Replaces legacy unrewritten companion `Soul Export` (prior portable-export baseline) with deterministic canonical serialization, AEAD encryption (key held outside the bundle in `augvaultd`), and **Ed25519 manifest signature**.
   - Rehydrates identically across desktop `x86_64` and mobile `ARM64` with zero cloud dependency.
2. **Governed Morph & Move Safety Boundary (`owner-approval signature requirement`):**
   - **Host Allowlist:** Migration targets MUST match the maintainer's explicitly authorized VPQN / sovereign device registry (`approved_hosts` signed manifest). Zero unauthorized network replication or host discovery.
   - **Pre-Promotion Sandbox Gate:** Any self-proposed architectural change ("morph") builds only in an isolated sandbox and MUST pass 100% of all `falsification receipt requirement` falsification + security regression gates.
   - **Mandatory Human Gate:** Neither host migration nor architectural self-morph promotion may activate without **the maintainer's explicit cryptographic/owner approval signature**.
