# ADR 0009: Game-Agnostic Embodiment Layer & On-Device Learning Boundary

- **Status:** Accepted (2026-12-24)
- **Deciders:** Augmentation AI engineering (public release decision for Augur v0.5.0)

## Context

Augur's daemon architecture proved that a CPU-first agent can inhabit a
simulated or robotic environment: learning a 2m x 2m XZ spatial hazard map
from live obstacle feelers, stall events, and clean traversal; encoding a
deterministic 192x192 RGB egocentric sight frame for downstream vision
encoders; and relaying bounded speech transcripts through a local Whisper STT
service. Those capabilities were proven in a private deployment against a
specific simulation backend.

Publishing them publicly required extracting the mechanism from the instance:
the spatial-learning design, sight encoding, and STT relay are general
embodiment techniques, while any particular game world, its characters, its
fiction, and its protocol vocabulary are not ours to publish.

## Decision

1. **Mechanism, not instance.** Augur v0.5.0 ships `augur-embodiment-sdk`, a
   pure-std library crate implementing the open `augur.embodiment-bridge/1`
   protocol with generic wire schemas (`chat_out`, `party_req`, `task_req`,
   `motion_intent`, `speech_in`, `state_in`). World names, zone names, entity
   kinds, and movement actions are caller-supplied strings; the SDK hard-codes
   no simulation, no fiction, and no proprietary backend vocabulary.
2. **On-device learning boundary.** The spatial hazard map persists locally
   (`0600`, atomic writes, 1 MiB cap) and never leaves the host machine. The
   STT relay client refuses non-loopback hosts. No embodiment telemetry is
   uploaded anywhere by the SDK.
3. **Fail-closed security, fail-open learning.** Security boundaries (egress,
   file modes, identifiers, secret redaction) refuse on any doubt; learned
   state startup degrades to an empty map rather than crashing on corruption.
4. **Honest positioning.** The embodiment SDK is a library for developers
   building their own embodied agents; it does not connect to any specific
   game or service out of the box.

## Consequences

- Third parties can build game or robot integrations on the same wire protocol
  without any dependency on Augmentation AI infrastructure.
- Any future game-specific integration remains private and out of tree.
- The generic defaults (`default/default` zone keys, `obstacle|npc|hostile`
  entity kinds) keep the public crate free of third-party intellectual property.
