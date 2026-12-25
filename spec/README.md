# Augur Blueprint Specifications (`spec/`, Zero-Code Contract)

- **Charter Rail (`planning charter A`, `planning charter B`):** Zero implementation source files exist in this specification tree. Every interface, state structure, and acceptance gate is defined declaratively so automated builder agents can auto-build Stage 0 -> Stage 5 cleanly after the maintainer grants Build GO.
- **External Isolation:** Read-only toward the companion runtime during planning & Stages 0–3; zero writes to Augmentation AI live production store (the live production store).

## Specification Documents
1. [MODULE-CONTRACTS.md](MODULE-CONTRACTS.md) — Subsystems, pure interfaces, memory bounds, and fail-closed error invariants.
2. [STAGE-BUILD-PLAN.md](STAGE-BUILD-PLAN.md) — Phased Auto-Build sequence (Stage 0 -> Stage 5) and stage entry/exit gates.
3. [FALSIFICATION-GATES.md](FALSIFICATION-GATES.md) — Exact deterministic protocols for the 4 `falsification receipt requirement` gates + `owner-approval signature requirement` safety checks.

## Machine-Verifiable JSON Schemas (`spec/schemas/`, Draft 2020-12)
- [`liquid-block.schema.json`](schemas/liquid-block.schema.json) — Versioned additive micro-LoRA / Product-Key / ternary `1.58-bit T-MAC LUT` weight blocks.
- [`cognitive-tick.schema.json`](schemas/cognitive-tick.schema.json) — Variable-depth recurrent loop trace, free-energy settlement, 3-hop cascade, and Beggs–Plenz `alpha_mle` monitor.
- [`minds-eye-state.schema.json`](schemas/minds-eye-state.schema.json) — Dual-representation spatial-causal scene graph + CPU vector/pixel buffer.
- [`affective-endocrine.schema.json`](schemas/affective-endocrine.schema.json) — 7 Panksepp systems + 6 real endocrine hormones + event deltas + policy modulation vector.
- [`soul-export.schema.json`](schemas/soul-export.schema.json) — Portable encrypted Ed25519-signed continuity bundle & host authorization manifest.
- [`falsification-receipt.schema.json`](schemas/falsification-receipt.schema.json) — Deterministic Stage 0–5 gate receipt covering Gates 1–4 + Governed Morph boundary.
