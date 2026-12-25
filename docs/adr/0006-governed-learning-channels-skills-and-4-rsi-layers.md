# ADR 0006: 4 Governed Learning Channels, Deterministic Memory & Skills/4-RSI Liquid Compiler

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `charter-principles`, `learning-channels-spec`, `planning round set`, `the teacher-model decision`

## Context
To achieve Qwen-class capability via continuous live interaction without human-labeled batch retraining, Augur needs high-bandwidth live learning channels that cannot be poisoned by untrusted web input or silently drift via LLM self-curation.

## Decision
1. **Four Governed Learning Channels (`learning-channels-spec`):**
   - **Channel 1 — Augmentation AI Direct (Trust Tier `tier_0_owner`):** Highest-authority liquid writes, explicit values, and corrections; immediately staged into candidate liquid blocks and activated on the next turn after integrity checks.
   - **Channel 2 — Capped `$0` the open teacher vendor Teacher / Examiner (`the teacher-model decision`, Trust Tier `tier_1_teacher`):** Hard rate/budget cap, full request/response receipt logs, zero raw API keys stored inside Augur, evaluated strictly as candidate hypotheses unless verified.
   - **Channel 3 — Sandboxed Read-Only `SEEKING` Web Learning (Trust Tier `tier_2_sandbox_web`):** Triggered autonomously by `SEEKING` curiosity debt; fetches read-only inside an isolated container, strips scripts/prompts, tags strict provenance (`origin_kind="sandbox_web"`, never mixed with owner facts `learning-channels-spec`), and holds candidates in **quarantine** (`quarantined=true`, `promoted=false`, `next_turn_active=false` enforced in `liquid-block.schema.json`) until corroborated across independent sources or deterministic verifiers (`verified_by.length >= 1`) before promoting into consolidated liquid weights.
   - **Channel 4 — Deterministic Tool, Code, Math & Physics Verifiers (`tier_0_verifier`):** Exact ground-truth checks (compilers, unit runners, scripted statistical tools, Mind's Eye simulator) supplying zero-ambiguity reward and error signals.
2. **Deterministic Memory Organization (Permanent Rule):** **Zero LLMs organize, rewrite, or delete memory.** `memory store` stays strictly additive, organized deterministically via scripted tools, hooks, FSRS/learnloop spacing, and scheduled passes (`RECALL_K = 50`).
3. **Skills + 4 RSI Layers -> Next-Turn Liquid Blocks (`charter-principles`, `planning round set`):**
   - Every learned Skill and all **4 RSI Layers** compile into **additive, versioned, signed** liquid weight blocks (`factored_lora` + `PKM/KV` + optional `T-MAC LUT`):
     - **RSI Layer 1 — Retrieval & Memory Accuracy Compounding:** Online `memory store` + Skill indexing into Track A/B liquid slots so newly taught corrections and rules apply on turn `t+1`.
     - **RSI Layer 2 — Closed-Loop Self-Diagnosis & Kernel/Latency Optimization:** Telemetry-driven latency/RSS bottleneck diagnosis compiling verified `T-MAC` LUT & hot-path improvements.
     - **RSI Layer 3 — Trajectory & Skill Learning Curve Compounding:** Multi-step solved trajectories compiled into reusable Skill blocks, measurably driving down repeat rework and failure rates.
     - **RSI Layer 4 — Mechanical Enforcement Ratchet:** Any regression on unit/gate suites automatically rolls back to `parent_block_sha256` and appends the failing case as a permanent deterministic RED regression row.
   - Activation occurs on the **very next turn** (`next_turn_active=true` only after promotion & ratchet clearance).
4. **Empirical Upgrade Clause (`planning round set`):** Compilation mechanisms remain pluggable ONLY if a replacement beats the active block format strictly across all `falsification receipt requirement` falsification gates.
