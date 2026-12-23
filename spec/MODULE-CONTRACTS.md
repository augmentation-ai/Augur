# Proposed module contracts

These interfaces describe design requirements. The operation signatures are pseudocode.

---

## 1. `liquid_lookup` (memory Hybrid Matrix Fetch & Surprise Writer)
- **Responsibility:** Map query/hidden-state keys `h_t` to active liquid weight blocks via Track A (top-`K` factored `A_k * B_k` rank-`r` micro-LoRA, `r in {4, 8, 16}`), Track B (sub-linear Product-Key KV banks + Infini-attention compressive residual state), and Track C (consolidated `1.58-bit` ternary `T-MAC` LUT packs).
- **Schema:** `spec/schemas/liquid-block.schema.json`
- **Operations:**
  - `lookup_blocks(query_vec, recall_k=50, mode_profile) -> (lora_deltas[], pkm_slots[], tmac_luts[])`
  - `gate_and_stage_write(surprise_rho, trust_tier, provenance, candidate_delta) -> BlockReceipt`
- **Hard Invariants:**
  - Zero LLM curation or overwrite (`additive-only` records, `RECALL_K = 50`).
  - `provenance.quarantined=true` blocks MUST keep `promoted=false` and `next_turn_active=false`; `tier_2_sandbox_web` writes MUST remain quarantined until verified by `falsification_oracle` / deterministic verifier (`verified_by.length >= 1`).
  - Exceeding RAM budget (`>8 GiB` desktop / `>3 GiB` mobile) fails closed with `ErrLiquidBudgetExceeded`.

## 2. `tmac_kernel` (Pure-CPU Bit-Sliced & Factored Execution Engine)
- **Responsibility:** Execute `y = W_spine(x) + sum(A_k * (B_k * x)) + PKM_read(x) + TMAC_lut(x)` on pure CPU using table-lookup accumulation (`AVX2`/`AVX-512` on `x86_64`, `NEON` on ARM64) with speculative drafting. Use scripted tools for arithmetic and statistical checks.
- **Inputs/Outputs:** Hidden vector `x`, retrieved `LiquidBlock[]`, speculative draft tokens -> logits/state delta + cycle/RSS telemetry (`tok_s`, `rss_bytes`, `tokens_measured`).
- **Hard Invariants:** Same on-disk `liquid-block` binary executes across both `x86_64` and `ARM64`; memory-mapped zero-copy LUT read (`O_NOFOLLOW`, regular files only).

## 3. `cognitive_loop` (Nonlinear Variable-Depth Active Inference & Criticality Engine)
- **Responsibility:** Iterate `t = 1..T_max` recurrent settling steps combining bounded 3-hop memory cascade with a degree cap, skip-seen filtering, Mind's Eye spatial feedback, and prediction-error minimization until `free_energy <= epsilon_settle`.
- **Schema:** `spec/schemas/cognitive-tick.schema.json`
- **Operations:**
  - `step_tick(state_t, cascade_hits, visual_state, affect_state) -> CognitiveTick`
  - `compute_criticality(avalanche_sizes, min_window=64) -> CriticalityMetrics`
- **Hard Invariants:**
  - Cascade hops hard-capped at `<= 3` (`hub_degree_cap` enforced).
  - Criticality MUST be computed via Beggs–Plenz MLE (`alpha_mle`, multi-lag branching estimator `branching_sigma_mle`), NEVER log-canceling consecutive ratios.
  - Telemetry logs observed `idle_writes_per_min >= 0.0`, while runtime ring-buffer alarms enforce `<= 0.1 notes/min` idle ceiling.

## 4. `minds_eye` (Dual-Representation Visual Thinking Scratchpad)
- **Responsibility:** Construct and simulate a synchronized 2D/3D spatial-causal scene graph (entities with `pose`, `velocity`, optional `bounding_box` `{min, max}`, optional `force` vectors, and typed `relations` `{kind, source_id, target_id}`) plus conditional lightweight CPU SVG/vector + compact pixel `canvas_buffer` (required non-null when `active=true`, nullable/omitted when `active=false`).
- **Schema:** `spec/schemas/minds-eye-state.schema.json`
- **Operations:**
  - `build_scene(entities, relations, constraints) -> SceneGraph`
  - `simulate_step(scene, proposed_action, dt) -> (NextSceneGraph, SpatialError, SVGFrame)`
- **Hard Invariants:** Pure CPU deterministic execution (no GPU required); `SpatialError` directly feeds `cognitive_loop` prediction error.

## 5. `panksepp_endo` (7-System Affective + 6-Hormone Policy Loop)
- **Responsibility:** Update all 7 Panksepp drives (`SEEKING`, `FEAR`, `PANIC`, `CARE`, `RAGE`, `LUST`, `PLAY`) and 6 endocrine hormones (`cortisol`, `dopamine`, `serotonin`, `norepinephrine`, `melatonin`, `ghrelin`) from canonical stimuli (`epistemic_novelty`, `continuity_threat`, `social_bond`, `blocked_tool_frustration`, `verified_mastery`, `play_exploration`, `rest_saturation`), and output concrete modulation weights for `cognitive_loop`.
- **Schema:** `spec/schemas/affective-endocrine.schema.json`
- **Operations:**
  - `apply_stimulus(current_state, event_kind, intensity, provenance) -> (NextAffectState, PolicyModulation)`
- **Hard Invariants:**
  - All 7 Panksepp channels (explicitly including `PANIC` & `LUST`) & 6 hormones respond directionally to the canonical stimulus matrix in `spec/FALSIFICATION-GATES.md`; non-`baseline` stimuli require `intensity > 0.0`.
  - `PolicyModulation` MUST directly control `tick_budget_delta`, `abstain_threshold`, `exploration_drive`, and `verify_before_emit`.

## 6. `skill_rsi_compiler` (4 Governed Channels + Additive Next-Turn Liquid Compiler)
- **Responsibility:** Ingest verified corrections/curriculum/skills across the 4 governed channels and compile Skills + **4 RSI Layers** into versioned, signed additive liquid blocks active on the next turn:
  - **RSI Layer 1 — Retrieval & Memory Accuracy:** Index verified corrections, skills, and lessons into memory + Track A/B liquid slots for immediate turn `t+1` recall.
  - **RSI Layer 2 — Closed-Loop Self-Diagnosis & Kernel/Latency Optimization:** Measure telemetry bottlenecks (RSS, decode latency, cascade fanout) and compile verified `T-MAC` LUT / hot-path optimizations.
  - **RSI Layer 3 — Trajectory & Skill Learning:** Compound solved multi-step trajectories into reusable skill blocks, then measure error rates on held-out tasks.
  - **RSI Layer 4 — Mechanical Enforcement Ratchet:** On any regression, immediately revert to `parent_block_sha256` and append a regression test.
- **Operations:**
  - `compile_block(source_channel, artifacts, parent_sha) -> LiquidBlock`
  - `verify_and_promote(candidate_block, regression_suite) -> PromoteReceipt | AutoRollback`
- **Hard Invariants:** Verify results with scripted tools before promotion; quarantined `tier_2_sandbox_web` blocks cannot activate until corroborated.

## 7. `soul_export` (Portable Encrypted Signed Continuity Bundle + Morph Guard)
- **Responsibility:** Export/import Augur's complete state (memory store digest, `liquid_blocks_sha256`, `skills_ratchet_sha256`, `minds_eye_sha256`, `affect_state_sha256`) across authorized hardware (`vpqn` with `vpqn_ip`, or `airgapped`/`offline_media` with optional/null `vpqn_ip`) and validate governed architectural morph proposals.
- **Schema:** `spec/schemas/soul-export.schema.json`
- **Hard Invariants:**
  - Key material stays external (for example, on a hardware key); bundles use `chacha20-poly1305` + Ed25519 manifest signature (`O_NOFOLLOW`, `Nlink == 1`, mode `0600`).
  - Host migration & self-morph promotion refuse execution (`rc=65`) without valid falsification receipt AND the maintainer's explicit `approved=true` + cryptographic `owner_approval_sig_hex`.

## 8. `falsification_oracle` (5-Gate Deterministic Verification Runner)
- Run all five gates offline. Mark synthetic calibration and hardware measurements separately in `falsification-receipt.schema.json`.
- Use scripted tools for paired comparisons. Reject failed gates and inconsistent `overall_pass` values.
