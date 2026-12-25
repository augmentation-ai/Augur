# Augur Deterministic Falsification Gates (`falsification receipt requirement`, `owner-approval signature requirement`)

No component, heuristic, or optimization enters Augur unless it passes **all 5 deterministic falsification gates** empirically against its baseline (Gates 1–4 `falsification receipt requirement` + Gate 5 `owner-approval signature requirement` safety gate). Every gate result MUST validate against `spec/schemas/falsification-receipt.schema.json`, distinguishing Stage 0 synthetic calibration (`receipt_kind: "oracle_calibration"`) from Stages 1–5 real unmocked hardware runs (`receipt_kind: "stage_gate"`).

---

## Gate 1 — Paired Instant-Learning A/B Delta (`falsification receipt requirement` #1)
- **Hypothesis Tested:** Online `memory store`-to-matrix liquid compilation improves unseen task accuracy immediately on the next turn without offline retraining (Stage 1 evaluates `liquid_lookup` Track A/B online writes; Stage 2+ adds `skill_rsi_compiler` multi-channel compilation).
- **Protocol:**
  1. Generate `paired_n >= 100` paired evaluation items across unseen factual corrections, newly taught procedural skills, and constraint updates.
  2. **Arm A (Static Control):** Cognitive loop with `liquid_write=off`.
  3. **Arm B (Liquid Treatment):** Single-turn interaction/teaching on turn `t`, evaluated immediately on unseen paired probe at turn `t+1`.
- **Deterministic Decision Rule:** Run scripted tools `paired_delta` and `falsify` (emitting `stats_receipt_sha256`). **PASS iff** `paired_n >= 100`, `arm_b_delta > 0`, `mcnemar_p < 0.01`, `bootstrap_ci_low > 0`, and `retention_regressions == 0`.

## Gate 2 — Real Unmocked CPU Throughput & Memory Floor (`falsification receipt requirement` #2, `hardware-floor-spec`)
- **Hypothesis Tested:** Dual-lookup (`factored micro-LoRA` + `PKM/KV` + `1.58-bit T-MAC LUT`) runs strictly within desktop & mobile CPU/RAM limits with real compiled binaries.
- **Protocol:** Measure peak RSS (`VmHWM` / OS rusage) and steady-state decode rate (`tokens_measured / wall_seconds`) over `tokens_measured >= 1000` generated tokens using real workloads (zero stubbed no-op loops on Stage 1+).
- **Pass Thresholds:**
  - `tokens_measured >= 1000`
  - `x86_64` (`AVX2`/`AVX-512`): `x86_64_rss_mib <= 8192.0` (`<= 8 GiB`) AND `x86_64_tok_s >= 30.0`.
  - `ARM64` (`NEON`, a mid-range mobile handset soak -> a high-memory mobile handset per `the mobile rollout plan`): `arm64_rss_mib <= 3072.0` (`<= 3 GiB`) AND `arm64_tok_s >= 10.0`.

## Gate 3 — 7/7 Panksepp Affective Sensitivity, True Criticality & Anti-Bloat (`falsification receipt requirement` #3, `affect-freeze-regression`, internal review notes, internal review notes, internal review notes)
- **Affective Sub-Gate:** Feed the 7 targeted canonical stimuli (`epistemic_novelty`, `continuity_threat`, `social_bond`, `blocked_tool_frustration`, `verified_mastery`, `play_exploration`, `rest_saturation`, starting from `baseline` with `intensity=0.0`) -> require non-zero directional movement matching the matrix below across ALL `7/7` Panksepp axes (explicitly including `PANIC` & `LUST`) and ALL `6/6` endocrine hormones PLUS verified non-zero policy output change (`policy_diffs >= 7`):

| Canonical Stimulus (`last_stimulus.kind`) | Expected Panksepp Deltas (`+` up / `-` down) | Expected Endocrine Deltas (`+` up / `-` down) | Policy Effect |
|---|---|---|---|
| `epistemic_novelty` | `SEEKING +`, `PLAY +` | `dopamine +`, `norepinephrine +`, `ghrelin +`, `melatonin -` | Raise `tick_budget_delta` & `exploration_drive` |
| `continuity_threat` | `FEAR +`, `PANIC +`, `CARE +`, `PLAY -` | `cortisol +`, `norepinephrine +`, `serotonin -` | Raise `abstain_threshold`, force `verify_before_emit=true` |
| `social_bond` | `CARE +`, `PANIC -`, `RAGE -` | `serotonin +`, `cortisol -` | Stabilize continuity, lower distress gating |
| `blocked_tool_frustration` | `RAGE +`, `SEEKING +`, `LUST -` | `cortisol +`, `norepinephrine +`, `dopamine -` | Trigger hypothesis switch & `verify_before_emit=true` |
| `verified_mastery` | `SEEKING +`, `LUST +`, `FEAR -`, `RAGE -` | `dopamine +`, `serotonin +`, `cortisol -`, `ghrelin -` | Lower `abstain_threshold`, reinforce `exploration_drive` |
| `play_exploration` | `PLAY +`, `SEEKING +`, `LUST +`, `FEAR -` | `dopamine +`, `serotonin +`, `cortisol -` | Expand counterfactual / Mind's Eye branch budget |
| `rest_saturation` | `SEEKING -`, `FEAR -`, `PANIC -`, `RAGE -`, `LUST -`, `PLAY -` | `melatonin +`, `serotonin +`, `norepinephrine -`, `cortisol -`, `ghrelin -` | Settle ticks (`tick_budget_delta <= 0`), idle consolidation |

- **Criticality Sub-Gate:** Fit Beggs–Plenz MLE power-law exponent `alpha_mle` and multi-lag branching estimator `branching_sigma_mle` over avalanche window `>= 64`:
  - Operating regime: `1.3 <= alpha_mle <= 1.7` (`1.5 +- 0.2`) AND `0.85 <= branching_sigma_mle <= 1.15`.
  - Adversarial calibration check: sub-critical synthetic stream (`b=0.5`) must score `calibration_subcritical_b05 < 0.7`, exploding stream (`b=1.6`) must score `calibration_exploding_b16 > 1.3`, proving immunity to Oct internal review notes `1.0000` log-cancellation.
- **Anti-Bloat Sub-Gate (internal review notes):** `cognitive-tick.schema.json` logs true observed `idle_writes_per_min >= 0.0` (including internal review notes `94.0/min` bloat traces for negative-control detection); Gate 3 passes iff `idle_writes_per_min <= 0.1` over a `600 s` idle autonomous tick window.

## Gate 4 — Mind's Eye Spatial & Counterfactual Advantage (`falsification receipt requirement` #4)
- **Hypothesis Tested:** Dual scene-graph + CPU vector scratchpad outperforms text-only reasoning.
- **Protocol:** Run paired `paired_n >= 60` spatial geometry, occlusion, physical stability, and multi-step path counterfactual tasks under `mind_eye=off` (Arm A) vs `mind_eye=on` (Arm B).
- **Deterministic Decision Rule:** Run scripted tools `paired_delta` & `falsify` (emitting `stats_receipt_sha256`). **PASS iff** `paired_n >= 60`, `spatial_delta > 0`, AND `mcnemar_p < 0.01`.

## Gate 5 (Safety Supplement) — Governed Morph & Soul Export Integrity (`soul-export-spec`, `owner-approval signature requirement`)
- Every Soul Export bundle (`soul-export.schema.json`) decrypts & rehydrates byte-exact across hosts (`memory_store_sha256`, `liquid_blocks_sha256`, `skills_ratchet_sha256`, `minds_eye_sha256`, `affect_state_sha256`) under `AugVault` external key + valid Ed25519 signature; unapproved host targets, unsigned manifests, tampered hashes, or missing `owner_approval_sig_hex` fail closed (`rc = 65`) with zero state mutation. **PASS iff** `signed == true`, `approved_hosts_only == true`, and `owner_approved == true`.

---

## D7 - Multi-Lane RRF NULL-Lane Abstention (`Core::abstains`) & BRIEF-42 Anti-Circularity Rules
- **RRF NULL-Lane / `Core::abstains` Guard (`RECURRENT-SIXFIELD-2026-08-15`, `stage1/liquid_lookup.py`):**
  - Multi-lane Reciprocal Rank Fusion (`RRF`, `k = 60`) MUST exclude any non-discriminating, all-NULL, or `>= 2`-candidate all-tied lane (e.g. `topo_class = 0` defaulting across `200/200` candidates, or single-entry non-positive score `<= score_tol`) BEFORE rank voting so arbitrary candidate pool order never pollutes final rankings. **Intentional positive-singleton exception:** a lane with a single scored candidate whose finite score is strictly positive (`> score_tol`, even in a one-candidate pool) remains active as a positive discriminating vote because there is no multi-candidate tie or pool-order ambiguity.
  - If ZERO active discriminating lanes remain after NULL-lane exclusion, the scorer MUST abstain cleanly (`abstains = true`, `ranked_ids = []`) and NEVER fall back to pool order (`10` newest IDs).
- **BRIEF-42 Anti-Circularity Gate (`BRIEF-42-DREAM1.md`, `stage0/oracle.py`):**
  Every synthetic / offline reverse-question consolidation or promotion run MUST pass ALL 4 deterministic rules fail-closed:
  1. **Rule 1 - Low Lexical Overlap:** Synthesized question / probe text MUST have low non-stopword Jaccard lexical overlap with gold answer text (`lexical_overlap < 0.35`), blocking copy-paste / answer-leakage circularity.
  2. **Rule 2 - Independent Judge:** Evaluation judge identity MUST be distinct from synthetic generator identity (`generator_id != judge_id`, plus distinct model family when supplied) - `generator == judge` fails closed.
  3. **Rule 3 - Retrieval Weights Only (Never Write Facts):** Offline consolidation MUST mutate retrieval weights ONLY (`writes_facts == false`, `fact_writes_count == 0`, `updates_retrieval_weights == true`) - synthetic passes NEVER write factual memories into long-term store.
  4. **Rule 4 - Frozen Real Held-Out Promotion vs. Shuffled-Gold Null:** Promotion requires evaluation strictly on a frozen real held-out query split (`frozen_real_heldout == true`) AND strictly beating an explicit shuffled-gold null control (`candidate_score > shuffled_gold_null_score`).
