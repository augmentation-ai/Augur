# ADR 0008: Mandatory Deterministic Falsification Gates & Stage Exit Standard

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `falsification receipt requirement`, `hardware-floor-spec`, `planning round set`, `owner-approval signature requirement`

## Context
AI architectures frequently accumulate speculative tricks whose complexity adds RAM/latency without real capability gain. the maintainer mandated a strict Nobel-grade falsification standard: any mechanism that fails to beat baseline empirically on deterministic offline checks is **dropped**, not rationalized.

## Decision
Every Auto-Build stage (`Stage 0 -> Stage 5`) MUST emit a deterministic, reproducible `falsification-receipt.schema.json` bundle passing ALL 5 hard gates (Gates 1–4 `falsification receipt requirement` + Gate 5 `owner-approval signature requirement` safety gate), distinguishing Stage 0 synthetic calibration (`receipt_kind: "oracle_calibration"`, requiring BOTH negative-control FAIL and positive-control PASS proofs) from Stages 1–5 real unmocked hardware runs (`receipt_kind: "stage_gate"`):
1. **Gate 1 — Paired Instant-Learning A/B Delta (`falsification receipt requirement` #1):**
   - Compare **Arm B (live liquid-learned via `liquid_lookup` Track A/B in Stage 1, plus `skill_rsi_compiler` in Stage 2+)** vs **Arm A (static baseline without liquid update)** on unseen paired evaluation tasks (`paired_n >= 100`).
   - Evaluated via zero-token scripted `falsify` + `paired_delta` (`arm_b_delta > 0`, McNemar exact `mcnemar_p < 0.01`, `bootstrap_ci_low > 0`, `retention_regressions == 0`).
2. **Gate 2 — Real Unmocked CPU Speed & RAM Floor (`falsification receipt requirement` #2, `hardware-floor-spec`):**
   - Measured directly with real compiled binaries over `tokens_measured >= 1000` (never simulated on Stage 1+):
     - Desktop/Server `x86_64` (AVX2/AVX-512): peak RSS `<= 8192 MiB` (`<= 8.0 GiB`), decode throughput `>= 30.0 tok/s`.
     - Mobile `ARM64` (`NEON`, a mid-range mobile handset soak -> a high-memory mobile handset per `the mobile rollout plan`): peak RSS `<= 3072 MiB` (`<= 3.0 GiB`), decode throughput `>= 10.0 tok/s`.
3. **Gate 3 — 7/7 Panksepp Affective & True Criticality (`alpha ~ 1.5`) Gate (`falsification receipt requirement` #3, `affect-freeze-regression`, internal review notes, internal review notes, internal review notes):**
   - Deterministic 7-stimulus suite proving all `7/7` Panksepp axes (explicitly including `PANIC` & `LUST`) and `6/6` endocrine hormones respond directionally to real events AND alter downstream reasoning policy (`policy_diffs >= 7`, `0` frozen states).
   - Avalanche monitor (`beggs_plenz` `alpha_mle`, window `>= 64`, bounded 3-hop cascade) recovers `alpha_mle in [1.3, 1.7]` (`1.5 +- 0.2`) and `branching_sigma_mle in [0.85, 1.15]` on critical trajectories while accurately separating synthetic sub-critical (`calibration_subcritical_b05 < 0.7`) and exploding (`calibration_exploding_b16 > 1.3`) streams (proving immunity to internal review notes).
   - Enforces internal review notes anti-bloat self-write ceiling (`idle_writes_per_min <= 0.1`), while `cognitive-tick.schema.json` logs true observed rates (`>= 0.0`) so bloat traces serialize for Gate 3 rejection.
4. **Gate 4 — Mind's Eye Spatial/Causal Advantage (`falsification receipt requirement` #4):**
   - Paired counterfactual spatial/physics/geometry evaluation (`paired_n >= 60`) proving `mind_eye=on` beats `mind_eye=off` (text-only) cleanly (`spatial_delta > 0`, `mcnemar_p < 0.01`, scripted `falsify` + `paired_delta`).
5. **Gate 5 — Governed Morph & Soul Export Integrity (`soul-export-spec`, `owner-approval signature requirement`):**
   - Verifies signed manifests (`signed == true`), host allowlists (`approved_hosts_only == true`), and owner cryptographic approval (`owner_approved == true`) on every stage (`Stage 0..5`), failing closed (`rc = 65`) on any unsigned, tampered, or unapproved target/morph.
6. **Drop Rule:** If an optimization fails its paired A/B or regression gate, the Mechanical Ratchet rejects and drops it automatically before sealing the stage.
