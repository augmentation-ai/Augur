# Evaluation criteria

Record results using the [receipt schema](schemas/falsification-receipt.schema.json). Stage 0 uses synthetic controls (`oracle_calibration`). Stages 1 through 5 require measurements from the systems under test (`stage_gate`). A positive calibration result alone cannot establish performance.

---

## Gate 1 - Next-turn learning
Test whether an update improves accuracy on unseen tasks on the next turn.
- **Protocol:**
  1. Generate `paired_n >= 100` paired evaluation items across unseen factual corrections, newly taught procedural skills, and constraint updates.
  2. **Arm A (Static Control):** Cognitive loop with `liquid_write=off`.
  3. **Arm B (Liquid Treatment):** Single-turn interaction/teaching on turn `t`, evaluated immediately on unseen paired probe at turn `t+1`.
- **Deterministic Decision Rule:** Compare paired outcomes using scripted tools. Record `scripted_tool_receipt_sha256`. **PASS iff** `paired_n >= 100`, `arm_b_delta > 0`, `mcnemar_p < 0.01`, `bootstrap_ci_low > 0`, and `retention_regressions == 0`.

## Gate 2 - CPU throughput and memory
Measure the combined cost of low-rank updates, key-value lookup and ternary table lookup.
Measure peak RSS and steady-state decode rate (`tokens_measured / wall_seconds`) on each target using a compiled model.
- **Pass Thresholds:**
  - `tokens_measured >= 1000`
  - `x86_64` (`AVX2`/`AVX-512`): `x86_64_rss_mib <= 8192.0` (`<= 8 GiB`) AND `x86_64_tok_s >= 30.0`.
  - `ARM64` (`NEON`) requires `arm64_rss_mib <= 3072.0` and `arm64_tok_s >= 10.0`.

## Gate 3 - Policy response, stability and idle writes
Start at `baseline` with `intensity=0.0`. Apply each stimulus separately. Require all listed changes across the seven drive variables and six hormone variables, with `policy_diffs >= 7`. These names refer to control signals in the model.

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
  - For synthetic streams require `calibration_subcritical_b05 < 0.7` at `b=0.5` and `calibration_exploding_b16 > 1.3` at `b=1.6`.
- Record observed idle writes in `cognitive-tick.schema.json`. Require `idle_writes_per_min <= 0.1` over 600 seconds.

## Gate 4 - Spatial and counterfactual reasoning
- **Hypothesis Tested:** Dual scene-graph + CPU vector scratchpad outperforms text-only reasoning.
- **Protocol:** Run paired `paired_n >= 60` spatial geometry, occlusion, physical stability, and multi-step path counterfactual tasks under `mind_eye=off` (Arm A) vs `mind_eye=on` (Arm B).
- **Deterministic Decision Rule:** Compare paired outcomes using scripted tools. Record `scripted_tool_receipt_sha256`. **PASS iff** `paired_n >= 60`, `spatial_delta > 0`, AND `mcnemar_p < 0.01`.

## Gate 5 - Signed state transfer
Verify the Ed25519 signature, an approved destination and `owner_approval_sig_hex` before changing state. Keep keys external. Compare all restored component hashes with the [manifest](schemas/soul-export.schema.json). Reject any mismatch with exit code 65. Require `signed`, `approved_hosts_only` and `owner_approved` to be true.

---

## Ranking and evaluation controls
### Reciprocal rank fusion
Use `k = 60`. Exclude empty or all-null inputs and inputs whose candidates all tie. A single finite score above `score_tol` counts as a vote.
If no input can distinguish candidates, return `abstains = true` and `ranked_ids = []`.

### Independent evaluation
[The calibration code](../stage0/oracle.py) checks four conditions.
1. Require non-stopword Jaccard overlap between the generated probe and the answer below 0.35.
2. Use different generator and judge identities and, when supplied, different model families.
3. Update retrieval weights only. Require `writes_facts == false` and `fact_writes_count == 0`.
4. On a frozen held-out split of real queries, require `candidate_score > shuffled_gold_null_score`.
