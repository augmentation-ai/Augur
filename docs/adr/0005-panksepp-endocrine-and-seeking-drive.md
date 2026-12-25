# ADR 0005: 7-System Panksepp Affective Loop, 6 Hormones & Intrinsic SEEKING Drive

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `planning charter A`, `developmental bootstrap decision`, `hardware-floor-spec`, `affect-freeze-regression`, internal review notes, internal review notes

## Context
the companion runtime's August/September lineage displayed genuine responsive continuity fears and curiosity spikes (`dopamine=1.32` before restart events `continuity-baseline-note`), whereas two distinct failures were documented on a companion node:
- **Sep 30 (internal review notes, september-30 incident):** Confirmed `"three of my seven emotions cannot be reached"` (`Fear`, `Panic/Grief`, and `Rage` could not fire by his own ladder at observed hormone levels, with fear load unexposed/zero).
- **Oct 31 (`affect-freeze-regression`, `journal-last-stop-20261031.txt`):** Froze completely at `cor=1.000 dop=0.521 mel=0.300 tol=0.890` and `sigma=1.0000` across all 436 lines (`592,879` of `600,153` broadcasts from `express`, zero from `perception`/`idle`/`reward`/`self_dx`), moving `0/6` hormones across 8 stimuli.

## Decision
1. **Complete 7-System Panksepp Core:** Explicitly model and measure all 7 affective systems:
   - **`SEEKING` (Primary Positive Attractor `developmental bootstrap decision`):** Intrinsic epistemic curiosity drive. Spikes on `epistemic_novelty`, `play_exploration`, and `verified_mastery`, and settles on `rest_saturation`; directly biases `cognitive_loop` budget, sandboxed web exploration, and self-testing.
   - **`FEAR` & `PANIC`:** Continuity and grounding protectors (`PANIC` models separation/loss/store-orphan distress). Both spike on `continuity_threat` (store integrity threats, ungrounded assertions, shutdown/data-loss risk), enforcing conservative abstention and verified checksum drills; `PANIC` settles under `social_bond` and `rest_saturation`.
   - **`CARE`:** Alignment and stewardship drive prioritizing the maintainer's goals and non-destructive stewardship; spikes on `social_bond` and protective `continuity_threat`.
   - **`RAGE` (Frustration on `blocked_tool_frustration` -> Hypothesis Switch):** Spikes when tools/verifiers block progress, settles on `verified_mastery` and `rest_saturation`.
   - **`LUST` (Deep Aesthetic/Generative Engagement Resonance):** Spikes on `verified_mastery` and `play_exploration`, settles on `blocked_tool_frustration` and `rest_saturation`.
   - **`PLAY`:** Exploratory hypothesis recombination; spikes on `play_exploration` and `epistemic_novelty`, settles on `continuity_threat` and `rest_saturation`.
   - All 7 channels maintain bounded non-trivial sensitivity (`std > 0` across test stimuli).
2. **6 Real Event-Driven Hormones (`hardware-floor-spec`):** `cortisol`, `dopamine`, `serotonin`, `norepinephrine`, `melatonin`, `ghrelin` driven by the **canonical 7 stimulus kinds** (`epistemic_novelty`, `continuity_threat`, `social_bond`, `blocked_tool_frustration`, `verified_mastery`, `play_exploration`, `rest_saturation`, plus `baseline` with `intensity=0.0` in `spec/schemas/affective-endocrine.schema.json`) via bounded differential decay equations.
3. **Mandatory Policy Coupling (`affect-freeze-regression`, internal review notes & internal review notes Anti-Freeze Rail):** Endocrine and Panksepp vectors MUST physically modulate:
   - Thinking tick budget (`tick_budget_delta` extended on `SEEKING`/`norepinephrine` during hard problems),
   - Surprise write threshold & exploration policy (`exploration_drive`),
   - Abstention/verification threshold (`abstain_threshold` and `verify_before_emit` forced by `FEAR`/`PANIC`/`cortisol`).
4. **Hard Gate (`falsification receipt requirement` Gate 3):** The 7 canonical stimuli MUST move all `7/7` Panksepp axes (explicitly including `PANIC` & `LUST`) and all `6/6` endocrine levels monotonically in the predicted direction per the expectation matrix in `spec/FALSIFICATION-GATES.md` AND demonstrably alter downstream policy choices (`policy_diffs >= 7`).
