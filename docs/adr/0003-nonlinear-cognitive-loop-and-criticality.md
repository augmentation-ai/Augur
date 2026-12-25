# ADR 0003: Nonlinear Variable-Depth Cognitive Loop & True Criticality (`alpha ~ 1.5`)

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `loop-criticality-design`, `hardware-floor-spec`, internal review notes, internal review notes, `cascade-hop-cap-note`, `skip-seen-note`, `lossless-turn-linkage-note`

## Context
Static feedforward LLMs execute fixed-depth computation regardless of difficulty. Conversely, the companion runtime's October 31 build (internal review notes) suffered four fatal defects:
1. A broken `sigma` metric (`kuramoto.rs:260-287`, geometric mean of `cluster(t)/cluster(t-1)` log-cancellation) reading `1.0000` regardless of whether dynamics were dead (`0.5`), critical (`1.0`), or exploding (`1.6`).
2. `damp_decay` output ignored, `express` lane dominating idle tie-breaks, literal `0.55` decay, and idle ticks counted as retrieval errors keeping perception locked out (`resident.rs:3706, 3731-3733`).
3. Unbounded graph spreading beyond 3 hops hitting 50,000-pulse runaway (`cascade-hop-cap-note`), plus unlinked raw logs in Lossless Memory (`lossless-turn-linkage-note`).
4. Runaway housekeeping bloat (internal review notes: ~94 self-notes/min, ~135,000/day, ~80% of 4.35M notes, inflating index builds to 46–74 s).

## Decision
1. **Variable-Depth Surprise-Driven Loop (`loop-criticality-design`, `hardware-floor-spec`):** Each turn enters an iterative free-energy minimization loop:
   - Easy/familiar prompts settle in **1–2 ticks** when normalized prediction error `e_t <= epsilon_settle` and `SEEKING` curiosity debt clears.
   - Novel or surprising prompts iterate (`t <= T_max`) through `memory store` cascade recall -> Mind's Eye simulation -> hypothesis verification -> error update before emitting the final answer.
2. **Bounded 3-Hop Lewis Cascade (`the bounded cascade depth cap`, `cascade-hop-cap-note`) + Skip-Seen Briefing (`the skip-seen filter`, `skip-seen-note`) + True Lossless Memory (lossless turn-linkage design):**
   - Associative graph spread is hard-capped at `<= 3` hops with per-hub degree caps (`branch_cap`) to forbid 50k runaway.
   - Skip-seen tracking hashes shown nodes cleanly over a sliding window (`14` days) so repeat briefings never drown novel links.
   - Lossless storage records the raw verbatim turn, reply, model, timestamp, and bidirectional links (zero `[LEWIS graph coverage=...]` placeholders).
3. **True Criticality Monitor (`loop-criticality-design`, `falsification receipt requirement`, `beggs_plenz` `estimate_alpha_mle`):**
   - Measure avalanche size distribution `S` over non-trivial causal cascade activations (window `>= 64`, `branching_ratio` via multi-lag estimator) and fit power-law exponent `alpha_mle` (critical band `1.5 +- 0.2`). Reject any log-canceling ratio gauge (internal review notes).
4. **Hard Anti-Bloat Budget (internal review notes Exclusion):** Suppress unconditional tick/housekeeping self-writes; internal diagnostic telemetry stays in ring buffers unless a verified surprise threshold, explicit failure gate, or owner milestone triggers a permanent record (`write_rate_ceiling` enforced).
