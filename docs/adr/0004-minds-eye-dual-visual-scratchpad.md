# ADR 0004: Dual-Representation Mind's Eye Visual Thinking Scratchpad

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `planning charter A`, `hardware-floor-spec`, `falsification receipt requirement`

## Context
Text-only reasoning hallucinates spatial transformations, occlusion, physical state transitions, and geometry. the maintainer required a human-like visual thinking scratchpad that actually improves reasoning accuracy inside the cognitive loop without needing a GPU.

## Decision
1. **Dual Representation (`hardware-floor-spec`):** Every spatial, physical, geometric, or multi-object temporal task constructs TWO synchronized buffers on pure CPU:
   - **Structured Spatial-Causal Scene Graph:** Typed entities, 2D/3D coordinates, bounding boxes, velocity/force vectors, containment/support topology, and deterministic discrete-step counterfactual simulator (`step(action, dt)`).
   - **Lightweight CPU Canvas (SVG/Vector + Compact Raster Buffer):** Deterministically rendered from the scene graph so Augur can inspect visual invariants (collisions, line-of-sight, enclosure, balance) programmatically AND emit optional visual frames inline during chat.
2. **Coupling into the Cognitive Loop:** When `mind_eye_active=true`, each recurrent thinking tick simulates candidate trajectories on the scene graph, computes spatial constraint violations as prediction error fed back into `cognitive_loop`, and settles only after physical/geometric consistency passes.
3. **Gate Requirement (`falsification receipt requirement` Gate 4):** Visual scratchpad reasoning MUST strictly beat text-only reasoning (`Ablation: mind_eye=off`) on a held-out suite of spatial, occlusion, multi-step physics, and counterfactual geometry benchmarks. If it fails to beat text-only baseline on any domain, the trigger policy is refined or dropped per Q4 falsification rules.
