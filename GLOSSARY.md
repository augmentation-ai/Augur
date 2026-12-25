# Augur -- Glossary (`augur-core`)

- **Augur:** Sovereign, CPU-first, memory-native intelligence ("he will interpret god"), paired with **the companion runtime**.
- **Liquid Memory-to-Matrix:** Replacing giant frozen FFN/knowledge weights with dynamically retrieved memory blocks (`memory store` -> factored low-rank `A*B` micro-LoRA slots + direct Product-Key/KV value banks + consolidated ternary `1.58-bit` LUTs) so learning takes effect on the next turn without retraining.
- **SEEKING / Learning Drive:** Primary Panksepp affective attractor in Augur's endocrine loop; curiosity, novelty, prediction error, and verified mastery generate intrinsic drive to learn, test, and consolidate alongside `FEAR`, `PANIC`, `CARE`, `RAGE`, `LUST`, and `PLAY`.
- **Mind's Eye (Visual Scratchpad):** Internal spatial/visual working canvas (2D/3D scene graph + coordinate canvas + step simulator) used inside Augur's reasoning loop before answering.
- **Sovereign Spine:** Minimal syntax, key-routing, and matrix-composition core that executes retrieved liquid memory matrices without requiring giant frozen third-party knowledge weights.
- **4 RSI Layers (Recursive Self-Improvement Stack):**
  - **RSI Layer 1 (Retrieval & Memory Accuracy Compounding):** Indexing verified lessons, corrections, and skills into `memory store` + liquid slots for turn `t+1` recall.
  - **RSI Layer 2 (Self-Diagnosis & Kernel/Latency Optimization):** Closed-loop telemetry diagnosis compiling faster `T-MAC` LUTs and lower-RSS execution paths.
  - **RSI Layer 3 (Trajectory & Skill Learning Curve Compounding):** Compiling solved multi-step patterns into Skills that reduce future error and rework rates.
  - **RSI Layer 4 (Mechanical Ratchet):** Every failure converts into a permanent deterministic gate, regression test, and auto-rollback to `parent_block_sha256` so regressions cannot recur.
- **Embodiment Bridge (`augur.embodiment-bridge/1`):** Open wire protocol in `augur-embodiment-sdk` connecting an Augur daemon to any simulation or robot backend; generic schemas for chat, parties, tasks, motion intents, speech, and world state.
- **Sight Frame:** Deterministic 192x192 RGB egocentric tactical frame encoded by `augur-embodiment-sdk::sight` (hex/PNG/SHA-256 views) for downstream vision encoders.
- **Spatial Learning Map:** Persistent 2m x 2m XZ grid of hazard and safe-corridor cells learned from obstacle feelers, stall events, and clean traversal (`augur-embodiment-sdk::spatial_map`), with proactive repulsion and forward lookahead steering.
- **Vertical Thrust Assist:** Generic burst/mid-air movement capability in the embodiment motion-intent schema (`burst_assist`), backend-defined.
