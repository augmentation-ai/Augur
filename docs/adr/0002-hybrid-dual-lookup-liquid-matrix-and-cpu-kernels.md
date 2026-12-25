# ADR 0002: Hybrid Dual-Lookup Liquid Matrix & Pure-CPU Kernel Stack

- **Status:** Accepted (`2026-12-08`)
- **Decisions:** `planning charter A`, `sovereign spine swap decision`, `developmental bootstrap decision`, `hardware-floor-spec`

## Context
Standard LLMs lock world knowledge, procedures, and calibration inside billions of dense `FP16`/`INT4` FFN parameters requiring GPU memory bandwidth and offline gradient retraining to update. That prevents instant online learning and breaks CPU memory budgets (`<=8 GB` desktop, `<=3 GB` mobile).

## Decision
Replace static dense FFN knowledge matrices with a **Hybrid Dual-Lookup Liquid Matrix** backed directly by `memory store`:
1. **Track A — Factored Low-Rank Micro-LoRA Blocks (`W_eff = W_spine + sum_k alpha_k * (A_k * B_k)`):** Retrieved top-`K` sparse rank-`r` (`r in {4, 8, 16}`) operator deltas indexed per domain/skill/entity key in `memory store`, giving compositional generalization without touching the core spine.
2. **Track B — Direct Product-Key Memory & Infini-Attention Compressive Banks:** O(1) sub-linear Product-Key lookup (`PKM`) over massive factual key-value slots plus bounded compressive residual state for instant single-turn associative recall.
3. **Track C — Ternary `1.58-bit` `T-MAC` LUT Consolidated Kernels:** Frequently verified/consolidated liquid blocks compile into `{-1, 0, +1}` weight packs evaluated on CPU via bit-sliced LUT gather/add (`AVX2`/`AVX-512` on `x86_64`, `NEON` on ARM64), eliminating floating-point `GEMM` bottlenecks.
4. **Online Surprise Gating & Local Alignment (`Titans` + `NoProp`):**
   - Surprise score `rho_t = ||prediction_error_t||_2 / (sigma_baseline + eps)` gates fast associative writes (`MemBank`) vs candidate micro-LoRA consolidation.
   - Localized layer-wise non-backprop alignment (`NoProp` style) avoids global backprop graphs on CPU.
5. **Memory-Assisted Speculative Decoding + Scripted-Tool Offload:** Candidate token drafts are proposed directly from top retrieved episodic/procedural trajectories and verified in parallel on CPU; exact math, counts, stats, and dates offload deterministically to zero-token scripted tools (`developmental bootstrap decision`).
6. **Hardware Floor (`hardware-floor-spec`):** Single shared liquid-block binary/format hitting **`<=8 GB RAM` & `>=30 tok/s` (`x86_64` AVX2/AVX-512)** and **`<=3 GB RAM` & `>=10 tok/s` (`a high-memory mobile handset ARM64 NEON`)**.
