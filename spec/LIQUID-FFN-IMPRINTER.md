# Augur Liquid-FFN Imprinter & Healing Specification (`augur.liquid-ffn-block/1`)

- **ADR Reference:** `docs/adr/0002-hybrid-dual-lookup-liquid-matrix-and-cpu-kernels.md`
- **Owner Authorization:** Decisions `imprinter-offline-design` & `teacher-adapter-seam` (`2026-12-13`, offline build at `$0` prior to any GPU spend, pluggable multi-family teacher adapter seam)
- **Schema:** `spec/schemas/liquid-ffn-block.v1.schema.json`
- **Modules:** `stage1/liquid_ffn_imprinter.py`, `stage1/vast_heal_liquid_ffn.py`

## 1. Objective

Replace static, monolithic dense transformer FFN weights (`W_gate`, `W_up`, `W_down`) with sparse, additive, cryptographically pinned **memory-store-indexed Liquid-FFN blocks** evaluated on CPU without ever loading the full dense matrix into RAM:

```text
W_eff(x) = W_spine_tmac + sum_{k in TopK(x)} alpha_k * (A_k @ B_k)
FFN(x)   = sum_{k in TopK(x)} W_down,k ( SiLU(W_gate,k x) * (W_up,k x) )
```

Every block combines all three ADR 0002 tracks in one content-addressed record (`schema_version = "augur.liquid-ffn-block/1"`):

| Track | Representation | Purpose | On-Disk Layout |
|---|---|---|---|
| **Track A** | Factored low-rank micro-LoRA (`A_k`, `B_k`), `rank r in {4, 8, 16, 32}` | Recovers top-`r` singular directions of the ternary quantization residual `R = W - W_tmac`, lifting cosine fidelity while remaining tiny and locally healable. | Symmetric `int8` + scale or IEEE-754 `fp16` slice in `liquid_blocks.bin`, SHA-256 pinned per matrix. |
| **Track B** | Product-Key / semantic routing centroid (`centroid_key`, `pkm_subkey_hi`, `pkm_subkey_lo`) | Routes incoming hidden vector `x` (or domain query key) to top-`K` active clusters within `RECALL_K = 50` candidate ceiling. | Unit-normalized float arrays stored in the `liquid_blocks.jsonl` manifest so routing never touches unselected binary weight slices. |
| **Track C** | `1.58-bit` ternary `{-1, 0, +1}` `T-MAC` LUT pack + per-row absmean scales | Captures dense bulk sign structure at `0.25 bytes/weight` (4 trits/byte nibble LUT layout compatible with `stage1/tmac_native.c` AVX2/NEON `augur_tmac_gemv`). | Packed nibble bytes in `liquid_blocks.bin`, per-row absmean `row_scales` in manifest, SHA-256 pinned per matrix. |

## 2. Imprinting Pipeline (`stage1/liquid_ffn_imprinter.py`)

1. **Clustered Neuron Partitioning:** Group FFN neurons by cosine similarity of their normalized `(W_gate[j], W_up[j])` input directions via deterministic k-means++ into balanced clusters whose widths are multiples of 4 (matching `tmac_native.c`'s 4-trit/byte packing with zero padding distortion).
2. **Track C — 1.58-Bit Ternary Absmean Quantization:** For every row `i` of each cluster sub-matrix `W` (`gate`, `up`, `down`):
   - `gamma_i = mean(|W[i, :]|)`
   - `T[i, j] = clip(round(W[i, j] / gamma_i), -1, +1)` (or `0` when `gamma_i == 0`)
   - Pack `T` directly through Stage 1's compiled C11 `pack_ternary_trits()` (`stage1/tmac_kernel.py`).
3. **Track A — Residual Truncated SVD (`r in {4, 8, 16, 32}`):**
   - Form quantization residual `R = W - diag(gamma) @ T`.
   - Compute deterministic truncated SVD `R ≈ U_r diag(S_r) V_r^T` via block power iteration with Gram-Schmidt orthonormalization, setting `A = U_r sqrt(S_r)`, `B = sqrt(S_r) V_r^T` so `W_approx = W_tmac + A @ B`.
   - Quantize `(A, B)` to `int8` (symmetric scale) or `fp16` (`<e`).
4. **Content Pinning & Signing:** Append raw binary payloads to `liquid_blocks.bin` (recording exact `pack_offset` and `pack_bytes`), compute `packed_sha256`, `factors_sha256`, `payload_sha256`, and `block_sha256`, Ed25519-sign the canonical manifest via `stage1/liquid_lookup.py`, and append one JSON line to `liquid_blocks.jsonl`.

## 3. Sparse On-Demand CPU Evaluation

During inference for hidden state `x`:
1. Score only `status == "active"` non-quarantined manifests using Track B centroids + Product-Key similarity, bounded strictly by `RECALL_K = 50`.
2. Select top-`K` blocks and seek **only** those `K` byte ranges from `liquid_blocks.bin` — never loading unselected clusters or dense matrices.
3. Verify `payload_sha256`, `packed_sha256`, `factors_sha256`, `block_sha256`, and Ed25519 signature fail-closed on read.
4. Execute Track C via Stage 1's compiled C11 AVX2/NEON `tmac_lut_matvec()` scaled by per-row `row_scales`, add Track A's dequantized `alpha * A_k (B_k x)`, apply `SiLU(gate) * up`, and accumulate `down` across the `K` active blocks.

## 4. Additive Online Growth & Instant Mechanical Rollback

- **Additive Growth:** Imprinting a new domain expert (e.g., distilled from `gemma-4-26b-a4b-qat` or `the open teacher model`) appends new signed blocks to `liquid_blocks.jsonl` and `liquid_blocks.bin` without touching existing lines or binary offsets. Previously imprinted domains retain exact bit-for-bit outputs (`0.0` drift; zero catastrophic forgetting).
- **Supersession & Instant Rollback:** Replacing a domain block appends a new manifest with `parent_block_sha256` and `supersedes_block_id` pointing to the prior block. Rolling back a bad block appends a signed `status = "rolled_back"` event referencing the bad block's `block_sha256`, immediately restoring the parent block as active with zero weight re-training and zero destructive deletion.

## 5. Pre-Staged Vast.ai Layer-Wise Alignment & KL Healing (`stage1/vast_heal_liquid_ffn.py`)

Targets a thin **Gemma 4 E2B Attention+Tokenizer spine** paired with memory-store-retrieved liquid FFN blocks and optional domain-expert distillation teachers (`gemma-4-26b-a4b-qat`, `the open teacher model`):

1. **Layer-Wise `NoProp` Hidden-State MSE Alignment:** For each layer `l` independently, freeze spine attention and ternary `T-MAC` base weights, and update only the active Track A micro-LoRA factors `(A_k, B_k)` to minimize `mean(||h_student[l] - h_teacher[l]||_2^2)` without constructing a global backprop graph.
2. **Logit KL-Divergence Healing:** Minimize `T^2 * KL(softmax(z_teacher / T) || softmax(z_student / T))` over the final layer's active liquid LoRA factors.
3. **Mandatory 3-Seed Teacher-Off Falsification Gate (`101`, `202`, `303`):** Before exporting any healed liquid bank, evaluate held-out prompts with the teacher disabled across all three seeds. Export is refused fail-closed unless healed blocks strictly reduce both MSE and KL divergence while improving hidden-state cosine similarity on all `3/3` seeds.
4. **Hard Cost & Safety Guards:** Defaults to `--dry-run` (zero writes, zero network), honors `AUG_READONLY_GATE=1` (`exit 64`), enforces a hard `--budget-usd-cap 4.00` ceiling, never stores hardcoded credentials, and requires explicit owner decision authorization flags for any live Vast launch.

## 6. Pluggable `TeacherImprintAdapter` Seam & Cross-Dimension `P_align` (Decision `teacher-adapter-seam`)

To ensure Augur never locks to a single teacher architecture (Gemma 4 dense/MoE, the open teacher vendor, Qwen, Llama, or closed-weight API teachers), `stage1/liquid_ffn_imprinter.py` exposes an architecture-agnostic `TeacherImprintAdapter` seam + `CrossDimAligner` projection that maps **any** teacher family straight into the single canonical `augur.liquid-ffn-block/1` format:

1. **Cross-Dimension Projection (`CrossDimAligner`):**
   - Maps teacher hidden width `d_teacher` to Augur spine width `d_augur` via `P_align` (`d_teacher x d_augur`) and `P_out` (`d_augur x d_teacher`):
     - `CrossDimAligner.orthogonal(d_teacher, d_augur)` (deterministic Gram-Schmidt semi-orthogonal isometry: `P^T P = I` when `d_teacher >= d_augur`)
     - `CrossDimAligner.fit_from_pairs(augur_states, teacher_states, ridge=1e-4)` (exact ridge least-squares alignment from paired calibration hidden states)
   - Projects teacher weights algebraically via `W_gate_a = W_gate_t @ P_align`, `W_up_a = W_up_t @ P_align`, `W_down_a = P_out @ W_down_t`, so `FFN_augur(x_a) == P_out @ FFN_teacher(P_align @ x_a)` before quantization, and projects routing keys via `normalize(P_align^T @ k_t)`.
2. **Concrete Built-In Adapters & Runtime Registry (`ADAPTER_REGISTRY` / `register_adapter` / `imprint_via_adapter`):**
   - **`DenseSwiGLUAdapter`:** Imprints dense SwiGLU layers (Gemma 4 dense, Llama, Qwen dense) of arbitrary `d_teacher` via `P_align` + balanced cosine clustering.
   - **`MoEExpertAdapter`:** Imprints selected sparse MoE experts (`MoEExpertSpec`: Gemma 4 26B A4B, the open teacher vendor MoE, Qwen MoE), projecting both expert matrices and router centroid keys from `d_teacher -> d_augur`.
   - **`TraceDistillAdapter`:** Synthesizes canonical SwiGLU liquid blocks directly from black-box `(input_states, target_outputs)` distillation traces via ridge least-squares when raw teacher weights are unavailable.
   - **Extensibility:** Any future model family registers a custom `TeacherImprintAdapter` subclass at runtime via `register_adapter(name, cls)` without touching the imprinter core or the `augur.liquid-ffn-block/1` schema.
