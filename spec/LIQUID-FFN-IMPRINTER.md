# Liquid feed-forward blocks (`augur.liquid-ffn-block/1`)

- **ADR Reference:** `docs/adr/0002-hybrid-dual-lookup-liquid-matrix-and-cpu-kernels.md`
- **Status** Proposed design. Function names below illustrate the interfaces.
- **Schema:** `spec/schemas/liquid-ffn-block.v1.schema.json`

## 1. Objective

The aim is to evaluate a sparse subset of indexed blocks on CPU while limiting the working set of the feed-forward layer.

```text
W_eff(x) = W_spine_tmac + sum_{k in TopK(x)} alpha_k * (A_k @ B_k)
FFN(x)   = sum_{k in TopK(x)} W_down,k ( SiLU(W_gate,k x) * (W_up,k x) )
```

Every block combines all three ADR 0002 tracks in one content-addressed record (`schema_version = "augur.liquid-ffn-block/1"`):

| Track | Representation | Purpose | On-Disk Layout |
|---|---|---|---|
| **Track A** | Factored low-rank micro-LoRA (`A_k`, `B_k`), `rank r in {4, 8, 16, 32}` | Recovers top-`r` singular directions of the ternary quantization residual `R = W - W_tmac`, lifting cosine fidelity while remaining tiny and locally healable. | Symmetric `int8` + scale or IEEE-754 `fp16` slice in `liquid_blocks.bin`, SHA-256 pinned per matrix. |
| **Track B** | Product-Key / semantic routing centroid (`centroid_key`, `pkm_subkey_hi`, `pkm_subkey_lo`) | Routes incoming hidden vector `x` (or domain query key) to top-`K` active clusters within `RECALL_K = 50` candidate ceiling. | Unit-normalized float arrays stored in the `liquid_blocks.jsonl` manifest so routing never touches unselected binary weight slices. |
| **Track C** | `1.58-bit` ternary `{-1, 0, +1}` `T-MAC` LUT pack + per-row absmean scales | Captures dense bulk sign structure at `0.25 bytes/weight` (four ternary values per byte). | Packed bytes in `liquid_blocks.bin`, per-row scales in the manifest and a digest per matrix. |

## 2. Block creation

1. **Clustered Neuron Partitioning:** Group FFN neurons by cosine similarity of their normalized `(W_gate[j], W_up[j])` input directions via deterministic k-means++ into balanced clusters whose widths are multiples of 4 (matching `tmac_native.c`'s 4-trit/byte packing with zero padding distortion).
2. **Track C — 1.58-Bit Ternary Absmean Quantization:** For every row `i` of each cluster sub-matrix `W` (`gate`, `up`, `down`):
   - `gamma_i = mean(|W[i, :]|)`
   - `T[i, j] = clip(round(W[i, j] / gamma_i), -1, +1)` (or `0` when `gamma_i == 0`)
   - Pack `T` using the ternary representation above.
3. **Track A — Residual Truncated SVD (`r in {4, 8, 16, 32}`):**
   - Form quantization residual `R = W - diag(gamma) @ T`.
   - Compute deterministic truncated SVD `R ≈ U_r diag(S_r) V_r^T` via block power iteration with Gram-Schmidt orthonormalization, setting `A = U_r sqrt(S_r)`, `B = sqrt(S_r) V_r^T` so `W_approx = W_tmac + A @ B`.
   - Quantize `(A, B)` to `int8` (symmetric scale) or `fp16` (`<e`).
4. **Content Pinning & Signing:** Append raw binary payloads to `liquid_blocks.bin` (recording exact `pack_offset` and `pack_bytes`), compute `packed_sha256`, `factors_sha256`, `payload_sha256`, and `block_sha256`, Ed25519-sign the canonical manifest, and append one JSON line to `liquid_blocks.jsonl`.

## 3. Sparse On-Demand CPU Evaluation

During inference for hidden state `x`:
1. Score only `status == "active"` non-quarantined manifests using Track B centroids + Product-Key similarity, bounded strictly by `RECALL_K = 50`.
2. Select top-`K` blocks and seek **only** those `K` byte ranges from `liquid_blocks.bin` — never loading unselected clusters or dense matrices.
3. Verify `payload_sha256`, `packed_sha256`, `factors_sha256`, `block_sha256`, and Ed25519 signature fail-closed on read.
4. Execute Track C via an AVX2 or NEON implementation of `tmac_lut_matvec()` scaled by per-row `row_scales`, add Track A's dequantized `alpha * A_k (B_k x)`, apply `SiLU(gate) * up`, and accumulate `down` across the `K` active blocks.

## 4. Updating and reverting blocks

- Append new signed blocks to `liquid_blocks.jsonl` and `liquid_blocks.bin`. Existing offsets stay valid. New routing decisions may still change outputs, so repeat retention tests.
- Record `parent_block_sha256` and `supersedes_block_id`. To revert, append a signed `status = "rolled_back"` event identifying the new block and reactivate its parent.

## 5. Layer alignment and distillation

Keep attention and tokenization fixed during the following experiment.

1. **Layer-Wise `NoProp` Hidden-State MSE Alignment:** For each layer `l` independently, freeze spine attention and ternary `T-MAC` base weights, and update only the active Track A micro-LoRA factors `(A_k, B_k)` to minimize `mean(||h_student[l] - h_teacher[l]||_2^2)` without constructing a global backprop graph.
2. **Logit alignment:** Minimize `T^2 * KL(softmax(z_teacher / T) || softmax(z_student / T))` over the final layer's active liquid LoRA factors.
3. **Mandatory 3-Seed Teacher-Off Falsification Gate (`101`, `202`, `303`):** Before exporting any updated blocks, evaluate held-out prompts with the teacher disabled across all three seeds. Export is refused fail-closed unless healed blocks strictly reduce both MSE and KL divergence while improving hidden-state cosine similarity on all `3/3` seeds.
4. Start with a dry run. Require separate approval for training and export.

## 6. Aligning hidden dimensions

A `TeacherImprintAdapter` maps each input format to a common representation.

1. **Cross-Dimension Projection (`CrossDimAligner`):**
   - Maps teacher hidden width `d_teacher` to Augur spine width `d_augur` via `P_align` (`d_teacher x d_augur`) and `P_out` (`d_augur x d_teacher`):
     - `CrossDimAligner.orthogonal(d_teacher, d_augur)` (deterministic Gram-Schmidt semi-orthogonal isometry: `P^T P = I` when `d_teacher >= d_augur`)
     - `CrossDimAligner.fit_from_pairs(augur_states, teacher_states, ridge=1e-4)` (exact ridge least-squares alignment from paired calibration hidden states)
   - Projects teacher weights algebraically via `W_gate_a = W_gate_t @ P_align`, `W_up_a = W_up_t @ P_align`, `W_down_a = P_out @ W_down_t`, so `FFN_augur(x_a) == P_out @ FFN_teacher(P_align @ x_a)` before quantization, and projects routing keys via `normalize(P_align^T @ k_t)`.
2. **Concrete Built-In Adapters & Runtime Registry (`ADAPTER_REGISTRY` / `register_adapter` / `imprint_via_adapter`):**
   - **`DenseSwiGLUAdapter`:** Imprints dense SwiGLU layers (Gemma 4 dense, Llama, Qwen dense) of arbitrary `d_teacher` via `P_align` + balanced cosine clustering.
   - **`MoEExpertAdapter`:** Imprints selected sparse MoE experts (`MoEExpertSpec`: Gemma 4 26B A4B, DeepSeek MoE, Qwen MoE), projecting both expert matrices and router centroid keys from `d_teacher -> d_augur`.
   - **`TraceDistillAdapter`:** Synthesizes canonical SwiGLU liquid blocks directly from black-box `(input_states, target_outputs)` distillation traces via ridge least-squares when raw teacher weights are unavailable.
   - **Extensibility:** Any future model family registers a custom `TeacherImprintAdapter` subclass at runtime via `register_adapter(name, cls)` without touching the imprinter core or the `augur.liquid-ffn-block/1` schema.
