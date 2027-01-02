# Incremental residual training with frozen BitNet features

Production activation remains on HOLD. This CPU-only test studies three sequential clean corrections and one deliberate conflict. No network, service, production data or GPU is involved. The package contains no checkpoint or hidden-state bytes. No live weights or settings change.

## Provenance

- The verified augur-bitnet-2b4t-auglang-02 manifest hashes to 5d01b708dfdb883ca0fdf34864d09ab874d0698e942af139092a2e6056376542. Its native driver and simd.c are unchanged. The latter hashes to 5ecaf6bce22aadf46f6e9a92e3933d78b1eb397e6581c5a66594c756e57e56c8. This is the only hand-written C in the engine. It packs ternary tiles, runs AVX2 VPSHUFB products and tied output projections, and maintains the synchronous eight-way pthread pool. The trainer reuses the same vocabulary projection. All new code, including gradients, gating, receipts and mutation tests, is AugLang.
- The verified augur-cpu-lora-dream-trainer-02 manifest hashes to ad67d39b024ea1f44b8ed16e900ab2e2d65980cae42e3f7b99fa97d1b6052578. This kit extends its 30-layer hidden-state capture, loss, binary32 storage and slot checks. All nine shared state hashes are compared against that run. Model license terms are preserved separately.

## Data flow

The extractor maps the frozen safetensors payload read-only, checks the header and file digests, and uses the pinned tokenizer. A private layout buffer is built once. After the final normalization, the extractor saves 2560 doubles per position. h0..h2 are lesson set A. h3..h8 are six control positions. h9..h11 are set B and h12..h14 set C. The extractor runs once per replay. Training checks every state against the pinned hash list. The full set exists in scratch up front, but each clean update indexes only its current and prior lessons. Control states are reserved for evaluation through episode 3. Episode 4 intentionally uses the France state with a false placeholder label.

The control paths are greedy frozen continuations. The probe checks every preceding whitespace token as well as the final token. Since the residual is applied only after the final normalization and does not change KV, matching each preceding token permits exact reuse of these cached states. A divergence fails retention. The lesson answers are single token corrections, including partial words. No full response, unseen paraphrase or open-ended generalization claim follows.

## Incremental rule

Each candidate starts with a Merkle-checked reload of the previous active slot. The two float32 factors hold 16 rows of A and 16 columns of B, each of length 2560. Every episode initializes and updates just four previously unused rank directions. Earlier factors remain fixed. Let X contain the lesson states through the current batch, with one column per state. The fresh A rows combine the new dual directions from (X^T X)^-1 X^T using signed Walsh coefficients scaled by two. They initially have zero response on earlier lessons before small seeded perturbations and rounding. The fresh B columns receive a small seeded initialization. A positive-pivot assertion bounds the supported fixture. Correlated inputs outside this fixture may require a better conditioned solver.

For each new lesson, z = A h, u = h + B z and logits = E u, where E is the real tied BF16 embedding table. Stable cross-entropy uses all 128256 entries. The trainer computes g = E^T (softmax - one_hot) with binary64 accumulation. The summed gradients for the four new directions are g z^T for B and (B^T g) h^T for A. One simultaneous step uses rates 0.0008 and 0.0001 respectively. The trainer packs all 81920 coefficients in little-endian binary32 and checks every reloaded value. The retained adapter has rank capacity 16 and uses 12 directions after three clean episodes. The final four are used only by the rejected proposal. This fixed allocation is bounded. An indefinite stream would require a separately qualified consolidation or replacement policy.

## Admission and rollback

Baseline A starts at zero. Each update alternates between A and B. Named Merkle leaves cover weights, model hash, parent and batch identifier. The latter binds the episode tag and hidden manifest digest. External pins bind source and lesson labels. A clean candidate must strictly improve mean new-lesson CE and hit count, hit all new labels, and retain every prior label and all six controls. The poison episode must meet the same rule for its one conflicting objective. Control retention blocks it.

The private trial pointer selects the staged candidate for evaluation. Only admission writes the active pointer. Rejection validates the child and parent and atomically restores the trial pointer once. Prior active pointer bytes and weight hashes must remain unchanged. The last accepted state is B. The rejected A can be reconstructed for audit, but its parameters are omitted from this package. This is a private single-writer fixture. No crash recovery, concurrency guarantee, production update authorization or adversarial signing protocol is implied.
