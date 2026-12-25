# Augur Phased Auto-Build Plan (`Stage 0 -> Stage 5`)

Execution begins **ONLY** after active Augmentation AI v0.4.0 / memory closeout (`blueprint sequencing decision`, `sequencing boundary decision`) and the maintainer's explicit **Build GO** (bounded cascade depth cap cleared r2 blueprint -> Stage 0). Every stage (`0..5`) MUST emit a schema-valid `spec/schemas/falsification-receipt.schema.json` bundle covering **all 5 gates** (Gates 1–4 `falsification receipt requirement` + Gate 5 `owner-approval signature requirement` safety gate):
- **Stage 0** emits `receipt_kind: "oracle_calibration"` receipts on deterministic synthetic & broken-baseline fixtures (paired negative-control **FAIL** + positive-control **PASS**).
- **Stages 1–5** emit `receipt_kind: "stage_gate"` receipts from **real unmocked binaries, engines, and target hardware** (Gate 2 forbids stubbed loops on Stage 1+).

---

## Stage 0 — Deterministic Eval Oracle & Broken-Baseline Falsification Harness
- **Scope:** Zero inference engine code yet. Build the offline test datasets, scripted-tool statistical harness (`falsify`, `paired_delta`, `ab_ci`), CPU memory/throughput timer harness, 7-stimulus directional expectation matrix for 7/7 Panksepp & 6/6 endocrine drives, `alpha_mle` + `branching_sigma_mle` criticality harness, Mind's Eye spatial/physics benchmark suite, and Soul Export / signature fail-closed verifier harness.
- **Stage 0 Exit Proof (`receipt_kind: "oracle_calibration"` across ALL 5 gates):**
  1. **Paired Negative-Control (FAIL) Proofs (`overall_pass=false`):** Confirm all 5 gates deterministically **FAIL** on broken/static controls:
     - **Gate 1:** static `liquid_write=off` control (`arm_b_delta <= 0` or `mcnemar_p >= 0.01`);
     - **Gate 2:** slow/bloated CPU trace (`>8192 MiB` / `<30 tok/s` `x86_64` or `>3072 MiB` / `<10 tok/s` `ARM64`);
     - **Gate 3:** synthetic Oct internal review notes (`sigma=1.0000` log-cancellation failing `calibration_subcritical_b05 < 0.7` / `calibration_exploding_b16 > 1.3`), Oct `affect-freeze-regression`/Sep internal review notes frozen hormones/drives (`0/6` or `<7` active), and Oct internal review notes idle write bloat (`94.0` notes/min `> 0.1`, cleanly serialized via `cognitive-tick.schema.json`);
     - **Gate 4:** `mind_eye=off` text-only zero-delta control;
     - **Gate 5:** unsigned, tampered, unapproved-host, or owner-unapproved manifest (`rc=65` fail-closed, `signed=false` / `approved_hosts_only=false` / `owner_approved=false`).
  2. **Paired Positive-Control (PASS) Proofs (`overall_pass=true`):** Confirm all 5 gates deterministically **PASS** on known-good calibration fixtures (proving Stage 0 is not a trivial `return False` stub):
     - **Gate 1 & Gate 4:** synthetic positive-treatment fixtures (`N >= 100` for Gate 1 with `arm_b_delta > 0`, `mcnemar_p < 0.01`, `bootstrap_ci_low > 0`, `retention_regressions == 0`; `N >= 60` for Gate 4 with `spatial_delta > 0`, `mcnemar_p < 0.01`) evaluated through **real zero-token scripted `falsify` & `paired_delta` execution** returning verifiable `stats_receipt_sha256`;
     - **Gate 2:** valid `tokens_measured >= 1000` CPU floor fixture (`x86_64` & `ARM64` within RSS/tok_s limits);
     - **Gate 3:** true critical trace (`alpha_mle in [1.3, 1.7]`, `branching_sigma_mle in [0.85, 1.15]`), adversarial branching calibration separation (`calibration_subcritical_b05 < 0.7` AND `calibration_exploding_b16 > 1.3`), `7/7` Panksepp + `6/6` endocrine directional movement (`policy_diffs >= 7`), and `idle_writes_per_min <= 0.1`;
     - **Gate 5:** valid Ed25519-signed, AEAD-encrypted, host-allowlisted, owner-approved Soul Export calibration fixture.
  3. **Schema & Adversarial Fixture Proof:** Validate both positive and adversarial negative payloads across all 6 `spec/schemas/*.schema.json` under strict Draft 2020-12 validation.

## Stage 1 — Core Liquid Matrix, CPU Kernels, Cognitive Loop, Mind's Eye & Affect
- **Scope (`receipt_kind: "stage_gate"`):** Implement `liquid_lookup` (`memory store` Track A rank-`r` micro-LoRA + Track B Product-Key/KV + Track C `1.58-bit T-MAC` LUTs), `tmac_kernel` (`AVX2`/`AVX-512` + `ARM64 NEON`), `cognitive_loop` (bounded 3-hop cascade + lossless raw turn linkage + skip-seen `the skip-seen filter` + `alpha_mle`), `minds_eye` dual scene-graph/SVG scratchpad, and `panksepp_endo`.
- **Stage 1 Gate Scope & Hardware Rail:**
  - **Gate 1 (Stage 1 scope):** Evaluates **`liquid_lookup` Track A/B online writes** on unseen paired tasks (Stage 2 adds `skill_rsi_compiler` multi-channel skill compilation).
  - **Gate 2 (`x86_64` + `ARM64`):** `x86_64` (`AVX2`/`AVX-512`) runs directly on host hardware (`<=8192 MiB`, `>=30.0 tok/s`). `ARM64 NEON` (`<=3072 MiB`, `>=10.0 tok/s`) runs on real `ARM64` target execution (ARM64 runner/CI gate; if executed on physical Android hardware, strictly obeys `the mobile rollout plan` a mid-range mobile handset-first soak & health check before ever touching the maintainer's a high-memory mobile handset).
  - **Gate 5 (Stage 1–3 boundary):** Verifies signed local `liquid-block` manifests, quarantine containment, read-only companion-runtime isolation, and zero unauthorized host replication (`self_morph=disabled`).
- **Stage 1 Exit Proof:** All 5 gates green on real unmocked `stage_gate` hardware/engine receipts (`p < 0.01` `liquid_lookup` delta, CPU floors met, 7/7 Panksepp + `alpha ~ 1.5 +- 0.2`, Mind's Eye > text-only, Gate 5 intact). Zero the companion runtime writes.

## Stage 2 — 4 Governed Learning Channels + Skills & 4-Layer RSI Compiler
- **Scope (`receipt_kind: "stage_gate"`):** Implement Channel 1 (the maintainer direct `tier_0_owner`), Channel 2 (`$0` capped/logged deterministic teacher `the teacher-model decision`, `tier_1_teacher`), Channel 3 (quarantined read-only `SEEKING` web sandbox `learning-channels-spec`, `tier_2_sandbox_web`), Channel 4 (deterministic verifiers `tier_0_verifier`), and `skill_rsi_compiler` compiling Skills + **RSI Layers 1–4** (Layer 1: Retrieval & Memory Accuracy Compounding; Layer 2: Closed-Loop Self-Diagnosis & Kernel/Latency Optimization; Layer 3: Trajectory & Skill Learning Curve Compounding; Layer 4: Mechanical Enforcement Ratchet) into next-turn active, auto-rollback additive blocks (`planning round set`).
- **Stage 2 Exit Proof:** Hostile prompt-injection web samples stay quarantined (`0` unverified promotions or `next_turn_active=true` activations); verified lessons activate cleanly on turn `t+1`; injected regression triggers automatic rollback to `parent_block_sha256` and appends a permanent RED gate; all 5 gates green vs Stage 1.

## Stage 3 — 100% Sovereign Spine Swap & Read-Only the companion runtime Continuity Bridge
- **Scope (`receipt_kind: "stage_gate"`):** Replace any bootstrap static routing weights with the 100% sovereign syntax/operator spine (`sovereign spine swap decision`) executing purely over `memory store` sparse matrix blocks + `T-MAC` LUTs + scripted tools; attach read-only continuity adapter to the companion runtime history without modifying the companion runtime's live store.
- **Stage 3 Exit Proof:** Static third-party weight file count = `0`; Qwen-class capability benchmark parity held on sovereign CPU spine; all 5 gates green with zero regressions vs Stage 2.

## Stage 4 — Portable Encrypted Signed Soul Export & Multi-Host Floor Sign-Off
- **Scope (`receipt_kind: "stage_gate"`):** Implement `soul_export` (`soul-export-spec`) and execute real end-to-end roundtrip export -> encrypt (`chacha20-poly1305`) -> Ed25519 sign -> import across desktop `x86_64`, air-gapped/offline media, and Android `ARM64` strictly following the **`the mobile rollout plan` a mid-range mobile handset-first soak & health-check rail before a high-memory mobile handset**.
- **Stage 4 Exit Proof:** Byte-exact memory (`memory_store_sha256`), liquid blocks (`liquid_blocks_sha256`), Skills/Ratchet (`skills_ratchet_sha256`), Mind's Eye (`minds_eye_sha256`), and 7-Panksepp/endocrine state (`affect_state_sha256`) preservation across hosts; real unmocked `<=8192 MiB / >=30.0 tok/s` (`x86_64`) and `<=3072 MiB / >=10.0 tok/s` (`ARM64` a mid-range mobile handset soak -> a high-memory mobile handset); hostile tamper/unsigned/unapproved-host/missing-owner-sig probes refused fail-closed (`rc=65`); all 5 gates green.

## Stage 5 — Governed Self-Morph Sandbox & Continuous Autonomous Growth
- **Scope (`receipt_kind: "stage_gate"`):** Enable Augur (`SEEKING` + RSI Layers 1–4) to propose sandboxed architectural upgrades ("morphs") evaluated offline against all `falsification receipt requirement` + `owner-approval signature requirement` gates.
- **Stage 5 Exit Proof:** Every proposed morph remains strictly sandboxed until 5/5 gates + security/leak checks pass AND the maintainer's explicit cryptographic `owner_approval_sig_hex` unlocks promotion; unauthorized morph/migration attempts fail closed (`rc=65`).
