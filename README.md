# Augur

[![Augur CI](https://github.com/augmentation-ai/Augur/actions/workflows/ci.yml/badge.svg)](https://github.com/augmentation-ai/Augur/actions/workflows/ci.yml)
[![Security Policy](https://img.shields.io/badge/security-SECURITY.md-blue)](SECURITY.md)
[![Commercial License](https://img.shields.io/badge/commercial-admin%40augmentationai.com-green)](COMMERCIAL-LICENSE.md)

Augur is a pure-Rust local inference and agent runtime built by Augmentation AI.
The core runtime and embodiment SDK (`v0.5.0`) remain permissively licensed under
**Apache-2.0**, while the `v0.6.0` frontier compression, distillation-evolution,
visual-triage, and edge mesh capability crates under `agpl-crates/` are shipped
under **AGPL-3.0-only** with optional **Commercial Dual-Licensing**.

## Star the repository

If Augur runs your local inference, please star the repository on GitHub - it is
the simplest way to support continued CPU-first, open-source development:

**https://github.com/augmentation-ai/Augur**

## Dual-License Matrix

| Layer | Crates / Directories | License | Commercial Dual-License |
|---|---|---|---|
| **Apache-2.0 Base Runtime & SDK** | `augur-monolith/`, `augur-liquid-core/`, `augur-neuron-index/`, `augur-moe-mmap/`, `augur-gemma4-infer/`, `augur-gemma4-moe-infer/`, `augur-gpt-oss-moe/`, `augur-nemotron-moe/`, `augur-memcodec/`, `augur-mesh-bus/`, `augur-sleep-rsi/`, `augur-oracle/`, `augur-embodiment-sdk/`, `stage0/`, `scripts/` | **Apache-2.0** ([LICENSE](LICENSE)) | Permissive base; stays uncontaminated by copyleft. |
| **AGPL-3.0-only Crown Jewels (`v0.6.0`)** | `agpl-crates/augur-ultra-compress/`, `agpl-crates/augur-distill-evolution/` | **AGPL-3.0-only** ([LICENSE-AGPL-3.0](LICENSE-AGPL-3.0)) | Commercial license via Augmentation AI (`admin@augmentationai.com`, [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)). |

**One-Way Boundary Enforced by CI:** `AGPL-3.0-only` crates under `agpl-crates/`
remain strictly isolated from all `Apache-2.0` targets. No `Apache-2.0` crate ever
depends on any crate under `agpl-crates/`. Automated CI verifies this boundary on
every commit via `scripts/check_license_boundary.py` and `scripts/preship-augur.sh --repo .`.

## Crown-Jewel Add-Ons (`agpl-crates/`, AGPL-3.0-only)

- **`agpl-crates/augur-ultra-compress/`**: Zero-dependency pure-Rust sub-2-bit MoE
  expert compression and asymmetric sub-4-bit KV-cache library and CLI:
  - **AWHT156 (`WhtQ1_56`, `1.5625 bpw`)**, `WhtQ1_75` (`1.75 bpw`), and `WhtQ2_25`
    (`2.25 bpw`) orthogonal `H_32` Walsh-Hadamard kernels with super-block (`256`)
    padding alignment (`cols=704 -> 768`), AVX2+FMA fast paths + portable scalar
    fallback, fail-closed `AWHT156\x01` pack/unpack codec with SHA-256 footer
    integrity, and cosine similarity parity verification.
  - **KIVI (`KiviLayerCache`, `KiviQ4` / `KiviQ2`)**: Per-channel key quantization
    (`group=64`) + per-token value quantization with FP16 attention sinks,
    residual window, range unpack (`unpack_range`), and exact `truncate`.
- **`agpl-crates/augur-distill-evolution/`**: Zero-dependency, game-agnostic
  distillation, curation, visual-triage, and capability registry suite:
  - **7-Domain Distillation Bridge**: Classifies trajectories across 7 normalized
    domains (`chat_short`, `code_math`, `general`, `long_doc`, `rust_systems`,
    `tool_json`, `vision_multimodal`), scrubs secret patterns, deduplicates by
    SHA-256, emits `cluster: null`-safe observations, and generates FNV-1a CRC64
    signed `AUGNIDX1` heatmaps.
  - **Speculative KL Curator**: Curates target-vs-draft mismatch traces into
    deduplicated `eagle_draft_sft`, `router_calib`, and `dpo_pairs` datasets.
  - **Deterministic RGBA Visual Triage & HMAC Mesh Card**: Pure-std RGBA anomaly
    detector (`black_frame`, `hud_clipping_or_overbright`, `luminance_spike`,
    `terrain_hole_or_void`, `48`-dim L2-normalized embedding), SSRF-safe mesh
    registry, and constant-time HMAC-SHA256 (`X-Augur-Signature-256`) verification.

## Core Apache-2.0 Components (v0.5.0 Base)

- **`augur` (`augur-monolith/`)**: Persistent pure-Rust resident daemon and JSON-RPC worker with SSE streaming, multi-step scripted tool execution, mid-turn steering (`turn/steer` + `turn/checkpoint`), HTTP status bridge, deterministic idle-sleep routing consolidation (`neuron_refresh`), and peer mesh/sleep crates (`augur-mesh-bus`, `augur-moe-mmap`, `augur-sleep-rsi`).
- **`augur-liquid-core` (`augur-liquid-core/`)**: 4-tier HTTP/SSE router (`fast`, `general`, `reasoning`, `long`) with lossless microsecond turn planner, FNV-1a CRC-checked hot-reloadable heatmap, and open-descriptor inode-reuse protection.
- **`augur-neuron-index` (`augur-neuron-index/`)**: Zero-dependency `AUGNIDX1` sparse neuron index library and CLI supporting CRC32C-verified binary heatmaps, sparse FFN execution, domain vocabulary shortlists, early-exit confidence gating, and deterministic offline heatmap training.
- **`augur-gemma4-infer`**, **`augur-gemma4-moe-infer`**, **`augur-gpt-oss-moe`**, **`augur-nemotron-moe`**: Pure-Rust dense and MoE mmap-streaming inference engines with SIMD/VNNI kernels, coalesced `madvise(MADV_WILLNEED)` batch prefaulting, routing-trace export, and client-disconnect abort.
- **`augur-embodiment-sdk` (`augur-embodiment-sdk/`)**: Open, game-agnostic embodiment protocol (`augur.embodiment-bridge/1`), pure-std 192x192 sight-frame encoder, persistent 2m x 2m XZ-grid hazard/corridor map, and loopback STT relay client.
- **Verification & Tooling (`stage0/`, `augur-oracle/`, `scripts/`)**: Stage-0 deterministic 5-gate falsification oracle, Draft 2020-12 JSON Schemas, dual-license preship audit (`scripts/preship-augur.sh`), and unified steering benchmark harness (`scripts/bench-augur-unified.sh`).

## Verified CPU & Kernel Benchmarks

Every number below cites the exact hardware profile, scope, or unit geometry in which it was measured:

| Workload / Benchmark | Attribution Scope | Measured Result | Engineering Note |
|---|---|---|---|
| **Gemma 4 E4B (`--kv-quant q8`, 8t)** | Real open weights on 61 GiB AVX-512 VNNI x86_64 Linux host | `10.97 tok/s` Rust (`10.02 tok/s` math); exact arithmetic live in `0.743 s` | Opt-in 8-bit symmetric quantized KV cache (lossy per-head quantization with coherent output parity on tested prompts) |
| **Gemma 4 E4B (VNNI `SparseFfn::down` + shortlist early-exit)** | Real open weights on 61 GiB AVX-512 VNNI x86_64 Linux host | `18.11 tok/s` raw decode (`1.92x` vs `9.41 tok/s` baseline) | Static `20%-50%` global FFN pruning stays opt-in/disabled by default pending fine-tuned masks |
| **AWHT156 Mixed MoE Weight Footprint (`25.25B` 26B-A4B geometry)** | Model-geometry budget + packed `AWHT156\x01` binary parity suite (`augur-ultra-compress`) | `14.39 GB` uniform Q4 -> `6.39 GB` mixed (8% Q4_0 hot + 92% `WhtQ1_56` cold + `114.1 MB` draft head; `2.25x` smaller) | Real `704x2816` AVX2+FMA cold DRAM sweep: `0.326 ms` Q4_0 vs `0.205 ms` `WhtQ1_56` (`1.59x` matvec speedup) |
| **KIVI Asymmetric KV-Cache (`128K` context, 26B-A4B geometry)** | 128K (`131,072` pos) geometry budget + live 128K single-head allocation benchmark | `2,894.07 MB` FP16 -> `768.74 MB` KIVI-Q4 (`3.76x`) -> `384.37 MB` KIVI-Q2 (`7.53x`) | Live 128K single-head RAM `134,217,728 B -> 19,454,720 B` (`6.90x` smaller, `attn_cos=0.96782`) |
| **Sparse FFN Microbenchmark (`neuron_tests::synthetic_speed`)** | Release-build synthetic expert-bank FFN benchmark (`augur-gemma4-moe-infer`) | `8.105562 ms` dense -> `2.440993 ms` sparse (`3.32x` speedup) | Exact lossless full-vocab target verify preserved alongside loaded neuron shortlist |
| **7-Domain Turn Planner (`AUGNIDX1`)** | E2E loopback router verification across all 7 domains (`augur-liquid-core`) | `planner_fallback_hits = 0` across `7` routed probes (`0%` fallback) | Hot-reloadable FNV-1a CRC64 heatmap + `0600` observation trail (`6 - 13 us` p99 planner latency) |
| **MoE Prefaulted Stream (`MADV_WILLNEED`)** | Real weights, 61 GiB AVX-512 VNNI x86_64 host | `0.75 - 1.06 tok/s` (26B MoE); `0.35 - 0.75 tok/s` (120B MoE) | Coalesced `14` spans advising `64.0 MiB` (`100%` lossless) |

## Build, Test & Verify Offline

Requires a stable Rust toolchain with `clippy`, Cargo, Python 3.11+, Node.js (with `ajv-cli`), and `shellcheck`:

```sh
# 1. Verify Apache-2.0 / AGPL-3.0-only boundary and clean-room audit
python3 -IB scripts/check_license_boundary.py --repo .
bash scripts/preship-augur.sh --repo .

# 2. Check Apache-2.0 base crates (all targets, locked)
cargo check --manifest-path augur-embodiment-sdk/Cargo.toml --all-targets --locked
cargo check --manifest-path augur-moe-mmap/Cargo.toml --all-targets --locked
cargo check --manifest-path augur-neuron-index/Cargo.toml --all-targets --locked
cargo check --manifest-path augur-liquid-core/Cargo.toml --all-targets --locked
cargo check --manifest-path augur-monolith/Cargo.toml --all-targets --locked

# 3. Test and clippy-verify AGPL-3.0-only crown-jewel crates (100% offline & locked)
cargo test --manifest-path agpl-crates/augur-ultra-compress/Cargo.toml --offline --locked
cargo clippy --manifest-path agpl-crates/augur-ultra-compress/Cargo.toml --all-targets --offline --locked -- -D warnings
cargo test --manifest-path agpl-crates/augur-distill-evolution/Cargo.toml --offline --locked
cargo clippy --manifest-path agpl-crates/augur-distill-evolution/Cargo.toml --all-targets --offline --locked -- -D warnings

# 4. Run Stage-0, Python gate, and boundary tests
python3 -IB -m unittest discover -s stage0/tests -p 'test_*.py'
python3 -IB scripts/tests/test_preship_augur.py
python3 -IB scripts/tests/test_check_license_boundary.py
python3 -IB scripts/tests/test_bench_augur_unified.py
```

## Security & Commercial Licensing

- **Security disclosures:** see [SECURITY.md](SECURITY.md) (`admin@augmentationai.com`).
- **Apache-2.0 base:** see [LICENSE](LICENSE) and [NOTICE](NOTICE). Upstream model weights are governed separately under [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **AGPL-3.0-only crown jewels & commercial dual-license:** see [LICENSE-AGPL-3.0](LICENSE-AGPL-3.0) and [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) (`admin@augmentationai.com`).
