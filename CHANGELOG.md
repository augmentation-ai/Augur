# Changelog

All notable changes to Augur are documented in this file.

## [Unreleased] - Pure-AugLang v3.0.0 Track (0.6.0)

Adds clean-room Apache-2.0 Pure-AugLang v3.0.0 runtime modules and documentation alongside the released Rust v0.5.0 stack:

### Added
- **AVX2 Local CPU Engine (`auglang/engine-avx2/`)**: Single `205 KB` libc-only AVX2 ELF engine (`GLIBC <= 2.34`, SHA-256 prefix `567caeb4`, zero GPU, zero Python, zero C++) supporting `Nemotron-3.5-Bolt-E4B` (`5.8 GB`), `LFM2.5-8B-A1B` (`4.9 GB`), and `LFM2.5-24B-A2B` (`8.9 GB` MoE) on a 15 GB laptop CPU.
- **2-Bit Walsh-Hadamard KV Compression (`auglang/hadamard-kv/`)**: Opt-in within 4,096 context (`14.22x` smaller: `600 MiB -> 42.19 MiB`, `0.955` logit cosine, `17.94 tok/s` speculative WH2 K4 on repetition with 24/24 accepted; serial WH2 `12.04 - 13.02 tok/s`; open prose K4 `12.59 - 12.60 tok/s`).
- **Offline CPU LoRA Dream Trainer (`auglang/lora-dream-trainer/`)**: Rank-16 CPU LoRA (`320 KB` adapter, `83.192 s` verified promotion, conflict/poison rejection, `13/13` Merkle `A -> B -> A` rollback). Uses generic placeholders in the public replay source.
- **Dynamic Mesh Registry (`auglang/mesh-autodiscover/`)**: Zero-config `augur-dynamic-mesh/1` CLI with RFC 6598 overlay allowlist, atomic `O_NOFOLLOW` writes, dual-BLAKE3 signed heartbeats, Merkle state root, and fast failover.
- **Perpetual Coding Loop (`auglang/forever-coach/`)**: Yield-first self-paced coding, grading, 3-leg double-mutant reversal, persona-bleed refusal, and dual-BLAKE3 signed receipt ratchet.
- **Zero-Libc Helper Ports (`auglang/helpers/`)**: Pure-AugLang v3.0.0 ports (`c11`, `x64-elf`, and Android 15+ `16 KiB` `arm64-elf` targets) for coding index, coherence firewall/ratchet, DPO harvesting, offline skill export, and procedural-memory shrink guarding.
- **Docs**: Added `auglang/README.md` and highlighted the Pure-AugLang v3.0.0 track (including the `2.1 MB` RSS / `2.968 ms` reflex router bridge) in `README.md`, keeping v0.5.0 clearly distinguished as the latest tagged binary release.

## [0.5.0] - 2026-12-24

Adds the open, game-agnostic embodiment layer while preserving the complete Wave B inference stack unchanged:

### Added
- **Embodiment SDK (`augur-embodiment-sdk`)**:
  - New zero-dependency library crate under the open `augur.embodiment-bridge/1` protocol: bounded wire schemas (`chat_out`, `party_req`, `task_req`, `motion_intent`, `speech_in`, `state_in`), a deterministic pure-std 192x192 RGB egocentric sight-frame encoder (hex/PNG/SHA-256 views), a persistent 2m x 2m XZ-grid spatial hazard & safe-corridor learning map with proactive repulsion and forward lookahead steering, and a loopback-only bounded Whisper STT relay client (HTTP/1.1 multipart, PCM16 WAV wrapping, 0600 token files, 8 MiB audio cap).
  - Fail-closed security boundaries (non-loopback egress refused, symlinked files refused, strict identifier validation, secret redaction) and fail-open learned-state startup (corrupt spatial maps yield an empty map, never a crash).
  - 35/35 tests PASS (`cargo test --offline`); pure 7-bit ASCII; zero simulation-specific semantics.
- **Hugging Face sync pack (`hf-staging/`)**:
  - `config.json` with `model_type: augur_liquid_moe` + `runtime: augur` matching the live model repository, plus `SHA256SUMS` and a README with `library_name: augur` YAML frontmatter so download counters attribute real Augur usage.
- **Launch helper (`run-augur.sh`)**:
  - Fetches `config.json` cleanly over HTTPS (or from a local `--hf-dir`), strictly validates `model_type=augur_liquid_moe` and `runtime=augur` before launching a release binary.

### Docs
- README: repository Star call-to-action, embodiment SDK section, HF quick-start, honest benchmark table carried over unchanged from v0.4.0.
- ADR 0009: embodiment layer scope and privacy boundary (learned spatial state stays on-device; the SDK contains no game-specific content).

## [0.4.0] - 2026-12-21

Supersedes `v0.3.0` with the full Wave B live performance, neuron-index, and clean-room oracle upgrades:

### Added & Upgraded
- **Neuron Index & Idle-Sleep Consolidation (`augur-neuron-index`, `augur-monolith`)**:
  - New zero-dependency `augur-neuron-index` crate (`AUGNIDX1` CRC32C-verified binary format, sparse FFN execution, domain vocabulary shortlists, early-exit confidence gating, and deterministic heatmap trainer).
  - `augur-monolith` deterministic closed-loop idle-sleep routing-trace consolidation (`neuron_refresh`) refreshing `AUGNIDX1` heatmaps without any LLM calls.
- **Wave B Lossless Router Turn Planner (`augur-liquid-core`)**:
  - Microsecond turn planner (`6 - 13 us` p99) with signed-`i64` control bounds, verbatim `u64::MAX` JSON schema pass-through, FNV-1a CRC-checked hot-reloadable heatmaps, and open-descriptor inode-reuse protection.
- **Dense E4B Fastpath & Q8 KV Compression (`augur-gemma4-infer`)**:
  - Opt-in 8-bit symmetric quantized KV cache (`--kv-quant q8`; lossy per-head quantization with exact-head rewind and coherent output parity on tested real-weight prompts at `10.02 - 10.97 tok/s` on an 8-thread AVX-512 VNNI Linux host). In a synthetic 16,384-position single-head unit benchmark (width 256), Q8 vs F32 buffers measured `8.52 MB` (`8,519,680` B) vs `33.55 MB` (`33,554,432` B), a `~3.94x` KV payload reduction.
  - AVX-512 VNNI and AVX2 `SparseFfn::down` kernels + shortlist-only `layer >= 28` early exit (`18.11 tok/s` raw decode, `1.92x` vs `9.41 tok/s` baseline; `10.2x` faster than pre-hotfix), Q4/neuron compatibility, and `X-Augur-Early-Exit-Policy: off` opt-out header.
  - Honest default-off engineering posture: static global `20% - 50%` FFN pruning degrades output quality without fine-tuning and remains opt-in and disabled by default.
- **MoE Coalesced Batch Prefaulting & Trace Export (`augur-moe-mmap`, `augur-gemma4-moe-infer`, `augur-gpt-oss-moe`, `augur-nemotron-moe`)**:
  - Lossless coalesced multi-expert `madvise(MADV_WILLNEED)` batch prefaulting (`14` coalesced spans advising `64.0 MiB` / `67,108,352` bytes ahead of decode; coherent CPU decode at `0.75 - 1.06 tok/s` on 26B MoE and `0.35 - 0.75 tok/s` on 120B MXFP4 MoE with zero weights or math changed).
  - Neuron fastpath, unified `--trace-prompt-ids` / `--export-routing-trace` calibration export, and Nemotron client-abort SSE hardening.
- **Clean-Room Preship, Stage-0 Oracle & Bench (`scripts/`, `stage0/`)**:
  - Strict unreadable-directory fail-closed checks and company-only `NOTICE` validation in `preship_augur.py`; bounded `1 MiB` ACK buffering and isolated health snapshots in `bench_augur_unified.py`; zero `dirname` in `stage0/tests/mutants.sh`.

## [0.3.0] - 2026-12-21

Supersedes the Dec 15 `v0.2.1` public release with the full verified pure-Rust monolith, router, inference, clean-room preship, and oracle/benchmark stack:

### Added & Upgraded
- **Monolith (`augur-monolith`)**:
  - Instant multi-weight routing support (`augur-instant-multiweight`), post-cutover stack hardening, and real-time SSE token/event streaming (`augur-monolith-instant-ux-stack`).
  - Mid-turn interactive steering (`turn/steer` JSON-RPC admission + `turn/checkpoint` `absorbed` notifications) and worker ping-pong loop guard.
  - Proactive outreach governor, live XP progression receipts, daemon HTTP status bridge (`GET /health`, `GET /status` `augur.daemon_status_http/1`), and sandboxed web search.
  - Hardened encrypted peer mesh bus and sleep consolidation crates (`augur-mesh-bus`, `augur-moe-mmap`, `augur-sleep-rsi`).
- **Router (`augur-liquid-core`)**:
  - 4-tier SSE streaming router (`fast`, `general`, `reasoning`, and `long` Nemotron; explicit peers tried first), fast-failover circuit handling, explicit `--http-bind` / `--gemma4-url` / `--gpt-oss-url` / `--nemotron-url` bridge options, and compatibility-only `--socket` CLI acceptance (opens no Unix listener).
- **Inference Engines (`augur-gemma4-infer`, `augur-gemma4-moe-infer`, `augur-gpt-oss-moe`, `augur-nemotron-moe`, `augur-memcodec`)**:
  - Client-disconnect cancellation and SSE parity across E4B (`augur-gemma4-infer`), 26B MoE (`augur-gemma4-moe-infer` including Q4-full VNNI and prefill abort), 120B MXFP4 MoE (`augur-gpt-oss-moe` with turbo mesh and close-wait abort), and Nemotron hybrid MoE/Mamba (`augur-nemotron-moe`).
- **Clean-Room Preship, Stage-0 Oracle & Unified Benchmark (`scripts/`, `stage0/`)**:
  - `scripts/preship-augur.sh`: fail-closed Apache-2.0 clean-room audit & preship gate with positive/negative tests.
  - Fixed `stage0/schema_validate.mjs` strict Draft 2020-12 schema discovery across all `spec/schemas/*.schema.json` contracts.
  - `scripts/bench-augur-unified.sh`: offline-tested unified runner for TTFT, `tok/s`, SSE inter-chunk timing, shortlist hit-rate, and multi-turn steer latency.
- **Licensing & Attribution**:
  - Verbatim Apache-2.0 `LICENSE` and company-only `Augmentation AI` `NOTICE`.
