# Augur

[![Augur v0.6.2 Apache-2.0](https://img.shields.io/badge/Augur-v0.6.2%20Apache--2.0-1967ac.svg)](https://github.com/augmentation-ai/Augur/releases/tag/v0.6.2)
[![PyPI v0.6.2](https://img.shields.io/badge/PyPI-v0.6.2-1967ac.svg)](https://pypi.org/project/augur-ai/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-AugmentationAI%2Faugur-ffcc4d.svg)](https://huggingface.co/AugmentationAI/augur)
[![Freshcode](https://img.shields.io/badge/Freshcode-Listed-1967ac.svg)](https://freshcode.club/projects/augur)
[![DevHunt](https://img.shields.io/badge/DevHunt-Listed-1967ac.svg)](https://devhunt.org/tool/augmem-auglang-augur)
[![Verification Briefs](https://img.shields.io/badge/Verification-Briefs-1967ac.svg)](https://augmentationai.com/security/#verification)

> **If you find local CPU inference useful, please leave a star!** A single star helps independent zero-bloat AI runtimes reach more builders.
>
> **Explore the full open-source stack:** [AugLang](https://github.com/augmentation-ai/auglang) (zero-libc systems compiler) | [augmem](https://github.com/augmentation-ai/augmem) (`98.0%` zero-LLM persistent memory & MCP) | [VPQN](https://github.com/augmentation-ai/VPQN) (post-quantum device mesh) | [AugNet](https://github.com/augmentation-ai/augnet) (overlay preview) | [Live Demo MP4](https://github.com/augmentation-ai/augmem/releases/download/v0.1.0/augmem-v0.1.0-live-hub-demo.mp4) | [Release Dossier](https://augmentationai.com/news/auglang-v3-0-0-and-sovereign-stack/)

Run an agent on your CPU. Augur combines a Rust worker, a streaming router and local inference engines alongside Pure-AugLang native runtime modules. A request can stay on the current machine or use a configured peer.

[Get v0.6.2 (Pure-AugLang)](https://github.com/augmentation-ai/Augur/releases/tag/v0.6.2) | [Get v0.5.0 (Rust)](https://github.com/augmentation-ai/Augur/releases/tag/v0.5.0) | [Build and verify](#build--verify-offline) | [Read the license](https://github.com/augmentation-ai/Augur/blob/main/LICENSE)

## Quick install

**Available now on Linux x86_64.** Use the [verified first run](#first-run)
below for [Augur v0.5.0](https://github.com/augmentation-ai/Augur/releases/tag/v0.5.0).
On Windows x64, use a Linux x64 distribution under WSL2.

**Available on PyPI (`augur-ai 0.6.2`).** Install with `pip install augur-ai`,
`uvx augur-ai --version` or `npx augur-ai --version`. The console command
is `augur`. Avoid the unrelated `augur` registry package. See
[INSTALL.md](INSTALL.md) for package status, shell and PowerShell installers,
source builds, offline use, Docker and Homebrew.

## First run

On Linux x86_64, download the worker and checksums from the same release. Verify the file before running it.

```sh
set -eu
base=https://github.com/augmentation-ai/Augur/releases/download/v0.5.0
curl -fsSLO "$base/SHA256SUMS"
echo "af36c78692e6e753b11a1a5ea60f4b2d3afb925559155562a5beb7880577dd21  SHA256SUMS" | sha256sum -c -
curl -fsSLO "$base/augur"
grep -F '  augur' SHA256SUMS | grep '  augur$' | sha256sum -c -
chmod u+x augur
./augur --version
```

The worker in suite v0.5.0 reports its own component version, `augur 0.1.0`. This check starts no model. Select an inference engine for your model, then obtain compatible weights under their separate terms. The v0.5.0 release adds the embodiment SDK to the [v0.4.0 runtime](https://github.com/augmentation-ai/Augur/releases/tag/v0.4.0).

| Layer | Job |
| --- | --- |
| Worker | Holds the session, runs scripted tools and streams the reply. |
| Router | Selects a configured engine and handles streaming or fallback. |
| Engines | Run dense and mixture-of-experts models, including a local 26B path. |
| Memory | Use a separate memory service to carry decisions between sessions. |

**One data point.** The 26B run below measured 0.75 to 1.06 tokens per second on a 61 GiB CPU host. Prompt, model and hardware matter.

## Pure-AugLang v3.0.0 Runtime Track (LIVE v0.6.2 -- Downloadable Binaries + Source)

**Quick install (7 hardened Pure-AugLang Linux x86-64 binaries in `544 KB` total, `214 KB` gzipped):**

```sh
set -eu
base=https://github.com/augmentation-ai/Augur/releases/download/v0.6.2
curl -fsSLO "$base/augur-v0.6.2-pure-auglang-linux-x86_64.tar.gz"
curl -fsSLO "$base/augur-v0.6.2-pure-auglang-linux-x86_64.tar.gz.sha256"
sha256sum --strict -c augur-v0.6.2-pure-auglang-linux-x86_64.tar.gz.sha256
tar -xzf augur-v0.6.2-pure-auglang-linux-x86_64.tar.gz
sha256sum --strict -c SHA256SUMS
```

Or build directly from source using [AugLang v3.0.1](https://github.com/augmentation-ai/auglang/releases/tag/v3.0.1) (`auglang build auglang/mesh-autodiscover/augur_mesh_autodiscover.aug --backend c11 --opt 2 -o augur_mesh_autodiscover`).


Alongside the released Rust v0.5.0 binaries above, the [`auglang/`](auglang/) directory brings Apache-2.0 clean-room runtime modules, kernels, and utility ports built with the standalone [AugLang v3.0.0 compiler](https://github.com/augmentation-ai/auglang/releases/tag/v3.0.0):

| Capability | Offline-Measured Result | Source |
| --- | --- | --- |
| **AVX2 Local CPU Engine** | Single **`205 KB`** libc-only AVX2 ELF binary (`GLIBC <= 2.34`, SHA-256 prefix `567caeb4`, zero GPU, zero Python, zero C++) running `Nemotron-3.5-Bolt-E4B` (`5.8 GB`), `LFM2.5-8B-A1B` (`4.9 GB`), and `LFM2.5-24B-A2B` (`8.9 GB` MoE) on a 15 GB laptop CPU | [`auglang/engine-avx2/`](auglang/engine-avx2/) |
| **2-Bit Walsh-Hadamard KV Compression** | Opt-in within 4,096 context: **`14.22x` smaller** (`600 MiB -> 42.19 MiB`, `0.955` logit cosine, `17.94 tok/s` speculative WH2 K4 on repetition with 24/24 accepted; serial WH2 `12.04 - 13.02 tok/s`; open prose K4 `12.59 - 12.60 tok/s`) | [`auglang/hadamard-kv/`](auglang/hadamard-kv/) |
| **CPU LoRA Dream Trainer** | Offline rank-16 CPU LoRA (`320 KB` adapter, `83.192 s` verified promotion, poison/conflict rejection, `13/13` Merkle `A -> B -> A` rollback) | [`auglang/lora-dream-trainer/`](auglang/lora-dream-trainer/) |
| **Zero-Config Dynamic Mesh** | RFC 6598 overlay allowlist, atomic `O_NOFOLLOW` writes, dual-BLAKE3 signed heartbeats, Merkle state root, fast `DEGRADED`/`OFFLINE` failover | [`auglang/mesh-autodiscover/`](auglang/mesh-autodiscover/) |
| **Perpetual Coding Loop** | Yield-first safety gate, isolated `0700` 3-leg double-mutant reversal grading, persona-bleed refusal, monotonic dual-BLAKE3 receipt ratchet | [`auglang/forever-coach/`](auglang/forever-coach/) |
| **Deterministic Helper Suite** | Zero-libc `x64-elf` and Android 15+ `16 KiB` `arm64-elf` (`PT_LOAD p_align=0x4000`, `0 PT_INTERP`, `0 NEEDED`) ports for indexing, coherence firewall, DPO harvesting, skill export, and procedural-memory shrink guarding | [`auglang/helpers/`](auglang/helpers/) |
| **Reflex Router Bridge** | `2.1 MB` RSS, `2.968 ms` latency (`0` model tokens) | [Overview & replay notes](auglang/README.md) |

> **Release tracks:** [`v0.6.2`](https://github.com/augmentation-ai/Augur/releases/tag/v0.6.2) ships the 7 prebuilt Linux x86-64 Pure-AugLang helper, mesh, and coach binaries above (`544 KB` unpacked); [`v0.5.0`](#first-run) ships the prebuilt Linux x86-64 Rust worker and MoE inference binaries. Multi-file engine and trainer replay bundles in `auglang/` remain source-verified offline.

If this saves you setup time, [star Augur on GitHub](https://github.com/augmentation-ai/Augur) and share your use case.

## Key Components (v0.5.0)

- **`augur` (`augur-monolith/`)**: Persistent pure-Rust resident daemon and JSON-RPC worker featuring real-time SSE streaming, multi-step scripted tool execution, live XP progression, mid-turn steering (`turn/steer` + `turn/checkpoint`), ping-pong loop guard, proactive outreach governor, sandboxed web search, HTTP status bridge (`GET /health`, `GET /status`), deterministic idle-sleep routing-trace consolidation (`neuron_refresh`), and encrypted peer mesh/sleep consolidation crates (`augur-mesh-bus`, `augur-moe-mmap`, `augur-sleep-rsi`).
- **`augur-liquid-core` (`augur-liquid-core/`)**: 4-tier HTTP/SSE router (`fast`, `general`, `reasoning`, and `long` Nemotron; explicitly requested peer routes are tried first) with fast failover, explicit private endpoint validation, lossless microsecond turn planner with FNV-1a CRC-checked hot-reloadable heatmap and open-descriptor inode-reuse protection, and compatibility-only `--socket` flag handling.
- **`augur-neuron-index` (`augur-neuron-index/`)**: Zero-dependency `AUGNIDX1` sparse neuron index library and CLI supporting CRC32C-verified binary heatmaps, sparse FFN execution, domain vocabulary shortlists, early-exit confidence gating, and deterministic offline heatmap training.
- **`augur-gemma4-infer` (`augur-gemma4-infer/`)**: Pure-Rust dense Gemma-4 inference engine with multi-weight instant switching, SSE streaming parity, client-disconnect abort, `AUGNIDX1` neuron fastpath + AVX-512 VNNI/AVX2 `SparseFfn::down` kernels + shortlist-only early-exit gating, `X-Augur-Early-Exit-Policy: off` opt-out header, and opt-in 8-bit symmetric quantized KV cache (`--kv-quant q8`, lossy per-head quantization that can alter cached values, with exact-head rewind).
- **`augur-gemma4-moe-infer` (`augur-gemma4-moe-infer/`)**: Pure-Rust Gemma-4 26B MoE mmap-streaming inference engine with Q4-full VNNI/SIMD kernels, lossless coalesced `madvise(MADV_WILLNEED)` batch prefaulting (`augur-moe-mmap`), routing-trace export, neuron fastpath, and prefill/SSE disconnect abort.
- **`augur-gpt-oss-moe` (`augur-gpt-oss-moe/`)**: Pure-Rust GPT-OSS 120B MXFP4 MoE inference engine with turbo mesh support, cooperative close-wait cancellation, native routing-trace CLI (`--trace-prompt-ids`, `--export-routing-trace`), lossless coalesced `MADV_WILLNEED` batch prefaulting, and neuron fastpath.
- **`augur-nemotron-moe` (`augur-nemotron-moe/`)**: Pure-Rust Nemotron hybrid MoE/Mamba inference crate with NVFP4 kernel support, hybrid KV prefix caching, disconnect cancellation, neuron fastpath, and routing-trace export.
- **Verification & Benchmarking (`stage0/`, `augur-oracle/`, `scripts/`)**:
  - `stage0/` and `augur-oracle/`: Stage-0 deterministic 5-gate falsification oracle and strict Draft 2020-12 JSON Schema checks.
  - `scripts/preship-augur.sh`: Pre-public Apache-2.0 clean-room audit and preship gate.
  - `scripts/bench-augur-unified.sh`: Unified benchmark runner measuring TTFT, completion throughput (`tok/s`), SSE inter-chunk timing, index shortlist hit-rate and `/health` deltas, and multi-turn `turn/steer` acknowledgement/absorption latency.
- **Embodiment SDK (`augur-embodiment-sdk/`, new in v0.5.0)**:
  - Open, game-agnostic embodiment layer under the `augur.embodiment-bridge/1` protocol: bounded JSON wire schemas for chat, parties, tasks, and movement intents; a deterministic pure-std 192x192 RGB egocentric sight-frame encoder (hex/PNG/SHA-256 views, zero GPU); a persistent 2m x 2m XZ-grid spatial hazard & safe-corridor learning map with proactive repulsion and forward lookahead steering; and a loopback-only bounded Whisper STT relay client. Zero external crates, fail-closed security boundaries, zero simulation-specific semantics - world, zone, and entity names are caller-supplied strings.
  - `run-augur.sh` + `hf-staging/`: fetches `config.json` cleanly from the Hugging Face model repository (so download counts reflect real Augur usage) and validates `model_type=augur_liquid_moe` before launch.

## Real-Weight CPU Benchmarks (61 GiB AVX-512 VNNI Linux Host)

All throughput figures below were measured directly on real open weights on a 61 GiB AVX-512 VNNI x86_64 Linux host (8 threads for E4B; 100% lossless Wave B turn planning and mmap batch prefaulting on MoE):

| Engine / Path | Metric | Measured Result | Engineering Note |
|---|---|---|---|
| **Gemma 4 E4B (`--q4-full`, 8t)** | Baseline F32 KV decode (32-tok prompts) | 8.12 - 10.68 tok/s | Reference decode baseline |
| **Gemma 4 E4B (`--kv-quant q8`, 8t)** | Real-weight decode throughput | 10.02 tok/s math, 10.97 tok/s Rust; exact arithmetic live in 0.743 s | Opt-in 8-bit symmetric quantized KV cache (lossy per-head quantization with coherent output parity on tested real-weight prompts) |
| **Gemma 4 E4B (VNNI `SparseFfn::down` + layer>=28 shortlist early-exit)** | Raw decode speed | 18.11 tok/s | 1.92x vs 9.41 tok/s baseline; 10.2x faster than pre-hotfix |
| **Gemma 4 E4B static global FFN pruning (20% - 50%)** | Quality / opt-in policy | Degrades quality without fine-tuning | Ships opt-in and disabled by default pending dynamic or fine-tuned masks |
| **Wave B Turn Planner (`augur-liquid-core`)** | Control-plane latency | 6 - 13 us p99 | 100% lossless (zero weights or math changed); FNV-1a CRC heatmap hot-reload + inode-reuse guard |
| **Gemma 4 26B MoE (`MADV_WILLNEED` batch prefault)** | Coalesced ahead-of-decode / speed | 14 spans, 64.0 MiB (67,108,352 B); 0.75 - 1.06 tok/s | Coherent CPU decode; 100% lossless (zero weights or math changed) |
| **GPT-OSS 120B MXFP4 MoE (`MADV_WILLNEED` batch prefault)** | Coalesced ahead-of-decode / speed | 14 spans, 64.0 MiB (67,108,352 B); 0.35 - 0.75 tok/s | Coherent CPU decode; 100% lossless (zero weights or math changed) |

### Synthetic Single-Head KV Buffer Benchmark (Separated from Host Decode)

- **Gemma 4 E4B `--kv-quant q8` (`kv_q8::tests::long_context_decode`)**: In a synthetic 16,384-position single-head unit benchmark (head width 256, no sliding window), Q8 KV storage measured 8.52 MB (`8,519,680` bytes) vs 33.55 MB (`33,554,432` bytes) for F32 (`~3.94x` KV payload reduction for a single head; multi-layer full-model totals depend on layer head counts and sliding-window settings).

## Build & Verify Offline

Use a current stable Rust toolchain, Cargo, Python 3.11+, Node.js with npm, Bash and ShellCheck. On a connected build machine, first populate the Cargo cache and install Ajv 8 outside the source tree. Run these commands from the repository root in the same shell.

```sh
set -eu
deps=$(mktemp -d)
npm install --prefix "$deps" --ignore-scripts --no-save ajv@8
export AUGUR_AJV2020_PATH="$deps/node_modules/ajv/dist/2020.js"
for crate in monolith liquid-core gemma4-infer gemma4-moe-infer gpt-oss-moe neuron-index embodiment-sdk; do
  cargo fetch --locked --manifest-path "augur-$crate/Cargo.toml"
done
```

Continue offline after the dependencies are present. Keep the environment variable set for the schema checks.

```sh
cargo check --manifest-path augur-monolith/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-liquid-core/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-gemma4-infer/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-gemma4-moe-infer/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-gpt-oss-moe/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-neuron-index/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-embodiment-sdk/Cargo.toml --all-targets --offline --locked

bash scripts/preship-augur.sh --tree .
python3 -IB -m unittest discover -s stage0/tests -p 'test_*.py'
python3 -IB scripts/tests/test_preship_augur.py
python3 -IB scripts/tests/test_bench_augur_unified.py
```

Build the five Linux release executables:

```sh
cargo build --release --manifest-path augur-monolith/Cargo.toml --bin augur --offline --locked
cargo build --release --manifest-path augur-liquid-core/Cargo.toml --bin augur-liquid-core --offline --locked
cargo build --release --manifest-path augur-gemma4-infer/Cargo.toml --bin augur-gemma4-infer --offline --locked
cargo build --release --manifest-path augur-gemma4-moe-infer/Cargo.toml --bin augur-gemma4-moe-infer --offline --locked
cargo build --release --manifest-path augur-gpt-oss-moe/Cargo.toml --bin augur-gpt-oss-moe --offline --locked
```

The embodiment SDK is a library crate (no binary); build and test it with:

```sh
cargo test --manifest-path augur-embodiment-sdk/Cargo.toml --offline --locked
bash run-augur.sh --help   # HF config fetch + launch helper
```

## License & Attribution

Augur is licensed under the [Apache License, Version 2.0](LICENSE). Retain applicable attribution from [NOTICE](NOTICE) when redistributing under Section 4. Upstream model weights are obtained separately under their respective terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Community and related projects

**Enjoying Augur?** Please [**leave a star on GitHub**](https://github.com/augmentation-ai/Augur) and share your CPU inference benchmarks or feedback!

[Website](https://augmentationai.com/) | [Release Dossier](https://augmentationai.com/news/auglang-v3-0-0-and-sovereign-stack/) | [Docs](https://augmentationai.com/docs/) | [Changelog](https://augmentationai.com/changelog/) | [X @Augmemory](https://x.com/Augmemory) | [YouTube @AugTeam-v5z](https://www.youtube.com/@AugTeam-v5z)

[AugLang](https://github.com/augmentation-ai/auglang) | [augmem](https://github.com/augmentation-ai/augmem) ([Live Demo MP4](https://github.com/augmentation-ai/augmem/releases/download/v0.1.0/augmem-v0.1.0-live-hub-demo.mp4)) | [VPQN](https://github.com/augmentation-ai/VPQN) | [AugNet](https://github.com/augmentation-ai/augnet) | [MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.augmentation-ai%2Faugmem/versions/latest) | [GitHub MCP](https://github.com/mcp) | [PyPI client](https://pypi.org/project/augmem/)
