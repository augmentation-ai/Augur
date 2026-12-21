# Augur v0.4.0 (Linux x86_64)

Release `v0.4.0` supersedes `v0.2.1` with the full Wave B live inference & routing stack: `augur-neuron-index`, microsecond lossless turn planning with CRC-checked heatmap hot-reload, AVX-512 VNNI `SparseFfn::down` + shortlist-only early exit + opt-in 8-bit symmetric quantized KV cache (`--kv-quant q8`), lossless coalesced `MADV_WILLNEED` batch prefaulting (`64.0 MiB` budget) across 26B/120B MoE engines, unified routing-trace export, and closed-loop idle-sleep trace refresh.

## Release Assets

Five stripped Linux `x86_64` executables (zero Python runtime dependencies):

- `augur` (`augur-monolith`): persistent resident daemon with deterministic idle-sleep routing-trace consolidation (`neuron_refresh`), JSON-RPC worker, live SSE streaming, mid-turn steering (`turn/steer`), scripted tools, and HTTP status bridge.
- `augur-liquid-core`: 4-tier HTTP/SSE router with lossless microsecond turn planner, FNV-1a CRC-checked hot-reloadable heatmap (with open-descriptor inode-reuse protection), fast failover, and private bind validation.
- `augur-gemma4-infer`: dense Gemma-4 runtime with AVX-512 VNNI/AVX2 `SparseFfn::down`, layer>=28 shortlist-only early exit, `X-Augur-Early-Exit-Policy: off` opt-out, opt-in 8-bit symmetric quantized KV cache (`--kv-quant q8`, lossy per-head quantization that can alter cached values), and Q4/neuron compatibility.
- `augur-gemma4-moe-infer`: Gemma-4 26B MoE mmap-streaming runtime with lossless coalesced `madvise(MADV_WILLNEED)` batch prefaulting, routing-trace export, neuron fastpath, and Q4-full kernels.
- `augur-gpt-oss-moe`: GPT-OSS 120B MXFP4 MoE runtime with lossless coalesced `madvise(MADV_WILLNEED)` batch prefaulting, native trace CLI (`--trace-prompt-ids`, `--export-routing-trace`), neuron fastpath, and cooperative close-wait abort.

Verify release binaries before use:

```sh
sha256sum --strict -c SHA256SUMS
```

## Real-Weight CPU Benchmarks (61 GiB AVX-512 VNNI Linux Host)

- **Gemma 4 E4B (`--q4-full`, 8 threads, AVX-512 VNNI)**:
  - Baseline F32 KV decode (32-token prompts): `8.12 - 10.68 tok/s`.
  - Opt-in `--kv-quant q8` (8-bit symmetric quantized KV cache; lossy per-head quantization that can discard low-amplitude precision): coherent output parity on tested real-weight prompts (`10.97 tok/s` Rust, `10.02 tok/s` math, exact arithmetic live in `0.743 s`).
  - VNNI `SparseFfn::down` + shortlist-only `layer >= 28` early exit: `18.11 tok/s` raw decode (`1.92x` speedup vs `9.41 tok/s` baseline; `10.2x` faster than pre-hotfix).
  - **Honest Engineering Note**: Aggressive static global `20% - 50%` FFN pruning without model fine-tuning degrades output quality, so static FFN pruning ships opt-in and disabled by default pending dynamic or fine-tuned masks.
- **Wave B Lossless Turn Planner + Coalesced Batch Prefault (`augur-liquid-core` -> MoE runtimes)**:
  - Turn Planner: `6 - 13 us` p99 with FNV-1a CRC-checked hot-reloadable heatmap and open-descriptor inode-reuse protection (`100%` lossless, zero weights or math changed).
  - Batch Prefault (`madvise(MADV_WILLNEED)`): live-verified `14` coalesced spans advising `64.0 MiB` (`67,108,352` bytes) ahead of decode (`100%` lossless, zero weights or math changed) on Gemma 4 26B MoE (`0.75 - 1.06 tok/s` coherent CPU decode) and GPT-OSS 120B MXFP4 MoE (`0.35 - 0.75 tok/s` coherent CPU decode).

## Synthetic Single-Head KV Buffer Benchmark (Separated from Host Decode)

- **Gemma 4 E4B `--kv-quant q8` (`kv_q8::tests::long_context_decode`)**: Synthetic 16,384-position single-head unit benchmark (head width 256, no sliding window) measured `8.52 MB` (`8,519,680` bytes) Q8 buffers vs `33.55 MB` (`33,554,432` bytes) F32 (`~3.94x` KV payload reduction for a single head; full-model totals depend on per-layer head counts and sliding-window options).

## Notes on Scope & Licensing

- Model weights are distributed separately under their respective upstream licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Release gate checks ran strictly offline with deterministic fixtures and local loopback/Unix-socket stand-ins; throughput metrics above reflect real open weights measured directly on a 61 GiB AVX-512 VNNI Linux host.
- Licensed under [Apache-2.0](LICENSE) with [NOTICE](NOTICE) (Augmentation AI).
