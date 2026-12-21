# Augur

[![GitHub stars](https://img.shields.io/github/stars/augmentation-ai/Augur?style=social)](https://github.com/augmentation-ai/Augur/stargazers)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Augur runs local language models on Linux. Its Rust crates include inference engines, an HTTP router, a resident agent and a benchmark harness. Model weights are distributed separately.

If Augur is useful in your local-model workflow, please [**drop us a star on GitHub**](https://github.com/augmentation-ai/Augur).

## Components in v0.4.0

| Directory | Purpose |
| --- | --- |
| [augur-monolith](augur-monolith/) | Run the `augur` daemon, stream responses and use scripted tools. The JSON-RPC worker supports `turn/steer` and `turn/checkpoint`. |
| [augur-liquid-core](augur-liquid-core/) | Route HTTP and SSE requests across four tiers. The planner checks a heatmap with an FNV-1a checksum before loading it. |
| [augur-neuron-index](augur-neuron-index/) | Train and inspect `AUGNIDX1` indexes for sparse feed-forward layers, vocabulary shortlists and early exits. |
| [augur-gemma4-infer](augur-gemma4-infer/) | Run dense Gemma 4 models. Optional `--kv-quant q8` uses lossy per-head quantization. It can change output. |
| [augur-gemma4-moe-infer](augur-gemma4-moe-infer/) | Run Gemma 4 mixture-of-experts models using memory-mapped expert weights. |
| [augur-gpt-oss-moe](augur-gpt-oss-moe/) | Run GPT-OSS models with MXFP4 weights. |
| [augur-nemotron-moe](augur-nemotron-moe/) | Run hybrid Nemotron models with KV caching and Mamba state. |

## Measuring performance

Use [the benchmark runner](scripts/bench-augur-unified.sh) to measure time to first token, decode throughput, SSE timing and steering latency. Report the model revision, CPU, thread count, prompt and sampling settings with each result. Measure output quality separately when enabling pruning, early exits or Q8 caching.

The `kv_q8::tests::long_context_decode` fixture measures the storage for a single head. For 16,384 positions and a head width of 256, the keys and values occupy 8,519,680 bytes with Q8 scales or 33,554,432 bytes with f32. These figures exclude the rest of the model, scratch buffers and allocator overhead.

## Build and verify offline

Use a recent stable Rust toolchain, Cargo, Bash and a system linker. The Python checks require Python 3.11 or later. Stage 0 also uses Node.js and Ajv with Draft 2020-12 support. Cache the locked dependencies before going offline.

```sh
cargo check --manifest-path augur-monolith/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-liquid-core/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-gemma4-infer/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-gemma4-moe-infer/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-gpt-oss-moe/Cargo.toml --all-targets --offline --locked
cargo check --manifest-path augur-neuron-index/Cargo.toml --all-targets --offline --locked

bash scripts/preship-augur.sh --repo .
python3 -B -m unittest discover -s stage0/tests -p 'test_*.py'
python3 -IB scripts/tests/test_preship_augur.py
python3 -IB scripts/tests/test_bench_augur_unified.py
```

Build the five Linux release executables with Cargo.

```sh
cargo build --release --manifest-path augur-monolith/Cargo.toml --bin augur --offline --locked
cargo build --release --manifest-path augur-liquid-core/Cargo.toml --bin augur-liquid-core --offline --locked
cargo build --release --manifest-path augur-gemma4-infer/Cargo.toml --bin augur-gemma4-infer --offline --locked
cargo build --release --manifest-path augur-gemma4-moe-infer/Cargo.toml --bin augur-gemma4-moe-infer --offline --locked
cargo build --release --manifest-path augur-gpt-oss-moe/Cargo.toml --bin augur-gpt-oss-moe --offline --locked
```

## License and attribution

Augur source is available under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and [third-party notices](THIRD_PARTY_NOTICES.md) for model terms.
