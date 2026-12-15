# Changelog

All notable changes to the Augur Public Runtime are documented in this file.

## [0.2.1] - 2026-12-15

### Added
- **Plug-and-Play Liquid Cube Distribution**: Added `run-augur.sh` one-command launcher and Hugging Face YAML card documentation for pre-packed Apache-2.0 `models/gpt-oss-120b-packed/` Liquid Cubes on Hugging Face (`AugmentationAI/augur`).
- **`augur-liquid-core` Multi-Weight Router**: Added the 5th stripped pure-Rust binary for sub-millisecond multi-weight routing (`auto`, `gemma-4-26b`, `gpt-oss-120b`, `nemotron-3`) with automatic failover and disconnect abort.

### Performance & Quality Upgrades
- **`augur-gpt-oss-moe`**: AVX-512F/AVX2 prepared MXFP4 dot-product kernels (`13x` synthetic speedup), O(1) incremental KV-cached decode removing O(T^2) replay, and full stacked Hugging Face tensor packing (`pack-hf`) with exact Unicode ByteLevel BPE parity.
- **`augur-gemma4-moe-infer`**: Exact tiled multi-token Q4 and BF16 prefill, zero-copy `Arc` KV prefix cache with `--prefix-snapshot`, canonical Gemma-4 `<|channel>thought\n<channel|>` chat template, and streaming thought-channel stripping.
- **`augur-nemotron-moe`**: Exact AVX-512/AVX2 NVFP4 acceleration (`6.5x-29.7x` synthetic speedup) and multi-turn SSE parity.

## [0.2.0] - 2026-12-15

### Added
- Initial 4-binary closed-source pure-Rust public runtime release (`augur-public-cli`, `augur-gemma4-moe-infer`, `augur-gpt-oss-moe`, `augur-nemotron-moe`).
