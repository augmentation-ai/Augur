---
license: other
license_name: augur-proprietary-binary-eula
license_link: LICENSE
tags:
  - rust
  - moe
  - local-inference
  - mxfp4
  - nvfp4
  - cpu-inference
  - zero-python
---

# Augur Public Runtime v0.2.1

**Plug-and-play, zero-Python, pure-Rust local MoE AI runtime suite — run 26B–120B Mixture-of-Experts models on CPU-only hardware in ~6 GB RAM.**

---

## Plug-and-Play Quick Start (60 Seconds)

Download the runtime and pre-packed Apache-2.0 **Liquid Cubes** (`models/gpt-oss-120b-packed/`) from Hugging Face and launch with one command:

```bash
# 1. Download binaries + pre-packed 4,608 Liquid Cubes
hf download AugmentationAI/augur --local-dir ./augur
cd ./augur

# 2. Verify binary checksums
sha256sum --strict -c SHA256SUMS

# 3. Launch the local OpenAI-compatible SSE server (CPU-only, ~6 GB RAM)
./run-augur.sh
```

Then query the live streaming endpoint from any client or terminal:

```bash
curl -N http://127.0.0.1:18441/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-oss-120b",
    "messages": [{"role": "user", "content": "Explain Mixture-of-Experts in two sentences."}],
    "max_tokens": 128,
    "stream": true
  }'
```

### Pack Your Own Local Checkpoints (Optional)

You can also pack any supported local Hugging Face checkpoint directly into O(1) Liquid Cubes:

```bash
# OpenAI gpt-oss-120b or gpt-oss-20b (Apache-2.0)
./augur-gpt-oss-moe pack-hf \
  --hf-dir /path/to/openai-gpt-oss-120b \
  --out-dir ./models/gpt-oss-120b-packed \
  --model-id openai/gpt-oss-120b \
  --license Apache-2.0

# Multi-weight router fronting both 26B and 120B backends
./augur-liquid-core serve \
  --http-bind 127.0.0.1:18439 \
  --socket /tmp/augur-liquid-core.sock \
  --gemma4-url http://127.0.0.1:18440 \
  --gpt-oss-url http://127.0.0.1:18441
```

---

## Included Binaries (`v0.2.1`)

Every release package ships **5 stripped fat-LTO pure-Rust binaries** (zero Python dependencies, zero third-party Rust crates, linking strictly to system `libc`, `libm`, and `libgcc_s`):

1. **`augur-gpt-oss-moe`**: OpenAI `gpt-oss-120b` / `gpt-oss-20b` MXFP4 streaming MoE runtime with AVX-512F/AVX2 prepared kernels, O(1) incremental KV-cached decode, built-in atomic `pack-hf`, and live SSE streaming.
2. **`augur-gemma4-moe-infer`**: Google `Gemma-4-26B-A4B` O(1) streaming MoE runtime with AVX-512 VNNI / ARM `i8mm`, tiled multi-token prefill, zero-copy `Arc` KV prefix cache, persistent `--prefix-snapshot`, and canonical Gemma-4 channel handling.
3. **`augur-nemotron-moe`**: NVIDIA Nemotron-3 (`Nano-30B`, `Super-120B`, `Ultra-550B`) Hybrid Mamba-2 + MoE NVFP4 streaming runtime with exact SIMD matvec and multi-turn SSE parity.
4. **`augur-liquid-core`**: Sub-millisecond multi-weight SSE router (`auto` / `gemma-4-26b` / `gpt-oss-120b` / `nemotron-3`) with automatic backend failover and instant disconnect abort.
5. **`augur-public-cli`**: Ed25519 (RFC 8032) + SHA-256 signed liquid pack verifier, inspector, and deterministic runner (`--verify-pack`, `--inspect-pack`, `--infer`).

---

## Distribution Model & Upstream Model Notices

- **Runtime binaries** are closed-source binary-only (zero source code included) governed by [EULA.md](EULA.md) and [LICENSE](LICENSE): free for local, personal, evaluation, and non-commercial research use; commercial production deployment, SaaS resale, redistribution, and reverse engineering require a written commercial license from Augmentation AI.
- **Bundled Liquid Cubes (`models/gpt-oss-120b-packed/`)** are converted from upstream OpenAI `gpt-oss-120b` under the **Apache-2.0 License** with full upstream attribution in [NOTICE.md](NOTICE.md). See [NOTICE.md](NOTICE.md) for all upstream open-weight model notices (Google Gemma-4 Apache-2.0, OpenAI `gpt-oss` Apache-2.0, NVIDIA Nemotron-3).
- Public contact: `admin@augmentationai.com`.

---

## License

Copyright (c) 2026 Augmentation AI. All Rights Reserved.
See [EULA.md](EULA.md), [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [CHANGELOG.md](CHANGELOG.md).
