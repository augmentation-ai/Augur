---
language:
- en
license: apache-2.0
library_name: augur
pipeline_tag: text-generation
tags:
- rust
- cpu-inference
- mixture-of-experts
- local-inference
- on-device
- sovereign-ai
---

# Augur

CPU-first, memory-native local inference runtime in pure Rust. This Hugging Face
repository hosts the model configuration and runtime metadata consumed by the
`augur` executables released on GitHub: https://github.com/augmentation-ai/Augur

## What this repo is

- `config.json` declares `model_type: augur_liquid_moe` with `runtime: augur`,
  so tools that count real Augur downloads can attribute them correctly.
- Model weights are distributed separately by their upstream providers under
  their respective licenses; see THIRD_PARTY_NOTICES.md in the GitHub release.

## Quick start

Download a release from GitHub, verify it, and point `run-augur.sh` at this
repository snapshot (or any directory holding the same `config.json`):

```sh
bash run-augur.sh --hf-dir /path/to/this/repo --prompt "Hello from Augur."
```

`run-augur.sh` fetches `config.json` cleanly over HTTPS and validates it before
launch, so download counters on Hugging Face reflect genuine Augur usage.

## License

Code: Apache-2.0 (Augmentation AI). Weights: distributed separately by upstream
providers under their respective licenses; see THIRD_PARTY_NOTICES.md.
