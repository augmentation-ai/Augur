# Third-Party and Model Notices

Copyright (c) 2026 Augmentation AI. All Rights Reserved.

## 1. Zero Bundled Weights and Zero Third-Party Crates
The Augur Public Runtime v0.2.0 binaries (`augur-public-cli`, `augur-gemma4-moe-infer`, `augur-gpt-oss-moe`, and `augur-nemotron-moe`) are standalone pure-Rust binaries containing:
- **Zero bundled model weights**, tokenizers, or datasets; and
- **Zero third-party Rust crate dependencies** (linking only to system `libc`, `libm`, and `libgcc_s`).

## 2. User-Supplied Upstream Open-Weight Models
Any upstream open-weight models supplied separately by the user for local verification or local execution remain governed solely by their respective upstream licenses and attribution requirements:
- **Google Gemma-4 (`Gemma-4-26B-A4B`)**: Governed by the Apache-2.0 License (`apache-2.0`) and Google upstream attribution notices.
- **OpenAI `gpt-oss` (`gpt-oss-120b`, `gpt-oss-20b`)**: Governed by the Apache-2.0 License (`apache-2.0`) and OpenAI upstream attribution notices.
- **NVIDIA Nemotron-3 `Nano-30B-A3B` and `Super-120B-A12B`**: Governed by the NVIDIA Open Model License (`nvidia-open-model-license`) and NVIDIA upstream attribution notices.
- **NVIDIA Nemotron-3 `Ultra-550B-A55B`**: Governed by the NVIDIA Nemotron License (`nvidia-nemotron-license`) and NVIDIA upstream attribution notices.
