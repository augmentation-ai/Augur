# Commercial & Dual-Licensing Overview

Augur is published under a **clean-room dual-license architecture** maintained by
Augmentation AI so developers get permissive core tooling alongside strong copyleft
protection and commercial licensing options for advanced capabilities.

## License Architecture

| Layer | Paths | License | Obligations |
|---|---|---|---|
| **Base Runtime & SDK** | Root runtime crates (`augur-monolith/`, `augur-liquid-core/`, `augur-neuron-index/`, `augur-moe-mmap/`, `augur-gemma4-infer/`, `augur-gemma4-moe-infer/`, `augur-gpt-oss-moe/`, `augur-nemotron-moe/`, `augur-embodiment-sdk/`, `stage0/`, `scripts/`) | **Apache-2.0** ([LICENSE](LICENSE)) | Permissive open source; retain copyright & [NOTICE](NOTICE). |
| **Crown-Jewel Compression & Evolution** | `agpl-crates/augur-ultra-compress/`, `agpl-crates/augur-distill-evolution/` | **AGPL-3.0-only** ([LICENSE-AGPL-3.0](LICENSE-AGPL-3.0)) | Copyleft applies cleanly to derivatives and network SaaS deployments of `agpl-crates/*`. |
| **Commercial Dual-License** | Any `agpl-crates/*` component or custom hardware packaging | **Commercial Agreement** | Proprietary / closed-source embedding or network SaaS without AGPL-3.0 source disclosure. |

## Strict One-Way Boundary

- `Apache-2.0` base crates **never** depend on any `AGPL-3.0-only` crate.
- `AGPL-3.0-only` crates under `agpl-crates/` remain cleanly isolated and optional.
- Both `scripts/check_license_boundary.py` and `scripts/preship-augur.sh --repo .`
  verify this separation on every commit and pull request.

## When You Need a Commercial License

You can use `agpl-crates/augur-ultra-compress` and `agpl-crates/augur-distill-evolution`
for free under the terms of **GNU AGPL-3.0-only** ([LICENSE-AGPL-3.0](LICENSE-AGPL-3.0)),
including publishing corresponding source code for modified or network-accessible services.

A commercial dual-license from Augmentation AI is required when you wish to:

- Embed `agpl-crates/*` compression, distillation curation, or visual/mesh modules
  inside proprietary or closed-source products.
- Offer hosted APIs or managed SaaS powered by `agpl-crates/*` without AGPL-3.0
  corresponding-source obligations.
- License custom SIMD/NPU kernels, enterprise SLA support, or indemnification.

## Contact Commercial Licensing

- **Email:** `admin@augmentationai.com`
- **Web:** `https://augmentationai.com`
- Please include your organization name, target deployment model (embedded device,
  on-prem appliance, or hosted cloud/SaaS), and required crates.
