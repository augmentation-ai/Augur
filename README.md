# Augur Public Runtime v0.2.0

**Closed-source, zero-dependency pure-Rust binary suite for signed pack verification and O(1) streaming MoE local inference.**

---

## Included Binaries (`v0.2.0`)

Every release package ships **4 stripped fat-LTO pure-Rust binaries** (with zero Python dependencies, zero third-party Rust crates, and dynamic linkage restricted strictly to system `libc`, `libm`, and `libgcc_s`):

1. **`augur-public-cli`**: Ed25519 (RFC 8032) + SHA-256 signed liquid pack verifier, inspector, and deterministic matrix-vector runner (`--verify-pack`, `--inspect-pack`, `--infer`).
2. **`augur-gemma4-moe-infer`**: Local O(1) streaming Mixture-of-Experts runtime for Google `Gemma-4-26B-A4B`.
3. **`augur-gpt-oss-moe`**: Local MXFP4 streaming Mixture-of-Experts runtime for OpenAI `gpt-oss-120b` and `gpt-oss-20b` (`top_k=4`).
4. **`augur-nemotron-moe`**: Local NVFP4 Hybrid Mamba-2 + Mixture-of-Experts streaming runtime for NVIDIA Nemotron-3 (`Nano-30B`, `Super-120B`, `Ultra-550B`).

All four binaries share fail-closed path checks (`O_NOFOLLOW` symlink resistance, traversal refusal), strict JSON and manifest validation, SHA-256 integrity verification, and read-only execution gate support (`AUG_READONLY_GATE=1`). Local binaries also support scripted tools integration over private local loopback endpoints.

---

## Distribution Model (Closed-Source Binary-Only)

This release distributes **compiled binaries only** (zero source code included) governed by [EULA.md](EULA.md) and [LICENSE](LICENSE):
- Free for local, personal, evaluation, and non-commercial research use.
- Commercial production deployment, hosted API or SaaS resale, binary redistribution, reverse engineering, and competing runtime distillation require a separate written commercial license from Augmentation AI.

See [NOTICE.md](NOTICE.md) for upstream open-weight model license notices (Google Gemma-4 Apache-2.0, OpenAI `gpt-oss` Apache-2.0, NVIDIA Nemotron-3 `Nano-30B-A3B` / `Super-120B-A12B` `nvidia-open-model-license`, and NVIDIA Nemotron-3 `Ultra-550B-A55B` `nvidia-nemotron-license`). No model weights are bundled.

---

## Quick Start (From Extracted Release Package)

### 1. Verify Package Integrity

```bash
sha256sum --strict -c SHA256SUMS
```

### 2. Inspect Version, License, and Runtime Self-Checks

```bash
./augur-public-cli --version
./augur-public-cli --license
./augur-gemma4-moe-infer health
./augur-gpt-oss-moe health
./augur-nemotron-moe selftest
```

### 3. Verify and Run a Signed Pack

```bash
PACK_DIR="/path/to/signed-pack"
PUBKEY_FILE="/path/to/ed25519_pubkey.hex"

./augur-public-cli --verify-pack "$PACK_DIR" --pubkey-file "$PUBKEY_FILE"
./augur-public-cli --inspect-pack "$PACK_DIR" --pubkey-file "$PUBKEY_FILE"
./augur-public-cli --infer "$PACK_DIR" --input 0.1,0.2,0.3 --pubkey-file "$PUBKEY_FILE"
```

---

## License

Copyright (c) 2026 Augmentation AI. All Rights Reserved.
See [EULA.md](EULA.md), [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and [CHANGELOG.md](CHANGELOG.md).
