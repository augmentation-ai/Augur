# Changelog

All notable changes to the Augur Public Runtime (`augur-public-cli`) are documented in this file.

## [0.2.0] - 2026-12-15

### Added
- **Closed-Source Binary-Only 4-Runtime Suite**:
  - Added three stripped fat-LTO, `panic = "abort"`, zero-dependency pure-Rust local inference runtimes alongside `augur-public-cli`:
    - `augur-gemma4-moe-infer`: Google Gemma-4-26B-A4B O(1) streaming MoE runtime.
    - `augur-gpt-oss-moe`: OpenAI `gpt-oss-120b` / `gpt-oss-20b` MXFP4 streaming MoE runtime (`top_k=4`).
    - `augur-nemotron-moe`: NVIDIA Nemotron-3 (`Nano-30B`, `Super-120B`, `Ultra-550B`) Hybrid Mamba-2 + MoE NVFP4 streaming runtime.
- **Release Packaging & Audit Hardening**:
  - Updated `BUILD-RELEASE.sh` and `scripts/build_public_binary.sh` to build, strip (`--strip-all`), path-remap (`--remap-path-prefix`), audit, and bundle all 4 binaries plus 5 release docs and `SHA256SUMS` (10 files total, zero source files).
  - Updated `audit_public_binary.sh` for multi-binary ELF auditing and tightened public disclosure checks.
  - Updated `EULA.md`, `LICENSE`, `NOTICE.md`, and `README.md` for `v0.2.0` (with Apache-2.0 Gemma-4 / `gpt-oss`, NVIDIA Open Model License `nvidia-open-model-license` for Nemotron-3 Nano/Super, and NVIDIA Nemotron License `nvidia-nemotron-license` for Nemotron-3 Ultra).

## [0.1.0] - 2026-12-14

### Added
- **Zero-dependency pure-Rust binary runtime (`augur-public-cli`)**:
  - Compiled with LTO, single codegen unit, symbol stripping, and `panic = "abort"`, linking only to `libc`, `libm`, and `libgcc_s`.
  - Built-in RFC 8032 Ed25519 signature verification (`--verify-pack`), pack metadata inspection (`--inspect-pack`), and deterministic matrix-vector execution (`--infer`) over verified liquid packs.
  - Fail-closed `O_NOFOLLOW` path checks, strict JSON validation, and read-only execution gate support.
- **Documentation & Licensing**:
  - Public `README.md`, tightened closed-source binary-only `EULA.md` and `LICENSE`, and `NOTICE.md`.
