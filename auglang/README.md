# Augur Pure-AugLang v3.0.0 Runtime Suite

Apache-2.0 clean-room runtime modules, kernels, replay notes, and utility ports written in Pure-AugLang v3.0.0. The standalone compiler is released separately at [augmentation-ai/auglang v3.0.0](https://github.com/augmentation-ai/auglang/releases/tag/v3.0.0).

This directory contains runtime modules, documentation, and verification fixtures only. Compiler source and internal automation workflows are excluded from this repository.

## Modules

| Directory | Files | Summary |
| --- | --- | --- |
| [`engine-avx2/`](engine-avx2/) | `core.aug`, `driver.aug`, `app.inc`, `pool.c`, `schema.inc`, `tests.inc`, `OPERATIONS.md`, `REPLAY.md` | Single `205 KB` libc-only AVX2 ELF local CPU inference engine (`GLIBC <= 2.34`, SHA-256 prefix `567caeb4`, zero GPU, zero Python, zero C++). Runs `Nemotron-3.5-Bolt-E4B` (`5.8 GB`), `LFM2.5-8B-A1B` (`4.9 GB`), and `LFM2.5-24B-A2B` (`8.9 GB` MoE) on a 15 GB laptop CPU. |
| [`hadamard-kv/`](hadamard-kv/) | `abi.aug`, `abi.h`, `study.aug`, `REPLAY.md` | Opt-in 2-bit Walsh-Hadamard KV cache compression within 4,096 context (`14.22x` smaller: `600 MiB -> 42.19 MiB`, `0.955` logit cosine, `17.94 tok/s` speculative WH2 K4 on repetition with 24/24 accepted; serial WH2 `12.04 - 13.02 tok/s`; open prose K4 `12.59 - 12.60 tok/s`). |
| [`lora-dream-trainer/`](lora-dream-trainer/) | `campaign.aug`, `driver.aug`, `extract.aug`, `pin.aug`, `simd.c`, `train.aug`, `witness.aug`, `README.md`, `REPLAY.md` | Offline rank-16 CPU LoRA dream trainer (`320 KB` adapter, `83.192 s` verified promotion, conflict/poison rejection, `13/13` Merkle `A -> B -> A` rollback). Uses generic placeholder labels in the public replay source. |
| [`mesh-autodiscover/`](mesh-autodiscover/) | `augur_mesh_autodiscover.aug` | Zero-config dynamic node mesh registry and autodiscovery CLI (`augur-dynamic-mesh/1`): RFC 6598 overlay CGNAT allowlist (loopback opt-in for offline tests), atomic `O_NOFOLLOW` writes, dual-BLAKE3 signed heartbeats and Merkle state root, fast `DEGRADED`/`OFFLINE` detection, and fallback routing. |
| [`forever-coach/`](forever-coach/) | `augur_forever_coach.aug` | Perpetual self-paced coding, grading, and monotonic skill-evolution engine: yield-first safety gate (owner-active, memory, and loadavg ceilings), isolated `0700` execution with 3-leg double-mutant reversal, persona-bleed refusal, and dual-BLAKE3 signed receipts. |
| [`helpers/`](helpers/) | `aug_coding_index.aug`, `aug_coherence_ratchet.aug`, `aug_dpo_compiler_harvest.aug`, `aug_export_memory_skills.aug`, `aug_proc_mem_sync_guard.aug` | Pure-AugLang v3.0.0 ports of deterministic indexing, coherence firewall/ratchet, DPO pair harvesting, offline skill export, and procedural-memory shrink-guard utilities. Zero Python, zero C shims, zero `extern fn`. |

## Targets and Reproducibility

Single-file Pure-AugLang v3.0.0 helper utilities target:

- `c11 --opt 2` (`libc.so.6`-only, PIE, NX, full RELRO, `BIND_NOW`, stack canary, zero `RPATH`)
- `x64-elf --opt 2` (zero-libc, strict `W^X`)
- `arm64-elf --opt 2` (zero-libc, `PT_LOAD p_align=0x4000`, `0 PT_INTERP`, `0 NEEDED`, Android 15+ `16 KiB` page-size compliant)

Example offline check with the standalone compiler (`c11 --opt 2` produces hardened host executables; `x64-elf` / `arm64-elf` zero-libc targets require an `auglang` v3.0.0 build with native `Str` lowering enabled):

```sh
auglang check auglang/helpers/aug_coherence_ratchet.aug
auglang build auglang/helpers/aug_coherence_ratchet.aug --backend c11 --opt 2 -o /tmp/aug_coherence_ratchet
auglang build auglang/helpers/aug_proc_mem_sync_guard.aug --backend c11 --opt 2 -o /tmp/aug_proc_mem_sync_guard
```

For the multi-file `engine-avx2/`, `lora-dream-trainer/`, and `hadamard-kv/` bundles, follow the `REPLAY.md` notes in each subdirectory.

## Clean-Room Notes

- `lora-dream-trainer/extract.aug` replaces private replay fixture names with generic placeholders (`Alex`, `Rivera`). Original private fixture token-ID hashes do not match the substituted placeholders.
- `mesh-autodiscover/augur_mesh_autodiscover.aug` uses generic capability names (`memory`, `mobile`, `workstation`, `tablet`) and RFC 6598 overlay range labels.
- `helpers/*.aug` use a placeholder protected-path prefix (`/etc/augur/protected-live-store`) and `/tmp/augur-state` default state path so the published code carries zero environment-specific paths.

## License

Licensed under the [Apache License, Version 2.0](../LICENSE). See [NOTICE](../NOTICE) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
