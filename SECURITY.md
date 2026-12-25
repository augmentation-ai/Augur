# Security Policy

Augmentation AI treats security and reproducibility as core invariants across both
the Apache-2.0 Augur runtime and the AGPL-3.0-only crown-jewel crates under
`agpl-crates/`.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately by emailing:

- **Contact:** `admin@augmentationai.com`
- **Subject prefix:** `[SECURITY] Augur`
- **Do not** open a public GitHub issue or pull request containing exploit details or
  sensitive credentials before coordinated triage.

Please include:

1. Component and version or commit SHA (for example `augur-liquid-core`,
   `augur-embodiment-sdk`, `agpl-crates/augur-ultra-compress`, or
   `agpl-crates/augur-distill-evolution`).
2. Minimal offline reproduction steps or failing input vector.
3. Expected vs. observed behavior and impact assessment.

## Coordinated Disclosure Timeline

- **Initial acknowledgment:** within 48 hours of receipt at `admin@augmentationai.com`.
- **Triage & fix plan:** initial severity classification and fix plan communicated
  once reproduced.
- **Public advisory:** published alongside the patched release tag and SHA-256
  checksums after verification gates pass.

## Built-In Security & Clean-Room Invariants

Augur enforces fail-closed security controls across its runtime and offline tooling:

- **Filesystem & symlink safety:** `O_NOFOLLOW`, `st_nlink == 1`, non-symlink directory
  chain verification, owner-only `0600` atomic temp-write + rename (`fsync`), and
  strict `AUG_READONLY_GATE` mutating-operation refusals.
- **Network & offload safety:** loopback-only defaults for local bridges, strict
  SSRF target filtering, constant-time HMAC-SHA256 (`X-Augur-Signature-256`) request
  authentication, and bounded payload size limits.
- **Binary & license hygiene:** release binaries are stripped of symbols/debug
  sections and build paths; CI enforces `Apache-2.0` vs `AGPL-3.0-only` dependency
  isolation via `scripts/check_license_boundary.py` and `scripts/preship-augur.sh`.
