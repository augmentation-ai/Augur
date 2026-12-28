# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub's **"Report a vulnerability"**
button on this repository's Security tab (private vulnerability reporting), or by emailing
**admin@augmentationai.com** with the subject `Augur security report`.

Do not open a public issue for an unpatched vulnerability. Include:
- A description of the issue and affected crate or script
- Steps to reproduce or a minimal proof of concept
- The commit SHA or release tag tested

We will acknowledge receipt within 72 hours and coordinate disclosure with the reporter.

## Scope

In scope:
- All Rust crates in this repository (`augur-monolith`, `augur-liquid-core`, `augur-neuron-index`,
  `augur-gemma4-infer`, `augur-gemma4-moe-infer`, `augur-gpt-oss-moe`, `augur-nemotron-moe`,
  `augur-embodiment-sdk`, `augur-mesh-bus`, `augur-memcodec`, `augur-moe-mmap`, `augur-oracle`,
  `augur-sleep-rsi`)
- Verification oracle and preship scripts (`stage0/`, `scripts/`, `run-augur.sh`)

Out of scope:
- Upstream model weights obtained under separate third-party licenses

## Release Verification

Official release binaries are published with a `SHA256SUMS` manifest. Always verify the
checksum before running downloaded binaries, as shown in `README.md`.
