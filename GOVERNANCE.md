# Augur Governance

Augur is maintained by **Augmentation AI** (`admin@augmentationai.com`).

## Decision & Review Model

- Every change is submitted via pull request and reviewed by a maintainer independent of the author.
- Changes affecting inference kernels, wire schemas (`augur-embodiment-sdk`), security boundaries,
  or `stage0/` falsification gates require a second independent review.
- Contributions must pass CI (`cargo check`, `cargo test`, and Python stage0/preship checks),
  satisfy [CLA.md](CLA.md), and include a DCO `Signed-off-by:` trailer.

## Releases & Security

- Releases are cut from audited commits on `main` with reproducible `SHA256SUMS` manifests.
- Security vulnerabilities are handled privately per [SECURITY.md](SECURITY.md).
- Branding and certification marks are governed by [TRADEMARKS.md](TRADEMARKS.md).
