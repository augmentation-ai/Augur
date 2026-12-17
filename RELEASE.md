# Packaging an Apache-2.0 release

Start from a clean checkout of the reviewed main commit on Linux x86_64. Record the commit and Rust toolchain alongside the release tag. Use a fresh staging directory and build every executable from the same commit.

```bash
set -euo pipefail
cargo fmt --all -- --check
cargo test --workspace --locked --offline
cargo build --release --workspace --bins --locked --offline
stage=$(mktemp -d)
cp LICENSE NOTICE THIRD_PARTY_NOTICES.md README.md RELEASE.md run-augur.sh "$stage/"
cp "${CARGO_TARGET_DIR:-target}"/release/{augur,augur-public-cli,augur-liquid-core,augur-memcodec,augur-gemma4-moe-infer,augur-gpt-oss-moe,augur-nemotron-moe} "$stage/"
(
  cd "$stage"
  ./augur-public-cli --license | cmp - LICENSE
  sha256sum -- * > SHA256SUMS
  sha256sum --strict -c SHA256SUMS
)
tar -C "$stage" -czf augur-linux-x86_64.tar.gz .
sha256sum augur-linux-x86_64.tar.gz > augur-linux-x86_64.tar.gz.sha256
```

Verify the extracted archive and launcher with a compatible local bundle. Use a new release tag. State Apache-2.0 in the release notes and include the source commit, checksums and read-only configuration change. Previous downloads retain their original terms. Exclude model weights from the runtime archive.

For Hugging Face, stage [HF-README.md](HF-README.md) as the card README with the matching runtime, launcher, notices and checksums. Replace older runtime files together. Check the provenance and terms of separately distributed weights before publication.
