# Contributing to Augur

Thank you for contributing to Augur. This repository is licensed under the
[Apache License, Version 2.0](LICENSE).

## Contributor License Agreement & Sign-off

1. Review and agree to the [Contributor License Agreement](CLA.md) by including
   `I agree to the Augur CLA (CLA.md).` in your first pull request.
2. Include a Developer Certificate of Origin (DCO) sign-off on every commit (`git commit -s`):

```text
Signed-off-by: Your Name <you@example.com>
```

## Verification Before Opening a PR

Run the offline checks for modified crates and test suites before submitting:

```sh
cargo check --manifest-path augur-monolith/Cargo.toml --all-targets --offline --locked
cargo test --manifest-path augur-embodiment-sdk/Cargo.toml --offline --locked
python3 -IB -m unittest discover -s stage0/tests -p 'test_*.py'
python3 -IB scripts/tests/test_preship_augur.py
```

## Clean-Room & Security Rules

- Never commit secrets, API keys, credentials, or model weights.
- Never commit private hostnames, private IP addresses, or local machine paths.
- Keep third-party attributions updated in `THIRD_PARTY_NOTICES.md` if adding dependencies.
