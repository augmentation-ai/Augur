# Contributing to Augur

Use a feature branch from main. Describe the behavior you want to change, include a regression test when possible, and keep model weights, generated binaries and local data out of the patch. Sign off your commits with `git commit -s` under the [Developer Certificate of Origin](https://developercertificate.org/).

Run these checks on Linux with stable Rust before opening a pull request.

```sh
cargo fmt --all -- --check
cargo test --workspace --locked --offline
```

Include the commands and results in your pull request. For performance claims, include the model, hardware, workload and reproduction steps. Contributions use the [Apache License 2.0](LICENSE). Follow the [code of conduct](CODE_OF_CONDUCT.md) and report security issues [privately](SECURITY.md).
