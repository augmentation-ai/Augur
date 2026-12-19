# Augur

[![GitHub stars](https://img.shields.io/github/stars/augmentation-ai/Augur?style=social)](https://github.com/augmentation-ai/Augur/stargazers)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)

> ⭐ **Running local models in pure Rust?** Please [**drop us a star on GitHub**](https://github.com/augmentation-ai/Augur) — it helps other local-AI builders find Augur.

Augur is a collection of Rust tools for running and coordinating local models on Linux. Start with a recent stable Rust toolchain, Cargo, Bash and a system linker.

```sh
./quickstart.sh
./quickstart.sh mesh
```

The first command builds the workspace and runs a health check. The second runs a local capability registry example. Both use a temporary build directory. Use `cargo test --workspace --locked --offline` in a separate development copy to run the test suites.

## Using the workspace

* **Inference**. The pure-Rust mixture-of-experts readers use memory mapping to access selected expert data. With fixed model dimensions and a fixed resident budget, the active expert window can use O(1) slots as the number of stored experts grows. Indexes, resident pages and context caches still consume memory. Inference time depends on the model, routing, storage and hardware. Obtain compatible model files separately.
* **Living daemon**. The native process serves requests through a Unix socket. Configure a verified local model bundle and a private state directory before starting it. Use a separate, disposable directory for scripted tools. A fixed step budget bounds multi-step work. Review write and execution permissions before enabling it.
* **Multiple devices**. The mesh registry models contributor and viewer roles for devices connected over an existing VPQN network. Configure transport and access controls separately. The local example demonstrates registration only.

For a configured installation, set the three directory variables below and run the daemon in the foreground.

```sh
cargo run --offline --locked --release -p augur --bin augur -- daemon start \
  --state-dir "$STATE" --spine-dir "$BUNDLE" --sandbox-dir "$SANDBOX" --max-steps 12
```

See [LICENSE](LICENSE), [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Local GPT-OSS server

Build with `cargo build --release --workspace --bins --locked --offline`. Set `AUGUR_MODEL_DIR` to a compatible packed model directory and run `./run-augur.sh`. The launcher verifies the bundle before starting. It defaults to HTTP on `127.0.0.1:18441` and prints a private Unix socket path. Set `AUGUR_SOCKET` to use your own path in a private directory. Set `AUGUR_THREADS` to limit CPU use.

For read-only operation set `AUGUR_READ_ONLY=1` before invoking the tools. Update existing startup configurations to use this variable before upgrading. In read-only mode the launcher and quickstart refuse to start because both need to write files.

## License

Augur source and binaries built from this tree are licensed under [Apache-2.0](LICENSE). Model weights are distributed separately under their own terms. See the [release guide](RELEASE.md) for packaging and verification.

## Support the project

If Augur is useful in your local-model workflow, please [**drop us a star on GitHub**](https://github.com/augmentation-ai/Augur).
