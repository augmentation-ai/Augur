# Augur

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
