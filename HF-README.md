---
license: apache-2.0
tags:
- rust
- local-inference
- mixture-of-experts
---

# Augur by Augmentation AI

[Augur](https://github.com/augmentation-ai/Augur) is a Rust runtime for local inference on Linux. It reads selected expert data from memory-mapped model files. Memory use and throughput depend on the model, context, storage and hardware.

Build the runtime from the [source instructions](https://github.com/augmentation-ai/Augur#local-gpt-oss-server) or unpack the matching Linux release and verify it with `sha256sum --strict -c SHA256SUMS`. Set `AUGUR_MODEL_DIR` to the path of a compatible packed GPT-OSS model. Run `./run-augur.sh` to verify the bundle and start the local server on `127.0.0.1:18441`.

The Augur runtime is licensed under [Apache-2.0](https://github.com/augmentation-ai/Augur/blob/main/LICENSE). See [NOTICE](https://github.com/augmentation-ai/Augur/blob/main/NOTICE). Check the upstream model card for the license and usage conditions of any weights you use.
