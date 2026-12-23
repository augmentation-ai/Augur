# Augur v0.4.0 for Linux x86_64

This release adds sparse neuron indexes, optional Q8 caching for dense Gemma 4 and routing traces for mixture-of-experts inference. See the [changelog](CHANGELOG.md) for the complete feature summary.

## Executables

| Binary | Role |
| --- | --- |
| `augur` | Run the daemon and JSON-RPC worker. |
| `augur-liquid-core` | Route HTTP requests and stream responses. |
| `augur-gemma4-infer` | Run dense Gemma 4 models. |
| `augur-gemma4-moe-infer` | Run Gemma 4 mixture-of-experts models. |
| `augur-gpt-oss-moe` | Run GPT-OSS models. |

If the distribution includes a checksum manifest, verify it in the download directory before use.

```sh
sha256sum --strict -c SHA256SUMS
```

## Choosing runtime options

Dense Gemma 4 uses f32 KV storage by default. The optional `--kv-quant q8` setting reduces cache storage by quantizing each head independently. This is lossy and can affect generation. Validate output on representative prompts before enabling sparse masks or early exits.

The router checks the FNV-1a checksum before loading a new heatmap. The MoE engines group adjacent page ranges for `MADV_WILLNEED`. The operating system decides when to read those pages. Throughput depends on the model, hardware and workload.

See the [build and measurement instructions](README.md), [license](LICENSE), [attribution](NOTICE) and [model terms](THIRD_PARTY_NOTICES.md).
