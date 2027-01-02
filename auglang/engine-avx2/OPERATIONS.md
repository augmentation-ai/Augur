# Local checkpoint evaluation

Use an immutable local regular file in a trusted directory. Keep this bundle sealed. After QA, verify SHA256SUMS against the handoff digest, verify the vault files against the pinned VAULT-SHA256SUMS and install an executable copy in private scratch. Use x86-64 Linux with AVX2, FMA, F16C and OS vector support. No CPU fallback. Example commands for a private evaluation shell follow.

    export AUG_READONLY_GATE=1 PYTHONDONTWRITEBYTECODE=1 GGUF_THREADS=4
    install -m700 runtime.bin "$scratch/runtime"
    "$scratch/runtime" inspect "$file"
    "$scratch/runtime" generate "$file" 16 "$bos"
    "$scratch/runtime" serve "$file" 0 10

Use BOS 124894 for the Liquid profiles and 2 for Gemma. Generate takes a total step budget followed by decimal input IDs and prints greedy continuation IDs. The budget includes prompt processing. Trace emits little-endian binary64 logits from two interleaved sessions with the second seeded at 17. Inventory takes the exact FULL-GGUF-INVENTORY.json. Blocks and bench are test commands. A rejected file returns 65.

The loader maps weights privately, validates architecture, exact tensor slots, alignment, shapes, strides, offsets, nonoverlap and extent, then checks a whole-file digest. Directory digests bind the ordered slot identities and records. The hash reader reopens the path. Do not replace or truncate a mapped file. The pinned AugLang driver removes redundant foreign declarations for compiler and system interfaces and changes the streaming SHA byte limit in disposable compiler output from 64 MiB to 10,000,000,000. Read-all limits are unchanged. Large-file hashing will add cold-start time and needs target verification.

Serve binds IPv4 loopback, prints its port to stderr and exits after the specified number of accepted connections. One request per connection. Use a private test machine. This listener has no authentication. Supply Content-Length and text messages ending in a user message. The server supports GET /health and POST /v1/chat/completions. For example, send the following body with a local client.

    {"model":"local","messages":[{"role":"user","content":"Hello"}],"max_tokens":8,"stream":true}

One checkpoint per process. The model field does not select a different file. This is a greedy text subset with JSON or SSE and a final [DONE]. No sampling, tools, images, batching or concurrent requests. The body limit is 8192 bytes and each message is limited to 512 bytes. Generation is bounded to 128 new tokens and 256 total forward steps or the smaller declared context. The pool accepts 1 through 32 participants including the caller. Workers consume disjoint contiguous output rows and persist until shutdown. Cancellation checks the underlying socket before each model step and watches send failures. An in-flight step finishes first. Each request releases its own cache and workspace.

The embedded loader indexes vocabulary and ranked merges directly from mapped string arrays. Gemma scores are retained as a validated F32 array. Merge ranks determine BPE choices. The two text formatters recognize the pinned template digests and implement simple role delimiters and generation prompts including the 40-layer thinking prefix. They never execute template code. Miniatures use literal vocabulary entries. The full-directory test synthesizes unique strings and exercises a known merge using the real array counts and template text. The inventory omits actual array contents. Exact pretokenization, byte fallback, split UTF-8 output, special tokens, system prompts and arbitrary template branches remain unverified. Unknown pieces can be refused and incomplete UTF-8 pieces can decode to empty text.

## Independent QA and target checks

Keep activation on HOLD. After QA on a target Linux x86-64 host, check each actual checkpoint, first comparing token IDs and prompt bytes to trusted outputs, then logits, greedy continuations and layer traces. Check expert selection, recurrent caches, shared KV and layer inputs. Test special characters, multi-turn rendering and early stops. Assess memory, page faults, cold hashing, prompt throughput, first token, sustained decode rate and cancellation latency across thread counts. The real 512-token window boundary requires a larger evaluation budget. No production service or installer is included.
