#!/usr/bin/env bash
# Plug-and-play launcher for Augur Public Runtime v0.2.1 (Linux x86_64)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MODEL_DIR="${AUGUR_MODEL_DIR:-$ROOT/models/gpt-oss-120b-packed}"
BIND="${AUGUR_HTTP_BIND:-127.0.0.1:18441}"
SOCK="${AUGUR_SOCKET:-/tmp/augur-gpt-oss.sock}"
THREADS="${AUGUR_THREADS:-$(nproc 2>/dev/null || echo 8)}"

if [ ! -d "$MODEL_DIR" ] || [ ! -f "$MODEL_DIR/experts_index.json" ]; then
  echo "Bundled Liquid Cubes not found at: $MODEL_DIR" >&2
  echo "Download the full plug-and-play repo from Hugging Face:" >&2
  echo "  hf download AugmentationAI/augur --local-dir ./augur" >&2
  echo "Or pack any supported local Hugging Face checkpoint directly:" >&2
  echo "  ./augur-gpt-oss-moe pack-hf --hf-dir /path/to/gpt-oss-120b --out-dir ./models/gpt-oss-120b-packed --model-id openai/gpt-oss-120b --license Apache-2.0" >&2
  exit 2
fi

echo "Verifying Liquid Cube bundle integrity..."
"$ROOT/augur-gpt-oss-moe" verify-model --moe-bundle "$MODEL_DIR"

rm -f "$SOCK" "${SOCK}.lock"
echo "Starting Augur pure-Rust 120B MoE runtime on http://$BIND (threads=$THREADS)..."
echo "Test in another terminal:"
echo "  curl -s http://$BIND/v1/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"openai/gpt-oss-120b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":64,\"stream\":true}'"
exec "$ROOT/augur-gpt-oss-moe" serve \
  --socket "$SOCK" \
  --http-bind "$BIND" \
  --moe-bundle "$MODEL_DIR" \
  --threads "$THREADS"
