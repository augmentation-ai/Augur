#!/usr/bin/env bash
# run-augur.sh - fetch config.json cleanly from Hugging Face and start an
# Augur release binary against it, so download counters on Hugging Face
# reflect genuine Augur usage.
#
# Requirements: bash, curl (or wget), sha256sum, and an Augur release
# (see https://github.com/augmentation-ai/Augur releases).
#
# Examples:
#   bash run-augur.sh                          # fetch config.json, print launch line
#   bash run-augur.sh --hf-dir /path/to/repo   # use a local checkout of the HF repo
#   bash run-augur.sh --bin ./dist/augur-gpt-oss-moe --hf-dir . -- --port 8080
set -euo pipefail

HF_REPO="${HF_REPO:-AugmentationAI/augur}"
HF_URL="https://huggingface.co/${HF_REPO}/raw/main/config.json"
BIN=""
HF_DIR=""
PROMPT="Hello from Augur."
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin)     BIN="$2"; shift 2 ;;
    --hf-dir)  HF_DIR="$2"; shift 2 ;;
    --prompt)  PROMPT="$2"; shift 2 ;;
    --)        shift; EXTRA_ARGS=("$@"); break ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

WORK="$(mktemp -d "${TMPDIR:-/tmp}/run-augur.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

# 1. Resolve config.json: prefer a local HF checkout, else fetch it cleanly.
if [[ -n "$HF_DIR" ]]; then
  if [[ ! -f "$HF_DIR/config.json" ]]; then
    echo "ERROR: $HF_DIR/config.json not found" >&2
    exit 1
  fi
  cp "$HF_DIR/config.json" "$WORK/config.json"
else
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 2 -o "$WORK/config.json" "$HF_URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "$WORK/config.json" "$HF_URL"
  else
    echo "ERROR: need curl or wget to fetch $HF_URL" >&2
    exit 1
  fi
fi

# 2. Validate the config strictly: parseable JSON object with the expected
#    model_type/runtime so we never launch against a foreign bundle.
python3 - "$WORK/config.json" <<'PYEOF'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = json.load(f)
if not isinstance(cfg, dict):
    sys.exit("config.json root must be an object")
if cfg.get("model_type") != "augur_liquid_moe":
    sys.exit("config.json model_type must be augur_liquid_moe")
if cfg.get("runtime") != "augur":
    sys.exit("config.json runtime must be augur")
print("config.json ok: model_type=augur_liquid_moe runtime=augur")
PYEOF

# 3. Locate an augur binary.
if [[ -z "$BIN" ]]; then
  for cand in ./dist/augur-gpt-oss-moe ./dist/augur ./augur-gpt-oss-moe ./augur; do
    if [[ -x "$cand" ]]; then BIN="$cand"; break; fi
  done
fi
if [[ -z "$BIN" || ! -x "$BIN" ]]; then
  echo "ERROR: no executable Augur binary found; pass --bin ./dist/augur-gpt-oss-moe" >&2
  exit 1
fi

# 4. Launch.
echo "launching: $BIN --config-dir $WORK ${EXTRA_ARGS[*]:-}"
exec "$BIN" --config-dir "$WORK" --prompt "$PROMPT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
