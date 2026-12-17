#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
case ${AUGUR_READ_ONLY-} in ''|0) ;; *) exit 64 ;; esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runtime="$root/augur-gpt-oss-moe"
if [[ ! -x "$runtime" ]]; then
  runtime="${CARGO_TARGET_DIR:-$root/target}/release/augur-gpt-oss-moe"
fi
model=${AUGUR_MODEL_DIR:-$root/models/gpt-oss-120b-packed}
bind=${AUGUR_HTTP_BIND:-127.0.0.1:18441}
threads=${AUGUR_THREADS:-$(nproc)}
if [[ ! -x "$runtime" || ! -d "$model" ]]; then
  echo 'Build augur-gpt-oss-moe and set AUGUR_MODEL_DIR to a packed model directory.' >&2
  exit 2
fi
"$runtime" verify-model --moe-bundle "$model"

socket=${AUGUR_SOCKET:-}
if [[ -z "$socket" ]]; then
  base=${XDG_RUNTIME_DIR:-${TMPDIR:-/dev/shm}}
  if [[ ${#base} -gt 74 || ! -w "$base" ]]; then base=/dev/shm; fi
  private=$(mktemp -d -- "$base/augur.XXXXXXXX")
  socket="$private/model.sock"
  trap 'rm -rf -- "$private"' EXIT
fi
printf 'Serving on %s and %s\n' "$bind" "$socket" >&2
"$runtime" serve --socket "$socket" --http-bind "$bind" --moe-bundle "$model" --threads "$threads" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT HUP
wait "$child" || { status=$?; wait "$child" 2>/dev/null || true; exit "$status"; }
