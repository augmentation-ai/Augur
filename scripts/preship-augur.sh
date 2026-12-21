#!/usr/bin/env bash
set -euo pipefail
umask 077

case "$0" in
  */*) SELF_DIR="${0%/*}" ;;
  *) SELF_DIR="." ;;
esac
ROOT_DIR="$(cd -- "${SELF_DIR:-/}/.." && pwd -P)"
exec python3 -IB "$ROOT_DIR/scripts/preship_augur.py" "$@"
