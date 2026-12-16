#!/usr/bin/env bash
case ${AUG_READONLY_GATE-} in ''|0) ;; *) exit 64 ;; esac
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
case ${1-health} in health|mesh) ;; *) exit 64 ;; esac
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
export CARGO_TARGET_DIR="$build"
cargo build --offline --locked --release --workspace --bins
"$build/release/augur" "${1-health}"
