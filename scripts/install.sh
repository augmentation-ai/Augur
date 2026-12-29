#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
umask 077
prefix=${HOME:?}/.local
local_dir=
version=0.5.0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix) prefix=${2:?missing prefix} ;;
        --local-dir) local_dir=${2:?missing local directory} ;;
        --release) version=${2:?missing version} ;;
        *) echo "Use --prefix DIR, --local-dir DIR or --release VERSION" >&2; exit 2 ;;
    esac
    shift 2
done
case "$prefix" in /*) ;; *) prefix=$PWD/$prefix ;; esac
if [ "$version" != 0.5.0 ]; then
    helper=$(dirname "$0")/../python/src/augur_ai/cli.py
    if [ ! -f "$helper" ]; then
        echo 'For later ZIP releases, use scripts/install.sh from a checked-out source tree.' >&2
        exit 1
    fi
    set -- --install-only --prefix "$prefix" --release "$version"
    if [ -n "$local_dir" ]; then set -- "$@" --local-dir "$local_dir"; fi
    exec python3 -IB "$helper" "$@"
fi
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) ;;
    *) echo 'v0.5.0 ships Linux x86_64 only. See INSTALL.md for source and archive options.' >&2; exit 1 ;;
esac
base=https://github.com/augmentation-ai/Augur/releases/download/v0.5.0
bin=$prefix/bin
[ ! -L "$bin" ] || exit 1
mkdir -p "$bin"
tmp=$(mktemp -d "$bin/.augur.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
fetch_asset() {
    if [ -n "$local_dir" ]; then
        [ -f "$local_dir/$1" ] && [ ! -L "$local_dir/$1" ] || exit 1
        cat < "$local_dir/$1" > "$tmp/$1"
    else
        curl --proto '=https' --proto-redir '=https' -fsSL "$base/$1" -o "$tmp/$1"
    fi
}
check_asset() {
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum < "$tmp/$1")
    else
        actual=$(shasum -a 256 < "$tmp/$1")
    fi
    if [ -z "$2" ] || [ "${actual%% *}" != "$2" ]; then
        echo "SHA256 mismatch for $1" >&2
        exit 1
    fi
}
fetch_asset SHA256SUMS
check_asset SHA256SUMS af36c78692e6e753b11a1a5ea60f4b2d3afb925559155562a5beb7880577dd21
set -- augur augur-gemma4-infer augur-gemma4-moe-infer augur-gpt-oss-moe augur-liquid-core
for tool do
    fetch_asset "$tool"
    expected=$(awk -v key="$tool" '$2 == key {print $1}' "$tmp/SHA256SUMS")
    check_asset "$tool" "$expected"
    chmod 755 "$tmp/$tool"
    [ ! -L "$bin/$tool" ] && [ ! -d "$bin/$tool" ] || exit 1
done
for tool do mv -f "$tmp/$tool" "$bin/$tool"; done
printf 'Installed Augur in %s. Add this directory to PATH.\n' "$bin"
