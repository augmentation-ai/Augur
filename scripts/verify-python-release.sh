#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-python3}
tmp=$(mktemp -d "${TMPDIR:-$PWD}/augur-test.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CONFIG_FILE=/dev/null
"$py" -B scripts/build-python-release.py
cp -R OUT/dist "$tmp/first"
"$py" -B scripts/build-python-release.py
diff -r "$tmp/first" OUT/dist
for ext in py3-none-any.whl tar.gz; do
    case "$ext" in
        tar.gz) file=augur_ai-0.5.0.tar.gz ;;
        *) file=augur_ai-0.5.0-py3-none-any.whl ;;
    esac
    v="$tmp/$ext"
    "$py" -m venv "$v"
    "$v/bin/python" -m pip install --no-cache-dir --no-index --no-build-isolation --no-deps "OUT/dist/$file"
    "$v/bin/python" -I -c 'from importlib.metadata import version; assert version("augur-ai")=="0.5.0"'
    for entry in augur augur-ai; do
        test "$(AUGUR_BIN=/bin/echo "$v/bin/$entry" 'a b' ok)" = 'a b ok'
    done
    test "$(AUGUR_BIN=/bin/echo "$v/bin/python" -Im augur_ai -- abc)" = abc
    if [ "$#" -gt 0 ]; then
        "$v/bin/augur-ai" --prefix "$v/test" --local-dir "$1" --version | grep 'augur 0.1.0'
        "$v/bin/augur" --prefix "$v/test" --version | grep 'augur 0.1.0'
    fi
done
