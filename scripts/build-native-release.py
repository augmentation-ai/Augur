#!/usr/bin/env python3
"""Build a flat, platform-specific Augur suite ZIP on a native runner."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python/src"))
from augur_ai.cli import TOOLS, VERSION, target

label = target()
if os.getenv("EXPECTED_TARGET", label) != label:
    sys.exit("runner does not match the requested architecture")
if os.getenv("RELEASE_TAG") and os.environ["RELEASE_TAG"] != "v" + VERSION:
    sys.exit("tag and package version must agree")
out = root / "OUT/native"
out.mkdir(parents=True, exist_ok=True)
build = root / "OUT/cargo" / label
files = []
for name in TOOLS:
    crate = "augur-monolith" if name == "augur" else name
    subprocess.run(["cargo", "build", "--release", "--locked", "--offline", "--jobs", "2",
                    "--manifest-path", str(root / crate / "Cargo.toml"), "--bin", name,
                    "--target-dir", str(build)], check=True)
    files.append(build / "release" / (name + (".exe" if os.name == "nt" else "")))
subprocess.run([str(files[0]), "--version"], check=True)
with zipfile.ZipFile(out / f"augur-{VERSION}-{label}.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for binary in files:
        z.write(binary, binary.name)
