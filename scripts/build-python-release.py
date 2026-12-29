#!/usr/bin/env python3
"""Build a dependency-free release without downloading build tools."""
import hashlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "python"))
from build_backend import build_wheel, build_sdist

out = root / "OUT/dist"
out.mkdir(parents=True, exist_ok=True)
for build in (build_wheel, build_sdist):
    path = out / build(out)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / (path.name + ".sha256")).write_bytes(f"{sha}  {path.name}\n".encode())
    print(path.name, sha)
