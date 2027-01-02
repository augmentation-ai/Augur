"""Verified Augur release launcher. SPDX-License-Identifier: Apache-2.0"""
import argparse
import hashlib
import io
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

VERSION = "0.6.2"
ROOT = "https://github.com/augmentation-ai/Augur/releases/download"
PIN = "af36c78692e6e753b11a1a5ea60f4b2d3afb925559155562a5beb7880577dd21"
TOOLS = ("augur", "augur-gemma4-infer", "augur-gemma4-moe-infer",
         "augur-gpt-oss-moe", "augur-liquid-core")
MAX = 256 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def target():
    system = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(platform.system())
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64",
            "aarch64": "arm64"}.get(platform.machine().lower())
    if not system or not arch or (system == "windows" and arch != "x86_64"):
        raise ValueError("unsupported platform, see INSTALL.md")
    return system + "-" + arch


def fetch(version, name, local, limit=MAX):
    if local is not None:
        path = local / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or linked local asset: " + name)
        stream = path.open("rb")
    else:
        stream = urllib.request.urlopen(f"{ROOT}/v{version}/{name}", timeout=60)
    with stream:
        if local is None and not stream.geturl().startswith("https://"):
            raise ValueError("expected HTTPS")
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("invalid release asset size")
    return data


def checksums(raw, version):
    if version == "0.5.0" and digest(raw) != PIN:
        raise ValueError("SHA256SUMS pin mismatch")
    entries = {}
    for line in raw.decode("ascii").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *]([a-zA-Z0-9][a-zA-Z0-9._+-]*)", line)
        if not m or m[2] in entries:
            raise ValueError("invalid or duplicate SHA256SUMS entry")
        entries[m[2]] = m[1]
    return entries


def unpack(blob, names):
    # No extractall. Accept a flat, exact set of regular binary files.
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = archive.infolist()
        if len(members) != len(names) or {i.orig_filename for i in members} != set(names):
            raise ValueError("unexpected archive paths or duplicate names")
        if sum(i.file_size for i in members) > MAX:
            raise ValueError("archive too large")
        for item in members:
            if (item.filename != item.orig_filename or item.file_size < 1
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)
                    or item.external_attr & 0x410 or item.flag_bits & 1):
                raise ValueError("unsafe archive entry")
        return {entry.filename: archive.read(entry) for entry in members}


def install(directory, version, local=None):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) or tuple(map(int, version.split("."))) < (0, 5, 0):
        raise ValueError("expected a release version >= 0.5.0")
    label = target()
    if version == "0.5.0" and label != "linux-x86_64":
        raise ValueError("v0.5.0 is Linux x86_64 only. Use WSL2 or see INSTALL.md for Cargo.")
    suffix = ".exe" if label.startswith("windows-") else ""
    names = [name + suffix for name in TOOLS]
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("linked install directory")
    assets = names if version == "0.5.0" else [f"augur-{version}-{label}.zip"]
    manifest = directory / ".augur-SHA256SUMS"
    if local is None and version == "0.5.0" and manifest.is_file() and not manifest.is_symlink():
        pinned = checksums(manifest.read_bytes(), version)
        if all((directory / n).is_file() and not (directory / n).is_symlink()
               and os.access(directory / n, os.X_OK)
               and digest((directory / n).read_bytes()) == pinned.get(n) for n in names):
            return directory / names[0]
    raw = fetch(version, "SHA256SUMS", local, 1024 * 1024)
    expected = checksums(raw, version)
    verified = {}
    for name in assets:
        data = fetch(version, name, local)
        if digest(data) != expected.get(name):
            raise ValueError("SHA256 mismatch or missing checksum: " + name)
        verified[name] = data
    payload = verified if version == "0.5.0" else unpack(verified[assets[0]], names)
    payload[manifest.name] = raw
    with tempfile.TemporaryDirectory(dir=directory) as work:
        for name, data in payload.items():
            dest = directory / name
            if dest.is_symlink() or (dest.exists() and not dest.is_file()):
                raise ValueError("unsafe destination")
            p = Path(work) / name
            p.write_bytes(data)
            p.chmod(0o600 if name == manifest.name else 0o755)
        for name in payload:
            os.replace(Path(work) / name, directory / name)
    return directory / names[0]


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--local-dir", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--release", default=VERSION)
    parser.add_argument("--install-only", action="store_true")
    parser.add_argument("--tool", choices=TOOLS, default="augur")
    parser.add_argument("--launcher-help", action="help")
    args, rest = parser.parse_known_args()
    if rest[:1] == ["--"]:
        rest = rest[1:]
    try:
        override = os.environ.get("AUGUR_BIN")
        if override and not args.install_only:
            exe = Path(override).resolve(strict=True)
            if not exe.is_file() or exe == Path(sys.argv[0]).resolve():
                raise ValueError("invalid AUGUR_BIN")
        else:
            directory = (args.prefix / "bin" if args.prefix else
                         Path.home() / ".cache" / "augur-ai" / args.release / target())
            worker = install(directory, args.release, args.local_dir)
            exe = worker.with_name(args.tool + worker.suffix)
        if args.install_only:
            print(exe)
            return 0
        if os.name == "posix":
            os.execv(str(exe), [str(exe)] + rest)
        return subprocess.call([str(exe)] + rest)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print("augur-ai:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
