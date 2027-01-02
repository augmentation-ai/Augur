"""Small standard-library PEP 517 backend for this pure Python package."""
import base64
import gzip
import hashlib
import io
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
STEM = "augur_ai-0.6.2"
DIST = STEM + ".dist-info/"
FILES = ("__init__.py", "__main__.py", "cli.py")
METADATA = b"""Metadata-Version: 2.4
Name: augur-ai
Version: 0.6.2
Summary: Verified binary launcher for the Augur Rust worker and inference tools
Requires-Python: >=3.9
License-Expression: Apache-2.0
License-File: LICENSE
License-File: NOTICE
Project-URL: Homepage, https://github.com/augmentation-ai/Augur
Project-URL: Release, https://github.com/augmentation-ai/Augur/releases/tag/v0.6.2

Launch the official Augur binaries. See INSTALL.md in the project repository.
"""


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    path = Path(wheel_directory) / (STEM + "-py3-none-any.whl")
    items = {"augur_ai/" + f: (ROOT / "src/augur_ai" / f).read_bytes() for f in FILES}
    items[DIST + "METADATA"] = METADATA
    items[DIST + "WHEEL"] = b"Wheel-Version: 1.0\nGenerator: augur-ai\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    items[DIST + "entry_points.txt"] = b"[console_scripts]\naugur = augur_ai.cli:main\naugur-ai = augur_ai.cli:main\n"
    for f in ("LICENSE", "NOTICE"):
        items[DIST + "licenses/" + f] = (ROOT / f).read_bytes()
    record = []
    for name, data in items.items():
        sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={sha},{len(data)}\n")
    items[DIST + "RECORD"] = ("".join(record) + DIST + "RECORD,,\n").encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in items.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return path.name


def build_sdist(sdist_directory, config_settings=None):
    path = Path(sdist_directory) / (STEM + ".tar.gz")
    names = ["pyproject.toml", "build_backend.py", "LICENSE", "NOTICE"]
    names.extend("src/augur_ai/" + f for f in FILES)
    files = {f: (ROOT / f).read_bytes() for f in names}
    files["PKG-INFO"] = METADATA
    with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name, data in files.items():
                entry = tarfile.TarInfo(STEM + "/" + name)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
    return path.name
