"""Offline release contracts. AUGUR_TEST_ASSETS may point at a verified v0.5.0 directory."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/src"))
from augur_ai import cli

ASSETS = os.environ.get("AUGUR_TEST_ASSETS")


def blob(names, link=False):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for i, name in enumerate(names):
            meta = zipfile.ZipInfo(name)
            meta.create_system = 3
            mode = stat.S_IFLNK if link and not i else stat.S_IFREG
            meta.external_attr = (mode | 0o755) << 16
            archive.writestr(meta, b"example")
    return stream.getvalue()


class Contracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.assets = self.work / "fixtures"
        self.assets.mkdir()
        self.bin = self.work / "custom prefix/bin"

    def stage(self, name, data):
        (self.assets / name).write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        (self.assets / "SHA256SUMS").write_bytes(f"{sha}  {name}\n".encode())

    def shell(self):
        return subprocess.run(["sh", ROOT / "scripts/install.sh", "--prefix", self.bin.parent,
                               "--local-dir", self.assets], capture_output=True, timeout=15)

    def test_platforms(self):
        variants = [("Windows","AMD64","windows-x86_64"),("Darwin","arm64","macos-arm64"),
                    ("Darwin","x86_64","macos-x86_64"),("Linux","aarch64","linux-arm64"),
                    ("Linux","x86_64","linux-x86_64")]
        for system, arch, label in variants:
            with patch.object(cli.platform,"system",return_value=system), patch.object(cli.platform,"machine",return_value=arch):
                names = [n + (".exe" if system == "Windows" else "") for n in cli.TOOLS]
                self.stage("augur-0.5.1-" + label + ".zip", blob(names))
                installed = cli.install(self.bin,"0.5.1",self.assets)
                self.assertEqual(installed.name, names[0])
                for name in names:
                    self.assertEqual((self.bin / name).read_bytes(), b"example")
                if label != "linux-x86_64":
                    with self.assertRaisesRegex(ValueError,"WSL2"):
                        cli.install(self.bin,"0.5.0",self.assets)

    def test_traversal(self):
        for bad in ["../outside", "/absolute", "sub/augur", "sub\\augur", "augur:extra"]:
            with self.assertRaisesRegex(ValueError,"archive paths"):
                cli.unpack(blob([bad, *cli.TOOLS[1:]]),cli.TOOLS)

    def test_link(self):
        with self.assertRaisesRegex(ValueError, "unsafe"):
            cli.unpack(blob(cli.TOOLS,True),cli.TOOLS)

    def test_duplicate(self):
        line=b"0"*64+b"  augur\n"
        with self.assertRaisesRegex(ValueError,"duplicate"):
            cli.checksums(line+line,"0.5.1")

    def test_manifest(self):
        with self.assertRaisesRegex(ValueError,"pin mismatch"):
            cli.checksums(b"1"*64+b"  augur\n","0.5.0")

    def test_limit(self):
        with patch.object(cli, "MAX", 5):
            with self.assertRaisesRegex(ValueError,"too large"):
                cli.unpack(blob(cli.TOOLS),cli.TOOLS)

    def test_mismatch(self):
        self.bin.mkdir(parents=True)
        old = self.bin/"augur"
        old.write_bytes(b"old")
        name = f"augur-0.5.1-{cli.target()}.zip"
        self.stage(name, b"other")
        (self.assets/name).write_bytes(blob(cli.TOOLS))
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
            cli.install(self.bin, "0.5.1", self.assets)
        self.assertEqual(old.read_bytes(),b"old")

    def test_local(self):
        with patch.object(cli.urllib.request, "urlopen", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"local asset"):
                cli.install(self.bin,"0.5.1",self.assets)

    @unittest.skipUnless(ASSETS, "requires the Linux v0.5.0 assets")
    def test_shell(self):
        for path in Path(ASSETS).iterdir():
            shutil.copyfile(path, self.assets / path.name)
        self.assertEqual(self.shell().returncode,0)
        for name in cli.TOOLS:
            self.assertEqual((self.bin/name).read_bytes(),(self.assets/name).read_bytes())
        self.assertIn(b"augur 0.1.0",subprocess.check_output([self.bin/"augur","--version"]))
        (self.assets/cli.TOOLS[-1]).write_bytes(b"bad")
        (self.bin/"augur").write_bytes(b"prior")
        self.assertNotEqual(self.shell().returncode,0)
        self.assertEqual((self.bin/"augur").read_bytes(),b"prior")

    @unittest.skipUnless(ASSETS, "requires the Linux v0.5.0 assets")
    def test_shell_manifest(self):
        for path in Path(ASSETS).iterdir():
            shutil.copyfile(path, self.assets / path.name)
        with (self.assets/"SHA256SUMS").open("ab") as f:
            f.write(b"\n")
        self.assertNotEqual(self.shell().returncode,0)
        self.assertFalse((self.bin/"augur").exists())

    @unittest.skipUnless(ASSETS, "requires the Linux v0.5.0 assets")
    def test_cache(self):
        cli.install(self.bin, "0.5.0", Path(ASSETS))
        (self.bin/"augur").write_bytes(b"changed")
        with patch.object(cli, "fetch",side_effect=ValueError("refetch")):
            with self.assertRaisesRegex(ValueError,"refetch"):
                cli.install(self.bin,"0.5.0")

    @unittest.skipUnless(ASSETS, "requires the Linux v0.5.0 assets")
    def test_node(self):
        js = ROOT/"packaging/npm/augur-ai/bin/augur.js"
        result=subprocess.run(["node",js,"--local-dir",ASSETS,"--prefix",self.bin.parent,"--version"],capture_output=True)
        self.assertIn(b"augur 0.1.0",result.stdout)
        for exe, rc in [("/bin/echo",0),("/bin/false",1)]:
            result=subprocess.run(["node",js,"--","a b","--version"],capture_output=True,env=dict(os.environ,AUGUR_BIN=exe))
            self.assertEqual(result.returncode,rc)
            if not rc:
                self.assertEqual(result.stdout,b"a b --version\n")


if __name__ == "__main__":
    unittest.main()
