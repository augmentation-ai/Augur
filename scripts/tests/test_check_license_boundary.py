#!/usr/bin/env python3
"""Unit tests for scripts/check_license_boundary.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_PY = REPO_ROOT / "scripts" / "check_license_boundary.py"


def _seed_dual_tree(root: Path) -> None:
    (root / "base-crate" / "src").mkdir(parents=True)
    (root / "agpl-crates" / "crown" / "src").mkdir(parents=True)
    (root / "LICENSE").write_bytes((REPO_ROOT / "LICENSE").read_bytes())
    agpl_src = REPO_ROOT / "LICENSE-AGPL-3.0"
    agpl_bytes = agpl_src.read_bytes()
    (root / "LICENSE-AGPL-3.0").write_bytes(agpl_bytes)
    (root / "agpl-crates" / "crown" / "LICENSE").write_bytes(agpl_bytes)
    (root / "base-crate" / "Cargo.toml").write_text(
        '[package]\nname = "base-crate"\nversion = "0.1.0"\nedition = "2021"\nlicense = "Apache-2.0"\n',
        encoding="utf-8",
    )
    (root / "base-crate" / "src" / "lib.rs").write_text("pub fn ok() -> u8 { 1 }\n", encoding="utf-8")
    (root / "agpl-crates" / "crown" / "Cargo.toml").write_text(
        "# SPDX-License-Identifier: AGPL-3.0-only\n"
        '[package]\nname = "augur-crown"\nversion = "0.1.0"\nedition = "2021"\nlicense = "AGPL-3.0-only"\n',
        encoding="utf-8",
    )
    (root / "agpl-crates" / "crown" / "src" / "lib.rs").write_text(
        "// SPDX-License-Identifier: AGPL-3.0-only\npub fn crown() -> u8 { 2 }\n",
        encoding="utf-8",
    )


def _run_check(root: Path) -> tuple[int, dict[str, object]]:
    proc = subprocess.run(
        [sys.executable, "-IB", str(BOUNDARY_PY), "--repo", str(root), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout)


class LicenseBoundaryTests(unittest.TestCase):
    def test_valid_one_way_boundary_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_dual_tree(root)
            # AGPL crate depending one-way on Apache-2.0 crate is valid
            with (root / "agpl-crates" / "crown" / "Cargo.toml").open("a", encoding="utf-8") as fh:
                fh.write('\n[dependencies]\nbase-crate = { path = "../../base-crate" }\n')
            rc, data = _run_check(root)
            self.assertEqual(rc, 0, data)
            self.assertTrue(data["passed"])

    def test_apache2_depending_on_agpl_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_dual_tree(root)
            with (root / "base-crate" / "Cargo.toml").open("a", encoding="utf-8") as fh:
                fh.write('\n[dependencies]\naugur-crown = { path = "../agpl-crates/crown" }\n')
            rc, data = _run_check(root)
            self.assertEqual(rc, 1)
            self.assertFalse(data["passed"])

    def test_agpl_outside_agpl_crates_dir_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_dual_tree(root)
            (root / "base-crate" / "Cargo.toml").write_text(
                '[package]\nname = "base-crate"\nversion = "0.1.0"\nedition = "2021"\nlicense = "AGPL-3.0-only"\n',
                encoding="utf-8",
            )
            rc, data = _run_check(root)
            self.assertEqual(rc, 1)
            self.assertFalse(data["passed"])

    def test_missing_spdx_in_agpl_crate_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _seed_dual_tree(root)
            (root / "agpl-crates" / "crown" / "src" / "lib.rs").write_text("pub fn crown() -> u8 { 2 }\n", encoding="utf-8")
            rc, data = _run_check(root)
            self.assertEqual(rc, 1)
            self.assertFalse(data["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
