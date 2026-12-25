#!/usr/bin/env python3
"""Enforce strict one-way Apache-2.0 vs AGPL-3.0-only license boundaries in Augur.

Asserts:
  1. Top-level LICENSE matches official Apache-2.0 SHA-256 and LICENSE-AGPL-3.0 matches
     official GNU AGPL-3.0 SHA-256.
  2. Every Cargo.toml under agpl-crates/ declares `license = "AGPL-3.0-only"`, forbids
     non-AGPL licenses, carries SPDX headers in Cargo.toml and src/lib.rs, and ships a
     verbatim AGPL-3.0 LICENSE alongside it.
  3. Every Cargo.toml outside agpl-crates/ declares `license = "Apache-2.0"`, and NEVER
     depends on any crate located under agpl-crates/ or named after any AGPL-3.0-only crate
     (across [dependencies], [dev-dependencies], [build-dependencies], or [target.*.dependencies]).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

APACHE2_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
AGPL3_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"
SKIP_DIRS = {".git", "target", "__pycache__", ".tmp"}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iter_dep_specs(doc: dict[str, Any]) -> list[tuple[str, str, Any]]:
    specs: list[tuple[str, str, Any]] = []
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        tbl = doc.get(section)
        if isinstance(tbl, dict):
            for name, val in tbl.items():
                specs.append((section, str(name), val))
    target_tbl = doc.get("target")
    if isinstance(target_tbl, dict):
        for tname, tcfg in target_tbl.items():
            if not isinstance(tcfg, dict):
                continue
            for section in ("dependencies", "dev-dependencies", "build-dependencies"):
                tbl = tcfg.get(section)
                if isinstance(tbl, dict):
                    for name, val in tbl.items():
                        specs.append((f"target.{tname}.{section}", str(name), val))
    return specs


def _find_cargo_manifests(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in __import__("os").walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        if "Cargo.toml" in filenames:
            p = Path(dirpath) / "Cargo.toml"
            if not p.is_symlink():
                out.append(p)
    return sorted(out)


def check_license_boundary(root: Path) -> dict[str, Any]:
    findings: list[dict[str, str]] = []
    root_lic = root / "LICENSE"
    if not root_lic.is_file() or root_lic.is_symlink():
        findings.append({"path": "LICENSE", "rule": "missing_apache2_license"})
    elif _sha256_file(root_lic) != APACHE2_SHA256:
        findings.append({"path": "LICENSE", "rule": "apache2_sha256_mismatch"})

    agpl_lic = root / "LICENSE-AGPL-3.0"
    if not agpl_lic.is_file() or agpl_lic.is_symlink():
        findings.append({"path": "LICENSE-AGPL-3.0", "rule": "missing_agpl3_license"})
    elif _sha256_file(agpl_lic) != AGPL3_SHA256:
        findings.append({"path": "LICENSE-AGPL-3.0", "rule": "agpl3_sha256_mismatch"})

    manifests = _find_cargo_manifests(root)
    parsed: list[tuple[str, Path, dict[str, Any]]] = []
    agpl_pkg_names: set[str] = set()
    agpl_crate_dirs: list[Path] = []

    for mpath in manifests:
        rel = mpath.relative_to(root).as_posix()
        try:
            doc = tomllib.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            findings.append({"path": rel, "rule": "invalid_toml"})
            continue
        parsed.append((rel, mpath, doc))
        pkg = doc.get("package")
        pkg_name = str(pkg.get("name", "")) if isinstance(pkg, dict) else ""
        if rel.startswith("agpl-crates/"):
            if pkg_name:
                agpl_pkg_names.add(pkg_name)
                agpl_pkg_names.add(pkg_name.replace("-", "_"))
            agpl_crate_dirs.append(mpath.parent.resolve())

    # Check both crate metadata & SPDX / dependency rules
    apache_count = 0
    agpl_count = 0
    for rel, mpath, doc in parsed:
        pkg = doc.get("package")
        if not isinstance(pkg, dict):
            continue
        lic = pkg.get("license")
        in_agpl_dir = rel.startswith("agpl-crates/")

        if in_agpl_dir:
            agpl_count += 1
            if lic != "AGPL-3.0-only":
                findings.append({"path": rel, "rule": "agpl_crate_must_declare_AGPL-3.0-only"})
            raw_manifest = mpath.read_text(encoding="utf-8", errors="replace")
            if "SPDX-License-Identifier: AGPL-3.0-only" not in raw_manifest:
                findings.append({"path": rel, "rule": "missing_spdx_agpl_header_in_manifest"})
            crate_lic = mpath.parent / "LICENSE"
            if not crate_lic.is_file() or crate_lic.is_symlink() or _sha256_file(crate_lic) != AGPL3_SHA256:
                findings.append({"path": f"{mpath.parent.relative_to(root).as_posix()}/LICENSE", "rule": "agpl_crate_license_mismatch"})
            lib_rs = mpath.parent / "src" / "lib.rs"
            if lib_rs.is_file():
                lib_txt = lib_rs.read_text(encoding="utf-8", errors="replace")
                if "SPDX-License-Identifier: AGPL-3.0-only" not in lib_txt:
                    findings.append({"path": lib_rs.relative_to(root).as_posix(), "rule": "missing_spdx_agpl_header_in_lib"})
            continue

        # Outside agpl-crates/: MUST be Apache-2.0 and MUST NOT depend on any AGPL crate!
        apache_count += 1
        if lic != "Apache-2.0":
            findings.append({"path": rel, "rule": "non_agpl_crate_must_be_Apache-2.0"})

        for section, dep_key, dep_val in _iter_dep_specs(doc):
            dep_norm = dep_key.replace("-", "_")
            dep_pkg_name = dep_key
            dep_path_str = None
            if isinstance(dep_val, dict):
                if isinstance(dep_val.get("package"), str):
                    dep_pkg_name = dep_val["package"]
                if isinstance(dep_val.get("path"), str):
                    dep_path_str = dep_val["path"]

            if dep_key in agpl_pkg_names or dep_norm in agpl_pkg_names or dep_pkg_name in agpl_pkg_names or dep_pkg_name.replace("-", "_") in agpl_pkg_names:
                findings.append({
                    "path": rel,
                    "rule": f"apache2_crate_depends_on_agpl_pkg:{section}:{dep_key}",
                })
            if dep_path_str is not None:
                resolved_dep = (mpath.parent / dep_path_str).resolve()
                norm_str = re.sub(r"\\+", "/", dep_path_str)
                if "agpl-crates" in norm_str.split("/") or any(resolved_dep == d or d in resolved_dep.parents for d in agpl_crate_dirs):
                    findings.append({
                        "path": rel,
                        "rule": f"apache2_crate_depends_on_agpl_path:{section}:{dep_path_str}",
                    })

    return {
        "schema": "augur.license_boundary/1",
        "apache2_crates": apache_count,
        "agpl3_crates": agpl_count,
        "finding_count": len(findings),
        "passed": len(findings) == 0,
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify Apache-2.0 / AGPL-3.0-only crate boundary")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.repo).resolve()
    res = check_license_boundary(root)
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        status = "PASS" if res["passed"] else "FAIL"
        print(
            f"LICENSE_BOUNDARY: {status} apache2={res['apache2_crates']} "
            f"agpl3={res['agpl3_crates']} findings={res['finding_count']}"
        )
        for item in res["findings"]:
            print(f"  BOUNDARY_ERR {item['path']}: {item['rule']}", file=sys.stderr)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
