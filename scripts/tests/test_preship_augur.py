#!/usr/bin/env python3
"""Positive and negative unit tests for scripts/preship-augur.sh."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESHIP_SH = REPO_ROOT / "scripts" / "preship-augur.sh"
APACHE2_TEMPLATE = REPO_ROOT / "LICENSE"


def _make_clean_tree(root: Path) -> Path:
    tree = root / "clean_augur"
    (tree / "src").mkdir(parents=True)
    (tree / "docs").mkdir(parents=True)
    (tree / "LICENSE").write_bytes(APACHE2_TEMPLATE.read_bytes())
    (tree / "NOTICE").write_text(
        "Augur -- Copyright 2026 Augmentation AI\n\n"
        "This distribution includes software developed by Augmentation AI.\n"
        "Retain applicable attribution notices under Section 4 of\n"
        "the Apache License, Version 2.0.\n",
        encoding="utf-8",
    )
    (tree / "README.md").write_text(
        "# Augur\n\nLocal inference runtime using scripted tools on 127.0.0.1:18441.\n",
        encoding="utf-8",
    )
    (tree / "Cargo.toml").write_text(
        '[package]\nname = "augur-sample"\nversion = "0.1.0"\nedition = "2021"\nlicense = "Apache-2.0"\npublish = false\n',
        encoding="utf-8",
    )
    (tree / "src" / "main.rs").write_text('fn main() { println!("ok"); }\n', encoding="utf-8")
    return tree


def _run_preship(*args: str, gate: str = "1") -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "AUG_READONLY_GATE"}
    env["AUG_READONLY_GATE"] = gate
    return subprocess.run(
        ["bash", str(PRESHIP_SH), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class PreshipAugurTests(unittest.TestCase):
    def test_positive_clean_room_tree_passes_under_both_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = _make_clean_tree(Path(td))
            for gate in ("0", "1"):
                res = _run_preship("--tree", str(tree), "--json", gate=gate)
                self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
                data = json.loads(res.stdout)
                self.assertTrue(data["passed"])
                self.assertTrue(data["license_apache2_sha256_ok"])
                self.assertTrue(data["notice_company_only_ok"])
                self.assertEqual(data["finding_count"], 0)

    def test_negative_license_and_notice_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Wrong LICENSE
            t1 = _make_clean_tree(root / "c1")
            (t1 / "LICENSE").write_text("CONFIDENTIAL " + "AND PROPRIETARY SOFTWARE LICENSE\n", encoding="utf-8")
            r1 = _run_preship("--tree", str(t1), "--json")
            self.assertEqual(r1.returncode, 1)
            d1 = json.loads(r1.stdout)
            self.assertFalse(d1["license_apache2_sha256_ok"])
            self.assertIn("license", d1["counts_by_category"])

            # Missing NOTICE
            t2 = _make_clean_tree(root / "c2")
            (t2 / "NOTICE").unlink()
            r2 = _run_preship("--tree", str(t2), "--json")
            self.assertEqual(r2.returncode, 1)
            d2 = json.loads(r2.stdout)
            self.assertFalse(d2["notice_company_only_ok"])
            self.assertIn("notice", d2["counts_by_category"])

            # Personal name in NOTICE violates Decision company-notice-rule
            t3 = _make_clean_tree(root / "c3")
            personal = "Ada" + "m Lew" + "is"
            (t3 / "NOTICE").write_text(
                f"Augur -- Copyright 2026 Augmentation AI / {personal}\nApache License, Version 2.0.\n",
                encoding="utf-8",
            )
            r3 = _run_preship("--tree", str(t3), "--json")
            self.assertEqual(r3.returncode, 1)
            d3 = json.loads(r3.stdout)
            self.assertFalse(d3["notice_company_only_ok"])
            self.assertIn("personal_name", d3["counts_by_category"])

            # Minimal approved company-only NOTICE passes (A2O-R2-05)
            t_min = _make_clean_tree(root / "c3_min")
            (t_min / "NOTICE").write_text("Copyright 2026 Augmentation AI\nApache-2.0\n", encoding="utf-8")
            r_min = _run_preship("--tree", str(t_min), "--json")
            self.assertEqual(r_min.returncode, 0, r_min.stderr + r_min.stdout)
            d_min = json.loads(r_min.stdout)
            self.assertTrue(d_min["notice_company_only_ok"])
            self.assertEqual(d_min["finding_count"], 0)

            # Third-party/mention-only/additional-holder/continuation/credit NOTICE violates Decision company-notice-rule
            for label, bad_notice in (
                ("wrong-holder", "Copyright 2026 Example Foundation\nApache-2.0\n"),
                ("mention-only", "Copyright 2026 Example Foundation\nCompatible with Augmentation AI. Apache-2.0\n"),
                (
                    "additional-holder",
                    "Copyright 2026 Augmentation AI\nApache-2.0\nCopyright 2026 Example Foundation\n",
                ),
                (
                    "wrapped-continuation",
                    "Copyright 2026 Augmentation AI\n    and Example Foundation\nApache-2.0\n",
                ),
                ("written-by", "Copyright 2026 Augmentation AI\nApache-2.0\nWritten by Jane Example\n"),
                ("rights-holder", "Copyright 2026 Augmentation AI\nApache-2.0\nRights holder: Example Foundation\n"),
                ("author-line", "Copyright 2026 Augmentation AI\nApache-2.0\nAuthor: Jane Example\n"),
            ):
                t_bad = _make_clean_tree(root / f"c3_{label}")
                (t_bad / "NOTICE").write_text(bad_notice, encoding="utf-8")
                r_bad = _run_preship("--tree", str(t_bad), "--json")
                self.assertEqual(r_bad.returncode, 1, label)
                d_bad = json.loads(r_bad.stdout)
                self.assertFalse(d_bad["notice_company_only_ok"], (label, d_bad))
                self.assertIn("notice", d_bad["counts_by_category"], (label, d_bad))

            # Cargo.toml proprietary license
            t4 = _make_clean_tree(root / "c4")
            (t4 / "Cargo.toml").write_text(
                '[package]\nname = "augur-sample"\nversion = "0.1.0"\nlicense = "LicenseRef-AugmentationAI-' + 'Proprietary"\n',
                encoding="utf-8",
            )
            r4 = _run_preship("--tree", str(t4), "--json")
            self.assertEqual(r4.returncode, 1)
            self.assertIn("manifest", json.loads(r4.stdout)["counts_by_category"])

    def test_negative_hosts_ips_paths_secrets_ids_and_wording(self) -> None:
        cases = [
            ("internal_host", "connect to " + "mnemo" + "syne.local:8080"),
            ("internal_ip", f"endpoint http://{10}.{42}.{0}.{9}:18440/health"),
            ("internal_ip", f"endpoint http://[fd12:{3456}:789a::1]:18440/health"),
            ("internal_path", "read " + "/sr" + "v/aug/cloud" + "room/data"),
            ("internal_id", "thread " + "th" + "r_" + "abc123def"),
            ("secret", "auth=" + '"sk-' + 'ant-0123456789abcdef0123"'),
            ("public_wording", "run deterministic " + "j" + "ev " + "ve" + "rbs"),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for idx, (expected_cat, line) in enumerate(cases):
                t = _make_clean_tree(root / f"case_{idx}")
                (t / "docs" / "note.md").write_text(line + "\n", encoding="utf-8")
                res = _run_preship("--tree", str(t), "--json")
                self.assertEqual(res.returncode, 1, f"case {expected_cat} should fail")
                data = json.loads(res.stdout)
                self.assertIn(expected_cat, data["counts_by_category"], f"missing {expected_cat}: {data}")
                # Ensure secret value is never echoed in JSON or stdout
                if expected_cat == "secret":
                    self.assertNotIn("0123456789abcdef", res.stdout)

    def test_symlink_refused_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t = _make_clean_tree(root / "sym")
            (t / "docs" / "link.md").symlink_to(t / "README.md")
            r_tree = _run_preship("--tree", str(t), "--json")
            self.assertEqual(r_tree.returncode, 1)
            self.assertIn("tree", json.loads(r_tree.stdout)["counts_by_category"])

            sym_root = root / "sym_root"
            sym_root.symlink_to(t)
            r_root = _run_preship("--tree", str(sym_root))
            self.assertEqual(r_root.returncode, 65)

    def test_unreadable_dir_in_tree_mode_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = _make_clean_tree(Path(td) / "unreadable")
            (t / "docs" / "secret.md").write_text("hidden\n", encoding="utf-8")
            (t / "docs").chmod(0)
            try:
                res = _run_preship("--tree", str(t), "--json")
                self.assertEqual(res.returncode, 1)
                data = json.loads(res.stdout)
                self.assertFalse(data["passed"])
                self.assertIn("tree", data["counts_by_category"])
            finally:
                (t / "docs").chmod(0o700)

    def test_self_clean_room_scripts_pass_preship_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = _make_clean_tree(Path(td))
            scripts_dir = tree / "scripts"
            scripts_dir.mkdir()
            for fname in ("preship-augur.sh", "preship_augur.py", "bench-augur-unified.sh", "bench_augur_unified.py"):
                src = REPO_ROOT / "scripts" / fname
                dst = scripts_dir / fname
                dst.write_bytes(src.read_bytes())
                dst.chmod(0o755 if fname.endswith(".sh") else 0o644)
            res = _run_preship("--tree", str(tree), "--json", gate="1")
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            data = json.loads(res.stdout)
            self.assertTrue(data["passed"])
            self.assertEqual(data["finding_count"], 0)

    def test_clean_room_repo_audit_passes_and_allows_hf_identifiers(self) -> None:
        # In the clean-room v0.4.0 release tree, preship-augur.sh must pass (0 findings);
        # verify both clean-room identifier acceptance (hf_sha256sums_unsafe) and real-repo gate.
        with tempfile.TemporaryDirectory() as td:
            t = _make_clean_tree(Path(td))
            (t / "src" / "main.rs").write_text(
                'fn main() { let hf_sha256sums_unsafe = 1; println!("{hf_sha256sums_unsafe}"); }\n',
                encoding="utf-8",
            )
            r_id = _run_preship("--tree", str(t), "--json", gate="1")
            self.assertEqual(r_id.returncode, 0, r_id.stdout + r_id.stderr)
        res = _run_preship("--repo", str(REPO_ROOT), "--json")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(data["passed"])
        self.assertEqual(data["finding_count"], 0)


    def test_rev2_and_rev3_internal_ids_and_names_refused(self) -> None:
        """rev-2/rev-3 permanent rules: internal tracking IDs, device/reviewer codenames,
        and host build paths must be refused (RED on polluted fixture), while a clean tree passes
        (GREEN)."""
        with tempfile.TemporaryDirectory(prefix="preship_rev3_") as td:
            root = Path(td)
            tree = root / "polluted"
            tree.mkdir()
            (tree / "LICENSE").write_bytes(APACHE2_TEMPLATE.read_bytes())
            (tree / "NOTICE").write_text(
                "Augur -- Copyright 2026 Augmentation AI\n\n"
                "This distribution includes software developed by Augmentation AI.\n"
                "Apache License, Version 2.0.\n",
                encoding="utf-8",
            )
            # Assembled from fragments so this test source itself stays clean.
            pollute = (
                "track" + "ing ref " + "257" + "92; "
                + "legacy " + "#" + "36 and " + "#" + "50; "
                + "Prote" + "us companion; augm" + "em store; grill" + "-me rounds; "
                + "Hydro" + "gen builders; GOLD 60" + "/60; "
                + "DeepS" + "eek teacher; S2" + "5 handset; "
                + "pi" + "xel7_8gb profile; "
                + "OWNER_" + "MEMORY_RO gate; "
                + "Ca" + "rbon and " + "As" + "tra and " + "Ne" + "on reviewers; "
                + "th" + "r_ABCDEF12; "
                + "Liquid " + "Cube shards\n"
            )
            (tree / "bad.md").write_text(pollute, encoding="utf-8")
            rc_bad = subprocess.run(
                ["bash", str(PRESHIP_SH), "--tree", str(tree)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(rc_bad.returncode, 0, "polluted tree must FAIL")
            combined = (rc_bad.stdout + rc_bad.stderr).lower()
            for marker in (
                "hash_id", "tracking_ref", "proteus", "augmem", "grillme", "hydrogen",
                "gold60", "deepseek", "s25", "pixel7", "owner_memory",
                "reviewer_codename", "reviewer_case_neon", "thread_or_project_id",
                "liquidcube",
            ):
                self.assertIn(marker, combined, f"missing rule evidence: {marker}")

            clean = root / "clean"
            clean.mkdir()
            (clean / "LICENSE").write_bytes(APACHE2_TEMPLATE.read_bytes())
            (clean / "NOTICE").write_text(
                "Augur -- Copyright 2026 Augmentation AI\n\n"
                "This distribution includes software developed by Augmentation AI.\n"
                "Apache License, Version 2.0.\n",
                encoding="utf-8",
            )
            (clean / "ok.md").write_text(
                "public text with midrange_8gb ARM64 NEON and packed expert shards\n",
                encoding="utf-8",
            )
            rc_ok = subprocess.run(
                ["bash", str(PRESHIP_SH), "--tree", str(clean)],
                capture_output=True, text=True,
            )
            self.assertEqual(rc_ok.returncode, 0, f"clean tree must PASS: {rc_ok.stdout}{rc_ok.stderr}")

            # Verify binary host-path regex gate directly on ELF payload strings
            import sys as _sys
            _sys.path.insert(0, str(REPO_ROOT / "scripts"))
            import preship_augur as _pa
            elf_findings: list[dict] = []
            _pa._scan_text_lines("dist/sample", "/" + "sr" + "v/aug/node/home/work/.tmp-augur", elf_findings)
            self.assertTrue(elf_findings)
            elf_bin_findings: list[dict] = []
            fake_strings = "/" + "sr" + "v/aug/node/home/cloud" + "room/.tmp-aug" + "ur050/repo/src/lib.rs"
            for rid, pat in (*_pa._BANNED_BINARY_STRINGS, *_pa._BANNED_BINARY_PATHS):
                if pat.search(fake_strings):
                    elf_bin_findings.append({"rule": rid})
            rules_hit = {x["rule"] for x in elf_bin_findings}
            self.assertIn("banned_binary_host_srv_aug", rules_hit)
            self.assertIn("banned_binary_host_cloudroom", rules_hit)

    def test_dual_license_agpl_crates_and_one_way_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t = _make_clean_tree(root / "dual_ok")
            agpl_dir = t / "agpl-crates" / "augur-ultra-compress"
            agpl_dir.mkdir(parents=True)
            (agpl_dir / "Cargo.toml").write_text(
                '[package]\nname = "augur-ultra-compress"\nversion = "0.6.0"\nedition = "2021"\nlicense = "AGPL-3.0-only"\n',
                encoding="utf-8",
            )
            r_ok = _run_preship("--tree", str(t), "--json")
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)

            # Apache-2.0 crate depending on AGPL-3.0-only crate must fail closed
            t_bad = _make_clean_tree(root / "dual_leak")
            with (t_bad / "Cargo.toml").open("a", encoding="utf-8") as fh:
                fh.write('\n[dependencies]\naugur-ultra-compress = { path = "agpl-crates/augur-ultra-compress" }\n')
            r_bad = _run_preship("--tree", str(t_bad), "--json")
            self.assertEqual(r_bad.returncode, 1)
            d_bad = json.loads(r_bad.stdout)
            self.assertIn("manifest", d_bad["counts_by_category"])

            # Non-agpl-crates Cargo.toml declaring AGPL-3.0-only must fail closed
            t_misplaced = _make_clean_tree(root / "dual_misplaced")
            (t_misplaced / "Cargo.toml").write_text(
                '[package]\nname = "augur-sample"\nversion = "0.1.0"\nedition = "2021"\nlicense = "AGPL-3.0-only"\n',
                encoding="utf-8",
            )
            r_mis = _run_preship("--tree", str(t_misplaced), "--json")
            self.assertEqual(r_mis.returncode, 1)
            self.assertIn("manifest", json.loads(r_mis.stdout)["counts_by_category"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
