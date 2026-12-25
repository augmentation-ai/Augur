#!/usr/bin/env python3
"""Comprehensive Stage 0 deterministic unit, integration, crypto, and Ajv2020 schema tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from stage0.affect import STIMULUS_DELTAS, apply_stimulus, baseline_affect_state, evaluate_affect
from stage0.cpu_floor import evaluate_gate2, run_cpu_lut_microkernel, score_gate2
from stage0.criticality import (
    beggs_plenz_alpha_mle,
    build_cognitive_tick,
    evaluate_criticality_and_antibloat,
    generate_branching_trajectories,
    generate_powerlaw_avalanches,
    multilag_branching_sigma_mle,
    oct7404_telescoping_sigma,
    score_criticality_and_antibloat,
)
from stage0.deterministic_stats import StatsReceiptError, build_gate1_tsvs, exact_mcnemar_two_sided, load_verified_stats_receipt, paired_tsv_metrics
from stage0.minds_eye import _ray_hits_aabb, _solve_occlusion, _solve_path_counterfactual, _solve_stability, build_gate4_tsvs
from stage0.oracle import evaluate_gate1, evaluate_gate3, evaluate_gate4, run_stage0_oracle, score_gate1
from stage0.soul_guard import SoulVerifyRefusal, create_signed_soul_bundle, evaluate_gate5, resign_soul_manifest, verify_soul_bundle

SCHEMA_VALIDATOR = REPO / "stage0" / "schema_validate.mjs"


def validate_with_ajv(schema_name: str, payload: dict, expect_valid: bool = True) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        tf.write(json.dumps(payload))
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            ["node", str(SCHEMA_VALIDATOR), schema_name, str(tmp_path)],
            capture_output=True,
            text=True,
        )
        if expect_valid and res.returncode != 0:
            raise AssertionError(f"Expected {schema_name} valid=true, got rc={res.returncode}: {res.stderr}")
        if not expect_valid and res.returncode == 0:
            raise AssertionError(f"Expected {schema_name} valid=false, got rc=0: {res.stdout}")
    finally:
        tmp_path.unlink(missing_ok=True)


class Stage0OracleTests(unittest.TestCase):
    def test_gate1_paired_learning_and_scripted_tool_binding(self) -> None:
        pos = evaluate_gate1("positive")
        neg = evaluate_gate1("negative")
        self.assertTrue(pos["passed"])
        self.assertEqual(pos["paired_n"], 120)
        self.assertGreater(pos["arm_b_delta"], 0.3)
        self.assertLess(pos["mcnemar_p"], 0.01)
        self.assertGreater(pos["bootstrap_ci_low"], 0.2)
        self.assertEqual(pos["retention_regressions"], 0)
        self.assertEqual(
            pos["stats_receipt_sha256"],
            "6e1226316158431c478215ed95d17f928cf4d62f60a49394e86cebafed09c9d1",
        )

        self.assertFalse(neg["passed"])
        self.assertEqual(neg["arm_b_delta"], 0.0)
        self.assertEqual(neg["mcnemar_p"], 1.0)
        self.assertEqual(
            neg["stats_receipt_sha256"],
            "1e117ff2cd74b18a4153c04d5f6dc488da5f43f525bbbe6495ea8267f1773c0d",
        )

        with self.assertRaises(ValueError):
            build_gate1_tsvs("positive", n_items=99)
        self.assertAlmostEqual(exact_mcnemar_two_sided(4, 0), 0.125)
        a_tsv, b_tsv, _ = build_gate1_tsvs("positive", n_items=100)
        m = paired_tsv_metrics(a_tsv, b_tsv, bootstrap_iters=500)
        self.assertEqual(m["n"], 100)
        self.assertGreater(m["bootstrap_ci_low"], 0.0)
        self.assertFalse(score_gate1(120, 0.25, 0.05, 0.10, 0))
        self.assertFalse(score_gate1(120, 0.25, 0.001, 0.10, 1))

        # P2-4: Scripted-tool receipt verification fails closed on missing ledger or mismatched TSV input hash
        a120, b120, _ = build_gate1_tsvs("positive", n_items=120)
        tampered_a = a120.replace("\t1\tA", "\t0\tA", 1)
        with self.assertRaises(StatsReceiptError):
            load_verified_stats_receipt("gate1_positive", tampered_a, b120)
        with self.assertRaises(StatsReceiptError):
            load_verified_stats_receipt("gate1_positive", a120, b120, receipts_path=REPO / "stage0" / "fixtures" / "missing.json")

    def test_gate2_pure_cpu_floor_and_negative_control(self) -> None:
        pos = evaluate_gate2("positive")
        neg = evaluate_gate2("negative")
        self.assertTrue(pos["passed"])
        self.assertGreaterEqual(pos["tokens_measured"], 1000)
        self.assertGreater(pos["x86_64_rss_mib"], 0.0)
        self.assertLessEqual(pos["x86_64_rss_mib"], 8192.0)
        self.assertGreaterEqual(pos["x86_64_tok_s"], 30.0)
        self.assertGreater(pos["arm64_rss_mib"], 0.0)
        self.assertLessEqual(pos["arm64_rss_mib"], 3072.0)
        self.assertGreaterEqual(pos["arm64_tok_s"], 10.0)

        self.assertFalse(neg["passed"])
        self.assertFalse(score_gate2({
            "tokens_measured": 1200, "x86_64_rss_mib": 512.0, "x86_64_tok_s": 50.0,
            "arm64_rss_mib": 4096.0, "arm64_tok_s": 28.4,
        }))
        with self.assertRaises(ValueError):
            run_cpu_lut_microkernel(tokens_target=999)

    def test_gate3_criticality_sep_vs_oct7404_and_7915(self) -> None:
        sub = generate_branching_trajectories(0.5, n_trials=16, steps=12, seed=47)
        crit = generate_branching_trajectories(0.98, n_trials=16, steps=12, seed=51)
        exp = generate_branching_trajectories(1.6, n_trials=16, steps=12, seed=58)
        b05 = multilag_branching_sigma_mle(sub)
        b10 = multilag_branching_sigma_mle(crit)
        b16 = multilag_branching_sigma_mle(exp)
        self.assertLess(b05, 0.7)
        self.assertTrue(0.85 <= b10 <= 1.15)
        self.assertGreater(b16, 1.3)

        # Prove an earlier regression telescoping estimator fails to separate stationary b=0.5
        stat_b05 = generate_branching_trajectories(0.5, n_trials=16, steps=24, seed=47, drive=2.0, init_active=4.0)
        self.assertGreater(oct7404_telescoping_sigma(stat_b05), 0.7)

        av = generate_powerlaw_avalanches(256, alpha=1.5, seed=7)
        alpha = beggs_plenz_alpha_mle(av)
        self.assertTrue(1.3 <= alpha <= 1.7)
        with self.assertRaises(ValueError):
            beggs_plenz_alpha_mle([1, 2, 3])

        crit_pos = evaluate_criticality_and_antibloat("positive")
        crit_neg = evaluate_criticality_and_antibloat("negative")
        self.assertTrue(crit_pos["passed"])
        self.assertFalse(crit_neg["passed"])
        self.assertFalse(score_criticality_and_antibloat(1.5, 1.0, 0.85, 1.6, 0.05))
        self.assertEqual(crit_neg["idle_writes_per_min"], 94.0)
        validate_with_ajv("cognitive-tick.schema.json", crit_neg["sample_tick"], expect_valid=True)
        validate_with_ajv("cognitive-tick.schema.json", crit_pos["sample_tick"], expect_valid=True)

        bad_tick = build_cognitive_tick("positive")
        bad_tick["idle_writes_per_min"] = -0.1
        validate_with_ajv("cognitive-tick.schema.json", bad_tick, expect_valid=False)

    def test_gate3_affect_7x13_matrix_and_frozen_negative(self) -> None:
        base = baseline_affect_state()
        validate_with_ajv("affective-endocrine.schema.json", base, expect_valid=True)
        for kind, expected in STIMULUS_DELTAS.items():
            nxt = apply_stimulus(base, kind, 0.8, f"test:{kind}")
            validate_with_ajv("affective-endocrine.schema.json", nxt, expect_valid=True)
            for pk, sign in expected["panksepp"].items():
                delta = nxt["panksepp"][pk] - base["panksepp"][pk]
                self.assertTrue((delta > 0) if sign > 0 else (delta < 0), f"{kind} panksepp.{pk}")
            for ek, sign in expected["endocrine"].items():
                delta = nxt["endocrine"][ek] - base["endocrine"][ek]
                self.assertTrue((delta > 0) if sign > 0 else (delta < 0), f"{kind} endocrine.{ek}")

        pos = evaluate_affect("positive")
        neg = evaluate_affect("negative")
        self.assertTrue(pos["passed"])
        self.assertEqual(pos["panksepp_active_count"], 7)
        self.assertEqual(pos["endocrine_active_count"], 6)
        self.assertGreaterEqual(pos["policy_diffs"], 7)

        self.assertFalse(neg["passed"])
        self.assertEqual(neg["endocrine_active_count"], 0)
        self.assertLess(neg["panksepp_active_count"], 7)
        self.assertEqual(neg["policy_diffs"], 0)

        g3_pos = evaluate_gate3("positive")
        g3_neg = evaluate_gate3("negative")
        self.assertTrue(g3_pos["passed"])
        self.assertFalse(g3_neg["passed"])

        # P2-1: Frozen 0-delta affect must produce 0 spurious policy diffs (intercept 0.50 alignment) and fail positive gate
        zero_deltas = {k: {"panksepp": {}, "endocrine": {}} for k in STIMULUS_DELTAS}
        frozen_eval = evaluate_affect("positive", deltas_override=zero_deltas)
        self.assertEqual(frozen_eval["policy_diffs"], 0)
        self.assertFalse(frozen_eval["passed"])
        self.assertEqual(base["policy_modulation"]["abstain_threshold"], 0.50)
        self.assertEqual(base["policy_modulation"]["exploration_drive"], 0.50)
        self.assertEqual(apply_stimulus(base, "baseline", 0.0, "test:zero")["policy_modulation"], base["policy_modulation"])

        # P2-1: Inverted sign in continuity_threat.panksepp.panic must fail canonical matrix verification
        inv_deltas = json.loads(json.dumps(STIMULUS_DELTAS))
        inv_deltas["continuity_threat"]["panksepp"]["panic"] = -0.25
        inv_eval = evaluate_affect("positive", deltas_override=inv_deltas)
        self.assertFalse(inv_eval["passed"])
        self.assertGreaterEqual(inv_eval["cell_failures"], 1)

    def test_gate4_minds_eye_geometry_and_schemas(self) -> None:
        self.assertTrue(_ray_hits_aabb((0.0, 5.0), (10.0, 5.0), (4.0, 4.0), (6.0, 6.0)))
        self.assertFalse(_ray_hits_aabb((0.0, 5.0), (10.0, 5.0), (4.0, 7.5), (6.0, 9.5)))
        # P2-2: genuine solver accuracy 60/60 across all 3 geometric families (no hardcoded modulo bypass)
        for idx in range(60):
            _, ok_occ, _ = _solve_occlusion(idx)
            _, ok_stab, _ = _solve_stability(idx)
            _, ok_path, _ = _solve_path_counterfactual(idx)
            self.assertTrue(ok_occ and ok_stab and ok_path)

        a_pos, b_pos, pos_scenes = build_gate4_tsvs("positive")
        _, _, neg_scenes = build_gate4_tsvs("negative")
        m_pos = paired_tsv_metrics(a_pos, b_pos, k=1, bootstrap_iters=200)
        self.assertEqual(m_pos["lost"], 0)
        self.assertEqual(m_pos["gained"], 30)
        for s in pos_scenes + neg_scenes:
            validate_with_ajv("minds-eye-state.schema.json", s, expect_valid=True)

        g4_pos = evaluate_gate4("positive")
        g4_neg = evaluate_gate4("negative")
        self.assertTrue(g4_pos["passed"])
        self.assertEqual(g4_pos["paired_n"], 60)
        self.assertEqual(g4_pos["spatial_delta"], 0.5)
        self.assertLess(g4_pos["mcnemar_p"], 0.01)
        self.assertEqual(
            g4_pos["stats_receipt_sha256"],
            "ea8e616fe455892e759f9efc3bcbd1e9eca4c29097f11d7bc203150b6ba9d761",
        )
        self.assertFalse(g4_neg["passed"])
        self.assertEqual(g4_neg["spatial_delta"], 0.0)
        self.assertEqual(
            g4_neg["stats_receipt_sha256"],
            "8a6cf356b4438bdfa2dbb374a52a28697437933342d82a97270d960238471cf3",
        )

    def test_gate5_soul_export_crypto_and_hostile_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b = create_signed_soul_bundle(root)
            validate_with_ajv("soul-export.schema.json", b["manifest"], expect_valid=True)
            res = verify_soul_bundle(
                b["bundle_path"],
                b["manifest_path"],
                "node-x86_64",
                b["allowed_host_ids"],
                b["manifest_pub_der_hex"],
                b["owner_pub_der_hex"],
                b["enc_key_hex"],
            )
            self.assertEqual(res["rc"], 0)
            self.assertTrue(res["verified"])

            # Tamper encrypted payload -> rc=65
            tampered_blob = root / "tampered.enc"
            raw = bytearray(b["bundle_path"].read_bytes())
            raw[-1] ^= 0xFF
            tampered_blob.write_bytes(bytes(raw))
            with self.assertRaises(SoulVerifyRefusal) as cm1:
                verify_soul_bundle(
                    tampered_blob,
                    b["manifest_path"],
                    "node-x86_64",
                    b["allowed_host_ids"],
                    b["manifest_pub_der_hex"],
                    b["owner_pub_der_hex"],
                    b["enc_key_hex"],
                )
            self.assertEqual(cm1.exception.exit_code, 65)

            # Symlink manifest -> rc=65
            sym_manifest = root / "sym.manifest.json"
            sym_manifest.symlink_to(b["manifest_path"])
            with self.assertRaises(SoulVerifyRefusal) as cm2:
                verify_soul_bundle(
                    b["bundle_path"],
                    sym_manifest,
                    "node-x86_64",
                    b["allowed_host_ids"],
                    b["manifest_pub_der_hex"],
                    b["owner_pub_der_hex"],
                    b["enc_key_hex"],
                )
            self.assertEqual(cm2.exception.exit_code, 65)

            # Hardlink encrypted blob -> rc=65
            hard_blob = root / "hard.enc"
            os.link(b["bundle_path"], hard_blob)
            with self.assertRaises(SoulVerifyRefusal) as cm3:
                verify_soul_bundle(
                    hard_blob,
                    b["manifest_path"],
                    "node-x86_64",
                    b["allowed_host_ids"],
                    b["manifest_pub_der_hex"],
                    b["owner_pub_der_hex"],
                    b["enc_key_hex"],
                )
            self.assertEqual(cm3.exception.exit_code, 65)
            hard_blob.unlink()

            # P3-4: Symlinked parent directory -> rc=65
            real_sub = root / "real_sub"
            real_sub.mkdir()
            sub_manifest = real_sub / "soul.manifest.json"
            sub_manifest.write_bytes(b["manifest_path"].read_bytes())
            sym_parent = root / "sym_parent"
            sym_parent.symlink_to(real_sub)
            with self.assertRaises(SoulVerifyRefusal) as cm_dir:
                verify_soul_bundle(
                    b["bundle_path"],
                    sym_parent / "soul.manifest.json",
                    "node-x86_64",
                    b["allowed_host_ids"],
                    b["manifest_pub_der_hex"],
                    b["owner_pub_der_hex"],
                    b["enc_key_hex"],
                )
            self.assertEqual(cm_dir.exception.exit_code, 65)

            # P2-3: Malformed JSON structures & unsupported cipher must raise SoulVerifyRefusal rc=65 (never TypeError/AttributeError)
            bad_manifests = [
                "null",
                "[123]",
                json.dumps({**b["manifest"], "approved_hosts": None}),
                json.dumps({**b["manifest"], "approved_hosts": [123]}),
                json.dumps({**b["manifest"], "approved_hosts": []}),
                json.dumps({**b["manifest"], "cipher": "aes-256-gcm"}),
                json.dumps({**b["manifest"], "components": None}),
                json.dumps({**b["manifest"], "owner_approval": "yes"}),
            ]
            for idx, payload_txt in enumerate(bad_manifests):
                bad_p = root / f"malformed_{idx}.json"
                bad_p.write_text(payload_txt, encoding="utf-8")
                with self.assertRaises(SoulVerifyRefusal) as cm_bad:
                    verify_soul_bundle(
                        b["bundle_path"],
                        bad_p,
                        "node-x86_64",
                        b["allowed_host_ids"],
                        b["manifest_pub_der_hex"],
                        b["owner_pub_der_hex"],
                        b["enc_key_hex"],
                    )
                self.assertEqual(cm_bad.exception.exit_code, 65)

            # P2-3: Re-signed manifest with unsupported cipher must fail specifically on cipher check (rc=65)
            m_bad_cipher = json.loads(b["manifest_path"].read_text(encoding="utf-8"))
            m_bad_cipher["cipher"] = "aes-256-gcm"
            m_bad_cipher = resign_soul_manifest(m_bad_cipher, b["manifest_priv_der_hex"])
            p_bc = root / "resigned_bad_cipher.json"
            p_bc.write_text(json.dumps(m_bad_cipher), encoding="utf-8")
            with self.assertRaises(SoulVerifyRefusal) as cm_bc:
                verify_soul_bundle(
                    b["bundle_path"], p_bc, "node-x86_64", b["allowed_host_ids"],
                    b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            self.assertEqual(cm_bc.exception.exit_code, 65)
            self.assertIn("cipher", str(cm_bc.exception))

            # P2-3: Re-signed owner failure modes and AEAD key failure reach exact terminal checks
            m_owner_false = json.loads(b["manifest_path"].read_text(encoding="utf-8"))
            m_owner_false["owner_approval"]["approved"] = False
            m_owner_false["owner_approval"]["owner_approval_sig_hex"] = None
            m_owner_false = resign_soul_manifest(m_owner_false, b["manifest_priv_der_hex"])
            p_of = root / "resigned_owner_false.json"
            p_of.write_text(json.dumps(m_owner_false), encoding="utf-8")
            with self.assertRaises(SoulVerifyRefusal) as cm_of:
                verify_soul_bundle(
                    b["bundle_path"], p_of, "node-x86_64", b["allowed_host_ids"],
                    b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            self.assertIn("owner_not_approved", str(cm_of.exception))

            m_owner_bad = json.loads(b["manifest_path"].read_text(encoding="utf-8"))
            orig = m_owner_bad["owner_approval"]["owner_approval_sig_hex"]
            m_owner_bad["owner_approval"]["owner_approval_sig_hex"] = ("a" if orig[0] != "a" else "b") + orig[1:]
            m_owner_bad = resign_soul_manifest(m_owner_bad, b["manifest_priv_der_hex"])
            p_ob = root / "resigned_owner_bad.json"
            p_ob.write_text(json.dumps(m_owner_bad), encoding="utf-8")
            with self.assertRaises(SoulVerifyRefusal) as cm_ob:
                verify_soul_bundle(
                    b["bundle_path"], p_ob, "node-x86_64", b["allowed_host_ids"],
                    b["manifest_pub_der_hex"], b["owner_pub_der_hex"], b["enc_key_hex"],
                )
            self.assertIn("owner_ed25519_verify_failed", str(cm_ob.exception))

            wrong_key = "1" * 64
            with self.assertRaises(SoulVerifyRefusal) as cm_dec:
                verify_soul_bundle(
                    b["bundle_path"], b["manifest_path"], "node-x86_64", b["allowed_host_ids"],
                    b["manifest_pub_der_hex"], b["owner_pub_der_hex"], wrong_key,
                )
            self.assertIn("aead_decrypt_failed", str(cm_dec.exception))

        self.assertTrue(evaluate_gate5("positive")["passed"])
        g5_neg = evaluate_gate5("negative")
        self.assertFalse(g5_neg["passed"])
        self.assertEqual(g5_neg["probes_refused_rc65"], 5)

    def test_end_to_end_oracle_receipts_and_p3_ajv2020_probes(self) -> None:
        neg_receipt = run_stage0_oracle("negative")
        pos_receipt = run_stage0_oracle("positive")
        self.assertFalse(neg_receipt["overall_pass"])
        self.assertTrue(pos_receipt["overall_pass"])
        self.assertEqual(neg_receipt["receipt_kind"], "oracle_calibration")
        self.assertEqual(pos_receipt["receipt_kind"], "oracle_calibration")
        validate_with_ajv("falsification-receipt.schema.json", neg_receipt, expect_valid=True)
        validate_with_ajv("falsification-receipt.schema.json", pos_receipt, expect_valid=True)

        # Contradictory overall_pass=true while gate1 failed must be rejected
        bad_overall = json.loads(json.dumps(neg_receipt))
        bad_overall["overall_pass"] = True
        validate_with_ajv("falsification-receipt.schema.json", bad_overall, expect_valid=False)

        # Stage 0 claiming stage_gate must be rejected
        bad_kind = json.loads(json.dumps(pos_receipt))
        bad_kind["receipt_kind"] = "stage_gate"
        validate_with_ajv("falsification-receipt.schema.json", bad_kind, expect_valid=False)

        # Run built-in P3 Ajv2020 probe suite (P3-r2-1 and P3-r2-2)
        res = subprocess.run(["node", str(SCHEMA_VALIDATOR)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("AJV_PROBES=4 FAILS=0", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
