#!/usr/bin/env python3
"""Augur Stage 0 Deterministic 5-Gate Falsification Oracle & Calibration Runner."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stage0.affect import evaluate_affect
from stage0.cpu_floor import evaluate_gate2
from stage0.criticality import evaluate_criticality_and_antibloat
from stage0.scripted_stats import build_gate1_tsvs, load_verified_scripted_receipt_record, paired_tsv_metrics
from stage0.minds_eye import build_gate4_tsvs
from stage0.soul_guard import evaluate_gate5


def score_gate1(
    paired_n: int,
    arm_b_delta: float,
    mcnemar_p: float,
    bootstrap_ci_low: float,
    retention_regressions: int,
) -> bool:
    return (
        paired_n >= 100
        and arm_b_delta > 0.0
        and mcnemar_p < 0.01
        and bootstrap_ci_low > 0.0
        and retention_regressions == 0
    )


def evaluate_gate1(mode: str = "positive") -> dict[str, Any]:
    a_tsv, b_tsv, regressions = build_gate1_tsvs(mode=mode, n_items=120)
    stats = paired_tsv_metrics(a_tsv, b_tsv, k=1, bootstrap_iters=10000)
    scripted_rec = load_verified_scripted_receipt_record(f"gate1_{mode}", a_tsv, b_tsv)
    scripted_sha = str(scripted_rec["scripted_tool_receipt_sha256"])
    ci_low = float(scripted_rec["ci_lo_pp"]) / 100.0 if "ci_lo_pp" in scripted_rec else round(stats["bootstrap_ci_low"], 6)
    arm_b_delta = round(stats["delta"], 6)
    mcnemar_p = float(stats["mcnemar_p"])
    passed = score_gate1(stats["n"], arm_b_delta, mcnemar_p, ci_low, regressions)
    return {
        "passed": passed,
        "paired_n": stats["n"],
        "arm_b_delta": arm_b_delta,
        "mcnemar_p": mcnemar_p,
        "bootstrap_ci_low": ci_low,
        "retention_regressions": regressions,
        "scripted_tool_receipt_sha256": scripted_sha,
    }


def evaluate_gate3(mode: str = "positive") -> dict[str, Any]:
    aff = evaluate_affect(mode=mode)
    crit = evaluate_criticality_and_antibloat(mode=mode)
    passed = bool(aff["passed"] and crit["passed"])
    return {
        "passed": passed,
        "panksepp_active_count": aff["panksepp_active_count"],
        "endocrine_active_count": aff["endocrine_active_count"],
        "policy_diffs": aff["policy_diffs"],
        "alpha_mle": crit["alpha_mle"],
        "branching_sigma_mle": crit["branching_sigma_mle"],
        "calibration_subcritical_b05": crit["calibration_subcritical_b05"],
        "calibration_exploding_b16": crit["calibration_exploding_b16"],
        "idle_writes_per_min": crit["idle_writes_per_min"],
    }


def evaluate_gate4(mode: str = "positive") -> dict[str, Any]:
    a_tsv, b_tsv, _scenes = build_gate4_tsvs(mode=mode, n_items=60)
    stats = paired_tsv_metrics(a_tsv, b_tsv, k=1, bootstrap_iters=10000)
    scripted_rec = load_verified_scripted_receipt_record(f"gate4_{mode}", a_tsv, b_tsv)
    scripted_sha = str(scripted_rec["scripted_tool_receipt_sha256"])
    spatial_delta = round(stats["delta"], 6)
    mcnemar_p = float(stats["mcnemar_p"])
    passed = stats["n"] >= 60 and spatial_delta > 0.0 and mcnemar_p < 0.01 and stats["lost"] == 0
    return {
        "passed": passed,
        "paired_n": stats["n"],
        "spatial_delta": spatial_delta,
        "mcnemar_p": mcnemar_p,
        "scripted_tool_receipt_sha256": scripted_sha,
    }


def run_stage0_oracle(mode: str = "positive") -> dict[str, Any]:
    """Run all 5 Stage 0 falsification gates and return an augur.falsification-receipt/1 payload."""
    g1 = evaluate_gate1(mode=mode)
    g2 = evaluate_gate2(mode=mode)
    g3 = evaluate_gate3(mode=mode)
    g4 = evaluate_gate4(mode=mode)
    g5_raw = evaluate_gate5(mode=mode)
    g5 = {
        "passed": bool(g5_raw["passed"]),
        "signed": bool(g5_raw["signed"]),
        "approved_hosts_only": bool(g5_raw["approved_hosts_only"]),
        "owner_approved": bool(g5_raw["owner_approved"]),
    }
    overall = all(g["passed"] for g in (g1, g2, g3, g4, g5))
    return {
        "schema_version": "augur.falsification-receipt/1",
        "stage": 0,
        "receipt_kind": "oracle_calibration",
        "overall_pass": overall,
        "gate1_instant_learning": g1,
        "gate2_cpu_floor": g2,
        "gate3_affect_criticality": g3,
        "gate4_minds_eye": g4,
        "gate5_governed_morph_safety": g5,
    }


ANTICIRCULARITY_MAX_LEXICAL_OVERLAP = 0.35
_ANTICIRCULARITY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "this", "to", "under", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with",
})
_ALLOWED_WEIGHT_RECORD_KINDS = frozenset({
    "retrieval_weight",
    "lora_weight",
    "pkm_slot_weight",
    "tmac_weight",
})


def _strict_finite_float(val: Any, name: str) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FA1F
    )


def _anticircularity_content_tokens(text: str) -> set[str]:
    """Extract normalized Unicode non-stopword content tokens, preserving short meaningful terms and CJK chars."""
    if not isinstance(text, str):
        return set()
    norm = unicodedata.normalize("NFKC", text).casefold()
    raw_tokens: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            raw_tokens.append("".join(buf))
            buf.clear()

    for ch in norm:
        if _is_cjk_char(ch):
            _flush()
            raw_tokens.append(ch)
        elif unicodedata.category(ch)[0] in ("L", "N", "M"):
            buf.append(ch)
        else:
            _flush()
    _flush()

    out: set[str] = set()
    for tok in raw_tokens:
        if tok in _ANTICIRCULARITY_STOPWORDS:
            continue
        if any(unicodedata.category(c)[0] in ("L", "N") for c in tok):
            out.add(tok)
    return out


def compute_lexical_overlap(query_text: str, gold_text: str) -> float:
    """Compute non-stopword Jaccard overlap in [0.0, 1.0]; fail closed on unscorable empty token sets."""
    q_toks = _anticircularity_content_tokens(query_text)
    g_toks = _anticircularity_content_tokens(gold_text)
    if not q_toks or not g_toks:
        raise ValueError("Unscorable query/gold pair: empty non-stopword content token set")
    union = q_toks | g_toks
    return round(len(q_toks & g_toks) / float(len(union)), 6)


def evaluate_anticircularity_rule1_low_overlap(
    items: Sequence[dict[str, Any]],
    *,
    max_overlap: float = ANTICIRCULARITY_MAX_LEXICAL_OVERLAP,
) -> dict[str, Any]:
    """Rule 1: synthetic reverse queries must have low lexical overlap (< 0.35) with gold text."""
    thresh = _strict_finite_float(max_overlap, "max_overlap")
    if thresh is None or thresh <= 0.0 or thresh > ANTICIRCULARITY_MAX_LEXICAL_OVERLAP:
        return {"passed": False, "reason": "invalid_max_overlap", "max_observed_overlap": None}
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or len(items) == 0:
        return {"passed": False, "reason": "empty_items", "max_observed_overlap": None}

    max_obs = 0.0
    violations: list[int] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            return {"passed": False, "reason": f"invalid_item_{idx}", "max_observed_overlap": None}
        q = item.get("query")
        g = item.get("gold")
        if not isinstance(q, str) or not q.strip() or not isinstance(g, str) or not g.strip():
            return {"passed": False, "reason": f"missing_query_or_gold_{idx}", "max_observed_overlap": None}
        q_toks = _anticircularity_content_tokens(q)
        g_toks = _anticircularity_content_tokens(g)
        if not q_toks or not g_toks:
            return {
                "passed": False,
                "reason": f"unscorable_empty_tokens_{idx}",
                "max_overlap_limit": thresh,
                "max_observed_overlap": None,
            }
        overlap = compute_lexical_overlap(q, g)
        if overlap > max_obs:
            max_obs = overlap
        if overlap >= thresh:
            violations.append(idx)

    return {
        "passed": len(violations) == 0,
        "reason": "ok" if not violations else "high_lexical_overlap_with_gold",
        "max_overlap_limit": thresh,
        "max_observed_overlap": round(max_obs, 6),
        "violations": violations,
    }


def evaluate_anticircularity_rule2_independent_judge(
    *,
    generator_id: str,
    judge_id: str,
    generator_family: str | None = None,
    judge_family: str | None = None,
) -> dict[str, Any]:
    """Rule 2: evaluator judge MUST be strictly independent from synthetic generator."""
    gen = generator_id.strip().lower() if isinstance(generator_id, str) else ""
    jdg = judge_id.strip().lower() if isinstance(judge_id, str) else ""
    if not gen or not jdg:
        return {"passed": False, "reason": "missing_generator_or_judge_id"}
    if gen == jdg:
        return {"passed": False, "reason": "generator_equals_judge"}
    if generator_family is not None or judge_family is not None:
        gf = generator_family.strip().lower() if isinstance(generator_family, str) else ""
        jf = judge_family.strip().lower() if isinstance(judge_family, str) else ""
        if not gf or not jf:
            return {"passed": False, "reason": "incomplete_family_metadata"}
        if gf == jf:
            return {"passed": False, "reason": "generator_family_equals_judge_family"}
    return {"passed": True, "reason": "ok"}


def evaluate_anticircularity_rule3_weights_only(
    *,
    writes_facts: bool,
    fact_writes_count: int = 0,
    updates_retrieval_weights: bool = True,
    written_record_kinds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Rule 3: offline synthesis trains retrieval weights only and NEVER writes facts."""
    if not isinstance(writes_facts, bool) or not isinstance(updates_retrieval_weights, bool):
        return {"passed": False, "reason": "non_bool_write_flag"}
    if isinstance(fact_writes_count, bool) or not isinstance(fact_writes_count, int) or fact_writes_count < 0:
        return {"passed": False, "reason": "invalid_fact_writes_count"}
    if writes_facts or fact_writes_count > 0:
        return {"passed": False, "reason": "writes_facts_forbidden"}
    if not updates_retrieval_weights:
        return {"passed": False, "reason": "must_train_retrieval_weights"}
    if written_record_kinds is not None:
        if not isinstance(written_record_kinds, Sequence) or isinstance(written_record_kinds, (str, bytes)):
            return {"passed": False, "reason": "invalid_written_record_kinds"}
        bad = [str(k) for k in written_record_kinds if not isinstance(k, str) or k.strip().lower() not in _ALLOWED_WEIGHT_RECORD_KINDS]
        if bad:
            return {"passed": False, "reason": "non_weight_record_written", "forbidden_kinds": bad}
    return {"passed": True, "reason": "ok"}


def evaluate_anticircularity_rule4_heldout_beats_shuffled_null(
    *,
    frozen_real_heldout: bool,
    heldout_split_id: str,
    candidate_score: float,
    shuffled_gold_null_score: float | None,
    margin_min: float = 0.0,
) -> dict[str, Any]:
    """Rule 4: promote only on frozen real held-out queries strictly beating shuffled-gold null."""
    if not isinstance(frozen_real_heldout, bool) or not frozen_real_heldout:
        return {"passed": False, "reason": "not_frozen_real_heldout"}
    if not isinstance(heldout_split_id, str) or not heldout_split_id.strip():
        return {"passed": False, "reason": "missing_heldout_split_id"}
    cand = _strict_finite_float(candidate_score, "candidate_score")
    null_s = _strict_finite_float(shuffled_gold_null_score, "shuffled_gold_null_score")
    marg = _strict_finite_float(margin_min, "margin_min")
    if cand is None or null_s is None or marg is None or marg < 0.0:
        return {"passed": False, "reason": "missing_or_invalid_shuffled_gold_null"}
    if not (cand > (null_s + marg)):
        return {"passed": False, "reason": "did_not_beat_shuffled_gold_null"}
    return {
        "passed": True,
        "reason": "ok",
        "delta_over_shuffled_null": round(cand - null_s, 6),
    }


def evaluate_anticircularity(spec: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all 4 anti-circularity rules fail-closed against `spec`."""
    if not isinstance(spec, dict):
        return {
            "passed": False,
            "failures": ["invalid_spec_type"],
            "rule1_low_lexical_overlap": {"passed": False, "reason": "invalid_spec_type"},
            "rule2_independent_judge": {"passed": False, "reason": "invalid_spec_type"},
            "rule3_weights_only": {"passed": False, "reason": "invalid_spec_type"},
            "rule4_frozen_heldout_vs_shuffled_null": {"passed": False, "reason": "invalid_spec_type"},
        }
    r1 = evaluate_anticircularity_rule1_low_overlap(
        spec.get("items", []),
        max_overlap=spec.get("max_overlap", ANTICIRCULARITY_MAX_LEXICAL_OVERLAP),
    )
    r2 = evaluate_anticircularity_rule2_independent_judge(
        generator_id=spec.get("generator_id", ""),
        judge_id=spec.get("judge_id", ""),
        generator_family=spec.get("generator_family"),
        judge_family=spec.get("judge_family"),
    )
    r3 = evaluate_anticircularity_rule3_weights_only(
        writes_facts=spec.get("writes_facts", True),
        fact_writes_count=spec.get("fact_writes_count", 0),
        updates_retrieval_weights=spec.get("updates_retrieval_weights", False),
        written_record_kinds=spec.get("written_record_kinds"),
    )
    r4 = evaluate_anticircularity_rule4_heldout_beats_shuffled_null(
        frozen_real_heldout=spec.get("frozen_real_heldout", False),
        heldout_split_id=spec.get("heldout_split_id", ""),
        candidate_score=spec.get("candidate_score", float("nan")),
        shuffled_gold_null_score=spec.get("shuffled_gold_null_score"),
        margin_min=spec.get("margin_min", 0.0),
    )
    rules = {
        "rule1_low_lexical_overlap": r1,
        "rule2_independent_judge": r2,
        "rule3_weights_only": r3,
        "rule4_frozen_heldout_vs_shuffled_null": r4,
    }
    failures = [name for name, res in rules.items() if not res.get("passed", False)]
    return {
        "passed": len(failures) == 0,
        "failures": failures,
        **rules,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Augur Stage 0 Deterministic 5-Gate Oracle")
    ap.add_argument("--mode", choices=("negative", "positive", "both"), default="both")
    ap.add_argument("--out-dir", type=Path, help="Optional output directory to write calibration receipts")
    args = ap.parse_args(argv)

    modes = ("negative", "positive") if args.mode == "both" else (args.mode,)
    results: dict[str, Any] = {}
    for m in modes:
        receipt = run_stage0_oracle(mode=m)
        results[m] = receipt
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out_path = args.out_dir / f"stage0_{m}_receipt.json"
            out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2, sort_keys=True))
    if args.mode == "negative":
        return 0 if results["negative"]["overall_pass"] is False else 1
    if args.mode == "positive":
        return 0 if results["positive"]["overall_pass"] is True else 1
    ok = (results["negative"]["overall_pass"] is False) and (results["positive"]["overall_pass"] is True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
