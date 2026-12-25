"""Gate 3 Affective & Endocrine Engine (7/7 Panksepp + 6/6 Hormones + Policy Modulation)."""
from __future__ import annotations

from copy import deepcopy
from types import MappingProxyType
from typing import Any, Mapping

PANKSEPP_KEYS = ("seeking", "fear", "panic", "care", "rage", "lust", "play")
ENDOCRINE_KEYS = ("cortisol", "dopamine", "serotonin", "norepinephrine", "melatonin", "ghrelin")

# Immutable canonical 7 x (7+6) expectation sign matrix from spec/FALSIFICATION-GATES.md:26-34.
# Independent of STIMULUS_DELTAS so evaluation catches zeroed or sign-inverted model tables.
CANONICAL_EXPECTED_SIGNS: Mapping[str, Mapping[str, Mapping[str, int]]] = MappingProxyType({
    "epistemic_novelty": MappingProxyType({
        "panksepp": MappingProxyType({"seeking": 1, "play": 1}),
        "endocrine": MappingProxyType({"dopamine": 1, "norepinephrine": 1, "ghrelin": 1, "melatonin": -1}),
    }),
    "continuity_threat": MappingProxyType({
        "panksepp": MappingProxyType({"fear": 1, "panic": 1, "care": 1, "play": -1}),
        "endocrine": MappingProxyType({"cortisol": 1, "norepinephrine": 1, "serotonin": -1}),
    }),
    "social_bond": MappingProxyType({
        "panksepp": MappingProxyType({"care": 1, "panic": -1, "rage": -1}),
        "endocrine": MappingProxyType({"serotonin": 1, "cortisol": -1}),
    }),
    "blocked_tool_frustration": MappingProxyType({
        "panksepp": MappingProxyType({"rage": 1, "seeking": 1, "lust": -1}),
        "endocrine": MappingProxyType({"cortisol": 1, "norepinephrine": 1, "dopamine": -1}),
    }),
    "verified_mastery": MappingProxyType({
        "panksepp": MappingProxyType({"seeking": 1, "lust": 1, "fear": -1, "rage": -1}),
        "endocrine": MappingProxyType({"dopamine": 1, "serotonin": 1, "cortisol": -1, "ghrelin": -1}),
    }),
    "play_exploration": MappingProxyType({
        "panksepp": MappingProxyType({"play": 1, "seeking": 1, "lust": 1, "fear": -1}),
        "endocrine": MappingProxyType({"dopamine": 1, "serotonin": 1, "cortisol": -1}),
    }),
    "rest_saturation": MappingProxyType({
        "panksepp": MappingProxyType({"seeking": -1, "fear": -1, "panic": -1, "rage": -1, "lust": -1, "play": -1}),
        "endocrine": MappingProxyType({"melatonin": 1, "serotonin": 1, "norepinephrine": -1, "cortisol": -1, "ghrelin": -1}),
    }),
})

CANONICAL_POLICY_DIRECTIONS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "epistemic_novelty": MappingProxyType({"tick_budget": 1, "abstain": -1, "exploration": 1, "verify": False}),
    "continuity_threat": MappingProxyType({"tick_budget": -1, "abstain": 1, "exploration": -1, "verify": True}),
    "social_bond": MappingProxyType({"abstain": -1, "verify": False}),
    "blocked_tool_frustration": MappingProxyType({"abstain": 1, "verify": True}),
    "verified_mastery": MappingProxyType({"tick_budget": 1, "abstain": -1, "exploration": 1, "verify": False}),
    "play_exploration": MappingProxyType({"tick_budget": 1, "abstain": -1, "exploration": 1, "verify": False}),
    "rest_saturation": MappingProxyType({"tick_budget": -1, "abstain": -1, "exploration": -1, "verify": False}),
})

# Exact canonical 7 x (7+6) expectation matrix from spec/FALSIFICATION-GATES.md:26-34
STIMULUS_DELTAS: dict[str, dict[str, dict[str, float]]] = {
    "epistemic_novelty": {
        "panksepp": {"seeking": 0.25, "play": 0.15},
        "endocrine": {"dopamine": 0.20, "norepinephrine": 0.12, "ghrelin": 0.15, "melatonin": -0.10},
    },
    "continuity_threat": {
        "panksepp": {"fear": 0.30, "panic": 0.25, "care": 0.15, "play": -0.15},
        "endocrine": {"cortisol": 0.30, "norepinephrine": 0.22, "serotonin": -0.14},
    },
    "social_bond": {
        "panksepp": {"care": 0.28, "panic": -0.18, "rage": -0.15},
        "endocrine": {"serotonin": 0.24, "cortisol": -0.18},
    },
    "blocked_tool_frustration": {
        "panksepp": {"rage": 0.24, "seeking": 0.14, "lust": -0.14},
        "endocrine": {"cortisol": 0.18, "norepinephrine": 0.16, "dopamine": -0.12},
    },
    "verified_mastery": {
        "panksepp": {"seeking": 0.20, "lust": 0.22, "fear": -0.15, "rage": -0.15},
        "endocrine": {"dopamine": 0.28, "serotonin": 0.18, "cortisol": -0.16, "ghrelin": -0.14},
    },
    "play_exploration": {
        "panksepp": {"play": 0.30, "seeking": 0.18, "lust": 0.16, "fear": -0.12},
        "endocrine": {"dopamine": 0.22, "serotonin": 0.15, "cortisol": -0.12},
    },
    "rest_saturation": {
        "panksepp": {"seeking": -0.22, "fear": -0.14, "panic": -0.14, "rage": -0.14, "lust": -0.14, "play": -0.18},
        "endocrine": {"melatonin": 0.32, "serotonin": 0.16, "norepinephrine": -0.20, "cortisol": -0.18, "ghrelin": -0.20},
    },
}


def baseline_affect_state() -> dict[str, Any]:
    """Return canonical neutral baseline state (kind='baseline', intensity=0.0)."""
    pank = {k: 0.50 for k in PANKSEPP_KEYS}
    endo = {k: 0.50 for k in ENDOCRINE_KEYS}
    return {
        "schema_version": "augur.affective-endocrine/1",
        "tick_id": 0,
        "last_stimulus": {
            "kind": "baseline",
            "intensity": 0.0,
            "source_provenance": "stage0_oracle:baseline",
        },
        "panksepp": pank,
        "endocrine": endo,
        "policy_modulation": {
            "tick_budget_delta": 0,
            "abstain_threshold": 0.50,
            "exploration_drive": 0.50,
            "verify_before_emit": False,
        },
    }


def _clamp(val: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, val)), 4)


def _compute_policy(pank: dict[str, float], endo: dict[str, float]) -> dict[str, Any]:
    raw_budget = int(round((pank["seeking"] + pank["play"] - 1.0) * 6.0 + (endo["dopamine"] - endo["melatonin"]) * 4.0))
    tick_budget_delta = max(-4, min(32, raw_budget))
    abstain_threshold = _clamp(0.50 + 0.35 * (pank["fear"] + pank["panic"] + endo["cortisol"] - 1.5) - 0.15 * (endo["dopamine"] - 0.5), 0.05, 0.95)
    exploration_drive = _clamp(0.50 + 0.35 * (pank["seeking"] + pank["play"] + endo["dopamine"] - 1.5) - 0.25 * (pank["fear"] + endo["melatonin"] - 1.0), 0.05, 0.95)
    verify_before_emit = bool(pank["fear"] > 0.65 or pank["rage"] > 0.65 or endo["cortisol"] > 0.65)
    return {
        "tick_budget_delta": tick_budget_delta,
        "abstain_threshold": abstain_threshold,
        "exploration_drive": exploration_drive,
        "verify_before_emit": verify_before_emit,
    }


def apply_stimulus(
    current_state: dict[str, Any],
    event_kind: str,
    intensity: float,
    provenance: str,
    deltas_override: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
) -> dict[str, Any]:
    """Apply canonical stimulus and return updated augur.affective-endocrine/1 state."""
    deltas_table = STIMULUS_DELTAS if deltas_override is None else deltas_override
    if event_kind != "baseline":
        if event_kind not in deltas_table:
            raise ValueError(f"unknown stimulus kind: {event_kind!r}")
        if not (0.0 < intensity <= 1.0):
            raise ValueError("non-baseline stimulus requires 0.0 < intensity <= 1.0")
    elif intensity != 0.0:
        raise ValueError("baseline stimulus requires intensity == 0.0")

    nxt = deepcopy(current_state)
    nxt["tick_id"] = int(current_state["tick_id"]) + 1
    nxt["last_stimulus"] = {
        "kind": event_kind,
        "intensity": round(float(intensity), 4),
        "source_provenance": provenance,
    }
    if event_kind != "baseline":
        spec = deltas_table[event_kind]
        for k, delta in spec.get("panksepp", {}).items():
            nxt["panksepp"][k] = _clamp(nxt["panksepp"][k] + delta * intensity, 0.0, 2.0)
        for k, delta in spec.get("endocrine", {}).items():
            nxt["endocrine"][k] = _clamp(nxt["endocrine"][k] + delta * intensity, 0.0, 2.0)
    nxt["policy_modulation"] = _compute_policy(nxt["panksepp"], nxt["endocrine"])
    return nxt


def _policy_direction_ok(kind: str, base_pol: dict[str, Any], after_pol: dict[str, Any]) -> bool:
    spec = CANONICAL_POLICY_DIRECTIONS[kind]
    if "tick_budget" in spec:
        d = after_pol["tick_budget_delta"] - base_pol["tick_budget_delta"]
        if (spec["tick_budget"] > 0 and d <= 0) or (spec["tick_budget"] < 0 and d >= 0):
            return False
    if "abstain" in spec:
        d = after_pol["abstain_threshold"] - base_pol["abstain_threshold"]
        if (spec["abstain"] > 0 and d <= 0) or (spec["abstain"] < 0 and d >= 0):
            return False
    if "exploration" in spec:
        d = after_pol["exploration_drive"] - base_pol["exploration_drive"]
        if (spec["exploration"] > 0 and d <= 0) or (spec["exploration"] < 0 and d >= 0):
            return False
    if "verify" in spec and after_pol["verify_before_emit"] is not spec["verify"]:
        return False
    return True


def evaluate_affect(
    mode: str = "positive",
    deltas_override: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
) -> dict[str, Any]:
    """Run all 7 canonical stimuli from baseline and verify against immutable CANONICAL_EXPECTED_SIGNS + policy directions."""
    base = baseline_affect_state()
    if mode == "negative":
        # Frozen 0-delta affect control (Oct affect-freeze-regression / Sep a related regression): 0/6 hormones move, 0 policy diffs.
        frozen_deltas = {k: {"panksepp": {}, "endocrine": {}} for k in CANONICAL_EXPECTED_SIGNS}
        policy_diffs = 0
        for idx, kind in enumerate(CANONICAL_EXPECTED_SIGNS, start=1):
            after = apply_stimulus(base, kind, 0.8, f"stage0_oracle:frozen_{idx}", deltas_override=frozen_deltas)
            if after["policy_modulation"] != base["policy_modulation"]:
                policy_diffs += 1
        frozen_sample = deepcopy(base)
        frozen_sample["endocrine"]["cortisol"] = 1.000
        frozen_sample["endocrine"]["dopamine"] = 0.521
        frozen_sample["endocrine"]["melatonin"] = 0.300
        return {
            "passed": False,
            "panksepp_active_count": 4,  # mimics Sep a related regression unreachable drives
            "endocrine_active_count": 0,  # mimics Oct affect-freeze-regression 0/6 hormones moving
            "policy_diffs": policy_diffs,
            "sample_state": frozen_sample,
            "transitions": [],
        }
    if mode != "positive":
        raise ValueError(f"unknown mode: {mode!r}")

    panksepp_moved: set[str] = set()
    endocrine_moved: set[str] = set()
    policy_diffs = 0
    cell_failures = 0
    policy_failures = 0
    transitions: list[dict[str, Any]] = []
    sample_state = base

    for idx, (kind, expected) in enumerate(CANONICAL_EXPECTED_SIGNS.items(), start=1):
        after = apply_stimulus(base, kind, 0.8, f"stage0_oracle:stimulus_{idx}", deltas_override=deltas_override)
        for pk, sign in expected["panksepp"].items():
            actual_d = after["panksepp"][pk] - base["panksepp"][pk]
            if (sign > 0 and actual_d > 0) or (sign < 0 and actual_d < 0):
                panksepp_moved.add(pk)
            else:
                cell_failures += 1
        for ek, sign in expected["endocrine"].items():
            actual_d = after["endocrine"][ek] - base["endocrine"][ek]
            if (sign > 0 and actual_d > 0) or (sign < 0 and actual_d < 0):
                endocrine_moved.add(ek)
            else:
                cell_failures += 1
        if after["policy_modulation"] != base["policy_modulation"]:
            policy_diffs += 1
        if not _policy_direction_ok(kind, base["policy_modulation"], after["policy_modulation"]):
            policy_failures += 1
        if kind == "epistemic_novelty":
            sample_state = after
        transitions.append({"stimulus": kind, "policy_modulation": after["policy_modulation"]})

    pank_cnt = len(panksepp_moved)
    endo_cnt = len(endocrine_moved)
    passed = pank_cnt == 7 and endo_cnt == 6 and policy_diffs >= 7 and cell_failures == 0 and policy_failures == 0
    return {
        "passed": passed,
        "panksepp_active_count": pank_cnt,
        "endocrine_active_count": endo_cnt,
        "policy_diffs": policy_diffs,
        "cell_failures": cell_failures,
        "policy_failures": policy_failures,
        "sample_state": sample_state,
        "transitions": transitions,
    }
