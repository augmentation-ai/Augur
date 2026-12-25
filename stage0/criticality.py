"""Gate 3 Criticality & Anti-Bloat Harness (Beggs-Plenz alpha_mle, multi-lag branching_sigma_mle, an earlier regression & an October memory regression)."""
from __future__ import annotations

import math
import random
from typing import Any


def generate_branching_trajectories(
    branching_ratio: float,
    n_trials: int = 16,
    steps: int = 12,
    seed: int = 42,
    drive: float = 1.0,
    init_active: float = 4.0,
) -> list[list[float]]:
    """Generate deterministic Poisson-branching trajectories for calibration."""
    rng = random.Random(seed)
    trajs: list[list[float]] = []
    for _ in range(n_trials):
        a = init_active
        traj = [a]
        for _ in range(steps):
            lam = max(0.0, branching_ratio * a + drive)
            if lam < 30.0:
                lim = math.exp(-lam)
                k, p = 0, 1.0
                while p > lim:
                    k += 1
                    p *= rng.random()
                a = float(k - 1)
            else:
                a = max(1.0, round(rng.gauss(lam, math.sqrt(lam))))
            traj.append(a)
        trajs.append(traj)
    return trajs


def generate_powerlaw_avalanches(n_avalanches: int = 256, alpha: float = 1.5, seed: int = 7) -> list[int]:
    """Generate deterministic power-law avalanche sizes with target exponent alpha."""
    rng = random.Random(seed)
    return [max(1, int(round((1.0 - rng.random()) ** (-1.0 / (alpha - 1.0))))) for _ in range(n_avalanches)]


def beggs_plenz_alpha_mle(avalanche_sizes: list[int], x_min: int = 1) -> float:
    """Clauset-Shalizi-Newman discrete power-law MLE for avalanche sizes."""
    filtered = [s for s in avalanche_sizes if s >= x_min]
    if len(filtered) < 64:
        raise ValueError("Gate 3 requires avalanche window >= 64")
    denom = sum(math.log(s / (x_min - 0.5)) for s in filtered)
    if denom <= 0.0:
        raise ValueError("degenerate avalanche distribution")
    return round(1.0 + len(filtered) / denom, 4)


def multilag_branching_sigma_mle(trajectories: list[list[float]], max_lag: int = 3) -> float:
    """Multi-lag OLS branching estimator A_{t+k} ~ b^k A_t + c_k (immune to an earlier regression telescoping)."""
    ks: list[float] = []
    ys: list[float] = []
    for k in range(1, max_lag + 1):
        xs: list[float] = []
        zs: list[float] = []
        for tr in trajectories:
            for t in range(len(tr) - k):
                xs.append(tr[t])
                zs.append(tr[t + k])
        if len(xs) < 16:
            continue
        mx = sum(xs) / len(xs)
        mz = sum(zs) / len(zs)
        var = sum((x - mx) ** 2 for x in xs)
        if var <= 0.0:
            continue
        slope_k = sum((x - mx) * (z - mz) for x, z in zip(xs, zs)) / var
        if slope_k > 1e-6:
            ks.append(float(k))
            ys.append(math.log(slope_k))
    if not ks:
        return 0.0
    if len(ks) == 1:
        return round(math.exp(ys[0] / ks[0]), 4)
    mx = sum(ks) / len(ks)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in ks)
    if denom <= 0.0:
        return round(math.exp(ys[0] / ks[0]), 4)
    slope = sum((x - mx) * (y - my) for x, y in zip(ks, ys)) / denom
    return round(math.exp(slope), 4)


def oct7404_telescoping_sigma(trajectories: list[list[float]]) -> float:
    """Reproduce broken Oct an earlier regression consecutive-ratio estimator that collapses stationary streams to ~1.0."""
    logs: list[float] = []
    for tr in trajectories:
        if tr[0] > 0 and tr[-1] > 0 and len(tr) > 1:
            # Consecutive mean(log(A_{t+1}/A_t)) telescopes to log(A_T/A_0)/(T-1)
            for t in range(len(tr) - 1):
                if tr[t] > 0 and tr[t + 1] > 0:
                    logs.append(math.log(tr[t + 1] / tr[t]))
    if not logs:
        return 1.0
    return round(math.exp(sum(logs) / len(logs)), 4)


def build_cognitive_tick(
    mode: str = "positive",
    turn_id: str = "stage0-turn-1",
    alpha_mle: float = 1.41,
    branching_sigma_mle: float = 1.02,
) -> dict[str, Any]:
    """Build a schema-valid augur.cognitive-tick/1 record (supports an October memory regression 94.0/min bloat negative control)."""
    idle_writes = 94.0 if mode == "negative" else 0.05
    in_band = 1.3 <= alpha_mle <= 1.7 and 0.85 <= branching_sigma_mle <= 1.15
    return {
        "schema_version": "augur.cognitive-tick/1",
        "turn_id": turn_id,
        "tick_index": 3,
        "max_ticks": 16,
        "prediction_error": 0.12 if mode == "positive" else 0.78,
        "free_energy": 0.08 if mode == "positive" else 0.91,
        "epsilon_settle": 0.1,
        "settled": mode == "positive",
        "cascade": {
            "hops_used": 3,
            "max_hops": 3,
            "hub_degree_cap": 16,
            "nodes_activated": 18 if mode == "positive" else 64,
            "recall_k": 50,
        },
        "criticality": {
            "estimator": "beggs_plenz_mle_multilag",
            "window_size": 256,
            "alpha_mle": alpha_mle,
            "branching_sigma_mle": branching_sigma_mle,
            "in_critical_band": in_band,
        },
        "idle_writes_per_min": idle_writes,
    }


def score_criticality_and_antibloat(
    alpha_mle: float,
    sigma: float,
    b05: float,
    b16: float,
    idle_writes: float,
) -> bool:
    return (
        1.3 <= alpha_mle <= 1.7
        and 0.85 <= sigma <= 1.15
        and b05 < 0.7
        and b16 > 1.3
        and idle_writes <= 0.1
    )


def evaluate_criticality_and_antibloat(mode: str = "positive") -> dict[str, Any]:
    """Run criticality calibration (b=0.5, b=0.98, b=1.6) and an October memory regression anti-bloat check."""
    sub_trajs = generate_branching_trajectories(0.5, n_trials=16, steps=12, seed=47)
    crit_trajs = generate_branching_trajectories(0.98, n_trials=16, steps=12, seed=51)
    exp_trajs = generate_branching_trajectories(1.6, n_trials=16, steps=12, seed=58)
    avalanches = generate_powerlaw_avalanches(256, alpha=1.5, seed=7)

    if mode == "negative":
        # Broken Oct an earlier regression telescoping log-cancellation + Oct an October memory regression 94.0/min idle write bloat
        # Stationary b=0.5 with steady-state init=2.0 telescopes right to ~1.0000
        stat_b05 = generate_branching_trajectories(0.5, n_trials=16, steps=24, seed=47, drive=2.0, init_active=4.0)
        b05 = oct7404_telescoping_sigma(stat_b05)
        sigma = oct7404_telescoping_sigma(crit_trajs)
        capped_b16 = generate_branching_trajectories(1.6, n_trials=16, steps=12, seed=58, drive=0.0, init_active=32.0)
        capped_b16 = [[min(32.0, v) for v in tr] for tr in capped_b16]
        b16 = oct7404_telescoping_sigma(capped_b16)
        alpha_mle = beggs_plenz_alpha_mle([1] * 256, x_min=1)
        idle_writes = 94.0
        tick = build_cognitive_tick(mode="negative", alpha_mle=alpha_mle, branching_sigma_mle=sigma)
    elif mode == "positive":
        b05 = multilag_branching_sigma_mle(sub_trajs)
        sigma = multilag_branching_sigma_mle(crit_trajs)
        b16 = multilag_branching_sigma_mle(exp_trajs)
        alpha_mle = beggs_plenz_alpha_mle(avalanches)
        idle_writes = 0.05
        tick = build_cognitive_tick(mode="positive", alpha_mle=alpha_mle, branching_sigma_mle=sigma)
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    passed = score_criticality_and_antibloat(alpha_mle, sigma, b05, b16, idle_writes)
    return {
        "passed": passed,
        "alpha_mle": alpha_mle,
        "branching_sigma_mle": sigma,
        "calibration_subcritical_b05": b05,
        "calibration_exploding_b16": b16,
        "idle_writes_per_min": idle_writes,
        "sample_tick": tick,
    }
