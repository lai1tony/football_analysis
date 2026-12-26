from __future__ import annotations

import random
from typing import Any, Mapping


BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20260720


def issue_bootstrap_lower_bound(
    issue_returns: Mapping[str, float],
    *,
    confidence: float = 0.90,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> float:
    values = [float(value) for value in issue_returns.values()]
    if not values:
        return 0.0
    rng = random.Random(seed)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(iterations)
    )
    index = max(int((1.0 - confidence) * iterations), 0)
    return means[min(index, len(means) - 1)]


def max_drawdown(issue_returns: Mapping[str, float]) -> float:
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    for issue in sorted(issue_returns):
        equity += float(issue_returns[issue])
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return drawdown


def promotion_flags(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    hit_noninferiority_margin: float = 0.01,
) -> dict[str, bool]:
    coverage_met = (
        float(candidate.get("data_eligibility_rate", 0.0) or 0.0) >= 0.95
        and float(candidate.get("action_share", 0.0) or 0.0) >= 0.70
        and float(candidate.get("rolling_10_min_action_share", 0.0) or 0.0) >= 0.70
    )
    calibration_met = (
        float(candidate.get("brier_score", float("inf")))
        <= float(baseline.get("brier_score", float("inf")))
        and float(candidate.get("log_loss", float("inf")))
        <= float(baseline.get("log_loss", float("inf")))
    )
    hit_noninferiority_met = float(candidate.get("hit_rate", 0.0) or 0.0) >= (
        float(baseline.get("hit_rate", 0.0) or 0.0) - hit_noninferiority_margin
    )
    issue_returns = candidate.get("issue_returns", {})
    roi_lower = issue_bootstrap_lower_bound(issue_returns if isinstance(issue_returns, Mapping) else {})
    roi_met = float(candidate.get("roi_on_stake", 0.0) or 0.0) > 0.0 and roi_lower >= 0.0
    drawdown_met = max_drawdown(issue_returns if isinstance(issue_returns, Mapping) else {}) <= (
        float(baseline.get("max_drawdown", 0.0) or 0.0) * 1.10
    )
    promotion_met = all(
        (coverage_met, calibration_met, hit_noninferiority_met, roi_met, drawdown_met)
    )
    return {
        "coverage_met": coverage_met,
        "calibration_met": calibration_met,
        "hit_noninferiority_met": hit_noninferiority_met,
        "roi_met": roi_met,
        "drawdown_met": drawdown_met,
        "promotion_met": promotion_met,
    }
