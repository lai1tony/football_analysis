from __future__ import annotations

import math
from typing import Any, Mapping


SETTLEMENT_STATES = ("full_win", "half_win", "push", "half_loss", "full_loss")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def decimal_odds(value: Any) -> float:
    odds = safe_float(value)
    if 0.0 < odds < 1.5:
        return odds + 1.0
    return odds


def split_line(handicap_line: Any) -> tuple[float, ...]:
    line = round(safe_float(handicap_line) * 4.0) / 4.0
    quarter_units = round(line * 4.0)
    if abs(line * 4.0 - quarter_units) > 1e-7:
        return (line,)
    if quarter_units % 2 == 0:
        return (line,)
    lower = math.floor(line * 2.0) / 2.0
    upper = math.ceil(line * 2.0) / 2.0
    return (lower, upper)


def settlement_state(home_goals: int, away_goals: int, handicap_line: Any, side: str) -> str:
    if side not in {"home", "away"}:
        raise ValueError("side must be 'home' or 'away'")
    signs: list[int] = []
    for component in split_line(handicap_line):
        margin = float(home_goals - away_goals) + component
        if side == "away":
            margin = -margin
        signs.append(1 if margin > 1e-9 else -1 if margin < -1e-9 else 0)
    if all(value > 0 for value in signs):
        return "full_win"
    if any(value > 0 for value in signs) and any(value == 0 for value in signs):
        return "half_win"
    if all(value == 0 for value in signs):
        return "push"
    if any(value < 0 for value in signs) and any(value == 0 for value in signs):
        return "half_loss"
    return "full_loss"


def payoff_for_state(state: str, odds: Any) -> float:
    price = decimal_odds(odds)
    if price <= 1.0:
        return 0.0
    return {
        "full_win": price - 1.0,
        "half_win": (price - 1.0) / 2.0,
        "push": 0.0,
        "half_loss": -0.5,
        "full_loss": -1.0,
    }.get(state, 0.0)


def settle_bet(
    home_goals: int,
    away_goals: int,
    handicap_line: Any,
    side: str,
    odds: Any,
) -> tuple[str, float]:
    state = settlement_state(home_goals, away_goals, handicap_line, side)
    return state, payoff_for_state(state, odds)


def _poisson_probability(expected_goals: float, goals: int) -> float:
    return math.exp(-expected_goals) * (expected_goals**goals) / math.factorial(goals)


def settlement_probabilities(
    lambda_home: Any,
    lambda_away: Any,
    handicap_line: Any,
    side: str,
    *,
    max_goals: int = 12,
) -> dict[str, float]:
    home_lambda = max(safe_float(lambda_home), 0.01)
    away_lambda = max(safe_float(lambda_away), 0.01)
    probabilities = {state: 0.0 for state in SETTLEMENT_STATES}
    total = 0.0
    for home_goals in range(max_goals + 1):
        home_prob = _poisson_probability(home_lambda, home_goals)
        for away_goals in range(max_goals + 1):
            probability = home_prob * _poisson_probability(away_lambda, away_goals)
            total += probability
            probabilities[settlement_state(home_goals, away_goals, handicap_line, side)] += probability
    if total <= 0.0:
        return {state: 1.0 if state == "push" else 0.0 for state in SETTLEMENT_STATES}
    return {state: value / total for state, value in probabilities.items()}


def expected_value(probabilities: Mapping[str, Any], odds: Any) -> float:
    return sum(
        max(safe_float(probabilities.get(state)), 0.0) * payoff_for_state(state, odds)
        for state in SETTLEMENT_STATES
    )


def kelly_fraction(probabilities: Mapping[str, Any], odds: Any) -> float:
    outcomes = [
        (max(safe_float(probabilities.get(state)), 0.0), payoff_for_state(state, odds))
        for state in SETTLEMENT_STATES
    ]
    probability_total = sum(probability for probability, _payoff in outcomes)
    if probability_total <= 0.0:
        return 0.0
    outcomes = [(probability / probability_total, payoff) for probability, payoff in outcomes]

    def derivative(fraction: float) -> float:
        return sum(
            probability * payoff / max(1.0 + fraction * payoff, 1e-12)
            for probability, payoff in outcomes
        )

    if derivative(0.0) <= 0.0:
        return 0.0
    low, high = 0.0, 1.0 - 1e-9
    if derivative(high) >= 0.0:
        return high
    for _ in range(80):
        middle = (low + high) / 2.0
        if derivative(middle) > 0.0:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def positive_return_probability(probabilities: Mapping[str, Any]) -> float:
    return max(safe_float(probabilities.get("full_win")), 0.0) + max(
        safe_float(probabilities.get("half_win")), 0.0
    )

