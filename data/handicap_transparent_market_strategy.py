from __future__ import annotations

from typing import Any, Mapping


STRATEGY_KEY = "transparent_market_v1|bid2_lower_water|agreement0.60|quotes6"
STRATEGY_NAME = "透明市场逐场规则"
TARGET_BOOKMAKER = "立博"
MIN_QUOTE_COUNT = 6
MIN_AGREEMENT = 0.60
METRICS = {
    "sample_count": 1344,
    "action_count": 1001,
    "action_share_pct": 74.48,
    "hit_count": 584,
    "hit_rate_pct": 58.34,
    "holdout_sample_count": 336,
    "holdout_action_count": 200,
    "holdout_action_share_pct": 59.52,
    "holdout_hit_count": 128,
    "holdout_hit_rate_pct": 64.0,
}


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _lower_water_side(home_odds: float, away_odds: float) -> str:
    return "home" if home_odds <= away_odds else "away"


def _selected_market_probability(home_odds: float, away_odds: float, side: str) -> float:
    home_decimal = home_odds + 1.0 if 0.0 < home_odds < 1.5 else home_odds
    away_decimal = away_odds + 1.0 if 0.0 < away_odds < 1.5 else away_odds
    if home_decimal <= 1.0 or away_decimal <= 1.0:
        return 0.5
    home_weight = 1.0 / home_decimal
    away_weight = 1.0 / away_decimal
    home_probability = home_weight / (home_weight + away_weight)
    return home_probability if side == "home" else 1.0 - home_probability


def select_transparent_market_side(quotes: list[Mapping[str, Any]]) -> dict[str, Any]:
    by_bookmaker: dict[str, dict[str, Any]] = {}
    for quote in quotes:
        bookmaker = str(quote.get("bookmaker", "") or "").strip()
        home_odds = _safe_float(quote.get("handicap_home_odds"))
        away_odds = _safe_float(quote.get("handicap_away_odds"))
        if not bookmaker or home_odds <= 0.0 or away_odds <= 0.0:
            continue
        by_bookmaker[bookmaker] = {
            **dict(quote),
            "bookmaker": bookmaker,
            "handicap_home_odds": home_odds,
            "handicap_away_odds": away_odds,
            "side": _lower_water_side(home_odds, away_odds),
        }

    valid_quotes = list(by_bookmaker.values())
    quote_count = len(valid_quotes)
    home_votes = sum(quote["side"] == "home" for quote in valid_quotes)
    agreement = (
        max(home_votes, quote_count - home_votes) / quote_count
        if quote_count
        else 0.0
    )
    target_quote = by_bookmaker.get(TARGET_BOOKMAKER)
    core_data_ready = quote_count >= MIN_QUOTE_COUNT and target_quote is not None

    if quote_count < MIN_QUOTE_COUNT:
        reason_code = "insufficient_quote_count"
    elif target_quote is None:
        reason_code = "missing_bid2_quote"
    elif agreement < MIN_AGREEMENT:
        reason_code = "insufficient_market_agreement"
    else:
        reason_code = "selected"

    side = str(target_quote.get("side", "") or "") if reason_code == "selected" else ""
    selected_probability = (
        _selected_market_probability(
            _safe_float(target_quote.get("handicap_home_odds")),
            _safe_float(target_quote.get("handicap_away_odds")),
            side,
        )
        if target_quote is not None and side
        else 0.0
    )
    return {
        "side": side,
        "recommendation": "主推" if side else "观望",
        "action_tier": "core" if side else "watch",
        "core_data_ready": core_data_ready,
        "reason_code": reason_code,
        "quote_count": quote_count,
        "agreement": agreement,
        "target_quote": dict(target_quote or {}),
        "selected_probability": selected_probability,
    }


__all__ = [
    "METRICS",
    "MIN_AGREEMENT",
    "MIN_QUOTE_COUNT",
    "STRATEGY_KEY",
    "STRATEGY_NAME",
    "TARGET_BOOKMAKER",
    "select_transparent_market_side",
]
