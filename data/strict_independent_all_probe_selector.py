from __future__ import annotations

import json
from typing import Any, Mapping

import strict_independent_cross_probe_selector as selector


BASE_FILES = (
    "strict_independent_65pct_decisions_latest.json",
    "strict_independent_all_bookmakers_decisions_latest.json",
    "strict_independent_complete_league_decisions_latest.json",
    "strict_independent_elo_decisions_latest.json",
    "strict_independent_elo_margin_decisions_latest.json",
    "strict_independent_elo_market_decisions_latest.json",
    "strict_independent_espn_lineup_decisions_latest.json",
    "strict_independent_espn_player_decisions_latest.json",
    "strict_independent_espn_player_form_decisions_latest.json",
    "strict_independent_lead_lag_decisions_latest.json",
    "strict_independent_league_position_decisions_latest.json",
    "strict_independent_market_calibration_decisions_latest.json",
    "strict_independent_multibook_decisions_latest.json",
    "strict_independent_multiclass_decisions_latest.json",
    "strict_independent_multimarket_decisions_latest.json",
    "strict_independent_multiquote_model_decisions_latest.json",
    "strict_independent_neighbor_decisions_latest.json",
    "strict_independent_poisson_decisions_latest.json",
    "strict_independent_position_model_decisions_latest.json",
    "strict_independent_position_reliability_decisions_latest.json",
    "strict_independent_quote_consensus_decisions_latest.json",
    "strict_independent_quote_rule_grid_decisions_latest.json",
    "strict_independent_understat_decisions_latest.json",
)

REPORT_PATH = selector.ROOT / "strict_independent_all_probe_selector_latest.json"
DECISION_PATH = selector.ROOT / "strict_independent_all_probe_selector_decisions_latest.json"
_base_candidate_features = selector.candidate_features
_base_confidence = selector.confidence


def confidence(decision: Mapping[str, Any], side: str) -> float:
    if "agreement" in decision:
        return selector.finite(decision.get("agreement"), 0.5)
    return _base_confidence(decision, side)


def candidate_features(
    match: Mapping[str, Any],
    base_names: list[str],
    base_name: str,
    base_rows: list[Mapping[str, Any]],
    decision: Mapping[str, Any],
    issue_index: int,
) -> list[float]:
    values = _base_candidate_features(
        match,
        base_names,
        base_name,
        base_rows,
        decision,
        issue_index,
    )
    for row in base_rows:
        side = selector.model_side(row)
        direction = 1.0 if side == "home" else -1.0 if side == "away" else 0.0
        values.extend(
            (
                direction,
                direction * confidence(row, side) if side else 0.0,
                float(row.get("side") in selector.SIDES),
            )
        )
    return values


def main() -> int:
    selector.BASE_FILES = BASE_FILES
    selector.REPORT_PATH = REPORT_PATH
    selector.DECISION_PATH = DECISION_PATH
    selector.confidence = confidence
    selector.candidate_features = candidate_features
    result = selector.main()

    metadata = {
        "method": (
            "Issue-forward meta-selector over all compatible settlement-free strict "
            "handicap probes, with per-probe direction, confidence, and action-state vectors."
        ),
        "base_files": list(BASE_FILES),
        "feature_extension": "signed direction + signed confidence + original action flag per probe",
    }
    for path in (REPORT_PATH, DECISION_PATH):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload.update(metadata)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
