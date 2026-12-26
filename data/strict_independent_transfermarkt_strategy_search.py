"""Strict issue-forward search with market, valuation, form, and continuity features."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import strict_independent_elo_strategy_search as elo_search
import strict_independent_market_value_strategy_search as base
from historical_transfermarkt_value_coverage import find_forbidden_field


ROOT = Path(__file__).resolve().parent
FORM_PATH = ROOT / "historical_transfermarkt_form_features_v1.json"
ELO_PATH = ROOT / "historical_elo_ratings_v1.json"
DECISION_PATH = ROOT / "strict_independent_transfermarkt_decisions_latest.json"
REPORT_PATH = ROOT / "strict_independent_transfermarkt_strategy_search_latest.json"
MODEL_NAMES = (
    *base.MODEL_NAMES,
    "form",
    "market_form25",
    "market_form50",
    "market_value_form",
    "elo",
    "market_elo50",
    "market_value_elo",
    "market_form_elo",
    "market_value_form_elo",
)


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def form_probability(
    home: Mapping[str, Any], away: Mapping[str, Any], market_home: float
) -> float:
    if min(int(home.get("match_count") or 0), int(away.get("match_count") or 0)) < 3:
        return float(market_home)
    strength = 0.9 * (_finite(home.get("win_rate")) - _finite(away.get("win_rate")))
    strength += 0.35 * (
        _finite(home.get("margin_avg")) - _finite(away.get("margin_avg"))
    )
    return min(0.95, max(0.05, 1.0 / (1.0 + math.exp(-strength))))


def elo_probability(entry: Mapping[str, Any], market_home: float) -> float:
    home = entry.get("home") or {}
    away = entry.get("away") or {}
    if home.get("rating") is None or away.get("rating") is None:
        return float(market_home)
    difference = _finite(home.get("rating")) - _finite(away.get("rating"))
    return 1.0 / (1.0 + 10.0 ** (-(difference + 100.0) / 400.0))


def form_feature_vector(row: Mapping[str, Any]) -> list[float]:
    output: list[float] = []
    metrics = (
        "win_rate",
        "draw_rate",
        "loss_rate",
        "for_avg",
        "against_avg",
        "margin_avg",
        "own_position_avg",
        "opponent_position_avg",
        "home_share",
        "latest_manager_streak_share",
    )
    for window in (5, 10, 20):
        home = ((row.get("home") or {}).get("form") or {}).get(f"last{window}") or {}
        away = ((row.get("away") or {}).get("form") or {}).get(f"last{window}") or {}
        output.extend(
            [
                min(_finite(home.get("match_count")), window) / window,
                min(_finite(away.get("match_count")), window) / window,
            ]
        )
        for metric_name in metrics:
            home_value = _finite(home.get(metric_name))
            away_value = _finite(away.get(metric_name))
            scale = 30.0 if "position" in metric_name else 4.0 if metric_name.endswith("_avg") else 1.0
            output.extend(
                [
                    max(-2.0, min(2.0, home_value / scale)),
                    max(-2.0, min(2.0, away_value / scale)),
                    max(-2.0, min(2.0, (home_value - away_value) / scale)),
                ]
            )
    home_continuity = (row.get("home") or {}).get("continuity") or {}
    away_continuity = (row.get("away") or {}).get("continuity") or {}
    continuity_scales = {
        "game_count": 5.0,
        "unique_player_count": 30.0,
        "average_players_per_game": 18.0,
        "stable_core_count": 18.0,
        "mean_consecutive_overlap": 1.0,
        "latest_pair_overlap": 1.0,
        "latest_roster_size": 18.0,
    }
    for name, scale in continuity_scales.items():
        home_value = _finite(home_continuity.get(name)) / scale
        away_value = _finite(away_continuity.get(name)) / scale
        output.extend([home_value, away_value, home_value - away_value])
    home_active = (row.get("home") or {}).get("active_value") or {}
    away_active = (row.get("away") or {}).get("active_value") or {}
    home_active_total = _finite(home_active.get("top18_value_eur"))
    away_active_total = _finite(away_active.get("top18_value_eur"))
    output.extend(
        [
            min(_finite(home_active.get("player_count")), 18.0) / 18.0,
            min(_finite(away_active.get("player_count")), 18.0) / 18.0,
            max(-1.0, min(1.0, (_finite(home_active.get("player_count")) - _finite(away_active.get("player_count"))) / 18.0)),
            max(-5.0, min(5.0, math.log((home_active_total + 1.0) / (away_active_total + 1.0)))),
            float(bool(row.get("both_active_value_min1"))),
        ]
    )
    output.extend(
        [
            float(bool(row.get("both_form_min5"))),
            float(bool(row.get("both_continuity_min1"))),
        ]
    )
    return output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows() -> list[dict[str, Any]]:
    rows = base.load_rows()
    form = json.loads(FORM_PATH.read_text(encoding="utf-8"))
    elo = json.loads(ELO_PATH.read_text(encoding="utf-8"))
    if form.get("contains_settlement_labels") is not False:
        raise AssertionError("form artifact is not label-free")
    forbidden = find_forbidden_field(form)
    if forbidden:
        raise AssertionError(f"form artifact contains forbidden field: {forbidden}")
    elo_safety = elo.get("decision_safety") or {}
    if elo_safety.get("target_settlement_fields_used") != []:
        raise AssertionError("Elo artifact uses target settlement fields")
    if elo_safety.get("same_issue_results_used") is not False:
        raise AssertionError("Elo artifact uses same-issue results")
    forbidden = find_forbidden_field(elo)
    if forbidden:
        raise AssertionError(f"Elo artifact contains forbidden field: {forbidden}")
    form_rows = {str(row["match_id"]): row for row in form.get("rows", [])}
    elo_rows = {str(row["match_id"]): row for row in elo.get("entries", [])}
    for row in rows:
        form_row = form_rows.get(str(row["match_id"]))
        elo_row = elo_rows.get(str(row["match_id"]))
        if form_row is None:
            raise ValueError(f"missing form row for match {row['match_id']}")
        if elo_row is None:
            raise ValueError(f"missing Elo row for match {row['match_id']}")
        elo_cutoff = str(elo_row.get("decision_cutoff") or "")
        if not elo_cutoff or elo_cutoff > str(row["decision_cutoff"]):
            raise ValueError(f"Elo cutoff is not safely before match {row['match_id']}")
        row["features"].extend(form_feature_vector(form_row))
        row["features"].extend(elo_search.build_elo_vector(elo_row))
        home_last10 = ((form_row.get("home") or {}).get("form") or {}).get("last10") or {}
        away_last10 = ((form_row.get("away") or {}).get("form") or {}).get("last10") or {}
        row["form_home"] = form_probability(home_last10, away_last10, row["market_home"])
        row["elo_home"] = elo_probability(elo_row, row["market_home"])
        row["form_available"] = bool(form_row.get("both_form_min5"))
        row["continuity_available"] = bool(form_row.get("both_continuity_min1"))
        row["elo_available"] = bool(
            (elo_row.get("home") or {}).get("rating") is not None
            and (elo_row.get("away") or {}).get("rating") is not None
        )
        row["elo_feature_meta"] = {
            "decision_cutoff": str(elo_row.get("decision_cutoff") or ""),
            "rating_date": str(elo_row.get("rating_date") or ""),
            "home_available": (elo_row.get("home") or {}).get("rating") is not None,
            "away_available": (elo_row.get("away") or {}).get("rating") is not None,
            "home_source_kind": str((elo_row.get("home") or {}).get("source_kind") or ""),
            "away_source_kind": str((elo_row.get("away") or {}).get("source_kind") or ""),
            "home_source_available_from": (elo_row.get("home") or {}).get("source_available_from"),
            "away_source_available_from": (elo_row.get("away") or {}).get("source_available_from"),
            "home_source_available_to": (elo_row.get("home") or {}).get("source_available_to"),
            "away_source_available_to": (elo_row.get("away") or {}).get("source_available_to"),
        }
    if len(rows) != 1344 or len({row["match_id"] for row in rows}) != 1344:
        raise AssertionError("expected 1344 unique combined rows")
    return rows


def build_specs() -> list[dict[str, Any]]:
    specs = base.build_specs(MODEL_NAMES)
    for spec in specs:
        spec["name"] = str(spec["name"]).replace("market_value|", "transfermarkt|", 1)
    return specs


def _write_decisions(
    decisions: list[Mapping[str, Any]],
    completed_issue: str,
    thresholds: Mapping[str, Any],
    specs: list[Mapping[str, Any]],
) -> None:
    artifact = {
        "artifact_version": "strict_independent_transfermarkt_decisions_v2",
        "research_only": True,
        "contains_settlement_labels": False,
        "decision_order_rule": "each issue is fully written before that issue settlement is queried",
        "current_issue_rank_or_quota": False,
        "warmup_or_freeze": False,
        "exact_block_walk": False,
        "input_artifact_sha256s": {
            "market": _sha256(base.MARKET_PATH),
            "value": _sha256(base.VALUE_PATH),
            "form": _sha256(FORM_PATH),
            "elo": _sha256(ELO_PATH),
        },
        "completed_issue": completed_issue,
        "declared_specs": specs,
        "latest_issue_thresholds": thresholds,
        "rows": decisions,
    }
    forbidden = find_forbidden_field(artifact)
    if forbidden:
        raise AssertionError(f"decision artifact contains forbidden field: {forbidden}")
    DECISION_PATH.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    rows = load_rows()
    specs = build_specs()

    def checkpoint(issue: str, decisions: list[dict[str, Any]], thresholds: dict[str, Any]) -> None:
        _write_decisions(decisions, issue, thresholds, specs)

    decisions, settlements = base.walk_forward_predict(
        rows, specs, base.fetch_issue_settlements, checkpoint
    )
    last_issue = max((str(row["issue"]) for row in rows), key=base.issue_key)
    _write_decisions(decisions, last_issue, {"issue": last_issue, "complete": True}, specs)
    report = base.build_report(rows, decisions, settlements, specs)
    report["artifact_version"] = "strict_independent_transfermarkt_strategy_search_v2"
    report["input_artifact_sha256s"] = {
        "market": _sha256(base.MARKET_PATH),
        "value": _sha256(base.VALUE_PATH),
        "form": _sha256(FORM_PATH),
        "elo": _sha256(ELO_PATH),
    }
    report["form_feature_coverage"] = {
        "both_form_min5": sum(row["form_available"] for row in rows),
        "both_continuity_min1": sum(row["continuity_available"] for row in rows),
    }
    report["elo_feature_audit"] = elo_search.feature_audit(rows)
    report["decision_artifact_sha256"] = _sha256(DECISION_PATH)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH),
                "decisions": str(DECISION_PATH),
                "candidate_count": report["candidate_count"],
                "qualified_counts": report["qualified_counts"],
                "selected_by_development": report["selected_by_development"],
                "best_full_history_posthoc": report["best_full_history_posthoc"],
                "form_feature_coverage": report["form_feature_coverage"],
                "decision_artifact_sha256": report["decision_artifact_sha256"],
            },
            ensure_ascii=True,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
