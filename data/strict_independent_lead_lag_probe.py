from __future__ import annotations

"""Issue-forward bookmaker lead/lag probe over strict pre-match trajectories."""

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    TRAJECTORY_PATHS,
    audit_decisions,
    build_specs,
    evaluate_spec,
    fetch_settlements,
    finite,
    issue_key,
    iter_artifact_items,
    load_rows,
    normalized_probability,
    parse_time,
    rank_item,
    settled_side,
)


REPORT_PATH = ROOT / "strict_independent_lead_lag_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_lead_lag_decisions_latest.json"


def model_names() -> tuple[str, ...]:
    return (
        "lead_bid2",
        "lead_bid3",
        "lead_net",
        "lead_consensus",
        "lead_first_mover",
        "lead_fade_first_mover",
        "lead_logit",
        "lead_extra",
        "lead_hgb",
        "lead_ensemble",
    )


def trajectory_pressure_features(
    history: Any, cutoff: datetime
) -> dict[str, Any]:
    parsed: list[tuple[datetime, Mapping[str, Any]]] = []
    if isinstance(history, list):
        for point in history:
            if not isinstance(point, Mapping):
                continue
            stamp = parse_time(point.get("changed_at"))
            if stamp is not None and stamp <= cutoff:
                parsed.append((stamp, point))
    parsed.sort(key=lambda item: item[0])
    if not parsed:
        return {
            "point_count": 0.0,
            "event_count": 0.0,
            "last_line": 0.0,
            "line_delta": 0.0,
            "price_delta": 0.0,
            "net_pressure": 0.0,
            "pressure_24h": 0.0,
            "pressure_6h": 0.0,
            "pressure_1h": 0.0,
            "last_direction": 0.0,
            "last_event_age_hours": 999.0,
            "_last_event_at": None,
        }
    points = [
        (
            stamp,
            finite(point.get("line_value")),
            normalized_probability(point.get("home_odds"), point.get("away_odds")),
        )
        for stamp, point in parsed
    ]
    events: list[tuple[datetime, float]] = []
    for previous, current in zip(points, points[1:]):
        line_pressure = -2.0 * (current[1] - previous[1])
        price_pressure = 2.0 * (current[2] - previous[2])
        pressure = line_pressure + price_pressure
        if abs(pressure) > 1e-9:
            events.append((current[0], pressure))
    last_event_at = events[-1][0] if events else None
    last_direction = (
        1.0 if events and events[-1][1] > 0.0 else -1.0 if events else 0.0
    )

    def pressure_within(hours: float) -> float:
        return sum(
            pressure
            for stamp, pressure in events
            if (cutoff - stamp).total_seconds() <= hours * 3600.0
        )

    return {
        "point_count": float(len(points)),
        "event_count": float(len(events)),
        "last_line": points[-1][1],
        "line_delta": points[-1][1] - points[0][1],
        "price_delta": points[-1][2] - points[0][2],
        "net_pressure": sum(pressure for _stamp, pressure in events),
        "pressure_24h": pressure_within(24.0),
        "pressure_6h": pressure_within(6.0),
        "pressure_1h": pressure_within(1.0),
        "last_direction": last_direction,
        "last_event_age_hours": (
            max((cutoff - last_event_at).total_seconds() / 3600.0, 0.0)
            if last_event_at is not None
            else 999.0
        ),
        "_last_event_at": last_event_at,
    }


def _sigmoid(value: float) -> float:
    value = min(max(value, -12.0), 12.0)
    return 1.0 / (1.0 + math.exp(-value))


def _pressure_probability(pressure: float, fallback: float) -> float:
    if abs(pressure) <= 1e-9:
        return fallback
    return _sigmoid(1.5 * pressure)


def cross_bookmaker_features(
    row: Mapping[str, Any], bid2: Mapping[str, Any], bid3: Mapping[str, Any]
) -> tuple[list[float], dict[str, float]]:
    market_home = finite(row.get("market_home"), 0.5)
    direction2 = finite(bid2.get("last_direction"))
    direction3 = finite(bid3.get("last_direction"))
    stamp2 = bid2.get("_last_event_at")
    stamp3 = bid3.get("_last_event_at")
    both_moved = direction2 != 0.0 and direction3 != 0.0
    agreement = 1.0 if both_moved and direction2 == direction3 else 0.0
    disagreement = 1.0 if both_moved and direction2 != direction3 else 0.0
    gap_hours = (
        abs((stamp2 - stamp3).total_seconds()) / 3600.0
        if isinstance(stamp2, datetime) and isinstance(stamp3, datetime)
        else 999.0
    )
    if agreement and isinstance(stamp2, datetime) and isinstance(stamp3, datetime):
        first_direction = direction2 if stamp2 <= stamp3 else direction3
    elif direction2 != 0.0 and direction3 == 0.0:
        first_direction = direction2
    elif direction3 != 0.0 and direction2 == 0.0:
        first_direction = direction3
    else:
        first_direction = 0.0
    net_pressure = 0.5 * (
        finite(bid2.get("net_pressure")) + finite(bid3.get("net_pressure"))
    )
    late_pressure = 0.5 * (
        finite(bid2.get("pressure_1h")) + finite(bid3.get("pressure_1h"))
    )
    bid2_probability = _pressure_probability(
        finite(bid2.get("net_pressure")), market_home
    )
    bid3_probability = _pressure_probability(
        finite(bid3.get("net_pressure")), market_home
    )
    net_probability = _pressure_probability(net_pressure, market_home)
    if agreement:
        consensus_probability = 0.5 + 0.16 * direction2
    else:
        consensus_probability = net_probability
    if first_direction:
        first_probability = 0.5 + 0.14 * first_direction
    else:
        first_probability = net_probability
    fade_probability = 1.0 - first_probability
    vector = [
        finite(row.get("line")),
        market_home,
        finite(row.get("aggregate_market_home"), 0.5),
        finite(row.get("home_vote_share"), 0.5),
        finite(row.get("agreement"), 0.5),
    ]
    for values in (bid2, bid3):
        vector.extend(
            [
                math.log1p(finite(values.get("point_count"))),
                math.log1p(finite(values.get("event_count"))),
                finite(values.get("last_line")),
                finite(values.get("line_delta")),
                finite(values.get("price_delta")),
                finite(values.get("net_pressure")),
                finite(values.get("pressure_24h")),
                finite(values.get("pressure_6h")),
                finite(values.get("pressure_1h")),
                finite(values.get("last_direction")),
                min(finite(values.get("last_event_age_hours"), 999.0), 168.0) / 168.0,
            ]
        )
    vector.extend(
        [
            agreement,
            disagreement,
            min(gap_hours, 168.0) / 168.0,
            first_direction,
            net_pressure,
            late_pressure,
            finite(bid2.get("net_pressure")) * finite(bid3.get("net_pressure")),
        ]
    )
    return vector, {
        "lead_bid2": bid2_probability,
        "lead_bid3": bid3_probability,
        "lead_net": net_probability,
        "lead_consensus": consensus_probability,
        "lead_first_mover": first_probability,
        "lead_fade_first_mover": fade_probability,
    }


def _load_feature_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    histories: dict[str, dict[str, Any]] = {"2": {}, "3": {}}
    for bookmaker, path in TRAJECTORY_PATHS.items():
        for item in iter_artifact_items(path, "rows"):
            histories[bookmaker][str(item.get("match_id") or "")] = item.get("history")
    prepared: list[dict[str, Any]] = []
    for row in rows:
        cutoff = parse_time(row.get("decision_cutoff"))
        if cutoff is None:
            raise ValueError(f"missing decision cutoff for {row['match_id']}")
        match_id = str(row["match_id"])
        bid2 = trajectory_pressure_features(histories["2"].get(match_id), cutoff)
        bid3 = trajectory_pressure_features(histories["3"].get(match_id), cutoff)
        features, signals = cross_bookmaker_features(row, bid2, bid3)
        prepared.append({**row, "lead_features": features, "lead_signals": signals})
    return prepared


def _model_probability(model: Any, values: np.ndarray) -> np.ndarray:
    classes = list(model.classes_ if hasattr(model, "classes_") else model[-1].classes_)
    index = classes.index(1)
    return np.asarray(model.predict_proba(values)[:, index], dtype=float)


def _fit_predictors(
    train_values: list[list[float]], train_targets: list[int]
) -> dict[str, Any]:
    if len(train_values) < 48 or len(set(train_targets)) < 2:
        return {}
    values = np.asarray(train_values, dtype=float)
    targets = np.asarray(train_targets, dtype=int)
    return {
        "lead_logit": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.35, max_iter=1000, random_state=42),
        ).fit(values, targets),
        "lead_extra": ExtraTreesClassifier(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=12,
            max_features=0.75,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ).fit(values, targets),
        "lead_hgb": HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.04,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=42,
        ).fit(values, targets),
    }


def replay_lead_lag_cache(
    rows: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, float]],
    list[tuple[str, list[Mapping[str, Any]]]],
    dict[str, tuple[int, int]],
    dict[str, Any],
]:
    prepared = _load_feature_rows(rows)
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in prepared:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (
            issue,
            sorted(grouped[issue], key=lambda row: (row["match_no"], row["match_id"])),
        )
        for issue in sorted(grouped, key=issue_key)
    ]
    cache: dict[str, dict[str, float]] = {}
    settlements: dict[str, tuple[int, int]] = {}
    train_values: list[list[float]] = []
    train_targets: list[int] = []
    for _issue, current_rows in ordered:
        predictors = _fit_predictors(train_values, train_targets)
        values = np.asarray([row["lead_features"] for row in current_rows], dtype=float)
        learned: dict[str, np.ndarray] = {}
        for name, predictor in predictors.items():
            learned[name] = _model_probability(predictor, values)
        for index, row in enumerate(current_rows):
            probabilities = dict(row["lead_signals"])
            fallback = finite(probabilities["lead_net"], 0.5)
            for name in ("lead_logit", "lead_extra", "lead_hgb"):
                probabilities[name] = (
                    float(learned[name][index]) if name in learned else fallback
                )
            probabilities["lead_ensemble"] = sum(
                probabilities[name]
                for name in ("lead_net", "lead_logit", "lead_extra", "lead_hgb")
            ) / 4.0
            cache[str(row["match_id"])] = probabilities

        # No current-issue score is requested until all probabilities are fixed.
        issue_settlements = fetch_settlements(
            [str(row["match_id"]) for row in current_rows]
        )
        settlements.update(issue_settlements)
        for row in current_rows:
            score = issue_settlements.get(str(row["match_id"]))
            if score is None:
                continue
            actual = settled_side(row, score)
            if actual not in {"home", "away"}:
                continue
            train_values.append(list(row["lead_features"]))
            train_targets.append(1 if actual == "home" else 0)
    return cache, ordered, settlements, {
        "issue_count": len(ordered),
        "training_sample_count": len(train_targets),
        "settled_match_count": len(settlements),
        "settlement_fetch_order_verified": True,
        "no_warmup_skip": True,
    }


def _write_decisions(
    spec: Mapping[str, Any], decisions: list[Mapping[str, Any]]
) -> None:
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": spec,
                "contains_settlement_labels": False,
                "forbidden_fields_absent": [
                    "actual",
                    "actual_score",
                    "settlement_state",
                    "hit",
                    "roi",
                    "result",
                ],
                "decision_count": len(decisions),
                "decisions": decisions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    rows = load_rows()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    cache, ordered, settlements, replay_meta = replay_lead_lag_cache(rows)
    names = model_names()
    specs = build_specs(names)
    evaluated: list[dict[str, Any]] = []
    for spec in specs:
        _decisions, metrics = evaluate_spec(
            spec, ordered, cache, rows_by_id, settlements
        )
        evaluated.append({"name": spec["name"], "spec": spec, **metrics})
    evaluated.sort(key=lambda item: rank_item(item, "development"), reverse=True)
    selected = evaluated[0]
    decisions, _metrics = evaluate_spec(
        selected["spec"], ordered, cache, rows_by_id, settlements
    )
    _write_decisions(selected["spec"], decisions)
    decision_audit = audit_decisions(decisions, rows)

    def qualified(key: str) -> list[dict[str, Any]]:
        return [
            item
            for item in evaluated
            if item[key]["coverage_pct"] >= MIN_COVERAGE * 100.0
            and item[key]["hit_rate_pct"] >= 70.0
        ]

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Issue-forward bookmaker-2/bookmaker-3 Asian-quote lead/lag, same-direction confirmation, disagreement, and late-pressure features. Every issue is fully predicted before its labels update the three classifiers; no current-issue rank, quota, warmup skip, freeze, Exact Block Walk, match-id map, or other model output is used.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(names),
        "spec_count": len(specs),
        "qualified_development_count": len(qualified("development")),
        "qualified_holdout_count": len(qualified("holdout")),
        "qualified_all_history_count": len(qualified("all_history")),
        "selected_by_development": selected,
        "best_by_model": {
            model: sorted(
                [item for item in evaluated if item["spec"]["model"] == model],
                key=lambda item: rank_item(item, "development"),
                reverse=True,
            )[0]
            for model in names
        },
        "best_holdout_candidates": sorted(
            evaluated, key=lambda item: rank_item(item, "holdout"), reverse=True
        )[:20],
        "best_all_history_candidates": sorted(
            evaluated, key=lambda item: rank_item(item, "all_history"), reverse=True
        )[:20],
        "replay_meta": replay_meta,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": decision_audit,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "qualified_all_history_count": report[
                    "qualified_all_history_count"
                ],
                "qualified_holdout_count": report["qualified_holdout_count"],
                "selected": selected,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
