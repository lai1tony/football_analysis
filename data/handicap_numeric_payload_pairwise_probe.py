from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_numeric_payload_pairwise_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class PairwiseSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    score_mode: str


def specs() -> list[PairwiseSpec]:
    items: list[PairwiseSpec] = []
    for model_kind in ("logit", "hgb"):
        for train_window in (0,):
            for quota_share in (0.70, 0.72):
                for score_mode in ("prob", "prob_market", "prob_line"):
                    label = train_window if train_window else "all"
                    name = f"numeric_payload_pairwise|{model_kind}|w{label}|q{quota_share:.2f}|{score_mode}"
                    items.append(PairwiseSpec(name, model_kind, train_window, quota_share, score_mode))
    return items


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def payload(row: Mapping[str, Any]) -> dict[str, Any]:
    text = str(base.row_value(row, "feature_payload", "") or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def pnum(data: Mapping[str, Any], path: tuple[str, ...]) -> float:
    value: Any = data
    for part in path:
        if not isinstance(value, Mapping):
            return 0.0
        value = value.get(part, 0.0)
    return base.safe_float(value)


def side_pair(data: Mapping[str, Any], side: str, home_path: tuple[str, ...], away_path: tuple[str, ...]) -> tuple[float, float, float]:
    home = pnum(data, home_path)
    away = pnum(data, away_path)
    side_value = home if side == "home" else away
    opp_value = away if side == "home" else home
    return side_value, opp_value, side_value - opp_value


def add_pair(values: list[float], data: Mapping[str, Any], side: str, home_path: tuple[str, ...], away_path: tuple[str, ...]) -> None:
    values.extend(side_pair(data, side, home_path, away_path))


def candidate_features(row: Mapping[str, Any], side: str) -> list[float]:
    other = other_side(side)
    side_sign = 1.0 if side == "home" else -1.0
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    confidence = base.safe_float(base.row_value(row, "handicap_confidence", 0.0))
    quality = base.safe_float(base.row_value(row, "quality_score", 0.0))
    data = payload(row)
    values = [
        side_sign,
        side_sign * line,
        abs(line),
        side_sign * initial_line,
        abs(initial_line),
        side_sign * (line - initial_line),
        abs(line - initial_line),
        float((side == "home" and line < 0.0) or (side == "away" and line > 0.0)),
        base.cover_prob(row, side),
        base.cover_prob(row, other),
        base.cover_prob(row, side) - base.cover_prob(row, other),
        base.side_ev(row, side),
        base.side_ev(row, other),
        base.side_ev(row, side) - base.side_ev(row, other),
        base.side_odds(row, side),
        base.side_odds(row, other),
        base.side_odds(row, side) - base.side_odds(row, other),
        base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0)),
        base.safe_float(base.row_value(row, f"final_{other}_prob", 0.0)),
        base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"final_{other}_prob", 0.0)),
        base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)),
        base.safe_float(base.row_value(row, f"market_{other}_prob", 0.0)),
        base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"market_{other}_prob", 0.0)),
        confidence,
        quality,
        confidence * quality,
        side_sign * (base.safe_float(base.row_value(row, "home_rating", 0.0)) - base.safe_float(base.row_value(row, "away_rating", 0.0))),
        side_sign * (base.safe_float(base.row_value(row, "recent_home_ppg", 0.0)) - base.safe_float(base.row_value(row, "recent_away_ppg", 0.0))),
        side_sign * (base.safe_float(base.row_value(row, "home_split_ppg", 0.0)) - base.safe_float(base.row_value(row, "away_split_ppg", 0.0))),
        side_sign * (base.safe_float(base.row_value(row, "away_absence_impact", 0.0)) - base.safe_float(base.row_value(row, "home_absence_impact", 0.0))),
        side_sign * (base.safe_float(base.row_value(row, "rest_days_home", 0.0)) - base.safe_float(base.row_value(row, "rest_days_away", 0.0))),
        side_sign * (base.safe_float(base.row_value(row, "schedule_load_away", 0.0)) - base.safe_float(base.row_value(row, "schedule_load_home", 0.0))),
        side_sign * base.safe_float(base.row_value(row, "h2h_edge", 0.0)),
    ]

    for metric in (
        "matches",
        "wins",
        "draws",
        "losses",
        "goals_for",
        "goals_against",
        "win_rate",
        "handicap_rate",
        "over_rate",
        "points_per_game",
        "goal_diff_per_game",
        "goals_for_per_game",
        "goals_against_per_game",
    ):
        add_pair(values, data, side, ("recent_home", metric), ("recent_away", metric))
    for metric in ("wins", "draws", "losses", "gf", "ga", "ppg", "goal_diff_pg"):
        add_pair(values, data, side, ("split", f"home_{metric}"), ("split", f"away_{metric}"))
    for metric in ("rank", "points", "wins", "draws", "losses", "goals_for", "goals_against", "goal_diff", "rating"):
        add_pair(values, data, side, ("strength_home", metric), ("strength_away", metric))
    for metric in ("starters", "absent_count", "doubtful_count", "absence_impact", "availability"):
        add_pair(values, data, side, ("lineup", f"home_{metric}"), ("lineup", f"away_{metric}"))
    add_pair(values, data, side, ("market_value", "home_value_eur_m"), ("market_value", "away_value_eur_m"))
    values.extend(
        [
            side_sign * pnum(data, ("market_value", "gap_eur_m")),
            pnum(data, ("market_value", "ratio")) if side == "home" else (1.0 / pnum(data, ("market_value", "ratio")) if pnum(data, ("market_value", "ratio")) else 0.0),
            side_sign * pnum(data, ("market_value", "log_gap")),
            pnum(data, ("market_value", "coverage")),
            side_sign * pnum(data, ("h2h", "edge")),
            pnum(data, ("h2h", "matches")),
        ]
    )
    # Keep pathological scraped values bounded so tree and linear models see the same scale family.
    return [max(min(value, 1000.0), -1000.0) if math.isfinite(value) else 0.0 for value in values]


def examples(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[tuple[Mapping[str, Any], str, int]]]:
    x_values: list[list[float]] = []
    y_values: list[int] = []
    refs: list[tuple[Mapping[str, Any], str, int]] = []
    for row_index, row in enumerate(rows):
        actual = base.actual_side(row)
        if actual not in {"home", "away", "push"}:
            continue
        for side in SIDES:
            x_values.append(candidate_features(row, side))
            y_values.append(1 if actual == side else 0)
            refs.append((row, side, row_index))
    return np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=int), refs


def build_model(kind: str) -> Any:
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.045,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=0.12,
            random_state=42,
        )
    if kind == "extra":
        return ExtraTreesClassifier(
            n_estimators=100,
            max_depth=7,
            min_samples_leaf=12,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=16,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.20, max_iter=1000, random_state=42))


def fit_model(train_rows: list[Mapping[str, Any]], kind: str) -> Any | None:
    x_train, y_train, _refs = examples(train_rows)
    if len(y_train) < 160 or len(set(int(v) for v in y_train)) < 2:
        return None
    model = build_model(kind)
    model.fit(x_train, y_train)
    return model


def positive_index(model: Any) -> int:
    if hasattr(model, "named_steps"):
        classes = list(model.named_steps["logisticregression"].classes_)
    else:
        classes = list(getattr(model, "classes_", []))
    return classes.index(1) if 1 in classes else len(classes) - 1


def predict_probs(model: Any, x_current: np.ndarray) -> list[float]:
    return [float(value) for value in model.predict_proba(x_current)[:, positive_index(model)]]


def score_candidate(row: Mapping[str, Any], side: str, probability: float, mode: str) -> float:
    if mode == "prob_market":
        features = base.side_features(row, side)
        return probability + 0.08 * max(features["ev"], -0.8) + 0.08 * features["margin"]
    if mode == "prob_line":
        line = abs(base.safe_float(base.row_value(row, "handicap_line", 0.0)))
        favorite = float((side == "home" and base.safe_float(base.row_value(row, "handicap_line", 0.0)) < 0.0) or (side == "away" and base.safe_float(base.row_value(row, "handicap_line", 0.0)) > 0.0))
        return probability + 0.015 * line - 0.015 * favorite
    return probability


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            continue

        x_current, _y_current, refs = examples(issue_rows)
        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                model_rows = train_rows[-spec.train_window :] if spec.train_window else train_rows
                model = fit_model(model_rows, spec.model_kind)
                model_cache[key] = predict_probs(model, x_current) if model is not None else None
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            if probabilities is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue

            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for probability, (row, side, row_index) in zip(probabilities, refs):
                scored.append((score_candidate(row, side, probability, spec.score_mode), -row_index, row, side))
            scored.sort(reverse=True)
            selected: dict[int, str] = {}
            target = math.ceil(len(issue_rows) * spec.quota_share)
            for _score, _neg_index, row, side in scored:
                if id(row) in selected:
                    continue
                selected[id(row)] = side
                if len(selected) >= target:
                    break

            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = base.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "leakage_guards": [
            "Each issue is predicted before its labels enter training.",
            "Candidate features use pre-match row fields and feature_payload numeric dimensions only.",
            "Feedback, result, ROI, final strategy decisions, match_id side maps, and current issue settlement are not used.",
            "Current issue labels are used only for metrics and post-issue training updates.",
        ],
    }


def main() -> int:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_side_stats": report["best_side_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
