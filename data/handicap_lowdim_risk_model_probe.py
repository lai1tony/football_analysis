from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_lowdim_risk_model_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_TRAIN_EXAMPLES = 160
SIDES = ("home", "away")
SOURCES = ("guard_base", "fill", "opposite", "guard_flip", "unknown")

RISK_SPEC = risk_fill.RiskFillSpec(
    "guard_risk_fill|p0.56|a5|z0.0|max_lcb|sw0.8|gw0.6|bb0.03|flp0.06|fp0.06|mw0.00",
    0.70,
    0.56,
    12.0,
    5,
    0.0,
    "max_lcb",
    0.8,
    0.6,
    0.03,
    0.06,
    0.06,
    0.0,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    score_mode: str


def specs() -> list[ModelSpec]:
    items: list[ModelSpec] = []
    for model_kind in ("extra_d4", "extra_d6", "hist", "logit"):
        for train_window in (360, 720, 0):
            for quota_share in (0.70, 0.71):
                for score_mode in ("prob", "prob_risk", "prob_margin", "prob_cover"):
                    label = train_window if train_window else "all"
                    name = f"lowdim_risk|{model_kind}|w{label}|q{quota_share:.2f}|{score_mode}"
                    items.append(ModelSpec(name, model_kind, train_window, quota_share, score_mode))
    return items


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


def parse_score(text: Any) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\D+(\d+)", str(text or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def score_margin(row: Mapping[str, Any]) -> float:
    score = parse_score(base.row_value(row, "predicted_score", ""))
    return float(score[0] - score[1]) if score else 0.0


def quant_margin(row: Mapping[str, Any]) -> float:
    text = str(base.row_value(row, "quant_score_candidates", "") or "")
    try:
        values = json.loads(text)
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(values, list):
        return 0.0
    total = 0.0
    margin = 0.0
    for item in values:
        if not isinstance(item, Mapping):
            continue
        score = parse_score(item.get("score", ""))
        probability = base.safe_float(item.get("probability", 0.0))
        if score and probability > 0.0:
            margin += (score[0] - score[1]) * probability
            total += probability
    return margin / total if total > 0.0 else 0.0


def clipped(value: float, limit: float = 8.0) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(min(value, limit), -limit)


def side_value(row: Mapping[str, Any], side: str, home_key: str, away_key: str) -> float:
    return base.safe_float(base.row_value(row, home_key if side == "home" else away_key, 0.0))


def lowdim_features(candidate: Mapping[str, Any], score_gap: float, selected_side: str) -> list[float]:
    row = candidate["row"]
    side = str(candidate["side"])
    other = other_side(side)
    source = str(candidate.get("source", "unknown"))
    risk_score = base.safe_float(candidate.get("risk_score", 0.0))
    risk_actions = base.safe_float(candidate.get("risk_actions", 0.0))
    sign = 1.0 if side == "home" else -1.0
    data = payload(row)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    side_line = line if side == "home" else -line
    side_move = (line - initial_line) if side == "home" else (initial_line - line)
    side_odds = base.side_odds(row, side)
    other_odds = base.side_odds(row, other)
    side_initial_odds = base.side_odds(row, side)
    heat_side = side_value(row, side, "list_heat_win", "list_heat_loss")
    heat_other = side_value(row, other, "list_heat_win", "list_heat_loss")
    heat_draw = base.safe_float(base.row_value(row, "list_heat_draw", 0.0))
    pred_margin = sign * score_margin(row)
    q_margin = sign * quant_margin(row)
    recent_ppg = sign * (
        base.safe_float(base.row_value(row, "recent_home_ppg", 0.0))
        - base.safe_float(base.row_value(row, "recent_away_ppg", 0.0))
    )
    recent_gf = sign * (
        base.safe_float(base.row_value(row, "recent_home_gf_pg", 0.0))
        - base.safe_float(base.row_value(row, "recent_away_gf_pg", 0.0))
    )
    recent_ga_adv = sign * (
        base.safe_float(base.row_value(row, "recent_away_ga_pg", 0.0))
        - base.safe_float(base.row_value(row, "recent_home_ga_pg", 0.0))
    )
    split_ppg = sign * (
        base.safe_float(base.row_value(row, "home_split_ppg", 0.0))
        - base.safe_float(base.row_value(row, "away_split_ppg", 0.0))
    )
    rating_gap = sign * (
        base.safe_float(base.row_value(row, "home_rating", 0.0))
        - base.safe_float(base.row_value(row, "away_rating", 0.0))
    )
    market_gap = sign * pnum(data, ("market_value", "log_gap"))
    xg_gap = sign * (pnum(data, ("xg", "home_xg_per_game")) - pnum(data, ("xg", "away_xg_per_game")))
    xga_gap = sign * (pnum(data, ("xg", "away_xga_per_game")) - pnum(data, ("xg", "home_xga_per_game")))
    lineup_gap = side_value(row, side, "lineup_home_availability", "lineup_away_availability") - side_value(
        row, other, "lineup_home_availability", "lineup_away_availability"
    )
    absence_gap = side_value(row, other, "home_absence_impact", "away_absence_impact") - side_value(
        row, side, "home_absence_impact", "away_absence_impact"
    )
    rest_gap = (
        side_value(row, side, "rest_days_home", "rest_days_away")
        - side_value(row, other, "rest_days_home", "rest_days_away")
    ) / 30.0
    load_gap = side_value(row, other, "schedule_load_home", "schedule_load_away") - side_value(
        row, side, "schedule_load_home", "schedule_load_away"
    )
    source_bits = [1.0 if source == item else 0.0 for item in SOURCES]
    return [
        1.0 if side == "home" else 0.0,
        1.0 if side == selected_side else 0.0,
        risk_score,
        score_gap,
        math.log1p(max(risk_actions, 0.0)),
        side_line,
        abs(line),
        side_move,
        1.0 if ((side == "home" and line < 0.0) or (side == "away" and line > 0.0)) else 0.0,
        base.cover_prob(row, side),
        base.cover_prob(row, side) - base.cover_prob(row, other),
        clipped(base.side_ev(row, side), 2.0),
        clipped(base.side_ev(row, side) - base.side_ev(row, other), 3.0),
        base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"market_{other}_prob", 0.0)),
        base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"final_{other}_prob", 0.0)),
        side_odds - other_odds,
        side_initial_odds - side_odds,
        (heat_side - heat_other) / 50.0,
        (heat_side - heat_draw) / 50.0,
        rating_gap / 400.0,
        recent_ppg,
        recent_gf,
        recent_ga_adv,
        split_ppg,
        sign * base.safe_float(base.row_value(row, "h2h_edge", 0.0)),
        market_gap,
        xg_gap,
        xga_gap,
        lineup_gap,
        absence_gap,
        rest_gap,
        load_gap,
        pred_margin,
        q_margin,
        pred_margin + side_line,
        q_margin + side_line,
        base.safe_float(base.row_value(row, "quality_score", 0.0)),
        base.safe_float(base.row_value(row, "handicap_confidence", 0.0)),
        *source_bits,
    ]


def fit_model(model_kind: str, examples: list[Mapping[str, Any]]) -> tuple[StandardScaler | None, Any] | None:
    if len(examples) < MIN_TRAIN_EXAMPLES:
        return None
    labels = np.asarray([int(example["label"]) for example in examples], dtype=int)
    if len(set(labels.tolist())) < 2:
        return None
    x_train = np.asarray([example["features"] for example in examples], dtype=float)
    if model_kind == "logit":
        scaler = StandardScaler()
        x_fit = scaler.fit_transform(x_train)
        model = LogisticRegression(C=0.15, max_iter=500, solver="liblinear", class_weight="balanced", random_state=42)
    elif model_kind == "hist":
        scaler = None
        x_fit = x_train
        model = HistGradientBoostingClassifier(
            max_iter=70,
            learning_rate=0.045,
            max_leaf_nodes=9,
            min_samples_leaf=16,
            l2_regularization=0.08,
            random_state=42,
        )
    else:
        scaler = None
        x_fit = x_train
        max_depth = 4 if model_kind == "extra_d4" else 6
        model = ExtraTreesClassifier(
            n_estimators=80,
            max_depth=max_depth,
            min_samples_leaf=8,
            max_features=0.70,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    model.fit(x_fit, labels)
    return scaler, model


def predict_probabilities(fitted: tuple[StandardScaler | None, Any], examples: list[Mapping[str, Any]]) -> list[float]:
    scaler, model = fitted
    x_current = np.asarray([example["features"] for example in examples], dtype=float)
    if scaler is not None:
        x_current = scaler.transform(x_current)
    classes = list(getattr(model, "classes_", []))
    positive_index = classes.index(1) if 1 in classes else len(classes) - 1
    return [float(value) for value in model.predict_proba(x_current)[:, positive_index]]


def score_candidate(example: Mapping[str, Any], probability: float, spec: ModelSpec) -> float:
    row = example["row"]
    side = str(example["side"])
    risk_score = base.safe_float(example.get("risk_score", 0.0))
    score_gap = base.safe_float(example.get("score_gap", 0.0))
    if spec.score_mode == "prob_risk":
        return probability + 0.35 * risk_score + 0.08 * score_gap
    if spec.score_mode == "prob_margin":
        return probability + 0.04 * (base.cover_prob(row, side) - base.cover_prob(row, other_side(side))) + 0.04 * score_gap
    if spec.score_mode == "prob_cover":
        return probability + 0.08 * base.cover_prob(row, side) + 0.06 * base.side_ev(row, side)
    return probability


def build_examples(
    issue_rows: list[Mapping[str, Any]],
    pool_candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
) -> list[dict[str, Any]]:
    scored_by_row_side: dict[tuple[int, str], tuple[float, int]] = {}
    selected_by_row = risk_fill.select_with_spec(issue_rows, pool_candidates, side_history, guard_history, RISK_SPEC)
    for candidate in pool_candidates:
        score, actions = risk_fill.candidate_score(candidate, side_history, guard_history, RISK_SPEC)
        scored_by_row_side[(id(candidate["row"]), str(candidate["side"]))] = (score, actions)
    examples: list[dict[str, Any]] = []
    for candidate in pool_candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        other = other_side(side)
        score, actions = scored_by_row_side[(id(row), side)]
        other_score = scored_by_row_side.get((id(row), other), (0.0, 0))[0]
        item = dict(candidate)
        item["risk_score"] = score
        item["risk_actions"] = actions
        score_gap = score - other_score
        examples.append(
            {
                "row": row,
                "row_index": int(candidate["row_index"]),
                "side": side,
                "risk_score": score,
                "score_gap": score_gap,
                "features": lowdim_features(item, score_gap, selected_by_row.get(id(row), "")),
                "label": guard.hit_for(row, side),
            }
        )
    return examples


def select_issue(
    issue_rows: list[Mapping[str, Any]],
    issue_examples: list[Mapping[str, Any]],
    probabilities: list[float],
    spec: ModelSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for example, probability in zip(issue_examples, probabilities):
        scored.append((score_candidate(example, probability, spec), -int(example["row_index"]), example["row"], str(example["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    train_examples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_features,
            strategy_names,
            guard.META_SPEC,
        )
        if strategy_name not in predictions:
            strategy_name = guard.META_SPEC.fallback if guard.META_SPEC.fallback in predictions else strategy_names[0]
        base_selected = predictions[strategy_name]
        guard_candidates = guard.build_guard_candidates(issue_rows, base_selected)
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        issue_examples = build_examples(issue_rows, pool_candidates, side_history, selected_guard_history)

        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                fitted = fit_model(spec.model_kind, examples)
                model_cache[key] = predict_probabilities(fitted, issue_examples) if fitted is not None else None
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            if probabilities is None:
                continue
            selected = select_issue(issue_rows, issue_examples, probabilities, spec)
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)
        train_examples.extend(issue_examples)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ranked = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [
        item
        for item in ranked
        if float(item["metrics"]["action_share_pct"]) >= 70.0
    ]
    ge70 = sorted(
        ge70,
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
        "top_overall": ranked[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "leakage_guards": [
            "Risk-fill inputs and scores are generated strictly from completed prior issue histories.",
            "Low-dimensional model training examples are appended only after each issue is scored.",
            "Features use pre-match dimensions, risk-fill candidate metadata, market/line/form/lineup/score signals only.",
            "Current issue labels are used only for metrics and post-issue training updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as a feature.",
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
                "best_overall": report["top_overall"][0] if report["top_overall"] else {},
                "best_side_stats": report["best_side_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
