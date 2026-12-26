from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_ISSUE_EXAMPLES = 12
SIDES = ("home", "away")


REPAIR_SPEC = repair.RepairSpec(
    "rolling_repair_score_source",
    350,
    0.65,
    "line_side",
    0.59,
    3.0,
    0,
    0.35,
    0.04,
    "prob",
)


@dataclass(frozen=True)
class DynamicSpec:
    name: str
    model_kind: str
    target_share: float
    low_quota: float
    mid_quota: float
    high_quota: float
    low_delta: float
    high_delta: float
    lookback_issues: int


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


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


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = safe_mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def specs() -> list[DynamicSpec]:
    items: list[DynamicSpec] = []
    quota_sets = (
        (0.50, 0.70, 0.90),
        (0.55, 0.70, 0.85),
        (0.60, 0.70, 0.80),
        (0.40, 0.70, 1.00),
    )
    for model_kind in ("mean", "ridge", "extra"):
        for target_share in (0.68, 0.70):
            for low_quota, mid_quota, high_quota in quota_sets:
                for low_delta in (0.015, 0.030, 0.045):
                    for high_delta in (0.015, 0.030, 0.045):
                        for lookback in (12, 24, 0):
                            label = lookback if lookback else "all"
                            name = (
                                f"dynamic_quota|{model_kind}|target{target_share:.2f}"
                                f"|q{low_quota:.2f}-{mid_quota:.2f}-{high_quota:.2f}"
                                f"|lo{low_delta:.3f}|hi{high_delta:.3f}|lb{label}"
                            )
                            items.append(
                                DynamicSpec(
                                    name,
                                    model_kind,
                                    target_share,
                                    low_quota,
                                    mid_quota,
                                    high_quota,
                                    low_delta,
                                    high_delta,
                                    lookback,
                                )
                            )
    return items


def issue_scored_candidates(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> list[tuple[float, int, Mapping[str, Any], str]]:
    candidates_by_window = repair.base_candidates(train_rows, issue_rows, {REPAIR_SPEC.window})
    base_for_window = candidates_by_window.get(REPAIR_SPEC.window, [])
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row, base_side, side_prob in base_for_window:
        if base_side not in SIDES:
            continue
        side_scores = []
        for side in (base_side, other_side(base_side)):
            score, actions = repair.candidate_score(row, side, side_prob, base_side, history, REPAIR_SPEC)
            side_scores.append((score, actions, side))
        score, actions, side = max(side_scores, key=lambda item: (item[0], item[1]))
        scored.append((score, -row_index, row, side))
    scored.sort(reverse=True)
    return scored


def top_metrics(scored: list[tuple[float, int, Mapping[str, Any], str]], quota: float) -> dict[str, float]:
    target = math.ceil(len(scored) * quota)
    selected = scored[:target]
    hit_count = sum(hit_for(row, side) for _score, _neg_index, row, side in selected)
    return {
        "action_count": float(len(selected)),
        "hit_count": float(hit_count),
        "hit_rate": hit_count / len(selected) if selected else 0.0,
    }


def issue_features(
    issue_rows: list[Mapping[str, Any]],
    scored: list[tuple[float, int, Mapping[str, Any], str]],
) -> dict[str, float]:
    output: dict[str, float] = {"issue_match_count": float(len(issue_rows))}
    series: dict[str, list[float]] = defaultdict(list)
    line_counts: Counter[str] = Counter()
    league_counts: Counter[str] = Counter()
    side_counts: Counter[str] = Counter()
    for score, _neg_index, row, side in scored:
        line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
        initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
        home_cover = base.cover_prob(row, "home")
        away_cover = base.cover_prob(row, "away")
        values = {
            "score": score,
            "line": line,
            "abs_line": abs(line),
            "line_move": line - initial_line,
            "quality": base.safe_float(base.row_value(row, "quality_score", 0.0)),
            "confidence": base.safe_float(base.row_value(row, "handicap_confidence", 0.0)),
            "cover_gap": abs(home_cover - away_cover),
            "ev_gap": abs(base.side_ev(row, "home") - base.side_ev(row, "away")),
            "market_gap": abs(
                base.safe_float(base.row_value(row, "market_home_prob", 0.0))
                - base.safe_float(base.row_value(row, "market_away_prob", 0.0))
            ),
            "final_gap": abs(
                base.safe_float(base.row_value(row, "final_home_prob", 0.0))
                - base.safe_float(base.row_value(row, "final_away_prob", 0.0))
            ),
        }
        for key, value in values.items():
            series[key].append(value)
        line_counts[f"{floor_bucket(line, 0.25, 5.0):.2f}"] += 1
        league_counts[str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"] += 1
        side_counts[side] += 1
    for key, values in series.items():
        output[f"{key}_mean"] = safe_mean(values)
        output[f"{key}_std"] = safe_std(values)
        output[f"{key}_min"] = min(values) if values else 0.0
        output[f"{key}_max"] = max(values) if values else 0.0
    total = max(len(issue_rows), 1)
    for line, count in line_counts.most_common(10):
        output[f"line_share={line}"] = count / total
    for league, count in league_counts.most_common(8):
        output[f"league_share={league}"] = count / total
    output["home_side_share"] = side_counts["home"] / total
    output["away_side_share"] = side_counts["away"] / total
    top70 = scored[: math.ceil(len(scored) * 0.70)]
    output["top70_score_mean"] = safe_mean([score for score, _neg, _row, _side in top70])
    output["top70_score_std"] = safe_std([score for score, _neg, _row, _side in top70])
    return output


def baseline_rate(issue_targets: list[float], lookback: int) -> float:
    values = issue_targets[-lookback:] if lookback else issue_targets
    return safe_mean(values) if values else 0.60


def predict_issue_rate(
    feature_history: list[dict[str, float]],
    target_history: list[float],
    current_features: dict[str, float],
    spec: DynamicSpec,
) -> float:
    baseline = baseline_rate(target_history, spec.lookback_issues)
    if spec.model_kind == "mean" or len(feature_history) < MIN_ISSUE_EXAMPLES:
        return baseline
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform(feature_history)
    y_train = np.asarray(target_history, dtype=float)
    if spec.model_kind == "extra":
        model = ExtraTreesRegressor(
            n_estimators=120,
            max_depth=4,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        )
    else:
        model = Ridge(alpha=2.0)
    model.fit(x_train, y_train)
    return float(model.predict(vectorizer.transform([current_features]))[0])


def desired_quota(predicted_rate: float, baseline: float, spec: DynamicSpec) -> float:
    if predicted_rate >= baseline + spec.high_delta:
        return spec.high_quota
    if predicted_rate <= baseline - spec.low_delta:
        return spec.low_quota
    return spec.mid_quota


def select_count(
    issue_size: int,
    stats: Mapping[str, int],
    quota: float,
    target_share: float,
) -> int:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    desired = math.ceil(issue_size * quota)
    needed_for_running_target = math.ceil((sample_count + issue_size) * target_share) - action_count
    return max(0, min(issue_size, max(desired, needed_for_running_target)))


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    quota_counts: dict[str, Counter[str]] = {spec.name: Counter() for spec in all_specs}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    feature_history: list[dict[str, float]] = []
    target_history: list[float] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            repair.update_history(repair_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        scored = issue_scored_candidates(train_rows, issue_rows, repair_history)
        current_features = issue_features(issue_rows, scored)
        prediction_cache: dict[tuple[str, int], tuple[float, float]] = {}
        predictions: dict[str, tuple[float, float, float]] = {}
        for spec in all_specs:
            cache_key = (spec.model_kind, spec.lookback_issues)
            if cache_key not in prediction_cache:
                baseline = baseline_rate(target_history, spec.lookback_issues)
                predicted_rate = predict_issue_rate(feature_history, target_history, current_features, spec)
                prediction_cache[cache_key] = (predicted_rate, baseline)
            predicted_rate, baseline = prediction_cache[cache_key]
            quota = desired_quota(predicted_rate, baseline, spec)
            predictions[spec.name] = (predicted_rate, baseline, quota)

        for spec in all_specs:
            spec_stats = stats[spec.name]
            predicted_rate, baseline, quota = predictions[spec.name]
            count = select_count(len(issue_rows), spec_stats, quota, spec.target_share)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            quota_counts[spec.name]["pred_high"] += int(predicted_rate > baseline)
            for _score, _neg_index, row, side in scored[:count]:
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit_for(row, side)
            spec_stats["sample_count"] += len(issue_rows)

        target_history.append(float(top_metrics(scored, 0.70)["hit_rate"]))
        feature_history.append(current_features)
        repair.update_history(repair_history, issue_rows)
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
        "issue_training_examples": len(feature_history),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_quota_counts": dict(quota_counts.get(best_name, {})),
        "leakage_guards": [
            "Each issue quota is chosen before that issue labels update the issue-quality model.",
            "Rolling repair candidate scores train only on issues before the scored issue.",
            "Running coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "Current issue labels are used only for metrics and post-issue model updates.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_quota_counts": report["best_quota_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
