from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_residual_guard_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ResidualGuardSpec:
    name: str
    quota_share: float
    bucket_mode: str
    prior_hit: float
    prior_weight: float
    min_actions: int
    guard_weight: float
    update_scope: str
    score_mode: str


def floor_bucket(value: float, width: float, offset: float = 0.0) -> float:
    if width <= 0.0:
        return value
    return math.floor((value + offset) / width) * width - offset


def side_sign(side: str) -> float:
    return 1.0 if side == "home" else -1.0


def league_bucket(row: Mapping[str, Any]) -> str:
    league = str(base.row_value(row, "league", "") or "").strip()
    return league[:8] if league else "unknown"


def rel_diff(row: Mapping[str, Any], side: str, home_key: str, away_key: str) -> float:
    diff = base.safe_float(base.row_value(row, home_key, 0.0)) - base.safe_float(base.row_value(row, away_key, 0.0))
    return side_sign(side) * diff


def bucket_key(row: Mapping[str, Any], side: str, side_prob: float, mode: str) -> str:
    features = base.side_features(row, side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    line_rel = side_sign(side) * line
    line_move_rel = side_sign(side) * (line - initial_line)
    line_bucket = floor_bucket(line, 0.25, 5.0)
    line_rel_bucket = floor_bucket(line_rel, 0.25, 5.0)
    ev_bucket = floor_bucket(features["ev"], 0.10, 5.0)
    cover_bucket = floor_bucket(features["cover"], 0.05)
    margin_bucket = floor_bucket(features["margin"], 0.05, 2.0)
    prob_bucket = floor_bucket(side_prob, 0.05)
    confidence_bucket = floor_bucket(features["confidence"], 0.10)
    quality_bucket = floor_bucket(features["quality"], 0.10)
    other = "away" if side == "home" else "home"
    final_diff = floor_bucket(
        base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"final_{other}_prob", 0.0)),
        0.10,
        2.0,
    )
    market_diff = floor_bucket(
        base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0))
        - base.safe_float(base.row_value(row, f"market_{other}_prob", 0.0)),
        0.10,
        2.0,
    )
    if mode == "line_side":
        return f"line={line_bucket:.2f}|side={side}"
    if mode == "line_rel_side":
        return f"line_rel={line_rel_bucket:.2f}|side={side}"
    if mode == "line_ev_side":
        return f"line={line_bucket:.2f}|ev={ev_bucket:.2f}|side={side}"
    if mode == "line_prob_side":
        return f"line={line_bucket:.2f}|prob={prob_bucket:.2f}|side={side}"
    if mode == "league_line_side":
        return f"league={league_bucket(row)}|line={line_bucket:.2f}|side={side}"
    if mode == "quality_line_side":
        return f"quality={quality_bucket:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "quality_line_prob_side":
        return f"quality={quality_bucket:.2f}|line={line_bucket:.2f}|prob={prob_bucket:.2f}|side={side}"
    if mode == "quality_line_ev_side":
        return f"quality={quality_bucket:.2f}|line={line_bucket:.2f}|ev={ev_bucket:.2f}|side={side}"
    if mode == "quality_line_market_side":
        return f"quality={quality_bucket:.2f}|line={line_bucket:.2f}|market={market_diff:.2f}|side={side}"
    if mode == "conf_line_side":
        return f"conf={confidence_bucket:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "conf_quality_line_side":
        return f"conf={confidence_bucket:.2f}|quality={quality_bucket:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "cover_margin_side":
        return f"cover={cover_bucket:.2f}|margin={margin_bucket:.2f}|side={side}"
    if mode == "market_line_side":
        return f"market={market_diff:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "final_line_side":
        return f"final={final_diff:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "market_final_line_side":
        return f"market={market_diff:.2f}|final={final_diff:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "prob_ev_line_side":
        return f"prob={prob_bucket:.2f}|ev={ev_bucket:.2f}|line={line_bucket:.2f}|side={side}"
    if mode == "move_line_side":
        return f"move={floor_bucket(line_move_rel, 0.10, 5.0):.2f}|line={line_bucket:.2f}|side={side}"
    return f"side={side}"


def specs() -> list[ResidualGuardSpec]:
    modes = (
        "line_side",
        "line_rel_side",
        "line_ev_side",
        "line_prob_side",
        "league_line_side",
        "quality_line_side",
        "quality_line_prob_side",
        "quality_line_ev_side",
        "quality_line_market_side",
        "conf_line_side",
        "conf_quality_line_side",
        "cover_margin_side",
        "market_line_side",
        "final_line_side",
        "market_final_line_side",
        "prob_ev_line_side",
        "move_line_side",
    )
    items: list[ResidualGuardSpec] = []
    for quota_share in (0.70, 0.74, 0.78):
        for mode in modes:
            for prior_hit in (0.56, 0.59, 0.62):
                for prior_weight in (18.0, 36.0):
                    for min_actions in (0, 8, 16):
                        for guard_weight in (0.35, 0.70, 1.10):
                            for update_scope in ("selected", "all_candidates"):
                                for score_mode in ("guard", "guard_ev", "guard_cover"):
                                    name = (
                                        f"residual_guard|q{quota_share:.2f}|mode={mode}|p{prior_hit:.2f}"
                                        f"|pw{prior_weight:.0f}|a{min_actions}|gw{guard_weight:.2f}"
                                        f"|scope={update_scope}|{score_mode}"
                                    )
                                    items.append(
                                        ResidualGuardSpec(
                                            name,
                                            quota_share,
                                            mode,
                                            prior_hit,
                                            prior_weight,
                                            min_actions,
                                            guard_weight,
                                            update_scope,
                                            score_mode,
                                        )
                                    )
    return items


def empty_stats() -> dict[str, float | int]:
    return {"sample_count": 0, "action_count": 0, "hit_count": 0, "total_roi": 0.0}


def add_prediction(stats: dict[str, float | int], row: Mapping[str, Any], side: str) -> None:
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + base.hit_for(row, side)
    stats["total_roi"] = float(stats["total_roi"]) + base.roi_for(row, side)


def metric_summary(stats: Mapping[str, Any]) -> dict[str, Any]:
    metrics = base.metrics_from_stats(stats)
    return {
        "sample_count": metrics["sample_count"],
        "action_count": metrics["action_count"],
        "action_share_pct": metrics["action_share_pct"],
        "hit_count": metrics["hit_count"],
        "hit_rate_pct": metrics["hit_rate_pct"],
        "roi_on_stake": metrics["roi_on_stake"],
    }


def fit_numeric(train_rows: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    x, y = base.logistic_training_arrays(train_rows)
    return base.fit_binary_logistic(x, y, l2=0.03)


def base_candidate(row: Mapping[str, Any], model: Mapping[str, Any]) -> tuple[str, float]:
    p_home = base.logistic_predict_home(row, model)
    if p_home >= 0.5:
        return "home", p_home
    return "away", 1.0 - p_home


def adjusted_hit(counts: Mapping[str, int], spec: ResidualGuardSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + spec.prior_hit * spec.prior_weight) / (actions + spec.prior_weight), actions


def guarded_score(
    row: Mapping[str, Any],
    side: str,
    side_prob: float,
    key: str,
    history: Mapping[str, Mapping[str, int]],
    spec: ResidualGuardSpec,
) -> float:
    rate, actions = adjusted_hit(history.get(key, {}), spec)
    guard = 0.0
    if actions >= spec.min_actions:
        support = min(actions / 60.0, 1.0)
        guard = spec.guard_weight * (rate - spec.prior_hit) * support
    score = side_prob + guard
    features = base.side_features(row, side)
    if spec.score_mode == "guard_ev":
        score += max(features["ev"], -0.80) * 0.16 + features["margin"] * 0.14
    elif spec.score_mode == "guard_cover":
        score += (features["cover"] - 0.50) * 0.35 + features["margin"] * 0.14
    return score


def update_history(
    history: dict[str, dict[str, int]],
    candidates: list[tuple[Mapping[str, Any], str, float, str]],
) -> None:
    for row, side, _side_prob, key in candidates:
        if side not in SIDES:
            continue
        counts = history.setdefault(key, {"actions": 0, "hits": 0})
        counts["actions"] += 1
        counts["hits"] += base.hit_for(row, side)


def replay_predictions(include_best_predictions: bool = False) -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    histories = {spec.name: {} for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    predictions_by_name: dict[str, list[dict[str, Any]]] = {spec.name: [] for spec in all_specs} if include_best_predictions else {}

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        model = fit_numeric(train_rows)
        if model is None:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        issue_candidates: list[tuple[Mapping[str, Any], str, float, dict[str, str]]] = []
        for row in issue_rows:
            side, side_prob = base_candidate(row, model)
            keys = {mode: bucket_key(row, side, side_prob, mode) for mode in {spec.bucket_mode for spec in all_specs}}
            issue_candidates.append((row, side, side_prob, keys))

        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str, float, str]] = []
            history = histories[spec.name]
            for row_index, (row, side, side_prob, keys) in enumerate(issue_candidates):
                key = keys[spec.bucket_mode]
                score = guarded_score(row, side, side_prob, key, history, spec)
                scored.append((score, -row_index, row, side, side_prob, key))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.quota_share)
            selected_ids = {id(row) for _score, _neg, row, _side, _side_prob, _key in scored[:target_count]}
            selected_candidates: list[tuple[Mapping[str, Any], str, float, str]] = []
            all_update_candidates: list[tuple[Mapping[str, Any], str, float, str]] = []
            for row, side, side_prob, keys in issue_candidates:
                key = keys[spec.bucket_mode]
                all_update_candidates.append((row, side, side_prob, key))
                selected = id(row) in selected_ids
                selected_side = side if selected else ""
                add_prediction(stats_by_name[spec.name], row, selected_side)
                if selected:
                    selected_candidates.append((row, side, side_prob, key))
                    if include_best_predictions:
                        predictions_by_name[spec.name].append(
                            {
                                **base.prediction_row(row, side, spec.name, "residual_guard"),
                                "bucket_key": key,
                                "side_prob": round(side_prob, 6),
                            }
                        )
            update_history(
                histories[spec.name],
                all_update_candidates if spec.update_scope == "all_candidates" else selected_candidates,
            )
        train_rows.extend(issue_rows)

    ranked = []
    spec_by_name = {spec.name: spec for spec in all_specs}
    for name, stats in stats_by_name.items():
        ranked.append({"name": name, "spec": asdict(spec_by_name[name]), "metrics": metric_summary(stats)})
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    ge70_by_hit = sorted(
        ge70,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            float(item["metrics"]["roi_on_stake"]),
        ),
        reverse=True,
    )
    ranked_by_goal = sorted(ranked, key=lambda item: base.candidate_score(item["metrics"], 0.70, 0.70), reverse=True)
    best_name = str((ge70_by_hit or ranked_by_goal)[0]["name"]) if ranked else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Residual guard overlay for numeric direct quota. Bucket histories are updated only after each issue is scored.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "best_predictions": predictions_by_name.get(best_name, []) if include_best_predictions else [],
        "leakage_guards": [
            "Numeric model trains only on prior issues.",
            "Residual bucket histories are updated only after all rows in the issue are scored.",
            "No match_id side map, final strategy decision, or current-issue result is used for side selection.",
        ],
    }


def main() -> int:
    report = replay_predictions()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_with_action_share_ge_70"] or report["best_by_goal"][0]
    metrics = best["metrics"]
    print(f"wrote {OUTPUT_PATH}")
    print(
        "best_ge70_or_goal",
        metrics["sample_count"],
        metrics["action_count"],
        f"{metrics['action_share_pct']}%",
        metrics["hit_count"],
        f"{metrics['hit_rate_pct']}%",
    )
    print(best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
