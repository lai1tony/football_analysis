from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_side_bayes_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


FEATURE_SETS = {
    "core": ("side", "line_rel", "cover", "margin", "ev", "confidence", "quality"),
    "market": (
        "side",
        "line_rel",
        "line_move_rel",
        "cover",
        "margin",
        "ev",
        "odds",
        "confidence",
        "quality",
        "final_diff_rel",
        "market_diff_rel",
    ),
    "form": (
        "side",
        "line_rel",
        "line_move_rel",
        "cover",
        "margin",
        "ev",
        "odds",
        "confidence",
        "quality",
        "final_diff_rel",
        "market_diff_rel",
        "rating_diff_rel",
        "recent_diff_rel",
        "split_diff_rel",
        "absence_diff_rel",
        "rest_diff_rel",
        "schedule_diff_rel",
        "h2h_rel",
    ),
    "league_form": (
        "side",
        "league_side",
        "league_line_rel",
        "league_ev",
        "league_margin",
        "line_rel",
        "line_move_rel",
        "cover",
        "margin",
        "ev",
        "odds",
        "confidence",
        "quality",
        "final_diff_rel",
        "market_diff_rel",
        "rating_diff_rel",
        "recent_diff_rel",
        "split_diff_rel",
        "absence_diff_rel",
        "rest_diff_rel",
        "schedule_diff_rel",
        "h2h_rel",
    ),
}


@dataclass(frozen=True)
class BayesQuotaSpec:
    name: str
    feature_set: str
    share: float
    prior: float
    prior_weight: float
    min_feature_actions: int
    evidence_weight: float
    score_mode: str


def floor_bucket(value: float, width: float, offset: float = 0.0) -> float:
    if width <= 0.0:
        return value
    return math.floor((value + offset) / width) * width - offset


def clip_prob(value: float) -> float:
    return max(0.03, min(0.97, value))


def logit(value: float) -> float:
    value = clip_prob(value)
    return math.log(value / (1.0 - value))


def league_bucket(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "league", "") or "").strip()
    return value[:8] if value else "unknown"


def side_sign(side: str) -> float:
    return 1.0 if side == "home" else -1.0


def rel_pair(row: Mapping[str, Any], home_key: str, away_key: str, side: str) -> float:
    diff = base.safe_float(base.row_value(row, home_key, 0.0)) - base.safe_float(base.row_value(row, away_key, 0.0))
    return side_sign(side) * diff


def feature_buckets(row: Mapping[str, Any], side: str) -> dict[str, str]:
    cache_key = f"_side_bayes_buckets_{side}"
    if isinstance(row, dict) and isinstance(row.get(cache_key), dict):
        return row[cache_key]
    other = "away" if side == "home" else "home"
    features = base.side_features(row, side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    line_rel = side_sign(side) * line
    line_move_rel = side_sign(side) * (line - initial_line)
    margin = features["margin"]
    ev = features["ev"]
    league = league_bucket(row)
    final_diff_rel = base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"final_{other}_prob", 0.0)
    )
    market_diff_rel = base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )
    output = {
        "side": f"side={side}",
        "league_side": f"league={league}|side={side}",
        "league_line_rel": f"league={league}|line_rel={floor_bucket(line_rel, 0.25, 5.0):.2f}|side={side}",
        "league_ev": f"league={league}|ev={floor_bucket(ev, 0.20, 5.0):.2f}|side={side}",
        "league_margin": f"league={league}|margin={floor_bucket(margin, 0.10, 2.0):.2f}|side={side}",
        "line_rel": f"line_rel={floor_bucket(line_rel, 0.25, 5.0):.2f}|side={side}",
        "line_move_rel": f"line_move_rel={floor_bucket(line_move_rel, 0.10, 5.0):.2f}|side={side}",
        "cover": f"cover={floor_bucket(features['cover'], 0.05):.2f}|side={side}",
        "margin": f"margin={floor_bucket(margin, 0.05, 2.0):.2f}|side={side}",
        "ev": f"ev={floor_bucket(ev, 0.10, 5.0):.2f}|side={side}",
        "odds": f"odds={floor_bucket(features['odds'], 0.20):.2f}|side={side}",
        "confidence": f"confidence={floor_bucket(features['confidence'], 0.10):.2f}",
        "quality": f"quality={floor_bucket(features['quality'], 0.10):.2f}",
        "final_diff_rel": f"final_diff_rel={floor_bucket(final_diff_rel, 0.10, 2.0):.2f}|side={side}",
        "market_diff_rel": f"market_diff_rel={floor_bucket(market_diff_rel, 0.10, 2.0):.2f}|side={side}",
        "rating_diff_rel": f"rating_diff_rel={floor_bucket(rel_pair(row, 'home_rating', 'away_rating', side), 0.50, 10.0):.2f}|side={side}",
        "recent_diff_rel": f"recent_diff_rel={floor_bucket(rel_pair(row, 'recent_home_ppg', 'recent_away_ppg', side), 0.25, 5.0):.2f}|side={side}",
        "split_diff_rel": f"split_diff_rel={floor_bucket(rel_pair(row, 'home_split_ppg', 'away_split_ppg', side), 0.25, 5.0):.2f}|side={side}",
        "absence_diff_rel": f"absence_diff_rel={floor_bucket(rel_pair(row, 'away_absence_impact', 'home_absence_impact', side), 0.25, 5.0):.2f}|side={side}",
        "rest_diff_rel": f"rest_diff_rel={floor_bucket(rel_pair(row, 'rest_days_home', 'rest_days_away', side), 1.0, 10.0):.2f}|side={side}",
        "schedule_diff_rel": f"schedule_diff_rel={floor_bucket(rel_pair(row, 'schedule_load_away', 'schedule_load_home', side), 0.50, 10.0):.2f}|side={side}",
        "h2h_rel": f"h2h_rel={floor_bucket(side_sign(side) * base.safe_float(base.row_value(row, 'h2h_edge', 0.0)), 0.25, 5.0):.2f}|side={side}",
    }
    if isinstance(row, dict):
        row[cache_key] = output
    return output


def specs() -> list[BayesQuotaSpec]:
    items: list[BayesQuotaSpec] = []
    for feature_set in FEATURE_SETS:
        for share in (0.70, 0.74):
            for prior in (0.54, 0.58):
                for prior_weight in (24.0, 48.0):
                    for min_feature_actions in (0, 6):
                        for evidence_weight in (0.65, 1.0):
                            for score_mode in ("bayes", "bayes_ev", "bayes_cover"):
                                name = (
                                    f"bayes|features={feature_set}|q{share:.2f}|p{prior:.2f}"
                                    f"|pw{prior_weight:.0f}|a{min_feature_actions}|ew{evidence_weight:.2f}|{score_mode}"
                                )
                                items.append(
                                    BayesQuotaSpec(
                                        name,
                                        feature_set,
                                        share,
                                        prior,
                                        prior_weight,
                                        min_feature_actions,
                                        evidence_weight,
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


def feature_rate(history: Mapping[str, Mapping[str, int]], key: str, spec: BayesQuotaSpec) -> tuple[float, int]:
    counts = history.get(key, {})
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    rate = (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight)
    return rate, actions


def side_score(
    row: Mapping[str, Any],
    side: str,
    spec: BayesQuotaSpec,
    history: Mapping[str, Mapping[str, int]],
) -> float:
    buckets = feature_buckets(row, side)
    evidence = 0.0
    total_weight = 0.0
    for feature_name in FEATURE_SETS[spec.feature_set]:
        key = f"{feature_name}:{buckets[feature_name]}"
        rate, actions = feature_rate(history, key, spec)
        if actions < spec.min_feature_actions:
            continue
        weight = 0.35 + min(actions / 36.0, 1.0)
        evidence += (logit(rate) - logit(spec.prior)) * weight
        total_weight += weight
    score = logit(spec.prior) + spec.evidence_weight * (evidence / total_weight if total_weight else 0.0)
    features = base.side_features(row, side)
    if spec.score_mode == "bayes_ev":
        score += max(features["ev"], -0.80) * 0.18 + features["margin"] * 0.18
    elif spec.score_mode == "bayes_cover":
        score += (features["cover"] - 0.50) * 0.60 + features["margin"] * 0.20
    return score


def update_history(history: dict[str, dict[str, int]], rows: list[Mapping[str, Any]], feature_set: str) -> None:
    for row in rows:
        for side in SIDES:
            hit = base.hit_for(row, side)
            buckets = feature_buckets(row, side)
            for feature_name in FEATURE_SETS[feature_set]:
                key = f"{feature_name}:{buckets[feature_name]}"
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    histories = {feature_set: {} for feature_set in FEATURE_SETS}
    skipped: list[dict[str, Any]] = []
    train_samples = 0

    for issue, issue_rows in groups:
        if train_samples < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": train_samples, "reason": "below min_train_samples"})
            for feature_set in FEATURE_SETS:
                update_history(histories[feature_set], issue_rows, feature_set)
            train_samples += len(issue_rows)
            continue
        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            history = histories[spec.feature_set]
            for row_index, row in enumerate(issue_rows):
                home_score = side_score(row, "home", spec, history)
                away_score = side_score(row, "away", spec, history)
                side = "home" if home_score >= away_score else "away"
                selected_score = max(home_score, away_score)
                scored.append((selected_score, -row_index, row, side))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.share)
            selected = {id(row): side for _score, _neg, row, side in scored[:target_count]}
            for row in issue_rows:
                add_prediction(stats_by_name[spec.name], row, selected.get(id(row), ""))
        for feature_set in FEATURE_SETS:
            update_history(histories[feature_set], issue_rows, feature_set)
        train_samples += len(issue_rows)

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
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Side-relative feature-bucket Bayes quota probe. Feature histories are updated only after each issue is scored.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "top_by_action_share": sorted(
            ranked,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:20],
        "leakage_guards": [
            "Feature hit histories use only issues before the scored issue.",
            "Both side labels are added to history only after the issue prediction is complete.",
            "No match_id side map, final strategy decision, or current-issue result is used for side selection.",
        ],
    }


def main() -> int:
    report = evaluate()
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
