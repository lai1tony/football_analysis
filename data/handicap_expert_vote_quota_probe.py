from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_expert_vote_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ExpertVoteSpec:
    name: str
    share: float
    prior: float
    prior_weight: float
    min_expert_actions: int
    scope: str
    weight_mode: str
    score_mode: str


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def clip_prob(value: float) -> float:
    return max(0.01, min(0.99, value))


def side_from_home_prob(prob: float) -> tuple[str, float]:
    prob = clip_prob(prob)
    if prob >= 0.5:
        return "home", (prob - 0.5) * 2.0
    return "away", (0.5 - prob) * 2.0


def safe_diff(row: Mapping[str, Any], home_key: str, away_key: str) -> float:
    return base.safe_float(base.row_value(row, home_key, 0.0)) - base.safe_float(base.row_value(row, away_key, 0.0))


def league_key(row: Mapping[str, Any]) -> str:
    league = str(base.row_value(row, "league", "") or "").strip()
    return league[:8] if league else "unknown"


def specs() -> list[ExpertVoteSpec]:
    items: list[ExpertVoteSpec] = []
    for share in (0.70, 0.74, 0.78):
        for prior in (0.54, 0.58):
            for prior_weight in (24.0, 48.0):
                for min_expert_actions in (0, 12, 24):
                    for scope in ("global", "league"):
                        for weight_mode in ("positive", "signed"):
                            for score_mode in ("vote", "vote_ev", "vote_cover"):
                                name = (
                                    f"expert_vote|q{share:.2f}|p{prior:.2f}|pw{prior_weight:.0f}"
                                    f"|a{min_expert_actions}|scope={scope}|{weight_mode}|{score_mode}"
                                )
                                items.append(
                                    ExpertVoteSpec(
                                        name,
                                        share,
                                        prior,
                                        prior_weight,
                                        min_expert_actions,
                                        scope,
                                        weight_mode,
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


def fit_numeric(train_rows: list[Mapping[str, Any]], l2: float) -> Mapping[str, Any] | None:
    x, y = base.logistic_training_arrays(train_rows)
    return base.fit_binary_logistic(x, y, l2=l2)


def expert_outputs(
    row: Mapping[str, Any],
    *,
    numeric_model: Mapping[str, Any] | None,
    side_model: Mapping[str, Any] | None,
    bayes_counts: Mapping[str, Mapping[Any, Mapping[str, int]]],
    bayes_prior: Mapping[str, int],
    entity_counts: Mapping[str, Mapping[Any, Mapping[str, int]]],
    entity_prior: Mapping[str, int],
) -> list[tuple[str, str, float]]:
    outputs: list[tuple[str, str, float]] = []
    home_cover = base.cover_prob(row, "home")
    away_cover = base.cover_prob(row, "away")
    outputs.append(("cover", "home" if home_cover >= away_cover else "away", abs(home_cover - away_cover)))

    home_ev = base.side_ev(row, "home")
    away_ev = base.side_ev(row, "away")
    outputs.append(("ev", "home" if home_ev >= away_ev else "away", min(abs(home_ev - away_ev), 2.0) / 2.0))

    final_diff = safe_diff(row, "final_home_prob", "final_away_prob")
    side, confidence = side_from_home_prob(0.5 + final_diff / 2.0)
    outputs.append(("final_prob", side, confidence))

    market_diff = safe_diff(row, "market_home_prob", "market_away_prob")
    side, confidence = side_from_home_prob(0.5 + market_diff / 2.0)
    outputs.append(("market_prob", side, confidence))

    if numeric_model is not None:
        side, confidence = side_from_home_prob(base.logistic_predict_home(row, numeric_model))
        outputs.append(("numeric_l2_003", side, confidence))

    if side_model is not None:
        home_prob = base.side_success_predict(row, "home", side_model)
        away_prob = base.side_success_predict(row, "away", side_model)
        side = "home" if home_prob >= away_prob else "away"
        outputs.append(("side_success_l2_005", side, abs(home_prob - away_prob)))

    bayes_prob, bayes_support = base.bayes_predict_home(row, bayes_counts, bayes_prior)
    if bayes_support > 0:
        side, confidence = side_from_home_prob(bayes_prob)
        outputs.append(("bayes", side, confidence))

    entity_prob, entity_support = base.entity_predict_home(row, entity_counts, entity_prior)
    if entity_support > 0:
        side, confidence = side_from_home_prob(entity_prob)
        outputs.append(("entity", side, confidence))

    return [(name, side, max(confidence, 0.02)) for name, side, confidence in outputs if side in SIDES]


def history_key(spec: ExpertVoteSpec, expert_name: str, row: Mapping[str, Any]) -> tuple[str, str]:
    if spec.scope == "league":
        return expert_name, league_key(row)
    return expert_name, "global"


def adjusted_rate(counts: Mapping[str, int], spec: ExpertVoteSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight), actions


def score_row(
    row: Mapping[str, Any],
    outputs: list[tuple[str, str, float]],
    history: Mapping[tuple[str, str], Mapping[str, int]],
    spec: ExpertVoteSpec,
) -> tuple[str, float]:
    scores = {"home": 0.0, "away": 0.0}
    for expert_name, side, confidence in outputs:
        rate, actions = adjusted_rate(history.get(history_key(spec, expert_name, row), {}), spec)
        if actions < spec.min_expert_actions:
            rate = spec.prior
        edge = rate - 0.50
        vote_side = side
        if spec.weight_mode == "signed" and edge < 0.0:
            vote_side = other_side(side)
            edge = abs(edge)
        if spec.weight_mode == "positive":
            edge = max(edge, 0.0)
        support = min(actions / 80.0, 1.0) if actions > 0 else 0.35
        scores[vote_side] += (0.04 + edge) * support * confidence
    side = "home" if scores["home"] >= scores["away"] else "away"
    margin = abs(scores["home"] - scores["away"])
    features = base.side_features(row, side)
    if spec.score_mode == "vote_ev":
        margin += max(features["ev"], -0.80) * 0.12 + features["margin"] * 0.12
    elif spec.score_mode == "vote_cover":
        margin += (features["cover"] - 0.50) * 0.35 + features["margin"] * 0.12
    return side, margin


def update_expert_history(
    history: dict[tuple[str, str], dict[str, int]],
    rows: list[Mapping[str, Any]],
    outputs_by_row: Mapping[int, list[tuple[str, str, float]]],
) -> None:
    for row in rows:
        for expert_name, side, _confidence in outputs_by_row.get(id(row), []):
            for key in ((expert_name, "global"), (expert_name, league_key(row))):
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += base.hit_for(row, side)


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    expert_history: dict[tuple[str, str], dict[str, int]] = {}
    bayes_counts: dict[str, dict[Any, dict[str, int]]] = {}
    bayes_prior = {"home": 0, "away": 0}
    entity_counts: dict[str, dict[Any, dict[str, int]]] = {}
    entity_prior = {"home": 0, "away": 0}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        numeric_model = fit_numeric(train_rows, 0.03) if len(train_rows) >= MIN_TRAIN_SAMPLES else None
        side_model = base.fit_side_success_logistic_model(train_rows, l2=0.05) if len(train_rows) >= MIN_TRAIN_SAMPLES else None
        outputs_by_row = {
            id(row): expert_outputs(
                row,
                numeric_model=numeric_model,
                side_model=side_model,
                bayes_counts=bayes_counts,
                bayes_prior=bayes_prior,
                entity_counts=entity_counts,
                entity_prior=entity_prior,
            )
            for row in issue_rows
        }
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            update_expert_history(expert_history, issue_rows, outputs_by_row)
            base.add_bayes_rows(bayes_counts, bayes_prior, issue_rows)
            base.add_entity_rows(entity_counts, entity_prior, issue_rows)
            train_rows.extend(issue_rows)
            continue

        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                side, score = score_row(row, outputs_by_row[id(row)], expert_history, spec)
                scored.append((score, -row_index, row, side))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.share)
            selected = {id(row): side for _score, _neg, row, side in scored[:target_count]}
            for row in issue_rows:
                add_prediction(stats_by_name[spec.name], row, selected.get(id(row), ""))

        update_expert_history(expert_history, issue_rows, outputs_by_row)
        base.add_bayes_rows(bayes_counts, bayes_prior, issue_rows)
        base.add_entity_rows(entity_counts, entity_prior, issue_rows)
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
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Online expert-weighted quota probe. Expert weights are learned from prior-issue expert hit rates only.",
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
            "Expert weights use only previous issues.",
            "Numeric and side-success models train only on previous issues.",
            "Bayes/entity histories are updated only after the current issue is scored.",
            "No match_id side map or current-issue settled result is used for side selection.",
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
