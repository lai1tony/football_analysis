from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_direct_quota_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = {"home", "away"}


@dataclass(frozen=True)
class QuotaSpec:
    name: str
    model_kind: str
    l2: float
    share: float
    min_ev: float
    min_confidence: float
    score_mode: str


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


def specs() -> list[QuotaSpec]:
    items: list[QuotaSpec] = []
    for model_kind in ("numeric", "categorical", "side_success"):
        for l2 in (0.03, 0.05, 0.10, 0.20, 0.35):
            for share in (0.70, 0.74, 0.78, 0.82):
                for min_ev in (-9.0, -0.60, -0.35, -0.15):
                    for min_confidence in (0.0, 0.35, 0.45):
                        for score_mode in ("prob", "prob_cover", "prob_ev", "edge_ev"):
                            name = (
                                f"direct|{model_kind}|l2{l2:.2f}|q{share:.2f}"
                                f"|ev{min_ev:.2f}|conf{min_confidence:.2f}|{score_mode}"
                            )
                            items.append(QuotaSpec(name, model_kind, l2, share, min_ev, min_confidence, score_mode))
    return items


def fit_numeric(train_rows: list[Mapping[str, Any]], l2: float) -> Mapping[str, Any] | None:
    x, y = base.logistic_training_arrays(train_rows)
    return base.fit_binary_logistic(x, y, l2=l2)


def model_predictions(
    issue_rows: list[Mapping[str, Any]],
    train_rows: list[Mapping[str, Any]],
    model_kind: str,
    l2: float,
) -> dict[int, tuple[float, float]]:
    if model_kind == "numeric":
        model = fit_numeric(train_rows, l2)
        if model is None:
            return {}
        return {id(row): (base.logistic_predict_home(row, model), 0.0) for row in issue_rows}
    if model_kind == "categorical":
        model = base.fit_categorical_only_logistic_model(train_rows, l2=l2)
        if model is None:
            return {}
        return {id(row): (base.categorical_only_predict_home(row, model), 0.0) for row in issue_rows}
    model = base.fit_side_success_logistic_model(train_rows, l2=l2)
    if model is None:
        return {}
    return {
        id(row): (
            base.side_success_predict(row, "home", model),
            base.side_success_predict(row, "away", model),
        )
        for row in issue_rows
    }


def candidate_side(row: Mapping[str, Any], spec: QuotaSpec, probs: tuple[float, float]) -> tuple[str, float]:
    if spec.model_kind == "side_success":
        home_prob, away_prob = probs
        return ("home", home_prob) if home_prob >= away_prob else ("away", away_prob)
    home_prob = probs[0]
    return ("home", home_prob) if home_prob >= 0.5 else ("away", 1.0 - home_prob)


def candidate_score(row: Mapping[str, Any], side: str, side_prob: float, spec: QuotaSpec) -> float:
    features = base.side_features(row, side)
    if features["ev"] < spec.min_ev or features["confidence"] < spec.min_confidence:
        return -999.0
    if spec.score_mode == "prob_cover":
        return side_prob * 0.55 + features["cover"] * 0.30 + features["margin"] * 0.15
    if spec.score_mode == "prob_ev":
        return side_prob * 0.50 + features["cover"] * 0.30 + max(features["ev"], -0.80) * 0.20
    if spec.score_mode == "edge_ev":
        return (side_prob - 0.5) + features["margin"] * 0.30 + max(features["ev"], -0.80) * 0.20
    return side_prob


def evaluate() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats_by_name = {spec.name: empty_stats() for spec in all_specs}
    specs_by_model = {(spec.model_kind, spec.l2) for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        predictions = {
            key: model_predictions(issue_rows, train_rows, key[0], key[1])
            for key in specs_by_model
        }
        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            model_probs = predictions.get((spec.model_kind, spec.l2), {})
            for row_index, row in enumerate(issue_rows):
                probs = model_probs.get(id(row))
                if probs is None:
                    continue
                side, side_prob = candidate_side(row, spec, probs)
                score = candidate_score(row, side, side_prob, spec)
                if score > -100.0:
                    scored.append((score, -row_index, row, side))
            scored.sort(reverse=True)
            target_count = math.ceil(len(issue_rows) * spec.share)
            selected = {id(row): side for _score, _neg, row, side in scored[:target_count]}
            for row in issue_rows:
                add_prediction(stats_by_name[spec.name], row, selected.get(id(row), ""))
        train_rows.extend(issue_rows)

    ranked = []
    spec_by_name = {spec.name: spec for spec in all_specs}
    for name, stats in stats_by_name.items():
        metrics = metric_summary(stats)
        ranked.append({"name": name, "spec": asdict(spec_by_name[name]), "metrics": metrics})
    ranked_by_goal = sorted(ranked, key=lambda item: base.candidate_score(item["metrics"], 0.70, 0.70), reverse=True)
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
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "description": "Direct online quota model probe. Each issue trains only on earlier issues, then ranks current rows by model probability plus pre-match handicap features.",
        "sample_count": int(ranked[0]["metrics"]["sample_count"]) if ranked else 0,
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_by_goal": ranked_by_goal[:20],
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "top_by_action_share": sorted(
            ranked,
            key=lambda item: (
                float(item["metrics"]["action_share_pct"]),
                float(item["metrics"]["hit_rate_pct"]),
            ),
            reverse=True,
        )[:20],
        "leakage_guards": [
            "Training rows contain only issues before the scored issue.",
            "Current issue labels are not read before side selection.",
            "No match_id side map or final strategy decision is used as a feature.",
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
