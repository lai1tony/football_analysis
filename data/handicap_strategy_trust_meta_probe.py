from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_ensemble_audit as ensemble
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_strategy_trust_meta_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_META_EXAMPLES = 320
SIDES = ("home", "away")
STRATEGIES = (
    "market_ev_best",
    "cover_best",
    "numeric_quota",
    "residual_best",
    "sklearn_side_logit",
    "risk_fill",
)


@dataclass(frozen=True)
class TrustSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    score_mode: str


def specs() -> list[TrustSpec]:
    items: list[TrustSpec] = []
    for model_kind in ("logit", "extra", "hgb"):
        for train_window in (0, 1200):
            for quota_share in (0.70, 0.71):
                for score_mode in ("prob", "prob_margin", "prob_vote"):
                    label = train_window if train_window else "all"
                    name = f"strategy_trust|{model_kind}|w{label}|q{quota_share:.2f}|{score_mode}"
                    items.append(TrustSpec(name, model_kind, train_window, quota_share, score_mode))
    return items


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def num(row: Mapping[str, Any], key: str) -> float:
    return base.safe_float(base.row_value(row, key, 0.0))


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> str:
    numeric = base.safe_float(value)
    return f"{(math.floor((numeric + offset) / width) * width - offset):.2f}"


def side_gap(row: Mapping[str, Any], prefix: str, side: str) -> float:
    other = other_side(side)
    return num(row, f"{prefix}_{side}_prob") - num(row, f"{prefix}_{other}_prob")


def history_key(row: Mapping[str, Any], side: str, strategy: str, mode: str) -> str:
    line = num(row, "handicap_line")
    league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
    if mode == "strategy_side":
        return f"{strategy}|side={side}"
    if mode == "line":
        return f"{strategy}|line={floor_bucket(line, 0.25, 5.0)}|side={side}"
    if mode == "league":
        return f"{strategy}|league={league}|side={side}"
    if mode == "source":
        return f"{strategy}"
    return side


def adjusted_rate(history: Mapping[str, Mapping[str, int]], key: str, prior: float = 0.58, weight: float = 18.0) -> tuple[float, int]:
    counts = history.get(key, {})
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def update_history(
    histories: dict[str, dict[str, dict[str, int]]],
    candidates: list[dict[str, Any]],
) -> None:
    for candidate in candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        strategy = str(candidate["strategy"])
        if side not in SIDES:
            continue
        hit = base.hit_for(row, side)
        for mode in histories:
            key = history_key(row, side, strategy, mode)
            counts = histories[mode].setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


def static_candidates(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    residual_history: dict[str, dict[str, int]],
) -> tuple[list[dict[str, Any]], list[tuple[Mapping[str, Any], str, float, str]]]:
    residual_selected, residual_pending_update = ensemble.select_residual_best_candidates(
        train_rows,
        issue_rows,
        residual_history,
    )
    selected_by_strategy = {
        "market_ev_best": ensemble.select_static_provider(issue_rows, "ev_best"),
        "cover_best": ensemble.select_static_provider(issue_rows, "cover_best"),
        "numeric_quota": ensemble.select_numeric_quota(train_rows, issue_rows),
        "residual_best": residual_selected,
        "sklearn_side_logit": ensemble.select_sklearn_side_logit(train_rows, issue_rows),
    }
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        for strategy, selected in selected_by_strategy.items():
            side = selected.get(id(row), "")
            if side in SIDES:
                candidates.append(
                    {
                        "row": row,
                        "row_index": row_index,
                        "side": side,
                        "strategy": strategy,
                        "raw_score": 0.0,
                    }
                )
    return candidates, residual_pending_update


def risk_fill_candidates(
    issue_rows: list[Mapping[str, Any]],
    train_rows: list[Mapping[str, Any]],
    residual_history: dict[str, dict[str, int]],
    repair_history: dict[str, dict[str, int]],
    segment_history: dict[str, dict[str, int]],
    side_history: dict[str, dict[str, int]],
    selected_guard_history: dict[str, dict[str, int]],
    issue_feature_history: list[dict[str, float]],
    label_history: list[str],
    metric_history: list[dict[str, dict[str, float | int]]],
    strategy_histories: dict[str, deque[int]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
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
    scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)
    selected = scored[: math.ceil(len(issue_rows) * 0.70)]
    candidates = [
        {
            "row": row,
            "row_index": -int(neg_index),
            "side": side,
            "strategy": "risk_fill",
            "raw_score": float(score),
        }
        for score, _actions, neg_index, row, side, _source in selected
    ]
    update_payload = {
        "predictions": predictions,
        "residual_updates": residual_updates,
        "strategy_name": strategy_name,
        "base_selected": base_selected,
        "guard_selected": guard_selected,
        "current_features": current_features,
    }
    return candidates, update_payload, {str(id(row)): side for _s, _a, _n, row, side, _src in selected}


def candidate_features(
    candidate: Mapping[str, Any],
    vote_counts: Mapping[int, Counter[str]],
    histories: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> list[float]:
    row = candidate["row"]
    side = str(candidate["side"])
    strategy = str(candidate["strategy"])
    other = other_side(side)
    side_sign = 1.0 if side == "home" else -1.0
    side_features = base.side_features(row, side)
    vote_count = int(vote_counts.get(id(row), Counter()).get(side, 0))
    values: list[float] = []
    values.extend(1.0 if strategy == item else 0.0 for item in STRATEGIES)
    values.extend(
        [
            1.0 if side == "home" else 0.0,
            vote_count / 6.0,
            float(candidate.get("raw_score", 0.0)),
            side_features["ev"],
            side_features["cover"],
            side_features["margin"],
            side_features["confidence"],
            side_features["quality"],
            side_features["odds"],
            side_features["abs_line"],
            side_sign * num(row, "handicap_line"),
            side_sign * (num(row, "handicap_line") - num(row, "handicap_initial_line")),
            side_gap(row, "final", side),
            side_gap(row, "market", side),
            side_gap(row, "calibrated", side),
            side_gap(row, "legacy", side),
            side_sign * (num(row, "ev_home") - num(row, "ev_away")),
            side_sign * (num(row, "list_heat_win") - num(row, "list_heat_loss")) / 100.0,
            side_sign * (num(row, "list_odds_win") - num(row, "list_odds_loss")) / 8.0,
            side_sign * (num(row, "home_rating") - num(row, "away_rating")) / 400.0,
            side_sign * (num(row, "recent_home_ppg") - num(row, "recent_away_ppg")),
            side_sign * (num(row, "home_split_ppg") - num(row, "away_split_ppg")),
            side_sign * num(row, "h2h_edge"),
            num(row, "model_agreement"),
            num(row, "predicted_score_confidence"),
        ]
    )
    for mode in ("source", "strategy_side", "line", "league"):
        rate, actions = adjusted_rate(histories[mode], history_key(row, side, strategy, mode))
        values.extend([rate, min(actions / 64.0, 1.0)])
    return [value if math.isfinite(value) else 0.0 for value in values]


def fit_model(kind: str, examples: list[dict[str, Any]]) -> Any | None:
    if len(examples) < MIN_META_EXAMPLES:
        return None
    y = np.asarray([int(example["label"]) for example in examples], dtype=int)
    if len(set(int(value) for value in y)) < 2:
        return None
    x = np.asarray([example["features"] for example in examples], dtype=float)
    if kind == "extra":
        model = ExtraTreesClassifier(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=10,
            max_features=0.70,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    elif kind == "hgb":
        model = HistGradientBoostingClassifier(
            max_iter=70,
            learning_rate=0.045,
            max_leaf_nodes=9,
            min_samples_leaf=18,
            l2_regularization=0.10,
            random_state=42,
        )
    else:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.08, max_iter=1000, solver="liblinear", class_weight="balanced", random_state=42),
        )
    model.fit(x, y)
    return model


def positive_probabilities(model: Any, features: list[list[float]]) -> list[float]:
    x = np.asarray(features, dtype=float)
    probs = model.predict_proba(x)
    classes = list(model.named_steps["logisticregression"].classes_) if hasattr(model, "named_steps") else list(model.classes_)
    index = classes.index(1) if 1 in classes else len(classes) - 1
    return [float(value) for value in probs[:, index]]


def score_candidate(probability: float, candidate: Mapping[str, Any], mode: str) -> float:
    row = candidate["row"]
    side = str(candidate["side"])
    if mode == "prob_margin":
        return probability + 0.08 * base.side_features(row, side)["margin"]
    if mode == "prob_vote":
        return probability + 0.02 * float(candidate.get("vote_count", 0.0))
    return probability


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
    strategy_stats = {spec.name: Counter() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    meta_examples: list[dict[str, Any]] = []
    histories: dict[str, dict[str, dict[str, int]]] = {mode: {} for mode in ("source", "strategy_side", "line", "league")}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    ensemble_residual_history: dict[str, dict[str, int]] = {}

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        base_candidates, ensemble_residual_pending_update = static_candidates(
            train_rows,
            issue_rows,
            ensemble_residual_history,
        )
        rf_candidates, rf_update_payload, _rf_selected = risk_fill_candidates(
            issue_rows,
            train_rows,
            residual_history,
            repair_history,
            segment_history,
            side_history,
            selected_guard_history,
            issue_feature_history,
            label_history,
            metric_history,
            strategy_histories,
        )
        candidates = base_candidates + rf_candidates
        vote_counts: dict[int, Counter[str]] = defaultdict(Counter)
        for candidate in candidates:
            vote_counts[id(candidate["row"])][str(candidate["side"])] += 1
        for candidate in candidates:
            candidate["vote_count"] = vote_counts[id(candidate["row"])][str(candidate["side"])]
        current_features = [candidate_features(candidate, vote_counts, histories) for candidate in candidates]

        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                examples = meta_examples[-spec.train_window :] if spec.train_window else meta_examples
                model = fit_model(spec.model_kind, examples)
                model_cache[key] = positive_probabilities(model, current_features) if model is not None else None
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            spec_stats["sample_count"] += len(issue_rows)
            if probabilities is None:
                for candidate in rf_candidates:
                    row = candidate["row"]
                    side = str(candidate["side"])
                    hit = base.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    strategy_stats[spec.name]["risk_fill"] += 1
                    strategy_stats[spec.name]["risk_fill_hits"] += hit
                continue
            best_by_row: dict[int, tuple[float, Mapping[str, Any]]] = {}
            for probability, candidate in zip(probabilities, candidates):
                score = score_candidate(probability, candidate, spec.score_mode)
                row_id = id(candidate["row"])
                previous = best_by_row.get(row_id)
                if previous is None or score > previous[0]:
                    best_by_row[row_id] = (score, candidate)
            scored = [
                (score, -int(candidate["row_index"]), STRATEGIES.index(str(candidate["strategy"])), candidate)
                for score, candidate in best_by_row.values()
            ]
            scored.sort(reverse=True)
            selected = scored[: math.ceil(len(issue_rows) * spec.quota_share)]
            for _score, _neg_index, _strategy_index, candidate in selected:
                row = candidate["row"]
                side = str(candidate["side"])
                strategy = str(candidate["strategy"])
                hit = base.hit_for(row, side)
                spec_stats["action_count"] += 1
                spec_stats["hit_count"] += hit
                strategy_stats[spec.name][strategy] += 1
                strategy_stats[spec.name][f"{strategy}_hits"] += hit

        for candidate, features in zip(candidates, current_features):
            meta_examples.append(
                {
                    "features": features,
                    "label": base.hit_for(candidate["row"], str(candidate["side"])),
                }
            )
        update_history(histories, candidates)

        predictions = rf_update_payload["predictions"]
        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(rf_update_payload["current_features"])
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(
            selected_guard_history,
            issue_rows,
            rf_update_payload["guard_selected"],
            rf_update_payload["base_selected"],
            rf_update_payload["strategy_name"],
        )
        residual.update_history(ensemble_residual_history, ensemble_residual_pending_update)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, rf_update_payload["residual_updates"])
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    top_overall = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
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
        "meta_example_count": len(meta_examples),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "top_overall": top_overall[:25],
        "best_strategy_stats": dict(strategy_stats.get(best_name, {})),
        "leakage_guards": [
            "Base strategy candidates for each issue are generated from prior-issue models and histories only.",
            "Strategy trust meta examples are appended only after the issue is scored.",
            "Residual, risk-fill, and strategy trust histories are updated only after current issue scoring.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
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
                "best_strategy_stats": report["best_strategy_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
