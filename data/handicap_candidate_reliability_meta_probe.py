from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_candidate_reliability_meta_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
MIN_CANDIDATE_EXAMPLES = 320
SIDES = ("home", "away")


@dataclass(frozen=True)
class ReliabilitySpec:
    name: str
    model_kind: str
    quota_share: float
    merge: str
    score_mode: str
    fallback: str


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


def strategy_rate(history: deque[int], lookback: int, prior: float = 0.58, weight: float = 36.0) -> tuple[float, int]:
    values = list(history)[-lookback:] if lookback else list(history)
    actions = len(values)
    hits = sum(values)
    return (hits + prior * weight) / (actions + weight), actions


def add_numeric(features: dict[str, float], key: str, value: Any) -> None:
    number = base.safe_float(value)
    if math.isfinite(number):
        if abs(number) > 20.0:
            number = math.copysign(math.log1p(abs(number)), number)
        features[key] = number


def side_counts_for(
    row: Mapping[str, Any],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
) -> Counter[str]:
    row_id = id(row)
    return Counter(predictions[name].get(row_id, "") for name in strategy_names)


def candidate_features(
    row: Mapping[str, Any],
    side: str,
    strategy_name: str,
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
    strategy_histories: Mapping[str, deque[int]],
) -> dict[str, float]:
    features: dict[str, float] = {
        f"strategy={strategy_name}": 1.0,
        f"side={side}": 1.0,
    }
    other = other_side(side)
    counts = side_counts_for(row, predictions, strategy_names)
    total_votes = counts["home"] + counts["away"]
    side_rate_all, side_actions_all = strategy_rate(strategy_histories.get(strategy_name, deque()), 0)
    side_rate_240, side_actions_240 = strategy_rate(strategy_histories.get(strategy_name, deque()), 240)
    add_numeric(features, "vote_count", counts[side])
    add_numeric(features, "opp_vote_count", counts[other])
    add_numeric(features, "vote_share", counts[side] / max(total_votes, 1))
    add_numeric(features, "vote_gap", (counts[side] - counts[other]) / max(total_votes, 1))
    add_numeric(features, "strategy_rate_all", side_rate_all)
    add_numeric(features, "strategy_actions_all", math.log1p(side_actions_all))
    add_numeric(features, "strategy_rate_240", side_rate_240)
    add_numeric(features, "strategy_actions_240", math.log1p(side_actions_240))
    for index, value in enumerate(base.side_success_numeric_vector(row, side)):
        add_numeric(features, f"base_{index}", value)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    features[f"line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"] = 1.0
    features[f"abs_line={floor_bucket(abs(line), 0.25):.2f}|side={side}"] = 1.0
    features[f"league={str(base.row_value(row, 'league', '') or '').strip()[:12]}|side={side}"] = 1.0
    features[f"quality={floor_bucket(base.row_value(row, 'quality_score', 0.0), 0.10):.2f}|side={side}"] = 1.0
    match_time = str(base.row_value(row, "match_time", "") or "").strip().replace("/", "-")
    if len(match_time) >= 13:
        features[f"match_month={match_time[:7]}"] = 1.0
        features[f"match_hour={match_time[11:13]}"] = 1.0
    return features


def issue_candidate_examples(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_names: list[str],
    strategy_histories: Mapping[str, deque[int]],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        seen: set[tuple[str, str]] = set()
        for strategy_name in strategy_names:
            side = predictions[strategy_name].get(id(row), "")
            if side not in SIDES:
                continue
            identity = (strategy_name, side)
            if identity in seen:
                continue
            seen.add(identity)
            examples.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "strategy": strategy_name,
                    "features": candidate_features(
                        row,
                        side,
                        strategy_name,
                        predictions,
                        strategy_names,
                        strategy_histories,
                    ),
                    "label": hit_for(row, side),
                }
            )
    return examples


def specs() -> list[ReliabilitySpec]:
    items: list[ReliabilitySpec] = []
    for model_kind in ("hgb",):
        for quota_share in (0.70, 0.71):
            for merge in ("max", "top2", "avg"):
                for score_mode in ("prob", "prob_vote", "prob_ev"):
                    for fallback in ("rolling_repair_best", "rolling_direct300_quality"):
                        name = (
                            f"candidate_meta|{model_kind}|q{quota_share:.2f}|{merge}"
                            f"|{score_mode}|fb={fallback}"
                        )
                        items.append(ReliabilitySpec(name, model_kind, quota_share, merge, score_mode, fallback))
    return items


def fit_model(model_kind: str, examples: list[Mapping[str, Any]]) -> tuple[DictVectorizer, Any] | None:
    if len(examples) < MIN_CANDIDATE_EXAMPLES:
        return None
    labels = [int(example["label"]) for example in examples]
    if len(set(labels)) < 2:
        return None
    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform([example["features"] for example in examples])
    model = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.045,
        max_leaf_nodes=9,
        min_samples_leaf=20,
        l2_regularization=0.08,
        random_state=42,
    )
    model.fit(x_train, np.asarray(labels, dtype=int))
    return vectorizer, model


def positive_index(model: Any) -> int:
    classes = list(getattr(model, "classes_", []))
    return classes.index(1) if 1 in classes else len(classes) - 1


def candidate_probabilities(fitted: tuple[DictVectorizer, Any], examples: list[Mapping[str, Any]]) -> list[float]:
    vectorizer, model = fitted
    if not examples:
        return []
    probabilities = model.predict_proba(vectorizer.transform([example["features"] for example in examples]))[
        :,
        positive_index(model),
    ]
    return [float(value) for value in probabilities]


def candidate_score(example: Mapping[str, Any], probability: float, spec: ReliabilitySpec) -> float:
    row = example["row"]
    side = str(example["side"])
    if spec.score_mode == "prob_vote":
        features = example["features"]
        return probability + 0.04 * base.safe_float(features.get("vote_gap", 0.0))
    if spec.score_mode == "prob_ev":
        side_features = base.side_features(row, side)
        return probability * 0.76 + max(side_features["ev"], -0.80) * 0.14 + side_features["margin"] * 0.10
    return probability


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    examples: list[Mapping[str, Any]],
    probabilities: list[float] | None,
    fallback_selected: Mapping[int, str],
    spec: ReliabilitySpec,
) -> dict[int, str]:
    if probabilities is None:
        return dict(fallback_selected)
    side_scores: dict[tuple[int, str], list[float]] = defaultdict(list)
    row_by_id = {id(row): row for row in issue_rows}
    row_index_by_id = {id(row): index for index, row in enumerate(issue_rows)}
    for example, probability in zip(examples, probabilities):
        row_id = id(example["row"])
        side = str(example["side"])
        side_scores[(row_id, side)].append(candidate_score(example, probability, spec))
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for (row_id, side), values in side_scores.items():
        values.sort(reverse=True)
        if spec.merge == "top2" and len(values) > 1:
            score = (values[0] + values[1]) / 2.0
        elif spec.merge == "avg":
            score = sum(values) / len(values)
        else:
            score = values[0]
        scored.append((score, -row_index_by_id[row_id], row_by_id[row_id], side))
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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    candidate_history: list[dict[str, Any]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            repair.update_history(repair_history, issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        strategy_names = sorted(predictions)
        current_examples = issue_candidate_examples(issue_rows, predictions, strategy_names, strategy_histories)
        fitted_by_kind = {
            model_kind: fit_model(model_kind, candidate_history)
            for model_kind in sorted({spec.model_kind for spec in all_specs})
        }
        probabilities_by_kind = {
            model_kind: candidate_probabilities(fitted, current_examples) if fitted is not None else None
            for model_kind, fitted in fitted_by_kind.items()
        }

        for spec in all_specs:
            selected = select_with_spec(
                issue_rows,
                current_examples,
                probabilities_by_kind.get(spec.model_kind),
                predictions.get(spec.fallback, {}),
                spec,
            )
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(hit_for(row, side))
        candidate_history.extend(current_examples)
        residual.update_history(residual_history, residual_updates)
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
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "candidate_history_count": len(candidate_history),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "leakage_guards": [
            "Base strategies train only on issues before the scored issue.",
            "Candidate reliability models train only on prior issue candidate examples.",
            "Current issue candidate labels are appended only after all specs score the issue.",
            "Strategy hit histories are updated only after the current issue is scored.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"best_ge70": report["best_with_action_share_ge_70"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
