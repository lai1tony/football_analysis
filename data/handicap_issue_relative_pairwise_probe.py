from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_numeric_payload_pairwise_probe as numeric_pairwise


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_relative_pairwise_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class RelativeSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    feature_mode: str
    score_mode: str


def specs() -> list[RelativeSpec]:
    items: list[RelativeSpec] = []
    for model_kind in ("logit",):
        for train_window in (0,):
            for quota_share in (0.70,):
                for feature_mode in ("z", "rank", "both"):
                    for score_mode in ("prob", "prob_market"):
                        label = train_window if train_window else "all"
                        name = (
                            f"issue_relative_pairwise|{model_kind}|w{label}|q{quota_share:.2f}"
                            f"|{feature_mode}|{score_mode}"
                        )
                        items.append(RelativeSpec(name, model_kind, train_window, quota_share, feature_mode, score_mode))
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


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    ranks = np.zeros_like(values, dtype=float)
    for col in range(values.shape[1]):
        order = np.argsort(values[:, col], kind="mergesort")
        if len(order) <= 1:
            ranks[:, col] = 0.5
            continue
        col_ranks = np.empty(len(order), dtype=float)
        col_ranks[order] = np.arange(len(order), dtype=float) / (len(order) - 1)
        ranks[:, col] = col_ranks
    return ranks


def issue_examples(issue_rows: list[Mapping[str, Any]], feature_mode: str) -> tuple[np.ndarray, np.ndarray, list[tuple[Mapping[str, Any], str, int]]]:
    raw_features: list[list[float]] = []
    labels: list[int] = []
    refs: list[tuple[Mapping[str, Any], str, int]] = []
    for row_index, row in enumerate(issue_rows):
        actual = base.actual_side(row)
        if actual not in {"home", "away", "push"}:
            continue
        for side in SIDES:
            raw_features.append(numeric_pairwise.candidate_features(row, side))
            labels.append(1 if actual == side else 0)
            refs.append((row, side, row_index))
    if not raw_features:
        return np.zeros((0, 0), dtype=float), np.zeros((0,), dtype=int), refs
    raw = np.asarray(raw_features, dtype=float)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-6] = 1.0
    z_values = (raw - mean) / std
    ranks = percentile_ranks(raw)
    if feature_mode == "z":
        x_values = np.concatenate([raw, z_values], axis=1)
    elif feature_mode == "rank":
        x_values = np.concatenate([raw, ranks], axis=1)
    else:
        x_values = np.concatenate([raw, z_values, ranks], axis=1)
    return x_values, np.asarray(labels, dtype=int), refs


def build_model(kind: str) -> Any:
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=70,
            learning_rate=0.045,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=0.14,
            random_state=42,
        )
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.18, max_iter=1000, random_state=42))


def fit_model(train_examples: list[tuple[np.ndarray, np.ndarray]], kind: str) -> Any | None:
    x_parts = [x for x, y in train_examples if len(y)]
    y_parts = [y for x, y in train_examples if len(y)]
    if not x_parts:
        return None
    x_train = np.concatenate(x_parts, axis=0)
    y_train = np.concatenate(y_parts, axis=0)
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
    return probability


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    train_examples_by_mode: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"z": [], "rank": [], "both": []}

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            for mode in train_examples_by_mode:
                x_issue, y_issue, _refs = issue_examples(issue_rows, mode)
                train_examples_by_mode[mode].append((x_issue, y_issue))
            train_rows.extend(issue_rows)
            continue

        current_by_mode = {mode: issue_examples(issue_rows, mode) for mode in train_examples_by_mode}
        model_cache: dict[tuple[str, int, str], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window, spec.feature_mode)
            if key not in model_cache:
                examples = train_examples_by_mode[spec.feature_mode]
                model_examples = examples[-spec.train_window :] if spec.train_window else examples
                model = fit_model(model_examples, spec.model_kind)
                x_current, _y_current, _refs = current_by_mode[spec.feature_mode]
                model_cache[key] = predict_probs(model, x_current) if model is not None and len(x_current) else None
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            if probabilities is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            _x_current, _y_current, refs = current_by_mode[spec.feature_mode]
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

        for mode in train_examples_by_mode:
            x_issue, y_issue, _refs = current_by_mode[mode]
            train_examples_by_mode[mode].append((x_issue, y_issue))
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
            "Issue-relative z-score and rank features use only current issue pre-match dimensions, not outcomes.",
            "Candidate base features use pre-match row fields and feature_payload numeric dimensions only.",
            "Current issue labels are used only for metrics and post-issue training updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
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
