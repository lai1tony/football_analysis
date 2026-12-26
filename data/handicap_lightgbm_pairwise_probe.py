from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import lightgbm as lgb
import numpy as np

import current_only_handicap_strategy_search as base
import handicap_numeric_payload_pairwise_probe as numeric


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_lightgbm_pairwise_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
CATEGORY_MOD = 997


@dataclass(frozen=True)
class LgbSpec:
    name: str
    n_estimators: int
    num_leaves: int
    learning_rate: float
    min_child_samples: int
    train_window: int
    quota_share: float
    score_mode: str


def specs() -> list[LgbSpec]:
    items: list[LgbSpec] = []
    model_grid = (
        (60, 7, 0.045, 24),
        (80, 11, 0.035, 32),
        (100, 15, 0.030, 40),
        (60, 15, 0.050, 20),
    )
    for n_estimators, num_leaves, learning_rate, min_child_samples in model_grid:
        for train_window in (0, 720):
            for quota_share in (0.70, 0.71):
                for score_mode in ("prob", "prob_gap", "prob_market"):
                    label = train_window if train_window else "all"
                    name = (
                        f"lgb_pairwise|n{n_estimators}|l{num_leaves}|lr{learning_rate:.3f}"
                        f"|mcs{min_child_samples}|w{label}|q{quota_share:.2f}|{score_mode}"
                    )
                    items.append(
                        LgbSpec(
                            name,
                            n_estimators,
                            num_leaves,
                            learning_rate,
                            min_child_samples,
                            train_window,
                            quota_share,
                            score_mode,
                        )
                    )
    return items


def stable_category(value: Any) -> int:
    text = str(value or "").strip().lower()
    if not text:
        return 0
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % CATEGORY_MOD + 1


def parse_match_time(value: Any) -> tuple[int, int, int, int]:
    text = str(value or "").strip().replace("/", "-")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return 0, 0, 0, 0
    return dt.month, dt.weekday() + 1, dt.hour + 1, dt.day


def category_values(row: Mapping[str, Any], side: str, row_index: int) -> list[int]:
    other = "away" if side == "home" else "home"
    month, weekday, hour, day = parse_match_time(base.row_value(row, "match_time", ""))
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    side_line = line if side == "home" else -line
    return [
        1 if side == "home" else 2,
        stable_category(base.row_value(row, "league", "")),
        stable_category(base.row_value(row, f"{side}_team", "")),
        stable_category(base.row_value(row, f"{other}_team", "")),
        stable_category(f"{base.row_value(row, 'league', '')}|{base.row_value(row, f'{side}_team', '')}"),
        stable_category(f"{base.row_value(row, 'league', '')}|{base.row_value(row, f'{other}_team', '')}"),
        row_index + 1,
        month,
        weekday,
        hour,
        day,
        int(math.floor((side_line + 5.0) / 0.25)),
        int(abs(line) / 0.25),
        int((side == "home" and line < 0.0) or (side == "away" and line > 0.0)) + 1,
    ]


def feature_vector(row: Mapping[str, Any], side: str, row_index: int) -> list[float]:
    return numeric.candidate_features(row, side) + [float(value) for value in category_values(row, side, row_index)]


def examples(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[tuple[Mapping[str, Any], str, int]]]:
    x_values: list[list[float]] = []
    y_values: list[int] = []
    refs: list[tuple[Mapping[str, Any], str, int]] = []
    for row_index, row in enumerate(rows):
        actual = base.actual_side(row)
        if actual not in {"home", "away", "push"}:
            continue
        for side in SIDES:
            x_values.append(feature_vector(row, side, row_index))
            y_values.append(1 if actual == side else 0)
            refs.append((row, side, row_index))
    return np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=int), refs


def model_key(spec: LgbSpec) -> tuple[int, int, float, int, int]:
    return spec.n_estimators, spec.num_leaves, spec.learning_rate, spec.min_child_samples, spec.train_window


def categorical_indices() -> list[int]:
    base_len = len(numeric.candidate_features({}, "home"))
    return list(range(base_len, base_len + len(category_values({}, "home", 0))))


def fit_model(train_rows: list[Mapping[str, Any]], spec: LgbSpec) -> lgb.LGBMClassifier | None:
    x_train, y_train, _refs = examples(train_rows)
    if len(y_train) < 160 or len(set(int(value) for value in y_train)) < 2:
        return None
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=spec.n_estimators,
        num_leaves=spec.num_leaves,
        learning_rate=spec.learning_rate,
        min_child_samples=spec.min_child_samples,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.15,
        reg_lambda=1.2,
        random_state=42,
        verbosity=-1,
        n_jobs=1,
    )
    model.fit(x_train, y_train, categorical_feature=categorical_indices())
    return model


def positive_index(model: lgb.LGBMClassifier) -> int:
    classes = list(getattr(model, "classes_", []))
    return classes.index(1) if 1 in classes else len(classes) - 1


def probabilities(model: lgb.LGBMClassifier, issue_rows: list[Mapping[str, Any]]) -> tuple[list[float], list[tuple[Mapping[str, Any], str, int]]]:
    x_current, _labels, refs = examples(issue_rows)
    probs = model.predict_proba(x_current)[:, positive_index(model)]
    return [float(value) for value in probs], refs


def candidate_score(row: Mapping[str, Any], side: str, probability: float, gap: float, mode: str) -> float:
    if mode == "prob_gap":
        return probability + 0.20 * gap
    if mode == "prob_market":
        side_features = base.side_features(row, side)
        return probability + 0.08 * max(side_features["ev"], -0.8) + 0.06 * side_features["margin"]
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
    side_stats = {spec.name: Counter() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            continue

        model_cache: dict[tuple[int, int, float, int, int], tuple[list[float], list[tuple[Mapping[str, Any], str, int]]] | None] = {}
        for spec in all_specs:
            key = model_key(spec)
            if key not in model_cache:
                model_rows = train_rows[-spec.train_window :] if spec.train_window else train_rows
                model = fit_model(model_rows, spec)
                model_cache[key] = probabilities(model, issue_rows) if model is not None else None
            predicted = model_cache[key]
            spec_stats = stats[spec.name]
            if predicted is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            probs, refs = predicted
            by_row: dict[int, dict[str, float]] = {}
            for probability, (row, side, _row_index) in zip(probs, refs):
                by_row.setdefault(id(row), {})[side] = probability

            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                home_prob = by_row.get(id(row), {}).get("home", 0.5)
                away_prob = by_row.get(id(row), {}).get("away", 0.5)
                if home_prob >= away_prob:
                    side = "home"
                    probability = home_prob
                else:
                    side = "away"
                    probability = away_prob
                score = candidate_score(row, side, probability, abs(home_prob - away_prob), spec.score_mode)
                scored.append((score, -row_index, row, side))
            scored.sort(reverse=True)
            selected = scored[: math.ceil(len(issue_rows) * spec.quota_share)]
            spec_stats["sample_count"] += len(issue_rows)
            for _score, _neg_index, row, side in selected:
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
        "categorical_feature_count": len(categorical_indices()),
        "leakage_guards": [
            "Each issue is predicted before its labels enter training.",
            "Features use pre-match numeric dimensions plus visible league/team/time/order categories.",
            "Feedback, result, ROI, final strategy decisions, match_id side maps, and current issue settlement are not used.",
            "Current issue labels are used only for metrics and post-issue training updates.",
        ],
    }


def main() -> int:
    warnings.filterwarnings("ignore")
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
