from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_sklearn_quota_probe as sklearn_probe


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_super_learner_probe_latest.json")
SIDES = ("home", "away")
HISTORY_MODES = ("line_side", "market_line_side", "final_line_side", "quality_line_side", "side")
MIN_TRAIN_SAMPLES = 80


@dataclass(frozen=True)
class SuperLearnerSpec:
    name: str
    c: float
    quota_share: float
    score_mode: str


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def adjusted_rate(counts: Mapping[str, int], prior: float = 0.55, weight: float = 24.0) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def history_key(row: Mapping[str, Any], side: str, mode: str) -> str:
    other = "away" if side == "home" else "home"
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    market_diff = base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )
    final_diff = base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"final_{other}_prob", 0.0)
    )
    if mode == "line_side":
        return f"line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "market_line_side":
        return f"market={floor_bucket(market_diff, 0.10, 2.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "final_line_side":
        return f"final={floor_bucket(final_diff, 0.10, 2.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "quality_line_side":
        quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
        return f"quality={quality:.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "move_line_side":
        return f"move={floor_bucket(line - initial_line, 0.10, 5.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    return side


def sklearn_side_probs(model: Any | None, row: Mapping[str, Any]) -> dict[str, float]:
    if model is None:
        return {"home": 0.5, "away": 0.5}
    results: dict[str, float] = {}
    for side in SIDES:
        features = np.asarray([base.side_success_feature_vector(row, side)], dtype=float)
        results[side] = float(sklearn_probe.positive_probabilities(model, features)[0])
    return results


def build_issue_state(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    numeric_model = residual.fit_numeric(train_rows)
    sklearn_model = sklearn_probe.fit_model(train_rows, "side_logit")
    state: dict[int, dict[str, Any]] = {}
    for row in issue_rows:
        p_home = base.logistic_predict_home(row, numeric_model) if numeric_model is not None else 0.5
        numeric_side = "home" if p_home >= 0.5 else "away"
        side_probs = sklearn_side_probs(sklearn_model, row)
        sklearn_side = "home" if side_probs["home"] >= side_probs["away"] else "away"
        state[id(row)] = {
            "p_home": p_home,
            "numeric_side": numeric_side,
            "numeric_conf": max(p_home, 1.0 - p_home),
            "sklearn_home_success": side_probs["home"],
            "sklearn_away_success": side_probs["away"],
            "sklearn_side": sklearn_side,
            "sklearn_conf": max(side_probs["home"], side_probs["away"]),
            "ev_side": base.provider_side(row, "ev_best"),
            "cover_side": base.provider_side(row, "cover_best"),
            "blend_side": base.provider_side(row, "ev_cover_blend"),
        }
    return state


def meta_features(
    row: Mapping[str, Any],
    side: str,
    issue_state: Mapping[int, Mapping[str, Any]],
    histories: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> list[float]:
    state = issue_state[id(row)]
    other = "away" if side == "home" else "home"
    side_features = base.side_features(row, side)
    side_sign = 1.0 if side == "home" else -1.0
    candidate_sides = ("numeric_side", "sklearn_side", "ev_side", "cover_side", "blend_side")
    features = list(base.side_success_feature_vector(row, side))
    features.extend(
        [
            1.0 if side == "home" else 0.0,
            state["p_home"] if side == "home" else 1.0 - float(state["p_home"]),
            float(state["numeric_conf"]),
            1.0 if state["numeric_side"] == side else 0.0,
            float(state[f"sklearn_{side}_success"]),
            float(state["sklearn_conf"]),
            1.0 if state["sklearn_side"] == side else 0.0,
            1.0 if state["ev_side"] == side else 0.0,
            1.0 if state["cover_side"] == side else 0.0,
            1.0 if state["blend_side"] == side else 0.0,
            sum(1 for name in candidate_sides if state[name] == side) / float(len(candidate_sides)),
            side_features["ev"],
            side_features["cover"],
            side_features["margin"],
            side_features["confidence"],
            side_features["quality"],
            side_features["abs_line"],
            side_sign * base.safe_float(base.row_value(row, "handicap_line", 0.0)),
            side_sign
            * (
                base.safe_float(base.row_value(row, "handicap_line", 0.0))
                - base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
            ),
            base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0))
            - base.safe_float(base.row_value(row, f"final_{other}_prob", 0.0)),
            base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0))
            - base.safe_float(base.row_value(row, f"market_{other}_prob", 0.0)),
        ]
    )
    for mode in HISTORY_MODES:
        rate, actions = adjusted_rate(histories[mode].get(history_key(row, side, mode), {}))
        features.extend([rate, min(actions / 48.0, 1.0)])
    return features


def update_histories(
    row: Mapping[str, Any],
    histories: dict[str, dict[str, dict[str, int]]],
) -> None:
    result = actual_side(row)
    for side in SIDES:
        side_hit = 1 if result == side else 0
        for mode in HISTORY_MODES:
            key = history_key(row, side, mode)
            counts = histories[mode].setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += side_hit


def specs() -> list[SuperLearnerSpec]:
    items: list[SuperLearnerSpec] = []
    for c_value in (0.03, 0.08, 0.15, 0.35, 0.80):
        for quota_share in (0.70, 0.72, 0.74, 0.78):
            for score_mode in ("meta", "meta_gap", "meta_cover", "meta_ev"):
                items.append(
                    SuperLearnerSpec(
                        name=f"super_logit|C{c_value:g}|q{quota_share:.2f}|{score_mode}",
                        c=c_value,
                        quota_share=quota_share,
                        score_mode=score_mode,
                    )
                )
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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    all_specs = specs()
    stats = {
        spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0}
        for spec in all_specs
    }
    train_rows: list[Mapping[str, Any]] = []
    meta_x: list[list[float]] = []
    meta_y: list[int] = []
    histories: dict[str, dict[str, dict[str, int]]] = {mode: {} for mode in HISTORY_MODES}
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            for row in issue_rows:
                update_histories(row, histories)
            continue

        issue_state = build_issue_state(train_rows, issue_rows)
        issue_side_features = [
            (row, side, meta_features(row, side, issue_state, histories))
            for row in issue_rows
            for side in SIDES
        ]
        models: dict[float, Any] = {}
        if len(meta_y) >= 120 and len(set(meta_y)) == 2:
            train_x = np.asarray(meta_x, dtype=float)
            train_y = np.asarray(meta_y, dtype=int)
            for c_value in sorted({spec.c for spec in all_specs}):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=c_value, max_iter=1000, solver="liblinear", random_state=42),
                )
                model.fit(train_x, train_y)
                models[c_value] = model

        for spec in all_specs:
            side_scores: dict[tuple[int, str], float] = {}
            if spec.c in models:
                issue_x = np.asarray([features for _row, _side, features in issue_side_features], dtype=float)
                probs = models[spec.c].predict_proba(issue_x)[:, 1]
                for (row, side, _features), prob in zip(issue_side_features, probs):
                    side_scores[(id(row), side)] = float(prob)
            else:
                for row, side, features in issue_side_features:
                    state = issue_state[id(row)]
                    numeric_prob = state["p_home"] if side == "home" else 1.0 - float(state["p_home"])
                    history_rate = features[-10]
                    side_scores[(id(row), side)] = numeric_prob * 0.5 + history_rate * 0.5

            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                home_score = side_scores[(id(row), "home")]
                away_score = side_scores[(id(row), "away")]
                side = "home" if home_score >= away_score else "away"
                probability = max(home_score, away_score)
                gap = abs(home_score - away_score)
                features = base.side_features(row, side)
                score = probability
                if spec.score_mode == "meta_gap":
                    score = probability + 0.35 * gap
                elif spec.score_mode == "meta_cover":
                    score = probability * 0.70 + features["cover"] * 0.20 + features["margin"] * 0.10
                elif spec.score_mode == "meta_ev":
                    score = probability * 0.70 + max(features["ev"], -0.80) * 0.20 + features["margin"] * 0.10
                scored.append((score, -row_index, row, side))
            scored.sort(reverse=True)
            selected = {
                id(row): side
                for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * spec.quota_share)]
            }
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        actual_by_row = {id(row): actual_side(row) for row in issue_rows}
        for row, side, features in issue_side_features:
            meta_x.append(features)
            meta_y.append(1 if actual_by_row[id(row)] == side else 0)
        for row in issue_rows:
            update_histories(row, histories)
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ranked_by_goal = sorted(
        ranked,
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    ge70 = [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0]
    ge70_by_hit = sorted(
        ge70,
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
        "meta_example_count": len(meta_y),
        "skipped_issues": skipped_issues,
        "best_with_action_share_ge_70": ge70_by_hit[0] if ge70_by_hit else {},
        "top_with_action_share_ge_70": ge70_by_hit[:20],
        "best_by_goal": ranked_by_goal[:20],
        "leakage_guards": [
            "Base models train only on issues before the scored issue.",
            "Meta learner trains only on side-candidate examples generated for previous issues.",
            "Current issue labels are appended to meta training only after the issue is scored.",
            "No match_id side map or final strategy recommendation is used as a feature.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_with_action_share_ge_70"] or report["best_by_goal"][0]
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({
        "best_ge70_or_goal": {
            "name": best.get("name", ""),
            "metrics": best.get("metrics", {}),
        },
        "meta_example_count": report["meta_example_count"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
