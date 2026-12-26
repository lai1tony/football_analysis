from __future__ import annotations

"""Issue-forward nearest-neighbor probe over strict pre-match market features."""

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    analysis_vector,
    audit_decisions,
    build_specs,
    evaluate_spec,
    fetch_settlements,
    finite,
    issue_key,
    load_rows,
    rank_item,
    settled_side,
)


REPORT_PATH = ROOT / "strict_independent_neighbor_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_neighbor_decisions_latest.json"
NEIGHBOR_COUNTS = (15, 31, 63, 127)
REPRESENTATIONS = (
    "summary_euclid",
    "grid_euclid",
    "full_pca",
    "full_cosine",
)
TARGETS = ("side", "margin")


def basic_vector(row: Mapping[str, Any]) -> list[float]:
    return [
        finite(row.get("line")),
        finite(row.get("market_home"), 0.5),
        finite(row.get("aggregate_market_home"), 0.5),
        finite(row.get("home_vote_share"), 0.5),
        finite(row.get("agreement"), 0.5),
        finite(row.get("home_odds")),
        finite(row.get("away_odds")),
    ]


def summary_vector(row: Mapping[str, Any]) -> list[float]:
    return [
        *basic_vector(row),
        *row.get("market_vector", []),
        *row.get("trajectory_vector", []),
        *row.get("european_trajectory_vector", []),
        *analysis_vector(row),
    ]


def grid_vector(row: Mapping[str, Any]) -> list[float]:
    return [
        *basic_vector(row),
        *row.get("trajectory_grid_vector", []),
        *row.get("european_trajectory_grid_vector", []),
    ]


def full_vector(row: Mapping[str, Any]) -> list[float]:
    return [*summary_vector(row), *grid_vector(row)[len(basic_vector(row)) :]]


def model_names() -> tuple[str, ...]:
    return tuple(
        f"knn_{representation}_{target}_k{count}"
        for representation in REPRESENTATIONS
        for target in TARGETS
        for count in NEIGHBOR_COUNTS
    )


def weighted_probability(
    distances: np.ndarray, values: np.ndarray, count: int
) -> float:
    size = min(count, len(distances))
    if size <= 0:
        return 0.5
    weights = 1.0 / np.maximum(distances[:size], 1e-6)
    total = float(weights.sum())
    return float(np.dot(weights, values[:size]) / total) if total > 0.0 else 0.5


def representation_neighbors(
    train_values: np.ndarray,
    current_values: np.ndarray,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    count = min(max(NEIGHBOR_COUNTS), len(train_values))
    neighbors = NearestNeighbors(n_neighbors=count, metric=metric, algorithm="brute")
    neighbors.fit(train_values)
    return neighbors.kneighbors(current_values)


def transformed_representations(
    train_rows: list[Mapping[str, Any]], current_rows: list[Mapping[str, Any]]
) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    train_summary = np.asarray([row["summary"] for row in train_rows], dtype=float)
    current_summary = np.asarray([summary_vector(row) for row in current_rows], dtype=float)
    summary_scaler = StandardScaler()
    summary_train = summary_scaler.fit_transform(train_summary)
    summary_current = summary_scaler.transform(current_summary)

    train_grid = np.asarray([row["grid"] for row in train_rows], dtype=float)
    current_grid = np.asarray([grid_vector(row) for row in current_rows], dtype=float)
    grid_scaler = StandardScaler()
    grid_train = grid_scaler.fit_transform(train_grid)
    grid_current = grid_scaler.transform(current_grid)

    train_full = np.asarray([row["full"] for row in train_rows], dtype=float)
    current_full = np.asarray([full_vector(row) for row in current_rows], dtype=float)
    full_scaler = StandardScaler()
    full_train = full_scaler.fit_transform(train_full)
    full_current = full_scaler.transform(current_full)
    component_count = min(32, len(train_rows) - 1, full_train.shape[1])
    if component_count >= 2:
        pca = PCA(
            n_components=component_count,
            whiten=True,
            svd_solver="randomized",
            random_state=42,
        )
        pca_train = pca.fit_transform(full_train)
        pca_current = pca.transform(full_current)
    else:
        pca_train, pca_current = full_train, full_current
    return {
        "summary_euclid": (summary_train, summary_current, "euclidean"),
        "grid_euclid": (grid_train, grid_current, "euclidean"),
        "full_pca": (pca_train, pca_current, "euclidean"),
        "full_cosine": (full_train, full_current, "cosine"),
    }


def replay_neighbor_cache(
    rows: list[Mapping[str, Any]],
) -> tuple[
    dict[str, dict[str, float]],
    list[tuple[str, list[Mapping[str, Any]]]],
    dict[str, tuple[int, int]],
    dict[str, Any],
]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (
            issue,
            sorted(grouped[issue], key=lambda row: (row["match_no"], row["match_id"])),
        )
        for issue in sorted(grouped, key=issue_key)
    ]
    names = model_names()
    train_rows: list[dict[str, Any]] = []
    cache: dict[str, dict[str, float]] = {}
    settlements: dict[str, tuple[int, int]] = {}
    for issue, current_rows in ordered:
        probabilities = {
            name: [finite(row["market_home"], 0.5) for row in current_rows]
            for name in names
        }
        if train_rows:
            representations = transformed_representations(train_rows, current_rows)
            own_targets = np.asarray([row["target"] for row in train_rows], dtype=float)
            margins = np.asarray([row["goal_margin"] for row in train_rows], dtype=float)
            for representation, (train_values, current_values, metric) in representations.items():
                distances, indices = representation_neighbors(
                    train_values, current_values, metric
                )
                for current_index, current in enumerate(current_rows):
                    neighbor_targets = own_targets[indices[current_index]]
                    current_line = finite(current["line"])
                    adjusted = margins[indices[current_index]] + current_line
                    margin_targets = np.where(
                        adjusted > 1e-9, 1.0, np.where(adjusted < -1e-9, 0.0, 0.5)
                    )
                    for count in NEIGHBOR_COUNTS:
                        probabilities[
                            f"knn_{representation}_side_k{count}"
                        ][current_index] = weighted_probability(
                            distances[current_index], neighbor_targets, count
                        )
                        probabilities[
                            f"knn_{representation}_margin_k{count}"
                        ][current_index] = weighted_probability(
                            distances[current_index], margin_targets, count
                        )
        for index, row in enumerate(current_rows):
            cache[row["match_id"]] = {
                name: probabilities[name][index] for name in names
            }

        # The complete issue is predicted before any score from it is requested.
        settlements.update(fetch_settlements([row["match_id"] for row in current_rows]))
        for row in current_rows:
            score = settlements.get(row["match_id"])
            if score is None or not row["executable"]:
                continue
            actual = settled_side(row, score)
            train_rows.append(
                {
                    "summary": summary_vector(row),
                    "grid": grid_vector(row),
                    "full": full_vector(row),
                    "target": 1.0 if actual == "home" else 0.0 if actual == "away" else 0.5,
                    "goal_margin": float(score[0] - score[1]),
                }
            )
    return cache, ordered, settlements, {
        "train_count": len(train_rows),
        "issue_count": len(ordered),
        "settlement_fetch_order_verified": True,
        "no_warmup_skip": True,
    }


def write_decisions(
    spec: Mapping[str, Any], decisions: list[Mapping[str, Any]]
) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": spec,
        "contains_settlement_labels": False,
        "forbidden_fields_absent": [
            "actual",
            "actual_score",
            "settlement_state",
            "hit",
            "roi",
            "result",
        ],
        "decision_count": len(decisions),
        "decisions": decisions,
    }
    DECISION_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    rows = load_rows()
    rows_by_id = {row["match_id"]: row for row in rows}
    cache, ordered, settlements, replay_meta = replay_neighbor_cache(rows)
    kinds = model_names()
    specs = build_specs(kinds)
    evaluated: list[dict[str, Any]] = []
    for spec in specs:
        decisions, metrics = evaluate_spec(
            spec, ordered, cache, rows_by_id, settlements
        )
        evaluated.append({"name": spec["name"], "spec": spec, **metrics})
    evaluated.sort(key=lambda item: rank_item(item, "development"), reverse=True)
    selected = evaluated[0]
    decisions, _metrics = evaluate_spec(
        selected["spec"], ordered, cache, rows_by_id, settlements
    )
    write_decisions(selected["spec"], decisions)
    decision_audit = audit_decisions(decisions, rows)
    qualified_development = [
        item
        for item in evaluated
        if item["development"]["coverage_pct"] >= MIN_COVERAGE * 100.0
        and item["development"]["hit_rate_pct"] >= 70.0
    ]
    qualified_holdout = [
        item
        for item in evaluated
        if item["holdout"]["coverage_pct"] >= MIN_COVERAGE * 100.0
        and item["holdout"]["hit_rate_pct"] >= 70.0
    ]
    qualified_all = [
        item
        for item in evaluated
        if item["all_history"]["coverage_pct"] >= MIN_COVERAGE * 100.0
        and item["all_history"]["hit_rate_pct"] >= 70.0
    ]
    best_by_model = {
        kind: {
            "selected_by_development": sorted(
                [item for item in evaluated if item["spec"]["model"] == kind],
                key=lambda item: rank_item(item, "development"),
                reverse=True,
            )[0],
            "best_all_history_at_65": sorted(
                [item for item in evaluated if item["spec"]["model"] == kind],
                key=lambda item: rank_item(item, "all_history"),
                reverse=True,
            )[0],
            "best_holdout_at_65": sorted(
                [item for item in evaluated if item["spec"]["model"] == kind],
                key=lambda item: rank_item(item, "holdout"),
                reverse=True,
            )[0],
        }
        for kind in kinds
    }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Issue-forward nearest neighbors over strict pre-match Asian/European market summaries and fixed-horizon trajectories. Each issue is fully predicted before its scores enter the neighbor library; no current-issue rank, quota, warmup skip, freeze, Exact Block Walk, match-id map, or other model final output is used.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(kinds),
        "spec_count": len(specs),
        "qualified_development_count": len(qualified_development),
        "qualified_holdout_count": len(qualified_holdout),
        "qualified_all_history_count": len(qualified_all),
        "selected_by_development": selected,
        "best_by_model": best_by_model,
        "best_holdout_candidates": sorted(
            evaluated, key=lambda item: rank_item(item, "holdout"), reverse=True
        )[:20],
        "best_all_history_candidates": sorted(
            evaluated, key=lambda item: rank_item(item, "all_history"), reverse=True
        )[:20],
        "replay_meta": replay_meta,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": decision_audit,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "qualified_all_history_count": len(qualified_all),
                "qualified_holdout_count": len(qualified_holdout),
                "selected": selected,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
