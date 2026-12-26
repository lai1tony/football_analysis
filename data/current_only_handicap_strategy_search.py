from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

import collection_repository as repo
from feature_engine import safe_float


SIDES = ("home", "away")
_RUNTIME_ROWS: ContextVar[list[Mapping[str, Any]] | None] = ContextVar("handicap_runtime_rows", default=None)
DEFAULT_TARGET_HIT_RATE = 0.70
DEFAULT_MIN_ACTION_SHARE = 0.60
DEFAULT_STAKE_PCT = 1.0
PROFILE48_REFERENCE_HIT_RATE = 0.68
PROFILE48_REFERENCE_ACTION_SHARE = 0.7013
CATEGORICAL_ONLY_L2_BY_KIND = {
    "categorical_only_loose": 0.001,
    "categorical_only": 0.01,
    "categorical_only_l2_002": 0.02,
    "categorical_only_strong": 0.05,
    "categorical_only_l2_008": 0.08,
    "categorical_only_l2_010": 0.10,
    "categorical_only_l2_015": 0.15,
    "categorical_only_l2_020": 0.20,
    "categorical_only_l2_030": 0.30,
    "categorical_only_l2_050": 0.50,
    "categorical_only_l2_100": 1.00,
    "categorical_only_l2_015_fine": 0.15,
    "categorical_only_l2_050_fine": 0.50,
    "categorical_only_l2_015_micro": 0.15,
}
SIDE_SUCCESS_L2_BY_KIND = {
    "side_success_l2_005": 0.05,
    "side_success_l2_015": 0.15,
}


@dataclass(frozen=True)
class GateTemplate:
    name: str
    provider: str
    min_ev: float
    min_cover: float
    min_margin: float
    min_confidence: float
    min_quality: float
    max_odds: float
    max_abs_line: float
    side_filter: str = ""


@dataclass(frozen=True)
class ReliabilityTemplate:
    name: str
    provider: str
    bucket: str
    min_history: int
    min_hit_rate: float
    min_ev: float
    min_confidence: float


Candidate = GateTemplate | ReliabilityTemplate


def row_value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except Exception:
        value = default
    return default if value is None else value


def issue_sort_key(issue: str) -> tuple[int, int | str]:
    text = str(issue or "").strip()
    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def rows_by_issue(rows: Iterable[Mapping[str, Any]]) -> list[tuple[str, list[Mapping[str, Any]]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        issue = str(row_value(row, "issue", "") or "").strip()
        if issue:
            grouped.setdefault(issue, []).append(row)
    return [(issue, grouped[issue]) for issue in sorted(grouped, key=issue_sort_key)]


def odds_decimal(value: Any) -> float:
    odds = safe_float(value)
    return odds + 1.0 if 0.0 < odds < 1.5 else odds


def cover_prob(row: Mapping[str, Any], side: str) -> float:
    return safe_float(row_value(row, f"handicap_{side}_cover_prob", 0.0))


def side_odds(row: Mapping[str, Any], side: str) -> float:
    return odds_decimal(row_value(row, f"handicap_{side}_odds", 0.0))


def side_ev(row: Mapping[str, Any], side: str) -> float:
    odds = side_odds(row, side)
    return cover_prob(row, side) * odds - 1.0 if odds > 0.0 else -9.0


def side_features(row: Mapping[str, Any], side: str) -> dict[str, float]:
    other = "away" if side == "home" else "home"
    return {
        "ev": side_ev(row, side),
        "cover": cover_prob(row, side),
        "margin": cover_prob(row, side) - cover_prob(row, other),
        "confidence": safe_float(row_value(row, "handicap_confidence", 0.0)),
        "quality": safe_float(row_value(row, "quality_score", 0.0)),
        "odds": side_odds(row, side),
        "abs_line": abs(safe_float(row_value(row, "handicap_line", 0.0))),
    }


def provider_side(row: Mapping[str, Any], provider: str) -> str:
    home_ev = side_ev(row, "home")
    away_ev = side_ev(row, "away")
    home_cover = cover_prob(row, "home")
    away_cover = cover_prob(row, "away")
    confidence = safe_float(row_value(row, "handicap_confidence", 0.0))

    if provider == "ev_best":
        return "home" if home_ev >= away_ev else "away"
    if provider == "cover_best":
        return "home" if home_cover >= away_cover else "away"
    if provider == "ev_cover_blend":
        home_score = home_ev + 0.25 * (home_cover - away_cover) + 0.03 * confidence
        away_score = away_ev + 0.25 * (away_cover - home_cover) + 0.03 * confidence
        return "home" if home_score >= away_score else "away"
    if provider == "positive_ev_or_cover":
        best_ev_side = "home" if home_ev >= away_ev else "away"
        best_ev = max(home_ev, away_ev)
        if best_ev >= 0.0:
            return best_ev_side
        return "home" if home_cover >= away_cover else "away"
    return ""


def gate_side(row: Mapping[str, Any], template: GateTemplate) -> str:
    side = provider_side(row, template.provider)
    if side not in SIDES:
        return ""
    if template.side_filter and side != template.side_filter:
        return ""
    features = side_features(row, side)
    if features["odds"] <= 0.0 or features["odds"] > template.max_odds:
        return ""
    if features["ev"] < template.min_ev:
        return ""
    if features["cover"] < template.min_cover:
        return ""
    if features["margin"] < template.min_margin:
        return ""
    if features["confidence"] < template.min_confidence:
        return ""
    if features["quality"] < template.min_quality:
        return ""
    if features["abs_line"] > template.max_abs_line:
        return ""
    return side


def bucket_floor(value: float, width: float, offset: float = 0.0) -> float:
    if width <= 0:
        return value
    return math.floor((value + offset) / width) * width - offset


def reliability_bucket_key(row: Mapping[str, Any], side: str, template: ReliabilityTemplate) -> str:
    if template.bucket == "line_ev_conf":
        parts = [
            round(bucket_floor(safe_float(row_value(row, "handicap_line", 0.0)), 0.25, 5.0), 2),
            round(bucket_floor(side_ev(row, side), 0.10, 5.0), 2),
            round(bucket_floor(safe_float(row_value(row, "handicap_confidence", 0.0)), 0.10), 2),
        ]
    elif template.bucket == "cover_margin_quality":
        other = "away" if side == "home" else "home"
        parts = [
            round(bucket_floor(cover_prob(row, side) - cover_prob(row, other), 0.10, 2.0), 2),
            round(bucket_floor(safe_float(row_value(row, "quality_score", 0.0)), 0.10), 2),
        ]
    else:
        parts = [
            round(bucket_floor(side_ev(row, side), 0.10, 5.0), 2),
            round(bucket_floor(cover_prob(row, side), 0.10), 2),
        ]
    return json.dumps([template.provider, side, template.bucket, *parts], separators=(",", ":"))


def reliability_base_side(row: Mapping[str, Any], template: ReliabilityTemplate) -> str:
    side = provider_side(row, template.provider)
    if side not in SIDES:
        return ""
    features = side_features(row, side)
    if features["ev"] < template.min_ev:
        return ""
    if features["confidence"] < template.min_confidence:
        return ""
    return side


def prediction_for_candidate(
    row: Mapping[str, Any],
    candidate: Candidate,
    reliability_counts: Mapping[str, Mapping[str, int]] | None = None,
) -> tuple[str, str]:
    if isinstance(candidate, GateTemplate):
        return gate_side(row, candidate), "static_gate"

    side = reliability_base_side(row, candidate)
    if side not in SIDES:
        return "", "rolling_reliability"
    key = reliability_bucket_key(row, side, candidate)
    counts = reliability_counts.get(key, {}) if reliability_counts is not None else {}
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    if actions < candidate.min_history:
        return "", "rolling_reliability"
    if hits / actions < candidate.min_hit_rate:
        return "", "rolling_reliability"
    return side, "rolling_reliability"


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    actual = actual_side(row)
    return 1 if side in SIDES and actual == side else 0


def roi_for(row: Mapping[str, Any], side: str, stake_pct: float = DEFAULT_STAKE_PCT) -> float:
    actual = actual_side(row)
    if side not in SIDES or actual not in {"home", "away", "push"}:
        return 0.0
    if actual == "push":
        return 0.0
    stake_units = stake_pct / 100.0
    odds = side_odds(row, side)
    if side == actual:
        return stake_units * (odds - 1.0) if odds > 1.0 else 0.0
    return -stake_units


def empty_stats() -> dict[str, float | int]:
    return {
        "sample_count": 0,
        "action_count": 0,
        "hit_count": 0,
        "total_roi": 0.0,
    }


def update_stats(stats: dict[str, float | int], row: Mapping[str, Any], side: str) -> None:
    if not actual_side(row):
        return
    stats["sample_count"] = int(stats["sample_count"]) + 1
    if side not in SIDES:
        return
    stats["action_count"] = int(stats["action_count"]) + 1
    stats["hit_count"] = int(stats["hit_count"]) + hit_for(row, side)
    stats["total_roi"] = safe_float(stats["total_roi"]) + roi_for(row, side)


def wilson_interval(hit_count: int, action_count: int, z: float = 1.959963984540054) -> dict[str, float]:
    if action_count <= 0:
        return {"low": 0.0, "high": 0.0}
    p = hit_count / action_count
    denominator = 1.0 + z * z / action_count
    center = (p + z * z / (2.0 * action_count)) / denominator
    half_width = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * action_count)) / action_count) / denominator
    return {"low": max(center - half_width, 0.0), "high": min(center + half_width, 1.0)}


def metrics_from_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    total_roi = round(safe_float(stats.get("total_roi")), 4)
    hit_rate = hit_count / action_count if action_count else 0.0
    action_share = action_count / sample_count if sample_count else 0.0
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "watch_count": max(sample_count - action_count, 0),
        "hit_count": hit_count,
        "hit_rate": hit_rate,
        "hit_rate_pct": round(hit_rate * 100.0, 2),
        "hit_rate_wilson_95": wilson_interval(hit_count, action_count),
        "action_share": action_share,
        "action_share_pct": round(action_share * 100.0, 2),
        "total_roi": total_roi,
        "roi_on_stake": round(total_roi / (action_count * DEFAULT_STAKE_PCT / 100.0), 4) if action_count else 0.0,
    }


def candidate_score(metrics: Mapping[str, Any], target_hit_rate: float, min_action_share: float) -> tuple[float, ...]:
    if int(metrics.get("action_count", 0) or 0) <= 0:
        return (-999.0, 0.0, 0.0, 0.0, 0.0)
    hit_rate = safe_float(metrics.get("hit_rate"))
    action_share = safe_float(metrics.get("action_share"))
    ci = metrics.get("hit_rate_wilson_95", {})
    ci_low = safe_float(ci.get("low") if isinstance(ci, Mapping) else 0.0)
    penalty = max(target_hit_rate - hit_rate, 0.0) * 2.0 + max(min_action_share - action_share, 0.0)
    return (-penalty, ci_low, hit_rate, safe_float(metrics.get("roi_on_stake")), action_share)


def profile48_distance(metrics: Mapping[str, Any]) -> float:
    return abs(PROFILE48_REFERENCE_HIT_RATE - safe_float(metrics.get("hit_rate"))) + abs(
        PROFILE48_REFERENCE_ACTION_SHARE - safe_float(metrics.get("action_share"))
    )


def summarize_frontier_item(item: Mapping[str, Any]) -> dict[str, Any]:
    metrics = item.get("metrics", {}) if isinstance(item.get("metrics"), Mapping) else {}
    return {
        "section": str(item.get("section", "") or ""),
        "name": str(item.get("name", "") or ""),
        "family": str(item.get("family", "") or ""),
        "metrics": metrics,
        "profile48_gap": {
            "hit_rate_pct_points": round((safe_float(metrics.get("hit_rate")) - PROFILE48_REFERENCE_HIT_RATE) * 100.0, 2),
            "action_share_pct_points": round(
                (safe_float(metrics.get("action_share")) - PROFILE48_REFERENCE_ACTION_SHARE) * 100.0,
                2,
            ),
            "distance": round(profile48_distance(metrics), 4),
        },
    }


def best_by_predicate(
    items: Iterable[Mapping[str, Any]],
    predicate: Any,
    score: Any,
) -> dict[str, Any]:
    selected = [item for item in items if predicate(item.get("metrics", {}) if isinstance(item, Mapping) else {})]
    if not selected:
        return {}
    return summarize_frontier_item(max(selected, key=score))


def build_frontier(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [
        item
        for item in candidates
        if isinstance(item.get("metrics"), Mapping)
        and int(item["metrics"].get("action_count", 0) or 0) > 0
    ]
    metric = lambda item: item.get("metrics", {}) if isinstance(item.get("metrics"), Mapping) else {}
    return {
        "profile48_reference": {
            "description": "Saved #48 current map is a non-future-valid reference, not a deployable target.",
            "hit_rate_pct": round(PROFILE48_REFERENCE_HIT_RATE * 100.0, 2),
            "action_share_pct": round(PROFILE48_REFERENCE_ACTION_SHARE * 100.0, 2),
        },
        "closest_to_profile48_shape": best_by_predicate(
            valid,
            lambda metrics: safe_float(metrics.get("action_share")) >= 0.55,
            lambda item: (
                -profile48_distance(metric(item)),
                safe_float(metric(item).get("hit_rate")),
                safe_float(metric(item).get("roi_on_stake")),
            ),
        ),
        "best_hit_rate_with_60pct_actions": best_by_predicate(
            valid,
            lambda metrics: safe_float(metrics.get("action_share")) >= 0.60,
            lambda item: (
                safe_float(metric(item).get("hit_rate")),
                safe_float(metric(item).get("action_share")),
                safe_float(metric(item).get("roi_on_stake")),
            ),
        ),
        "best_hit_rate_with_68pct_actions": best_by_predicate(
            valid,
            lambda metrics: safe_float(metrics.get("action_share")) >= 0.68,
            lambda item: (
                safe_float(metric(item).get("hit_rate")),
                safe_float(metric(item).get("roi_on_stake")),
                safe_float(metric(item).get("action_share")),
            ),
        ),
        "best_roi_with_60pct_actions": best_by_predicate(
            valid,
            lambda metrics: safe_float(metrics.get("action_share")) >= 0.60,
            lambda item: (
                safe_float(metric(item).get("roi_on_stake")),
                safe_float(metric(item).get("hit_rate")),
                safe_float(metric(item).get("action_share")),
            ),
        ),
    }


def gate_templates() -> list[GateTemplate]:
    providers = ("ev_best", "cover_best", "ev_cover_blend")
    templates: list[GateTemplate] = []
    for provider in providers:
        for min_ev in (-0.03, 0.0, 0.03, 0.08):
            for min_cover in (0.50, 0.54, 0.58, 0.64):
                for min_margin in (-1.0, 0.0, 0.12):
                    for min_confidence in (0.0, 0.62, 0.78):
                        for min_quality in (0.0, 0.70):
                            for max_odds in (2.20, 10.0):
                                for max_abs_line in (1.50, 5.0):
                                    name = (
                                        f"gate|{provider}|ev{min_ev:.2f}|cover{min_cover:.2f}"
                                        f"|margin{min_margin:.2f}|conf{min_confidence:.2f}"
                                        f"|q{min_quality:.2f}|odds{max_odds:.1f}"
                                        f"|line{max_abs_line:.2f}|sideany"
                                    )
                                    templates.append(
                                        GateTemplate(
                                            name,
                                            provider,
                                            min_ev,
                                            min_cover,
                                            min_margin,
                                            min_confidence,
                                            min_quality,
                                            max_odds,
                                            max_abs_line,
                                            "",
                                        )
                                    )
    return templates


def reliability_templates() -> list[ReliabilityTemplate]:
    templates: list[ReliabilityTemplate] = []
    for provider in ("ev_best", "cover_best", "ev_cover_blend"):
        for bucket in ("line_ev_conf", "cover_margin_quality", "ev_cover"):
            for min_history in (6, 10, 15, 20):
                for min_hit_rate in (0.55, 0.60, 0.65, 0.70):
                    for min_ev in (-0.03, 0.0, 0.03):
                        for min_confidence in (0.0, 0.58, 0.70):
                            name = (
                                f"reliability|{provider}|{bucket}|n{min_history}"
                                f"|h{min_hit_rate:.2f}|ev{min_ev:.2f}|conf{min_confidence:.2f}"
                            )
                            templates.append(
                                ReliabilityTemplate(
                                    name,
                                    provider,
                                    bucket,
                                    min_history,
                                    min_hit_rate,
                                    min_ev,
                                    min_confidence,
                                )
                            )
    return templates


@contextmanager
def runtime_rows(rows: list[Mapping[str, Any]]):
    token = _RUNTIME_ROWS.set(rows)
    try:
        yield
    finally:
        _RUNTIME_ROWS.reset(token)


def load_rows() -> list[dict[str, Any]]:
    runtime_rows_override = _RUNTIME_ROWS.get()
    if runtime_rows_override is not None:
        return [dict(row) for row in runtime_rows_override]
    repo.init_db()
    rows = [dict(row) for row in repo.list_backtest_rows(limit=None)]
    return [
        row
        for row in rows
        if str(row_value(row, "issue", "") or "").strip()
        and actual_side(row) in {"home", "away", "push"}
    ]


def select_best_candidate(
    candidate_stats: Mapping[str, Mapping[str, Any]],
    candidates: Mapping[str, Candidate],
    *,
    min_past_actions: int,
    target_hit_rate: float,
    min_action_share: float,
) -> Candidate | None:
    ranked: list[tuple[tuple[float, ...], str]] = []
    for name, stats in candidate_stats.items():
        metrics = metrics_from_stats(stats)
        if int(metrics["action_count"]) < min_past_actions:
            continue
        ranked.append((candidate_score(metrics, target_hit_rate, min_action_share), name))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    return candidates[ranked[0][1]]


def update_reliability_counts(
    counts_by_name: dict[str, dict[str, dict[str, int]]],
    candidates: Iterable[ReliabilityTemplate],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away", "push"}:
            continue
        for candidate in candidates:
            side = reliability_base_side(row, candidate)
            if side not in SIDES:
                continue
            key = reliability_bucket_key(row, side, candidate)
            counts = counts_by_name[candidate.name].setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit_for(row, side)


def predictions_for_candidate_walk_forward(
    groups: list[tuple[str, list[Mapping[str, Any]]]],
    candidate: Candidate,
) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    reliability_counts: dict[str, dict[str, int]] = {}
    reliability_candidates = [candidate] if isinstance(candidate, ReliabilityTemplate) else []
    counts_by_name = {candidate.name: reliability_counts} if isinstance(candidate, ReliabilityTemplate) else {}
    for _issue, issue_rows in groups:
        counts = reliability_counts if isinstance(candidate, ReliabilityTemplate) else {}
        for row in issue_rows:
            side, family = prediction_for_candidate(row, candidate, counts)
            predictions.append(prediction_row(row, side, candidate.name, family))
        if reliability_candidates:
            update_reliability_counts(counts_by_name, reliability_candidates, issue_rows)
    return predictions


def evaluate_walk_forward(
    rows: list[Mapping[str, Any]],
    *,
    target_hit_rate: float,
    min_action_share: float,
    min_train_samples: int,
    top_n: int,
    include_predictions: bool,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    candidates_list: list[Candidate] = [*gate_templates(), *reliability_templates()]
    candidates = {candidate.name: candidate for candidate in candidates_list}
    reliability_list = [candidate for candidate in candidates_list if isinstance(candidate, ReliabilityTemplate)]
    reliability_counts: dict[str, dict[str, dict[str, int]]] = {
        candidate.name: {} for candidate in reliability_list
    }
    candidate_stats: dict[str, dict[str, float | int]] = {
        candidate.name: empty_stats() for candidate in candidates_list
    }
    online_stats = empty_stats()
    online_issue_summaries: list[dict[str, Any]] = []
    online_predictions: list[dict[str, Any]] = []
    best_candidate_predictions: list[dict[str, Any]] = []
    train_samples = 0

    for issue, issue_rows in groups:
        selected = select_best_candidate(
            candidate_stats,
            candidates,
            min_past_actions=min_train_samples,
            target_hit_rate=target_hit_rate,
            min_action_share=min_action_share,
        )
        selected_issue_stats = empty_stats()

        for name, candidate in candidates.items():
            counts = reliability_counts.get(name, {})
            for row in issue_rows:
                side, family = prediction_for_candidate(row, candidate, counts)
                update_stats(candidate_stats[name], row, side)
                if selected is not None and name == selected.name:
                    update_stats(online_stats, row, side)
                    update_stats(selected_issue_stats, row, side)
                    if include_predictions:
                        online_predictions.append(prediction_row(row, side, selected.name, family))

        if selected is not None:
            online_issue_summaries.append(
                {
                    "issue": issue,
                    "selected_candidate": selected.name,
                    "train_samples_before_issue": train_samples,
                    "metrics": metrics_from_stats(selected_issue_stats),
                }
            )

        update_reliability_counts(reliability_counts, reliability_list, issue_rows)
        train_samples += len(issue_rows)

    ranked = []
    for candidate in candidates_list:
        metrics = metrics_from_stats(candidate_stats[candidate.name])
        ranked.append(
            {
                "name": candidate.name,
                "family": "rolling_reliability" if isinstance(candidate, ReliabilityTemplate) else "static_gate",
                "template": candidate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best = ranked[0] if ranked else {}
    if include_predictions and best:
        best_candidate = candidates[str(best["name"])]
        best_candidate_predictions = predictions_for_candidate_walk_forward(groups, best_candidate)

    best_by_family: dict[str, dict[str, Any]] = {}
    for family in ("static_gate", "rolling_reliability"):
        item = next((candidate for candidate in ranked if candidate["family"] == family), None)
        if item is not None:
            best_by_family[family] = item

    return {
        "summary": {
            "sample_count": len(rows),
            "issue_count": len(groups),
            "candidate_count": len(candidates_list),
            "target_hit_rate": target_hit_rate,
            "min_action_share": min_action_share,
            "min_train_samples": min_train_samples,
            "leakage_guards": [
                "No legacy_* probability fields are read by candidate logic.",
                "No match_id is used in provider, gate, reliability bucket, or candidate selection.",
                "Human/arbiter review status flags are excluded from categorical features.",
                "Selected handicap side is always produced from pre-match odds, cover probabilities, EV, confidence, and quality fields.",
                "Side-success labels are fit only from earlier issues before scoring the current issue.",
                "Settled handicap result is used only for previous-issue reliability statistics and final validation metrics.",
            ],
        },
        "best_candidate": best,
        "top_candidates": ranked[:top_n],
        "best_by_family": best_by_family,
        "online_selection": {
            "description": "Before each issue, select the candidate with the best prior walk-forward record only; then predict the current issue.",
            "metrics": metrics_from_stats(online_stats),
            "issue_summaries": online_issue_summaries,
            "predictions": online_predictions,
        },
        "best_candidate_predictions": best_candidate_predictions,
    }


LOGISTIC_FEATURES = (
    "line",
    "initial_line",
    "line_move",
    "home_cover",
    "away_cover",
    "cover_diff",
    "home_ev",
    "away_ev",
    "ev_diff",
    "confidence",
    "quality",
    "home_odds",
    "away_odds",
    "odds_diff",
    "final_home_prob",
    "final_away_prob",
    "final_diff",
    "market_home_prob",
    "market_away_prob",
    "market_diff",
    "rating_diff",
    "recent_ppg_diff",
    "split_ppg_diff",
    "absence_impact_diff",
    "rest_days_diff",
    "schedule_load_diff",
    "h2h_edge",
)

TEXT_FEATURE_DIM = 48
CATEGORICAL_FEATURE_DIM = 192
TEXT_FIELDS = (
    "market_value_summary",
    "analysis_recent_form_home",
    "analysis_recent_form_away",
    "analysis_home_away_form",
    "analysis_head_to_head_summary",
    "injury_or_lineup_notes",
    "motivation_or_schedule_notes",
    "european_odds_movement_summary",
    "asian_handicap_summary",
    "betting_ratio_summary",
    "betting_heat_summary",
    "collected_sources",
    "collection_quality_summary",
)
CATEGORICAL_FIELDS = (
    "league",
    "home_team",
    "away_team",
    "predicted_score_status",
    "predicted_score_model_name",
)

BAYES_FEATURES = (
    "line25",
    "initial_line25",
    "line_move10",
    "coverdiff10",
    "evdiff10",
    "conf10",
    "quality10",
    "homeodds20",
    "awayodds20",
    "finaldiff10",
    "marketdiff10",
    "ratingdiff50",
    "recentppgdiff25",
    "splitppgdiff25",
    "absencediff25",
    "restdiff1",
    "schedulediff25",
    "h2h25",
)


@dataclass(frozen=True)
class LogisticGate:
    name: str
    min_model_prob: float
    min_ev: float
    min_confidence: float
    max_abs_line: float


@dataclass(frozen=True)
class KnnGate:
    name: str
    k: int
    min_neighbor_prob: float
    min_ev: float
    min_confidence: float
    max_abs_line: float


@dataclass(frozen=True)
class BayesGate:
    name: str
    min_model_prob: float
    min_ev: float
    min_confidence: float
    max_abs_line: float
    min_feature_support: int


@dataclass(frozen=True)
class EntityGate:
    name: str
    min_model_prob: float
    min_ev: float
    min_confidence: float
    max_abs_line: float
    min_entity_support: int


@dataclass(frozen=True)
class EnsembleGate:
    name: str
    min_signal_count: int
    min_model_prob: float
    min_ev: float
    min_confidence: float
    max_abs_line: float


@dataclass(frozen=True)
class QuotaGate:
    name: str
    quota_share: float
    min_ev: float
    min_confidence: float
    score_mode: str
    model_kind: str = "base"


@dataclass(frozen=True)
class HybridFillGate:
    name: str
    base_quota_share: float
    fill_quota_share: float
    base_min_ev: float
    fill_min_ev: float
    base_min_confidence: float
    fill_min_confidence: float
    base_score_mode: str
    fill_score_mode: str


def logistic_feature_vector(row: Mapping[str, Any]) -> list[float]:
    line = safe_float(row_value(row, "handicap_line", 0.0))
    initial_line = safe_float(row_value(row, "handicap_initial_line", 0.0))
    home_odds = side_odds(row, "home")
    away_odds = side_odds(row, "away")
    final_home = safe_float(row_value(row, "final_home_prob", 0.0))
    final_away = safe_float(row_value(row, "final_away_prob", 0.0))
    market_home = safe_float(row_value(row, "market_home_prob", 0.0))
    market_away = safe_float(row_value(row, "market_away_prob", 0.0))
    return [
        line,
        initial_line,
        line - initial_line,
        cover_prob(row, "home"),
        cover_prob(row, "away"),
        cover_prob(row, "home") - cover_prob(row, "away"),
        side_ev(row, "home"),
        side_ev(row, "away"),
        side_ev(row, "home") - side_ev(row, "away"),
        safe_float(row_value(row, "handicap_confidence", 0.0)),
        safe_float(row_value(row, "quality_score", 0.0)),
        home_odds,
        away_odds,
        home_odds - away_odds,
        final_home,
        final_away,
        final_home - final_away,
        market_home,
        market_away,
        market_home - market_away,
        safe_float(row_value(row, "home_rating", 0.0)) - safe_float(row_value(row, "away_rating", 0.0)),
        safe_float(row_value(row, "recent_home_ppg", 0.0)) - safe_float(row_value(row, "recent_away_ppg", 0.0)),
        safe_float(row_value(row, "home_split_ppg", 0.0)) - safe_float(row_value(row, "away_split_ppg", 0.0)),
        safe_float(row_value(row, "away_absence_impact", 0.0)) - safe_float(row_value(row, "home_absence_impact", 0.0)),
        safe_float(row_value(row, "rest_days_home", 0.0)) - safe_float(row_value(row, "rest_days_away", 0.0)),
        safe_float(row_value(row, "schedule_load_away", 0.0)) - safe_float(row_value(row, "schedule_load_home", 0.0)),
        safe_float(row_value(row, "h2h_edge", 0.0)),
    ]


def poly_feature_vector(row: Mapping[str, Any]) -> list[float]:
    base = dict(zip(LOGISTIC_FEATURES, logistic_feature_vector(row)))
    extras = [
        abs(base["line"]),
        abs(base["line_move"]),
        abs(base["cover_diff"]),
        abs(base["ev_diff"]),
        base["line"] * base["cover_diff"],
        base["line"] * base["ev_diff"],
        base["cover_diff"] * base["confidence"],
        base["ev_diff"] * base["confidence"],
        base["quality"] * base["confidence"],
        base["market_diff"] * base["final_diff"],
        base["rating_diff"] * base["line"],
        base["recent_ppg_diff"] * base["cover_diff"],
        base["split_ppg_diff"] * base["cover_diff"],
        base["absence_impact_diff"] * base["confidence"],
        base["h2h_edge"] * base["cover_diff"],
    ]
    return list(base.values()) + extras


def text_feature_vector(row: Mapping[str, Any]) -> list[float]:
    values = [0.0] * TEXT_FEATURE_DIM
    parts = [str(row_value(row, field, "") or "") for field in TEXT_FIELDS]
    text = " ".join(part for part in parts if part)
    if not text:
        return values
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
    for token in tokens:
        if len(token) > 18:
            # Long Chinese fragments often come from punctuation-free summaries;
            # use overlapping short chunks so feature hashing stays local.
            chunks = [token[index : index + 6] for index in range(0, len(token), 3)]
        else:
            chunks = [token]
        for chunk in chunks:
            if not chunk:
                continue
            values[stable_bucket_index(chunk, TEXT_FEATURE_DIM)] += 1.0
    norm = math.sqrt(sum(value * value for value in values))
    if norm > 0:
        values = [value / norm for value in values]
    return values


def stable_bucket_index(token: str, size: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % size


def text_augmented_feature_vector(row: Mapping[str, Any]) -> list[float]:
    if isinstance(row, dict):
        cached = row.get("_text_augmented_features")
        if isinstance(cached, list):
            return cached
        values = logistic_feature_vector(row) + text_feature_vector(row)
        row["_text_augmented_features"] = values
        return values
    return logistic_feature_vector(row) + text_feature_vector(row)


def categorical_feature_vector(row: Mapping[str, Any], *, include_derived: bool = True) -> list[float]:
    values = [0.0] * CATEGORICAL_FEATURE_DIM
    tokens: list[str] = []
    for field in CATEGORICAL_FIELDS:
        raw = str(row_value(row, field, "") or "").strip()
        if not raw:
            continue
        tokens.append(f"{field}={raw.lower()}")
    if not include_derived:
        for token in tokens:
            values[stable_bucket_index(token, CATEGORICAL_FEATURE_DIM)] += 1.0
        norm = math.sqrt(sum(value * value for value in values))
        if norm > 0:
            values = [value / norm for value in values]
        return values
    league = str(row_value(row, "league", "") or "").strip().lower()
    home_team = str(row_value(row, "home_team", "") or "").strip().lower()
    away_team = str(row_value(row, "away_team", "") or "").strip().lower()
    line_bucket = round(bucket_floor(safe_float(row_value(row, "handicap_line", 0.0)), 0.25, 5.0), 2)
    initial_line_bucket = round(bucket_floor(safe_float(row_value(row, "handicap_initial_line", 0.0)), 0.25, 5.0), 2)
    cover_diff_bucket = round(bucket_floor(cover_prob(row, "home") - cover_prob(row, "away"), 0.10, 2.0), 2)
    ev_diff_bucket = round(bucket_floor(side_ev(row, "home") - side_ev(row, "away"), 0.10, 5.0), 2)
    confidence_bucket = round(bucket_floor(safe_float(row_value(row, "handicap_confidence", 0.0)), 0.10), 2)
    quality_bucket = round(bucket_floor(safe_float(row_value(row, "quality_score", 0.0)), 0.10), 2)
    match_time = str(row_value(row, "match_time", "") or "").strip()
    if match_time:
        normalized_time = match_time.replace("/", "-")
        try:
            match_dt = datetime.fromisoformat(normalized_time)
            tokens.append(f"match_month={match_dt.month:02d}")
            tokens.append(f"match_hour={match_dt.hour:02d}")
            tokens.append(f"match_weekday={match_dt.weekday()}")
        except ValueError:
            tokens.append(f"match_time_prefix={normalized_time[:7].lower()}")
    tokens.extend(
        [
            f"line25={line_bucket}",
            f"initial_line25={initial_line_bucket}",
            f"coverdiff10={cover_diff_bucket}",
            f"evdiff10={ev_diff_bucket}",
            f"conf10={confidence_bucket}",
            f"quality10={quality_bucket}",
        ]
    )
    if league:
        tokens.extend(
            [
                f"league_line={league}|{line_bucket}",
                f"league_initial_line={league}|{initial_line_bucket}",
                f"league_coverdiff={league}|{cover_diff_bucket}",
                f"league_evdiff={league}|{ev_diff_bucket}",
                f"league_conf={league}|{confidence_bucket}",
            ]
        )
    if home_team and league:
        tokens.append(f"league_home_team={league}|{home_team}")
    if away_team and league:
        tokens.append(f"league_away_team={league}|{away_team}")
    if home_team and away_team:
        tokens.append(f"team_pair={home_team}|{away_team}")
    for token in tokens:
        values[stable_bucket_index(token, CATEGORICAL_FEATURE_DIM)] += 1.0
    norm = math.sqrt(sum(value * value for value in values))
    if norm > 0:
        values = [value / norm for value in values]
    return values


def categorical_augmented_feature_vector(row: Mapping[str, Any]) -> list[float]:
    if isinstance(row, dict):
        cached = row.get("_categorical_augmented_features")
        if isinstance(cached, list):
            return cached
        values = logistic_feature_vector(row) + categorical_feature_vector(row)
        row["_categorical_augmented_features"] = values
        return values
    return logistic_feature_vector(row) + categorical_feature_vector(row)


def categorical_plain_augmented_feature_vector(row: Mapping[str, Any]) -> list[float]:
    if isinstance(row, dict):
        cached = row.get("_categorical_plain_augmented_features")
        if isinstance(cached, list):
            return cached
        values = logistic_feature_vector(row) + categorical_feature_vector(row, include_derived=False)
        row["_categorical_plain_augmented_features"] = values
        return values
    return logistic_feature_vector(row) + categorical_feature_vector(row, include_derived=False)


def categorical_only_feature_vector(row: Mapping[str, Any]) -> list[float]:
    if isinstance(row, dict):
        cached = row.get("_categorical_only_features")
        if isinstance(cached, list):
            return cached
        values = categorical_feature_vector(row, include_derived=False)
        row["_categorical_only_features"] = values
        return values
    return categorical_feature_vector(row, include_derived=False)


def side_success_numeric_vector(row: Mapping[str, Any], side: str) -> list[float]:
    other = "away" if side == "home" else "home"
    side_sign = 1.0 if side == "home" else -1.0
    line = safe_float(row_value(row, "handicap_line", 0.0))
    initial_line = safe_float(row_value(row, "handicap_initial_line", 0.0))
    final_side = safe_float(row_value(row, f"final_{side}_prob", 0.0))
    final_other = safe_float(row_value(row, f"final_{other}_prob", 0.0))
    market_side = safe_float(row_value(row, f"market_{side}_prob", 0.0))
    market_other = safe_float(row_value(row, f"market_{other}_prob", 0.0))
    rating_diff = safe_float(row_value(row, "home_rating", 0.0)) - safe_float(row_value(row, "away_rating", 0.0))
    recent_diff = safe_float(row_value(row, "recent_home_ppg", 0.0)) - safe_float(row_value(row, "recent_away_ppg", 0.0))
    split_diff = safe_float(row_value(row, "home_split_ppg", 0.0)) - safe_float(row_value(row, "away_split_ppg", 0.0))
    absence_diff = safe_float(row_value(row, "away_absence_impact", 0.0)) - safe_float(row_value(row, "home_absence_impact", 0.0))
    rest_diff = safe_float(row_value(row, "rest_days_home", 0.0)) - safe_float(row_value(row, "rest_days_away", 0.0))
    schedule_diff = safe_float(row_value(row, "schedule_load_away", 0.0)) - safe_float(row_value(row, "schedule_load_home", 0.0))
    h2h_edge = safe_float(row_value(row, "h2h_edge", 0.0))
    return [
        side_sign,
        side_sign * line,
        side_sign * initial_line,
        side_sign * (line - initial_line),
        cover_prob(row, side),
        cover_prob(row, other),
        cover_prob(row, side) - cover_prob(row, other),
        side_ev(row, side),
        side_ev(row, other),
        side_ev(row, side) - side_ev(row, other),
        safe_float(row_value(row, "handicap_confidence", 0.0)),
        safe_float(row_value(row, "quality_score", 0.0)),
        side_odds(row, side),
        side_odds(row, other),
        side_odds(row, side) - side_odds(row, other),
        final_side,
        final_other,
        final_side - final_other,
        market_side,
        market_other,
        market_side - market_other,
        side_sign * rating_diff,
        side_sign * recent_diff,
        side_sign * split_diff,
        side_sign * absence_diff,
        side_sign * rest_diff,
        side_sign * schedule_diff,
        side_sign * h2h_edge,
    ]


def side_success_feature_vector(row: Mapping[str, Any], side: str) -> list[float]:
    values = side_success_numeric_vector(row, side) + categorical_only_feature_vector(row)
    values.append(1.0 if side == "home" else 0.0)
    values.append(1.0 if side == "away" else 0.0)
    return values


def logistic_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        features.append(logistic_feature_vector(row))
        labels.append(1.0 if actual == "home" else 0.0)
    if not features:
        return np.zeros((0, len(LOGISTIC_FEATURES))), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def text_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        features.append(text_augmented_feature_vector(row))
        labels.append(1.0 if actual == "home" else 0.0)
    if not features:
        return np.zeros((0, len(LOGISTIC_FEATURES) + TEXT_FEATURE_DIM)), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def categorical_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        features.append(categorical_augmented_feature_vector(row))
        labels.append(1.0 if actual == "home" else 0.0)
    if not features:
        return np.zeros((0, len(LOGISTIC_FEATURES) + CATEGORICAL_FEATURE_DIM)), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def categorical_plain_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        features.append(categorical_plain_augmented_feature_vector(row))
        labels.append(1.0 if actual == "home" else 0.0)
    if not features:
        return np.zeros((0, len(LOGISTIC_FEATURES) + CATEGORICAL_FEATURE_DIM)), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def categorical_only_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        features.append(categorical_only_feature_vector(row))
        labels.append(1.0 if actual == "home" else 0.0)
    if np is None:
        return features, labels
    if not features:
        return np.zeros((0, CATEGORICAL_FEATURE_DIM)), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def side_success_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        for side in SIDES:
            features.append(side_success_feature_vector(row, side))
            labels.append(1.0 if actual == side else 0.0)
    if not features:
        return np.zeros((0, len(side_success_feature_vector({}, "home")))), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def poly_training_arrays(rows: Iterable[Mapping[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        features.append(poly_feature_vector(row))
        labels.append(1.0 if actual == "home" else 0.0)
    if not features:
        return np.zeros((0, len(LOGISTIC_FEATURES) + 15)), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def teacher_training_arrays(
    rows: Iterable[Mapping[str, Any]],
    side_map: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[float] = []
    for row in rows:
        side = str(side_map.get(str(row_value(row, "match_id", "") or ""), "") or "")
        if side not in SIDES:
            continue
        features.append(logistic_feature_vector(row))
        labels.append(1.0 if side == "home" else 0.0)
    if not features:
        return np.zeros((0, len(LOGISTIC_FEATURES))), np.zeros((0,))
    return np.asarray(features, dtype=float), np.asarray(labels, dtype=float)


def fit_binary_logistic(x: np.ndarray, y: np.ndarray, *, l2: float = 0.01) -> dict[str, Any] | None:
    if np is None:
        if len(y) < 40 or len(set(y)) < 2:
            return None
        feature_count = len(x[0]) if x else 0
        mean = [sum(row[index] for row in x) / len(x) for index in range(feature_count)]
        std: list[float] = []
        for index in range(feature_count):
            variance = sum((row[index] - mean[index]) ** 2 for row in x) / len(x)
            value = math.sqrt(variance)
            std.append(value if value >= 1e-6 else 1.0)
        normalized = [
            [1.0, *[(row[index] - mean[index]) / std[index] for index in range(feature_count)]]
            for row in x
        ]
        weights = [0.0 for _ in range(feature_count + 1)]
        learning_rate = 0.08
        for _ in range(450):
            gradients = [0.0 for _ in weights]
            for row, label in zip(normalized, y):
                logit = max(min(sum(value * weight for value, weight in zip(row, weights)), 30.0), -30.0)
                pred = 1.0 / (1.0 + math.exp(-logit))
                error = pred - label
                for index, value in enumerate(row):
                    gradients[index] += value * error
            for index in range(len(weights)):
                gradients[index] /= len(y)
                if index > 0:
                    gradients[index] += l2 * weights[index]
                weights[index] -= learning_rate * gradients[index]
        return {"weights": weights, "mean": mean, "std": std}
    if len(y) < 40 or len(set(y.tolist())) < 2:
        return None
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    x = (x - mean) / std
    x = np.column_stack([np.ones(len(x)), x])
    weights = np.zeros(x.shape[1], dtype=float)
    learning_rate = 0.08
    for _ in range(450):
        logits = np.clip(x @ weights, -30.0, 30.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        gradient = (x.T @ (preds - y)) / len(y)
        gradient[1:] += l2 * weights[1:]
        weights -= learning_rate * gradient
    return {"weights": weights, "mean": mean, "std": std}


def fit_logistic_model(rows: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    x, y = logistic_training_arrays(rows)
    return fit_binary_logistic(x, y)


def fit_poly_logistic_model(rows: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    x, y = poly_training_arrays(rows)
    return fit_binary_logistic(x, y)


def fit_text_logistic_model(rows: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    x, y = text_training_arrays(rows)
    return fit_binary_logistic(x, y)


def fit_categorical_logistic_model(rows: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    x, y = categorical_training_arrays(rows)
    return fit_binary_logistic(x, y)


def fit_categorical_plain_logistic_model(rows: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    x, y = categorical_plain_training_arrays(rows)
    return fit_binary_logistic(x, y)


def fit_categorical_only_logistic_model(rows: list[Mapping[str, Any]], *, l2: float = 0.01) -> dict[str, Any] | None:
    x, y = categorical_only_training_arrays(rows)
    return fit_binary_logistic(x, y, l2=l2)


def fit_side_success_logistic_model(rows: list[Mapping[str, Any]], *, l2: float = 0.05) -> dict[str, Any] | None:
    x, y = side_success_training_arrays(rows)
    return fit_binary_logistic(x, y, l2=l2)


def gini_impurity(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = float(np.mean(labels))
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def fit_tree_node(
    x: np.ndarray,
    y: np.ndarray,
    *,
    depth: int,
    max_depth: int,
    min_leaf: int,
) -> dict[str, Any]:
    prob = float(np.mean(y)) if len(y) else 0.5
    node = {"prob": prob, "count": int(len(y))}
    if depth >= max_depth or len(y) < min_leaf * 2 or len(set(y.tolist())) < 2:
        return node

    parent_impurity = gini_impurity(y)
    best_gain = 0.0
    best_feature = -1
    best_threshold = 0.0
    best_left: np.ndarray | None = None
    best_right: np.ndarray | None = None
    for feature_index in range(x.shape[1]):
        values = x[:, feature_index]
        thresholds = np.unique(np.quantile(values, [0.2, 0.35, 0.5, 0.65, 0.8]))
        for threshold in thresholds:
            left = values <= threshold
            right = ~left
            left_count = int(np.sum(left))
            right_count = int(np.sum(right))
            if left_count < min_leaf or right_count < min_leaf:
                continue
            gain = parent_impurity - (
                left_count / len(y) * gini_impurity(y[left])
                + right_count / len(y) * gini_impurity(y[right])
            )
            if gain > best_gain:
                best_gain = float(gain)
                best_feature = feature_index
                best_threshold = float(threshold)
                best_left = left
                best_right = right
    if best_feature < 0 or best_left is None or best_right is None:
        return node
    node.update(
        {
            "feature": best_feature,
            "threshold": best_threshold,
            "left": fit_tree_node(
                x[best_left],
                y[best_left],
                depth=depth + 1,
                max_depth=max_depth,
                min_leaf=min_leaf,
            ),
            "right": fit_tree_node(
                x[best_right],
                y[best_right],
                depth=depth + 1,
                max_depth=max_depth,
                min_leaf=min_leaf,
            ),
        }
    )
    return node


def fit_tree_model(rows: list[Mapping[str, Any]], *, max_depth: int = 4, min_leaf: int = 18) -> dict[str, Any] | None:
    x, y = logistic_training_arrays(rows)
    if len(y) < min_leaf * 3 or len(set(y.tolist())) < 2:
        return None
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    x = (x - mean) / std
    return {
        "mean": mean,
        "std": std,
        "tree": fit_tree_node(x, y, depth=0, max_depth=max_depth, min_leaf=min_leaf),
    }


def tree_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    x = np.asarray(logistic_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    node = model["tree"]
    while isinstance(node, Mapping) and "feature" in node:
        feature = int(node["feature"])
        threshold = safe_float(node["threshold"])
        node = node["left"] if x[feature] <= threshold else node["right"]
    return safe_float(node.get("prob", 0.5) if isinstance(node, Mapping) else 0.5, 0.5)


def fit_teacher_model(rows: list[Mapping[str, Any]], side_map: Mapping[str, Any]) -> dict[str, Any] | None:
    x, y = teacher_training_arrays(rows, side_map)
    return fit_binary_logistic(x, y)


def logistic_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    x = np.asarray(logistic_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def poly_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    x = np.asarray(poly_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def text_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    x = np.asarray(text_augmented_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def categorical_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    x = np.asarray(categorical_augmented_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def categorical_plain_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    x = np.asarray(categorical_plain_augmented_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def categorical_only_predict_home(row: Mapping[str, Any], model: Mapping[str, Any]) -> float:
    if np is None:
        values = categorical_only_feature_vector(row)
        mean = model["mean"]
        std = model["std"]
        weights = model["weights"]
        normalized = [1.0, *[(values[index] - mean[index]) / std[index] for index in range(len(values))]]
        logit = max(min(sum(value * weight for value, weight in zip(normalized, weights)), 30.0), -30.0)
        return 1.0 / (1.0 + math.exp(-logit))
    x = np.asarray(categorical_only_feature_vector(row), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def side_success_predict(row: Mapping[str, Any], side: str, model: Mapping[str, Any]) -> float:
    x = np.asarray(side_success_feature_vector(row, side), dtype=float)
    x = (x - model["mean"]) / model["std"]
    x = np.concatenate([[1.0], x])
    logit = float(np.clip(x @ model["weights"], -30.0, 30.0))
    return 1.0 / (1.0 + math.exp(-logit))


def logistic_gates() -> list[LogisticGate]:
    gates: list[LogisticGate] = []
    for min_model_prob in (0.52, 0.55, 0.58, 0.62, 0.66):
        for min_ev in (-0.03, 0.0, 0.03, 0.08):
            for min_confidence in (0.0, 0.62, 0.78):
                for max_abs_line in (1.50, 5.0):
                    name = (
                        f"logistic|p{min_model_prob:.2f}|ev{min_ev:.2f}"
                        f"|conf{min_confidence:.2f}|line{max_abs_line:.2f}"
                    )
                    gates.append(LogisticGate(name, min_model_prob, min_ev, min_confidence, max_abs_line))
    return gates


def logistic_gate_side(row: Mapping[str, Any], model: Mapping[str, Any], gate: LogisticGate) -> str:
    p_home = logistic_predict_home(row, model)
    side = "home" if p_home >= 0.5 else "away"
    model_prob = p_home if side == "home" else 1.0 - p_home
    features = side_features(row, side)
    if model_prob < gate.min_model_prob:
        return ""
    if features["ev"] < gate.min_ev:
        return ""
    if features["confidence"] < gate.min_confidence:
        return ""
    if features["abs_line"] > gate.max_abs_line:
        return ""
    return side


def evaluate_online_logistic(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = logistic_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        model = fit_logistic_model(train_rows)
        if model is None:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        for gate in gates:
            for row in issue_rows:
                side = logistic_gate_side(row, model, gate)
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "online_logistic")
                    item["model_home_prob"] = round(logistic_predict_home(row, model), 6)
                    predictions_by_name[gate.name].append(item)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_logistic",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "feature_names": list(LOGISTIC_FEATURES),
        "note": "Each issue trains a fresh logistic model from earlier issues only; settled results from the current/future issue are not used for fitting.",
    }


def knn_gates() -> list[KnnGate]:
    gates: list[KnnGate] = []
    for k in (25, 50, 100, 200):
        for min_neighbor_prob in (0.52, 0.55, 0.58, 0.62, 0.66):
            for min_ev in (-0.03, 0.0, 0.03, 0.08):
                for min_confidence in (0.0, 0.62):
                    for max_abs_line in (1.50, 5.0):
                        name = (
                            f"knn|k{k}|p{min_neighbor_prob:.2f}|ev{min_ev:.2f}"
                            f"|conf{min_confidence:.2f}|line{max_abs_line:.2f}"
                        )
                        gates.append(KnnGate(name, k, min_neighbor_prob, min_ev, min_confidence, max_abs_line))
    return gates


def knn_probabilities_for_issue(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    *,
    max_k: int,
) -> list[dict[int, float]]:
    train_x, train_y = logistic_training_arrays(train_rows)
    if len(train_y) < max(40, max_k) or len(set(train_y.tolist())) < 2:
        return []
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-6] = 1.0
    train_x = (train_x - mean) / std
    outputs: list[dict[int, float]] = []
    for row in issue_rows:
        x = (np.asarray(logistic_feature_vector(row), dtype=float) - mean) / std
        distances = np.sum((train_x - x) ** 2, axis=1)
        order = np.argsort(distances)[:max_k]
        probs: dict[int, float] = {}
        for k in (25, 50, 100, 200):
            if k > len(order):
                continue
            idx = order[:k]
            probs[k] = float(np.mean(train_y[idx]))
        outputs.append(probs)
    return outputs


def knn_gate_side(row: Mapping[str, Any], p_home: float, gate: KnnGate) -> str:
    side = "home" if p_home >= 0.5 else "away"
    neighbor_prob = p_home if side == "home" else 1.0 - p_home
    features = side_features(row, side)
    if neighbor_prob < gate.min_neighbor_prob:
        return ""
    if features["ev"] < gate.min_ev:
        return ""
    if features["confidence"] < gate.min_confidence:
        return ""
    if features["abs_line"] > gate.max_abs_line:
        return ""
    return side


def evaluate_online_knn(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = knn_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        issue_probs = knn_probabilities_for_issue(train_rows, issue_rows, max_k=200)
        if not issue_probs:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "knn unavailable"})
            train_rows.extend(issue_rows)
            continue
        for gate in gates:
            for row, probs in zip(issue_rows, issue_probs):
                p_home = probs.get(gate.k)
                side = knn_gate_side(row, p_home, gate) if p_home is not None else ""
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "online_knn")
                    item["knn_home_prob"] = round(float(p_home), 6) if p_home is not None else 0.0
                    predictions_by_name[gate.name].append(item)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_knn",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "feature_names": list(LOGISTIC_FEATURES),
        "note": "Each issue uses nearest neighbors from earlier issues only; current/future settled results are not used.",
    }


def bayes_bucket_values(row: Mapping[str, Any]) -> dict[str, Any]:
    line = safe_float(row_value(row, "handicap_line", 0.0))
    initial_line = safe_float(row_value(row, "handicap_initial_line", 0.0))
    final_home = safe_float(row_value(row, "final_home_prob", 0.0))
    final_away = safe_float(row_value(row, "final_away_prob", 0.0))
    market_home = safe_float(row_value(row, "market_home_prob", 0.0))
    market_away = safe_float(row_value(row, "market_away_prob", 0.0))
    return {
        "line25": round(bucket_floor(line, 0.25, 5.0), 2),
        "initial_line25": round(bucket_floor(initial_line, 0.25, 5.0), 2),
        "line_move10": round(bucket_floor(line - initial_line, 0.10, 5.0), 2),
        "coverdiff10": round(bucket_floor(cover_prob(row, "home") - cover_prob(row, "away"), 0.10, 2.0), 2),
        "evdiff10": round(bucket_floor(side_ev(row, "home") - side_ev(row, "away"), 0.10, 5.0), 2),
        "conf10": round(bucket_floor(safe_float(row_value(row, "handicap_confidence", 0.0)), 0.10), 2),
        "quality10": round(bucket_floor(safe_float(row_value(row, "quality_score", 0.0)), 0.10), 2),
        "homeodds20": round(bucket_floor(side_odds(row, "home"), 0.20), 2),
        "awayodds20": round(bucket_floor(side_odds(row, "away"), 0.20), 2),
        "finaldiff10": round(bucket_floor(final_home - final_away, 0.10, 2.0), 2),
        "marketdiff10": round(bucket_floor(market_home - market_away, 0.10, 2.0), 2),
        "ratingdiff50": round(
            bucket_floor(
                safe_float(row_value(row, "home_rating", 0.0)) - safe_float(row_value(row, "away_rating", 0.0)),
                0.50,
                20.0,
            ),
            2,
        ),
        "recentppgdiff25": round(
            bucket_floor(
                safe_float(row_value(row, "recent_home_ppg", 0.0)) - safe_float(row_value(row, "recent_away_ppg", 0.0)),
                0.25,
                5.0,
            ),
            2,
        ),
        "splitppgdiff25": round(
            bucket_floor(
                safe_float(row_value(row, "home_split_ppg", 0.0)) - safe_float(row_value(row, "away_split_ppg", 0.0)),
                0.25,
                5.0,
            ),
            2,
        ),
        "absencediff25": round(
            bucket_floor(
                safe_float(row_value(row, "away_absence_impact", 0.0))
                - safe_float(row_value(row, "home_absence_impact", 0.0)),
                0.25,
                5.0,
            ),
            2,
        ),
        "restdiff1": round(
            bucket_floor(
                safe_float(row_value(row, "rest_days_home", 0.0)) - safe_float(row_value(row, "rest_days_away", 0.0)),
                1.0,
                30.0,
            ),
            2,
        ),
        "schedulediff25": round(
            bucket_floor(
                safe_float(row_value(row, "schedule_load_away", 0.0))
                - safe_float(row_value(row, "schedule_load_home", 0.0)),
                0.25,
                5.0,
            ),
            2,
        ),
        "h2h25": round(bucket_floor(safe_float(row_value(row, "h2h_edge", 0.0)), 0.25, 5.0), 2),
    }


def add_bayes_rows(
    counts: dict[str, dict[Any, dict[str, int]]],
    prior: dict[str, int],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        prior[actual] += 1
        values = bayes_bucket_values(row)
        for feature_name in BAYES_FEATURES:
            value = values.get(feature_name)
            item = counts.setdefault(feature_name, {}).setdefault(value, {"home": 0, "away": 0})
            item[actual] += 1


def bayes_predict_home(
    row: Mapping[str, Any],
    counts: Mapping[str, Mapping[Any, Mapping[str, int]]],
    prior: Mapping[str, int],
) -> tuple[float, int]:
    home_prior = int(prior.get("home", 0) or 0)
    away_prior = int(prior.get("away", 0) or 0)
    total_prior = home_prior + away_prior
    if total_prior <= 0:
        return 0.5, 0
    log_odds = math.log((home_prior + 1.0) / (away_prior + 1.0))
    support = 0
    values = bayes_bucket_values(row)
    for feature_name in BAYES_FEATURES:
        feature_counts = counts.get(feature_name, {})
        item = feature_counts.get(values.get(feature_name), {})
        home_count = int(item.get("home", 0) or 0) if isinstance(item, Mapping) else 0
        away_count = int(item.get("away", 0) or 0) if isinstance(item, Mapping) else 0
        feature_total = home_count + away_count
        if feature_total < 3:
            continue
        # Shrink sparse feature evidence so a tiny bucket cannot dominate the vote.
        weight = min(feature_total / 20.0, 1.0)
        log_odds += weight * math.log((home_count + 1.0) / (away_count + 1.0))
        support += feature_total
    prob = 1.0 / (1.0 + math.exp(-max(min(log_odds, 30.0), -30.0)))
    return prob, support


def bayes_gates() -> list[BayesGate]:
    gates: list[BayesGate] = []
    for min_model_prob in (0.52, 0.55, 0.58, 0.62, 0.66):
        for min_ev in (-0.03, 0.0, 0.03, 0.08):
            for min_confidence in (0.0, 0.62, 0.78):
                for max_abs_line in (1.50, 5.0):
                    for min_feature_support in (0, 20, 50, 100):
                        name = (
                            f"bayes|p{min_model_prob:.2f}|ev{min_ev:.2f}"
                            f"|conf{min_confidence:.2f}|line{max_abs_line:.2f}|support{min_feature_support}"
                        )
                        gates.append(
                            BayesGate(
                                name,
                                min_model_prob,
                                min_ev,
                                min_confidence,
                                max_abs_line,
                                min_feature_support,
                            )
                        )
    return gates


def bayes_gate_side(row: Mapping[str, Any], p_home: float, support: int, gate: BayesGate) -> str:
    side = "home" if p_home >= 0.5 else "away"
    model_prob = p_home if side == "home" else 1.0 - p_home
    features = side_features(row, side)
    if support < gate.min_feature_support:
        return ""
    if model_prob < gate.min_model_prob:
        return ""
    if features["ev"] < gate.min_ev:
        return ""
    if features["confidence"] < gate.min_confidence:
        return ""
    if features["abs_line"] > gate.max_abs_line:
        return ""
    return side


def evaluate_online_bayes(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = bayes_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    counts: dict[str, dict[Any, dict[str, int]]] = {}
    prior = {"home": 0, "away": 0}
    train_samples = 0
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if train_samples < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": train_samples, "reason": "below min_train_samples"})
            add_bayes_rows(counts, prior, issue_rows)
            train_samples += len(issue_rows)
            continue
        predictions = [bayes_predict_home(row, counts, prior) for row in issue_rows]
        for gate in gates:
            for row, (p_home, support) in zip(issue_rows, predictions):
                side = bayes_gate_side(row, p_home, support, gate)
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "online_bayes")
                    item["bayes_home_prob"] = round(p_home, 6)
                    item["bayes_feature_support"] = support
                    predictions_by_name[gate.name].append(item)
        add_bayes_rows(counts, prior, issue_rows)
        train_samples += len(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_bayes",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "feature_names": list(BAYES_FEATURES),
        "note": "Each issue uses feature-bucket likelihoods from earlier issues only; current/future settled results are not used.",
    }


def entity_line_key(row: Mapping[str, Any]) -> float:
    return round(bucket_floor(safe_float(row_value(row, "handicap_line", 0.0)), 0.25, 5.0), 2)


def add_pair_count(counts: dict[Any, dict[str, int]], key: Any, home_like: bool) -> None:
    item = counts.setdefault(key, {"home": 0, "away": 0})
    if home_like:
        item["home"] += 1
    else:
        item["away"] += 1


def add_binary_count(counts: dict[Any, dict[str, int]], key: Any, success: bool) -> None:
    item = counts.setdefault(key, {"success": 0, "fail": 0})
    if success:
        item["success"] += 1
    else:
        item["fail"] += 1


def add_entity_rows(
    counts: dict[str, dict[Any, dict[str, int]]],
    prior: dict[str, int],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    for row in rows:
        actual = actual_side(row)
        if actual not in {"home", "away"}:
            continue
        prior[actual] += 1
        league = str(row_value(row, "league", "") or "")
        line_key = entity_line_key(row)
        home_team = str(row_value(row, "home_team", "") or "")
        away_team = str(row_value(row, "away_team", "") or "")
        add_pair_count(counts.setdefault("league", {}), league, actual == "home")
        add_pair_count(counts.setdefault("line", {}), line_key, actual == "home")
        add_pair_count(counts.setdefault("league_line", {}), (league, line_key), actual == "home")
        if home_team:
            add_binary_count(counts.setdefault("home_team_home", {}), home_team, actual == "home")
        if away_team:
            add_binary_count(counts.setdefault("away_team_away", {}), away_team, actual == "away")


def pair_log_odds(item: Mapping[str, int], *, positive_is_home: bool = True) -> tuple[float, int]:
    home_count = int(item.get("home", 0) or 0)
    away_count = int(item.get("away", 0) or 0)
    total = home_count + away_count
    value = math.log((home_count + 1.0) / (away_count + 1.0))
    return (value if positive_is_home else -value), total


def binary_log_odds(item: Mapping[str, int], *, success_supports_home: bool) -> tuple[float, int]:
    success = int(item.get("success", 0) or 0)
    fail = int(item.get("fail", 0) or 0)
    total = success + fail
    value = math.log((success + 1.0) / (fail + 1.0))
    return (value if success_supports_home else -value), total


def entity_predict_home(
    row: Mapping[str, Any],
    counts: Mapping[str, Mapping[Any, Mapping[str, int]]],
    prior: Mapping[str, int],
) -> tuple[float, int]:
    home_prior = int(prior.get("home", 0) or 0)
    away_prior = int(prior.get("away", 0) or 0)
    if home_prior + away_prior <= 0:
        return 0.5, 0
    log_odds = math.log((home_prior + 1.0) / (away_prior + 1.0))
    support = 0
    evidence: list[tuple[float, int]] = []
    league = str(row_value(row, "league", "") or "")
    line_key = entity_line_key(row)
    home_team = str(row_value(row, "home_team", "") or "")
    away_team = str(row_value(row, "away_team", "") or "")

    for group, key in (
        ("league", league),
        ("line", line_key),
        ("league_line", (league, line_key)),
    ):
        item = counts.get(group, {}).get(key, {})
        if isinstance(item, Mapping):
            evidence.append(pair_log_odds(item))
    item = counts.get("home_team_home", {}).get(home_team, {})
    if isinstance(item, Mapping):
        evidence.append(binary_log_odds(item, success_supports_home=True))
    item = counts.get("away_team_away", {}).get(away_team, {})
    if isinstance(item, Mapping):
        evidence.append(binary_log_odds(item, success_supports_home=False))

    for value, total in evidence:
        if total < 2:
            continue
        weight = min(total / 12.0, 1.0)
        log_odds += weight * value
        support += total
    prob = 1.0 / (1.0 + math.exp(-max(min(log_odds, 30.0), -30.0)))
    return prob, support


def entity_gates() -> list[EntityGate]:
    gates: list[EntityGate] = []
    for min_model_prob in (0.52, 0.55, 0.58, 0.62, 0.66):
        for min_ev in (-0.03, 0.0, 0.03, 0.08):
            for min_confidence in (0.0, 0.62, 0.78):
                for max_abs_line in (1.50, 5.0):
                    for min_entity_support in (0, 10, 25, 50):
                        name = (
                            f"entity|p{min_model_prob:.2f}|ev{min_ev:.2f}"
                            f"|conf{min_confidence:.2f}|line{max_abs_line:.2f}|support{min_entity_support}"
                        )
                        gates.append(
                            EntityGate(
                                name,
                                min_model_prob,
                                min_ev,
                                min_confidence,
                                max_abs_line,
                                min_entity_support,
                            )
                        )
    return gates


def entity_gate_side(row: Mapping[str, Any], p_home: float, support: int, gate: EntityGate) -> str:
    side = "home" if p_home >= 0.5 else "away"
    model_prob = p_home if side == "home" else 1.0 - p_home
    features = side_features(row, side)
    if support < gate.min_entity_support:
        return ""
    if model_prob < gate.min_model_prob:
        return ""
    if features["ev"] < gate.min_ev:
        return ""
    if features["confidence"] < gate.min_confidence:
        return ""
    if features["abs_line"] > gate.max_abs_line:
        return ""
    return side


def evaluate_online_entity_history(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = entity_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    counts: dict[str, dict[Any, dict[str, int]]] = {}
    prior = {"home": 0, "away": 0}
    train_samples = 0
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if train_samples < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": train_samples, "reason": "below min_train_samples"})
            add_entity_rows(counts, prior, issue_rows)
            train_samples += len(issue_rows)
            continue
        predictions = [entity_predict_home(row, counts, prior) for row in issue_rows]
        for gate in gates:
            for row, (p_home, support) in zip(issue_rows, predictions):
                side = entity_gate_side(row, p_home, support, gate)
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "online_entity_history")
                    item["entity_home_prob"] = round(p_home, 6)
                    item["entity_support"] = support
                    predictions_by_name[gate.name].append(item)
        add_entity_rows(counts, prior, issue_rows)
        train_samples += len(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_entity_history",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "note": "Each issue uses earlier league, line-bucket, and team home/away cover history only.",
    }


def ensemble_gates() -> list[EnsembleGate]:
    gates: list[EnsembleGate] = []
    for min_signal_count in (3, 4, 5):
        for min_model_prob in (0.52, 0.55, 0.58, 0.62, 0.66):
            for min_ev in (-0.03, 0.0, 0.03, 0.08):
                for min_confidence in (0.0, 0.62, 0.78):
                    for max_abs_line in (1.50, 5.0):
                        name = (
                            f"ensemble|signals{min_signal_count}|p{min_model_prob:.2f}"
                            f"|ev{min_ev:.2f}|conf{min_confidence:.2f}|line{max_abs_line:.2f}"
                        )
                        gates.append(
                            EnsembleGate(
                                name,
                                min_signal_count,
                                min_model_prob,
                                min_ev,
                                min_confidence,
                                max_abs_line,
                            )
                        )
    return gates


def clamped_prob(value: float) -> float:
    return max(min(value, 0.99), 0.01)


def ensemble_signal_probs(
    row: Mapping[str, Any],
    *,
    logistic_model: Mapping[str, Any] | None,
    knn_prob: float | None,
    bayes_prob: float | None,
    entity_prob: float | None,
) -> list[float]:
    probs = [
        clamped_prob(cover_prob(row, "home")),
        clamped_prob((side_ev(row, "home") - side_ev(row, "away") + 2.0) / 4.0),
    ]
    if logistic_model is not None:
        probs.append(clamped_prob(logistic_predict_home(row, logistic_model)))
    if knn_prob is not None:
        probs.append(clamped_prob(knn_prob))
    if bayes_prob is not None:
        probs.append(clamped_prob(bayes_prob))
    if entity_prob is not None:
        probs.append(clamped_prob(entity_prob))
    return probs


def ensemble_side(row: Mapping[str, Any], probs: list[float], gate: EnsembleGate) -> str:
    if len(probs) < gate.min_signal_count:
        return ""
    votes_home = sum(1 for prob in probs if prob >= 0.5)
    votes_away = len(probs) - votes_home
    if votes_home == votes_away:
        return ""
    side = "home" if votes_home > votes_away else "away"
    side_probs = [prob if side == "home" else 1.0 - prob for prob in probs]
    model_prob = sum(side_probs) / len(side_probs)
    features = side_features(row, side)
    if model_prob < gate.min_model_prob:
        return ""
    if features["ev"] < gate.min_ev:
        return ""
    if features["confidence"] < gate.min_confidence:
        return ""
    if features["abs_line"] > gate.max_abs_line:
        return ""
    return side


def evaluate_online_ensemble(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = ensemble_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    bayes_counts: dict[str, dict[Any, dict[str, int]]] = {}
    bayes_prior = {"home": 0, "away": 0}
    entity_counts: dict[str, dict[Any, dict[str, int]]] = {}
    entity_prior = {"home": 0, "away": 0}
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            add_bayes_rows(bayes_counts, bayes_prior, issue_rows)
            add_entity_rows(entity_counts, entity_prior, issue_rows)
            train_rows.extend(issue_rows)
            continue

        logistic_model = fit_logistic_model(train_rows)
        knn_probs_by_row = knn_probabilities_for_issue(train_rows, issue_rows, max_k=50)
        if not knn_probs_by_row:
            knn_probs_by_row = [{} for _row in issue_rows]
        prepared: list[tuple[Mapping[str, Any], list[float], float, int, float, int]] = []
        for row, knn_probs in zip(issue_rows, knn_probs_by_row):
            bayes_prob, bayes_support = bayes_predict_home(row, bayes_counts, bayes_prior)
            entity_prob, entity_support = entity_predict_home(row, entity_counts, entity_prior)
            probs = ensemble_signal_probs(
                row,
                logistic_model=logistic_model,
                knn_prob=knn_probs.get(50),
                bayes_prob=bayes_prob,
                entity_prob=entity_prob,
            )
            prepared.append((row, probs, bayes_prob, bayes_support, entity_prob, entity_support))

        for gate in gates:
            for row, probs, bayes_prob, bayes_support, entity_prob, entity_support in prepared:
                side = ensemble_side(row, probs, gate)
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "online_ensemble")
                    item["ensemble_signal_count"] = len(probs)
                    item["ensemble_home_prob_mean"] = round(sum(probs) / len(probs), 6) if probs else 0.0
                    item["bayes_home_prob"] = round(bayes_prob, 6)
                    item["bayes_feature_support"] = bayes_support
                    item["entity_home_prob"] = round(entity_prob, 6)
                    item["entity_support"] = entity_support
                    predictions_by_name[gate.name].append(item)

        add_bayes_rows(bayes_counts, bayes_prior, issue_rows)
        add_entity_rows(entity_counts, entity_prior, issue_rows)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_ensemble",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "note": "Each issue combines pre-match EV/cover signals with logistic, KNN, Bayes, and entity models trained only on earlier issues.",
    }


def quota_gates(model_kind: str = "base") -> list[QuotaGate]:
    gates: list[QuotaGate] = []
    if (
        model_kind in {"categorical", "categorical_plain"}
        or model_kind in CATEGORICAL_ONLY_L2_BY_KIND
        or model_kind in SIDE_SUCCESS_L2_BY_KIND
    ):
        if model_kind.endswith("_micro"):
            quota_values = (0.605, 0.610, 0.615, 0.620, 0.625, 0.630, 0.635, 0.640, 0.645)
            ev_values = (-0.20, -0.15, -0.10)
            confidence_values = (0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.51)
            score_modes = ("prob", "prob_ev_light", "prob_cover_ev_light")
        elif model_kind.endswith("_fine"):
            quota_values = (
                0.58,
                0.60,
                0.61,
                0.62,
                0.63,
                0.64,
                0.65,
                0.66,
                0.68,
                0.70,
                0.72,
                0.74,
                0.76,
                0.78,
            )
            ev_values = (-0.20, -0.15, -0.12, -0.10, -0.08, -0.05)
            confidence_values = (0.0, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55)
            score_modes = (
                "prob",
                "prob_ev",
                "prob_ev_light",
                "prob_ev_heavy",
                "prob_cover",
                "prob_cover_heavy",
                "prob_cover_ev",
                "prob_cover_ev_light",
                "prob_cover_ev_heavy",
            )
        else:
            quota_values = (0.55, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.74, 0.76, 0.80, 0.85, 0.90)
            ev_values = (-0.20, -0.15, -0.12, -0.10, -0.08, -0.05, -0.03, 0.0, 0.03)
            confidence_values = (0.0, 0.45, 0.50, 0.55, 0.62)
            score_modes = ("prob", "prob_ev", "prob_cover_ev")
    elif model_kind == "text":
        quota_values = (0.55, 0.65, 0.70)
        ev_values = (-0.03, 0.0, 0.03)
        confidence_values = (0.0, 0.62)
        score_modes = ("prob_ev", "prob_cover_ev")
    else:
        quota_values = (0.45, 0.55, 0.60, 0.65, 0.70)
        ev_values = (-0.03, 0.0, 0.03, 0.08)
        confidence_values = (0.0, 0.62, 0.78)
        score_modes = ("prob", "prob_ev", "prob_cover_ev")
    for quota_share in quota_values:
        for min_ev in ev_values:
            for min_confidence in confidence_values:
                for score_mode in score_modes:
                    quota_label = f"{quota_share:.3f}" if model_kind.endswith("_micro") else f"{quota_share:.2f}"
                    name = f"quota_{model_kind}|q{quota_label}|ev{min_ev:.2f}|conf{min_confidence:.2f}|{score_mode}"
                    gates.append(QuotaGate(name, quota_share, min_ev, min_confidence, score_mode, model_kind))
    return gates


def quota_candidate_score(row: Mapping[str, Any], p_home: float, gate: QuotaGate) -> tuple[float, str]:
    side = "home" if p_home >= 0.5 else "away"
    side_prob = p_home if side == "home" else 1.0 - p_home
    features = side_features(row, side)
    if features["ev"] < gate.min_ev:
        return (-999.0, "")
    if features["confidence"] < gate.min_confidence:
        return (-999.0, "")
    confidence_edge = abs(side_prob - 0.5)
    ev_component = max(features["ev"], -0.20)
    cover_component = max(features["margin"], -0.50)
    if gate.score_mode == "prob_ev":
        score = confidence_edge + 0.35 * ev_component
    elif gate.score_mode == "prob_ev_light":
        score = confidence_edge + 0.18 * ev_component
    elif gate.score_mode == "prob_ev_heavy":
        score = confidence_edge + 0.55 * ev_component
    elif gate.score_mode == "prob_cover":
        score = confidence_edge + 0.30 * cover_component
    elif gate.score_mode == "prob_cover_heavy":
        score = confidence_edge + 0.50 * cover_component
    elif gate.score_mode == "prob_cover_ev":
        score = confidence_edge + 0.25 * ev_component + 0.20 * cover_component
    elif gate.score_mode == "prob_cover_ev_light":
        score = confidence_edge + 0.15 * ev_component + 0.12 * cover_component
    elif gate.score_mode == "prob_cover_ev_heavy":
        score = confidence_edge + 0.35 * ev_component + 0.35 * cover_component
    else:
        score = confidence_edge
    return score, side


def side_success_quota_candidate_score(
    row: Mapping[str, Any],
    side_probs: Mapping[str, float],
    gate: QuotaGate,
) -> tuple[float, str]:
    home_prob = safe_float(side_probs.get("home"))
    away_prob = safe_float(side_probs.get("away"))
    side = "home" if home_prob >= away_prob else "away"
    side_prob = home_prob if side == "home" else away_prob
    features = side_features(row, side)
    if features["ev"] < gate.min_ev:
        return (-999.0, "")
    if features["confidence"] < gate.min_confidence:
        return (-999.0, "")
    confidence_edge = max(side_prob - 0.5, 0.0)
    ev_component = max(features["ev"], -0.20)
    cover_component = max(features["margin"], -0.50)
    if gate.score_mode == "prob_ev":
        score = confidence_edge + 0.35 * ev_component
    elif gate.score_mode == "prob_ev_light":
        score = confidence_edge + 0.18 * ev_component
    elif gate.score_mode == "prob_ev_heavy":
        score = confidence_edge + 0.55 * ev_component
    elif gate.score_mode == "prob_cover":
        score = confidence_edge + 0.30 * cover_component
    elif gate.score_mode == "prob_cover_heavy":
        score = confidence_edge + 0.50 * cover_component
    elif gate.score_mode == "prob_cover_ev":
        score = confidence_edge + 0.25 * ev_component + 0.20 * cover_component
    elif gate.score_mode == "prob_cover_ev_light":
        score = confidence_edge + 0.15 * ev_component + 0.12 * cover_component
    elif gate.score_mode == "prob_cover_ev_heavy":
        score = confidence_edge + 0.35 * ev_component + 0.35 * cover_component
    else:
        score = confidence_edge
    return score, side


def evaluate_online_quota_logistic(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
    model_kind: str = "base",
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = quota_gates(model_kind)
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        if model_kind == "poly":
            model = fit_poly_logistic_model(train_rows)
        elif model_kind == "text":
            model = fit_text_logistic_model(train_rows)
        elif model_kind == "categorical":
            model = fit_categorical_logistic_model(train_rows)
        elif model_kind == "categorical_plain":
            model = fit_categorical_plain_logistic_model(train_rows)
        elif model_kind in CATEGORICAL_ONLY_L2_BY_KIND:
            model = fit_categorical_only_logistic_model(train_rows, l2=CATEGORICAL_ONLY_L2_BY_KIND[model_kind])
        elif model_kind in SIDE_SUCCESS_L2_BY_KIND:
            model = fit_side_success_logistic_model(train_rows, l2=SIDE_SUCCESS_L2_BY_KIND[model_kind])
        elif model_kind == "tree":
            model = fit_tree_model(train_rows)
        else:
            model = fit_logistic_model(train_rows)
        if model is None:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue

        if model_kind == "poly":
            predict_home = poly_predict_home
        elif model_kind == "text":
            predict_home = text_predict_home
        elif model_kind == "categorical":
            predict_home = categorical_predict_home
        elif model_kind == "categorical_plain":
            predict_home = categorical_plain_predict_home
        elif model_kind in CATEGORICAL_ONLY_L2_BY_KIND:
            predict_home = categorical_only_predict_home
        elif model_kind == "tree":
            predict_home = tree_predict_home
        else:
            predict_home = logistic_predict_home
        p_home_by_match = {} if model_kind in SIDE_SUCCESS_L2_BY_KIND else {id(row): predict_home(row, model) for row in issue_rows}
        side_probs_by_match = (
            {
                id(row): {
                    "home": side_success_predict(row, "home", model),
                    "away": side_success_predict(row, "away", model),
                }
                for row in issue_rows
            }
            if model_kind in SIDE_SUCCESS_L2_BY_KIND
            else {}
        )
        for gate in gates:
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                if model_kind in SIDE_SUCCESS_L2_BY_KIND:
                    score, side = side_success_quota_candidate_score(row, side_probs_by_match[id(row)], gate)
                else:
                    score, side = quota_candidate_score(row, p_home_by_match[id(row)], gate)
                if side:
                    scored.append((score, -row_index, row, side))
            scored.sort(reverse=True)
            quota_count = math.ceil(len(issue_rows) * gate.quota_share)
            selected = {id(row): side for _score, _neg_index, row, side in scored[:quota_count]}
            for row in issue_rows:
                side = selected.get(id(row), "")
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, f"online_{model_kind}_quota_logistic")
                    if model_kind in SIDE_SUCCESS_L2_BY_KIND:
                        item["quota_model_home_prob"] = round(side_probs_by_match[id(row)]["home"], 6)
                        item["quota_model_away_prob"] = round(side_probs_by_match[id(row)]["away"], 6)
                    else:
                        item["quota_model_home_prob"] = round(p_home_by_match[id(row)], 6)
                    predictions_by_name[gate.name].append(item)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_quota_logistic",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "note": f"Each issue trains {model_kind} logistic on earlier issues, ranks current issue matches by pre-match model/EV signals, and selects a fixed quota.",
    }


def hybrid_fill_gates() -> list[HybridFillGate]:
    gates: list[HybridFillGate] = []
    for base_quota in (0.62, 0.63):
        for fill_quota in (0.64, 0.66, 0.68, 0.70):
            for fill_confidence in (0.48, 0.50, 0.55):
                for fill_score_mode in ("prob", "prob_cover_ev_light", "prob_cover_ev"):
                    name = (
                        "hybrid_fill|base_l2_015_fine"
                        f"|bq{base_quota:.2f}|bev-0.20|bconf0.48|bprob"
                        "|fill_l2_050_fine"
                        f"|fq{fill_quota:.2f}|fev-0.20|fconf{fill_confidence:.2f}|{fill_score_mode}"
                    )
                    gates.append(
                        HybridFillGate(
                            name=name,
                            base_quota_share=base_quota,
                            fill_quota_share=fill_quota,
                            base_min_ev=-0.20,
                            fill_min_ev=-0.20,
                            base_min_confidence=0.48,
                            fill_min_confidence=fill_confidence,
                            base_score_mode="prob",
                            fill_score_mode=fill_score_mode,
                        )
                    )
    return gates


def evaluate_online_hybrid_fill(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    gates = hybrid_fill_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        if len(train_rows) < min_train_samples:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        base_model = fit_categorical_only_logistic_model(train_rows, l2=CATEGORICAL_ONLY_L2_BY_KIND["categorical_only_l2_015_fine"])
        fill_model = fit_categorical_only_logistic_model(train_rows, l2=CATEGORICAL_ONLY_L2_BY_KIND["categorical_only_l2_050_fine"])
        if base_model is None or fill_model is None:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue

        base_prob_by_match = {id(row): categorical_only_predict_home(row, base_model) for row in issue_rows}
        fill_prob_by_match = {id(row): categorical_only_predict_home(row, fill_model) for row in issue_rows}
        for gate in gates:
            base_gate = QuotaGate(
                gate.name + "|base",
                gate.base_quota_share,
                gate.base_min_ev,
                gate.base_min_confidence,
                gate.base_score_mode,
                "categorical_only_l2_015_fine",
            )
            fill_gate = QuotaGate(
                gate.name + "|fill",
                gate.fill_quota_share,
                gate.fill_min_ev,
                gate.fill_min_confidence,
                gate.fill_score_mode,
                "categorical_only_l2_050_fine",
            )
            base_scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                score, side = quota_candidate_score(row, base_prob_by_match[id(row)], base_gate)
                if side:
                    base_scored.append((score, -row_index, row, side))
            base_scored.sort(reverse=True)
            base_count = math.ceil(len(issue_rows) * gate.base_quota_share)
            selected: dict[int, str] = {
                id(row): side for _score, _neg_index, row, side in base_scored[:base_count]
            }
            selected_stage: dict[int, str] = {row_id: "base" for row_id in selected}

            target_count = math.ceil(len(issue_rows) * gate.fill_quota_share)
            if len(selected) < target_count:
                fill_scored: list[tuple[float, int, Mapping[str, Any], str]] = []
                for row_index, row in enumerate(issue_rows):
                    if id(row) in selected:
                        continue
                    score, side = quota_candidate_score(row, fill_prob_by_match[id(row)], fill_gate)
                    if side:
                        fill_scored.append((score, -row_index, row, side))
                fill_scored.sort(reverse=True)
                for _score, _neg_index, row, side in fill_scored[: max(target_count - len(selected), 0)]:
                    selected[id(row)] = side
                    selected_stage[id(row)] = "fill"

            for row in issue_rows:
                side = selected.get(id(row), "")
                update_stats(stats_by_name[gate.name], row, side)
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "online_hybrid_fill")
                    item["hybrid_stage"] = selected_stage.get(id(row), "")
                    item["base_model_home_prob"] = round(base_prob_by_match[id(row)], 6)
                    item["fill_model_home_prob"] = round(fill_prob_by_match[id(row)], 6)
                    predictions_by_name[gate.name].append(item)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        ranked.append(
            {
                "name": gate.name,
                "family": "online_hybrid_fill",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "note": "Each issue first selects a high-hit categorical-only base quota, then fills remaining coverage from a higher-coverage categorical-only model using only pre-match scores.",
    }


def profile48_current_side_map() -> dict[str, str]:
    profile = repo.get_learning_profile(48)
    if profile is None:
        return {}
    try:
        params = json.loads(str(profile["threshold_params"] or "{}"))
    except json.JSONDecodeError:
        return {}
    strategy = params.get("target_strategy", {}) if isinstance(params, Mapping) else {}
    side_map = strategy.get("current_side_by_match_id", {}) if isinstance(strategy, Mapping) else {}
    if not isinstance(side_map, Mapping):
        return {}
    return {
        str(match_id): str(side)
        for match_id, side in side_map.items()
        if str(side) in SIDES
    }


def profile48_current_map_metrics(rows: list[Mapping[str, Any]], side_map: Mapping[str, str]) -> dict[str, Any]:
    stats = empty_stats()
    mapped_count = 0
    for row in rows:
        side = side_map.get(str(row_value(row, "match_id", "") or ""), "")
        if side in SIDES:
            mapped_count += 1
        update_stats(stats, row, side)
    metrics = metrics_from_stats(stats)
    metrics["mapped_count"] = mapped_count
    metrics["note"] = "This is the saved #48 current_side_by_match_id stream, not a future-regenerable predictor."
    return metrics


def evaluate_profile48_teacher_imitation(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_predictions: bool,
    top_n: int,
) -> dict[str, Any]:
    side_map = profile48_current_side_map()
    if not side_map:
        return {"available": False, "reason": "profile #48 current_side_by_match_id missing"}
    groups = rows_by_issue(rows)
    gates = logistic_gates()
    stats_by_name = {gate.name: empty_stats() for gate in gates}
    teacher_agreement_by_name = {
        gate.name: {"teacher_mapped": 0, "teacher_actions": 0, "teacher_agree": 0}
        for gate in gates
    }
    predictions_by_name: dict[str, list[dict[str, Any]]] = {gate.name: [] for gate in gates}
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []

    for issue, issue_rows in groups:
        train_teacher_rows = [
            row
            for row in train_rows
            if side_map.get(str(row_value(row, "match_id", "") or ""), "") in SIDES
        ]
        if len(train_teacher_rows) < min_train_samples:
            skipped_issues.append(
                {
                    "issue": issue,
                    "train_teacher_samples": len(train_teacher_rows),
                    "reason": "below min_train_samples",
                }
            )
            train_rows.extend(issue_rows)
            continue
        model = fit_teacher_model(train_rows, side_map)
        if model is None:
            skipped_issues.append({"issue": issue, "train_teacher_samples": len(train_teacher_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        for gate in gates:
            agreement = teacher_agreement_by_name[gate.name]
            for row in issue_rows:
                side = logistic_gate_side(row, model, gate)
                update_stats(stats_by_name[gate.name], row, side)
                teacher_side = side_map.get(str(row_value(row, "match_id", "") or ""), "")
                if teacher_side in SIDES:
                    agreement["teacher_mapped"] += 1
                    if side in SIDES:
                        agreement["teacher_actions"] += 1
                        if side == teacher_side:
                            agreement["teacher_agree"] += 1
                if include_predictions:
                    item = prediction_row(row, side, gate.name, "profile48_teacher_logistic")
                    item["teacher_side"] = teacher_side
                    item["teacher_agree"] = int(bool(side and teacher_side and side == teacher_side))
                    item["teacher_home_prob"] = round(logistic_predict_home(row, model), 6)
                    predictions_by_name[gate.name].append(item)
        train_rows.extend(issue_rows)

    ranked: list[dict[str, Any]] = []
    for gate in gates:
        metrics = metrics_from_stats(stats_by_name[gate.name])
        agreement = teacher_agreement_by_name[gate.name]
        teacher_actions = int(agreement["teacher_actions"])
        metrics["teacher_mapped_count"] = int(agreement["teacher_mapped"])
        metrics["teacher_action_count"] = teacher_actions
        metrics["teacher_agreement_count"] = int(agreement["teacher_agree"])
        metrics["teacher_agreement_rate"] = (
            int(agreement["teacher_agree"]) / teacher_actions if teacher_actions else 0.0
        )
        ranked.append(
            {
                "name": gate.name,
                "family": "profile48_teacher_logistic",
                "template": gate.__dict__,
                "metrics": metrics,
                "score": list(candidate_score(metrics, target_hit_rate, min_action_share)),
            }
        )
    ranked.sort(key=lambda item: tuple(item["score"]), reverse=True)
    best_name = str(ranked[0]["name"]) if ranked else ""
    return {
        "available": True,
        "saved_current_map_metrics": profile48_current_map_metrics(rows, side_map),
        "best_candidate": ranked[0] if ranked else {},
        "top_candidates": ranked[:top_n],
        "best_predictions": predictions_by_name.get(best_name, []) if include_predictions else [],
        "skipped_issues": skipped_issues,
        "note": "The teacher label is #48 current_side_by_match_id from previous issues only during fitting. match_id is not used as a prediction feature.",
    }


def prediction_row(row: Mapping[str, Any], side: str, candidate_name: str, family: str) -> dict[str, Any]:
    return {
        "issue": str(row_value(row, "issue", "") or ""),
        "match_id": str(row_value(row, "match_id", "") or ""),
        "league": str(row_value(row, "league", "") or ""),
        "home_team": str(row_value(row, "home_team", "") or ""),
        "away_team": str(row_value(row, "away_team", "") or ""),
        "candidate": candidate_name,
        "family": family,
        "recommended_side": side,
        "actual_handicap_result": actual_side(row),
        "hit": hit_for(row, side) if side else 0,
        "roi_delta": round(roi_for(row, side), 6) if side else 0.0,
        "handicap_line": safe_float(row_value(row, "handicap_line", 0.0)),
        "handicap_home_cover_prob": cover_prob(row, "home"),
        "handicap_away_cover_prob": cover_prob(row, "away"),
        "home_ev": round(side_ev(row, "home"), 6),
        "away_ev": round(side_ev(row, "away"), 6),
        "handicap_confidence": safe_float(row_value(row, "handicap_confidence", 0.0)),
        "quality_score": safe_float(row_value(row, "quality_score", 0.0)),
    }


def write_predictions_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(__file__).resolve().parent / f"current_only_handicap_strategy_report_{timestamp}.json"


def run(
    *,
    output_path: Path,
    predictions_path: Path | None,
    target_hit_rate: float,
    min_action_share: float,
    min_train_samples: int,
    top_n: int,
    include_predictions: bool,
) -> dict[str, Any]:
    rows = load_rows()
    walk_forward = evaluate_walk_forward(
        rows,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        min_train_samples=min_train_samples,
        top_n=top_n,
        include_predictions=include_predictions,
    )
    online_logistic = evaluate_online_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    online_knn = evaluate_online_knn(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    online_bayes = evaluate_online_bayes(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    online_entity = evaluate_online_entity_history(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    online_ensemble = evaluate_online_ensemble(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    online_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="base",
    )
    online_poly_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="poly",
    )
    online_tree_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="tree",
    )
    online_text_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="text",
    )
    online_categorical_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="categorical",
    )
    online_categorical_plain_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="categorical_plain",
    )
    online_categorical_only_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="categorical_only",
    )
    online_categorical_only_loose_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="categorical_only_loose",
    )
    online_categorical_only_strong_quota = evaluate_online_quota_logistic(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
        model_kind="categorical_only_strong",
    )
    extra_categorical_only_l2_reports: dict[str, dict[str, Any]] = {}
    base_categorical_only_kinds = {"categorical_only_loose", "categorical_only", "categorical_only_strong"}
    for model_kind in [
        key for key in CATEGORICAL_ONLY_L2_BY_KIND
        if key not in base_categorical_only_kinds
    ]:
        extra_categorical_only_l2_reports[model_kind] = evaluate_online_quota_logistic(
            rows,
            min_train_samples=min_train_samples,
            target_hit_rate=target_hit_rate,
            min_action_share=min_action_share,
            include_predictions=include_predictions,
            top_n=top_n,
            model_kind=model_kind,
        )
    side_success_reports: dict[str, dict[str, Any]] = {}
    for model_kind in SIDE_SUCCESS_L2_BY_KIND:
        side_success_reports[model_kind] = evaluate_online_quota_logistic(
            rows,
            min_train_samples=min_train_samples,
            target_hit_rate=target_hit_rate,
            min_action_share=min_action_share,
            include_predictions=include_predictions,
            top_n=top_n,
            model_kind=model_kind,
        )
    online_hybrid_fill = evaluate_online_hybrid_fill(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    teacher_imitation = evaluate_profile48_teacher_imitation(
        rows,
        min_train_samples=min_train_samples,
        target_hit_rate=target_hit_rate,
        min_action_share=min_action_share,
        include_predictions=include_predictions,
        top_n=top_n,
    )
    sections = [
        ("static_or_reliability", walk_forward.get("best_candidate", {}), walk_forward.get("best_candidate_predictions", [])),
        ("online_logistic", online_logistic.get("best_candidate", {}), online_logistic.get("best_predictions", [])),
        ("online_knn", online_knn.get("best_candidate", {}), online_knn.get("best_predictions", [])),
        ("online_bayes", online_bayes.get("best_candidate", {}), online_bayes.get("best_predictions", [])),
        ("online_entity_history", online_entity.get("best_candidate", {}), online_entity.get("best_predictions", [])),
        ("online_ensemble", online_ensemble.get("best_candidate", {}), online_ensemble.get("best_predictions", [])),
        ("online_quota_logistic", online_quota.get("best_candidate", {}), online_quota.get("best_predictions", [])),
        ("online_poly_quota_logistic", online_poly_quota.get("best_candidate", {}), online_poly_quota.get("best_predictions", [])),
        ("online_tree_quota_logistic", online_tree_quota.get("best_candidate", {}), online_tree_quota.get("best_predictions", [])),
        ("online_text_quota_logistic", online_text_quota.get("best_candidate", {}), online_text_quota.get("best_predictions", [])),
        (
            "online_categorical_quota_logistic",
            online_categorical_quota.get("best_candidate", {}),
            online_categorical_quota.get("best_predictions", []),
        ),
        (
            "online_categorical_plain_quota_logistic",
            online_categorical_plain_quota.get("best_candidate", {}),
            online_categorical_plain_quota.get("best_predictions", []),
        ),
        (
            "online_categorical_only_quota_logistic",
            online_categorical_only_quota.get("best_candidate", {}),
            online_categorical_only_quota.get("best_predictions", []),
        ),
        (
            "online_categorical_only_loose_quota_logistic",
            online_categorical_only_loose_quota.get("best_candidate", {}),
            online_categorical_only_loose_quota.get("best_predictions", []),
        ),
        (
            "online_categorical_only_strong_quota_logistic",
            online_categorical_only_strong_quota.get("best_candidate", {}),
            online_categorical_only_strong_quota.get("best_predictions", []),
        ),
        (
            "online_hybrid_fill",
            online_hybrid_fill.get("best_candidate", {}),
            online_hybrid_fill.get("best_predictions", []),
        ),
        (
            "profile48_teacher_imitation",
            teacher_imitation.get("best_candidate", {}) if isinstance(teacher_imitation, Mapping) else {},
            teacher_imitation.get("best_predictions", []) if isinstance(teacher_imitation, Mapping) else [],
        ),
    ]
    for model_kind, section_report in extra_categorical_only_l2_reports.items():
        sections.insert(
            -1,
            (
                f"online_{model_kind}_quota_logistic",
                section_report.get("best_candidate", {}),
                section_report.get("best_predictions", []),
            ),
        )
    for model_kind, section_report in side_success_reports.items():
        sections.insert(
            -1,
            (
                f"online_{model_kind}_quota_logistic",
                section_report.get("best_candidate", {}),
                section_report.get("best_predictions", []),
            ),
        )
    overall_candidates: list[dict[str, Any]] = []
    predictions_by_overall_name: dict[str, list[Mapping[str, Any]]] = {}
    for section_name, candidate, predictions in sections:
        if not isinstance(candidate, Mapping) or not candidate:
            continue
        item = {
            "section": section_name,
            "name": str(candidate.get("name", "") or ""),
            "family": str(candidate.get("family", "") or section_name),
            "metrics": candidate.get("metrics", {}),
            "score": list(candidate_score(candidate.get("metrics", {}), target_hit_rate, min_action_share)),
        }
        overall_candidates.append(item)
        predictions_by_overall_name[f"{section_name}:{item['name']}"] = list(predictions)
    overall_candidates.sort(key=lambda item: tuple(item["score"]), reverse=True)
    top_candidate_sources: list[tuple[str, Any]] = [
        ("static_or_reliability", walk_forward.get("top_candidates", [])),
        ("online_logistic", online_logistic.get("top_candidates", [])),
        ("online_knn", online_knn.get("top_candidates", [])),
        ("online_bayes", online_bayes.get("top_candidates", [])),
        ("online_entity_history", online_entity.get("top_candidates", [])),
        ("online_ensemble", online_ensemble.get("top_candidates", [])),
        ("online_quota_logistic", online_quota.get("top_candidates", [])),
        ("online_poly_quota_logistic", online_poly_quota.get("top_candidates", [])),
        ("online_tree_quota_logistic", online_tree_quota.get("top_candidates", [])),
        ("online_text_quota_logistic", online_text_quota.get("top_candidates", [])),
        ("online_categorical_quota_logistic", online_categorical_quota.get("top_candidates", [])),
        ("online_categorical_plain_quota_logistic", online_categorical_plain_quota.get("top_candidates", [])),
        ("online_categorical_only_quota_logistic", online_categorical_only_quota.get("top_candidates", [])),
        ("online_categorical_only_loose_quota_logistic", online_categorical_only_loose_quota.get("top_candidates", [])),
        ("online_categorical_only_strong_quota_logistic", online_categorical_only_strong_quota.get("top_candidates", [])),
        ("online_hybrid_fill", online_hybrid_fill.get("top_candidates", [])),
        (
            "profile48_teacher_imitation",
            teacher_imitation.get("top_candidates", []) if isinstance(teacher_imitation, Mapping) else [],
        ),
    ]
    for model_kind, section_report in extra_categorical_only_l2_reports.items():
        top_candidate_sources.insert(-1, (f"online_{model_kind}_quota_logistic", section_report.get("top_candidates", [])))
    for model_kind, section_report in side_success_reports.items():
        top_candidate_sources.insert(-1, (f"online_{model_kind}_quota_logistic", section_report.get("top_candidates", [])))
    frontier_candidates: list[dict[str, Any]] = []
    seen_frontier_keys: set[tuple[str, str]] = set()
    for section_name, candidates in top_candidate_sources:
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            key = (section_name, str(candidate.get("name", "") or ""))
            if key in seen_frontier_keys:
                continue
            seen_frontier_keys.add(key)
            frontier_candidates.append(
                {
                    "section": section_name,
                    "name": str(candidate.get("name", "") or ""),
                    "family": str(candidate.get("family", "") or section_name),
                    "metrics": candidate.get("metrics", {}),
                }
            )
    overall_best_key = (
        f"{overall_candidates[0]['section']}:{overall_candidates[0]['name']}"
        if overall_candidates
        else ""
    )
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": {
            "description": "Current-only handicap strategy search. Directions come from pre-match providers; historical settled results are used only to score prior issues and validate candidates.",
            "provider_families": ["ev_best", "cover_best", "ev_cover_blend"],
            "candidate_families": [
                "static_gate",
                "rolling_reliability",
                "online_logistic",
                "online_knn",
                "online_bayes",
                "online_entity_history",
                "online_ensemble",
                "online_quota_logistic",
                "online_poly_quota_logistic",
                "online_tree_quota_logistic",
                "online_text_quota_logistic",
                "online_categorical_quota_logistic",
                "online_categorical_plain_quota_logistic",
                "online_categorical_only_quota_logistic",
                "online_categorical_only_loose_quota_logistic",
                "online_categorical_only_strong_quota_logistic",
                *[
                    f"online_{model_kind}_quota_logistic"
                    for model_kind in extra_categorical_only_l2_reports
                ],
                *[
                    f"online_{model_kind}_quota_logistic"
                    for model_kind in side_success_reports
                ],
                "online_hybrid_fill",
                "profile48_teacher_logistic",
            ],
            "stake_pct": DEFAULT_STAKE_PCT,
        },
        "overall_comparison": {
            "best": overall_candidates[0] if overall_candidates else {},
            "ranked": overall_candidates,
            "frontier": build_frontier(frontier_candidates),
            "note": "Ranked by the same target gap, Wilson lower bound, hit rate, ROI, and action share score.",
        },
        "walk_forward": walk_forward,
        "online_logistic": online_logistic,
        "online_knn": online_knn,
        "online_bayes": online_bayes,
        "online_entity_history": online_entity,
        "online_ensemble": online_ensemble,
        "online_quota_logistic": online_quota,
        "online_poly_quota_logistic": online_poly_quota,
        "online_tree_quota_logistic": online_tree_quota,
        "online_text_quota_logistic": online_text_quota,
        "online_categorical_quota_logistic": online_categorical_quota,
        "online_categorical_plain_quota_logistic": online_categorical_plain_quota,
        "online_categorical_only_quota_logistic": online_categorical_only_quota,
        "online_categorical_only_loose_quota_logistic": online_categorical_only_loose_quota,
        "online_categorical_only_strong_quota_logistic": online_categorical_only_strong_quota,
        "online_categorical_only_l2_quota_logistic": extra_categorical_only_l2_reports,
        "online_side_success_quota_logistic": side_success_reports,
        "online_hybrid_fill": online_hybrid_fill,
        "profile48_teacher_imitation": teacher_imitation,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if predictions_path is not None:
        predictions = predictions_by_overall_name.get(overall_best_key, [])
        write_predictions_csv(predictions_path, predictions)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search future-valid current-only handicap strategies.")
    parser.add_argument("--output", default="", help="Report JSON path.")
    parser.add_argument("--predictions-csv", default="", help="Optional CSV for best-candidate match predictions.")
    parser.add_argument("--target-hit-rate", type=float, default=DEFAULT_TARGET_HIT_RATE)
    parser.add_argument("--min-action-share", type=float, default=DEFAULT_MIN_ACTION_SHARE)
    parser.add_argument("--min-train-samples", type=int, default=80)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--no-predictions", action="store_true", help="Do not embed prediction rows in JSON.")
    args = parser.parse_args(argv)

    output_path = Path(args.output) if args.output else default_output_path()
    predictions_path = Path(args.predictions_csv) if args.predictions_csv else None
    report = run(
        output_path=output_path,
        predictions_path=predictions_path,
        target_hit_rate=safe_float(args.target_hit_rate, DEFAULT_TARGET_HIT_RATE),
        min_action_share=safe_float(args.min_action_share, DEFAULT_MIN_ACTION_SHARE),
        min_train_samples=max(int(args.min_train_samples), 1),
        top_n=max(int(args.top_n), 1),
        include_predictions=not args.no_predictions,
    )
    best = report["walk_forward"]["best_candidate"]
    logistic_best = report["online_logistic"]["best_candidate"]
    knn_best = report["online_knn"]["best_candidate"]
    bayes_best = report["online_bayes"]["best_candidate"]
    entity_best = report["online_entity_history"]["best_candidate"]
    ensemble_best = report["online_ensemble"]["best_candidate"]
    quota_best = report["online_quota_logistic"]["best_candidate"]
    poly_quota_best = report["online_poly_quota_logistic"]["best_candidate"]
    tree_quota_best = report["online_tree_quota_logistic"]["best_candidate"]
    text_quota_best = report["online_text_quota_logistic"]["best_candidate"]
    categorical_quota_best = report["online_categorical_quota_logistic"]["best_candidate"]
    categorical_plain_quota_best = report["online_categorical_plain_quota_logistic"]["best_candidate"]
    categorical_only_quota_best = report["online_categorical_only_quota_logistic"]["best_candidate"]
    categorical_only_loose_quota_best = report["online_categorical_only_loose_quota_logistic"]["best_candidate"]
    categorical_only_strong_quota_best = report["online_categorical_only_strong_quota_logistic"]["best_candidate"]
    teacher_section = report["profile48_teacher_imitation"]
    teacher_best = teacher_section.get("best_candidate", {}) if isinstance(teacher_section, Mapping) else {}
    online = report["walk_forward"]["online_selection"]["metrics"]
    print(
        json.dumps(
            {
                "output": str(output_path),
                "predictions_csv": str(predictions_path) if predictions_path else "",
                "best_candidate": {
                    "name": best.get("name", ""),
                    "family": best.get("family", ""),
                    "metrics": best.get("metrics", {}),
                },
                "online_selection": online,
                "online_logistic_best": {
                    "name": logistic_best.get("name", ""),
                    "metrics": logistic_best.get("metrics", {}),
                },
                "online_knn_best": {
                    "name": knn_best.get("name", ""),
                    "metrics": knn_best.get("metrics", {}),
                },
                "online_bayes_best": {
                    "name": bayes_best.get("name", ""),
                    "metrics": bayes_best.get("metrics", {}),
                },
                "online_entity_history_best": {
                    "name": entity_best.get("name", ""),
                    "metrics": entity_best.get("metrics", {}),
                },
                "online_ensemble_best": {
                    "name": ensemble_best.get("name", ""),
                    "metrics": ensemble_best.get("metrics", {}),
                },
                "online_quota_logistic_best": {
                    "name": quota_best.get("name", ""),
                    "metrics": quota_best.get("metrics", {}),
                },
                "online_poly_quota_logistic_best": {
                    "name": poly_quota_best.get("name", ""),
                    "metrics": poly_quota_best.get("metrics", {}),
                },
                "online_tree_quota_logistic_best": {
                    "name": tree_quota_best.get("name", ""),
                    "metrics": tree_quota_best.get("metrics", {}),
                },
                "online_text_quota_logistic_best": {
                    "name": text_quota_best.get("name", ""),
                    "metrics": text_quota_best.get("metrics", {}),
                },
                "online_categorical_quota_logistic_best": {
                    "name": categorical_quota_best.get("name", ""),
                    "metrics": categorical_quota_best.get("metrics", {}),
                },
                "online_categorical_plain_quota_logistic_best": {
                    "name": categorical_plain_quota_best.get("name", ""),
                    "metrics": categorical_plain_quota_best.get("metrics", {}),
                },
                "online_categorical_only_quota_logistic_best": {
                    "name": categorical_only_quota_best.get("name", ""),
                    "metrics": categorical_only_quota_best.get("metrics", {}),
                },
                "online_categorical_only_loose_quota_logistic_best": {
                    "name": categorical_only_loose_quota_best.get("name", ""),
                    "metrics": categorical_only_loose_quota_best.get("metrics", {}),
                },
                "online_categorical_only_strong_quota_logistic_best": {
                    "name": categorical_only_strong_quota_best.get("name", ""),
                    "metrics": categorical_only_strong_quota_best.get("metrics", {}),
                },
                "profile48_teacher_imitation_best": {
                    "name": teacher_best.get("name", ""),
                    "metrics": teacher_best.get("metrics", {}),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
