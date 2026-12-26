from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Mapping

import collection_repository as repo
from feature_engine import safe_float
from historical_dimension_repair import analyze_row
import learning_engine


DEFAULT_STAKE_PCT = 1.0


@dataclass(frozen=True)
class BucketTemplate:
    name: str
    features: tuple[str, ...]
    min_group: int
    min_bucket_hit: float
    fallback_features: tuple[str, ...] = ()
    fallback_min_group: int = 0
    fallback_min_bucket_hit: float = 0.0


@dataclass(frozen=True)
class RuleTemplate:
    name: str
    ev_min: float
    confidence_min: float
    cover_prob_min: float
    cover_margin_min: float
    quality_min: float
    odds_max: float
    side_filter: tuple[str, ...] = ()


CandidateTemplate = BucketTemplate | RuleTemplate


def issue_sort_key(issue: str) -> tuple[int, int | str]:
    text = str(issue or "").strip()
    try:
        return (0, int(text))
    except ValueError:
        return (1, text)


def row_value(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    try:
        value = row[key]
    except Exception:
        value = default
    return default if value is None else value


def rows_by_issue(rows: list[Mapping[str, Any]]) -> list[tuple[str, list[Mapping[str, Any]]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        issue = str(row_value(row, "issue", "") or "").strip()
        if issue:
            grouped.setdefault(issue, []).append(row)
    return [(issue, grouped[issue]) for issue in sorted(grouped, key=issue_sort_key)]


def flatten_issue_groups(groups: list[tuple[str, list[Mapping[str, Any]]]]) -> list[Mapping[str, Any]]:
    return [row for _, issue_rows in groups for row in issue_rows]


def wilson_interval(hit_count: int, action_count: int, z: float = 1.959963984540054) -> dict[str, float]:
    if action_count <= 0:
        return {"low": 0.0, "high": 0.0}
    p = hit_count / action_count
    denominator = 1.0 + z * z / action_count
    center = (p + z * z / (2.0 * action_count)) / denominator
    half_width = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * action_count)) / action_count) / denominator
    return {"low": max(center - half_width, 0.0), "high": min(center + half_width, 1.0)}


def odds_decimal(value: Any) -> float:
    odds = safe_float(value)
    return odds + 1.0 if 0 < odds < 1.5 else odds


def bucket_key(row: Mapping[str, Any], features: tuple[str, ...]) -> str:
    if isinstance(row, dict):
        cache = row.setdefault("_walk_forward_bucket_keys", {})
        if isinstance(cache, dict):
            cached = cache.get(features)
            if cached is not None:
                return str(cached)
            key = learning_engine._handicap_bucket_key(row, features)
            cache[features] = key
            return key
    return learning_engine._handicap_bucket_key(row, features)


def handicap_roi(row: Mapping[str, Any], side: str, stake_pct: float) -> float:
    actual = str(row_value(row, "handicap_actual_result", "") or "")
    if side not in {"home", "away"} or actual not in {"home", "away", "push"} or stake_pct <= 0:
        return 0.0
    if actual == "push":
        return 0.0
    odds = odds_decimal(row_value(row, f"handicap_{side}_odds", 0.0))
    stake_units = stake_pct / 100.0
    if side == actual:
        return round(stake_units * (odds - 1.0), 4) if odds > 1.0 else 0.0
    return round(-stake_units, 4)


def build_bucket_table(
    rows: list[Mapping[str, Any]],
    *,
    features: tuple[str, ...],
    min_group: int,
    min_bucket_hit: float,
) -> dict[str, Any]:
    groups: dict[str, dict[str, int]] = {}
    for row in rows:
        actual = str(row_value(row, "handicap_actual_result", "") or "")
        if actual not in {"home", "away"}:
            continue
        key = bucket_key(row, features)
        group = groups.setdefault(key, {"home": 0, "away": 0})
        group[actual] += 1
    return build_bucket_table_from_counts(
        groups,
        features=features,
        min_group=min_group,
        min_bucket_hit=min_bucket_hit,
    )


def add_rows_to_counts(
    counts: dict[str, dict[str, int]],
    rows: list[Mapping[str, Any]],
    features: tuple[str, ...],
) -> None:
    for row in rows:
        actual = str(row_value(row, "handicap_actual_result", "") or "")
        if actual not in {"home", "away"}:
            continue
        group = counts.setdefault(bucket_key(row, features), {"home": 0, "away": 0})
        group[actual] += 1


def build_bucket_table_from_counts(
    groups: Mapping[str, Mapping[str, int]],
    *,
    features: tuple[str, ...],
    min_group: int,
    min_bucket_hit: float,
) -> dict[str, Any]:
    buckets: dict[str, dict[str, Any]] = {}
    for key, counts in groups.items():
        total = int(counts["home"] + counts["away"])
        if total < min_group:
            continue
        side = "home" if counts["home"] >= counts["away"] else "away"
        hit_rate = counts[side] / total if total else 0.0
        if hit_rate < min_bucket_hit:
            continue
        buckets[key] = {
            "side": side,
            "sample_count": total,
            "hit_rate": hit_rate,
            "home_hits": counts["home"],
            "away_hits": counts["away"],
        }
    return {
        "features": list(features),
        "min_group": int(min_group),
        "min_bucket_hit": float(min_bucket_hit),
        "bucket_count": len(buckets),
        "buckets": buckets,
    }


def train_strategy(rows: list[Mapping[str, Any]], template: BucketTemplate) -> dict[str, Any]:
    strategy = {
        "strategy_kind": "handicap_bucket_table",
        "action": "轻仓",
        "stake_pct": DEFAULT_STAKE_PCT,
        "template_name": template.name,
        **build_bucket_table(
            rows,
            features=template.features,
            min_group=template.min_group,
            min_bucket_hit=template.min_bucket_hit,
        ),
    }
    if template.fallback_features:
        strategy["fallback_bucket_tables"] = [
            build_bucket_table(
                rows,
                features=template.fallback_features,
                min_group=template.fallback_min_group,
                min_bucket_hit=template.fallback_min_bucket_hit,
            )
        ]
    return strategy


def train_strategy_from_counts(
    template: BucketTemplate,
    main_counts: Mapping[str, Mapping[str, int]],
    fallback_counts: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    strategy = {
        "strategy_kind": "handicap_bucket_table",
        "action": "轻仓",
        "stake_pct": DEFAULT_STAKE_PCT,
        "template_name": template.name,
        **build_bucket_table_from_counts(
            main_counts,
            features=template.features,
            min_group=template.min_group,
            min_bucket_hit=template.min_bucket_hit,
        ),
    }
    if template.fallback_features:
        strategy["fallback_bucket_tables"] = [
            build_bucket_table_from_counts(
                fallback_counts,
                features=template.fallback_features,
                min_group=template.fallback_min_group,
                min_bucket_hit=template.fallback_min_bucket_hit,
            )
        ]
    return strategy


def action_side(row: Mapping[str, Any], strategy: Mapping[str, Any]) -> tuple[str, str]:
    if str(strategy.get("strategy_kind", "") or "") == "handicap_rule":
        side = rule_strategy_side(row, strategy)
        return (side, "rule") if side else ("", "")
    side = learning_engine._handicap_bucket_side_for_table(row, strategy)
    if side:
        return side, "main"
    fallback_tables = strategy.get("fallback_bucket_tables", [])
    if isinstance(fallback_tables, list):
        for table in fallback_tables:
            if isinstance(table, Mapping):
                side = learning_engine._handicap_bucket_side_for_table(row, table)
                if side:
                    return side, "fallback"
    return "", ""


def rule_side_features(row: Mapping[str, Any], side: str) -> dict[str, float]:
    other_side = "away" if side == "home" else "home"
    cover_prob = safe_float(row_value(row, f"handicap_{side}_cover_prob", 0.0))
    other_cover_prob = safe_float(row_value(row, f"handicap_{other_side}_cover_prob", 0.0))
    odds = odds_decimal(row_value(row, f"handicap_{side}_odds", 0.0))
    ev = cover_prob * odds - 1.0 if odds > 0 else -9.0
    return {
        "cover_prob": cover_prob,
        "cover_margin": cover_prob - other_cover_prob,
        "odds": odds,
        "expected_value": ev,
        "confidence": safe_float(row_value(row, "handicap_confidence", 0.0)),
        "quality_score": safe_float(row_value(row, "quality_score", 0.0)),
    }


def rule_strategy_side(row: Mapping[str, Any], strategy: Mapping[str, Any]) -> str:
    allowed_sides = tuple(str(item) for item in strategy.get("side_filter", ()) if str(item or "").strip())
    candidates: list[tuple[float, float, str]] = []
    for side in ("home", "away"):
        if allowed_sides and side not in allowed_sides:
            continue
        features = rule_side_features(row, side)
        if (
            features["odds"] > 0
            and features["odds"] <= safe_float(strategy.get("odds_max"), 10.0)
            and features["expected_value"] >= safe_float(strategy.get("ev_min"), -1.0)
            and features["confidence"] >= safe_float(strategy.get("confidence_min"), 0.0)
            and features["cover_prob"] >= safe_float(strategy.get("cover_prob_min"), 0.0)
            and features["cover_margin"] >= safe_float(strategy.get("cover_margin_min"), -1.0)
            and features["quality_score"] >= safe_float(strategy.get("quality_min"), 0.0)
        ):
            candidates.append((features["expected_value"], features["cover_margin"], side))
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][2]


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sample_count = len(rows)
    action_rows = [row for row in rows if row["action"] != "观望"]
    action_count = len(action_rows)
    hit_count = sum(int(row["hit"]) for row in action_rows)
    total_roi = round(sum(safe_float(row["roi_delta"]) for row in action_rows), 4)
    total_stake = sum(safe_float(row["stake_pct"]) / 100.0 for row in action_rows)
    hit_rate = hit_count / action_count if action_count else 0.0
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "watch_count": max(sample_count - action_count, 0),
        "hit_count": hit_count,
        "hit_rate": hit_rate,
        "hit_rate_pct": round(hit_rate * 100.0, 2),
        "hit_rate_wilson_95": wilson_interval(hit_count, action_count),
        "action_share": action_count / sample_count if sample_count else 0.0,
        "action_share_pct": round((action_count / sample_count) * 100.0, 2) if sample_count else 0.0,
        "total_roi": total_roi,
        "roi_on_stake": round(total_roi / total_stake, 4) if total_stake > 0 else 0.0,
        "avg_roi": round(total_roi / action_count, 6) if action_count else 0.0,
        "avg_stake_pct": round((sum(safe_float(row["stake_pct"]) for row in action_rows) / action_count), 4)
        if action_count
        else 0.0,
    }


def empty_stats() -> dict[str, float | int]:
    return {
        "sample_count": 0,
        "action_count": 0,
        "hit_count": 0,
        "total_roi": 0.0,
        "total_stake_pct": 0.0,
    }


def add_summary_to_stats(stats: dict[str, float | int], summary: Mapping[str, Any]) -> None:
    stats["sample_count"] = int(stats.get("sample_count", 0) or 0) + int(summary.get("sample_count", 0) or 0)
    stats["action_count"] = int(stats.get("action_count", 0) or 0) + int(summary.get("action_count", 0) or 0)
    stats["hit_count"] = int(stats.get("hit_count", 0) or 0) + int(summary.get("hit_count", 0) or 0)
    stats["total_roi"] = round(safe_float(stats.get("total_roi")) + safe_float(summary.get("total_roi")), 4)
    stats["total_stake_pct"] = safe_float(stats.get("total_stake_pct")) + (
        safe_float(summary.get("avg_stake_pct")) * int(summary.get("action_count", 0) or 0)
    )


def metrics_from_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    total_roi = round(safe_float(stats.get("total_roi")), 4)
    total_stake_pct = safe_float(stats.get("total_stake_pct"))
    hit_rate = hit_count / action_count if action_count else 0.0
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "watch_count": max(sample_count - action_count, 0),
        "hit_count": hit_count,
        "hit_rate": hit_rate,
        "hit_rate_pct": round(hit_rate * 100.0, 2),
        "hit_rate_wilson_95": wilson_interval(hit_count, action_count),
        "action_share": action_count / sample_count if sample_count else 0.0,
        "action_share_pct": round((action_count / sample_count) * 100.0, 2) if sample_count else 0.0,
        "total_roi": total_roi,
        "roi_on_stake": round(total_roi / (total_stake_pct / 100.0), 4) if total_stake_pct > 0 else 0.0,
        "avg_roi": round(total_roi / action_count, 6) if action_count else 0.0,
        "avg_stake_pct": round(total_stake_pct / action_count, 4) if action_count else 0.0,
    }


def predict_rows(
    rows: list[Mapping[str, Any]],
    strategy: Mapping[str, Any],
    *,
    include_match_details: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predictions: list[dict[str, Any]] = []
    stake_pct = safe_float(strategy.get("stake_pct", DEFAULT_STAKE_PCT), DEFAULT_STAKE_PCT)
    for row in rows:
        actual = str(row_value(row, "handicap_actual_result", "") or "")
        side, table_source = action_side(row, strategy)
        action = str(strategy.get("action", "轻仓") or "轻仓") if side else "观望"
        hit = 1 if side and side == actual else 0
        roi_delta = handicap_roi(row, side, stake_pct) if side else 0.0
        item = {
            "issue": str(row_value(row, "issue", "") or ""),
            "match_id": str(row_value(row, "match_id", "") or ""),
            "action": action,
            "recommended_side": side,
            "table_source": table_source,
            "actual_handicap_result": actual,
            "hit": hit,
            "stake_pct": stake_pct if side else 0.0,
            "roi_delta": roi_delta,
        }
        if include_match_details:
            item.update(
                {
                    "league": str(row_value(row, "league", "") or ""),
                    "home_team": str(row_value(row, "home_team", "") or ""),
                    "away_team": str(row_value(row, "away_team", "") or ""),
                    "handicap_line": safe_float(row_value(row, "handicap_line", 0.0)),
                    "handicap_home_odds": safe_float(row_value(row, "handicap_home_odds", 0.0)),
                    "handicap_away_odds": safe_float(row_value(row, "handicap_away_odds", 0.0)),
                    "handicap_home_cover_prob": safe_float(row_value(row, "handicap_home_cover_prob", 0.0)),
                    "handicap_away_cover_prob": safe_float(row_value(row, "handicap_away_cover_prob", 0.0)),
                    "handicap_confidence": safe_float(row_value(row, "handicap_confidence", 0.0)),
                    "quality_score": safe_float(row_value(row, "quality_score", 0.0)),
                }
            )
        predictions.append(item)
    return summarize_predictions(predictions), predictions


def candidate_templates() -> list[BucketTemplate]:
    feature_sets = (
        ("line25", "coverdiff10", "evdiff10", "conf10"),
        ("line50", "coverdiff10", "evdiff10", "awayodds20"),
        ("line50", "coverdiff10", "evdiff10"),
        ("line25", "evdiff10"),
        ("coverdiff10", "conf10"),
    )
    templates: list[BucketTemplate] = []
    for features in feature_sets:
        for min_group in (2, 3, 6):
            for min_bucket_hit in (0.5, 0.55, 0.65, 0.75, 0.8):
                name = f"{'+'.join(features)}|g{min_group}|h{min_bucket_hit:.2f}"
                templates.append(BucketTemplate(name, features, min_group, min_bucket_hit))
                if features != ("coverdiff10", "conf10"):
                    templates.append(
                        BucketTemplate(
                            name + "|fb_cover_conf_g6_h0.80",
                            features,
                            min_group,
                            min_bucket_hit,
                            ("coverdiff10", "conf10"),
                            6,
                            0.8,
                        )
                    )
    return templates


def rule_templates() -> list[RuleTemplate]:
    templates: list[RuleTemplate] = []
    for ev_min in (-0.08, -0.03, 0.0, 0.03, 0.06):
        for confidence_min in (0.0, 0.52, 0.58, 0.62):
            for cover_prob_min in (0.50, 0.54, 0.58):
                for cover_margin_min in (-1.0, 0.0, 0.06, 0.12):
                    for quality_min in (0.0, 0.70):
                        for odds_max in (1.8, 2.2, 10.0):
                            for side_filter in ((), ("home",), ("away",)):
                                name = (
                                    "rule"
                                    f"|ev{ev_min:.2f}|conf{confidence_min:.2f}|prob{cover_prob_min:.2f}"
                                    f"|margin{cover_margin_min:.2f}|q{quality_min:.2f}|odds{odds_max:.1f}"
                                    f"|side{''.join(side_filter) or 'any'}"
                                )
                                templates.append(
                                    RuleTemplate(
                                        name,
                                        ev_min,
                                        confidence_min,
                                        cover_prob_min,
                                        cover_margin_min,
                                        quality_min,
                                        odds_max,
                                        side_filter,
                                    )
                                )
    return templates


def all_candidate_templates() -> list[CandidateTemplate]:
    return [*candidate_templates(), *rule_templates()]


def strategy_from_template(
    template: CandidateTemplate,
    main_counts: Mapping[str, Mapping[str, int]],
    fallback_counts: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    if isinstance(template, BucketTemplate):
        return train_strategy_from_counts(template, main_counts, fallback_counts)
    return {
        "strategy_kind": "handicap_rule",
        "action": "轻仓",
        "stake_pct": DEFAULT_STAKE_PCT,
        "template_name": template.name,
        "ev_min": template.ev_min,
        "confidence_min": template.confidence_min,
        "cover_prob_min": template.cover_prob_min,
        "cover_margin_min": template.cover_margin_min,
        "quality_min": template.quality_min,
        "odds_max": template.odds_max,
        "side_filter": list(template.side_filter),
    }


def candidate_score(metrics: Mapping[str, Any], target_hit_rate: float, min_action_share: float) -> tuple[float, ...]:
    action_count = int(metrics.get("action_count", 0) or 0)
    if action_count <= 0:
        return (-999.0, 0.0, 0.0, 0.0, 0.0)
    ci = metrics.get("hit_rate_wilson_95", {})
    ci_low = safe_float(ci.get("low") if isinstance(ci, Mapping) else 0.0)
    hit_rate = safe_float(metrics.get("hit_rate"))
    action_share = safe_float(metrics.get("action_share"))
    roi_on_stake = safe_float(metrics.get("roi_on_stake"))
    target_penalty = max(target_hit_rate - hit_rate, 0.0) * 2.0 + max(min_action_share - action_share, 0.0)
    return (
        -target_penalty,
        ci_low,
        hit_rate,
        roi_on_stake,
        action_share,
    )


def metrics_meet_target(metrics: Mapping[str, Any], target_hit_rate: float, min_action_share: float) -> bool:
    return (
        int(metrics.get("action_count", 0) or 0) > 0
        and safe_float(metrics.get("hit_rate")) >= target_hit_rate
        and safe_float(metrics.get("action_share")) >= min_action_share
    )


def select_template_from_past(
    templates: list[CandidateTemplate],
    candidate_stats: Mapping[str, Mapping[str, Any]],
    *,
    target_hit_rate: float,
    min_action_share: float,
    min_past_actions: int,
) -> CandidateTemplate | None:
    ranked: list[tuple[tuple[float, ...], CandidateTemplate, Mapping[str, Any]]] = []
    for template in templates:
        metrics = metrics_from_stats(candidate_stats.get(template.name, {}))
        if int(metrics.get("action_count", 0) or 0) < min_past_actions:
            continue
        ranked.append((candidate_score(metrics, target_hit_rate, min_action_share), template, metrics))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]


def list_learning_rows() -> list[Mapping[str, Any]]:
    rows = [dict(row) for row in repo.list_backtest_rows(limit=None)]
    return [
        row
        for row in rows
        if str(row_value(row, "issue", "") or "").strip()
        and str(row_value(row, "handicap_actual_result", "") or "") in {"home", "away", "push"}
    ]


def quality_anomaly_reasons(row: Mapping[str, Any]) -> list[dict[str, str]]:
    analysis_row = {
        "collected_at": row_value(row, "created_at", ""),
        "head_to_head_summary": row_value(row, "analysis_head_to_head_summary", ""),
        "european_odds_movement_summary": row_value(row, "european_odds_movement_summary", ""),
        "asian_handicap_summary": row_value(row, "asian_handicap_summary", ""),
        "betting_ratio_summary": row_value(row, "betting_ratio_summary", ""),
        "betting_heat_summary": row_value(row, "betting_heat_summary", ""),
        "collection_quality_summary": row_value(row, "collection_quality_summary", ""),
    }
    return analyze_row(analysis_row)


def filter_quality_anomalies(
    rows: list[Mapping[str, Any]],
    *,
    include_warnings: bool,
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    clean_rows: list[Mapping[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        reasons = quality_anomaly_reasons(row)
        if not include_warnings:
            reasons = [reason for reason in reasons if reason["severity"] == "blocking"]
        if not reasons:
            clean_rows.append(row)
            continue
        excluded.append(
            {
                "issue": row_value(row, "issue", ""),
                "match_id": row_value(row, "match_id", ""),
                "match": f"{row_value(row, 'home_team', '')} vs {row_value(row, 'away_team', '')}",
                "reasons": reasons,
            }
        )

    field_counts: dict[str, int] = {}
    severity_counts: dict[str, int] = {}
    for item in excluded:
        for reason in item["reasons"]:
            field = str(reason.get("field", ""))
            severity = str(reason.get("severity", ""))
            field_counts[field] = field_counts.get(field, 0) + 1
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
    return clean_rows, {
        "enabled": True,
        "include_warnings": include_warnings,
        "input_count": len(rows),
        "kept_count": len(clean_rows),
        "excluded_count": len(excluded),
        "excluded_field_counts": field_counts,
        "excluded_severity_counts": severity_counts,
        "excluded_matches": excluded,
    }


def evaluate_walk_forward(
    rows: list[Mapping[str, Any]],
    *,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_match_details: bool,
) -> dict[str, Any]:
    groups = rows_by_issue(rows)
    templates = all_candidate_templates()
    candidate_stats: dict[str, dict[str, float | int]] = {template.name: empty_stats() for template in templates}
    candidate_issues: dict[str, list[dict[str, Any]]] = {template.name: [] for template in templates}
    online_selected_predictions: list[dict[str, Any]] = []
    online_issue_summaries: list[dict[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []
    main_counts: dict[str, dict[str, dict[str, int]]] = {template.name: {} for template in templates}
    fallback_counts: dict[str, dict[str, dict[str, int]]] = {template.name: {} for template in templates}
    train_sample_count = 0

    for index in range(1, len(groups)):
        previous_issue_rows = groups[index - 1][1]
        train_sample_count += len(previous_issue_rows)
        for template in templates:
            if isinstance(template, BucketTemplate):
                add_rows_to_counts(main_counts[template.name], previous_issue_rows, template.features)
                if template.fallback_features:
                    add_rows_to_counts(fallback_counts[template.name], previous_issue_rows, template.fallback_features)

        issue, validation_rows = groups[index]
        if train_sample_count < min_train_samples:
            skipped_issues.append(
                {
                    "issue": issue,
                    "train_samples": train_sample_count,
                    "validation_samples": len(validation_rows),
                    "reason": f"train samples below {min_train_samples}",
                }
            )
            continue
        selected_template = select_template_from_past(
            templates,
            candidate_stats,
            target_hit_rate=target_hit_rate,
            min_action_share=min_action_share,
            min_past_actions=min_train_samples,
        )
        for template in templates:
            strategy = strategy_from_template(
                template,
                main_counts[template.name],
                fallback_counts[template.name],
            )
            summary, predictions = predict_rows(
                validation_rows,
                strategy,
                include_match_details=include_match_details,
            )
            summary.update(
                {
                    "issue": issue,
                    "train_samples": train_sample_count,
                    "validation_samples": len(validation_rows),
                    "main_bucket_count": int(strategy.get("bucket_count", 0) or 0),
                    "fallback_bucket_count": sum(
                        int(table.get("bucket_count", 0) or 0)
                        for table in strategy.get("fallback_bucket_tables", [])
                        if isinstance(table, Mapping)
                    ),
                }
            )
            candidate_issues[template.name].append(summary)
            add_summary_to_stats(candidate_stats[template.name], summary)
            if selected_template is not None and template.name == selected_template.name:
                online_summary = dict(summary)
                online_summary["selected_template"] = selected_template.name
                online_issue_summaries.append(online_summary)
                for prediction in predictions:
                    item = dict(prediction)
                    item["selected_template"] = selected_template.name
                    online_selected_predictions.append(item)

    ranked: list[dict[str, Any]] = []
    for template in templates:
        metrics = metrics_from_stats(candidate_stats[template.name])
        ranked.append(
            {
                "template": template.__dict__,
                "metrics": metrics,
                "score": candidate_score(metrics, target_hit_rate, min_action_share),
                "issues_evaluated": len(candidate_issues[template.name]),
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    best_name = str(ranked[0]["template"]["name"]) if ranked else ""
    best_template = next(template for template in templates if template.name == best_name)
    final_strategy = (
        train_strategy(list(rows), best_template)
        if isinstance(best_template, BucketTemplate)
        else strategy_from_template(best_template, {}, {})
        if best_name
        else {}
    )
    ready_candidates = [
        item
        for item in ranked
        if metrics_meet_target(item["metrics"], target_hit_rate, min_action_share)
    ]
    profile45_like_name = "line25+coverdiff10+evdiff10+conf10|g2|h0.50|fb_cover_conf_g6_h0.80"
    profile45_like = next(
        (item for item in ranked if str(item["template"]["name"]) == profile45_like_name),
        None,
    )
    selection_status = "ready_replacement_found" if ready_candidates else "no_replacement_recommended"
    online_metrics = summarize_predictions(online_selected_predictions)
    best_match_predictions: list[dict[str, Any]] = []
    if best_name:
        for issue_summary in candidate_issues.get(best_name, []):
            issue = str(issue_summary.get("issue", "") or "")
            issue_rows = next((group_rows for group_issue, group_rows in groups if group_issue == issue), [])
            index = next((group_index for group_index, (group_issue, _rows) in enumerate(groups) if group_issue == issue), 0)
            train_rows = flatten_issue_groups(groups[:index])
            if isinstance(best_template, BucketTemplate):
                strategy = train_strategy(train_rows, best_template)
            else:
                strategy = strategy_from_template(best_template, {}, {})
            _summary, predictions = predict_rows(
                issue_rows,
                strategy,
                include_match_details=include_match_details,
            )
            best_match_predictions.extend(predictions)

    return {
        "summary": {
            "sample_count": len(rows),
            "issue_count": len(groups),
            "evaluated_issue_count": len(candidate_issues.get(best_name, [])),
            "skipped_issue_count": len(skipped_issues),
            "candidate_count": len(templates),
            "target_hit_rate": target_hit_rate,
            "min_action_share": min_action_share,
            "min_train_samples": min_train_samples,
            "selection_status": selection_status,
            "online_selected_issue_count": len(online_issue_summaries),
        },
        "selection": {
            "status": selection_status,
            "reason": (
                "at least one candidate reached the strict walk-forward target"
                if ready_candidates
                else "no candidate reached both strict walk-forward hit-rate and action-share targets"
            ),
            "target_hit_rate": target_hit_rate,
            "min_action_share": min_action_share,
            "ready_candidate_count": len(ready_candidates),
            "best_ready_candidate": (
                {**ready_candidates[0], "score": list(ready_candidates[0]["score"])}
                if ready_candidates
                else None
            ),
            "best_exploratory_candidate": (
                {**ranked[0], "score": list(ranked[0]["score"])}
                if ranked
                else None
            ),
            "profile45_like_walk_forward": (
                {**profile45_like, "score": list(profile45_like["score"])}
                if profile45_like is not None
                else None
            ),
        },
        "online_selection": {
            "description": "Each issue uses the candidate that ranked best on prior walk-forward issues only; no future issue is used to select that issue's strategy.",
            "min_past_actions": min_train_samples,
            "metrics": online_metrics,
            "issue_summaries": online_issue_summaries,
            "match_predictions": online_selected_predictions,
            "status": (
                "ready_replacement_found"
                if metrics_meet_target(online_metrics, target_hit_rate, min_action_share)
                else "no_replacement_recommended"
            ),
        },
        "best_template": ranked[0]["template"] if ranked else {},
        "best_metrics": ranked[0]["metrics"] if ranked else {},
        "best_issue_summaries": candidate_issues.get(best_name, []),
        "best_match_predictions": best_match_predictions,
        "final_strategy": final_strategy,
        "top_candidates": [
            {**item, "score": list(item["score"])}
            for item in ranked[:20]
        ],
        "skipped_issues": skipped_issues,
    }


def active_profile_45_baseline(rows: list[Mapping[str, Any]], *, include_match_details: bool) -> dict[str, Any]:
    profile = repo.get_learning_profile(45)
    if profile is None:
        return {"available": False, "reason": "learning_profile_id=45 not found"}
    try:
        threshold_params = json.loads(str(profile["threshold_params"] or "{}"))
    except json.JSONDecodeError as exc:
        return {"available": False, "reason": f"profile #45 threshold_params parse failed: {exc}"}
    strategy = threshold_params.get("target_strategy") if isinstance(threshold_params, dict) else None
    if not isinstance(strategy, Mapping):
        return {"available": False, "reason": "profile #45 target_strategy missing"}
    summary, _predictions = predict_rows(rows, strategy, include_match_details=include_match_details)
    diagnostics = {}
    try:
        validation_metrics = json.loads(str(profile["validation_metrics"] or "{}"))
        diagnostics = validation_metrics.get("target_strategy", {}).get("diagnostics", {})
    except Exception:
        diagnostics = {}
    return {
        "available": True,
        "profile_id": 45,
        "window_type": str(profile["window_type"] or ""),
        "stored_notes": str(profile["notes"] or ""),
        "frozen_full_history_metrics": summary,
        "stored_diagnostics": diagnostics,
    }


def run_report(
    *,
    output_path: Path | None,
    min_train_samples: int,
    target_hit_rate: float,
    min_action_share: float,
    include_match_details: bool,
    exclude_quality_anomalies: bool = False,
    exclude_quality_warnings: bool = False,
) -> dict[str, Any]:
    repo.init_db()
    rows = list_learning_rows()
    quality_filter = {
        "enabled": False,
        "include_warnings": False,
        "input_count": len(rows),
        "kept_count": len(rows),
        "excluded_count": 0,
        "excluded_field_counts": {},
        "excluded_severity_counts": {},
        "excluded_matches": [],
    }
    if exclude_quality_anomalies:
        rows, quality_filter = filter_quality_anomalies(
            rows,
            include_warnings=exclude_quality_warnings,
        )
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": {
            "description": "Strict issue walk-forward handicap bucket validation. Each validation issue is predicted by a bucket table trained only on earlier issues.",
            "selection_order": [
                "target hit/action gap",
                "Wilson 95% hit-rate lower bound",
                "hit rate",
                "ROI on stake",
                "action share",
            ],
            "stake_pct": DEFAULT_STAKE_PCT,
            "quality_filter": quality_filter,
        },
        "walk_forward": evaluate_walk_forward(
            rows,
            min_train_samples=min_train_samples,
            target_hit_rate=target_hit_rate,
            min_action_share=min_action_share,
            include_match_details=include_match_details,
        ),
        "profile45_baseline": active_profile_45_baseline(rows, include_match_details=False),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(__file__).resolve().parent / f"handicap_walk_forward_report_{timestamp}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run strict walk-forward validation for handicap bucket strategies.")
    parser.add_argument("--output", default="", help="Report JSON path. Defaults to data/handicap_walk_forward_report_*.json")
    parser.add_argument("--min-train-samples", type=int, default=40)
    parser.add_argument("--target-hit-rate", type=float, default=0.70)
    parser.add_argument("--min-action-share", type=float, default=0.60)
    parser.add_argument("--no-match-details", action="store_true", help="Omit per-match feature details from the report.")
    parser.add_argument("--exclude-quality-anomalies", action="store_true", help="Exclude historical rows with blocking quality anomalies before validation.")
    parser.add_argument("--exclude-quality-warnings", action="store_true", help="Also exclude warning-level quality anomalies such as missing betting ratio.")
    args = parser.parse_args(argv)
    output_path = Path(args.output) if args.output else default_output_path()
    report = run_report(
        output_path=output_path,
        min_train_samples=max(int(args.min_train_samples), 1),
        target_hit_rate=safe_float(args.target_hit_rate, 0.70),
        min_action_share=safe_float(args.min_action_share, 0.60),
        include_match_details=not args.no_match_details,
        exclude_quality_anomalies=bool(args.exclude_quality_anomalies),
        exclude_quality_warnings=bool(args.exclude_quality_warnings),
    )
    best = report["walk_forward"]["best_metrics"]
    print(json.dumps({"output": str(output_path), "best_metrics": best}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
