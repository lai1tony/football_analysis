from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_source_risk_fill_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class SourceRiskFillSpec:
    name: str
    target_share: float
    prior: float
    prior_weight: float
    min_actions: int
    z_value: float
    merge: str
    side_weight: float
    guard_weight: float
    source_weight: float
    source_min_actions: int
    source_support_scale: float
    base_bonus: float
    flip_penalty: float
    fill_penalty: float
    market_weight: float


def specs() -> list[SourceRiskFillSpec]:
    items: list[SourceRiskFillSpec] = []
    for source_weight in (0.25, 0.50, 0.75):
        for source_min_actions in (4, 8, 12):
            for source_support_scale in (30.0, 80.0):
                for base_bonus in (0.03,):
                    for flip_penalty in (0.04, 0.06):
                        for fill_penalty in (0.06, 0.10):
                            name = (
                                "guard_source_risk_fill"
                                f"|swgt{source_weight:.2f}|sa{source_min_actions}|ss{source_support_scale:.0f}"
                                f"|bb{base_bonus:.2f}|flp{flip_penalty:.2f}|fp{fill_penalty:.2f}"
                            )
                            items.append(
                                SourceRiskFillSpec(
                                    name,
                                    0.70,
                                    0.56,
                                    12.0,
                                    5,
                                    0.0,
                                    "max_lcb",
                                    0.8,
                                    0.6,
                                    source_weight,
                                    source_min_actions,
                                    source_support_scale,
                                    base_bonus,
                                    flip_penalty,
                                    fill_penalty,
                                    0.0,
                                )
                            )
    return items


def risk_spec(spec: SourceRiskFillSpec) -> risk_fill.RiskFillSpec:
    return risk_fill.RiskFillSpec(
        spec.name,
        spec.target_share,
        spec.prior,
        spec.prior_weight,
        spec.min_actions,
        spec.z_value,
        spec.merge,
        spec.side_weight,
        spec.guard_weight,
        spec.base_bonus,
        spec.flip_penalty,
        spec.fill_penalty,
        spec.market_weight,
    )


def source_spec(spec: SourceRiskFillSpec) -> risk_fill.RiskFillSpec:
    return risk_fill.RiskFillSpec(
        spec.name,
        spec.target_share,
        spec.prior,
        spec.prior_weight,
        spec.source_min_actions,
        spec.z_value,
        spec.merge,
        spec.side_weight,
        spec.guard_weight,
        spec.base_bonus,
        spec.flip_penalty,
        spec.fill_penalty,
        spec.market_weight,
    )


def source_tokens(candidate: Mapping[str, Any]) -> list[str]:
    source = str(candidate["source"])
    side = str(candidate["side"])
    base_side = str(candidate["base_side"])
    tokens = [f"source={source}", f"source={source}|side={side}", f"source={source}|base={base_side}|side={side}"]
    tokens.extend(f"source={source}|{token}" for token in candidate["tokens"])
    return tokens


def source_history_score(
    source_history: Mapping[str, Mapping[str, int]],
    candidate: Mapping[str, Any],
    spec: SourceRiskFillSpec,
) -> tuple[float, int]:
    return risk_fill.history_score(source_history, source_tokens(candidate), source_spec(spec))


def candidate_score(
    candidate: Mapping[str, Any],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    source_history: Mapping[str, Mapping[str, int]],
    spec: SourceRiskFillSpec,
) -> tuple[float, int]:
    base_score, base_actions = risk_fill.candidate_score(candidate, side_history, guard_history, risk_spec(spec))
    source_value, source_actions = source_history_score(source_history, candidate, spec)
    source_support = min(source_actions / spec.source_support_scale, 1.0)
    score = base_score + spec.source_weight * (source_value - spec.prior) * source_support
    score += 0.0002 * source_actions
    return score, base_actions + source_actions


def update_source_history(
    history: dict[str, dict[str, int]],
    candidates: list[Mapping[str, Any]],
) -> None:
    seen: set[tuple[int, str, str]] = set()
    for candidate in candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        hit = guard.hit_for(row, side)
        for token in source_tokens(candidate):
            identity = (id(row), side, token)
            if identity in seen:
                continue
            seen.add(identity)
            counts = history.setdefault(token, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
    source_history: Mapping[str, Mapping[str, int]],
    spec: SourceRiskFillSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        score, actions = candidate_score(candidate, side_history, guard_history, source_history, spec)
        scored.append((score, actions, -int(candidate["row_index"]), candidate["row"], str(candidate["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.target_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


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
    source_stats = {spec.name: Counter() for spec in all_specs}

    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    source_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            guard.update_segment_history(segment_history, issue_rows)
            repair.update_history(repair_history, issue_rows)
            risk_fill.update_side_history(side_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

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
        guard_selected, _flip_count = guard.select_with_spec(
            issue_rows,
            guard_candidates,
            segment_history,
            risk_fill.GUARD_SPEC,
        )
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        source_by_row_side = {(id(item["row"]), str(item["side"])): str(item["source"]) for item in pool_candidates}

        for spec in all_specs:
            selected = select_with_spec(
                issue_rows,
                pool_candidates,
                side_history,
                selected_guard_history,
                source_history,
                spec,
            )
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = guard.hit_for(row, side)
                    source = source_by_row_side.get((id(row), side), "unknown")
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit
                    source_stats[spec.name][source] += 1
                    source_stats[spec.name][f"{source}_hits"] += hit

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        update_source_history(source_history, pool_candidates)
        guard.update_segment_history(segment_history, issue_rows)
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
    best_name = str(ge70[0]["name"]) if ge70 else ""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "best_source_stats": dict(source_stats.get(best_name, {})),
        "leakage_guards": [
            "Meta strategy, guard selection, and histories are trained only on completed prior issues.",
            "Source-aware histories are updated only after the current issue is scored.",
            "Candidate tokens use pre-match dimensions only.",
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
                "best_side_stats": report["best_side_stats"],
                "best_source_stats": report["best_source_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
