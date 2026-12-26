from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_sklearn_quota_probe as sklearn_probe


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_strategy_ensemble_audit_latest.json")
SIDES = {"home", "away"}
MIN_TRAIN_SAMPLES = 80


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def add_prediction(stats: dict[str, int], row: Mapping[str, Any], side: str) -> None:
    stats["sample_count"] += 1
    if side not in SIDES:
        return
    stats["action_count"] += 1
    stats["hit_count"] += hit_for(row, side)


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


def select_static_provider(
    issue_rows: list[Mapping[str, Any]],
    provider: str,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side = base.provider_side(row, provider)
        features = base.side_features(row, side)
        score = features["ev"] if provider == "ev_best" else features["cover"] + features["margin"] * 0.25
        scored.append((score, -row_index, row, side))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * 0.70)]
        if side in SIDES
    }


def select_numeric_quota(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
) -> dict[int, str]:
    model = residual.fit_numeric(train_rows)
    if model is None:
        return {}
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        scored.append((side_prob, -row_index, row, side))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * 0.70)]
        if side in SIDES
    }


def select_residual_best(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: dict[str, dict[str, int]],
) -> dict[int, str]:
    selected, selected_update = select_residual_best_candidates(train_rows, issue_rows, history)
    residual.update_history(history, selected_update)
    return selected


def select_residual_best_candidates(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: dict[str, dict[str, int]],
) -> tuple[dict[int, str], list[tuple[Mapping[str, Any], str, float, str]]]:
    spec = residual.ResidualGuardSpec(
        name="residual_best_single",
        quota_share=0.70,
        bucket_mode="market_line_side",
        prior_hit=0.52,
        prior_weight=36.0,
        min_actions=4,
        guard_weight=1.15,
        update_scope="selected",
        score_mode="guard",
    )
    model = residual.fit_numeric(train_rows)
    if model is None:
        return {}, []
    scored: list[tuple[float, int, Mapping[str, Any], str, str]] = []
    candidates: list[tuple[Mapping[str, Any], str, float, str]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        key = residual.bucket_key(row, side, side_prob, spec.bucket_mode)
        score = residual.guarded_score(row, side, side_prob, key, history, spec)
        candidates.append((row, side, side_prob, key))
        scored.append((score, -row_index, row, side, key))
    scored.sort(reverse=True)
    selected_ids = {
        id(row)
        for _score, _neg_index, row, _side, _key in scored[: math.ceil(len(issue_rows) * spec.quota_share)]
    }
    selected_update = [
        (row, side, side_prob, key)
        for row, side, side_prob, key in candidates
        if id(row) in selected_ids
    ]
    return {id(row): side for row, side, _side_prob, _key in selected_update if side in SIDES}, selected_update


def select_sklearn_side_logit(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
) -> dict[int, str]:
    model = sklearn_probe.fit_model(train_rows, "side_logit")
    if model is None:
        return {}
    spec = sklearn_probe.SklearnQuotaSpec(
        "sklearn_side_logit_q70_prob",
        "side_logit",
        0.70,
        "prob",
    )
    predictions = sklearn_probe.issue_side_predictions(issue_rows, model, "side_logit")
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = predictions[id(row)]
        scored.append((sklearn_probe.row_score(row, side, side_prob, spec), -row_index, row, side))
    scored.sort(reverse=True)
    return {
        id(row): side
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * 0.70)]
        if side in SIDES
    }


def audit() -> dict[str, Any]:
    rows = base.load_rows()
    groups = base.rows_by_issue(rows)
    strategies = (
        "market_ev_best",
        "cover_best",
        "numeric_quota",
        "residual_best",
        "sklearn_side_logit",
    )
    strategy_stats = {name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for name in strategies}
    combo_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"sample_count": 0, "action_count": 0, "hit_count": 0}
    )
    oracle_stats = {
        "sample_count": 0,
        "union_action_count": 0,
        "oracle_hit_count": 0,
        "all_selected_action_count": 0,
        "all_selected_oracle_hit_count": 0,
    }
    train_rows: list[Mapping[str, Any]] = []
    skipped_issues: list[dict[str, Any]] = []
    residual_history: dict[str, dict[str, int]] = {}

    for issue, issue_rows in groups:
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped_issues.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            continue

        residual_selected, residual_pending_update = select_residual_best_candidates(
            train_rows,
            issue_rows,
            residual_history,
        )
        selected_by_strategy = {
            "market_ev_best": select_static_provider(issue_rows, "ev_best"),
            "cover_best": select_static_provider(issue_rows, "cover_best"),
            "numeric_quota": select_numeric_quota(train_rows, issue_rows),
            "residual_best": residual_selected,
            "sklearn_side_logit": select_sklearn_side_logit(train_rows, issue_rows),
        }

        for row in issue_rows:
            sides = {name: selected_by_strategy[name].get(id(row), "") for name in strategies}
            for strategy in strategies:
                add_prediction(strategy_stats[strategy], row, sides[strategy])

            selected_sides = [side for side in sides.values() if side in SIDES]
            oracle_stats["sample_count"] += 1
            if selected_sides:
                oracle_stats["union_action_count"] += 1
                if actual_side(row) in selected_sides:
                    oracle_stats["oracle_hit_count"] += 1
            if len(selected_sides) == len(strategies):
                oracle_stats["all_selected_action_count"] += 1
                if actual_side(row) in selected_sides:
                    oracle_stats["all_selected_oracle_hit_count"] += 1

            counts = Counter(selected_sides)
            for min_agree in (2, 3, 4, 5):
                chosen = ""
                if counts:
                    side, count = counts.most_common(1)[0]
                    if count >= min_agree:
                        chosen = side
                add_prediction(combo_stats[f"majority_min{min_agree}"], row, chosen)
            for left, right in (
                ("residual_best", "sklearn_side_logit"),
                ("residual_best", "numeric_quota"),
                ("numeric_quota", "sklearn_side_logit"),
                ("market_ev_best", "cover_best"),
            ):
                chosen = sides[left] if sides[left] in SIDES and sides[left] == sides[right] else ""
                add_prediction(combo_stats[f"agree:{left}+{right}"], row, chosen)

        residual.update_history(residual_history, residual_pending_update)
        train_rows.extend(issue_rows)

    oracle_union_actions = oracle_stats["union_action_count"]
    all_selected_actions = oracle_stats["all_selected_action_count"]
    combo_summaries = {name: summarize(stats) for name, stats in combo_stats.items()}
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "skipped_issues": skipped_issues,
        "individual": {name: summarize(stats) for name, stats in strategy_stats.items()},
        "combos": combo_summaries,
        "top_combos_with_action_share_ge_70": [
            {"name": name, "metrics": metrics}
            for name, metrics in sorted(
                combo_summaries.items(),
                key=lambda item: (item[1]["hit_rate_pct"], item[1]["action_share_pct"]),
                reverse=True,
            )
            if metrics["action_share_pct"] >= 70.0
        ],
        "oracle_union": {
            "sample_count": oracle_stats["sample_count"],
            "union_action_count": oracle_union_actions,
            "union_action_share_pct": round(
                oracle_union_actions / oracle_stats["sample_count"] * 100.0,
                2,
            )
            if oracle_stats["sample_count"]
            else 0.0,
            "oracle_hit_count_if_pick_best_available": oracle_stats["oracle_hit_count"],
            "oracle_hit_rate_on_union_pct": round(
                oracle_stats["oracle_hit_count"] / oracle_union_actions * 100.0,
                2,
            )
            if oracle_union_actions
            else 0.0,
            "all_selected_action_count": all_selected_actions,
            "all_selected_oracle_hit_rate_pct": round(
                oracle_stats["all_selected_oracle_hit_count"] / all_selected_actions * 100.0,
                2,
            )
            if all_selected_actions
            else 0.0,
        },
        "notes": [
            "All model-backed strategies train only on issues before the scored issue.",
            "Residual guard history is updated only after the current issue has been scored.",
            "The oracle_union section is not deployable; it measures candidate-family complementarity only.",
            "No final strategy decisions or current-issue settlement labels are used for side selection.",
        ],
    }


def main() -> int:
    report = audit()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["top_combos_with_action_share_ge_70"][0] if report["top_combos_with_action_share_ge_70"] else {}
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({
        "best_combo_ge70": best,
        "individual": report["individual"],
        "oracle_union": report["oracle_union"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
