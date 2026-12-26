from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_issue_meta_selector_probe as meta
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_risk_fill_oracle_quota_diagnostic_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


def metric(sample_count: int, action_count: int, hit_count: int) -> dict[str, Any]:
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def best_score_order_quota(issue_options: list[dict[str, Any]], target_actions: int) -> dict[str, Any]:
    dp: dict[int, tuple[int, list[tuple[str, int, int]]]] = {0: (0, [])}
    for item in issue_options:
        issue = str(item["issue"])
        hits_prefix = list(item["hits_prefix"])
        next_dp: dict[int, tuple[int, list[tuple[str, int, int]]]] = {}
        for action_count, (hit_count, picks) in dp.items():
            for count, issue_hits in enumerate(hits_prefix):
                new_actions = action_count + count
                new_hits = hit_count + issue_hits
                previous = next_dp.get(new_actions)
                if previous is None or new_hits > previous[0]:
                    next_dp[new_actions] = (new_hits, [*picks, (issue, count, issue_hits)])
        dp = next_dp

    best_actions, (best_hits, best_picks) = max(
        ((actions, value) for actions, value in dp.items() if actions >= target_actions),
        key=lambda item: (item[1][0] / item[0], item[1][0], -item[0]),
    )
    return {
        "actions": best_actions,
        "hits": best_hits,
        "picks": [
            {"issue": issue, "action_count": count, "hit_count": hits}
            for issue, count, hits in best_picks
            if count > 0
        ],
    }


def best_score_order_quota_with_flip(issue_options: list[dict[str, Any]], target_actions: int) -> dict[str, Any]:
    dp: dict[int, tuple[int, list[tuple[str, int, int, str]]]] = {0: (0, [])}
    for item in issue_options:
        issue = str(item["issue"])
        normal_prefix = list(item["hits_prefix"])
        flip_prefix = list(item["flip_hits_prefix"])
        next_dp: dict[int, tuple[int, list[tuple[str, int, int, str]]]] = {}
        for action_count, (hit_count, picks) in dp.items():
            for count in range(len(normal_prefix)):
                normal_hits = int(normal_prefix[count])
                flip_hits = int(flip_prefix[count])
                mode = "flip" if flip_hits > normal_hits else "normal"
                issue_hits = max(normal_hits, flip_hits)
                new_actions = action_count + count
                new_hits = hit_count + issue_hits
                previous = next_dp.get(new_actions)
                if previous is None or new_hits > previous[0]:
                    next_dp[new_actions] = (new_hits, [*picks, (issue, count, issue_hits, mode)])
        dp = next_dp

    best_actions, (best_hits, best_picks) = max(
        ((actions, value) for actions, value in dp.items() if actions >= target_actions),
        key=lambda item: (item[1][0] / item[0], item[1][0], -item[0]),
    )
    return {
        "actions": best_actions,
        "hits": best_hits,
        "picks": [
            {"issue": issue, "action_count": count, "hit_count": hits, "mode": mode}
            for issue, count, hits, mode in best_picks
            if count > 0
        ],
    }


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    issue_feature_history: list[dict[str, float]] = []
    label_history: list[str] = []
    metric_history: list[dict[str, dict[str, float | int]]] = []
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    segment_history: dict[str, dict[str, int]] = {}
    side_history: dict[str, dict[str, int]] = {}
    selected_guard_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    issue_options: list[dict[str, Any]] = []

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
        guard_selected, _flip_count = guard.select_with_spec(issue_rows, guard_candidates, segment_history, risk_fill.GUARD_SPEC)
        pool_candidates = risk_fill.build_candidates(issue_rows, guard_selected, base_selected, strategy_name)
        scored = dynamic.scored_candidates(issue_rows, pool_candidates, side_history, selected_guard_history)

        hits_prefix = [0]
        flip_hits_prefix = [0]
        for _score, _actions, _neg, row, side, _source in scored:
            hits_prefix.append(hits_prefix[-1] + guard.hit_for(row, side))
            flip_side = "away" if side == "home" else "home"
            flip_hits_prefix.append(flip_hits_prefix[-1] + guard.hit_for(row, flip_side))
        fixed70_count = math.ceil(len(issue_rows) * 0.70)
        issue_options.append(
            {
                "issue": issue,
                "sample_count": len(issue_rows),
                "hits_prefix": hits_prefix,
                "flip_hits_prefix": flip_hits_prefix,
                "fixed_70": metric(
                    len(issue_rows),
                    fixed70_count,
                    hits_prefix[fixed70_count],
                ),
                "fixed_70_best_flip": metric(
                    len(issue_rows),
                    fixed70_count,
                    max(hits_prefix[fixed70_count], flip_hits_prefix[fixed70_count]),
                ),
                "all_score_order": metric(len(issue_rows), len(issue_rows), hits_prefix[-1]),
            }
        )

        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row in issue_rows:
                side = selected_by_strategy.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    evaluated_rows = sum(int(item["sample_count"]) for item in issue_options)
    target_actions = math.ceil(evaluated_rows * 0.70)
    oracle = best_score_order_quota(issue_options, target_actions)
    flip_oracle = best_score_order_quota_with_flip(issue_options, target_actions)
    fixed_actions = sum(int(item["fixed_70"]["action_count"]) for item in issue_options)
    fixed_hits = sum(int(item["fixed_70"]["hit_count"]) for item in issue_options)
    fixed_flip_hits = sum(int(item["fixed_70_best_flip"]["hit_count"]) for item in issue_options)
    all_actions = sum(int(item["all_score_order"]["action_count"]) for item in issue_options)
    all_hits = sum(int(item["all_score_order"]["hit_count"]) for item in issue_options)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "evaluated_rows": evaluated_rows,
        "target_actions_ge_70": target_actions,
        "skipped_issues": skipped,
        "score_order_oracle_quota": metric(evaluated_rows, int(oracle["actions"]), int(oracle["hits"])),
        "score_order_oracle_quota_with_issue_flip": metric(
            evaluated_rows,
            int(flip_oracle["actions"]),
            int(flip_oracle["hits"]),
        ),
        "score_order_fixed_issue_70": metric(evaluated_rows, fixed_actions, fixed_hits),
        "score_order_fixed_issue_70_with_issue_flip": metric(evaluated_rows, fixed_actions, fixed_flip_hits),
        "score_order_all_rows": metric(evaluated_rows, all_actions, all_hits),
        "oracle_picks": oracle["picks"],
        "flip_oracle_picks": flip_oracle["picks"],
        "issue_fixed_70_ranked": sorted(
            [
                {
                    "issue": item["issue"],
                    "sample_count": item["sample_count"],
                    "fixed_70": item["fixed_70"],
                    "fixed_70_best_flip": item["fixed_70_best_flip"],
                    "all_score_order": item["all_score_order"],
                }
                for item in issue_options
            ],
            key=lambda item: (float(item["fixed_70"]["hit_rate_pct"]), int(item["fixed_70"]["hit_count"])),
        ),
        "diagnostic_note": "Oracle quota is ex-post and not deployable; it only tests whether the strict walk-forward risk-fill score order contains enough signal if issue quotas were perfect.",
        "leakage_guards": [
            "Risk-fill score order is generated with prior-issue histories only.",
            "Current issue labels are used only after scoring to compute diagnostic upper bounds.",
            "No match_id side map, final strategy field, or future settlement result is used to generate candidates or scores.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "score_order_oracle_quota": report["score_order_oracle_quota"],
                "score_order_oracle_quota_with_issue_flip": report["score_order_oracle_quota_with_issue_flip"],
                "score_order_fixed_issue_70": report["score_order_fixed_issue_70"],
                "score_order_fixed_issue_70_with_issue_flip": report["score_order_fixed_issue_70_with_issue_flip"],
                "score_order_all_rows": report["score_order_all_rows"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
