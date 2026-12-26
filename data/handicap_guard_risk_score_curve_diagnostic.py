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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_risk_score_curve_diagnostic_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
SHARES = (0.30, 0.40, 0.50, 0.60, 0.66, 0.70, 0.75, 0.80, 0.90, 1.00)


def metric(sample_count: int, action_count: int, hit_count: int) -> dict[str, Any]:
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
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
    scored_rows: list[dict[str, Any]] = []
    issue_curves = {share: {"sample_count": 0, "action_count": 0, "hit_count": 0} for share in SHARES}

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

        for share in SHARES:
            stats = issue_curves[share]
            stats["sample_count"] += len(issue_rows)
            for _score, _actions, _neg, row, side, source in scored[: math.ceil(len(issue_rows) * share)]:
                stats["action_count"] += 1
                stats["hit_count"] += guard.hit_for(row, side)

        for score, actions, neg, row, side, source in scored:
            scored_rows.append(
                {
                    "issue": issue,
                    "score": float(score),
                    "actions": int(actions),
                    "row_index": -int(neg),
                    "side": side,
                    "source": source,
                    "hit": guard.hit_for(row, side),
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

    sample_count = len(scored_rows)
    global_ranked = sorted(scored_rows, key=lambda item: (item["score"], item["actions"], -item["row_index"]), reverse=True)
    global_curve = {}
    for share in SHARES:
        count = math.ceil(sample_count * share)
        chosen = global_ranked[:count]
        global_curve[f"{share:.2f}"] = metric(sample_count, len(chosen), sum(int(item["hit"]) for item in chosen))

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "evaluated_rows": sample_count,
        "skipped_issues": skipped,
        "issue_quota_curve": {
            f"{share:.2f}": metric(
                int(stats["sample_count"]),
                int(stats["action_count"]),
                int(stats["hit_count"]),
            )
            for share, stats in issue_curves.items()
        },
        "global_score_curve_ex_post": global_curve,
        "score_note": "Global score curve is a diagnostic only; it uses ex-post global sorting of already strict walk-forward scores.",
        "leakage_guards": [
            "Scores are generated with the existing strict walk-forward risk-fill pipeline.",
            "Current issue labels are used only after scoring to evaluate curve points and update histories.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used in score generation.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "issue_quota_curve": report["issue_quota_curve"],
                "global_score_curve_ex_post": report["global_score_curve_ex_post"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
