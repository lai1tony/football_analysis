from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import current_only_handicap_strategy_search as base
import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_guard_risk_fill_probe as risk_fill
import handicap_history_flip_quota_probe as flip_probe
import handicap_issue_meta_selector_probe as meta
import handicap_issue_quality_quota_probe as issue_quality
import handicap_meta_segment_guard_probe as guard
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_issue_oracle_gap_diagnostic_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


def metric(action_count: int, hit_count: int) -> dict[str, Any]:
    return {
        "action_count": action_count,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
    }


def safe_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return 0.0
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def best_oracle_count(normal_prefix: list[int], flip_prefix: list[int]) -> tuple[int, int, bool]:
    best = (0, 0, False)
    for count in range(len(normal_prefix)):
        normal_hits = int(normal_prefix[count])
        flip_hits = int(flip_prefix[count])
        if normal_hits >= flip_hits:
            candidate = (count, normal_hits, False)
        else:
            candidate = (count, flip_hits, True)
        if count > 0:
            current_rate = candidate[1] / count
            best_rate = best[1] / best[0] if best[0] else -1.0
            if (current_rate, candidate[1], -count) > (best_rate, best[1], -best[0]):
                best = candidate
    return best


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
    issue_examples: list[dict[str, Any]] = []
    rows_out: list[dict[str, Any]] = []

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
        current_meta_features = meta.issue_features(issue_rows, strategy_histories, strategy_names)
        strategy_name = meta.choose_strategy(
            issue_feature_history,
            label_history,
            metric_history,
            current_meta_features,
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
        features = issue_quality.issue_quality_features(issue_rows, scored, current_meta_features, strategy_name)
        features.update(flip_probe.rolling_features(issue_examples))

        normal_prefix = [0]
        flip_prefix = [0]
        for _score, _actions, _neg, row, side, _source in scored:
            normal_prefix.append(normal_prefix[-1] + guard.hit_for(row, side))
            flip_prefix.append(flip_prefix[-1] + guard.hit_for(row, "away" if side == "home" else "home"))
        fixed70_count = min(len(issue_rows), math.ceil(len(issue_rows) * 0.70))
        oracle_count, oracle_hits, oracle_flip = best_oracle_count(normal_prefix, flip_prefix)
        fixed70_hits = normal_prefix[fixed70_count]
        fixed70_flip_hits = flip_prefix[fixed70_count]
        row = {
            "issue": issue,
            "sample_count": len(issue_rows),
            "fixed70_count": fixed70_count,
            "fixed70_hits": fixed70_hits,
            "fixed70_rate": fixed70_hits / fixed70_count if fixed70_count else 0.0,
            "fixed70_flip_hits": fixed70_flip_hits,
            "fixed70_flip_rate": fixed70_flip_hits / fixed70_count if fixed70_count else 0.0,
            "fixed70_flip_advantage": (fixed70_flip_hits - fixed70_hits) / fixed70_count if fixed70_count else 0.0,
            "oracle_count": oracle_count,
            "oracle_hits": oracle_hits,
            "oracle_rate": oracle_hits / oracle_count if oracle_count else 0.0,
            "oracle_flip": oracle_flip,
            "oracle_share": oracle_count / len(issue_rows) if issue_rows else 0.0,
            "oracle_low": 1.0 if oracle_count <= math.floor(len(issue_rows) * 0.45) else 0.0,
            "oracle_high": 1.0 if oracle_count >= math.ceil(len(issue_rows) * 0.86) else 0.0,
            "fixed70_bad": 1.0 if fixed70_hits / fixed70_count < 0.55 else 0.0,
            "fixed70_good": 1.0 if fixed70_hits / fixed70_count >= 0.75 else 0.0,
            "features": features,
        }
        rows_out.append(row)

        labels = flip_probe.issue_labels(issue_rows, scored)
        issue_examples.append({"issue": issue, "features": features, "labels": labels})
        metrics = meta.strategy_issue_metrics(issue_rows, predictions)
        issue_feature_history.append(current_meta_features)
        label_history.append(meta.best_strategy_name(metrics))
        metric_history.append(metrics)
        for name, selected_by_strategy in predictions.items():
            for row_item in issue_rows:
                side = selected_by_strategy.get(id(row_item), "")
                if side in SIDES:
                    strategy_histories[name].append(guard.hit_for(row_item, side))
        risk_fill.update_side_history(side_history, issue_rows)
        risk_fill.update_guard_history(selected_guard_history, issue_rows, guard_selected, base_selected, strategy_name)
        guard.update_segment_history(segment_history, issue_rows)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
        train_rows.extend(issue_rows)

    feature_keys = sorted({key for item in rows_out for key in item["features"] if isinstance(item["features"].get(key), (int, float))})
    targets = ("fixed70_rate", "fixed70_flip_advantage", "oracle_share", "oracle_low", "oracle_high", "fixed70_bad", "fixed70_good")
    correlations: dict[str, list[dict[str, Any]]] = {}
    for target in targets:
        ys = [float(item[target]) for item in rows_out]
        ranked = []
        for key in feature_keys:
            xs = [base.safe_float(item["features"].get(key, 0.0)) for item in rows_out]
            corr = safe_corr(xs, ys)
            if math.isfinite(corr):
                ranked.append({"feature": key, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4)})
        correlations[target] = sorted(ranked, key=lambda item: item["abs_corr"], reverse=True)[:30]

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "evaluated_issues": len(rows_out),
        "skipped_issues": skipped,
        "fixed70_total": metric(sum(item["fixed70_count"] for item in rows_out), sum(item["fixed70_hits"] for item in rows_out)),
        "fixed70_flip_total": metric(sum(item["fixed70_count"] for item in rows_out), sum(max(item["fixed70_hits"], item["fixed70_flip_hits"]) for item in rows_out)),
        "oracle_local_best_total": metric(sum(item["oracle_count"] for item in rows_out), sum(item["oracle_hits"] for item in rows_out)),
        "target_correlations": correlations,
        "issue_rows": [
            {key: value for key, value in item.items() if key != "features"} | {
                "features": {key: round(base.safe_float(item["features"].get(key, 0.0)), 6) for key in feature_keys}
            }
            for item in rows_out
        ],
        "leakage_note": "This is diagnostic only: correlations and oracle labels use current issue outcomes after strict walk-forward scoring.",
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "fixed70_total": report["fixed70_total"],
                "fixed70_flip_total": report["fixed70_flip_total"],
                "oracle_local_best_total": report["oracle_local_best_total"],
                "top_fixed70_rate_corr": report["target_correlations"]["fixed70_rate"][:8],
                "top_oracle_share_corr": report["target_correlations"]["oracle_share"][:8],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
