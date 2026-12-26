from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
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


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_guard_risk_fill_diagnostic_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
BEST_SPEC = risk_fill.RiskFillSpec(
    "guard_risk_fill|p0.56|a5|z0.0|max_lcb|sw0.8|gw0.6|bb0.03|flp0.06|fp0.06|mw0.00",
    0.70,
    0.56,
    12.0,
    5,
    0.0,
    "max_lcb",
    0.8,
    0.6,
    0.03,
    0.06,
    0.06,
    0.0,
)


def summarize(count: int, hits: int) -> dict[str, Any]:
    return {
        "action_count": count,
        "hit_count": hits,
        "hit_rate_pct": round(hits / count * 100.0, 2) if count else 0.0,
    }


def source_summary(counter: Counter[str]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for source in ("guard_base", "fill", "opposite", "guard_flip"):
        count = int(counter.get(source, 0) or 0)
        hits = int(counter.get(f"{source}_hits", 0) or 0)
        if count:
            output[source] = summarize(count, hits)
    return output


def issue_record(
    issue: str,
    issue_rows: list[Mapping[str, Any]],
    selected: Mapping[int, str],
    source_by_row_side: Mapping[tuple[int, str], str],
    scores_by_row_side: Mapping[tuple[int, str], float],
    strategy_name: str,
    current_features: Mapping[str, float],
) -> dict[str, Any]:
    source_counter: Counter[str] = Counter()
    score_values: list[float] = []
    score_hits: list[float] = []
    action_count = 0
    hit_count = 0
    for row in issue_rows:
        side = selected.get(id(row), "")
        if side not in SIDES:
            continue
        hit = guard.hit_for(row, side)
        source = source_by_row_side.get((id(row), side), "unknown")
        score = scores_by_row_side.get((id(row), side), 0.0)
        action_count += 1
        hit_count += hit
        source_counter[source] += 1
        source_counter[f"{source}_hits"] += hit
        score_values.append(score)
        if hit:
            score_hits.append(score)
    misses = action_count - hit_count
    return {
        "issue": issue,
        "strategy": strategy_name,
        "sample_count": len(issue_rows),
        "action_count": action_count,
        "hit_count": hit_count,
        "miss_count": misses,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
        "source_summary": source_summary(source_counter),
        "avg_score": round(sum(score_values) / len(score_values), 5) if score_values else 0.0,
        "avg_hit_score": round(sum(score_hits) / len(score_hits), 5) if score_hits else 0.0,
        "meta_features": {key: round(float(value), 5) for key, value in current_features.items()},
    }


def scored_candidates(
    candidates: list[Mapping[str, Any]],
    side_history: Mapping[str, Mapping[str, int]],
    guard_history: Mapping[str, Mapping[str, int]],
) -> dict[tuple[int, str], float]:
    scores = {}
    for candidate in candidates:
        score, _actions = risk_fill.candidate_score(candidate, side_history, guard_history, BEST_SPEC)
        scores[(id(candidate["row"]), str(candidate["side"]))] = score
    return scores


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
    issue_rows_output: list[dict[str, Any]] = []
    source_counter: Counter[str] = Counter()
    total_actions = 0
    total_hits = 0
    total_samples = 0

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
        source_by_row_side = {(id(item["row"]), str(item["side"])): str(item["source"]) for item in pool_candidates}
        scores_by_row_side = scored_candidates(pool_candidates, side_history, selected_guard_history)
        selected = risk_fill.select_with_spec(issue_rows, pool_candidates, side_history, selected_guard_history, BEST_SPEC)

        total_samples += len(issue_rows)
        for row in issue_rows:
            side = selected.get(id(row), "")
            if side not in SIDES:
                continue
            hit = guard.hit_for(row, side)
            source = source_by_row_side.get((id(row), side), "unknown")
            total_actions += 1
            total_hits += hit
            source_counter[source] += 1
            source_counter[f"{source}_hits"] += hit
        issue_rows_output.append(
            issue_record(issue, issue_rows, selected, source_by_row_side, scores_by_row_side, strategy_name, current_features)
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

    bad = sorted(issue_rows_output, key=lambda item: (item["hit_rate_pct"], -item["action_count"]))[:15]
    good = sorted(issue_rows_output, key=lambda item: (item["hit_rate_pct"], item["action_count"]), reverse=True)[:15]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": BEST_SPEC.name,
        "metrics": {
            "sample_count": total_samples,
            "action_count": total_actions,
            "action_share_pct": round(total_actions / total_samples * 100.0, 2) if total_samples else 0.0,
            "hit_count": total_hits,
            "hit_rate_pct": round(total_hits / total_actions * 100.0, 2) if total_actions else 0.0,
        },
        "source_summary": source_summary(source_counter),
        "skipped_issues": skipped,
        "bad_issues": bad,
        "good_issues": good,
        "all_issues": issue_rows_output,
        "note": "Issue features are pre-match/current issue features, but bad/good labels are ex-post diagnostics only.",
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"metrics": report["metrics"], "source_summary": report["source_summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
