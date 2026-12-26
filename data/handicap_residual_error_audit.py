from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as guard


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_residual_error_audit_latest.json")
SIDES = ("home", "away")


BEST_SPEC = guard.ResidualGuardSpec(
    name="residual_guard_fine|q0.70|mode=market_line_side|p0.52|pw36|a4|gw1.15|scope=selected|guard",
    quota_share=0.70,
    bucket_mode="market_line_side",
    prior_hit=0.52,
    prior_weight=36.0,
    min_actions=4,
    guard_weight=1.15,
    update_scope="selected",
    score_mode="guard",
)


def floor_bucket(value: float, width: float, offset: float = 0.0) -> float:
    return math.floor((value + offset) / width) * width - offset if width > 0.0 else value


def league_bucket(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "league", "") or "").strip()
    return value[:8] if value else "unknown"


def side_sign(side: str) -> float:
    return 1.0 if side == "home" else -1.0


def audit_keys(row: Mapping[str, Any], side: str, side_prob: float) -> dict[str, str]:
    features = base.side_features(row, side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    other = "away" if side == "home" else "home"
    market_diff = base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )
    final_diff = base.safe_float(base.row_value(row, f"final_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"final_{other}_prob", 0.0)
    )
    return {
        "side": side,
        "league": league_bucket(row),
        "line": f"{floor_bucket(line, 0.25, 5.0):.2f}",
        "line_rel": f"{floor_bucket(side_sign(side) * line, 0.25, 5.0):.2f}",
        "line_move_rel": f"{floor_bucket(side_sign(side) * (line - initial_line), 0.10, 5.0):.2f}",
        "quality": f"{floor_bucket(features['quality'], 0.10):.2f}",
        "confidence": f"{floor_bucket(features['confidence'], 0.10):.2f}",
        "cover": f"{floor_bucket(features['cover'], 0.05):.2f}",
        "margin": f"{floor_bucket(features['margin'], 0.05, 2.0):.2f}",
        "ev": f"{floor_bucket(features['ev'], 0.10, 5.0):.2f}",
        "side_prob": f"{floor_bucket(side_prob, 0.05):.2f}",
        "market_diff": f"{floor_bucket(market_diff, 0.10, 2.0):.2f}",
        "final_diff": f"{floor_bucket(final_diff, 0.10, 2.0):.2f}",
        "market_line": guard.bucket_key(row, side, side_prob, "market_line_side"),
        "quality_line": guard.bucket_key(row, side, side_prob, "quality_line_side"),
    }


def update_group(groups: dict[str, dict[str, dict[str, float | int]]], group: str, key: str, hit: int, roi: float) -> None:
    item = groups[group].setdefault(key, {"count": 0, "hits": 0, "roi": 0.0})
    item["count"] = int(item["count"]) + 1
    item["hits"] = int(item["hits"]) + hit
    item["roi"] = float(item["roi"]) + roi


def summarize_groups(groups: Mapping[str, Mapping[str, Mapping[str, Any]]], *, min_count: int) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = {}
    for group, values in groups.items():
        items = []
        for key, stats in values.items():
            count = int(stats.get("count", 0) or 0)
            if count < min_count:
                continue
            hits = int(stats.get("hits", 0) or 0)
            items.append(
                {
                    "key": key,
                    "count": count,
                    "hits": hits,
                    "hit_rate_pct": round(hits / count * 100.0, 2) if count else 0.0,
                    "roi": round(float(stats.get("roi", 0.0) or 0.0), 4),
                }
            )
        output[group] = sorted(items, key=lambda item: (item["hit_rate_pct"], -item["count"]))[:20]
    return output


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    train_rows: list[Mapping[str, Any]] = []
    history: dict[str, dict[str, int]] = {}
    action_groups: dict[str, dict[str, dict[str, float | int]]] = defaultdict(dict)
    watch_groups: dict[str, dict[str, dict[str, float | int]]] = defaultdict(dict)
    action_count = 0
    hit_count = 0
    sample_count = 0
    watch_candidate_hits = 0
    watch_candidate_count = 0
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < guard.MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        model = guard.fit_numeric(train_rows)
        if model is None:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        scored = []
        for row_index, row in enumerate(issue_rows):
            side, side_prob = guard.base_candidate(row, model)
            key = guard.bucket_key(row, side, side_prob, BEST_SPEC.bucket_mode)
            score = guard.guarded_score(row, side, side_prob, key, history, BEST_SPEC)
            scored.append((score, -row_index, row, side, side_prob, key))
        scored.sort(reverse=True)
        target_count = math.ceil(len(issue_rows) * BEST_SPEC.quota_share)
        selected_ids = {id(row) for _score, _neg, row, _side, _side_prob, _key in scored[:target_count]}
        selected_updates = []
        for _score, _neg, row, side, side_prob, key in scored:
            selected = id(row) in selected_ids
            actual_hit = base.hit_for(row, side)
            roi = base.roi_for(row, side)
            keys = audit_keys(row, side, side_prob)
            sample_count += 1
            if selected:
                action_count += 1
                hit_count += actual_hit
                selected_updates.append((row, side, side_prob, key))
                for group, value in keys.items():
                    update_group(action_groups, group, value, actual_hit, roi)
            else:
                watch_candidate_count += 1
                watch_candidate_hits += actual_hit
                for group, value in keys.items():
                    update_group(watch_groups, group, value, actual_hit, roi)
        guard.update_history(history, selected_updates)
        train_rows.extend(issue_rows)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": BEST_SPEC.name,
        "metrics": {
            "sample_count": sample_count,
            "action_count": action_count,
            "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
            "hit_count": hit_count,
            "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
            "watch_candidate_count": watch_candidate_count,
            "watch_candidate_hits": watch_candidate_hits,
            "watch_candidate_hit_rate_pct": round(watch_candidate_hits / watch_candidate_count * 100.0, 2)
            if watch_candidate_count
            else 0.0,
        },
        "skipped_issues": skipped,
        "low_hit_action_buckets_min12": summarize_groups(action_groups, min_count=12),
        "low_hit_watch_buckets_min12": summarize_groups(watch_groups, min_count=12),
        "note": "This is a diagnostic report. Bucket hit rates are ex-post summaries and are not by themselves a deployable rule.",
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(report["metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
