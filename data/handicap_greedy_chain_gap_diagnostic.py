from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_guard_risk_dynamic_fill_probe as dynamic
import handicap_greedy_chain_row_flip_probe as row_flip
import handicap_issue_greedy_followup_chain_probe as chain_probe


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_greedy_chain_gap_diagnostic_latest.json")
TARGET_SHARE = 0.70
QUOTA_CANDIDATES = (0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00)


def summarize(stats: dict[str, int]) -> dict[str, Any]:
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


def safe_corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= 0.0 or y_var <= 0.0:
        return 0.0
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return cov / math.sqrt(x_var * y_var)


def build_chain_states() -> tuple[list[Any], list[dict[str, Any]], int]:
    states, skipped, sample_count = chain_probe.build_initial_states()
    for index, spec in enumerate(row_flip.CHAIN_STAGE_SPECS, start=1):
        states = chain_probe.apply_to_states(states, spec, f"stage{index}")
    return states, skipped, sample_count


def choose_oracle(state: Any, stats: dict[str, int], allow_flip: bool) -> tuple[float, bool, int, int]:
    best: tuple[int, float, int, float, bool] | None = None
    for quota in QUOTA_CANDIDATES:
        count = dynamic.select_count(state.issue_size, stats, quota, TARGET_SHARE)
        side_options = (False, True) if allow_flip else (state.flip,)
        for use_flip in side_options:
            hits = state.flip_prefix_hits[count] if use_flip else state.normal_prefix_hits[count]
            rate = hits / count if count else 0.0
            candidate = (hits, rate, -count, quota, use_flip)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return state.quota, state.flip, 0, 0
    hits, _rate, neg_count, quota, use_flip = best
    return quota, use_flip, -neg_count, hits


def replay() -> dict[str, Any]:
    states, skipped, sample_count = build_chain_states()
    current_stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    oracle_quota_stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    oracle_flip_stats = {"sample_count": 0, "action_count": 0, "hit_count": 0}
    records: list[dict[str, Any]] = []

    for state in states:
        current_count = dynamic.select_count(state.issue_size, current_stats, state.quota, TARGET_SHARE)
        current_hits = state.flip_prefix_hits[current_count] if state.flip else state.normal_prefix_hits[current_count]
        current_stats["sample_count"] += state.issue_size
        current_stats["action_count"] += current_count
        current_stats["hit_count"] += current_hits

        oracle_quota, oracle_quota_flip, oracle_quota_count, oracle_quota_hits = choose_oracle(state, oracle_quota_stats, False)
        oracle_quota_stats["sample_count"] += state.issue_size
        oracle_quota_stats["action_count"] += oracle_quota_count
        oracle_quota_stats["hit_count"] += oracle_quota_hits

        oracle_flip_quota, oracle_flip_side, oracle_flip_count, oracle_flip_hits = choose_oracle(state, oracle_flip_stats, True)
        oracle_flip_stats["sample_count"] += state.issue_size
        oracle_flip_stats["action_count"] += oracle_flip_count
        oracle_flip_stats["hit_count"] += oracle_flip_hits

        records.append(
            {
                "issue": state.issue,
                "match_label": state.match_label,
                "current_quota": state.quota,
                "current_flip": state.flip,
                "current_count": current_count,
                "current_hits": current_hits,
                "oracle_quota": oracle_quota,
                "oracle_quota_count": oracle_quota_count,
                "oracle_quota_hits": oracle_quota_hits,
                "oracle_flip_quota": oracle_flip_quota,
                "oracle_flip_side": oracle_flip_side,
                "oracle_flip_count": oracle_flip_count,
                "oracle_flip_hits": oracle_flip_hits,
                "delta_quota_hits": oracle_quota_hits - current_hits,
                "delta_flip_hits": oracle_flip_hits - current_hits,
                "delta_quota_count": oracle_quota_count - current_count,
                "features": state.features,
            }
        )

    labels = {
        "delta_quota_hits": [float(record["delta_quota_hits"]) for record in records],
        "delta_flip_hits": [float(record["delta_flip_hits"]) for record in records],
        "delta_quota_count": [float(record["delta_quota_count"]) for record in records],
        "oracle_quota": [float(record["oracle_quota"]) for record in records],
    }
    feature_keys = sorted({key for record in records for key in record["features"]})
    correlations: dict[str, list[dict[str, Any]]] = {}
    for label_key, values in labels.items():
        ranked: list[dict[str, Any]] = []
        for feature_key in feature_keys:
            xs = [float(record["features"].get(feature_key, 0.0)) for record in records]
            corr = safe_corr(xs, values)
            if corr:
                ranked.append({"feature": feature_key, "corr": round(corr, 4), "abs_corr": round(abs(corr), 4)})
        ranked.sort(key=lambda item: item["abs_corr"], reverse=True)
        correlations[label_key] = ranked[:50]

    issue_gaps = sorted(
        [{key: value for key, value in record.items() if key != "features"} for record in records],
        key=lambda item: (int(item["delta_flip_hits"]), int(item["delta_quota_hits"])),
        reverse=True,
    )
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "skipped_issues": skipped,
        "current_total": summarize(current_stats),
        "oracle_quota_total": summarize(oracle_quota_stats),
        "oracle_quota_flip_total": summarize(oracle_flip_stats),
        "target_correlations": correlations,
        "top_issue_gaps": issue_gaps[:30],
        "leakage_note": "Diagnostic only: oracle labels use current issue outcomes after strict chain scoring.",
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "current_total": report["current_total"],
                "oracle_quota_total": report["oracle_quota_total"],
                "oracle_quota_flip_total": report["oracle_quota_flip_total"],
                "top_delta_quota_corr": report["target_correlations"]["delta_quota_hits"][:10],
                "top_delta_flip_corr": report["target_correlations"]["delta_flip_hits"][:10],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
