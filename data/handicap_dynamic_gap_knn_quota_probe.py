from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import handicap_dynamic_gap_chain_diagnostic as dynamic_diag
import handicap_dynamic_gap_feature_greedy_probe as dynamic_probe
import handicap_guard_risk_dynamic_fill_probe as dynamic


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_knn_quota_probe_latest.json")
DIAGNOSTIC_PATH = Path(__file__).resolve().with_name("handicap_dynamic_gap_chain_diagnostic_latest.json")
TARGET_SHARE = 0.70
QUOTAS = (0.0, 0.30, 0.35, 0.45, 0.56, 0.66, 0.76, 0.86, 0.95, 1.00)
FLIPS = ("keep", "normal", "flip", "toggle")


@dataclass(frozen=True)
class KnnSpec:
    name: str
    feature_count: int
    min_issues: int
    train_window: int
    neighbor_count: int
    score_mode: str
    quota_weight: float
    min_margin: float
    override_mode: str
    fallback: str


def specs() -> list[KnnSpec]:
    items: list[KnnSpec] = []
    for feature_count in (8, 16, 24):
        for min_issues in (8, 12):
            for train_window in (0, 48):
                for neighbor_count in (5, 9):
                    for score_mode in ("mean", "lcb06"):
                        for quota_weight in (-0.01, 0.0, 0.01):
                            for min_margin in (0.02, 0.05, 0.08):
                                for override_mode in ("quota_only", "raise_only", "all"):
                                    fallback = "current"
                                    window_label = train_window if train_window else "all"
                                    name = (
                                        f"dynamic_gap_knn|f{feature_count}|min{min_issues}|w{window_label}"
                                        f"|k{neighbor_count}|{score_mode}|qw{quota_weight:+.2f}"
                                        f"|m{min_margin:.2f}|{override_mode}|fb={fallback}"
                                    )
                                    items.append(
                                        KnnSpec(
                                            name,
                                            feature_count,
                                            min_issues,
                                            train_window,
                                            neighbor_count,
                                            score_mode,
                                            quota_weight,
                                            min_margin,
                                            override_mode,
                                            fallback,
                                        )
                                    )
    return items


def rank_key(item: dict[str, Any]) -> tuple[float, float, int]:
    metrics = item["metrics"]
    return (
        float(metrics["hit_rate_pct"]),
        float(metrics["action_share_pct"]),
        int(metrics["hit_count"]),
    )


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


def add_top(items: list[dict[str, Any]], item: dict[str, Any], limit: int = 25) -> None:
    items.append(item)
    if len(items) > limit * 2:
        items.sort(key=rank_key, reverse=True)
        del items[limit:]


def feature_keys_from_diagnostic(states: list[Any]) -> list[str]:
    available = {key for state in states for key in state.features}
    report = json.loads(DIAGNOSTIC_PATH.read_text(encoding="utf-8"))
    seen: list[str] = []
    for label_key in ("delta_quota_hits", "delta_flip_hits", "delta_quota_count", "oracle_quota"):
        for item in report.get("target_correlations", {}).get(label_key, []):
            feature_key = str(item.get("feature", ""))
            if feature_key in available and feature_key not in seen and feature_key not in {"issue_number", "issue_mod100"}:
                seen.append(feature_key)
    return seen


def apply_flip(base_flip: bool, flip_override: str) -> bool:
    if flip_override == "normal":
        return False
    if flip_override == "flip":
        return True
    if flip_override == "toggle":
        return not base_flip
    return base_flip


def prefix_hits(state: Any, flip: bool, count: int) -> int:
    capped = max(0, min(state.issue_size, count))
    return state.flip_prefix_hits[capped] if flip else state.normal_prefix_hits[capped]


def distance(current: Any, other: Any, keys: list[str], means: dict[str, float], scales: dict[str, float]) -> float:
    total = 0.0
    for key in keys:
        scale = scales.get(key, 1.0) or 1.0
        current_value = (float(current.features.get(key, 0.0)) - means.get(key, 0.0)) / scale
        other_value = (float(other.features.get(key, 0.0)) - means.get(key, 0.0)) / scale
        total += (current_value - other_value) ** 2
    if current.match_label != other.match_label:
        total += 0.25
    return math.sqrt(total)


def nearest_states(history: list[Any], current: Any, keys: list[str], spec: KnnSpec) -> list[Any]:
    scoped = history[-spec.train_window :] if spec.train_window else history
    if len(scoped) < spec.min_issues:
        return []
    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    for key in keys:
        values = [float(state.features.get(key, 0.0)) for state in scoped]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        means[key] = mean
        scales[key] = math.sqrt(variance) or 1.0
    ranked = sorted((distance(current, state, keys, means, scales), index, state) for index, state in enumerate(scoped))
    return [state for _distance, _index, state in ranked[: spec.neighbor_count]]


def candidate_score(neighbors: list[Any], count: int, quota: float, flip_override: str, spec: KnnSpec) -> float:
    if not neighbors:
        return -1.0
    hits = 0
    actions = 0
    for state in neighbors:
        neighbor_count = max(1, min(state.issue_size, count))
        flip = apply_flip(state.flip, flip_override)
        hits += prefix_hits(state, flip, neighbor_count)
        actions += neighbor_count
    if actions <= 0:
        return -1.0
    rate = hits / actions
    if spec.score_mode == "hits":
        score = hits / len(neighbors)
    elif spec.score_mode == "lcb10":
        score = rate - 1.0 * math.sqrt(max(rate * (1.0 - rate), 0.0) / actions)
    elif spec.score_mode == "lcb06":
        score = rate - 0.6 * math.sqrt(max(rate * (1.0 - rate), 0.0) / actions)
    else:
        score = rate
    return score + spec.quota_weight * quota


def choose_candidate(history: list[Any], state: Any, keys: list[str], stats: dict[str, int], spec: KnnSpec) -> tuple[float, str]:
    selected_keys = keys[: spec.feature_count]
    neighbors = nearest_states(history, state, selected_keys, spec)
    if not neighbors:
        if spec.fallback == "middle":
            return 0.66, "keep"
        return state.quota, "keep"
    baseline_count = dynamic.select_count(state.issue_size, stats, state.quota, TARGET_SHARE)
    baseline_score = candidate_score(neighbors, baseline_count, state.quota, "keep", spec)
    best: tuple[float, float, str] | None = (baseline_score, state.quota, "keep")
    for quota in QUOTAS:
        effective_quota = state.quota if quota <= 0.0 else quota
        if spec.override_mode == "raise_only" and effective_quota < state.quota:
            continue
        count = dynamic.select_count(state.issue_size, stats, effective_quota, TARGET_SHARE)
        for flip_override in FLIPS:
            if spec.override_mode in {"quota_only", "raise_only"} and flip_override != "keep":
                continue
            score = candidate_score(neighbors, count, effective_quota, flip_override, spec)
            candidate = (score, effective_quota, flip_override)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return state.quota, "keep"
    score, quota, flip_override = best
    if score < baseline_score + spec.min_margin:
        return state.quota, "keep"
    return quota, flip_override


def replay() -> dict[str, Any]:
    states, skipped, sample_count = dynamic_diag.build_states()
    feature_keys = feature_keys_from_diagnostic(states)
    all_specs = specs()
    stats_by_spec = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    quota_counts = {spec.name: Counter() for spec in all_specs}
    flip_counts = {spec.name: Counter() for spec in all_specs}
    history: list[Any] = []

    for state in states:
        choice_cache: dict[tuple[int, int, int, int, str, float, str], tuple[float, str]] = {}
        for spec in all_specs:
            cache_key = (
                spec.feature_count,
                spec.min_issues,
                spec.train_window,
                spec.neighbor_count,
                spec.score_mode,
                spec.quota_weight,
                spec.min_margin,
                spec.override_mode,
                spec.fallback,
            )
            spec_stats = stats_by_spec[spec.name]
            if cache_key not in choice_cache:
                choice_cache[cache_key] = choose_candidate(history, state, feature_keys, spec_stats, spec)
            quota, flip_override = choice_cache[cache_key]
            flip = apply_flip(state.flip, flip_override)
            count = dynamic.select_count(state.issue_size, spec_stats, quota, TARGET_SHARE)
            spec_stats["sample_count"] += state.issue_size
            spec_stats["action_count"] += count
            spec_stats["hit_count"] += prefix_hits(state, flip, count)
            quota_counts[spec.name][f"{quota:.2f}"] += 1
            flip_counts[spec.name][flip_override] += 1
        history.append(state)

    top_overall: list[dict[str, Any]] = []
    top_ge70: list[dict[str, Any]] = []
    best_ge70: dict[str, Any] = {}
    best_quota_counts: Counter[str] = Counter()
    best_flip_counts: Counter[str] = Counter()
    for spec in all_specs:
        item = {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats_by_spec[spec.name])}
        add_top(top_overall, item)
        if stats_by_spec[spec.name]["action_count"] / max(stats_by_spec[spec.name]["sample_count"], 1) >= TARGET_SHARE:
            add_top(top_ge70, item)
            if not best_ge70 or rank_key(item) > rank_key(best_ge70):
                best_ge70 = item
                best_quota_counts = quota_counts[spec.name]
                best_flip_counts = flip_counts[spec.name]

    top_overall.sort(key=rank_key, reverse=True)
    top_ge70.sort(key=rank_key, reverse=True)
    baseline_stats, baseline_quota_counts, baseline_match_counts = dynamic_probe.evaluate_states(states)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": sample_count,
        "evaluated_issue_count": len(states),
        "feature_count": len(feature_keys),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "baseline": {
            "metrics": summarize(baseline_stats),
            "quota_counts": dict(baseline_quota_counts),
            "match_counts": dict(baseline_match_counts),
        },
        "best_with_action_share_ge_70": best_ge70,
        "top_with_action_share_ge_70": top_ge70[:25],
        "top_overall": top_overall[:25],
        "best_quota_counts": dict(best_quota_counts),
        "best_flip_counts": dict(best_flip_counts),
        "feature_keys": feature_keys,
        "leakage_guards": [
            "KNN candidate scoring uses only prior issue states, features, and prefix outcomes.",
            "Current issue outcomes are appended to history only after every spec scores the issue.",
            "Coverage debt uses only prior cumulative action/sample counts and current issue size.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as runtime input.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "baseline": report["baseline"],
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_quota_counts": report["best_quota_counts"],
                "best_flip_counts": report["best_flip_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
