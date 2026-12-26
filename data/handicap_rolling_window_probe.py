from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_rolling_window_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = {"home", "away"}


def actual_side(row: Mapping[str, Any]) -> str:
    value = str(base.row_value(row, "handicap_actual_result", "") or "").strip()
    return value if value in {"home", "away", "push"} else ""


def hit_for(row: Mapping[str, Any], side: str) -> int:
    return 1 if side in SIDES and actual_side(row) == side else 0


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def floor_bucket(value: Any, width: float, offset: float = 0.0) -> float:
    numeric = base.safe_float(value)
    return math.floor((numeric + offset) / width) * width - offset if width > 0.0 else numeric


def bucket_key(row: Mapping[str, Any], side: str, mode: str) -> str:
    other = other_side(side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    features = base.side_features(row, side)
    market_diff = base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )
    if mode == "quality_line_side":
        return f"quality={floor_bucket(features['quality'], 0.10):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    if mode == "market_line_side":
        return f"market={floor_bucket(market_diff, 0.10, 2.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"
    return f"line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}"


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def prediction_score(row: Mapping[str, Any], side: str, side_prob: float, score_mode: str) -> float:
    features = base.side_features(row, side)
    if score_mode == "prob_cover":
        return side_prob * 0.55 + features["cover"] * 0.30 + features["margin"] * 0.15
    if score_mode == "prob_ev":
        return side_prob * 0.55 + max(features["ev"], -0.80) * 0.25 + features["margin"] * 0.20
    if score_mode == "prob_margin":
        return side_prob * 0.50 + abs(features["margin"]) * 0.30 + features["confidence"] * 0.20
    if score_mode == "prob_quality":
        return side_prob * 0.65 + features["quality"] * 0.20 + features["confidence"] * 0.15
    return side_prob


def summarize(stats: Mapping[str, int]) -> dict[str, Any]:
    sample_count = int(stats.get("sample_count", 0) or 0)
    action_count = int(stats.get("action_count", 0) or 0)
    hit_count = int(stats.get("hit_count", 0) or 0)
    flip_count = int(stats.get("flip_count", 0) or 0)
    flip_hits = int(stats.get("flip_hits", 0) or 0)
    return {
        "sample_count": sample_count,
        "action_count": action_count,
        "action_share_pct": round(action_count / sample_count * 100.0, 2) if sample_count else 0.0,
        "hit_count": hit_count,
        "hit_rate_pct": round(hit_count / action_count * 100.0, 2) if action_count else 0.0,
        "flip_count": flip_count,
        "flip_hit_rate_pct": round(flip_hits / flip_count * 100.0, 2) if flip_count else 0.0,
    }


def direct_specs() -> list[tuple[int, float, str]]:
    windows = list(range(300, 561, 20)) + [240, 260, 280, 600, 700]
    quotas = [0.70, 0.71, 0.72, 0.73, 0.74, 0.76, 0.78]
    score_modes = ["prob", "prob_cover", "prob_ev", "prob_margin", "prob_quality"]
    return [(window, quota, score_mode) for window in windows for quota in quotas for score_mode in score_modes]


def flip_specs() -> list[tuple[int, str, float, int, float, float, float, str]]:
    specs: list[tuple[int, str, float, int, float, float, float, str]] = []
    for window in (280, 300, 320, 340):
        for mode in ("quality_line_side", "market_line_side", "line_side"):
            for threshold in (0.42, 0.46, 0.50, 0.54):
                for min_actions in (4, 8, 12):
                    for prior in (0.50, 0.54):
                        for prior_weight in (12.0, 24.0, 36.0):
                            for quota in (0.70, 0.71):
                                for score_mode in ("prob_quality", "prob_cover"):
                                    specs.append(
                                        (
                                            window,
                                            mode,
                                            threshold,
                                            min_actions,
                                            prior,
                                            prior_weight,
                                            quota,
                                            score_mode,
                                        )
                                    )
    return specs


def replay_direct(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    specs = direct_specs()
    stats = {spec: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in specs}
    train_rows: list[Mapping[str, Any]] = []
    for _issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            train_rows.extend(issue_rows)
            continue
        models = {window: residual.fit_numeric(train_rows[-window:]) for window in {spec[0] for spec in specs}}
        scored_by_window: dict[tuple[int, str], list[tuple[float, int, Mapping[str, Any], str]]] = {}
        for window, model in models.items():
            if model is None:
                continue
            for row_index, row in enumerate(issue_rows):
                side, side_prob = residual.base_candidate(row, model)
                for score_mode in {spec[2] for spec in specs if spec[0] == window}:
                    scored_by_window.setdefault((window, score_mode), []).append(
                        (prediction_score(row, side, side_prob, score_mode), -row_index, row, side)
                    )
        for spec in specs:
            window, quota, score_mode = spec
            stat = stats[spec]
            scored = scored_by_window.get((window, score_mode), [])
            if not scored:
                stat["sample_count"] += len(issue_rows)
                continue
            scored.sort(reverse=True)
            selected = {
                id(row): side
                for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * quota)]
            }
            for row in issue_rows:
                stat["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    stat["action_count"] += 1
                    stat["hit_count"] += hit_for(row, side)
        train_rows.extend(issue_rows)
    ranked = [
        {
            "name": f"rolling_direct|w{window}|q{quota:.2f}|{score_mode}",
            "spec": {"window": window, "quota": quota, "score_mode": score_mode},
            "metrics": summarize(stat),
        }
        for (window, quota, score_mode), stat in stats.items()
    ]
    return sorted(
        [item for item in ranked if item["metrics"]["action_share_pct"] >= 70.0],
        key=lambda item: (
            item["metrics"]["hit_rate_pct"],
            item["metrics"]["action_share_pct"],
            item["metrics"]["hit_count"],
        ),
        reverse=True,
    )


def replay_flip(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    specs = flip_specs()
    stats = {
        spec: {"sample_count": 0, "action_count": 0, "hit_count": 0, "flip_count": 0, "flip_hits": 0}
        for spec in specs
    }
    histories = {spec: {} for spec in specs}
    train_rows: list[Mapping[str, Any]] = []
    for _issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            train_rows.extend(issue_rows)
            continue
        models = {window: residual.fit_numeric(train_rows[-window:]) for window in {spec[0] for spec in specs}}
        candidates_by_window: dict[int, list[tuple[int, Mapping[str, Any], str, float]]] = {}
        for window, model in models.items():
            if model is None:
                continue
            candidates_by_window[window] = [
                (row_index, row, *residual.base_candidate(row, model))
                for row_index, row in enumerate(issue_rows)
            ]
        pending_updates: dict[tuple[int, str, float, int, float, float, float, str], list[tuple[str, int]]] = {
            spec: [] for spec in specs
        }
        for spec in specs:
            window, mode, threshold, min_actions, prior, prior_weight, quota, score_mode = spec
            stat = stats[spec]
            candidates = candidates_by_window.get(window)
            if not candidates:
                stat["sample_count"] += len(issue_rows)
                continue
            scored: list[tuple[float, int, Mapping[str, Any], str, str, str, bool]] = []
            history = histories[spec]
            for row_index, row, side, side_prob in candidates:
                key = bucket_key(row, side, mode)
                bucket_rate, actions = adjusted_rate(history.get(key, {}), prior, prior_weight)
                final_side = other_side(side) if actions >= min_actions and bucket_rate < threshold else side
                flipped = final_side != side
                score = prediction_score(row, side, side_prob, score_mode) - (0.02 if flipped else 0.0)
                scored.append((score, -row_index, row, final_side, side, key, flipped))
            scored.sort(reverse=True)
            selected_ids = {
                id(row)
                for _score, _neg_index, row, _final_side, _base_side, _key, _flipped in scored[
                    : math.ceil(len(issue_rows) * quota)
                ]
            }
            for _score, _neg_index, row, final_side, base_side, key, flipped in scored:
                chosen = final_side if id(row) in selected_ids else ""
                stat["sample_count"] += 1
                if chosen in SIDES:
                    stat["action_count"] += 1
                    row_hit = hit_for(row, chosen)
                    stat["hit_count"] += row_hit
                    if flipped:
                        stat["flip_count"] += 1
                        stat["flip_hits"] += row_hit
                    pending_updates[spec].append((key, hit_for(row, base_side)))
        for spec, updates in pending_updates.items():
            history = histories[spec]
            for key, base_hit in updates:
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += base_hit
        train_rows.extend(issue_rows)
    ranked = [
        {
            "name": (
                f"rolling_flip|w{window}|mode={mode}|th{threshold:.2f}|a{min_actions}"
                f"|p{prior:.2f}|pw{prior_weight:.0f}|q{quota:.2f}|{score_mode}"
            ),
            "spec": {
                "window": window,
                "mode": mode,
                "threshold": threshold,
                "min_actions": min_actions,
                "prior": prior,
                "prior_weight": prior_weight,
                "quota": quota,
                "score_mode": score_mode,
            },
            "metrics": summarize(stat),
        }
        for (window, mode, threshold, min_actions, prior, prior_weight, quota, score_mode), stat in stats.items()
    ]
    return sorted(
        [item for item in ranked if item["metrics"]["action_share_pct"] >= 70.0],
        key=lambda item: (
            item["metrics"]["hit_rate_pct"],
            item["metrics"]["action_share_pct"],
            item["metrics"]["hit_count"],
        ),
        reverse=True,
    )


def main() -> int:
    rows = base.load_rows()
    direct = replay_direct(rows)
    flip = replay_flip(rows)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "best_direct_with_action_share_ge_70": direct[0] if direct else {},
        "top_direct_with_action_share_ge_70": direct[:25],
        "best_flip_with_action_share_ge_70": flip[0] if flip else {},
        "top_flip_with_action_share_ge_70": flip[:25],
        "leakage_guards": [
            "Each issue trains numeric models only on prior issues.",
            "Flip bucket histories are updated only after an issue is scored.",
            "Current issue labels are used only for scoring after side selection.",
            "No match_id side map or final strategy recommendation is used.",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_flip_with_action_share_ge_70"] or report["best_direct_with_action_share_ge_70"]
    print(f"wrote {OUTPUT_PATH}")
    print(json.dumps({"best_ge70": best}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
