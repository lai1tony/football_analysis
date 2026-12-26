from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_window_probe as rolling
import handicap_sklearn_quota_probe as sklearn_probe


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_candidate_selector_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
CANDIDATE_NAMES = (
    "provider:ev_best",
    "provider:cover_best",
    "provider:ev_cover_blend",
    "numeric:all",
    "rolling:direct300",
    "rolling:direct320",
    "residual:best",
    "rolling:flip300",
    "sklearn:side_logit",
)


@dataclass(frozen=True)
class SelectorSpec:
    name: str
    quota_share: float
    mode: str
    prior: float
    prior_weight: float
    min_actions: int
    consensus_weight: float
    strength_weight: float
    merge: str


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


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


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


def pick_row(row: Mapping[str, Any], name: str, side: str, strength: float) -> dict[str, Any]:
    return {"row": row, "name": name, "side": side, "strength": max(min(strength, 1.0), 0.0)}


def provider_strength(row: Mapping[str, Any], side: str, provider: str) -> float:
    features = base.side_features(row, side)
    if provider == "ev_best":
        return 0.50 + max(min(features["ev"], 0.50), -0.50) * 0.35 + features["margin"] * 0.15
    if provider == "cover_best":
        return features["cover"] * 0.80 + max(features["margin"], -0.50) * 0.20
    return features["cover"] * 0.50 + max(features["ev"], -0.50) * 0.25 + features["confidence"] * 0.25


def select_provider(issue_rows: list[Mapping[str, Any]], provider: str, quota: float = 0.70) -> list[dict[str, Any]]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        side = base.provider_side(row, provider)
        if side not in SIDES:
            continue
        scored.append((provider_strength(row, side, provider), -row_index, row, side))
    scored.sort(reverse=True)
    return [
        pick_row(row, f"provider:{provider}", side, score)
        for score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * quota)]
    ]


def select_numeric(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    *,
    name: str,
    window: int | None,
    quota: float,
    score_mode: str,
) -> list[dict[str, Any]]:
    model_rows = train_rows[-window:] if window else train_rows
    model = residual.fit_numeric(model_rows)
    if model is None:
        return []
    scored: list[tuple[float, int, Mapping[str, Any], str, float]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        score = rolling.prediction_score(row, side, side_prob, score_mode)
        scored.append((score, -row_index, row, side, side_prob))
    scored.sort(reverse=True)
    return [
        pick_row(row, name, side, side_prob)
        for _score, _neg_index, row, side, side_prob in scored[: math.ceil(len(issue_rows) * quota)]
        if side in SIDES
    ]


RESIDUAL_SPEC = residual.ResidualGuardSpec(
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


def select_residual_best(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> tuple[list[dict[str, Any]], list[tuple[Mapping[str, Any], str, float, str]]]:
    model = residual.fit_numeric(train_rows)
    if model is None:
        return [], []
    scored: list[tuple[float, int, Mapping[str, Any], str, float, str]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        key = residual.bucket_key(row, side, side_prob, RESIDUAL_SPEC.bucket_mode)
        score = residual.guarded_score(row, side, side_prob, key, history, RESIDUAL_SPEC)
        scored.append((score, -row_index, row, side, side_prob, key))
    scored.sort(reverse=True)
    selected = scored[: math.ceil(len(issue_rows) * RESIDUAL_SPEC.quota_share)]
    picks = [pick_row(row, "residual:best", side, side_prob) for _score, _neg, row, side, side_prob, _key in selected]
    updates = [(row, side, side_prob, key) for _score, _neg, row, side, side_prob, key in selected]
    return picks, updates


def select_sklearn_logit(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    quota: float = 0.70,
) -> list[dict[str, Any]]:
    model = sklearn_probe.fit_model(train_rows, "side_logit")
    if model is None:
        return []
    spec = sklearn_probe.SklearnQuotaSpec("sklearn_side_logit", "side_logit", quota, "prob")
    predictions = sklearn_probe.issue_side_predictions(issue_rows, model, "side_logit")
    scored: list[tuple[float, int, Mapping[str, Any], str, float]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = predictions[id(row)]
        score = sklearn_probe.row_score(row, side, side_prob, spec)
        scored.append((score, -row_index, row, side, side_prob))
    scored.sort(reverse=True)
    return [
        pick_row(row, "sklearn:side_logit", side, side_prob)
        for _score, _neg_index, row, side, side_prob in scored[: math.ceil(len(issue_rows) * quota)]
        if side in SIDES
    ]


ROLLING_FLIP = {
    "window": 300,
    "mode": "market_line_side",
    "threshold": 0.46,
    "min_actions": 8,
    "prior": 0.50,
    "prior_weight": 12.0,
    "quota": 0.70,
    "score_mode": "prob_quality",
}


def select_rolling_flip(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
) -> tuple[list[dict[str, Any]], list[tuple[str, int]]]:
    model = residual.fit_numeric(train_rows[-int(ROLLING_FLIP["window"]) :])
    if model is None:
        return [], []
    scored: list[tuple[float, int, Mapping[str, Any], str, str, str, bool, float]] = []
    for row_index, row in enumerate(issue_rows):
        side, side_prob = residual.base_candidate(row, model)
        key = rolling.bucket_key(row, side, str(ROLLING_FLIP["mode"]))
        rate, actions = rolling.adjusted_rate(
            history.get(key, {}),
            float(ROLLING_FLIP["prior"]),
            float(ROLLING_FLIP["prior_weight"]),
        )
        final_side = other_side(side) if actions >= int(ROLLING_FLIP["min_actions"]) and rate < float(ROLLING_FLIP["threshold"]) else side
        flipped = final_side != side
        score = rolling.prediction_score(row, side, side_prob, str(ROLLING_FLIP["score_mode"])) - (0.02 if flipped else 0.0)
        scored.append((score, -row_index, row, final_side, side, key, flipped, side_prob))
    scored.sort(reverse=True)
    selected = scored[: math.ceil(len(issue_rows) * float(ROLLING_FLIP["quota"]))]
    picks = [
        pick_row(row, "rolling:flip300", final_side, side_prob)
        for _score, _neg, row, final_side, _base_side, _key, _flipped, side_prob in selected
        if final_side in SIDES
    ]
    updates = [
        (key, hit_for(row, base_side))
        for _score, _neg, row, _final_side, base_side, key, _flipped, _side_prob in selected
    ]
    return picks, updates


def issue_candidate_picks(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    residual_history: Mapping[str, Mapping[str, int]],
    rolling_flip_history: Mapping[str, Mapping[str, int]],
) -> tuple[list[dict[str, Any]], list[tuple[Mapping[str, Any], str, float, str]], list[tuple[str, int]]]:
    picks: list[dict[str, Any]] = []
    picks.extend(select_provider(issue_rows, "ev_best"))
    picks.extend(select_provider(issue_rows, "cover_best"))
    picks.extend(select_provider(issue_rows, "ev_cover_blend"))
    picks.extend(
        select_numeric(
            train_rows,
            issue_rows,
            name="numeric:all",
            window=None,
            quota=0.70,
            score_mode="prob_quality",
        )
    )
    picks.extend(
        select_numeric(
            train_rows,
            issue_rows,
            name="rolling:direct300",
            window=300,
            quota=0.70,
            score_mode="prob_quality",
        )
    )
    picks.extend(
        select_numeric(
            train_rows,
            issue_rows,
            name="rolling:direct320",
            window=320,
            quota=0.70,
            score_mode="prob_quality",
        )
    )
    residual_picks, residual_updates = select_residual_best(train_rows, issue_rows, residual_history)
    rolling_picks, rolling_updates = select_rolling_flip(train_rows, issue_rows, rolling_flip_history)
    picks.extend(residual_picks)
    picks.extend(rolling_picks)
    picks.extend(select_sklearn_logit(train_rows, issue_rows))
    return picks, residual_updates, rolling_updates


def market_diff(row: Mapping[str, Any], side: str) -> float:
    other = other_side(side)
    return base.safe_float(base.row_value(row, f"market_{side}_prob", 0.0)) - base.safe_float(
        base.row_value(row, f"market_{other}_prob", 0.0)
    )


def reliability_keys(row: Mapping[str, Any], pick: Mapping[str, Any], side_count: int, total_count: int) -> dict[str, str]:
    side = str(pick["side"])
    name = str(pick["name"])
    line = floor_bucket(base.row_value(row, "handicap_line", 0.0), 0.25, 5.0)
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    market = floor_bucket(market_diff(row, side), 0.10, 2.0)
    confidence = floor_bucket(base.row_value(row, "handicap_confidence", 0.0), 0.10)
    vote = f"{side_count}-{max(total_count - side_count, 0)}"
    return {
        "global": f"candidate={name}",
        "candidate_side": f"candidate={name}|side={side}",
        "line": f"candidate={name}|line={line:.2f}|side={side}",
        "market_line": f"candidate={name}|market={market:.2f}|line={line:.2f}|side={side}",
        "quality_line": f"candidate={name}|quality={quality:.2f}|line={line:.2f}|side={side}",
        "confidence_line": f"candidate={name}|conf={confidence:.2f}|line={line:.2f}|side={side}",
        "vote": f"vote={vote}|side={side}",
        "vote_line": f"vote={vote}|line={line:.2f}|side={side}",
        "vote_market": f"vote={vote}|market={market:.2f}|side={side}",
    }


def mode_keys(mode: str) -> tuple[str, ...]:
    if mode == "global":
        return ("global",)
    if mode == "line":
        return ("line", "candidate_side", "global")
    if mode == "market":
        return ("market_line", "line", "global")
    if mode == "quality":
        return ("quality_line", "line", "global")
    if mode == "confidence":
        return ("confidence_line", "line", "global")
    if mode == "vote":
        return ("vote", "vote_line", "global")
    if mode == "vote_market":
        return ("vote_market", "vote_line", "global")
    return ("market_line", "quality_line", "confidence_line", "line", "vote_line", "global")


def reliability_score(
    history: Mapping[str, Mapping[str, int]],
    keys: Mapping[str, str],
    spec: SelectorSpec,
) -> tuple[float, int]:
    values: list[tuple[float, int]] = []
    for key_name in mode_keys(spec.mode):
        rate, actions = adjusted_rate(history.get(keys[key_name], {}), spec.prior, spec.prior_weight)
        if actions >= spec.min_actions:
            values.append((rate, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max":
        return max(values, key=lambda item: (item[0], item[1]))
    if spec.merge == "top2":
        top = sorted(values, key=lambda item: (item[0], item[1]), reverse=True)[:2]
        total_weight = sum(max(actions, 1) for _rate, actions in top)
        return sum(rate * max(actions, 1) for rate, actions in top) / total_weight, sum(actions for _rate, actions in top)
    total_weight = sum(max(actions, 1) for _rate, actions in values)
    return sum(rate * max(actions, 1) for rate, actions in values) / total_weight, sum(actions for _rate, actions in values)


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    picks_by_row: Mapping[int, list[dict[str, Any]]],
    history: Mapping[str, Mapping[str, int]],
    spec: SelectorSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        picks = picks_by_row.get(id(row), [])
        if not picks:
            continue
        side_counts = Counter(str(pick["side"]) for pick in picks if str(pick["side"]) in SIDES)
        total = sum(side_counts.values())
        if total <= 0:
            continue
        side_scores: dict[str, list[float]] = defaultdict(list)
        for pick in picks:
            side = str(pick["side"])
            if side not in SIDES:
                continue
            keys = reliability_keys(row, pick, side_counts[side], total)
            rate, actions = reliability_score(history, keys, spec)
            support = min(actions / 60.0, 1.0)
            consensus = side_counts[side] / total
            score = (
                rate
                + spec.consensus_weight * consensus
                + spec.strength_weight * float(pick.get("strength", 0.0))
                + 0.015 * support
            )
            side_scores[side].append(score)
        if not side_scores:
            continue
        merged: list[tuple[float, str]] = []
        for side, values in side_scores.items():
            values.sort(reverse=True)
            if spec.merge == "top2" and len(values) > 1:
                merged.append(((values[0] + values[1]) / 2.0, side))
            elif spec.merge == "avg":
                merged.append((sum(values) / len(values), side))
            else:
                merged.append((values[0], side))
        merged.sort(reverse=True)
        best_score, best_side = merged[0]
        scored.append((best_score, -row_index, row, best_side))
    scored.sort(reverse=True)
    target = math.ceil(len(issue_rows) * spec.quota_share)
    return {id(row): side for _score, _neg, row, side in scored[:target]}


def update_selector_history(
    history: dict[str, dict[str, int]],
    picks_by_row: Mapping[int, list[dict[str, Any]]],
) -> None:
    for picks in picks_by_row.values():
        if not picks:
            continue
        row = picks[0]["row"]
        side_counts = Counter(str(pick["side"]) for pick in picks if str(pick["side"]) in SIDES)
        total = sum(side_counts.values())
        if total <= 0:
            continue
        seen: set[tuple[str, str]] = set()
        for pick in picks:
            side = str(pick["side"])
            if side not in SIDES:
                continue
            keys = reliability_keys(row, pick, side_counts[side], total)
            for key in keys.values():
                identity = (key, side)
                if identity in seen:
                    continue
                seen.add(identity)
                counts = history.setdefault(key, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit_for(row, side)


def specs() -> list[SelectorSpec]:
    items: list[SelectorSpec] = []
    for quota in (0.70, 0.71):
        for mode in ("line", "market", "vote_market", "hybrid"):
            for prior in (0.52, 0.56):
                for weight in (12.0, 24.0):
                    for min_actions in (0, 6):
                        for consensus_weight in (0.0, 0.025):
                            for strength_weight in (0.0, 0.025):
                                for merge in ("max", "top2"):
                                    name = (
                                        f"selector|q{quota:.2f}|mode={mode}|p{prior:.2f}|pw{weight:.0f}"
                                        f"|a{min_actions}|cw{consensus_weight:.3f}|sw{strength_weight:.3f}|{merge}"
                                    )
                                    items.append(
                                        SelectorSpec(
                                            name,
                                            quota,
                                            mode,
                                            prior,
                                            weight,
                                            min_actions,
                                            consensus_weight,
                                            strength_weight,
                                            merge,
                                        )
                                    )
    return items


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    candidate_stats: dict[str, dict[str, int]] = {
        name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for name in CANDIDATE_NAMES
    }
    oracle_stats = {"sample_count": 0, "union_actions": 0, "oracle_hits": 0}
    oracle_by_side_set: dict[str, dict[str, int]] = defaultdict(
        lambda: {"sample_count": 0, "action_count": 0, "hit_count": 0}
    )
    selector_history: dict[str, dict[str, int]] = {}
    residual_history: dict[str, dict[str, int]] = {}
    rolling_flip_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            continue

        picks, residual_updates, rolling_updates = issue_candidate_picks(
            train_rows,
            issue_rows,
            residual_history,
            rolling_flip_history,
        )
        picks_by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for pick in picks:
            picks_by_row[id(pick["row"])].append(pick)

        for name in CANDIDATE_NAMES:
            candidate_stats[name]["sample_count"] += len(issue_rows)

        for row in issue_rows:
            oracle_stats["sample_count"] += 1
            sides = {str(pick["side"]) for pick in picks_by_row.get(id(row), []) if str(pick["side"]) in SIDES}
            side_set_key = "+".join(sorted(sides)) if sides else "none"
            oracle_by_side_set[side_set_key]["sample_count"] += 1
            if sides:
                oracle_stats["union_actions"] += 1
                oracle_by_side_set[side_set_key]["action_count"] += 1
                if actual_side(row) in sides:
                    oracle_stats["oracle_hits"] += 1
                    oracle_by_side_set[side_set_key]["hit_count"] += 1
            for pick in picks_by_row.get(id(row), []):
                name = str(pick["name"])
                side = str(pick["side"])
                if side in SIDES:
                    candidate_stats[name]["action_count"] += 1
                    candidate_stats[name]["hit_count"] += hit_for(row, side)

        for spec in all_specs:
            selected = select_with_spec(issue_rows, picks_by_row, selector_history, spec)
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)

        update_selector_history(selector_history, picks_by_row)
        residual.update_history(residual_history, residual_updates)
        for key, base_hit in rolling_updates:
            counts = rolling_flip_history.setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += base_hit
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ranked_ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    candidate_summary = {
        name: summarize(values)
        for name, values in sorted(candidate_stats.items(), key=lambda item: item[0])
    }
    union_actions = oracle_stats["union_actions"]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ranked_ge70[0] if ranked_ge70 else {},
        "top_with_action_share_ge_70": ranked_ge70[:25],
        "candidate_summary": candidate_summary,
        "candidate_union_oracle": {
            "sample_count": oracle_stats["sample_count"],
            "action_count": union_actions,
            "action_share_pct": round(union_actions / oracle_stats["sample_count"] * 100.0, 2)
            if oracle_stats["sample_count"]
            else 0.0,
            "oracle_hit_count_if_pick_any_correct_side": oracle_stats["oracle_hits"],
            "oracle_hit_rate_pct": round(oracle_stats["oracle_hits"] / union_actions * 100.0, 2)
            if union_actions
            else 0.0,
            "deployable": False,
        },
        "candidate_union_oracle_by_side_set": {
            name: summarize(values) for name, values in sorted(oracle_by_side_set.items())
        },
        "leakage_guards": [
            "Candidate models train only on issues before the scored issue.",
            "Selector reliability history is updated only after each issue is fully scored.",
            "Residual and rolling flip histories are also updated only after issue scoring.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used for side selection.",
        ],
    }
    return report


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "candidate_union_oracle": report["candidate_union_oracle"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
