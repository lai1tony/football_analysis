from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_rolling_repair_probe as repair


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_segment_stability_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class SegmentSpec:
    name: str
    window: int
    quota_share: float
    key_mode: str
    prior: float
    prior_weight: float
    min_actions: int
    z_value: float
    merge: str
    history_weight: float
    model_weight: float
    market_weight: float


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


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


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


def adjusted_rate(counts: Mapping[str, int], prior: float, weight: float) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + prior * weight) / (actions + weight), actions


def wilson_lower(rate: float, actions: int, z_value: float) -> float:
    if actions <= 0 or z_value <= 0.0:
        return rate
    z2 = z_value * z_value
    denom = 1.0 + z2 / actions
    center = rate + z2 / (2.0 * actions)
    margin = z_value * math.sqrt(max((rate * (1.0 - rate) + z2 / (4.0 * actions)) / actions, 0.0))
    return (center - margin) / denom


def side_value(row: Mapping[str, Any], side: str, home_key: str, away_key: str) -> float:
    home = base.safe_float(base.row_value(row, home_key, 0.0))
    away = base.safe_float(base.row_value(row, away_key, 0.0))
    return home - away if side == "home" else away - home


def payload(row: Mapping[str, Any]) -> dict[str, Any]:
    text = str(base.row_value(row, "feature_payload", "") or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def payload_number(data: Mapping[str, Any], path: tuple[str, ...]) -> float:
    value: Any = data
    for part in path:
        if not isinstance(value, Mapping):
            return 0.0
        value = value.get(part, 0.0)
    return base.safe_float(value)


def candidate_keys(
    row: Mapping[str, Any],
    side: str,
    base_side: str,
    side_prob: float,
    window: int,
) -> dict[str, str]:
    other = other_side(side)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    line_bucket = floor_bucket(line, 0.25, 5.0)
    abs_line = floor_bucket(abs(line), 0.25)
    side_line = line if side == "home" else -line
    side_line_bucket = floor_bucket(side_line, 0.25, 5.0)
    line_move = line - initial_line
    side_move = line_move if side == "home" else -line_move
    fav = int((side == "home" and line < 0.0) or (side == "away" and line > 0.0))
    quality = floor_bucket(base.row_value(row, "quality_score", 0.0), 0.10)
    confidence = floor_bucket(base.row_value(row, "handicap_confidence", 0.0), 0.10)
    cover_margin = base.cover_prob(row, side) - base.cover_prob(row, other)
    ev_value = base.side_ev(row, side)
    league = str(base.row_value(row, "league", "") or "").strip()[:10] or "unknown"
    match_time = str(base.row_value(row, "match_time", "") or "").replace("/", "-")
    month = match_time[:7] if len(match_time) >= 7 else "unknown"
    hour = match_time[11:13] if len(match_time) >= 13 else "unknown"
    data = payload(row)
    xg_diff = payload_number(data, ("xg", "home_xg_per_game")) - payload_number(data, ("xg", "away_xg_per_game"))
    xga_diff = payload_number(data, ("xg", "home_xga_per_game")) - payload_number(data, ("xg", "away_xga_per_game"))
    if side == "away":
        xg_diff = -xg_diff
        xga_diff = -xga_diff
    mv_gap = payload_number(data, ("market_value", "gap_eur_m"))
    mv_ratio = payload_number(data, ("market_value", "ratio"))
    if side == "away":
        mv_gap = -mv_gap
        mv_ratio = 1.0 / mv_ratio if mv_ratio else 0.0
    recent_ppg = side_value(row, side, "recent_home_ppg", "recent_away_ppg")
    split_ppg = side_value(row, side, "home_split_ppg", "away_split_ppg")
    rating = side_value(row, side, "home_rating", "away_rating")
    absence = side_value(row, side, "away_absence_impact", "home_absence_impact")
    rest = side_value(row, side, "rest_days_home", "rest_days_away")
    schedule = side_value(row, side, "schedule_load_away", "schedule_load_home")
    h2h = base.safe_float(base.row_value(row, "h2h_edge", 0.0))
    if side == "away":
        h2h = -h2h
    market = side_value(row, side, "market_home_prob", "market_away_prob")
    final = side_value(row, side, "final_home_prob", "final_away_prob")
    return {
        "side": f"side={side}",
        "line_side": f"line={line_bucket:.2f}|side={side}",
        "side_line": f"side_line={side_line_bucket:.2f}|side={side}",
        "abs_line_side": f"abs_line={abs_line:.2f}|side={side}",
        "fav_abs_line": f"fav={fav}|abs_line={abs_line:.2f}|side={side}",
        "move_line": f"move={floor_bucket(side_move, 0.10, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "base_side": f"base={base_side}|chosen={side}",
        "model_prob": f"prob={floor_bucket(side_prob, 0.05):.2f}|w={window}|side={side}",
        "cover_line": f"cover={floor_bucket(cover_margin, 0.05, 2.0):.2f}|line={line_bucket:.2f}|side={side}",
        "ev_line": f"ev={floor_bucket(ev_value, 0.10, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "market_line": f"market={floor_bucket(market, 0.10, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "final_line": f"final={floor_bucket(final, 0.10, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "quality_line": f"quality={quality:.2f}|line={line_bucket:.2f}|side={side}",
        "conf_line": f"conf={confidence:.2f}|line={line_bucket:.2f}|side={side}",
        "league_line": f"league={league}|line={line_bucket:.2f}|side={side}",
        "month_line": f"month={month}|line={line_bucket:.2f}|side={side}",
        "hour_line": f"hour={hour}|line={line_bucket:.2f}|side={side}",
        "rating_line": f"rating={floor_bucket(rating, 50.0, 1000.0):.0f}|line={line_bucket:.2f}|side={side}",
        "recent_line": f"recent={floor_bucket(recent_ppg, 0.25, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "split_line": f"split={floor_bucket(split_ppg, 0.25, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "absence_line": f"absence={floor_bucket(absence, 0.25, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "rest_line": f"rest={floor_bucket(rest, 1.0, 20.0):.0f}|line={line_bucket:.2f}|side={side}",
        "schedule_line": f"schedule={floor_bucket(schedule, 0.25, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "h2h_line": f"h2h={floor_bucket(h2h, 0.25, 5.0):.2f}|line={line_bucket:.2f}|side={side}",
        "xg_line": f"xg={floor_bucket(xg_diff, 0.10, 5.0):.2f}|xga={floor_bucket(xga_diff, 0.10, 5.0):.2f}|side={side}",
        "market_value_line": f"mv_gap={floor_bucket(mv_gap, 10.0, 1000.0):.0f}|mv_ratio={floor_bucket(mv_ratio, 0.25):.2f}|side={side}",
        "lineup_line": (
            f"lineup={floor_bucket(side_value(row, side, 'lineup_home_availability', 'lineup_away_availability'), 0.10, 2.0):.2f}"
            f"|line={line_bucket:.2f}|side={side}"
        ),
    }


def key_names(mode: str) -> tuple[str, ...]:
    if mode == "core":
        return ("line_side", "side_line", "abs_line_side", "fav_abs_line", "base_side", "side")
    if mode == "market":
        return ("cover_line", "ev_line", "market_line", "final_line", "model_prob", "line_side")
    if mode == "form":
        return ("rating_line", "recent_line", "split_line", "h2h_line", "absence_line", "line_side")
    if mode == "context":
        return ("league_line", "month_line", "hour_line", "quality_line", "conf_line", "line_side")
    if mode == "payload":
        return ("xg_line", "market_value_line", "lineup_line", "rest_line", "schedule_line", "line_side")
    return (
        "cover_line",
        "ev_line",
        "market_line",
        "final_line",
        "rating_line",
        "recent_line",
        "league_line",
        "quality_line",
        "conf_line",
        "xg_line",
        "market_value_line",
        "line_side",
        "fav_abs_line",
    )


def history_score(
    history: Mapping[str, Mapping[str, int]],
    keys: Mapping[str, str],
    spec: SegmentSpec,
) -> tuple[float, int]:
    values: list[tuple[float, float, int]] = []
    for key_name in key_names(spec.key_mode):
        rate, actions = adjusted_rate(history.get(keys[key_name], {}), spec.prior, spec.prior_weight)
        if actions < spec.min_actions:
            continue
        lower = wilson_lower(rate, actions + int(spec.prior_weight), spec.z_value)
        values.append((rate, lower, actions))
    if not values:
        return spec.prior, 0
    if spec.merge == "max_rate":
        rate, lower, actions = max(values, key=lambda item: (item[0], item[2]))
        return rate, actions
    if spec.merge == "max_lcb":
        rate, lower, actions = max(values, key=lambda item: (item[1], item[2]))
        return lower, actions
    top = sorted(values, key=lambda item: (item[1], item[0], item[2]), reverse=True)[:2]
    weight_sum = sum(max(actions, 1) for _rate, _lower, actions in top)
    return (
        sum(lower * max(actions, 1) for _rate, lower, actions in top) / weight_sum,
        sum(actions for _rate, _lower, actions in top),
    )


def specs() -> list[SegmentSpec]:
    items: list[SegmentSpec] = []
    for window in (300, 350):
        for quota in (0.70, 0.71):
            for mode in ("core", "market", "form", "context", "payload", "wide"):
                for prior in (0.56, 0.59):
                    for min_actions in (0, 8):
                        for z_value in (0.0, 0.70):
                            for merge in ("max_rate", "max_lcb", "top2_lcb"):
                                for history_weight in (0.9, 1.3):
                                    for model_weight in (0.25, 0.45):
                                        name = (
                                            f"segment_stability|w{window}|q{quota:.2f}|{mode}"
                                            f"|p{prior:.2f}|a{min_actions}|z{z_value:.2f}|{merge}"
                                            f"|hw{history_weight:.1f}|mw{model_weight:.2f}"
                                        )
                                        items.append(
                                            SegmentSpec(
                                                name,
                                                window,
                                                quota,
                                                mode,
                                                prior,
                                                18.0,
                                                min_actions,
                                                z_value,
                                                merge,
                                                history_weight,
                                                model_weight,
                                                0.06,
                                            )
                                        )
    return items


def build_candidates(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    windows: set[int],
) -> dict[int, list[dict[str, Any]]]:
    candidates_by_window: dict[int, list[dict[str, Any]]] = {}
    base_by_window = repair.base_candidates(train_rows, issue_rows, windows)
    for window, base_candidates in base_by_window.items():
        candidates: list[dict[str, Any]] = []
        for row_index, row, base_side, side_prob in base_candidates:
            if base_side not in SIDES:
                continue
            for side in SIDES:
                prob = side_prob if side == base_side else 1.0 - side_prob
                keys = candidate_keys(row, side, base_side, prob, window)
                other = other_side(side)
                market_component = (
                    clamp(base.cover_prob(row, side) - base.cover_prob(row, other), -1.0, 1.0)
                    + clamp(base.side_ev(row, side), -0.8, 0.8)
                )
                candidates.append(
                    {
                        "row": row,
                        "row_index": row_index,
                        "side": side,
                        "keys": keys,
                        "prob": prob,
                        "market_component": market_component,
                    }
                )
        candidates_by_window[window] = candidates
    return candidates_by_window


def fallback_candidates(issue_rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row_index, row in enumerate(issue_rows):
        for side in SIDES:
            candidates.append(
                {
                    "row": row,
                    "row_index": row_index,
                    "side": side,
                    "keys": candidate_keys(row, side, "", 0.50, 0),
                    "prob": 0.50,
                    "market_component": 0.0,
                }
            )
    return candidates


def candidate_score(
    candidate: Mapping[str, Any],
    history: Mapping[str, Mapping[str, int]],
    spec: SegmentSpec,
) -> tuple[float, int]:
    segment_value, actions = history_score(history, candidate["keys"], spec)
    support = min(actions / 80.0, 1.0)
    score = (
        spec.history_weight * (segment_value - spec.prior) * support
        + spec.model_weight * (float(candidate["prob"]) - 0.5)
        + spec.market_weight * float(candidate["market_component"])
        + 0.0005 * actions
    )
    return score, actions


def select_with_spec(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Mapping[str, Any]],
    history: Mapping[str, Mapping[str, int]],
    spec: SegmentSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Mapping[str, Any], str]] = []
    for candidate in candidates:
        score, actions = candidate_score(candidate, history, spec)
        scored.append((score, actions, -int(candidate["row_index"]), candidate["row"], str(candidate["side"])))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _actions, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def update_history(history: dict[str, dict[str, int]], candidates: list[Mapping[str, Any]]) -> None:
    seen: set[tuple[int, str, str]] = set()
    for candidate in candidates:
        row = candidate["row"]
        side = str(candidate["side"])
        hit = hit_for(row, side)
        for key in candidate["keys"].values():
            identity = (id(row), side, key)
            if identity in seen:
                continue
            seen.add(identity)
            counts = history.setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    windows = {spec.window for spec in all_specs}
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: {"home": 0, "home_hits": 0, "away": 0, "away_hits": 0} for spec in all_specs}
    history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_history(history, fallback_candidates(issue_rows))
            train_rows.extend(issue_rows)
            continue

        candidates_by_window = build_candidates(train_rows, issue_rows, windows)
        for spec in all_specs:
            spec_stats = stats[spec.name]
            candidates = candidates_by_window.get(spec.window, [])
            if not candidates:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            selected = select_with_spec(issue_rows, candidates, history, spec)
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit

        issue_candidates: list[Mapping[str, Any]] = []
        for candidates in candidates_by_window.values():
            issue_candidates.extend(candidates)
        update_history(history, issue_candidates or fallback_candidates(issue_rows))
        train_rows.extend(issue_rows)

    ranked = [
        {"name": spec.name, "spec": asdict(spec), "metrics": summarize(stats[spec.name])}
        for spec in all_specs
    ]
    ge70 = sorted(
        [item for item in ranked if float(item["metrics"]["action_share_pct"]) >= 70.0],
        key=lambda item: (
            float(item["metrics"]["hit_rate_pct"]),
            float(item["metrics"]["action_share_pct"]),
            int(item["metrics"]["hit_count"]),
        ),
        reverse=True,
    )
    best_name = str(ge70[0]["name"]) if ge70 else ""
    top_segments = sorted(
        (
            {"key": key, "actions": values["actions"], "hits": values["hits"], "hit_rate_pct": round(values["hits"] / values["actions"] * 100.0, 2)}
            for key, values in history.items()
            if values["actions"] >= 40
        ),
        key=lambda item: (item["hit_rate_pct"], item["actions"]),
        reverse=True,
    )[:30]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": side_stats.get(best_name, {}),
        "top_historical_segments_min40": top_segments,
        "leakage_guards": [
            "Each issue is scored before its labels update segment histories.",
            "Base side probabilities are fit only on prior issues through repair.base_candidates().",
            "Segment keys use pre-match line, odds, market, form, xG, squad, schedule, league, and time fields only.",
            "Current issue labels are used only for metrics and post-issue segment-history updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used.",
        ],
    }


def main() -> int:
    report = replay()
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "best_ge70": report["best_with_action_share_ge_70"],
                "best_side_stats": report["best_side_stats"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
