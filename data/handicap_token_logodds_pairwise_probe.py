from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_token_logodds_pairwise_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class TokenSpec:
    name: str
    quota_share: float
    prior: float
    prior_weight: float
    min_actions: int
    shrink: float
    score_mode: str


def specs() -> list[TokenSpec]:
    items: list[TokenSpec] = []
    for quota_share in (0.70, 0.72):
        for prior in (0.54, 0.56, 0.58):
            for prior_weight in (12.0, 36.0):
                for min_actions in (0, 3, 8):
                    for shrink in (0.5, 1.0, 1.6):
                        for score_mode in ("sum", "top5", "sum_market"):
                            name = (
                                f"token_logodds|q{quota_share:.2f}|p{prior:.2f}|pw{prior_weight:.0f}"
                                f"|a{min_actions}|sh{shrink:.1f}|{score_mode}"
                            )
                            items.append(TokenSpec(name, quota_share, prior, prior_weight, min_actions, shrink, score_mode))
    return items


def other_side(side: str) -> str:
    return "away" if side == "home" else "home"


def bucket(value: Any, width: float, offset: float = 0.0) -> str:
    number = base.safe_float(value)
    if width <= 0:
        return f"{number:.3f}"
    return f"{(math.floor((number + offset) / width) * width - offset):.2f}"


def payload(row: Mapping[str, Any]) -> dict[str, Any]:
    text = str(base.row_value(row, "feature_payload", "") or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def pnum(data: Mapping[str, Any], path: tuple[str, ...]) -> float:
    value: Any = data
    for part in path:
        if not isinstance(value, Mapping):
            return 0.0
        value = value.get(part, 0.0)
    return base.safe_float(value)


def side_diff(row: Mapping[str, Any], side: str, home_key: str, away_key: str) -> float:
    diff = base.safe_float(base.row_value(row, home_key, 0.0)) - base.safe_float(base.row_value(row, away_key, 0.0))
    return diff if side == "home" else -diff


def payload_diff(data: Mapping[str, Any], side: str, home_path: tuple[str, ...], away_path: tuple[str, ...]) -> float:
    diff = pnum(data, home_path) - pnum(data, away_path)
    return diff if side == "home" else -diff


def token_list(row: Mapping[str, Any], side: str) -> list[str]:
    other = other_side(side)
    data = payload(row)
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    side_line = line if side == "home" else -line
    side_move = (line - initial_line) if side == "home" else (initial_line - line)
    league = str(base.row_value(row, "league", "") or "").strip()[:12] or "unknown"
    match_time = str(base.row_value(row, "match_time", "") or "").replace("/", "-")
    month = match_time[:7] if len(match_time) >= 7 else "unknown"
    hour = match_time[11:13] if len(match_time) >= 13 else "unknown"
    cover_margin = base.cover_prob(row, side) - base.cover_prob(row, other)
    ev_margin = base.side_ev(row, side) - base.side_ev(row, other)
    favorite = int((side == "home" and line < 0.0) or (side == "away" and line > 0.0))
    tokens = [
        f"side={side}",
        f"fav={favorite}|side={side}",
        f"line={bucket(line,0.25,5)}|side={side}",
        f"abs_line={bucket(abs(line),0.25)}|side={side}",
        f"side_line={bucket(side_line,0.25,5)}|side={side}",
        f"move={bucket(side_move,0.25,5)}|side={side}",
        f"league={league}|side={side}",
        f"league_line={league}|{bucket(line,0.25,5)}|side={side}",
        f"league_fav={league}|fav={favorite}|side={side}",
        f"month={month}|side={side}",
        f"hour={hour}|side={side}",
        f"quality={bucket(base.row_value(row,'quality_score',0),0.10)}|side={side}",
        f"conf={bucket(base.row_value(row,'handicap_confidence',0),0.10)}|side={side}",
        f"cover={bucket(cover_margin,0.05,2)}|side={side}",
        f"evm={bucket(ev_margin,0.10,5)}|side={side}",
        f"odds={bucket(base.side_odds(row,side),0.10)}|side={side}",
        f"market={bucket(base.safe_float(base.row_value(row,f'market_{side}_prob',0))-base.safe_float(base.row_value(row,f'market_{other}_prob',0)),0.10,5)}|side={side}",
        f"final={bucket(base.safe_float(base.row_value(row,f'final_{side}_prob',0))-base.safe_float(base.row_value(row,f'final_{other}_prob',0)),0.10,5)}|side={side}",
        f"provider_ev={'agree' if base.provider_side(row,'ev_best') == side else 'opp'}|side={side}",
        f"provider_cover={'agree' if base.provider_side(row,'cover_best') == side else 'opp'}|side={side}",
    ]
    numeric_tokens = [
        ("rating", side_diff(row, side, "home_rating", "away_rating"), 50.0),
        ("recent_ppg", side_diff(row, side, "recent_home_ppg", "recent_away_ppg"), 0.25),
        ("split_ppg", side_diff(row, side, "home_split_ppg", "away_split_ppg"), 0.25),
        ("absence", side_diff(row, side, "away_absence_impact", "home_absence_impact"), 0.25),
        ("rest", side_diff(row, side, "rest_days_home", "rest_days_away"), 1.0),
        ("schedule", side_diff(row, side, "schedule_load_away", "schedule_load_home"), 0.25),
        ("h2h", base.safe_float(base.row_value(row, "h2h_edge", 0.0)) if side == "home" else -base.safe_float(base.row_value(row, "h2h_edge", 0.0)), 0.25),
        ("xg", payload_diff(data, side, ("xg", "home_xg_per_game"), ("xg", "away_xg_per_game")), 0.10),
        ("xga", payload_diff(data, side, ("xg", "away_xga_per_game"), ("xg", "home_xga_per_game")), 0.10),
        ("recent_goal_diff", payload_diff(data, side, ("recent_home", "goal_diff_per_game"), ("recent_away", "goal_diff_per_game")), 0.25),
        ("recent_handicap", payload_diff(data, side, ("recent_home", "handicap_rate"), ("recent_away", "handicap_rate")), 0.10),
        ("strength_rating", payload_diff(data, side, ("strength_home", "rating"), ("strength_away", "rating")), 50.0),
        ("strength_rank", payload_diff(data, side, ("strength_away", "rank"), ("strength_home", "rank")), 3.0),
        ("mv_gap", pnum(data, ("market_value", "gap_eur_m")) if side == "home" else -pnum(data, ("market_value", "gap_eur_m")), 10.0),
        ("lineup_avail", payload_diff(data, side, ("lineup", "home_availability"), ("lineup", "away_availability")), 0.10),
    ]
    for name, value, width in numeric_tokens:
        tokens.append(f"{name}={bucket(value,width,1000 if width >= 3.0 else 5)}|side={side}")
        tokens.append(f"{name}_line={bucket(value,width,1000 if width >= 3.0 else 5)}|line={bucket(line,0.25,5)}|side={side}")
    return tokens


def adjusted_logodds(counts: Mapping[str, int], spec: TokenSpec) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    rate = (hits + spec.prior * spec.prior_weight) / (actions + spec.prior_weight)
    rate = min(max(rate, 0.02), 0.98)
    return math.log(rate / (1.0 - rate)), actions


def side_score(history: Mapping[str, Mapping[str, int]], tokens: list[str], row: Mapping[str, Any], side: str, spec: TokenSpec) -> float:
    parts: list[tuple[float, int]] = []
    prior_logodds = math.log(spec.prior / (1.0 - spec.prior))
    for token in tokens:
        logodds, actions = adjusted_logodds(history.get(token, {}), spec)
        if actions < spec.min_actions:
            continue
        weight = min(math.log1p(actions) / spec.shrink, 4.0)
        parts.append(((logodds - prior_logodds) * weight, actions))
    if spec.score_mode == "top5":
        values = sorted((value for value, _actions in parts), key=abs, reverse=True)[:5]
        score = sum(values)
    else:
        score = sum(value for value, _actions in parts) / max(math.sqrt(len(parts)), 1.0)
    if spec.score_mode == "sum_market":
        features = base.side_features(row, side)
        score += 0.5 * features["margin"] + 0.25 * max(features["ev"], -0.8)
    return score


def update_history(history: dict[str, dict[str, int]], issue_rows: list[Mapping[str, Any]]) -> None:
    for row in issue_rows:
        actual = base.actual_side(row)
        if actual not in {"home", "away", "push"}:
            continue
        for side in SIDES:
            hit = 1 if actual == side else 0
            for token in token_list(row, side):
                counts = history.setdefault(token, {"actions": 0, "hits": 0})
                counts["actions"] += 1
                counts["hits"] += hit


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


def replay() -> dict[str, Any]:
    rows = base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_history(history, issue_rows)
            train_rows.extend(issue_rows)
            continue
        token_cache = {(id(row), side): token_list(row, side) for row in issue_rows for side in SIDES}
        for spec in all_specs:
            scored: list[tuple[float, int, Mapping[str, Any], str]] = []
            for row_index, row in enumerate(issue_rows):
                home_score = side_score(history, token_cache[(id(row), "home")], row, "home", spec)
                away_score = side_score(history, token_cache[(id(row), "away")], row, "away", spec)
                side = "home" if home_score >= away_score else "away"
                confidence = abs(home_score - away_score)
                scored.append((confidence, -row_index, row, side))
            scored.sort(reverse=True)
            selected = {id(row): side for _score, _neg, row, side in scored[: math.ceil(len(issue_rows) * spec.quota_share)]}
            spec_stats = stats[spec.name]
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = base.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit
        update_history(history, issue_rows)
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
    top_tokens = sorted(
        (
            {
                "token": token,
                "actions": values["actions"],
                "hits": values["hits"],
                "hit_rate_pct": round(values["hits"] / values["actions"] * 100.0, 2),
            }
            for token, values in history.items()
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
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "top_historical_tokens_min40": top_tokens,
        "leakage_guards": [
            "Token histories are updated only after the current issue is scored.",
            "Tokens are side-aligned and use only pre-match row fields and feature_payload dimensions.",
            "Current issue labels are used only for metrics and post-issue token updates.",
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
