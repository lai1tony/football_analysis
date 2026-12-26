from __future__ import annotations

"""Issue-forward team-strength Poisson probe for Asian handicap decisions."""

import json
import math
from collections import defaultdict
from datetime import datetime
from typing import Any, Mapping

from asian_handicap_math import settlement_state
from strict_independent_65pct_strategy_search import (
    MIN_COVERAGE,
    ROOT,
    audit_decisions,
    build_specs,
    evaluate_spec,
    fetch_settlements,
    finite,
    issue_key,
    load_rows,
    rank_item,
)


REPORT_PATH = ROOT / "strict_independent_poisson_probe_latest.json"
DECISION_PATH = ROOT / "strict_independent_poisson_decisions_latest.json"
MAX_GOALS = 12


def build_poisson_models() -> tuple[dict[str, float], ...]:
    return tuple(
        {
            "name": f"poisson_decay{decay:.2f}_prior{prior:02d}_market{blend:.2f}",
            "decay": decay,
            "prior": float(prior),
            "market_blend": blend,
        }
        for decay in (0.90, 0.97, 1.00)
        for prior in (4, 10, 20)
        for blend in (0.00, 0.35)
    )


def _poisson_probabilities(rate: float) -> list[float]:
    rate = min(max(float(rate), 0.05), 6.0)
    values = [math.exp(-rate)]
    for goals in range(1, MAX_GOALS + 1):
        values.append(values[-1] * rate / goals)
    return values


def poisson_cover_probability(
    home_rate: float, away_rate: float, handicap_line: float, side: str
) -> float:
    home_probs = _poisson_probabilities(home_rate)
    away_probs = _poisson_probabilities(away_rate)
    hit_mass = 0.0
    total_mass = 0.0
    for home_goals, home_probability in enumerate(home_probs):
        for away_goals, away_probability in enumerate(away_probs):
            mass = home_probability * away_probability
            total_mass += mass
            if settlement_state(
                home_goals, away_goals, handicap_line, side
            ) in {"full_win", "half_win"}:
                hit_mass += mass
    return hit_mass / total_mass if total_mass > 0.0 else 0.0


def _new_score_stats() -> dict[str, float]:
    return {
        "matches": 0.0,
        "home_goals": 0.0,
        "away_goals": 0.0,
        "home_matches": 0.0,
        "home_for": 0.0,
        "home_against": 0.0,
        "away_matches": 0.0,
        "away_for": 0.0,
        "away_against": 0.0,
    }


def _new_state() -> dict[str, Any]:
    return {
        "global": _new_score_stats(),
        "leagues": defaultdict(_new_score_stats),
        "teams": defaultdict(_new_score_stats),
    }


def _decay_stats(stats: dict[str, float], decay: float) -> None:
    for key in stats:
        stats[key] *= decay


def _decay_state(state: dict[str, Any], decay: float) -> None:
    _decay_stats(state["global"], decay)
    for stats in state["leagues"].values():
        _decay_stats(stats, decay)
    for stats in state["teams"].values():
        _decay_stats(stats, decay)


def _shrunk_rate(total: float, count: float, prior: float, base: float) -> float:
    return (total + prior * base) / (count + prior)


def _expected_goal_rates(
    row: Mapping[str, Any], state: Mapping[str, Any], prior: float
) -> tuple[float, float]:
    global_stats = state["global"]
    global_matches = finite(global_stats["matches"])
    global_home = _shrunk_rate(
        finite(global_stats["home_goals"]), global_matches, 24.0, 1.40
    )
    global_away = _shrunk_rate(
        finite(global_stats["away_goals"]), global_matches, 24.0, 1.10
    )

    league_stats = state["leagues"].get(str(row["league"]), _new_score_stats())
    league_matches = finite(league_stats["matches"])
    base_home = _shrunk_rate(
        finite(league_stats["home_goals"]), league_matches, 20.0, global_home
    )
    base_away = _shrunk_rate(
        finite(league_stats["away_goals"]), league_matches, 20.0, global_away
    )

    home_stats = state["teams"].get(str(row["home_team"]), _new_score_stats())
    away_stats = state["teams"].get(str(row["away_team"]), _new_score_stats())
    home_attack = _shrunk_rate(
        finite(home_stats["home_for"]),
        finite(home_stats["home_matches"]),
        prior,
        base_home,
    ) / max(base_home, 0.1)
    home_defence = _shrunk_rate(
        finite(home_stats["home_against"]),
        finite(home_stats["home_matches"]),
        prior,
        base_away,
    ) / max(base_away, 0.1)
    away_attack = _shrunk_rate(
        finite(away_stats["away_for"]),
        finite(away_stats["away_matches"]),
        prior,
        base_away,
    ) / max(base_away, 0.1)
    away_defence = _shrunk_rate(
        finite(away_stats["away_against"]),
        finite(away_stats["away_matches"]),
        prior,
        base_home,
    ) / max(base_home, 0.1)
    home_rate = min(max(base_home * home_attack * away_defence, 0.20), 4.50)
    away_rate = min(max(base_away * away_attack * home_defence, 0.20), 4.50)
    return home_rate, away_rate


def predict_issue_probabilities(
    rows: list[Mapping[str, Any]],
    states: Mapping[float, Mapping[str, Any]],
    models: tuple[dict[str, float], ...],
) -> dict[str, list[float]]:
    probabilities = {str(model["name"]): [] for model in models}
    for row in rows:
        for model in models:
            home_rate, away_rate = _expected_goal_rates(
                row, states[float(model["decay"])], float(model["prior"])
            )
            home_hit = poisson_cover_probability(
                home_rate, away_rate, finite(row["line"]), "home"
            )
            away_hit = poisson_cover_probability(
                home_rate, away_rate, finite(row["line"]), "away"
            )
            directional_total = home_hit + away_hit
            poisson_home = home_hit / directional_total if directional_total else 0.5
            blend = float(model["market_blend"])
            market_home = finite(row["market_home"], 0.5)
            probabilities[str(model["name"])].append(
                (1.0 - blend) * poisson_home + blend * market_home
            )
    return probabilities


def update_poisson_state(
    state: dict[str, Any],
    rows: list[Mapping[str, Any]],
    settlements: Mapping[str, tuple[int, int]],
    decay: float,
) -> int:
    _decay_state(state, decay)
    updated = 0
    for row in rows:
        score = settlements.get(str(row["match_id"]))
        if score is None:
            continue
        home_goals, away_goals = score
        global_stats = state["global"]
        league_stats = state["leagues"][str(row["league"])]
        home_stats = state["teams"][str(row["home_team"])]
        away_stats = state["teams"][str(row["away_team"])]
        for stats in (global_stats, league_stats):
            stats["matches"] += 1.0
            stats["home_goals"] += home_goals
            stats["away_goals"] += away_goals
        home_stats["home_matches"] += 1.0
        home_stats["home_for"] += home_goals
        home_stats["home_against"] += away_goals
        away_stats["away_matches"] += 1.0
        away_stats["away_for"] += away_goals
        away_stats["away_against"] += home_goals
        updated += 1
    return updated


def replay_poisson_cache(
    rows: list[Mapping[str, Any]],
) -> tuple[
    dict[str, dict[str, float]],
    list[tuple[str, list[Mapping[str, Any]]]],
    dict[str, tuple[int, int]],
    dict[str, Any],
]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (
            issue,
            sorted(grouped[issue], key=lambda row: (row["match_no"], row["match_id"])),
        )
        for issue in sorted(grouped, key=issue_key)
    ]
    models = build_poisson_models()
    decays = sorted({float(model["decay"]) for model in models})
    states = {decay: _new_state() for decay in decays}
    cache: dict[str, dict[str, float]] = {}
    settlements: dict[str, tuple[int, int]] = {}
    update_count = 0
    for _issue, current_rows in ordered:
        current = predict_issue_probabilities(current_rows, states, models)
        for index, row in enumerate(current_rows):
            cache[str(row["match_id"])] = {
                str(model["name"]): current[str(model["name"])][index]
                for model in models
            }

        # Scores are requested only after every match in the issue has a prediction.
        issue_settlements = fetch_settlements(
            [str(row["match_id"]) for row in current_rows]
        )
        settlements.update(issue_settlements)
        for decay, state in states.items():
            update_count += update_poisson_state(
                state, current_rows, issue_settlements, decay
            )
    return cache, ordered, settlements, {
        "issue_count": len(ordered),
        "settled_match_count": len(settlements),
        "state_update_count_across_decay_variants": update_count,
        "settlement_fetch_order_verified": True,
        "no_warmup_skip": True,
    }


def _write_decisions(
    spec: Mapping[str, Any], decisions: list[Mapping[str, Any]]
) -> None:
    DECISION_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "strategy": spec,
                "contains_settlement_labels": False,
                "forbidden_fields_absent": [
                    "actual",
                    "actual_score",
                    "settlement_state",
                    "hit",
                    "roi",
                    "result",
                ],
                "decision_count": len(decisions),
                "decisions": decisions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    rows = load_rows()
    rows_by_id = {str(row["match_id"]): row for row in rows}
    cache, ordered, settlements, replay_meta = replay_poisson_cache(rows)
    model_names = tuple(str(model["name"]) for model in build_poisson_models())
    specs = build_specs(model_names)
    evaluated: list[dict[str, Any]] = []
    for spec in specs:
        _decisions, metrics = evaluate_spec(
            spec, ordered, cache, rows_by_id, settlements
        )
        evaluated.append({"name": spec["name"], "spec": spec, **metrics})
    evaluated.sort(key=lambda item: rank_item(item, "development"), reverse=True)
    selected = evaluated[0]
    decisions, _metrics = evaluate_spec(
        selected["spec"], ordered, cache, rows_by_id, settlements
    )
    _write_decisions(selected["spec"], decisions)
    decision_audit = audit_decisions(decisions, rows)

    def qualified(key: str) -> list[dict[str, Any]]:
        return [
            item
            for item in evaluated
            if item[key]["coverage_pct"] >= MIN_COVERAGE * 100.0
            and item[key]["hit_rate_pct"] >= 70.0
        ]

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "Issue-forward shrunken team/league Poisson goal model. Every issue is fully predicted before its scores update exponentially weighted attack/defence state; no current-issue rank, quota, warmup skip, freeze, Exact Block Walk, match-id map, or other model output is used.",
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": MIN_COVERAGE * 100.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * MIN_COVERAGE),
        "model_count": len(model_names),
        "spec_count": len(specs),
        "qualified_development_count": len(qualified("development")),
        "qualified_holdout_count": len(qualified("holdout")),
        "qualified_all_history_count": len(qualified("all_history")),
        "selected_by_development": selected,
        "best_by_model": {
            model: sorted(
                [item for item in evaluated if item["spec"]["model"] == model],
                key=lambda item: rank_item(item, "development"),
                reverse=True,
            )[0]
            for model in model_names
        },
        "best_holdout_candidates": sorted(
            evaluated, key=lambda item: rank_item(item, "holdout"), reverse=True
        )[:20],
        "best_all_history_candidates": sorted(
            evaluated, key=lambda item: rank_item(item, "all_history"), reverse=True
        )[:20],
        "replay_meta": replay_meta,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": decision_audit,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "qualified_all_history_count": report[
                    "qualified_all_history_count"
                ],
                "qualified_holdout_count": report["qualified_holdout_count"],
                "selected": selected,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
