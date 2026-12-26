"""Strict issue-forward search using prior ESPN player match-performance history."""
from __future__ import annotations

import collections
import bisect
import hashlib
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

import strict_independent_65pct_strategy_search as search
import strict_independent_elo_market_strategy_search as elo_market
import strict_independent_elo_strategy_search as elo
import strict_independent_espn_player_strategy_search as player


ROOT = Path(__file__).resolve().parent
LINEUP_PATH = player.LINEUP_PATH
PLAYER_STATS_PATH = ROOT / "historical_espn_player_stats_v1.json"
REPORT_PATH = ROOT / "strict_independent_espn_player_form_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_espn_player_form_decisions_latest.json"
FORM_FIELDS = (
    "totalGoals",
    "goalAssists",
    "totalShots",
    "shotsOnTarget",
    "saves",
    "goalsConceded",
    "foulsCommitted",
    "yellowCards",
    "redCards",
)


def build_schedule_features(
    schedule_artifact: Mapping[str, Any],
    lineup_entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    events_by_id: dict[str, Mapping[str, Any]] = {}
    team_times: dict[str, list[datetime]] = collections.defaultdict(list)
    for event in schedule_artifact.get("events") or []:
        event_id = str(event.get("event_id") or "")
        stamp = str(event.get("kickoff_utc") or "").replace("Z", "+00:00")
        if not event_id or not stamp:
            continue
        try:
            kickoff = datetime.fromisoformat(stamp)
        except ValueError:
            continue
        events_by_id[event_id] = event
        for side in ("home", "away"):
            team_id = str((event.get(side) or {}).get("id") or "")
            if team_id:
                team_times[team_id].append(kickoff)
    for values in team_times.values():
        values.sort()
    output: dict[str, dict[str, float]] = {}
    for match_id, entry in lineup_entries.items():
        event = events_by_id.get(str(entry.get("event_id") or ""))
        if not event:
            output[match_id] = {"schedule_available": 0.0}
            continue
        stamp = str(event.get("kickoff_utc") or "").replace("Z", "+00:00")
        try:
            kickoff = datetime.fromisoformat(stamp)
        except ValueError:
            output[match_id] = {"schedule_available": 0.0}
            continue
        values: dict[str, float] = {"schedule_available": 1.0}
        for side in ("home", "away"):
            team_id = str((event.get(side) or {}).get("id") or "")
            times = team_times.get(team_id, [])
            index = bisect.bisect_left(times, kickoff)
            prior = times[:index]
            last = prior[-1] if prior else None
            rest_days = (kickoff - last).total_seconds() / 86400.0 if last else 30.0
            count7 = sum(kickoff - stamp < timedelta(days=7) for stamp in reversed(prior))
            count14 = sum(kickoff - stamp < timedelta(days=14) for stamp in reversed(prior))
            values[f"{side}_rest_days"] = min(max(rest_days, 0.0), 30.0) / 7.0
            values[f"{side}_matches_7d"] = min(count7, 7) / 3.0
            values[f"{side}_matches_14d"] = min(count14, 10) / 5.0
        values["rest_gap"] = values["home_rest_days"] - values["away_rest_days"]
        values["matches_7d_gap"] = values["home_matches_7d"] - values["away_matches_7d"]
        values["matches_14d_gap"] = values["home_matches_14d"] - values["away_matches_14d"]
        output[match_id] = values
    return output


def form_profile(
    identifiers: list[str], state: Mapping[str, list[float]], alpha: float = 5.0
) -> dict[str, float]:
    if not identifiers:
        return {field: 0.0 for field in FORM_FIELDS} | {"known_share": 0.0, "sample_mean": 0.0}
    sums = {field: 0.0 for field in FORM_FIELDS}
    known = 0
    sample_counts: list[float] = []
    for identifier in identifiers:
        counter = state.get(identifier, [0.0] * (len(FORM_FIELDS) + 1))
        count = float(counter[0])
        known += int(count > 0.0)
        sample_counts.append(count)
        for index, field in enumerate(FORM_FIELDS, start=1):
            sums[field] += float(counter[index]) / (count + alpha)
    return {
        **{field: sums[field] / len(identifiers) for field in FORM_FIELDS},
        "known_share": known / len(identifiers),
        "sample_mean": sum(sample_counts) / len(sample_counts),
    }


def build_form_feature_dict(
    row: Mapping[str, Any],
    lineup_entry: Mapping[str, Any],
    elo_entry: Mapping[str, Any],
    player_state: Mapping[str, list[float]],
    team_state: Mapping[str, list[float]],
    form_state: Mapping[str, list[float]],
    schedule_meta: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    features, meta = player.build_feature_dict(
        row, lineup_entry, elo_entry, player_state, team_state
    )
    home_ids = list(meta["home_player_ids"])
    away_ids = list(meta["away_player_ids"])
    home = form_profile(home_ids, form_state)
    away = form_profile(away_ids, form_state)
    for field in FORM_FIELDS:
        features[f"form_gap::{field}"] = home[field] - away[field]
    features["form_known_gap"] = home["known_share"] - away["known_share"]
    features["form_sample_gap"] = (home["sample_mean"] - away["sample_mean"]) / 5.0
    for key, value in (schedule_meta or {}).items():
        features[f"schedule::{key}"] = float(value)
    meta["schedule_features"] = dict(schedule_meta or {})
    meta["home_form_profile"] = home
    meta["away_form_profile"] = away
    meta["home_form_sample_mean"] = home["sample_mean"]
    meta["away_form_sample_mean"] = away["sample_mean"]
    return features, meta


def form_bayes_probabilities(row: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, float]:
    home = meta["home_form_profile"]
    away = meta["away_form_profile"]
    attack = (
        (home["totalGoals"] - away["totalGoals"])
        + 0.5 * (home["goalAssists"] - away["goalAssists"])
        + 0.08 * (home["totalShots"] - away["totalShots"])
        + 0.12 * (home["shotsOnTarget"] - away["shotsOnTarget"])
    )
    defense = (
        0.08 * (home["saves"] - away["saves"])
        - 0.5 * (home["goalsConceded"] - away["goalsConceded"])
        - 0.03 * (home["redCards"] - away["redCards"])
    )
    signal = attack + defense
    output: dict[str, float] = {}
    for scale in (0.5, 1.0, 2.0):
        history_probability = 1.0 / (1.0 + math.exp(-min(max(scale * signal, -20.0), 20.0)))
        for market_weight in (0.0, 0.5, 0.75):
            probability = 1.0 / (
                1.0
                + math.exp(
                    -(
                        (1.0 - market_weight) * player.logit(history_probability)
                        + market_weight * player.logit(row.get("market_home"))
                    )
                )
            )
            output[f"form_bayes_k{scale:.1f}_m{market_weight:.2f}"] = probability
    return output


def update_form_state(
    state: dict[str, list[float]], stats_entry: Mapping[str, Any] | None
) -> None:
    if not stats_entry:
        return
    for side_players in (stats_entry.get("player_stats") or {}).values():
        for player_row in side_players or []:
            stats = player_row.get("stats") or {}
            if float(stats.get("appearances") or 0.0) <= 0.0 and not any(
                float(stats.get(field) or 0.0) for field in FORM_FIELDS
            ):
                continue
            identifier = str(player_row.get("athlete_id") or "")
            if not identifier:
                continue
            counter = state.setdefault(identifier, [0.0] * (len(FORM_FIELDS) + 1))
            counter[0] += 1.0
            for index, field in enumerate(FORM_FIELDS, start=1):
                counter[index] += float(stats.get(field) or 0.0)


def replay_player_form_models(
    rows: list[dict[str, Any]],
    lineup_entries: Mapping[str, Mapping[str, Any]],
    elo_entries: Mapping[str, Mapping[str, Any]],
    stats_entries: Mapping[str, Mapping[str, Any]],
    settlement_fetcher: Callable[[list[str]], dict[str, tuple[int, int]]] = search.fetch_settlements,
    schedule_features: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[
    dict[str, dict[str, float]],
    list[tuple[str, list[dict[str, Any]]]],
    dict[str, tuple[int, int]],
    dict[str, Any],
]:
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        grouped[str(row["issue"])].append(row)
    ordered = [
        (issue, sorted(grouped[issue], key=lambda item: (item["match_no"], item["match_id"])))
        for issue in sorted(grouped, key=search.issue_key)
    ]
    hasher = FeatureHasher(n_features=1 << 15, input_type="dict", alternate_sign=False)
    models = {
        name: SGDClassifier(
            loss="log_loss",
            alpha=float(config["alpha"]),
            penalty=str(config["penalty"]),
            l1_ratio=0.15,
            average=True,
            random_state=52,
        )
        for name, config in player.SGD_CONFIGS.items()
    }
    trust_models = {
        name: SGDClassifier(
            loss="log_loss",
            alpha=float(config["alpha"]),
            penalty=str(config["penalty"]),
            l1_ratio=0.15,
            average=True,
            random_state=53,
        )
        for name, config in player.SGD_CONFIGS.items()
    }
    fitted: set[str] = set()
    trust_fitted: set[str] = set()
    player_state: dict[str, list[float]] = {}
    team_state: dict[str, list[float]] = {}
    form_state: dict[str, list[float]] = {}
    cache: dict[str, dict[str, float]] = {}
    settlements: dict[str, tuple[int, int]] = {}
    issue_stat_counts: list[int] = []
    for issue, issue_rows in ordered:
        dictionaries: list[dict[str, float]] = []
        for row in issue_rows:
            dictionary, meta = build_form_feature_dict(
                row,
                lineup_entries.get(str(row["match_id"])) or {},
                elo_entries.get(str(row["match_id"])) or {},
                player_state,
                team_state,
                form_state,
                (schedule_features or {}).get(str(row["match_id"])),
            )
            row["player_feature_meta"] = meta
            dictionaries.append(dictionary)
        values = hasher.transform(dictionaries)
        for index, row in enumerate(issue_rows):
            probabilities = {
                **player.bayes_probabilities(row, row["player_feature_meta"]),
                **form_bayes_probabilities(row, row["player_feature_meta"]),
            }
            for name, model in models.items():
                probabilities[name] = (
                    float(model.predict_proba(values[index])[0, 1])
                    if name in fitted
                    else player.clamp_probability(row.get("market_home"))
                )
            market_home = player.clamp_probability(row.get("market_home"))
            market_side_home = market_home >= 0.5
            market_fallback = max(market_home, 1.0 - market_home)
            for name, model in trust_models.items():
                correct_probability = (
                    float(model.predict_proba(values[index])[0, 1])
                    if name in trust_fitted
                    else market_fallback
                )
                probabilities[f"trust_{name}"] = (
                    correct_probability if market_side_home else 1.0 - correct_probability
                )
            cache[str(row["match_id"])] = probabilities
        # The complete issue is predicted before either labels or player stats update state.
        settlements.update(
            settlement_fetcher([str(row["match_id"]) for row in issue_rows])
        )
        train_indices: list[int] = []
        labels: list[int] = []
        trust_labels: list[int] = []
        for index, row in enumerate(issue_rows):
            score = settlements.get(str(row["match_id"]))
            if score is None or not row.get("executable"):
                continue
            actual = search.settled_side(row, score)
            if actual not in search.SIDES:
                continue
            train_indices.append(index)
            labels.append(int(actual == "home"))
            market_side = "home" if search.finite(row.get("market_home"), 0.5) >= 0.5 else "away"
            trust_labels.append(int(actual == market_side))
        if train_indices:
            training_values = values[train_indices]
            training_labels = np.asarray(labels, dtype=int)
            trust_training_labels = np.asarray(trust_labels, dtype=int)
            for name, model in models.items():
                model.partial_fit(training_values, training_labels, classes=np.asarray([0, 1]))
                fitted.add(name)
            for name, model in trust_models.items():
                model.partial_fit(
                    training_values, trust_training_labels, classes=np.asarray([0, 1])
                )
                trust_fitted.add(name)
        issue_stat_counts.append(
            sum(
                bool((stats_entries.get(str(row["match_id"])) or {}).get("player_stats"))
                for row in issue_rows
            )
        )
        for row in issue_rows:
            score = settlements.get(str(row["match_id"]))
            if score is None:
                continue
            actual = search.settled_side(row, score)
            home_value = 1.0 if actual == "home" else 0.0 if actual == "away" else 0.5
            margin = score[0] - score[1] + search.finite(row.get("line"))
            meta = row["player_feature_meta"]
            player.update_side_state(
                player_state, meta["home_player_ids"], home_value, margin
            )
            player.update_side_state(
                player_state, meta["away_player_ids"], 1.0 - home_value, -margin
            )
            player.update_side_state(team_state, [str(row["home_team"])], home_value, margin)
            player.update_side_state(team_state, [str(row["away_team"])], 1.0 - home_value, -margin)
        # Deliberately apply current-issue player statistics only after all rows above were scored.
        for row in issue_rows:
            update_form_state(form_state, stats_entries.get(str(row["match_id"])))
    audit = {
        "rows": len(rows),
        "issues": len(ordered),
        "both_lineups_available": sum(
            bool(row["player_feature_meta"]["both_lineups_available"]) for row in rows
        ),
        "player_stat_matches": sum(issue_stat_counts),
        "player_stat_issue_counts": issue_stat_counts,
        "current_issue_updates_deferred": True,
        "player_stats_update_deferred": True,
        "schedule_feature_matches": sum(bool((schedule_features or {}).get(str(row["match_id"]))) for row in rows),
    }
    return cache, ordered, settlements, audit


def main() -> int:
    rows = elo_market.load_rows_elo_market()
    lineup_artifact = json.loads(LINEUP_PATH.read_text(encoding="utf-8"))
    stats_artifact = json.loads(PLAYER_STATS_PATH.read_text(encoding="utf-8"))
    schedule_artifact = json.loads(
        (ROOT / "historical_espn_schedule_v1.json").read_text(encoding="utf-8")
    )
    elo_artifact = json.loads(elo.ELO_PATH.read_text(encoding="utf-8"))
    lineup_entries = {
        str(entry["match_id"]): entry for entry in lineup_artifact.get("entries") or []
    }
    stats_entries = {
        str(entry["match_id"]): entry for entry in stats_artifact.get("entries") or []
    }
    elo_entries = {str(entry["match_id"]): entry for entry in elo_artifact.get("entries") or []}
    schedule_features = build_schedule_features(schedule_artifact, lineup_entries)
    cache, ordered, settlements, replay_audit = replay_player_form_models(
        rows,
        lineup_entries,
        elo_entries,
        stats_entries,
        schedule_features=schedule_features,
    )
    model_kinds = sorted(next(iter(cache.values())).keys())
    specs = player.build_specs(model_kinds)
    rows_by_id = {str(row["match_id"]): row for row in rows}
    evaluated: list[dict[str, Any]] = []
    decisions_by_name: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        decisions, metrics = player.evaluate_spec(spec, ordered, cache, rows_by_id, settlements)
        evaluated.append({"name": spec["name"], "spec": spec, **metrics})
        decisions_by_name[str(spec["name"])] = decisions
    evaluated.sort(key=lambda item: search.rank_item(item, "development"), reverse=True)
    selected = evaluated[0]
    selected_decisions = decisions_by_name[str(selected["name"])]
    decision_audit = search.audit_decisions(selected_decisions, rows)
    decision_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "strategy": selected["spec"],
        "contains_settlement_labels": False,
        "forbidden_fields_absent": [
            "actual",
            "actual_score",
            "settlement_state",
            "hit",
            "roi",
            "result",
            "goals",
        ],
        "decision_count": len(selected_decisions),
        "lineup_artifact_sha256": hashlib.sha256(LINEUP_PATH.read_bytes()).hexdigest(),
        "player_stats_artifact_sha256": hashlib.sha256(PLAYER_STATS_PATH.read_bytes()).hexdigest(),
        "elo_artifact_sha256": hashlib.sha256(elo.ELO_PATH.read_bytes()).hexdigest(),
        "decisions": selected_decisions,
    }
    DECISION_PATH.write_text(json.dumps(decision_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    qualified = lambda key: [
        item
        for item in evaluated
        if item[key]["coverage_pct"] >= 65.0 and item[key]["hit_rate_pct"] >= 70.0
    ]
    def frontier(key: str) -> dict[str, Any]:
        coverage_pool = [item for item in evaluated if item[key]["coverage_pct"] >= 65.0]
        hit_pool = [item for item in evaluated if item[key]["hit_rate_pct"] >= 70.0]
        best_at_65 = max(coverage_pool, key=lambda item: item[key]["hit_rate_pct"])
        widest_at_70 = max(hit_pool, key=lambda item: item[key]["coverage_pct"], default=None)
        return {
            "best_hit_rate_at_or_above_65_coverage": {
                "name": best_at_65["name"],
                "metrics": best_at_65[key],
            },
            "widest_coverage_at_or_above_70_hit_rate": (
                {"name": widest_at_70["name"], "metrics": widest_at_70[key]}
                if widest_at_70
                else None
            ),
        }
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": (
            "Strict issue-forward online lineup and prior-match ESPN player-performance model. "
            "Only earlier issues' player statistics update the current feature state; current issue "
            "statistics are appended after every current issue prediction."
        ),
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": 65.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * 0.65),
        "model_count": len(model_kinds),
        "spec_count": len(specs),
        "qualified_development_count": len(qualified("development")),
        "qualified_holdout_count": len(qualified("holdout")),
        "qualified_all_history_count": len(qualified("all_history")),
        "frontier": {
            key: frontier(key) for key in ("all_history", "development", "holdout")
        },
        "selected_by_development": selected,
        "best_holdout_candidates": sorted(
            evaluated, key=lambda item: search.rank_item(item, "holdout"), reverse=True
        )[:20],
        "best_all_history_candidates": sorted(
            evaluated, key=lambda item: search.rank_item(item, "all_history"), reverse=True
        )[:20],
        "replay_audit": replay_audit,
        "player_stats_artifact_audit": stats_artifact.get("target_audit") or {},
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": decision_audit,
        "leakage_guards": [
            "The player-stat artifact retains only player identity, starter/position metadata, and an allowlist of prior-match player statistics; source scores, winners, odds, commentary, and news are discarded.",
            "Every current issue is fully predicted before its settlement labels or player statistics update any state.",
            "No current-match player statistic is read as a feature for that same match; only earlier issue state is used.",
            "Actions use fixed per-match thresholds and optional lineup availability only; no warmup, freeze, block walk, current-issue rank, quota, or match-id map is used.",
            "No WDL/final recommendation/score output or future settlement label is used.",
            "Push is in the action denominator and is not a hit; half-win is a hit.",
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "qualified_all_history_count": len(qualified("all_history")),
                "qualified_holdout_count": len(qualified("holdout")),
                "selected": selected,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
