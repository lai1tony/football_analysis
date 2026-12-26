"""Strict issue-forward handicap search with prior-only player identity learning."""
from __future__ import annotations

import collections
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

import strict_independent_65pct_strategy_search as search
import strict_independent_elo_strategy_search as elo
import strict_independent_elo_market_strategy_search as elo_market


ROOT = Path(__file__).resolve().parent
LINEUP_PATH = ROOT / "historical_espn_lineups_v1.json"
REPORT_PATH = ROOT / "strict_independent_espn_player_strategy_search_latest.json"
DECISION_PATH = ROOT / "strict_independent_espn_player_decisions_latest.json"
HASH_FEATURE_COUNT = 1 << 15
SGD_CONFIGS = {
    "player_sgd_l2_a1e4": {"alpha": 1e-4, "penalty": "l2"},
    "player_sgd_l2_a1e3": {"alpha": 1e-3, "penalty": "l2"},
    "player_sgd_l1_a1e4": {"alpha": 1e-4, "penalty": "l1"},
    "player_sgd_elastic_a1e4": {"alpha": 1e-4, "penalty": "elasticnet"},
}


def clamp_probability(value: Any) -> float:
    return min(max(search.finite(value, 0.5), 1e-5), 1.0 - 1e-5)


def logit(value: Any) -> float:
    probability = clamp_probability(value)
    return math.log(probability / (1.0 - probability))


def sigmoid(value: float) -> float:
    bounded = min(max(value, -20.0), 20.0)
    return 1.0 / (1.0 + math.exp(-bounded))


def starter_ids(lineup: Mapping[str, Any] | None) -> list[str]:
    return [
        str(player.get("athlete_id"))
        for player in (lineup or {}).get("starters") or []
        if player.get("athlete_id")
    ]


def side_profile(
    identifiers: list[str], state: Mapping[str, list[float]], alpha: float = 5.0
) -> dict[str, float]:
    if not identifiers:
        return {"rate": 0.5, "margin": 0.0, "known_share": 0.0, "start_mean": 0.0}
    rates: list[float] = []
    margins: list[float] = []
    starts: list[float] = []
    known = 0
    for identifier in identifiers:
        win_sum, count, margin_sum = state.get(identifier, [0.0, 0.0, 0.0])
        rates.append((win_sum + 0.5 * alpha) / (count + alpha))
        margins.append(margin_sum / (count + alpha))
        starts.append(count)
        known += int(count > 0.0)
    return {
        "rate": sum(rates) / len(rates),
        "margin": sum(margins) / len(margins),
        "known_share": known / len(identifiers),
        "start_mean": sum(starts) / len(starts),
    }


def build_feature_dict(
    row: Mapping[str, Any],
    lineup_entry: Mapping[str, Any],
    elo_entry: Mapping[str, Any],
    player_state: Mapping[str, list[float]],
    team_state: Mapping[str, list[float]],
) -> tuple[dict[str, float], dict[str, Any]]:
    lineups = lineup_entry.get("lineup") or {}
    home_lineup = lineups.get("home") or {}
    away_lineup = lineups.get("away") or {}
    home_ids = starter_ids(home_lineup)
    away_ids = starter_ids(away_lineup)
    home_profile = side_profile(home_ids, player_state)
    away_profile = side_profile(away_ids, player_state)
    home_team_profile = side_profile([str(row["home_team"])], team_state)
    away_team_profile = side_profile([str(row["away_team"])], team_state)
    elo_vector = elo.build_elo_vector(elo_entry)
    features: dict[str, float] = {
        "bias": 1.0,
        "market_logit": logit(row.get("market_home")) / 4.0,
        "aggregate_market_logit": logit(row.get("aggregate_market_home")) / 4.0,
        "market_side_sign": 1.0 if search.finite(row.get("market_home"), 0.5) >= 0.5 else -1.0,
        "market_confidence": abs(search.finite(row.get("market_home"), 0.5) - 0.5) * 2.0,
        "line": search.finite(row.get("line")) / 2.5,
        "home_odds": (search.finite(row.get("home_odds"), 0.95) - 0.95) / 0.25,
        "away_odds": (search.finite(row.get("away_odds"), 0.95) - 0.95) / 0.25,
        "vote_gap": (search.finite(row.get("home_vote_share"), 0.5) - 0.5) * 2.0,
        "elo_difference": elo_vector[5],
        "elo_implied_gap": (elo_vector[13] - 0.5) * 2.0,
        "player_rate_gap": (home_profile["rate"] - away_profile["rate"]) * 4.0,
        "player_margin_gap": (home_profile["margin"] - away_profile["margin"]) / 2.0,
        "player_known_gap": home_profile["known_share"] - away_profile["known_share"],
        "team_rate_gap": (home_team_profile["rate"] - away_team_profile["rate"]) * 4.0,
        "team_margin_gap": (home_team_profile["margin"] - away_team_profile["margin"]) / 2.0,
        f"league::{row.get('league') or ''}": 1.0,
        f"team::{row.get('home_team') or ''}": 1.0,
        f"team::{row.get('away_team') or ''}": -1.0,
    }
    for identifier in home_ids:
        features[f"player::{identifier}"] = features.get(f"player::{identifier}", 0.0) + 1.0 / 11.0
    for identifier in away_ids:
        features[f"player::{identifier}"] = features.get(f"player::{identifier}", 0.0) - 1.0 / 11.0
    home_formation = str(home_lineup.get("formation") or "")
    away_formation = str(away_lineup.get("formation") or "")
    if home_formation:
        features[f"formation::{home_formation}"] = 1.0
    if away_formation:
        features[f"formation::{away_formation}"] = features.get(
            f"formation::{away_formation}", 0.0
        ) - 1.0
    return features, {
        "home_lineup_available": len(home_ids) == 11,
        "away_lineup_available": len(away_ids) == 11,
        "both_lineups_available": len(home_ids) == 11 and len(away_ids) == 11,
        "home_player_ids": home_ids,
        "away_player_ids": away_ids,
        "home_formation": home_formation,
        "away_formation": away_formation,
        "home_prior_start_mean": home_profile["start_mean"],
        "away_prior_start_mean": away_profile["start_mean"],
        "home_prior_rate": home_profile["rate"],
        "away_prior_rate": away_profile["rate"],
        "home_team_prior_rate": home_team_profile["rate"],
        "away_team_prior_rate": away_team_profile["rate"],
    }


def update_side_state(
    state: dict[str, list[float]], identifiers: list[str], value: float, margin: float
) -> None:
    for identifier in identifiers:
        counter = state.setdefault(identifier, [0.0, 0.0, 0.0])
        counter[0] += value
        counter[1] += 1.0
        counter[2] += margin


def bayes_probabilities(row: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, float]:
    player_gap = float(meta["home_prior_rate"]) - float(meta["away_prior_rate"])
    team_gap = float(meta["home_team_prior_rate"]) - float(meta["away_team_prior_rate"])
    signals = {
        "player_bayes": player_gap,
        "team_bayes": team_gap,
        "player_team_bayes": player_gap + 0.5 * team_gap,
    }
    output: dict[str, float] = {}
    for source_name, history_signal in signals.items():
        for scale in (2.0, 4.0, 8.0):
            history_probability = sigmoid(scale * history_signal)
            for market_weight in (0.0, 0.5, 0.75):
                probability = sigmoid(
                    (1.0 - market_weight) * logit(history_probability)
                    + market_weight * logit(row.get("market_home"))
                )
                output[f"{source_name}_k{scale:.0f}_m{market_weight:.2f}"] = probability
    return output


def replay_player_models(
    rows: list[dict[str, Any]],
    lineup_entries: Mapping[str, Mapping[str, Any]],
    elo_entries: Mapping[str, Mapping[str, Any]],
    settlement_fetcher: Callable[[list[str]], dict[str, tuple[int, int]]] = search.fetch_settlements,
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
    hasher = FeatureHasher(
        n_features=HASH_FEATURE_COUNT, input_type="dict", alternate_sign=False
    )
    models = {
        name: SGDClassifier(
            loss="log_loss",
            alpha=float(config["alpha"]),
            penalty=str(config["penalty"]),
            l1_ratio=0.15,
            average=True,
            random_state=42,
        )
        for name, config in SGD_CONFIGS.items()
    }
    trust_models = {
        name: SGDClassifier(
            loss="log_loss",
            alpha=float(config["alpha"]),
            penalty=str(config["penalty"]),
            l1_ratio=0.15,
            average=True,
            random_state=43,
        )
        for name, config in SGD_CONFIGS.items()
    }
    fitted: set[str] = set()
    trust_fitted: set[str] = set()
    player_state: dict[str, list[float]] = {}
    team_state: dict[str, list[float]] = {}
    cache: dict[str, dict[str, float]] = {}
    settlements: dict[str, tuple[int, int]] = {}
    settlement_fetch_order: list[str] = []
    for issue, issue_rows in ordered:
        dictionaries: list[dict[str, float]] = []
        for row in issue_rows:
            match_id = str(row["match_id"])
            dictionary, meta = build_feature_dict(
                row,
                lineup_entries.get(match_id) or {},
                elo_entries.get(match_id) or {},
                player_state,
                team_state,
            )
            row["player_feature_meta"] = meta
            dictionaries.append(dictionary)
        values = hasher.transform(dictionaries)
        for index, row in enumerate(issue_rows):
            match_id = str(row["match_id"])
            probabilities = bayes_probabilities(row, row["player_feature_meta"])
            for name, model in models.items():
                probabilities[name] = (
                    float(model.predict_proba(values[index])[0, 1])
                    if name in fitted
                    else clamp_probability(row.get("market_home"))
                )
            market_home = clamp_probability(row.get("market_home"))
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
            cache[match_id] = probabilities
        # Labels are requested only after every match in this issue has a prediction.
        settlement_fetch_order.append(issue)
        settlements.update(settlement_fetcher([str(row["match_id"]) for row in issue_rows]))
        train_indices: list[int] = []
        labels: list[int] = []
        trust_labels: list[int] = []
        for index, row in enumerate(issue_rows):
            score = settlements.get(str(row["match_id"]))
            if score is None or not row.get("executable"):
                continue
            actual = search.settled_side(row, score)
            if actual in search.SIDES:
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
        for row in issue_rows:
            match_id = str(row["match_id"])
            score = settlements.get(match_id)
            if score is None:
                continue
            actual = search.settled_side(row, score)
            home_value = 1.0 if actual == "home" else 0.0 if actual == "away" else 0.5
            home_margin = score[0] - score[1] + search.finite(row.get("line"))
            meta = row["player_feature_meta"]
            update_side_state(player_state, meta["home_player_ids"], home_value, home_margin)
            update_side_state(player_state, meta["away_player_ids"], 1.0 - home_value, -home_margin)
            update_side_state(team_state, [str(row["home_team"])], home_value, home_margin)
            update_side_state(team_state, [str(row["away_team"])], 1.0 - home_value, -home_margin)
    audit = {
        "rows": len(rows),
        "issues": len(ordered),
        "both_lineups_available": sum(
            bool(row["player_feature_meta"]["both_lineups_available"]) for row in rows
        ),
        "settlement_fetch_order": settlement_fetch_order,
        "current_issue_updates_deferred": True,
        "hash_feature_count": HASH_FEATURE_COUNT,
    }
    return cache, ordered, settlements, audit


def build_specs(model_kinds: list[str]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for gate in ("all", "both_lineups"):
        for model in model_kinds:
            for score_mode in ("confidence", "blend", "vote", "confidence_vote", "edge"):
                for threshold in (
                    0.50,
                    0.505,
                    0.51,
                    0.515,
                    0.52,
                    0.53,
                    0.54,
                    0.55,
                    0.57,
                    0.60,
                    0.65,
                    0.70,
                    0.75,
                    0.80,
                ):
                    specs.append(
                        {
                            "name": f"{model}|{score_mode}|fixed{threshold:.3f}|{gate}",
                            "model": model,
                            "score_mode": score_mode,
                            "threshold": threshold,
                            "gate": gate,
                        }
                    )
    return specs


def evaluate_spec(
    spec: Mapping[str, Any],
    ordered: list[tuple[str, list[dict[str, Any]]]],
    cache: Mapping[str, Mapping[str, float]],
    rows_by_id: Mapping[str, Mapping[str, Any]],
    settlements: Mapping[str, tuple[int, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    prior_samples = 0
    for history_issue_count, (issue, issue_rows) in enumerate(ordered):
        for row in issue_rows:
            probability = cache[str(row["match_id"])][str(spec["model"])]
            side, score = search.score_value(
                probability,
                search.finite(row.get("market_home"), 0.5),
                search.finite(row.get("home_vote_share"), 0.5),
                str(spec["score_mode"]),
            )
            gate_ok = spec["gate"] == "all" or bool(
                row["player_feature_meta"]["both_lineups_available"]
            )
            action = bool(row.get("executable") and gate_ok and score >= float(spec["threshold"]))
            decisions.append(
                {
                    "issue": issue,
                    "match_id": str(row["match_id"]),
                    "decision_cutoff": str(row.get("decision_cutoff") or ""),
                    "bookmaker_id": str(row.get("bookmaker_id") or ""),
                    "handicap_line": row.get("line"),
                    "home_odds": row.get("home_odds"),
                    "away_odds": row.get("away_odds"),
                    "side": side if action else "",
                    "model_side": side,
                    "score": score,
                    "fixed_threshold": float(spec["threshold"]),
                    "lineup_gate": str(spec["gate"]),
                    "training_sample_count": prior_samples,
                    "history_issue_count": history_issue_count,
                }
            )
        prior_samples += len(issue_rows)
    groups = search.issue_sets(ordered)
    return decisions, {
        name: search.metric(decisions, identifiers, settlements, rows_by_id)
        for name, identifiers in groups.items()
    }


def main() -> int:
    rows = elo_market.load_rows_elo_market()
    lineup_artifact = json.loads(LINEUP_PATH.read_text(encoding="utf-8"))
    lineup_entries = {
        str(entry["match_id"]): entry for entry in lineup_artifact.get("entries") or []
    }
    elo_artifact = json.loads(elo.ELO_PATH.read_text(encoding="utf-8"))
    elo_entries = {str(entry["match_id"]): entry for entry in elo_artifact.get("entries") or []}
    cache, ordered, settlements, replay_audit = replay_player_models(
        rows, lineup_entries, elo_entries
    )
    model_kinds = sorted(next(iter(cache.values())).keys())
    specs = build_specs(model_kinds)
    rows_by_id = {str(row["match_id"]): row for row in rows}
    evaluated: list[dict[str, Any]] = []
    decisions_by_name: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        decisions, metrics = evaluate_spec(spec, ordered, cache, rows_by_id, settlements)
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
        "elo_artifact_sha256": hashlib.sha256(elo.ELO_PATH.read_bytes()).hexdigest(),
        "decisions": selected_decisions,
    }
    DECISION_PATH.write_text(
        json.dumps(decision_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    qualified_development = [
        item
        for item in evaluated
        if item["development"]["coverage_pct"] >= 65.0
        and item["development"]["hit_rate_pct"] >= 70.0
    ]
    qualified_holdout = [
        item
        for item in evaluated
        if item["holdout"]["coverage_pct"] >= 65.0
        and item["holdout"]["hit_rate_pct"] >= 70.0
    ]
    qualified_all = [
        item
        for item in evaluated
        if item["all_history"]["coverage_pct"] >= 65.0
        and item["all_history"]["hit_rate_pct"] >= 70.0
    ]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": (
            "Strict issue-forward online player/team identity model. Current confirmed ESPN starters, "
            "formations, pre-cutoff market fields, and pre-cutoff Elo are scored with hashed sparse SGD "
            "and prior-only Bayesian player/team cover profiles. Every issue is fully predicted before "
            "that issue's settlements update any model or history state."
        ),
        "sample_count": len(rows),
        "issue_count": len(ordered),
        "minimum_coverage_pct": 65.0,
        "minimum_hit_rate_pct": 70.0,
        "minimum_action_count": math.ceil(len(rows) * 0.65),
        "model_count": len(model_kinds),
        "spec_count": len(specs),
        "qualified_development_count": len(qualified_development),
        "qualified_holdout_count": len(qualified_holdout),
        "qualified_all_history_count": len(qualified_all),
        "selected_by_development": selected,
        "best_holdout_candidates": sorted(
            evaluated, key=lambda item: search.rank_item(item, "holdout"), reverse=True
        )[:20],
        "best_all_history_candidates": sorted(
            evaluated, key=lambda item: search.rank_item(item, "all_history"), reverse=True
        )[:20],
        "replay_audit": replay_audit,
        "decision_artifact": str(DECISION_PATH),
        "decision_audit": decision_audit,
        "leakage_guards": [
            "The lineup artifact retains starter identity, position, formation, and kickoff metadata only; it contains no scores, winners, substitutions, player match stats, odds, or commentary.",
            "All current-issue feature dictionaries and probabilities are built before current-issue settlements are requested.",
            "Sparse SGD models and Bayesian player/team histories update only after every match in the issue is predicted.",
            "Actions use only a fixed per-match confidence threshold and an optional current-match lineup-availability gate; there is no warmup skip, freeze, block, current-issue rank, or quota.",
            "No Exact Block Walk, match-id direction map, WDL recommendation, score-model output, final strategy field, or current/future settlement label is used.",
            "Push remains in the action denominator and is not counted as a hit; half-win is counted as a hit.",
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(REPORT_PATH),
                "qualified_all_history_count": len(qualified_all),
                "qualified_holdout_count": len(qualified_holdout),
                "selected": selected,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
