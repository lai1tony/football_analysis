from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
import handicap_residual_guard_probe as residual
import handicap_rolling_repair_probe as repair
import handicap_strategy_portfolio_probe as portfolio


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_conformal_lcb_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class LcbSpec:
    name: str
    window: int
    quota_share: float
    key_mode: str
    prior: float
    prior_weight: float
    min_actions: int
    z_value: float
    rel_weight: float
    model_weight: float
    vote_weight: float
    ev_weight: float
    cover_weight: float


@dataclass(frozen=True)
class Candidate:
    row: Mapping[str, Any]
    row_index: int
    side: str
    window: int
    model_prob: float
    vote_count: int
    opp_vote_count: int
    vote_gap: float
    weighted_vote: float
    ev: float
    cover_margin: float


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


def strategy_rate(history: deque[int], lookback: int = 240, prior: float = 0.58, weight: float = 36.0) -> tuple[float, int]:
    values = list(history)[-lookback:] if lookback else list(history)
    actions = len(values)
    hits = sum(values)
    return (hits + prior * weight) / (actions + weight), actions


def side_aligned(row: Mapping[str, Any], side: str, home_key: str, away_key: str) -> float:
    home = base.safe_float(base.row_value(row, home_key, 0.0))
    away = base.safe_float(base.row_value(row, away_key, 0.0))
    return home - away if side == "home" else away - home


def side_is_favorite(row: Mapping[str, Any], side: str) -> int:
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    return int((side == "home" and line < 0.0) or (side == "away" and line > 0.0))


def candidate_keys(candidate: Candidate, key_mode: str) -> list[str]:
    row = candidate.row
    side = candidate.side
    line = base.safe_float(base.row_value(row, "handicap_line", 0.0))
    initial_line = base.safe_float(base.row_value(row, "handicap_initial_line", 0.0))
    quality = base.safe_float(base.row_value(row, "quality_score", 0.0))
    confidence = base.safe_float(base.row_value(row, "handicap_confidence", 0.0))
    league = str(base.row_value(row, "league", "") or "").strip()[:12] or "unknown"
    market_diff = side_aligned(row, side, "market_home_prob", "market_away_prob")
    final_diff = side_aligned(row, side, "final_home_prob", "final_away_prob")
    line_move = line - initial_line
    signed_move = line_move if side == "home" else -line_move
    fav = side_is_favorite(row, side)

    keys = [
        f"side={side}",
        f"line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
        f"abs_line={floor_bucket(abs(line), 0.25):.2f}|side={side}",
        f"fav={fav}|abs_line={floor_bucket(abs(line), 0.25):.2f}|side={side}",
        f"quality={floor_bucket(quality, 0.10):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
        f"model_prob={floor_bucket(candidate.model_prob, 0.05):.2f}|win={candidate.window}|side={side}",
    ]
    if key_mode in {"market", "wide"}:
        keys.extend(
            [
                f"cover_margin={floor_bucket(candidate.cover_margin, 0.05, 2.0):.2f}|side={side}",
                f"ev={floor_bucket(candidate.ev, 0.10, 5.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
                f"market={floor_bucket(market_diff, 0.10, 5.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
                f"final={floor_bucket(final_diff, 0.10, 5.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
                f"move={floor_bucket(signed_move, 0.10, 5.0):.2f}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
            ]
        )
    if key_mode in {"league", "wide"}:
        keys.extend(
            [
                f"league={league}|line={floor_bucket(line, 0.25, 5.0):.2f}|side={side}",
                f"league={league}|fav={fav}|side={side}",
            ]
        )
    if key_mode == "wide":
        keys.extend(
            [
                f"confidence={floor_bucket(confidence, 0.10):.2f}|quality={floor_bucket(quality, 0.10):.2f}|side={side}",
                f"vote={candidate.vote_count}|opp={candidate.opp_vote_count}|side={side}",
                f"vote_gap={floor_bucket(candidate.vote_gap, 0.25, 2.0):.2f}|side={side}",
            ]
        )
    return keys


def wilson_lower(successes: float, total: float, z_value: float) -> float:
    if total <= 0.0:
        return 0.0
    if z_value <= 0.0:
        return successes / total
    p_hat = successes / total
    z2 = z_value * z_value
    denom = 1.0 + z2 / total
    center = p_hat + z2 / (2.0 * total)
    margin = z_value * math.sqrt(max((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total, 0.0))
    return (center - margin) / denom


def bucket_reliability(
    history: Mapping[str, Mapping[str, int]],
    keys: list[str],
    spec: LcbSpec,
) -> tuple[float, int]:
    weighted_total = 0.0
    weight_sum = 0.0
    support = 0
    for key in keys:
        counts = history.get(key, {})
        actions = int(counts.get("actions", 0) or 0)
        if actions < spec.min_actions:
            continue
        hits = int(counts.get("hits", 0) or 0)
        successes = hits + spec.prior * spec.prior_weight
        total = actions + spec.prior_weight
        value = wilson_lower(successes, total, spec.z_value)
        weight = min(actions / 48.0, 1.0)
        weighted_total += value * weight
        weight_sum += weight
        support += actions
    if weight_sum <= 0.0:
        return spec.prior, 0
    return weighted_total / weight_sum, support


def specs() -> list[LcbSpec]:
    weight_sets = (
        ("balanced", 0.72, 0.22, 0.06, 0.04, 0.08),
        ("model", 0.48, 0.42, 0.06, 0.04, 0.06),
        ("vote", 0.58, 0.24, 0.18, 0.03, 0.05),
    )
    items: list[LcbSpec] = []
    for window in (250, 300, 350, 0):
        for quota_share in (0.70, 0.71):
            for key_mode in ("core", "market", "league", "wide"):
                for prior in (0.56, 0.59, 0.62):
                    for prior_weight in (12.0, 36.0):
                        for min_actions in (0, 8):
                            for z_value in (0.0, 0.70, 1.00):
                                for label, rel_w, model_w, vote_w, ev_w, cover_w in weight_sets:
                                    window_label = window if window else "all"
                                    name = (
                                        f"conformal_lcb|w{window_label}|q{quota_share:.2f}|{key_mode}"
                                        f"|p{prior:.2f}|pw{prior_weight:.0f}|a{min_actions}"
                                        f"|z{z_value:.2f}|{label}"
                                    )
                                    items.append(
                                        LcbSpec(
                                            name,
                                            window,
                                            quota_share,
                                            key_mode,
                                            prior,
                                            prior_weight,
                                            min_actions,
                                            z_value,
                                            rel_w,
                                            model_w,
                                            vote_w,
                                            ev_w,
                                            cover_w,
                                        )
                                    )
    return items


def fit_models(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    windows: set[int],
) -> dict[int, list[float]]:
    output: dict[int, list[float]] = {}
    for window in sorted(windows):
        model_rows = train_rows if window == 0 else train_rows[-window:]
        model = residual.fit_numeric(model_rows)
        if model is None:
            continue
        output[window] = [float(base.logistic_predict_home(row, model)) for row in issue_rows]
    return output


def build_candidates(
    issue_rows: list[Mapping[str, Any]],
    predictions: Mapping[str, Mapping[int, str]],
    strategy_histories: Mapping[str, deque[int]],
    p_home_by_window: Mapping[int, list[float]],
) -> dict[int, list[Candidate]]:
    strategy_names = sorted(predictions)
    by_window: dict[int, list[Candidate]] = defaultdict(list)
    for row_index, row in enumerate(issue_rows):
        votes = Counter(predictions[name].get(id(row), "") for name in strategy_names)
        total_votes = votes["home"] + votes["away"]
        weighted_by_side = {"home": 0.0, "away": 0.0}
        for name in strategy_names:
            side = predictions[name].get(id(row), "")
            if side in SIDES:
                rate, _actions = strategy_rate(strategy_histories.get(name, deque()))
                weighted_by_side[side] += rate - 0.50
        for window, p_home_values in p_home_by_window.items():
            p_home = p_home_values[row_index]
            for side in SIDES:
                features = base.side_features(row, side)
                other = other_side(side)
                model_prob = p_home if side == "home" else 1.0 - p_home
                vote_gap = (votes[side] - votes[other]) / max(total_votes, 1)
                weighted_vote = weighted_by_side[side] - weighted_by_side[other]
                by_window[window].append(
                    Candidate(
                        row,
                        row_index,
                        side,
                        window,
                        model_prob,
                        votes[side],
                        votes[other],
                        vote_gap,
                        clamp(weighted_vote, -1.0, 1.0),
                        clamp(features["ev"], -0.80, 0.80),
                        clamp(features["margin"], -1.0, 1.0),
                    )
                )
    return by_window


def fallback_candidates(issue_rows: list[Mapping[str, Any]]) -> list[Candidate]:
    candidates: list[Candidate] = []
    for row_index, row in enumerate(issue_rows):
        for side in SIDES:
            features = base.side_features(row, side)
            candidates.append(
                Candidate(
                    row,
                    row_index,
                    side,
                    0,
                    0.50,
                    0,
                    0,
                    0.0,
                    0.0,
                    clamp(features["ev"], -0.80, 0.80),
                    clamp(features["margin"], -1.0, 1.0),
                )
            )
    return candidates


def score_candidate(
    candidate: Candidate,
    history: Mapping[str, Mapping[str, int]],
    spec: LcbSpec,
) -> tuple[float, int]:
    reliability, support = bucket_reliability(history, candidate_keys(candidate, spec.key_mode), spec)
    score = (
        spec.rel_weight * reliability
        + spec.model_weight * candidate.model_prob
        + spec.vote_weight * candidate.weighted_vote
        + spec.ev_weight * candidate.ev
        + spec.cover_weight * candidate.cover_margin
    )
    return score, support


def select_issue(
    issue_rows: list[Mapping[str, Any]],
    candidates: list[Candidate],
    history: Mapping[str, Mapping[str, int]],
    spec: LcbSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, int, Candidate]] = []
    for candidate in candidates:
        score, support = score_candidate(candidate, history, spec)
        scored.append((score, support, -candidate.row_index, candidate))
    scored.sort(reverse=True)
    selected: dict[int, str] = {}
    target = math.ceil(len(issue_rows) * spec.quota_share)
    for _score, _support, _neg_index, candidate in scored:
        row_id = id(candidate.row)
        if row_id in selected:
            continue
        selected[row_id] = candidate.side
        if len(selected) >= target:
            break
    return selected


def update_bucket_history(
    history: dict[str, dict[str, int]],
    candidates: list[Candidate],
) -> None:
    seen: set[tuple[int, str, str]] = set()
    for candidate in candidates:
        row_id = id(candidate.row)
        hit = hit_for(candidate.row, candidate.side)
        for mode in ("core", "market", "league", "wide"):
            for key in candidate_keys(candidate, mode):
                identity = (row_id, candidate.side, key)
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
    side_stats = {spec.name: Counter() for spec in all_specs}
    bucket_history: dict[str, dict[str, int]] = {}
    strategy_histories: dict[str, deque[int]] = defaultdict(deque)
    residual_history: dict[str, dict[str, int]] = {}
    repair_history: dict[str, dict[str, int]] = {}
    train_rows: list[Mapping[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            update_bucket_history(bucket_history, fallback_candidates(issue_rows))
            repair.update_history(repair_history, issue_rows)
            train_rows.extend(issue_rows)
            continue

        predictions, residual_updates = portfolio.issue_strategy_predictions(
            train_rows,
            issue_rows,
            residual_history,
            repair_history,
        )
        p_home_by_window = fit_models(train_rows, issue_rows, windows)
        candidates_by_window = build_candidates(issue_rows, predictions, strategy_histories, p_home_by_window)

        for spec in all_specs:
            spec_candidates = candidates_by_window.get(spec.window, [])
            spec_stats = stats[spec.name]
            selected = select_issue(issue_rows, spec_candidates, bucket_history, spec) if spec_candidates else {}
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit_for(row, side)
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit_for(row, side)

        for name, selected in predictions.items():
            for row in issue_rows:
                side = selected.get(id(row), "")
                if side in SIDES:
                    strategy_histories[name].append(hit_for(row, side))
        all_issue_candidates: list[Candidate] = []
        for candidates in candidates_by_window.values():
            all_issue_candidates.extend(candidates)
        update_bucket_history(bucket_history, all_issue_candidates)
        residual.update_history(residual_history, residual_updates)
        repair.update_history(repair_history, issue_rows)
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
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(rows),
        "spec_count": len(all_specs),
        "skipped_issues": skipped,
        "best_with_action_share_ge_70": ge70[0] if ge70 else {},
        "top_with_action_share_ge_70": ge70[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "leakage_guards": [
            "Each issue is scored before its labels update bucket, strategy, residual, or repair histories.",
            "Numeric models fit only on issues before the scored issue.",
            "Bucket reliability uses only prior issue candidate labels and pre-match candidate keys.",
            "Current issue labels are used only for metrics and post-issue history updates.",
            "No match_id side map, final strategy recommendation, or current/future settlement result is used.",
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
