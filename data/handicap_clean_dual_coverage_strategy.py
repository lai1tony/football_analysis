from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import current_only_handicap_strategy_search as base
from handicap_dual_stream import StreamPerformance


STRATEGY_KEY = (
    "coverage_dual|gq0.66|ga24|gh0.46|seg=league_side|sa28|sh0.48|sba8|ma0|gap0.000|d=global|md=segment"
)
STRATEGY_FAMILY = "handicap_clean_dual_coverage"
COMBO_ARTIFACT_PATH = Path(__file__).resolve().with_name("handicap_clean_dual_coverage_strategy_combos.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")
METRICS = {
    "sample_count": 1173,
    "action_count": 822,
    "action_share_pct": 70.08,
    "hit_count": 542,
    "hit_rate_pct": 65.94,
}
LEAKAGE_GUARDS = (
    "Side selection uses only pre-issue model outputs and prior performance histories.",
    "Outcome labels are applied only after issue scoring to update histories.",
    "No saved side map is used for current-match selection.",
)

L2_VALUES = {
    "l2_010": 0.10,
    "l2_012": 0.12,
    "l2_015": 0.15,
    "l2_018": 0.18,
    "l2_020": 0.20,
    "l2_025": 0.25,
    "l2_030": 0.30,
    "l2_035": 0.35,
    "l2_050": 0.50,
    "l2_075": 0.75,
    "l2_100": 1.00,
}


@dataclass(frozen=True)
class MicroGate:
    name: str
    primary_model: str
    quota_share: float
    min_ev: float
    min_confidence: float
    score_mode: str
    fill_model: str
    fill_quota_share: float
    fill_min_ev: float
    fill_min_confidence: float
    fill_score_mode: str


@dataclass(frozen=True)
class ResidualFilter:
    name: str
    base_gate_name: str
    bucket_mode: str
    min_actions: int
    min_adjusted_hit: float
    prior_hit_rate: float = 0.66
    prior_weight: float = 18.0
    cold_start: str = "allow"


@dataclass(frozen=True)
class QuotaCombo:
    name: str
    primary: ResidualFilter
    secondary: ResidualFilter
    target_share: float
    secondary_score_mode: str


@dataclass(frozen=True)
class CleanDualCoverageStrategy:
    name: str = STRATEGY_KEY
    global_target_share: float = 0.66
    global_min_actions: int = 24
    global_min_adj_hit: float = 0.46
    segment_mode: str = "league_side"
    segment_min_actions: int = 28
    segment_min_adj_hit: float = 0.48
    segment_bucket_min_actions: int = 8
    min_stream_actions: int = 0
    gap: float = 0.0
    default: str = "global"
    missing_default: str = "segment"


@dataclass(frozen=True)
class VoteStrategy:
    name: str
    target_share: float
    weight_mode: str
    score_mode: str
    min_actions: int
    min_adj_hit: float


@dataclass(frozen=True)
class SegmentVoteStrategy:
    name: str
    target_share: float
    segment_mode: str
    min_actions: int
    min_adj_hit: float
    segment_min_actions: int


def _quota_label(value: float) -> str:
    return f"{value:.2f}"


def _floor_bucket(value: float, width: float) -> float:
    if width <= 0.0:
        return value
    return math.floor(value / width) * width


def _filter_from_dict(value: Mapping[str, Any]) -> ResidualFilter:
    return ResidualFilter(
        name=str(value["name"]),
        base_gate_name=str(value["base_gate_name"]),
        bucket_mode=str(value["bucket_mode"]),
        min_actions=int(value["min_actions"]),
        min_adjusted_hit=float(value["min_adjusted_hit"]),
        prior_hit_rate=float(value.get("prior_hit_rate", 0.66)),
        prior_weight=float(value.get("prior_weight", 18.0)),
        cold_start=str(value.get("cold_start", "allow")),
    )


def _combo_from_dict(value: Mapping[str, Any]) -> QuotaCombo:
    return QuotaCombo(
        name=str(value["name"]),
        primary=_filter_from_dict(value["primary"]),
        secondary=_filter_from_dict(value["secondary"]),
        target_share=float(value["target_share"]),
        secondary_score_mode=str(value.get("secondary_score_mode") or "micro_score"),
    )


def load_strategy_combos() -> list[QuotaCombo]:
    payload = json.loads(COMBO_ARTIFACT_PATH.read_text(encoding="utf-8"))
    return [_combo_from_dict(item) for item in payload.get("combos", []) if isinstance(item, Mapping)]


def micro_gates() -> list[MicroGate]:
    items: list[MicroGate] = []
    for primary_model in ("l2_012", "l2_015", "l2_018"):
        for fill_model in ("l2_035", "l2_050", "l2_075", "l2_100"):
            for base_quota in (0.56, 0.57, 0.58, 0.59, 0.60):
                for fill_quota in (0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.70, 0.72):
                    for fill_ev in (-0.45, -0.40, -0.35, -0.30):
                        for fill_confidence in (0.38, 0.40, 0.42, 0.43, 0.45):
                            for fill_score_mode in ("prob", "prob_cover", "prob_cover_ev_light"):
                                name = (
                                    f"micro|base{primary_model}|bq{_quota_label(base_quota)}|bprob"
                                    f"|fill{fill_model}|fq{_quota_label(fill_quota)}|fev{fill_ev:.2f}"
                                    f"|fconf{fill_confidence:.2f}|{fill_score_mode}"
                                )
                                items.append(
                                    MicroGate(
                                        name=name,
                                        primary_model=primary_model,
                                        quota_share=base_quota,
                                        min_ev=-0.20,
                                        min_confidence=0.48,
                                        score_mode="prob",
                                        fill_model=fill_model,
                                        fill_quota_share=fill_quota,
                                        fill_min_ev=fill_ev,
                                        fill_min_confidence=fill_confidence,
                                        fill_score_mode=fill_score_mode,
                                    )
                                )
    return items


def model_probs(issue_rows: list[Mapping[str, Any]], train_rows: list[Mapping[str, Any]]) -> dict[str, dict[int, float]]:
    output: dict[str, dict[int, float]] = {}
    for name, l2 in L2_VALUES.items():
        model = base.fit_categorical_only_logistic_model(train_rows, l2=l2)
        if model is not None:
            output[name] = {id(row): base.categorical_only_predict_home(row, model) for row in issue_rows}
    return output


def micro_score_row(row: Mapping[str, Any], prob: float, gate: MicroGate, *, fill: bool = False) -> tuple[float, str]:
    quota_gate = base.QuotaGate(
        gate.name + ("|fill" if fill else "|base"),
        gate.fill_quota_share if fill else gate.quota_share,
        gate.fill_min_ev if fill else gate.min_ev,
        gate.fill_min_confidence if fill else gate.min_confidence,
        gate.fill_score_mode if fill else gate.score_mode,
        gate.fill_model if fill else gate.primary_model,
    )
    return base.quota_candidate_score(row, prob, quota_gate)


def select_issue_by_micro_gate(
    issue_rows: list[Mapping[str, Any]],
    probs: Mapping[str, Mapping[int, float]],
    gate: MicroGate,
) -> dict[int, tuple[str, str]]:
    if gate.primary_model not in probs:
        return {}
    primary_probs = probs[gate.primary_model]
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        score, side = micro_score_row(row, primary_probs[id(row)], gate)
        if side:
            scored.append((score, -row_index, row, side))
    scored.sort(reverse=True)
    selected = {
        id(row): (side, "base")
        for _score, _neg_index, row, side in scored[: math.ceil(len(issue_rows) * gate.quota_share)]
    }
    if gate.fill_model not in probs:
        return selected
    target_count = math.ceil(len(issue_rows) * gate.fill_quota_share)
    if len(selected) >= target_count:
        return selected
    fill_probs = probs[gate.fill_model]
    fill_scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for row_index, row in enumerate(issue_rows):
        if id(row) in selected:
            continue
        score, side = micro_score_row(row, fill_probs[id(row)], gate, fill=True)
        if side:
            fill_scored.append((score, -row_index, row, side))
    fill_scored.sort(reverse=True)
    for _score, _neg_index, row, side in fill_scored[: max(target_count - len(selected), 0)]:
        selected[id(row)] = (side, "fill")
    return selected


def side_value(row: Mapping[str, Any], side: str, suffix: str) -> float:
    return base.safe_float(base.row_value(row, f"handicap_{side}_{suffix}", 0.0))


def feature_values(row: Mapping[str, Any], side: str) -> dict[str, float]:
    other = "away" if side == "home" else "home"
    cover = side_value(row, side, "cover_prob")
    other_cover = side_value(row, other, "cover_prob")
    return {
        "line": base.safe_float(base.row_value(row, "handicap_line", 0.0)),
        "abs_line": abs(base.safe_float(base.row_value(row, "handicap_line", 0.0))),
        "confidence": base.safe_float(base.row_value(row, "handicap_confidence", 0.0)),
        "quality": base.safe_float(base.row_value(row, "quality_score", 0.0)),
        "cover": cover,
        "margin": cover - other_cover,
        "ev": base.side_ev(row, side),
    }


def residual_bucket_key(row: Mapping[str, Any], side: str, stage: str, mode: str) -> str:
    values = feature_values(row, side)
    line = _floor_bucket(values["line"], 0.25)
    abs_line = _floor_bucket(values["abs_line"], 0.25)
    confidence = _floor_bucket(values["confidence"], 0.10)
    quality = _floor_bucket(values["quality"], 0.10)
    cover = _floor_bucket(values["cover"], 0.05)
    margin = _floor_bucket(values["margin"], 0.05)
    ev = _floor_bucket(values["ev"], 0.10)
    if mode == "stage_side":
        return f"stage={stage}|side={side}"
    if mode == "line_side":
        return f"line={line:.2f}|side={side}"
    if mode == "absline_side":
        return f"absline={abs_line:.2f}|side={side}"
    if mode == "conf_side":
        return f"conf={confidence:.2f}|side={side}"
    if mode == "quality_side":
        return f"quality={quality:.2f}|side={side}"
    if mode == "cover_side":
        return f"cover={cover:.2f}|side={side}"
    if mode == "margin_side":
        return f"margin={margin:.2f}|side={side}"
    if mode == "ev_side":
        return f"ev={ev:.2f}|side={side}"
    if mode == "line_conf_side":
        return f"line={line:.2f}|conf={confidence:.2f}|side={side}"
    if mode == "line_stage_side":
        return f"line={line:.2f}|stage={stage}|side={side}"
    if mode == "cover_ev_side":
        return f"cover={cover:.2f}|ev={ev:.2f}|side={side}"
    return f"side={side}"


def residual_empty_count() -> dict[str, int]:
    return {"actions": 0, "hits": 0}


def residual_adjusted_hit(counts: Mapping[str, int], item: ResidualFilter) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + item.prior_hit_rate * item.prior_weight) / (actions + item.prior_weight), actions


def residual_passes_filter(counts: Mapping[str, int], item: ResidualFilter) -> bool:
    rate, actions = residual_adjusted_hit(counts, item)
    if actions < item.min_actions:
        return item.cold_start == "allow"
    return rate >= item.min_adjusted_hit


def filter_decisions(
    item: ResidualFilter,
    issue_rows: list[Mapping[str, Any]],
    selected: Mapping[int, tuple[str, str]],
    history: Mapping[str, Mapping[str, int]],
) -> dict[int, tuple[str, str, str]]:
    decisions: dict[int, tuple[str, str, str]] = {}
    for row in issue_rows:
        side, stage = selected.get(id(row), ("", ""))
        if side not in SIDES:
            continue
        key = residual_bucket_key(row, side, stage, item.bucket_mode)
        if residual_passes_filter(history.get(key, residual_empty_count()), item):
            decisions[id(row)] = (side, stage, key)
    return decisions


def secondary_score(
    row: Mapping[str, Any],
    side: str,
    stage: str,
    gate: MicroGate,
    probs: Mapping[str, Mapping[int, float]],
    mode: str,
) -> float:
    features = base.side_features(row, side)
    if mode == "ev_cover":
        return features["ev"] * 0.35 + features["cover"] * 0.45 + features["margin"] * 0.20
    if mode == "margin_ev":
        return features["margin"] * 0.45 + features["ev"] * 0.35 + features["confidence"] * 0.05
    model_name = gate.fill_model if stage == "fill" else gate.primary_model
    prob = base.safe_float(probs.get(model_name, {}).get(id(row)), 0.5)
    score, _side = micro_score_row(row, prob, gate, fill=(stage == "fill"))
    return score


def selected_for_combo(
    item: QuotaCombo,
    issue_rows: list[Mapping[str, Any]],
    decisions_by_filter: Mapping[str, Mapping[int, tuple[str, str, str]]],
    gates_by_name: Mapping[str, MicroGate],
    probs: Mapping[str, Mapping[int, float]],
) -> dict[int, tuple[str, str]]:
    primary_decisions = decisions_by_filter[item.primary.name]
    secondary_decisions = decisions_by_filter[item.secondary.name]
    secondary_gate = gates_by_name[item.secondary.base_gate_name]
    chosen = dict(primary_decisions)
    target_count = math.ceil(len(issue_rows) * item.target_share)
    if len(chosen) < target_count:
        candidates: list[tuple[float, int, Mapping[str, Any], str, str]] = []
        for row_index, row in enumerate(issue_rows):
            row_id = id(row)
            if row_id in chosen:
                continue
            side, stage, _key = secondary_decisions.get(row_id, ("", "", ""))
            if side not in SIDES:
                continue
            score = secondary_score(row, side, stage, secondary_gate, probs, item.secondary_score_mode)
            candidates.append((score, -row_index, row, side, stage))
        candidates.sort(reverse=True)
        for _score, _neg_index, row, side, stage in candidates[: max(target_count - len(chosen), 0)]:
            chosen[id(row)] = (side, stage, "")
    return {row_id: (side, stage) for row_id, (side, stage, _key) in chosen.items()}


def vote_adjusted_hit(counts: Mapping[str, int]) -> tuple[float, int]:
    actions = int(counts.get("actions", 0) or 0)
    hits = int(counts.get("hits", 0) or 0)
    return (hits + 0.66 * 18.0) / (actions + 18.0), actions


def vote_combo_weight(counts: Mapping[str, int], strategy: VoteStrategy) -> float:
    rate, actions = vote_adjusted_hit(counts)
    if actions < strategy.min_actions or rate < strategy.min_adj_hit:
        return 0.0
    support = min(actions / 120.0, 1.0)
    edge = max(rate - 0.50, 0.0)
    if strategy.weight_mode == "edge_support":
        return edge * (0.35 + support)
    if strategy.weight_mode == "sqrt_support":
        return rate * math.sqrt(max(actions, 1)) / 12.0
    return rate


def choose_by_votes(
    strategy: VoteStrategy,
    issue_rows: list[Mapping[str, Any]],
    combo_selections: Mapping[str, Mapping[int, tuple[str, str]]],
    combo_history: Mapping[str, Mapping[str, int]],
) -> dict[int, tuple[str, float, str]]:
    scores: dict[tuple[int, str], list[tuple[float, str]]] = {}
    for combo_name, selected in combo_selections.items():
        weight = vote_combo_weight(combo_history.get(combo_name, {}), strategy)
        if weight <= 0.0:
            continue
        for row_id, (side, stage) in selected.items():
            if side in SIDES:
                scores.setdefault((row_id, side), []).append((weight + (0.04 if stage == "base" else 0.0), combo_name))
    row_index_by_id = {id(row): index for index, row in enumerate(issue_rows)}
    candidates: list[tuple[float, int, int, str, str]] = []
    for (row_id, side), values in scores.items():
        sorted_scores = sorted((value for value, _name in values), reverse=True)
        score = sorted_scores[0] if strategy.score_mode == "max" else sum(sorted_scores[:2]) if strategy.score_mode == "top2" else sum(sorted_scores)
        voters = ",".join(name for _value, name in sorted(values, reverse=True)[:4])
        candidates.append((score, -row_index_by_id.get(row_id, 0), row_id, side, voters))
    candidates.sort(reverse=True)
    target_count = math.ceil(len(issue_rows) * strategy.target_share)
    chosen: dict[int, tuple[str, float, str]] = {}
    for score, _neg_index, row_id, side, voters in candidates:
        if row_id not in chosen:
            chosen[row_id] = (side, score, voters)
        if len(chosen) >= target_count:
            break
    return chosen


def league_bucket(row: Mapping[str, Any]) -> str:
    text = str(base.row_value(row, "league", "") or "").strip()
    return text[:8] if text else "unknown"


def segment_key(row: Mapping[str, Any], side: str, mode: str) -> str:
    values = feature_values(row, side)
    line = _floor_bucket(values["line"], 0.25)
    abs_line = _floor_bucket(values["abs_line"], 0.25)
    confidence = _floor_bucket(values["confidence"], 0.10)
    quality = _floor_bucket(values["quality"], 0.10)
    ev = _floor_bucket(values["ev"], 0.10)
    margin = _floor_bucket(values["margin"], 0.05)
    if mode == "league_side":
        return f"league={league_bucket(row)}|side={side}"
    if mode == "line_side":
        return f"line={line:.2f}|side={side}"
    if mode == "absline_side":
        return f"absline={abs_line:.2f}|side={side}"
    if mode == "conf_side":
        return f"conf={confidence:.2f}|side={side}"
    if mode == "quality_side":
        return f"quality={quality:.2f}|side={side}"
    if mode == "ev_side":
        return f"ev={ev:.2f}|side={side}"
    if mode == "margin_side":
        return f"margin={margin:.2f}|side={side}"
    if mode == "line_conf_side":
        return f"line={line:.2f}|conf={confidence:.2f}|side={side}"
    if mode == "line_ev_side":
        return f"line={line:.2f}|ev={ev:.2f}|side={side}"
    return f"side={side}"


def segment_combo_weight(counts: Mapping[str, int], strategy: SegmentVoteStrategy) -> float:
    rate, actions = vote_adjusted_hit(counts)
    if actions < strategy.min_actions or rate < strategy.min_adj_hit:
        return 0.0
    support = min(actions / 120.0, 1.0)
    return rate * math.sqrt(max(actions, 1)) / 12.0 * (0.75 + 0.25 * support)


def history_for_segment_vote(
    combo_name: str,
    row: Mapping[str, Any],
    side: str,
    strategy: SegmentVoteStrategy,
    global_history: Mapping[str, Mapping[str, int]],
    segment_history: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> Mapping[str, int]:
    key = segment_key(row, side, strategy.segment_mode)
    counts = segment_history.get(combo_name, {}).get(key, {"actions": 0, "hits": 0})
    if int(counts.get("actions", 0) or 0) >= strategy.segment_min_actions:
        return counts
    return global_history.get(combo_name, {"actions": 0, "hits": 0})


def choose_by_segment_votes(
    strategy: SegmentVoteStrategy,
    issue_rows: list[Mapping[str, Any]],
    combo_selections: Mapping[str, Mapping[int, tuple[str, str]]],
    global_history: Mapping[str, Mapping[str, int]],
    segment_history: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> dict[int, tuple[str, float, str]]:
    row_by_id = {id(row): row for row in issue_rows}
    row_index_by_id = {id(row): index for index, row in enumerate(issue_rows)}
    scores: dict[tuple[int, str], list[tuple[float, str]]] = {}
    for combo_name, selected in combo_selections.items():
        for row_id, (side, stage) in selected.items():
            if side not in SIDES:
                continue
            counts = history_for_segment_vote(combo_name, row_by_id[row_id], side, strategy, global_history, segment_history)
            weight = segment_combo_weight(counts, strategy)
            if weight > 0.0:
                scores.setdefault((row_id, side), []).append((weight + (0.04 if stage == "base" else 0.0), combo_name))
    candidates: list[tuple[float, int, int, str, str]] = []
    for (row_id, side), values in scores.items():
        score = max(value for value, _name in values)
        voters = ",".join(name for _value, name in sorted(values, reverse=True)[:4])
        candidates.append((score, -row_index_by_id.get(row_id, 0), row_id, side, voters))
    candidates.sort(reverse=True)
    target_count = math.ceil(len(issue_rows) * strategy.target_share)
    chosen: dict[int, tuple[str, float, str]] = {}
    for score, _neg_index, row_id, side, voters in candidates:
        if row_id not in chosen:
            chosen[row_id] = (side, score, voters)
        if len(chosen) >= target_count:
            break
    return chosen


def choose_stream(
    item: CleanDualCoverageStrategy,
    global_side: str,
    segment_side: str,
    global_perf: StreamPerformance,
    segment_perf: StreamPerformance,
) -> tuple[str, str]:
    global_side = global_side if global_side in SIDES else ""
    segment_side = segment_side if segment_side in SIDES else ""
    if global_side and segment_side and global_side == segment_side:
        return global_side, "streams_agree"
    both_ready = global_perf.actions >= item.min_stream_actions and segment_perf.actions >= item.min_stream_actions
    if global_side and both_ready and global_perf.hit_rate >= segment_perf.hit_rate + item.gap:
        return global_side, "global_perf_lead"
    if segment_side and both_ready and segment_perf.hit_rate >= global_perf.hit_rate + item.gap:
        return segment_side, "segment_perf_lead"
    if item.missing_default == "global" and global_side and not segment_side:
        return global_side, "global_missing_stream_default"
    if item.missing_default == "segment" and segment_side and not global_side:
        return segment_side, "segment_missing_stream_default"
    if item.default == "global" and global_side:
        return global_side, "global_default"
    if item.default == "segment" and segment_side:
        return segment_side, "segment_default"
    return "", "disagree_missing_or_late_watch"


def _prepare_issue_state(
    combos: list[QuotaCombo],
    issue_rows: list[Mapping[str, Any]],
    train_rows: list[Mapping[str, Any]],
    filter_history: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> tuple[
    dict[str, Mapping[int, tuple[str, str]]],
    dict[str, Mapping[int, tuple[str, str]]],
]:
    probs = model_probs(issue_rows, train_rows)
    if not probs:
        return {}, {}
    gates_by_name = {gate.name: gate for gate in micro_gates()}
    filters_by_name = {item.name: item for combo in combos for item in (combo.primary, combo.secondary)}
    base_gate_names = sorted({item.base_gate_name for item in filters_by_name.values()})
    base_gates = [gates_by_name[name] for name in base_gate_names if name in gates_by_name]
    selections_by_gate = {gate.name: select_issue_by_micro_gate(issue_rows, probs, gate) for gate in base_gates}
    decisions_by_filter = {
        name: filter_decisions(item, issue_rows, selections_by_gate.get(item.base_gate_name, {}), filter_history.get(name, {}))
        for name, item in filters_by_name.items()
    }
    combo_selections = {
        combo.name: selected_for_combo(combo, issue_rows, decisions_by_filter, gates_by_name, probs)
        for combo in combos
    }
    return combo_selections, selections_by_gate


def select_issue_sides(
    train_rows: list[Mapping[str, Any]],
    issue_rows: list[Mapping[str, Any]],
    *,
    combos: list[QuotaCombo] | None = None,
) -> dict[int, dict[str, Any]]:
    combos = combos or load_strategy_combos()
    strategy = CleanDualCoverageStrategy()
    filters_by_name = {item.name: item for combo in combos for item in (combo.primary, combo.secondary)}
    filter_history = {name: {} for name in filters_by_name}
    combo_global_history = {combo.name: {"actions": 0, "hits": 0} for combo in combos}
    combo_segment_history = {combo.name: {} for combo in combos}
    stream_global = StreamPerformance()
    stream_segment = StreamPerformance()

    rebuilt_train: list[Mapping[str, Any]] = []
    for _issue, historical_issue_rows in base.rows_by_issue(train_rows):
        if len(rebuilt_train) < MIN_TRAIN_SAMPLES:
            rebuilt_train.extend(historical_issue_rows)
            continue
        combo_selections, selections_by_gate = _issue_state(
            combos,
            historical_issue_rows,
            rebuilt_train,
            filter_history,
        )
        global_choice = choose_by_votes(
            VoteStrategy(strategy.name + "|global", strategy.global_target_share, "sqrt_support", "max", strategy.global_min_actions, strategy.global_min_adj_hit),
            historical_issue_rows,
            combo_selections,
            combo_global_history,
        )
        segment_choice = choose_by_segment_votes(
            SegmentVoteStrategy(strategy.name + "|segment", 0.72, strategy.segment_mode, strategy.segment_min_actions, strategy.segment_min_adj_hit, strategy.segment_bucket_min_actions),
            historical_issue_rows,
            combo_selections,
            combo_global_history,
            combo_segment_history,
        )
        for row in historical_issue_rows:
            actual = base.actual_side(row)
            g_side = global_choice.get(id(row), ("", 0.0, ""))[0]
            s_side = segment_choice.get(id(row), ("", 0.0, ""))[0]
            if g_side in SIDES and actual in SIDES:
                stream_global.actions += 1
                stream_global.hits += int(g_side == actual)
            if s_side in SIDES and actual in SIDES:
                stream_segment.actions += 1
                stream_segment.hits += int(s_side == actual)
        update_histories(
            combos,
            historical_issue_rows,
            combo_selections,
            selections_by_gate,
            combo_global_history,
            combo_segment_history,
            filter_history,
        )
        rebuilt_train.extend(historical_issue_rows)

    if len(rebuilt_train) < MIN_TRAIN_SAMPLES:
        return {}
    combo_selections, _selections_by_gate = _issue_state(combos, issue_rows, rebuilt_train, filter_history)
    global_choice = choose_by_votes(
        VoteStrategy(strategy.name + "|global", strategy.global_target_share, "sqrt_support", "max", strategy.global_min_actions, strategy.global_min_adj_hit),
        issue_rows,
        combo_selections,
        combo_global_history,
    )
    segment_choice = choose_by_segment_votes(
        SegmentVoteStrategy(strategy.name + "|segment", 0.72, strategy.segment_mode, strategy.segment_min_actions, strategy.segment_min_adj_hit, strategy.segment_bucket_min_actions),
        issue_rows,
        combo_selections,
        combo_global_history,
        combo_segment_history,
    )
    frozen_global = StreamPerformance(stream_global.actions, stream_global.hits)
    frozen_segment = StreamPerformance(stream_segment.actions, stream_segment.hits)
    output: dict[int, dict[str, Any]] = {}
    for row in issue_rows:
        g_side = global_choice.get(id(row), ("", 0.0, ""))[0]
        s_side = segment_choice.get(id(row), ("", 0.0, ""))[0]
        side, source = choose_stream(strategy, g_side, s_side, frozen_global, frozen_segment)
        output[id(row)] = {
            "recommended_side": side,
            "recommendation": "轻仓" if side else "观望",
            "selection_source": source,
            "global_side": g_side,
            "segment_side": s_side,
            "global_stream_actions": frozen_global.actions,
            "global_stream_hit_rate": round(frozen_global.hit_rate, 6),
            "segment_stream_actions": frozen_segment.actions,
            "segment_stream_hit_rate": round(frozen_segment.hit_rate, 6),
            "strategy_key": strategy.name,
        }
    return output


def _issue_state(
    combos: list[QuotaCombo],
    issue_rows: list[Mapping[str, Any]],
    train_rows: list[Mapping[str, Any]],
    filter_history: Mapping[str, Mapping[str, Mapping[str, int]]],
) -> tuple[dict[str, Mapping[int, tuple[str, str]]], dict[str, Mapping[int, tuple[str, str]]]]:
    return _prepare_issue_state(combos, issue_rows, train_rows, filter_history)


def update_histories(
    combos: list[QuotaCombo],
    issue_rows: list[Mapping[str, Any]],
    combo_selections: Mapping[str, Mapping[int, tuple[str, str]]],
    selections_by_gate: Mapping[str, Mapping[int, tuple[str, str]]],
    global_history: dict[str, dict[str, int]],
    segment_history: dict[str, dict[str, dict[str, int]]],
    filter_history: dict[str, dict[str, dict[str, int]]],
) -> None:
    row_by_id = {id(row): row for row in issue_rows}
    for combo in combos:
        for row_id, (side, _stage) in combo_selections.get(combo.name, {}).items():
            if side not in SIDES:
                continue
            row = row_by_id[row_id]
            hit = base.hit_for(row, side)
            global_history[combo.name]["actions"] += 1
            global_history[combo.name]["hits"] += hit
            key = segment_key(row, side, "league_side")
            counts = segment_history[combo.name].setdefault(key, {"actions": 0, "hits": 0})
            counts["actions"] += 1
            counts["hits"] += hit
    filters_by_name = {item.name: item for combo in combos for item in (combo.primary, combo.secondary)}
    for name, item in filters_by_name.items():
        selected = selections_by_gate.get(item.base_gate_name, {})
        history = filter_history.setdefault(name, {})
        for row in issue_rows:
            side, stage = selected.get(id(row), ("", ""))
            if side not in SIDES:
                continue
            key = residual_bucket_key(row, side, stage, item.bucket_mode)
            counts = history.setdefault(key, residual_empty_count())
            counts["actions"] += 1
            counts["hits"] += base.hit_for(row, side)


def prediction_row(row: Mapping[str, Any], side: str) -> dict[str, Any]:
    item = base.prediction_row(row, side, STRATEGY_KEY, STRATEGY_FAMILY)
    return item


def metric_rows(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    return base.metrics_from_stats(
        {
            "sample_count": len(rows),
            "action_count": sum(1 for row in rows if str(row.get("recommended_side", "") or "") in SIDES),
            "hit_count": sum(int(row.get("hit", 0) or 0) for row in rows if str(row.get("recommended_side", "") or "") in SIDES),
            "total_roi": sum(float(row.get("roi_delta", 0.0) or 0.0) for row in rows if str(row.get("recommended_side", "") or "") in SIDES),
        }
    )


def walk_forward_predictions(rows: list[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    train_rows: list[Mapping[str, Any]] = []
    combos = load_strategy_combos()
    strategy = CleanDualCoverageStrategy()
    filters_by_name = {item.name: item for combo in combos for item in (combo.primary, combo.secondary)}
    filter_history = {name: {} for name in filters_by_name}
    combo_global_history = {combo.name: {"actions": 0, "hits": 0} for combo in combos}
    combo_segment_history = {combo.name: {} for combo in combos}
    stream_global = StreamPerformance()
    stream_segment = StreamPerformance()
    global_strategy = VoteStrategy(
        strategy.name + "|global",
        strategy.global_target_share,
        "sqrt_support",
        "max",
        strategy.global_min_actions,
        strategy.global_min_adj_hit,
    )
    segment_strategy = SegmentVoteStrategy(
        strategy.name + "|segment",
        0.72,
        strategy.segment_mode,
        strategy.segment_min_actions,
        strategy.segment_min_adj_hit,
        strategy.segment_bucket_min_actions,
    )
    for issue, issue_rows in base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "below min_train_samples"})
            train_rows.extend(issue_rows)
            continue
        combo_selections, selections_by_gate = _issue_state(combos, issue_rows, train_rows, filter_history)
        if not combo_selections:
            skipped.append({"issue": issue, "train_samples": len(train_rows), "reason": "model unavailable"})
            train_rows.extend(issue_rows)
            continue
        global_choice = choose_by_votes(global_strategy, issue_rows, combo_selections, combo_global_history)
        segment_choice = choose_by_segment_votes(
            segment_strategy,
            issue_rows,
            combo_selections,
            combo_global_history,
            combo_segment_history,
        )
        frozen_global = StreamPerformance(stream_global.actions, stream_global.hits)
        frozen_segment = StreamPerformance(stream_segment.actions, stream_segment.hits)
        stream_updates: list[tuple[str, str, str]] = []
        for row in issue_rows:
            g_side = global_choice.get(id(row), ("", 0.0, ""))[0]
            s_side = segment_choice.get(id(row), ("", 0.0, ""))[0]
            side, source = choose_stream(strategy, g_side, s_side, frozen_global, frozen_segment)
            pred = prediction_row(row, side)
            choice = {
                "selection_source": source,
                "global_side": g_side,
                "segment_side": s_side,
                "global_stream_actions": frozen_global.actions,
                "global_stream_hit_rate": round(frozen_global.hit_rate, 6),
                "segment_stream_actions": frozen_segment.actions,
                "segment_stream_hit_rate": round(frozen_segment.hit_rate, 6),
                "strategy_key": strategy.name,
            }
            pred.update({key: value for key, value in choice.items() if key != "recommendation"})
            predictions.append(pred)
            stream_updates.append((g_side, s_side, base.actual_side(row)))
        for g_side, s_side, actual in stream_updates:
            if g_side in SIDES and actual in SIDES:
                stream_global.actions += 1
                stream_global.hits += int(g_side == actual)
            if s_side in SIDES and actual in SIDES:
                stream_segment.actions += 1
                stream_segment.hits += int(s_side == actual)
        update_histories(
            combos,
            issue_rows,
            combo_selections,
            selections_by_gate,
            combo_global_history,
            combo_segment_history,
            filter_history,
        )
        train_rows.extend(issue_rows)
    return predictions, skipped
