from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import handicap_full_field_separability_probe as full
from sklearn.exceptions import ConvergenceWarning


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_full_field_model_probe_latest.json")
MIN_TRAIN_SAMPLES = 80
SIDES = ("home", "away")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_kind: str
    train_window: int
    quota_share: float
    score_mode: str


def specs() -> list[ModelSpec]:
    items: list[ModelSpec] = []
    for model_kind in ("logit_c08",):
        for train_window in (900,):
            for quota_share in (0.70,):
                for score_mode in ("prob",):
                    name = f"full_model|{model_kind}|w{train_window}|q{quota_share:.2f}|{score_mode}"
                    items.append(ModelSpec(name, model_kind, train_window, quota_share, score_mode))
    return items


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


def average_probabilities(probability_sets: list[list[float]]) -> list[float] | None:
    if not probability_sets:
        return None
    return [sum(values) / len(values) for values in zip(*probability_sets)]


def fit_probabilities(
    model_kind: str,
    train_examples: list[Mapping[str, Any]],
    issue_examples: list[Mapping[str, Any]],
) -> list[float] | None:
    if model_kind == "blend":
        probability_sets: list[list[float]] = []
        for child_kind in ("logit_c08", "extra"):
            fitted = full.fit_model(child_kind, train_examples)
            if fitted is not None:
                probability_sets.append(full.predict_probabilities(fitted, issue_examples))
        return average_probabilities(probability_sets)
    fitted = full.fit_model(model_kind, train_examples)
    return full.predict_probabilities(fitted, issue_examples) if fitted is not None else None


def select_issue(
    issue_rows: list[Mapping[str, Any]],
    issue_examples: list[Mapping[str, Any]],
    probabilities: list[float],
    spec: ModelSpec,
) -> dict[int, str]:
    scored: list[tuple[float, int, Mapping[str, Any], str]] = []
    for example, probability in zip(issue_examples, probabilities):
        scored.append(
            (
                full.score_candidate(example, probability, spec.score_mode),
                -int(example["row_index"]),
                example["row"],
                str(example["side"]),
            )
        )
    scored.sort(reverse=True)
    target = math.ceil(len(issue_rows) * spec.quota_share)
    selected: dict[int, str] = {}
    for _score, _neg_index, row, side in scored:
        if id(row) in selected:
            continue
        selected[id(row)] = side
        if len(selected) >= target:
            break
    return selected


def replay() -> dict[str, Any]:
    rows = full.base.load_rows()
    all_specs = specs()
    stats = {spec.name: {"sample_count": 0, "action_count": 0, "hit_count": 0} for spec in all_specs}
    side_stats = {spec.name: Counter() for spec in all_specs}
    train_rows: list[Mapping[str, Any]] = []
    train_examples: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for issue, issue_rows in full.base.rows_by_issue(rows):
        if len(train_rows) < MIN_TRAIN_SAMPLES:
            skipped.append({"issue": issue, "train_samples": len(train_rows)})
            train_rows.extend(issue_rows)
            train_examples.extend(full.candidate_examples(issue_rows))
            continue

        issue_examples = full.candidate_examples(issue_rows)
        model_cache: dict[tuple[str, int], list[float] | None] = {}
        for spec in all_specs:
            key = (spec.model_kind, spec.train_window)
            if key not in model_cache:
                model_examples = train_examples[-spec.train_window :] if spec.train_window else train_examples
                model_cache[key] = fit_probabilities(spec.model_kind, model_examples, issue_examples)
            probabilities = model_cache[key]
            spec_stats = stats[spec.name]
            if probabilities is None:
                spec_stats["sample_count"] += len(issue_rows)
                continue
            selected = select_issue(issue_rows, issue_examples, probabilities, spec)
            for row in issue_rows:
                spec_stats["sample_count"] += 1
                side = selected.get(id(row), "")
                if side in SIDES:
                    hit = full.hit_for(row, side)
                    spec_stats["action_count"] += 1
                    spec_stats["hit_count"] += hit
                    side_stats[spec.name][side] += 1
                    side_stats[spec.name][f"{side}_hits"] += hit

        train_rows.extend(issue_rows)
        train_examples.extend(issue_examples)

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
    top_overall = sorted(
        ranked,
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
        "top_overall": top_overall[:25],
        "best_side_stats": dict(side_stats.get(best_name, {})),
        "feature_policy": {
            "source": "handicap_full_field_separability_probe.row_features",
            "excluded_fields": sorted(full.EXCLUDED_FIELDS),
            "uses_feature_payload": True,
        },
        "leakage_guards": [
            "Rows are grouped by issue and each issue is predicted before its labels enter training.",
            "Feature extraction excludes feedback, settled result, ROI, final strategy decisions, review outcomes, IDs, and issue identity.",
            "Models train only on completed prior issues.",
            "Current issue labels are used only for metrics and post-issue training updates.",
            "No match_id side map, final handicap recommendation, or current/future settlement result is used as a feature.",
        ],
    }


def main() -> int:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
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
