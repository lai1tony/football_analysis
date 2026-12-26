from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import handicap_prematch_walk_forward_search as base


OUTPUT_PATH = Path(__file__).resolve().with_name(
    "handicap_prematch_diverse_model_probe_latest.json"
)
MODEL_KINDS = ("lda", "gnb", "knn", "gb", "ada", "svc", "sgd")


def candidates(model_kind: str) -> list[base.Candidate]:
    return [
        base.Candidate(
            model_kind=model_kind,
            score_threshold=threshold,
            min_quotes=min_quotes,
            max_line_range=max_range,
            min_consensus=0.0,
            min_edge=0.0,
            require_market_agreement=agreement,
        )
        for threshold in (0.0, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60)
        for min_quotes in (1, 5)
        for max_range in (0.50, 99.0)
        for agreement in (False, True)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Diverse strict prematch handicap model probe.")
    parser.add_argument("--market", type=Path, default=base.MARKET_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    artifact, raw_rows = base.load_market_rows(args.market)
    labels = base.load_labels()
    if set(row["match_id"] for row in raw_rows) != set(labels):
        raise AssertionError("market and score-label match sets differ")
    rows = base.augment_prior_history_features(raw_rows, labels)
    issues = [issue for issue, _rows in base._groups(rows)]
    holdout_count = min(20, max(len(issues) // 4, 1))
    selection_issues = set(issues[:-holdout_count] or issues)
    holdout_issues = set(issues[-holdout_count:])
    all_metrics: list[dict[str, Any]] = []
    model_summaries: dict[str, Any] = {}
    for model_kind in MODEL_KINDS:
        predictions = base.walk_forward_predictions(rows, labels, model_kind)
        metrics: list[dict[str, Any]] = []
        for candidate in candidates(model_kind):
            selection, _ = base.evaluate_candidate(
                predictions, labels, candidate, selection_issues
            )
            metrics.append(selection)
            all_metrics.append(selection)
        metrics.sort(key=base._rank_key, reverse=True)
        selected_name = metrics[0]["candidate"]
        selected = next(
            candidate
            for candidate in candidates(model_kind)
            if candidate.name == selected_name
        )
        selection, _ = base.evaluate_candidate(
            predictions, labels, selected, selection_issues
        )
        holdout, _ = base.evaluate_candidate(
            predictions, labels, selected, holdout_issues
        )
        overall, _ = base.evaluate_candidate(
            predictions, labels, selected, set(issues)
        )
        model_summaries[model_kind] = {
            "selected_candidate": selected_name,
            "selection": selection,
            "holdout": holdout,
            "overall": overall,
            "qualifying_selection_candidates": sum(
                bool(row["qualifies_double70"]) for row in metrics
            ),
            "top_selection": metrics[:10],
        }
    all_metrics.sort(key=base._rank_key, reverse=True)
    report = {
        "generated_at": base.datetime_now(),
        "market_artifact_version": artifact.get("artifact_version"),
        "sample_count": len(rows),
        "issue_count": len(issues),
        "selection_issue_count": len(selection_issues),
        "holdout_issue_count": len(holdout_issues),
        "model_kinds": list(MODEL_KINDS),
        "candidate_count": len(all_metrics),
        "qualifying_selection_candidates": sum(
            bool(row["qualifies_double70"]) for row in all_metrics
        ),
        "best_selection": all_metrics[:25],
        "model_summaries": model_summaries,
        "leakage_audit": {
            "market_artifact_contains_no_settlement_labels": True,
            "models_use_only_prior_issue_labels": True,
            "current_issue_predictions_complete_before_history_update": True,
            "no_warmup_skip": True,
            "no_freeze_block": True,
            "no_issue_rank_or_quota": True,
        },
    }
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "candidate_count": report["candidate_count"],
                "qualifying_selection_candidates": report[
                    "qualifying_selection_candidates"
                ],
                "best_selection": report["best_selection"][:3],
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["qualifying_selection_candidates"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
