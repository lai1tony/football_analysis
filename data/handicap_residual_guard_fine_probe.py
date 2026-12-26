from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import handicap_residual_guard_probe as coarse


OUTPUT_PATH = Path(__file__).resolve().with_name("handicap_residual_guard_fine_probe_latest.json")


def fine_specs() -> list[coarse.ResidualGuardSpec]:
    items: list[coarse.ResidualGuardSpec] = []
    for mode in ("market_line_side", "quality_line_market_side", "market_final_line_side", "quality_line_side"):
        for prior_hit in (0.48, 0.50, 0.52, 0.54):
            for prior_weight in (18.0, 24.0, 30.0, 36.0):
                for min_actions in (0, 2, 4, 6, 8):
                    for guard_weight in (0.85, 1.00, 1.15, 1.30, 1.50):
                        name = (
                            f"residual_guard_fine|q0.70|mode={mode}|p{prior_hit:.2f}"
                            f"|pw{prior_weight:.0f}|a{min_actions}|gw{guard_weight:.2f}"
                            "|scope=selected|guard"
                        )
                        items.append(
                            coarse.ResidualGuardSpec(
                                name=name,
                                quota_share=0.70,
                                bucket_mode=mode,
                                prior_hit=prior_hit,
                                prior_weight=prior_weight,
                                min_actions=min_actions,
                                guard_weight=guard_weight,
                                update_scope="selected",
                                score_mode="guard",
                            )
                        )
    return items


def main() -> int:
    coarse.specs = fine_specs
    report = coarse.replay_predictions()
    report["generated_at"] = datetime.now().isoformat(timespec="seconds")
    report["description"] = "Focused residual guard search around the best coarse quality/line buckets."
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    best = report["best_with_action_share_ge_70"] or report["best_by_goal"][0]
    metrics = best["metrics"]
    print(f"wrote {OUTPUT_PATH}")
    print(
        "best_ge70_or_goal",
        metrics["sample_count"],
        metrics["action_count"],
        f"{metrics['action_share_pct']}%",
        metrics["hit_count"],
        f"{metrics['hit_rate_pct']}%",
    )
    print(best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
