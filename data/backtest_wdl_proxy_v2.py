from __future__ import annotations

import json
from pathlib import Path

from prediction_engine import summarize_target_batch_strategy


OUTPUT_PATH = Path(__file__).resolve().with_name("wdl_proxy_v2_backtest_report.json")


def main() -> int:
    report = summarize_target_batch_strategy()
    report["proxy_mode"] = "500_average_proxy_at_prediction_time"
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = (
        "sample_count",
        "data_eligibility_rate",
        "action_count",
        "action_share",
        "rolling_10_min_action_share",
        "hit_rate",
        "brier_score",
        "log_loss",
        "roi_on_stake",
        "coverage_met",
        "calibration_met",
        "hit_noninferiority_met",
        "roi_met",
        "drawdown_met",
        "promotion_met",
    )
    print(json.dumps({key: report.get(key) for key in keys}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
