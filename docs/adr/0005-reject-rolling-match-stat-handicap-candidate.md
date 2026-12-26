---
status: accepted
---

# Reject the rolling match-stat handicap candidate

Football-Data contains a materially different signal family that was not present in the original 86 model features: shots, shots on target, fouls, corners, yellow cards, and red cards. The normalized source cache maps 197,711 historical matches to the isolated training store, including 100,004 matches with all twelve home/away statistic fields present. Seasons `2122` and `2223` have effectively complete coverage.

Seventy-five leakage-safe features were materialized from each team's prior five and ten matches. Matches on the same calendar date were featurized before any result or statistic from that date updated team history. The feature file contains 107,889 rows and has SHA256 `833dc81971b52f7117d9f3e4ecda022943a056d28f6782e269cde72bccb983a4`.

The direct three-class strict-hit probe selected fixed thresholds on `2122` and applied them unchanged to `2223`. Seasons `2324`, `2425`, and `2526` were excluded. Only `full_win` and `half_win` counted as hits; pushes did not. Decisions were one match at a time with no ranking or quota.

No candidate passed the 65% coverage / 70% strict-hit gate:

- Market plus match statistics, early: 65.48% coverage and 54.63% hit rate.
- Market plus match statistics, close: 68.69% coverage and 52.44% hit rate.
- All base features plus match statistics, early: 68.74% coverage and 54.97% hit rate.
- All base features plus match statistics, close: 71.49% coverage and 51.75% hit rate.

This candidate is rejected and must not be promoted or evaluated on the reserved future holdout. Further classifier, threshold, rolling-window, or statistic-subset tuning on the same observed seasons is not a materially new candidate.

Artifacts:

- `data/football_data_match_stat_features.py`
- `data/football_data_match_stat_strict_hit_probe.py`
- `data/historical_training_artifacts/reports/handicap_match_stat_feature_report.json`
- `data/historical_training_artifacts/reports/handicap_match_stat_strict_hit_probe_report.json`
