---
status: accepted
---

# Reject Football-Data handicap model promotion

The frozen selection artifact `90b386f4f7d5e08b375e3357762aab1efaea33865d28fd58116f3ded214dd8f4` selected separate ExtraTrees market-residual models for opening and pre-kickoff quotes, both with a fixed expected-value threshold of `0.0`. The only blind evaluation used seasons `2324`, `2425`, and `2526`.

The opening model made 5,888 recommendations from 10,650 eligible rows: 55.29% coverage, 46.28% hit rate, and -2.70% ROI, with a season-block bootstrap 95% ROI interval of -3.06% to -1.98%. The pre-kickoff model made 6,977 recommendations from 10,656 eligible rows: 65.47% coverage, 45.08% hit rate, and -3.99% ROI, with a 95% interval of -5.26% to -2.99%.

Both models modestly improved binary Brier score and log loss over the de-vigged handicap market and Poisson score-distribution baseline, so the data foundation is useful for probability calibration research. That improvement did not create a profitable or high-hit recommendation policy: opening failed coverage, hit rate, ROI, and ROI confidence; pre-kickoff failed hit rate, ROI, and ROI confidence. Production integration is therefore prohibited, and no production code, application version, or production SQLite data is changed.

A post-hoc exhaustive threshold frontier also rules out threshold choice as the explanation. With coverage constrained to at least 65%, the highest attainable hit rate from the frozen opening ranking was 46.76% and the highest from the pre-kickoff ranking was 46.11%; both corresponding ROIs remained negative. This diagnostic is not a new blind test and cannot be used to promote either model.

Any future candidate must use a newly declared out-of-time holdout or genuinely future matches. The observed `2324`-`2526` seasons are now development evidence and cannot be presented again as an untouched blind test.
