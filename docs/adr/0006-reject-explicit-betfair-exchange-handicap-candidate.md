---
status: accepted
---

# Reject the explicit Betfair Exchange handicap candidate

Football-Data exposes Betfair Exchange win/draw/loss prices as `BFEH/BFED/BFEA` and
`BFECH/BFECD/BFECA`. The generic quote extractor already stored them as bookmaker `BFE`,
and the 186 multi-book features already included them anonymously in market aggregates.
They were not previously represented as an explicit exchange identity.

Forty-eight development-only features were materialized for exchange de-vigged probabilities,
exchange overround, exchange-minus-real-bookmaker consensus residuals,
exchange-minus-Pinnacle residuals, and opening-to-current movements. Synthetic aggregate rows
`Avg`, `Max`, `BbAv`, and `BbMx` were excluded from the comparison consensus. Early rows use
only early quotes and have zero movement, so closing prices cannot enter opening decisions.

The explicit exchange feature file contains 107,889 rows and has SHA256
`e059a1a3392b9ee79ccb385f5c2b2a96df024d7761f27eb813295c4a8acbec40`.
Core-row BFE coverage is:

- `2425` early: 3,527/3,528 (99.97%).
- `2425` close: 3,528/3,528 (100.00%).
- `2526` early: 3,301/3,521 (93.75%).
- `2526` close: 3,300/3,527 (93.56%).

Because BFE does not exist in the earlier development seasons, `2425` was split by whole match
dates into 60% model training, 20% threshold calibration, and 20% internal checking. Candidate
selection used only `2425`. The unchanged fitted model and threshold were then checked on `2526`.
Both seasons were already observed and are development evidence, not blind tests. Decisions were
one match at a time with no ranking or quota, and only `full_win` and `half_win` counted as hits.

No candidate passed the 65% coverage / 70% strict-hit gate. On `2526`:

- Base market plus explicit exchange, early: 65.58% coverage and 50.11% hit rate.
- Multi-book plus explicit exchange, early: 63.65% coverage and 50.11% hit rate.
- Base market plus explicit exchange, close: 79.87% coverage and 49.56% hit rate.
- Multi-book plus explicit exchange, close: 75.28% coverage and 48.89% hit rate.

Relative to the same-split multi-book baseline, explicit exchange identity changed early hit rate
by +1.06 percentage points and close hit rate by +0.86 percentage points, while both remained near
chance. Relative to the base-market baseline, early hit rate declined by 1.30 points and close hit
rate was unchanged.

This candidate is rejected and must not be promoted or evaluated on the untouched `2627` future
holdout. Further model, threshold, residual-formula, or exchange-subset tuning on `2425/2526` is not
a materially new candidate.

Artifacts:

- `data/football_data_exchange_features.py`
- `data/football_data_exchange_strict_hit_probe.py`
- `data/historical_training_artifacts/reports/handicap_exchange_feature_report.json`
- `data/historical_training_artifacts/reports/handicap_exchange_strict_hit_probe_report.json`
