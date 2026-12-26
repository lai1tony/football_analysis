---
name: historical-training-rebuild
description: Rebuild or migrate the isolated historical Football-Data training store and its derived research artifacts, preserving source hashes, time/phase grain, leakage boundaries, and validation evidence.
metadata:
  short-description: Rebuild historical training storage
---

# Historical training rebuild

Use this skill when moving the historical training database to another machine, rebuilding it from public source files, or auditing whether a rebuilt store is equivalent.

## Source of truth

- Runtime code: `data/football_data_training_config.py` and `data/football_data_training_store.py`.
- Database and collection grain: `docs/historical_training_rebuild_spec.md`.
- The offline store is separate from production `data/football_data.db`; do not merge the two.
- Treat generated databases, raw downloads, model files, and reports as artifacts, not source code.

## Rebuild workflow

1. Copy the repository source and install `requirements-training.txt`.
2. Choose one artifact root and keep it stable; the default is `data/historical_training_artifacts/`.
3. Reuse the original `raw/football_data/*.csv` files and `football_data_manifest.json` when exact reproduction matters.
4. If raw files are unavailable, run the downloader for the same divisions and seasons, then compare SHA-256, row counts, and columns before building.
5. Build with `python data/football_data_training_store.py --artifact-root <root> all --start-year 1993 --end-year <last-complete-start-year>`.
6. Read `reports/training_store_report.json` and `reports/soccerdata_validation.json`; stop on row-count or source-hash mismatches.
7. Run the required schema and count checks in the rebuild specification before using any model or holdout artifact.
8. Rebuild secondary historical JSON artifacts only with their named `data/rebuild_historical_*.py` scripts and preserve their cutoff/label-free rules.

## Grain rules

- Source file: one division × one season.
- Match: one completed fixture, keyed by division, season, date, home team, away team.
- Quote: one match × market type × phase × bookmaker × line.
- Training example: one match × phase (`early` or `close`), emitted only when final goals and a valid Asian-handicap quote exist.
- Labels are derived from final score and handicap settlement; never use post-kickoff data as a feature.
- Missing optional WDL/totals/early fields stay NULL.

## Migration boundary

Copying an existing artifact root is the reproducible path. Re-downloading public files is a reconstruction path and can differ because upstream files or encodings may change. Do not claim equivalence from row counts alone; require source hashes, schema version, phase counts, settlement-state counts, and date range agreement.
