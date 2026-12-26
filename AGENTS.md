# Agent Notes

## Current Reality
- The current application is the Python + Flask + SQLite module under `data/`; root-level frontend artifacts such as `package.json` and `.next/` are legacy residue, not an application entry point.
- There is no verified repo-wide test, lint, formatter, or typecheck config in this checkout.

## Entry Points
- Web review UI: `python data/app.py`
- Batch collection pipeline: `python data/run_full_pipeline.py`
- Quick scraper probes: `python data/list_current_matches.py` and `python data/collect_current_first_match.py`
- Do not switch these to `python -m ...` without refactoring imports first; the files use local absolute imports like `from collector_store import ...` and `from collection_service import ...`.

## Architecture Boundaries
- `data/source_500_client.py`: only external scraping and HTML fetch/decode logic.
- `data/collection_repository.py`: SQLite schema and persistence. The DB path is hard-coded to `data/football_data.db` via `Path(__file__).resolve().parent`.
- `data/collection_service.py`: orchestration and HTML-to-fields parsing.
- `data/collection_strategy.py`: unified per-dimension fallback policy. It records field-level source stage and quality in `analyses.collection_quality_summary`.
- `data/source_market_value_client.py`: team squad market value collection, using Transfermarkt via Playwright first and AnySearch extraction of Transfermarkt pages as fallback.
- `data/source_lineup_client.py`: injury and expected-lineup supplemental collection. Flashscore is primary, then Transfermarkt for injuries/suspensions only, then RotoWire; none of these are market-value sources.
- `data/source_supplement_client.py` and `data/source_understat_client.py`: public-source supplemental collection for missing strength, form, H2H, lineup, injury, and xG-style signals.
- `data/handicap_transparent_market_strategy.py`: current production Asian handicap decision rule. It gates on the latest pre-match executable multi-bookmaker quotes and selects the lower-water side from bookmaker id 2 (`立博`).
- `data/football_data_training_*` and `data/football_data_handicap_*`: isolated Football-Data store, leakage-safe features, frozen selection and blind evaluation under `data/historical_training_artifacts/`; none is a production caller.
- `data/football_data_project_links.py`: read-only post-settlement cross-store audit that uses scores/WDL fingerprints; never treat its links as known-at mapping, features, or production evidence.
- `data/prediction_engine.py`: `predict_match()` should orchestrate only. Shared prediction data comes from `build_prediction_context()` over `build_match_features()` and `run_data_quality()`, then the isolated `predict_outcome_model()`, `predict_handicap_model()`, and `predict_score_model()` results are adapted by `build_prediction_run_payload()` into the existing `prediction_runs` fields.
- `data/collector_store.py` is a compatibility facade only. New code should import from `source_500_client.py`, `collection_repository.py`, or `collection_service.py` directly.

## Runtime Quirks
- Scraping targets live `500.com` pages: `https://trade.500.com/sfc/` plus `odds.500.com` detail pages.
- `source_500_client.fetch_html()` decodes responses as `gb18030` and retries 3 times with backoff. Keep that behavior unless you have a concrete decoding bug to fix.
- `collect_match()` fetches the four core 500 detail pages (`shuju`/`ouzhi`/`touzhu`/`yazhi`) through `fetch_html_batch()`. The `requests` backend uses bounded concurrent workers with isolated sessions; the Playwright backend stays serial. Parsing, unified supplements, feature snapshots, and SQLite writes must remain serial unless explicitly redesigned.
- Batch collection fast mode must not rerun full `collect_match()` just to fill optional `elo_home`/`elo_away`/`market_value_summary` gaps. It should reuse the fast result, run targeted missing-field supplements, save the analysis/snapshot, and reserve full retries for actual collection failures or required-dimension gaps.
- The HTTP session sets `trust_env = False`, so proxy-related behavior from the shell environment is intentionally ignored.
- Field collection follows the strategy `primary/existing -> playwright-cli -> anysearch` for the supported analysis dimensions. Search fallback summaries must ignore search-page UI/navigation noise such as `跳至内容`, `辅助功能反馈`, `隐私政策`, `使用条款`, and `Rewards`; missing external values should be recorded with source/quality notes, not silently invented.
- For squad-value backfill, run `data/backfill_market_values.py --audit`, batch with `--class partial_one_side|both_failed|legacy_not_attempted|all`, use `--overwrite-partial` when needed, and add `--backup-db` before writes.
- Injury/lineup fallback short-circuits on the first source with concrete data: Flashscore, then Transfermarkt, then RotoWire. Transfermarkt fallback can supply injuries/suspensions but does not provide predicted lineups; fallback candidates must match the team name rather than generic source pages, and missing lineup text must stay missing rather than fabricated.
- The Flask UI auto-runs `sync_matches()` on `GET /` when the database has no matches yet.
- The UI action that backfills current live matches kicking off more than 30 minutes later must use a pure date issue id like `20260708`; do not reintroduce a `WC` prefix, because issue ordering and current-issue strategy training rely on numeric issue sort keys.
- Failed collections are persisted into `analyses.remarks` with the prefix `采集失败：`; collection stats rely on that exact prefix.
- `wdl_strict_source_selector` is the current WDL target batch production strategy. `predict_match()` applies it to unsettled latest runs from the same issue after a single run is saved, and `predict_issue()` applies it again after the full issue is predicted. It writes final `recommendation`, `recommended_outcome`, `suggested_stake_pct`, and `effective_*` fields with `effective_action_source='target_batch_strategy'`.
- Asian handicap production is `transparent_market_v1|bid2_lower_water|agreement0.60|quotes6`. Each match reads its latest executable pre-match quote batch, requires six whitelisted bookmakers including `立博` and at least 60% lower-water agreement, then selects the `立博` lower-water side. Actions persist that batch's line, both odds, and agreement; failed gates produce `观望`. Do not add warmup/freeze state, issue quotas, other model outputs, final strategy fields, or settlement labels. Exact Block Walk has no production caller.
- WDL target batch strategy calculations must read baseline evidence such as `algo_recommendation`, `algo_recommended_outcome`, probabilities, EV, score direction, and handicap cover probabilities; they must not read final strategy decisions such as `recommendation`, `recommended_outcome`, `effective_*`, `handicap_recommendation`, or `handicap_recommended_side` as another strategy's input.
- Web batch collect/predict/settle/delete actions accept `selected_match_ids`; when present, all downstream work including `apply_target_batch_strategy_to_issue()` must stay scoped to those matches and must not rewrite unselected latest runs. Batch deletion must clean related `feedback_logs`, `issue_top_picks`, `prediction_runs`, `feature_snapshots`, and `analyses` rows together with `matches`.
- Post-kickoff predictions must not replace an existing pre-match canonical baseline. `save_prediction_run()` appends runs; when any parseable pre-kickoff run exists, settlement uses the latest such run, later runs remain audit-only, and strategy application skips runs with feedback. If a legacy match has no surviving pre-kickoff run, compatibility code may fall back to its latest parseable run, but that row is not valid pre-match evidence. `_dedup_prediction_runs_inplace()` is intentionally non-destructive; do not restore one-run-per-match cleanup or move feedback to a later run.
- Feature snapshots referenced by `prediction_runs.feature_snapshot_id` are immutable pre-match evidence. `save_feature_snapshot()` and `_dedup_feature_snapshots_inplace()` may delete only unreferenced older snapshots; do not restore the old one-snapshot-per-match cleanup behavior because it orphans saved predictions from their original inputs.
- The scheduled prospective runner also calls `prospective_market_result_sync.py`. It may update only `matches.actual_result`, `actual_score`, and result-source metadata for opening-complete matches at least three hours after kickoff. It must not modify odds snapshots, prediction runs, feedback logs, or frozen decisions. Retry cooldown is six hours per already-attempted match set; newly due matches in the same issue bypass the old cooldown.
- Historical replay backfill is `data/replay_backfill.py` / `POST /learning/replay-backfill`; it resumes collected rows, isolates match collection in timed child processes, marks `roi_source='replay_backfill'`, and excludes partial issues from complete learning samples.
- UI historical backtest/settlement operates only on issues before the current/selected issue. Learning-loop counts come from complete settled feedback and exclude the unsettled current issue.
- Learning profiles can still be used for experiments and historical comparison, but the current Asian handicap production path is code-constant based rather than SQLite active-profile based. Homepage historical feedback can mix old and current saved prediction runs; do not treat it as the transparent rule's strict 1344-match research metric.
- The strict independent handicap research target remains coverage >= 65% and hit rate >= 70%, and it is not achieved. Treat `data/handicap_independent_strategy_audit.md` as the authority for the current legal frontier and frozen forward hashes; production activation, mixed homepage feedback, or post-settlement direction changes are not evidence that the target was met.
- Historical Transfermarkt/Elo research is label-free and research-only: mapping forbids scores and target appearances, national pools use earlier matches, and ratings must predate each issue's frozen cutoff. Value covers 889/1344; Elo pairs 1035/1344; 114 candidates have 0 qualified results; development-selected: 973 actions, 57.66% hit rate. Use `data/handicap_independent_strategy_audit.md` for hashes.
- Football-Data artifacts require `requirements-training.txt` and stay isolated. The observed `2324`-`2526` blind set is consumed; see `docs/adr/0003-reject-football-data-handicap-model-promotion.md` and freeze a new future holdout for revisions.
- `prediction_runs.suggested_stake_pct` is the persisted stake for the win/draw/loss main recommendation. `prediction_runs.handicap_suggested_stake_pct` is the persisted handicap stake; the transparent rule writes `0.5` for an action and `0.0` for watch. `app._handicap_suggested_stake_pct()` uses that persisted value for the transparent strategy and keeps the legacy derived fallback for older strategy rows.
- In market dimension data, `analyses.betting_ratio_summary` is the structured win/draw/loss betting ratio used by prediction models. It should come from 500 list ratios first, then validated 500 touzhu probability-table rows, then Betfair-style trade rows; search fallback must not overwrite a parseable 500 ratio. `analyses.betting_heat_summary` is only a textual heat/Betfair summary for display, LLM context, and manual review; do not parse it as a numeric model feature.
- Prediction model isolation is intentional: outcome, handicap, and score models may share raw collection fields, parsed features, and data quality only. Do not make any model read another model's intermediate outputs, recommendations, confidence, lambda values, or score candidates; update `data/test_prediction_model_isolation.py` when this boundary changes.

## Data / Output Gotchas
- `export_review_workbook.py` is not driven by SQLite. It reads the CSV file `D:\football_analysis\data\football_match_collection.csv` and writes `D:\football_analysis\data\football_match_collection_review.xlsx`.
- Because those export paths are hard-coded Windows absolute paths, changing the repo location will break the export script unless you update it.

## Working Rules For This Repo
- Prefer verifying behavior from the Python scripts and code under `data/` over prose docs.
- If docs conflict with code, trust the code. In particular, the current repo state supports the Python data and prediction prototype under `data/`, not any stale frontend residue.
- Any code-level application change should bump the visible app version in `data/app.py` (`APP_VERSION`) and keep `start_app.bat` `_v=` in sync, so the page header can identify the build as `Ver...`.
- Avoid reading values from `.env` or architecture docs that include credentials; use local environment files only when the task truly requires them.
- Public GitHub pushes must keep only source/docs/scripts plus sanitized templates. Do not commit real `.env`, SQLite databases, logs, virtual environments, build outputs, installers, or old history containing secrets.

<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **football_analysis** (23588 symbols, 33415 relationships, 300 execution flows). Use the GitNexus MCP tools to understand code, assess impact, and navigate safely.

> If any GitNexus tool warns the index is stale, run `npx gitnexus analyze` in terminal first.

## Always Do

- **MUST run impact analysis before editing any symbol.** Before modifying a function, class, or method, run `gitnexus_impact({target: "symbolName", direction: "upstream"})` and report the blast radius (direct callers, affected processes, risk level) to the user.
- **MUST run `gitnexus_detect_changes()` before committing** to verify your changes only affect expected symbols and execution flows.
- **MUST warn the user** if impact analysis returns HIGH or CRITICAL risk before proceeding with edits.
- When exploring unfamiliar code, use `gitnexus_query({query: "concept"})` to find execution flows instead of grepping. It returns process-grouped results ranked by relevance.
- When you need full context on a specific symbol — callers, callees, which execution flows it participates in — use `gitnexus_context({name: "symbolName"})`.

## Never Do

- NEVER edit a function, class, or method without first running `gitnexus_impact` on it.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis.
- NEVER rename symbols with find-and-replace — use `gitnexus_rename` which understands the call graph.
- NEVER commit changes without running `gitnexus_detect_changes()` to check affected scope.

## Resources

| Resource | Use for |
|----------|---------|
| `gitnexus://repo/football_analysis/context` | Codebase overview, check index freshness |
| `gitnexus://repo/football_analysis/clusters` | All functional areas |
| `gitnexus://repo/football_analysis/processes` | All execution flows |
| `gitnexus://repo/football_analysis/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
|------|---------------------|
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
