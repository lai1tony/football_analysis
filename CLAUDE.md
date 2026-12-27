<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **football_analysis** (23970 symbols, 34152 relationships, 300 execution flows). Use the GitNexus MCP tools to understand code, assess impact, and navigate safely.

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

## Project Notes

- Current executable code lives under `data/`; root frontend artifacts are legacy residue unless code proves otherwise.
- Batch collection fast mode uses targeted supplements for optional `elo_home`/`elo_away`/`market_value_summary` gaps; do not reintroduce a full `collect_match()` retry for those fields unless required dimensions or the base collection failed.
- Injury/lineup fallback order is Flashscore, then Transfermarkt, then RotoWire. Transfermarkt supplies injuries/suspensions only, not predicted lineups, and fallback pages must match team names.
- `analyses.betting_ratio_summary` is the structured win/draw/loss betting ratio used by models. It should come from 500 list ratios first, then validated 500 `touzhu` probability-table rows, then Betfair-style trade rows; search fallback must not overwrite a parseable 500 ratio.
- Asian handicap production uses the code-constant transparent market rule `transparent_market_v1|bid2_lower_water|agreement0.60|quotes6`, not SQLite active profiles. Each match independently reads the latest executable pre-match `odds_snapshots` batch, requires at least six unique whitelisted bookmakers including `立博` and at least 60% lower-water direction agreement, then selects the `立博` lower-water side. An action must persist the selected `立博` handicap line and both water odds plus the batch agreement into the prediction run; settlement must not fall back to the baseline model line. Missing inputs must produce `观望`; do not add warmup/freeze state, issue quotas, other model outputs, final strategy fields, or settlement labels. Exact Block Walk is compatibility/research code only. The strict 65% coverage / 70% hit-rate research target remains unmet; production activation or mixed saved feedback is not proof of attainment, and `data/handicap_independent_strategy_audit.md` is the authority for current research metrics.
- Offline Football-Data research uses the isolated store -> leakage-safe features -> frozen model selection -> one-shot blind-test pipeline under ignored `data/historical_training_artifacts/`. `football_data_project_links.py` is a post-settlement score/odds identity audit only; none of these artifacts may feed production unless both phases pass the frozen promotion gate and integration is deliberate.
- The `2324`-`2526` blind set has already been observed and failed for both early and close models (`production_integration_allowed=false`); it cannot be reused as a fresh holdout for a revised candidate.
- Historical Transfermarkt/Elo research may use valuation-date `current_club_id` per upstream fix `3232e48`, but target mapping cannot use scores or target-match appearances, national-team pools use only earlier matches, and ratings must predate each issue's frozen cutoff. Fixed value covers 889/1344 matches and Elo pairs cover 1035/1344; the 114-candidate search still has 0 qualified results, with the development-selected full-history result at 973 actions and 57.66% hit rate. Keep it isolated from production and use `data/handicap_independent_strategy_audit.md` for hashes and current metrics.
- Any code-level application change should bump the visible app version in `data/app.py` (`APP_VERSION`) and keep `start_app.bat` `_v=` in sync, so the page header can identify the build as `Ver...`.
