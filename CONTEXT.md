# Football Prediction Research

This context defines the shared language for building and evaluating the project's isolated historical odds training foundation and prediction models.

Scope: these terms apply to offline Football-Data research artifacts, not to the current Flask production recommendation path. Production continues to use `data/football_data.db` and the transparent market handicap rule until a research model independently passes the frozen promotion gate and is deliberately integrated.

## Language

**Odds foundation**:
An auditable collection of historical match results and pre-match European, Asian handicap, and totals quotes organized by match and known-at time.
_Avoid_: Odds table, scraped odds dump

**European odds**:
Decimal 1X2 prices for home win, draw, and away win, including distinct opening and later pre-match observations when available.
_Avoid_: Win-rate odds, moneyline

**Opening model**:
A research model whose features are limited to opening quotes and other information already known at the opening observation.
_Avoid_: Early version of the pre-kickoff model, mixed-timing model

**Pre-kickoff model**:
A separate research model whose market features come from the last verified observation before kickoff; it never supplies features to the opening model.
_Avoid_: Live model, mixed-timing model

**Direct handicap training source**:
Training examples that pair an actually offered Asian handicap line with the final score and its five-state settlement label.
_Avoid_: Handicap inferred only from score, synthetic handicap history

**Known-at mapping**:
Identity matching for a target prediction that uses only information available by the declared decision cutoff, such as date, competition, home/away identity, and audited aliases. Final scores and target-match appearances are forbidden.
_Avoid_: Score-assisted target link, retrospective identity shortcut

**Post-settlement project link**:
An audit-only one-to-one link between already settled local matches and the isolated Football-Data store. It may use final scores and odds fingerprints to measure overlap, but it is not a known-at mapping and cannot become a model feature or production input.
_Avoid_: Training join, prediction mapping

**Core training leagues**:
The ten leagues used for the first promotable models: Premier League, Championship, Bundesliga, 2. Bundesliga, Serie A, La Liga, Ligue 1, Ligue 2, Eredivisie, and Primeira Liga.
_Avoid_: All downloaded leagues, Europe-wide model

**Expansion leagues**:
The other downloaded Football-Data leagues retained in the odds foundation but excluded from promotable training until their market coverage and team identity mapping pass a separate audit.
_Avoid_: Rejected leagues, unusable data

**Five-state handicap settlement**:
The ordered outcomes full win, half win, push, half loss, and full loss produced from the final goal difference plus the recorded home handicap.
_Avoid_: Binary handicap result

**Research model**:
A trained candidate that remains isolated from production recommendations until it passes the agreed promotion gate on strictly out-of-time data.
_Avoid_: New production model, upgraded strategy

**Production model**:
A research model that has passed the promotion gate and has been deliberately connected to the recommendation workflow.
_Avoid_: Best backtest model

**Promotion gate**:
The predeclared out-of-time performance, calibration, coverage, return, and sample-size requirements that a research model must satisfy before production use.
_Avoid_: High win rate, looks profitable

## Current Decision

The frozen Football-Data opening and pre-kickoff residual models failed the `2324`-`2526` promotion gate on 2026-07-27. They remain useful only as isolated probability-calibration and score-distribution research artifacts; they must not supply production handicap recommendations, confidence, staking, or fallback decisions. Because the holdout results have now been observed, these three seasons cannot be reused as an untouched blind set for a revised model. Development-only probes using 186 multi-book consensus/disagreement features and 192 explicit bookmaker-identity features also failed the action gate. Season `2627` is reserved as the next prospective holdout and may be opened only after a materially new candidate passes development checks and is frozen before result ingestion.
