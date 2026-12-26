---
status: accepted
---

# Freeze model promotion criteria before blind evaluation

The opening and pre-kickoff models are evaluated independently on the untouched final three complete seasons and may reach production only if each achieves at least 65% coverage, 70% hit rate with pushes in the action denominator, 3,000 actions, positive realized ROI with a non-negative season-block bootstrap 95% lower bound, and better Brier score and log loss than both the de-vigged market and simple score-distribution baselines. The gate is frozen before model fitting; changing it after viewing holdout results invalidates that holdout, and a failed candidate remains a research artifact without changing production.

This gate applies to the isolated Football-Data opening/pre-kickoff model program. It is separate from the current 1,344-match transparent-rule audit and does not retroactively certify the production rule.
