---
status: accepted
---

# Isolate auditable training storage from production

Historical training data uses immutable source files with retrieval metadata and SHA-256 hashes, a separate normalized SQLite database as the authoritative standard layer, and rebuildable Parquet artifacts for feature and model input performance. The training store must not write into the operational `football_data.db`; this preserves source provenance, prevents research data from contaminating production state, and makes every derived artifact reproducible from retained inputs.

The current implementation is `data/football_data_training_store.py`; its default ignored root is `data/historical_training_artifacts/`, containing `historical_odds_training.db`, raw sources, Parquet exports, reports, and model artifacts.
