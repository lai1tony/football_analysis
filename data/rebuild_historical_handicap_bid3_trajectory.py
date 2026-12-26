from pathlib import Path

import rebuild_historical_handicap_trajectory as trajectory


trajectory.BOOKMAKER_ID = "3"
trajectory.WORKERS = 1
trajectory.OUTPUT_PATH = Path(__file__).resolve().with_name(
    "historical_handicap_bid3_trajectory_v1.json"
)


if __name__ == "__main__":
    raise SystemExit(trajectory.main())
