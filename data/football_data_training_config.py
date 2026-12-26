from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_ROOT = DATA_ROOT / "historical_training_artifacts"
FOOTBALL_DATA_BASE_URL = "https://www.football-data.co.uk/mmz4281"
FIRST_SEASON_START_YEAR = 1993


@dataclass(frozen=True)
class LeagueSpec:
    division: str
    canonical_name: str
    display_name: str
    timezone: str
    core: bool
    season_start: str = "Aug"
    season_end: str = "May"


LEAGUES = {
    "E0": LeagueSpec("E0", "ENG-Premier League", "Premier League", "Europe/London", True),
    "E1": LeagueSpec("E1", "ENG-Championship", "Championship", "Europe/London", True),
    "E2": LeagueSpec("E2", "ENG-League One", "League One", "Europe/London", False),
    "D1": LeagueSpec("D1", "GER-Bundesliga", "Bundesliga", "Europe/Berlin", True),
    "D2": LeagueSpec("D2", "GER-2. Bundesliga", "2. Bundesliga", "Europe/Berlin", True),
    "I1": LeagueSpec("I1", "ITA-Serie A", "Serie A", "Europe/Rome", True),
    "I2": LeagueSpec("I2", "ITA-Serie B", "Serie B", "Europe/Rome", False),
    "SP1": LeagueSpec("SP1", "ESP-La Liga", "La Liga", "Europe/Madrid", True),
    "SP2": LeagueSpec("SP2", "ESP-Segunda Division", "Segunda Division", "Europe/Madrid", False),
    "F1": LeagueSpec("F1", "FRA-Ligue 1", "Ligue 1", "Europe/Paris", True),
    "F2": LeagueSpec("F2", "FRA-Ligue 2", "Ligue 2", "Europe/Paris", True),
    "N1": LeagueSpec("N1", "NED-Eredivisie", "Eredivisie", "Europe/Amsterdam", True),
    "P1": LeagueSpec("P1", "POR-Primeira Liga", "Primeira Liga", "Europe/Lisbon", True),
    "SC0": LeagueSpec(
        "SC0", "SCO-Premiership", "Scottish Premiership", "Europe/London", False, "Jul", "May"
    ),
    "B1": LeagueSpec("B1", "BEL-First Division A", "Belgian First Division A", "Europe/Brussels", False),
    "T1": LeagueSpec("T1", "TUR-Super Lig", "Super Lig", "Europe/Istanbul", False),
    "G1": LeagueSpec("G1", "GRE-Super League", "Super League Greece", "Europe/Athens", False),
}

CORE_DIVISIONS = tuple(code for code, league in LEAGUES.items() if league.core)
ALL_DIVISIONS = tuple(LEAGUES)


@dataclass(frozen=True)
class TrainingPaths:
    root: Path
    raw: Path
    soccerdata_home: Path
    store: Path
    parquet: Path
    models: Path
    reports: Path
    manifest: Path

    @classmethod
    def from_root(cls, root: Path | str = DEFAULT_ARTIFACT_ROOT) -> "TrainingPaths":
        resolved = Path(root).resolve()
        return cls(
            root=resolved,
            raw=resolved / "raw" / "football_data",
            soccerdata_home=resolved / "soccerdata",
            store=resolved / "historical_odds_training.db",
            parquet=resolved / "parquet",
            models=resolved / "models",
            reports=resolved / "reports",
            manifest=resolved / "raw" / "football_data_manifest.json",
        )

    def ensure(self) -> None:
        for path in (self.raw, self.soccerdata_home / "config", self.parquet, self.models, self.reports):
            path.mkdir(parents=True, exist_ok=True)


def season_code(start_year: int) -> str:
    if start_year < 1900 or start_year > 2098:
        raise ValueError(f"Unsupported season start year: {start_year}")
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_start_year(code: str) -> int:
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"Invalid season code: {code}")
    first = int(code[:2])
    return 1900 + first if first >= 90 else 2000 + first


def last_complete_season_start(today: date | None = None) -> int:
    current = today or date.today()
    return current.year - 1 if current.month >= 7 else current.year - 2


def complete_season_codes(
    start_year: int = FIRST_SEASON_START_YEAR,
    end_year: int | None = None,
) -> tuple[str, ...]:
    last_start = last_complete_season_start() if end_year is None else end_year
    if last_start < start_year:
        return ()
    return tuple(season_code(year) for year in range(start_year, last_start + 1))


def raw_file_path(paths: TrainingPaths, division: str, season: str) -> Path:
    return paths.raw / f"{division}_{season}.csv"


def write_soccerdata_config(paths: TrainingPaths) -> Path:
    paths.ensure()
    config = {
        spec.canonical_name: {
            "MatchHistory": spec.division,
            "season_start": spec.season_start,
            "season_end": spec.season_end,
        }
        for spec in LEAGUES.values()
    }
    output = paths.soccerdata_home / "config" / "league_dict.json"
    serialized = json.dumps(config, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    if not output.exists() or output.read_text(encoding="utf-8") != serialized:
        output.write_text(serialized, encoding="utf-8")
    return output
