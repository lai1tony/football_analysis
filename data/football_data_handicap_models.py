from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.stats import skellam
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asian_handicap_math import settlement_state
from football_data_handicap_features import feature_columns
from football_data_training_config import TrainingPaths, season_start_year
from football_data_training_store import STATE_INDEX, utc_now


BLIND_SEASONS = ("2324", "2425", "2526")
DEVELOPMENT_VALIDATION_SEASONS = ("2122", "2223")
PHASES = ("early", "close")
STATE_NAMES = ("full_win", "half_win", "push", "half_loss", "full_loss")
CANDIDATE_MODELS = ("hgb_market_residual", "extra_trees_market_residual")
ALL_MODELS = ("market_logistic",) + CANDIDATE_MODELS
ACTION_THRESHOLDS = (-0.10, -0.075, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10)
MIN_COVERAGE = 0.65
MIN_HIT_RATE = 0.70
MIN_BLIND_ACTIONS = 3000
BOOTSTRAP_SAMPLES = 5000
RANDOM_SEED = 20260727


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _season_year(code: str) -> int:
    return season_start_year(str(code))


def _before_season(frame: pd.DataFrame, season: str) -> pd.Series:
    return frame["season"].map(_season_year).lt(_season_year(season))


def _usable_columns(frame: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    return [
        column
        for column in columns
        if column in frame.columns
        and frame[column].notna().any()
        and frame[column].nunique(dropna=True) > 1
    ]


def market_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = feature_columns(frame)
    return [
        column
        for column in columns
        if column.startswith(("handicap_", "wdl_", "totals_", "early_", "league_", "month_"))
        or column == "season_start_year"
    ]


def score_feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = feature_columns(frame)
    return [
        column
        for column in columns
        if column.startswith(("home_", "away_", "league_", "month_"))
        or column in {"elo_difference", "history_games_min", "season_start_year"}
    ]


def make_classifier(name: str) -> Any:
    if name == "market_logistic":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=0.5, max_iter=500, solver="lbfgs")),
            ]
        )
    if name == "hgb_market_residual":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=140,
                        max_leaf_nodes=15,
                        min_samples_leaf=60,
                        l2_regularization=0.5,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    if name == "extra_trees_market_residual":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=180,
                        max_features=0.7,
                        min_samples_leaf=20,
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {name}")


def _aligned_probabilities(model: Any, matrix: pd.DataFrame) -> np.ndarray:
    raw = np.asarray(model.predict_proba(matrix), dtype=float)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = model.named_steps["model"].classes_
    result = np.zeros((len(matrix), len(STATE_NAMES)), dtype=float)
    for source_index, label in enumerate(classes):
        result[:, int(label)] = raw[:, source_index]
    result = np.clip(result, 1e-12, 1.0)
    return result / result.sum(axis=1, keepdims=True)


def fit_classifier(
    name: str,
    train: pd.DataFrame,
    base_columns: Sequence[str],
) -> tuple[Any, list[str]]:
    columns = _usable_columns(train, base_columns)
    model = make_classifier(name)
    model.fit(train[columns], train["home_label"].astype(int))
    return model, columns


def fit_poisson_models(train: pd.DataFrame) -> dict[str, Any]:
    unique = train.sort_values(["match_date", "match_id"]).drop_duplicates("match_id")
    columns = _usable_columns(unique, score_feature_columns(unique))

    def pipeline() -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("model", PoissonRegressor(alpha=0.5, max_iter=500)),
            ]
        )

    home = pipeline()
    away = pipeline()
    home.fit(unique[columns], unique["home_goals"].astype(float))
    away.fit(unique[columns], unique["away_goals"].astype(float))
    return {"columns": columns, "home": home, "away": away}


def poisson_state_probabilities(
    home_lambda: Sequence[float],
    away_lambda: Sequence[float],
    handicap_lines: Sequence[float],
    max_difference: int = 18,
) -> np.ndarray:
    home_values = np.clip(np.asarray(home_lambda, dtype=float), 0.05, 6.0)
    away_values = np.clip(np.asarray(away_lambda, dtype=float), 0.05, 6.0)
    lines = np.round(np.asarray(handicap_lines, dtype=float) * 4.0) / 4.0
    differences = np.arange(-max_difference, max_difference + 1)
    result = np.zeros((len(lines), len(STATE_NAMES)), dtype=float)
    for start in range(0, len(lines), 10000):
        stop = min(start + 10000, len(lines))
        home_batch = home_values[start:stop]
        away_batch = away_values[start:stop]
        line_batch = lines[start:stop]
        probabilities = skellam.pmf(
            differences[:, None],
            home_batch[None, :],
            away_batch[None, :],
        ).T
        batch_result = np.zeros((stop - start, len(STATE_NAMES)), dtype=float)
        for line in np.unique(line_batch):
            row_mask = line_batch == line
            state_indices = []
            for difference in differences:
                home_goals = int(max(difference, 0))
                away_goals = int(max(-difference, 0))
                state_indices.append(STATE_INDEX[settlement_state(home_goals, away_goals, line, "home")])
            for difference_index, state_index in enumerate(state_indices):
                batch_result[row_mask, state_index] += probabilities[row_mask, difference_index]
            lower_state = STATE_INDEX[
                settlement_state(0, max_difference + 1, line, "home")
            ]
            upper_state = STATE_INDEX[
                settlement_state(max_difference + 1, 0, line, "home")
            ]
            batch_result[row_mask, lower_state] += skellam.cdf(
                -max_difference - 1,
                home_batch[row_mask],
                away_batch[row_mask],
            )
            batch_result[row_mask, upper_state] += 1.0 - skellam.cdf(
                max_difference,
                home_batch[row_mask],
                away_batch[row_mask],
            )
        result[start:stop] = batch_result
    result = np.clip(result, 1e-12, 1.0)
    return result / result.sum(axis=1, keepdims=True)


def predict_poisson(bundle: Mapping[str, Any], frame: pd.DataFrame) -> np.ndarray:
    columns = list(bundle["columns"])
    home_lambda = bundle["home"].predict(frame[columns])
    away_lambda = bundle["away"].predict(frame[columns])
    return poisson_state_probabilities(home_lambda, away_lambda, frame["handicap_line"])


def _binary_log_loss(target: np.ndarray, probability: np.ndarray) -> float:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-12, 1.0 - 1e-12)
    labels = np.asarray(target, dtype=float)
    return float(np.mean(-(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))))


def probability_metrics(labels: Sequence[int], probabilities: np.ndarray) -> dict[str, float]:
    y = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    one_hot = np.eye(len(STATE_NAMES), dtype=float)[y]
    hit_target = np.isin(y, [STATE_INDEX["full_win"], STATE_INDEX["half_win"]]).astype(float)
    home_hit_probability = probs[:, STATE_INDEX["full_win"]] + probs[:, STATE_INDEX["half_win"]]
    return {
        "five_state_log_loss": float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)))),
        "five_state_brier": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
        "binary_log_loss": _binary_log_loss(hit_target, home_hit_probability),
        "binary_brier": float(np.mean((home_hit_probability - hit_target) ** 2)),
    }


def baseline_binary_metrics(
    labels: Sequence[int],
    home_hit_probability: Sequence[float],
) -> dict[str, float]:
    y = np.asarray(labels, dtype=int)
    target = np.isin(y, [STATE_INDEX["full_win"], STATE_INDEX["half_win"]]).astype(float)
    probability = np.asarray(home_hit_probability, dtype=float)
    return {
        "binary_log_loss": _binary_log_loss(target, probability),
        "binary_brier": float(np.mean((probability - target) ** 2)),
    }


def action_details(frame: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> pd.DataFrame:
    probs = np.asarray(probabilities, dtype=float)
    home_odds = frame["handicap_home_odds"].to_numpy(dtype=float)
    away_odds = frame["handicap_away_odds"].to_numpy(dtype=float)
    home_ev = (
        probs[:, 0] * (home_odds - 1.0)
        + probs[:, 1] * 0.5 * (home_odds - 1.0)
        - probs[:, 3] * 0.5
        - probs[:, 4]
    )
    away_probs = probs[:, ::-1]
    away_ev = (
        away_probs[:, 0] * (away_odds - 1.0)
        + away_probs[:, 1] * 0.5 * (away_odds - 1.0)
        - away_probs[:, 3] * 0.5
        - away_probs[:, 4]
    )
    select_home = home_ev >= away_ev
    best_ev = np.where(select_home, home_ev, away_ev)
    action = best_ev >= threshold
    labels = frame["home_label"].to_numpy(dtype=int)
    selected_state = np.where(select_home, labels, len(STATE_NAMES) - 1 - labels)
    selected_odds = np.where(select_home, home_odds, away_odds)
    profit = np.select(
        [
            selected_state == STATE_INDEX["full_win"],
            selected_state == STATE_INDEX["half_win"],
            selected_state == STATE_INDEX["push"],
            selected_state == STATE_INDEX["half_loss"],
        ],
        [selected_odds - 1.0, 0.5 * (selected_odds - 1.0), 0.0, -0.5],
        default=-1.0,
    )
    return pd.DataFrame(
        {
            "selected_side": np.where(select_home, "home", "away"),
            "best_ev": best_ev,
            "action": action,
            "selected_state": selected_state,
            "hit": np.isin(selected_state, [STATE_INDEX["full_win"], STATE_INDEX["half_win"]]),
            "profit": profit,
        },
        index=frame.index,
    )


def action_metrics(frame: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    details = action_details(frame, probabilities, threshold)
    acted = details.loc[details["action"]]
    return {
        "threshold": float(threshold),
        "eligible": int(len(details)),
        "actions": int(len(acted)),
        "coverage": float(len(acted) / len(details)) if len(details) else 0.0,
        "hit_rate": float(acted["hit"].mean()) if len(acted) else 0.0,
        "roi": float(acted["profit"].mean()) if len(acted) else 0.0,
    }


def choose_threshold(frame: pd.DataFrame, probabilities: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
    table = [action_metrics(frame, probabilities, threshold) for threshold in ACTION_THRESHOLDS]
    eligible = [row for row in table if row["coverage"] >= MIN_COVERAGE]
    candidates = eligible or table
    selected = max(candidates, key=lambda row: (row["roi"], row["hit_rate"], row["threshold"]))
    return float(selected["threshold"]), table


def season_block_bootstrap(
    seasons: Sequence[str],
    profits: Sequence[float],
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, float]:
    season_values = np.asarray(seasons, dtype=str)
    profit_values = np.asarray(profits, dtype=float)
    unique_seasons = np.unique(season_values)
    if not len(profit_values) or not len(unique_seasons):
        return {"lower_95": 0.0, "median": 0.0, "upper_95": 0.0}
    rng = np.random.default_rng(RANDOM_SEED)
    rois = np.empty(samples, dtype=float)
    grouped = {season: profit_values[season_values == season] for season in unique_seasons}
    for index in range(samples):
        selected = rng.choice(unique_seasons, size=len(unique_seasons), replace=True)
        sample_profit = np.concatenate([grouped[season] for season in selected])
        rois[index] = float(sample_profit.mean())
    lower, median, upper = np.quantile(rois, [0.025, 0.5, 0.975])
    return {"lower_95": float(lower), "median": float(median), "upper_95": float(upper)}


def _development_predictions(frame: pd.DataFrame, phase: str) -> dict[str, Any]:
    phase_frame = frame.loc[frame["phase"].eq(phase)].copy()
    early_frame = frame.loc[frame["phase"].eq("early")].copy()
    model_predictions: dict[str, list[np.ndarray]] = {name: [] for name in ALL_MODELS}
    poisson_predictions: list[np.ndarray] = []
    validation_rows: list[pd.DataFrame] = []
    for validation_season in DEVELOPMENT_VALIDATION_SEASONS:
        validation = phase_frame.loc[phase_frame["season"].eq(validation_season)].copy()
        phase_train = phase_frame.loc[_before_season(phase_frame, validation_season)].copy()
        score_train = early_frame.loc[_before_season(early_frame, validation_season)].copy()
        if validation.empty or phase_train.empty or score_train.empty:
            raise ValueError(f"Insufficient temporal data for {phase} validation season {validation_season}")
        poisson_bundle = fit_poisson_models(score_train)
        poisson_predictions.append(predict_poisson(poisson_bundle, validation))
        full_columns = feature_columns(phase_train)
        market_columns = market_feature_columns(phase_train)
        for name in ALL_MODELS:
            base_columns = market_columns if name == "market_logistic" else full_columns
            model, columns = fit_classifier(name, phase_train, base_columns)
            model_predictions[name].append(_aligned_probabilities(model, validation[columns]))
        validation_rows.append(validation)
    evaluation = pd.concat(validation_rows, ignore_index=True)
    return {
        "frame": evaluation,
        "poisson": np.vstack(poisson_predictions),
        "models": {name: np.vstack(parts) for name, parts in model_predictions.items()},
    }


def _freeze_hash(payload: Mapping[str, Any]) -> str:
    canonical = {key: value for key, value in payload.items() if key != "freeze_sha256"}
    serialized = json.dumps(canonical, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def train_and_freeze(paths: TrainingPaths) -> dict[str, Any]:
    paths.ensure()
    features_path = paths.parquet / "handicap_features.parquet"
    blind_report_path = paths.reports / "handicap_blind_test_report.json"
    if blind_report_path.exists():
        raise FileExistsError("Blind-test report already exists; model selection is permanently frozen")
    frame = pd.read_parquet(features_path)
    development = frame.loc[~frame["season"].isin(BLIND_SEASONS)].copy()
    if development["season"].map(_season_year).max() >= _season_year(BLIND_SEASONS[0]):
        raise ValueError("Blind seasons entered the development set")
    freeze: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "feature_data_sha256": sha256_file(features_path),
        "modeling_code_sha256": sha256_file(Path(__file__)),
        "blind_seasons": list(BLIND_SEASONS),
        "development_validation_seasons": list(DEVELOPMENT_VALIDATION_SEASONS),
        "phases": {},
    }
    for phase in PHASES:
        predictions = _development_predictions(development, phase)
        evaluation = predictions["frame"]
        labels = evaluation["home_label"].astype(int).to_numpy()
        poisson_probs = predictions["poisson"]
        metrics = {
            "poisson_score_distribution": probability_metrics(labels, poisson_probs),
            "devig_market": baseline_binary_metrics(labels, evaluation["handicap_home_probability"]),
        }
        for name in ALL_MODELS:
            metrics[name] = probability_metrics(labels, predictions["models"][name])
        selected_name = min(
            CANDIDATE_MODELS,
            key=lambda name: (
                metrics[name]["five_state_log_loss"],
                metrics[name]["five_state_brier"],
            ),
        )
        selected_probs = predictions["models"][selected_name]
        threshold, threshold_table = choose_threshold(evaluation, selected_probs)
        selected_details = action_details(evaluation, selected_probs, threshold)
        acted = selected_details["action"].to_numpy(dtype=bool)
        bootstrap = season_block_bootstrap(
            evaluation.loc[acted, "season"],
            selected_details.loc[acted, "profit"],
        )

        phase_train = development.loc[development["phase"].eq(phase)].copy()
        score_train = development.loc[development["phase"].eq("early")].copy()
        poisson_bundle = fit_poisson_models(score_train)
        selected_model, selected_columns = fit_classifier(
            selected_name,
            phase_train,
            feature_columns(phase_train),
        )
        model_path = paths.models / f"handicap_{phase}_model.joblib"
        joblib.dump(
            {
                "phase": phase,
                "selected_model": selected_name,
                "threshold": threshold,
                "feature_columns": selected_columns,
                "model": selected_model,
                "poisson": poisson_bundle,
            },
            model_path,
            compress=3,
        )
        development_output = evaluation[
            ["match_id", "season", "match_date", "home_label", "handicap_home_odds", "handicap_away_odds"]
        ].copy()
        for index, state in enumerate(STATE_NAMES):
            development_output[f"candidate_{state}_probability"] = selected_probs[:, index]
            development_output[f"poisson_{state}_probability"] = poisson_probs[:, index]
        development_output = pd.concat(
            [development_output.reset_index(drop=True), selected_details.reset_index(drop=True)],
            axis=1,
        )
        development_path = paths.parquet / f"handicap_{phase}_development_predictions.parquet"
        development_output.to_parquet(development_path, index=False, compression="zstd")
        freeze["phases"][phase] = {
            "selected_model": selected_name,
            "selected_threshold": threshold,
            "feature_columns": selected_columns,
            "development_rows": int(len(evaluation)),
            "development_metrics": metrics,
            "threshold_table": threshold_table,
            "selected_action_metrics": action_metrics(evaluation, selected_probs, threshold),
            "selected_roi_bootstrap": bootstrap,
            "model_path": str(model_path),
            "model_sha256": sha256_file(model_path),
            "development_predictions_sha256": sha256_file(development_path),
        }
    freeze["freeze_sha256"] = _freeze_hash(freeze)
    freeze_path = paths.models / "handicap_model_freeze.json"
    freeze_path.write_text(json.dumps(freeze, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return freeze


def _verify_freeze(paths: TrainingPaths) -> dict[str, Any]:
    freeze_path = paths.models / "handicap_model_freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("freeze_sha256") != _freeze_hash(freeze):
        raise ValueError("Freeze artifact hash is invalid")
    features_path = paths.parquet / "handicap_features.parquet"
    if freeze["feature_data_sha256"] != sha256_file(features_path):
        raise ValueError("Feature data changed after model selection")
    if freeze["modeling_code_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("Modeling code changed after model selection")
    for phase in PHASES:
        model_path = Path(freeze["phases"][phase]["model_path"])
        if freeze["phases"][phase]["model_sha256"] != sha256_file(model_path):
            raise ValueError(f"Frozen {phase} model hash is invalid")
    return freeze


def _promotion_gate(
    action: Mapping[str, Any],
    bootstrap: Mapping[str, float],
    candidate: Mapping[str, float],
    market: Mapping[str, float],
    poisson: Mapping[str, float],
) -> dict[str, bool]:
    return {
        "coverage": bool(action["coverage"] >= MIN_COVERAGE),
        "hit_rate": bool(action["hit_rate"] >= MIN_HIT_RATE),
        "actions": bool(action["actions"] >= MIN_BLIND_ACTIONS),
        "roi_positive": bool(action["roi"] > 0.0),
        "roi_bootstrap_lower_nonnegative": bool(bootstrap["lower_95"] >= 0.0),
        "brier_beats_market": bool(candidate["binary_brier"] < market["binary_brier"]),
        "brier_beats_poisson": bool(candidate["binary_brier"] < poisson["binary_brier"]),
        "log_loss_beats_market": bool(candidate["binary_log_loss"] < market["binary_log_loss"]),
        "log_loss_beats_poisson": bool(candidate["binary_log_loss"] < poisson["binary_log_loss"]),
    }


def run_blind_test(paths: TrainingPaths) -> dict[str, Any]:
    report_path = paths.reports / "handicap_blind_test_report.json"
    if report_path.exists():
        raise FileExistsError("Blind test has already been run; refusing to overwrite its report")
    freeze = _verify_freeze(paths)
    frame = pd.read_parquet(paths.parquet / "handicap_features.parquet")
    blind = frame.loc[frame["season"].isin(BLIND_SEASONS)].copy()
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "freeze_sha256": freeze["freeze_sha256"],
        "blind_seasons": list(BLIND_SEASONS),
        "phases": {},
    }
    for phase in PHASES:
        evaluation = blind.loc[blind["phase"].eq(phase)].copy()
        model_path = Path(freeze["phases"][phase]["model_path"])
        bundle = joblib.load(model_path)
        candidate_probs = _aligned_probabilities(
            bundle["model"],
            evaluation[bundle["feature_columns"]],
        )
        poisson_probs = predict_poisson(bundle["poisson"], evaluation)
        labels = evaluation["home_label"].astype(int).to_numpy()
        candidate_metrics = probability_metrics(labels, candidate_probs)
        poisson_metrics = probability_metrics(labels, poisson_probs)
        market_metrics = baseline_binary_metrics(labels, evaluation["handicap_home_probability"])
        threshold = float(bundle["threshold"])
        details = action_details(evaluation, candidate_probs, threshold)
        actions = details["action"].to_numpy(dtype=bool)
        action_report = action_metrics(evaluation, candidate_probs, threshold)
        bootstrap = season_block_bootstrap(
            evaluation.loc[actions, "season"],
            details.loc[actions, "profit"],
        )
        gates = _promotion_gate(
            action_report,
            bootstrap,
            candidate_metrics,
            market_metrics,
            poisson_metrics,
        )
        predictions = evaluation[
            [
                "match_id",
                "season",
                "match_date",
                "division",
                "home_team",
                "away_team",
                "home_label",
                "handicap_line",
                "handicap_home_odds",
                "handicap_away_odds",
            ]
        ].copy()
        for index, state in enumerate(STATE_NAMES):
            predictions[f"candidate_{state}_probability"] = candidate_probs[:, index]
            predictions[f"poisson_{state}_probability"] = poisson_probs[:, index]
        predictions = pd.concat(
            [predictions.reset_index(drop=True), details.reset_index(drop=True)],
            axis=1,
        )
        prediction_path = paths.parquet / f"handicap_{phase}_blind_predictions.parquet"
        predictions.to_parquet(prediction_path, index=False, compression="zstd")
        report["phases"][phase] = {
            "selected_model": bundle["selected_model"],
            "threshold": threshold,
            "rows": int(len(evaluation)),
            "candidate_metrics": candidate_metrics,
            "poisson_score_distribution_metrics": poisson_metrics,
            "devig_market_metrics": market_metrics,
            "action_metrics": action_report,
            "roi_season_block_bootstrap": bootstrap,
            "gates": gates,
            "passes_all_gates": bool(all(gates.values())),
            "predictions_sha256": sha256_file(prediction_path),
        }
    report["passes_all_phases"] = bool(
        all(report["phases"][phase]["passes_all_gates"] for phase in PHASES)
    )
    report["production_integration_allowed"] = report["passes_all_phases"]
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and audit isolated early/close handicap models.")
    parser.add_argument("command", choices=("train-freeze", "blind-test"))
    parser.add_argument("--artifact-root", type=Path, default=None)
    args = parser.parse_args()
    paths = TrainingPaths.from_root(args.artifact_root) if args.artifact_root else TrainingPaths.from_root()
    if args.command == "train-freeze":
        result = train_and_freeze(paths)
        summary = {
            phase: {
                "model": result["phases"][phase]["selected_model"],
                "threshold": result["phases"][phase]["selected_threshold"],
            }
            for phase in PHASES
        }
    else:
        result = run_blind_test(paths)
        summary = {
            phase: {
                "pass": result["phases"][phase]["passes_all_gates"],
                "actions": result["phases"][phase]["action_metrics"]["actions"],
                "hit_rate": result["phases"][phase]["action_metrics"]["hit_rate"],
                "roi": result["phases"][phase]["action_metrics"]["roi"],
            }
            for phase in PHASES
        }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
