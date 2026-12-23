from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib-cache"))

import numpy as np
import pandas as pd


HORIZONS = (1, 3, 6, 12, 24)
OWN_LAGS = (1, 2, 3, 6, 12, 24)
ROLLING_WINDOWS = (6, 12, 24)

CALENDAR_FEATURES = [
    "hour",
    "month",
    "dayofweek",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]
OWN_FEATURES = [
    *(f"own_lag_{lag}" for lag in OWN_LAGS),
    *(
        f"own_{stat}_{window}"
        for window in ROLLING_WINDOWS
        for stat in ("mean", "min", "max")
    ),
]
SPATIAL_FEATURES = [
    "other_mean",
    "other_min",
    "other_max",
    "other_std",
    "other_observed_count",
    "other_missing_count",
    "other_mean_lag_1",
    "other_mean_lag_6",
    "all_station_substituted_count",
    "all_station_ten_plus_count",
    "all_station_missing_count",
]
TARGET_ONLY_FEATURES = CALENDAR_FEATURES + OWN_FEATURES
SPATIAL_MODEL_FEATURES = TARGET_ONLY_FEATURES + SPATIAL_FEATURES


def load_panel() -> pd.DataFrame:
    panel = pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "aqhi_hourly_long.csv.gz",
        parse_dates=["timestamp"],
    )
    stations = pd.read_csv(PROJECT_DIR / "data" / "processed" / "stations.csv")
    panel = panel.drop(columns=["station_type"], errors="ignore").merge(
        stations,
        on="station",
        how="left",
        validate="many_to_one",
    )
    return panel.sort_values(["station", "timestamp"]).reset_index(drop=True)


def add_calendar_features(panel: pd.DataFrame) -> None:
    panel["hour_sin"] = np.sin(2 * np.pi * panel["hour"] / 24)
    panel["hour_cos"] = np.cos(2 * np.pi * panel["hour"] / 24)
    panel["month_sin"] = np.sin(2 * np.pi * (panel["month"] - 1) / 12)
    panel["month_cos"] = np.cos(2 * np.pi * (panel["month"] - 1) / 12)


def add_own_history_features(panel: pd.DataFrame) -> None:
    grouped = panel.groupby("station", sort=False)["aqhi"]
    for lag in OWN_LAGS:
        panel[f"own_lag_{lag}"] = grouped.shift(lag)

    for window in ROLLING_WINDOWS:
        minimum = max(3, window // 2)
        rolling = grouped.rolling(window=window, min_periods=minimum)
        panel[f"own_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
        panel[f"own_min_{window}"] = rolling.min().reset_index(level=0, drop=True)
        panel[f"own_max_{window}"] = rolling.max().reset_index(level=0, drop=True)


def add_spatial_features(panel: pd.DataFrame) -> pd.DataFrame:
    pivot = panel.pivot(index="timestamp", columns="station", values="aqhi")
    station_names = pivot.columns.tolist()
    spatial_frames = []

    for station in station_names:
        others = pivot.drop(columns=station)
        stats = pd.DataFrame(
            {
                "other_mean": others.mean(axis=1),
                "other_min": others.min(axis=1),
                "other_max": others.max(axis=1),
                "other_std": others.std(axis=1, ddof=0),
                "other_observed_count": others.notna().sum(axis=1),
            }
        )
        stats["other_missing_count"] = len(others.columns) - stats["other_observed_count"]
        stats["station"] = station
        spatial_frames.append(stats.reset_index())

    spatial = pd.concat(spatial_frames, ignore_index=True)
    spatial = spatial.sort_values(["station", "timestamp"]).reset_index(drop=True)
    spatial_group = spatial.groupby("station", sort=False)["other_mean"]
    spatial["other_mean_lag_1"] = spatial_group.shift(1)
    spatial["other_mean_lag_6"] = spatial_group.shift(6)

    timestamp_quality = (
        panel.groupby("timestamp", as_index=False)
        .agg(
            all_station_substituted_count=("substituted", "sum"),
            all_station_ten_plus_count=("is_10_plus", "sum"),
            all_station_missing_count=("aqhi", lambda values: values.isna().sum()),
        )
    )
    panel = panel.merge(spatial, on=["timestamp", "station"], how="left")
    panel = panel.merge(timestamp_quality, on="timestamp", how="left")
    return panel.sort_values(["station", "timestamp"]).reset_index(drop=True)


def add_targets(panel: pd.DataFrame) -> None:
    grouped = panel.groupby("station", sort=False)["aqhi"]
    for horizon in HORIZONS:
        panel[f"target_{horizon}"] = grouped.shift(-horizon)


def save_feature_dictionary(output_dir: Path) -> None:
    rows = []
    for name in CALENDAR_FEATURES:
        rows.append(
            {
                "feature": name,
                "feature_set": "calendar",
                "definition": "Observed or cyclical representation of calendar time at forecast origin.",
            }
        )
    for name in OWN_FEATURES:
        rows.append(
            {
                "feature": name,
                "feature_set": "target_station_history",
                "definition": "Lag or trailing statistic of the target station's AQHI.",
            }
        )
    for name in SPATIAL_FEATURES:
        rows.append(
            {
                "feature": name,
                "feature_set": "cross_station",
                "definition": "Same-time or lagged statistic computed from other monitoring stations.",
            }
        )
    rows.extend(
        [
            {
                "feature": "station",
                "feature_set": "categorical",
                "definition": "Target monitoring station identity.",
            },
            {
                "feature": "station_type",
                "feature_set": "categorical",
                "definition": "General or roadside station category.",
            },
        ]
    )
    pd.DataFrame(rows).to_csv(output_dir / "feature_dictionary.csv", index=False)


def main() -> None:
    output_dir = PROJECT_DIR / "data" / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel()
    add_calendar_features(panel)
    add_own_history_features(panel)
    panel = add_spatial_features(panel)
    add_targets(panel)

    leakage_columns = [
        column
        for column in panel.columns
        if column.startswith("target_")
    ]
    expected_features = (
        TARGET_ONLY_FEATURES
        + SPATIAL_FEATURES
        + ["station", "station_type"]
        + leakage_columns
    )
    missing_columns = [column for column in expected_features if column not in panel.columns]
    if missing_columns:
        raise ValueError(f"Expected feature columns are missing: {missing_columns}")

    train = panel[panel["timestamp"].between("2021-01-01", "2023-12-31 23:59:59")]
    validation = panel[panel["timestamp"].between("2024-01-01", "2024-12-31 23:59:59")]
    test = panel[panel["timestamp"].between("2025-01-01", "2026-06-30 23:59:59")]

    panel.to_csv(output_dir / "all_features.csv.gz", index=False)
    train.to_csv(output_dir / "train_features.csv.gz", index=False)
    validation.to_csv(output_dir / "validation_features.csv.gz", index=False)
    test.to_csv(output_dir / "test_features.csv.gz", index=False)
    save_feature_dictionary(output_dir)

    print(
        {
            "rows": len(panel),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "target_only_features": len(TARGET_ONLY_FEATURES),
            "spatial_model_features": len(SPATIAL_MODEL_FEATURES),
        }
    )


if __name__ == "__main__":
    main()

