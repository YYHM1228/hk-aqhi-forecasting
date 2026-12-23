from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HORIZONS = (1, 3, 6, 12, 24)
HIGH_RISK_THRESHOLD = 7


def evaluate_horizon(frame: pd.DataFrame, horizon: int) -> tuple[dict, pd.DataFrame]:
    data = frame.sort_values(["station", "timestamp"]).copy()
    data["target"] = data.groupby("station")["aqhi"].shift(-horizon)
    valid = data.dropna(subset=["aqhi", "target"])
    error = valid["target"] - valid["aqhi"]

    observed_high = valid["target"] >= HIGH_RISK_THRESHOLD
    predicted_high = valid["aqhi"] >= HIGH_RISK_THRESHOLD
    true_positive = int((observed_high & predicted_high).sum())
    false_positive = int((~observed_high & predicted_high).sum())
    false_negative = int((observed_high & ~predicted_high).sum())
    true_negative = int((~observed_high & ~predicted_high).sum())

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else np.nan
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else np.nan
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else np.nan
    )

    per_station = (
        valid.assign(error=error)
        .groupby("station", as_index=False)
        .agg(
            observations=("error", "size"),
            mae=("error", lambda values: float(values.abs().mean())),
            rmse=("error", lambda values: float(np.sqrt(np.mean(values**2)))),
        )
    )
    per_station["horizon_hours"] = horizon

    summary = {
        "horizon_hours": horizon,
        "observations": int(len(valid)),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mean_error": float(error.mean()),
        "high_risk_support": int(observed_high.sum()),
        "high_risk_precision": float(precision),
        "high_risk_recall": float(recall),
        "high_risk_f1": float(f1),
        "accuracy": float(
            (true_positive + true_negative) / len(valid)
        ),
    }
    return summary, per_station


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    test = pd.read_csv(
        project_dir / "data" / "processed" / "test.csv.gz",
        parse_dates=["timestamp"],
    )
    output_dir = project_dir / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    station_results = []
    for horizon in HORIZONS:
        summary, per_station = evaluate_horizon(test, horizon)
        summaries.append(summary)
        station_results.append(per_station)

    summary_frame = pd.DataFrame(summaries)
    station_frame = pd.concat(station_results, ignore_index=True)
    summary_frame.to_csv(output_dir / "persistence_horizon_metrics.csv", index=False)
    station_frame.to_csv(output_dir / "persistence_station_metrics.csv", index=False)
    print(summary_frame.to_string(index=False))


if __name__ == "__main__":
    main()

