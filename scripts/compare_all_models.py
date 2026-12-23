from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_utils import save_figure


def load_validation_candidates(table_dir: Path) -> pd.DataFrame:
    baselines = pd.read_csv(table_dir / "baseline_validation_metrics.csv")
    baselines = baselines.rename(columns={"baseline": "method"}).assign(
        feature_set="baseline"
    )
    engineered = pd.read_csv(table_dir / "model_validation_metrics.csv").rename(
        columns={"model": "method"}
    )
    gru = pd.read_csv(table_dir / "gru_validation_metrics.csv").assign(
        method="GRU sequence",
        feature_set="past 24h x 18 stations",
    )
    frames = [
        baselines[["horizon_hours", "method", "feature_set", "mae", "rmse"]],
        engineered[["horizon_hours", "method", "feature_set", "mae", "rmse"]],
        gru[["horizon_hours", "method", "feature_set", "mae", "rmse"]],
    ]
    for prefix, method in (("lstm", "LSTM sequence"), ("tcn", "TCN sequence")):
        path = table_dir / f"{prefix}_validation_metrics.csv"
        if path.exists():
            frame = pd.read_csv(path).assign(
                method=method,
                feature_set="past 24h x 18 stations",
            )
            frames.append(
                frame[["horizon_hours", "method", "feature_set", "mae", "rmse"]]
            )
    return pd.concat(
        frames,
        ignore_index=True,
    )


def load_test_candidates(table_dir: Path) -> pd.DataFrame:
    baselines = pd.read_csv(table_dir / "baseline_test_metrics.csv")
    baselines = baselines.rename(columns={"baseline": "method"}).assign(
        feature_set="baseline"
    )
    engineered = pd.read_csv(table_dir / "model_test_all_metrics.csv").rename(
        columns={"model": "method"}
    )
    gru = pd.read_csv(table_dir / "gru_test_metrics.csv").assign(
        method="GRU sequence",
        feature_set="past 24h x 18 stations",
    )
    frames = [
        baselines[["horizon_hours", "method", "feature_set", "mae", "rmse"]],
        engineered[["horizon_hours", "method", "feature_set", "mae", "rmse"]],
        gru[["horizon_hours", "method", "feature_set", "mae", "rmse"]],
    ]
    for prefix, method in (("lstm", "LSTM sequence"), ("tcn", "TCN sequence")):
        path = table_dir / f"{prefix}_test_metrics.csv"
        if path.exists():
            frame = pd.read_csv(path).assign(
                method=method,
                feature_set="past 24h x 18 stations",
            )
            frames.append(
                frame[["horizon_hours", "method", "feature_set", "mae", "rmse"]]
            )
    return pd.concat(
        frames,
        ignore_index=True,
    )


def main() -> None:
    table_dir = PROJECT_DIR / "results" / "tables"
    figure_dir = PROJECT_DIR / "results" / "figures"
    validation = load_validation_candidates(table_dir)
    test = load_test_candidates(table_dir)

    validation.to_csv(table_dir / "final_method_validation_comparison.csv", index=False)
    measurement_columns = ["method", "feature_set", "mae", "rmse"]
    selected = (
        validation.sort_values(["horizon_hours", "mae"])
        .groupby("horizon_hours", as_index=False)
        .first()
    )
    selected = selected.merge(
        test,
        on=["horizon_hours", "method", "feature_set"],
        suffixes=("_validation", "_test"),
        how="left",
        validate="one_to_one",
    )

    persistence = test[test["method"] == "Persistence"][
        ["horizon_hours", "mae", "rmse"]
    ].rename(columns={"mae": "persistence_mae", "rmse": "persistence_rmse"})
    selected = selected.merge(persistence, on="horizon_hours", how="left")
    selected["mae_reduction_vs_persistence"] = (
        1 - selected["mae_test"] / selected["persistence_mae"]
    )
    selected["rmse_reduction_vs_persistence"] = (
        1 - selected["rmse_test"] / selected["persistence_rmse"]
    )
    selected["selection_rule"] = (
        "Lowest 2024 validation MAE among baselines, Ridge, HGB, GRU, LSTM, and TCN"
    )
    selected.to_csv(table_dir / "final_selected_methods.csv", index=False)
    selected[
        [
            "horizon_hours",
            "method",
            "feature_set",
            "mae_validation",
            "rmse_validation",
            "mae_test",
            "rmse_test",
            "mae_reduction_vs_persistence",
            "rmse_reduction_vs_persistence",
            "selection_rule",
        ]
    ].to_csv(table_dir / "final_selected_test_metrics.csv", index=False)

    prediction_dir = PROJECT_DIR / "results" / "predictions"
    stations = pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "stations.csv"
    )[["station", "station_type"]]
    engineered_predictions = pd.read_csv(
        prediction_dir / "test_aqhi_predictions.csv.gz",
        parse_dates=["timestamp"],
    )
    gru_predictions = pd.read_csv(
        prediction_dir / "gru_test_predictions.csv.gz",
        parse_dates=["origin_timestamp", "target_timestamp"],
    ).rename(columns={"origin_timestamp": "timestamp"})
    sequence_predictions = {
        "GRU sequence": gru_predictions,
    }
    for prefix, method in (("lstm", "LSTM sequence"), ("tcn", "TCN sequence")):
        path = prediction_dir / f"{prefix}_test_predictions.csv.gz"
        if path.exists():
            sequence_predictions[method] = pd.read_csv(
                path,
                parse_dates=["origin_timestamp", "target_timestamp"],
            ).rename(columns={"origin_timestamp": "timestamp"})

    final_prediction_frames = []
    for _, row in selected.iterrows():
        horizon = int(row["horizon_hours"])
        method = row["method"]
        if method in sequence_predictions:
            frame = sequence_predictions[method][
                sequence_predictions[method]["horizon_hours"] == horizon
            ].copy()
            frame["method"] = method
        else:
            frame = engineered_predictions[
                engineered_predictions["horizon_hours"] == horizon
            ].copy()
            frame["target_timestamp"] = frame["timestamp"] + pd.to_timedelta(
                horizon,
                unit="h",
            )
            frame["method"] = method
        final_prediction_frames.append(frame)

    final_predictions = pd.concat(final_prediction_frames, ignore_index=True)
    if "station_type" not in final_predictions.columns:
        final_predictions = final_predictions.merge(
            stations,
            on="station",
            how="left",
        )
    final_predictions["error"] = (
        final_predictions["actual_aqhi"] - final_predictions["predicted_aqhi"]
    )
    final_predictions["absolute_error"] = final_predictions["error"].abs()
    final_predictions.to_csv(
        prediction_dir / "final_selected_test_predictions.csv.gz",
        index=False,
    )
    final_predictions.groupby(
        ["horizon_hours", "station"],
        as_index=False,
    ).agg(
        observations=("absolute_error", "size"),
        mae=("absolute_error", "mean"),
        rmse=("error", lambda values: float(np.sqrt(np.mean(values**2)))),
        method=("method", "first"),
    ).to_csv(
        table_dir / "final_selected_station_metrics.csv",
        index=False,
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for axis, metric in zip(axes, ("mae", "rmse")):
        selected_metric = f"{metric}_test"
        persistence_metric = f"persistence_{metric}"
        axis.plot(
            selected["horizon_hours"],
            selected[persistence_metric],
            marker="o",
            color="#777777",
            linewidth=2,
            label="Persistence",
        )
        axis.plot(
            selected["horizon_hours"],
            selected[selected_metric],
            marker="o",
            color="#d97706",
            linewidth=2.5,
            label="Selected method",
        )
        axis.set_xticks([1, 3, 6, 12, 24])
        axis.set_xlabel("Forecast horizon (hours)")
        axis.set_ylabel(metric.upper())
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)
    axes[0].set_title("Mean absolute error", fontsize=14, fontweight="bold")
    axes[1].set_title("Root mean squared error", fontsize=14, fontweight="bold")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, figure_dir / "final_selected_vs_persistence.png")
    plt.close(fig)

    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()

