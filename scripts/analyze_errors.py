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
from sklearn.metrics import average_precision_score, precision_recall_curve

from plot_utils import save_figure


def season(month: pd.Series) -> pd.Series:
    mapping = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    }
    return month.map(mapping)


def main() -> None:
    table_dir = PROJECT_DIR / "results" / "tables"
    figure_dir = Path(
        os.environ.get(
            "AQHI_FIGURE_DIR",
            str(PROJECT_DIR / "results" / "figures"),
        )
    )
    prediction_dir = PROJECT_DIR / "results" / "predictions"

    predictions = pd.read_csv(
        prediction_dir / "final_selected_test_predictions.csv.gz",
        parse_dates=["timestamp"],
        low_memory=False,
    )
    predictions["target_timestamp"] = predictions["timestamp"] + pd.to_timedelta(
        predictions["horizon_hours"],
        unit="h",
    )
    predictions["season"] = season(predictions["target_timestamp"].dt.month)

    station_horizon = (
        predictions.groupby(["station", "horizon_hours"], as_index=False)
        .agg(
            observations=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            rmse=("error", lambda values: float(np.sqrt(np.mean(values**2)))),
        )
    )
    station_horizon.to_csv(table_dir / "error_by_station_horizon.csv", index=False)

    seasonal = (
        predictions.groupby(["season", "horizon_hours"], as_index=False)
        .agg(
            observations=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            rmse=("error", lambda values: float(np.sqrt(np.mean(values**2)))),
        )
    )
    seasonal.to_csv(table_dir / "error_by_season_horizon.csv", index=False)

    station_order = (
        station_horizon.groupby("station")["mae"].mean().sort_values().index.tolist()
    )
    heatmap = (
        station_horizon.pivot(index="station", columns="horizon_hours", values="mae")
        .reindex(station_order)
    )
    fig, axis = plt.subplots(figsize=(8.5, 7.5))
    image = axis.imshow(heatmap, aspect="auto", cmap="magma")
    axis.set_xticks(range(len(heatmap.columns)), labels=heatmap.columns)
    axis.set_yticks(range(len(heatmap.index)), labels=heatmap.index)
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Monitoring station")
    axis.set_title("Test MAE by station and forecast horizon", fontsize=15, fontweight="bold")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    colorbar.set_label("MAE")
    fig.tight_layout()
    save_figure(fig, figure_dir / "error_by_station_horizon.png")
    plt.close(fig)

    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    colors = {
        "Winter": "#1f6f8b",
        "Spring": "#2a9d8f",
        "Summer": "#d97706",
        "Autumn": "#7c3aed",
    }
    fig, axis = plt.subplots(figsize=(8.5, 5))
    for season_name in season_order:
        subset = seasonal[seasonal["season"] == season_name].sort_values("horizon_hours")
        axis.plot(
            subset["horizon_hours"],
            subset["mae"],
            marker="o",
            linewidth=2,
            color=colors[season_name],
            label=season_name,
        )
    axis.set_xticks([1, 3, 6, 12, 24])
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Test MAE")
    axis.set_title("Test error by season and forecast horizon", fontsize=15, fontweight="bold")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figure_dir / "error_by_season.png")
    plt.close(fig)

    station_24h = predictions[
        (predictions["horizon_hours"] == 24)
        & (predictions["station"] == "Tuen Mun")
        & (predictions["target_timestamp"] >= "2025-04-10")
        & (predictions["target_timestamp"] < "2025-04-20")
    ].sort_values("target_timestamp")
    fig, axis = plt.subplots(figsize=(11, 5))
    axis.plot(
        station_24h["target_timestamp"],
        station_24h["actual_aqhi"],
        color="#222222",
        linewidth=2,
        label="Observed AQHI",
    )
    axis.plot(
        station_24h["target_timestamp"],
        station_24h["predicted_aqhi"],
        color="#1f6f8b",
        linewidth=2,
        label="24-hour forecast",
    )
    axis.set_ylim(0, 11.5)
    axis.set_xlabel("Target time")
    axis.set_ylabel("AQHI")
    axis.set_title("Tuen Mun during the April 2025 pollution episode", fontsize=15, fontweight="bold")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    fig.autofmt_xdate()
    fig.tight_layout()
    save_figure(fig, figure_dir / "prediction_example_24h.png")
    plt.close(fig)

    high_risk = pd.read_csv(
        prediction_dir / "test_high_risk_probabilities.csv.gz",
        parse_dates=["timestamp"],
    )
    label = high_risk["high_risk_label"].astype(int)
    precision, recall, thresholds = precision_recall_curve(
        label,
        high_risk["high_risk_probability"],
    )
    average_precision = average_precision_score(
        label,
        high_risk["high_risk_probability"],
    )
    selected_threshold = float(high_risk["selected_threshold"].iloc[0])
    selected_prediction = high_risk["high_risk_probability"].ge(selected_threshold)
    true_positive = int((selected_prediction & label.eq(1)).sum())
    false_positive = int((selected_prediction & label.eq(0)).sum())
    false_negative = int((~selected_prediction & label.eq(1)).sum())
    selected_precision = true_positive / (true_positive + false_positive)
    selected_recall = true_positive / (true_positive + false_negative)
    selected_f1 = (
        2 * selected_precision * selected_recall
        / (selected_precision + selected_recall)
    )
    pr_table = pd.DataFrame(
        {
            "threshold": np.append(thresholds, np.nan),
            "precision": precision,
            "recall": recall,
        }
    )
    pr_table.to_csv(table_dir / "high_risk_precision_recall.csv", index=False)

    calibration = high_risk.assign(
        probability_bin=pd.qcut(
            high_risk["high_risk_probability"],
            q=10,
            duplicates="drop",
        )
    )
    calibration_table = (
        calibration.groupby("probability_bin", observed=True, as_index=False)
        .agg(
            observations=("high_risk_label", "size"),
            mean_probability=("high_risk_probability", "mean"),
            observed_rate=("high_risk_label", "mean"),
        )
    )
    calibration_table.to_csv(table_dir / "high_risk_calibration.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].plot(recall, precision, color="#1f6f8b", linewidth=2.2)
    axes[0].axhline(
        label.mean(),
        color="#777777",
        linestyle="--",
        linewidth=1,
        label=f"Positive rate = {label.mean():.3f}",
    )
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title(
        f"Test high-risk PR curve\nAP = {average_precision:.3f}",
        fontsize=13,
        fontweight="bold",
    )
    axes[0].scatter(
        [selected_recall],
        [selected_precision],
        s=58,
        color="#b42318",
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label=f"Threshold = {selected_threshold:.3f}",
    )
    axes[0].annotate(
        (
            f"P = {selected_precision:.3f}\n"
            f"R = {selected_recall:.3f}\n"
            f"F1 = {selected_f1:.3f}"
        ),
        xy=(selected_recall, selected_precision),
        xytext=(0.46, 0.54),
        textcoords="axes fraction",
        fontsize=8.5,
        color="#7a1f16",
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "white",
            "ec": "#b42318",
            "lw": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": "#b42318", "lw": 1.0},
    )
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)

    axes[1].plot(
        calibration_table["mean_probability"],
        calibration_table["observed_rate"],
        marker="o",
        color="#d97706",
        linewidth=2,
    )
    maximum = max(
        calibration_table["mean_probability"].max(),
        calibration_table["observed_rate"].max(),
    )
    axes[1].plot([0, maximum], [0, maximum], color="#777777", linestyle="--", linewidth=1)
    top_bin = calibration_table.sort_values("mean_probability").iloc[-1]
    axes[1].scatter(
        [top_bin["mean_probability"]],
        [top_bin["observed_rate"]],
        s=44,
        color="#b42318",
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
    )
    axes[1].annotate(
        (
            f"Predicted {top_bin['mean_probability']:.3f}\n"
            f"Observed {top_bin['observed_rate']:.3f}"
        ),
        xy=(top_bin["mean_probability"], top_bin["observed_rate"]),
        xytext=(0.29, 0.38),
        textcoords="axes fraction",
        fontsize=8.5,
        color="#7a1f16",
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "white",
            "ec": "#b42318",
            "lw": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": "#b42318", "lw": 1.0},
    )
    axes[1].set_xlabel("Mean predicted probability")
    axes[1].set_ylabel("Observed high-risk rate")
    axes[1].set_title("Test probability calibration", fontsize=13, fontweight="bold")

    for axis in axes:
        axis.grid(color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figure_dir / "high_risk_precision_recall_calibration.png")
    plt.close(fig)

    print("Error analysis figures and tables created.")


if __name__ == "__main__":
    main()

