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
from matplotlib.patches import Patch

from plot_utils import save_figure


HIGH_RISK_THRESHOLD = 7
STATION_COLORS = {"general": "#1f6f8b", "roadside": "#d97706"}


def load_data(project_dir: Path) -> pd.DataFrame:
    panel = pd.read_csv(
        project_dir / "data" / "processed" / "aqhi_hourly_long.csv.gz",
        parse_dates=["timestamp"],
    )
    stations = pd.read_csv(project_dir / "data" / "processed" / "stations.csv")
    panel = panel.drop(columns=["station_type"], errors="ignore").merge(
        stations,
        on="station",
        how="left",
        validate="many_to_one",
    )
    panel["period"] = panel["timestamp"].dt.to_period("M").astype(str)
    return panel


def station_order(panel: pd.DataFrame) -> list[str]:
    info = (
        panel.groupby(["station", "station_type"], as_index=False)["aqhi"]
        .mean()
        .sort_values(["station_type", "aqhi"], ascending=[True, False])
    )
    return info["station"].tolist()


def save_summary_tables(panel: pd.DataFrame, table_dir: Path) -> None:
    observed = panel["aqhi"].dropna()
    overall = pd.DataFrame(
        [
            ("rows", len(panel)),
            ("stations", panel["station"].nunique()),
            ("start", panel["timestamp"].min()),
            ("end", panel["timestamp"].max()),
            ("observed_aqhi", len(observed)),
            ("missing_rate", panel["aqhi"].isna().mean()),
            ("mean_aqhi", observed.mean()),
            ("median_aqhi", observed.median()),
            ("p95_aqhi", observed.quantile(0.95)),
            ("high_risk_rate", observed.ge(HIGH_RISK_THRESHOLD).mean()),
            ("substituted_rate", panel["substituted"].mean()),
            ("ten_plus_rate", panel["is_10_plus"].mean()),
        ],
        columns=["metric", "value"],
    )
    overall.to_csv(table_dir / "eda_overall_summary.csv", index=False)

    stations = (
        panel.groupby(["station", "station_type"], as_index=False)
        .agg(
            observed_hours=("aqhi", "count"),
            total_hours=("aqhi", "size"),
            mean_aqhi=("aqhi", "mean"),
            median_aqhi=("aqhi", "median"),
            p95_aqhi=("aqhi", lambda values: values.quantile(0.95)),
            high_risk_rate=(
                "aqhi",
                lambda values: values.ge(HIGH_RISK_THRESHOLD).mean(),
            ),
            substituted_rate=("substituted", "mean"),
        )
    )
    stations["missing_rate"] = 1 - stations["observed_hours"] / stations["total_hours"]
    stations.sort_values("high_risk_rate", ascending=False).to_csv(
        table_dir / "eda_station_summary.csv",
        index=False,
    )

    monthly = (
        panel.groupby("period", as_index=False)
        .agg(
            mean_aqhi=("aqhi", "mean"),
            p95_aqhi=("aqhi", lambda values: values.quantile(0.95)),
            missing_rate=("aqhi", lambda values: values.isna().mean()),
            high_risk_rate=(
                "aqhi",
                lambda values: values.ge(HIGH_RISK_THRESHOLD).mean(),
            ),
        )
    )
    monthly.to_csv(table_dir / "eda_monthly_summary.csv", index=False)


def plot_january_2021_small_multiples(
    panel: pd.DataFrame,
    order: list[str],
    figure_dir: Path,
) -> None:
    january = panel[
        panel["timestamp"].between("2021-01-01", "2021-02-01", inclusive="left")
    ]
    fig, axes = plt.subplots(5, 4, figsize=(15, 13), sharex=True, sharey=True)
    axes = axes.ravel()

    for axis, station in zip(axes, order):
        data = january[january["station"] == station].sort_values("timestamp")
        station_type = data["station_type"].iloc[0]
        axis.plot(
            data["timestamp"],
            data["aqhi"],
            color=STATION_COLORS[station_type],
            linewidth=0.8,
        )
        axis.set_title(station, fontsize=9, pad=3)
        axis.set_ylim(0, 11.5)
        axis.grid(axis="y", color="#d7d7d7", linewidth=0.5)
        axis.tick_params(axis="both", labelsize=7, length=2)

    for axis in axes[len(order):]:
        axis.remove()

    for axis in axes[: len(order)][-4:]:
        axis.set_xticks(
            pd.to_datetime(["2021-01-01", "2021-01-08", "2021-01-15", "2021-01-22", "2021-01-29"])
        )
        axis.tick_params(axis="x", rotation=30)

    fig.suptitle(
        "Hourly AQHI in January 2021 by monitoring station",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Blue: general stations. Orange: roadside stations.",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    save_figure(fig, figure_dir / "eda_timeseries_2021_01.png")
    plt.close(fig)


def plot_station_month_heatmap(
    panel: pd.DataFrame,
    order: list[str],
    figure_dir: Path,
) -> None:
    table = (
        panel.groupby(["station", "month"])["aqhi"]
        .mean()
        .unstack()
        .reindex(order)
    )
    fig, axis = plt.subplots(figsize=(10.5, 7.5))
    image = axis.imshow(table, aspect="auto", cmap="viridis")
    axis.set_xticks(np.arange(12), labels=[str(value) for value in range(1, 13)])
    axis.set_yticks(np.arange(len(order)), labels=order)
    axis.set_xlabel("Calendar month")
    axis.set_ylabel("Monitoring station")
    axis.set_title("Mean AQHI by station and calendar month", fontsize=15, fontweight="bold")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.035, pad=0.02)
    colorbar.set_label("Mean AQHI")
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_station_month_heatmap.png")
    plt.close(fig)


def plot_hour_weekday_heatmap(panel: pd.DataFrame, figure_dir: Path) -> None:
    table = (
        panel.groupby(["dayofweek", "hour"])["aqhi"]
        .mean()
        .unstack()
        .reindex(range(7))
    )
    fig, axis = plt.subplots(figsize=(11, 4.5))
    image = axis.imshow(table, aspect="auto", cmap="magma")
    axis.set_xticks(np.arange(24), labels=[str(value) for value in range(24)])
    axis.set_yticks(
        np.arange(7),
        labels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    )
    axis.set_xlabel("Hour of day")
    axis.set_ylabel("Day of week")
    axis.set_title("Mean AQHI by hour of day and weekday", fontsize=15, fontweight="bold")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Mean AQHI")
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_hour_weekday_heatmap.png")
    plt.close(fig)


def plot_station_correlation(
    panel: pd.DataFrame,
    order: list[str],
    table_dir: Path,
    figure_dir: Path,
) -> None:
    pivot = panel.pivot(index="timestamp", columns="station", values="aqhi")
    correlation = pivot.corr(min_periods=int(len(pivot) * 0.7)).reindex(
        index=order,
        columns=order,
    )
    correlation.to_csv(table_dir / "eda_station_correlation.csv")

    fig, axis = plt.subplots(figsize=(10, 8.5))
    image = axis.imshow(correlation, aspect="auto", cmap="coolwarm", vmin=0, vmax=1)
    axis.set_xticks(np.arange(len(order)), labels=order, rotation=75, ha="right")
    axis.set_yticks(np.arange(len(order)), labels=order)
    axis.tick_params(axis="both", labelsize=8)
    axis.set_title("Correlation of hourly AQHI across stations", fontsize=15, fontweight="bold")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    colorbar.set_label("Pearson correlation")
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_station_correlation.png")
    plt.close(fig)


def plot_missingness(
    panel: pd.DataFrame,
    order: list[str],
    figure_dir: Path,
) -> None:
    table = (
        panel.assign(missing=panel["aqhi"].isna().astype(float))
        .groupby(["station", "period"])["missing"]
        .mean()
        .unstack()
        .reindex(order)
    )
    fig, axis = plt.subplots(figsize=(14, 7.5))
    image = axis.imshow(table, aspect="auto", cmap="Reds", vmin=0, vmax=max(0.05, table.max().max()))
    periods = table.columns.tolist()
    labels = [
        period if period.endswith(("-01", "-07")) else ""
        for period in periods
    ]
    axis.set_xticks(np.arange(len(periods)), labels=labels, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(order)), labels=order)
    axis.set_xlabel("Month")
    axis.set_ylabel("Monitoring station")
    axis.set_title("AQHI missingness by station and month", fontsize=15, fontweight="bold")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    colorbar.set_label("Missing fraction")
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_missingness.png")
    plt.close(fig)


def plot_high_risk_by_station(
    panel: pd.DataFrame,
    figure_dir: Path,
) -> None:
    table = (
        panel.groupby(["station", "station_type"], as_index=False)["aqhi"]
        .apply(lambda values: values.ge(HIGH_RISK_THRESHOLD).mean())
        .rename(columns={"aqhi": "high_risk_rate"})
        .sort_values("high_risk_rate")
    )
    fig, axis = plt.subplots(figsize=(9, 7))
    colors = table["station_type"].map(STATION_COLORS)
    axis.barh(table["station"], table["high_risk_rate"] * 100, color=colors)
    axis.set_xlabel("Hours with AQHI >= 7 (%)")
    axis.set_ylabel("")
    axis.set_title("High-risk AQHI frequency by station", fontsize=15, fontweight="bold")
    axis.grid(axis="x", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    for index, value in enumerate(table["high_risk_rate"] * 100):
        axis.text(value + 0.05, index, f"{value:.1f}%", va="center", fontsize=8)
    axis.legend(
        handles=[
            Patch(facecolor=STATION_COLORS["general"], label="General stations"),
            Patch(facecolor=STATION_COLORS["roadside"], label="Roadside stations"),
        ],
        title="Station type",
        frameon=False,
        loc="lower right",
    )
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_high_risk_by_station.png")
    plt.close(fig)


def plot_aqhi_distribution(
    panel: pd.DataFrame,
    figure_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    bins = np.arange(0.5, 11.6, 1)
    for station_type in ("general", "roadside"):
        values = panel.loc[panel["station_type"] == station_type, "aqhi"].dropna()
        axis.hist(
            values,
            bins=bins,
            density=True,
            alpha=0.55,
            label=f"{station_type.capitalize()} stations",
            color=STATION_COLORS[station_type],
        )
    axis.set_xticks(range(1, 11), labels=[str(value) for value in range(1, 10)] + ["10+"])
    axis.set_xlabel("AQHI")
    axis.set_ylabel("Density")
    axis.set_title("AQHI distribution by station type", fontsize=15, fontweight="bold")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_aqhi_distribution.png")
    plt.close(fig)


def plot_example_episode(panel: pd.DataFrame, figure_dir: Path) -> None:
    city = (
        panel.groupby("timestamp")
        .agg(city_mean=("aqhi", "mean"), stations=("aqhi", "count"))
        .reset_index()
    )
    eligible = city[city["stations"] >= 12].copy()
    eligible["rolling_mean_48h"] = eligible["city_mean"].rolling(
        48,
        min_periods=40,
        center=True,
    ).mean()
    peak_time = eligible.loc[eligible["rolling_mean_48h"].idxmax(), "timestamp"]
    start = peak_time - pd.Timedelta(hours=24)
    end = peak_time + pd.Timedelta(hours=24)
    window = panel[panel["timestamp"].between(start, end)]

    station_means = (
        window.groupby("station")["aqhi"].mean().sort_values(ascending=False).head(4)
    )
    fig, axis = plt.subplots(figsize=(11, 5.5))
    city_window = (
        window.groupby("timestamp")["aqhi"].mean().rename("City mean")
    )
    axis.plot(
        city_window.index,
        city_window.values,
        color="#222222",
        linewidth=3,
        label="City mean",
    )

    colors = ["#1f6f8b", "#d97706", "#6a3d9a", "#2a9d8f"]
    for (station, _), color in zip(station_means.items(), colors):
        values = (
            window[window["station"] == station]
            .set_index("timestamp")["aqhi"]
            .rename(station)
        )
        axis.plot(
            values.index,
            values.values,
            color=color,
            linewidth=1.2,
            alpha=0.9,
            label=station,
        )

    axis.axvline(peak_time, color="#b91c1c", linewidth=1, linestyle="--")
    axis.set_ylim(0, 11.5)
    axis.set_xlabel("Time")
    axis.set_ylabel("AQHI")
    axis.set_title("Highest 48-hour city-wide AQHI episode", fontsize=15, fontweight="bold")
    axis.legend(frameon=False, ncol=2, fontsize=9)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    fig.autofmt_xdate()
    fig.tight_layout()
    save_figure(fig, figure_dir / "eda_example_episode.png")
    plt.close(fig)


def main() -> None:
    project_dir = PROJECT_DIR
    figure_dir = project_dir / "results" / "figures"
    table_dir = project_dir / "results" / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    panel = load_data(project_dir)
    order = station_order(panel)
    save_summary_tables(panel, table_dir)
    plot_january_2021_small_multiples(panel, order, figure_dir)
    plot_station_month_heatmap(panel, order, figure_dir)
    plot_hour_weekday_heatmap(panel, figure_dir)
    plot_station_correlation(panel, order, table_dir, figure_dir)
    plot_missingness(panel, order, figure_dir)
    plot_high_risk_by_station(panel, figure_dir)
    plot_aqhi_distribution(panel, figure_dir)
    plot_example_episode(panel, figure_dir)

    print("EDA figures and tables created.")


if __name__ == "__main__":
    main()

