from __future__ import annotations

import json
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
from train_models import (
    CATEGORICAL_FEATURES,
    FEATURE_SETS,
    HORIZONS,
    chronological_splits,
    load_features,
    make_gradient_boosting,
)


RANDOM_SEED = 20261216
BOOTSTRAP_REPLICATES = 10_000
BLOCK_LENGTHS = (1, 3)


def day_block_statistics(
    frame: pd.DataFrame,
    block_length: int,
) -> pd.DataFrame:
    day_stats = (
        frame.groupby("target_date", as_index=False)
        .agg(
            observations=("absolute_error_target_only", "size"),
            target_only_error_sum=("absolute_error_target_only", "sum"),
            spatial_error_sum=("absolute_error_spatial", "sum"),
        )
        .sort_values("target_date")
    )
    day_stats["block_id"] = np.arange(len(day_stats)) // block_length
    return (
        day_stats.groupby("block_id", as_index=False)
        .agg(
            observations=("observations", "sum"),
            target_only_error_sum=("target_only_error_sum", "sum"),
            spatial_error_sum=("spatial_error_sum", "sum"),
        )
        .sort_values("block_id")
    )


def bootstrap_blocks(
    blocks: pd.DataFrame,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    count = blocks["observations"].to_numpy(dtype=np.float64)
    target_sum = blocks["target_only_error_sum"].to_numpy(dtype=np.float64)
    spatial_sum = blocks["spatial_error_sum"].to_numpy(dtype=np.float64)
    block_count = len(blocks)
    absolute_reductions = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    relative_reductions = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)

    for start in range(0, BOOTSTRAP_REPLICATES, 1_000):
        end = min(start + 1_000, BOOTSTRAP_REPLICATES)
        indices = rng.integers(0, block_count, size=(end - start, block_count))
        sampled_count = count[indices].sum(axis=1)
        sampled_target = target_sum[indices].sum(axis=1)
        sampled_spatial = spatial_sum[indices].sum(axis=1)
        absolute_reductions[start:end] = (
            sampled_target - sampled_spatial
        ) / sampled_count
        relative_reductions[start:end] = (
            sampled_target - sampled_spatial
        ) / sampled_target

    return {
        "absolute_reduction": absolute_reductions,
        "relative_reduction": relative_reductions,
    }


def confidence_interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def plot_bootstrap_results(table_dir: Path, figure_dir: Path) -> None:
    results = pd.read_csv(table_dir / "hgb_spatial_gain_day_block_bootstrap.csv")
    results_three = results[results["block_length_days"] == 3].sort_values(
        "horizon_hours"
    )
    values = results_three["absolute_mae_reduction"].to_numpy()
    low = values - results_three["ci95_absolute_low"].to_numpy()
    high = results_three["ci95_absolute_high"].to_numpy() - values
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.errorbar(
        results_three["horizon_hours"],
        values,
        yerr=np.vstack([low, high]),
        fmt="o",
        capsize=5,
        linewidth=2,
        color="#0f6b78",
        ecolor="#777777",
    )
    axis.axhline(0, color="#333333", linestyle="--", linewidth=1)
    axis.set_xticks(HORIZONS)
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("MAE reduction (target only - spatial)")
    axis.set_title(
        "Spatial feature gain with 95% block-bootstrap intervals",
        fontsize=14,
        fontweight="bold",
    )
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    save_figure(fig, figure_dir / "hgb_spatial_gain_bootstrap_ci.png")
    plt.close(fig)


def main() -> None:
    table_dir = PROJECT_DIR / "results" / "tables"
    figure_dir = Path(
        os.environ.get(
            "AQHI_FIGURE_DIR",
            str(PROJECT_DIR / "results" / "figures"),
        )
    )
    panel = load_features()
    train, _, test = chronological_splits(panel)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for horizon in HORIZONS:
        target_column = f"target_{horizon}"
        train_h = train.dropna(subset=[target_column]).copy()
        test_h = test.dropna(subset=[target_column]).copy()
        predictions = {}
        for feature_set_name in ("target_only", "spatial"):
            numeric_features = FEATURE_SETS[feature_set_name]
            feature_columns = numeric_features + CATEGORICAL_FEATURES
            model = make_gradient_boosting(numeric_features)
            model.fit(train_h[feature_columns], train_h[target_column])
            predictions[feature_set_name] = model.predict(test_h[feature_columns])

        frame = pd.DataFrame(
            {
                "timestamp": test_h["timestamp"].to_numpy(),
                "station": test_h["station"].to_numpy(),
                "actual": test_h[target_column].to_numpy(),
                "target_only": predictions["target_only"],
                "spatial": predictions["spatial"],
            }
        )
        frame["target_date"] = (
            frame["timestamp"] + pd.to_timedelta(horizon, unit="h")
        ).dt.date
        frame["absolute_error_target_only"] = (
            frame["actual"] - frame["target_only"]
        ).abs()
        frame["absolute_error_spatial"] = (
            frame["actual"] - frame["spatial"]
        ).abs()

        target_mae = float(frame["absolute_error_target_only"].mean())
        spatial_mae = float(frame["absolute_error_spatial"].mean())
        absolute_reduction = target_mae - spatial_mae
        relative_reduction = absolute_reduction / target_mae

        for block_length in BLOCK_LENGTHS:
            blocks = day_block_statistics(frame, block_length)
            samples = bootstrap_blocks(blocks, rng)
            absolute_low, absolute_high = confidence_interval(
                samples["absolute_reduction"]
            )
            relative_low, relative_high = confidence_interval(
                samples["relative_reduction"]
            )
            rows.append(
                {
                    "horizon_hours": horizon,
                    "block_length_days": block_length,
                    "number_of_blocks": len(blocks),
                    "number_of_predictions": len(frame),
                    "target_only_mae": target_mae,
                    "spatial_mae": spatial_mae,
                    "absolute_mae_reduction": absolute_reduction,
                    "relative_mae_reduction": relative_reduction,
                    "ci95_absolute_low": absolute_low,
                    "ci95_absolute_high": absolute_high,
                    "ci95_relative_low": relative_low,
                    "ci95_relative_high": relative_high,
                    "bootstrap_probability_reduction_le_zero": float(
                        np.mean(samples["absolute_reduction"] <= 0)
                    ),
                }
            )
        print(
            f"{horizon}h: MAE target_only={target_mae:.6f}, "
            f"spatial={spatial_mae:.6f}, reduction={absolute_reduction:.6f}",
            flush=True,
        )

    results = pd.DataFrame(rows).sort_values(
        ["block_length_days", "horizon_hours"]
    )
    results.to_csv(
        table_dir / "hgb_spatial_gain_day_block_bootstrap.csv",
        index=False,
    )

    plot_bootstrap_results(table_dir, figure_dir)

    metadata = {
        "random_seed": RANDOM_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "block_lengths_days": list(BLOCK_LENGTHS),
        "bootstrap_unit": "consecutive target-date blocks",
    }
    (table_dir / "hgb_spatial_gain_bootstrap_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()

