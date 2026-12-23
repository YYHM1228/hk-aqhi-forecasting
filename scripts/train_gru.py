from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from plot_utils import save_figure


SEED = 42
HORIZONS = (1, 3, 6, 12, 24)
LOOKBACK = 24
BATCH_SIZE = 256
MAX_EPOCHS = 20
PATIENCE = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_SIZE = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AQHISequenceDataset(Dataset):
    def __init__(
        self,
        normalized_aqhi: np.ndarray,
        missing_mask: np.ndarray,
        calendar: np.ndarray,
        raw_aqhi: np.ndarray,
        origin_indices: np.ndarray,
    ) -> None:
        self.normalized_aqhi = normalized_aqhi.astype(np.float32)
        self.missing_mask = missing_mask.astype(np.float32)
        self.calendar = calendar.astype(np.float32)
        self.raw_aqhi = raw_aqhi.astype(np.float32)
        self.origin_indices = origin_indices.astype(np.int64)

    def __len__(self) -> int:
        return len(self.origin_indices)

    def __getitem__(self, index: int):
        origin = int(self.origin_indices[index])
        start = origin - LOOKBACK + 1
        sequence = np.concatenate(
            [
                self.normalized_aqhi[start : origin + 1],
                self.missing_mask[start : origin + 1],
                self.calendar[start : origin + 1],
            ],
            axis=1,
        )
        target_indices = np.array([origin + horizon for horizon in HORIZONS])
        targets = self.raw_aqhi[target_indices]
        target_mask = np.isfinite(targets)
        targets = np.nan_to_num(targets, nan=0.0)
        return (
            torch.from_numpy(sequence),
            torch.from_numpy(targets),
            torch.from_numpy(target_mask),
        )


class AQHIMultiHorizonGRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, station_count: int) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.10),
            nn.Linear(hidden_size, len(HORIZONS) * station_count),
        )
        self.station_count = station_count

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(inputs)
        predictions = self.head(output[:, -1, :])
        return predictions.reshape(
            predictions.shape[0],
            len(HORIZONS),
            self.station_count,
        )


def load_wide_panel() -> tuple[pd.DatetimeIndex, list[str], np.ndarray]:
    panel = pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "aqhi_hourly_long.csv.gz",
        usecols=["timestamp", "station", "aqhi"],
        parse_dates=["timestamp"],
    )
    stations = pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "stations.csv"
    )["station"].tolist()
    wide = (
        panel.pivot(index="timestamp", columns="station", values="aqhi")
        .reindex(columns=stations)
        .sort_index()
    )
    return wide.index, stations, wide.to_numpy(dtype=np.float32)


def calendar_features(index: pd.DatetimeIndex) -> np.ndarray:
    hour_angle = 2 * np.pi * index.hour.to_numpy() / 24
    weekday_angle = 2 * np.pi * index.dayofweek.to_numpy() / 7
    month_angle = 2 * np.pi * (index.month.to_numpy() - 1) / 12
    return np.column_stack(
        [
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(weekday_angle),
            np.cos(weekday_angle),
            np.sin(month_angle),
            np.cos(month_angle),
        ]
    )


def valid_origin_indices(
    timestamps: pd.DatetimeIndex,
    start: str,
    end: str,
) -> np.ndarray:
    start_position = int(timestamps.searchsorted(pd.Timestamp(start)))
    end_position = int(timestamps.searchsorted(pd.Timestamp(end), side="right") - 1)
    first_origin = max(LOOKBACK - 1, start_position)
    last_origin = min(end_position - max(HORIZONS), len(timestamps) - 1)
    if last_origin < first_origin:
        return np.array([], dtype=np.int64)
    return np.arange(first_origin, last_origin + 1, dtype=np.int64)


def make_loader(
    dataset: AQHISequenceDataset,
    shuffle: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        pin_memory=False,
    )


def masked_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    elementwise = nn.functional.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
        beta=0.5,
    )
    weights = mask.float()
    return (elementwise * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    station_mean: np.ndarray,
    station_std: np.ndarray,
    normalized_targets: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    prediction_parts = []
    target_parts = []
    mask_parts = []
    mean_tensor = torch.from_numpy(station_mean).reshape(1, 1, -1)
    std_tensor = torch.from_numpy(station_std).reshape(1, 1, -1)

    for inputs, targets, mask in loader:
        normalized_prediction = model(inputs)
        prediction = normalized_prediction * std_tensor + mean_tensor
        if normalized_targets:
            target_values = targets * std_tensor + mean_tensor
        else:
            target_values = targets
        prediction_parts.append(prediction.cpu().numpy())
        target_parts.append(target_values.cpu().numpy())
        mask_parts.append(mask.cpu().numpy())

    return (
        np.concatenate(prediction_parts, axis=0),
        np.concatenate(target_parts, axis=0),
        np.concatenate(mask_parts, axis=0).astype(bool),
    )


def regression_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    errors = prediction[mask] - target[mask]
    return {
        "observations": int(mask.sum()),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors**2))),
    }


def evaluate_horizons(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for horizon_index, horizon in enumerate(HORIZONS):
        rows.append(
            {
                "horizon_hours": horizon,
                **regression_metrics(
                    prediction[:, horizon_index, :],
                    target[:, horizon_index, :],
                    mask[:, horizon_index, :],
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_station_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    stations: list[str],
) -> pd.DataFrame:
    rows = []
    for horizon_index, horizon in enumerate(HORIZONS):
        for station_index, station in enumerate(stations):
            rows.append(
                {
                    "station": station,
                    "horizon_hours": horizon,
                    **regression_metrics(
                        prediction[:, horizon_index, station_index],
                        target[:, horizon_index, station_index],
                        mask[:, horizon_index, station_index],
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    table_dir = PROJECT_DIR / "results" / "tables"
    figure_dir = PROJECT_DIR / "results" / "figures"
    prediction_dir = PROJECT_DIR / "results" / "predictions"
    model_dir = PROJECT_DIR / "models"
    for directory in (table_dir, figure_dir, prediction_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    timestamps, stations, raw_aqhi = load_wide_panel()
    train_start = int(timestamps.searchsorted(pd.Timestamp("2021-01-01")))
    train_end = int(timestamps.searchsorted(pd.Timestamp("2023-12-31 23:00:00")))
    train_values = raw_aqhi[train_start : train_end + 1]
    station_mean = np.nanmean(train_values, axis=0).astype(np.float32)
    station_std = np.nanstd(train_values, axis=0).astype(np.float32)
    station_std = np.where(station_std < 1e-6, 1.0, station_std).astype(np.float32)

    missing_mask = ~np.isfinite(raw_aqhi)
    normalized_aqhi = (raw_aqhi - station_mean) / station_std
    normalized_aqhi[missing_mask] = 0.0
    calendar = calendar_features(timestamps)

    train_origins = valid_origin_indices(
        timestamps,
        "2021-01-01",
        "2023-12-31 23:00:00",
    )
    validation_origins = valid_origin_indices(
        timestamps,
        "2024-01-01",
        "2024-12-31 23:00:00",
    )
    test_origins = valid_origin_indices(
        timestamps,
        "2025-01-01",
        "2026-06-30 23:00:00",
    )

    train_dataset = AQHISequenceDataset(
        normalized_aqhi,
        missing_mask,
        calendar,
        raw_aqhi,
        train_origins,
    )
    validation_dataset = AQHISequenceDataset(
        normalized_aqhi,
        missing_mask,
        calendar,
        raw_aqhi,
        validation_origins,
    )
    test_dataset = AQHISequenceDataset(
        normalized_aqhi,
        missing_mask,
        calendar,
        raw_aqhi,
        test_origins,
    )
    train_loader = make_loader(train_dataset, shuffle=True)
    validation_loader = make_loader(validation_dataset, shuffle=False)
    test_loader = make_loader(test_dataset, shuffle=False)

    input_size = raw_aqhi.shape[1] * 2 + calendar.shape[1]
    model = AQHIMultiHorizonGRU(
        input_size=input_size,
        hidden_size=HIDDEN_SIZE,
        station_count=len(stations),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    mean_tensor = torch.from_numpy(station_mean).reshape(1, 1, -1)
    std_tensor = torch.from_numpy(station_std).reshape(1, 1, -1)
    history = []
    best_score = float("inf")
    epochs_without_improvement = 0
    best_state = None
    best_epoch = 0

    print(
        f"GRU samples: train={len(train_dataset)}, validation={len(validation_dataset)}, test={len(test_dataset)}",
        flush=True,
    )
    for epoch in range(1, MAX_EPOCHS + 1):
        started = time.time()
        model.train()
        training_loss = []
        for inputs, targets, mask in train_loader:
            normalized_target = (targets - mean_tensor) / std_tensor
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = masked_loss(prediction, normalized_target, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            training_loss.append(float(loss.detach()))

        validation_predictions, validation_targets, validation_mask = collect_predictions(
            model,
            validation_loader,
            station_mean,
            station_std,
            normalized_targets=False,
        )
        validation_normalized_mae = []
        for horizon_index in range(len(HORIZONS)):
            valid_mask = validation_mask[:, horizon_index, :]
            normalized_errors = (
                validation_predictions[:, horizon_index, :][valid_mask]
                - validation_targets[:, horizon_index, :][valid_mask]
            ) / np.broadcast_to(
                station_std,
                validation_predictions[:, horizon_index, :].shape,
            )[valid_mask]
            validation_normalized_mae.append(float(np.abs(normalized_errors).mean()))
        validation_score = float(np.mean(validation_normalized_mae))
        scheduler.step(validation_score)

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(training_loss)),
                "validation_normalized_mae": validation_score,
                "epoch_seconds": time.time() - started,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch {epoch:02d}: train_loss={np.mean(training_loss):.4f}, "
            f"validation_score={validation_score:.4f}, seconds={time.time() - started:.1f}",
            flush=True,
        )

        if validation_score < best_score:
            best_score = validation_score
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    model.load_state_dict(best_state)
    validation_predictions, validation_targets, validation_mask = collect_predictions(
        model,
        validation_loader,
        station_mean,
        station_std,
        normalized_targets=False,
    )
    test_predictions, test_targets, test_mask = collect_predictions(
        model,
        test_loader,
        station_mean,
        station_std,
        normalized_targets=False,
    )

    validation_metrics = evaluate_horizons(
        validation_predictions,
        validation_targets,
        validation_mask,
    )
    test_metrics = evaluate_horizons(test_predictions, test_targets, test_mask)
    station_metrics = evaluate_station_metrics(
        test_predictions,
        test_targets,
        test_mask,
        stations,
    )
    pd.DataFrame(history).to_csv(table_dir / "gru_training_history.csv", index=False)
    validation_metrics.to_csv(table_dir / "gru_validation_metrics.csv", index=False)
    test_metrics.to_csv(table_dir / "gru_test_metrics.csv", index=False)
    station_metrics.to_csv(table_dir / "gru_test_station_metrics.csv", index=False)

    prediction_frames = []
    for horizon_index, horizon in enumerate(HORIZONS):
        for station_index, station in enumerate(stations):
            valid = test_mask[:, horizon_index, station_index]
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "origin_timestamp": timestamps[test_origins[valid]],
                        "target_timestamp": timestamps[
                            test_origins[valid] + horizon
                        ],
                        "station": station,
                        "horizon_hours": horizon,
                        "actual_aqhi": test_targets[
                            valid, horizon_index, station_index
                        ],
                        "predicted_aqhi": test_predictions[
                            valid, horizon_index, station_index
                        ],
                    }
                )
            )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        prediction_dir / "gru_test_predictions.csv.gz",
        index=False,
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_size": input_size,
                "hidden_size": HIDDEN_SIZE,
                "station_count": len(stations),
                "horizons": list(HORIZONS),
                "lookback": LOOKBACK,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "best_epoch": best_epoch,
            },
            "stations": stations,
            "station_mean": station_mean,
            "station_std": station_std,
        },
        model_dir / "gru_multi_horizon_24h_lookback.pt",
    )

    hgb_metrics = pd.read_csv(table_dir / "model_test_all_metrics.csv")
    hgb_spatial = hgb_metrics[
        (hgb_metrics["model"] == "HistGradientBoosting")
        & (hgb_metrics["feature_set"] == "spatial")
    ].copy()
    comparison = pd.concat(
        [
            test_metrics.assign(model="GRU sequence", feature_set="past 24h x 18 stations"),
            hgb_spatial.assign(model="HGB", feature_set="engineered spatial features"),
        ],
        ignore_index=True,
    )
    comparison.to_csv(
        table_dir / "gru_vs_hgb_test_metrics.csv",
        index=False,
    )

    training_history = pd.DataFrame(history)
    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    axis.plot(
        training_history["epoch"],
        training_history["train_loss"],
        marker="o",
        color="#1f6f8b",
        label="Training loss",
    )
    axis.plot(
        training_history["epoch"],
        training_history["validation_normalized_mae"],
        marker="o",
        color="#d97706",
        label="Validation score",
    )
    axis.axvline(best_epoch, color="#777777", linestyle="--", linewidth=1)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Masked normalized loss / MAE")
    axis.set_title("GRU training and early stopping", fontsize=14, fontweight="bold")
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, figure_dir / "gru_training_curve.png")
    plt.close(fig)

    persistence = pd.read_csv(table_dir / "baseline_test_metrics.csv")
    persistence = persistence[persistence["baseline"] == "Persistence"]
    hgb_target = hgb_metrics[
        (hgb_metrics["model"] == "HistGradientBoosting")
        & (hgb_metrics["feature_set"] == "target_only")
    ]
    fig, axis = plt.subplots(figsize=(9, 5))
    for label, frame, color in (
        ("Persistence", persistence, "#777777"),
        ("HGB target only", hgb_target, "#1f6f8b"),
        ("HGB spatial", hgb_spatial, "#0f6b78"),
        ("GRU sequence", test_metrics, "#d97706"),
    ):
        axis.plot(
            frame["horizon_hours"],
            frame["mae"],
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )
    axis.set_xticks(HORIZONS)
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Test MAE")
    axis.set_title("GRU versus engineered-feature models", fontsize=14, fontweight="bold")
    axis.legend(frameon=False, ncol=2)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    save_figure(fig, figure_dir / "gru_vs_hgb.png")
    plt.close(fig)

    summary = {
        "samples": {
            "train": len(train_dataset),
            "validation": len(validation_dataset),
            "test": len(test_dataset),
        },
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "torch_version": torch.__version__,
    }
    (table_dir / "gru_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

