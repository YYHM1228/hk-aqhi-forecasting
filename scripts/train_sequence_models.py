from __future__ import annotations

import json
import os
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

from plot_utils import save_figure
from train_gru import (
    BATCH_SIZE,
    HIDDEN_SIZE,
    HORIZONS,
    LEARNING_RATE,
    LOOKBACK,
    MAX_EPOCHS,
    PATIENCE,
    SEED,
    WEIGHT_DECAY,
    AQHISequenceDataset,
    calendar_features,
    collect_predictions,
    evaluate_horizons,
    evaluate_station_metrics,
    load_wide_panel,
    make_loader,
    masked_loss,
    set_seed,
    valid_origin_indices,
)


class AQHILSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, station_count: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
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
        output, _ = self.lstm(inputs)
        predictions = self.head(output[:, -1, :])
        return predictions.reshape(
            predictions.shape[0],
            len(HORIZONS),
            self.station_count,
        )


class CausalConv1d(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.convolution = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        padded = nn.functional.pad(inputs, (self.padding, 0))
        return self.convolution(padded)


class TemporalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout(0.10)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        output = nn.functional.relu(self.conv1(inputs))
        output = self.dropout(nn.functional.relu(self.conv2(output)))
        return nn.functional.relu(output + residual)


class AQHITCN(nn.Module):
    def __init__(self, input_size: int, channels: int, station_count: int) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_size, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            TemporalResidualBlock(channels, dilation=1),
            TemporalResidualBlock(channels, dilation=2),
            TemporalResidualBlock(channels, dilation=4),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Dropout(0.10),
            nn.Linear(channels, len(HORIZONS) * station_count),
        )
        self.station_count = station_count

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        channels_first = inputs.transpose(1, 2)
        hidden = self.input_projection(channels_first)
        hidden = self.blocks(hidden)
        predictions = self.head(hidden[:, :, -1])
        return predictions.reshape(
            predictions.shape[0],
            len(HORIZONS),
            self.station_count,
        )


def train_one_sequence_model(
    model_name: str,
    model: nn.Module,
    train_dataset: AQHISequenceDataset,
    validation_dataset: AQHISequenceDataset,
    test_dataset: AQHISequenceDataset,
    timestamps: pd.DatetimeIndex,
    stations: list[str],
    station_mean: np.ndarray,
    station_std: np.ndarray,
    train_origins: np.ndarray,
    test_origins: np.ndarray,
    table_dir: Path,
    figure_dir: Path,
    prediction_dir: Path,
    model_dir: Path,
) -> pd.DataFrame:
    set_seed(SEED)
    train_loader = make_loader(train_dataset, shuffle=True)
    validation_loader = make_loader(validation_dataset, shuffle=False)
    test_loader = make_loader(test_dataset, shuffle=False)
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
    best_score = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state = None
    history = []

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
            f"{model_name} epoch {epoch:02d}: train_loss={np.mean(training_loss):.4f}, "
            f"validation_score={validation_score:.4f}",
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

    prefix = model_name.lower()
    pd.DataFrame(history).to_csv(
        table_dir / f"{prefix}_training_history.csv",
        index=False,
    )
    validation_metrics.to_csv(
        table_dir / f"{prefix}_validation_metrics.csv",
        index=False,
    )
    test_metrics.to_csv(
        table_dir / f"{prefix}_test_metrics.csv",
        index=False,
    )
    station_metrics.to_csv(
        table_dir / f"{prefix}_test_station_metrics.csv",
        index=False,
    )

    prediction_frames = []
    for horizon_index, horizon in enumerate(HORIZONS):
        for station_index, station in enumerate(stations):
            valid = test_mask[:, horizon_index, station_index]
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "origin_timestamp": timestamps[test_origins[valid]],
                        "target_timestamp": timestamps[test_origins[valid] + horizon],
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
        prediction_dir / f"{prefix}_test_predictions.csv.gz",
        index=False,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "best_epoch": best_epoch,
            "best_validation_score": best_score,
            "stations": stations,
            "station_mean": station_mean,
            "station_std": station_std,
        },
        model_dir / f"{prefix}_multi_horizon_24h_lookback.pt",
    )

    fig, axis = plt.subplots(figsize=(8.5, 4.5))
    history_frame = pd.DataFrame(history)
    axis.plot(
        history_frame["epoch"],
        history_frame["train_loss"],
        marker="o",
        color="#1f6f8b",
        label="Training loss",
    )
    axis.plot(
        history_frame["epoch"],
        history_frame["validation_normalized_mae"],
        marker="o",
        color="#d97706",
        label="Validation score",
    )
    axis.axvline(best_epoch, color="#777777", linestyle="--", linewidth=1)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Masked normalized loss / MAE")
    axis.set_title(f"{model_name} training and early stopping", fontsize=14, fontweight="bold")
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, figure_dir / f"{prefix}_training_curve.png")
    plt.close(fig)
    return test_metrics.assign(model=model_name, best_epoch=best_epoch)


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
    train_origins = valid_origin_indices(timestamps, "2021-01-01", "2023-12-31 23:00:00")
    validation_origins = valid_origin_indices(timestamps, "2024-01-01", "2024-12-31 23:00:00")
    test_origins = valid_origin_indices(timestamps, "2025-01-01", "2026-06-30 23:00:00")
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
    input_size = raw_aqhi.shape[1] * 2 + calendar.shape[1]

    common_args = dict(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        timestamps=timestamps,
        stations=stations,
        station_mean=station_mean,
        station_std=station_std,
        train_origins=train_origins,
        test_origins=test_origins,
        table_dir=table_dir,
        figure_dir=figure_dir,
        prediction_dir=prediction_dir,
        model_dir=model_dir,
    )

    lstm_results = train_one_sequence_model(
        model_name="LSTM",
        model=AQHILSTM(input_size, HIDDEN_SIZE, len(stations)),
        **common_args,
    )
    tcn_results = train_one_sequence_model(
        model_name="TCN",
        model=AQHITCN(input_size, HIDDEN_SIZE, len(stations)),
        **common_args,
    )

    comparison = pd.concat(
        [
            lstm_results,
            tcn_results,
            pd.read_csv(table_dir / "gru_test_metrics.csv").assign(
                model="GRU",
                best_epoch=10,
            ),
        ],
        ignore_index=True,
    )
    comparison.to_csv(
        table_dir / "sequence_models_test_comparison.csv",
        index=False,
    )

    fig, axis = plt.subplots(figsize=(9, 5))
    for model_name, color in (
        ("GRU", "#d97706"),
        ("LSTM", "#1f6f8b"),
        ("TCN", "#0f6b78"),
    ):
        subset = comparison[comparison["model"] == model_name].sort_values(
            "horizon_hours"
        )
        axis.plot(
            subset["horizon_hours"],
            subset["mae"],
            marker="o",
            linewidth=2,
            color=color,
            label=model_name,
        )
    axis.set_xticks(HORIZONS)
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Test MAE")
    axis.set_title("GRU, LSTM, and TCN comparison", fontsize=14, fontweight="bold")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    fig.tight_layout()
    save_figure(fig, figure_dir / "sequence_models_comparison.png")
    plt.close(fig)

    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

