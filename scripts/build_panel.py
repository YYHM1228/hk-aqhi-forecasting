from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


ROADSIDE_STATIONS = {"Causeway Bay", "Central", "Mong Kok"}


def find_header_line(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig") as stream:
        for index, line in enumerate(stream):
            if line.lstrip().startswith("Date,Hour,"):
                return index
    raise ValueError(f"Could not find the Date,Hour header in {path}")


def read_month(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        skiprows=find_header_line(path),
        dtype=str,
        encoding="utf-8-sig",
    )
    frame = frame.rename(columns={frame.columns[0]: "Date"})
    frame["Date"] = frame["Date"].ffill()
    return frame


def parse_value(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    raw = series.fillna("").astype(str).str.strip()
    substituted = raw.str.contains(r"\*", regex=True)
    is_10_plus = raw.str.startswith("10+")
    numeric_text = raw.str.replace("*", "", regex=False)
    numeric_text = numeric_text.replace({"10+": "10"})
    numeric_text = numeric_text.mask(numeric_text.eq(""))
    values = pd.to_numeric(numeric_text, errors="coerce")
    return values, substituted, is_10_plus


def build_long_panel(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(raw_dir.glob("*_Eng.csv"))
    if not files:
        raise FileNotFoundError(f"No monthly *_Eng.csv files found in {raw_dir}")

    rows: list[pd.DataFrame] = []
    station_names: list[str] | None = None

    for path in files:
        frame = read_month(path)
        current_stations = list(frame.columns[2:])
        if station_names is None:
            station_names = current_stations
        elif current_stations != station_names:
            raise ValueError(f"Station columns changed in {path.name}")

        hour_number = pd.to_numeric(frame["Hour"], errors="coerce")
        frame = frame[hour_number.between(1, 24)].copy()
        hour_number = hour_number.loc[frame.index]
        frame["timestamp"] = pd.to_datetime(
            frame["Date"], errors="coerce"
        ) + pd.to_timedelta(hour_number - 1, unit="h")
        if frame["timestamp"].isna().any():
            raise ValueError(f"Found invalid timestamps in {path.name}")

        value_frames = []
        for station in station_names:
            values, substituted, is_10_plus = parse_value(frame[station])
            value_frames.append(
                pd.DataFrame(
                    {
                        "timestamp": frame["timestamp"],
                        "station": station,
                        "aqhi": values,
                        "substituted": substituted,
                        "is_10_plus": is_10_plus,
                        "source_file": path.name,
                    }
                )
            )
        rows.append(pd.concat(value_frames, ignore_index=True))

    panel = pd.concat(rows, ignore_index=True)
    panel = panel.sort_values(["station", "timestamp"]).reset_index(drop=True)

    full_timestamps = pd.date_range(
        panel["timestamp"].min().floor("h"),
        panel["timestamp"].max().ceil("h"),
        freq="h",
    )
    complete_station_frames = []
    for station, station_rows in panel.groupby("station", sort=True):
        station_rows = (
            station_rows.set_index("timestamp")
            .reindex(full_timestamps)
            .rename_axis("timestamp")
        )
        station_rows["station"] = station
        station_rows["substituted"] = (
            station_rows["substituted"].fillna(False).astype(bool)
        )
        station_rows["is_10_plus"] = (
            station_rows["is_10_plus"].fillna(False).astype(bool)
        )
        complete_station_frames.append(station_rows.reset_index())

    panel = pd.concat(complete_station_frames, ignore_index=True)
    panel = panel.sort_values(["station", "timestamp"]).reset_index(drop=True)
    panel["station_type"] = panel["station"].map(
        lambda station: "roadside" if station in ROADSIDE_STATIONS else "general"
    )
    panel["year"] = panel["timestamp"].dt.year
    panel["month"] = panel["timestamp"].dt.month
    panel["day"] = panel["timestamp"].dt.day
    panel["hour"] = panel["timestamp"].dt.hour
    panel["dayofweek"] = panel["timestamp"].dt.dayofweek

    duplicates = panel.duplicated(["station", "timestamp"]).sum()
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate station-timestamp rows")
    rows_per_station = panel.groupby("station").size().unique()
    if len(rows_per_station) != 1 or rows_per_station[0] != len(full_timestamps):
        raise ValueError("Station panels do not share one complete hourly time index")

    return panel, station_names or []


def split_panel(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train = panel[panel["timestamp"].between("2021-01-01", "2023-12-31 23:59:59")]
    validation = panel[panel["timestamp"].between("2024-01-01", "2024-12-31 23:59:59")]
    test = panel[panel["timestamp"].between("2025-01-01", "2026-06-30 23:59:59")]
    return {"train": train, "validation": validation, "test": test}


def coverage_table(panel: pd.DataFrame) -> pd.DataFrame:
    counts = panel.groupby("station", as_index=False).agg(
        observed=("aqhi", "count"),
        total=("aqhi", "size"),
        substituted=("substituted", "sum"),
        ten_plus=("is_10_plus", "sum"),
        first_timestamp=("timestamp", "min"),
        last_timestamp=("timestamp", "max"),
    )
    counts["observed_fraction"] = counts["observed"] / counts["total"]
    return counts.sort_values("observed_fraction", ascending=False)


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=project_dir / "data" / "raw")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "data" / "processed",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel, stations = build_long_panel(args.raw_dir)
    splits = split_panel(panel)

    panel.to_csv(args.output_dir / "aqhi_hourly_long.csv.gz", index=False)
    for name, split in splits.items():
        split.to_csv(args.output_dir / f"{name}.csv.gz", index=False)

    pd.DataFrame(
        {
            "station": stations,
            "station_type": [
                "roadside" if station in ROADSIDE_STATIONS else "general"
                for station in stations
            ],
        }
    ).to_csv(args.output_dir / "stations.csv", index=False)

    coverage_table(panel).to_csv(args.output_dir / "station_coverage.csv", index=False)

    summary = {
        "rows": int(len(panel)),
        "stations": len(stations),
        "start": str(panel["timestamp"].min()),
        "end": str(panel["timestamp"].max()),
        "hours_per_station": int(panel.groupby("station").size().iloc[0]),
        "source_gap_rows": int(panel["source_file"].isna().sum()),
        "missing_aqhi": int(panel["aqhi"].isna().sum()),
        "missing_fraction": float(panel["aqhi"].isna().mean()),
        "substituted_cells": int(panel["substituted"].sum()),
        "ten_plus_cells": int(panel["is_10_plus"].sum()),
        "split_rows": {name: int(len(split)) for name, split in splits.items()},
        "split_ranges": {
            name: [
                str(split["timestamp"].min()),
                str(split["timestamp"].max()),
            ]
            for name, split in splits.items()
        },
    }
    (args.output_dir / "data_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

