from __future__ import annotations

import argparse
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = "https://www.aqhi.gov.hk/epd/ddata/html/history"


def iter_months(start: str, end: str):
    start_year, start_month = map(int, start.split("-"))
    end_year, end_month = map(int, end.split("-"))
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        yield year, month
        month += 1
        if month == 13:
            year += 1
            month = 1


def download_file(url: str, destination: Path, retries: int = 3) -> None:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(1, retries + 1):
        try:
            with urlopen(request, timeout=45) as response:
                destination.write_bytes(response.read())
            return
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to download {url}") from exc
            time.sleep(attempt)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-01")
    parser.add_argument("--end", default="2026-06")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
    )
    parser.add_argument("--delay", type=float, default=0.1)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0

    for year, month in iter_months(args.start, args.end):
        filename = f"{year}{month:02d}_Eng.csv"
        destination = args.output_dir / filename
        if destination.exists() and destination.stat().st_size > 0:
            skipped += 1
            continue

        url = f"{BASE_URL}/{year}/{filename}"
        print(f"Downloading {url}")
        download_file(url, destination)
        downloaded += 1
        time.sleep(args.delay)

    print(f"Downloaded: {downloaded}; skipped existing: {skipped}")


if __name__ == "__main__":
    main()

