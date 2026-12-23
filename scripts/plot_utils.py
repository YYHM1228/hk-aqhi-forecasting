from __future__ import annotations

import os
from pathlib import Path

from matplotlib.figure import Figure


def save_figure(fig: Figure, path: Path, dpi: int = 220) -> Path:
    format_name = os.environ.get("AQHI_FIGURE_FORMAT", "png").lower()
    target = Path(path).with_suffix(f".{format_name}")
    if format_name == "svg":
        fig.savefig(
            target,
            format="svg",
            bbox_inches="tight",
            metadata={"Creator": "Matplotlib", "Date": None},
        )
    else:
        fig.savefig(target, dpi=dpi)
    return target

