"""Shared export utilities for the explicitly named manuscript plotting scripts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"RL": "#58b6e9", "Random": "#8074c8", "train": "#448ca6",
          "valid": "#d79553", "test": "#8074c8"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 11, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .8, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "svg.fonttype": "none", "savefig.facecolor": "white",
    })


def file_record(path: Path) -> dict:
    path = path.resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def save_figure(fig: plt.Figure, prefix: Path) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(prefix.with_suffix("." + extension), dpi=400, bbox_inches="tight")
    plt.close(fig)


def write_manifest(path: Path, payload: dict) -> None:
    payload = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        **payload,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
