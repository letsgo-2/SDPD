"""Draw Supplementary Figure S2 from the archived test-set predictions."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parent
PROPERTIES = ("S1", "T1", "ST_gap")


def load_predictions(path: Path) -> np.ndarray:
    columns = [
        f"{property_name}_{value}"
        for property_name in PROPERTIES
        for value in ("true", "pred")
    ]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
        values = np.array([[float(row[column]) for column in columns] for row in reader])
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("The test set must contain at least two finite prediction rows.")
    return values


def draw_panel(ax, reference: np.ndarray, prediction: np.ndarray, name: str) -> None:
    residuals = prediction - reference
    mae = np.abs(residuals).mean()
    rmse = np.sqrt(np.mean(residuals**2))
    centered = reference - reference.mean()
    total = np.sum(centered**2)
    r2 = 1 - np.sum(residuals**2) / total if total else float("nan")

    lower = min(reference.min(), prediction.min())
    upper = max(reference.max(), prediction.max())
    margin = 0.04 * (upper - lower) or 0.05
    limits = (lower - margin, upper + margin)

    ax.set_axisbelow(True)
    ax.grid(alpha=0.3)
    ax.scatter(reference, prediction, s=6.5, color="#2c79a1", alpha=0.58, linewidths=0)
    ax.plot(limits, limits, "--", color="#333333", linewidth=0.9)
    ax.set(
        xlim=limits,
        ylim=limits,
        xlabel=f"True {name} (eV)",
        ylabel=f"Predicted {name} (eV)",
    )
    ax.text(
        0.04,
        0.96,
        f"MAE={mae:.4f} eV\nRMSE={rmse:.4f} eV\n$R^2$={r2:.4f}",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc"},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=RESULTS_DIR / "figureS2.png",
        help="Output PNG path (default: figureS2.png next to this script).",
    )
    args = parser.parse_args()
    values = load_predictions(RESULTS_DIR / "test_predictions.csv")

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5}):
        figure, axes = plt.subplots(1, 3, figsize=(11.16, 998 / 300))
        figure.subplots_adjust(left=0.033, right=0.99, bottom=0.118, top=0.945, wspace=0.17)
        for index, (ax, name) in enumerate(zip(axes, PROPERTIES)):
            draw_panel(ax, values[:, 2 * index], values[:, 2 * index + 1], name)
            figure.text(0.006 + index / 3, 0.98, f"({chr(97 + index)})", va="top", weight="bold")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=300, facecolor="white")
        plt.close(figure)
    print(f"Saved {args.output} from {len(values)} test-set predictions.")


if __name__ == "__main__":
    main()
