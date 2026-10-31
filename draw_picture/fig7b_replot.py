"""Fig. 7b: cumulative top-200 stored scores, with no display transformations.

Default: steps 50-499, as in configs/total_score_trend.json. For accumulation
from the first archived step use --start-step 0 and a different --output-prefix.
Writes PNG, editable SVG, all plotted values and a source/settings manifest.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from draw_picture.paper_plot_utils import ROOT, COLORS, style, file_record, save_figure, write_manifest


def read_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.rename(columns={key: value for key, value in {"step": "Step", "smiles": "SMILES"}.items()
                                  if key in frame and value not in frame})
    for column in ("Step", "SMILES", "total_score"):
        if column not in frame:
            raise ValueError(f"{path}: missing {column}")
    for column in ("Step", "total_score"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"{path}: non-finite {column}")
    if not frame.Step.eq(np.floor(frame.Step)).all():
        raise ValueError(f"{path}: non-integer steps")
    if not frame.total_score.between(0, 1).all():
        raise ValueError(f"{path}: total_score outside [0, 1]; revise the figure scale explicitly")
    return frame


def cumulative_top(frame: pd.DataFrame, start: int, end: int, top_n: int) -> pd.DataFrame:
    if top_n <= 0 or start > end:
        raise ValueError("Require top_n > 0 and start <= end")
    if start < frame.Step.min() or end > frame.Step.max():
        raise ValueError("Requested window extends beyond the archived step range")
    selected = frame[frame.Step.between(start, end)].copy()
    valid = selected.SMILES.notna() & selected.SMILES.astype(str).str.strip().ne("") & (
        selected.SMILES.astype(str).str.strip().str.upper() != "INVALID")
    selected = selected[valid]
    groups = {int(step): rows for step, rows in selected.groupby("Step")}
    best, result = {}, []
    for step in range(start, end + 1):
        rows = groups.get(step)
        if rows is not None:
            for smiles, score in zip(rows.SMILES, rows.total_score):
                best[smiles] = max(best.get(smiles, -np.inf), float(score))
        value = np.nan
        if len(best) >= top_n:
            values = np.fromiter(best.values(), dtype=float)
            value = float(np.partition(values, len(values) - top_n)[-top_n:].mean())
        result.append({"Step": step, "top_n_mean": value, "unique_seen": len(best)})
    return pd.DataFrame(result).set_index("Step")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-csv", type=Path, default=ROOT / "rl_runs/pic16_est_trend/diversity_memory_1.csv")
    parser.add_argument("--random-csv", type=Path, default=ROOT / "rl_runs/pic16_est_trend/random_sampling_results.csv")
    parser.add_argument("--start-step", type=int, default=50)
    parser.add_argument("--end-step", type=int, default=499)
    parser.add_argument("--top-n", type=int, default=200)
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "figures/revised/fig7b")
    args = parser.parse_args()
    prefix = args.output_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    style()
    fig, ax = plt.subplots(figsize=(5.8, 4.25))
    tables, inputs, endpoints = [], [], {}
    for label, path in [("RL", args.rl_csv), ("Random", args.random_csv)]:
        frame = read_data(path)
        result = cumulative_top(frame, args.start_step, args.end_step, args.top_n)
        key = label.lower()
        tables.append(result.rename(columns={"top_n_mean": key, "unique_seen": key + "_unique_seen"}))
        inputs.append({"label": label, **file_record(path), "rows": len(frame)})
        endpoints[label] = float(result.top_n_mean.iloc[-1]) if result.top_n_mean.notna().any() else None
        ax.plot(result.index, result.top_n_mean, color=COLORS[label], linewidth=2.2, label=label)
    ax.set(xlabel="Step", ylabel=f"Mean of top-{args.top_n} total score", ylim=(0, 1.02),
           xlim=(args.start_step, args.end_step + 1))
    ax.text(-.15, 1.04, "(b)", transform=ax.transAxes, fontsize=13, fontweight="bold")
    ax.grid(axis="both", color="#dfe3e8", linewidth=.65, alpha=.75)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, prefix)
    pd.concat(tables, axis=1).to_csv(prefix.with_suffix(".csv"))
    write_manifest(prefix.with_suffix(".json"), {
        "figure": "Fig. 7b, reanalysis of archived generation records",
        "inputs": inputs, "script": file_record(Path(__file__)),
        "helper": file_record(Path(__file__).with_name("paper_plot_utils.py")),
        "settings": {"step_start_inclusive": args.start_step, "step_end_inclusive": args.end_step,
                     "top_n": args.top_n, "deduplication": "exact stored SMILES string; maximum score per string",
                     "invalid_rows": "drop missing, blank, INVALID SMILES",
                     "fewer_than_top_n": "NaN", "display_scale": 1, "display_offset": 0,
                     "smoothing": False},
        "endpoints": endpoints,
        "limitations": "Single archived trajectory per method; no uncertainty band. Historical checkpoint linkage unverified.",
    })
    print(f"Saved {prefix}.png / .svg / .csv / .json; endpoints: {endpoints}")


if __name__ == "__main__":
    main()
