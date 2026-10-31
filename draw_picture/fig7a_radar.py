"""Explicit Fig. 7a entry point; underlying metric implementation: radar.py.

Uses configs/radar.json, steps 50-499, sample size 2048 and seed 42 by default.
The RL Validity value assumes a complete valid-sample log and batch size 128.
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
import rdkit
from draw_picture import radar
from draw_picture.paper_plot_utils import ROOT, file_record, write_manifest, save_figure, style


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/radar.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-prefix", type=Path, default=ROOT / "figures/revised/fig7a")
    args = parser.parse_args()
    config = radar.load_config(args.config)
    rng = np.random.default_rng(args.seed)
    metrics, inputs = [], []
    specs = config["radars"]
    for spec in specs:
        spec.csv = (ROOT / spec.csv).resolve()
        frame = pd.read_csv(spec.csv)
        values = radar.compute_metrics(
            frame, spec, step_col="Step", smiles_col="SMILES", scaffold_col="Scaffold",
            sample_size=int(config["sample_size"]), batch_size=int(config["batch_size"]),
            radius=2, n_bits=2048, rng=rng)
        metrics.append({"label": spec.label, **values})
        inputs.append({**file_record(spec.csv), "label": spec.label,
                       "step_range": [spec.step_start, spec.step_end]})
    prefix = args.output_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    style()
    # The metric computation and RNG order are unchanged; only legend casing is adjusted.
    for spec in specs:
        if spec.label.lower() == "random sample":
            spec.label = "Random"
    radar.plot_radar(specs, metrics, output_path=prefix.with_suffix(".png"), title=None)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.tick_params(axis="x", pad=10)
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[3].set_ha("right")
    fig.text(.025, .95, "(a)", fontsize=14, fontweight="bold")
    save_figure(fig, prefix)
    pd.DataFrame(metrics).to_csv(prefix.with_suffix(".csv"), index=False)
    write_manifest(prefix.with_suffix(".json"), {
        "figure": "Fig. 7a, archived-set radar statistics", "inputs": inputs,
        "config": file_record(args.config), "script": file_record(Path(__file__)),
        "metric_implementation": file_record(ROOT / "draw_picture/radar.py"),
        "rdkit_version": rdkit.__version__, "seed": args.seed, "sample_size": config["sample_size"],
        "assumed_batch_size": config["batch_size"], "radius": 2, "fingerprint_bits": 2048,
        "rng_order": [x["label"] for x in inputs],
        "limitations": "Validity is conditional on a complete valid-sample log and the assumed generation budget.",
    })
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f"Saved {prefix}.png / .svg / .csv / .json")


if __name__ == "__main__":
    main()
