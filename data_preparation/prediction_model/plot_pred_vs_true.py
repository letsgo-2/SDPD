#!/usr/bin/env python3
"""Scatter plots: predicted vs true for DFT targets from prediction CSV."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Energy levels: prefix -> display name
ENERGY_TARGETS = [
    ("S1", "s1"),
    ("T1", "t1"),
    ("T2", "t2"),
    ("T3", "t3"),
    ("T4", "t4"),
    ("T5", "t5"),
    ("T6", "t6"),
]

# Gap types: label column + pred column candidates (first match wins)
GAP_TARGETS = [
    ("Gap", "gap_label", ("gap_pred",)),
    ("ST Gap", "st_gap_label", ("st_gap_pred_head", "st_gap_pred", "st_gap_pred_diff")),
    ("MST Gap", "mst_gap_label", ("mst_gap_pred_head", "mst_gap_pred", "mst_gap_pred_diff")),
]

# S1 oscillator strength (dimensionless, typically 0–~2)
FOSC_TARGETS = [
    ("S1 fosc", "s1_fosc_label", ("s1_fosc_pred_head", "s1_fosc_pred")),
]

TargetTriple = tuple[str, str, str]  # display name, label col, pred col

# hc in eV·nm: wavelength(nm) = HC_EV_NM / energy(eV)
HC_EV_NM = 1240.0
WL_MAX_NM = 2000.0
GAP_TRUE_MAX_EV = 2.0
MST_TRUE_MIN_EV = -0.5
FOSC_TRUE_MAX = 3.0


def _pick_pred_column(columns: set[str], candidates: tuple[str, ...]) -> str | None:
    for col in candidates:
        if col in columns:
            return col
    return None


def discover_targets(df: pd.DataFrame) -> list[TargetTriple]:
    """Build (title, label_col, pred_col) list from whatever columns exist in CSV."""
    cols = set(df.columns)
    found: list[TargetTriple] = []

    for display, prefix in ENERGY_TARGETS:
        label_col = f"{prefix}_label"
        pred_col = f"{prefix}_pred"
        if label_col in cols and pred_col in cols:
            found.append((display, label_col, pred_col))
        elif label_col in cols or pred_col in cols:
            print(f"[skip] {display}: only one of {label_col}, {pred_col} present")

    for display, label_col, pred_candidates in GAP_TARGETS + FOSC_TARGETS:
        if label_col not in cols:
            continue
        pred_col = _pick_pred_column(cols, pred_candidates)
        if pred_col is None:
            print(f"[skip] {display}: {label_col} found but none of {pred_candidates}")
            continue
        found.append((display, label_col, pred_col))
        if len(pred_candidates) > 1:
            print(f"[info] {display}: using {label_col} vs {pred_col}")

    return found


def has_s1_columns(df: pd.DataFrame) -> bool:
    return "s1_label" in df.columns and "s1_pred" in df.columns


def ev_to_wavelength_nm(energy_ev: NDArray, hc: float = HC_EV_NM) -> NDArray:
    """Convert photon energy (eV) to wavelength (nm). Non-positive eV -> NaN."""
    out = np.full_like(energy_ev, np.nan, dtype=float)
    valid = np.isfinite(energy_ev) & (energy_ev > 0)
    out[valid] = hc / energy_ev[valid]
    return out


def _finite_pairs(y_true: NDArray, y_pred: NDArray) -> tuple[NDArray, NDArray]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true[mask], y_pred[mask]


def _is_gap_target(display_name: str) -> bool:
    return display_name == "Gap" or display_name.endswith(" Gap")


def _is_fosc_target(display_name: str) -> bool:
    return "fosc" in display_name.lower()


def prepare_plot_pairs(
    display_name: str,
    y_true: NDArray,
    y_pred: NDArray,
    gap_true_max: float = GAP_TRUE_MAX_EV,
    mst_true_min: float = MST_TRUE_MIN_EV,
    fosc_true_max: float = FOSC_TRUE_MAX,
) -> tuple[NDArray, NDArray]:
    """Finite pairs + target-specific filters."""
    y_true, y_pred = _finite_pairs(y_true, y_pred)
    n = len(y_true)
    if display_name == "T1":
        mask = (y_true >= 0) & (y_pred >= 0)
        y_true, y_pred = y_true[mask], y_pred[mask]
        dropped = n - len(y_true)
        if dropped:
            print(f"[info] T1: dropped {dropped} rows (T1 < 0 eV)")
    elif _is_gap_target(display_name):
        mask = (y_true <= gap_true_max) & (y_pred >= 0)
        if display_name == "MST Gap":
            mask &= y_true >= mst_true_min
        y_true, y_pred = y_true[mask], y_pred[mask]
        dropped = n - len(y_true)
        if dropped:
            msg = f"(true > {gap_true_max} eV or pred < 0 eV)"
            if display_name == "MST Gap":
                msg = f"(true > {gap_true_max} eV, true < {mst_true_min} eV, or pred < 0 eV)"
            print(f"[info] {display_name}: dropped {dropped} rows {msg}")
    elif _is_fosc_target(display_name):
        mask = (y_true >= 0) & (y_pred >= 0) & (y_true <= fosc_true_max) & (y_pred <= fosc_true_max)
        y_true, y_pred = y_true[mask], y_pred[mask]
        dropped = n - len(y_true)
        if dropped:
            print(
                f"[info] {display_name}: dropped {dropped} rows "
                f"(negative fosc or > {fosc_true_max})"
            )
    return y_true, y_pred


def _filter_wavelength_nm(
    wl_true: NDArray,
    wl_pred: NDArray,
    wl_max: float,
) -> tuple[NDArray, NDArray]:
    """Keep points with both true and pred wavelength in (0, wl_max]."""
    mask = (wl_true > 0) & (wl_pred > 0) & (wl_true <= wl_max) & (wl_pred <= wl_max)
    return wl_true[mask], wl_pred[mask]


def _axis_limits(
    y_true: NDArray,
    y_pred: NDArray,
    margin: float = 0.05,
    axis_max: float | None = None,
) -> tuple[float, float]:
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = (hi - lo) * margin if hi > lo else 0.1
    lo = lo - pad
    hi = hi + pad
    if axis_max is not None:
        hi = min(hi, axis_max)
        lo = max(lo, 0.0)
    return lo, hi


def plot_one(
    y_true: NDArray,
    y_pred: NDArray,
    title: str,
    ax: plt.Axes | None = None,
    xlabel: str = "True",
    ylabel: str = "Predicted",
    axis_max: float | None = None,
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    if len(y_true) == 0:
        ax.set_title(f"{title} (no valid points)")
        return ax

    lo, hi = _axis_limits(y_true, y_pred, axis_max=axis_max)
    x_line = np.linspace(lo, hi, 100)

    ax.plot(x_line, x_line, "k--", lw=1.2, label="y = x")

    coef = np.polyfit(y_true, y_pred, 1)
    y_fit = np.polyval(coef, x_line)
    ax.plot(x_line, y_fit, "r-", lw=1.5, label=f"fit: y={coef[0]:.3f}x+{coef[1]:.3f}")

    ax.scatter(y_true, y_pred, s=18, alpha=0.65, edgecolors="none")

    mae = float(np.mean(np.abs(y_pred - y_true)))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    denom = np.sum((y_true - y_true.mean()) ** 2)
    r2 = float(1 - np.sum((y_pred - y_true) ** 2) / denom) if denom > 0 else float("nan")
    ax.set_title(f"{title}\nMAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def _safe_filename(name: str) -> str:
    return name.lower().replace(" ", "_")


def _subplot_grid(n: int) -> tuple[int, int]:
    if n <= 0:
        return 1, 1
    ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)
    return nrows, ncols


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot predicted vs true scatter plots.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).resolve().parent / "test_dft_prediction.csv",
        help="Input CSV with *_label and *_pred columns",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "plots_pred_vs_true",
        help="Directory to save figures",
    )
    parser.add_argument(
        "--hc",
        type=float,
        default=HC_EV_NM,
        help="hc constant (eV·nm) for S1 eV -> wavelength: lambda_nm = hc / E_eV",
    )
    parser.add_argument(
        "--wl-max",
        type=float,
        default=WL_MAX_NM,
        help="S1 wavelength plot: keep only lambda <= this (nm) and cap axis",
    )
    parser.add_argument(
        "--gap-true-max",
        type=float,
        default=GAP_TRUE_MAX_EV,
        help="Gap plots: drop rows with true gap > this (eV)",
    )
    parser.add_argument(
        "--mst-true-min",
        type=float,
        default=MST_TRUE_MIN_EV,
        help="MST Gap plot: drop rows with true MST gap < this (eV)",
    )
    parser.add_argument(
        "--fosc-max",
        type=float,
        default=FOSC_TRUE_MAX,
        help="S1 fosc plot: drop rows with true/pred fosc < 0 or > this",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    targets = discover_targets(df)
    if not targets:
        raise SystemExit(f"No plottable label/pred pairs found in {args.csv}")

    print(f"Detected {len(targets)} target(s): " + ", ".join(t[0] for t in targets))

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, col_true, col_pred in targets:
        y_true = df[col_true].to_numpy(dtype=float)
        y_pred = df[col_pred].to_numpy(dtype=float)
        y_true, y_pred = prepare_plot_pairs(
            name, y_true, y_pred,
            gap_true_max=args.gap_true_max,
            mst_true_min=args.mst_true_min,
            fosc_true_max=args.fosc_max,
        )

        fig, ax = plt.subplots(figsize=(5, 5))
        xlabel = "True fosc" if _is_fosc_target(name) else "True"
        ylabel = "Predicted fosc" if _is_fosc_target(name) else "Predicted"
        plot_one(y_true, y_pred, name, ax=ax, xlabel=xlabel, ylabel=ylabel)
        fig.tight_layout()
        path = out_dir / f"{_safe_filename(name)}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"saved {path}")

    if has_s1_columns(df):
        s1_true_ev = df["s1_label"].to_numpy(dtype=float)
        s1_pred_ev = df["s1_pred"].to_numpy(dtype=float)
        wl_true = ev_to_wavelength_nm(s1_true_ev, hc=args.hc)
        wl_pred = ev_to_wavelength_nm(s1_pred_ev, hc=args.hc)
        n_before = len(s1_true_ev)
        wl_true, wl_pred = _finite_pairs(wl_true, wl_pred)
        n_finite = len(wl_true)
        wl_true, wl_pred = _filter_wavelength_nm(wl_true, wl_pred, wl_max=args.wl_max)
        n_after = len(wl_true)
        if n_finite < n_before:
            print(f"[info] S1 wavelength: dropped {n_before - n_finite} rows (non-positive or invalid eV)")
        if n_after < n_finite:
            print(f"[info] S1 wavelength: dropped {n_finite - n_after} rows (λ > {args.wl_max} nm)")

        fig, ax = plt.subplots(figsize=(5, 5))
        plot_one(
            wl_true,
            wl_pred,
            f"S1 wavelength (λ = {args.hc:.0f}/E, λ ≤ {args.wl_max:.0f} nm)",
            ax=ax,
            xlabel="True wavelength (nm)",
            ylabel="Predicted wavelength (nm)",
            axis_max=args.wl_max,
        )
        fig.tight_layout()
        wl_path = out_dir / "s1_wavelength.png"
        fig.savefig(wl_path, dpi=150)
        plt.close(fig)
        print(f"saved {wl_path}")
    else:
        print("[skip] S1 wavelength: s1_label / s1_pred not in CSV")

    n = len(targets)
    nrows, ncols = _subplot_grid(n)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.5 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (name, col_true, col_pred) in zip(axes_flat, targets):
        y_true, y_pred = prepare_plot_pairs(
            name,
            df[col_true].to_numpy(dtype=float),
            df[col_pred].to_numpy(dtype=float),
            gap_true_max=args.gap_true_max,
            mst_true_min=args.mst_true_min,
            fosc_true_max=args.fosc_max,
        )
        xlabel = "True fosc" if _is_fosc_target(name) else "True"
        ylabel = "Predicted fosc" if _is_fosc_target(name) else "Predicted"
        plot_one(y_true, y_pred, name, ax=ax, xlabel=xlabel, ylabel=ylabel)
    for ax in axes_flat[len(targets) :]:
        ax.axis("off")
    fig.suptitle(f"Predicted vs True — {args.csv.name}", fontsize=14, y=1.01)
    fig.tight_layout()
    combined = out_dir / "all_targets.png"
    fig.savefig(combined, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {combined}")


if __name__ == "__main__":
    main()
