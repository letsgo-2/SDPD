#!/usr/bin/env python3
"""Merge gaosidft TD-DFT outputs into dft.csv.

Inputs:
  - smiles_DAD.csv (Index, SMILES, ...)
  - out/*.csv (mol_<index>_*.csv with state energies)

Output:
  - dft.csv with Index, SMILES, ST Gap, S1, S1_fosc, T1–T6, MST Gap
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

MOL_INDEX_RE = re.compile(r"mol_(\d+)", re.IGNORECASE)
TRIPLET_STATES = [f"T{i}" for i in range(1, 7)]
OUTPUT_COLUMNS = [
    "Index",
    "SMILES",
    "ST Gap",
    "S1",
    "S1_fosc",
    *TRIPLET_STATES,
    "MST Gap",
]


def load_smiles_map(smiles_csv: Path) -> dict[int, str]:
    with smiles_csv.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "Index" not in reader.fieldnames:
            raise KeyError(f"{smiles_csv} 必须包含 'Index' 列")
        smiles_col = "SMILES" if "SMILES" in reader.fieldnames else "smiles"
        if smiles_col not in reader.fieldnames:
            raise KeyError(f"{smiles_csv} 必须包含 'SMILES' 或 'smiles' 列")
        return {int(row["Index"]): row[smiles_col] for row in reader}


def parse_state_table(csv_path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Parse TD-DFT state CSV: energies (eV) and oscillator strengths (fosc) per state."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "state" not in reader.fieldnames or "E(eV)" not in reader.fieldnames:
            raise ValueError(f"{csv_path} 必须包含 'state' 与 'E(eV)' 列")
        if "fosc" not in reader.fieldnames:
            raise ValueError(f"{csv_path} 必须包含 'fosc' 列（振子强度）")
        energies: dict[str, float] = {}
        fosc: dict[str, float] = {}
        for row in reader:
            state = row["state"].strip()
            energies[state] = float(row["E(eV)"])
            fosc[state] = float(row["fosc"])
        return energies, fosc


def extract_mol_index(filename: str) -> int | None:
    match = MOL_INDEX_RE.search(filename)
    return int(match.group(1)) if match else None


def row_from_out_file(
    csv_path: Path,
    smiles_map: dict[int, str],
) -> dict[str, float | int | str] | None:
    mol_index = extract_mol_index(csv_path.name)
    if mol_index is None or mol_index not in smiles_map:
        return None

    energies, fosc_map = parse_state_table(csv_path)
    if "S1" not in energies or "S1" not in fosc_map:
        return None

    s1 = energies["S1"]
    s1_fosc = fosc_map["S1"]
    triplets: dict[str, float] = {}
    for state in TRIPLET_STATES:
        if state not in energies:
            return None
        triplets[state] = energies[state]

    t1 = triplets["T1"]
    st_gap = s1 - t1
    mst_gap = min(s1 - triplets[state] for state in TRIPLET_STATES)

    def rnd_energy(x: float) -> float:
        return round(x, 4)

    def rnd_fosc(x: float) -> float:
        return round(x, 6)

    return {
        "Index": mol_index,
        "SMILES": smiles_map[mol_index],
        "ST Gap": rnd_energy(st_gap),
        "S1": rnd_energy(s1),
        "S1_fosc": rnd_fosc(s1_fosc),
        **{k: rnd_energy(v) for k, v in triplets.items()},
        "MST Gap": rnd_energy(mst_gap),
    }


def build_dft_csv(smiles_csv: Path, out_dir: Path, output_csv: Path) -> list[dict[str, float | int | str]]:
    smiles_map = load_smiles_map(smiles_csv)
    rows: list[dict[str, float | int | str]] = []
    skipped_no_index = 0
    skipped_incomplete = 0

    for csv_path in sorted(out_dir.glob("*.csv")):
        mol_index = extract_mol_index(csv_path.name)
        if mol_index is None or mol_index not in smiles_map:
            skipped_no_index += 1
            continue
        row = row_from_out_file(csv_path, smiles_map)
        if row is None:
            skipped_incomplete += 1
            continue
        rows.append(row)

    if not rows:
        raise RuntimeError("未从 out 目录解析到任何有效记录")

    rows.sort(key=lambda r: int(r["Index"]))

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row[col] for col in OUTPUT_COLUMNS})

    print(f"已写入 {len(rows)} 行 -> {output_csv}")
    if skipped_no_index:
        print(f"跳过（Index 无法匹配 smiles_DAD）: {skipped_no_index} 个文件")
    if skipped_incomplete:
        print(f"跳过（缺少 S1/S1_fosc 或 T1–T6）: {skipped_incomplete} 个文件")
    return rows


def main() -> None:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="从 gaosidft/out 合并生成 dft.csv")
    parser.add_argument(
        "--smiles",
        type=Path,
        default=base / "smiles_DAD.csv",
        help="smiles_DAD.csv 路径",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=base / "out",
        help="TD-DFT 输出 CSV 目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base / "dft.csv",
        help="输出 dft.csv 路径",
    )
    args = parser.parse_args()
    build_dft_csv(args.smiles, args.out_dir, args.output)


if __name__ == "__main__":
    main()
