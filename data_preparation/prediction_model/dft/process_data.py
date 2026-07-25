from pathlib import Path
import pandas as pd


def merge_with_source(da_path: Path, dad_path: Path, out_path: Path, source_col: str = "source") -> None:
	"""Read two CSVs, add a source column (DA/DAD), and vertically concatenate.

	Args:
		da_path: Path to Photosensitizers_DA.csv
		dad_path: Path to Photosensitizers_DAD.csv
		out_path: Output CSV path
		source_col: New column name to indicate data source
	"""
	df_da = pd.read_csv(da_path)
	df_da[source_col] = "DA"

	df_dad = pd.read_csv(dad_path)
	df_dad[source_col] = "DAD"

	merged = pd.concat([df_da, df_dad], axis=0, ignore_index=True, sort=False)
	merged.to_csv(out_path, index=False)

	print(f"DA rows: {len(df_da)}, DAD rows: {len(df_dad)}, merged: {len(merged)}")
	print(f"Saved to: {out_path}")


if __name__ == "__main__":
	base = Path(__file__).parent
	da_csv = base / "Photosensitizers_DA.csv"
	dad_csv = base / "Photosensitizers_DAD.csv"
	out_csv = base / "Photosensitizers_DA_DAD_merged.csv"

	merge_with_source(da_csv, dad_csv, out_csv, source_col="source")

