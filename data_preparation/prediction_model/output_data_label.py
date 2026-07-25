from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import dgl
from torch.utils.data import DataLoader, Dataset

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

DFT_LABEL_COLUMNS = ['S1', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6']
DFT_FOSC_COL = 'S1_fosc'
DFT_NUM_EXTRA_HEADS = 3  # ST gap, MST gap, S1_fosc


def dft_head_st(label_dim: int) -> int:
	return label_dim


def dft_head_mst(label_dim: int) -> int:
	return label_dim + 1


def dft_head_fosc(label_dim: int) -> int:
	return label_dim + 2


class CustomDataset(Dataset):
	def __init__(
		self,
		label_list: Iterable[torch.Tensor],
		graph_list: Iterable[dgl.DGLGraph],
		gap_list: Optional[Iterable] = None,
	) -> None:
		self.labels = list(label_list)
		self.graphs = list(graph_list)
		self.gaps = list(gap_list) if gap_list is not None else None

	def __len__(self) -> int:
		return len(self.labels)

	def _gap_tensor(self, index: int) -> torch.Tensor:
		gap_val = self.gaps[index]
		if torch.is_tensor(gap_val):
			t = gap_val.to(torch.float32)
			return t if t.numel() > 1 else t.reshape(1)
		if isinstance(gap_val, (list, tuple)):
			return torch.tensor(gap_val, dtype=torch.float32)
		return torch.tensor([gap_val, float('nan'), float('nan')], dtype=torch.float32)

	def __getitem__(self, index: int):
		label = self.labels[index]
		label_tensor = label if torch.is_tensor(label) else torch.tensor(label, dtype=torch.float32)
		label_tensor = label_tensor.to(torch.float32)
		graph = self.graphs[index]
		if self.gaps is not None:
			return label_tensor, graph, self._gap_tensor(index)
		return label_tensor, graph


def collate_fn(batch):
	first = batch[0]
	if len(first) == 3:
		labels, graphs, gaps = zip(*batch)
		labels = torch.stack(labels)
		batched_graph = dgl.batch(graphs)
		gap_tensors = []
		for g in gaps:
			if torch.is_tensor(g):
				t = g.float()
				gap_tensors.append(t if t.numel() > 1 else t.reshape(1))
			elif isinstance(g, (list, tuple)):
				gap_tensors.append(torch.tensor(g, dtype=torch.float32))
			else:
				gap_tensors.append(torch.tensor([g, float('nan'), float('nan')], dtype=torch.float32))
		gaps = torch.stack(gap_tensors)
		return labels, batched_graph, gaps
	labels, graphs = zip(*batch)
	labels = torch.stack(labels)
	batched_graph = dgl.batch(graphs)
	return labels, batched_graph


def build_fosc_lookup(dft_csv: Path, decimals: int = 4) -> dict[tuple[float, ...], float]:
	"""Map rounded (S1..T6) energy tuple -> S1_fosc from data/dft.csv."""
	if not dft_csv.is_file():
		return {}
	df = pd.read_csv(dft_csv)
	missing = [c for c in DFT_LABEL_COLUMNS if c not in df.columns]
	if DFT_FOSC_COL not in df.columns or missing:
		print(f"[warn] Cannot build fosc lookup from {dft_csv}: missing {missing or [DFT_FOSC_COL]}")
		return {}
	lookup: dict[tuple[float, ...], float] = {}
	for _, row in df.iterrows():
		key = tuple(round(float(row[c]), decimals) for c in DFT_LABEL_COLUMNS)
		lookup[key] = float(row[DFT_FOSC_COL])
	print(f"[info] Loaded {len(lookup)} S1_fosc entries from {dft_csv}")
	return lookup


def lookup_fosc_for_labels(labels_np: np.ndarray, fosc_lookup: dict[tuple[float, ...], float], decimals: int = 4) -> np.ndarray:
	"""Per-row fosc from lookup; NaN if no match."""
	n = labels_np.shape[0]
	out = np.full(n, np.nan, dtype=np.float64)
	if not fosc_lookup:
		return out
	for i in range(n):
		key = tuple(round(float(labels_np[i, j]), decimals) for j in range(min(7, labels_np.shape[1])))
		if key in fosc_lookup:
			out[i] = fosc_lookup[key]
	return out


def gap_vector_from_state(state: dict, split_prefix: str):
	gaps_key = f'{split_prefix}_gaps'
	fosc_key = f'{split_prefix}_fosc'
	if gaps_key in state:
		gaps = state[gaps_key]
		if gaps and len(gaps[0]) >= 3:
			return gaps
		if fosc_key in state:
			return [
				[row[0], row[1], fosc] if len(row) >= 2 else [row[0], float('nan'), fosc]
				for row, fosc in zip(gaps, state[fosc_key])
			]
		return gaps
	st_key = f'{split_prefix}_gap'
	mst_key = f'{split_prefix}_mst_gap'
	if st_key in state and mst_key in state:
		rows = list(zip(state[st_key], state[mst_key]))
		if fosc_key in state:
			return [[st, mst, f] for (st, mst), f in zip(rows, state[fosc_key])]
		return [[st, mst, float('nan')] for st, mst in rows]
	if st_key in state:
		return [[g, float('nan'), float('nan')] for g in state[st_key]]
	return None


def message_func(edges):
	return {"feat": edges.data["feat"]}


def reduce_func(nodes):
	mailbox = nodes.mailbox["feat"]
	if mailbox.ndim == 1:
		mailbox = mailbox.unsqueeze(0)
	agg_feats = mailbox.mean(dim=1)
	return {"agg_feats": agg_feats}


def update_node_features(graph: dgl.DGLGraph) -> dgl.DGLGraph:
	batched = graph.clone()
	batched.send_and_recv(batched.edges(), message_func, reduce_func)
	agg_feats = batched.ndata.pop("agg_feats")
	batched.ndata["feat"] = torch.cat((batched.ndata["feat"], agg_feats), dim=1)
	return batched


def predicted_st_gap(pred_core: torch.Tensor) -> torch.Tensor:
	return pred_core[:, 0] - pred_core[:, 1]


def predicted_mst_gap(pred_core: torch.Tensor) -> torch.Tensor:
	diffs = pred_core[:, 0:1] - pred_core[:, 1:7]
	return diffs.min(dim=1).values


MODEL_CLASS_MAP: Dict[str, str] = {
	"ka_gnn": "KA_GNN",
	"ka_gnn_two": "KA_GNN_two",
	"mlp_sage": "MLPGNN",
	"mlp_sage_two": "MLPGNN_two",
	"kan_sage": "KANGNN",
	"kan_sage_two": "KANGNN_two",
}

DATASET_LABEL_DIM: Dict[str, int] = {
	"tox21": 12,
	"muv": 17,
	"sider": 27,
	"clintox": 2,
	"bace": 1,
	"bbbp": 1,
	"hiv": 1,
	"dft": len(DFT_LABEL_COLUMNS),
}


def parse_args() -> argparse.Namespace:
	default_root = Path(__file__).resolve().parent
	parser = argparse.ArgumentParser(
		description=(
			"Export DFT train/valid/test labels alongside model predictions into CSV files."
		)
	)
	parser.add_argument(
		"--state-path",
		type=Path,
		default=default_root / "data" / "processed" / "dft.pth",
		help="Path to the cached dataset generated by main.py (default: data/processed/dft.pth).",
	)
	parser.add_argument(
		"--checkpoint",
		type=Path,
		default=default_root / "pretrained_models" / "best.pth",
		help=(
			"Path to a trained checkpoint (.pth). If omitted, the script searches for the most recent "
			"best.pth under runs/dft."
		),
	)
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=default_root,
		help="Directory where the CSV files will be written (default: prediction_model root).",
	)
	parser.add_argument(
		"--batch-size",
		type=int,
		help="Optional override for inference batch size. Defaults to the cached state's batch size.",
	)
	parser.add_argument(
		"--dft-csv",
		type=Path,
		default=default_root / "data" / "dft.csv",
		help="dft.csv with S1_fosc; used when processed .pth gaps lack fosc (match by S1..T6).",
	)
	return parser.parse_args()


def find_latest_checkpoint(root: Path) -> Optional[Path]:
	if not root.exists():
		return None
	best_files = list(root.glob("**/best.pth"))
	if not best_files:
		return None
	best_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
	return best_files[0]


def load_model(checkpoint_path: Path) -> Tuple[torch.nn.Module, torch.device, int, bool, int]:
	checkpoint = torch.load(checkpoint_path, map_location="cpu")
	args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
	model_select = args.get("model_select", "ka_gnn")
	model_cls_name = MODEL_CLASS_MAP.get(model_select, "KA_GNN")
	model_module = importlib.import_module(
		"data_preparation.prediction_model.model.ka_gnn"
	)
	model_cls = getattr(model_module, model_cls_name)

	dataset_name = args.get("select_dataset", "dft")
	label_dim = int(args.get("label_dim", DATASET_LABEL_DIM.get(dataset_name, 1)))
	is_dft_dataset = dataset_name == "dft"
	extra_heads = int(args.get("dft_extra_heads", DFT_NUM_EXTRA_HEADS if is_dft_dataset else 0))

	grid_feat = int(args.get("grid_feat", 1))
	num_layers = int(args.get("num_layers", 4))
	hidden_feat = int(args.get("hidden_feat", 64))
	out_feat = int(args.get("out_feat", 32))
	pooling = args.get("pooling", "avg")
	in_feat = int(args.get("in_feat", 113))

	state_dict = (
		checkpoint.get("model_state_dict")
		if isinstance(checkpoint, dict)
		else checkpoint
	)

	def build_model(out_dim: int) -> torch.nn.Module:
		return model_cls(
			in_feat=in_feat,
			hidden_feat=hidden_feat,
			out_feat=out_feat,
			out=out_dim,
			grid_feat=grid_feat,
			num_layers=num_layers,
			pooling=pooling,
			use_bias=True,
		)

	target_dim = int(args.get("target_dim", label_dim + (extra_heads if is_dft_dataset else 0)))
	model = build_model(target_dim)
	try:
		missing, unexpected = model.load_state_dict(state_dict, strict=False)
	except RuntimeError:
		# fallback for older checkpoints
		for fallback_dim in (label_dim + 3, label_dim + 2, label_dim + 1, label_dim):
			model = build_model(fallback_dim)
			try:
				missing, unexpected = model.load_state_dict(state_dict, strict=False)
				target_dim = fallback_dim
				break
			except RuntimeError:
				continue
		else:
			raise

	if missing:
		print(f"[warn] Missing keys in checkpoint: {missing}")
	if unexpected:
		print(f"[warn] Unexpected keys in checkpoint: {unexpected}")

	is_dft = is_dft_dataset and target_dim > label_dim
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)
	model.eval()
	return model, device, label_dim, is_dft, target_dim


def build_loader(
	labels: Iterable[torch.Tensor],
	graphs: Iterable[dgl.DGLGraph],
	gaps: Optional[Iterable],
	batch_size: int,
) -> DataLoader:
	dataset = CustomDataset(labels, graphs, gaps if gaps is not None else None)
	return DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		drop_last=False,
		num_workers=0,
		collate_fn=collate_fn,
	)


def predict_split(
	loader: DataLoader,
	model: torch.nn.Module,
	device: torch.device,
	label_dim: int,
	is_dft: bool,
	label_names: List[str],
	target_dim: int,
	fosc_lookup: Optional[dict[tuple[float, ...], float]] = None,
) -> pd.DataFrame:
	has_fosc_head = is_dft and target_dim > dft_head_fosc(label_dim)
	if is_dft and not has_fosc_head:
		print(
			f"[warn] Checkpoint target_dim={target_dim} has no S1_fosc head "
			f"(need > {dft_head_fosc(label_dim) + 1}); s1_fosc_pred_head will be NaN"
		)
	columns: List[str] = []
	for name in label_names:
		columns.append(f"{name.lower()}_label")
	columns.extend(["st_gap_label", "mst_gap_label", "s1_fosc_label"])
	for name in label_names:
		columns.append(f"{name.lower()}_pred")
	columns.extend([
		"st_gap_pred_head",
		"mst_gap_pred_head",
		"s1_fosc_pred_head",
		"st_gap_pred_diff",
		"mst_gap_pred_diff",
	])

	rows: List[List[float]] = []
	if loader.dataset is None or len(loader.dataset) == 0:
		return pd.DataFrame(columns=columns)

	model.eval()
	with torch.no_grad():
		for batch in loader:
			if len(batch) == 3:
				labels, graphs, gaps = batch
			else:
				labels, graphs = batch
				gaps = None
			labels = labels.float().to(device)
			if gaps is not None:
				if gaps.dim() == 1:
					st_true = gaps.float().to(device)
					mst_true = (labels[:, 0:1] - labels[:, 1:7]).min(dim=1).values
					fosc_true = None
				elif gaps.size(-1) == 2:
					st_true = gaps[:, 0].float().to(device)
					mst_true = gaps[:, 1].float().to(device)
					fosc_true = None
				else:
					st_true = gaps[:, 0].float().to(device)
					mst_true = gaps[:, 1].float().to(device)
					fosc_true = gaps[:, 2].float().to(device)
			else:
				st_true = labels[:, 0] - labels[:, 1]
				mst_true = (labels[:, 0:1] - labels[:, 1:7]).min(dim=1).values
				fosc_true = None

			batched_graph = update_node_features(graphs).to(device)
			node_features = batched_graph.ndata["feat"].to(device)
			outputs = model(batched_graph, node_features)
			pred_core = outputs[:, :label_dim]
			pred_st_head = (
				outputs[:, dft_head_st(label_dim)]
				if is_dft and outputs.size(1) > dft_head_st(label_dim)
				else predicted_st_gap(pred_core)
			)
			pred_mst_head = (
				outputs[:, dft_head_mst(label_dim)]
				if is_dft and outputs.size(1) > dft_head_mst(label_dim)
				else predicted_mst_gap(pred_core)
			)
			pred_fosc_head = (
				outputs[:, dft_head_fosc(label_dim)]
				if is_dft and outputs.size(1) > dft_head_fosc(label_dim)
				else torch.zeros(pred_core.size(0), device=pred_core.device)
			)

			labels_cpu = labels.cpu().numpy()
			pred_core_cpu = pred_core.cpu().numpy()
			st_true_cpu = st_true.cpu().numpy()
			mst_true_cpu = mst_true.cpu().numpy()
			if fosc_true is not None:
				fosc_true_cpu = fosc_true.detach().cpu().numpy()
			else:
				fosc_true_cpu = lookup_fosc_for_labels(labels_cpu, fosc_lookup or {})
			pred_st_head_cpu = pred_st_head.detach().cpu().numpy()
			pred_mst_head_cpu = pred_mst_head.detach().cpu().numpy()
			if has_fosc_head:
				pred_fosc_head_cpu = pred_fosc_head.detach().cpu().numpy()
			else:
				pred_fosc_head_cpu = np.full(labels_cpu.shape[0], np.nan)
			st_diff_cpu = predicted_st_gap(pred_core).cpu().numpy()
			mst_diff_cpu = predicted_mst_gap(pred_core).cpu().numpy()

			for idx in range(labels_cpu.shape[0]):
				row: List[float] = []
				for col_idx in range(label_dim):
					row.append(float(labels_cpu[idx, col_idx]))
				row.append(float(st_true_cpu[idx]))
				row.append(float(mst_true_cpu[idx]))
				row.append(float(fosc_true_cpu[idx]))
				for col_idx in range(label_dim):
					row.append(float(pred_core_cpu[idx, col_idx]))
				row.append(float(pred_st_head_cpu[idx]))
				row.append(float(pred_mst_head_cpu[idx]))
				row.append(float(pred_fosc_head_cpu[idx]))
				row.append(float(st_diff_cpu[idx]))
				row.append(float(mst_diff_cpu[idx]))
				rows.append(row)

	return pd.DataFrame(rows, columns=columns)


def main() -> None:
	args = parse_args()
	state_path = args.state_path
	if not state_path.exists():
		raise FileNotFoundError(f"Dataset state file not found: {state_path}")

	checkpoint_path = args.checkpoint
	if checkpoint_path is None or not checkpoint_path.is_file():
		runs_root = Path(__file__).resolve().parent / "runs" / "dft"
		checkpoint_path = find_latest_checkpoint(runs_root)
		if checkpoint_path is None:
			raise FileNotFoundError(
				"Could not locate a checkpoint. Specify --checkpoint explicitly "
				"or ensure a 'best.pth' exists under runs/dft."
			)
	else:
		checkpoint_path = checkpoint_path.resolve()

	print(f"Loading dataset from: {state_path}")
	print(f"Using checkpoint: {checkpoint_path}")
	state = torch.load(state_path, map_location="cpu")

	model, device, label_dim, is_dft, target_dim = load_model(checkpoint_path)
	label_names = state.get("dft_label_columns", DFT_LABEL_COLUMNS[:label_dim])
	print(f"label_dim={label_dim}, target_dim={target_dim}, is_dft={is_dft}")
	has_fosc_head = is_dft and target_dim > dft_head_fosc(label_dim)
	print(f"S1_fosc output head available: {has_fosc_head}")

	fosc_lookup = build_fosc_lookup(args.dft_csv.resolve()) if is_dft else {}

	default_batch = int(state.get("batch_size", 128))
	batch_size = int(args.batch_size or default_batch)

	loaders = {
		"train": build_loader(
			state["train_label"], state["train_graph_list"], gap_vector_from_state(state, "train"), batch_size
		),
		"valid": build_loader(
			state["valid_label"], state["valid_graph_list"], gap_vector_from_state(state, "valid"), batch_size
		),
		"test": build_loader(
			state["test_label"], state["test_graph_list"], gap_vector_from_state(state, "test"), batch_size
		),
	}

	output_dir = args.output_dir.resolve()
	output_dir.mkdir(parents=True, exist_ok=True)

	for split_name, loader in loaders.items():
		print(f"Predicting {split_name} split (batches: {len(loader)})")
		df = predict_split(
			loader, model, device, label_dim, is_dft, label_names, target_dim, fosc_lookup
		)
		output_path = output_dir / f"{split_name}_dft_new31prediction.csv"
		df.to_csv(output_path, index=False)
		n_fosc_label = df["s1_fosc_label"].notna().sum() if "s1_fosc_label" in df.columns else 0
		n_fosc_pred = df["s1_fosc_pred_head"].notna().sum() if "s1_fosc_pred_head" in df.columns else 0
		print(
			f"Saved {split_name} predictions to {output_path} "
			f"(s1_fosc_label valid: {n_fosc_label}/{len(df)}, "
			f"s1_fosc_pred_head valid: {n_fosc_pred}/{len(df)})"
		)

	print("Done.")


if __name__ == "__main__":
	main()
