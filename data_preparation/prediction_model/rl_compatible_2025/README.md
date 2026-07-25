# RL-compatible KA-GNN training snapshot

This directory preserves the committed 2025-10-14 KA-GNN training interface
used by the current RL predictor:

```text
S1, T1, ST Gap
```

Source Git commit: `05ce125`.

Run from this directory:

```bash
mkdir -p data/processed
python main.py
```

The bundled `data/dft.csv` is the corresponding 14,164-row S1/T1/ST-gap
dataset from the original project. The processed graph cache is intentionally
not bundled because it is about 758 MB; `main.py` regenerates it.

After training, copy the selected three-output `best.pth` to:

```text
../pretrained_models/best.pth
```

when this directory is viewed relative to
`data_preparation/prediction_model/rl_compatible_2025`. At repository root,
the destination is:

```text
data_preparation/prediction_model/pretrained_models/best.pth
```

The current 2026 ten-output training implementation lives one directory above
and is intentionally kept separate because its output layer is not directly
compatible with the existing RL wrapper.
