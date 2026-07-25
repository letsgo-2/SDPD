Organized on: 2026-07-25.

# SDPD Model, Parameter, and RL Automation Interface

This document is intended for agents that need to inspect, configure, or modify
SDPD. The full project name is **Scaffold-Driven Photosensitizer Discovery**.
The repository is available at
[https://github.com/letsgo-2/SDPD.git](https://github.com/letsgo-2/SDPD.git).

Language: [English](AGENT_INTERFACE_EN.md) | [中文](AGENT_INTERFACE.md)

## 1. Path and modification conventions

- Every path in this document is relative to the Git repository root.
- Run all RL, sampling, and plotting commands from the repository root.
- Run each KA-GNN `main.py` from its own directory because both scripts force
  the configuration path to `./config/c_path.yaml`.
- JSON and YAML files are editable parameter interfaces. `.pt` and `.pth`
  files are binary checkpoints and must not be edited directly.
- After changing JSON, run `python -m json.tool <file>`. After changing Python,
  run `python -m compileall -q data_preparation draw_picture`.
- Do not prepend another parent-directory name to any path in this document.

## 2. Model registry

| ID | Model/role | Creation or training entry point | Current parameter interface | Current checkpoint |
|---|---|---|---|---|
| `decorator_empty` | Empty DecoratorModel; vocabulary and randomly initialized network container | `data_preparation/create_model.py` | Script CLI | `pretrained_models/empty_model/decorator_model.pt` |
| `decorator_prior` | Trained prior; initialization model for the RL actor and critic | `data_preparation/train_model.py` | Script CLI | `pretrained_models/rl/best.pt` |
| `kagnn_3out` | Three-output S1, T1, and ST-gap predictor | `data_preparation/prediction_model/rl_compatible_2025/main.py` | `data_preparation/prediction_model/rl_compatible_2025/config/c_path.yaml` | `data_preparation/prediction_model/pretrained_models/best.pth` |
| `kagnn_10out` | Ten-output S1, T1-T6, ST-gap, MST-gap, and S1_fosc predictor | `data_preparation/prediction_model/main.py` | `data_preparation/prediction_model/config/c_path.yaml` | `data_preparation/prediction_model/runs_2026/*/best.pth` |
| `rl_actor` | DecoratorModel updated by Adam during DAP | `data_preparation/run_rl.py` | `configs/rl_configs.json` | Loads `pretrained_models/rl/best.pt` at startup |
| `rl_critic` | Frozen prior used by DAP | `data_preparation/run_rl.py` | `configs/rl_configs.json` | `pretrained_models/rl/best.pt` |

`run_rl.py` currently writes `diversity_memory.csv` periodically but does not
save the updated actor checkpoint automatically. Therefore,
`pretrained_models/rl/best.pt` is the startup model, not the actor at the end
of an RL run.

## 3. Empty DecoratorModel interface

### 3.1 Purpose

`data_preparation/create_model.py` performs two operations:

1. Builds the scaffold and decoration vocabularies from the training and
   validation sets, fixing each token-to-integer mapping.
2. Creates a randomly initialized DecoratorModel and saves it together with
   the vocabularies.

The empty model has not undergone maximum-likelihood training and does not
compute a reward. It must not be used directly as a production RL actor or
critic. Recreate it and retrain the prior whenever the training data,
vocabulary, or model dimensions change.

### 3.2 Effective network architecture

The implementation is in `data_preparation/models/decorator.py`:

- encoder: bidirectional LSTM;
- decoder: unidirectional LSTM;
- both encoder and decoder use 3 layers with hidden size 512;
- the effective token embedding dimension is `layer_size=512`;
- the decoder uses scaled dot-product attention;
- dropout is 0;
- maximum generated sequence length is 256.

The CLI default for `--embedding-layer-size` is 256, but the script does not
pass it to the network. The effective embedding dimension is controlled by
`--layer-size`. `--layer-normalization` is also parsed but is not used by the
current constructor. An agent must not assume that changing only these two
arguments changes the network. To activate them, modify both `create_model.py`
and `models/decorator.py`.

### 3.3 Current creation parameters

| CLI argument | Current default | Effective |
|---|---:|---|
| `--input-smiles-path` | `./data/randomized_smiles/000.smi` | Yes |
| `--validation-smiles-path` | `./data/valid.smi` | Yes |
| `--output-model-path` | `./pretrained_models/empty_model` | Yes; `.pt` is appended when no suffix is provided |
| `--num-layers` | 3 | Yes |
| `--layer-size` | 512 | Yes; controls both embedding and hidden size |
| `--embedding-layer-size` | 256 | Parsed but not connected to the constructor |
| `--dropout` | 0 | Yes |
| `--layer-normalization` | true | Parsed but not connected to the constructor |
| `--max-sequence-length` | 256 | Yes |
| `--scaffold-vocab-output` | `./pretrained_models/empty_model/scaffold_tokens.txt` | Yes |
| `--decoration-vocab-output` | `./pretrained_models/empty_model/decoration_tokens.txt` | Yes |

Rebuild command:

```bash
python data_preparation/create_model.py \
  --input-smiles-path data/randomized_smiles/000.smi \
  --validation-smiles-path data/valid.smi \
  --output-model-path pretrained_models/empty_model/decorator_model.pt
```

## 4. DecoratorModel prior training interface

### 4.1 Data

```text
data/randomized_smiles/000.smi
data/randomized_smiles/001.smi
data/randomized_smiles/002.smi
data/randomized_smiles/003.smi
data/randomized_smiles/004.smi
data/valid.smi
```

Each line is a tab-separated `scaffold<TAB>decoration` pair. `.smi` files in
the training directory are sorted by filename and used cyclically.

### 4.2 Current training parameters

| CLI argument | Current default |
|---|---:|
| `--input-model-path` | `./pretrained_models/empty_model/decorator_model.pt` |
| `--output-model-prefix-path` | `./pretrained_models/decorator_model_epoch` |
| `--training-set-path` | `./data/randomized_smiles` |
| `--save-every-n-epochs` | 1 |
| `--epochs` | 10 |
| `--batch-size` | 128 |
| `--grad-accum-steps` | 1 |
| `--clip-gradients` | 1.0 |
| `--collect-stats-frequency` | 1 |
| `--collect-stats-validation-set-path` | `./data/valid.smi` |
| `--collect-stats-sample-size` | 100 |
| `--collect-stats-max-mols-per-grid` | 0 |
| `--collect-stats-individual-image-size` | 1024 |
| `--learning-rate-start` | 0.0001 |
| `--learning-rate-min` | 0.000001 |
| `--learning-rate-gamma` | 0.95 |
| `--learning-rate-step` | 10 |
| `--wandb-project` | `transfer_learning` |
| `--wandb-run-name` | `transfer_learning_run` |
| `--resume-from-epoch` | 0 |

Additional constants in the implementation:

- optimizer: Adam;
- scheduler: StepLR;
- early-stopping patience: 6 consecutive validation checks without loss
  improvement;
- best model: `best.pt` inside a timestamped directory;
- epoch checkpoint: `<prefix>.<epoch>.pt`;
- resume state: `<prefix>.<epoch>.state.pt`.

Training command:

```bash
python data_preparation/train_model.py \
  --input-model-path pretrained_models/empty_model/decorator_model.pt \
  --output-model-prefix-path pretrained_models/decorator_model_epoch \
  --training-set-path data/randomized_smiles \
  --collect-stats-validation-set-path data/valid.smi \
  --epochs 10 \
  --batch-size 128 \
  --learning-rate-start 0.0001 \
  --collect-stats-frequency 1 \
  --save-every-n-epochs 1
```

After training, explicitly select the best prior:

```bash
cp pretrained_models/<training-timestamp>/best.pt pretrained_models/rl/best.pt
```

The actor and critic must use compatible vocabularies and identical network
architectures. An old checkpoint cannot be reused after changing the
vocabulary.

## 5. Three-output KA-GNN training interface

### 5.1 Paths and output contract

```text
training entry   data_preparation/prediction_model/rl_compatible_2025/main.py
configuration    data_preparation/prediction_model/rl_compatible_2025/config/c_path.yaml
CSV              data_preparation/prediction_model/rl_compatible_2025/data/dft.csv
splitter         data_preparation/prediction_model/rl_compatible_2025/utils_kan/splitters.py
graph builder    data_preparation/prediction_model/rl_compatible_2025/utils_kan/graph_path.py
processed cache  data_preparation/prediction_model/rl_compatible_2025/data/processed/dft.pth
```

Output indices:

```text
0 = S1
1 = T1
2 = ST Gap
```

### 5.2 Current YAML parameters

```yaml
model_select: ka_gnn
select_dataset: dft
force_field: mmff
encoder_atom: cgcnn
encoder_bond: dim_14
pooling: avg
loss_sclect: l1
grid_feat: 1
num_layers: 4
LR: 0.0001
NUM_EPOCHS: 501
batch_size: 128
train_ratio: 0.8
vali_ratio: 0.1
test_ratio: 0.1
iter: 1
```

Model-construction constants:

```text
atom feature dim = 92
bond aggregate dim = 21
in_feat = 113
hidden_feat = 64
out_feat = 32
target_dim = 3
seed = 42
optimizer = Adam
scheduler = StepLR(step_size=50, gamma=0.9)
best selection = test ST-gap head MAE
```

Available model-name mappings:

| YAML `model_select` | Python class | Source file inside the profile |
|---|---|---|
| `ka_gnn` | `KA_GNN` | `model/ka_gnn.py` |
| `ka_gnn_two` | `KA_GNN_two` | `model/ka_gnn.py` |
| `mlp_sage` | `MLPGNN` | `model/mlp_sage.py` |
| `mlp_sage_two` | `MLPGNN_two` | `model/mlp_sage.py` |
| `kan_sage` | `KANGNN` | `model/kan_sage.py` |
| `kan_sage_two` | `KANGNN_two` | `model/kan_sage.py` |

Source paths in this table are relative to the active predictor profile. The
current selection is `ka_gnn`.

Run:

```bash
cd data_preparation/prediction_model/rl_compatible_2025
mkdir -p data/processed
python main.py
cd ../../..
```

`main.py` unconditionally sets `args.config` to `./config/c_path.yaml`, so a
different command-line `--config` value has no effect. To modify parameters
automatically, edit the YAML file above.

If the CSV, features, force field, or split ratios change, move the old cache
to a backup location before training so that the old graphs and splits are not
reused.

## 6. Ten-output KA-GNN training interface

### 6.1 Paths and output contract

```text
training entry   data_preparation/prediction_model/main.py
configuration    data_preparation/prediction_model/config/c_path.yaml
CSV              data_preparation/prediction_model/data/dft.csv
splitter         data_preparation/prediction_model/utils_kan/splitters.py
graph builder    data_preparation/prediction_model/utils_kan/graph_path.py
processed cache  data_preparation/prediction_model/data/processed/dft.pth
```

Output indices:

```text
0 = S1
1 = T1
2 = T2
3 = T3
4 = T4
5 = T5
6 = T6
7 = ST Gap
8 = MST Gap
9 = S1_fosc
```

### 6.2 Current YAML parameters

```yaml
model_select: ka_gnn
select_dataset: dft
force_field: mmff
encoder_atom: cgcnn
encoder_bond: dim_14
pooling: avg
loss_sclect: l1
grid_feat: 1
num_layers: 4
LR: 0.0001
NUM_EPOCHS: 501
batch_size: 128
train_ratio: 0.8
vali_ratio: 0.1
test_ratio: 0.1
iter: 1
mst_gap_weight: 0.1
mst_gap_sup_weight: 0.2
fosc_sup_weight: 100
wandb_save_checkpoint: true
```

The model-construction constants match the three-output model except that
`label_dim=7` and `target_dim=10`. The best checkpoint is selected using a
combined test ST-gap-head MAE and test MST-gap-head MAE metric.

Training loss:

```text
total_loss =
    seven_energy_L1
  + ST_head_consistency
  + mst_gap_weight     * MST_head_consistency
  + mst_gap_sup_weight * MST_head_vs_true
  + fosc_sup_weight    * S1_fosc_head_vs_true
```

Run:

```bash
cd data_preparation/prediction_model
python main.py
cd ../..
```

This `main.py` also unconditionally uses `./config/c_path.yaml`. Edit that YAML
file directly when automating parameter changes; do not rely only on
`--config`.

### 6.3 Saved checkpoints

```text
data_preparation/prediction_model/runs_2026/20260517-231244/best.pth
data_preparation/prediction_model/runs_2026/20260518-010118/best.pth
data_preparation/prediction_model/runs_2026/20260518-143423/best.pth
data_preparation/prediction_model/runs_2026/20260518-163038/best.pth
data_preparation/prediction_model/runs_2026/20260518-185443/best.pth
```

Associated logs are in `data_preparation/prediction_model/logs_2026/`,
inference CSV files are in `predictions_2026/`, and figures are in
`plots_2026/`.

## 7. RL configuration interface

The single primary configuration file is:

```text
configs/rl_configs.json
```

### 7.1 Current complete configuration

```json
{
  "actor": "./pretrained_models/rl/best.pt",
  "critic": "./pretrained_models/rl/best.pt",
  "scaffolds": [
    "[*:0]c1c2nc(c([*:1])c3ccc([nH]3)c([*:2])c3nc(c([*:3])c4ccc1[nH]4)C=C3)C=C2"
  ],
  "n_steps": 1000,
  "learning_rate": 0.0001,
  "batch_size": 128,
  "randomize_scaffolds": false,
  "output_dir": "./rl_runs",
  "wandb": {
    "project": "molecule-rl",
    "run_name": "md-gd-baseline"
  },
  "learning_strategy": {
    "name": "dap",
    "parameters": {
      "sigma": 120
    }
  },
  "scoring_strategy": {
    "name": "standard",
    "scoring_function": {
      "use_kan": true,
      "weights": [0.1, 0.3, 0.6],
      "scale": 1.0,
      "invalid_value": 0.0,
      "model_path": "./data_preparation/prediction_model/pretrained_models/best.pth"
    },
    "diversity_filter": {
      "name": "no_filter_with_penalty",
      "minscore": 0.77,
      "bucket_size": 25,
      "minsimilarity": 0.4
    }
  }
}
```

### 7.2 Automated modification key map

| Goal | File | JSON Pointer/key | Type |
|---|---|---|---|
| Change actor | `configs/rl_configs.json` | `/actor` | Relative-path string |
| Change critic | Same file | `/critic` | Relative-path string |
| Change scaffold | Same file | `/scaffolds` | Array of SMILES strings |
| RL step count | Same file | `/n_steps` | Positive integer |
| Actor learning rate | Same file | `/learning_rate` | Positive float |
| Samples per step | Same file | `/batch_size` | Positive integer |
| Scaffold randomization | Same file | `/randomize_scaffolds` | Boolean |
| DAP strength | Same file | `/learning_strategy/parameters/sigma` | Non-negative float |
| Enable KA-GNN reward | Same file | `/scoring_strategy/scoring_function/use_kan` | Boolean |
| ST/charge/symmetry weights | Same file | `/scoring_strategy/scoring_function/weights` | Numeric array of length 3 |
| ST-gap normalization scale | Same file | `/scoring_strategy/scoring_function/scale` | Greater than 0 |
| Invalid-value score | Same file | `/scoring_strategy/scoring_function/invalid_value` | Float |
| Memory admission threshold | Same file | `/scoring_strategy/diversity_filter/minscore` | Float |
| W&B mode | Same file | `/wandb/mode` | `online`, `offline`, or `disabled` |

The `weights` order is a stable interface:

```text
index 0 = st_gap
index 1 = charge_score
index 2 = symmetry_score
```

Do not change the order. The total reward is divided by the sum of enabled
weights.

### 7.3 Current predictor-checkpoint path behavior

The JSON `model_path` reaches the scoring configuration, but
`data_preparation/prediction_model/kagnn_gap_predictor.py` currently hard-codes
the effective path inside the class to:

```text
./data_preparation/prediction_model/pretrained_models/best.pth
```

Changing only
`/scoring_strategy/scoring_function/model_path` therefore does not switch the
weights. The current safe procedure is to back up and replace the `best.pth`
file above. To restore configurable behavior, change
`KAGnnGapPredictor.__init__()` so that a relative `model_path` is resolved from
the repository root, and remove the hard-coded assignment.

### 7.4 Three-output and ten-output runtime contract

`KAGnnGapPredictor` currently constructs its model with these rules:

```text
label_dim = checkpoint.args.label_dim (defaults to 2 for dft when absent)
target_dim = label_dim + 1
ST head index = label_dim
```

This contract matches the three-output checkpoint. A ten-output checkpoint
saves `label_dim=7`, `target_dim=10`, and three auxiliary heads. To make the
same wrapper load the ten-output checkpoint reliably, at minimum make
`target_dim` prefer the checkpoint value:

```python
target_dim = int(
    args.get(
        "target_dim",
        label_dim + (int(args.get("dft_extra_heads", 1)) if is_dft else 0),
    )
)
self._gap_index = label_dim if is_dft else max(0, target_dim - 1)
```

The ST reward continues to read index 7. To include MST or fosc in the reward,
explicitly read index 8 or 9, add named components, and update both the
`weights` contract and this document. Do not merely replace the checkpoint
with a ten-output checkpoint while retaining
`target_dim=label_dim+1`.

## 8. Exact current reward definition

Implementation:

```text
data_preparation/scoring_strategy/standard_strategy.py
data_preparation/scoring_strategy/score_function.py
data_preparation/diversity_filters/no_filter_with_penalty.py
```

### 8.1 ST-gap component

```text
gap_nonnegative = max(KA_GNN_ST_gap, 0)
st_gap_score = 1 / (1 + gap_nonnegative / scale)
```

The current `scale` is `1.0`. If graph construction or prediction fails, the
raw gap is NaN and the final component uses `invalid_value=0.0`.

### 8.2 Charge component

For a single decoration:

```text
both positive and negative formal charges are present -> 1.0
only positive or only negative formal charge          -> 0.5
no formal charge                                      -> 0.0
```

For multiple decorations:

```text
total formal charge of the full molecule = 0        -> 0.0
total formal charge is a nonzero even integer       -> 1.0
total formal charge is a nonzero odd integer        -> 0.5
```

### 8.3 Symmetry component

`score_function.py::_decoration_pair_reward()` uses radius-2, 2048-bit Morgan
fingerprints and position-pairing rules for 3, 4, 6, or 8 decorations. It can
return `0.0`, `0.25`, `0.5`, or `1.0`. When changing the rules, preserve the
`|`-separated decoration input contract.

### 8.4 Weighted reward, ring penalty, and novelty

```text
base_reward =
    (0.1 * st_gap_score
   + 0.3 * charge_score
   + 0.6 * symmetry_score)
    / (0.1 + 0.3 + 0.6)
```

- If any decoration has more than 3 RDKit rings, its reward is set to 0.
- If a canonical SMILES has already appeared in the current batch or the
  diversity memory, its reward is set to 0.
- Only a new molecule with a final reward `>=0.77` enters memory.
- `bucket_size=25` and `minsimilarity=0.4` are parsed, but
  `NoFilterWithPenalty` does not currently use them.

When `use_kan=false`, the code switches to the QED/SA two-component branch.
Only the first two `weights` are read in that branch, with the default
interface order QED, SA.

## 9. DAP update interface

Implementation:

```text
data_preparation/learning_strategy/dap_strategy.py
data_preparation/learning_strategy/base_learning_strategy.py
```

Formula:

```text
negative_critic_nll = -critic_nll
negative_actor_nll  = -actor_nll
augmented_nll       = negative_critic_nll + sigma * reward
loss                = mean((augmented_nll - negative_actor_nll)^2)
```

The current `sigma` is 120. The critic is put in evaluation mode and all of
its parameters have `requires_grad=False`. Adam receives only actor parameters
and uses a learning rate of `0.0001`.

## 10. Final RL execution flow

Start the run with:

```bash
python data_preparation/run_rl.py \
  --config configs/rl_configs.json \
  --seed 42
```

Exact flow:

1. `load_raw_config()` reads the JSON.
2. `build_configuration()` creates the RL, scoring, diversity, and DAP
   configurations.
3. The script creates `rl_runs/<YYYYMMDD-HHMMSS>/`.
4. The actor loads its checkpoint in training mode and the critic loads its
   checkpoint in evaluation mode.
5. If the configuration contains only one scaffold,
   `_double_single_scaffold_hack()` duplicates it and changes the per-scaffold
   batch from 128 to 64. `SampleModel` samples 64 decorations for each of the
   two entries, so the total remains approximately 128.
6. `SampleModel` removes attachment-point indices and samples decorations from
   the actor.
7. `join_joined_attachments()` combines each scaffold and decoration into a
   complete molecule.
8. `StandardScoringStrategy` calculates ST gap, charge, symmetry, and the ring
   penalty.
9. `NoFilterWithPenalty` zeros duplicate molecules and writes new molecules
   above the threshold into memory.
10. `LikelihoodEvaluation` recalculates actor likelihood.
11. `DAPStrategy` calculates frozen-critic likelihood, augmented likelihood,
    and loss.
12. Adam updates the actor.
13. W&B records loss, score, component, validity, uniqueness, and memory
    metrics.
14. Every 10 steps and at final shutdown, the script overwrites
    `rl_runs/<timestamp>/diversity_memory.csv`.

Mandatory pre-run checks:

- actor and critic checkpoints exist and use compatible vocabularies;
- the number of scaffold attachment points matches the decoration training
  format;
- the predictor checkpoint output contract matches the runtime wrapper;
- the command is run from the repository root;
- the current DecoratorModel creates CUDA tensors explicitly, so production
  prior/RL runs require an available CUDA device unless the code is first made
  device-agnostic.

## 11. Data and result interface

| Purpose | Path |
|---|---|
| Prior training | `data/randomized_smiles/*.smi` |
| Prior validation | `data/valid.smi` |
| Three-output predictor CSV | `data_preparation/prediction_model/rl_compatible_2025/data/dft.csv` |
| Extended predictor CSV | `data_preparation/prediction_model/data/dft.csv` |
| Extended graph/split cache | `data_preparation/prediction_model/data/processed/dft.pth` |
| DFT source tables | `data_preparation/prediction_model/dft/` |
| DFT construction material | `data_preparation/prediction_model/gaosidft/` |
| RL result | `rl_runs/<timestamp>/diversity_memory.csv` |
| Saved RL examples | `rl_runs/20251014-113340/`, `rl_runs/pic16_est_trend/` |
| Extended inference CSV | `data_preparation/prediction_model/predictions_2026/` |
| Extended prediction plots | `data_preparation/prediction_model/plots_2026/` |

Cache rule: whenever `data/processed/dft.pth` exists, the predictor `main.py`
does not reread the CSV, rebuild graphs, or regenerate the split. After
changing the CSV, encoder, force field, or split ratios, move the corresponding
cache before retraining.

## 12. Runtime environment interface

```text
recommended system  Linux x86_64
recommended Python  3.10
PyTorch             2.4.1
GPU requirement     current prior training, RL, and random sampling need NVIDIA CUDA
DGL                 install a build compatible with PyTorch 2.4.1 and the CUDA version
primary dependencies requirements.txt
environment snapshot environment-freeze-original.txt (comparison only; not a portable installer)
```

Installation:

```bash
conda create -n sdpd python=3.10 -y
conda activate sdpd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`models/decorator.py` and `models/model.py` currently contain explicit
`.cuda()` calls. An automation agent must not treat a CPU-only environment as
a fully operational RL environment. CPU support requires a unified device
handling refactor followed by prior-sampling, likelihood, and RL regression
tests.

## 13. Plotting interface

All 11 original scripts under `draw_picture/` are retained:

```text
decoration_ring_numbers.py
dft_prediction.py
diversity_per_step.py
est_trend.py
hit_count.py
radar.py
raincloud.py
ring_number.py
st_gap_distribution.py
total_score_trend.py
tsne.py
```

These commands can directly use the saved RL CSV results:

```bash
python draw_picture/total_score_trend.py
python draw_picture/diversity_per_step.py
python draw_picture/hit_count.py
python draw_picture/est_trend.py
python draw_picture/radar.py
```

The corresponding JSON files are under `configs/`. `raincloud.json` and
`tsne.json` reference the unsaved `data/train/merged_smiles.csv`; change that
path to an available reference library before running them automatically.
For ten-output prediction CSV files, use:

```bash
python data_preparation/prediction_model/plot_pred_vs_true.py \
  --csv data_preparation/prediction_model/predictions_2026/test_dft_new30prediction.csv \
  --out-dir data_preparation/prediction_model/plots_2026/plotsnew30
```

`draw_picture/dft_prediction.py` recognizes only the old three-output column
names `gap_label/gap_pred`. Do not pass a ten-output
`st_gap_pred_head` CSV directly to it.

To generate individual molecule SVG files from an RL CSV:

```bash
python data_preparation/visualize.py \
  rl_runs/20251014-113340/diversity_memory.csv \
  --column SMILES \
  --limit 40
```

`data_preparation/visualize_smiles_conversion.py` compares original SMILES
with RDKit canonical/random conversions side by side. Set its input and output
locations through the CLI.

## 14. Minimum safe modification workflows

### 14.1 Change only the RL reward

1. Edit `weights`, `scale`, `minscore`, or `sigma` in
   `configs/rl_configs.json`.
2. Preserve `weights=[ST, charge, symmetry]`.
3. Validate the JSON.
4. Run a smoke test with a small `n_steps`.
5. Confirm that the new `diversity_memory.csv` contains
   `st_gap,charge_score,symmetry_score,st_gap_raw,decoration_ring_penalty,novelty,total_score`.

### 14.2 Retrain the prior

1. If necessary, rebuild the vocabularies and empty model with
   `create_model.py`.
2. Train with `train_model.py` and select `best.pt` using validation loss.
3. Put the selected checkpoint at `pretrained_models/rl/best.pt`.
4. Point both the actor and critic to compatible checkpoints.

### 14.3 Retrain a predictor

1. Select the three-output or ten-output profile.
2. Edit that profile's own `config/c_path.yaml`.
3. Move the old processed cache if the data or split changes.
4. Run `python main.py` from the profile directory.
5. Preserve `best.pth`, the configuration, and logs.
6. When switching the runtime checkpoint, verify `target_dim` and the ST-head
   index together.

### 14.4 Modify Python reward components

1. Return a named component array from `score_function.py`.
2. Define the component order explicitly in `standard_strategy.py`.
3. Update the JSON `weights` length and this interface document together.
4. Confirm that `diversity_memory.csv` includes the new component.
5. Update every dependent `draw_picture/` script and plotting JSON file.

## 15. Static validation

```bash
python -m json.tool configs/rl_configs.json >/dev/null
python -m json.tool configs/total_score_trend.json >/dev/null
python -m json.tool configs/div_per_step.json >/dev/null
python -m json.tool configs/hit_count.json >/dev/null
python -m json.tool configs/radar.json >/dev/null
python -m json.tool configs/raincloud.json >/dev/null
python -m json.tool configs/tsne.json >/dev/null

python -m compileall -q data_preparation draw_picture
sha256sum -c CHECKSUMS.sha256
```

Full runtime validation additionally requires the packages in
`requirements.txt` and mutually compatible PyTorch, DGL, and CUDA versions.
