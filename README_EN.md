Organized on: 2026-07-25.

# SDPD: Scaffold-Driven Photosensitizer Discovery

Full project name: **Scaffold-Driven Photosensitizer Discovery**.

GitHub: [https://github.com/letsgo-2/SDPD.git](https://github.com/letsgo-2/SDPD.git)

Languages: [中文](README_CN.md) | [English](README_EN.md)

Agent interface: [English](AGENT_INTERFACE_EN.md) | [中文](AGENT_INTERFACE.md)

SDPD combines a scaffold-conditioned DecoratorModel, KA-GNN property predictors, and Direct Augmented Likelihood (DAP) reinforcement learning for photosensitizer discovery. The repository contains prior training, three-output and ten-output KA-GNN training profiles, reward functions, RL, sampling, datasets, checkpoints, and analysis utilities.

## 1. System overview

```text
scaffold (fixed conjugated core)
        │
        ▼
DecoratorModel actor ──samples──> decoration
        │                            │
        │                            ▼
        │                   scaffold + decoration
        │                            │
        │                            ▼
        │                    complete molecule
        │                            │
        │          ┌─────────────────┼─────────────────┐
        │          ▼                 ▼                 ▼
        │    KA-GNN ST gap      charge score    decoration symmetry
        │          └─────────────────┼─────────────────┘
        │                            ▼
        │                     weighted reward
        │                            │
        │                            ▼
        │               ring penalty + novelty penalty
        │                            │
        ▼                            ▼
actor likelihood <──── DAP augmented likelihood ─── critic/prior likelihood
```

The actor and critic are initialized from:

```text
pretrained_models/rl/best.pt
```

During RL, the critic is frozen and the actor is optimized with the DAP loss.

## 2. Build the complete system step by step

The system has three connected stages:

```text
Stage A: create and train a DecoratorModel prior
Stage B: create and train a KA-GNN property predictor
Stage C: prior + predictor + reward → reinforcement learning
```

Two KA-GNN output contracts are provided:

1. `rl_compatible_2025/`: the three-output runtime profile for S1, T1, and ST gap.
2. `data_preparation/prediction_model/main.py`: the ten-output extended profile for S1, T1–T6, ST gap, MST gap, and S1_fosc.

### Step 0: install the environment

```bash
git clone https://github.com/letsgo-2/SDPD.git
cd SDPD
pip install -r requirements.txt
```

DGL must match the installed PyTorch and CUDA versions. Run all commands below from the repository root unless a command explicitly changes directories.

### Step 1: prepare scaffold-decoration data

Ready-to-use prior data are included:

```text
data/randomized_smiles/000.smi ... 004.smi
data/valid.smi
```

Each row has the following tab-separated format:

```text
scaffold<TAB>decoration
```

Multiple decorations are separated with `|`. Attachment points use `[*]` or numbered atom-map forms.

To rebuild randomized training data from sliced molecules, use:

```text
data_preparation/train_valid_split.py
data_preparation/create_randomized_smiles.py
data_preparation/create_randomized_smiles_multi_process.py
```

`train_valid_split.py` assigns molecules using Murcko scaffolds. The randomized-SMILES scripts generate alternative scaffold-decoration representations. Provide their input and output paths explicitly.

### Step 2: create an empty DecoratorModel

```bash
python data_preparation/create_model.py \
  --input-smiles-path data/randomized_smiles/000.smi \
  --validation-smiles-path data/valid.smi \
  --output-model-path pretrained_models/empty_model/decorator_model.pt
```

The empty DecoratorModel has two responsibilities:

1. Build the scaffold and decoration vocabularies and fix the token-to-index mappings.
2. Instantiate the attention-based encoder-decoder LSTM network with randomly initialized parameters.

It is the model skeleton and vocabulary container used to begin prior training. It is not a trained prior, does not calculate rewards, and should not be used as a production RL actor or critic.

A ready-made empty model is included:

```text
pretrained_models/empty_model/decorator_model.pt
```

Recreate it when the training vocabulary, model dimensions, or LSTM architecture changes.

### Step 3: train the DecoratorModel prior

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

This stage performs maximum-likelihood training on scaffold-decoration sequences. It creates a timestamped directory, writes epoch checkpoints, and selects `best.pt` using validation loss.

Move the selected prior to the path used by the RL configuration:

```bash
cp pretrained_models/<training_timestamp>/best.pt \
   pretrained_models/rl/best.pt
```

At RL startup:

- the critic is loaded from this checkpoint and frozen;
- the actor is loaded from the same checkpoint and remains trainable.

The repository already provides:

```text
pretrained_models/rl/best.pt
```

### Step 4A: train the three-output runtime KA-GNN

Use the `rl_compatible_2025` profile:

```bash
cd data_preparation/prediction_model/rl_compatible_2025
mkdir -p data/processed
python main.py
cd ../../..
```

This profile uses:

```text
dataset:
data_preparation/prediction_model/rl_compatible_2025/data/dft.csv

targets:
S1, T1, ST Gap

output dimension:
3
```

The first execution constructs molecular graphs and creates:

```text
data_preparation/prediction_model/rl_compatible_2025/data/processed/dft.pth
```

Training results are written under the local `runs/` directory. Install the selected model at the runtime predictor path:

```bash
cp data_preparation/prediction_model/rl_compatible_2025/runs/dft/<parameter_dir>/<timestamp>/iter-1/best.pth \
   data_preparation/prediction_model/pretrained_models/best.pth
```

Back up the existing checkpoint before replacing it.

### Step 4B: train the ten-output extended KA-GNN

Training entry point:

```text
data_preparation/prediction_model/main.py
```

Run:

```bash
cd data_preparation/prediction_model
python main.py
cd ../..
```

Configuration:

```text
data_preparation/prediction_model/config/c_path.yaml
```

Dataset and processed graph cache:

```text
data_preparation/prediction_model/data/dft.csv
data_preparation/prediction_model/data/processed/dft.pth
```

The ten outputs are:

```text
S1, T1, T2, T3, T4, T5, T6,
ST Gap, MST Gap, S1_fosc
```

The supervised objective contains:

- the main loss for the seven energy labels;
- consistency between the ST head and `S1-T1`;
- consistency between the MST head and `min(S1-Ti)`;
- direct MST-gap supervision;
- direct S1 oscillator-strength supervision.

Current auxiliary-loss weights:

```text
mst_gap_weight     = 0.1
mst_gap_sup_weight = 0.2
fosc_sup_weight    = 100
```

Code and artifacts:

```text
data_preparation/prediction_model/
├── main.py
├── config/c_path.yaml
├── data/dft.csv
├── data/processed/dft.pth
├── gaosidft/
├── dft/
├── runs_2026/
├── logs_2026/
├── predictions_2026/
└── plots_2026/
```

Saved experiments:

| Directory | Stage/log | Best selection MAE in the log |
|---|---|---:|
| `20260517-231244` | `train_dft.log`, large two-energy/single-gap dataset | 0.1445 |
| `20260518-010118` | `train_newdft.log`, initial seven-energy + ST/MST run | 0.35258 |
| `20260518-143423` | `addtruemst.log`, direct MST supervision | 0.37215 |
| `20260518-163038` | `addfoscmst.log`, MST and fosc supervision | 0.31338 |
| `20260518-185443` | `addfoscmst2.log`, second MST/fosc test | 0.33529 |

Each final checkpoint is stored at `runs_2026/<directory>/best.pth`. The `20260518-163038` run has the best combined ST/MST selection metric among the 948-row experiments.

The three-output and ten-output checkpoints have different output-layer contracts. When selecting the ten-output profile, configure `KAGnnGapPredictor` with `target_dim=10` and map the ST, MST, and fosc heads to `label_dim`, `label_dim+1`, and `label_dim+2`.

RL reward code is independent of the supervised predictor-training loss and is located at:

```text
configs/rl_configs.json
data_preparation/scoring_strategy/standard_strategy.py
data_preparation/scoring_strategy/score_function.py
data_preparation/diversity_filters/no_filter_with_penalty.py
data_preparation/learning_strategy/dap_strategy.py
```

### Step 5: configure the scaffold and reward

Edit:

```text
configs/rl_configs.json
```

Verify:

- `actor` and `critic` point to the trained prior;
- `scaffolds` contains the target conjugated core;
- the runtime predictor checkpoint matches the selected output contract;
- `weights`, `scale`, `sigma`, and diversity `minscore` match the experiment.

The default runtime wrapper loads:

```text
data_preparation/prediction_model/pretrained_models/best.pth
```

### Step 6: run reinforcement learning

```bash
python data_preparation/run_rl.py \
  --config configs/rl_configs.json \
  --seed 42
```

Each step:

1. samples decorations from the actor;
2. joins each decoration to the scaffold;
3. validates the resulting molecule;
4. predicts ST gap with KA-GNN;
5. calculates ST-gap, charge, symmetry, and ring scores;
6. applies the duplicate/novelty filter;
7. updates the actor with DAP while keeping the critic frozen;
8. logs metrics and periodically exports diversity memory.

### Step 7: analyze the results

RL output:

```text
rl_runs/<timestamp>/diversity_memory.csv
```

Random-sampling output:

```text
random_sampling_results.csv
```

Use scripts in `draw_picture/` with configurations in `configs/` to generate total-score, diversity, hit-count, ST-gap trend, ring-number, radar, and t-SNE plots.

## 3. Entry points

### 3.1 Reinforcement learning

```text
data_preparation/run_rl.py
```

```bash
python data_preparation/run_rl.py \
  --config configs/rl_configs.json \
  --seed 42
```

Default output:

```text
rl_runs/<YYYYMMDD-HHMMSS>/diversity_memory.csv
```

Metrics are logged to Weights & Biases. To disable W&B for RL, add `"mode": "disabled"` inside the `wandb` object in `configs/rl_configs.json`.

### 3.2 Random sampling

```text
data_preparation/random_sample.py
```

```bash
python data_preparation/random_sample.py \
  --config configs/rl_configs.json \
  --seed 42 \
  --rl-steps-before-sampling 0
```

Set `--rl-steps-before-sampling N` to run N in-memory RL warm-up steps before sampling.

`random_sample.py` currently discards the JSON `wandb` object when building its internal configuration. Disable W&B with:

```bash
WANDB_MODE=disabled python data_preparation/random_sample.py \
  --config configs/rl_configs.json \
  --seed 42
```

## 4. Current RL configuration

Configuration file:

```text
configs/rl_configs.json
```

| Parameter | Current value | Meaning |
|---|---:|---|
| `actor` | `./pretrained_models/rl/best.pt` | trainable generator |
| `critic` | `./pretrained_models/rl/best.pt` | frozen prior/critic |
| `n_steps` | 1000 | RL update steps |
| `learning_rate` | 0.0001 | actor Adam learning rate |
| `batch_size` | 128 | total sampled sequences per step |
| `randomize_scaffolds` | false | randomize scaffold SMILES |
| `sigma` | 120 | reward scale in DAP |
| `output_dir` | `./rl_runs` | output root |
| `use_kan` | true | enable KA-GNN scoring |
| `weights` | `[0.1, 0.3, 0.6]` | ST-gap, charge, symmetry weights |
| `scale` | 1.0 | ST-gap normalization scale |
| `invalid_value` | 0.0 | score for invalid molecules/predictions |
| `minscore` | 0.77 | minimum reward stored in diversity memory |

The scaffold is stored directly in the JSON `scaffolds` list. File-based scaffold loading is not implemented.

With one configured scaffold, `run_rl.py` duplicates the scaffold and halves the per-scaffold batch from 128 to 64. The two identical scaffold entries still produce approximately 128 sequences per step.

## 5. Reward definition

Configuration:

```text
configs/rl_configs.json
└── scoring_strategy
    ├── scoring_function
    └── diversity_filter
```

Implementation:

```text
data_preparation/scoring_strategy/standard_strategy.py
data_preparation/scoring_strategy/score_function.py
data_preparation/diversity_filters/no_filter_with_penalty.py
```

### 5.1 ST-gap score

For raw KA-GNN prediction `gap`:

```text
st_gap_score = 1 / (1 + max(gap, 0) / scale)
```

The current `scale` is 1.0. A smaller gap produces a score closer to 1. Invalid molecules and failed predictions receive 0.

### 5.2 Charge score

For one decoration:

| Charge pattern | Score |
|---|---:|
| both positive and negative formal charges | 1.0 |
| only one nonzero charge sign | 0.5 |
| no formal charge | 0.0 |

For multiple decorations:

| Total molecular formal charge | Score |
|---|---:|
| zero | 0.0 |
| nonzero even integer | 1.0 |
| nonzero odd integer | 0.5 |

### 5.3 Decoration-symmetry score

Decorations are compared using Morgan fingerprints with radius 2 and 2048 bits.

- identical decorations receive 1.0;
- four-decoration layouts use positional pairing and cluster-size rules;
- six-decoration layouts compare `(0,3)`, `(1,4)`, and `(2,5)`;
- eight-decoration layouts compare `[0,1,4,5]`, `[2,3,6,7]`, and their sub-pairs.

Possible scores are 1.0, 0.5, 0.25, and 0.0. The exact contract is implemented by `_decoration_pair_reward()` in `score_function.py`.

### 5.4 Weighted reward

Component order:

```text
st_gap_score
charge_score
symmetry_score
```

Current reward:

```text
reward =
    (0.1 × st_gap_score
   + 0.3 × charge_score
   + 0.6 × symmetry_score)
    / (0.1 + 0.3 + 0.6)
```

### 5.5 Ring penalty

If any decoration fragment contains more than three RDKit rings:

```text
reward = 0
decoration_ring_penalty = 0
```

Otherwise, `decoration_ring_penalty=1`.

### 5.6 Novelty and duplicate penalty

The current `NoFilterWithPenalty` behavior is:

- duplicate canonical SMILES within a batch receive reward 0;
- SMILES already present in diversity memory receive reward 0;
- new molecules receive `novelty=1`;
- only new molecules with final reward at least 0.77 are stored.

`bucket_size=25` and `minsimilarity=0.4` are parsed but are not used by this exact-match filter.

## 6. DAP update

Implementation:

```text
data_preparation/learning_strategy/dap_strategy.py
data_preparation/learning_strategy/base_learning_strategy.py
```

Loss:

```text
negative_critic_nll = -critic_nll
negative_actor_nll  = -actor_nll

augmented_nll = negative_critic_nll + sigma × reward
loss = mean((augmented_nll - negative_actor_nll)²)
```

The current `sigma` is 120. Only actor parameters are optimized.

`run_rl.py` exports diversity memory and W&B metrics but does not automatically save the updated actor checkpoint. `pretrained_models/rl/best.pt` is the startup checkpoint.

## 7. Model and checkpoint index

| Model | Training/creation script | Parameter source | Current checkpoint |
|---|---|---|---|
| Empty DecoratorModel | `data_preparation/create_model.py` | CLI defaults in `parse_args()` | `pretrained_models/empty_model/decorator_model.pt` |
| DecoratorModel prior | `data_preparation/train_model.py` | CLI parsers in `train_model.py` and `collect_stats_from_model.py` | `pretrained_models/rl/best.pt` |
| Three-output KA-GNN | `data_preparation/prediction_model/rl_compatible_2025/main.py` | `data_preparation/prediction_model/rl_compatible_2025/config/c_path.yaml` | `data_preparation/prediction_model/pretrained_models/best.pth` |
| Ten-output KA-GNN | `data_preparation/prediction_model/main.py` | `data_preparation/prediction_model/config/c_path.yaml` | `data_preparation/prediction_model/runs_2026/*/best.pth` |
| RL actor | `data_preparation/run_rl.py` | `configs/rl_configs.json` | initialized from `pretrained_models/rl/best.pt` |
| Frozen critic/prior | loaded by `data_preparation/run_rl.py` | `configs/rl_configs.json` | `pretrained_models/rl/best.pt` |

Prediction export:

```text
data_preparation/prediction_model/output_data_label.py
```

Prediction plots:

```text
data_preparation/prediction_model/plot_pred_vs_true.py
```

## 8. Data

### 8.1 Prior data

```text
data/randomized_smiles/000.smi ... 004.smi
data/valid.smi
```

### 8.2 Predictor data

Three-output profile:

```text
data_preparation/prediction_model/rl_compatible_2025/data/dft.csv
```

Ten-output profile:

```text
data_preparation/prediction_model/data/dft.csv
data_preparation/prediction_model/data/processed/dft.pth
```

If `data/processed/dft.pth` exists, `main.py` reuses it and does not rebuild graphs or split the dataset. Move the cache to a backup path when the CSV, features, force field, or split ratios change.

Large duplicated intermediate datasets, W&B caches, and every historical `best_epoch*.pth` are not stored. Final representative checkpoints and experiment outputs are included.

## 9. Repository layout

```text
SDPD/
├── configs/
├── data/
├── data_preparation/
│   ├── create_model.py
│   ├── train_model.py
│   ├── run_rl.py
│   ├── random_sample.py
│   ├── visualize.py
│   ├── visualize_smiles_conversion.py
│   ├── models/
│   ├── learning_strategy/
│   ├── scoring_strategy/
│   ├── diversity_filters/
│   └── prediction_model/
│       ├── main.py
│       ├── rl_compatible_2025/
│       ├── pretrained_models/
│       ├── runs_2026/
│       ├── logs_2026/
│       ├── predictions_2026/
│       └── plots_2026/
├── pretrained_models/
├── draw_picture/
├── rl_runs/
├── AGENT_INTERFACE.md
├── AGENT_INTERFACE_EN.md
├── README_CN.md
└── README_EN.md
```

## 10. Existing results

```text
rl_runs/20251014-113340/
rl_runs/pic16_est_trend/
rl_runs/diversity/
rl_runs/hit_count/
rl_runs/total_score_trend/
```

All 11 original scripts under `draw_picture/` are retained. The extended
predictor also has `data_preparation/prediction_model/plot_pred_vs_true.py`,
and `data_preparation/visualize.py` renders molecules from an RL CSV as SVG.

| Analysis | Script | Input/configuration | Purpose |
|---|---|---|---|
| total-score trend | `draw_picture/total_score_trend.py` | `configs/total_score_trend.json` | cumulative top-N mean `total_score` by step |
| diversity per step | `draw_picture/diversity_per_step.py` | `configs/div_per_step.json` | step-wise Morgan-fingerprint IntDiv1/IntDiv2 |
| hit count | `draw_picture/hit_count.py` | `configs/hit_count.json` | cumulative molecules satisfying ST-gap, charge, and symmetry thresholds |
| estimator/ST-gap trend | `draw_picture/est_trend.py` | `configs/est_trend.json` | cumulative smallest top-N mean `st_gap_raw` |
| radar | `draw_picture/radar.py` | `configs/radar.json` | diversity, uniqueness, validity, and decoration metrics |
| novelty raincloud | `draw_picture/raincloud.py` | `configs/raincloud.json` or CLI | Tanimoto novelty relative to a reference library |
| molecule ring distribution | `draw_picture/ring_number.py` | CSV and CLI | RDKit ring-count distribution of complete molecules |
| decoration ring distribution | `draw_picture/decoration_ring_numbers.py` | CSV and CLI | ring-count distribution of scaffold decorations |
| ST-gap distribution | `draw_picture/st_gap_distribution.py` | CSV and CLI | smoothed `st_gap_raw` distribution |
| molecular-space t-SNE | `draw_picture/tsne.py` | `configs/tsne.json` or CLI | Morgan fingerprint + PCA + t-SNE comparison |
| three-output DFT joint plot | `draw_picture/dft_prediction.py` | legacy label/prediction CSV | S1, T1, and gap scatter plots with marginal histograms/KDE |
| extended predicted-vs-true | `data_preparation/prediction_model/plot_pred_vs_true.py` | `predictions_2026/*.csv` | auto-detected energy, ST/MST-gap, and fosc plots |
| RL molecule depictions | `data_preparation/visualize.py` | RL CSV containing `SMILES` | one SVG file per valid molecule |
| SMILES-conversion comparison | `data_preparation/visualize_smiles_conversion.py` | `.smi` file and CLI | side-by-side original/RDKit-converted molecules |

These commands use the RL CSV files already present in the repository:

```bash
python draw_picture/total_score_trend.py
python draw_picture/diversity_per_step.py
python draw_picture/hit_count.py
python draw_picture/est_trend.py
python draw_picture/radar.py

python draw_picture/ring_number.py \
  rl_runs/pic16_est_trend/diversity_memory_1.csv \
  --smiles-column SMILES \
  --output rl_runs/pic16_est_trend/ring_number_distribution.png

python draw_picture/decoration_ring_numbers.py \
  rl_runs/pic16_est_trend/diversity_memory_1.csv \
  --decor-column Scaffold \
  --output rl_runs/pic16_est_trend/decoration_ring_distribution.png

python draw_picture/st_gap_distribution.py \
  rl_runs/pic16_est_trend/diversity_memory_1.csv \
  --st-gap-column st_gap_raw \
  --output rl_runs/pic16_est_trend/st_gap_distribution.png

python data_preparation/visualize.py \
  rl_runs/20251014-113340/diversity_memory.csv \
  --column SMILES \
  --limit 40 \
  --size 300
```

Extended-predictor plotting example:

```bash
python data_preparation/prediction_model/plot_pred_vs_true.py \
  --csv data_preparation/prediction_model/predictions_2026/test_dft_new30prediction.csv \
  --out-dir data_preparation/prediction_model/plots_2026/plotsnew30
```

`configs/raincloud.json` and `configs/tsne.json` currently reference the large
`data/train/merged_smiles.csv` training library, which is not stored in the
repository. Point the JSON at a local reference library, or use the included
DFT data through the CLI:

```bash
python draw_picture/raincloud.py \
  --reference-csv data_preparation/prediction_model/dft/Photosensitizers_DA_DAD_merged.csv \
  --csv rl_runs/pic16_est_trend/diversity_memory_1.csv \
  --label RL \
  --step-range 50 499 \
  --output rl_runs/pic16_est_trend/novelty_raincloud.png

python draw_picture/tsne.py \
  --csv data_preparation/prediction_model/dft/Photosensitizers_DA_DAD_merged.csv \
  --label DFT \
  --csv rl_runs/pic16_est_trend/diversity_memory_1.csv \
  --label RL \
  --max-samples 2000 \
  --output rl_runs/pic16_est_trend/tsne.png
```

`draw_picture/dft_prediction.py` expects the legacy columns
`s1_label/s1_pred`, `t1_label/t1_pred`, and `gap_label/gap_pred`. Use
`plot_pred_vs_true.py` for the extended CSV files. Update relative paths in the
corresponding JSON whenever result directories move. Run plotting commands from
the repository root.

## 11. Environment

### 11.1 Recommended runtime

- Operating system: Linux x86_64.
- Python: 3.10 is recommended. The pinned NumPy 1.24.3, SciPy 1.10.1, and
  PyTorch 2.4.1 combination should not be moved directly to Python 3.12/3.13.
- GPU: the current DecoratorModel explicitly creates CUDA tensors. Prior
  training, RL, and random sampling therefore require an available NVIDIA
  GPU/CUDA runtime. KA-GNN can fall back to CPU, but conformer and graph
  construction will be slow.
- PyTorch/DGL: the DGL build must match PyTorch 2.4.1 and the local CUDA
  runtime.

Use an isolated Conda environment:

```bash
conda create -n sdpd python=3.10 -y
conda activate sdpd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the generic `dgl` entry in `requirements.txt` selects an incompatible build,
uninstall it and install the matching CPU or CUDA wheel using DGL's official
installation selector. For GPU execution, also select a PyTorch 2.4.1 build
compatible with the installed NVIDIA driver.

### 11.2 Pinned core versions

| Package | Version |
|---|---:|
| PyTorch | 2.4.1 |
| NumPy | 1.24.3 |
| Pandas | 2.0.3 |
| RDKit | 2024.3.5 |
| SciPy | 1.10.1 |
| scikit-learn | 1.3.2 |
| NetworkX | 3.1 |
| PyYAML | 6.0.2 |
| W&B | 0.21.0 |

The complete project dependency list is in `requirements.txt`.
`environment-freeze-original.txt` records the complete original pip snapshot
for comparison. Some entries contain machine-specific `file://` build paths, so
that snapshot is not intended as a portable installation file.

### 11.3 Post-install checks

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import dgl, rdkit; print(dgl.__version__, rdkit.__version__)"
python -c "import pandas, scipy, sklearn, yaml, wandb; print('dependencies OK')"
```

Main dependencies include:

- PyTorch
- RDKit
- DGL
- JARVIS tools
- NumPy and Pandas
- Matplotlib, Seaborn, and PtitPrince
- Weights & Biases

`graph_path.py` generates three-dimensional conformers and applies MMFF. This operation may fail for some molecules and is substantially slower than a two-dimensional fingerprint calculation.

## 12. GitHub and Git LFS

The two DecoratorModel files are approximately 95 MB each. Use Git LFS:

```bash
git lfs install
git lfs track "*.pt" "*.pth" "*.ckpt"
git add .gitattributes
git add .
git commit -m "Add SDPD workflow"
git push
```

## 13. Current implementation boundaries

1. `run_rl.py` does not automatically save the actor after RL updates.
2. `KAGnnGapPredictor` currently fixes its runtime checkpoint path inside the class; changing JSON `model_path` alone does not change the loaded file.
3. The default three-output profile uses the ST-gap head; the extended profile also provides MST-gap and S1_fosc heads.
4. Scaffold configuration accepts a list; file-based scaffold loading is not implemented.
5. `NoFilterWithPenalty` performs exact canonical-SMILES duplicate filtering; `bucket_size` and `minsimilarity` do not affect this filter.
6. QED and SA implementations remain available in `score_function.py`, but the current `use_kan=true` branch uses ST gap, charge, and symmetry.
7. Relative paths are resolved from the process working directory. Start commands from the repository root.
8. `random_sample.py` does not propagate the JSON W&B object; use `WANDB_MODE=disabled` when required.
