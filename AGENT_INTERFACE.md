整理日期：2026-07-25。

# SDPD 模型、参数与 RL 自动化接口

本文档面向需要读取、配置或修改 SDPD 的智能体。项目全称为
**Scaffold-Driven Photosensitizer Discovery**，仓库地址为
[https://github.com/letsgo-2/SDPD.git](https://github.com/letsgo-2/SDPD.git)。

## 1. 路径和修改约定

- 本文所有路径均相对于 Git 仓库根目录。
- 所有 RL、采样和绘图命令从仓库根目录运行。
- 两个 KA-GNN `main.py` 必须从各自所在目录运行，因为它们把配置路径固定为
  `./config/c_path.yaml`。
- JSON/YAML 是可修改的参数入口；`.pt`、`.pth` 是二进制 checkpoint，不应直接编辑。
- 修改 JSON 后运行 `python -m json.tool <file>`；修改 Python 后运行
  `python -m compileall -q data_preparation draw_picture`。
- 不要在路径前添加其他父目录名称。

## 2. 模型注册表

| ID | 模型/角色 | 创建或训练入口 | 当前参数入口 | 当前 checkpoint |
|---|---|---|---|---|
| `decorator_empty` | 空 DecoratorModel；词表和随机初始化网络容器 | `data_preparation/create_model.py` | 该脚本的 CLI | `pretrained_models/empty_model/decorator_model.pt` |
| `decorator_prior` | 已训练 prior；RL actor/critic 的初始化模型 | `data_preparation/train_model.py` | 该脚本的 CLI | `pretrained_models/rl/best.pt` |
| `kagnn_3out` | S1、T1、ST-gap 三输出预测器 | `data_preparation/prediction_model/rl_compatible_2025/main.py` | `data_preparation/prediction_model/rl_compatible_2025/config/c_path.yaml` | `data_preparation/prediction_model/pretrained_models/best.pth` |
| `kagnn_10out` | S1、T1～T6、ST-gap、MST-gap、S1_fosc 十输出预测器 | `data_preparation/prediction_model/main.py` | `data_preparation/prediction_model/config/c_path.yaml` | `data_preparation/prediction_model/runs_2026/*/best.pth` |
| `rl_actor` | DAP 中被 Adam 更新的 DecoratorModel | `data_preparation/run_rl.py` | `configs/rl_configs.json` | 启动时读取 `pretrained_models/rl/best.pt` |
| `rl_critic` | DAP 中冻结的 prior | `data_preparation/run_rl.py` | `configs/rl_configs.json` | `pretrained_models/rl/best.pt` |

`run_rl.py` 当前只定期写出 `diversity_memory.csv`，不会自动保存更新后的
actor checkpoint。因此 `pretrained_models/rl/best.pt` 表示启动模型，不表示某次
RL 结束后的 actor。

## 3. 空 DecoratorModel 接口

### 3.1 作用

`data_preparation/create_model.py` 完成两件事：

1. 从训练集和验证集建立 scaffold vocabulary 与 decoration vocabulary，固定 token
   到整数索引的映射。
2. 创建随机初始化的 DecoratorModel 并连同词表一起保存。

它没有经过最大似然训练，不计算 reward，也不应直接作为正式 RL actor/critic。
训练数据、词表或模型维度改变时，应重新创建空模型，再重训 prior。

### 3.2 实际网络结构

实现位于 `data_preparation/models/decorator.py`：

- encoder：双向 LSTM；
- decoder：单向 LSTM；
- encoder 与 decoder 均为 3 层、hidden size 512；
- token embedding 维度实际等于 `layer_size=512`；
- decoder 使用 scaled dot-product attention；
- dropout 为 0；
- 最大生成序列长度为 256。

CLI 中 `--embedding-layer-size` 当前默认 256，但脚本没有把该值传给网络；实际
embedding 维度由 `--layer-size` 控制。`--layer-normalization` 也会被解析，但当前
构造代码没有使用它。智能体不要只修改这两个参数并假定网络结构已经改变；要使它们
生效必须同步修改 `create_model.py` 和 `models/decorator.py`。

### 3.3 当前创建参数

| CLI | 当前默认值 | 有效性 |
|---|---:|---|
| `--input-smiles-path` | `./data/randomized_smiles/000.smi` | 有效 |
| `--validation-smiles-path` | `./data/valid.smi` | 有效 |
| `--output-model-path` | `./pretrained_models/empty_model` | 有效；无后缀时添加 `.pt` |
| `--num-layers` | 3 | 有效 |
| `--layer-size` | 512 | 有效，同时决定 embedding/hidden size |
| `--embedding-layer-size` | 256 | 已解析，当前未接入构造函数 |
| `--dropout` | 0 | 有效 |
| `--layer-normalization` | true | 已解析，当前未接入构造函数 |
| `--max-sequence-length` | 256 | 有效 |
| `--scaffold-vocab-output` | `./pretrained_models/empty_model/scaffold_tokens.txt` | 有效 |
| `--decoration-vocab-output` | `./pretrained_models/empty_model/decoration_tokens.txt` | 有效 |

重建命令：

```bash
python data_preparation/create_model.py \
  --input-smiles-path data/randomized_smiles/000.smi \
  --validation-smiles-path data/valid.smi \
  --output-model-path pretrained_models/empty_model/decorator_model.pt
```

## 4. DecoratorModel prior 训练接口

### 4.1 数据

```text
data/randomized_smiles/000.smi
data/randomized_smiles/001.smi
data/randomized_smiles/002.smi
data/randomized_smiles/003.smi
data/randomized_smiles/004.smi
data/valid.smi
```

每行是制表符分隔的 `scaffold<TAB>decoration`。训练目录中的 `.smi` 文件按文件名
排序并循环使用。

### 4.2 当前训练参数

| CLI | 当前默认值 |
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

补充的代码常量：

- optimizer：Adam；
- scheduler：StepLR；
- early-stopping patience：6 次连续 validation loss 不改善；
- 最佳模型：时间戳目录内的 `best.pt`；
- epoch checkpoint：`<prefix>.<epoch>.pt`；
- 恢复状态：`<prefix>.<epoch>.state.pt`。

训练命令：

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

训练完成后，显式选择最佳 prior：

```bash
cp pretrained_models/<训练时间戳>/best.pt pretrained_models/rl/best.pt
```

actor 和 critic 必须使用兼容词表与相同网络结构。更换词表后，不能继续使用旧
checkpoint。

## 5. KA-GNN 三输出训练接口

### 5.1 路径和输出契约

```text
训练入口  data_preparation/prediction_model/rl_compatible_2025/main.py
配置文件  data_preparation/prediction_model/rl_compatible_2025/config/c_path.yaml
CSV       data_preparation/prediction_model/rl_compatible_2025/data/dft.csv
splitter  data_preparation/prediction_model/rl_compatible_2025/utils_kan/splitters.py
图构建    data_preparation/prediction_model/rl_compatible_2025/utils_kan/graph_path.py
缓存      data_preparation/prediction_model/rl_compatible_2025/data/processed/dft.pth
```

输出索引：

```text
0 = S1
1 = T1
2 = ST Gap
```

### 5.2 当前 YAML 参数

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

模型构造常量：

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

可选的模型名映射：

| YAML `model_select` | Python 类 | profile 内的源文件 |
|---|---|---|
| `ka_gnn` | `KA_GNN` | `model/ka_gnn.py` |
| `ka_gnn_two` | `KA_GNN_two` | `model/ka_gnn.py` |
| `mlp_sage` | `MLPGNN` | `model/mlp_sage.py` |
| `mlp_sage_two` | `MLPGNN_two` | `model/mlp_sage.py` |
| `kan_sage` | `KANGNN` | `model/kan_sage.py` |
| `kan_sage_two` | `KANGNN_two` | `model/kan_sage.py` |

源文件路径均以当前 predictor profile 目录为基准。当前选择是 `ka_gnn`。

运行命令：

```bash
cd data_preparation/prediction_model/rl_compatible_2025
mkdir -p data/processed
python main.py
cd ../../..
```

`main.py` 会无条件把 `args.config` 设为 `./config/c_path.yaml`，因此传入另一个
`--config` 不会生效。自动修改参数时应编辑上面的 YAML。

如果 CSV、特征、force field 或 split ratio 改变，应先把旧缓存移动到备份路径，
再运行训练，避免复用旧图和旧 split。

## 6. KA-GNN 十输出训练接口

### 6.1 路径和输出契约

```text
训练入口  data_preparation/prediction_model/main.py
配置文件  data_preparation/prediction_model/config/c_path.yaml
CSV       data_preparation/prediction_model/data/dft.csv
splitter  data_preparation/prediction_model/utils_kan/splitters.py
图构建    data_preparation/prediction_model/utils_kan/graph_path.py
缓存      data_preparation/prediction_model/data/processed/dft.pth
```

输出索引：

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

### 6.2 当前 YAML 参数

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

模型构造常量与三输出模型相同，但 `label_dim=7`、`target_dim=10`。最佳 checkpoint
按 test ST-gap head MAE 与 test MST-gap head MAE 的综合选择指标保存。

训练 loss：

```text
total_loss =
    seven_energy_L1
  + ST_head_consistency
  + mst_gap_weight     × MST_head_consistency
  + mst_gap_sup_weight × MST_head_vs_true
  + fosc_sup_weight    × S1_fosc_head_vs_true
```

运行命令：

```bash
cd data_preparation/prediction_model
python main.py
cd ../..
```

该 `main.py` 同样无条件使用 `./config/c_path.yaml`。自动修改训练参数时直接编辑
该 YAML，不要只传 `--config`。

### 6.3 已保存 checkpoint

```text
data_preparation/prediction_model/runs_2026/20260517-231244/best.pth
data_preparation/prediction_model/runs_2026/20260518-010118/best.pth
data_preparation/prediction_model/runs_2026/20260518-143423/best.pth
data_preparation/prediction_model/runs_2026/20260518-163038/best.pth
data_preparation/prediction_model/runs_2026/20260518-185443/best.pth
```

对应日志位于 `data_preparation/prediction_model/logs_2026/`，推理 CSV 位于
`predictions_2026/`，图位于 `plots_2026/`。

## 7. RL 配置接口

唯一主配置文件：

```text
configs/rl_configs.json
```

### 7.1 当前完整参数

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

### 7.2 自动修改键映射

| 目的 | 文件 | JSON pointer / 键 | 类型 |
|---|---|---|---|
| 更换 actor | `configs/rl_configs.json` | `/actor` | 相对路径字符串 |
| 更换 critic | 同上 | `/critic` | 相对路径字符串 |
| 更换母核 | 同上 | `/scaffolds` | SMILES 字符串数组 |
| RL 步数 | 同上 | `/n_steps` | 正整数 |
| actor 学习率 | 同上 | `/learning_rate` | 正浮点数 |
| 每步采样量 | 同上 | `/batch_size` | 正整数 |
| scaffold 随机化 | 同上 | `/randomize_scaffolds` | 布尔值 |
| DAP 强度 | 同上 | `/learning_strategy/parameters/sigma` | 非负浮点数 |
| 开关 KA-GNN reward | 同上 | `/scoring_strategy/scoring_function/use_kan` | 布尔值 |
| ST/电荷/对称性权重 | 同上 | `/scoring_strategy/scoring_function/weights` | 长度 3 的数值数组 |
| ST-gap 归一化尺度 | 同上 | `/scoring_strategy/scoring_function/scale` | 大于 0 |
| 无效值分数 | 同上 | `/scoring_strategy/scoring_function/invalid_value` | 浮点数 |
| memory 录入阈值 | 同上 | `/scoring_strategy/diversity_filter/minscore` | 浮点数 |
| W&B 模式 | 同上 | `/wandb/mode` | `online`、`offline` 或 `disabled` |

`weights` 的顺序是稳定接口：

```text
index 0 = st_gap
index 1 = charge_score
index 2 = symmetry_score
```

不要交换顺序。总 reward 会除以启用权重之和。

### 7.3 predictor checkpoint 路径的当前行为

JSON 的 `model_path` 会进入 scoring 配置，但
`data_preparation/prediction_model/kagnn_gap_predictor.py` 当前在类内部把实际路径
固定为：

```text
./data_preparation/prediction_model/pretrained_models/best.pth
```

因此只修改 JSON `/scoring_strategy/scoring_function/model_path` 不会切换权重。
当前安全切换方法是备份并替换上面的 `best.pth`。如果要恢复可配置行为，应修改
`KAGnnGapPredictor.__init__()`，让相对 `model_path` 以仓库根目录解析，并同时删除
硬编码赋值。

### 7.4 三输出与十输出运行契约

当前 `KAGnnGapPredictor` 按以下规则构造模型：

```text
label_dim = checkpoint.args.label_dim（无该字段时 dft 默认 2）
target_dim = label_dim + 1
ST head index = label_dim
```

它对应三输出 checkpoint。十输出 checkpoint 保存 `label_dim=7`、`target_dim=10`
和三个辅助 head。要让同一包装器可靠读取十输出 checkpoint，至少应把
`target_dim` 改为优先读取 checkpoint：

```python
target_dim = int(
    args.get(
        "target_dim",
        label_dim + (int(args.get("dft_extra_heads", 1)) if is_dft else 0),
    )
)
self._gap_index = label_dim if is_dft else max(0, target_dim - 1)
```

ST reward 仍读取 index 7；如要把 MST 或 fosc 纳入 reward，应显式读取 index 8/9，
新增有名字的 component，并同步扩展 `weights` 契约和本文档。不能只替换十输出
checkpoint 而保持 `target_dim=label_dim+1`。

## 8. 当前 reward 精确定义

实现：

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

当前 `scale=1.0`。图构建或预测失败时 raw gap 为 NaN，最终 component 使用
`invalid_value=0.0`。

### 8.2 charge component

单 decoration：

```text
同时出现正、负形式电荷 -> 1.0
只出现正或负形式电荷   -> 0.5
无形式电荷             -> 0.0
```

多 decoration：

```text
完整分子总形式电荷 = 0       -> 0.0
完整分子总形式电荷为非零偶数 -> 1.0
完整分子总形式电荷为非零奇数 -> 0.5
```

### 8.3 symmetry component

`score_function.py::_decoration_pair_reward()` 使用 radius=2、2048-bit Morgan
fingerprint，并针对 3、4、6、8 个 decoration 使用位置配对规则。可能返回
`0.0`、`0.25`、`0.5` 或 `1.0`。修改规则时不要改变函数输入的 `|`
分隔 decoration 契约。

### 8.4 weighted reward、ring penalty 和 novelty

```text
base_reward =
    (0.1 × st_gap_score
   + 0.3 × charge_score
   + 0.6 × symmetry_score)
    / (0.1 + 0.3 + 0.6)
```

- 任一 decoration 的 RDKit ring 数量大于 3 时，reward 直接置 0。
- 同 batch 已出现或 diversity memory 已存在的 canonical SMILES，reward 置 0。
- 只有最终 reward `>=0.77` 的新分子进入 memory。
- `bucket_size=25` 和 `minsimilarity=0.4` 会被解析，但
  `NoFilterWithPenalty` 当前不使用二者。

当 `use_kan=false` 时，代码切换到 QED/SA 两分量分支，此时 `weights` 只读取前两项，
默认接口为 QED、SA。

## 9. DAP 更新接口

实现：

```text
data_preparation/learning_strategy/dap_strategy.py
data_preparation/learning_strategy/base_learning_strategy.py
```

公式：

```text
negative_critic_nll = -critic_nll
negative_actor_nll  = -actor_nll
augmented_nll       = negative_critic_nll + sigma × reward
loss                = mean((augmented_nll - negative_actor_nll)^2)
```

当前 `sigma=120`。critic 被设为 eval 且全部参数 `requires_grad=False`；Adam 只接收
actor 参数，学习率为 `0.0001`。

## 10. RL 最终运行流程

启动：

```bash
python data_preparation/run_rl.py \
  --config configs/rl_configs.json \
  --seed 42
```

精确流程：

1. `load_raw_config()` 读取 JSON。
2. `build_configuration()` 建立 RL、scoring、diversity、DAP 配置。
3. 创建 `rl_runs/<YYYYMMDD-HHMMSS>/`。
4. actor 以 train 模式、critic 以 eval 模式读取 checkpoint。
5. 如果配置只有一个 scaffold，`_double_single_scaffold_hack()` 将 scaffold 复制为
   两份并把单次循环 batch 从 128 改为 64；`SampleModel` 对两个 scaffold 各采样
   64 条，总量仍约 128。
6. `SampleModel` 去除 attachment point 编号并从 actor 采样 decoration。
7. `join_joined_attachments()` 将 scaffold 与 decoration 拼成完整分子。
8. `StandardScoringStrategy` 计算 ST gap、电荷、对称性、ring penalty。
9. `NoFilterWithPenalty` 对重复分子置零，并把高于阈值的新分子写入 memory。
10. `LikelihoodEvaluation` 重新计算 actor likelihood。
11. `DAPStrategy` 计算 frozen critic likelihood、augmented likelihood 和 loss。
12. Adam 更新 actor。
13. W&B 记录 loss、score、component、validity、uniqueness 和 memory 指标。
14. 每 10 step 以及最终结束时覆盖写出
    `rl_runs/<时间戳>/diversity_memory.csv`。

运行前必须检查：

- actor/critic checkpoint 存在且词表兼容；
- scaffold attachment point 数量和 decoration 训练格式兼容；
- predictor checkpoint 输出契约与包装器一致；
- 从仓库根目录启动；
- 当前 DecoratorModel 内部显式使用 CUDA tensor，正式 prior/RL 运行需要可用 CUDA
  环境，除非先完成 device-agnostic 改造。

## 11. 数据和结果接口

| 用途 | 路径 |
|---|---|
| prior train | `data/randomized_smiles/*.smi` |
| prior validation | `data/valid.smi` |
| three-output predictor CSV | `data_preparation/prediction_model/rl_compatible_2025/data/dft.csv` |
| extended predictor CSV | `data_preparation/prediction_model/data/dft.csv` |
| extended graph/split cache | `data_preparation/prediction_model/data/processed/dft.pth` |
| DFT source tables | `data_preparation/prediction_model/dft/` |
| DFT construction material | `data_preparation/prediction_model/gaosidft/` |
| RL result | `rl_runs/<timestamp>/diversity_memory.csv` |
| saved RL examples | `rl_runs/20251014-113340/`, `rl_runs/pic16_est_trend/` |
| extended inference CSV | `data_preparation/prediction_model/predictions_2026/` |
| extended prediction plots | `data_preparation/prediction_model/plots_2026/` |

缓存规则：只要 `data/processed/dft.pth` 存在，predictor `main.py` 就不会重新读取
CSV、重建图或重新切分。更改 CSV、encoder、force field、split ratio 后，应先移动
对应缓存，再训练。

## 12. 运行环境接口

```text
推荐系统      Linux x86_64
推荐 Python  3.10
PyTorch      2.4.1
GPU 要求     当前 prior 训练、RL、随机采样需要 NVIDIA CUDA
DGL          必须选择与 PyTorch 2.4.1/CUDA 匹配的 build
主依赖       requirements.txt
环境快照     environment-freeze-original.txt（只用于比对，不是可移植安装文件）
```

安装：

```bash
conda create -n sdpd python=3.10 -y
conda activate sdpd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

当前 `models/decorator.py` 与 `models/model.py` 存在显式 `.cuda()` 调用。自动化智能体
不能把 CPU-only 环境视为完整 RL 可运行环境；如需支持 CPU，必须先完成统一 device
传递改造并做 prior sampling、likelihood 和 RL 回归测试。

## 13. 绘图接口

原有 `draw_picture/` 下 11 个脚本均保留：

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

当前可直接使用已保存 RL CSV 的命令：

```bash
python draw_picture/total_score_trend.py
python draw_picture/diversity_per_step.py
python draw_picture/hit_count.py
python draw_picture/est_trend.py
python draw_picture/radar.py
```

各自的 JSON 位于 `configs/`。`raincloud.json` 和 `tsne.json` 引用了未保存的
`data/train/merged_smiles.csv`，自动运行前必须将该路径改为可用参考库。十输出
预测 CSV 使用：

```bash
python data_preparation/prediction_model/plot_pred_vs_true.py \
  --csv data_preparation/prediction_model/predictions_2026/test_dft_new30prediction.csv \
  --out-dir data_preparation/prediction_model/plots_2026/plotsnew30
```

`draw_picture/dft_prediction.py` 只识别旧三输出列名
`gap_label/gap_pred`；不要把十输出 `st_gap_pred_head` CSV 直接传给它。

RL CSV 中分子的独立 SVG 可用：

```bash
python data_preparation/visualize.py \
  rl_runs/20251014-113340/diversity_memory.csv \
  --column SMILES \
  --limit 40
```

`data_preparation/visualize_smiles_conversion.py` 用于并排检查原始 SMILES 与
RDKit canonical/random 转换结果，输入输出位置通过 CLI 指定。

## 14. 最小安全修改流程

### 14.1 只改 RL reward

1. 编辑 `configs/rl_configs.json` 的 `weights`、`scale`、`minscore` 或 `sigma`。
2. 保持 `weights=[ST, charge, symmetry]`。
3. 校验 JSON。
4. 用较小的 `n_steps` 做 smoke run。
5. 确认新目录中的 `diversity_memory.csv` 列包含
   `st_gap,charge_score,symmetry_score,st_gap_raw,decoration_ring_penalty,novelty,total_score`。

### 14.2 重训 prior

1. 必要时用 `create_model.py` 重建词表/空模型。
2. 用 `train_model.py` 训练并依据 validation loss 选择 `best.pt`。
3. 将选定 checkpoint 放到 `pretrained_models/rl/best.pt`。
4. actor 和 critic 同步更新到兼容 checkpoint。

### 14.3 重训 predictor

1. 选择三输出或十输出 profile。
2. 编辑该 profile 自己的 `config/c_path.yaml`。
3. 数据或 split 改变时移动旧 processed cache。
4. 从 profile 目录运行 `python main.py`。
5. 保存 `best.pth`、配置和日志。
6. 切换 runtime checkpoint 时同步检查 `target_dim` 与 ST head index。

### 14.4 修改 Python reward 组件

1. 在 `score_function.py` 返回有名字的 component array。
2. 在 `standard_strategy.py` 明确 component 顺序。
3. 同步修改 JSON `weights` 长度与本接口文档。
4. 确认 `diversity_memory.csv` 写出了新 component。
5. 更新依赖该列的 `draw_picture/` 脚本和绘图 JSON。

## 15. 静态验证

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

完整运行验证还需要安装 `requirements.txt`，并确保 PyTorch、DGL、CUDA 版本匹配。
