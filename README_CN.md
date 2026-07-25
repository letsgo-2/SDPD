整理日期：2026-07-25。

# SDPD：Scaffold-Driven Photosensitizer Discovery

项目全称：**Scaffold-Driven Photosensitizer Discovery**。

GitHub：[https://github.com/letsgo-2/SDPD.git](https://github.com/letsgo-2/SDPD.git)

语言：[中文](README_CN.md) | [English](README_EN.md)

智能体接口：[中文](AGENT_INTERFACE.md) | [English](AGENT_INTERFACE_EN.md)

SDPD 使用 scaffold-conditioned DecoratorModel、KA-GNN 性质预测器和 DAP 强化学习进行光敏剂分子发现。仓库包含 prior 训练、三输出和十输出 KA-GNN 训练、reward、RL、采样、数据与结果分析代码。

## 1. 当前工作流概览

```text
scaffold（固定共轭母核）
        │
        ▼
DecoratorModel actor ──生成──> decoration
        │                          │
        │                          ▼
        │                 scaffold + decoration
        │                          │
        │                          ▼
        │                    完整分子 SMILES
        │                          │
        │         ┌────────────────┼────────────────┐
        │         ▼                ▼                ▼
        │    KA-GNN ST gap       电荷评分        decoration 对称性
        │         └────────────────┼────────────────┘
        │                          ▼
        │                    加权总 reward
        │                          │
        │                          ▼
        │               ring penalty + novelty penalty
        │                          │
        ▼                          ▼
actor likelihood <──── DAP augmented likelihood ─── critic/prior likelihood
```

当前的 actor 和 critic 从同一个 checkpoint 初始化：

```text
pretrained_models/rl/best.pt
```

训练过程中 critic 被冻结，actor 通过 DAP loss 更新。

## 2. 从零开始构建整个系统

这个系统包含三个相互独立但按接口连接的模型/阶段：

```text
阶段 A：建立并训练 DecoratorModel prior
阶段 B：建立并训练 KA-GNN 性质预测器
阶段 C：prior + predictor + reward → RL
```

仓库提供两种 KA-GNN 输出接口：

1. `rl_compatible_2025/`：三输出运行接口，输出 S1、T1、ST gap。
2. `data_preparation/prediction_model/main.py`：十输出扩展接口，输出 S1、T1～T6、ST gap、MST gap 和 S1_fosc，并保存相应 checkpoint、日志、预测结果和图片。

### 第 0 步：安装环境

```bash
git clone https://github.com/letsgo-2/SDPD.git
cd SDPD
pip install -r requirements.txt
```

DGL 必须选择与本机 PyTorch/CUDA 对应的版本。安装完成后，后续命令都从本目录根目录开始。

### 第 1 步：准备 scaffold-decoration 数据

仓库已经提供可以直接训练 prior 的数据：

```text
data/randomized_smiles/000.smi ... 004.smi
data/valid.smi
```

每行格式是：

```text
scaffold<TAB>decoration
```

所以复现实有系统时可以直接进入第 2 步。

如果从新的 sliced molecule 数据重新生成 randomized SMILES，可以使用：

```text
data_preparation/train_valid_split.py
data_preparation/create_randomized_smiles.py
data_preparation/create_randomized_smiles_multi_process.py
```

其中 `train_valid_split.py` 负责按 Murcko scaffold 分开训练和验证分子；`create_randomized_smiles*.py` 负责产生随机化 scaffold-decoration 表达。它们的输入路径需要通过命令行显式指定。

### 第 2 步：创建空 DecoratorModel

执行：

```bash
python data_preparation/create_model.py \
  --input-smiles-path data/randomized_smiles/000.smi \
  --validation-smiles-path data/valid.smi \
  --output-model-path pretrained_models/empty_model/decorator_model.pt
```

“空 DecoratorModel”有两个作用：

1. 从训练和验证数据建立 scaffold vocabulary 与 decoration vocabulary，固定 token 到整数索引的映射。
2. 根据配置创建带 attention 的 encoder-decoder LSTM 网络，并保存随机初始化参数。

它相当于 prior 训练的“模型骨架和词表容器”。它还没有通过最大似然学习分子分布，因此：

- 它不是训练完成的 prior。
- 它不参与 reward 计算。
- 它不应直接作为正式 RL 的 actor/critic。
- 后续 `train_model.py` 必须从它开始训练，或者从已有已训练 checkpoint 恢复。

仓库已经带有一份创建好的空模型：

```text
pretrained_models/empty_model/decorator_model.pt
```

因此复现实有系统时可以不重新执行这一步；重新创建主要用于更换训练数据、词表或 LSTM 结构。

### 第 3 步：训练 DecoratorModel prior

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

这一步对 scaffold-decoration 序列做最大似然训练。脚本按时间戳创建目录，并以 validation loss 选择 `best.pt`。

训练结束后，将选定的 prior 放到 RL 配置引用的位置：

```bash
cp pretrained_models/<训练时间戳>/best.pt \
   pretrained_models/rl/best.pt
```

当前配置让 actor 和 critic 都从该文件初始化。RL 启动后：

- critic 冻结，代表 prior 分布约束。
- actor 可训练，向高 reward 分子分布移动。

如果直接运行当前参数，可以使用仓库已有的：

```text
pretrained_models/rl/best.pt
```

### 第 4A 步：训练三输出运行接口 KA-GNN

要重训三输出 ST-gap predictor，使用 `rl_compatible_2025` profile：

```bash
cd data_preparation/prediction_model/rl_compatible_2025
mkdir -p data/processed
python main.py
cd ../../..
```

该训练路线使用：

```text
输入数据：
data_preparation/prediction_model/rl_compatible_2025/data/dft.csv

标签：
S1、T1、ST Gap

输出维度：
3
```

第一次运行会重新构建分子图并生成：

```text
data_preparation/prediction_model/rl_compatible_2025/data/processed/dft.pth
```

训练结果位于该目录下的 `runs/`。选择 `best.pth` 后，将它复制到运行时 predictor 读取的位置：

```bash
cp data_preparation/prediction_model/rl_compatible_2025/runs/dft/<参数目录>/<时间戳>/iter-1/best.pth \
   data_preparation/prediction_model/pretrained_models/best.pth
```

替换前建议备份仓库自带的 checkpoint。这个三输出模型由默认 `kagnn_gap_predictor.py` 接口读取。

### 第 4B 步：训练十输出扩展 KA-GNN

十输出训练入口是：

```text
data_preparation/prediction_model/main.py
```

运行：

```bash
cd data_preparation/prediction_model
python main.py
cd ../..
```

配置：

```text
data_preparation/prediction_model/config/c_path.yaml
```

当前数据：

```text
data_preparation/prediction_model/data/dft.csv
```

当前模型输出：

```text
S1, T1, T2, T3, T4, T5, T6,
ST Gap, MST Gap, S1_fosc
```

训练 loss 同时包含：

- 七个能量标签的主监督。
- ST head 与 `S1-T1` 的一致性。
- MST head 与 `min(S1-Ti)` 的一致性。
- MST head 对真实 MST gap 的监督。
- S1_fosc head 对真实振子强度的监督。

这些项的权重在 `config/c_path.yaml` 设置。当前为：

```text
mst_gap_weight     = 0.1
mst_gap_sup_weight = 0.2
fosc_sup_weight    = 100
```

十输出代码和产物保存在：

```text
data_preparation/prediction_model/
├── main.py
├── config/c_path.yaml
├── data/dft.csv
├── data/processed/dft.pth
├── gaosidft/                    # 当前小数据集构建来源及脚本
├── dft/                         # DFT 数据整理来源
├── runs_2026/                   # 5 个代表性 best.pth
├── logs_2026/                   # 训练日志
├── predictions_2026/            # train/valid/test 推理结果
└── plots_2026/                  # predicted-vs-true 图
```

已保存实验的对应关系：

| 目录 | 日志/阶段 | 日志中的最佳选择 MAE |
|---|---|---:|
| `20260517-231244` | `train_dft.log`，旧大数据两能级/单 gap | 0.1445 |
| `20260518-010118` | `train_newdft.log`，七能量 + ST/MST 初版 | 0.35258 |
| `20260518-143423` | `addtruemst.log`，加入真实 MST 监督 | 0.37215 |
| `20260518-163038` | `addfoscmst.log`，加入 MST 与 fosc | 0.31338 |
| `20260518-185443` | `addfoscmst2.log`，第二组 MST/fosc 测试 | 0.33529 |

这些 checkpoint 均位于 `runs_2026/<目录>/best.pth`。其中
`20260518-163038` 是当前 948 条数据实验中 ST/MST 综合选择指标最好的一组；
三输出与十输出 checkpoint 具有不同的输出层结构，不能只替换权重而不切换接口。选择十输出 profile 时，需要同步设置 `kagnn_gap_predictor.py` 的 `target_dim=10`，并按 `label_dim`、`label_dim+1`、`label_dim+2` 映射 ST、MST 和 fosc head。

RL reward 代码位于：

```text
configs/rl_configs.json
data_preparation/scoring_strategy/standard_strategy.py
data_preparation/scoring_strategy/score_function.py
data_preparation/diversity_filters/no_filter_with_penalty.py
data_preparation/learning_strategy/dap_strategy.py
```

需要区分：`main.py` 中的 loss 是训练 KA-GNN predictor 的监督学习 loss；
`score_function.py` 中的 reward 才是 RL 每一步给生成分子打分的函数。

### 第 5 步：设置 scaffold 和 reward

编辑：

```text
configs/rl_configs.json
```

至少确认：

- `actor` 和 `critic` 指向训练好的 prior。
- `scaffolds` 是要装饰的共轭母核。
- `model_path` 与实际 predictor 记录一致。
- `weights`、`scale`、`sigma` 和 diversity `minscore` 符合实验目标。

当前 predictor 路径仍在代码中硬编码，因此更换 checkpoint 时必须把文件放到：

```text
data_preparation/prediction_model/pretrained_models/best.pth
```

### 第 6 步：启动 RL

```bash
python data_preparation/run_rl.py \
  --config configs/rl_configs.json \
  --seed 42
```

每一步依次执行：

1. actor 针对 scaffold 采样 decoration。
2. 拼接完整分子并验证 SMILES。
3. KA-GNN 预测 ST gap。
4. 计算 ST gap、电荷、对称性和 ring penalty。
5. diversity filter 对重复分子置零。
6. DAP 用 reward 更新 actor，critic 保持冻结。
7. 记录 W&B 指标并定期导出 diversity memory。

### 第 7 步：分析结果

RL 输出：

```text
rl_runs/<时间戳>/diversity_memory.csv
```

纯采样输出：

```text
random_sampling_results.csv
```

使用 `draw_picture/` 和 `configs/` 中的脚本/配置绘制 total score、diversity、hit count、ST gap trend、ring number 和 radar 图。

## 3. 最重要的启动脚本

所有命令都应当在本目录根目录下运行，也就是：

```bash
cd SDPD
```

### 3.1 启动强化学习

主启动脚本是：

```text
data_preparation/run_rl.py
```

运行命令：

```bash
python data_preparation/run_rl.py \
  --config configs/rl_configs.json \
  --seed 42
```

默认输出到：

```text
rl_runs/<YYYYMMDD-HHMMSS>/diversity_memory.csv
```

程序还会把逐 step 指标发送到 Weights & Biases。若只想本地运行，可以在 `configs/rl_configs.json` 的 `wandb` 中加入：

```json
{
  "mode": "disabled"
}
```

### 3.2 不更新模型，只进行随机采样

启动脚本：

```text
data_preparation/random_sample.py
```

命令：

```bash
python data_preparation/random_sample.py \
  --config configs/rl_configs.json \
  --seed 42 \
  --rl-steps-before-sampling 0
```

主要输出：

```text
random_sampling_results.csv
diversity_memory.csv
```

如果设置 `--rl-steps-before-sampling N`，脚本会先在内存中执行 N 个 RL warm-up step，再用更新后的 actor 采样。

`random_sample.py` 当前构建配置时会丢弃 JSON 中的 `wandb` 字段，但随后仍会初始化默认 W&B run。若要禁用它，建议使用环境变量：

```bash
WANDB_MODE=disabled python data_preparation/random_sample.py \
  --config configs/rl_configs.json \
  --seed 42
```

## 4. RL 配置与当前参数

所有主要参数都集中在：

```text
configs/rl_configs.json
```

当前配置摘要：

| 参数 | 当前值 | 含义 |
|---|---:|---|
| `actor` | `./pretrained_models/rl/best.pt` | 被优化的生成模型 |
| `critic` | `./pretrained_models/rl/best.pt` | 冻结的 prior/critic |
| `n_steps` | 1000 | RL 更新步数 |
| `learning_rate` | 0.0001 | actor 的 Adam 学习率 |
| `batch_size` | 128 | 每步总采样规模 |
| `randomize_scaffolds` | false | 是否随机化 scaffold SMILES |
| `sigma` | 120 | reward 对 augmented likelihood 的放大系数 |
| `output_dir` | `./rl_runs` | 结果根目录 |
| `use_kan` | true | 使用 KA-GNN ST gap predictor |
| reward weights | `[0.1, 0.3, 0.6]` | ST gap、电荷、对称性权重 |
| `scale` | 1.0 | ST gap 归一化尺度 |
| `invalid_value` | 0.0 | 无效分子/预测失败时的分数 |
| diversity `minscore` | 0.77 | 加入 diversity memory 的最低总分 |

当前 scaffold 也直接写在该 JSON 的 `scaffolds` 列表中。代码目前只实现了列表形式，尚未实现从 scaffold 文件路径加载。

当配置中只有一个 scaffold 时，`run_rl.py` 会复制该 scaffold，并将单 scaffold batch size 从 128 调整为 64；两个相同 scaffold 各生成 64 条，最终每步仍然约为 128 条。

## 5. Reward 在哪里设置

Reward 参数入口：

```text
configs/rl_configs.json
└── scoring_strategy
    ├── scoring_function
    └── diversity_filter
```

Reward 实现：

```text
data_preparation/scoring_strategy/standard_strategy.py
data_preparation/scoring_strategy/score_function.py
data_preparation/diversity_filters/no_filter_with_penalty.py
```

### 5.1 ST gap 分数

KA-GNN 的原始预测记为 `gap`，当前归一化方式是：

```text
st_gap_score = 1 / (1 + max(gap, 0) / scale)
```

当前 `scale=1.0`。gap 越小，分数越接近 1。预测失败或分子无效时分数为 0。

KA-GNN 包装器：

```text
data_preparation/prediction_model/kagnn_gap_predictor.py
```

当前实际加载的权重：

```text
data_preparation/prediction_model/pretrained_models/best.pth
```

这个路径目前也在 `kagnn_gap_predictor.py` 内部硬编码。因此，修改 JSON 的 `model_path` 不会改变实际加载文件；若要换模型，需要同步修改包装器。这是当前代码行为，而不是 README 约定。

### 5.2 电荷分数

对于单个 decoration：

| 分子电荷情况 | `charge_score` |
|---|---:|
| 同时存在正、负形式电荷 | 1.0 |
| 只存在一种非零形式电荷 | 0.5 |
| 没有形式电荷 | 0.0 |

对于多个 decoration：

| 完整分子总形式电荷 | `charge_score` |
|---|---:|
| 0 | 0.0 |
| 非零偶数 | 1.0 |
| 非零奇数 | 0.5 |

### 5.3 Decoration 对称性分数

每个 decoration 片段使用 Morgan fingerprint（radius=2，2048 bits）比较。

主要规则包括：

- 全部 decoration 相同：1.0。
- 4 个 decoration：按特定位置配对或簇大小给 1.0、0.5、0.25 或 0。
- 6 个 decoration：比较 `(0,3)`、`(1,4)`、`(2,5)` 三对，匹配 3/2/1/0 对时分别给 1.0/0.5/0.25/0。
- 8 个 decoration：按 `[0,1,4,5]` 和 `[2,3,6,7]` 两组及子配对规则给 1.0、0.5、0.25 或 0。

精确规则以 `score_function.py::_decoration_pair_reward()` 为准。

### 5.4 加权总分

三个主分量按如下顺序与配置权重对应：

```text
st_gap_score
charge_score
symmetry_score
```

当前总分：

```text
reward =
    (0.1 × st_gap_score
   + 0.3 × charge_score
   + 0.6 × symmetry_score)
    / (0.1 + 0.3 + 0.6)
```

当前权重之和正好为 1，因此数值上就是三项加权和。

### 5.5 Ring penalty

如果任意一个 decoration 片段的 RDKit ring 数量大于 3：

```text
reward = 0
decoration_ring_penalty = 0
```

否则 `decoration_ring_penalty=1`。

### 5.6 Novelty/diversity penalty

当前使用 `NoFilterWithPenalty`：

- 同一 batch 内重复的 canonical SMILES：reward 置 0。
- 已经存在于 diversity memory 的 SMILES：reward 置 0。
- 新分子的 `novelty=1`，重复分子的 `novelty=0`。
- 新分子只有在最终 reward 大于等于 `minscore=0.77` 时才写入 memory。

配置中的 `bucket_size=25` 和 `minsimilarity=0.4` 会被解析和保存，但当前 `NoFilterWithPenalty` 实现没有用这两个参数做 scaffold bucket 或相似度过滤。

## 6. DAP 强化学习更新

DAP 实现位于：

```text
data_preparation/learning_strategy/dap_strategy.py
data_preparation/learning_strategy/base_learning_strategy.py
```

当前 loss 为：

```text
negative_critic_nll = -critic_nll
negative_actor_nll  = -actor_nll

augmented_nll = negative_critic_nll + sigma × reward
loss = mean((augmented_nll - negative_actor_nll)²)
```

其中 `sigma=120`。critic 的参数被冻结，只有 actor 通过 Adam 更新。

需要特别注意：当前 `run_rl.py` 只导出 `diversity_memory.csv` 和 W&B 指标，并没有调用 `actor.save(...)`。因此一次 RL 运行结束后，不会自动生成新的 actor `.pt` 文件。目录中的：

```text
pretrained_models/rl/best.pt
```

是 RL 启动时加载的模型，而不是每次 `run_rl.py` 运行后的自动保存结果。

## 7. 各模块训练脚本与当前 checkpoint

### 7.1 创建空 DecoratorModel

脚本：

```text
data_preparation/create_model.py
```

仓库已经包含空模型：

```text
pretrained_models/empty_model/decorator_model.pt
```

如需重新创建：

```bash
python data_preparation/create_model.py \
  --input-smiles-path data/randomized_smiles/000.smi \
  --validation-smiles-path data/valid.smi \
  --output-model-path pretrained_models/empty_model/decorator_model.pt
```

该步骤从 scaffold-decoration 二元组建立 scaffold vocabulary 和 decoration vocabulary，再初始化 encoder-decoder DecoratorModel。

### 7.2 训练 DecoratorModel prior

脚本：

```text
data_preparation/train_model.py
```

推荐使用仓库内数据的命令：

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

训练脚本会创建时间戳目录，保存逐 epoch 模型，并根据 validation loss 保存 `best.pt`。

当前 RL 使用的已训练模型：

```text
pretrained_models/rl/best.pt
```

仓库保留运行所需的 `best.pt`，不包含重复的逐 epoch 历史 checkpoint。

### 7.3 训练 KA-GNN 性质预测模型

这里有两套明确分开的训练入口：

| 目标 | 训练入口 | 数据 | 输出 | 运行时接口 |
|---|---|---|---|---|
| 三输出 ST-gap predictor | `data_preparation/prediction_model/rl_compatible_2025/main.py` | 14,164 条 S1/T1/ST-gap 数据 | 3 维 | 默认 profile |
| 十输出扩展 predictor | `data_preparation/prediction_model/main.py` | 948 条七能量/MST/fosc 数据 | 10 维 | extended profile |

十输出训练入口：

```text
data_preparation/prediction_model/main.py
```

训练配置：

```text
data_preparation/prediction_model/config/c_path.yaml
```

训练命令：

```bash
cd data_preparation/prediction_model
python main.py
cd ../..
```

原始 DFT 数据：

```text
data_preparation/prediction_model/data/dft.csv
```

已经构图并按 scaffold 切分的缓存：

```text
data_preparation/prediction_model/data/processed/dft.pth
```

数据切分代码：

```text
data_preparation/prediction_model/utils_kan/splitters.py
```

图构建代码：

```text
data_preparation/prediction_model/utils_kan/graph_path.py
```

默认运行 profile 的 predictor：

```text
data_preparation/prediction_model/pretrained_models/best.pth
```

`main.py` 包含 7 个能量输出及 ST gap、MST gap、S1_fosc 三个辅助头。`rl_compatible_2025/main.py` 保存三输出接口；两个 profile 的 checkpoint 输出层不可混用。

可直接接 RL 的历史训练入口和数据位于：

```text
data_preparation/prediction_model/rl_compatible_2025/
├── main.py
├── config/c_path.yaml
├── data/dft.csv
├── model/
└── utils_kan/
```

训练新的预测模型时，结果默认写到：

```text
data_preparation/prediction_model/runs/<dataset>/<hyperparameters>/<timestamp>/iter-1/
├── best.pth
└── best_epoch*_mae*.pth
```

### 7.4 导出预测结果与画 predicted-vs-true 图

导出脚本：

```text
data_preparation/prediction_model/output_data_label.py
```

绘图脚本：

```text
data_preparation/prediction_model/plot_pred_vs_true.py
```

这些脚本主要用于验证性质预测模型，不参与每一步 RL 更新。

## 8. 数据说明

### 8.1 已复制的训练/验证数据

```text
data/randomized_smiles/
├── 000.smi
├── 001.smi
├── 002.smi
├── 003.smi
└── 004.smi

data/valid.smi
```

每行是用制表符分隔的：

```text
scaffold<TAB>decoration
```

多个 decoration 用 `|` 分隔。`[*]` 或带编号的 attachment point 表示 scaffold 和 decoration 的连接位置。

### 8.2 已复制的预测模型数据

```text
data_preparation/prediction_model/data/dft.csv
data_preparation/prediction_model/data/processed/dft.pth
```

`dft.pth` 已经包含分子图和 train/valid/test split。只要该缓存存在，`main.py` 就不会重新读取 CSV 或重新切分。修改 CSV、force field 或 split 比例后若想重建缓存，应先把旧缓存移到备份位置。

### 8.3 没有复制的超大数据

仓库未包含以下非必要大体积中间数据：

- 数百 MB 的 merged SMILES。
- 约 500 MB 的 validation randomized SMILES。
- 预测模型的 `.pth.bak` 大备份。
- W&B 本地缓存。
- 多组逐 epoch prior checkpoint。
- 每次改善产生的全部 `best_epoch*.pth`。五次实验最终的
  `best.pth`、日志、预测 CSV 和代表性图片已经复制到 `runs_2026/`、
  `logs_2026/`、`predictions_2026/` 和 `plots_2026/`。

## 9. 代码目录说明

```text
SDPD/
├── configs/
│   ├── rl_configs.json              # RL/reward 主配置
│   └── *.json                       # 结果绘图配置
├── data/
│   ├── randomized_smiles/           # prior 训练集
│   └── valid.smi                    # prior 验证集
├── data_preparation/
│   ├── create_model.py              # 创建空 DecoratorModel
│   ├── train_model.py               # 训练 DecoratorModel prior
│   ├── run_rl.py                    # RL 主入口
│   ├── random_sample.py             # 纯采样/可选 RL warm-up
│   ├── collect_stats_from_model.py  # prior 训练评估
│   ├── visualize.py                 # 把 RL CSV 中的分子渲染为 SVG
│   ├── visualize_smiles_conversion.py # SMILES 转换前后对照图
│   ├── models/                      # DecoratorModel、dataset、采样和 likelihood
│   ├── learning_strategy/           # DAP loss
│   ├── scoring_strategy/            # reward
│   ├── diversity_filters/           # novelty/repetition penalty
│   ├── configurations/              # 配置 dataclass
│   ├── dto/                         # 采样结果 DTO
│   ├── utils/                       # SMILES/scaffold 工具
│   └── prediction_model/
│       ├── main.py                  # 十输出 KA-GNN 训练
│       ├── rl_compatible_2025/      # 可直接接 RL 的三输出训练快照
│       ├── pretrained_models/       # 当前 RL 使用的 KA-GNN
│       ├── runs_2026/               # 十输出实验 checkpoint
│       ├── logs_2026/               # 训练日志
│       ├── predictions_2026/        # 推理 CSV
│       └── plots_2026/              # 预测图
├── pretrained_models/
│   ├── empty_model/decorator_model.pt
│   └── rl/best.pt
├── draw_picture/                    # RL 结果分析和绘图
├── rl_runs/                         # 已有 RL/随机采样结果
├── requirements.txt
└── README.md
```

## 10. 已有 RL 结果

仓库包含以下 `rl_runs/` 示例结果：

```text
rl_runs/20251014-113340/
├── diversity_memory.csv
├── images/
└── ring_number_distribution.png

rl_runs/pic16_est_trend/
├── diversity_memory.csv
├── diversity_memory_1.csv
├── random_sampling_results.csv
└── est_trend.png

rl_runs/diversity/
rl_runs/hit_count/
rl_runs/total_score_trend/
```

结果绘图代码位于 `draw_picture/`。原有 11 个绘图脚本均已保留；另有
`data_preparation/prediction_model/plot_pred_vs_true.py` 用于十输出预测器结果，
`data_preparation/visualize.py` 用于把 RL CSV 中的分子批量渲染为 SVG。

| 图或分析 | 脚本 | 输入/配置 | 作用 |
|---|---|---|---|
| total score 趋势 | `draw_picture/total_score_trend.py` | `configs/total_score_trend.json` | 每一步累计已见分子的 top-N `total_score` 均值 |
| diversity per step | `draw_picture/diversity_per_step.py` | `configs/div_per_step.json` | 按 step 计算 Morgan fingerprint 的 IntDiv1/IntDiv2 |
| hit count | `draw_picture/hit_count.py` | `configs/hit_count.json` | 统计同时满足 ST gap、电荷和对称性阈值的累计命中数 |
| estimator/ST gap 趋势 | `draw_picture/est_trend.py` | `configs/est_trend.json` | 每一步累计最小 top-N `st_gap_raw` 均值 |
| radar | `draw_picture/radar.py` | `configs/radar.json` | 比较 diversity、uniqueness、validity 和 decoration 指标 |
| novelty raincloud | `draw_picture/raincloud.py` | `configs/raincloud.json` 或 CLI | 相对参考分子库的 Tanimoto novelty 分布 |
| 分子环数分布 | `draw_picture/ring_number.py` | CSV + CLI | 完整分子的 RDKit ring-count 分布 |
| decoration 环数分布 | `draw_picture/decoration_ring_numbers.py` | CSV + CLI | scaffold 各 decoration 的 ring-count 分布 |
| ST-gap 分布 | `draw_picture/st_gap_distribution.py` | CSV + CLI | `st_gap_raw` 的平滑分布 |
| 分子空间 t-SNE | `draw_picture/tsne.py` | `configs/tsne.json` 或 CLI | Morgan fingerprint + PCA + t-SNE 的数据集对比 |
| 三输出 DFT joint plot | `draw_picture/dft_prediction.py` | 旧式 label/pred CSV + CLI | S1、T1、gap 的散点、边际直方图和 KDE |
| 十输出 predicted-vs-true | `data_preparation/prediction_model/plot_pred_vs_true.py` | `predictions_2026/*.csv` | 自动识别 S1/T1～T6、ST/MST gap、fosc，并绘制单图和总图 |
| RL 分子二维图 | `data_preparation/visualize.py` | 含 `SMILES` 列的 RL CSV | 为每个有效分子输出独立 SVG |
| SMILES 转换对照图 | `data_preparation/visualize_smiles_conversion.py` | `.smi` + CLI | 并排检查原始与 RDKit 转换后的分子 |

以下命令直接使用仓库中已保存的 RL CSV：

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

十输出预测结果的绘图示例：

```bash
python data_preparation/prediction_model/plot_pred_vs_true.py \
  --csv data_preparation/prediction_model/predictions_2026/test_dft_new30prediction.csv \
  --out-dir data_preparation/prediction_model/plots_2026/plotsnew30
```

`configs/raincloud.json` 和 `configs/tsne.json` 当前把
`data/train/merged_smiles.csv` 作为训练集参考；该大型文件没有随仓库保存。可以把
JSON 中的 `csv` 改为自己的参考库，或用已保存的 DFT 数据通过 CLI 运行：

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

`draw_picture/dft_prediction.py` 使用旧三输出列名：
`s1_label/s1_pred`、`t1_label/t1_pred`、`gap_label/gap_pred`。十输出 CSV
应使用上面的 `plot_pred_vs_true.py`。移动或重命名结果目录后，需要同步修改绘图
JSON 中的相对路径。绘图命令都应从仓库根目录执行。

## 11. 环境

### 11.1 推荐运行环境

- 操作系统：Linux x86_64。
- Python：推荐 3.10。固定的 NumPy 1.24.3、SciPy 1.10.1 和
  PyTorch 2.4.1 组合不建议直接使用 Python 3.12/3.13。
- GPU：当前 DecoratorModel 内部显式创建 CUDA tensor，因此 prior 训练、RL 和
  随机采样需要可用的 NVIDIA GPU/CUDA。KA-GNN 训练和推理可以回退到 CPU，但
  三维构象与图构建会很慢。
- PyTorch/DGL：DGL build 必须与 PyTorch 2.4.1 及本机 CUDA 版本匹配。

推荐使用独立 Conda 环境：

```bash
conda create -n sdpd python=3.10 -y
conda activate sdpd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 `requirements.txt` 中的通用 `dgl` 没有选到适合本机 CUDA/PyTorch 的
build，应卸载该版本，并按照 DGL 官方安装选择器安装匹配的 CPU 或 CUDA wheel。
需要 GPU 时，也要确认安装的是与本机驱动兼容的 PyTorch 2.4.1 build。

### 11.2 固定的核心版本

| 软件包 | 版本 |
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

完整的项目依赖写在 `requirements.txt`。`environment-freeze-original.txt` 保存了
原环境的完整 pip 快照，适合用于比对；其中部分 `file://` 构建路径依赖原机器，
不建议直接把该快照作为跨机器安装文件。

### 11.3 安装后检查

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import dgl, rdkit; print(dgl.__version__, rdkit.__version__)"
python -c "import pandas, scipy, sklearn, yaml, wandb; print('dependencies OK')"
```

基础依赖包括：

- PyTorch
- RDKit
- DGL
- JARVIS tools
- NumPy/Pandas
- Matplotlib/Seaborn/PtitPrince
- Weights & Biases

KA-GNN 的 `graph_path.py` 会为每条 SMILES 构建三维构象并使用 MMFF；这一步可能失败，也明显慢于普通二维 fingerprint。

## 12. 上传 GitHub

两个 DecoratorModel 文件约为 95 MB，接近 GitHub 普通文件 100 MB 的限制。本目录提供 `.gitattributes`，建议使用 Git LFS：

```bash
git lfs install
git lfs track "*.pt" "*.pth" "*.ckpt"
git add .gitattributes
git add .
git commit -m "Add scaffold-decoration RL workflow"
git push
```

如果仓库没有安装 Git LFS，不建议直接提交这些 checkpoint。

## 13. 当前实现的已知边界

1. `run_rl.py` 不会自动保存 RL 更新后的 actor checkpoint。
2. `kagnn_gap_predictor.py` 当前硬编码 2025 predictor 路径，JSON `model_path` 不会覆盖它。
3. 默认三输出 profile 使用 ST gap head；十输出 profile 还提供 MST gap 和 S1_fosc head。
4. 配置只支持直接给出 scaffold 列表，文件式 scaffold 加载尚未实现。
5. `NoFilterWithPenalty` 只做精确 canonical SMILES 去重；`bucket_size` 和 `minsimilarity` 当前未参与计算。
6. 当前 reward 不包含 QED 和 SA。`score_function.py` 保留了 QED/SA 的备用实现，但 `use_kan=true` 时走 ST gap、电荷和对称性这条分支。
7. 相对路径都以运行命令时的当前目录为基准，因此应从本目录根目录启动脚本。
8. `random_sample.py` 当前不传递 JSON 中的 W&B 配置；可用 `WANDB_MODE=disabled` 控制其运行模式。
