# Fed-KDSR

**Federated Class-Incremental Bearing Fault Diagnosis with Knowledge Distillation and Source-Aware Replay**

[English](#english) | [中文](#中文)

## English

This repository presents the PU dataset implementation of Fed-KDSR with seed 42. Fed-KDSR combines client-local residual paths, stage-entry knowledge distillation, source-aware replay, and a local adapter for federated class-incremental bearing fault diagnosis.

Two PU scenarios are provided: `pu_standard_cil5` (five stages) and `pu_industrial4` (four stages). Both use four clients, the TCN backbone, and seed 42.

### Repository files

| File | Purpose |
| --- | --- |
| `config.py` | PU scenarios, seed, training protocol, and public optimizer settings |
| `preprocess.py`, `native_preprocessing.py`, `REFERENCES.json` | PU signal preprocessing and cache construction |
| `dataset.py` | Client partitions, class-incremental stages, and data loading |
| `models.py`, `tcn_spec.py` | TCN, cosine classifier, client-local residual paths, and local adapter |
| `loss.py` | Classification and knowledge-distillation loss |
| `replay.py` | Memory quotas, source-aware selection, and old-class retention |
| `federated.py` | Client coordination and public-model aggregation |
| `train.py` | Training protocol and execution entry |
| `evaluate.py`, `global_evaluation.py` | Checkpoint evaluation and pooled metrics |
| `main.py` | Data preparation, training, and evaluation commands |
| `utils.py` | Seed, metric, and checkpoint utilities |
| `requirements.txt` | Python dependencies |

The root-level model, loss, replay, and aggregation modules make the method easy to inspect. Training runs the original implementation in `runtime/`; `vendor_pu/` provides the model components used by the evaluation entry.

### 1. Download the companion files

Download [Fed_KDSR_PU_seed42_assets.zip](https://github.com/TrustMATIC-Lab/Fed-KDSR/releases/latest/download/Fed_KDSR_PU_seed42_assets.zip) from the repository's Release and extract it **into the repository root**:

```bash
unzip Fed_KDSR_PU_seed42_assets.zip -d .
```

After extraction, the following directories appear alongside `main.py`:

```text
runtime/                  Original PU training runtime
vendor_pu/                PU model components used for evaluation
metadata/H1_MODERATE80/   Frozen PU window and normalization metadata
weights/main/
├── pu_standard_cil5/seed42/checkpoint.pt
└── pu_industrial4/seed42/checkpoint.pt
```

The checkpoints contain the public model, the states of four client-local residual paths, and the states of four local adapters for the final stage.

### 2. Set up the environment

The original experiments used Linux, Python 3.8.5, and PyTorch 2.3.1 with CUDA 11.8. For an equivalent CUDA environment:

```bash
conda create -n fed-kdsr python=3.8.5 -y
conda activate fed-kdsr
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### 3. Prepare PU data

Download the bearing data from the [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) and follow its terms of use. Extract the required MAT files under a common root, for example `/data/PUFull`. The paths should match the `relative_path` entries in `metadata/H1_MODERATE80/frozen_hardpu_development_window_manifest.csv`, such as `K001/N15_M07_F10_K001_1.mat`.

The preprocessing code reads the vibration channel, creates windows of 4,096 points, and constructs the normalized cache using the supplied window and normalization metadata. Set `--raw-root`, `--cache-root`, and `--audit-root` to your own paths:

```bash
python main.py prepare --mode preflight \
  --profile-dir metadata/H1_MODERATE80 \
  --raw-root /data/PUFull \
  --cache-root /data/fed_kdsr/pu_cache \
  --audit-root /data/fed_kdsr/pu_cache_audit

python main.py prepare --mode build \
  --profile-dir metadata/H1_MODERATE80 \
  --raw-root /data/PUFull \
  --cache-root /data/fed_kdsr/pu_cache \
  --audit-root /data/fed_kdsr/pu_cache_audit
```

The resulting cache path for these commands is:

```text
/data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat
```

### 4. Train Fed-KDSR

Run `preflight`, `smoke`, and `train` in order, using the same data and output paths. The example below runs PU Standard with seed 42:

```bash
set -e
for PHASE in preflight smoke train; do
  python main.py train \
    --scenario pu_standard_cil5 \
    --phase "$PHASE" \
    --profile-dir metadata/H1_MODERATE80 \
    --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
    --output-root /data/fed_kdsr/experiments \
    --device cuda
done
```

For PU Industrial-4, replace `pu_standard_cil5` with `pu_industrial4`. The main protocol is in `config.py`: 50 communication rounds per stage, five local epochs per round, 192 memory windows per client, and public SGD with learning rate 0.01, momentum 0.9, and weight decay 0.0001.

### 5. Evaluate the provided checkpoint

The following command evaluates the PU Standard checkpoint on the client-local validation partitions. It writes Shared and Personalized readouts, including balanced accuracy, macro-F1, minimum class recall, and accuracy:

```bash
python main.py evaluate \
  --scenario pu_standard_cil5 \
  --checkpoint weights/main/pu_standard_cil5/seed42/checkpoint.pt \
  --trust-checkpoint \
  --profile-dir metadata/H1_MODERATE80 \
  --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
  --work-dir /data/fed_kdsr/eval_standard_work \
  --output /data/fed_kdsr/eval_standard.json \
  --device cuda
```

For Industrial-4, use scenario `pu_industrial4`, its corresponding checkpoint path, and new work/output paths. Use `python main.py --help`, `python main.py prepare --help`, and `python main.py evaluate --help` for command options.

## 中文

本仓库提供 Fed-KDSR 在 PU 轴承数据集上的 seed 42 实现。方法结合客户端本地残差路径、阶段入口知识蒸馏、来源感知回放和本地适配器，完成联邦类增量轴承故障诊断。

代码包含两个 PU 场景：`pu_standard_cil5`（5 个阶段）和 `pu_industrial4`（4 个阶段），均使用 4 个客户端、TCN 骨干和 seed 42。

### 文件说明

| 文件 | 功能 |
| --- | --- |
| `config.py` | PU 场景、随机种子、训练协议及公共优化器参数 |
| `preprocess.py`、`native_preprocessing.py`、`REFERENCES.json` | PU 信号预处理和缓存构建 |
| `dataset.py` | 客户端数据划分、增量阶段和数据读取 |
| `models.py`、`tcn_spec.py` | TCN、余弦分类头、客户端本地残差路径和本地适配器 |
| `loss.py` | 分类损失和知识蒸馏损失 |
| `replay.py` | 记忆配额、来源感知选择和旧类记忆保留 |
| `federated.py` | 客户端协同与公共模型聚合 |
| `train.py` | 训练协议和执行入口 |
| `evaluate.py`、`global_evaluation.py` | 权重评估与汇总指标 |
| `main.py` | 数据准备、训练和评估统一入口 |
| `utils.py` | 随机种子、指标和权重辅助函数 |
| `requirements.txt` | Python 依赖 |

根目录的模型、损失、回放和聚合模块用于展示方法；训练调用 `runtime/` 中的原始实现，评估使用 `vendor_pu/` 中的模型组件。

### 1. 下载配套文件

从 Release 下载 [Fed_KDSR_PU_seed42_assets.zip](https://github.com/TrustMATIC-Lab/Fed-KDSR/releases/latest/download/Fed_KDSR_PU_seed42_assets.zip)，并**解压到仓库根目录**：

```bash
unzip Fed_KDSR_PU_seed42_assets.zip -d .
```

解压后将得到 `runtime/`、`vendor_pu/`、`metadata/H1_MODERATE80/` 和 `weights/`。其中两份权重分别对应 PU Standard 和 PU Industrial-4 的主算法 seed 42 终态，包含公共模型、4 个客户端的本地残差路径状态和本地适配器状态。

### 2. 安装环境

原实验环境为 Linux、Python 3.8.5 和 PyTorch 2.3.1（CUDA 11.8）：

```bash
conda create -n fed-kdsr python=3.8.5 -y
conda activate fed-kdsr
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### 3. 准备 PU 数据

从 [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter) 获取轴承数据，并遵循数据提供方的使用条款。将需要的 MAT 文件解压到统一目录，例如 `/data/PUFull`。文件相对路径应与 `metadata/H1_MODERATE80/frozen_hardpu_development_window_manifest.csv` 中的 `relative_path` 一致，例如 `K001/N15_M07_F10_K001_1.mat`。

预处理读取振动信号，生成长度为 4,096 的信号窗口，并根据配套元数据构建归一化缓存。将下面的路径替换为自己的路径：

```bash
python main.py prepare --mode preflight \
  --profile-dir metadata/H1_MODERATE80 \
  --raw-root /data/PUFull \
  --cache-root /data/fed_kdsr/pu_cache \
  --audit-root /data/fed_kdsr/pu_cache_audit

python main.py prepare --mode build \
  --profile-dir metadata/H1_MODERATE80 \
  --raw-root /data/PUFull \
  --cache-root /data/fed_kdsr/pu_cache \
  --audit-root /data/fed_kdsr/pu_cache_audit
```

使用上述路径时，生成的缓存文件为：

```text
/data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat
```

### 4. 训练 Fed-KDSR

使用相同的数据和输出路径，依次运行 `preflight`、`smoke` 和 `train`。以下为 PU Standard、seed 42 的示例：

```bash
set -e
for PHASE in preflight smoke train; do
  python main.py train \
    --scenario pu_standard_cil5 \
    --phase "$PHASE" \
    --profile-dir metadata/H1_MODERATE80 \
    --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
    --output-root /data/fed_kdsr/experiments \
    --device cuda
done
```

运行 PU Industrial-4 时，将场景改为 `pu_industrial4`。主要参数见 `config.py`：每阶段 50 轮通信、每轮本地训练 5 个 epoch、每客户端 192 个记忆窗口；公共模型使用 SGD，学习率为 0.01、动量为 0.9、权重衰减为 0.0001。

### 5. 评估提供的权重

以下命令在客户端本地验证集上评估 PU Standard 权重，输出 Shared 和 Personalized 两种读出，包括平衡准确率、宏平均 F1、最低类别召回率和准确率：

```bash
python main.py evaluate \
  --scenario pu_standard_cil5 \
  --checkpoint weights/main/pu_standard_cil5/seed42/checkpoint.pt \
  --trust-checkpoint \
  --profile-dir metadata/H1_MODERATE80 \
  --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
  --work-dir /data/fed_kdsr/eval_standard_work \
  --output /data/fed_kdsr/eval_standard.json \
  --device cuda
```

评估 Industrial-4 时，使用 `pu_industrial4` 场景、对应权重以及新的工作目录和输出文件。可以通过 `python main.py --help`、`python main.py prepare --help` 和 `python main.py evaluate --help` 查看参数。
