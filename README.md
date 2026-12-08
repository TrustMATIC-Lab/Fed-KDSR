[Uploading README.md…]()
# Fed-KDSR

**Federated Class-Incremental Bearing Fault Diagnosis with Knowledge Distillation and Source-Aware Replay**

[中文说明](README_zh.md)

Fed-KDSR is a federated class-incremental learning framework for bearing fault diagnosis. It combines a shared temporal convolutional network (TCN), client-local residual paths, task-entry knowledge distillation, and source-aware replay. A local adapter can further refine each client's diagnostic features.

## Code

Download [Fed_KDSR_code.zip](Fed_KDSR_code.zip) from this repository and extract it. The archive contains the implementation, experiment configurations, data preparation tools, evaluation scripts, and detailed documentation.

```bash
python3 -m zipfile -e Fed_KDSR_code.zip Fed_KDSR_code
cd Fed_KDSR_code
```

After extraction, see `README.md` for the environment and experiment commands, `data_preparation/README.md` for dataset preparation, and `evaluation/README.md` for checkpoint loading and evaluation.

## Model weights

Download the three archives from [Fed-KDSR Model Weights — v1.0.0](https://github.com/TrustMATIC-Lab/Fed-KDSR/releases/tag/v1.0.0):

| Archive | Contents |
| --- | --- |
| `main_ablation_weights.zip` | Fed-KDSR and two ablation variants: 36 final checkpoints. |
| `federated_baselines_weights.zip` | FedAvg-ER, FedCLASS, Re-Fed-CB, and FedProK-ER-CB: 48 final checkpoints. |
| `local_baselines_weights.zip` | Local-only ER and LwF-CIL: 24 final checkpoints, each with four client models. |

Each archive is organized by method, scenario, and random seed and contains a `MANIFEST.json`. The released files retain the model states and metadata needed for terminal evaluation; they are not full training-resume checkpoints.

## Experiments

Experiments use four continual diagnosis scenarios constructed from the PU and HUST bearing datasets, with seeds 42, 43, and 44. The code archive includes the proposed method, ordinary-herding and local-path-removal ablations, four federated baselines, and two local-only baselines.

PU results use client-local validation; HUST results use strict fixed validation. The local-only methods evaluate four individual models on a common validation cohort; Fed-KDSR uses the corresponding client's local path. See the documentation inside the code archive for the configuration and evaluation details.

## Getting started

1. Download and extract the code archive.
2. Prepare the PU and HUST datasets using `data_preparation/README.md`.
3. Set up the environment using `environment.yml` and follow the extracted `README.md`.
4. Download the relevant weights from the release and follow `evaluation/README.md`, or run the experiment commands to train models.

The paper's terminal checkpoints and code are provided for evaluation and reproduction. The portable evaluation scripts have been checked with synthetic inputs; compare resulting metrics with the paper's reported evaluation protocol when using the datasets.
