# Fed-KDSR: Federated Class-Incremental Bearing Fault Diagnosis

This repository organizes the TCN implementation, ablations and comparison methods used in the Fed-KDSR paper. The executed sources are preserved under `sources/`; `SOURCE_MANIFEST.json` binds copied files to the experiment archive. Dataset preparation and evaluation utilities live in `data_preparation/` and `evaluation/`.

## Paper experiments

Scenarios: `pu_standard_cil5`, `pu_industrial4`, `hust_scheme1`, `hust_scheme2`; seeds: 42, 43, 44. Main method and ablations: `main`, `herding`, `no_stable`. Federated baselines: `fedavger`, `fedclass`, `refed_cb`, `fedprok_er_cb`; local baselines: `local_er`, `local_lwf`.

PU results in the paper use client-local validation; HUST uses strict fixed validation. The local baselines evaluate four independent models on a common validation cohort and average model-level metrics. Fed-KDSR selects each sample owner's local path before aggregating counts. The separate PU CB local-test records are not the paper's validation table.

## Environment

The original main/ablation jobs recorded Linux, Python 3.8.5, PyTorch 2.3.1+cu118, NumPy 1.24.4, pandas 1.1.3 and SciPy 1.5.2 on NVIDIA RTX 4090. `environment.yml` records those versions; create it using `conda env create -f environment.yml` then `conda activate fed-kdsr-reproduce`. `requirements.txt` also lists NumPy, pandas, SciPy and h5py; install the appropriate CUDA-enabled PyTorch separately when using pip. Additional comparison-specific requirements are described in the original method folders.

## Data preparation

Follow [the data preparation guide](data_preparation/README.md) to obtain PU and HUST from their providers. The repository includes PU H1 profile metadata and native cache-rebuild code; it does not contain raw vibration signals or the normalized cache. The HUST workers build their own strict training-window cache from the dataset and included frozen partition files. Data locations are explicit command-line arguments.

## Run an experiment

`run_experiment.py` prints a command by default without running it. For example:

```bash
python3 run_experiment.py \
  --method main --scenario pu_standard_cil5 --seed 42 --phase preflight \
  --profile-dir /data/fed_kdsr/pu_profile/H1_MODERATE80 \
  --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
  --hust-data-root /data/HUST \
  --output-root /data/fed_kdsr/experiments
```

Replace paths with your own. Append `--execute` to run on Linux. For `main`, `herding`, and `no_stable`, run preflight, smoke and train in that order for each scenario and seed; the runner checks the identity-bound preflight and smoke receipts. It passes `configs/public_sgd.json` to the original worker. Each phase gets its own output directory.

For `fedavger`, `fedclass`, `refed_cb` and `fedprok_er_cb`, specify a scenario but omit `--seed`: a window covers seeds 42/43/44. For `local_er`, specify scenario and seed. `local_lwf` uses its native suite: omit both scenario and seed, run `--phase smoke` first (which includes preflight for all 12 configurations), then `--phase train`. Use `--help` for options.

## Checkpoints and evaluation

[The evaluation guide](evaluation/README.md) documents native checkpoint inspection, local ER/LwF evaluation and metrics. The original main, ablation and federated baseline evaluation code remains in their native source trees. Portable terminal-checkpoint evaluators are also provided for PU/HUST Fed-KDSR, ablations and the four federated baselines. Their models and synthetic paths were checked; the resulting metrics have not been compared with original results on real signals. Weights and results are not included in this code directory.

## Configuration

See [configuration guide](configs/README_CN.md) and `configs/`. Final public SGD for Fed-KDSR and both ablations is lr 0.01, momentum 0.9, weight decay 0.0001. The final shared-SGD protocol selects these values on PU Standard seed42, then applies them across scenarios. The native v4 README describes an earlier per-scenario selection procedure and is historical. Each federated baseline keeps its native optimizer and training budget. `public_sgd.json` is consumed by the new runner; other JSON files document contracts and do not override native code.

## Code checks

```bash
python3 verify_sources.py
python3 test_run_experiment.py
python3 evaluation/test_metrics.py
python3 evaluation/test_summarize.py
```

These are static, dispatch or synthetic tests and do not train or evaluate on real signals. Consult native source READMEs for method-specific execution details.


