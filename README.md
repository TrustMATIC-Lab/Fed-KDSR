# Evaluation and checkpoints

## Checkpoint loading

`load_checkpoint.py` reads original trusted terminal checkpoints for the main method, both ablations, four federated comparisons and two local baselines. It identifies the method-specific model field and checks that required local paths or four client models are present. This is an inspection/load interface: it does not by itself reconstruct a model or evaluate signals. The `load_native` function returns `(original_checkpoint, model_field_name)` so that native model builders can consume method-specific state.

```bash
python3 evaluation/load_checkpoint.py --checkpoint /path/to/checkpoint.pt \
  --method main --scenario hust_scheme1 --trust-checkpoint
```

Native checkpoints are pickle-based; use only checkpoints from trusted sources. Keep the full original checkpoint if you require resume or recorded task state. The main method needs its public state and its own client-local paths; local ER/LwF need all four independent client models. Different methods use different keys, so do not load a checkpoint into a backbone without its corresponding method builder.

## Local-only ER/LwF terminal evaluation

`evaluate_local.py` reconstructs the four local models and calls the native common-cohort evaluator. It accepts `--inspect-only` for metadata without signal access. Example for a PU ER checkpoint:

```bash
python3 evaluation/evaluate_local.py --method er --scenario pu_standard_cil5 --seed 42 \
  --checkpoint /path/to/checkpoint.pt --trust-checkpoint \
  --profile-dir /data/fed_kdsr/pu_profile/H1_MODERATE80 \
  --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
  --work-dir /data/fed_kdsr/local_er_eval_work \
  --output /data/fed_kdsr/local_er_eval.json --device cuda
```

Use `--method lwf` for LwF; HUST scenarios require `--hust-data-root` instead of PU paths. Use a new work directory and output filename for each evaluation. Evaluation requires the data and model dependencies described in the main README.

## Metrics

`metrics.py` computes BA, Macro-F1, minimum recall and accuracy from a long-form pooled confusion CSV with columns `true,pred,count`. Supply all active class names explicitly:

```bash
python3 evaluation/metrics.py --confusion confusion.csv --classes 0 1 2 3 4 5
```

Its `forgetting(matrix)` function computes final-stage average forgetting from a triangular task BA matrix in fractions. `summarize.py` computes mean and sample SD from seed 42/43/44 values. Apply these utilities to the native outputs with their original evaluation scope: in particular, average the four local-model metrics as the native local evaluator does rather than pool their confusion counts.

```bash
python3 evaluation/test_metrics.py
python3 evaluation/test_summarize.py
```

## Coverage

Checkpoint structure inspection has been exercised against the 108 recovered terminal files; this did not run inference. Portable signal evaluation is provided for local ER/LwF, PU/HUST Fed-KDSR/ablations, and four federated baselines. The native method packages also retain original evaluation and collection code. Historical-stage models, where not present, cannot be inferred from a final state alone; recorded task matrices support numerical analysis of the original curves.

## HUST Fed-KDSR and ablation final evaluation

`evaluate_hust_fed_kdsr.py` restores the original TCN public model, each client-local path, all four Private adapters and owner routes, then invokes the native HUST owned-validation function for both public-plus-local and personalized readouts. It uses the fixed HUST data preparation adapter and requires a new work directory and output path.

```bash
python3 evaluation/evaluate_hust_fed_kdsr.py \
  --scenario hust_scheme1 --variant main --seed 42 \
  --checkpoint /path/to/resume_state.pt --trust-checkpoint \
  --hust-data-root /data/HUST \
  --work-dir /data/fed_kdsr/eval_hust_main_42_work \
  --output /data/fed_kdsr/eval_hust_main_42.json --device cuda
```

Use `--variant herding` or `--variant no_stable` with the corresponding checkpoint. The original release, scenario, seed, optimizer and variant are checked against the stored version. The loader and both readouts have been exercised with recovered checkpoint states and synthetic signals; no real-signal evaluation was executed while organizing this repository. PU Fed-KDSR and four federated comparison evaluators are documented below.


## PU Fed-KDSR and ablations final evaluation

`evaluate_pu_fed_kdsr.py` reconstructs the shared TCN, cosine classifier, four local residual states and Private adapters. It produces the owner-routed shared and personalized final validation metrics.

```bash
python3 evaluation/evaluate_pu_fed_kdsr.py \
  --scenario pu_standard_cil5 --variant main --seed 42 \
  --checkpoint /path/to/s4_progress.pt --trust-checkpoint \
  --profile-dir /data/fed_kdsr/pu_profile/H1_MODERATE80 \
  --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
  --work-dir /data/fed_kdsr/eval_pu_main_work \
  --output /data/fed_kdsr/eval_pu_main.json --device cuda
```

The PU model restoration and both readouts for three variants were checked using the original seed42 checkpoint states and synthetic signals. This is not a real-signal metric reproduction.

## Federated comparison final evaluation

`evaluate_federated_baseline.py` restores the comparator model and evaluates its global model on the prepared common validation cohort. Specify a method from `fedavger`, `fedclass`, `refed_cb`, or `fedprok_er_cb`.

```bash
python3 evaluation/evaluate_federated_baseline.py \
  --method fedclass --scenario pu_standard_cil5 --seed 42 \
  --checkpoint /path/to/checkpoint.pt --trust-checkpoint \
  --profile-dir /data/fed_kdsr/pu_profile/H1_MODERATE80 \
  --cache-path /data/fed_kdsr/pu_cache/5a3734d529e69334/development/windows_float32.dat \
  --work-dir /data/fed_kdsr/eval_fedclass_work \
  --output /data/fed_kdsr/eval_fedclass.json --device cuda
```

HUST scenarios require `--hust-data-root` rather than PU inputs. All four baseline model architectures were checked against both PU and HUST scenario checkpoints for seed42; PU forward passes were exercised using synthetic signals. The new evaluation adapters have not been checked against paper results on real signals. Confirm cohort identity and compare output to original endpoint records before relying on a new evaluation.

