#!/usr/bin/env python3
"""Inspect/evaluate a trusted local-only ER or LwF terminal checkpoint.

Use the paper's common-cohort evaluation and the native data/model builders.
No training is performed. Checkpoint deserialization requires explicit trust.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = {'pu_standard_cil5': 5, 'pu_industrial4': 4, 'hust_scheme1': 6, 'hust_scheme2': 6}


def load_checkpoint(path, method, scenario, seed, trusted):
    import torch
    if not trusted:
        raise ValueError('Native training checkpoints contain more than tensors; pass --trust-checkpoint only for files from a trusted source')
    try:
        state = torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        state = torch.load(str(path), map_location='cpu')
    identity = state.get('identity', {})
    for key, expected in [('method', method), ('scenario', scenario), ('seed', seed)]:
        if identity.get(key) != expected:
            raise ValueError('Checkpoint %s does not match requested %s' % (key, expected))
    if state.get('task') != STAGES[scenario] or state.get('stage') != 'task_start':
        raise ValueError('Checkpoint is not at the expected terminal task boundary')
    states = state.get('client_states', {})
    if set(states) != set(range(4)):
        raise ValueError('Expected four client states with integer keys 0..3')
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=('er', 'lwf'))
    parser.add_argument('--scenario', required=True, choices=tuple(STAGES))
    parser.add_argument('--seed', required=True, type=int, choices=(42, 43, 44))
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--trust-checkpoint', action='store_true', help='Allow loading the complete trusted original checkpoint')
    parser.add_argument('--inspect-only', action='store_true', help='Check checkpoint metadata without reading signal data')
    parser.add_argument('--profile-dir', default='')
    parser.add_argument('--cache-path', default='')
    parser.add_argument('--hust-data-root', default='')
    parser.add_argument('--work-dir', type=Path, help='New independent directory for data preparation audits')
    parser.add_argument('--output', type=Path, help='New JSON output file')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--torch-threads', type=int, default=4)
    args = parser.parse_args(argv)
    try:
        state = load_checkpoint(args.checkpoint, args.method, args.scenario, args.seed, args.trust_checkpoint)
    except ValueError as exc:
        parser.error(str(exc))
    report = {'method': args.method, 'scenario': args.scenario, 'seed': args.seed, 'clients': 4,
              'completed_stages': state['task'], 'checkpoint': str(args.checkpoint), 'signal_evaluation': False}
    if args.inspect_only:
        print(json.dumps(report, ensure_ascii=False, indent=2)); return 0
    if not args.work_dir or not args.output:
        parser.error('--work-dir and --output are required for evaluation')
    if args.scenario.startswith('pu_') and (not args.profile_dir or not args.cache_path):
        parser.error('PU requires --profile-dir and --cache-path')
    if args.scenario.startswith('hust_') and not args.hust_data_root:
        parser.error('HUST requires --hust-data-root')
    if args.work_dir.exists() or args.output.exists():
        parser.error('work directory and output must be new paths')
    import torch
    torch.set_num_threads(args.torch_threads)
    source = ROOT / 'sources' / ('local_er' if args.method == 'er' else 'local_lwf')
    sys.path.insert(0, str(source))
    from global_evaluation import evaluate_common
    from importlib import import_module
    data_module = import_module('data_pu' if args.scenario.startswith('pu_') else 'data_hust')
    args.phase = 'train'
    args.work_dir.mkdir(parents=True)
    data = data_module.prepare(args, args.work_dir)
    try:
        models = {}
        for client in range(4):
            model = data.make_model(args.seed)
            model.load_state_dict(state['client_states'][client], strict=True)
            models[client] = model
        metrics = evaluate_common(data, models, STAGES[args.scenario] - 1, args.device)
        report['signal_evaluation'] = True
        report['partition'] = 'local_validation' if args.scenario.startswith('pu_') else 'strict_fixed_validation'
        report['metrics'] = metrics
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as out:
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write('\n')
    finally:
        if hasattr(data, 'close'): data.close()
    print(json.dumps({'status': 'complete', 'output': str(args.output)})); return 0


if __name__ == '__main__':
    raise SystemExit(main())
