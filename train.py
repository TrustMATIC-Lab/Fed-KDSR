"""Run PU seed-42 Fed-KDSR using the original training implementation.

Training flow, for each class-incremental stage:
1. Freeze the stage-entry public and owner-specific Stable teacher snapshots.
2. In each round, train each client's public parameters and local Stable path
   on current samples and replay, using the frozen teacher for old classes.
3. Aggregate public model deltas according to each client's training-pool size;
   retain each client's Stable parameters locally.
4. Evaluate the Shared readout, train each client's Private adapter, evaluate
   the Personalized readout, and refresh the source-aware replay memory.

The actual client and stage logic remains in runtime/: run_pu.py binds the
teacher bank and client bridge, pu_local.py binds local states and Private
training, and the native run_s4 engine executes rounds and stage-end work.
The initial stage has no old-class teacher.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import config

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'runtime'
NATIVE = RUNTIME / 'sources/fed_kdsr/native'


def optimizer_config():
    return {'lr': float(config.LEARNING_RATE), 'momentum': float(config.MOMENTUM),
            'weight_decay': float(config.WEIGHT_DECAY)}


def validate_protocol():
    """Bind the documented constants to the locked PU training protocol."""
    reference = json.loads((NATIVE / 'PU_FROZEN_REFERENCE.json').read_text(encoding='utf-8-sig'))['42']['protocol']
    expected = {
        'rounds_per_task': config.COMMUNICATION_ROUNDS_PER_STAGE,
        'local_epochs': config.LOCAL_EPOCHS_PER_ROUND,
        'private_epochs_per_task': config.PRIVATE_EPOCHS_PER_STAGE,
        'memory_total': config.MEMORY_PER_CLIENT,
        'fedclass_alpha': config.ALPHA,
        'temperature_old': config.TEMPERATURE_OLD,
        'temperature_new': config.TEMPERATURE_NEW,
    }
    mismatch = [name for name, value in expected.items() if reference.get(name) != value]
    fixed = {'SEED': 42, 'CLIENTS': 4, 'WINDOW_LENGTH': 4096,
             'BATCH_SIZE': 64, 'EVAL_BATCH_SIZE': 256,
             'SCENARIOS': {'pu_standard_cil5': 5, 'pu_industrial4': 4}}
    mismatch += [name for name, value in fixed.items() if getattr(config, name) != value]
    if mismatch:
        raise ValueError('Settings differ from the native fixed PU protocol: ' + ', '.join(mismatch))
    values = optimizer_config()
    if not all(math.isfinite(v) for v in values.values()) or not (values['lr'] > 0 and 0 <= values['momentum'] < 1 and values['weight_decay'] >= 0):
        raise ValueError('Invalid public SGD values')
    return {'fixed_protocol': expected, 'public_optimizer': values}


def native_runner():
    spec = importlib.util.spec_from_file_location('fed_kdsr_native_runner', str(RUNTIME / 'run_experiment.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def supported_platform():
    return os.name == 'posix'


def worker_command(args, optimizer_path):
    runner = native_runner()
    # Namespace uses the original runner's public API. HUST is never selected.
    args.method = 'main'
    args.seed = config.SEED
    args.hust_data_root = '.'
    command = runner.command(args)
    index = command.index('--optimizer-config')
    command[index + 1] = str(optimizer_path)
    return runner, command


def run(args):
    if args.scenario not in config.SCENARIOS:
        raise ValueError('Unknown PU scenario: ' + args.scenario)
    if args.torch_threads < 1:
        raise ValueError('torch-threads must be positive')
    # The worker runs with runtime/ as its working directory, so resolve user
    # paths before forwarding them and before native receipt validation.
    args.profile_dir = str(Path(args.profile_dir).expanduser().resolve())
    args.cache_path = str(Path(args.cache_path).expanduser().resolve())
    args.output_root = str(Path(args.output_root).expanduser().resolve())
    protocol = validate_protocol()
    encoded = json.dumps(protocol['public_optimizer'], sort_keys=True, separators=(',', ':')).encode('utf-8')
    name = 'public_sgd_' + hashlib.sha256(encoded).hexdigest()[:16] + '.json'
    optimizer_path = Path(args.output_root).expanduser().resolve() / 'configs' / name
    runner, command = worker_command(args, optimizer_path)
    print(json.dumps({'protocol': protocol, 'command': command, 'dry_run': args.dry_run}, indent=2), flush=True)
    if args.dry_run:
        return 0
    if not supported_platform():
        raise RuntimeError('The original PU training runtime requires Linux')
    optimizer_path.parent.mkdir(parents=True, exist_ok=True)
    if optimizer_path.exists():
        if json.loads(optimizer_path.read_text(encoding='utf-8')) != protocol['public_optimizer']:
            raise RuntimeError('Existing optimizer configuration does not match')
    else:
        with optimizer_path.open('x', encoding='utf-8') as handle:
            json.dump(protocol['public_optimizer'], handle, indent=2)
            handle.write('\n')
    # The original gate checks use the same optimizer values passed to the worker.
    original_read = runner._read_json
    fixed_path = (RUNTIME / 'configs/public_sgd.json').resolve()
    def read_config(path):
        if Path(path).resolve() == fixed_path:
            return original_read(optimizer_path)
        return original_read(path)
    runner._read_json = read_config
    runner.validate_main_gates(args)
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(args.torch_threads),
               MKL_NUM_THREADS=str(args.torch_threads))
    return subprocess.call(command, cwd=str(RUNTIME), env=env)
