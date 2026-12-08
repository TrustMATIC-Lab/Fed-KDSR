#!/usr/bin/env python3
"""Build or execute a native experiment command for the paper protocol.

Without --execute, this prints a plan and does not touch data or start training.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCENARIOS = ('pu_standard_cil5', 'pu_industrial4', 'hust_scheme1', 'hust_scheme2')
FEDERATED = ('fedavger', 'fedclass', 'refed_cb', 'fedprok_er_cb')
METHODS = ('main', 'herding', 'no_stable') + FEDERATED + ('local_er', 'local_lwf')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--scenario', choices=SCENARIOS, help='Required except local_lwf, whose suite covers all scenarios')
    p.add_argument('--seed', type=int, choices=(42, 43, 44), help='Required for main, ablations and local_er; omit for federated baselines and local_lwf')
    p.add_argument('--phase', choices=('preflight', 'smoke', 'train', 'all'), default='preflight')
    p.add_argument('--profile-dir', required=True, help='PU H1_MODERATE80 profile')
    p.add_argument('--cache-path', required=True, help='PU normalized cache file')
    p.add_argument('--hust-data-root', required=True, help='HUST raw MAT root')
    p.add_argument('--output-root', required=True, help='Independent root for new outputs')
    p.add_argument('--device', default='cuda')
    p.add_argument('--torch-threads', type=int, default=4)
    p.add_argument('--execute', action='store_true', help='Run the printed command')
    return p


def command(a):
    if a.torch_threads < 1:
        raise ValueError('torch threads must be positive')
    base = [sys.executable, '-u']
    data = ['--profile-dir', a.profile_dir, '--cache-path', a.cache_path, '--hust-data-root', a.hust_data_root]
    if a.method == 'local_lwf':
        if a.seed is not None or a.scenario is not None:
            raise ValueError('local_lwf suite covers all four scenarios and three seeds; omit --scenario and --seed')
        if a.phase not in ('smoke', 'train'):
            raise ValueError('local_lwf: use smoke (includes preflight) then train')
        native = ROOT / 'sources/local_lwf/suite_runner.py'
        return base + [str(native), '--mode', a.phase, '--output-root', str(Path(a.output_root) / a.method),
                       '--device', a.device, '--torch-threads', str(a.torch_threads)] + data
    if a.scenario is None:
        raise ValueError('--scenario is required for the selected method')
    if a.method in FEDERATED:
        if a.seed is not None:
            raise ValueError('federated baseline window runs all seeds; omit --seed')
        native = ROOT / 'sources/federated_baselines/native/window_runner.py'
        return base + [str(native), '--scenario', a.scenario, '--method', a.method, '--mode', a.phase,
                       '--output-root', str(Path(a.output_root) / 'federated_baselines'), '--device', a.device,
                       '--torch-threads', str(a.torch_threads)] + data
    if a.seed is None:
        raise ValueError('--seed is required for the selected method')
    if a.method == 'local_er':
        native = ROOT / 'sources' / a.method / 'window_runner.py'
        return base + [str(native), '--scenario', a.scenario, '--seed', str(a.seed), '--mode', a.phase,
                       '--output-root', str(Path(a.output_root) / a.method), '--device', a.device,
                       '--torch-threads', str(a.torch_threads)] + data
    if a.phase == 'all':
        raise ValueError('for main and ablations run preflight, smoke, and train separately')
    code = ROOT / 'sources/fed_kdsr/native'
    worker_entry = ROOT / 'sources/fed_kdsr/shared_sgd_launcher/worker_entry.py'
    optimizer = ROOT / 'configs/public_sgd.json'
    scenario = a.scenario if a.scenario.startswith('pu_') else a.scenario[5:]
    worker = 'run_pu' if a.scenario.startswith('pu_') else 'run_hust'
    job = Path(a.output_root) / 'fed_kdsr' / a.method / a.scenario / ('seed%d' % a.seed) / a.phase
    args = ['--scenario', scenario, '--seed', str(a.seed), '--variant', a.method,
            '--optimizer-config', str(optimizer), '--output-root', str(job), '--device', a.device]
    if worker == 'run_pu':
        args += ['--code-root', str(code / 'native_sources'), '--profile-dir', a.profile_dir, '--cache-path', a.cache_path]
    else:
        args += ['--data-root', a.hust_data_root, '--cache-root', str(Path(a.output_root) / 'hust_cache' / a.scenario)]
    if a.phase == 'preflight': args += ['--preflight-only']
    if a.phase == 'smoke': args += ['--smoke-test']
    return base + [str(worker_entry), '--code-root', str(code), '--worker', worker, '--'] + args


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Cannot read valid gate receipt %s: %s" % (path, exc))


def validate_main_gates(a):
    """Require identity-bound native preflight and native-validated smoke."""
    if a.method not in ("main", "herding", "no_stable") or a.phase == "preflight":
        return
    code = ROOT / "sources/fed_kdsr/native"
    sys.path.insert(0, str(code))
    try:
        import common
        import suite_config
        import collect_suite
        config = _read_json(ROOT / "configs/public_sgd.json")
        fingerprint = suite_config.optimizer_fingerprint(config)
        release_sha = common.verify_release()
        base = Path(a.output_root).expanduser().resolve() / "fed_kdsr" / a.method / a.scenario / ("seed%d" % a.seed)
        preflight = base / "preflight"
        identity = _read_json(preflight / "IDENTITY.json")
        receipt = _read_json(preflight / "PREFLIGHT.json")
        native_scenario = a.scenario if a.scenario.startswith("pu_") else a.scenario[5:]
        expected = {"scenario": native_scenario, "seed": a.seed, "variant": a.method,
                    "phase": "preflight", "optimizer_fingerprint": fingerprint,
                    "release_sha256": release_sha, "device": a.device}
        if a.scenario.startswith("pu_"):
            expected.update(profile_dir=str(Path(a.profile_dir).expanduser().resolve()),
                            cache_path=str(Path(a.cache_path).expanduser().resolve()))
        else:
            expected.update(data_root=str(Path(a.hust_data_root).expanduser().resolve()),
                            cache_root=str((Path(a.output_root).expanduser().resolve() / "hust_cache" / a.scenario)))
        mismatched = [key for key, value in expected.items() if identity.get(key) != value]
        checks = receipt.get("checks")
        if mismatched:
            raise RuntimeError("Preflight identity differs: " + ", ".join(mismatched))
        if (receipt.get("status") != "PASS" or receipt.get("scenario") != native_scenario
                or receipt.get("seed") != a.seed or receipt.get("variant") != a.method
                or receipt.get("public_optimizer") != config
                or not isinstance(checks, dict) or not checks
                or any(value is not True for value in checks.values())):
            raise RuntimeError("Preflight receipt is not PASS: " + str(preflight))
        if a.phase == "train":
            smoke = base / "smoke"
            smoke_identity = _read_json(smoke / "IDENTITY.json")
            smoke_expected = dict(expected, phase="smoke")
            smoke_mismatched = [key for key, value in smoke_expected.items() if smoke_identity.get(key) != value]
            if smoke_mismatched:
                raise RuntimeError("Smoke identity differs: " + ", ".join(smoke_mismatched))
            collect_suite.validate_job(smoke, a.scenario, a.method, a.seed, config, smoke=True)
    finally:
        sys.path.remove(str(code))


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        cmd = command(a)
    except ValueError as e:
        p.error(str(e))
    print(json.dumps({'command': cmd, 'execute': a.execute}, indent=2), flush=True)
    if not a.execute:
        return 0
    if os.name != 'posix':
        p.error('execution requires the Linux runtime; omit --execute to print the plan')
    try:
        validate_main_gates(a)
    except (OSError, RuntimeError, ValueError) as exc:
        p.error(str(exc))
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(a.torch_threads), MKL_NUM_THREADS=str(a.torch_threads))
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


if __name__ == '__main__':
    raise SystemExit(main())

