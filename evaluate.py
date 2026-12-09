"""Load a PU Fed-KDSR terminal checkpoint and evaluate both client readouts."""
import argparse
import json
from pathlib import Path

import config
from utils import load_checkpoint, metrics_from_confusion


def make_model(seed, state):
    """Reconstruct the TCN, classifier, local Stable slots and Private adapters."""
    from torch import nn
    import torch.nn.functional as F
    from dataset import _new_model

    base = _new_model(seed)

    class Residual(nn.Module):
        def __init__(self, rank, bias):
            super().__init__()
            self.down = nn.Linear(256, rank, bias=bias)
            self.up = nn.Linear(rank, 256, bias=bias)

        def forward(self, x):
            return x + self.up(F.gelu(self.down(x)))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = base.backbone
            self.classifier = base.classifier
            self.stable_slots = nn.ModuleList([Residual(4, False) for _ in range(4)])

        def forward(self, x, slot, adapter=None):
            features = self.backbone(x).flatten(1)
            features = self.stable_slots[slot](features)
            if adapter is not None:
                features = adapter(features)
            return self.classifier(features)

    model = Model()
    model.load_state_dict(state['shared_model_state'], strict=True)
    model.classifier.set_active(6)
    adapters = {}
    for client_id in range(4):
        adapter = Residual(8, True)
        adapter.load_state_dict(state['g4_private_states'][str(client_id)], strict=True)
        adapters[client_id] = adapter
    return model, adapters


def validate_checkpoint(checkpoint, scenario):
    if checkpoint.get('variant') != 'main' or checkpoint.get('seed') != config.SEED:
        raise ValueError('Expected a main-method seed-42 checkpoint')
    expected_stage = 'PU_G4_TCN_V4_%s_main_' % scenario
    if not str(checkpoint.get('stage', '')).startswith(expected_stage):
        raise ValueError('Checkpoint scenario differs from selected scenario')
    if checkpoint.get('task') != config.SCENARIOS[scenario] or checkpoint.get('active_classes') != 6:
        raise ValueError('Checkpoint is not the terminal state for the selected scenario')


def evaluate_checkpoint(args):
    """Evaluate owner-specific Shared and Personalized predictions on PU validation."""
    import torch
    import dataset

    checkpoint = load_checkpoint(args.checkpoint)
    validate_checkpoint(checkpoint, args.scenario)
    args.phase = 'train'
    args.seed = config.SEED
    args.work_dir.mkdir(parents=True)
    data = dataset.prepare(args, args.work_dir)
    try:
        model, adapters = make_model(config.SEED, checkpoint)
        model.to(args.device).eval()
        matrices = [[[0] * 6 for _ in range(6)] for _ in range(2)]
        with torch.no_grad():
            for client_id in range(4):
                state = model.state_dict()
                state.update(checkpoint['g4_local_states'][str(client_id)])
                model.load_state_dict(state, strict=True)
                routes = checkpoint['stable_route']
                slot = int(routes.get(client_id, routes.get(str(client_id), client_id)))
                adapters[client_id].to(args.device).eval()
                rows = [entry for task in data.validation for entry in task[client_id]]
                for start in range(0, len(rows), config.EVAL_BATCH_SIZE):
                    batch = rows[start:start + config.EVAL_BATCH_SIZE]
                    signals = data.batch(batch).to(args.device)
                    for readout, adapter in enumerate((None, adapters[client_id])):
                        predictions = model(signals, slot, adapter).argmax(1).cpu().tolist()
                        for (_, label), prediction in zip(batch, predictions):
                            matrices[readout][int(label)][int(prediction)] += 1
        return {'scenario': args.scenario, 'seed': config.SEED, 'variant': 'main',
                'partition': 'local_validation', 'readouts': {
                    'shared': metrics_from_confusion(matrices[0], list(range(6))),
                    'personalized': metrics_from_confusion(matrices[1], list(range(6)))}}
    finally:
        data.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', required=True, choices=tuple(config.SCENARIOS))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--trust-checkpoint', action='store_true')
    parser.add_argument('--profile-dir', required=True)
    parser.add_argument('--cache-path', required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not args.trust_checkpoint:
        parser.error('Use --trust-checkpoint for a trusted model file')
    if args.work_dir.exists() or args.output.exists():
        parser.error('Choose new work and output paths')
    result = evaluate_checkpoint(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'status': 'complete', 'output': str(args.output)}))


if __name__ == '__main__':
    main()
