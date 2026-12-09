"""Shared random-seed, metric, and checkpoint helpers."""
import random
from pathlib import Path


def set_seed(seed):
    """Seed Python, NumPy and PyTorch for a fresh experiment."""
    import numpy as np
    import torch
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics_from_confusion(confusion, classes):
    """Compute pooled all-seen BA, macro F1, minimum recall and accuracy."""
    from global_evaluation import _metric_counts
    return _metric_counts(confusion, classes)


def load_checkpoint(path):
    """Read a trusted PyTorch checkpoint on CPU."""
    import torch
    try:
        return torch.load(str(path), map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location='cpu')


def save_checkpoint(path, payload):
    """Save a new checkpoint without overwriting an existing file."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        torch.save(payload, handle)
