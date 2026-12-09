"""Frozen H1 PU data, client partitions, and training-pool construction.

The only external inputs are the H1_MODERATE80 preprocessing profile and its
already-normalized float32 signal cache. No historical experiment, result,
checkpoint, or ResNet model is imported. Test signal access is sealed until the
caller explicitly invokes ``enable_test`` after training/configuration lock.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

CLIENTS = (0, 1, 2, 3)
CLASS_NAMES = ("ART_OR", "HEALTHY", "ART_IR", "REAL_OR", "REAL_IR", "REAL_MIXED")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
SOURCE_TASK_CLASSES = (
    ("ART_OR", "HEALTHY"), ("ART_IR", "HEALTHY"),
    ("REAL_OR", "HEALTHY"), ("REAL_IR", "REAL_MIXED", "HEALTHY"),
)
TASK_NAMES = {
    "pu_standard_cil5": (("ART_OR", "HEALTHY"), ("ART_IR",), ("REAL_OR",), ("REAL_IR",), ("REAL_MIXED",)),
    "pu_industrial4": SOURCE_TASK_CLASSES,
}
SOURCE_ROWS, WINDOW_LENGTH, CACHE_BYTES = 113756, 4096, 1863778304
MANIFEST_SHA256 = "abf466db829a572585ac39c0b877645e829703691564a7fc3946a661a94030eb"
INDEX_SHA256 = "0465debc6995d66dd000c56b909269acb6fc48aa770f9b4540399c7f165c78e0"
NORMALIZATION_FP = "7a6201495630b0069a82819e3ef302c5b8e73c6aec5b9ecaf24e74e9ef67f84b"
PROFILE_FP = "75cc29c8937d4e05ab02c6ad829e7d15995a5d2fdf72e8aaa9bc3846580ab993"
CACHE_SHA256 = "becf07f49dc79465561d704ffb29f83d414c769cf9261f3744213bcb99d426f1"
META_FILES = {
    "federated_normalization_aggregate.json": "2d30fd79e462e928985686f1842cfae4a21578b3de27981020cda4e4b67dde00",
    "normalized_cache_contract.json": "d146905fab1dee0fc86a2009140b7cfc732ca9c88996042e15fe91d0628a174c",
    "FROZEN_HARDPU_PROFILE_H1_MODERATE80.json": "1bfd043dba7e3e7bd7cdf6b38c4272610fa9383a2fc890eafe6c3c614ba0874a",
}
BACKBONE = "SAS-FCIL-TCN-32_64_128_256-K15-S2-D1_2_4_8-D256"
Entry = Tuple[int, int]


def combined_training_rows(manifest, task, current_usable_rows, memory, active_classes):
    """Combine current rows and retained memory, preserving native row order.

    Returns row indices, labels and source flags (0=current, 1=memory).
    The native trainer derives ``active_classes`` from its task protocol and
    uses the equivalent implementation in its original execution engine.
    """
    import numpy as np
    current_rows = np.asarray(current_usable_rows, dtype=np.int64)
    current_labels = manifest.labels_for_rows(current_rows)
    history_rows = []
    for class_id in range(int(active_classes)):
        history_rows.extend(memory.train_rows.get(class_id, []))
    current_set = set(int(v) for v in current_rows.tolist())
    history_rows = [int(v) for v in dict.fromkeys(history_rows) if int(v) not in current_set]
    history_labels = manifest.labels_for_rows(history_rows)
    rows = np.concatenate([current_rows, np.asarray(history_rows, dtype=np.int64)])
    labels = np.concatenate([current_labels, history_labels])
    sources = np.concatenate([np.zeros(len(current_rows), dtype=np.int64),
                              np.ones(len(history_rows), dtype=np.int64)])
    return rows, labels, sources


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(state: Mapping[str, Any]) -> str:
    """The native PU tuple-shape hash, also used by the TCN main context."""
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _verify_profile(profile: Path, cache: Path) -> Dict[str, Any]:
    """Same pinned preprocessing identities as v4 fresh_bootstrap.load_verified_h1."""
    _require(profile.is_dir() and profile.name == "H1_MODERATE80", "Expected H1_MODERATE80 profile: " + str(profile))
    files = dict(META_FILES)
    files.update({"frozen_hardpu_development_window_manifest.csv": MANIFEST_SHA256, "cache_row_index.csv": INDEX_SHA256})
    for name, expected in files.items():
        path = profile / name
        _require(path.is_file() and sha256_file(path) == expected, "Frozen H1 file missing or changed: " + str(path))
    frozen = _read(profile / "FROZEN_HARDPU_PROFILE_H1_MODERATE80.json")
    contract = _read(profile / "normalized_cache_contract.json")
    norm = _read(profile / "federated_normalization_aggregate.json")
    _require(frozen.get("hardpu_profile_fingerprint_sha256") == PROFILE_FP, "H1 profile fingerprint differs")
    _require(frozen.get("manifest_sha256") == MANIFEST_SHA256 and frozen.get("cache_row_index_sha256") == INDEX_SHA256, "H1 profile source binding differs")
    _require(norm.get("normalization_fingerprint_sha256") == NORMALIZATION_FP, "H1 normalization fingerprint differs")
    _require(contract.get("manifest_sha256") == MANIFEST_SHA256 and contract.get("normalization_fingerprint_sha256") == NORMALIZATION_FP, "H1 cache source binding differs")
    _require(contract.get("shape") == [SOURCE_ROWS, WINDOW_LENGTH] and contract.get("dtype") == "float32" and contract.get("bytes") == CACHE_BYTES and contract.get("cache_sha256") == CACHE_SHA256 and contract.get("complete") is True, "H1 cache contract differs or is incomplete")
    _require(cache.is_file() and cache.stat().st_size == CACHE_BYTES, "H1 signal cache missing or wrong size: " + str(cache))
    print("[PU H1] verifying normalized signal cache SHA256", flush=True)
    _require(sha256_file(cache) == CACHE_SHA256, "H1 normalized cache SHA256 differs")
    return dict(profile_dir=str(profile), cache_path=str(cache), manifest_sha256=MANIFEST_SHA256,
                cache_index_sha256=INDEX_SHA256, metadata_sha256=dict(META_FILES), cache_sha256=CACHE_SHA256,
                cache_shape=[SOURCE_ROWS, WINDOW_LENGTH], cache_bytes=CACHE_BYTES,
                hardpu_profile_fingerprint_sha256=PROFILE_FP, normalization_fingerprint_sha256=NORMALIZATION_FP,
                normalization="frozen H1 normalized cache; no normalization recomputation or second normalization",
                passed=True)


def _source_frame(profile: Path):
    import numpy as np
    import pandas as pd
    frame = pd.read_csv(profile / "frozen_hardpu_development_window_manifest.csv", usecols=[
        "window_id", "window_identity_sha256", "semantic_class", "task_index", "client_id", "record_role", "window_length",
    ])
    index = pd.read_csv(profile / "cache_row_index.csv", usecols=["cache_row_index", "window_id", "window_identity_sha256"])
    _require(len(frame) == SOURCE_ROWS and len(index) == SOURCE_ROWS, "H1 manifest/index row count differs")
    _require(np.array_equal(index["cache_row_index"].to_numpy(dtype=np.int64), np.arange(SOURCE_ROWS)), "H1 cache index is not contiguous")
    for key in ("window_id", "window_identity_sha256"):
        _require(not frame[key].duplicated().any(), "Duplicate H1 " + key)
        _require(np.array_equal(frame[key].astype(str).to_numpy(), index[key].astype(str).to_numpy()), "H1 cache order differs for " + key)
    _require(set(frame["semantic_class"].astype(str)) == set(CLASS_NAMES), "H1 class set differs")
    _require(set(frame["record_role"].astype(str)) == {"local_train", "local_validation", "local_test"}, "H1 role set differs")
    _require(set(frame["client_id"].astype(int)) == set(CLIENTS), "H1 client set differs")
    _require(set(frame["task_index"].astype(int)) == {0, 1, 2, 3}, "H1 source tasks differ")
    _require(bool((frame["window_length"].astype(int) == WINDOW_LENGTH).all()), "H1 window length differs")
    for task, expected in enumerate(SOURCE_TASK_CLASSES):
        observed = set(frame.loc[frame["task_index"].astype(int) == task, "semantic_class"].astype(str))
        _require(observed == set(expected), "H1 native class flow differs at T%d" % task)
    frame["_row_index"] = index["cache_row_index"].to_numpy(dtype=np.int64)
    frame["class_id"] = frame["semantic_class"].map(CLASS_TO_ID).astype(int)
    return frame


def _logical_frame(frame, scenario: str, smoke: bool, per_cell: int):
    """Native four-task row selection, then Q18's five-task remapping if needed."""
    if smoke:
        # Native PUManifest applies this before Q18 remaps the logical tasks.
        frame = (frame.sort_values(["task_index", "record_role", "client_id", "semantic_class", "window_id"])
                 .groupby(["task_index", "record_role", "client_id", "semantic_class"], sort=True, group_keys=False)
                 .head(max(8, int(per_cell))).copy())
    else:
        frame = frame.copy()
    frame["source_task_index"] = frame["task_index"].astype(int)
    if scenario == "pu_standard_cil5":
        logical = {"ART_OR": 0, "HEALTHY": 0, "ART_IR": 1, "REAL_OR": 2, "REAL_IR": 3, "REAL_MIXED": 4}
        source = {"ART_OR": 0, "HEALTHY": 0, "ART_IR": 1, "REAL_OR": 2, "REAL_IR": 3, "REAL_MIXED": 3}
        wanted_source = frame["semantic_class"].map(source).astype(int)
        frame = frame[frame["source_task_index"] == wanted_source].copy()
        frame["task_index"] = frame["semantic_class"].map(logical).astype(int)
        frame = frame.sort_values("_row_index").reset_index(drop=True)
        if not smoke:
            _require(len(frame) == 98879, "PU Standard logical manifest row count differs")
    else:
        frame = frame.reset_index(drop=True)
    _require(not frame["_row_index"].duplicated().any(), "PU logical tasks duplicate cache rows")
    for task, names in enumerate(TASK_NAMES[scenario]):
        actual = set(frame.loc[frame["task_index"].astype(int) == task, "semantic_class"].astype(str))
        _require(actual == set(names), "PU logical class flow differs at T%d" % task)
    return frame


def _partition(frame, tasks: int, role: str):
    return [
        {cid: [(int(row), int(label)) for row, label in zip(
            frame.loc[(frame["task_index"] == task) & (frame["record_role"] == role) & (frame["client_id"] == cid), "_row_index"],
            frame.loc[(frame["task_index"] == task) & (frame["record_role"] == role) & (frame["client_id"] == cid), "class_id"],
        )] for cid in CLIENTS} for task in range(tasks)
    ]


def _cell_audit(parts):
    return [dict(task=t, client=cid, rows=len(parts[t][cid]), classes=sorted({entry[1] for entry in parts[t][cid]}))
            for t in range(len(parts)) for cid in CLIENTS]


def _new_model(seed: int):
    import torch
    from vendor_pu.tcn_backbone import TCNBackbone
    from vendor_pu.native_model import UnifiedResNet18
    # The native factory resets torch to seed, constructs TCN, then the native
    # six-row cosine head. BN->GN traversal has no effect on this direct GN TCN.
    # fork_rng keeps model construction from altering the caller's data RNG.
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        model = UnifiedResNet18(TCNBackbone(), 256, True)
        model.set_active_classes(2)
    return model


def _model_audit(seed: int) -> Dict[str, Any]:
    import torch
    from vendor_pu import tcn_spec
    from vendor_pu.native_model import ExpandableCosineClassifier, UnifiedResNet18
    from vendor_pu.tcn_backbone import TCNBackbone
    model, repeated = _new_model(seed), _new_model(seed)
    initial = state_sha256(model.state_dict())
    _require(initial == state_sha256(repeated.state_dict()), "PU same-seed TCN reconstruction differs")
    _require(isinstance(model.backbone, TCNBackbone), "PU did not build a TCN")
    count = sum(p.numel() for p in model.backbone.parameters())
    groupnorm = sum(isinstance(m, torch.nn.GroupNorm) for m in model.backbone.modules())
    _require(count == tcn_spec.EXPECTED_BACKBONE_PARAMETERS == 827552 and groupnorm == 12, "PU TCN structure differs")
    _require(not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()), "PU TCN contains BatchNorm")
    with torch.no_grad():
        logits, features = model(torch.zeros(2, 1, WINDOW_LENGTH), return_features=True)
        feature_map = model.backbone.feature_map(torch.zeros(2, 1, WINDOW_LENGTH))
    _require(tuple(logits.shape) == (2, 2) and tuple(features.shape) == (2, 256) and tuple(feature_map.shape) == (2, 256, 128), "PU TCN output shape differs")
    # Exercise the native head's all-seen expansion without initializing new rows.
    before = state_sha256(model.state_dict())
    model.set_active_classes(6)
    with torch.no_grad():
        expanded = model.classifier(features)
    _require(before == state_sha256(model.state_dict()) and tuple(expanded.shape) == (2, 6), "PU active-class expansion changed stored weights")
    vendor = Path(__file__).resolve().parent / "vendor_pu"
    origins = _read(vendor / "SOURCE_ORIGINS.json")
    for name, item in origins["files"].items():
        _require(sha256_file(vendor / name) == item["derived_sha256"], "Vendored PU implementation changed: " + name)
    del repeated, model
    return dict(passed=True, backbone=BACKBONE, backbone_parameters=count, groupnorm_modules=groupnorm,
                feature_dim=256, pooled_shape=[2, 256], feature_map_shape=[2, 256, 128],
                classifier="native ExpandableCosineClassifier; cosine=True; six fixed physical rows; active prefix",
                model_state_keys="backbone.* and classifier.*; no Stable, Plastic or Private",
                initial_state_sha256=initial, initial_sha_algorithm="native_tuple_shape_v1", seed=int(seed),
                same_seed_reconstruction=True, initial_matches_native_construction_by_source=True,
                native_source_classes=[ExpandableCosineClassifier.__name__, UnifiedResNet18.__name__],
                source_origins=origins, pretrained_or_old_checkpoint_used=False,
                verification_scope="local tensor/source check; no server training claim")


class Data:
    num_classes = 6
    partition = "local_validation"
    clients = CLIENTS
    class_names = CLASS_NAMES

    def __init__(self, args, directory: Path):
        scenario = str(args.scenario)
        aliases = {"standard_cil5": "pu_standard_cil5", "industrial4": "pu_industrial4"}
        self.scenario = aliases.get(scenario, scenario)
        _require(self.scenario in TASK_NAMES, "Unsupported PU scenario: " + scenario)
        self.tasks = [[CLASS_TO_ID[name] for name in names] for names in TASK_NAMES[self.scenario]]
        self.profile_dir = Path(args.profile_dir).expanduser().resolve()
        self.cache_path = Path(args.cache_path).expanduser().resolve()
        self.directory = Path(directory)
        self.smoke = bool(getattr(args, "smoke_test", getattr(args, "smoke", False)))
        self.smoke_per_cell = int(getattr(args, "smoke_per_cell", 8))
        self._test_enabled = False
        self.test = None
        self._memmap = None
        profile_audit = _verify_profile(self.profile_dir, self.cache_path)
        frame = _logical_frame(_source_frame(self.profile_dir), self.scenario, self.smoke, self.smoke_per_cell)
        self.train = _partition(frame, len(self.tasks), "local_train")
        self.validation = _partition(frame, len(self.tasks), "local_validation")
        self._allowed = {entry for parts in (self.train, self.validation) for by_client in parts for entries in by_client.values() for entry in entries}
        self._test_rows = set(frame.loc[frame["record_role"] == "local_test", "_row_index"].astype(int).tolist())
        train_rows = {entry[0] for by_client in self.train for entries in by_client.values() for entry in entries}
        val_rows = {entry[0] for by_client in self.validation for entries in by_client.values() for entry in entries}
        _require(not (train_rows & val_rows or train_rows & self._test_rows or val_rows & self._test_rows), "PU roles overlap")
        seed = int(getattr(args, "seed", 42))
        backbone_audit = _model_audit(seed)
        self.audit = dict(dataset="PU", scenario=self.scenario, partition=self.partition, tasks=self.tasks,
                          class_order=list(CLASS_NAMES), clients=list(CLIENTS), profile=profile_audit,
                          train_cells=_cell_audit(self.train), validation_cells=_cell_audit(self.validation),
                          smoke_test=self.smoke, smoke_per_cell=max(8, self.smoke_per_cell),
                          role_overlap=False, local_test_enabled=False, local_test_signal_accessed=False,
                          backbone=backbone_audit, initial_state_sha256=backbone_audit["initial_state_sha256"],
                          data_source="frozen H1 manifest/index and normalized cache only", old_results_required=False)

    def batch(self, entries: Sequence[Entry]):
        import numpy as np
        import torch
        normalized = [(int(row), int(label)) for row, label in entries]
        _require(all(entry in self._allowed for entry in normalized), "PU batch contains unknown, relabelled, or sealed test entry")
        if not normalized:
            return torch.empty((0, 1, WINDOW_LENGTH), dtype=torch.float32)
        if self._memmap is None:
            self._memmap = np.memmap(str(self.cache_path), dtype=np.float32, mode="r", shape=(SOURCE_ROWS, WINDOW_LENGTH))
        ids = np.asarray([entry[0] for entry in normalized], dtype=np.int64)
        values = np.array(self._memmap[ids], dtype=np.float32, copy=True)
        _require(bool(np.isfinite(values).all()), "Non-finite PU signal batch")
        if any(int(row) in self._test_rows for row in ids):
            _require(self._test_enabled, "PU local_test signal is sealed")
            self.audit["local_test_signal_accessed"] = True
        return torch.from_numpy(values).unsqueeze(1)

    def make_model(self, seed: int):
        model = _new_model(int(seed))
        if int(seed) == self.audit["backbone"]["seed"]:
            _require(state_sha256(model.state_dict()) == self.audit["initial_state_sha256"], "PU returned model differs from audited initialization")
        return model

    def enable_test(self):
        """Explicit final-evaluation gate; constructs test entries without training."""
        if self.test is None:
            _require(sha256_file(self.profile_dir / "frozen_hardpu_development_window_manifest.csv") == MANIFEST_SHA256 and sha256_file(self.profile_dir / "cache_row_index.csv") == INDEX_SHA256, "PU test source identity changed")
            frame = _logical_frame(_source_frame(self.profile_dir), self.scenario, self.smoke, self.smoke_per_cell)
            self.test = _partition(frame, len(self.tasks), "local_test")
            self._allowed.update(entry for by_client in self.test for entries in by_client.values() for entry in entries)
            self.audit["test_cells"] = _cell_audit(self.test)
        self._test_enabled = True
        self.audit["local_test_enabled"] = True
        return self.test

    def close(self):
        if self._memmap is not None:
            handle = getattr(self._memmap, "_mmap", None)
            if handle is not None:
                handle.close()
            self._memmap = None


def prepare(args, directory) -> Data:
    return Data(args, Path(directory))
