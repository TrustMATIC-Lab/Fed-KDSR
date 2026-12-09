"""Source-aware memory quotas, selection, and old-class prefix retention.

These readable functions mirror the original PU training engine in runtime/.
"""
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import hashlib
import json
import numpy as np
import pandas as pd


def balanced_capacity_quotas(capacities: Mapping[int, int], total: int, rotation_seed: int) -> Dict[int, int]:
    """Allocate the memory budget evenly subject to per-class capacities."""
    clean = {int(k): max(0, int(v)) for k, v in capacities.items() if int(v) > 0}
    if sum(clean.values()) < int(total):
        raise ValueError("Candidate capacity is smaller than the memory budget")
    classes = sorted(clean)
    if not classes:
        raise ValueError("No classes have candidate samples")
    offset = int(rotation_seed) % len(classes)
    order = classes[offset:] + classes[:offset]
    quota = {c: 0 for c in classes}
    remaining = int(total)
    while remaining > 0:
        eligible = [c for c in order if quota[c] < clean[c]]
        if not eligible:
            raise RuntimeError("Memory allocation exhausted candidate capacity")
        minimum = min(quota[c] for c in eligible)
        progressed = False
        for c in eligible:
            if remaining <= 0:
                break
            if quota[c] == minimum and quota[c] < clean[c]:
                quota[c] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            for c in eligible:
                if remaining <= 0:
                    break
                quota[c] += 1
                remaining -= 1
    if sum(quota.values()) != int(total):
        raise AssertionError("Memory quotas do not sum to the target")
    if any(quota[c] > clean[c] for c in quota):
        raise AssertionError("Memory quota exceeds candidate capacity")
    return quota

STAGE = "P2-C4C2"


ALIASES = {
    "bearing": [
        "bearing_code", "bearing_id", "physical_bearing", "bearing_instance",
        "bearing", "physical_instance", "specimen_id",
    ],
    "condition": [
        "operating_condition", "condition", "working_condition",
        "load_condition", "operating_point", "condition_id",
    ],
    "record": [
        "record_id", "measurement_id", "measurement_record", "source_record",
        "record", "source_file", "file_name", "measurement_file", "mat_file",
    ],
}


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def row_tie(row: int, cid: int, cls: int) -> str:
    return stable_hash(["p2c4c2", int(cid), int(cls), int(row)])


def metadata_column(frame: pd.DataFrame, logical: str) -> Optional[str]:
    lower = {str(c).lower(): str(c) for c in frame.columns}
    for alias in ALIASES[logical]:
        col = lower.get(alias.lower())
        if col is None:
            continue
        values = frame[col].astype(str).str.strip().str.lower()
        if bool((~values.isin({"", "nan", "none", "null", "<na>"})).any()):
            return col
    return None


def norm_value(value: Any) -> str:
    text = str(value).strip()
    return "__MISSING__" if text.lower() in {"", "nan", "none", "null", "<na>"} else text


def available_fields(frame: pd.DataFrame) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for logical in ("bearing", "condition", "record"):
        col = metadata_column(frame, logical)
        if col is not None:
            result[logical] = col
    return result


def group_keys(frame: pd.DataFrame, fields: Mapping[str, str]) -> List[str]:
    order = [x for x in ("bearing", "condition", "record") if x in fields]
    if not order:
        return ["__ALL__"] * len(frame)
    values = [frame[fields[x]].map(norm_value).astype(str) for x in order]
    result = values[0]
    for value in values[1:]:
        result = result + "|" + value
    return result.tolist()


class GroupState:
    def __init__(self, rows: Sequence[int], features: np.ndarray, cid: int, cls: int) -> None:
        self.rows = [int(v) for v in rows]
        self.f = np.asarray(features, dtype=np.float32)
        self.cid, self.cls = int(cid), int(cls)
        self.used = np.zeros(len(self.rows), dtype=bool)
        self.min_dist = np.full(len(self.rows), np.inf, dtype=np.float32)
        centroid = self.f.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-12:
            centroid /= norm
            distance = 1.0 - self.f @ centroid
            minimum = float(distance.min())
            ties = np.flatnonzero(np.isclose(distance, minimum, atol=1e-12, rtol=0)).tolist()
            self.first = min(ties, key=lambda i: row_tie(self.rows[i], self.cid, self.cls))
        else:
            self.first = min(range(len(self.rows)), key=lambda i: row_tie(self.rows[i], self.cid, self.cls))
        self.count = 0

    def next(self) -> int:
        if self.count == 0:
            index = self.first
        else:
            eligible = np.flatnonzero(~self.used)
            values = self.min_dist[eligible]
            maximum = float(values.max())
            ties = eligible[np.isclose(values, maximum, atol=1e-12, rtol=0)].tolist()
            index = min(ties, key=lambda i: row_tie(self.rows[i], self.cid, self.cls))
        self.used[index] = True
        self.min_dist = np.minimum(self.min_dist, (1.0 - self.f @ self.f[index]).astype(np.float32))
        self.min_dist[self.used] = -np.inf
        self.count += 1
        return self.rows[index]

    def remaining(self) -> bool:
        return bool((~self.used).any())


def structured_select(rows: Sequence[int], metadata: pd.DataFrame, features: np.ndarray,
                      quota: int, cid: int, cls: int) -> Tuple[List[int], Dict[str, Any]]:
    fields = available_fields(metadata)
    keys = group_keys(metadata, fields)
    group_indices: Dict[str, List[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        group_indices[str(key)].append(i)
    order = sorted(group_indices, key=lambda key: stable_hash([STAGE, cid, cls, key]))
    states = {
        key: GroupState(
            [int(rows[i]) for i in group_indices[key]],
            features[np.asarray(group_indices[key], dtype=np.int64)],
            cid, cls,
        )
        for key in order
    }
    selected: List[int] = []
    while len(selected) < int(quota):
        progressed = False
        for key in order:
            if len(selected) >= int(quota):
                break
            if states[key].remaining():
                selected.append(states[key].next())
                progressed = True
        if not progressed:
            raise RuntimeError("无法填满quota")
    return selected, {
        "fields": fields,
        "group_count": len(order),
        "first": "nearest_centroid",
        "later": "farthest_first_cosine",
        "group_order": "stable_hash",
    }


def select_memory_for_classes(old_memory, current_by_class, total, seed, client_id, details_for_rows):
    """Refresh one client's memory using the native source-aware policy.

    ``details_for_rows(class_id, rows)`` returns aligned metadata and normalized
    feature vectors. Old-only classes keep a prefix; classes with current
    samples select from the deduplicated old-plus-current candidate pool.
    """
    classes = sorted(set(old_memory) | set(current_by_class))
    candidates = {}
    for cls in classes:
        old = [int(v) for v in old_memory.get(cls, [])]
        new = [int(v) for v in current_by_class.get(cls, [])]
        candidates[cls] = list(dict.fromkeys(old + new))
    capacities = {cls: len(rows) for cls, rows in candidates.items() if rows}
    quotas = balanced_capacity_quotas(capacities, total, seed)
    selected = {}
    for cls in classes:
        rows, quota = candidates[cls], int(quotas.get(cls, 0))
        if quota <= 0:
            selected[cls] = []
        elif not current_by_class.get(cls):
            old = [int(v) for v in old_memory.get(cls, [])]
            if quota > len(old):
                raise RuntimeError("Old-class quota exceeds retained memory")
            selected[cls] = old[:quota]
        else:
            metadata, features = details_for_rows(cls, rows)
            selected[cls], _ = structured_select(rows, metadata, features, quota, client_id, cls)
    flat = [row for values in selected.values() for row in values]
    if len(flat) != len(set(flat)) or len(flat) != int(total):
        raise RuntimeError("Memory uniqueness or capacity check failed")
    return selected
