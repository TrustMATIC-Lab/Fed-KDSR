#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAS-FCIL Paderborn Stage P1-D5
受控统计异质性四任务协议应用、联邦归一化重算与正式冻结

本阶段只做协议与数据预处理冻结，不训练/评估任何模型。

核心动作
--------
1. 严格验证P1-D4已通过的唯一候选协议及其全部候选产物；
2. 将候选开发清单、轴承—客户端分配、记录—任务分配和T0归一化授权范围
   原样复制为正式冻结产物，不重新搜索或重排；
3. 仅在新协议 T0 + local_train 授权窗口上，按客户端分别计算
   count / sum / sum_of_squares，并以可加统计聚合得到全局mean和population std；
4. 使用冻结mean/std将全部DEVELOPMENT窗口写入新的float32归一化缓存。
   T1-T3窗口可以被确定性转换并缓存，但绝不参与统计量计算；
5. 冻结四任务、联邦含义、隐私边界、归一化统计、缓存身份和最终协议指纹。

严格边界
--------
- 不读取锁定外部集合；
- 不训练或评估模型，不调用GPU；
- 不复用旧P0-E5归一化统计；
- 不按模型结果改变客户端槽位、任务语义、HEALTHY重复块或异质性阈值；
- 同一物理实例仍只属于一个客户端，同一原始记录不跨客户端/任务；
- 归一化统计采用“单进程离线模拟的客户端本地可加统计”。本脚本不声称实际执行了
  密码学安全聚合；它只生成与安全求和兼容的count/sum/sum_of_squares产物，且不输出原始样本。

正式四任务
----------
T0 = HEALTHY + ART_OR
T1 = HEALTHY + ART_IR
T2 = HEALTHY + REAL_OR
T3 = HEALTHY + REAL_IR + REAL_MIXED
累计类别数：2 -> 3 -> 4 -> 6

输出
----
- frozen_controlled_development_window_manifest.csv
- frozen_bearing_client_assignment.csv
- frozen_record_task_assignment.csv
- frozen_t0_normalization_scope.csv
- cache_row_index.csv
- federated_normalization_client_statistics.csv
- federated_normalization_aggregate.json
- federated_normalization_contract.json
- normalized_cache_contract.json
- FROZEN_CONTROLLED_FOUR_TASK_PROTOCOL_P1D5.json/.sha256
- temporal_incremental_contract.json
- federated_meaning_contract.json
- privacy_boundary_contract.json
- gate_checks.json / diagnostic_summary.json / stage_p1d5_v1_report.txt
- submit_bundle.zip

归一化缓存默认位于：
/root/data/code/results/sas_fcil_paderborn_shared_normalized_window_store/<store_id>/development/windows_float32.dat
缓存本体不打包进submit_bundle，只打包其完整身份、SHA256和路径合同。
"""

from __future__ import print_function

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import traceback
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

try:
    import scipy
    from scipy.io import loadmat, whosmat
except Exception as exc:  # pragma: no cover
    scipy = None
    loadmat = None
    whosmat = None
    SCIPY_IMPORT_ERROR = repr(exc)
else:
    SCIPY_IMPORT_ERROR = None

try:
    import h5py
except Exception as exc:  # pragma: no cover
    h5py = None
    H5PY_IMPORT_ERROR = repr(exc)
else:
    H5PY_IMPORT_ERROR = None


# ============================================================================
# 阶段标识与冻结来源
# ============================================================================
PROJECT = "SAS-FCIL"
STAGE = "P1-D5"
SCRIPT_NAME = "sas_fcil_paderborn_stage_p1d5_apply_freeze_four_task_protocol_federated_normalization_v1.py"
REVISION = (
    "sas_fcil_paderborn_p1d5_v1_apply_exact_p1d4_candidate_freeze_controlled_statistical_"
    "heterogeneity_four_task_protocol_t0_only_federated_additive_normalization_full_development_"
    "float32_cache_20260730"
)

EXPECTED_P1D4_VERDICT = (
    "PASS_STAGE_P1D4_CONTROLLED_STATISTICAL_HETEROGENEITY_FOUR_TASK_FEDERATED_"
    "PROTOCOL_FEASIBLE_READY_FOR_SEPARATE_APPLICATION_AND_FREEZE"
)
EXPECTED_P1D4_CONFIG_SIGNATURE = (
    "6ea3acfe626cb6963134c5ffa22a3f5ae615027ca64a661199e45d339b41cc8d"
)
EXPECTED_P1D4_PROTOCOL_FINGERPRINT = (
    "8e934af962e5bb9b3bd6ef0e34c042b3ad9d9e56843617ee4d11ae2b17073ffe"
)
EXPECTED_CANDIDATE_MANIFEST_SHA256 = (
    "13d69cee3400f62731c157dec9c875542066540b23cc6cf437739247f6a93c1e"
)
EXPECTED_CANDIDATE_ASSIGNMENT_SHA256 = (
    "cc9d21cb74c5f3388ce2edd3e78fed9029dba927b3a9415c16b86a63a38621ad"
)
EXPECTED_CANDIDATE_RECORD_TASK_SHA256 = (
    "ca7f308e1856a51e3b235d3d50f24d3bd879eddad1b7c29f14cdf89815a7522d"
)
EXPECTED_CANDIDATE_T0_SCOPE_SHA256 = (
    "1457657d321dcb3c6d7a490dbda3a103cc9e4d80ba350a7086564f6ca0527825"
)
EXPECTED_SOURCE_P1D2_MANIFEST_SHA256 = (
    "068de95f7fa57931c0d096eb68bb95ff6a9b92f6655eaf64b418362044f89a51"
)
EXPECTED_OLD_NORMALIZATION_FINGERPRINT = (
    "53914eda7830540e8d0e9c39fc752597669a0cb1ad8845fc15cf80f3ab4969b1"
)
EXPECTED_LOCKED_EXTERNAL_SHA256 = (
    "eec5dd714ebd85c4bca8a4511b5dd4fef2f0d646a02dd17c42132e3a3d06cbde"
)
EXPECTED_MANIFEST_ROWS = 129262
EXPECTED_T0_SCOPE_ROWS = 21585
EXPECTED_WINDOW_LENGTH = 4096
EXPECTED_CLIENT_IDS = [0, 1, 2, 3]
EXPECTED_ROLES = {"local_train", "local_validation", "local_test"}

DEFAULT_P1D4_RUN = (
    "/root/data/code/results/"
    "sas_fcil_paderborn_stage_p1d4_controlled_statistical_heterogeneity_"
    "four_task_protocol_feasibility_audit_v1/run_6ea3acfe626cb696"
)
DEFAULT_P1D2_RUN = (
    "/root/data/code/results/"
    "sas_fcil_paderborn_stage_p1d2_apply_minimal_client_assignment_revision_v3/"
    "run_c3b2f56141d8c654"
)
DEFAULT_RAW_ROOT = "/root/data/raw_data/PUFull"
DEFAULT_RESULT_ROOT = (
    "/root/data/code/results/"
    "sas_fcil_paderborn_stage_p1d5_apply_freeze_four_task_protocol_federated_normalization_v1"
)
DEFAULT_CACHE_ROOT = (
    "/root/data/code/results/sas_fcil_paderborn_shared_normalized_window_store"
)

TASK_CURRENT_CLASSES = OrderedDict([
    (0, ["HEALTHY", "ART_OR"]),
    (1, ["HEALTHY", "ART_IR"]),
    (2, ["HEALTHY", "REAL_OR"]),
    (3, ["HEALTHY", "REAL_IR", "REAL_MIXED"]),
])
TASK_NEW_CLASSES = OrderedDict([
    (0, ["HEALTHY", "ART_OR"]),
    (1, ["ART_IR"]),
    (2, ["REAL_OR"]),
    (3, ["REAL_IR", "REAL_MIXED"]),
])
CUMULATIVE_CLASSES = OrderedDict([
    (0, ["HEALTHY", "ART_OR"]),
    (1, ["HEALTHY", "ART_OR", "ART_IR"]),
    (2, ["HEALTHY", "ART_OR", "ART_IR", "REAL_OR"]),
    (3, ["HEALTHY", "ART_OR", "ART_IR", "REAL_OR", "REAL_IR", "REAL_MIXED"]),
])
HEALTHY_REPEAT_BLOCKS = OrderedDict([
    (0, [1, 2, 3, 4, 5]),
    (1, [6, 7, 8, 9, 10]),
    (2, [11, 12, 13, 14, 15]),
    (3, [16, 17, 18, 19, 20]),
])

PASS_VERDICT = (
    "PASS_STAGE_P1D5_CONTROLLED_STATISTICAL_HETEROGENEITY_FOUR_TASK_PROTOCOL_APPLIED_"
    "FEDERATED_T0_NORMALIZATION_RECOMPUTED_AND_FORMALLY_FROZEN_READY_FOR_NEW_PROTOCOL_T0_QUALIFICATION"
)
HOLD_VERDICT = (
    "HOLD_STAGE_P1D5_PROTOCOL_APPLICATION_OR_FEDERATED_NORMALIZATION_FREEZE_FAILED_"
    "DO_NOT_TRAIN_REVIEW_DATA_IDENTITY_OR_RAW_SIGNAL_READER"
)

NORMALIZATION_METHOD = (
    "per_client_count_sum_sum_of_squares_single_process_offline_simulation_"
    "server_additive_aggregation_population_std_t0_local_train_only"
)
CACHE_TRANSFORM = "float32((raw_float64-global_mean)/global_population_std)"
CACHE_DTYPE = "float32"
CACHE_FILENAME = "windows_float32.dat"
STATS_CHECKPOINT_VERSION = 1
CACHE_CHECKPOINT_VERSION = 1


# ============================================================================
# 通用工具
# ============================================================================
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_object(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(str(tmp), str(path))


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError("缺少%s: %s" % (label, path))
    return path


def require_dir(path: Path, label: str) -> Path:
    if not path.is_dir():
        raise FileNotFoundError("缺少%s目录: %s" % (label, path))
    return path


def print_rule(ch: str = "-", width: int = 128) -> None:
    print(ch * width, flush=True)


def bool_text(x: bool) -> str:
    return "True" if bool(x) else "False"


def copy_exact(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + ".tmp")
    shutil.copyfile(str(source), str(tmp))
    os.replace(str(tmp), str(target))


def safe_remove_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(str(path))
    elif path.exists():
        path.unlink()


def finite_float(x: Any, label: str) -> float:
    value = float(x)
    if not math.isfinite(value):
        raise FloatingPointError("%s不是有限值: %r" % (label, x))
    return value


def human_bytes(value: int) -> str:
    x = float(value)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if x < 1024.0 or unit == units[-1]:
            return "%.2f %s" % (x, unit)
        x /= 1024.0
    return "%.2f TiB" % x


def build_artifact_integrity(run_dir: Path, names: Sequence[str]) -> Dict[str, Any]:
    rows = []
    for name in names:
        path = require_file(run_dir / name, name)
        rows.append({
            "name": name,
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        })
    return {
        "generated_at": utc_now(),
        "artifact_count": len(rows),
        "artifacts": rows,
        "integrity_fingerprint_sha256": sha256_object(rows),
    }


def create_submit_bundle(run_dir: Path, names: Sequence[str]) -> Path:
    bundle = run_dir / "submit_bundle.zip"
    tmp = Path(str(bundle) + ".tmp")
    if tmp.exists():
        tmp.unlink()
    with zipfile.ZipFile(str(tmp), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            path = require_file(run_dir / name, name)
            zf.write(str(path), arcname=name)
    os.replace(str(tmp), str(bundle))
    return bundle


def load_completed_if_reusable(run_dir: Path, config_signature: str) -> Optional[Dict[str, Any]]:
    path = run_dir / "COMPLETED.json"
    if not path.is_file():
        return None
    completed = load_json(path)
    if completed.get("config_signature_sha256") != config_signature:
        raise RuntimeError(
            "结果目录已有不同配置的COMPLETED.json；请检查result-root或显式使用--force-restart"
        )
    bundle = run_dir / "submit_bundle.zip"
    require_file(bundle, "submit_bundle.zip")
    expected_bundle_sha = completed.get("submit_bundle_sha256")
    if expected_bundle_sha and sha256_file(bundle) != expected_bundle_sha:
        raise RuntimeError("已完成结果包SHA256不一致，拒绝复用")
    return completed


# ============================================================================
# P1-D4 / P1-D2 来源验证
# ============================================================================
def validate_artifact_integrity(run_dir: Path, integrity_path: Path) -> Dict[str, bool]:
    data = load_json(integrity_path)
    gates = OrderedDict()
    rows = data.get("artifacts", data.get("files", []))
    gates["artifact_integrity_rows_nonempty"] = bool(rows)
    all_match = True
    for row in rows:
        name = str(row.get("name", row.get("path")))
        path = run_dir / name
        if not path.is_file():
            all_match = False
            break
        if int(path.stat().st_size) != int(row.get("bytes", -1)):
            all_match = False
            break
        if sha256_file(path) != row.get("sha256"):
            all_match = False
            break
    gates["artifact_integrity_all_match"] = all_match
    return gates


def validate_p1d4_source(p1d4_run: Path) -> Tuple[Dict[str, Any], OrderedDict]:
    completed_path = require_file(p1d4_run / "COMPLETED.json", "P1-D4 COMPLETED.json")
    completed = load_json(completed_path)
    protocol_path = require_file(p1d4_run / "candidate_protocol.json", "P1-D4 candidate_protocol.json")
    protocol = load_json(protocol_path)
    protocol_sha_path = require_file(p1d4_run / "candidate_protocol.sha256", "P1-D4 candidate_protocol.sha256")
    gate_checks = load_json(require_file(p1d4_run / "gate_checks.json", "P1-D4 gate_checks.json"))

    manifest_path = require_file(
        p1d4_run / "candidate_controlled_development_window_manifest.csv",
        "P1-D4候选开发清单",
    )
    assignment_path = require_file(
        p1d4_run / "candidate_bearing_client_assignment.csv",
        "P1-D4候选轴承分配",
    )
    record_path = require_file(
        p1d4_run / "candidate_record_task_assignment.csv",
        "P1-D4候选记录任务分配",
    )
    scope_path = require_file(
        p1d4_run / "candidate_t0_normalization_scope.csv",
        "P1-D4候选T0归一化范围",
    )

    gates = OrderedDict()
    gates["p1d4_stage"] = completed.get("stage") == "P1-D4"
    gates["p1d4_verdict"] = completed.get("verdict") == EXPECTED_P1D4_VERDICT
    gates["p1d4_config_signature"] = (
        completed.get("config_signature_sha256") == EXPECTED_P1D4_CONFIG_SIGNATURE
    )
    gates["p1d4_candidate_not_yet_frozen"] = bool(completed.get("candidate_not_yet_frozen"))
    gates["p1d4_no_model_training"] = completed.get("model_training") is False
    gates["p1d4_no_model_evaluation"] = completed.get("model_evaluation") is False
    gates["p1d4_raw_mat_not_read"] = completed.get("raw_mat_read") is False
    gates["p1d4_locked_external_not_read"] = completed.get("locked_external_manifest_read") is False
    gates["p1d4_all_gates_pass"] = bool(completed.get("all_gates_pass")) and all(
        bool(v) for v in gate_checks.values()
    )
    gates["p1d4_protocol_fingerprint"] = (
        protocol.get("candidate_protocol_fingerprint_sha256") == EXPECTED_P1D4_PROTOCOL_FINGERPRINT
        and completed.get("candidate_protocol_fingerprint_sha256") == EXPECTED_P1D4_PROTOCOL_FINGERPRINT
        and protocol_sha_path.read_text(encoding="utf-8").strip() == EXPECTED_P1D4_PROTOCOL_FINGERPRINT
    )
    gates["candidate_manifest_sha256"] = sha256_file(manifest_path) == EXPECTED_CANDIDATE_MANIFEST_SHA256
    gates["candidate_assignment_sha256"] = sha256_file(assignment_path) == EXPECTED_CANDIDATE_ASSIGNMENT_SHA256
    gates["candidate_record_task_sha256"] = sha256_file(record_path) == EXPECTED_CANDIDATE_RECORD_TASK_SHA256
    gates["candidate_t0_scope_sha256"] = sha256_file(scope_path) == EXPECTED_CANDIDATE_T0_SCOPE_SHA256
    gates["candidate_protocol_status"] = protocol.get("status") == "STATIC_FEASIBILITY_CANDIDATE_NOT_YET_FROZEN"
    gates["candidate_normalization_recompute_required"] = bool(
        protocol.get("normalization", {}).get("recompute_required_in_next_stage")
    )
    gates["old_normalization_reuse_forbidden"] = (
        protocol.get("normalization", {}).get("source_p0e5_reuse_allowed") is False
        and protocol.get("normalization", {}).get("source_p0e5_fingerprint_sha256")
        == EXPECTED_OLD_NORMALIZATION_FINGERPRINT
    )
    gates["locked_external_identity_preserved"] = (
        protocol.get("protocol_fingerprint_basis", {}).get("locked_external_manifest_sha256")
        == EXPECTED_LOCKED_EXTERNAL_SHA256
    )

    integrity_path = p1d4_run / "artifact_integrity.json"
    if integrity_path.is_file():
        gates.update(validate_artifact_integrity(p1d4_run, integrity_path))
    else:
        gates["artifact_integrity_rows_nonempty"] = False
        gates["artifact_integrity_all_match"] = False

    info = {
        "run_dir": str(p1d4_run),
        "completed_sha256": sha256_file(completed_path),
        "candidate_protocol_sha256": sha256_file(protocol_path),
        "candidate_protocol_fingerprint_sha256": EXPECTED_P1D4_PROTOCOL_FINGERPRINT,
        "config_signature_sha256": EXPECTED_P1D4_CONFIG_SIGNATURE,
        "manifest_path": str(manifest_path),
        "assignment_path": str(assignment_path),
        "record_task_path": str(record_path),
        "t0_scope_path": str(scope_path),
        "manifest_sha256": sha256_file(manifest_path),
        "assignment_sha256": sha256_file(assignment_path),
        "record_task_sha256": sha256_file(record_path),
        "t0_scope_sha256": sha256_file(scope_path),
        "protocol": protocol,
    }
    return info, gates


def validate_p1d2_source(p1d2_run: Path) -> Tuple[Dict[str, Any], OrderedDict]:
    manifest_path = require_file(
        p1d2_run / "revised_development_window_manifest.csv",
        "P1-D2修订开发清单",
    )
    frozen_path = require_file(
        p1d2_run / "FROZEN_REVISED_PROTOCOL_P1D2.json",
        "P1-D2冻结协议",
    )
    frozen = load_json(frozen_path)
    gates = OrderedDict()
    gates["p1d2_source_manifest_sha256"] = sha256_file(manifest_path) == EXPECTED_SOURCE_P1D2_MANIFEST_SHA256
    gates["p1d2_protocol_fingerprint"] = (
        frozen.get("revised_protocol_fingerprint_sha256")
        == "c90b24e14fba9b5b4ffd2e9194b7f42147631f429a38715c59ac917c5dc8c459"
    )
    gates["p1d2_locked_external_sha256"] = (
        frozen.get("locked_external_manifest", {}).get("sha256") == EXPECTED_LOCKED_EXTERNAL_SHA256
    )
    info = {
        "run_dir": str(p1d2_run),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "frozen_protocol_sha256": sha256_file(frozen_path),
    }
    return info, gates


# ============================================================================
# 清单验证与正式应用
# ============================================================================
REQUIRED_MANIFEST_COLUMNS = [
    "window_id",
    "window_identity_sha256",
    "relative_path",
    "record_identity_sha256",
    "bearing_code",
    "physical_instance_id",
    "semantic_class",
    "source_task_index_p1d2",
    "task_index",
    "task_classes",
    "source_client_id_p1d2",
    "client_id",
    "record_role",
    "role_scope",
    "operating_condition",
    "repeat_index",
    "signal_length",
    "window_index_within_record",
    "start_sample",
    "end_sample_exclusive",
    "window_length",
    "stride",
    "overlap_samples",
    "channel_pattern",
    "channel_name",
    "cumulative_classes",
    "task_new_classes",
]

REQUIRED_SCOPE_COLUMNS = [
    "window_id",
    "window_identity_sha256",
    "record_identity_sha256",
    "relative_path",
    "physical_instance_id",
    "bearing_code",
    "semantic_class",
    "client_id",
    "task_index",
    "record_role",
    "operating_condition",
    "repeat_index",
    "start_sample",
    "end_sample_exclusive",
    "window_length",
    "channel_pattern",
    "channel_name",
    "normalization_authorization",
]


def parse_json_list_cell(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    return [str(x) for x in json.loads(str(value))]


def validate_candidate_frames(
    candidate: pd.DataFrame,
    scope: pd.DataFrame,
    source_p1d2: pd.DataFrame,
) -> OrderedDict:
    gates = OrderedDict()
    gates["manifest_required_columns"] = all(c in candidate.columns for c in REQUIRED_MANIFEST_COLUMNS)
    gates["scope_required_columns"] = all(c in scope.columns for c in REQUIRED_SCOPE_COLUMNS)
    gates["manifest_rows"] = len(candidate) == EXPECTED_MANIFEST_ROWS
    gates["scope_rows"] = len(scope) == EXPECTED_T0_SCOPE_ROWS
    gates["window_id_unique"] = candidate["window_id"].is_unique
    gates["window_identity_unique"] = candidate["window_identity_sha256"].is_unique
    gates["source_window_set_preserved"] = set(candidate["window_identity_sha256"].astype(str)) == set(
        source_p1d2["window_identity_sha256"].astype(str)
    )
    gates["source_window_count_preserved"] = len(candidate) == len(source_p1d2)
    gates["client_ids_exact"] = sorted(map(int, candidate["client_id"].unique())) == EXPECTED_CLIENT_IDS
    gates["task_ids_exact"] = sorted(map(int, candidate["task_index"].unique())) == [0, 1, 2, 3]
    gates["roles_exact"] = set(candidate["record_role"].astype(str).unique()) == EXPECTED_ROLES
    gates["window_length_exact"] = set(map(int, candidate["window_length"].unique())) == {EXPECTED_WINDOW_LENGTH}
    gates["zero_overlap"] = set(map(int, candidate["overlap_samples"].unique())) == {0}
    gates["record_single_client"] = int(
        candidate.groupby("record_identity_sha256")["client_id"].nunique().max()
    ) == 1
    gates["record_single_task"] = int(
        candidate.groupby("record_identity_sha256")["task_index"].nunique().max()
    ) == 1
    gates["physical_instance_single_client"] = int(
        candidate.groupby("physical_instance_id")["client_id"].nunique().max()
    ) == 1
    gates["record_single_role"] = int(
        candidate.groupby("record_identity_sha256")["record_role"].nunique().max()
    ) == 1
    gates["window_bounds_valid"] = bool(
        ((candidate["start_sample"].astype(int) >= 0)
         & (candidate["end_sample_exclusive"].astype(int) > candidate["start_sample"].astype(int))
         & ((candidate["end_sample_exclusive"].astype(int) - candidate["start_sample"].astype(int))
            == candidate["window_length"].astype(int))
         & (candidate["end_sample_exclusive"].astype(int) <= candidate["signal_length"].astype(int))).all()
    )

    expected_scope = candidate[
        (candidate["task_index"].astype(int) == 0)
        & (candidate["record_role"].astype(str) == "local_train")
    ]
    gates["scope_exact_t0_local_train_window_set"] = set(scope["window_identity_sha256"].astype(str)) == set(
        expected_scope["window_identity_sha256"].astype(str)
    )
    gates["scope_only_t0"] = set(map(int, scope["task_index"].unique())) == {0}
    gates["scope_only_local_train"] = set(scope["record_role"].astype(str).unique()) == {"local_train"}
    gates["scope_all_clients"] = sorted(map(int, scope["client_id"].unique())) == EXPECTED_CLIENT_IDS
    gates["scope_authorization_exact"] = set(
        scope["normalization_authorization"].astype(str).unique()
    ) == {"P1D4_CANDIDATE_T0_LOCAL_TRAIN_ONLY"}
    gates["future_tasks_excluded_from_stats_scope"] = not bool(
        (scope["task_index"].astype(int) > 0).any()
    )

    # 精确任务语义。
    semantics_ok = True
    for task_index, expected_classes in TASK_CURRENT_CLASSES.items():
        observed = sorted(candidate[candidate["task_index"].astype(int) == task_index]["semantic_class"].astype(str).unique())
        if observed != sorted(expected_classes):
            semantics_ok = False
        cells = candidate[candidate["task_index"].astype(int) == task_index]["task_classes"].unique()
        if any(parse_json_list_cell(x) != expected_classes for x in cells):
            semantics_ok = False
    gates["task_current_classes_exact"] = semantics_ok

    cumulative_ok = True
    for task_index, expected_classes in CUMULATIVE_CLASSES.items():
        cells = candidate[candidate["task_index"].astype(int) == task_index]["cumulative_classes"].unique()
        if any(parse_json_list_cell(x) != expected_classes for x in cells):
            cumulative_ok = False
    gates["cumulative_classes_exact"] = cumulative_ok

    healthy_ok = True
    healthy = candidate[candidate["semantic_class"].astype(str) == "HEALTHY"]
    for task_index, repeats in HEALTHY_REPEAT_BLOCKS.items():
        observed = sorted(map(int, healthy[healthy["task_index"].astype(int) == task_index]["repeat_index"].unique()))
        if observed != repeats:
            healthy_ok = False
    gates["healthy_repeat_blocks_exact"] = healthy_ok
    return gates


def apply_candidate_exactly(p1d4_info: Dict[str, Any], run_dir: Path) -> Dict[str, Path]:
    mapping = OrderedDict([
        ("manifest", (
            Path(p1d4_info["manifest_path"]),
            run_dir / "frozen_controlled_development_window_manifest.csv",
        )),
        ("bearing_assignment", (
            Path(p1d4_info["assignment_path"]),
            run_dir / "frozen_bearing_client_assignment.csv",
        )),
        ("record_task", (
            Path(p1d4_info["record_task_path"]),
            run_dir / "frozen_record_task_assignment.csv",
        )),
        ("t0_scope", (
            Path(p1d4_info["t0_scope_path"]),
            run_dir / "frozen_t0_normalization_scope.csv",
        )),
    ])
    out = {}
    for key, pair in mapping.items():
        source, target = pair
        copy_exact(source, target)
        if sha256_file(source) != sha256_file(target):
            raise RuntimeError("正式应用后文件字节不一致: %s" % key)
        out[key] = target
    return out


# ============================================================================
# MATLAB信号读取
# ============================================================================
def unwrap_singleton(value: Any) -> Any:
    current = value
    for _ in range(16):
        if isinstance(current, np.ndarray) and current.size == 1:
            current = current.reshape(-1)[0]
            continue
        break
    return current


def get_struct_field(obj: Any, name: str) -> Any:
    obj = unwrap_singleton(obj)
    if isinstance(obj, Mapping):
        if name in obj:
            return obj[name]
    if hasattr(obj, name):
        return getattr(obj, name)
    if isinstance(obj, np.void) and obj.dtype.names and name in obj.dtype.names:
        return obj[name]
    if isinstance(obj, np.ndarray) and obj.dtype.names and name in obj.dtype.names:
        return obj[name]
    raise KeyError("对象中不存在字段%s，类型=%s" % (name, type(obj).__name__))


def extract_y6_data(root: Any) -> np.ndarray:
    root = unwrap_singleton(root)
    y = get_struct_field(root, "Y")
    y = np.asarray(y, dtype=object)
    if y.size <= 6:
        raise IndexError("MAT根对象Y通道数=%d，小于Y[6]要求" % y.size)
    channel = unwrap_singleton(y.reshape(-1)[6])
    data = get_struct_field(channel, "Data")
    data = unwrap_singleton(data)
    signal = np.asarray(data)
    while signal.dtype == object and signal.size == 1:
        signal = np.asarray(unwrap_singleton(signal))
    signal = np.asarray(signal, dtype=np.float64).squeeze()
    if signal.ndim != 1:
        if signal.ndim == 2 and 1 in signal.shape:
            signal = signal.reshape(-1)
        else:
            raise ValueError("Y[6].Data不是一维信号，shape=%r" % (signal.shape,))
    if signal.size == 0:
        raise ValueError("Y[6].Data为空")
    if not np.isfinite(signal).all():
        raise FloatingPointError("Y[6].Data包含非有限值")
    return np.ascontiguousarray(signal, dtype=np.float64)


def choose_mat_variable(path: Path) -> str:
    if whosmat is None:
        raise RuntimeError("scipy不可用: %s" % SCIPY_IMPORT_ERROR)
    variables = whosmat(str(path))
    names = [str(name) for name, _shape, _class_name in variables if not str(name).startswith("__")]
    if not names:
        raise ValueError("MAT文件没有可读变量: %s" % path)
    if path.stem in names:
        return path.stem
    if len(names) == 1:
        return names[0]
    # Paderborn文件常见根变量名可能经过MATLAB合法化；优先选择含Y结构的候选，
    # 这里先按文件名相似度和稳定字典序选择，后续extract_y6_data会进行严格验证。
    normalized_stem = path.stem.replace("-", "_")
    if normalized_stem in names:
        return normalized_stem
    return sorted(names)[0]


def read_signal_scipy(path: Path) -> np.ndarray:
    if loadmat is None:
        raise RuntimeError("scipy不可用: %s" % SCIPY_IMPORT_ERROR)
    variable = choose_mat_variable(path)
    payload = loadmat(
        str(path),
        variable_names=[variable],
        squeeze_me=False,
        struct_as_record=False,
        mat_dtype=False,
    )
    if variable not in payload:
        raise KeyError("loadmat未返回变量%s: %s" % (variable, path))
    return extract_y6_data(payload[variable])


def h5_resolve(file_obj: Any, obj: Any) -> Any:
    if h5py is None:
        raise RuntimeError("h5py不可用: %s" % H5PY_IMPORT_ERROR)
    if isinstance(obj, h5py.Dataset):
        data = obj[()]
        if h5py.check_dtype(ref=obj.dtype) is not None:
            refs = np.asarray(data).reshape(-1)
            values = [h5_resolve(file_obj, file_obj[ref]) for ref in refs]
            return np.asarray(values, dtype=object).reshape(np.asarray(data).shape)
        return data
    if isinstance(obj, h5py.Group):
        return {key: h5_resolve(file_obj, obj[key]) for key in obj.keys()}
    return obj


def read_signal_hdf5(path: Path) -> np.ndarray:
    if h5py is None:
        raise RuntimeError("h5py不可用: %s" % H5PY_IMPORT_ERROR)
    with h5py.File(str(path), "r") as f:
        keys = [k for k in f.keys() if not str(k).startswith("#")]
        if not keys:
            raise ValueError("HDF5 MAT无根变量: %s" % path)
        key = path.stem if path.stem in keys else sorted(keys)[0]
        root = h5_resolve(f, f[key])
    return extract_y6_data(root)


def read_paderborn_signal(path: Path) -> Tuple[np.ndarray, str]:
    try:
        return read_signal_scipy(path), "scipy.io.loadmat"
    except NotImplementedError:
        return read_signal_hdf5(path), "h5py_v7.3"
    except ValueError as exc:
        # scipy对v7.3常以ValueError/NotImplementedError失败。仅在文件确为HDF5时回退。
        if h5py is not None and h5py.is_hdf5(str(path)):
            return read_signal_hdf5(path), "h5py_v7.3"
        raise exc


def validate_signal_against_record(signal: np.ndarray, record_rows: pd.DataFrame, path: Path) -> None:
    expected_lengths = sorted(map(int, record_rows["signal_length"].unique()))
    if len(expected_lengths) != 1:
        raise RuntimeError("同一记录signal_length不唯一: %s" % path)
    expected = expected_lengths[0]
    if int(signal.size) != expected:
        raise ValueError(
            "信号长度不一致: %s | 实际=%d 清单=%d" % (path, signal.size, expected)
        )
    max_end = int(record_rows["end_sample_exclusive"].max())
    if max_end > signal.size:
        raise ValueError("窗口越过信号尾部: %s | max_end=%d len=%d" % (path, max_end, signal.size))


# ============================================================================
# 联邦可加归一化统计（支持断点）
# ============================================================================
def stats_checkpoint_paths(run_dir: Path) -> Tuple[Path, Path]:
    return run_dir / "normalization_stats_checkpoint.json", run_dir / "normalization_stats_accumulators.npz"


def save_stats_checkpoint(
    run_dir: Path,
    config_signature: str,
    processed_records: Sequence[str],
    client_acc: Mapping[int, Mapping[str, Any]],
    reader_counts: Mapping[str, int],
) -> None:
    json_path, npz_path = stats_checkpoint_paths(run_dir)
    tmp_npz = Path(str(npz_path) + ".tmp.npz")
    arrays = {}
    for cid in EXPECTED_CLIENT_IDS:
        acc = client_acc[cid]
        arrays["client_%d" % cid] = np.asarray(
            [float(acc["count"]), float(acc["sum"]), float(acc["sum_of_squares"]), float(acc["windows"])],
            dtype=np.float64,
        )
    np.savez(str(tmp_npz), **arrays)
    os.replace(str(tmp_npz), str(npz_path))
    atomic_write_json(json_path, {
        "version": STATS_CHECKPOINT_VERSION,
        "config_signature_sha256": config_signature,
        "processed_record_identity_sha256": list(processed_records),
        "processed_record_count": len(processed_records),
        "reader_counts": dict(reader_counts),
        "accumulator_npz_sha256": sha256_file(npz_path),
        "updated_at": utc_now(),
    })


def load_stats_checkpoint(
    run_dir: Path,
    config_signature: str,
) -> Tuple[List[str], Dict[int, Dict[str, Any]], Dict[str, int]]:
    json_path, npz_path = stats_checkpoint_paths(run_dir)
    initial = {
        cid: {"count": 0, "sum": 0.0, "sum_of_squares": 0.0, "windows": 0}
        for cid in EXPECTED_CLIENT_IDS
    }
    if not json_path.is_file() and not npz_path.is_file():
        return [], initial, {}
    require_file(json_path, "normalization_stats_checkpoint.json")
    require_file(npz_path, "normalization_stats_accumulators.npz")
    meta = load_json(json_path)
    if meta.get("version") != STATS_CHECKPOINT_VERSION:
        raise RuntimeError("归一化统计断点版本不兼容")
    if meta.get("config_signature_sha256") != config_signature:
        raise RuntimeError("归一化统计断点配置签名不一致")
    if sha256_file(npz_path) != meta.get("accumulator_npz_sha256"):
        raise RuntimeError("归一化统计断点累加器SHA256不一致")
    payload = np.load(str(npz_path), allow_pickle=False)
    accs = {}
    for cid in EXPECTED_CLIENT_IDS:
        arr = np.asarray(payload["client_%d" % cid], dtype=np.float64)
        if arr.shape != (4,) or not np.isfinite(arr).all():
            raise RuntimeError("客户端%d归一化统计断点非法" % cid)
        accs[cid] = {
            "count": int(round(float(arr[0]))),
            "sum": float(arr[1]),
            "sum_of_squares": float(arr[2]),
            "windows": int(round(float(arr[3]))),
        }
    records = [str(x) for x in meta.get("processed_record_identity_sha256", [])]
    if len(records) != len(set(records)):
        raise RuntimeError("归一化统计断点含重复记录")
    return records, accs, {str(k): int(v) for k, v in meta.get("reader_counts", {}).items()}


def compute_federated_normalization_stats(
    scope: pd.DataFrame,
    manifest: pd.DataFrame,
    raw_root: Path,
    run_dir: Path,
    config_signature: str,
    checkpoint_every: int,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    processed_list, client_acc, reader_counts = load_stats_checkpoint(run_dir, config_signature)
    processed: Set[str] = set(processed_list)

    scope_by_record = list(scope.groupby("record_identity_sha256", sort=True))
    total_records = len(scope_by_record)
    print("归一化统计授权窗口        : %d" % len(scope), flush=True)
    print("归一化统计授权记录        : %d" % total_records, flush=True)
    if processed:
        print("[RESUME] 已完成归一化统计记录: %d/%d" % (len(processed), total_records), flush=True)

    record_manifest_lookup = {
        str(rid): rows for rid, rows in manifest.groupby("record_identity_sha256", sort=False)
    }
    for idx, (record_id, rows) in enumerate(scope_by_record, start=1):
        record_id = str(record_id)
        if record_id in processed:
            continue
        relative_paths = rows["relative_path"].astype(str).unique()
        clients = rows["client_id"].astype(int).unique()
        if len(relative_paths) != 1 or len(clients) != 1:
            raise RuntimeError("归一化授权记录路径或客户端不唯一: %s" % record_id)
        path = raw_root / relative_paths[0]
        require_file(path, "原始MAT")
        signal, reader = read_paderborn_signal(path)
        reader_counts[reader] = int(reader_counts.get(reader, 0)) + 1
        validate_signal_against_record(signal, record_manifest_lookup[record_id], path)

        client_id = int(clients[0])
        starts = rows["start_sample"].astype(int).to_numpy()
        ends = rows["end_sample_exclusive"].astype(int).to_numpy()
        local_count = 0
        local_sum = 0.0
        local_sumsq = 0.0
        for start, end in zip(starts, ends):
            window = signal[int(start):int(end)]
            if window.size != EXPECTED_WINDOW_LENGTH:
                raise ValueError("归一化授权窗口长度不正确: %s [%d:%d]" % (path, start, end))
            local_count += int(window.size)
            local_sum += float(np.sum(window, dtype=np.float64))
            local_sumsq += float(np.dot(window, window))
        acc = client_acc[client_id]
        acc["count"] += local_count
        acc["sum"] += local_sum
        acc["sum_of_squares"] += local_sumsq
        acc["windows"] += len(rows)
        processed.add(record_id)
        processed_list.append(record_id)

        if idx % max(1, checkpoint_every) == 0 or len(processed) == total_records:
            save_stats_checkpoint(
                run_dir, config_signature, processed_list, client_acc, reader_counts
            )
            print(
                "[NORM STATS] records=%d/%d | latest=%s | client=%d | windows=%d"
                % (len(processed), total_records, relative_paths[0], client_id, len(rows)),
                flush=True,
            )

    expected_records = set(scope["record_identity_sha256"].astype(str).unique())
    if processed != expected_records:
        missing = sorted(expected_records - processed)[:10]
        extra = sorted(processed - expected_records)[:10]
        raise RuntimeError("归一化统计处理记录集合不精确 | missing=%s extra=%s" % (missing, extra))

    rows_out = []
    total_count = 0
    total_sum = 0.0
    total_sumsq = 0.0
    total_windows = 0
    for cid in EXPECTED_CLIENT_IDS:
        acc = client_acc[cid]
        if int(acc["count"]) <= 0:
            raise RuntimeError("客户端%d归一化统计为空" % cid)
        local_mean = float(acc["sum"]) / int(acc["count"])
        local_var = float(acc["sum_of_squares"]) / int(acc["count"]) - local_mean * local_mean
        if local_var < -1e-12:
            raise FloatingPointError("客户端%d归一化方差为显著负值: %.12g" % (cid, local_var))
        local_var = max(0.0, local_var)
        rows_out.append({
            "client_id": cid,
            "authorized_windows": int(acc["windows"]),
            "authorized_records": int(scope[scope["client_id"].astype(int) == cid]["record_identity_sha256"].nunique()),
            "scalar_count": int(acc["count"]),
            "sum_float64": float(acc["sum"]),
            "sum_of_squares_float64": float(acc["sum_of_squares"]),
            "local_mean_diagnostic_only": local_mean,
            "local_population_std_diagnostic_only": math.sqrt(local_var),
            "raw_samples_exported": False,
        })
        total_count += int(acc["count"])
        total_sum += float(acc["sum"])
        total_sumsq += float(acc["sum_of_squares"])
        total_windows += int(acc["windows"])

    expected_count = int(len(scope) * EXPECTED_WINDOW_LENGTH)
    if total_count != expected_count:
        raise RuntimeError("归一化标量计数不一致: actual=%d expected=%d" % (total_count, expected_count))
    if total_windows != len(scope):
        raise RuntimeError("归一化窗口计数不一致")
    mean = total_sum / total_count
    variance = total_sumsq / total_count - mean * mean
    if variance < -1e-12:
        raise FloatingPointError("全局总体方差为显著负值: %.12g" % variance)
    variance = max(0.0, variance)
    std = math.sqrt(variance)
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
        raise FloatingPointError("全局归一化统计非法: mean=%r std=%r" % (mean, std))

    client_df = pd.DataFrame(rows_out)
    stats_basis = {
        "project": PROJECT,
        "stage": STAGE,
        "method": NORMALIZATION_METHOD,
        "scope_sha256": EXPECTED_CANDIDATE_T0_SCOPE_SHA256,
        "scope_rows": len(scope),
        "window_length": EXPECTED_WINDOW_LENGTH,
        "client_count": len(EXPECTED_CLIENT_IDS),
        "client_additive_statistics": [
            {
                "client_id": int(row["client_id"]),
                "scalar_count": int(row["scalar_count"]),
                "sum_float64": float(row["sum_float64"]),
                "sum_of_squares_float64": float(row["sum_of_squares_float64"]),
            }
            for row in rows_out
        ],
        "aggregated_scalar_count": total_count,
        "aggregated_sum_float64": total_sum,
        "aggregated_sum_of_squares_float64": total_sumsq,
        "global_mean_float64": mean,
        "global_population_variance_float64": variance,
        "global_population_std_float64": std,
    }
    norm_fingerprint = sha256_object(stats_basis)
    aggregate = dict(stats_basis)
    aggregate.update({
        "normalization_fingerprint_sha256": norm_fingerprint,
        "statistics_scope": "FROZEN_P1D5_T0_LOCAL_TRAIN_ONLY",
        "future_task_rows_used_for_statistics": 0,
        "old_p0e5_statistics_reused": False,
        "execution_mode": "single_process_offline_federated_partition_simulation",
        "cryptographic_secure_aggregation_executed": False,
        "secure_sum_compatible": True,
        "raw_sample_artifact_emitted": False,
        "reader_counts": dict(reader_counts),
        "computed_at": utc_now(),
    })
    audit = {
        "processed_record_count": len(processed),
        "processed_record_set_sha256": sha256_object(sorted(processed)),
        "scope_record_set_sha256": sha256_object(sorted(expected_records)),
        "processed_record_set_exact": processed == expected_records,
        "expected_scalar_count": expected_count,
        "actual_scalar_count": total_count,
        "future_task_rows_used_for_statistics": 0,
        "reader_counts": dict(reader_counts),
    }
    return client_df, aggregate, audit


# ============================================================================
# 全开发集归一化缓存（支持按记录断点）
# ============================================================================
def cache_checkpoint_path(cache_dir: Path) -> Path:
    return cache_dir / "cache_build_checkpoint.json"


def load_cache_checkpoint(
    cache_dir: Path,
    store_id: str,
    config_signature: str,
) -> Tuple[List[str], Dict[str, int]]:
    path = cache_checkpoint_path(cache_dir)
    if not path.is_file():
        return [], {}
    data = load_json(path)
    if data.get("version") != CACHE_CHECKPOINT_VERSION:
        raise RuntimeError("缓存断点版本不兼容")
    if data.get("store_id") != store_id or data.get("config_signature_sha256") != config_signature:
        raise RuntimeError("缓存断点身份不一致")
    records = [str(x) for x in data.get("processed_record_identity_sha256", [])]
    if len(records) != len(set(records)):
        raise RuntimeError("缓存断点含重复记录")
    return records, {str(k): int(v) for k, v in data.get("reader_counts", {}).items()}


def save_cache_checkpoint(
    cache_dir: Path,
    store_id: str,
    config_signature: str,
    processed_records: Sequence[str],
    reader_counts: Mapping[str, int],
) -> None:
    atomic_write_json(cache_checkpoint_path(cache_dir), {
        "version": CACHE_CHECKPOINT_VERSION,
        "store_id": store_id,
        "config_signature_sha256": config_signature,
        "processed_record_identity_sha256": list(processed_records),
        "processed_record_count": len(processed_records),
        "reader_counts": dict(reader_counts),
        "updated_at": utc_now(),
    })


def existing_cache_is_reusable(
    cache_dir: Path,
    expected_store_id: str,
    expected_manifest_sha: str,
    expected_norm_fingerprint: str,
    expected_bytes: int,
) -> Optional[Dict[str, Any]]:
    index_path = cache_dir / "cache_index.json"
    cache_path = cache_dir / "development" / CACHE_FILENAME
    if not index_path.is_file() or not cache_path.is_file():
        return None
    index = load_json(index_path)
    checks = [
        index.get("store_id") == expected_store_id,
        index.get("manifest_sha256") == expected_manifest_sha,
        index.get("normalization_fingerprint_sha256") == expected_norm_fingerprint,
        int(index.get("bytes", -1)) == expected_bytes,
        int(cache_path.stat().st_size) == expected_bytes,
        index.get("dtype") == CACHE_DTYPE,
        index.get("complete") is True,
    ]
    if not all(checks):
        return None
    expected_sha = index.get("cache_sha256")
    if not expected_sha or sha256_file(cache_path) != expected_sha:
        return None
    return index


def build_normalized_cache(
    manifest: pd.DataFrame,
    raw_root: Path,
    cache_root: Path,
    manifest_sha: str,
    norm_aggregate: Dict[str, Any],
    config_signature: str,
    checkpoint_every: int,
    rebuild_cache: bool,
) -> Tuple[Path, Dict[str, Any], Dict[str, Any]]:
    rows = len(manifest)
    window_length = EXPECTED_WINDOW_LENGTH
    expected_bytes = rows * window_length * np.dtype(np.float32).itemsize
    store_basis = {
        "project": PROJECT,
        "manifest_sha256": manifest_sha,
        "normalization_fingerprint_sha256": norm_aggregate["normalization_fingerprint_sha256"],
        "shape": [rows, window_length],
        "dtype": CACHE_DTYPE,
        "transform": CACHE_TRANSFORM,
        "row_order": "frozen_manifest_csv_row_order_zero_based",
    }
    store_id = sha256_object(store_basis)[:16]
    cache_dir = cache_root / store_id
    development_dir = cache_dir / "development"
    cache_path = development_dir / CACHE_FILENAME
    partial_path = development_dir / (CACHE_FILENAME + ".partial")

    if rebuild_cache and cache_dir.exists():
        safe_remove_tree(cache_dir)

    reusable = existing_cache_is_reusable(
        cache_dir,
        store_id,
        manifest_sha,
        norm_aggregate["normalization_fingerprint_sha256"],
        expected_bytes,
    )
    if reusable is not None:
        print("[REUSE CACHE] %s" % cache_path, flush=True)
        return cache_path, reusable, {
            "reused": True,
            "processed_record_count": int(manifest["record_identity_sha256"].nunique()),
            "reader_counts": {},
        }

    development_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(cache_dir))
    # 若partial不存在，需要完整空间；若已存在，只要求额外保留512MiB安全余量。
    required_free = expected_bytes + 512 * 1024 * 1024 if not partial_path.exists() else 512 * 1024 * 1024
    if usage.free < required_free:
        raise OSError(
            "缓存磁盘空间不足: free=%s required=%s" % (human_bytes(usage.free), human_bytes(required_free))
        )

    if partial_path.exists() and int(partial_path.stat().st_size) != expected_bytes:
        raise RuntimeError("缓存partial字节数不匹配；请使用--rebuild-cache")
    if not partial_path.exists():
        with partial_path.open("wb") as f:
            f.truncate(expected_bytes)

    processed_list, reader_counts = load_cache_checkpoint(cache_dir, store_id, config_signature)
    processed: Set[str] = set(processed_list)
    all_records = sorted(manifest["record_identity_sha256"].astype(str).unique())
    if not processed.issubset(set(all_records)):
        raise RuntimeError("缓存断点包含清单外记录")
    if processed:
        print("[RESUME CACHE] 已完成记录: %d/%d" % (len(processed), len(all_records)), flush=True)

    mm = np.memmap(
        str(partial_path), mode="r+", dtype=np.float32, shape=(rows, window_length)
    )
    mean = finite_float(norm_aggregate["global_mean_float64"], "global_mean")
    std = finite_float(norm_aggregate["global_population_std_float64"], "global_std")
    manifest_with_rows = manifest.copy()
    manifest_with_rows["__cache_row"] = np.arange(rows, dtype=np.int64)
    grouped = list(manifest_with_rows.groupby("record_identity_sha256", sort=True))

    normalized_min = float("inf")
    normalized_max = float("-inf")
    written_windows = 0
    try:
        for idx, (record_id, record_rows) in enumerate(grouped, start=1):
            record_id = str(record_id)
            if record_id in processed:
                written_windows += len(record_rows)
                continue
            relative_paths = record_rows["relative_path"].astype(str).unique()
            if len(relative_paths) != 1:
                raise RuntimeError("记录relative_path不唯一: %s" % record_id)
            path = raw_root / relative_paths[0]
            require_file(path, "原始MAT")
            signal, reader = read_paderborn_signal(path)
            reader_counts[reader] = int(reader_counts.get(reader, 0)) + 1
            validate_signal_against_record(signal, record_rows, path)

            starts = record_rows["start_sample"].astype(int).to_numpy()
            ends = record_rows["end_sample_exclusive"].astype(int).to_numpy()
            cache_rows = record_rows["__cache_row"].astype(int).to_numpy()
            batch = np.empty((len(record_rows), window_length), dtype=np.float32)
            for j, (start, end) in enumerate(zip(starts, ends)):
                raw = signal[int(start):int(end)]
                if raw.size != window_length:
                    raise ValueError("缓存窗口长度错误: %s [%d:%d]" % (path, start, end))
                norm = ((raw - mean) / std).astype(np.float32)
                if not np.isfinite(norm).all():
                    raise FloatingPointError("归一化缓存窗口出现非有限值: %s" % path)
                batch[j] = norm
            mm[cache_rows, :] = batch
            normalized_min = min(normalized_min, float(batch.min()))
            normalized_max = max(normalized_max, float(batch.max()))
            written_windows += len(record_rows)
            processed.add(record_id)
            processed_list.append(record_id)

            if idx % max(1, checkpoint_every) == 0 or len(processed) == len(grouped):
                mm.flush()
                save_cache_checkpoint(
                    cache_dir, store_id, config_signature, processed_list, reader_counts
                )
                print(
                    "[CACHE] records=%d/%d | windows=%d/%d | latest=%s"
                    % (len(processed), len(grouped), written_windows, rows, relative_paths[0]),
                    flush=True,
                )
    finally:
        mm.flush()
        del mm

    expected_record_set = set(all_records)
    if processed != expected_record_set:
        raise RuntimeError("缓存处理记录集合不完整")
    if int(partial_path.stat().st_size) != expected_bytes:
        raise RuntimeError("缓存partial最终字节数不正确")

    # 完整有限性分块审计。
    mm_check = np.memmap(str(partial_path), mode="r", dtype=np.float32, shape=(rows, window_length))
    finite_all = True
    checksum_sum = 0.0
    checksum_sumsq = 0.0
    chunk_rows = 256
    for start in range(0, rows, chunk_rows):
        block = np.asarray(mm_check[start:start + chunk_rows], dtype=np.float64)
        if not np.isfinite(block).all():
            finite_all = False
            break
        checksum_sum += float(np.sum(block, dtype=np.float64))
        checksum_sumsq += float(np.sum(block * block, dtype=np.float64))
    del mm_check
    if not finite_all:
        raise FloatingPointError("完整缓存有限性审计失败")

    os.replace(str(partial_path), str(cache_path))
    cache_sha = sha256_file(cache_path)
    index = {
        "project": PROJECT,
        "stage_created": STAGE,
        "store_id": store_id,
        "complete": True,
        "created_at": utc_now(),
        "manifest_sha256": manifest_sha,
        "normalization_fingerprint_sha256": norm_aggregate["normalization_fingerprint_sha256"],
        "normalization_scope": "P1D5_T0_LOCAL_TRAIN_ONLY",
        "old_p0e5_reused": False,
        "shape": [rows, window_length],
        "dtype": CACHE_DTYPE,
        "bytes": expected_bytes,
        "cache_path": str(cache_path),
        "cache_sha256": cache_sha,
        "row_order": "frozen_manifest_csv_row_order_zero_based",
        "transform": CACHE_TRANSFORM,
        "all_values_finite": True,
        "normalized_cache_sum_float64_diagnostic": checksum_sum,
        "normalized_cache_sum_of_squares_float64_diagnostic": checksum_sumsq,
        "normalized_min_observed_during_new_writes": None if normalized_min == float("inf") else normalized_min,
        "normalized_max_observed_during_new_writes": None if normalized_max == float("-inf") else normalized_max,
        "raw_mat_read_for_cache_application": True,
        "future_task_values_used_for_statistics": False,
        "future_task_values_deterministically_transformed_for_cache": True,
        "locked_external_read": False,
        "store_fingerprint_sha256": sha256_object(store_basis),
    }
    atomic_write_json(cache_dir / "cache_index.json", index)
    atomic_write_json(cache_dir / "normalization_statistics.json", norm_aggregate)
    if cache_checkpoint_path(cache_dir).is_file():
        cache_checkpoint_path(cache_dir).unlink()
    audit = {
        "reused": False,
        "processed_record_count": len(processed),
        "processed_record_set_sha256": sha256_object(sorted(processed)),
        "reader_counts": dict(reader_counts),
        "all_values_finite": True,
        "expected_bytes": expected_bytes,
        "actual_bytes": int(cache_path.stat().st_size),
    }
    return cache_path, index, audit


# ============================================================================
# 协议合同、Gate和报告
# ============================================================================
def build_final_protocol(
    config_signature: str,
    p1d4_info: Dict[str, Any],
    p1d2_info: Dict[str, Any],
    frozen_paths: Mapping[str, Path],
    normalization: Dict[str, Any],
    cache_index: Dict[str, Any],
) -> Dict[str, Any]:
    basis = {
        "project": PROJECT,
        "stage": STAGE,
        "revision": REVISION,
        "source_p1d4_candidate_protocol_fingerprint_sha256": EXPECTED_P1D4_PROTOCOL_FINGERPRINT,
        "source_p1d4_completed_sha256": p1d4_info["completed_sha256"],
        "source_p1d2_manifest_sha256": p1d2_info["manifest_sha256"],
        "frozen_manifest_sha256": sha256_file(frozen_paths["manifest"]),
        "frozen_bearing_assignment_sha256": sha256_file(frozen_paths["bearing_assignment"]),
        "frozen_record_task_assignment_sha256": sha256_file(frozen_paths["record_task"]),
        "frozen_t0_normalization_scope_sha256": sha256_file(frozen_paths["t0_scope"]),
        "normalization_fingerprint_sha256": normalization["normalization_fingerprint_sha256"],
        "normalized_cache_store_id": cache_index["store_id"],
        "normalized_cache_sha256": cache_index["cache_sha256"],
        "locked_external_manifest_sha256": EXPECTED_LOCKED_EXTERNAL_SHA256,
        "task_current_classes": TASK_CURRENT_CLASSES,
        "task_new_classes": TASK_NEW_CLASSES,
        "cumulative_classes": CUMULATIVE_CLASSES,
        "healthy_repeat_blocks": HEALTHY_REPEAT_BLOCKS,
        "config_signature_sha256": config_signature,
    }
    fingerprint = sha256_object(basis)
    return {
        "project": PROJECT,
        "stage": STAGE,
        "revision": REVISION,
        "status": "FORMALLY_FROZEN_READY_FOR_DOWNSTREAM_TRAINING",
        "frozen_protocol_fingerprint_sha256": fingerprint,
        "protocol_fingerprint_basis": basis,
        "source_candidate": {
            "p1d4_run": p1d4_info["run_dir"],
            "candidate_protocol_fingerprint_sha256": EXPECTED_P1D4_PROTOCOL_FINGERPRINT,
            "candidate_applied_without_search_or_modification": True,
        },
        "task_protocol": {
            "task_count": 4,
            "task_order": [0, 1, 2, 3],
            "current_classes": TASK_CURRENT_CLASSES,
            "new_classes": TASK_NEW_CLASSES,
            "cumulative_classes": CUMULATIVE_CLASSES,
            "cumulative_class_counts": [2, 3, 4, 6],
            "healthy_recurring_background": True,
            "healthy_repeat_blocks": HEALTHY_REPEAT_BLOCKS,
            "healthy_record_reuse_across_tasks": False,
            "single_model_continuation_required": True,
            "task_identity_available_at_inference": False,
            "unified_seen_class_prediction_required": True,
        },
        "federated_protocol": {
            "client_count": 4,
            "same_physical_instance_cross_client": False,
            "same_record_cross_client": False,
            "raw_data_centralization_allowed_online": False,
            "label_distribution_heterogeneity_retained": True,
            "sample_size_heterogeneity_retained": True,
            "extreme_isolated_bearing_domain_binding_removed": True,
            "client_assignment_search_performed": False,
            "model_metrics_used_for_protocol_selection": False,
        },
        "normalization": {
            "scope": "T0_LOCAL_TRAIN_ONLY",
            "scope_sha256": sha256_file(frozen_paths["t0_scope"]),
            "method": NORMALIZATION_METHOD,
            "normalization_fingerprint_sha256": normalization["normalization_fingerprint_sha256"],
            "global_mean_float64": normalization["global_mean_float64"],
            "global_population_std_float64": normalization["global_population_std_float64"],
            "old_p0e5_reused": False,
            "future_task_values_used_for_statistics": False,
            "cryptographic_secure_aggregation_executed": False,
            "secure_sum_compatible": True,
        },
        "normalized_cache": {
            "store_id": cache_index["store_id"],
            "path": cache_index["cache_path"],
            "shape": cache_index["shape"],
            "dtype": cache_index["dtype"],
            "bytes": cache_index["bytes"],
            "cache_sha256": cache_index["cache_sha256"],
            "row_order": cache_index["row_order"],
        },
        "locked_external": {
            "manifest_sha256": EXPECTED_LOCKED_EXTERNAL_SHA256,
            "read_in_p1d5": False,
            "modified_in_p1d5": False,
        },
        "downstream_constraints": {
            "client_assignment_mutation_allowed": False,
            "task_semantics_mutation_allowed": False,
            "healthy_repeat_block_mutation_allowed": False,
            "normalization_recompute_allowed": False,
            "model_result_driven_protocol_selection_allowed": False,
            "next_stage": "P1-D6_NEW_FROZEN_PROTOCOL_T0_LEARNABILITY_AND_PLAIN_FEDAVG_QUALIFICATION",
        },
    }


def build_gates(
    source_gates: Mapping[str, bool],
    p1d2_gates: Mapping[str, bool],
    frame_gates: Mapping[str, bool],
    frozen_paths: Mapping[str, Path],
    norm_client_df: pd.DataFrame,
    normalization: Dict[str, Any],
    norm_audit: Dict[str, Any],
    cache_path: Path,
    cache_index: Dict[str, Any],
    cache_audit: Dict[str, Any],
    final_protocol: Dict[str, Any],
) -> OrderedDict:
    gates = OrderedDict()
    for prefix, source in [
        ("source_p1d4", source_gates),
        ("source_p1d2", p1d2_gates),
        ("candidate", frame_gates),
    ]:
        for key, value in source.items():
            gates[prefix + "__" + key] = bool(value)

    gates["frozen_manifest_exact_candidate_bytes"] = sha256_file(frozen_paths["manifest"]) == EXPECTED_CANDIDATE_MANIFEST_SHA256
    gates["frozen_assignment_exact_candidate_bytes"] = sha256_file(frozen_paths["bearing_assignment"]) == EXPECTED_CANDIDATE_ASSIGNMENT_SHA256
    gates["frozen_record_task_exact_candidate_bytes"] = sha256_file(frozen_paths["record_task"]) == EXPECTED_CANDIDATE_RECORD_TASK_SHA256
    gates["frozen_t0_scope_exact_candidate_bytes"] = sha256_file(frozen_paths["t0_scope"]) == EXPECTED_CANDIDATE_T0_SCOPE_SHA256
    gates["normalization_four_clients"] = sorted(map(int, norm_client_df["client_id"].tolist())) == EXPECTED_CLIENT_IDS
    gates["normalization_all_clients_nonempty"] = bool((norm_client_df["scalar_count"].astype(int) > 0).all())
    gates["normalization_expected_scalar_count"] = int(normalization["aggregated_scalar_count"]) == EXPECTED_T0_SCOPE_ROWS * EXPECTED_WINDOW_LENGTH
    gates["normalization_processed_record_set_exact"] = bool(norm_audit["processed_record_set_exact"])
    gates["normalization_future_task_rows_zero"] = int(normalization["future_task_rows_used_for_statistics"]) == 0
    gates["normalization_old_p0e5_not_reused"] = normalization["old_p0e5_statistics_reused"] is False
    gates["normalization_mean_finite"] = math.isfinite(float(normalization["global_mean_float64"]))
    gates["normalization_std_positive_finite"] = math.isfinite(float(normalization["global_population_std_float64"])) and float(normalization["global_population_std_float64"]) > 0.0
    gates["normalization_secure_sum_compatible"] = normalization["secure_sum_compatible"] is True
    gates["normalization_crypto_secure_aggregation_not_falsely_claimed"] = normalization["cryptographic_secure_aggregation_executed"] is False
    gates["cache_exists"] = cache_path.is_file()
    gates["cache_bytes_exact"] = int(cache_path.stat().st_size) == int(cache_index["bytes"])
    gates["cache_sha256_exact"] = sha256_file(cache_path) == cache_index["cache_sha256"]
    gates["cache_shape_exact"] = cache_index["shape"] == [EXPECTED_MANIFEST_ROWS, EXPECTED_WINDOW_LENGTH]
    gates["cache_dtype_float32"] = cache_index["dtype"] == CACHE_DTYPE
    gates["cache_all_values_finite"] = cache_index["all_values_finite"] is True and cache_audit["all_values_finite"] is True
    gates["cache_future_values_not_used_for_statistics"] = cache_index["future_task_values_used_for_statistics"] is False
    gates["locked_external_not_read"] = final_protocol["locked_external"]["read_in_p1d5"] is False
    gates["no_model_training"] = True
    gates["no_model_evaluation"] = True
    gates["no_protocol_search"] = final_protocol["source_candidate"]["candidate_applied_without_search_or_modification"] is True
    gates["formal_protocol_fingerprint_valid"] = final_protocol["frozen_protocol_fingerprint_sha256"] == sha256_object(final_protocol["protocol_fingerprint_basis"])
    return gates


def make_report(
    verdict: str,
    gates: Mapping[str, bool],
    p1d4_info: Dict[str, Any],
    frozen_paths: Mapping[str, Path],
    manifest: pd.DataFrame,
    scope: pd.DataFrame,
    norm_client_df: pd.DataFrame,
    normalization: Dict[str, Any],
    cache_index: Dict[str, Any],
    final_protocol: Dict[str, Any],
    run_dir: Path,
) -> str:
    failed = [k for k, v in gates.items() if not v]
    lines = []
    lines.append("=" * 128)
    lines.append("SAS-FCIL PADERBORN P1-D5 | 受控统计异质性四任务协议应用、联邦归一化重算与正式冻结")
    lines.append("=" * 128)
    lines.append("结论代码                    : %s" % verdict)
    if verdict == PASS_VERDICT:
        cn = (
            "P1-D4唯一候选四任务协议已原样应用并正式冻结；仅用新T0 local_train按客户端可加统计重算归一化，"
            "全部开发窗口已按冻结统计写入新缓存。后续不得再调整客户端槽位、任务语义或归一化。"
        )
    else:
        cn = "协议应用、联邦归一化或缓存冻结存在失败项；禁止进入模型训练。"
    lines.append("中文结论                    : %s" % cn)
    lines.append("来源P1-D4                   : %s" % p1d4_info["run_dir"])
    lines.append("P1-D4候选协议指纹           : %s" % EXPECTED_P1D4_PROTOCOL_FINGERPRINT)
    lines.append("正式冻结协议指纹            : %s" % final_protocol["frozen_protocol_fingerprint_sha256"])
    lines.append("正式开发清单SHA256          : %s" % sha256_file(frozen_paths["manifest"]))
    lines.append("正式T0归一化范围SHA256      : %s" % sha256_file(frozen_paths["t0_scope"]))
    lines.append("任务数                      : 4")
    lines.append("当前任务类别                : T0=HEALTHY+ART_OR | T1=HEALTHY+ART_IR | T2=HEALTHY+REAL_OR | T3=HEALTHY+REAL_IR+REAL_MIXED")
    lines.append("累计类别数                  : 2 -> 3 -> 4 -> 6")
    lines.append("开发窗口总数                : %d" % len(manifest))
    lines.append("T0归一化授权窗口            : %d" % len(scope))
    lines.append("原始MAT读取                 : True（T0统计 + 全开发缓存确定性转换）")
    lines.append("锁定外部集合读取            : False")
    lines.append("模型训练/评估               : False / False")
    lines.append("旧P0-E5归一化复用           : False")
    lines.append("未来任务窗口参与统计         : False")
    lines.append("密码学安全聚合实际执行       : False（仅执行安全求和兼容的离线分区模拟）")
    lines.append("Gate                        : %d/%d通过" % (sum(bool(v) for v in gates.values()), len(gates)))
    if failed:
        lines.append("失败Gate                    : %s" % ", ".join(failed))
    lines.append("-" * 128)
    lines.append("联邦归一化客户端可加统计：")
    for row in norm_client_df.to_dict("records"):
        lines.append(
            "client=%d | windows=%d | records=%d | count=%d | local_mean=%.10f | local_pop_std=%.10f"
            % (
                int(row["client_id"]), int(row["authorized_windows"]), int(row["authorized_records"]),
                int(row["scalar_count"]), float(row["local_mean_diagnostic_only"]),
                float(row["local_population_std_diagnostic_only"]),
            )
        )
    lines.append("-" * 128)
    lines.append("聚合后全局均值              : %.15g" % float(normalization["global_mean_float64"]))
    lines.append("聚合后总体标准差            : %.15g" % float(normalization["global_population_std_float64"]))
    lines.append("新归一化指纹                : %s" % normalization["normalization_fingerprint_sha256"])
    lines.append("新缓存store_id              : %s" % cache_index["store_id"])
    lines.append("新缓存路径                  : %s" % cache_index["cache_path"])
    lines.append("新缓存形状/类型             : %s / %s" % (cache_index["shape"], cache_index["dtype"]))
    lines.append("新缓存大小                  : %s" % human_bytes(int(cache_index["bytes"])))
    lines.append("新缓存SHA256               : %s" % cache_index["cache_sha256"])
    lines.append("-" * 128)
    if verdict == PASS_VERDICT:
        lines.append("下一步                      : 进入P1-D6：新冻结协议下T0集中式可学性、客户端本地诊断与普通FedAvg单随机种子42资格；不得先重跑全部方法。")
    else:
        lines.append("下一步                      : 停止训练，检查失败Gate、原始MAT读取接口或缓存完整性；不得修改P1-D4候选槽位以绕过失败。")
    lines.append("run_dir                    : %s" % run_dir)
    lines.append("bundle                     : %s" % (run_dir / "submit_bundle.zip"))
    lines.append("=" * 128)
    return "\n".join(lines) + "\n"


# ============================================================================
# 主流程
# ============================================================================
def run_stage(args: argparse.Namespace) -> int:
    p1d4_run = Path(args.source_p1d4_run).resolve()
    p1d2_run = Path(args.source_p1d2_run).resolve()
    raw_root = Path(args.raw_root).resolve()
    result_root = Path(args.result_root).resolve()
    cache_root = Path(args.cache_root).resolve()

    print_rule("=")
    print("SAS-FCIL PADERBORN STAGE P1-D5 v1 | 四任务协议应用、联邦归一化重算与正式冻结")
    print_rule("=")
    print("脚本                      : %s" % SCRIPT_NAME)
    print("revision                  : %s" % REVISION)
    print("P1-D4来源                 : %s" % p1d4_run)
    print("P1-D2来源                 : %s" % p1d2_run)
    print("原始数据根                : %s" % raw_root)
    print("缓存根                    : %s" % cache_root)
    print("preflight_only            : %s" % bool_text(args.preflight_only))
    print("force_restart             : %s" % bool_text(args.force_restart))
    print("rebuild_cache             : %s" % bool_text(args.rebuild_cache))
    print("模型训练/评估             : False / False")
    print("锁定外部集合读取          : False")
    print_rule()

    require_dir(p1d4_run, "P1-D4来源")
    require_dir(p1d2_run, "P1-D2来源")
    require_dir(raw_root, "原始数据根")
    p1d4_info, p1d4_gates = validate_p1d4_source(p1d4_run)
    p1d2_info, p1d2_gates = validate_p1d2_source(p1d2_run)
    if not all(p1d4_gates.values()):
        raise RuntimeError("P1-D4来源验证失败: %s" % [k for k, v in p1d4_gates.items() if not v])
    if not all(p1d2_gates.values()):
        raise RuntimeError("P1-D2来源验证失败: %s" % [k for k, v in p1d2_gates.items() if not v])

    candidate = pd.read_csv(p1d4_info["manifest_path"])
    scope = pd.read_csv(p1d4_info["t0_scope_path"])
    source_p1d2 = pd.read_csv(p1d2_info["manifest_path"])
    frame_gates = validate_candidate_frames(candidate, scope, source_p1d2)
    if not all(frame_gates.values()):
        raise RuntimeError("候选清单静态复核失败: %s" % [k for k, v in frame_gates.items() if not v])

    raw_relative_paths = sorted(candidate["relative_path"].astype(str).unique())
    missing_raw = [rel for rel in raw_relative_paths if not (raw_root / rel).is_file()]
    preflight_gates = OrderedDict()
    preflight_gates.update(("p1d4__" + k, bool(v)) for k, v in p1d4_gates.items())
    preflight_gates.update(("p1d2__" + k, bool(v)) for k, v in p1d2_gates.items())
    preflight_gates.update(("candidate__" + k, bool(v)) for k, v in frame_gates.items())
    preflight_gates["scipy_available"] = scipy is not None
    preflight_gates["all_raw_mat_files_exist"] = len(missing_raw) == 0
    preflight_gates["raw_file_count_matches_manifest_records"] = len(raw_relative_paths) == candidate["record_identity_sha256"].nunique()
    preflight_gates["cache_root_parent_writable"] = os.access(str(cache_root.parent), os.W_OK) if cache_root.parent.exists() else os.access(str(cache_root.parent.parent), os.W_OK)
    if not all(preflight_gates.values()):
        raise RuntimeError("P1-D5前置检查失败: %s" % [k for k, v in preflight_gates.items() if not v])

    config_basis = {
        "project": PROJECT,
        "stage": STAGE,
        "revision": REVISION,
        "source_p1d4_completed_sha256": p1d4_info["completed_sha256"],
        "source_p1d4_candidate_protocol_fingerprint_sha256": EXPECTED_P1D4_PROTOCOL_FINGERPRINT,
        "candidate_manifest_sha256": EXPECTED_CANDIDATE_MANIFEST_SHA256,
        "candidate_assignment_sha256": EXPECTED_CANDIDATE_ASSIGNMENT_SHA256,
        "candidate_record_task_sha256": EXPECTED_CANDIDATE_RECORD_TASK_SHA256,
        "candidate_t0_scope_sha256": EXPECTED_CANDIDATE_T0_SCOPE_SHA256,
        "source_p1d2_manifest_sha256": EXPECTED_SOURCE_P1D2_MANIFEST_SHA256,
        "raw_root": str(raw_root),
        "cache_root": str(cache_root),
        "normalization_method": NORMALIZATION_METHOD,
        "cache_transform": CACHE_TRANSFORM,
        "cache_dtype": CACHE_DTYPE,
        "manifest_rows": EXPECTED_MANIFEST_ROWS,
        "window_length": EXPECTED_WINDOW_LENGTH,
    }
    config_signature = sha256_object(config_basis)
    run_dir = result_root / ("run_" + config_signature[:16])

    if args.force_restart and run_dir.exists():
        safe_remove_tree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    completed = load_completed_if_reusable(run_dir, config_signature)
    if completed is not None:
        print("[REUSE COMPLETED] %s" % run_dir)
        print("结论代码                  : %s" % completed.get("verdict"))
        print("正式冻结协议指纹          : %s" % completed.get("frozen_protocol_fingerprint_sha256"))
        print("bundle                    : %s" % (run_dir / "submit_bundle.zip"))
        return 0 if completed.get("verdict") == PASS_VERDICT else 2

    atomic_write_json(run_dir / "run_config.json", {
        "script": SCRIPT_NAME,
        "revision": REVISION,
        "generated_at": utc_now(),
        "config_signature_sha256": config_signature,
        "config_basis": config_basis,
        "arguments": vars(args),
    })
    atomic_write_json(run_dir / "preflight_gate_checks.json", preflight_gates)
    atomic_write_json(run_dir / "source_p1d4_validation.json", {"info": p1d4_info, "gates": p1d4_gates})
    atomic_write_json(run_dir / "source_p1d2_validation.json", {"info": p1d2_info, "gates": p1d2_gates})
    atomic_write_json(run_dir / "candidate_revalidation.json", frame_gates)

    if args.preflight_only:
        print("P1-D5前置检查通过；未读取MAT、未重算归一化、未写缓存。")
        print("run_dir                  : %s" % run_dir)
        return 0

    # 正式应用候选文件，保持字节完全一致。
    frozen_paths = apply_candidate_exactly(p1d4_info, run_dir)
    manifest = pd.read_csv(frozen_paths["manifest"])
    scope_frozen = pd.read_csv(frozen_paths["t0_scope"])

    cache_row_index = manifest[[
        "window_id", "window_identity_sha256", "record_identity_sha256", "relative_path"
    ]].copy()
    cache_row_index.insert(0, "cache_row_index", np.arange(len(manifest), dtype=np.int64))
    atomic_write_csv(run_dir / "cache_row_index.csv", cache_row_index)

    print("正式开发清单             : %s" % frozen_paths["manifest"])
    print("正式清单SHA256           : %s" % sha256_file(frozen_paths["manifest"]))
    print("正式T0归一化范围         : %s" % frozen_paths["t0_scope"])
    print("T0授权窗口               : %d" % len(scope_frozen))
    print_rule()

    norm_client_df, normalization, norm_audit = compute_federated_normalization_stats(
        scope_frozen,
        manifest,
        raw_root,
        run_dir,
        config_signature,
        args.stats_checkpoint_every,
    )
    atomic_write_csv(run_dir / "federated_normalization_client_statistics.csv", norm_client_df)
    atomic_write_json(run_dir / "federated_normalization_aggregate.json", normalization)
    atomic_write_json(run_dir / "federated_normalization_computation_audit.json", norm_audit)
    atomic_write_json(run_dir / "federated_normalization_contract.json", {
        "project": PROJECT,
        "stage": STAGE,
        "statistics_scope": "T0_LOCAL_TRAIN_ONLY",
        "scope_rows": len(scope_frozen),
        "scope_sha256": sha256_file(frozen_paths["t0_scope"]),
        "method": NORMALIZATION_METHOD,
        "logical_client_local_statistics": ["count", "sum", "sum_of_squares"],
        "server_receives_only_additive_statistics_in_protocol": True,
        "execution_mode_in_this_offline_script": "single_process_partition_simulation",
        "cryptographic_secure_aggregation_executed": False,
        "secure_aggregation_compatible": True,
        "raw_samples_exported_as_artifacts": False,
        "future_task_values_used_for_statistics": False,
        "old_p0e5_reused": False,
        "normalization_fingerprint_sha256": normalization["normalization_fingerprint_sha256"],
    })
    print("聚合全局均值             : %.15g" % normalization["global_mean_float64"])
    print("聚合总体标准差           : %.15g" % normalization["global_population_std_float64"])
    print("新归一化指纹             : %s" % normalization["normalization_fingerprint_sha256"])
    print_rule()

    cache_path, cache_index, cache_audit = build_normalized_cache(
        manifest,
        raw_root,
        cache_root,
        sha256_file(frozen_paths["manifest"]),
        normalization,
        config_signature,
        args.cache_checkpoint_every,
        args.rebuild_cache,
    )
    atomic_write_json(run_dir / "normalized_cache_contract.json", cache_index)
    atomic_write_json(run_dir / "normalized_cache_build_audit.json", cache_audit)

    final_protocol = build_final_protocol(
        config_signature,
        p1d4_info,
        p1d2_info,
        frozen_paths,
        normalization,
        cache_index,
    )
    atomic_write_json(run_dir / "FROZEN_CONTROLLED_FOUR_TASK_PROTOCOL_P1D5.json", final_protocol)
    atomic_write_text(
        run_dir / "FROZEN_CONTROLLED_FOUR_TASK_PROTOCOL_P1D5.sha256",
        final_protocol["frozen_protocol_fingerprint_sha256"] + "\n",
    )

    temporal_contract = {
        "project": PROJECT,
        "stage": STAGE,
        "status": "FROZEN",
        "task_order": [0, 1, 2, 3],
        "current_classes": TASK_CURRENT_CLASSES,
        "new_classes": TASK_NEW_CLASSES,
        "cumulative_classes": CUMULATIVE_CLASSES,
        "healthy_recurs": True,
        "healthy_repeat_blocks": HEALTHY_REPEAT_BLOCKS,
        "healthy_record_reuse": False,
        "future_fault_class_visible_early": False,
        "single_model_continuation_required": True,
        "task_identity_available_at_inference": False,
        "unified_seen_class_prediction_required": True,
    }
    federated_contract = {
        "project": PROJECT,
        "stage": STAGE,
        "status": "FROZEN",
        "client_count": 4,
        "same_physical_instance_cross_client": False,
        "same_record_cross_client": False,
        "raw_data_centralization_allowed_online": False,
        "client_label_distributions_identical": False,
        "client_sample_sizes_identical": False,
        "client_operating_support_aligned": True,
        "extreme_client_isolated_domain_binding_removed": True,
        "federated_meaning_cn": (
            "四客户端持有互斥完整物理实例与原始记录；标签比例、样本量和新类到达支持仍不同，"
            "服务器在线阶段不可访问原始信号。协议只去除阻塞基础学习的极端孤立轴承域绑定。"
        ),
    }
    privacy_contract = {
        "project": PROJECT,
        "stage": STAGE,
        "status": "FROZEN",
        "raw_mat_read_in_p1d5": True,
        "raw_mat_read_purpose": "T0授权范围可加统计与冻结统计下全开发缓存确定性转换",
        "locked_external_manifest_read_in_p1d5": False,
        "locked_external_values_read_in_p1d5": False,
        "model_training_in_p1d5": False,
        "model_evaluation_in_p1d5": False,
        "server_raw_samples_allowed_online": False,
        "server_labels_allowed_online": False,
        "per_sample_gradients_allowed_online": False,
        "private_activations_allowed_online": False,
        "normalization_execution_mode": "single_process_offline_partition_simulation",
        "cryptographic_secure_aggregation_executed": False,
        "secure_sum_compatible": True,
        "future_task_values_used_for_normalization_statistics": False,
    }
    atomic_write_json(run_dir / "temporal_incremental_contract.json", temporal_contract)
    atomic_write_json(run_dir / "federated_meaning_contract.json", federated_contract)
    atomic_write_json(run_dir / "privacy_boundary_contract.json", privacy_contract)

    gates = build_gates(
        p1d4_gates,
        p1d2_gates,
        frame_gates,
        frozen_paths,
        norm_client_df,
        normalization,
        norm_audit,
        cache_path,
        cache_index,
        cache_audit,
        final_protocol,
    )
    verdict = PASS_VERDICT if all(gates.values()) else HOLD_VERDICT
    atomic_write_json(run_dir / "gate_checks.json", gates)

    diagnostic = {
        "project": PROJECT,
        "stage": STAGE,
        "revision": REVISION,
        "verdict": verdict,
        "all_gates_pass": all(gates.values()),
        "gate_pass_count": sum(bool(v) for v in gates.values()),
        "gate_total": len(gates),
        "failed_gates": [k for k, v in gates.items() if not v],
        "source_p1d4_candidate_protocol_fingerprint_sha256": EXPECTED_P1D4_PROTOCOL_FINGERPRINT,
        "frozen_protocol_fingerprint_sha256": final_protocol["frozen_protocol_fingerprint_sha256"],
        "frozen_manifest_sha256": sha256_file(frozen_paths["manifest"]),
        "normalization_fingerprint_sha256": normalization["normalization_fingerprint_sha256"],
        "global_mean_float64": normalization["global_mean_float64"],
        "global_population_std_float64": normalization["global_population_std_float64"],
        "normalized_cache_store_id": cache_index["store_id"],
        "normalized_cache_path": str(cache_path),
        "normalized_cache_sha256": cache_index["cache_sha256"],
        "raw_mat_read": True,
        "locked_external_read": False,
        "model_training": False,
        "model_evaluation": False,
        "old_p0e5_reused": False,
        "future_task_values_used_for_statistics": False,
        "protocol_search_performed": False,
        "next_stage": (
            "P1-D6_NEW_FROZEN_PROTOCOL_T0_LEARNABILITY_AND_PLAIN_FEDAVG_QUALIFICATION"
            if verdict == PASS_VERDICT
            else "STOP_AND_REVIEW_P1D5_FAILED_GATES"
        ),
    }
    atomic_write_json(run_dir / "diagnostic_summary.json", diagnostic)

    report = make_report(
        verdict,
        gates,
        p1d4_info,
        frozen_paths,
        manifest,
        scope_frozen,
        norm_client_df,
        normalization,
        cache_index,
        final_protocol,
        run_dir,
    )
    atomic_write_text(run_dir / "stage_p1d5_v1_report.txt", report)
    print(report, end="", flush=True)

    script_source = Path(__file__).resolve()
    if script_source.is_file():
        shutil.copy2(str(script_source), str(run_dir / "SCRIPT_SNAPSHOT.py"))
    atomic_write_json(run_dir / "IMPLEMENTATION_INFO.json", {
        "script": SCRIPT_NAME,
        "revision": REVISION,
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": None if scipy is None else scipy.__version__,
        "h5py": None if h5py is None else h5py.__version__,
        "generated_at": utc_now(),
        "normalization_method": NORMALIZATION_METHOD,
        "cache_transform": CACHE_TRANSFORM,
        "model_training": False,
        "model_evaluation": False,
    })
    atomic_write_text(
        run_dir / "README_STAGE_P1D5.txt",
        (
            "P1-D5已将P1-D4唯一候选协议原样应用并正式冻结。归一化统计仅来自新T0 local_train的"
            "客户端可加count/sum/sum_of_squares；缓存本体位于normalized_cache_contract.json记录的共享路径。\n"
        ),
    )

    required_files = [
        "run_config.json",
        "preflight_gate_checks.json",
        "source_p1d4_validation.json",
        "source_p1d2_validation.json",
        "candidate_revalidation.json",
        "frozen_controlled_development_window_manifest.csv",
        "frozen_bearing_client_assignment.csv",
        "frozen_record_task_assignment.csv",
        "frozen_t0_normalization_scope.csv",
        "cache_row_index.csv",
        "federated_normalization_client_statistics.csv",
        "federated_normalization_aggregate.json",
        "federated_normalization_computation_audit.json",
        "federated_normalization_contract.json",
        "normalized_cache_contract.json",
        "normalized_cache_build_audit.json",
        "FROZEN_CONTROLLED_FOUR_TASK_PROTOCOL_P1D5.json",
        "FROZEN_CONTROLLED_FOUR_TASK_PROTOCOL_P1D5.sha256",
        "temporal_incremental_contract.json",
        "federated_meaning_contract.json",
        "privacy_boundary_contract.json",
        "gate_checks.json",
        "diagnostic_summary.json",
        "stage_p1d5_v1_report.txt",
        "SCRIPT_SNAPSHOT.py",
        "IMPLEMENTATION_INFO.json",
        "README_STAGE_P1D5.txt",
    ]
    integrity = build_artifact_integrity(run_dir, required_files)
    atomic_write_json(run_dir / "artifact_integrity.json", integrity)
    bundle = create_submit_bundle(run_dir, required_files + ["artifact_integrity.json"])

    completed_payload = {
        "project": PROJECT,
        "stage": STAGE,
        "revision": REVISION,
        "script": SCRIPT_NAME,
        "completed_at": utc_now(),
        "config_signature_sha256": config_signature,
        "verdict": verdict,
        "all_gates_pass": all(gates.values()),
        "frozen_protocol_fingerprint_sha256": final_protocol["frozen_protocol_fingerprint_sha256"],
        "frozen_manifest_sha256": sha256_file(frozen_paths["manifest"]),
        "normalization_fingerprint_sha256": normalization["normalization_fingerprint_sha256"],
        "global_mean_float64": normalization["global_mean_float64"],
        "global_population_std_float64": normalization["global_population_std_float64"],
        "normalized_cache_store_id": cache_index["store_id"],
        "normalized_cache_path": str(cache_path),
        "normalized_cache_sha256": cache_index["cache_sha256"],
        "model_training": False,
        "model_evaluation": False,
        "raw_mat_read": True,
        "locked_external_read": False,
        "protocol_formally_frozen": verdict == PASS_VERDICT,
        "submit_bundle_sha256": sha256_file(bundle),
    }
    atomic_write_json(run_dir / "COMPLETED.json", completed_payload)

    print("run_dir                    : %s" % run_dir)
    print("bundle                     : %s" % bundle)
    print("bundle SHA256              : %s" % sha256_file(bundle))
    return 0 if verdict == PASS_VERDICT else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAS-FCIL Paderborn P1-D5四任务协议应用、联邦归一化重算与正式冻结"
    )
    parser.add_argument("--source-p1d4-run", default=DEFAULT_P1D4_RUN)
    parser.add_argument("--source-p1d2-run", default=DEFAULT_P1D2_RUN)
    parser.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    parser.add_argument("--result-root", default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--force-restart", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--stats-checkpoint-every", type=int, default=10)
    parser.add_argument("--cache-checkpoint-every", type=int, default=20)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.stats_checkpoint_every <= 0 or args.cache_checkpoint_every <= 0:
            raise ValueError("checkpoint-every必须为正整数")
        return run_stage(args)
    except Exception as exc:
        print_rule("!")
        print("P1-D5 v1 FAILED: %s: %s" % (type(exc).__name__, exc), flush=True)
        traceback.print_exc()
        print_rule("!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
