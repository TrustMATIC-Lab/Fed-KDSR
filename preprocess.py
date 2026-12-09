#!/usr/bin/env python3
"""Restore the frozen PU H1 cache from raw MATs using unchanged P1-D5 functions.

This is preprocessing recovery, not a P0/P1 research run or a training release.
No previous experiment run directories are inputs. Python 3.8+.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent
PROTOCOL = "PU_H1_NATIVE_CACHE_RECOVERY_V1"
MANIFEST = "frozen_hardpu_development_window_manifest.csv"
SCOPE = "frozen_t0_normalization_scope.csv"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def load_native():
    reference = read(ROOT / "REFERENCES.json")
    path = ROOT / "native_preprocessing.py"
    require(digest(path) == reference["native_sha256"], "Bundled native P1-D5 source SHA mismatch")
    spec = importlib.util.spec_from_file_location("pu_h1_native_p1d5", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    require(module.loadmat is not None, "SciPy is required: install scipy in the active Python environment")
    return module, reference


def validate_frames(frame, scope):
    require(len(frame) == 113756, "H1 manifest row count mismatch")
    require(frame["window_identity_sha256"].is_unique, "Duplicate manifest window identity")
    require(set(frame["role_scope"]) == {"DEVELOPMENT"}, "Non-development row in H1 manifest")
    require(frame["record_role"].value_counts().to_dict() == {
        "local_train": 62028, "local_validation": 25870, "local_test": 25858
    }, "H1 train/validation/test window counts mismatch")
    require(frame["relative_path"].nunique() == 2079, "H1 record count mismatch")
    require(frame["bearing_code"].nunique() == 26, "H1 development bearing count mismatch")
    require(set(frame["client_id"].astype(int)) == {0, 1, 2, 3}, "Client IDs mismatch")
    require(set(frame["task_index"].astype(int)) == {0, 1, 2, 3}, "Industrial-4 native tasks mismatch")
    require(set(frame["window_length"].astype(int)) == {4096}, "Window length mismatch")
    require(((frame["end_sample_exclusive"] - frame["start_sample"]) == 4096).all(), "Invalid window bounds")
    require((frame["start_sample"] >= 0).all(), "Negative start sample")
    require((frame["end_sample_exclusive"] <= frame["signal_length"]).all(), "Window exceeds record length")
    expected = frame[(frame["task_index"].astype(int) == 0) & (frame["record_role"] == "local_train")]
    require(len(scope) == len(expected) == 17268, "T0 local_train scope count mismatch")
    require(scope["window_identity_sha256"].is_unique, "Duplicate scope window")
    require(set(scope["window_identity_sha256"]) == set(expected["window_identity_sha256"]), "Scope differs from T0 local_train")
    columns = ["relative_path", "record_identity_sha256", "physical_instance_id", "bearing_code",
               "semantic_class", "client_id", "task_index", "record_role", "start_sample",
               "end_sample_exclusive", "window_length", "channel_pattern", "channel_name"]
    selected = expected.set_index("window_identity_sha256").loc[scope["window_identity_sha256"], columns]
    actual = scope.set_index("window_identity_sha256")[columns]
    require(selected.equals(actual), "Scope metadata differs from manifest")
    require(set(scope["channel_name"]) == {"vibration_1"}, "Unexpected signal channel")
    require(set(scope["channel_pattern"]) == {"<ROOT>.Y[6].Data"}, "Unexpected MAT field path")
    require(scope["record_identity_sha256"].nunique() == 347, "T0 scope record count mismatch")
    for field in ("client_id", "task_index", "record_role", "relative_path", "signal_length"):
        require(frame.groupby("record_identity_sha256")[field].nunique().max() == 1,
                "Record crosses metadata field: " + field)
    require(frame.groupby("physical_instance_id")["client_id"].nunique().max() == 1,
            "Physical bearing crosses clients")


def check_stats(observed, reference):
    require(observed["aggregated_scalar_count"] == reference["aggregated_scalar_count"],
            "Normalization scalar count mismatch")
    report = {}
    for key in ("global_mean_float64", "global_population_std_float64"):
        current, frozen = float(observed[key]), float(reference[key])
        require(math.isfinite(current) and math.isclose(current, frozen, rel_tol=0.0, abs_tol=5e-12),
                "Raw T0 normalization differs from frozen reference: " + key)
        report[key] = {"recomputed": current, "frozen": frozen, "absolute_difference": abs(current - frozen)}
    expected = {int(row["client_id"]): row for row in reference["client_additive_statistics"]}
    require(len(observed["client_additive_statistics"]) == 4, "Missing client statistics")
    for row in observed["client_additive_statistics"]:
        frozen = expected[int(row["client_id"])]
        require(row["scalar_count"] == frozen["scalar_count"], "Per-client scalar count mismatch")
        for key in ("sum_float64", "sum_of_squares_float64"):
            require(math.isclose(float(row[key]), float(frozen[key]), rel_tol=1e-10, abs_tol=1e-8),
                    "Per-client raw statistics mismatch: " + key)
    report["recomputed_fingerprint_exact"] = (
        observed["normalization_fingerprint_sha256"] == reference["normalization_fingerprint_sha256"])
    report["cache_uses"] = "frozen mean/std after independent raw T0-only statistics check"
    return report


def assert_cache(contract, reference, path):
    for key in ("cache_sha256", "manifest_sha256", "normalization_fingerprint_sha256",
                "store_id", "shape", "dtype", "bytes", "row_order", "transform"):
        require(contract.get(key) == reference[key], "Rebuilt cache identity differs: " + key)
    require(Path(path).stat().st_size == reference["bytes"], "Rebuilt cache byte count differs")
    require(digest(path) == reference["cache_sha256"], "Rebuilt cache SHA256 differs from original")


def run(args):
    import pandas as pd
    module, reference = load_native()
    profile = Path(args.profile_dir).expanduser().resolve()
    raw = Path(args.raw_root).expanduser().resolve()
    require(profile.is_dir(), "Profile directory missing: " + str(profile))
    require(raw.is_dir(), "PUFull raw directory missing: " + str(raw))
    for name, sha in reference["profile_files"].items():
        path = profile / name
        require(path.is_file(), "Required frozen preprocessing input missing: " + str(path))
        require(digest(path) == sha, "Frozen preprocessing file SHA mismatch: " + name)
    frame = pd.read_csv(profile / MANIFEST)
    scope = pd.read_csv(profile / SCOPE)
    validate_frames(frame, scope)
    norm = read(profile / "federated_normalization_aggregate.json")
    contract = read(profile / "normalized_cache_contract.json")
    frozen = read(profile / "FROZEN_HARDPU_PROFILE_H1_MODERATE80.json")
    require(module.sha256_object(frozen["protocol_fingerprint_basis"]) == frozen["hardpu_profile_fingerprint_sha256"],
            "Frozen profile fingerprint mismatch")
    require(norm["normalization_fingerprint_sha256"] == reference["normalization_fingerprint_sha256"],
            "Frozen normalization identity mismatch")
    # Resolve only manifest-authorized paths, never enumerate/read other PU signals.
    missing = []
    for value in frame["relative_path"].unique():
        path = (raw / str(value)).resolve()
        require(raw in path.parents, "Raw path escapes PUFull: " + str(value))
        if not path.is_file():
            missing.append(str(path))
    require(not missing, "Missing raw MAT files (%d): %s" % (len(missing), missing[:5]))
    audit_root = Path(args.audit_root).expanduser().resolve()
    cache_root = Path(args.cache_root).expanduser().resolve()
    basis = {"protocol": PROTOCOL, "native_sha256": reference["native_sha256"],
             "profile_files": reference["profile_files"], "raw_root": str(raw),
             "cache_root": str(cache_root)}
    signature = module.sha256_object(basis)
    audit_root.mkdir(parents=True, exist_ok=True)
    identity_path = audit_root / "RECOVERY_IDENTITY.json"
    if identity_path.is_file():
        require(read(identity_path) == basis, "Recovery output directory belongs to a different identity")
    else:
        write(identity_path, basis)
    preflight = {"status": "H1_CACHE_PREFLIGHT_PASS", "protocol": PROTOCOL,
                 "manifest_rows": len(frame), "raw_records_present": 2079, "bearings": 26,
                 "normalization_windows": len(scope), "normalization_records": 347,
                 "expected_cache_sha256": reference["cache_sha256"],
                 "raw_signal_values_read": False, "training_run": False}
    write(audit_root / "PREFLIGHT.json", preflight)
    print(json.dumps(preflight), flush=True)
    if args.mode == "preflight":
        return
    write(audit_root / "RECOVERY_STATUS.json", {"status": "BUILDING", "training_run": False})
    stats_dir = audit_root / "t0_stats"
    stats_dir.mkdir(exist_ok=True)
    client_df, observed, stats_audit = module.compute_federated_normalization_stats(
        scope, frame, raw, stats_dir, signature, 16)
    stats_report = check_stats(observed, norm)
    write(audit_root / "RAW_T0_STATS_CHECK.json", stats_report)
    write(audit_root / "recomputed_normalization_aggregate.json", observed)
    write(audit_root / "native_stats_audit.json", stats_audit)
    client_df.to_csv(audit_root / "recomputed_client_statistics.csv", index=False)
    # Original constants keep cache bytes stable across harmless reduction roundoff.
    # Reuse exact native window reading / float64-to-float32 transform / row ordering.
    cache_path, rebuilt, cache_audit = module.build_normalized_cache(
        frame, raw, cache_root, reference["manifest_sha256"], norm, signature, 16, False)
    assert_cache(rebuilt, contract, cache_path)
    result = {"status": "H1_CACHE_REBUILT_AND_SHA256_MATCHED", "protocol": PROTOCOL,
              "cache_path": str(cache_path), "cache_sha256": digest(cache_path),
              "shape": rebuilt["shape"], "bytes": rebuilt["bytes"],
              "original_cache_bytes_restored": True, "t0_raw_statistics_checked": True,
              "training_run": False, "model_evaluation": False, "locked_external_read": False,
              "old_run_directories_required": False,
              "does_not_restore_q1_q3_training_state": True}
    write(audit_root / "rebuilt_cache_contract.json", rebuilt)
    write(audit_root / "native_cache_audit.json", cache_audit)
    write(audit_root / "RECOVERY_STATUS.json", result)
    write(audit_root / "CACHE_RECOVERY_COMPLETE.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "build"), default="preflight")
    parser.add_argument("--profile-dir", default="/root/data/code/hardpu_bundle_restore_v1/profiles/H1_MODERATE80")
    parser.add_argument("--raw-root", default="/root/data/raw_data/PUFull")
    parser.add_argument("--cache-root", default="/root/data/code/results/sas_fcil_paderborn_hardpu_normalized_window_store")
    parser.add_argument("--audit-root", default="/root/data/code/results/pu_h1_cache_rebuild_native_20261030_v1")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        # A failed recheck must revoke the current status rather than look complete.
        failure = {"status": "FAILED", "error": str(exc), "training_run": False}
        # Do not write to an audit folder with another recovery identity.
        audit = Path(args.audit_root).expanduser().resolve()
        print(json.dumps(failure), file=sys.stderr, flush=True)
        if (audit / "RECOVERY_IDENTITY.json").is_file():
            identity = read(audit / "RECOVERY_IDENTITY.json")
            if identity.get("raw_root") == str(Path(args.raw_root).expanduser().resolve()) and identity.get("cache_root") == str(Path(args.cache_root).expanduser().resolve()):
                write(audit / "RECOVERY_STATUS.json", failure)
                complete = audit / "CACHE_RECOVERY_COMPLETE.json"
                if complete.is_file():
                    complete.unlink()
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
