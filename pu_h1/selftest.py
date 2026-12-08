#!/usr/bin/env python3
"""CPU-only synthetic MAT integration checks; no PUFull or Torch required."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.io import savemat

import rebuild_cache as recovery


def rejects(function, message):
    try:
        function()
    except RuntimeError:
        return
    raise AssertionError(message)


def run():
    native, reference = recovery.load_native()
    for name in ("rebuild_cache.py", "selftest.py", "native_preprocessing.py"):
        ast.parse((recovery.ROOT / name).read_text(encoding="utf-8"), feature_version=(3, 8))
    with tempfile.TemporaryDirectory(prefix="pu_h1_cache_selftest_") as directory:
        root = Path(directory)
        raw, stats_dir = root / "raw", root / "stats"
        raw.mkdir()
        stats_dir.mkdir()
        rows, signals = [], {}
        for client in range(4):
            for role_index, role in enumerate(("local_train", "local_validation", "local_test")):
                filename = "c%d_role%d.mat" % (client, role_index)
                # Large held-out offsets expose fitting on non-train data.
                signal = np.arange(8192, dtype=np.float64) / 1024.0 + client + 1000 * role_index
                channels = np.empty((1, 7), dtype=object)
                for j in range(7):
                    channels[0, j] = {"Data": signal if j == 6 else np.zeros_like(signal), "Name": "vibration_1" if j == 6 else "other"}
                savemat(str(raw / filename), {Path(filename).stem: {"Y": channels}})
                signals[filename] = signal
                restored, reader = native.read_paderborn_signal(raw / filename)
                assert reader == "scipy.io.loadmat" and np.array_equal(restored, signal)
                record_id = hashlib.sha256(filename.encode()).hexdigest()
                for window in range(2):
                    rows.append({"relative_path": filename, "record_identity_sha256": record_id,
                                 "client_id": client, "task_index": 0 if role_index < 2 else 1,
                                 "record_role": role, "signal_length": len(signal),
                                 "start_sample": window * 4096, "end_sample_exclusive": (window + 1) * 4096})
        frame = pd.DataFrame(list(reversed(rows)))
        scope = frame[(frame.task_index == 0) & (frame.record_role == "local_train")].copy()
        _, norm, audit = native.compute_federated_normalization_stats(scope, frame, raw, stats_dir, "synthetic", 1)
        expected_train = np.concatenate([signals["c%d_role0.mat" % c] for c in range(4)])
        assert np.isclose(norm["global_mean_float64"], expected_train.mean(), atol=1e-14)
        assert np.isclose(norm["global_population_std_float64"], expected_train.std(), atol=1e-14)
        assert norm["aggregated_scalar_count"] == expected_train.size
        assert audit["processed_record_count"] == 4
        assert norm["global_mean_float64"] < 10  # No held-out offset in fitting.
        _, resumed, _ = native.compute_federated_normalization_stats(scope, frame, raw, stats_dir, "synthetic", 1)
        assert norm["normalization_fingerprint_sha256"] == resumed["normalization_fingerprint_sha256"]

        native_reader = native.read_paderborn_signal
        calls = []

        def interrupted_reader(path):
            if len(calls) == 2:
                raise RuntimeError("synthetic interruption")
            calls.append(path.name)
            return native_reader(path)

        native.read_paderborn_signal = interrupted_reader
        try:
            native.build_normalized_cache(frame, raw, root / "cache", "synthetic_manifest", norm, "synthetic", 1, False)
        except RuntimeError as exc:
            assert str(exc) == "synthetic interruption"
        else:
            raise AssertionError("Interrupted build unexpectedly completed")

        def resumed_reader(path):
            assert path.name not in calls, "Resume re-read a committed record"
            calls.append(path.name)
            return native_reader(path)

        native.read_paderborn_signal = resumed_reader
        path, contract, cache_audit = native.build_normalized_cache(
            frame, raw, root / "cache", "synthetic_manifest", norm, "synthetic", 1, False)
        assert len(calls) == len(signals) == 12
        expected = np.stack([((signals[r["relative_path"]][r["start_sample"]:r["end_sample_exclusive"]]
                              - norm["global_mean_float64"]) / norm["global_population_std_float64"]).astype(np.float32)
                             for r in frame.to_dict("records")])
        cached = np.memmap(str(path), dtype=np.float32, mode="r", shape=expected.shape)
        assert np.array_equal(cached, expected)
        del cached
        assert contract["cache_sha256"] == hashlib.sha256(expected.tobytes()).hexdigest()
        assert cache_audit["processed_record_count"] == 12
        recovery.assert_cache(contract, contract, path)
        bad_contract = dict(contract, cache_sha256="0" * 64)
        rejects(lambda: recovery.assert_cache(contract, bad_contract, path), "Bad reference SHA accepted")
        recovery.check_stats(norm, norm)
        changed = dict(norm, global_mean_float64=norm["global_mean_float64"] + 0.1)
        rejects(lambda: recovery.check_stats(changed, norm), "Wrong normalization accepted")

        def no_reads(path):
            raise AssertionError("Complete cache should be reused without signal reread")

        native.read_paderborn_signal = no_reads
        _, reused, reuse_audit = native.build_normalized_cache(
            frame, raw, root / "cache", "synthetic_manifest", norm, "synthetic", 1, False)
        assert reuse_audit["reused"] and reused["cache_sha256"] == contract["cache_sha256"]
        native.read_paderborn_signal = native_reader
        report = {"status": "SYNTHETIC_NATIVE_CACHE_SELFTEST_PASS", "python38_ast": True,
                  "native_source_sha_exact": True, "mat_y6_read_exact": True,
                  "t0_train_only_stats": True, "stats_resume": True,
                  "cache_record_resume": True, "manifest_row_order_exact": True,
                  "cache_bytes_and_sha_exact": True, "complete_cache_reuse": True,
                  "bad_sha_rejected": True, "wrong_stats_rejected": True,
                  "real_pu_data_executed": False, "training_run": False}
        print(json.dumps(report), flush=True)
        return report


if __name__ == "__main__":
    run()
