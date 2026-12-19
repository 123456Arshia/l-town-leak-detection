"""Validate trained submission artifacts without reading holdout score reports.

Run after the training stage. Checks the real prediction CLI on a directory
with only the four sensor CSV files, forbids truth-file reads in that process,
optionally compares it with the training-run predictions, and checks that
extending an input prefix does not change earlier predictions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml import paths  # noqa: E402
from leakml.data import SIGNAL_FILES, load_data  # noqa: E402
from leakml.predictor import predict  # noqa: E402


TRUTH_NAMES = {"labels.csv", "leaks.csv", "leak_flows_m3h.csv"}

# This guard is injected into a new Python process through sitecustomize. The
# command being exercised is still the actual prediction CLI.
GUARD_SOURCE = r'''
import builtins
import io
import os

_forbidden = {'labels.csv', 'leaks.csv', 'leak_flows_m3h.csv'}
_original_open = builtins.open
_original_io_open = io.open
_original_os_open = os.open

def _check(file):
    try:
        name = os.path.basename(os.fsdecode(os.fspath(file)))
    except (TypeError, ValueError):
        return
    if name in _forbidden:
        with _original_open(os.environ['DLP1_TRUTH_GUARD_LOG'], 'a') as stream:
            stream.write(name + '\n')
        raise RuntimeError('DL_P1 truth-file read forbidden: ' + name)

def _open(file, *args, **kwargs):
    _check(file)
    return _original_open(file, *args, **kwargs)

def _io_open(file, *args, **kwargs):
    _check(file)
    return _original_io_open(file, *args, **kwargs)

def _os_open(file, *args, **kwargs):
    _check(file)
    return _original_os_open(file, *args, **kwargs)

builtins.open = _open
io.open = _io_open
os.open = _os_open
with _original_open(os.environ['DLP1_TRUTH_GUARD_ACTIVE'], 'w') as stream:
    stream.write('active')
'''


def _read_prediction_csv(path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path)
    header = list(frame.columns)
    if "Timestamp" not in frame:
        raise ValueError(f"Missing Timestamp column in {path.name}")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="raise")
    return frame.set_index("Timestamp"), header


def _comparison(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    # 1e-5 absorbs BLAS/CPU rounding differences between machines (about 5e-7
    # was measured on a second host) while still catching any real change.
    same_index = left.index.equals(right.index)
    same_columns = list(left.columns) == list(right.columns)
    detail = {"same_timestamps": same_index, "same_columns": same_columns,
              "absolute_tolerance": 1e-5, "relative_tolerance": 0.0}
    if not same_index or not same_columns:
        detail.update(passed=False, max_absolute_difference=None)
        return detail
    a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    delta = float(np.max(np.abs(a - b))) if finite and a.size else None
    same_alarm = bool(np.array_equal(left["alarm"].to_numpy(), right["alarm"].to_numpy()))
    detail.update(
        passed=bool(finite and same_alarm and np.allclose(a, b, rtol=0, atol=1e-5)),
        max_absolute_difference=delta, identical_alarms=same_alarm,
    )
    return detail


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(paths.INPUT))
    parser.add_argument("--model", default=str(paths.MODEL))
    parser.add_argument("--reference", type=Path,
                        help="compare output to a reference CSV, for example predictions_2018.csv from step 04")
    parser.add_argument("--output", default=str(paths.PREPARATION / "submission_validation.json"))
    args = parser.parse_args()
    report = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version.split()[0], "status": "running", "checks": {}}
    checks = report["checks"]

    total_start = time.perf_counter()
    try:
        unit = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(paths.TESTS), "-v"],
            cwd=paths.CODE, capture_output=True, text=True, timeout=180,
        )
        transcript = unit.stdout + unit.stderr
        match = re.search(r"Ran (\d+) tests?", transcript)
        checks["unit_tests"] = {
            "passed": bool(unit.returncode == 0 and match and int(match.group(1)) > 0),
            "return_code": int(unit.returncode),
            "tests_run": int(match.group(1)) if match else None,
            "transcript": transcript[-24000:],
        }

        model_path = Path(args.model).resolve()
        bundle = joblib.load(model_path)
        preprocessing = joblib.load(model_path.with_name(paths.PREPROCESSING.name))
        clusters = pd.read_csv(paths.CLUSTERS)
        k = int(bundle["K"])
        components = {}
        with np.load(model_path.with_name(paths.WEIGHTS.name), allow_pickle=False) as weights:
            for key, outputs, activation in (("detector", 1, "logistic"), ("localizer", k, "softmax")):
                model = bundle[key]["model"]
                builder = bundle[key]["builder"]
                saved_builder = preprocessing[key]["builder"]
                saved_scaler = preprocessing[key]["scaler"]
                topology = [model.coefs_[0].shape[0], *[a.shape[1] for a in model.coefs_]]
                defaults = getattr(builder, "imputation_values_", {})
                defaults_complete = (set(defaults) == set(SIGNAL_FILES) and all(
                    set(defaults[table]) == set(columns)
                    and np.isfinite(list(defaults[table].values())).all()
                    for table, columns in builder.input_columns_.items()
                ))
                weights_match = all(
                    np.array_equal(weights[f"{key}_W{i}"], w)
                    and np.array_equal(weights[f"{key}_b{i}"], b)
                    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_))
                )
                preprocessing_match = (
                    saved_builder.input_columns_ == builder.input_columns_
                    and saved_builder.feature_names_ == builder.feature_names_
                    and getattr(saved_builder, "imputation_values_", None) == defaults
                    and np.array_equal(saved_scaler.mean_, bundle[key]["scaler"].mean_)
                    and np.array_equal(saved_scaler.scale_, bundle[key]["scaler"].scale_)
                )
                components[key] = {
                    "passed": bool(isinstance(model, MLPClassifier) and topology[-1] == outputs
                                   and model.out_activation_ == activation and defaults_complete
                                   and weights_match and preprocessing_match),
                    "layers": topology, "output_activation": model.out_activation_,
                    "weights_match": weights_match, "preprocessing_matches": preprocessing_match,
                    "training_sensor_defaults_complete": bool(defaults_complete),
                }
        checks["saved_mlp_and_preprocessing_contract"] = {
            "passed": all(item["passed"] for item in components.values()),
            "components": components,
        }
        ids = np.sort(clusters["cluster"].unique())
        class_order = bundle["localizer"]["model"].classes_
        checks["cluster_contract"] = {
            "passed": bool(
                len(clusters) == 905 and clusters["pipe_id"].nunique() == 905
                and not clusters[["pipe_id", "cluster"]].isna().any().any()
                and 10 <= k <= 20 and np.array_equal(ids, np.arange(k))
                and np.array_equal(class_order, np.arange(k))
            ),
            "pipe_rows": int(len(clusters)),
            "unique_pipe_ids": int(clusters["pipe_id"].nunique()),
            "saved_K": k, "observed_cluster_ids": ids.tolist(),
            "model_class_order": np.asarray(class_order).tolist(),
        }
        data = load_data(args.data, training=False)
        expected_index = data["pressures"].index
        expected_header = ["Timestamp", "p_leak", "alarm"] + [f"c{i}" for i in range(k)]
        source_folder = Path(args.data).resolve()
        if (source_folder / "historical_2018").is_dir():
            source_folder /= "historical_2018"

        with tempfile.TemporaryDirectory(prefix="dlp1_submission_validation_") as temporary:
            temp = Path(temporary)
            signal_folder, guard_folder = temp / "signals", temp / "guard"
            signal_folder.mkdir()
            guard_folder.mkdir()
            for filename in SIGNAL_FILES.values():
                (signal_folder / filename).symlink_to(source_folder / filename)
            present = sorted(path.name for path in signal_folder.iterdir())
            checks["truth_free_input_directory"] = {
                "passed": present == sorted(SIGNAL_FILES.values())
                and not TRUTH_NAMES.intersection(present),
                "files_present": present,
                "truth_files_present": sorted(TRUTH_NAMES.intersection(present)),
            }
            (guard_folder / "sitecustomize.py").write_text(GUARD_SOURCE)
            guard_log, active = temp / "forbidden_reads.log", temp / "guard_active.txt"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(guard_folder) + os.pathsep + env.get("PYTHONPATH", "")
            env["DLP1_TRUTH_GUARD_LOG"] = str(guard_log)
            env["DLP1_TRUTH_GUARD_ACTIVE"] = str(active)
            canary = subprocess.run(
                [sys.executable, "-c",
                 "import sys\ntry:\n open('labels.csv')\n"
                 "except RuntimeError as exc:\n print(exc)\n sys.exit(0)\n"
                 "else:\n sys.exit(3)"],
                cwd=signal_folder, env=env, capture_output=True, text=True, timeout=30,
            )
            checks["truth_read_guard_canary"] = {
                "passed": bool(canary.returncode == 0 and active.exists()
                               and "truth-file read forbidden" in canary.stdout),
                "return_code": int(canary.returncode),
                "message": canary.stdout.strip(),
            }
            # Canary attempts are deliberately excluded from actual CLI attempts.
            if guard_log.exists():
                guard_log.unlink()
            active.unlink(missing_ok=True)
            cli_output = temp / "predictions.csv"
            command = [sys.executable, str(paths.PREDICT), str(signal_folder),
                       str(cli_output), "--model", str(model_path)]
            cli_start = time.perf_counter()
            cli = subprocess.run(command, cwd=paths.ROOT, env=env, capture_output=True,
                                 text=True, timeout=600)
            cli_seconds = time.perf_counter() - cli_start
            forbidden = guard_log.read_text().splitlines() if guard_log.exists() else []
            checks["actual_cli_truth_file_access"] = {
                "passed": bool(cli.returncode == 0 and active.exists() and not forbidden),
                "return_code": int(cli.returncode),
                "guard_loaded": active.exists(), "forbidden_read_attempts": forbidden,
                "stdout": cli.stdout.strip(), "stderr": cli.stderr[-8000:],
            }
            checks["full_year_cpu_runtime"] = {
                "passed": bool(cli.returncode == 0 and len(expected_index) == 105120
                               and cli_seconds < 600),
                "rows": int(len(expected_index)), "wall_seconds_including_io": cli_seconds,
                "limit_seconds": 600, "threads": 2,
                "scope": "actual CLI including Python startup, sensor CSV reading and output writing",
                "hardware_note": "Measured in this execution environment, not the instructor's laptop",
            }
            if cli.returncode != 0:
                raise RuntimeError("Actual CLI inference failed; see recorded stderr")

            # In the shorter input the pressure channel has never been observed.
            # In the extension it starts reporting, which must leave the prefix intact.
            def repaired_run(folder, rows):
                folder.mkdir()
                gap_rows = 6
                for key, filename in SIGNAL_FILES.items():
                    sample = data[key].iloc[:rows].copy()
                    if key == "pressures":
                        sample.iloc[:gap_rows, 0] = np.inf
                        sample.iloc[2, 1] = np.nan
                        sample = sample[sample.columns[::-1]]
                    sample.to_csv(folder / filename)
                dest = folder / "predictions.csv"
                run = subprocess.run(
                    [sys.executable, str(paths.PREDICT), str(folder), str(dest),
                     "--model", str(model_path)],
                    cwd=paths.ROOT, env=env, capture_output=True, text=True, timeout=60, check=True,
                )
                return _read_prediction_csv(dest)[0], json.loads(run.stdout)["input_repairs"]

            actual, header = _read_prediction_csv(cli_output)
            short_dirty, repairs = repaired_run(temp / "dirty_prefix", 6)
            long_dirty, _ = repaired_run(temp / "dirty_extension", 48)
            detail = _comparison(short_dirty, long_dirty.iloc[:len(short_dirty)])
            actions = {item["action"] for item in repairs}
            detail["passed"] = bool(detail["passed"] and actions == {
                "filled_non_finite_values", "reordered_columns_to_fitted_schema",
            } and not guard_log.exists())
            detail["logged_repairs"] = repairs
            checks["actual_cli_repair_causality"] = detail

        checks["output_schema_and_timestamps"] = {
            "passed": bool(header == expected_header and actual.index.equals(expected_index)
                           and actual.index.is_unique and actual.index.is_monotonic_increasing),
            "actual_header": header, "expected_header": expected_header,
            "output_rows": int(len(actual)), "input_rows": int(len(expected_index)),
            "timestamps_match": actual.index.equals(expected_index),
        }
        probabilities = actual[[f"c{i}" for i in range(k)]].to_numpy(dtype=float)
        leak_probability = actual["p_leak"].to_numpy(dtype=float)
        checks["finite_normalized_probabilities"] = {
            "passed": bool(
                np.isfinite(probabilities).all() and np.isfinite(leak_probability).all()
                and ((probabilities >= 0) & (probabilities <= 1)).all()
                and ((leak_probability >= 0) & (leak_probability <= 1)).all()
                and np.isin(actual["alarm"].to_numpy(), [0, 1]).all()
                and np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)
            ),
            "maximum_cluster_sum_error": float(np.max(np.abs(probabilities.sum(axis=1) - 1))),
            "probability_sum_tolerance": 1e-6,
            "scope": "all rows, including rows without an alarm",
        }
        if args.reference is not None:
            reference, _ = _read_prediction_csv(args.reference)
            checks["cli_matches_frozen_reference"] = _comparison(actual, reference)

        # Both calls start from the same empty history. Only the later extension
        # differs; earlier predictions and alarm state must remain unchanged.
        cadence_seconds = float((expected_index[1] - expected_index[0]).total_seconds())
        two_days = int(round(2 * 86400 / cadence_seconds))
        three_days = int(round(3 * 86400 / cadence_seconds))
        if len(expected_index) < three_days:
            raise ValueError("Need at least three days of signals for prefix validation")
        prefix = {key: frame.iloc[:two_days] for key, frame in data.items()}
        extension = {key: frame.iloc[:three_days] for key, frame in data.items()}
        with threadpool_limits(limits=2):
            short = predict(prefix, bundle)
            long = predict(extension, bundle).iloc[:two_days]
        checks["prefix_causality"] = _comparison(short, long)
        checks["prefix_causality"].update(
            prefix_rows=two_days, extended_rows=three_days,
            statement="Appending a third day does not alter first-two-day predictions",
        )
    except Exception as exc:
        checks["validation_completed_without_exception"] = {
            "passed": False, "exception_type": type(exc).__name__, "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        report["elapsed_seconds"] = time.perf_counter() - total_start
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        report["status"] = "passed" if checks and all(
            check.get("passed") is True for check in checks.values()
        ) else "failed"
        report["compared_to_reference"] = args.reference is not None
        report["unit_test_count"] = checks.get("unit_tests", {}).get("tests_run")
        report["pipe_count"] = checks.get("cluster_contract", {}).get("unique_pipe_ids")
        report["K"] = checks.get("cluster_contract", {}).get("saved_K")
        report["full_year_cli_wall_seconds"] = checks.get("full_year_cpu_runtime", {}).get(
            "wall_seconds_including_io"
        )
        report["truth_free_cli_passed"] = checks.get("actual_cli_truth_file_access", {}).get("passed")
        report["cli_reference_max_absolute_difference"] = checks.get(
            "cli_matches_frozen_reference", {}
        ).get("max_absolute_difference")
        report["prefix_causality_passed"] = checks.get("prefix_causality", {}).get("passed")
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        staged = dest.with_suffix(dest.suffix + ".tmp")
        staged.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False, allow_nan=False))
        staged.replace(dest)
        print(json.dumps({"status": report["status"], "checks": {
            name: check["passed"] for name, check in checks.items()
        }, "report": str(dest)}), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
