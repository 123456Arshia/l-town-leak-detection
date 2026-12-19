"""End-to-end checks of the delivered predictor against the frozen artifacts."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from leakml import paths
from leakml.predictor import predict

MODEL = paths.MODEL
DEMO_GENERATOR = paths.ROOT / "examples" / "generate_demo.py"


class TestPredictorRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import joblib
        from leakml.data import SIGNAL_FILES, load_data

        cls.bundle = joblib.load(MODEL)
        with tempfile.TemporaryDirectory() as temporary:
            subprocess.run(
                [sys.executable, str(DEMO_GENERATOR), temporary],
                check=True, capture_output=True, text=True, timeout=30,
            )
            cls.frames = load_data(temporary)
        cls.signal_files = SIGNAL_FILES

    def _write(self, folder: Path, frames: dict) -> None:
        for key, name in self.signal_files.items():
            frames[key].to_csv(folder / name)

    def test_reordered_columns_and_a_filled_gap_do_not_change_the_output(self):
        from leakml.data import load_data

        reference = predict(self.frames, self.bundle)
        shuffled = {key: frame.iloc[:, ::-1] for key, frame in self.frames.items()}
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self._write(folder, shuffled)
            log = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = load_data(folder, repair_log=log)
                out = predict(data, self.bundle, log)
        pd.testing.assert_frame_equal(out, reference, check_exact=False, atol=1e-9, rtol=0)
        self.assertEqual({entry["action"] for entry in log}, {"reordered_columns_to_fitted_schema"})

        gapped = {key: frame.copy() for key, frame in self.frames.items()}
        gapped["pressures"].iloc[100, 5] = np.nan
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self._write(folder, gapped)
            log = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = load_data(folder, repair_log=log)
                out = predict(data, self.bundle, log)
        self.assertEqual(log[0]["filled_values"], 1)
        # One forward-filled reading changes only a handful of nearby rows.
        changed = int((np.abs(out["p_leak"] - reference["p_leak"]) > 1e-6).sum())
        self.assertLess(changed, 300)
        self.assertEqual(list(out.columns), list(reference.columns))

    def test_output_contract(self):
        out = predict(self.frames, self.bundle)
        k = self.bundle["K"]
        self.assertEqual(list(out.columns), ["p_leak", "alarm"] + [f"c{i}" for i in range(k)])
        self.assertTrue(out.index.equals(self.frames["pressures"].index))
        self.assertTrue(((out["p_leak"] >= 0) & (out["p_leak"] <= 1)).all())
        self.assertTrue(out["alarm"].isin([0, 1]).all())
        np.testing.assert_allclose(out[[f"c{i}" for i in range(k)]].sum(axis=1), 1.0, atol=1e-6)

    def test_strict_api_and_cli_reject_reordered_sensors(self):
        reordered = dict(self.frames, pressures=self.frames["pressures"].iloc[:, ::-1])
        with self.assertRaisesRegex(ValueError, "sensor column order differs"):
            predict(reordered, self.bundle, strict=True)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self._write(folder, reordered)
            out = folder / "predictions.csv"
            result = subprocess.run(
                [sys.executable, str(paths.PREDICT), str(folder), str(out), "--strict"],
                cwd=paths.ROOT, capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("sensor column order differs", result.stderr)
            self.assertFalse(out.exists())

    def test_cli_uses_saved_defaults_for_leading_gaps(self):
        import joblib
        bundle = copy.deepcopy(self.bundle)
        pressure = self.frames["pressures"]
        sensor = pressure.columns[0]
        initial_value = float(pressure.iloc[0, 0]) - 2.0
        bundle["detector"]["builder"].imputation_values_ = {"pressures": {sensor: initial_value}}
        gapped = dict(self.frames, pressures=pressure.copy())
        gapped["pressures"].iloc[0, 0] = np.inf
        filled = dict(self.frames, pressures=pressure.copy())
        filled["pressures"].iloc[0, 0] = initial_value
        reference = predict(filled, bundle)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self._write(folder, gapped)
            out = folder / "predictions.csv"
            model = folder / "model.joblib"
            joblib.dump(bundle, model)
            result = subprocess.run(
                [sys.executable, str(paths.PREDICT), str(folder), str(out), "--model", str(model)],
                cwd=paths.ROOT, capture_output=True, text=True, timeout=30, check=True,
            )
            actual = pd.read_csv(out, index_col="Timestamp", parse_dates=True)
        self.assertEqual(json.loads(result.stdout)["input_repairs"][0]["leading_values"], 1)
        pd.testing.assert_frame_equal(actual, reference, check_dtype=False, atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
