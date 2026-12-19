"""Loading robustness: timestamp units, causal gap repair and column order."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from leakml.data import FeatureBuilder, SIGNAL_FILES, _validate_frames, conform_columns, load_data


def _frames(unit="ns", periods=6):
    index = pd.date_range("2018-01-01", periods=periods, freq="5min", unit=unit)
    return {
        "pressures": pd.DataFrame({"n1": 25.0, "n2": 30.0}, index=index),
        "flows": pd.DataFrame({"PUMP_1": 20.0}, index=index),
        "levels": pd.DataFrame({"T1": 2.0}, index=index),
        "demands": pd.DataFrame({"a1": 100.0}, index=index),
    }


def _write_folder(folder: Path, frames: dict) -> None:
    for key, name in SIGNAL_FILES.items():
        frame = frames[key].copy()
        frame.index.name = "Timestamp"
        frame.to_csv(folder / name)


class TestCadenceUnits(unittest.TestCase):
    def test_five_minute_cadence_is_recognised_for_every_timestamp_unit(self):
        # pandas 3 parses CSV timestamps at microsecond resolution; the step
        # must come out as 300 s whatever the underlying integer unit is.
        for unit in ("ns", "us", "ms", "s"):
            _, step = _validate_frames(_frames(unit))
            self.assertEqual(step, 300.0, unit)

    def test_missing_timestamp_is_still_rejected(self):
        frames = _frames()
        broken = {key: frame.drop(frame.index[2]) for key, frame in frames.items()}
        with self.assertRaisesRegex(ValueError, "irregular cadence"):
            _validate_frames(broken)


class TestRepairAndSchema(unittest.TestCase):
    def test_non_finite_values_abort_strictly_but_are_filled_and_logged_on_request(self):
        frames = _frames()
        frames["pressures"].iloc[0, 0] = np.nan
        frames["pressures"].iloc[1, 0] = np.inf
        frames["pressures"].iloc[3, 1] = -np.inf
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            _write_folder(folder, frames)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_data(folder)
            with self.assertRaisesRegex(ValueError, "need fitted training defaults"):
                load_data(folder, repair_log=[])
            log = []
            defaults = {"pressures": {"n1": 24.0}}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                data = load_data(folder, repair_log=log, imputation_values=defaults)
            _write_folder(folder, {key: frame.iloc[:2] for key, frame in frames.items()})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prefix = load_data(folder, repair_log=[], imputation_values=defaults)
        self.assertTrue(np.isfinite(data["pressures"].to_numpy()).all())
        pd.testing.assert_frame_equal(prefix["pressures"], data["pressures"].iloc[:2])
        self.assertEqual(data["pressures"].iloc[:3, 0].tolist(), [24.0, 24.0, 25.0])
        self.assertEqual(data["pressures"].iloc[3, 1], 30.0)
        self.assertEqual(len(log), 1)
        self.assertEqual(log[0]["table"], "pressures")
        self.assertEqual(log[0]["filled_values"], 3)
        self.assertEqual(log[0]["leading_values"], 2)
        self.assertEqual(log[0]["columns"], {"n1": 2, "n2": 1})
        self.assertTrue(any("filled 3" in str(w.message) for w in caught))

    def test_gap_defaults_are_fit_on_healthy_training_rows(self):
        frames = _frames(periods=32)
        index = frames["pressures"].index
        train = np.arange(len(index)) < 22
        healthy = np.arange(len(index)) < 10
        frames["labels"] = pd.DataFrame({"leak_active": (train & ~healthy).astype(int)}, index=index)
        frames["pressures"].loc[~healthy, "n1"] = 95.0
        builder = FeatureBuilder().fit(frames, train)
        self.assertEqual(builder.imputation_values_["pressures"], {"n1": 25.0, "n2": 30.0})

    def test_clean_input_produces_no_repair_entries(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            _write_folder(folder, _frames())
            log = []
            load_data(folder, repair_log=log)
        self.assertEqual(log, [])

    def test_columns_are_reordered_only_when_the_same_names_are_present(self):
        frames = _frames()
        expected = {"pressures": ["n1", "n2"]}
        swapped = dict(frames, pressures=frames["pressures"][["n2", "n1"]])
        log = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = conform_columns(swapped, expected, log)
        self.assertEqual(list(fixed["pressures"].columns), ["n1", "n2"])
        self.assertEqual(log[0]["action"], "reordered_columns_to_fitted_schema")
        with self.assertRaisesRegex(ValueError, "sensor column order differs"):
            conform_columns(swapped, expected, strict=True)
        renamed = dict(frames, pressures=frames["pressures"].rename(columns={"n2": "n3"}))
        untouched = conform_columns(renamed, expected, [])
        self.assertEqual(list(untouched["pressures"].columns), ["n1", "n3"])


if __name__ == "__main__":
    unittest.main()
