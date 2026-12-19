"""Recompute the published holdout metrics with the frozen model and course inputs."""
import argparse
import json
import math
from pathlib import Path
import sys

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from leakml import paths
from leakml.data import SIGNAL_FILES, TEST_START, load_data
from leakml.evaluate import evaluate_predictions
from leakml.predictor import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="?", type=Path, default=paths.DATA)
    parser.add_argument("--reference", type=Path, default=paths.HOLDOUT,
                        help="directory with published test_metrics.json and test_events.csv")
    args = parser.parse_args()
    expected = json.loads((args.reference / "test_metrics.json").read_text())
    data = load_data(args.inputs, training=True)
    signals = {key: data[key] for key in SIGNAL_FILES}
    with threadpool_limits(limits=2):
        predictions = predict(signals, joblib.load(paths.MODEL))
    metrics, events = evaluate_predictions(
        predictions, data["labels"], data["leaks"], pd.read_csv(paths.CLUSTERS),
        start=TEST_START, end=pd.Timestamp("2018-12-31 23:55:00"),
    )
    if metrics.keys() != expected.keys():
        raise SystemExit("Published and computed metric schemas differ.")
    for key, target in expected.items():
        actual = metrics[key]
        if isinstance(target, float):
            matches = math.isclose(target, actual, abs_tol=1e-5, rel_tol=0)
        else:
            matches = actual == target
        if not matches:
            raise SystemExit(f"{key}: expected {target}, computed {actual}")
    dates = ["start", "end", "first_alarm"]
    expected_events = pd.read_csv(args.reference / "test_events.csv", parse_dates=dates)
    for col in dates:
        events[col] = pd.to_datetime(events[col])
    pd.testing.assert_frame_equal(
        events.reset_index(drop=True), expected_events,
        check_dtype=False, check_exact=False, atol=1e-5, rtol=0,
    )
    print(f"Verified {len(events)} event records and {len(metrics)} aggregate/protocol fields.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
