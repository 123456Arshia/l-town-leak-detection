"""Write the performance forecast from the frozen holdout results.

Scale an exact binomial confidence interval for the detection probability
to obtain bounds for the expected number of detections in a hypothetical
set of comparable events. This stage uses only saved results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml import paths  # noqa: E402
from leakml.evaluate import detection_count_forecast  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--future-events", default=20, type=int)
    args = parser.parse_args()
    metrics = json.loads((paths.HOLDOUT / "test_metrics.json").read_text())
    intervals = json.loads((paths.HOLDOUT / "test_intervals.json").read_text())
    events = pd.read_csv(paths.HOLDOUT / "test_events.csv")
    if int(events["detected"].sum()) != metrics["events_detected"] or len(events) != metrics["events_total"]:
        raise ValueError("test_events.csv disagrees with test_metrics.json")
    n = args.future_events
    bounds = detection_count_forecast(metrics["events_detected"], metrics["events_total"], future_events=n)
    forecast = {
        "auroc_central_proxy": metrics["auroc"],
        "detection_rate_central_proxy": metrics["event_detection_rate"],
        f"detected_count_if_{n}_events": bounds["expected_detected"],
        "detection_count_bounds": bounds,
        "search_effort_central_proxy": metrics["search_effort"],
        "local_resampling_intervals": intervals,
        "interpretation": (
            "AUROC and search-effort intervals use fixed-prediction bootstrap percentiles. "
            "The detected_interval field scales the Clopper-Pearson rate interval by the "
            "number of hypothetical events. It estimates the expected count. Predicting "
            "the realized count would also require modeling future sampling variation."
        ),
        "refreshed_utc": datetime.now(timezone.utc).isoformat(),
        "refreshed_by": paths.relative(Path(__file__)),
    }
    paths.PREPARATION.mkdir(parents=True, exist_ok=True)
    (paths.PREPARATION / "performance_forecast.json").write_text(json.dumps(forecast, indent=2) + "\n")
    print(json.dumps({"detected": bounds["detected"], "total": bounds["total"],
                      "rate_interval": [round(x, 4) for x in bounds["rate_interval"]],
                      f"expected_detections_in_{n}_events_ci": [round(x, 1) for x in bounds["detected_interval"]],
                      "search_effort": metrics["search_effort"], "auroc": metrics["auroc"]}))


if __name__ == "__main__":
    main()
