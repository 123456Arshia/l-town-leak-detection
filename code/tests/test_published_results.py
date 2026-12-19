"""Check the archived numerical summary against its event evidence and pipe mapping."""
import json
import unittest

import pandas as pd

from leakml import paths


class TestPublishedResults(unittest.TestCase):
    def test_holdout_event_aggregates_and_cluster_mapping(self):
        metrics = json.loads((paths.HOLDOUT / "test_metrics.json").read_text())
        events = pd.read_csv(paths.HOLDOUT / "test_events.csv")
        pipes = pd.read_csv(paths.CLUSTERS).set_index("pipe_id", verify_integrity=True)
        self.assertEqual(len(pipes), 905)
        self.assertEqual(set(pipes.cluster), set(range(10)))
        self.assertEqual(len(events), metrics["events_total"])
        self.assertEqual(events.leak_id.nunique(), len(events))
        detected = events.alarm_timesteps > 0
        self.assertEqual(list(events.detected), list(detected))
        self.assertEqual(int(detected.sum()), metrics["events_detected"])
        self.assertAlmostEqual(events.loc[detected, "delay_hours"].median(),
                               metrics["median_detection_delay_hours"])
        for name in ["search_effort", "top1_accuracy"]:
            self.assertAlmostEqual(events[name].mean(), metrics[name])
        self.assertEqual(list(events.pipe_id.map(pipes.cluster)), list(events.cluster))
        self.assertAlmostEqual(30 * metrics["false_alarm_days"] / metrics["eligible_days"],
                               metrics["false_alarm_days_per_30"])


if __name__ == "__main__":
    unittest.main()
