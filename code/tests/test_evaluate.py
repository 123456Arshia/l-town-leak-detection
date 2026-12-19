"""Behavior tests for event weighting, missed leaks and repair exclusion."""

import numpy as np
import pandas as pd
import unittest

from leakml.evaluate import bootstrap_intervals, detection_count_forecast, evaluate_predictions


def cluster_table():
    return pd.DataFrame({
        "pipe_id": ["p1", "p2", "p3", "p4", "p5"],
        "cluster": [0, 0, 1, 2, 2],
    })


def overlap_case():
    index = pd.date_range("2018-01-01", periods=9, freq="h")
    pred = pd.DataFrame({
        "p_leak": [0.1, 0.3, 0.9, 0.9, 0.3, 0.1, 0.2, 0.2, 0.1],
        "alarm": [0, 0, 1, 1, 0, 0, 0, 0, 0],
        "c0": [np.nan, np.nan, 0.7, 0.1, np.nan, np.nan, np.nan, np.nan, np.nan],
        "c1": [np.nan, np.nan, 0.2, 0.7, np.nan, np.nan, np.nan, np.nan, np.nan],
        "c2": [np.nan, np.nan, 0.1, 0.2, np.nan, np.nan, np.nan, np.nan, np.nan],
    }, index=index)
    labels = pd.DataFrame({"leak_active": [0, 1, 1, 1, 1, 0, 1, 1, 0]}, index=index)
    events = pd.DataFrame({
        "leak_id": ["E1", "E2", "E3"], "pipe_id": ["p1", "p3", "p4"],
        "start": [index[1], index[2], index[6]],
        "end": [index[3], index[4], index[7]],
    })
    return pred, labels, events



class TestEvaluation(unittest.TestCase):
    def test_serialized_zeroes_do_not_count_as_alarms(self):
        pred, labels, events = overlap_case()
        expected, records = evaluate_predictions(pred, labels, events, cluster_table())
        pred["alarm"] = pred["alarm"].astype(str)
        labels["leak_active"] = labels["leak_active"].astype(str)
        actual, other = evaluate_predictions(pred, labels, events, cluster_table())
        self.assertEqual(actual, expected)
        pd.testing.assert_frame_equal(other, records)

    def test_expected_count_confidence_bounds_scale_with_event_count(self):
        bounds = detection_count_forecast(8, 8, future_events=20)
        self.assertAlmostEqual(bounds["detected_interval"][0], 20 * 0.025 ** (1 / 8))
        self.assertEqual(bounds["detected_interval"][1], 20)
        self.assertIn("Expected detections", bounds["interval_target"])

    def test_overlapping_events_have_separate_credit_and_misses_are_penalized(self):
        pred, labels, events = overlap_case()
        metrics, per_event = evaluate_predictions(pred, labels, events, cluster_table())
        event = per_event.set_index("leak_id")
        # E1: mean of 2/5 and 5/5. E2: mean of 3/5 and 1/5.
        self.assertAlmostEqual(event.loc["E1", "search_effort"], 0.7)
        self.assertAlmostEqual(event.loc["E2", "search_effort"], 0.4)
        assert event.loc["E3", "search_effort"] == 1.0
        assert event.loc["E3", "top1_accuracy"] == 0.0
        assert pd.isna(event.loc["E3", "delay_hours"])
        assert metrics["events_detected"] == 2
        assert metrics["events_total"] == 3
        self.assertAlmostEqual(metrics["search_effort"], 0.7)
        self.assertAlmostEqual(metrics["top1_accuracy"], 1 / 3)
        self.assertAlmostEqual(metrics["median_detection_delay_hours"], 0.5)


    def test_partial_events_are_excluded_but_all_rows_enter_probability_metrics(self):
        pred, labels, events = overlap_case()
        start, end = pred.index[2], pred.index[6]
        metrics, per_event = evaluate_predictions(
            pred, labels, events, cluster_table(), start=start, end=end
        )
        assert per_event["leak_id"].tolist() == ["E2"]
        assert set(metrics["boundary_events_excluded"]) == {"E1", "E3"}
        assert metrics["n_timesteps"] == 5
        self.assertAlmostEqual(metrics["positive_fraction"], 4 / 5)
        assert metrics["auroc"] == 1.0


    def test_repair_exclusion_is_inclusive_and_false_alarms_are_counted_by_day(self):
        index = pd.to_datetime([
            "2018-01-01 00:00", "2018-01-01 12:00", "2018-01-02 00:00",
            "2018-01-02 00:05", "2018-01-02 00:10", "2018-01-03 00:00",
        ])
        pred = pd.DataFrame({
            "p_leak": 0.5, "alarm": [0, 1, 1, 0, 0, 0],
            "c0": 0.5, "c1": 0.3, "c2": 0.2,
        }, index=index)
        labels = pd.DataFrame({"leak_active": [1, 0, 0, 0, 0, 0]}, index=index)
        events = pd.DataFrame({
            "leak_id": ["E1"], "pipe_id": ["p1"],
            "start": [index[0]], "end": [index[0]],
        })
        metrics, _ = evaluate_predictions(pred, labels, events, cluster_table())
        assert metrics["eligible_timesteps"] == 3
        assert metrics["eligible_days"] == 2
        assert metrics["false_alarm_days_per_30"] == 0.0
        # Two eligible alarms on the same partly eligible day count as one day.
        pred.loc[index[3:5], "alarm"] = 1
        metrics, _ = evaluate_predictions(pred, labels, events, cluster_table())
        assert metrics["false_alarm_days"] == 1
        assert metrics["false_alarm_days_per_30"] == 15.0


    def test_repair_before_scoring_interval_still_excludes_early_false_alarms(self):
        pred, labels, events = overlap_case()
        # E1's repair precedes this scoring interval; its exclusion still applies.
        pred.loc[pred.index[-1], ["alarm", "c0", "c1", "c2"]] = [1, 0.6, 0.3, 0.1]
        metrics, _ = evaluate_predictions(
            pred, labels, events, cluster_table(), start=pred.index[-1]
        )
        assert metrics["eligible_days"] == 0
        assert metrics["false_alarm_days_per_30"] is None


    def test_unscored_probabilities_may_be_nan_but_alarm_probabilities_must_be_valid(self):
        pred, labels, events = overlap_case()
        pred.loc[pred.index[2], "c0"] = np.nan
        with self.assertRaisesRegex(ValueError, "cluster probabilities"):
            evaluate_predictions(pred, labels, events, cluster_table())


    def test_missing_predictions_are_not_silently_dropped(self):
        pred, labels, events = overlap_case()
        with self.assertRaisesRegex(ValueError, "exactly the same timestamps"):
            evaluate_predictions(pred.drop(pred.index[3]), labels, events, cluster_table())


    def test_bootstrap_is_reproducible_and_reports_its_dependence_limits(self):
        pred, labels, events = overlap_case()
        _, event = evaluate_predictions(pred, labels, events, cluster_table())
        one = bootstrap_intervals(pred, labels, event, n_bootstrap=20, seed=17)
        two = bootstrap_intervals(pred, labels, event, n_bootstrap=20, seed=17)
        assert one == two
        assert one["auroc"]["valid_replicates"] == 20
        assert one["search_effort"]["low"] <= one["search_effort"]["high"]
        assert any("overlapping" in note for note in one["notes"])


    def test_constant_class_probability_metrics_are_explicitly_undefined(self):
        pred, labels, events = overlap_case()
        start = end = pred.index[0]
        metrics, event = evaluate_predictions(
            pred, labels, events, cluster_table(), start=start, end=end
        )
        assert metrics["auroc"] is None
        assert metrics["average_precision"] is None
        assert metrics["events_total"] == 0
        assert event.empty



if __name__ == "__main__":
    unittest.main()
