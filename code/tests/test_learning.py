"""Regression tests for event targets and causal alarm calibration."""

import unittest

import numpy as np
import pandas as pd

from leakml.learning import choose_alarm, choose_operating_alarm, localization_examples


class TestLocalizationTargets(unittest.TestCase):
    def test_zero_recorded_flow_does_not_remove_progressive_event_onset(self):
        index = pd.date_range("2018-03-18 06:00", periods=7, freq="5min")
        features = np.arange(len(index), dtype=np.float32)[:, None]
        data = {
            "pressures": pd.DataFrame({"n1": 25.0}, index=index),
            "leak_flows": pd.DataFrame({"p1": 0.0}, index=index),
            "leaks": pd.DataFrame({
                "leak_id": ["progressive"], "pipe_id": ["p1"],
                "start": [index[1]], "end": [index[4]],
            }),
        }
        clusters = pd.DataFrame({"pipe_id": ["p1"], "cluster": [0]})
        x, y, weights = localization_examples(
            features, data, clusters, np.ones(len(index), dtype=bool)
        )
        np.testing.assert_array_equal(x[:, 0], [1, 2, 3, 4])
        np.testing.assert_array_equal(y, [0, 0, 0, 0])
        np.testing.assert_allclose(weights, 1.0)

    def test_overlapping_metadata_events_retain_both_targets_and_equal_event_mass(self):
        index = pd.date_range("2018-03-18 06:00", periods=7, freq="5min")
        features = np.arange(len(index), dtype=np.float32)[:, None]
        data = {
            "pressures": pd.DataFrame({"n1": 25.0}, index=index),
            # Targets must not require the leak-flow file at all.
            "leaks": pd.DataFrame({
                "leak_id": ["progressive", "abrupt"], "pipe_id": ["p1", "p2"],
                "start": [index[1], index[3]], "end": [index[4], index[5]],
            }),
        }
        clusters = pd.DataFrame({"pipe_id": ["p1", "p2"], "cluster": [0, 1]})
        x, y, weights = localization_examples(
            features, data, clusters, np.ones(len(index), dtype=bool)
        )
        np.testing.assert_array_equal(x[:, 0], [1, 2, 3, 4, 3, 4, 5])
        np.testing.assert_array_equal(y, [0, 0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(weights[y == 0].sum(), weights[y == 1].sum())
        self.assertAlmostEqual(weights.mean(), 1.0)
        self.assertLess(weights[2], weights[0])


class TestAlarmCalibrationMask(unittest.TestCase):
    def test_mask_preserves_alarm_state_from_preceding_probability_history(self):
        # At the first scored reading the preceding high probabilities have
        # already satisfied persistence. With threshold .5, smoothing 3 and
        # persistence 3, scored alarms are [1, 1, 0], not the cold-start [0,0,0].
        p = np.r_[np.ones(10), [1.0, 0.0, 0.0]]
        y = np.r_[np.zeros(10, dtype=int), [1, 0, 0]]
        mask = np.r_[np.zeros(10, dtype=bool), np.ones(3, dtype=bool)]
        _, choices = choose_alarm(p, y, score_mask=mask)
        candidate = next(row for row in choices if row['threshold'] == 0.5
                         and row['smooth_steps'] == 3
                         and row['persistence_steps'] == 3)
        self.assertEqual(candidate['tpr'], 1.0)
        self.assertEqual(candidate['tnr'], 0.5)
        self.assertEqual(candidate['balanced_accuracy'], 0.75)

    def test_labels_outside_scoring_mask_cannot_change_calibration(self):
        p = np.r_[np.ones(10), [1.0, 0.0, 0.0]]
        mask = np.r_[np.zeros(10, dtype=bool), np.ones(3, dtype=bool)]
        y_one = np.r_[np.zeros(10, dtype=int), [1, 0, 0]]
        y_two = np.r_[np.ones(10, dtype=int), [1, 0, 0]]
        self.assertEqual(choose_alarm(p, y_one, score_mask=mask),
                         choose_alarm(p, y_two, score_mask=mask))


class TestOperatingAlarmCalibration(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range('2018-07-01', periods=4 * 288, freq='5min')
        self.events = pd.DataFrame({
            'leak_id': ['leak'], 'start': [self.index[576]], 'end': [self.index[719]],
        })
        self.labels = pd.DataFrame({'leak_active': 0}, index=self.index)
        self.labels.iloc[576:720, 0] = 1
        self.score = np.ones(len(self.index), dtype=bool)
        self.p = np.full(len(self.index), 0.1)
        self.p[40:76] = 0.955
        self.p[576:720] = 0.999
        self.p[770:815] = 0.999  # Simulate residual alarm state within 24 hours of repair.
        self.rule = {'threshold': 0.95, 'smooth_steps': 12, 'persistence_steps': 12}

    def test_eligible_day_objective_reduces_false_alarms_and_preserves_detection(self):
        best, reference, choices = choose_operating_alarm(
            self.p, self.labels, self.events, self.score, self.rule,
        )
        self.assertEqual(reference['false_alarm_days'], 1)
        self.assertEqual(reference['eligible_timesteps'], len(self.index) - 144 - 288)
        self.assertEqual(best['false_alarm_days'], 0)
        self.assertEqual(best['events_detected'], 1)
        self.assertLessEqual(best['event_delay_hours']['leak'], reference['event_delay_hours']['leak'] + 1)
        self.assertGreaterEqual(best['tpr'], reference['tpr'] - 0.05)
        self.assertTrue(best['feasible'])
        self.assertEqual(len(choices), 100)

    def test_no_feasible_challenger_and_incumbent_kept_without_improvement(self):
        challenger = np.full(len(self.index), 0.1)
        best, _, choices = choose_operating_alarm(
            challenger, self.labels, self.events, self.score, self.rule, reference_p=self.p,
        )
        self.assertIsNone(best)
        self.assertFalse(any(row['feasible'] for row in choices))

        no_false_alarm = self.p.copy()
        no_false_alarm[40:76] = 0.1
        best, reference, _ = choose_operating_alarm(
            no_false_alarm, self.labels, self.events, self.score, self.rule,
        )
        self.assertEqual(best, {**reference, 'feasible': True})


if __name__ == "__main__":
    unittest.main()
