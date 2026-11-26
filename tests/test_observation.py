import unittest

import numpy as np
import pandas as pd

from rca.data import prepare_metrics, service_names
from rca.observation import MAD_SCALE, mad_rankings, mad_scores, observation_window, transfer_features


class ObservationTests(unittest.TestCase):
    def test_window_includes_injection_and_excludes_cutoff(self):
        frame = pd.DataFrame({"value": range(7)}, index=[7, 9, 10, 11, 12, 13, 14])
        before, after, status = observation_window(frame, 10, 3)
        self.assertEqual(before.index.tolist(), [7, 9])
        self.assertEqual(after.index.tolist(), [10, 11, 12])
        self.assertEqual(status, "ok")
        _, _, status = observation_window(frame.loc[:11], 10, 3)
        self.assertEqual(status, "incomplete_horizon")

    def test_mad_omits_zero_mad_and_aggregation_can_change_order(self):
        frame = prepare_metrics(pd.DataFrame({
            "time": [0, 1, 2, 3, 4],
            "a_cpu": [0, 1, 2, 10, np.nan],
            "a_mem": [0, 1, 2, 1, 1],
            "b_cpu": [0, 1, 2, 7, 7],
            "c_cpu": [0, 0, 1, 100, 100],
            "d_cpu": [0, 1, 2, 7, 7],
        }))
        before, after, _ = observation_window(frame, 3, None)
        scores = mad_scores(before, after)
        self.assertAlmostEqual(scores.loc[("a", "cpu")], 9 / MAD_SCALE)
        self.assertNotIn(("c", "cpu"), scores.index)
        rankings, n_metrics, n_services = mad_rankings(before, after, service_names(frame))
        self.assertEqual((n_metrics, n_services), (4, 3))
        self.assertEqual(rankings["mad_max"], ["a", "b", "d", "c"])
        self.assertEqual(rankings["mad_top3_mean"], ["b", "d", "a", "c"])

    def test_mad_abstains_when_no_service_has_a_usable_metric(self):
        frame = prepare_metrics(pd.DataFrame({"time": [0, 1, 2], "a_cpu": [1, 1, 9]}))
        before, after, _ = observation_window(frame, 2, None)
        rankings, n_metrics, n_services = mad_rankings(before, after, ["a"])
        self.assertEqual((n_metrics, n_services), (0, 0))
        self.assertEqual(rankings, {"mad_max": [], "mad_top3_mean": []})

    def test_transfer_preserves_candidates_with_only_unknown_metrics(self):
        frame = prepare_metrics(pd.DataFrame({"time": [0, 1, 2], "a_other": [1, 1, 4], "b_cpu": [1, 2, 3]}))
        result = transfer_features(frame, 2, service_names(frame))
        self.assertEqual(result.index.tolist(), ["a", "b"])
        self.assertTrue(result.loc["a"].eq(0).all())
        self.assertEqual(result.loc["b", "cpu__available"], 1)
