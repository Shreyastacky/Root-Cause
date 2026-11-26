import unittest

import numpy as np
import pandas as pd

from rca.data import prepare_metrics
from rca.demo import rank_incident
from rca.features import FEATURE_COLUMNS
from rca.supervised import make_model


class FinalInferenceTests(unittest.TestCase):
    def test_unlabeled_prediction_ignores_later_values_and_explains_score(self):
        rng = np.random.default_rng(2)
        examples = rng.normal(size=(90, len(FEATURE_COLUMNS)))
        model = make_model().fit(examples, (examples[:, 1] > 0).astype(int))
        raw = pd.DataFrame({"time": np.arange(100), "a_cpu": rng.normal(size=100),
                            "b_cpu": rng.normal(size=100)})
        first = rank_incident(prepare_metrics(raw), 20, model)
        raw.loc[raw.time.ge(80), "a_cpu"] = 1e9
        second = rank_incident(prepare_metrics(raw), 20, model)
        self.assertEqual(first, second)
        self.assertEqual(first["post_rows"], 60)
        self.assertEqual({s for s, _ in first["ranking"]}, {"a", "b"})
        self.assertAlmostEqual(first["base"] + sum(first["effects"].values()), first["ranking"][0][1])
