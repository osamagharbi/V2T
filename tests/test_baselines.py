import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video2telemetry.baselines import fit_ridge, flow_statistics, mean_baseline, predict_ridge, stationary_baseline


class BaselineTests(unittest.TestCase):
    def test_baselines(self):
        labels = np.vstack((np.zeros(7), np.ones(7) * 2))
        np.testing.assert_array_equal(mean_baseline(labels, 1), np.ones((1, 7)))
        np.testing.assert_array_equal(stationary_baseline(1, specific_force=[0, 0, 9.81]), [[0, 0, 0, 9.81, 0, 0, 0]])
        flow = np.stack([np.zeros((2, 2, 4, 4)), np.ones((2, 2, 4, 4))])
        features = flow_statistics(flow)
        prediction = predict_ridge(fit_ridge(features, labels, regularization=.001), features)
        self.assertLess(float(np.max(abs(prediction - labels))), .01)


if __name__ == "__main__":
    unittest.main()
