"""Unit tests for the drift detectors in scripts/monitoring.py."""

import unittest

import numpy as np
import pandas as pd

from scripts.monitoring import check_drift, get_monitoring_tools


class MonitoringTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
        self.y = rng.normal(100, 10, size=300)
        self.tools = get_monitoring_tools(self.X, self.y, n_bootstrap=50)

    def test_01_no_drift_on_same_distribution(self):
        rng = np.random.default_rng(1)
        X_new = pd.DataFrame(rng.normal(size=(150, 4)), columns=list("abcd"))
        result = check_drift(X_new, rng.normal(100, 10, size=150), self.tools)
        self.assertFalse(result["feature_drift"])
        self.assertFalse(result["target_drift"])
        self.assertLess(result["outlier_rate"], 0.2)

    def test_02_detects_shift(self):
        rng = np.random.default_rng(2)
        X_new = pd.DataFrame(rng.normal(3, 1, size=(150, 4)), columns=list("abcd"))
        result = check_drift(X_new, rng.normal(160, 10, size=150), self.tools)
        self.assertTrue(result["feature_drift"])
        self.assertTrue(result["target_drift"])
        self.assertGreater(result["outlier_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
