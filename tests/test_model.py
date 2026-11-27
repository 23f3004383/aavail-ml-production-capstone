"""Unit tests for ingestion, model comparison, training, loading and prediction."""

import os
import unittest

import numpy as np

from scripts import config
from scripts.ingestion import engineer_features, fetch_data, fetch_ts
from scripts.train_models import (TEST_PREFIX, compare_models, model_load,
                                  model_predict, model_train)
from tests.isolation import IsolatedDirs, production_snapshot


class IngestionTest(unittest.TestCase):

    def test_01_fetch_data_cleans_columns(self):
        df = fetch_data(config.data_dir())
        for col in ("country", "price", "stream_id", "times_viewed", "invoice_date"):
            self.assertIn(col, df.columns)
        self.assertNotIn("total_price", df.columns)
        self.assertTrue(df["invoice"].str.isdigit().all())
        self.assertTrue((df["price"] >= 0).all())

    def test_02_fetch_data_missing_dir(self):
        with self.assertRaises(FileNotFoundError):
            fetch_data("/no/such/directory")

    def test_03_fetch_ts_has_all_and_countries(self):
        ts = fetch_ts(config.data_dir())
        self.assertIn("all", ts)
        self.assertIn("united_kingdom", ts)
        self.assertEqual(len(ts), 11)
        self.assertAlmostEqual(ts["all"]["revenue"].sum(),
                               fetch_data(config.data_dir())["price"].sum(), places=2)

    def test_04_engineer_features_shapes(self):
        ts = fetch_ts(config.data_dir())["all"]
        X, y, dates = engineer_features(ts, training=True)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(y), len(dates))
        self.assertEqual(len(ts) - 30, len(y))
        self.assertFalse(X.isnull().values.any())
        X_all, _, _ = engineer_features(ts, training=False)
        self.assertEqual(len(X_all), len(ts))


class ModelTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dirs = IsolatedDirs()
        cls.dirs.start()
        cls.before = production_snapshot()
        cls.results = model_train(config.data_dir(), test=True)

    @classmethod
    def tearDownClass(cls):
        cls.dirs.stop()

    def test_01_train_saves_test_models(self):
        files = os.listdir(config.model_dir())
        self.assertTrue(files)
        self.assertTrue(all(f.startswith(TEST_PREFIX + "-") for f in files))
        self.assertIn("test-all-0_1.joblib", files)

    def test_02_multiple_models_compared(self):
        scores = self.results["all"]
        self.assertEqual(set(scores["model"]),
                         {"baseline", "linear_regression", "random_forest", "gradient_boosting"})
        self.assertTrue(scores["rmse"].is_monotonic_increasing)

    def test_03_compare_models_returns_holdout(self):
        ts = fetch_ts(config.data_dir())["all"]
        scores, fitted, hold = compare_models(ts, test=True)
        self.assertEqual(len(fitted), 4)
        self.assertEqual(len(hold["X"]), len(hold["y"]))

    def test_04_load(self):
        all_data, all_models = model_load(prefix=TEST_PREFIX)
        self.assertIn("all", all_models)
        self.assertTrue(hasattr(all_models["all"]["model"], "predict"))
        self.assertIn("all", all_data)

    def test_05_predict_all_countries(self):
        result = model_predict("all", 2018, 1, 5, test=True)
        self.assertEqual(result["y_pred"].shape, (1,))
        self.assertTrue(np.isfinite(result["y_pred"][0]))
        self.assertGreater(result["y_pred"][0], 0)

    def test_06_predict_single_country(self):
        result = model_predict("United Kingdom", "2019", "05", "10", test=True)
        self.assertGreater(result["y_pred"][0], 0)
        self.assertEqual(result["target_date"], "2019-05-10")

    def test_07_predict_bad_input(self):
        with self.assertRaises(ValueError):
            model_predict("atlantis", 2018, 1, 5, test=True)
        with self.assertRaises(ValueError):
            model_predict("all", 2030, 1, 1, test=True)
        with self.assertRaises(ValueError):
            model_predict("all", "abc", 1, 1, test=True)

    def test_08_production_files_untouched(self):
        self.assertEqual(self.before, production_snapshot())


if __name__ == "__main__":
    unittest.main()
