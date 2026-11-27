"""Unit tests for the training and prediction logs."""

import csv
import os
import unittest

from app import logger
from scripts import config
from scripts.train_models import model_predict, model_train
from tests.isolation import IsolatedDirs, production_snapshot


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


class LoggingTest(unittest.TestCase):

    def setUp(self):
        self.dirs = IsolatedDirs()
        self.dirs.start()
        self.before = production_snapshot()

    def tearDown(self):
        self.dirs.stop()

    def test_01_train_log(self):
        path = logger.update_train_log("all", "random_forest", "2017-11-28:2019-07-01",
                                       {"rmse": 0.5}, 12.3, 0.1, "note", test=True)
        self.assertTrue(os.path.exists(path))
        self.assertTrue(os.path.basename(path).startswith("test-train-"))
        rows = read_rows(path)
        self.assertEqual(rows[0], logger.TRAIN_HEADER)
        self.assertEqual(rows[1][2], "all")
        self.assertEqual(rows[1][3], "random_forest")
        self.assertIn("0.5", rows[1][5])

    def test_02_predict_log(self):
        path = logger.update_predict_log("eire", [123.4], None, "2018-01-05", 0.2, 0.1, test=True)
        self.assertTrue(os.path.basename(path).startswith("test-predict-"))
        rows = read_rows(path)
        self.assertEqual(rows[0], logger.PREDICT_HEADER)
        self.assertEqual(rows[1][2], "eire")
        self.assertEqual(rows[1][3], "2018-01-05")
        self.assertIn("123.4", rows[1][4])

    def test_03_appends_one_header(self):
        for _ in range(3):
            path = logger.update_predict_log("all", [1.0], None, "2018-01-05", 0.1, 0.1, test=True)
        rows = read_rows(path)
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(r == logger.PREDICT_HEADER for r in rows), 1)

    def test_04_logs_written_to_isolated_dir(self):
        path = logger.update_train_log("all", "m", "p", {}, 1, 0.1, "n", test=True)
        self.assertTrue(path.startswith(self.dirs.root))
        self.assertEqual(logger.list_logs(), [os.path.basename(path)])

    def test_05_train_and_predict_write_logs(self):
        model_train(config.data_dir(), test=True, countries=["all"])
        model_predict("all", 2018, 6, 1, test=True)
        names = logger.list_logs()
        self.assertTrue(any(n.startswith("test-train-") for n in names))
        self.assertTrue(any(n.startswith("test-predict-") for n in names))
        self.assertTrue(all(n.startswith("test-") for n in names))

    def test_06_production_logs_untouched(self):
        logger.update_predict_log("all", [1.0], None, "2018-01-05", 0.1, 0.1, test=True)
        self.assertEqual(self.before, production_snapshot())


if __name__ == "__main__":
    unittest.main()
