"""Unit tests for the Flask API (uses Flask's test client, no server needed)."""

import unittest

from app.api import _cache, app
from tests.isolation import IsolatedDirs, production_snapshot


class ApiTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dirs = IsolatedDirs()
        cls.dirs.start()
        cls.before = production_snapshot()
        _cache.clear()
        cls.client = app.test_client()
        resp = cls.client.post("/train", json={"mode": "test"})
        assert resp.status_code == 200, resp.data

    @classmethod
    def tearDownClass(cls):
        _cache.clear()
        cls.dirs.stop()

    def test_01_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_02_train(self):
        resp = self.client.post("/train", json={"mode": "test"})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["mode"], "test")
        self.assertIn("all", body["models"])

    def test_03_predict_all_countries_post(self):
        query = {"country": "all", "year": 2018, "month": 1, "day": 5}
        resp = self.client.post("/predict", json={"query": query, "mode": "test"})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["target_date"], "2018-01-05")
        self.assertGreater(body["y_pred"][0], 0)

    def test_04_predict_one_country_get(self):
        resp = self.client.get("/predict?country=united_kingdom&year=2019&month=3&day=1&mode=test")
        self.assertEqual(resp.status_code, 200)
        self.assertGreater(resp.get_json()["y_pred"][0], 0)

    def test_05_predict_country_with_space(self):
        query = {"country": "United Kingdom", "year": "2018", "month": "11", "day": "15"}
        resp = self.client.post("/predict", json={"query": query, "mode": "test"})
        self.assertEqual(resp.status_code, 200)

    def test_06_predict_bad_requests(self):
        self.assertEqual(self.client.post("/predict", json={"mode": "test"}).status_code, 400)
        self.assertEqual(self.client.get("/predict?country=all&mode=test").status_code, 400)
        bad_country = {"country": "atlantis", "year": 2018, "month": 1, "day": 5}
        resp = self.client.post("/predict", json={"query": bad_country, "mode": "test"})
        self.assertEqual(resp.status_code, 400)
        bad_date = {"country": "all", "year": 2025, "month": 1, "day": 5}
        resp = self.client.post("/predict", json={"query": bad_date, "mode": "test"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("not in range", resp.get_json()["error"])

    def test_07_logs(self):
        self.client.get("/predict?country=all&year=2018&month=2&day=1&mode=test")
        names = self.client.get("/logs").get_json()["logs"]
        self.assertTrue(any(n.startswith("test-predict-") for n in names))
        resp = self.client.get("/logs/" + names[0])
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"unique_id", resp.data)
        self.assertEqual(self.client.get("/logs/missing.log").status_code, 404)
        self.assertEqual(self.client.get("/logs/..%2Fapp.py").status_code, 404)

    def test_08_monitor(self):
        body = self.client.get("/monitor?mode=test").get_json()
        self.assertGreaterEqual(body["predictions"], 1)
        self.assertGreaterEqual(body["trainings"], 1)

    def test_09_production_files_untouched(self):
        self.assertEqual(self.before, production_snapshot())


if __name__ == "__main__":
    unittest.main()
