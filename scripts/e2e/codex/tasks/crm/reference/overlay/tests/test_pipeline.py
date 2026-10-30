"""Tests for GET /api/pipeline."""

import unittest

from tests.base import ApiTestCase

STAGES = ("lead", "qualified", "proposal", "won", "lost")


class PipelineApiTest(ApiTestCase):
    def test_empty_pipeline_has_every_stage(self):
        status, data, headers = self.get("/api/pipeline")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("content-type"), "application/json")
        self.assertEqual(sorted(data), sorted(STAGES))
        for stage in STAGES:
            self.assertEqual(data[stage], {"count": 0, "amount": 0})

    def test_counts_and_totals(self):
        self.create_deal("A", amount=100, stage="lead")
        self.create_deal("B", amount=250.5, stage="lead")
        self.create_deal("C", amount=900, stage="won")
        status, data, _ = self.get("/api/pipeline")
        self.assertEqual(status, 200)
        self.assertEqual(data["lead"], {"count": 2, "amount": 350.5})
        self.assertEqual(data["won"], {"count": 1, "amount": 900})
        self.assertEqual(data["qualified"]["count"], 0)
        self.assertEqual(data["proposal"]["amount"], 0)
        self.assertEqual(data["lost"]["count"], 0)

    def test_pipeline_ignores_filters(self):
        self.create_deal("Alpha", amount=10, stage="won")
        status, data, _ = self.get("/api/pipeline?stage=lead&q=zzz")
        self.assertEqual(status, 200)
        self.assertEqual(data["won"]["count"], 1)

    def test_pipeline_reflects_updates_and_deletes(self):
        deal = self.create_deal("Moving", amount=42, stage="lead")
        self.put("/api/deals/%d" % deal["id"], {"title": "Moving", "amount": 42, "stage": "lost"})
        status, data, _ = self.get("/api/pipeline")
        self.assertEqual(data["lead"]["count"], 0)
        self.assertEqual(data["lost"], {"count": 1, "amount": 42})
        self.delete("/api/deals/%d" % deal["id"])
        status, data, _ = self.get("/api/pipeline")
        self.assertEqual(data["lost"]["count"], 0)

    def test_pipeline_rejects_post(self):
        status, data, _ = self.request("POST", "/api/pipeline", {})
        self.assertEqual(status, 405)
        self.assertIn("error", data)


if __name__ == "__main__":
    unittest.main()
