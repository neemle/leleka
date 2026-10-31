"""Tests for /api/deals."""

import unittest

from tests.base import ApiTestCase

STAGES = ("lead", "qualified", "proposal", "won", "lost")


class DealsApiTest(ApiTestCase):
    def test_empty_list(self):
        status, data, _ = self.get("/api/deals")
        self.assertEqual(status, 200)
        self.assertEqual(data, [])

    def test_create_defaults(self):
        status, data = self.post("/api/deals", {"title": "First deal"})
        self.assertEqual(status, 201)
        self.assertEqual(data["title"], "First deal")
        self.assertEqual(data["amount"], 0)
        self.assertEqual(data["stage"], "lead")
        self.assertIsNone(data["company_id"])
        self.assertIsNone(data["contact_id"])

    def test_create_full_record(self):
        company = self.create_company("Acme")
        contact = self.create_contact("Ada", company_id=company["id"])
        status, data = self.post(
            "/api/deals",
            {
                "title": "Enterprise rollout",
                "amount": 12500.5,
                "stage": "proposal",
                "company_id": company["id"],
                "contact_id": contact["id"],
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(data["amount"], 12500.5)
        self.assertEqual(data["stage"], "proposal")
        self.assertEqual(data["company_id"], company["id"])
        self.assertEqual(data["contact_id"], contact["id"])

    def test_every_stage_is_accepted(self):
        for index, stage in enumerate(STAGES):
            status, data = self.post("/api/deals", {"title": "Deal %d" % index, "stage": stage})
            self.assertEqual(status, 201, stage)
            self.assertEqual(data["stage"], stage)

    def test_invalid_stage_is_400_on_create(self):
        for stage in ("closed", "Lead", "", "  ", None, 3):
            if stage is None:
                continue  # absent stage falls back to the default
            status, data = self.post("/api/deals", {"title": "Bad stage", "stage": stage})
            self.assert_bad_request(status, data, "POST deal stage=%r" % (stage,))

    def test_invalid_stage_is_400_on_update(self):
        deal = self.create_deal("Move me")
        status, data = self.put("/api/deals/%d" % deal["id"], {"title": "Move me", "stage": "someday"})
        self.assert_bad_request(status, data, "PUT deal stage")
        status, current, _ = self.get("/api/deals/%d" % deal["id"])
        self.assertEqual(current["stage"], "lead")

    def test_update_moves_stage_and_amount(self):
        deal = self.create_deal("Negotiation", amount=100)
        status, data = self.put("/api/deals/%d" % deal["id"], {"title": "Negotiation", "amount": 250, "stage": "won"})
        self.assertEqual(status, 200)
        self.assertEqual(data["stage"], "won")
        self.assertEqual(data["amount"], 250)

    def test_missing_title_is_400(self):
        for payload in ({}, {"title": ""}, {"title": 7}, {"amount": 10}):
            status, data = self.post("/api/deals", payload)
            self.assert_bad_request(status, data, "POST /api/deals %r" % (payload,))

    def test_bad_amount_is_400(self):
        for amount in ("1000", -1, -0.01, "abc", True, [5]):
            status, data = self.post("/api/deals", {"title": "Bad amount", "amount": amount})
            self.assert_bad_request(status, data, "POST deal amount=%r" % (amount,))

    def test_zero_amount_is_allowed(self):
        status, data = self.post("/api/deals", {"title": "Free trial", "amount": 0})
        self.assertEqual(status, 201)
        self.assertEqual(data["amount"], 0)

    def test_stage_filter(self):
        self.create_deal("A", stage="won")
        self.create_deal("B", stage="lead")
        self.create_deal("C", stage="won")
        status, data, _ = self.get("/api/deals?stage=won")
        self.assertEqual(status, 200)
        self.assertEqual([item["title"] for item in data], ["A", "C"])

    def test_text_filter_matches_title(self):
        self.create_deal("Alpha contract")
        self.create_deal("Beta renewal")
        status, data, _ = self.get("/api/deals?q=beta")
        self.assertEqual([item["title"] for item in data], ["Beta renewal"])

    def test_stage_and_text_filters_combine(self):
        self.create_deal("Alpha win", stage="won")
        self.create_deal("Alpha loss", stage="lost")
        self.create_deal("Gamma win", stage="won")
        status, data, _ = self.get("/api/deals?stage=won&q=alpha")
        self.assertEqual(status, 200)
        self.assertEqual([item["title"] for item in data], ["Alpha win"])

    def test_unknown_id_is_404(self):
        status, data, _ = self.get("/api/deals/777")
        self.assertEqual(status, 404)
        self.assertIn("error", data)
        status, data = self.put("/api/deals/777", {"title": "Ghost"})
        self.assertEqual(status, 404)
        status, data = self.delete("/api/deals/777")
        self.assertEqual(status, 404)

    def test_delete_deal(self):
        deal = self.create_deal("Doomed")
        status, _ = self.delete("/api/deals/%d" % deal["id"])
        self.assertEqual(status, 204)
        status, data, _ = self.get("/api/deals")
        self.assertEqual(data, [])

    def test_deleting_company_keeps_deal_and_clears_reference(self):
        company = self.create_company("Acme")
        deal = self.create_deal("Kept", company_id=company["id"])
        status, _ = self.delete("/api/companies/%d" % company["id"])
        self.assertEqual(status, 204)
        status, data, _ = self.get("/api/deals/%d" % deal["id"])
        self.assertEqual(status, 200)
        self.assertIsNone(data["company_id"])

    def test_deleting_contact_keeps_deal_and_clears_reference(self):
        contact = self.create_contact("Ada")
        deal = self.create_deal("Kept", contact_id=contact["id"])
        status, _ = self.delete("/api/contacts/%d" % contact["id"])
        self.assertEqual(status, 204)
        status, data, _ = self.get("/api/deals/%d" % deal["id"])
        self.assertEqual(status, 200)
        self.assertIsNone(data["contact_id"])

    def test_unknown_references_are_400(self):
        status, data = self.post("/api/deals", {"title": "Bad refs", "company_id": 404})
        self.assert_bad_request(status, data, "unknown company_id")
        status, data = self.post("/api/deals", {"title": "Bad refs", "contact_id": "x"})
        self.assert_bad_request(status, data, "non integer contact_id")


if __name__ == "__main__":
    unittest.main()
