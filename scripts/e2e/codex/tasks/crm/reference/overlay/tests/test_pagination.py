"""Tests for ?limit=N&offset=M and the X-Total-Count header."""

import unittest

from tests.base import ApiTestCase


class PaginationTest(ApiTestCase):
    def setUp(self):
        super().setUp()
        for index in range(1, 6):
            self.create_company("Company %d" % index)

    def test_default_returns_everything(self):
        status, data, headers = self.get("/api/companies")
        self.assertEqual(status, 200)
        self.assertEqual(len(data), 5)
        self.assertEqual(headers.get("x-total-count"), "5")

    def test_limit(self):
        status, data, headers = self.get("/api/companies?limit=2")
        self.assertEqual(status, 200)
        self.assertEqual([item["name"] for item in data], ["Company 1", "Company 2"])
        self.assertEqual(headers.get("x-total-count"), "5")

    def test_offset(self):
        status, data, headers = self.get("/api/companies?offset=3")
        self.assertEqual(status, 200)
        self.assertEqual([item["name"] for item in data], ["Company 4", "Company 5"])
        self.assertEqual(headers.get("x-total-count"), "5")

    def test_limit_and_offset(self):
        status, data, headers = self.get("/api/companies?limit=2&offset=2")
        self.assertEqual(status, 200)
        self.assertEqual([item["name"] for item in data], ["Company 3", "Company 4"])
        self.assertEqual(headers.get("x-total-count"), "5")

    def test_offset_past_the_end(self):
        status, data, headers = self.get("/api/companies?limit=2&offset=99")
        self.assertEqual(status, 200)
        self.assertEqual(data, [])
        self.assertEqual(headers.get("x-total-count"), "5")

    def test_total_counts_filters(self):
        self.create_company("Other")
        status, data, headers = self.get("/api/companies?q=company&limit=2")
        self.assertEqual(len(data), 2)
        self.assertEqual(headers.get("x-total-count"), "5")

    def test_contacts_and_deals_are_paginated(self):
        for index in range(3):
            self.create_contact("Contact %d" % index)
            self.create_deal("Deal %d" % index, stage="won" if index == 2 else "lead")
        status, data, headers = self.get("/api/contacts?limit=1")
        self.assertEqual(len(data), 1)
        self.assertEqual(headers.get("x-total-count"), "3")
        status, data, headers = self.get("/api/deals?stage=lead&limit=1&offset=1")
        self.assertEqual([item["title"] for item in data], ["Deal 1"])
        self.assertEqual(headers.get("x-total-count"), "2")

    def test_notes_are_paginated(self):
        deal = self.create_deal("Noted")
        for index in range(4):
            self.post("/api/deals/%d/notes" % deal["id"], {"body": "note %d" % index})
        status, data, headers = self.get("/api/deals/%d/notes?limit=2&offset=1" % deal["id"])
        self.assertEqual(status, 200)
        self.assertEqual([note["body"] for note in data], ["note 1", "note 2"])
        self.assertEqual(headers.get("x-total-count"), "4")
        status, data, headers = self.get("/api/deals/%d/notes" % deal["id"])
        self.assertEqual(len(data), 4)
        self.assertEqual(headers.get("x-total-count"), "4")

    def test_invalid_values_are_400(self):
        for path in (
            "/api/companies?limit=abc",
            "/api/companies?limit=-1",
            "/api/companies?offset=-5",
            "/api/companies?offset=x",
            "/api/deals?limit=1.5",
        ):
            status, data, _ = self.get(path)
            self.assertEqual(status, 400, path)
            self.assertIn("error", data)


if __name__ == "__main__":
    unittest.main()
