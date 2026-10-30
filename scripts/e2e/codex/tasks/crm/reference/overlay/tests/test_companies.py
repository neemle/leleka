"""Tests for /api/companies."""

import unittest

from tests.base import ApiTestCase


class CompaniesApiTest(ApiTestCase):
    def test_empty_list(self):
        status, data, headers = self.get("/api/companies")
        self.assertEqual(status, 200)
        self.assertEqual(data, [])
        self.assertEqual(headers.get("content-type"), "application/json")

    def test_create_returns_201_and_id(self):
        status, data = self.post(
            "/api/companies", {"name": "Acme", "website": "acme.example", "industry": "tools"}
        )
        self.assertEqual(status, 201)
        self.assertEqual(data["id"], 1)
        self.assertEqual(data["name"], "Acme")
        self.assertEqual(data["website"], "acme.example")
        self.assertEqual(data["industry"], "tools")

    def test_create_minimal_and_optional_defaults(self):
        company = self.create_company("Only Name")
        self.assertEqual(company["website"], "")
        self.assertEqual(company["industry"], "")

    def test_list_returns_all(self):
        first = self.create_company("Acme")
        second = self.create_company("Globex")
        status, data, _ = self.get("/api/companies")
        self.assertEqual(status, 200)
        self.assertEqual([item["id"] for item in data], [first["id"], second["id"]])

    def test_get_by_id(self):
        company = self.create_company("Initech", industry="software")
        status, data, _ = self.get("/api/companies/%d" % company["id"])
        self.assertEqual(status, 200)
        self.assertEqual(data["name"], "Initech")
        self.assertEqual(data["industry"], "software")

    def test_update_replaces_fields(self):
        company = self.create_company("Umbrella", website="umbrella.example", industry="labs")
        status, data = self.put("/api/companies/%d" % company["id"], {"name": "Umbrella Corp"})
        self.assertEqual(status, 200)
        self.assertEqual(data["id"], company["id"])
        self.assertEqual(data["name"], "Umbrella Corp")
        self.assertEqual(data["website"], "")
        self.assertEqual(data["industry"], "")
        status, reread, _ = self.get("/api/companies/%d" % company["id"])
        self.assertEqual(reread["name"], "Umbrella Corp")

    def test_delete_returns_204_and_removes(self):
        company = self.create_company("Wonka")
        status, data = self.delete("/api/companies/%d" % company["id"])
        self.assertEqual(status, 204)
        self.assertIsNone(data)
        status, data, _ = self.get("/api/companies/%d" % company["id"])
        self.assertEqual(status, 404)
        self.assertIn("error", data)
        status, listed, _ = self.get("/api/companies")
        self.assertEqual(listed, [])

    def test_search_is_case_insensitive_substring(self):
        self.create_company("Acme Industries")
        self.create_company("Globex")
        status, data, _ = self.get("/api/companies?q=acme")
        self.assertEqual(status, 200)
        self.assertEqual([item["name"] for item in data], ["Acme Industries"])
        status, data, _ = self.get("/api/companies?q=ME%20IND")
        self.assertEqual([item["name"] for item in data], ["Acme Industries"])
        status, data, _ = self.get("/api/companies?q=nothing")
        self.assertEqual(data, [])

    def test_unknown_id_is_404(self):
        for method in ("GET", "PUT", "DELETE"):
            if method == "PUT":
                status, data = self.put("/api/companies/4242", {"name": "Ghost"})
            else:
                status, data, _ = self.request(method, "/api/companies/4242")
            self.assertEqual(status, 404, method)
            self.assertEqual(data, {"error": data["error"]})
            self.assertTrue(data["error"])

    def test_missing_name_is_400(self):
        for payload in ({}, {"website": "x.example"}, {"name": ""}, {"name": "   "}, {"name": None}):
            status, data = self.post("/api/companies", payload)
            self.assert_bad_request(status, data, "POST /api/companies %r" % (payload,))

    def test_wrong_types_are_400(self):
        for payload in (
            {"name": 5},
            {"name": True},
            {"name": "ok", "website": 12},
            {"name": "ok", "industry": ["a"]},
        ):
            status, data = self.post("/api/companies", payload)
            self.assert_bad_request(status, data, "POST /api/companies %r" % (payload,))

    def test_invalid_json_body_is_400(self):
        status, data, _ = self.request("POST", "/api/companies", "{not json")
        self.assertEqual(status, 400)
        self.assertIn("error", data)

    def test_json_array_body_is_400(self):
        status, data = self.post("/api/companies", [1, 2, 3])
        self.assert_bad_request(status, data, "POST /api/companies")

    def test_update_requires_name(self):
        company = self.create_company("Hooli")
        status, data = self.put("/api/companies/%d" % company["id"], {"website": "hooli.example"})
        self.assert_bad_request(status, data, "PUT company")

    def test_method_not_allowed(self):
        status, data, _ = self.request("DELETE", "/api/companies")
        self.assertEqual(status, 405)
        self.assertIn("error", data)


if __name__ == "__main__":
    unittest.main()
