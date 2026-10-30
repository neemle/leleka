"""Tests for /api/contacts."""

import unittest

from tests.base import ApiTestCase


class ContactsApiTest(ApiTestCase):
    def test_empty_list(self):
        status, data, _ = self.get("/api/contacts")
        self.assertEqual(status, 200)
        self.assertEqual(data, [])

    def test_create_full_record(self):
        company = self.create_company("Acme")
        status, data = self.post(
            "/api/contacts",
            {
                "name": "Ada Lovelace",
                "email": "ada@acme.example",
                "phone": "+1 555 0100",
                "company_id": company["id"],
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(data["id"], 1)
        self.assertEqual(data["name"], "Ada Lovelace")
        self.assertEqual(data["email"], "ada@acme.example")
        self.assertEqual(data["phone"], "+1 555 0100")
        self.assertEqual(data["company_id"], company["id"])

    def test_create_without_company(self):
        contact = self.create_contact("Grace")
        self.assertIsNone(contact["company_id"])

    def test_get_update_delete(self):
        contact = self.create_contact("Grace", email="grace@example.com")
        status, data, _ = self.get("/api/contacts/%d" % contact["id"])
        self.assertEqual(status, 200)
        self.assertEqual(data["email"], "grace@example.com")

        other = self.create_company("Raytheon")
        status, data = self.put(
            "/api/contacts/%d" % contact["id"],
            {"name": "Grace Hopper", "email": "grace@raytheon.example", "company_id": other["id"]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["name"], "Grace Hopper")
        self.assertEqual(data["company_id"], other["id"])
        self.assertEqual(data["phone"], "")

        status, _ = self.delete("/api/contacts/%d" % contact["id"])
        self.assertEqual(status, 204)
        status, data, _ = self.get("/api/contacts/%d" % contact["id"])
        self.assertEqual(status, 404)

    def test_search_matches_name_and_email(self):
        self.create_contact("Ada Lovelace", email="ada@example.com")
        self.create_contact("Alan Turing", email="alan@bletchley.example")
        for query, expected in (
            ("ada", ["Ada Lovelace"]),
            ("ADA", ["Ada Lovelace"]),
            ("bletchley", ["Alan Turing"]),
            ("turing", ["Alan Turing"]),
            ("zzz", []),
        ):
            status, data, _ = self.get("/api/contacts?q=%s" % query)
            self.assertEqual(status, 200)
            self.assertEqual([item["name"] for item in data], expected, query)

    def test_missing_name_is_400(self):
        for payload in ({}, {"name": ""}, {"name": 3}, {"email": "no-name@example.com"}):
            status, data = self.post("/api/contacts", payload)
            self.assert_bad_request(status, data, "POST /api/contacts %r" % (payload,))

    def test_unknown_company_is_400(self):
        status, data = self.post("/api/contacts", {"name": "Nobody", "company_id": 999})
        self.assert_bad_request(status, data, "POST /api/contacts unknown company")

    def test_unknown_id_is_404(self):
        status, data, _ = self.get("/api/contacts/1234")
        self.assertEqual(status, 404)
        self.assertIn("error", data)
        status, data = self.put("/api/contacts/1234", {"name": "Ghost"})
        self.assertEqual(status, 404)
        status, data = self.delete("/api/contacts/1234")
        self.assertEqual(status, 404)

    def test_deleting_company_clears_reference_but_keeps_contact(self):
        company = self.create_company("Acme")
        contact = self.create_contact("Ada", company_id=company["id"])
        status, _ = self.delete("/api/companies/%d" % company["id"])
        self.assertEqual(status, 204)
        status, data, _ = self.get("/api/contacts/%d" % contact["id"])
        self.assertEqual(status, 200)
        self.assertIsNone(data["company_id"])


if __name__ == "__main__":
    unittest.main()
