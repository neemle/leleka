"""Tests for the activity log and GET /api/activity."""

import unittest

from tests.base import ApiTestCase


class ActivityApiTest(ApiTestCase):
    def entries(self, path="/api/activity"):
        status, data, headers = self.get(path)
        self.assertEqual(status, 200)
        self.assertIsInstance(data, list)
        return data, headers

    def test_empty_log(self):
        data, headers = self.entries()
        self.assertEqual(data, [])
        self.assertEqual(headers.get("x-total-count"), "0")

    def test_create_update_delete_are_logged(self):
        company = self.create_company("Acme")
        self.put("/api/companies/%d" % company["id"], {"name": "Acme II"})
        self.delete("/api/companies/%d" % company["id"])
        data, headers = self.entries()
        self.assertEqual(headers.get("x-total-count"), "3")
        self.assertEqual([entry["action"] for entry in data], ["delete", "update", "create"])
        for entry in data:
            self.assertEqual(entry["entity"], "companies")
            self.assertEqual(entry["entity_id"], company["id"])
            self.assertIsNone(entry["deal_id"])
            self.assertTrue(entry["created_at"])
        self.assertEqual(data[0]["summary"], 'company "Acme II"')
        self.assertEqual(data[2]["summary"], 'company "Acme"')

    def test_every_resource_is_logged(self):
        contact = self.create_contact("Ada")
        deal = self.create_deal("Rollout")
        self.put("/api/contacts/%d" % contact["id"], {"name": "Ada L"})
        self.put("/api/deals/%d" % deal["id"], {"title": "Rollout", "stage": "won"})
        data, _ = self.entries()
        self.assertEqual(
            [(entry["entity"], entry["action"]) for entry in data],
            [("deals", "update"), ("contacts", "update"), ("deals", "create"), ("contacts", "create")],
        )
        self.assertEqual(data[0]["summary"], 'deal "Rollout"')

    def test_notes_are_logged_against_their_deal(self):
        deal = self.create_deal("Rollout")
        other = self.create_deal("Other")
        self.post("/api/deals/%d/notes" % deal["id"], {"body": "called the client"})
        self.post("/api/deals/%d/notes" % other["id"], {"body": "unrelated"})
        data, headers = self.entries()
        self.assertEqual(headers.get("x-total-count"), "4")
        note_entries = [entry for entry in data if entry["entity"] == "notes"]
        self.assertEqual(len(note_entries), 2)
        self.assertEqual(note_entries[0]["deal_id"], other["id"])
        self.assertEqual(note_entries[1]["deal_id"], deal["id"])
        self.assertEqual(note_entries[1]["summary"], 'note "called the client"')

    def test_newest_first(self):
        self.create_company("One")
        self.create_company("Two")
        data, _ = self.entries()
        self.assertEqual([entry["summary"] for entry in data], ['company "Two"', 'company "One"'])
        ids = [entry["id"] for entry in data]
        self.assertEqual(ids, sorted(ids, reverse=True))

    def test_limit_returns_newest_n(self):
        for name in ("One", "Two", "Three"):
            self.create_company(name)
        data, headers = self.entries("/api/activity?limit=2")
        self.assertEqual([entry["summary"] for entry in data], ['company "Three"', 'company "Two"'])
        self.assertEqual(headers.get("x-total-count"), "3")

    def test_offset_pages_back_in_time(self):
        for name in ("One", "Two", "Three"):
            self.create_company(name)
        data, _ = self.entries("/api/activity?limit=1&offset=2")
        self.assertEqual([entry["summary"] for entry in data], ['company "One"'])

    def test_filter_by_deal(self):
        deal = self.create_deal("Rollout")
        self.post("/api/deals/%d/notes" % deal["id"], {"body": "first"})
        self.put("/api/deals/%d" % deal["id"], {"title": "Rollout", "stage": "won"})
        self.create_contact("Unrelated")
        data, headers = self.entries("/api/activity?deal_id=%d" % deal["id"])
        self.assertEqual([entry["action"] for entry in data], ["update", "create", "create"])
        self.assertEqual(headers.get("x-total-count"), "3")
        self.assertTrue(all(entry["deal_id"] == deal["id"] for entry in data))

    def test_filter_by_entity(self):
        self.create_company("One")
        self.create_contact("Ada")
        data, _ = self.entries("/api/activity?entity=contacts")
        self.assertEqual([entry["entity"] for entry in data], ["contacts"])

    def test_invalid_parameters_are_400(self):
        for path in ("/api/activity?limit=x", "/api/activity?limit=-2", "/api/activity?deal_id=nope"):
            status, payload, _ = self.get(path)
            self.assertEqual(status, 400, path)
            self.assertIn("error", payload)

    def test_post_is_not_allowed(self):
        status, payload = self.request_full("POST", "/api/activity", {})[:2]
        self.assertEqual(status, 405)
        self.assertIn("error", payload)


if __name__ == "__main__":
    unittest.main()
