"""Tests for GET/POST /api/deals/{id}/notes."""

import unittest

from tests.base import ApiTestCase


class NotesApiTest(ApiTestCase):
    def test_empty_notes(self):
        deal = self.create_deal("Noted")
        status, data, headers = self.get("/api/deals/%d/notes" % deal["id"])
        self.assertEqual(status, 200)
        self.assertEqual(data, [])
        self.assertEqual(headers.get("content-type"), "application/json")

    def test_create_note_returns_201(self):
        deal = self.create_deal("Noted")
        status, data = self.post("/api/deals/%d/notes" % deal["id"], {"body": "Called the client"})
        self.assertEqual(status, 201)
        self.assertEqual(data["deal_id"], deal["id"])
        self.assertEqual(data["body"], "Called the client")
        self.assertIsInstance(data["id"], int)
        self.assertTrue(data["created_at"])

    def test_notes_are_listed_in_order_and_scoped_to_deal(self):
        first = self.create_deal("One")
        second = self.create_deal("Two")
        self.post("/api/deals/%d/notes" % first["id"], {"body": "one-a"})
        self.post("/api/deals/%d/notes" % second["id"], {"body": "two-a"})
        self.post("/api/deals/%d/notes" % first["id"], {"body": "one-b"})
        status, data, _ = self.get("/api/deals/%d/notes" % first["id"])
        self.assertEqual([note["body"] for note in data], ["one-a", "one-b"])
        status, data, _ = self.get("/api/deals/%d/notes" % second["id"])
        self.assertEqual([note["body"] for note in data], ["two-a"])

    def test_body_is_required(self):
        deal = self.create_deal("Noted")
        for payload in (None, {}, {"body": ""}, {"body": "   "}, {"body": 5}, {"note": "x"}):
            status, data = self.post("/api/deals/%d/notes" % deal["id"], payload)
            self.assert_bad_request(status, data, "POST notes %r" % (payload,))

    def test_unknown_deal_is_404(self):
        status, data, _ = self.get("/api/deals/999/notes")
        self.assertEqual(status, 404)
        self.assertIn("error", data)
        status, data = self.post("/api/deals/999/notes", {"body": "hello"})
        self.assertEqual(status, 404)

    def test_notes_route_rejects_other_methods(self):
        deal = self.create_deal("Noted")
        status, data, _ = self.request("DELETE", "/api/deals/%d/notes" % deal["id"])
        self.assertEqual(status, 405)
        self.assertIn("error", data)

    def test_deleting_deal_removes_its_notes(self):
        deal = self.create_deal("Doomed")
        self.post("/api/deals/%d/notes" % deal["id"], {"body": "bye"})
        status, _ = self.delete("/api/deals/%d" % deal["id"])
        self.assertEqual(status, 204)
        status, data, _ = self.get("/api/deals/%d/notes" % deal["id"])
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
