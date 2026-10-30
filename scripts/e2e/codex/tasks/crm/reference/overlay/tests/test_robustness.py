"""Tests for the hardening fixes: body limits, error mapping, atomic logging."""

import contextlib
import io
import sqlite3
import unittest

from tests.base import ApiTestCase

import handlers


class BodyLimitTest(ApiTestCase):
    def test_oversized_body_is_rejected(self):
        original = handlers.MAX_BODY_BYTES
        handlers.MAX_BODY_BYTES = 64
        try:
            status, data = self.post("/api/companies", {"name": "x" * 200})
            self.assertEqual(status, 413)
            self.assertIn("larger than 64 bytes", data["error"])
        finally:
            handlers.MAX_BODY_BYTES = original

    def test_body_at_the_limit_is_accepted(self):
        original = handlers.MAX_BODY_BYTES
        handlers.MAX_BODY_BYTES = 4096
        try:
            status, _ = self.post("/api/companies", {"name": "y" * 200})
            self.assertEqual(status, 201)
        finally:
            handlers.MAX_BODY_BYTES = original

    def test_negative_content_length_is_400(self):
        status, data, _ = self.request_full("POST", "/api/companies", {}, {"Content-Length": "-5"})[:3]
        self.assertEqual(status, 400)
        self.assertIn("Content-Length", data["error"])

    def test_non_numeric_content_length_is_400(self):
        status, data, _ = self.request_full("POST", "/api/companies", {}, {"Content-Length": "many"})[:3]
        self.assertEqual(status, 400)
        self.assertIn("Content-Length", data["error"])


class ErrorMappingTest(ApiTestCase):
    def silence(self):
        return contextlib.redirect_stderr(io.StringIO())

    def test_unexpected_errors_do_not_leak_internals(self):
        def boom(*args, **kwargs):
            raise sqlite3.OperationalError("no such table: secret_internal_stuff")

        self.store.list = boom
        with self.silence():
            status, data, _ = self.get("/api/companies")
        self.assertEqual(status, 500)
        self.assertEqual(data, {"error": "internal server error"})
        self.assertNotIn("secret_internal_stuff", str(data))

    def test_integrity_conflicts_answer_409(self):
        def boom(*args, **kwargs):
            raise sqlite3.IntegrityError("UNIQUE constraint failed")

        self.store.create = boom
        with self.silence():
            status, data = self.post("/api/companies", {"name": "Conflict"})
        self.assertEqual(status, 409)
        self.assertEqual(data, {"error": "the change conflicts with existing data"})

    def test_known_errors_keep_their_status(self):
        with self.silence():
            status, data, _ = self.get("/api/companies/4242")
        self.assertEqual(status, 404)
        self.assertIn("error", data)


class AtomicActivityTest(ApiTestCase):
    def activity_for(self, entity, entity_id):
        entries, _total = self.store.list_activity(entity=entity)
        return [entry for entry in entries if entry["entity_id"] == entity_id]

    def test_each_mutation_writes_exactly_one_entry(self):
        company = self.create_company("Acme")
        self.assertEqual(len(self.activity_for("companies", company["id"])), 1)
        self.put("/api/companies/%d" % company["id"], {"name": "Acme II"})
        self.assertEqual(len(self.activity_for("companies", company["id"])), 2)
        self.delete("/api/companies/%d" % company["id"])
        self.assertEqual(len(self.activity_for("companies", company["id"])), 3)

    def test_rejected_request_leaves_no_trace(self):
        deal = self.create_deal("Rollout")
        before = len(self.activity_for("deals", deal["id"]))
        self.put("/api/deals/%d" % deal["id"], {"title": "Rollout", "stage": "bogus"})
        self.assertEqual(len(self.activity_for("deals", deal["id"])), before)

    def test_failed_database_write_rolls_back_the_log(self):
        company = self.create_company("Acme")
        contact = self.create_contact("Ada", company_id=company["id"])
        before = len(self.activity_for("contacts", contact["id"]))
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.update("contacts", contact["id"], {"company_id": 999}, log_action="update")
        self.assertEqual(len(self.activity_for("contacts", contact["id"])), before)
        stored = self.store.get("contacts", contact["id"])
        self.assertEqual(stored["company_id"], company["id"])

    def test_note_and_its_log_entry_are_written_together(self):
        deal = self.create_deal("Rollout")
        self.post("/api/deals/%d/notes" % deal["id"], {"body": "kickoff"})
        notes, _total = self.store.list_notes(deal["id"])
        entries = self.activity_for("notes", notes[0]["id"])
        self.assertEqual(len(notes), 1)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["deal_id"], deal["id"])

    def test_failed_mutation_leaves_no_transaction_open(self):
        company = self.create_company("Acme")
        contact = self.create_contact("Ada", company_id=company["id"])
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.update("contacts", contact["id"], {"company_id": 999}, log_action="update")
        self.assertFalse(self.store.conn.in_transaction)


if __name__ == "__main__":
    unittest.main()
