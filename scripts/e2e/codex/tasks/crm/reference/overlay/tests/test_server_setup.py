"""Tests for the front-end route, unknown routes and server configuration."""

import os
import unittest

from tests.base import ApiTestCase

import server as server_module


class StaticRoutesTest(ApiTestCase):
    def test_root_serves_single_page_app(self):
        status, _, headers, body = self.request_full("GET", "/")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("text/html"))
        self.assertIn(b"<html", body.lower())
        self.assertIn(b"/api/companies", body)

    def test_static_files_are_served(self):
        status, _, headers, body = self.request_full("GET", "/static/index.html")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("text/html"))

    def test_front_end_wires_every_feature(self):
        _, _, _, body = self.request_full("GET", "/")
        text = body.decode("utf-8")
        for marker in (
            'id="search"',
            'id="board"',
            'id="companies"',
            'id="contacts"',
            'id="deal-panel"',
            'id="deal-notes"',
            'id="deal-activity"',
            "/api/activity?deal_id=",
            'event.key === "/"',
        ):
            self.assertIn(marker, text)

    def test_unknown_path_is_404(self):
        status, data, _ = self.request("GET", "/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", data)

    def test_unknown_api_route_is_404(self):
        for path in ("/api", "/api/nope", "/api/companies/1/extra", "/api/deals/1/notes/2"):
            status, data, _ = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertIn("error", data)

    def test_non_numeric_id_is_404(self):
        status, data, _ = self.request("GET", "/api/companies/not-a-number")
        self.assertEqual(status, 404)
        self.assertIn("error", data)

    def test_path_traversal_is_blocked(self):
        status, _, _, _ = self.request_full("GET", "/static/../server.py")
        self.assertEqual(status, 404)

    def test_post_to_static_route_is_405(self):
        status, data, _ = self.request("POST", "/", {})
        self.assertEqual(status, 405)
        self.assertIn("error", data)


class ConfigurationTest(unittest.TestCase):
    def test_defaults(self):
        port, db_path = server_module.config_from_env({})
        self.assertEqual(port, 8000)
        self.assertEqual(db_path, "crm.db")

    def test_environment_overrides(self):
        port, db_path = server_module.config_from_env({"PORT": "8123", "CRM_DB": "/tmp/x.db"})
        self.assertEqual(port, 8123)
        self.assertEqual(db_path, "/tmp/x.db")

    def test_bad_port_is_rejected(self):
        with self.assertRaises(SystemExit):
            server_module.config_from_env({"PORT": "nope"})

    def test_server_binds_loopback(self):
        self.assertEqual(server_module.HOST, "127.0.0.1")

    def test_schema_is_created_on_first_start(self):
        import sqlite3
        import tempfile

        path = os.path.join(tempfile.mkdtemp(prefix="crm-schema-"), "nested", "crm.db")
        store = server_module.Store(path)
        store.close()
        names = {
            row[0]
            for row in sqlite3.connect(path).execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self.assertTrue({"companies", "contacts", "deals", "notes"} <= names)


if __name__ == "__main__":
    unittest.main()
