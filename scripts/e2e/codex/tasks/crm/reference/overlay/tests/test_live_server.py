"""End-to-end checks against a real listening server.

These are skipped automatically when the environment forbids opening a
listening socket (for example inside a restrictive sandbox); every endpoint is
also covered by the in-process tests in the other modules.
"""

import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from tests.base import ROOT  # noqa: F401  (adds the project root to sys.path)

import server as server_module


def _start_server(db_path):
    return server_module.create_server(0, db_path)


class LiveServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="crm-live-")
        try:
            cls.server = _start_server(os.path.join(cls.tmpdir, "live.db"))
        except (PermissionError, OSError) as exc:
            shutil.rmtree(cls.tmpdir, ignore_errors=True)
            raise unittest.SkipTest("cannot open a listening socket: %s" % exc)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = "http://127.0.0.1:%d" % cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=5)
        cls.server.server_close()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def call(self, method, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = response.read()
                status = response.status
        except urllib.error.HTTPError as exc:
            body = exc.read()
            status = exc.code
        parsed = json.loads(body.decode("utf-8")) if body else None
        return status, parsed

    def test_full_round_trip(self):
        status, company = self.call("POST", "/api/companies", {"name": "Live Co", "industry": "tests"})
        self.assertEqual(status, 201)
        self.assertGreater(company["id"], 0)

        status, contact = self.call(
            "POST", "/api/contacts", {"name": "Ada", "email": "ada@live.example", "company_id": company["id"]}
        )
        self.assertEqual(status, 201)

        status, deal = self.call(
            "POST", "/api/deals", {"title": "Live deal", "amount": 500, "company_id": company["id"]}
        )
        self.assertEqual(status, 201)

        status, note = self.call("POST", "/api/deals/%d/notes" % deal["id"], {"body": "kickoff"})
        self.assertEqual(status, 201)
        status, notes = self.call("GET", "/api/deals/%d/notes" % deal["id"])
        self.assertEqual(status, 200)
        self.assertEqual([item["body"] for item in notes], ["kickoff"])

        status, deals = self.call("GET", "/api/deals?stage=lead&q=live")
        self.assertEqual(status, 200)
        self.assertEqual(len(deals), 1)

        status, pipeline = self.call("GET", "/api/pipeline")
        self.assertEqual(status, 200)
        self.assertEqual(pipeline["lead"]["count"], 1)
        self.assertEqual(pipeline["lead"]["amount"], 500)

        status, updated = self.call("PUT", "/api/deals/%d" % deal["id"], {"title": "Live deal", "stage": "won", "amount": 500})
        self.assertEqual(status, 200)
        self.assertEqual(updated["stage"], "won")

        status, _ = self.call("DELETE", "/api/companies/%d" % company["id"])
        self.assertEqual(status, 204)
        status, deals = self.call("GET", "/api/deals")
        self.assertEqual(len(deals), 1)
        self.assertIsNone(deals[0]["company_id"])

    def test_index_and_errors(self):
        with urllib.request.urlopen(self.base + "/", timeout=10) as response:
            self.assertEqual(response.status, 200)
            self.assertIn("text/html", response.headers.get("Content-Type", ""))
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.base + "/api/companies/424242", timeout=10)
        self.assertEqual(ctx.exception.code, 404)
        self.assertIn("error", json.loads(ctx.exception.read().decode("utf-8")))


if __name__ == "__main__":
    unittest.main()
