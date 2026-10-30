"""Tests for the CSV export endpoints."""

import csv
import io
import unittest

from tests.base import ApiTestCase


class CsvExportTest(ApiTestCase):
    def download(self, path):
        status, _, headers, body = self.request_full("GET", path)
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("text/csv"), headers)
        return list(csv.reader(io.StringIO(body.decode("utf-8"))))

    def test_header_row_only_when_empty(self):
        for resource, columns in (
            ("companies", ["id", "name", "website", "industry"]),
            ("contacts", ["id", "name", "email", "phone", "company_id"]),
            ("deals", ["id", "title", "amount", "stage", "company_id", "contact_id", "created_at"]),
        ):
            rows = self.download("/api/%s.csv" % resource)
            self.assertEqual(rows, [columns], resource)

    def test_rows_match_the_api(self):
        company = self.create_company("Acme", website="acme.example", industry="tools")
        contact = self.create_contact("Ada", email="ada@acme.example", company_id=company["id"])
        deal = self.create_deal("Rollout", amount=1500, stage="won", company_id=company["id"], contact_id=contact["id"])

        rows = self.download("/api/companies.csv")
        self.assertEqual(rows[1], [str(company["id"]), "Acme", "acme.example", "tools"])
        rows = self.download("/api/contacts.csv")
        self.assertEqual(rows[1], [str(contact["id"]), "Ada", "ada@acme.example", "", str(company["id"])])
        rows = self.download("/api/deals.csv")
        self.assertEqual(rows[1][:6], [str(deal["id"]), "Rollout", "1500.0", "won", str(company["id"]), str(contact["id"])])

    def test_quoting_of_tricky_values(self):
        self.create_company('Smith, Jane & "Associates"', industry="line\nbreak")
        rows = self.download("/api/companies.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], 'Smith, Jane & "Associates"')
        self.assertEqual(rows[1][3], "line\nbreak")
        status, _, _, body = self.request_full("GET", "/api/companies.csv")
        self.assertIn(b'"Smith, Jane & ""Associates"""', body)

    def test_null_references_become_empty_cells(self):
        self.create_contact("Solo")
        rows = self.download("/api/contacts.csv")
        self.assertEqual(rows[1], ["1", "Solo", "", "", ""])

    def test_filters_apply(self):
        self.create_deal("Alpha", stage="won")
        self.create_deal("Beta", stage="lead")
        rows = self.download("/api/deals.csv?stage=won")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "Alpha")
        rows = self.download("/api/deals.csv?q=beta&stage=lead")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "Beta")

    def test_pagination_applies(self):
        for index in range(3):
            self.create_company("C%d" % index)
        rows = self.download("/api/companies.csv?limit=1&offset=1")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][1], "C1")

    def test_unknown_resource_is_404(self):
        status, data, _ = self.get("/api/nope.csv")
        self.assertEqual(status, 404)
        self.assertIn("error", data)

    def test_wrong_method_is_405(self):
        status, data = self.request_full("POST", "/api/companies.csv", {})[:2]
        self.assertEqual(status, 405)
        self.assertIn("error", data)


if __name__ == "__main__":
    unittest.main()
