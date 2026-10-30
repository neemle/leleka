"""Unit tests for the shared validation helpers and the rules they enforce."""

import os
import tempfile
import unittest

from errors import NotFoundError, ValidationError
from tests.base import ApiTestCase

import validation


class CleanTextTest(unittest.TestCase):
    def test_required(self):
        for value in (None, "", "   "):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_text(value, "name", required=True)
            self.assertIn("name is required", str(ctx.exception))

    def test_optional_becomes_empty_string(self):
        for value in (None, "", "  "):
            self.assertEqual(validation.clean_text(value, "website"), "")

    def test_value_is_trimmed(self):
        self.assertEqual(validation.clean_text("  Acme  ", "name", required=True), "Acme")

    def test_types(self):
        for value in (5, 5.5, True, False, ["a"], {"a": 1}, object()):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_text(value, "name", required=True)
            self.assertIn("must be a string", str(ctx.exception))

    def test_length_limit_is_200_for_names(self):
        self.assertEqual(validation.MAX_TEXT_LEN, 200)
        self.assertEqual(len(validation.clean_text("a" * 200, "name", required=True)), 200)
        with self.assertRaises(ValidationError) as ctx:
            validation.clean_text("a" * 201, "name", required=True)
        self.assertIn("at most 200 characters", str(ctx.exception))

    def test_length_limit_applies_to_optional_fields_too(self):
        with self.assertRaises(ValidationError):
            validation.clean_text("b" * 201, "website")

    def test_custom_max_length_for_notes(self):
        self.assertEqual(validation.MAX_NOTE_LEN, 4000)
        self.assertEqual(
            len(validation.clean_text("n" * 4000, "body", required=True, max_len=validation.MAX_NOTE_LEN)),
            4000,
        )
        with self.assertRaises(ValidationError):
            validation.clean_text("n" * 4001, "body", required=True, max_len=validation.MAX_NOTE_LEN)


class CleanEmailTest(unittest.TestCase):
    def test_valid_shapes(self):
        for value in ("ada@example.com", "a.b+c@sub.domain.co.uk", "x_y@example.io"):
            self.assertEqual(validation.clean_email(value), value)
        self.assertEqual(validation.clean_email(None), "")
        self.assertEqual(validation.clean_email(""), "")

    def test_invalid_shapes(self):
        for value in ("ada", "ada@", "@example.com", "ada@example", "ada @example.com", "a@@b.com", "ada@.com"):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_email(value)
            self.assertIn("not a valid email address", str(ctx.exception))

    def test_wrong_type(self):
        with self.assertRaises(ValidationError):
            validation.clean_email(7)

    def test_length_limit(self):
        with self.assertRaises(ValidationError):
            validation.clean_email("a" * 200 + "@example.com")


class CleanAmountTest(unittest.TestCase):
    def test_default(self):
        self.assertEqual(validation.clean_amount(None), 0.0)

    def test_numbers(self):
        self.assertEqual(validation.clean_amount(0), 0.0)
        self.assertEqual(validation.clean_amount(10), 10.0)
        self.assertEqual(validation.clean_amount(10.5), 10.5)

    def test_negative_is_rejected(self):
        for value in (-1, -0.01, -1000):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_amount(value)
            self.assertIn("greater than or equal to 0", str(ctx.exception))

    def test_non_numbers_are_rejected(self):
        for value in ("10", "", "abc", True, None if False else [1], {"v": 1}):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_amount(value)
            self.assertIn("must be a number", str(ctx.exception))


class CleanStageTest(unittest.TestCase):
    def test_default_when_absent(self):
        self.assertEqual(validation.clean_stage(None, ("lead", "won"), default="lead"), "lead")

    def test_allowed_stages(self):
        for stage in ("lead", "qualified", "proposal", "won", "lost"):
            self.assertEqual(validation.clean_stage(stage, (stage), "stage", "lead"), stage)

    def test_unknown_stage(self):
        for value in ("closed", "Lead", "", " ", "won "):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_stage(value, ("lead", "won"), "stage", "lead")
            self.assertIn("stage must be one of", str(ctx.exception))

    def test_wrong_type(self):
        for value in (1, True, ["lead"]):
            with self.assertRaises(ValidationError):
                validation.clean_stage(value, ("lead",), "stage", "lead")


class CleanReferenceTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="crm-validate-")
        import db

        self.store = db.Store(os.path.join(self.directory, "v.db"))
        self.created = self.store.create("companies", {"name": "Acme", "website": "", "industry": ""})

    def tearDown(self):
        self.store.close()

    def test_absent_is_none(self):
        for value in (None, ""):
            self.assertIsNone(validation.clean_reference(self.store, value, "companies", "company_id"))

    def test_existing_reference(self):
        self.assertEqual(
            validation.clean_reference(self.store, self.created["id"], "companies", "company_id"),
            self.created["id"],
        )

    def test_unknown_reference(self):
        with self.assertRaises(ValidationError) as ctx:
            validation.clean_reference(self.store, 4242, "companies", "company_id", "company")
        self.assertIn("does not reference an existing company", str(ctx.exception))

    def test_wrong_type(self):
        for value in ("1", 1.5, True, [1]):
            with self.assertRaises(ValidationError) as ctx:
                validation.clean_reference(self.store, value, "companies", "company_id")
            self.assertIn("must be an integer", str(ctx.exception))


class BodyAndParamTest(unittest.TestCase):
    def test_require_object(self):
        self.assertEqual(validation.require_object({"a": 1}), {"a": 1})
        for value in (None, [], "text", 5):
            with self.assertRaises(ValidationError):
                validation.require_object(value)

    def test_parse_id(self):
        self.assertEqual(validation.parse_id("7"), 7)
        for value in ("x", "", "-1", "0", None, "1.5"):
            with self.assertRaises(NotFoundError):
                validation.parse_id(value)

    def test_parse_int_param(self):
        self.assertEqual(validation.parse_int_param("5", "limit", 0), 5)
        self.assertEqual(validation.parse_int_param("0", "offset", 0), 0)
        with self.assertRaises(ValidationError):
            validation.parse_int_param("-1", "limit", 0)
        with self.assertRaises(ValidationError):
            validation.parse_int_param("x", "limit", 0)
        with self.assertRaises(ValidationError):
            validation.parse_int_param("1.5", "limit", 0)


class RulesAreEnforcedThroughTheApiTest(ApiTestCase):
    """The handlers must use the shared helpers, not their own checks."""

    def test_name_length_limit(self):
        status, data = self.post("/api/companies", {"name": "a" * 200})
        self.assertEqual(status, 201)
        status, data = self.post("/api/companies", {"name": "a" * 201})
        self.assert_bad_request(status, data, "company name too long")
        self.assertIn("200 characters", data["error"])
        deal = self.create_deal("t" * 200)
        status, data = self.put("/api/deals/%d" % deal["id"], {"title": "t" * 201})
        self.assert_bad_request(status, data, "deal title too long")

    def test_email_shape(self):
        status, _ = self.post("/api/contacts", {"name": "Ada", "email": "ada@example.com"})
        self.assertEqual(status, 201)
        for email in ("ada", "ada@example", "@example.com"):
            status, data = self.post("/api/contacts", {"name": "Ada", "email": email})
            self.assert_bad_request(status, data, "email %r" % email)
            self.assertIn("valid email", data["error"])

    def test_amount_rules(self):
        status, _ = self.post("/api/deals", {"title": "Free", "amount": 0})
        self.assertEqual(status, 201)
        for amount in (-1, "100", True):
            status, data = self.post("/api/deals", {"title": "Bad", "amount": amount})
            self.assert_bad_request(status, data, "amount %r" % (amount,))

    def test_note_length_limit(self):
        deal = self.create_deal("Noted")
        status, _ = self.post("/api/deals/%d/notes" % deal["id"], {"body": "n" * 4000})
        self.assertEqual(status, 201)
        status, data = self.post("/api/deals/%d/notes" % deal["id"], {"body": "n" * 4001})
        self.assert_bad_request(status, data, "note too long")


if __name__ == "__main__":
    unittest.main()
