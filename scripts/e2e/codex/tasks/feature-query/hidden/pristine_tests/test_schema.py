import unittest

from minidb.errors import SchemaError
from minidb.schema import Column, Schema, coerce_value, parse_text


class ColumnTests(unittest.TestCase):
    def test_rejects_bad_names(self):
        for name in ("", "1abc", "a-b", "a b", "id!"):
            with self.assertRaises(SchemaError, msg=name):
                Column(name)

    def test_rejects_reserved_words_in_any_case(self):
        for name in ("and", "Not", "NULL", "between", "true"):
            with self.assertRaises(SchemaError, msg=name):
                Column(name)

    def test_names_starting_with_a_keyword_are_fine(self):
        for name in ("note", "android", "island", "origin", "nullable", "in_stock"):
            self.assertEqual(Column(name).name, name)

    def test_unknown_type(self):
        with self.assertRaises(SchemaError):
            Column("x", "decimal")

    def test_default_is_checked(self):
        with self.assertRaises(SchemaError):
            Column("x", "int", default="seven")
        self.assertEqual(Column("x", "float", default=2).default, 2.0)


class CoerceTests(unittest.TestCase):
    def test_int_rejects_bool_and_float(self):
        column = Column("n", "int")
        self.assertEqual(coerce_value(column, 5), 5)
        with self.assertRaises(SchemaError):
            coerce_value(column, True)
        with self.assertRaises(SchemaError):
            coerce_value(column, 5.5)

    def test_float_accepts_int(self):
        value = coerce_value(Column("f", "float"), 3)
        self.assertEqual(value, 3.0)
        self.assertIsInstance(value, float)

    def test_null_needs_nullable_column(self):
        self.assertIsNone(coerce_value(Column("s"), None))
        with self.assertRaises(SchemaError):
            coerce_value(Column("s", nullable=False), None)

    def test_parse_text(self):
        self.assertEqual(parse_text(Column("n", "int"), "42"), 42)
        self.assertEqual(parse_text(Column("f", "float"), "2.5"), 2.5)
        self.assertIs(parse_text(Column("b", "bool"), "TRUE"), True)
        self.assertEqual(parse_text(Column("s"), "hello world"), "hello world")
        self.assertIsNone(parse_text(Column("n", "int"), ""))
        with self.assertRaises(SchemaError):
            parse_text(Column("n", "int"), "4x")
        with self.assertRaises(SchemaError):
            parse_text(Column("b", "bool"), "yes")


class SchemaTests(unittest.TestCase):
    def test_id_column_comes_first(self):
        schema = Schema([Column("name"), Column("age", "int")])
        self.assertEqual(schema.names(), ["id", "name", "age"])
        self.assertTrue(schema.has("age"))
        self.assertFalse(schema.has("height"))

    def test_duplicate_and_id_columns_are_rejected(self):
        with self.assertRaises(SchemaError):
            Schema([Column("a"), Column("a")])
        with self.assertRaises(SchemaError):
            Schema([Column("id", "int")])

    def test_build_row_applies_defaults(self):
        schema = Schema([Column("name", nullable=False, default="n/a"), Column("age", "int")])
        self.assertEqual(schema.build_row({"age": 4}, 7), {"id": 7, "name": "n/a", "age": 4})

    def test_build_row_rejects_unknown_columns_and_id(self):
        schema = Schema([Column("name")])
        with self.assertRaises(SchemaError):
            schema.build_row({"nam": "x"}, 1)
        with self.assertRaises(SchemaError):
            schema.build_row({"id": 5}, 1)

    def test_round_trip(self):
        schema = Schema([Column("name", nullable=False), Column("score", "float", default=1.5)])
        again = Schema.from_dict(schema.to_dict())
        self.assertEqual(again.columns, schema.columns)


if __name__ == "__main__":
    unittest.main()
