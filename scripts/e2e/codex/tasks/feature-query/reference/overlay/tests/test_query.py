import unittest

from minidb import Column, Database
from minidb.errors import MiniDBError
from minidb.query import (
    QueryError,
    QueryNameError,
    QuerySyntaxError,
    QueryTypeError,
    compile_where,
)

ROWS = [
    {"name": "Ann", "age": 31, "city": "Berlin", "active": True, "note": "likes tea"},
    {"name": "Bob", "age": 25, "city": "Paris", "active": False, "note": None},
    {"name": "Cid", "age": None, "city": "Berlin", "active": True, "note": "50% done"},
    {"name": "Dee", "age": 40, "city": None, "active": None, "note": "a_b"},
    {"name": "O'Neil", "age": 19, "city": "Rome", "active": False, "note": ""},
]


def make_table():
    db = Database()
    table = db.create_table("people", [
        Column("name"), Column("age", "int"), Column("city"), Column("active", "bool"), Column("note"),
    ])
    table.insert_many(ROWS)
    return table


class QueryTestCase(unittest.TestCase):
    def setUp(self):
        self.table = make_table()

    def ids(self, where):
        return [row["id"] for row in self.table.select(where=where)]


class ComparisonTests(QueryTestCase):
    def test_equality_and_inequality(self):
        self.assertEqual(self.ids("city = 'Berlin'"), [1, 3])
        self.assertEqual(self.ids("city != 'Berlin'"), [2, 5])
        self.assertEqual(self.ids("city <> 'Berlin'"), [2, 5])

    def test_ordering_operators(self):
        self.assertEqual(self.ids("age > 31"), [4])
        self.assertEqual(self.ids("age >= 31"), [1, 4])
        self.assertEqual(self.ids("age < 25"), [5])
        self.assertEqual(self.ids("age <= 25"), [2, 5])

    def test_int_and_float_compare_numerically(self):
        self.assertEqual(self.ids("age = 31.0"), [1])
        self.assertEqual(self.ids("age > 30.5"), [1, 4])

    def test_negative_and_signed_numbers(self):
        self.assertEqual(self.ids("age > -1"), [1, 2, 4, 5])
        self.assertEqual(self.ids("age = +25"), [2])

    def test_booleans(self):
        self.assertEqual(self.ids("active = TRUE"), [1, 3])
        self.assertEqual(self.ids("active"), [1, 3])
        self.assertEqual(self.ids("NOT active"), [2, 5])

    def test_string_escape(self):
        self.assertEqual(self.ids("name = 'O''Neil'"), [5])


class LogicTests(QueryTestCase):
    def test_and_binds_tighter_than_or(self):
        self.assertEqual(self.ids("age = 25 OR age = 31 AND city = 'Paris'"), [2])
        self.assertEqual(self.ids("(age = 25 OR age = 31) AND city = 'Paris'"), [2])
        self.assertEqual(self.ids("age = 40 OR age = 31 AND city = 'Berlin'"), [1, 4])

    def test_not_binds_tighter_than_and(self):
        self.assertEqual(self.ids("NOT age > 30 AND active"), [])
        self.assertEqual(self.ids("NOT age > 30 AND NOT active"), [2, 5])

    def test_keywords_in_any_case(self):
        self.assertEqual(self.ids("age > 30 and city = 'Berlin' or name = 'Bob'"), [1, 2])

    def test_unknown_is_not_selected_even_when_negated(self):
        self.assertEqual(self.ids("age = NULL"), [])
        self.assertEqual(self.ids("NOT (age = 31)"), [2, 4, 5])
        self.assertEqual(self.ids("age != 31"), [2, 4, 5])

    def test_unknown_or_true_is_true(self):
        self.assertEqual(self.ids("age > 100 OR active"), [1, 3])


class PredicateTests(QueryTestCase):
    def test_in_and_not_in(self):
        self.assertEqual(self.ids("city IN ('Paris', 'Rome')"), [2, 5])
        self.assertEqual(self.ids("city NOT IN ('Paris', 'Rome')"), [1, 3])
        self.assertEqual(self.ids("age NOT IN (25, NULL)"), [])

    def test_between(self):
        self.assertEqual(self.ids("age BETWEEN 25 AND 31"), [1, 2])
        self.assertEqual(self.ids("age NOT BETWEEN 25 AND 31"), [4, 5])
        self.assertEqual(self.ids("age BETWEEN 20 AND 40 AND active"), [1])

    def test_like_wildcards(self):
        self.assertEqual(self.ids("name LIKE 'B%'"), [2])
        self.assertEqual(self.ids("name LIKE '_ee'"), [4])
        self.assertEqual(self.ids("note LIKE '50%'"), [3])
        self.assertEqual(self.ids("note LIKE 'a_b'"), [4])
        self.assertEqual(self.ids("note LIKE ''"), [5])

    def test_like_is_case_sensitive_and_ilike_is_not(self):
        self.assertEqual(self.ids("name LIKE 'ann'"), [])
        self.assertEqual(self.ids("name ILIKE 'ann'"), [1])
        self.assertEqual(self.ids("note NOT ILIKE '%TEA%'"), [3, 4, 5])

    def test_like_does_not_use_regular_expressions(self):
        self.assertEqual(self.ids("name LIKE 'A.n'"), [])
        self.assertEqual(self.ids("name LIKE '[A-C]%'"), [])

    def test_is_null(self):
        self.assertEqual(self.ids("age IS NULL"), [3])
        self.assertEqual(self.ids("note IS NOT NULL"), [1, 3, 4, 5])
        self.assertEqual(self.ids("city IS NULL OR note IS NULL"), [2, 4])


class SyntaxErrorTests(QueryTestCase):
    def position(self, text):
        with self.assertRaises(QuerySyntaxError) as caught:
            compile_where(text, self.table.schema.names())
        return caught.exception.position

    def test_end_of_input(self):
        self.assertEqual(self.position(""), 0)
        self.assertEqual(self.position("age >"), 5)
        self.assertEqual(self.position("(age = 1"), 8)

    def test_unexpected_tokens(self):
        self.assertEqual(self.position("age = = 1"), 6)
        self.assertEqual(self.position("age = 1)"), 7)
        self.assertEqual(self.position("age IN ()"), 8)
        self.assertEqual(self.position("age BETWEEN 1 2"), 14)

    def test_lexical_errors(self):
        self.assertEqual(self.position("name = 'abc"), 7)
        self.assertEqual(self.position("age = 1 # note"), 8)

    def test_message_ends_with_position(self):
        with self.assertRaises(QuerySyntaxError) as caught:
            compile_where("age = 1 name", ["age", "name"])
        self.assertTrue(str(caught.exception).endswith("at position 8"))


class NameAndTypeErrorTests(QueryTestCase):
    def test_unknown_column_is_found_before_rows_are_read(self):
        empty = make_table()
        empty.delete()
        with self.assertRaises(QueryNameError) as caught:
            empty.select(where="age > 1 AND agee = 2")
        self.assertEqual((caught.exception.name, caught.exception.position), ("agee", 12))

    def test_syntax_error_wins_over_name_error(self):
        with self.assertRaises(QuerySyntaxError):
            self.table.select(where="nope = ")

    def test_type_errors(self):
        for text in ("name = 5", "age = 'x'", "active = 1", "age", "name LIKE 5", "age LIKE 'x'"):
            with self.assertRaises(QueryTypeError, msg=text):
                self.table.select(where=text)

    def test_type_error_only_when_a_row_gets_there(self):
        self.assertEqual(self.ids("id < 0 AND name = 5"), [])
        self.assertEqual(self.ids("id > 0 OR name = 5"), [1, 2, 3, 4, 5])
        only_nulls = Database().create_table("t", [Column("age", "int")])
        only_nulls.insert(age=None)
        self.assertEqual(only_nulls.select(where="age = 'x'"), [])

    def test_class_hierarchy(self):
        for cls in (QuerySyntaxError, QueryNameError, QueryTypeError):
            self.assertTrue(issubclass(cls, QueryError))
        self.assertTrue(issubclass(QueryError, MiniDBError))


class TableIntegrationTests(QueryTestCase):
    def test_callable_where_still_works(self):
        self.assertEqual([r["id"] for r in self.table.select(where=lambda row: row["age"] == 25)], [2])

    def test_string_where_with_options(self):
        rows = self.table.select(where="age IS NOT NULL", order_by="age", descending=True, limit=2, columns=["name"])
        self.assertEqual(rows, [{"name": "Dee"}, {"name": "Ann"}])

    def test_count_update_delete(self):
        self.assertEqual(self.table.count(where="city = 'Berlin'"), 2)
        self.assertEqual(self.table.update({"city": "Oslo"}, where="city = 'Berlin'"), 2)
        self.assertEqual(self.ids("city = 'Oslo'"), [1, 3])
        self.assertEqual(self.table.delete(where="age IS NULL"), 1)
        self.assertEqual(len(self.table), 4)

    def test_other_types_are_still_rejected(self):
        with self.assertRaises(TypeError):
            self.table.select(where=42)

    def test_predicate_can_be_reused(self):
        predicate = compile_where("age > 30", ["id", "age"])
        self.assertTrue(predicate({"id": 1, "age": 31}))
        self.assertFalse(predicate({"id": 2, "age": 30}))
        self.assertFalse(predicate({"id": 3, "age": None}))
        self.assertTrue(predicate({"id": 4, "age": 99}))


if __name__ == "__main__":
    unittest.main()
