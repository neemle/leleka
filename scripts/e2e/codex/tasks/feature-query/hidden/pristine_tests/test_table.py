import unittest

from minidb import Column, Database, JsonFileStorage, MemoryStorage
from minidb.errors import RowNotFound, SchemaError, TableError


def make_people():
    db = Database()
    people = db.create_table("people", [
        Column("name", "str", nullable=False),
        Column("age", "int"),
        Column("city", "str"),
    ])
    people.insert_many([
        {"name": "Ann", "age": 31, "city": "Berlin"},
        {"name": "Bob", "age": 25, "city": "Paris"},
        {"name": "Cid", "age": None, "city": "Berlin"},
        {"name": "Dee", "age": 40, "city": None},
    ])
    return people


class InsertTests(unittest.TestCase):
    def test_ids_are_sequential_and_never_reused(self):
        people = make_people()
        self.assertEqual(people.insert(name="Eve"), 5)
        people.delete(where=lambda row: row["id"] == 5)
        self.assertEqual(people.insert(name="Fay"), 6)

    def test_missing_values_become_null(self):
        people = make_people()
        row = people.get(people.insert(name="Eve"))
        self.assertEqual(row, {"id": 5, "name": "Eve", "age": None, "city": None})

    def test_invalid_rows_are_rejected(self):
        people = make_people()
        with self.assertRaises(SchemaError):
            people.insert(age=3)
        with self.assertRaises(SchemaError):
            people.insert(name="X", age="old")
        self.assertEqual(len(people), 4)


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.people = make_people()

    def names(self, rows):
        return [row["name"] for row in rows]

    def test_select_all(self):
        self.assertEqual(self.names(self.people.select()), ["Ann", "Bob", "Cid", "Dee"])

    def test_select_with_callable(self):
        rows = self.people.select(where=lambda row: row["city"] == "Berlin")
        self.assertEqual(self.names(rows), ["Ann", "Cid"])

    def test_returned_rows_are_copies(self):
        row = self.people.select()[0]
        row["name"] = "changed"
        self.assertEqual(self.people.get(1)["name"], "Ann")

    def test_order_by_puts_nulls_last_in_both_directions(self):
        self.assertEqual(self.names(self.people.select(order_by="age")), ["Bob", "Ann", "Dee", "Cid"])
        self.assertEqual(self.names(self.people.select(order_by="age", descending=True)), ["Dee", "Ann", "Bob", "Cid"])

    def test_limit_and_columns(self):
        rows = self.people.select(columns=["name", "id"], order_by="name", descending=True, limit=2)
        self.assertEqual(rows, [{"name": "Dee", "id": 4}, {"name": "Cid", "id": 3}])

    def test_unknown_columns_are_rejected(self):
        with self.assertRaises(SchemaError):
            self.people.select(order_by="height")
        with self.assertRaises(SchemaError):
            self.people.select(columns=["height"])

    def test_where_must_be_callable_or_none(self):
        with self.assertRaises(TypeError):
            self.people.select(where=42)

    def test_count(self):
        self.assertEqual(self.people.count(), 4)
        self.assertEqual(self.people.count(where=lambda row: row["age"] is None), 1)

    def test_get_unknown_id(self):
        with self.assertRaises(RowNotFound):
            self.people.get(99)


class UpdateDeleteTests(unittest.TestCase):
    def setUp(self):
        self.people = make_people()

    def test_update_matching_rows(self):
        changed = self.people.update({"city": "Rome"}, where=lambda row: row["city"] == "Berlin")
        self.assertEqual(changed, 2)
        self.assertEqual([r["city"] for r in self.people.select()], ["Rome", "Paris", "Rome", None])

    def test_update_without_where_changes_everything(self):
        self.assertEqual(self.people.update({"age": 1}), 4)

    def test_update_validates_before_changing(self):
        with self.assertRaises(SchemaError):
            self.people.update({"age": "x"})
        with self.assertRaises(SchemaError):
            self.people.update({"id": 9})
        self.assertEqual(self.people.get(1)["age"], 31)

    def test_failed_predicate_changes_nothing(self):
        def boom(row):
            if row["id"] == 3:
                raise ValueError("boom")
            return True

        with self.assertRaises(ValueError):
            self.people.update({"age": 0}, where=boom)
        self.assertEqual(self.people.get(1)["age"], 31)

    def test_delete(self):
        removed = self.people.delete(where=lambda row: row["age"] is None)
        self.assertEqual(removed, 1)
        self.assertEqual(len(self.people), 3)
        self.assertEqual(self.people.delete(), 3)


class IndexTests(unittest.TestCase):
    def test_index_follows_writes(self):
        people = make_people()
        people.create_index("city")
        self.assertEqual([r["name"] for r in people.find("city", "Berlin")], ["Ann", "Cid"])
        people.update({"city": "Berlin"}, where=lambda row: row["name"] == "Bob")
        people.insert(name="Eve", city="Berlin")
        people.delete(where=lambda row: row["name"] == "Ann")
        self.assertEqual([r["name"] for r in people.find("city", "Berlin")], ["Bob", "Cid", "Eve"])
        self.assertEqual(people.find("city", None), [])

    def test_find_without_index_matches_indexed_find(self):
        plain, indexed = make_people(), make_people()
        indexed.create_index("age")
        self.assertEqual(plain.find("age", 25), indexed.find("age", 25))

    def test_duplicate_index(self):
        people = make_people()
        people.create_index("city")
        with self.assertRaises(TableError):
            people.create_index("city")


class DatabaseTests(unittest.TestCase):
    def test_tables(self):
        db = Database()
        db.create_table("a", [Column("x")])
        with self.assertRaises(TableError):
            db.create_table("a", [Column("x")])
        with self.assertRaises(TableError):
            db.table("b")
        db.drop_table("a")
        self.assertEqual(db.table_names(), [])

    def test_save_and_reload_keeps_rows_ids_and_indexes(self):
        storage = MemoryStorage()
        db = Database(storage)
        people = db.create_table("people", [Column("name"), Column("age", "int")])
        people.insert_many([{"name": "Ann", "age": 3}, {"name": "Bob", "age": 4}])
        people.delete(where=lambda row: row["id"] == 2)
        people.create_index("name")
        db.save()
        again = Database(storage).table("people")
        self.assertEqual(again.select(), [{"id": 1, "name": "Ann", "age": 3}])
        self.assertEqual(again.indexed_columns(), ["name"])
        self.assertEqual(again.insert(name="Cy"), 3)


if __name__ == "__main__":
    unittest.main()
