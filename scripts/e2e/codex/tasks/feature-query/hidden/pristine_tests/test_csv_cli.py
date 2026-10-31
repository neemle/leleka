import contextlib
import io
import os
import tempfile
import unittest

from minidb import Column, Database
from minidb.cli import main, parse_assignments, parse_column_spec
from minidb.csvio import export_csv, import_csv, read_csv, write_csv
from minidb.errors import SchemaError


def people_table():
    db = Database()
    people = db.create_table("people", [Column("name"), Column("age", "int"), Column("active", "bool")])
    people.insert_many([
        {"name": "Ann", "age": 31, "active": True},
        {"name": "Bob, Jr.", "age": None, "active": False},
    ])
    return people


class CsvTests(unittest.TestCase):
    def test_write_csv_format(self):
        people = people_table()
        buffer = io.StringIO()
        write_csv(people.select(), people.schema.names(), buffer)
        self.assertEqual(buffer.getvalue(), 'id,name,age,active\n1,Ann,31,true\n2,"Bob, Jr.",,false\n')

    def test_round_trip_through_a_file(self):
        people = people_table()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "people.csv")
            self.assertEqual(export_csv(people, path), 2)
            other = Database().create_table("people", [Column("name"), Column("age", "int"), Column("active", "bool")])
            self.assertEqual(import_csv(other, path), 2)
        self.assertEqual(other.select(), people.select())

    def test_import_ignores_id_column_and_checks_header(self):
        schema = people_table().schema
        rows = read_csv(io.StringIO("id,name\n7,Zed\n"), schema)
        self.assertEqual(rows, [{"name": "Zed"}])
        with self.assertRaises(SchemaError):
            read_csv(io.StringIO("nombre\nZed\n"), schema)

    def test_export_with_callable_filter(self):
        people = people_table()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out.csv")
            written = export_csv(people, path, where=lambda row: row["active"], columns=["name"])
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "name\nAnn\n")
        self.assertEqual(written, 1)


class ParsingTests(unittest.TestCase):
    def test_column_specs(self):
        self.assertEqual(parse_column_spec("age:int"), Column("age", "int"))
        self.assertEqual(parse_column_spec("name:str:required"), Column("name", "str", nullable=False))
        with self.assertRaises(SchemaError):
            parse_column_spec("age")
        with self.assertRaises(SchemaError):
            parse_column_spec("age:int:maybe")

    def test_assignments(self):
        schema = people_table().schema
        self.assertEqual(parse_assignments(schema, ["name=Ann", "age=", "active=true"]),
                         {"name": "Ann", "age": None, "active": True})
        with self.assertRaises(SchemaError):
            parse_assignments(schema, ["age"])


class CliTests(unittest.TestCase):
    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.addCleanup(self._folder.cleanup)
        self.db = os.path.join(self._folder.name, "test.json")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["--db", self.db, *args], out=out)
        return code, out.getvalue(), err.getvalue()

    def setup_table(self):
        self.assertEqual(self.run_cli("create", "people", "name:str:required", "age:int", "city:str")[0], 0)
        for assignments in (["name=Ann", "age=31", "city=Berlin"], ["name=Bob", "age=25"], ["name=Cid", "city=Rome"]):
            self.assertEqual(self.run_cli("insert", "people", *assignments)[0], 0)

    def test_insert_prints_ids_and_select_prints_csv(self):
        self.setup_table()
        code, out, _ = self.run_cli("select", "people")
        self.assertEqual(code, 0)
        self.assertEqual(out, "id,name,age,city\n1,Ann,31,Berlin\n2,Bob,25,\n3,Cid,,Rome\n")

    def test_select_options(self):
        self.setup_table()
        _, out, _ = self.run_cli("select", "people", "--columns", "name,age", "--order-by", "age", "--desc", "--limit", "2")
        self.assertEqual(out, "name,age\nAnn,31\nBob,25\n")

    def test_update_and_delete_by_id(self):
        self.setup_table()
        self.assertEqual(self.run_cli("update", "people", "--id", "2", "city=Paris", "age=")[1], "updated 1\n")
        self.assertEqual(self.run_cli("delete", "people", "--id", "1")[1], "deleted 1\n")
        self.assertEqual(self.run_cli("delete", "people", "--id", "77")[1], "deleted 0\n")
        _, out, _ = self.run_cli("select", "people")
        self.assertEqual(out, "id,name,age,city\n2,Bob,,Paris\n3,Cid,,Rome\n")

    def test_data_persists_between_runs(self):
        self.setup_table()
        self.assertTrue(os.path.exists(self.db))
        _, out, _ = self.run_cli("select", "people", "--columns", "id")
        self.assertEqual(out.splitlines(), ["id", "1", "2", "3"])

    def test_errors_exit_with_status_two(self):
        self.setup_table()
        for args in (["select", "nobody"], ["insert", "people", "age=3"], ["insert", "people", "name=X", "age=old"],
                     ["select", "people", "--order-by", "height"]):
            code, out, err = self.run_cli(*args)
            self.assertEqual((code, out), (2, ""), args)
            self.assertTrue(err.startswith("error: "), args)

    def test_import_and_export(self):
        self.setup_table()
        path = os.path.join(self._folder.name, "people.csv")
        self.assertEqual(self.run_cli("export-csv", "people", path), (0, "exported 3\n", ""))
        self.assertEqual(self.run_cli("import-csv", "people", path), (0, "imported 3\n", ""))
        _, out, _ = self.run_cli("select", "people", "--columns", "name")
        self.assertEqual(out.splitlines(), ["name", "Ann", "Bob", "Cid", "Ann", "Bob", "Cid"])


if __name__ == "__main__":
    unittest.main()
