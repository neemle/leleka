import json
import os
import tempfile
import unittest

from minidb.errors import MiniDBError
from minidb.index import HashIndex
from minidb.storage import JsonFileStorage, MemoryStorage


class HashIndexTests(unittest.TestCase):
    def test_add_lookup_remove(self):
        index = HashIndex("city")
        index.add({"id": 2, "city": "Rome"})
        index.add({"id": 1, "city": "Rome"})
        index.add({"id": 3, "city": "Paris"})
        self.assertEqual(index.lookup("Rome"), [1, 2])
        index.remove({"id": 1, "city": "Rome"})
        self.assertEqual(index.lookup("Rome"), [2])
        self.assertEqual(index.lookup("Oslo"), [])
        self.assertEqual(len(index), 2)

    def test_nulls_are_not_indexed(self):
        index = HashIndex("city")
        index.add({"id": 1, "city": None})
        self.assertEqual(index.lookup(None), [])
        self.assertEqual(len(index), 0)

    def test_rebuild(self):
        index = HashIndex("n")
        index.add({"id": 9, "n": 1})
        index.rebuild([{"id": 1, "n": 5}, {"id": 2, "n": 5}])
        self.assertEqual(index.lookup(1), [])
        self.assertEqual(index.lookup(5), [1, 2])


class StorageTests(unittest.TestCase):
    def test_memory_storage_keeps_copies(self):
        storage = MemoryStorage()
        self.assertIsNone(storage.load())
        data = {"tables": {"t": {"rows": [1]}}}
        storage.save(data)
        data["tables"]["t"]["rows"].append(2)
        self.assertEqual(storage.load(), {"tables": {"t": {"rows": [1]}}})

    def test_json_file_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "db.json")
            storage = JsonFileStorage(path)
            self.assertIsNone(storage.load())
            storage.save({"tables": {}, "version": 1})
            self.assertEqual(storage.load(), {"tables": {}, "version": 1})
            self.assertFalse(os.path.exists(path + ".tmp"))

    def test_corrupt_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "db.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            with self.assertRaises(MiniDBError):
                JsonFileStorage(path).load()

    def test_file_is_plain_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "db.json")
            JsonFileStorage(path).save({"a": [1, 2]})
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle), {"a": [1, 2]})


if __name__ == "__main__":
    unittest.main()
