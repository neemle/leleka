import unittest

from sched.model import DONE, LEASED, Job
from sched.queue import JobQueue
from sched.store import JobStore


def make_job(job_id, kind="email"):
    return Job(job_id, kind, {}, "k-" + job_id, "c001", 0.0)


class StoreTests(unittest.TestCase):
    def test_put_get_delete(self):
        store = JobStore()
        store.put(make_job("j-001"))
        self.assertIn("j-001", store)
        self.assertEqual(store.get("j-001").kind, "email")
        self.assertEqual(len(store), 1)
        self.assertIsNotNone(store.delete("j-001"))
        self.assertIsNone(store.get("j-001"))
        self.assertIsNone(store.delete("j-001"))

    def test_count_by_status(self):
        store = JobStore()
        a, b = make_job("j-001"), make_job("j-002")
        b.status = LEASED
        store.put(a)
        store.put(b)
        self.assertEqual(store.count(LEASED), 1)
        self.assertEqual(store.count(DONE), 0)


class QueueTests(unittest.TestCase):
    def test_fifo_within_a_kind(self):
        q = JobQueue()
        for i in range(3):
            q.push("j-00%d" % i, "email")
        self.assertEqual([q.pop(("email",)) for _ in range(3)], ["j-000", "j-001", "j-002"])
        self.assertIsNone(q.pop(("email",)))

    def test_oldest_across_served_kinds(self):
        q = JobQueue()
        q.push("j-001", "thumbnail")
        q.push("j-002", "email")
        q.push("j-003", "export")
        self.assertEqual(q.pop(("email", "thumbnail")), "j-001")
        self.assertEqual(q.pop(("email", "thumbnail")), "j-002")
        self.assertIsNone(q.pop(("email", "thumbnail")))
        self.assertEqual(q.pop(("export",)), "j-003")

    def test_depth(self):
        q = JobQueue()
        q.push("j-001", "email")
        q.push("j-002", "export")
        self.assertEqual((len(q), q.depth("email"), q.depth("export"), q.depth("invoice")), (2, 1, 1, 0))


if __name__ == "__main__":
    unittest.main()
