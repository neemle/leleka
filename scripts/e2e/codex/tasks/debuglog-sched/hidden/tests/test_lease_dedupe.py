import unittest

from sched.dedupe import Deduper
from sched.lease import LeaseTable
from sched.retry import RetryPolicy


class LeaseTests(unittest.TestCase):
    def test_grant_and_expiry(self):
        leases = LeaseTable(ttl=120)
        leases.grant("j-001", "w1", now=10.0)
        self.assertEqual(leases.holder("j-001"), "w1")
        self.assertEqual(leases.expired(129.9), [])
        self.assertEqual([l.job_id for l in leases.expired(130.0)], ["j-001"])

    def test_renew_pushes_expiry(self):
        leases = LeaseTable(ttl=120)
        leases.grant("j-001", "w1", now=0.0)
        self.assertTrue(leases.renew("j-001", now=100.0))
        self.assertEqual(leases.expired(200.0), [])
        self.assertEqual(len(leases.expired(220.0)), 1)

    def test_renew_unknown_and_release(self):
        leases = LeaseTable(ttl=60)
        self.assertFalse(leases.renew("j-404", now=0.0))
        leases.grant("j-001", "w1", now=0.0)
        self.assertIsNotNone(leases.release("j-001"))
        self.assertEqual(len(leases), 0)


class DedupeTests(unittest.TestCase):
    def test_hit_within_window(self):
        d = Deduper(window=900)
        d.remember("k1", "j-001", now=0.0)
        self.assertEqual(d.lookup("k1", now=899.0), "j-001")
        self.assertIsNone(d.lookup("k1", now=901.0))
        self.assertIsNone(d.lookup("k2", now=1.0))

    def test_prune(self):
        d = Deduper(window=100)
        d.remember("k1", "j-001", now=0.0)
        d.remember("k2", "j-002", now=90.0)
        self.assertEqual(d.prune(now=150.0), 1)
        self.assertEqual(len(d), 1)


class RetryTests(unittest.TestCase):
    def test_backoff_is_capped(self):
        p = RetryPolicy(max_attempts=5, base=2.0, factor=2.0, cap=10.0)
        self.assertEqual([p.delay(a) for a in (1, 2, 3, 4)], [2.0, 4.0, 8.0, 10.0])

    def test_exhausted(self):
        p = RetryPolicy(max_attempts=3)
        self.assertFalse(p.exhausted(2))
        self.assertTrue(p.exhausted(3))


if __name__ == "__main__":
    unittest.main()
