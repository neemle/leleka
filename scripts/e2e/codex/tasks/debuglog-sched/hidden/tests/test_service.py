import unittest

from helpers import make_scheduler, submit
from sched.model import LEASED, RETRY_WAIT


class ServiceTests(unittest.TestCase):
    def test_submit_claim_ack(self):
        s = make_scheduler()
        jid = submit(s, 1)
        job = s.claim("w1", ("email",))
        self.assertEqual(job.id, jid)
        self.assertEqual((job.status, job.worker, job.attempts), (LEASED, "w1", 1))
        self.assertTrue(s.ack(jid, "w1"))
        self.assertNotIn(jid, s.store)

    def test_claim_respects_kinds(self):
        s = make_scheduler()
        submit(s, 1, kind="export")
        self.assertIsNone(s.claim("w1", ("email", "thumbnail")))
        self.assertIsNotNone(s.claim("w3", ("export",)))

    def test_duplicate_key_is_not_enqueued_twice(self):
        s = make_scheduler()
        a = s.submit("email", {"n": 1}, "same-key", "c001")
        b = s.submit("email", {"n": 1}, "same-key", "c001")
        self.assertEqual(a, b)
        self.assertEqual(len(s.queue), 1)
        self.assertEqual(s.metrics.get("dedupe_hits"), 1)

    def test_ack_of_unknown_job_is_reported(self):
        s = make_scheduler()
        self.assertFalse(s.ack("j-404", "w1"))
        self.assertTrue(any("ack for unknown job j-404" in line for line in s.log.lines))

    def test_heartbeat_keeps_the_lease_alive(self):
        s = make_scheduler(lease_ttl=100)
        jid = submit(s, 1)
        s.claim("w1", ("email",))
        s.clock.advance_to(80.0)
        self.assertTrue(s.heartbeat(jid, "w1"))
        s.clock.advance_to(150.0)
        s.reap()
        self.assertEqual(s.store.get(jid).status, LEASED)

    def test_expired_lease_requeues_the_job(self):
        s = make_scheduler(lease_ttl=100)
        jid = submit(s, 1)
        s.claim("w1", ("email",))
        s.clock.advance_to(101.0)
        s.reap()
        again = s.claim("w2", ("email",))
        self.assertEqual((again.id, again.attempts), (jid, 2))

    def test_failure_schedules_a_retry(self):
        s = make_scheduler()
        jid = submit(s, 1)
        s.claim("w1", ("email",))
        self.assertTrue(s.fail(jid, "w1", "boom"))
        self.assertEqual(s.store.get(jid).status, RETRY_WAIT)
        self.assertEqual(len(s.pending), 1)
        when, fn = s.pending[0]
        self.assertEqual(when, 2.0)
        fn()
        self.assertEqual(s.claim("w1", ("email",)).attempts, 2)

    def test_job_dies_after_max_attempts(self):
        s = make_scheduler()
        jid = submit(s, 1)
        for _ in range(3):
            s.claim("w1", ("email",))
            s.fail(jid, "w1", "boom")
            if s.pending:
                s.pending.pop()[1]()
        self.assertNotIn(jid, s.store)
        self.assertEqual(s.metrics.get("dead"), 1)
        self.assertTrue(any("dead after 3 attempts" in line for line in s.log.lines))

    def test_completion_callback(self):
        done = []
        s = make_scheduler(on_complete=done.append)
        jid = submit(s, 7)
        s.claim("w1", ("email",))
        s.ack(jid, "w1")
        self.assertEqual([j.payload["n"] for j in done], [7])

    def test_metrics_flush_reconciles_the_depth_gauge(self):
        s = make_scheduler()
        submit(s, 1)
        submit(s, 2)
        s.flush_metrics()
        self.assertEqual(s.metrics.depth, 2)
        self.assertTrue(s.log.lines[-1].endswith("dedupe_hits=0"))


if __name__ == "__main__":
    unittest.main()
