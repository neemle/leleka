import unittest

from helpers import make_scheduler, submit
from sched.ids import IdGenerator


class IdReuseRegression(unittest.TestCase):
    def test_ids_do_not_repeat_over_many_jobs(self):
        gen = IdGenerator()
        seen = set()
        for _ in range(10000):
            job_id = gen.next_id()
            self.assertNotIn(job_id, seen)
            seen.add(job_id)

    def test_running_job_survives_the_id_space_being_cycled(self):
        s = make_scheduler(lease_ttl=10 ** 9)
        slow = submit(s, 0, kind="export")
        job = s.claim("w4", ("export",))
        self.assertEqual(job.id, slow)
        for n in range(1, 5000):
            job_id = submit(s, n)
            self.assertNotEqual(job_id, slow, "job %d got the id of the running export" % n)
            s.claim("w1", ("email",))
            s.ack(job_id, "w1")
        self.assertTrue(s.heartbeat(slow, "w4"))
        self.assertTrue(s.ack(slow, "w4"))


if __name__ == "__main__":
    unittest.main()
