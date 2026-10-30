import unittest

from sched.clock import VirtualClock, format_ts
from sched.sim import Sim, SimConfig


class ClockTests(unittest.TestCase):
    def test_format(self):
        self.assertEqual(format_ts(0.0), "2024-05-14 06:00:00.000")
        self.assertEqual(format_ts(3661.2504), "2024-05-14 07:01:01.250")

    def test_time_does_not_run_backwards(self):
        clock = VirtualClock()
        clock.advance_to(5.0)
        with self.assertRaises(ValueError):
            clock.advance_to(4.0)


class SimTests(unittest.TestCase):
    def test_small_run_completes_every_job(self):
        summary = Sim(SimConfig(jobs=500, seed=3)).run()
        self.assertEqual(summary["submitted"], 500)
        self.assertEqual(summary["lost"], 0)
        self.assertEqual(summary["duplicated"], 0)
        self.assertEqual(summary["completed"] + summary["dead"], 500)

    def test_same_seed_same_result(self):
        a = Sim(SimConfig(jobs=300, seed=5)).run()
        b = Sim(SimConfig(jobs=300, seed=5)).run()
        self.assertEqual(a, b)

    def test_log_lines_are_stamped_and_ordered(self):
        sim = Sim(SimConfig(jobs=100, seed=2, keep_log=True))
        sim.run()
        stamps = [line[:23] for line in sim.log.lines]
        self.assertEqual(stamps, sorted(stamps))
        self.assertIn("accepted job=j-001 ", sim.log.lines[0])


if __name__ == "__main__":
    unittest.main()
