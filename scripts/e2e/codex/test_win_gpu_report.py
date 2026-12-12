#!/usr/bin/env python3
"""Tests for win_gpu_report.py on synthetic samples and engine lines."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import win_gpu_report as report  # noqa: E402


def sample(second, limit, temp=60):
    return {"t": report.parse_time("2026-12-12T10:00:%02dZ" % second), "limit": limit, "temp": temp, "vram": 15000, "sm": 1200,
            "power": limit - 5}


LINES = [
    "2026-12-12T10:00:10.000Z INFO  engine request rid=a ptok=1000 ctok=0 otok=100 rounds=20 tok_per_round=5 pf_ms=2000 dec_ms=4000",
    "2026-12-12T10:00:40.000Z INFO  engine request rid=b ptok=40000 ctok=39000 otok=50 rounds=10 tok_per_round=5 pf_ms=1000 dec_ms=2000",
    "leleka-serve expert tier: 320 layer groups, entries vram 900 (90.0%) pcie 100 (10.0%) cpu 0 (0.0%), 2 adaptations, 40 swaps",
]


class WinReportTest(unittest.TestCase):
    def test_a_request_is_capped_when_a_sample_inside_it_is_capped(self):
        samples = [sample(5, 30), sample(20, 139), sample(39, 139)]
        requests = report.mark_capped(report.read_requests(LINES), samples, 100)
        self.assertEqual([r["capped"] for r in requests], [True, False])

    def test_cap_episodes_join_consecutive_capped_samples(self):
        samples = [sample(0, 139), sample(5, 30, 80), sample(10, 40, 85), sample(15, 139), sample(20, 30)]
        episodes = report.cap_episodes(samples, 100)
        self.assertEqual(len(episodes), 2)
        self.assertEqual((episodes[0]["min_limit"], episodes[0]["max_temp"]), (30, 85))
        self.assertEqual(episodes[0]["end"] - episodes[0]["start"], 10)

    def test_rates_are_split_by_bucket_and_cap(self):
        requests = report.mark_capped(report.read_requests(LINES), [sample(5, 30)], 100)
        table = report.rates(requests)
        self.assertEqual(table[("0-8k", True)]["dec_tok"], 100)
        self.assertEqual(table[("32-64k", False)]["pf_tok"], 1000)

    def test_tier_totals_are_those_of_the_last_line(self):
        later = LINES + ["leleka-serve expert tier: 640 layer groups, entries vram 1700 (85.0%) pcie 300 (15.0%) cpu 0 (0.0%), "
                         "5 adaptations, 90 swaps"]
        self.assertEqual(report.tier_totals(later), {"groups": 640, "vram": 1700, "pcie": 300, "cpu": 0, "adaptations": 5, "swaps": 90})

    def test_tier_totals_and_render(self):
        self.assertEqual(report.tier_totals(LINES)["pcie"], 100)
        samples = [sample(0, 139), sample(5, 30)]
        text = report.render(samples, report.mark_capped(report.read_requests(LINES), samples, 100), LINES, 100)
        self.assertIn("VRAM hit 90.0%", text)
        self.assertIn("Cap episodes: 1", text)


if __name__ == "__main__":
    unittest.main()
