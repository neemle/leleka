#!/usr/bin/env python3
"""Tests for agentic_compare.py on small synthetic reports."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_compare  # noqa: E402


def report(decode, milestones_by_turn, failures=None):
    turns = []
    for index, milestones in enumerate(milestones_by_turn):
        turns.append({
            "turn": index + 1, "start_ms": 1000 + index * 100000, "end_ms": 1000 + index * 100000 + 90000,
            "acceptance": {"checks_passed": milestones * 8, "milestones_passed": milestones},
        })
    return {
        "summary": {
            "requests": 10, "prompt_tokens": 1000, "reused_tokens": 900, "output_tokens": 500,
            "max_prompt_tokens": 100, "turns": len(turns), "tok_per_round": 3.0, "mtp_accept_rate": 0.7,
            "mtp_accepted": 70, "mtp_offered": 100, "engine_decode_ms": 1000, "engine_prefill_ms": 500,
            "tool_ms": 10, "other_ms": 20, "wall_ms": 2000, "api_failures": 0, "api_failure_causes": [],
        },
        "failures": failures or {"engine_requests_total": 10, "engine_failures": 0, "by_class": {}, "failed_ms": 0},
        "buckets": [{"bucket": "8-16k", "requests": 10, "decode_tok_s": decode, "prefill_tok_s": 3000.0,
                     "reuse_pct": 90.0, "tok_per_round": 3.0, "accept_rate": 0.7}],
        "codex": {"commands": 5, "nonzero_exits": 1, "error_events": [], "same_command_loops": 0},
        "turns": turns,
    }


class CompareTest(unittest.TestCase):
    def test_speedup_is_the_ratio_of_decode_rates_per_bucket(self):
        rows = agentic_compare.bucket_rows(report(300.0, [1]), report(150.0, [1]))
        self.assertEqual(rows[0]["speedup"], 2.0)

    def test_a_bucket_missing_in_one_arm_has_no_speedup(self):
        other = report(150.0, [1])
        other["buckets"] = []
        rows = agentic_compare.bucket_rows(report(300.0, [1]), other)
        self.assertIsNone(rows[0]["speedup"])
        self.assertEqual(rows[0]["requests_b"], 0)

    def test_milestones_at_equal_wall_time_only_count_turns_ended_by_then(self):
        arm = report(300.0, [2, 5, 7])
        self.assertEqual(agentic_compare.milestones_at(arm, 95000), (2, 16))
        self.assertEqual(agentic_compare.milestones_at(arm, 195000), (5, 40))
        self.assertEqual(agentic_compare.milestones_at(arm, 10 ** 9), (7, 56))

    def test_failure_line_names_classes_and_failed_time(self):
        failures = {"engine_requests_total": 20, "engine_failures": 5, "by_class": {"NonFinite": 5},
                    "failed_ms": 12000}
        text = agentic_compare.failure_line(report(300.0, [1], failures))
        self.assertIn("5 of 20", text)
        self.assertIn("NonFinite 5", text)
        self.assertIn("12 s", text)

    def test_render_has_every_section(self):
        text = agentic_compare.render(report(300.0, [1, 3]), report(150.0, [1, 2]), "A", "B")
        for title in ("== Totals", "== By prompt size", "== Failures by class", "== Wall time split",
                      "== Tool-call and API failures", "== Milestones at equal wall time"):
            self.assertIn(title, text)


if __name__ == "__main__":
    unittest.main()
