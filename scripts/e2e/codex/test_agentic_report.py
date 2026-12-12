#!/usr/bin/env python3
"""Tests of agentic_report.py and of the acceptance arithmetic of hrms_acceptance.py on synthetic logs (no GPU, no model).

    python3 test_agentic_report.py   (from this directory)
"""
import datetime
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_report as rep  # noqa: E402
import hrms_acceptance as acc  # noqa: E402


def engine(rid, ptok, ctok, otok, rounds, pf, dec):
    return (f"2026-12-12T03:00:00.000Z INFO  engine request rid={rid} ptok={ptok} ctok={ctok} otok={otok} rounds={rounds} "
            f"tok_per_round={otok / rounds:.2f} pf_ms={pf} dec_ms={dec} pf_tps=1 dec_tps=1")


def api(t, finish, prompt, reused, gen):
    return (f"generation done: t_unix_ms={t} finish={finish} prompt_tokens={prompt} reused={reused} generated={gen} "
            f"prompt_ms=10.0 decode_ms=20.0 disconnected=false")


def spec(rounds, tokens, accepted, offered):
    return f"DBG spec-stats arm=x rounds={rounds} tokens={tokens} tok_per_round=2.0 lookup_rounds=0 explored=0 accepted={accepted}/{offered} round_ms=1.00"


class ReportTests(unittest.TestCase):
    def make_run(self):
        run = tempfile.mkdtemp(prefix="agentic-report-test-")
        with open(os.path.join(run, "inference.log"), "w") as f:
            f.write("\n".join([spec(10, 30, 20, 30), engine("a", 1000, 0, 30, 10, 500, 100), spec(20, 60, 40, 60),
                               engine("b", 20000, 15000, 60, 20, 2500, 400), "noise"]) + "\n")
        with open(os.path.join(run, "leleka-api.log"), "w") as f:
            f.write("\n".join([api(1, "stop", 1000, 0, 30), api(2, "length", 20000, 15000, 60), "generation failed: boom"]) + "\n")
        events = [{"type": "item.started", "item": {"id": "i1", "type": "command_execution", "command": "ls"}, "t_unix_ms": 1000},
                  {"type": "item.completed", "item": {"id": "i1", "type": "command_execution", "command": "ls", "exit_code": 1}, "t_unix_ms": 1600},
                  {"type": "turn.completed", "usage": {"input_tokens": 5, "cached_input_tokens": 2, "output_tokens": 3}, "t_unix_ms": 2000}]
        events += [{"type": "item.completed", "item": {"id": f"c{i}", "type": "command_execution", "command": "same", "exit_code": 0}, "t_unix_ms": 2100 + i}
                   for i in range(3)]
        with open(os.path.join(run, "codex-events.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(e) for e in events) + "\n")
        with open(os.path.join(run, "turns.jsonl"), "w") as f:
            f.write(json.dumps({"turn": 1, "start_ms": 0, "end_ms": 10000, "rc": 0, "acceptance": {"milestones_passed": 3}}) + "\n")
        return run

    def test_requests_are_joined_by_order_and_bucketed_by_prompt_size(self):
        r = rep.build(self.make_run())
        s = r["summary"]
        self.assertEqual((s["requests"], s["api_failures"], s["finish_reasons"]), (2, 1, {"stop": 1, "length": 1}))
        self.assertEqual((s["joined"]["api_joined"], s["joined"]["spec_joined"], s["joined"]["unmatched_pairs"]), (True, True, 0))
        self.assertEqual((s["mtp_accepted"], s["mtp_offered"], s["mtp_accept_rate"]), (60, 90, 0.667))
        buckets = {b["bucket"]: b for b in r["buckets"]}
        self.assertEqual(sorted(buckets), ["0-8k", "16-32k"])
        self.assertEqual(buckets["16-32k"]["reuse_pct"], 75.0)
        # 5000 fresh tokens in 2500 ms
        self.assertEqual(buckets["16-32k"]["prefill_tok_s"], 2000.0)
        # 60 output tokens in 400 ms
        self.assertEqual(buckets["16-32k"]["decode_tok_s"], 150.0)
        self.assertEqual(buckets["16-32k"]["accept_rate"], 0.667)

    def test_the_time_split_and_the_codex_summary(self):
        r = rep.build(self.make_run())
        c = r["codex"]
        self.assertEqual((c["commands"], c["nonzero_exits"], c["tool_ms"], c["same_command_loops"], c["longest_same_command_run"]), (4, 1, 600, 1, 3))
        s = r["summary"]
        self.assertEqual((s["wall_ms"], s["engine_prefill_ms"], s["engine_decode_ms"]), (10000, 3000, 500))
        self.assertEqual(s["other_ms"], 10000 - 3000 - 500 - 600)
        self.assertIn("16-32k", rep.text(r))

    def test_engine_failures_are_counted_by_class_and_prompt_size(self):
        run = tempfile.mkdtemp(prefix="agentic-report-fail-")
        with open(os.path.join(run, "inference.log"), "w") as f:
            f.write("\n".join([engine("a", 1000, 0, 30, 10, 500, 100), "leleka-serve request failed: class=NonFinite",
                               engine("b", 40000, 39000, 60, 20, 100, 400)]) + "\n")
        with open(os.path.join(run, "leleka-api.log"), "w") as f:
            f.write("\n".join(["generation start: t_unix_ms=1 prompt_tokens=1000", api(2, "stop", 1000, 0, 30),
                               "generation start: t_unix_ms=3 prompt_tokens=40000",
                               "2026-12-12T03:00:00.000Z INFO  api request rid=x ep=responses stream=true model=m http=200 fin=error q_ms=1 ms=92 restart=false err=other",
                               "generation failed: generation_failed",
                               "generation start: t_unix_ms=5 prompt_tokens=40000", api(6, "stop", 40000, 39000, 60)]) + "\n")
        f = rep.build(run)["failures"]
        self.assertEqual((f["engine_requests_total"], f["engine_failures"], f["by_class"], f["by_prompt_bucket"]), (3, 1, {"NonFinite": 1}, {"32-64k": 1}))
        self.assertEqual((f["joined_with_api"], f["failed_ms"]), (True, 92))

    def test_an_engine_record_without_an_api_answer_does_not_shift_the_join(self):
        run = self.make_run()
        with open(os.path.join(run, "inference.log"), "w") as f:
            f.write("\n".join([engine("a", 1000, 0, 30, 10, 500, 100), engine("x", 7000, 0, 20, 5, 100, 50),
                               engine("b", 20000, 15000, 60, 20, 2500, 400)]) + "\n")
        r = rep.build(run)
        self.assertEqual(r["summary"]["finish_reasons"], {"stop": 1, "?": 1, "length": 1})
        self.assertEqual((r["summary"]["joined"]["api_joined"], r["summary"]["joined"]["unmatched_pairs"]), (True, 1))

    def test_a_count_mismatch_is_not_joined(self):
        run = self.make_run()
        with open(os.path.join(run, "leleka-api.log"), "a") as f:
            f.write(api(3, "stop", 5, 0, 1) + "\n")
        s = rep.build(run)["summary"]
        self.assertFalse(s["joined"]["api_joined"])


class AcceptanceArithmeticTests(unittest.TestCase):
    def test_working_days_and_tax(self):
        self.assertEqual(acc.weekdays(datetime.date(2026, 3, 1), datetime.date(2026, 3, 31), set()), 22)
        self.assertEqual(acc.weekdays(datetime.date(2026, 3, 1), datetime.date(2026, 3, 31), {acc.HOLIDAY}), 21)
        self.assertEqual([acc.tax_of(x) for x in (500, 1000, 2000, 3000, 4000)], [0.0, 0.0, 100.0, 200.0, 400.0])

    def test_payslip_formulas(self):
        a = acc.expected_payslip(4000, datetime.date(2020, 1, 15), 0, 0)
        self.assertEqual((a["working_days"], a["effective_days"], a["gross"], a["tax"], a["net"]), (21, 21, 4000.0, 400.0, 3600.0))
        bob = acc.expected_payslip(2000, datetime.date(2021, 6, 1), 2, 2)
        self.assertEqual(bob["base_pay"], round(2000 * 19 / 21, 2))
        self.assertEqual(bob["overtime_pay"], round(2 * 2000 / 168 * 1.5, 2))
        carol = acc.expected_payslip(3000, datetime.date(2026, 3, 16), 0, 0)
        # 16 to 31 March: 12 weekdays, minus the holiday on the 17th
        self.assertEqual(carol["effective_days"], 11)


if __name__ == "__main__":
    unittest.main()
