"""Tests of the quality-gate step (STRA-252). Run: python -m unittest discover -s scripts/e2e/evidence -p "test_quality_step.py" -v
Stdlib only, Python >= 3.9. Fixtures are synthetic, written to a temporary directory; no model output or capture is committed."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import quality_step as Q  # noqa: E402

STEP = os.path.join(HERE, "quality_step.py")
VALIDATE = os.path.join(HERE, "validate.py")


def read_text(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def row(position, topk):
    """One logprob row in the engine's tab-separated form (q_lib.parse_row): pos target lp top1 lp(top1) match extra extra id:lp ..."""
    top1, lp1 = topk[0]
    fields = [str(position), str(top1), repr(lp1), str(top1), repr(lp1), "1", "0", "0"] + ["%d:%r" % (t, lp) for t, lp in topk]
    return "\t".join(fields)


def window(position, inputs, topks):
    lines = ["DBG logprobs window position=%d inputs=[%s] argmax_ids=[%s]" % (position, ", ".join(map(str, inputs)), ", ".join(str(t[0][0]) for t in topks))]
    lines += [row(position + i, topk) for i, topk in enumerate(topks)]
    return lines


def topks(shift=0.0, flip=False):
    """Three rows; `shift` moves the top-1 log-probability of row 1, `flip` swaps the argmax of row 2."""
    rows = [[(11, -0.5), (12, -1.5)], [(12, -0.25 - shift), (13, -2.0)], [(13, -0.125), (14, -3.0)]]
    if flip:
        rows[2] = [(14, -0.1), (13, -0.125)]
    return rows


def port_log(shift=0.0, flip=False, rchunks=None, ids=(11, 12, 13), forced=True):
    lines = ["DBG corpus 0 pass=0 begin forced=%s" % ("true" if forced else "false")]
    if forced:
        lines += window(0, [10, 11, 12], topks(shift, flip))
    lines.append("DBG corpus 0 output pass=0 (%d tokens, rounds 1): %s" % (len(ids), " ".join(map(str, ids))))
    for first, count, digest in rchunks or []:
        lines.append("PREFILL-R first=%d rows=%d fnv1a64=%s first_row=0000000000000001 last_row=0000000000000002" % (first, count, digest))
    return "\n".join(lines) + "\n"


def replay_log(deviation):
    """q_tail_gate replay log: pass 0 is the reference arm, pass 1 deviates by `deviation` on the top-1 of every row."""
    lines = []
    for arm, dev in ((0, 0.0), (1, deviation)):
        lines.append("DBG corpus 0 pass=%d begin forced=true" % arm)
        lines += window(1, [2, 3, 4, 5], [[(3, -0.5 - dev), (9, -2.0)], [(4, -0.5), (9, -2.0)], [(5, -0.5 - dev), (9, -2.0)], [(6, -0.5), (9, -2.0)]])
    return "\n".join(lines) + "\n"


QWEN_GOOD = "I will look.\n<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\",\"-la\"]\n</parameter>\n</function>\n</tool_call>\n"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="quality_step_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.record = self.path("rec.json")
        shutil.copy(os.path.join(HERE, "sample_ours.json"), self.record)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def write(self, name, text):
        full = self.path(name)
        with open(full, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        return full

    def step(self, *args):
        proc = subprocess.run([sys.executable, STEP] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=REPO)
        return proc.returncode, proc.stdout, proc.stderr

    def quality(self):
        with open(self.record, encoding="utf-8") as handle:
            return json.load(handle)["quality"]

    def run_step(self, baseline, candidate, *extra):
        return self.step("--baseline", baseline, "--candidate", candidate, "--record", self.record, *extra)

    def validate(self):
        proc = subprocess.run([sys.executable, VALIDATE, self.record], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=REPO)
        return proc.returncode, proc.stdout


class NonLossy(Base):
    def test_identical_pair_exit0_and_record_validates(self):
        a = self.write("a.log", port_log(rchunks=[(0, 2048, "00000000000000aa")]))
        b = self.write("b.log", port_log(rchunks=[(0, 2048, "00000000000000aa")]))
        code, out, err = self.run_step(a, b)
        self.assertEqual(code, 0, out + err)
        q = self.quality()
        self.assertEqual(q["verdict"], "identical")
        self.assertEqual(q["tolerance"], 0)
        self.assertIn("q_pair exit 0", q["basis"])
        self.assertIn("R-chunk", q["basis"])
        self.assertIn("greedy ids", q["basis"])
        self.assertIn("sha256", q["baseline"])
        self.assertNotIn("experimental", q)
        self.assertEqual(q["tool_call_integrity"]["verdict"], "NOT_CHECKED")
        # the rest of the S0.1 record is untouched and the whole record still validates
        self.assertEqual(self.validate()[0], 0, self.validate())

    def test_differing_pair_exit1_not_labelled_nonlossy(self):
        a = self.write("a.log", port_log())
        b = self.write("b.log", port_log(shift=0.3, ids=(11, 12, 14)))
        code, out, err = self.run_step(a, b)
        self.assertEqual(code, 1, out + err)
        q = self.quality()
        self.assertEqual(q["verdict"], "differs")
        self.assertNotIn("experimental", q)
        self.assertEqual(q["tolerance"], "none recorded")
        self.assertIn("greedy ids differ", q["basis"])
        self.assertEqual(self.validate()[0], 0)

    def test_tolerance_without_basis_exits_2_and_writes_nothing(self):
        a = self.write("a.log", port_log())
        b = self.write("b.log", port_log(shift=0.01))
        before = read_text(self.record)
        code, out, err = self.run_step(a, b, "--tolerance", "0.05")
        self.assertEqual(code, 2, out + err)
        self.assertIn("--basis", err)
        self.assertEqual(read_text(self.record), before)
        code, _, _ = self.run_step(a, b, "--tolerance", "0.05", "--basis", "   ")
        self.assertEqual(code, 2)

    def test_within_tolerance_carries_tolerance_and_basis(self):
        a = self.write("a.log", port_log(rchunks=[(0, 2048, "00000000000000aa")]))
        b = self.write("b.log", port_log(shift=0.01, rchunks=[(0, 2048, "00000000000000bb")]))
        code, out, err = self.run_step(a, b, "--tolerance", "0.05", "--basis", "chunk 2048 vs 4096 changes rounding order (spec node prefill-throughput.md)")
        self.assertEqual(code, 0, out + err)
        q = self.quality()
        self.assertEqual(q["verdict"], "within recorded tolerance")
        self.assertEqual(q["tolerance"], 0.05)
        self.assertEqual(q["basis"], "chunk 2048 vs 4096 changes rounding order (spec node prefill-throughput.md)")
        self.assertEqual(self.validate()[0], 0)

    def test_difference_beyond_tolerance_differs(self):
        a = self.write("a.log", port_log())
        b = self.write("b.log", port_log(shift=0.3))
        code, _, _ = self.run_step(a, b, "--tolerance", "0.05", "--basis", "too tight")
        self.assertEqual(code, 1)
        q = self.quality()
        self.assertEqual(q["verdict"], "differs")
        self.assertEqual(q["tolerance"], 0.05)
        self.assertIn("exceeds tolerance", q["basis"])
        self.assertIn("too tight", q["basis"])

    def test_argmax_flip_is_not_covered_by_a_tolerance(self):
        a = self.write("a.log", port_log())
        b = self.write("b.log", port_log(flip=True))
        code, _, _ = self.run_step(a, b, "--tolerance", "5", "--basis", "huge")
        self.assertEqual(code, 1)
        self.assertIn("argmax flips", self.quality()["basis"])

    def test_greedy_id_difference_is_not_covered_by_a_tolerance(self):
        a = self.write("a.log", port_log())
        b = self.write("b.log", port_log(shift=0.01, ids=(11, 12, 99)))
        code, _, _ = self.run_step(a, b, "--tolerance", "0.05", "--basis", "x")
        self.assertEqual(code, 1)
        self.assertIn("output changed", self.quality()["basis"])

    def test_hash_only_logs_identical_and_different(self):
        same = [(0, 2048, "00000000000000aa"), (2048, 2048, "00000000000000ab")]
        other = [(0, 2048, "00000000000000aa"), (2048, 2048, "00000000000000ff")]
        a = self.write("a.log", port_log(forced=False, rchunks=same, ids=(1, 2)))
        b = self.write("b.log", port_log(forced=False, rchunks=same, ids=(1, 2)))
        c = self.write("c.log", port_log(forced=False, rchunks=other, ids=(1, 2)))
        self.assertEqual(self.run_step(a, b)[0], 0)
        self.assertIn("2 chunks", self.quality()["basis"])
        code, _, _ = self.run_step(a, c)
        self.assertEqual(code, 1)
        self.assertIn("chunk 1", self.quality()["basis"])
        # hashes have no measure: a tolerance cannot rescue them
        code, _, _ = self.run_step(a, c, "--tolerance", "1", "--basis", "x")
        self.assertEqual(code, 1)
        self.assertIn("no measure", self.quality()["basis"])

    def test_no_comparable_evidence_exits_2(self):
        a = self.write("a.log", "nothing here\n")
        b = self.write("b.log", "nothing here\n")
        code, _, err = self.run_step(a, b)
        self.assertEqual(code, 2)
        self.assertIn("no comparable evidence", err)

    def test_missing_input_exits_2(self):
        code, _, err = self.run_step(self.path("absent.log"), self.path("absent2.log"))
        self.assertEqual(code, 2)
        self.assertIn("not a file", err)

    def test_fragment_when_record_is_absent(self):
        a = self.write("a.log", port_log())
        b = self.write("b.log", port_log())
        fresh = self.path("fresh.json")
        code, _, err = self.step("--baseline", a, "--candidate", b, "--record", fresh)
        self.assertEqual(code, 0)
        self.assertIn("fragment", err)
        self.assertEqual(json.loads(read_text(fresh))["quality"]["verdict"], "identical")


class Lossy(Base):
    def setUp(self):
        super().setUp()
        self.base_log = self.write("a.log", port_log())
        os.mkdir(self.path("capture"))
        with open(self.path(os.path.join("capture", "req-0.json")), "w", encoding="utf-8") as handle:
            json.dump({"prompt_ids": [1, 2], "generated_ids": [3, 4, 5]}, handle)

    def test_lossy_within_envelope_is_experimental_and_carries_gate_result(self):
        cand = self.write("lossy.log", replay_log(0.01))
        code, out, err = self.run_step(self.base_log, cand, "--lossy")
        self.assertEqual(code, 0, out + err)
        q = self.quality()
        self.assertIs(q["experimental"], True)
        self.assertIn("q_tail_gate.py class gate", q["tolerance"])
        self.assertIn("VERDICT: PASS", q["basis"])
        self.assertIn("q_tail_gate.py exit 0", q["basis"])
        self.assertEqual(self.validate()[0], 0)

    def test_lossy_outside_envelope_exit1_still_experimental(self):
        cand = self.write("lossy.log", replay_log(1.0))
        code, _, _ = self.run_step(self.base_log, cand, "--lossy")
        self.assertEqual(code, 1)
        q = self.quality()
        self.assertEqual(q["verdict"], "differs")
        self.assertIs(q["experimental"], True)
        self.assertIn("VERDICT: FAIL", q["basis"])

    def test_lossy_refuses_tolerance_and_missing_capture(self):
        cand = self.write("lossy.log", replay_log(0.01))
        self.assertEqual(self.run_step(self.base_log, cand, "--lossy", "--tolerance", "1", "--basis", "x")[0], 2)
        shutil.rmtree(self.path("capture"))
        code, _, err = self.run_step(self.base_log, cand, "--lossy")
        self.assertEqual(code, 2)
        self.assertIn("capture", err)


class Integrity(Base):
    def setUp(self):
        super().setUp()
        self.a = self.write("a.log", port_log())
        self.b = self.write("b.log", port_log())

    def test_wellformed_session_with_matching_baseline_passes(self):
        good = self.write("good.txt", QWEN_GOOD)
        code, out, err = self.run_step(self.a, self.b, "--candidate-session", good, "--baseline-session", good)
        self.assertEqual(code, 0, out + err)
        tci = self.quality()["tool_call_integrity"]
        self.assertEqual((tci["verdict"], tci["candidate_tool_calls"], tci["matches_baseline"]), ("PASS", 1, True))
        self.assertEqual(self.validate()[0], 0)

    def test_malformed_tool_call_turns_identical_logs_into_differs(self):
        bad = self.write("bad.txt", "<tool_call>\n<function=shell>\n<parameter=command>\n[\"ls\"]\n</function>\n</tool_call>\n")
        code, _, _ = self.run_step(self.a, self.b, "--candidate-session", bad)
        self.assertEqual(code, 1)
        q = self.quality()
        self.assertEqual(q["verdict"], "differs")
        self.assertEqual(q["tool_call_integrity"]["verdict"], "FAIL")
        self.assertIn("integrity FAIL", q["basis"])

    def test_tool_call_sequence_must_equal_baseline(self):
        good = self.write("good.txt", QWEN_GOOD)
        other = self.write("other.txt", QWEN_GOOD.replace("-la", "-l"))
        code, _, _ = self.run_step(self.a, self.b, "--candidate-session", other, "--baseline-session", good)
        self.assertEqual(code, 1)
        self.assertFalse(self.quality()["tool_call_integrity"]["matches_baseline"])

    def test_responses_json_function_call_arguments_must_be_an_object(self):
        ok = self.write("ok.json", json.dumps({"output": [{"type": "function_call", "name": "shell", "arguments": "{\"command\": [\"ls\"]}"}]}))
        bad = self.write("bad.json", json.dumps({"output": [{"type": "function_call", "name": "shell", "arguments": "{\"command\": "}]}))
        self.assertEqual(self.run_step(self.a, self.b, "--candidate-session", ok)[0], 0)
        self.assertEqual(self.quality()["tool_call_integrity"]["candidate_tool_calls"], 1)
        self.assertEqual(self.run_step(self.a, self.b, "--candidate-session", bad)[0], 1)
        self.assertEqual(self.quality()["tool_call_integrity"]["verdict"], "FAIL")

    def test_validate_requires_tool_call_integrity_in_the_block(self):
        self.assertEqual(self.run_step(self.a, self.b)[0], 0)
        self.assertEqual(self.validate()[0], 0)
        with open(self.record, encoding="utf-8") as handle:
            doc = json.load(handle)
        del doc["quality"]["tool_call_integrity"]
        with open(self.record, "w", encoding="utf-8") as handle:
            json.dump(doc, handle)
        code, out = self.validate()
        self.assertEqual(code, 1)
        self.assertIn("tool_call_integrity", out)


class QwenParser(unittest.TestCase):
    def calls(self, text):
        malformed = []
        return Q.qwen_calls(text, malformed), malformed

    def test_good_block(self):
        calls, bad = self.calls(QWEN_GOOD)
        self.assertEqual(bad, [])
        self.assertEqual(calls, [("shell", (("command", "[\"ls\",\"-la\"]"),))])

    def test_unclosed_nested_and_stray(self):
        self.assertTrue(self.calls("<tool_call>\n<function=a>\n</function>")[1])
        self.assertTrue(self.calls("<tool_call><tool_call><function=a></function></tool_call>")[1])
        self.assertTrue(self.calls("</tool_call>")[1])
        self.assertTrue(self.calls("<tool_call>junk</tool_call>")[1])
        self.assertEqual(self.calls("plain text, no calls")[0], [])


if __name__ == "__main__":
    unittest.main()
