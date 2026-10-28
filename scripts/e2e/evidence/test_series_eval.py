"""Tests of series_eval.py and records_to_series.py (STRA-290, S0.10): statistics, verdict classes, interim looks, SCREENING, refusal,
--blind-sd, --simulate-null and the acceptance commands AC2-AC6 of the leaf.

Run: python -m unittest scripts.e2e.evidence.test_series_eval_golden scripts.e2e.evidence.test_series_eval -v      (from the repository root)
Stdlib only, Python >= 3.9. The golden cases (test_series_eval_golden.py, STRA-310) are NOT edited here. The expected values below are
published t tables, closed forms, or hand arithmetic; none comes from series_eval.py.
"""
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GOLDEN = os.path.join(HERE, "golden")
SERIES_EVAL = os.path.join(HERE, "series_eval.py")
RECORDS_TO_SERIES = os.path.join(HERE, "records_to_series.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


S = _load("series_eval_under_test", SERIES_EVAL)
G = _load("gen_validity_for_series_test", os.path.join(GOLDEN, "gen_validity.py"))
with open(os.path.join(GOLDEN, "validity_cases.json"), "r", encoding="utf-8") as _fh:
    VDOC = json.load(_fh)

BUILD = "test-build-A"
CACHE = "WARM-OS/EMPTY-ENGINE"
THREE = ("ours", "vanilla_default", "vanilla_noskip")


def run(script, *args):
    proc = subprocess.run([sys.executable, script] + [str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, cwd=REPO, timeout=300)
    return proc.returncode, proc.stdout, proc.stderr


def make_series(l_wall, l_ttft=None, l_dec=None, n_reg=None, rows_coincide=False, valid=None, extra=None):
    """A series whose log ratios are exactly the given lists (ours = 1.0 s, vanilla = exp(l) for time metrics, ours = exp(l) for rates)."""
    l_ttft = l_ttft if l_ttft is not None else l_wall
    l_dec = l_dec if l_dec is not None else l_wall
    pairs = []
    for i, (a, b, c) in enumerate(zip(l_wall, l_ttft, l_dec), 1):
        arms = {"ours": {"wall_norm": 100.0, "ttft_sum": 50.0, "decode_tps": 100.0}}
        for row in (("vanilla_default",) if rows_coincide else ("vanilla_default", "vanilla_noskip")):
            arms[row] = {"wall_norm": 100.0 * math.exp(a), "ttft_sum": 50.0 * math.exp(b), "decode_tps": 100.0 / math.exp(c)}
        pairs.append({"pair": i, "valid": True if valid is None else valid[i - 1], "reasons": [], "ours_build_id": BUILD, "cache_state": CACHE,
                      "position": dict((a_, 1 + k) for k, a_ in enumerate(THREE[:2] if rows_coincide else THREE)),
                      "predecessor": {"ours": None, "vanilla_default": "ours", "vanilla_noskip": "vanilla_default"}, "arms": arms})
    doc = {"machine": "server", "ours_build_id": BUILD, "cache_state": CACHE, "schedule_hash": "test-schedule",
           "N": n_reg or len(l_wall), "rows_coincide": rows_coincide, "pairs": pairs}
    if extra:
        doc.update(extra)
    return doc


def noisy(n, mean, sd, seed):
    rng = random.Random(seed)
    return [rng.gauss(mean, sd) for _ in range(n)]


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, doc, name="series.json"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(doc if isinstance(doc, str) else json.dumps(doc))
        return path

    def eval(self, doc, *args):
        rc, out, err = run(SERIES_EVAL, self.write(doc), *args)
        return rc, out, err


class Statistics(unittest.TestCase):
    def test_t_quantile_published_table(self):
        # t(p, df) from the standard table, 4 decimals
        table = [(1, 0.975, 12.7062), (2, 0.975, 4.3027), (3, 0.975, 3.1824), (4, 0.975, 2.7764), (5, 0.975, 2.5706),
                 (10, 0.975, 2.2281), (11, 0.975, 2.2010), (29, 0.975, 2.0452), (30, 0.975, 2.0423), (60, 0.975, 2.0003),
                 (120, 0.975, 1.9799), (10, 0.995, 3.1693), (29, 0.995, 2.7564), (11, 0.99, 2.7181), (29, 0.95, 1.6991)]
        for dof, p, want in table:
            self.assertAlmostEqual(S.t_quantile(p, dof), want, delta=6e-5, msg="t(%s, %s)" % (p, dof))

    def test_t_quantile_closed_forms(self):
        for q in (0.0221 / 2, 0.0158 / 2, 0.025):
            self.assertAlmostEqual(S.t_crit(2 * q, 1), math.tan(math.pi * (0.5 - q)), places=12)
            self.assertAlmostEqual(S.t_crit(2 * q, 2), (1 - 2 * q) / math.sqrt(2 * q * (1 - q)), places=12)

    def test_t_quantile_round_trip_and_monotone(self):
        for dof in (3, 7, 11, 29, 59):
            for alpha in (0.05, 0.0221, 0.0158):
                self.assertAlmostEqual(S.t_upper_tail(S.t_crit(alpha, dof), dof), alpha / 2, places=13)
        self.assertGreater(S.t_crit(0.0221, 11), S.t_crit(0.05, 11))
        self.assertGreater(S.t_crit(0.05, 5), S.t_crit(0.05, 6))
        self.assertAlmostEqual(S.t_crit(0.0221, 11), 2.66219, delta=2e-5)  # value used by the golden basis text (integrated CDF)

    def test_t_quantile_rejects_bad_arguments(self):
        for args in ((0.4, 5), (1.0, 5), (0.975, 0)):
            self.assertRaises(ValueError, S.t_quantile, *args)

    def test_summarize_hand_computed(self):
        s = S.summarize([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["mean_l"], 3.0, places=14)
        self.assertAlmostEqual(s["sd"], math.sqrt(2.5), places=14)
        self.assertAlmostEqual(s["r1"], 0.4, places=14)  # (2 + 0 + 0 + 2) / 10
        self.assertAlmostEqual(s["n_eff"], 5 * 0.6 / 1.4, places=12)
        self.assertEqual(s["dof"], 1)  # floor(2.1428 - 1) = 1
        self.assertAlmostEqual(s["ci_lo"], 3.0 - 12.7062 * math.sqrt(2.5) / math.sqrt(5 * 0.6 / 1.4), delta=2e-4)
        self.assertAlmostEqual(s["mde"], 2.8 * math.sqrt(2.5) / math.sqrt(5), places=12)

    def test_no_correction_when_r_not_positive(self):
        s = S.summarize([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        self.assertLess(s["r1"], 0)
        self.assertEqual(s["n_eff"], 6.0)
        self.assertEqual(s["dof"], 5)

    def test_constant_series_has_zero_spread_and_exact_bounds(self):
        s = S.summarize([math.log(0.99)] * 30)
        self.assertEqual(s["sd"], 0.0)
        self.assertEqual(s["ci_lo"], s["ci_hi"])
        self.assertEqual(s["mean_l"], math.log(0.99))

    def test_short_inputs(self):
        self.assertEqual(S.summarize([]), {"n": 0})
        self.assertEqual(sorted(S.summarize([0.1])), ["mean_l", "n"])

    def test_percent_and_log_ratio_directions(self):
        self.assertAlmostEqual(S.percent(math.log(1.05)), 5.0, places=12)
        self.assertAlmostEqual(S.log_ratio("wall_norm", 90.0, 100.0), math.log(100 / 90.0), places=15)
        self.assertAlmostEqual(S.log_ratio("ttft_sum", 90.0, 100.0), math.log(100 / 90.0), places=15)
        self.assertAlmostEqual(S.log_ratio("decode_tps", 110.0, 100.0), math.log(1.1), places=15)

    def test_classify_strict(self):
        c = lambda lo, hi: S.classify("wall_norm", lo, hi)
        self.assertEqual(c(0.001, 0.02), "PASS")
        self.assertEqual(c(0.0, 0.02), "INCONCLUSIVE")  # a bound exactly on 0 is not > 0 (and 0.02 leaves the 1 percent band)
        self.assertEqual(c(0.0, 0.0), "TIE")
        self.assertEqual(c(-0.005, 0.005), "TIE")
        self.assertEqual(c(-0.02, 0.005), "INCONCLUSIVE")
        self.assertEqual(c(-0.03, -0.001), "SLOWER")
        self.assertEqual(c(-0.02, 0.0), "INCONCLUSIVE")  # upper bound exactly on 0 is not < 0
        self.assertEqual(c(-0.0100, 0.0099), "TIE")  # inside [ln 0.99, ln 1.01]
        self.assertEqual(c(-0.0102, 0.005), "INCONCLUSIVE")

    def test_classify_non_negative(self):
        c = lambda m, lo, hi: S.classify(m, lo, hi)
        ln099 = math.log(0.99)
        for metric in ("ttft_sum", "decode_tps"):
            self.assertEqual(c(metric, ln099 + 1e-6, 0.05), "PASS")
            self.assertEqual(c(metric, ln099, 0.05), "INCONCLUSIVE")
            self.assertEqual(c(metric, -0.001, 0.001), "PASS")  # no TIE class for this rule
            self.assertEqual(c(metric, -0.05, ln099 - 1e-6), "SLOWER")
            self.assertEqual(c(metric, -0.05, ln099), "INCONCLUSIVE")
            self.assertEqual(c(metric, -0.05, 0.0), "INCONCLUSIVE")

    def test_sign_test_exact(self):
        s = S.sign_test([1, 1, 1, 1, 1, -1, 0])
        self.assertEqual((s["n_pos"], s["n_neg"], s["n_zero"]), (5, 1, 1))
        self.assertAlmostEqual(s["p_two_sided"], 2 * (1 + 6) / 64.0, places=14)
        self.assertEqual(S.sign_test([0, 0])["p_two_sided"], 1.0)
        self.assertEqual(S.sign_test([1] * 10)["p_two_sided"], 2.0 / 1024)

    def test_wilcoxon_exact_and_normal(self):
        w = S.wilcoxon([1, 2, 3, 4, 5, -6])  # ranks 1..6, W+ = 15, W- = 6; 14 of 64 subset sums are <= 6
        self.assertEqual(w["method"], "exact")
        self.assertAlmostEqual(w["p_two_sided"], 2 * 14 / 64.0, places=14)
        t = S.wilcoxon([1, 1, 2, 2, 3, -3])
        self.assertEqual(t["method"], "normal_approximation")
        self.assertTrue(0.0 < t["p_two_sided"] <= 1.0)
        self.assertEqual(S.wilcoxon([0.0, 0.0])["n"], 0)

    def test_percentile(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(S.percentile(xs, 0.5), 2.5)
        self.assertEqual(S.percentile(xs, 0.0), 1.0)
        self.assertEqual(S.percentile(xs, 1.0), 4.0)

    def test_look_sizes(self):
        self.assertEqual(S.look_sizes(30), [12, 24])
        self.assertEqual(S.look_sizes(36), [12, 24])
        self.assertEqual(S.look_sizes(60), [24, 48])
        self.assertEqual(S.look_sizes(6), [])

    def test_required_n_raised_never_lowered(self):
        self.assertEqual(S.required_n(0.0202807, 30), 36)  # (2.8 * 0.0202807 / 0.01)^2 = 32.2 -> 36
        self.assertEqual(S.required_n(0.001, 30), 30)
        self.assertEqual(S.required_n(0.0, 30), 30)
        self.assertEqual(S.required_n(0.1, 30) % 6, 0)

    def test_n_to_resolve(self):
        s = S.summarize(noisy(30, 0.004, 0.02, 3))
        n = S.n_to_resolve(s, "wall_norm")
        self.assertIsNotNone(n)
        self.assertEqual(n % 6, 0)
        self.assertGreater(n, 30)
        self.assertIsNone(S.n_to_resolve(S.summarize([-0.01, 0.0, -0.02, 0.01]), "wall_norm"))


class Verdicts(Cli):
    def test_ac2_all_zero_strict_tie_nonneg_pass(self):
        rc, out, err = self.eval(make_series([0.0] * 30))
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        for row in ("vanilla_default", "vanilla_noskip"):
            self.assertEqual(d["metrics"]["wall_norm"][row]["verdict"], "TIE")
            self.assertEqual(d["metrics"]["ttft_sum"][row]["verdict"], "PASS")
            self.assertEqual(d["metrics"]["decode_tps"][row]["verdict"], "PASS")
        self.assertEqual(d["series_verdict"], "NOT_MET")
        self.assertTrue(any("TIE" in r for r in d["reasons"]))

    def test_clear_pass_is_met(self):
        l = noisy(30, 0.05, 0.01, 1)
        rc, out, err = self.eval(make_series(l, noisy(30, 0.04, 0.01, 2), noisy(30, 0.03, 0.01, 3)))
        d = json.loads(out)
        self.assertEqual(d["series_verdict"], "MET")
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_default"]["n"], 30)

    def test_any_margin_counts_and_no_every_pair_condition(self):
        # a 0.3 percent mean gain with tiny noise is a PASS of the strict rule although several pairs are <= 0
        l = [0.003 + (0.0004 if i % 2 else -0.0004) for i in range(30)]
        l[5] = -0.0001
        d = json.loads(self.eval(make_series(l))[1])
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_default"]["verdict"], "PASS")
        self.assertGreaterEqual(d["metrics"]["wall_norm"]["vanilla_default"]["count_le0"], 1)
        self.assertEqual(d["series_verdict"], "MET")

    def test_slower_row_fails_the_series_even_if_the_other_row_passes(self):
        doc = make_series([0.05] * 30)
        for p in doc["pairs"]:
            p["arms"]["vanilla_noskip"]["wall_norm"] = 100.0 * math.exp(-0.05)  # ours slower than the no-skip row
        rc, out, _ = self.eval(doc)
        d = json.loads(out)
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_default"]["verdict"], "PASS")
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_noskip"]["verdict"], "SLOWER")
        self.assertEqual(d["series_verdict"], "FAILED")

    def test_inconclusive_reports_half_width_and_n(self):
        d = json.loads(self.eval(make_series(noisy(30, 0.004, 0.03, 4)))[1])
        cell = d["metrics"]["wall_norm"]["vanilla_default"]
        self.assertEqual(cell["verdict"], "INCONCLUSIVE")
        self.assertGreater(cell["half_width"], 0)
        self.assertIn("n_to_resolve", cell)
        self.assertEqual(d["series_verdict"], "NOT_MET")
        self.assertTrue(any("half-width" in r for r in d["reasons"]))

    def test_extra_valid_pairs_beyond_n_are_not_added(self):
        l = [0.05] * 33
        l[31] = -5.0  # would ruin the verdict if it were counted
        rc, out, _ = self.eval(make_series(l, n_reg=30))
        d = json.loads(out)
        self.assertEqual(d["n_used"], 30)
        self.assertEqual(d["n_outside_schedule"], 3)
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_default"]["n"], 30)
        self.assertEqual(sum(1 for p in d["pairs"] if p["counted"]), 30)

    def test_invalid_pairs_are_listed_with_reasons_and_not_counted(self):
        doc = make_series([0.05] * 33, valid=[True] * 4 + [False] + [True] * 28, n_reg=30)
        doc["pairs"][4]["reasons"] = ["POWER"]
        d = json.loads(self.eval(doc)[1])
        self.assertEqual(d["n_valid"], 32)
        self.assertEqual(d["n_invalid"], 1)
        self.assertAlmostEqual(d["invalid_rate"], 1 / 33.0)
        bad = [p for p in d["pairs"] if not p["valid"]]
        self.assertEqual(bad[0]["reasons"], ["POWER"])
        self.assertFalse(bad[0]["counted"])

    def test_fail_event_stops_the_series_failed(self):
        doc = make_series([0.05] * 30)
        doc["pairs"][9]["event"] = "FAIL"
        d = json.loads(self.eval(doc)[1])
        self.assertEqual(d["series_verdict"], "FAILED")
        self.assertTrue(any("FAIL" in r for r in d["reasons"]))

    def test_direction_of_each_metric(self):
        # ours better on decode, worse on TTFT only
        d = json.loads(self.eval(make_series([0.05] * 30, [-0.05] * 30, [0.05] * 30))[1])
        self.assertEqual(d["metrics"]["ttft_sum"]["vanilla_default"]["verdict"], "SLOWER")
        self.assertEqual(d["metrics"]["decode_tps"]["vanilla_default"]["verdict"], "PASS")
        self.assertLess(d["metrics"]["ttft_sum"]["vanilla_default"]["mean_l"], 0)

    def test_autocorrelation_widens_the_interval(self):
        rng = random.Random(9)
        x, l = 0.0, []
        for _ in range(30):
            x = 0.7 * x + rng.gauss(0, 0.01)
            l.append(0.004 + x)
        s = S.summarize(l)
        self.assertGreater(s["r1"], 0)
        plain = s["t"] and S.t_crit(0.05, 29) * s["sd"] / math.sqrt(30)
        self.assertGreater(s["half_width"], plain)

    def test_percent_fields(self):
        d = json.loads(self.eval(make_series([math.log(1.05)] * 30))[1])
        c = d["metrics"]["wall_norm"]["vanilla_default"]
        self.assertAlmostEqual(c["mean_pct"], 5.0, places=9)
        self.assertAlmostEqual(c["ci_lo_pct"], 5.0, places=9)


class Looks(Cli):
    def slower_then_better(self):
        return [-0.10 + 0.002 * (i % 3) for i in range(12)] + [0.20 + 0.002 * (i % 3) for i in range(18)]

    def test_early_look_slower_ends_the_series_failed(self):
        d = json.loads(self.eval(make_series(self.slower_then_better()))[1])
        self.assertEqual(d["series_verdict"], "FAILED")
        self.assertEqual(d["stopped_at_look"], 1)
        self.assertTrue(d["looks"][0]["slower"])
        self.assertTrue(any("interim look 1" in r for r in d["reasons"]))

    def test_look_never_ends_a_series_as_pass(self):
        rc, out, _ = self.eval(make_series([0.2 + 0.001 * (i % 4) for i in range(12)], n_reg=30), "--look", 1)
        d = json.loads(out)
        self.assertEqual(d["series_verdict"], "SCREENING")
        self.assertEqual(len(d["pairs"]), 12)
        for token in ("PASS", "TIE"):
            self.assertNotIn(token, out)

    def test_look_uses_the_pocock_level_not_the_95_percent_level(self):
        # mean/se between t(0.975, 11) = 2.201 and t(0.98895, 11) = 2.662: SLOWER at 95 percent, not at 0.0221
        l = [-0.0210581571426498 + 0.03 * (1 if i % 2 else -1) * 0.9 for i in range(12)]
        s95 = S.summarize(l, 0.05)
        s022 = S.summarize(l, 0.0221)
        if not (s95["ci_hi"] < 0 <= s022["ci_hi"]):  # tune the offset rather than trust the constant
            m = s95["sd"] / math.sqrt(12)
            l = [x - s022["mean_l"] - 2.4 * m for x in l]
            s95, s022 = S.summarize(l, 0.05), S.summarize(l, 0.0221)
        self.assertLess(s95["ci_hi"], 0)
        self.assertGreaterEqual(s022["ci_hi"], 0)
        d = json.loads(self.eval(make_series(l, n_reg=30), "--look", 1)[1])
        self.assertEqual(d["series_verdict"], "SCREENING")

    def test_look_argument_out_of_range_is_malformed(self):
        for k in (0, 3, -1):
            rc, out, err = self.eval(make_series([0.05] * 30), "--look", k)
            self.assertEqual(rc, 3, err)

    def test_look_not_reached_is_screening(self):
        rc, out, _ = self.eval(make_series([-0.3] * 6, n_reg=30), "--look", 1)
        d = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual(d["series_verdict"], "SCREENING")
        self.assertFalse(d["looks"][0]["reached"])


class Screening(Cli):
    def test_ac4_n29_is_screening_without_pass_token(self):
        l = noisy(29, 0.05, 0.01, 5)
        rc, out, err = self.eval(make_series(l, n_reg=30))
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        self.assertEqual(d["series_verdict"], "SCREENING")
        self.assertEqual(sum(1 for line in out.splitlines() if "PASS" in line), 0)  # `| grep -c PASS` prints 0
        cell = d["metrics"]["wall_norm"]["vanilla_default"]
        self.assertEqual(cell["n"], 29)
        self.assertEqual(cell["verdict"], "SCREENING")
        self.assertIn("ci_lo", cell)
        self.assertIn("mean_l", cell)

    def test_screening_is_not_a_pass_even_when_every_pair_is_better(self):
        out = self.eval(make_series([0.3] * 5, n_reg=30))[1]
        self.assertNotIn("PASS", out)
        self.assertNotIn("MET", json.loads(out)["series_verdict"].replace("NOT_MET", ""))

    def test_empty_series_is_screening(self):
        d = json.loads(self.eval(make_series([], n_reg=30))[1])
        self.assertEqual(d["series_verdict"], "SCREENING")
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_default"]["n"], 0)


class Refusal(Cli):
    def test_ac4_mixed_build_ids_exit_2_names_the_field(self):
        doc = make_series([0.05] * 30)
        doc["pairs"][16]["ours_build_id"] = "test-build-B"
        rc, out, err = self.eval(doc)
        self.assertEqual(rc, 2)
        self.assertIn("ours_build_id", out + err)
        self.assertEqual(json.loads(out)["series_verdict"], "REFUSED")

    def test_ac4_mixed_warm_cold_exit_2_names_the_field(self):
        doc = make_series([0.05] * 30)
        doc["pairs"][16]["cache_state"] = "COLD"
        rc, out, err = self.eval(doc)
        self.assertEqual(rc, 2)
        self.assertIn("cache_state", out + err)

    def test_top_level_disagreeing_with_every_pair_is_mixed(self):
        doc = make_series([0.05] * 30)
        doc["cache_state"] = "COLD"
        self.assertEqual(self.eval(doc)[0], 2)

    def test_mixed_schedule_hash_is_refused(self):
        doc = make_series([0.05] * 30)
        doc["pairs"][3]["schedule_hash"] = "other"
        rc, out, err = self.eval(doc)
        self.assertEqual(rc, 2)
        self.assertIn("schedule_hash", out + err)

    def test_invalid_pairs_of_another_build_are_refused_too(self):
        doc = make_series([0.05] * 30, valid=[True] * 29 + [False])
        doc["pairs"][29]["ours_build_id"] = "test-build-B"
        self.assertEqual(self.eval(doc)[0], 2)

    def test_pair_without_stated_build_is_not_a_mixture(self):
        doc = make_series([0.05] * 30)
        del doc["pairs"][3]["ours_build_id"]
        self.assertEqual(self.eval(doc)[0], 0)


class Malformed(Cli):
    def test_truncated_json_exit_3(self):
        self.assertEqual(self.eval('{"machine": "server", "N": 30, "pairs": [')[0], 3)

    def test_missing_file_exit_3(self):
        self.assertEqual(run(SERIES_EVAL, os.path.join(self.tmp.name, "nope.json"))[0], 3)

    def test_usage_error_exit_3_not_2(self):
        self.assertEqual(run(SERIES_EVAL, "--no-such-flag")[0], 3)

    def test_valid_pair_with_missing_arm_or_bad_number(self):
        doc = make_series([0.05] * 30)
        del doc["pairs"][2]["arms"]["vanilla_noskip"]
        self.assertEqual(self.eval(doc)[0], 3)
        doc = make_series([0.05] * 30)
        doc["pairs"][2]["arms"]["ours"]["wall_norm"] = 0.0
        self.assertEqual(self.eval(doc)[0], 3)
        doc = make_series([0.05] * 30)
        doc["pairs"][2]["arms"]["ours"]["ttft_sum"] = "fast"
        self.assertEqual(self.eval(doc)[0], 3)

    def test_duplicate_pair_numbers_and_bad_header(self):
        doc = make_series([0.05] * 30)
        doc["pairs"][1]["pair"] = 1
        self.assertEqual(self.eval(doc)[0], 3)
        doc = make_series([0.05] * 30)
        doc["machine"] = "desktop"
        self.assertEqual(self.eval(doc)[0], 3)
        doc = make_series([0.05] * 30)
        doc["N"] = 1
        self.assertEqual(self.eval(doc)[0], 3)

    def test_invalid_pair_may_lack_arms(self):
        doc = make_series([0.05] * 31, valid=[True] * 30 + [False], n_reg=30)
        doc["pairs"][30]["arms"] = {}
        self.assertEqual(self.eval(doc)[0], 0)


class Rows(Cli):
    def test_ac5_two_row_blocks_and_one_when_rows_coincide(self):
        d = json.loads(self.eval(make_series([0.05] * 30))[1])
        self.assertEqual(sorted(d["metrics"]["wall_norm"]), ["vanilla_default", "vanilla_noskip"])
        d = json.loads(self.eval(make_series([0.05] * 30, rows_coincide=True))[1])
        for metric in ("wall_norm", "ttft_sum", "decode_tps"):
            self.assertEqual(list(d["metrics"][metric]), ["vanilla_default"])
        self.assertEqual(len(d["metrics"]["wall_norm"]), 1)

    def test_rows_are_evaluated_separately(self):
        doc = make_series([0.05] * 30)
        for p in doc["pairs"]:
            p["arms"]["vanilla_noskip"]["wall_norm"] = 100.0 * math.exp(0.02)
        d = json.loads(self.eval(doc)[1])
        self.assertAlmostEqual(d["metrics"]["wall_norm"]["vanilla_default"]["mean_l"], 0.05, places=12)
        self.assertAlmostEqual(d["metrics"]["wall_norm"]["vanilla_noskip"]["mean_l"], 0.02, places=12)


class BlindSd(Cli):
    def test_ac6_prints_sd_of_first_six_valid_pairs_and_no_mean(self):
        l = noisy(30, 0.05, 0.02, 11)
        doc = make_series(l, valid=[False] + [True] * 29)  # pair 1 is invalid: the first 6 VALID pairs are pairs 2..7
        rc, out, err = self.eval(doc, "--blind-sd")
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        want = statistics.stdev(l[1:7])
        self.assertAlmostEqual(d["sd"]["wall_norm"]["vanilla_default"], want, places=12)
        self.assertEqual(d["pairs_used"], [2, 3, 4, 5, 6, 7])

        def keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield k
                    for sub in keys(v):
                        yield sub
            elif isinstance(o, list):
                for v in o:
                    for sub in keys(v):
                        yield sub
        self.assertEqual([k for k in keys(d) if k.startswith("mean")], [])
        self.assertNotIn("order_tables", d)
        self.assertNotIn("metrics", d)

    def test_blind_sd_recommends_a_larger_n_in_multiples_of_6(self):
        d = json.loads(self.eval(make_series(noisy(30, 0.0, 0.05, 2)), "--blind-sd")[1])
        self.assertGreater(d["N_recommended"], 30)
        self.assertEqual(d["N_recommended"] % 6, 0)
        d = json.loads(self.eval(make_series(noisy(30, 0.0, 0.0005, 2)), "--blind-sd")[1])
        self.assertEqual(d["N_recommended"], 30)

    def test_blind_sd_needs_six_valid_pairs(self):
        self.assertEqual(self.eval(make_series([0.05] * 5, n_reg=30), "--blind-sd")[0], 3)

    def test_blind_sd_still_refuses_a_mixed_series(self):
        doc = make_series([0.05] * 30)
        doc["pairs"][2]["ours_build_id"] = "x"
        self.assertEqual(self.eval(doc, "--blind-sd")[0], 2)


class OrderTables(Cli):
    def test_order_tables_hand_computed(self):
        # ours at positions 1,2,3,1,2,3 with wall values e^0..e^5; predecessors none / vanilla_default / vanilla_noskip alternate
        doc = make_series([0.0] * 6, n_reg=6)
        pos = [1, 2, 3, 1, 2, 3]
        pred = [None, "vanilla_default", "vanilla_noskip", None, "vanilla_default", "vanilla_noskip"]
        for i, p in enumerate(doc["pairs"]):
            p["position"]["ours"] = pos[i]
            p["predecessor"]["ours"] = pred[i]
            for arm in p["arms"]:
                p["arms"][arm]["wall_norm"] = math.exp(i)
        t = json.loads(self.eval(doc)[1])["order_tables"]
        self.assertAlmostEqual(t["by_position"]["wall_norm"]["ours"]["1"], 1.5, places=12)  # mean(0, 3)
        self.assertAlmostEqual(t["by_position"]["wall_norm"]["ours"]["2"], 2.5, places=12)  # mean(1, 4)
        self.assertAlmostEqual(t["by_position"]["wall_norm"]["ours"]["3"], 3.5, places=12)  # mean(2, 5)
        self.assertAlmostEqual(t["by_predecessor"]["wall_norm"]["ours"]["none"], 1.5, places=12)
        self.assertAlmostEqual(t["by_predecessor"]["wall_norm"]["ours"]["vanilla_default"], 2.5, places=12)
        self.assertAlmostEqual(t["by_predecessor"]["wall_norm"]["ours"]["vanilla_noskip"], 3.5, places=12)

    def test_l_tables_present_per_metric_and_row(self):
        d = json.loads(self.eval(make_series([0.05] * 12, n_reg=12))[1])
        t = d["order_tables_l"]
        self.assertAlmostEqual(t["by_position_of_ours"]["wall_norm"]["vanilla_default"]["1"]["mean_l"], 0.05, places=12)
        self.assertEqual(t["by_predecessor_of_ours"]["wall_norm"]["vanilla_noskip"]["none"]["n"], 12)


class Output(Cli):
    def test_out_file_is_written_beside_stdout(self):
        path = os.path.join(self.tmp.name, "verdict.json")
        rc, out, err = self.eval(make_series([0.05] * 30), "--out", path)
        self.assertEqual(rc, 0, err)
        with open(path, "r", encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), json.loads(out))

    def test_pair_order_by_number_not_by_file_order(self):
        l = noisy(30, 0.02, 0.01, 8)
        doc = make_series(l)
        a = json.loads(self.eval(doc)[1])["metrics"]["wall_norm"]["vanilla_default"]
        doc["pairs"].reverse()
        b = json.loads(self.eval(doc)[1])["metrics"]["wall_norm"]["vanilla_default"]
        self.assertEqual(a["r1"], b["r1"])
        self.assertEqual(a["ci_lo"], b["ci_lo"])


class NullSimulation(Cli):
    def test_rate_is_reproducible_and_below_five_percent(self):
        args = ("--simulate-null", "--runs", 3000, "--seed", 1)
        a = json.loads(self.eval(make_series(noisy(30, 0.0, 0.02, 1)), *args)[1])
        b = json.loads(self.eval(make_series(noisy(30, 0.0, 0.02, 1)), *args)[1])
        self.assertEqual(a, b)
        self.assertGreater(a["false_slower_rate"], 0.0)
        self.assertLessEqual(a["false_slower_rate"], 0.05)
        self.assertFalse(a["critical_level_replaced"])
        self.assertEqual(a["look_sizes"], [12, 24])

    def test_ar1_stress_is_used_for_a_positively_correlated_series(self):
        rng = random.Random(4)
        x, l = 0.0, []
        for _ in range(30):
            x = 0.5 * x + rng.gauss(0, 0.01)
            l.append(x)
        d = json.loads(self.eval(make_series(l), "--simulate-null", "--runs", 2000, "--seed", 2)[1])
        self.assertGreaterEqual(d["false_slower_rate"], d["false_slower_rate_iid"])

    def test_too_loose_look_level_is_replaced_by_the_simulated_level(self):
        d = json.loads(self.eval(make_series(noisy(30, 0.0, 0.02, 1)), "--simulate-null", "--runs", 2000, "--seed", 1,
                                 "--look-alpha", 0.3)[1])
        self.assertGreater(d["false_slower_rate"], 0.05)
        self.assertTrue(d["critical_level_replaced"])
        self.assertLess(d["simulated_alpha_look"], 0.3)
        self.assertLessEqual(d["false_slower_rate_at_simulated_level"], 0.05)

    def test_bad_runs(self):
        self.assertEqual(self.eval(make_series([0.0] * 30), "--simulate-null", "--runs", 0)[0], 3)


class RecordsToSeries(unittest.TestCase):
    """records_to_series.py on fixtures built with the golden materialize() of STRA-311 (the validity golden file is not edited)."""

    def build(self, tweak=None, n_pairs=6):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        case_input = {"machine": "server", "schedule": "pairs_n6", "pairs": [{"pair": n, "arms": {}} for n in range(1, n_pairs + 1)]}
        exp = dict((n, {"valid": True, "reasons": [], "event": None, "pair": n}) for n in range(1, n_pairs + 1))
        mat = G.materialize(case_input, VDOC["templates"], VDOC["schedules"], exp)
        records = os.path.join(tmp.name, "records")
        os.makedirs(records)
        for fname, rec in mat["records"].items():
            if tweak:
                tweak(fname, rec)
            with open(os.path.join(records, fname), "w", encoding="utf-8") as fh:
                json.dump(rec, fh)
        sched = os.path.join(tmp.name, "schedule.json")
        with open(sched, "w", encoding="utf-8") as fh:
            json.dump(mat["schedule"], fh)
        ledger = os.path.join(tmp.name, "ledger.jsonl")
        with open(ledger, "w", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(line) + "\n" for line in mat["ledger"]))
        return tmp.name, records, sched, ledger

    def convert(self, records, sched, ledger, *extra):
        return run(RECORDS_TO_SERIES, "--records", records, "--schedule", sched, "--ledger", ledger, "--machine", "server", *extra)

    def test_series_fields_and_aggregates(self):
        def tweak(fname, rec):
            if fname.endswith(".ours.json"):
                k = int(fname.split("-")[1].split(".")[0])
                rec["metrics"]["wall_norm_s"] = 350.0 * (1 - 0.01 * k)
        root, records, sched, ledger = self.build(tweak)
        rc, out, err = self.convert(records, sched, ledger)
        self.assertEqual(rc, 0, err)
        s = json.loads(out)
        self.assertEqual((s["machine"], s["N"], s["rows_coincide"]), ("server", 6, False))
        self.assertEqual(len(s["pairs"]), 6)
        self.assertTrue(all(p["valid"] for p in s["pairs"]), [p["reasons"] for p in s["pairs"]])
        p1 = s["pairs"][0]
        self.assertAlmostEqual(p1["arms"]["ours"]["wall_norm"], 350.0 * 0.99)
        self.assertAlmostEqual(p1["arms"]["ours"]["ttft_sum"], 150.0)  # 20 + 25 + 30 + 35 + 40
        self.assertAlmostEqual(p1["arms"]["ours"]["decode_tps"], 3500 / 50.0)  # total tokens / total (wall_s - ttft_s)
        self.assertEqual(set(p1["arms"]), set(THREE))
        self.assertIn("ours", p1["position"])
        self.assertIn(p1["predecessor"]["ours"], (None, "vanilla_default", "vanilla_noskip"))
        self.assertEqual(len(set(p["ours_build_id"] for p in s["pairs"])), 1)
        self.assertEqual(s["cache_state"], CACHE)
        self.assertEqual(len(s["schedule_hash"]), 64)
        # and the evaluator reads it: 6 valid pairs of N = 6, no looks, a final verdict
        path = os.path.join(root, "series.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(out)
        rc, out2, err2 = run(SERIES_EVAL, path)
        self.assertEqual(rc, 0, err2)
        d = json.loads(out2)
        self.assertEqual(d["metrics"]["wall_norm"]["vanilla_default"]["n"], 6)
        self.assertGreater(d["metrics"]["wall_norm"]["vanilla_default"]["mean_l"], 0)  # vanilla = 350 s, ours 346.5 .. 329 s
        self.assertEqual(d["metrics"]["ttft_sum"]["vanilla_default"]["mean_l"], 0.0)

    def test_validity_comes_from_validity_py(self):
        def tweak(fname, rec):
            if fname.startswith("pair-0003.vanilla_default"):
                rec["configuration"]["context_tokens"] = 131072  # WORKLOAD
        root, records, sched, ledger = self.build(tweak)
        s = json.loads(self.convert(records, sched, ledger)[1])
        p3 = [p for p in s["pairs"] if p["pair"] == 3][0]
        self.assertFalse(p3["valid"])
        self.assertIn("WORKLOAD", p3["reasons"])
        self.assertAlmostEqual(s["invalid_rate"], 1 / 6.0)

    def test_n_override_and_rows_coincide_flag(self):
        root, records, sched, ledger = self.build()
        s = json.loads(self.convert(records, sched, ledger, "--n", "12", "--rows-coincide")[1])
        self.assertEqual(s["N"], 12)
        self.assertTrue(s["rows_coincide"])

    def test_mixed_cache_state_inside_a_pair_is_carried_to_the_evaluator_as_a_mixture(self):
        def tweak(fname, rec):
            if fname.startswith("pair-0002.vanilla_noskip"):
                rec["cache"]["state"] = "COLD"
        root, records, sched, ledger = self.build(tweak)
        out = self.convert(records, sched, ledger)[1]
        path = os.path.join(root, "series.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(out)
        rc, o, e = run(SERIES_EVAL, path)
        self.assertEqual(rc, 2)
        self.assertIn("cache_state", o + e)

    def test_manifest_refusal_exit_2_and_malformed_exit_3(self):
        root, records, sched, ledger = self.build()
        os.remove(os.path.join(records, "pair-0004.ours.json"))
        rc, out, err = self.convert(records, sched, ledger)
        self.assertEqual(rc, 2)
        self.assertIn("pair-0004.ours", out + err)
        self.assertEqual(run(RECORDS_TO_SERIES, "--records", os.path.join(root, "nope"), "--schedule", sched, "--ledger", ledger,
                             "--machine", "server")[0], 3)
        self.assertEqual(run(RECORDS_TO_SERIES, "--machine", "server")[0], 3)

    def test_build_id_string_and_record_metrics_edge_cases(self):
        sys.path.insert(0, HERE)
        try:
            import records_to_series as R
        finally:
            sys.path.pop(0)
        self.assertIsNone(R.build_id_string({}))
        b = {"commit": "c" * 40, "target_triple": "x86_64-unknown-linux-gnu", "cargo_features": ["b", "a"], "profile_value_sha256": "f" * 64}
        self.assertEqual(R.build_id_string({"ours_build_id_frozen": b}), "%s|x86_64-unknown-linux-gnu|a+b|%s" % ("c" * 40, "f" * 16))
        with self.assertRaises(R.Malformed):
            R.record_metrics({"metrics": {"turns": []}}, "r")
        with self.assertRaises(R.Malformed):
            R.record_metrics({"metrics": {"turns": [{"ttft_s": 5.0, "wall_s": 5.0, "output_tokens": 10}], "wall_norm_s": 5.0}}, "r")


if __name__ == "__main__":
    unittest.main()
