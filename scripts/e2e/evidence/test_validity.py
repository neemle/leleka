"""Tests of validity.py (STRA-312, S0.1c): the acceptance commands AC2-AC7 and AC9 of the leaf on multi-pair fixtures, boundary and
precedence cases, and the in-process functions the runner (STRA-257) and the evaluator (STRA-290) import.

Run: python -m unittest scripts.e2e.evidence.test_validity_golden scripts.e2e.evidence.test_validity -v     (from the repository root)
Stdlib only, Python >= 3.9. The golden cases (test_validity_golden.py) are NOT edited here; their fixture builder
golden/gen_validity.py:materialize() is reused so both test files read identical fixture formats.
"""
import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GOLDEN = os.path.join(HERE, "golden")
VALIDITY = os.path.join(HERE, "validity.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


V = _load("validity_under_test", VALIDITY)
G = _load("gen_validity_for_test", os.path.join(GOLDEN, "gen_validity.py"))
with open(os.path.join(GOLDEN, "validity_cases.json"), "r", encoding="utf-8") as _fh:
    DOC = json.load(_fh)

ARMS = ["ours", "vanilla_default", "vanilla_noskip"]


def pw(mn, mx, mean, lim=150.0):
    return {"set": G.power_set(mn, mx, mean, lim)}


def clean(valid=True, reasons=(), event=None):
    return {"valid": valid, "reasons": list(reasons), "event": event}


def run_cli(*args):
    proc = subprocess.run([sys.executable, VALIDITY] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, cwd=REPO, timeout=120)
    return proc.returncode, proc.stdout, proc.stderr


class Fixture(object):
    """Files for one `pairs` run, built with the golden materialize(). expected: pair number -> clean(...) (types countable)."""

    def __init__(self, test, machine, pairs, expected=None, schedule="pairs_n6", ledger_extra=None, drop_ledger=None):
        self.machine = machine
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        case_input = {"machine": machine, "schedule": schedule, "pairs": pairs}
        if ledger_extra:
            case_input["ledger_extra"] = ledger_extra
        if drop_ledger:
            case_input["drop_ledger"] = drop_ledger
        exp = dict((n, dict(clean(), pair=n, **dict((k, v) for k, v in e.items()))) for n, e in (expected or {}).items())
        mat = G.materialize(case_input, DOC["templates"], DOC["schedules"], exp)
        self.records = os.path.join(self.tmp.name, "records")
        os.makedirs(self.records)
        for fname, rec in mat["records"].items():
            self.write(os.path.join(self.records, fname), rec)
        self.schedule = os.path.join(self.tmp.name, "schedule.json")
        self.write(self.schedule, mat["schedule"])
        self.ledger = os.path.join(self.tmp.name, "ledger.jsonl")
        self.write(self.ledger, "".join(json.dumps(line) + "\n" for line in mat["ledger"]))

    @staticmethod
    def write(path, obj):
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(obj if isinstance(obj, str) else json.dumps(obj, indent=2))

    def run(self):
        rc, out, err = run_cli("pairs", "--records", self.records, "--schedule", self.schedule, "--ledger", self.ledger,
                               "--machine", self.machine)
        return rc, out, err


def by_pair(out):
    return dict((p["pair"], p) for p in json.loads(out)["pairs"])


class AcceptanceCommands(unittest.TestCase):
    def test_ac2_clean_laptop_run_valid_and_51w_run_invalid(self):
        fx = Fixture(self, "laptop", [
            {"pair": 1, "arms": dict((a, pw(110.0, 126.6, 118.3)) for a in ARMS)},
            {"pair": 2, "arms": {"ours": pw(51.0, 51.0, 51.0)}},
        ], expected={1: clean(), 2: clean(False, ["POWER"])})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        got = by_pair(out)
        self.assertTrue(got[1]["valid"])
        self.assertEqual(got[1]["reasons"], [])
        self.assertFalse(got[2]["valid"])
        self.assertEqual(got[2]["reasons"], ["POWER"])
        self.assertAlmostEqual(json.loads(out)["invalid_rate"], 0.5)

    def test_ac3_orphan_run_id_exit_2_and_named(self):
        fx = Fixture(self, "server", [{"pair": 1, "arms": {}}], ledger_extra=[
            {"pair": 2, "arm": "vanilla_noskip", "state": "QUEUED"}, {"pair": 2, "arm": "vanilla_noskip", "state": "DONE"}])
        rc, out, err = fx.run()
        self.assertEqual(rc, 2)
        self.assertIn("pair-0002.vanilla_noskip", out + err)

    def test_ac4_typed_countable_true_derived_false(self):
        fx = Fixture(self, "laptop", [
            {"pair": 1, "arms": {}},
            {"pair": 2, "arms": {"vanilla_noskip": {"set": G.power_set(99.0, 112.0, 105.0, 150.0), "countable": True}}},
        ], expected={1: clean(), 2: clean(False, ["POWER"])})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        got = by_pair(out)
        self.assertTrue(got[1]["valid"])
        self.assertIn("COUNTABLE_MISMATCH", got[2]["reasons"])
        self.assertFalse(got[2]["valid"])

    def test_ac5_schedule_check_n30_n29_and_missing_permutation(self):
        want = {"n30_balanced": True, "n29": False, "n30_group_missing_permutation": False}
        for key, balanced in want.items():
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "s.json")
                Fixture.write(path, DOC["schedules"][key])
                rc, out, err = run_cli("schedule", "--check", path)
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            self.assertIs(res["balanced"], balanced, key)
            self.assertRegex(res["hash"], r"^[0-9a-f]{64}$")

    def test_ac6_session_start_attestation_absent(self):
        absent = {"present": False, "identifier": None, "time_utc": None}
        fx = Fixture(self, "laptop", [
            {"pair": 1, "arms": {}},
            {"pair": 2, "arms": {"ours": {"set": {"hardware.owner_attestation": absent}}}},
        ], expected={1: clean(), 2: clean(False, ["ATTESTATION_MISSING"], "OWNER")})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        got = by_pair(out)
        self.assertTrue(got[1]["valid"])
        self.assertFalse(got[2]["valid"])
        self.assertEqual(got[2]["reasons"], ["ATTESTATION_MISSING"])
        self.assertEqual(got[2]["event"], "OWNER")

    def test_ac6_server_pair_needs_no_attestation(self):
        # BA decision after Train A QA (comment 9dcb717a): E2(2) is laptop-only; a missing attestation on a server pair is no reason,
        # a present one is ignored (it neither voids nor validates).
        absent = {"present": False, "identifier": None, "time_utc": None}
        every_arm = dict((a, {"set": {"hardware.owner_attestation": absent}}) for a in ARMS)
        fx = Fixture(self, "server", [
            {"pair": 1, "arms": {}},
            {"pair": 2, "arms": {"ours": {"set": {"hardware.owner_attestation": absent}}}},
            {"pair": 3, "arms": every_arm},
        ], expected={1: clean(), 2: clean(), 3: clean()})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        got = by_pair(out)
        for n in (1, 2, 3):
            self.assertEqual(got[n], {"pair": n, "valid": True, "reasons": [], "event": None}, n)

    def test_ac6_server_pair_other_findings_still_apply_without_attestation(self):
        absent = {"present": False, "identifier": None, "time_utc": None}
        spec = pw(574.0, 575.0, 574.5, 600.0)
        spec["set"]["hardware.owner_attestation"] = absent
        arms = {"ours": spec}
        fx = Fixture(self, "server", [{"pair": 1, "arms": arms}], expected={1: clean(False, ["POWER"])})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        p = by_pair(out)[1]
        self.assertEqual(p["reasons"], ["POWER"])
        self.assertIsNone(p["event"])

    def test_ac7_foreign_load_6_percent_flagged_4_percent_not(self):
        def fl(pct):
            return {"vanilla_default": {"set": {"hardware.foreign_load.samples":
                                                [{"process_name": "x", "cpu_percent_of_core": pct, "duration_s": 3.0}]}}}
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": fl(6.0)}, {"pair": 2, "arms": fl(4.0)}],
                     expected={1: clean(False, ["FOREIGN_LOAD"]), 2: clean()})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        got = by_pair(out)
        self.assertFalse(got[1]["valid"])
        self.assertEqual(got[1]["reasons"], ["FOREIGN_LOAD"])
        self.assertTrue(got[2]["valid"])

    def test_ac9_build_id_mismatch_vs_equal(self):
        other = "fedcba9876543210fedcba9876543210fedcba98"
        fx = Fixture(self, "laptop", [
            {"pair": 1, "arms": {"ours": {"set": {"ours_build_id_observed.commit": other}}}},
            {"pair": 2, "arms": {}},
        ], expected={1: clean(False, ["INFRASTRUCTURE"], "RERUN"), 2: clean()})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        got = by_pair(out)
        self.assertFalse(got[1]["valid"])
        self.assertEqual(got[1]["reasons"], ["INFRASTRUCTURE"])
        self.assertEqual(got[1]["event"], "RERUN")
        self.assertTrue(got[2]["valid"])
        self.assertIsNone(got[2]["event"])


class Boundaries(unittest.TestCase):
    def pair(self, machine, arms, valid=True, reasons=(), event=None):
        fx = Fixture(self, machine, [{"pair": 1, "arms": arms}], expected={1: clean(valid, reasons, event)})
        rc, out, err = fx.run()
        self.assertEqual(rc, 0, err)
        return by_pair(out)[1]

    def test_server_nonzero_spread_is_power(self):
        p = self.pair("server", {"ours": pw(574.0, 575.0, 574.5, 600.0)}, False, ["POWER"])
        self.assertEqual(p["reasons"], ["POWER"])

    def test_server_floor_does_not_apply(self):
        self.assertTrue(self.pair("server", dict((a, pw(50.0, 50.0, 50.0, 600.0)) for a in ARMS))["valid"])

    def test_laptop_limit_may_change_inside_the_run(self):
        self.assertTrue(self.pair("laptop", dict((a, pw(110.0, 126.6, 118.3)) for a in ARMS))["valid"])

    def test_event_precedence_fail_over_owner_over_rerun(self):
        absent = {"present": False, "identifier": None, "time_utc": None}
        arms = {"ours": {"record": False, "attempts": [{"outcome": "CRASH", "attributed_to": None}]},
                "vanilla_default": {"set": {"hardware.owner_attestation": absent}},
                "vanilla_noskip": {"record": False, "attempts": [{"outcome": "CRASH", "attributed_to": "LOCK"}]}}
        p = self.pair("laptop", arms, False, ["ATTESTATION_MISSING", "INFRASTRUCTURE"], "FAIL")
        self.assertEqual(p["event"], "FAIL")
        self.assertEqual(sorted(p["reasons"]), ["ATTESTATION_MISSING", "INFRASTRUCTURE"])

    def test_attributed_failures_do_not_count_toward_the_vanilla_cap(self):
        attempts = [{"outcome": "CRASH", "attributed_to": "LOCK"}, {"outcome": "CRASH", "attributed_to": None},
                    {"outcome": "CRASH", "attributed_to": None}]
        p = self.pair("laptop", {"vanilla_default": {"record": False, "attempts": attempts}}, False, ["INFRASTRUCTURE"], "RERUN")
        # two non-attributable failures are within the cap of two; the attributable one is a RERUN of its own
        self.assertEqual(p["event"], "RERUN")

    def test_unknown_attribution_is_malformed(self):
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": {"vanilla_default": {"record": False,
                                                                                "attempts": [{"outcome": "CRASH", "attributed_to": "SUNSPOTS"}]}}}])
        self.assertEqual(fx.run()[0], 3)

    def test_incomplete_pair_is_malformed_not_valid(self):
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": {"ours": {"record": False}}}])
        rc, out, err = fx.run()
        self.assertEqual(rc, 3)
        self.assertIn("incomplete", err)

    def test_usage_error_exits_3_not_2(self):
        self.assertEqual(run_cli("pairs", "--machine", "laptop")[0], 3)
        self.assertEqual(run_cli("bogus")[0], 3)

    def test_out_file_is_written_when_requested(self):
        fx = Fixture(self, "server", [{"pair": 1, "arms": {}}])
        out_path = os.path.join(fx.tmp.name, "report.json")
        rc, out, err = run_cli("pairs", "--records", fx.records, "--schedule", fx.schedule, "--ledger", fx.ledger,
                               "--machine", "server", "--out", out_path)
        self.assertEqual(rc, 0, err)
        with open(out_path, "r", encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), json.loads(out))


class ImportedFunctions(unittest.TestCase):
    """The runner and the evaluator import these; the CLI is a thin shell around them."""

    def test_derive_pairs_in_process(self):
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": {}}])
        records = V.read_records(fx.records)
        last, _ = V.read_ledger(fx.ledger)
        with open(fx.schedule, "r", encoding="utf-8") as fh:
            sched = json.load(fh)
        res = V.derive_pairs(records, sched, last, "laptop")
        self.assertEqual(res["pairs"], [{"pair": 1, "valid": True, "reasons": [], "event": None}])
        self.assertTrue(res["manifest_ok"])
        self.assertEqual(res["invalid_rate"], 0.0)

    def test_schedule_balanced_ignores_file_order_of_blocks(self):
        sched = copy.deepcopy(DOC["schedules"]["n30_balanced"])
        sched["blocks"].reverse()
        self.assertTrue(V.schedule_balanced(sched))

    def test_schedule_balanced_defensive_on_garbage(self):
        for bad in ({}, {"arms": 1}, {"arms": ["a"], "blocks": [], "n_pairs": 0}, {"arms": ["a", "b", "c"], "blocks": [{"x": 1}]}):
            self.assertFalse(V.schedule_balanced(bad))

    def test_thresholds_are_the_ba_values(self):
        self.assertEqual((V.LAPTOP_POWER_FLOOR_W, V.ARM_MEAN_LIMIT_DIFF_MAX_W, V.ARM_SPREAD_MAX_W, V.SERVER_SPREAD_W),
                         (100.0, 10.0, 20.0, 0.0))
        self.assertEqual((V.CONTEXT_TOKENS, V.MAX_PROMPT_TOKENS_MIN, V.VANILLA_RERUN_CAP), (262144, 200000, 2))
        for key in ("laptop_power_floor_w", "arm_mean_limit_diff_max_w", "arm_spread_max_w", "server_spread_w", "context_tokens",
                    "max_prompt_tokens_min", "vanilla_rerun_cap"):
            self.assertIn(key, DOC["thresholds"])
        self.assertEqual(DOC["thresholds"]["laptop_power_floor_w"], V.LAPTOP_POWER_FLOOR_W)
        self.assertEqual(DOC["thresholds"]["arm_mean_limit_diff_max_w"], V.ARM_MEAN_LIMIT_DIFF_MAX_W)
        self.assertEqual(DOC["thresholds"]["arm_spread_max_w"], V.ARM_SPREAD_MAX_W)
        self.assertEqual(DOC["thresholds"]["server_spread_w"], V.SERVER_SPREAD_W)
        self.assertEqual(DOC["thresholds"]["context_tokens"], V.CONTEXT_TOKENS)
        self.assertEqual(DOC["thresholds"]["max_prompt_tokens_min"], V.MAX_PROMPT_TOKENS_MIN)
        self.assertEqual(DOC["thresholds"]["vanilla_rerun_cap"], V.VANILLA_RERUN_CAP)


LAPTOP_GPU = "NVIDIA GeForce RTX 5090 Laptop GPU"


class MachineCrossCheck(unittest.TestCase):
    """STRA-326: the declared machine must match what the records say; the flag alone never selects the rule set."""

    BELOW_FLOOR = pw(51.0, 51.0, 51.0)  # a laptop sample below the 100 W floor

    def test_laptop_records_declared_server_fail_with_a_named_error(self):  # AC1
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": {"ours": self.BELOW_FLOOR}}])
        fx.machine = "server"
        rc, out, err = fx.run()
        self.assertEqual(rc, 3, err)
        self.assertIn("MACHINE_MISMATCH", err)
        self.assertIn("pair-0001.ours", err)

    def test_laptop_gpu_name_under_a_server_declaration_fails(self):  # AC1, the second half of the item
        fx = Fixture(self, "server", [{"pair": 1, "arms": {"ours": {"set": {"hardware.gpu_name": LAPTOP_GPU}}}}])
        rc, out, err = fx.run()
        self.assertEqual(rc, 3, err)
        self.assertIn("MACHINE_MISMATCH", err)
        self.assertIn("Laptop GPU", err)

    def test_server_records_declared_laptop_fail(self):  # AC2
        fx = Fixture(self, "server", [{"pair": 1, "arms": {}}])
        fx.machine = "laptop"
        rc, out, err = fx.run()
        self.assertEqual(rc, 3, err)
        self.assertIn("MACHINE_MISMATCH", err)

    def test_missing_machine_role_is_refused(self):
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": {"ours": {"unset": ["hardware.machine_role"]}}}])
        self.assertEqual(fx.run()[0], 3)

    def test_matching_declarations_behave_as_before(self):  # AC3 (the golden vectors are the bulk of it)
        for machine in ("laptop", "server"):
            fx = Fixture(self, machine, [{"pair": 1, "arms": {}}])
            rc, out, err = fx.run()
            self.assertEqual(rc, 0, err)
            self.assertTrue(by_pair(out)[1]["valid"])

    def test_in_process_error_is_a_malformed_subclass(self):
        self.assertTrue(issubclass(V.MachineMismatch, V.Malformed))

    def test_schedule_machine_is_used_and_a_conflicting_flag_is_refused(self):  # AC4 (validity side)
        sched = {"arms": ["ours"], "machine": "laptop"}
        self.assertEqual(V.resolve_machine(sched, None), "laptop")
        self.assertEqual(V.resolve_machine(sched, "laptop"), "laptop")
        with self.assertRaises(V.MachineMismatch):
            V.resolve_machine(sched, "server")
        self.assertEqual(V.resolve_machine({"arms": []}, "server"), "server")  # a schedule without the key falls back to the flag
        with self.assertRaises(V.Malformed):
            V.resolve_machine({"arms": []}, None)
        with self.assertRaises(V.Malformed):
            V.resolve_machine({"machine": "desktop"}, None)

    def test_cli_machine_flag_is_optional_when_the_schedule_has_it(self):
        fx = Fixture(self, "laptop", [{"pair": 1, "arms": {}}])
        with open(fx.schedule, "r", encoding="utf-8") as fh:
            sched = json.load(fh)
        sched["machine"] = "laptop"
        fx.write(fx.schedule, sched)
        rc, out, err = run_cli("pairs", "--records", fx.records, "--schedule", fx.schedule, "--ledger", fx.ledger)
        self.assertEqual(rc, 0, err)
        rc, out, err = run_cli("pairs", "--records", fx.records, "--schedule", fx.schedule, "--ledger", fx.ledger, "--machine", "server")
        self.assertEqual(rc, 3, err)
        self.assertIn("MACHINE_MISMATCH", err)


if __name__ == "__main__":
    unittest.main()
