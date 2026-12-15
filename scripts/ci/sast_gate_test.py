#!/usr/bin/env python3
"""Proofs for the SAST new-findings gate (STRA-443): a new blocking finding fails it, a known or non-blocking one does not.

Usage: python3 scripts/ci/sast_gate_test.py      (no network, no gh)
"""
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import sast_gate  # noqa: E402

HIGH = {"id": "py/sql-injection", "properties": {"security-severity": "8.8"}}
MEDIUM = {"id": "py/weak-hash", "properties": {"security-severity": "5.0"}}
CRITICAL = {"id": "py/exec", "properties": {"security-severity": "9.8"}}
ERROR_RULE = {"id": "actions/unpinned", "defaultConfiguration": {"level": "error"}}
NOTE_RULE = {"id": "actions/style", "defaultConfiguration": {"level": "note"}}


def sarif(rules, results, tool="CodeQL"):
    return {"runs": [{"tool": {"driver": {"name": tool, "rules": rules}}, "results": results}]}


def result(rule_id, uri, level=None, suppressions=None):
    found = {"ruleId": rule_id, "locations": [{"physicalLocation": {"artifactLocation": {"uri": uri}}}]}
    if level:
        found["level"] = level
    if suppressions:
        found["suppressions"] = suppressions
    return found


def alert(rule_id, path, band=None, severity="warning", state="open"):
    rule = {"id": rule_id, "severity": severity, "security_severity_level": band}
    return {"state": state, "rule": rule, "most_recent_instance": {"location": {"path": path}}}


def findings(document, min_band="high", levels=("error",)):
    return sast_gate.sarif_findings(document, min_band, set(levels))


class BandTest(unittest.TestCase):
    def test_score_bands_follow_the_code_scanning_scale(self):
        scores = {0.1: "low", 3.9: "low", 4.0: "medium", 6.9: "medium", 7.0: "high", 8.9: "high", 9.0: "critical", 10.0: "critical"}
        for score, band in scores.items():
            self.assertEqual(sast_gate.band_of_score(score), band, score)

    def test_a_security_severity_decides_over_the_level(self):
        self.assertTrue(sast_gate.is_blocking("high", "note", "high", {"error"}))
        self.assertFalse(sast_gate.is_blocking("medium", "error", "high", {"error"}))

    def test_without_a_security_severity_the_level_decides(self):
        self.assertTrue(sast_gate.is_blocking(None, "error", "high", {"error"}))
        self.assertFalse(sast_gate.is_blocking(None, "warning", "high", {"error"}))
        self.assertTrue(sast_gate.is_blocking(None, "warning", "high", {"error", "warning"}))


class SarifTest(unittest.TestCase):
    def test_high_and_critical_block_and_medium_does_not(self):
        document = sarif([HIGH, MEDIUM, CRITICAL], [result("py/sql-injection", "a.py"), result("py/weak-hash", "b.py"), result("py/exec", "c.py")])
        self.assertEqual(findings(document)["CodeQL"], [("py/sql-injection", "a.py"), ("py/exec", "c.py")])

    def test_the_rule_default_level_and_the_result_level(self):
        document = sarif([ERROR_RULE, NOTE_RULE], [result("actions/unpinned", "w.yml"), result("actions/style", "w.yml"), result("actions/style", "x.yml", "error")])
        self.assertEqual(findings(document)["CodeQL"], [("actions/unpinned", "w.yml"), ("actions/style", "x.yml")])

    def test_a_suppressed_result_is_not_a_finding(self):
        document = sarif([HIGH], [result("py/sql-injection", "a.py", suppressions=[{"kind": "inSource"}])])
        self.assertEqual(findings(document), {})

    def test_rules_of_an_extension_are_read(self):
        run = {"tool": {"driver": {"name": "CodeQL"}, "extensions": [{"rules": [HIGH]}]}, "results": [result("py/sql-injection", "a.py")]}
        self.assertEqual(findings({"runs": [run]})["CodeQL"], [("py/sql-injection", "a.py")])

    def test_a_directory_without_sarif_fails_closed(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(sast_gate.GateError):
                sast_gate.load_sarif_dir(empty, "high", {"error"})


class BaselineTest(unittest.TestCase):
    def test_a_known_finding_is_not_new_and_a_second_one_in_the_same_file_is(self):
        head = [sast_gate.Finding("r", "a.py"), sast_gate.Finding("r", "a.py")]
        self.assertEqual(sast_gate.new_findings(head, [sast_gate.Finding("r", "a.py")]), [("r", "a.py")])

    def test_a_finding_in_another_file_or_of_another_rule_is_new(self):
        head = [sast_gate.Finding("r", "b.py"), sast_gate.Finding("s", "a.py")]
        self.assertEqual(len(sast_gate.new_findings(head, [sast_gate.Finding("r", "a.py")])), 2)

    def test_open_and_dismissed_alerts_are_the_baseline_and_fixed_are_not(self):
        alerts = [alert("r", "a", "high", state="open"), alert("r", "b", "high", state="dismissed"), alert("r", "c", "high", state="fixed")]
        self.assertEqual(sast_gate.alert_findings(alerts, "high", {"error"}), [("r", "a"), ("r", "b")])

    def test_alert_severity_follows_the_same_rules_as_sarif(self):
        alerts = [alert("m", "a", "medium", "error"), alert("e", "b", None, "error"), alert("w", "c", None, "warning")]
        self.assertEqual(sast_gate.alert_findings(alerts, "high", {"error"}), [("e", "b")])


class AlertsModeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        document = sarif([HIGH], [result("py/sql-injection", "a.py")])
        pathlib.Path(self.dir.name, "python.sarif").write_text(json.dumps(document), encoding="utf-8")
        self.argv = ["alerts", "--repo", "o/r", "--base-ref", "refs/heads/main", "--sarif", self.dir.name, "--category", "/language:python"]

    def run_with(self, alerts):
        with mock.patch.object(sast_gate, "fetch_baseline", return_value=alerts):
            return sast_gate.main(self.argv)

    def test_a_new_blocking_finding_fails(self):
        self.assertEqual(self.run_with([]), 1)

    def test_a_known_finding_passes(self):
        self.assertEqual(self.run_with([alert("py/sql-injection", "a.py", "high")]), 0)

    def test_a_base_ref_without_analysis_passes_with_a_warning(self):
        self.assertEqual(self.run_with(None), 0)

    def test_an_api_error_fails_closed(self):
        with mock.patch.object(sast_gate, "fetch_baseline", side_effect=sast_gate.GateError("boom")):
            self.assertEqual(sast_gate.main(self.argv), 2)


class FetchBaselineTest(unittest.TestCase):
    def fetch(self, analyses, alerts, category="/language:python"):
        answers = {"analyses": analyses, "alerts": alerts}
        with mock.patch.object(sast_gate, "gh_api_list", side_effect=lambda endpoint: answers[endpoint.split("?")[0].rsplit("/", 1)[1]]):
            return sast_gate.fetch_baseline("o/r", "refs/heads/main", "CodeQL", sast_gate.normalized(category))

    def with_category(self, found, category):
        found["most_recent_instance"]["category"] = category
        return found

    def test_a_ref_without_an_analysis_of_the_category_has_no_baseline(self):
        self.assertIsNone(self.fetch([], []))
        self.assertIsNone(self.fetch([{"category": "/language:rust"}], []))

    def test_the_baseline_holds_only_the_alerts_of_the_category(self):
        mine = self.with_category(alert("a", "p.py", "high"), "/language:python")
        other = self.with_category(alert("b", "q.rs", "high"), "/language:rust")
        self.assertEqual(self.fetch([{"category": "/language:python/"}], [mine, other]), [mine])

    def test_an_analysis_without_alerts_is_an_empty_baseline_and_not_a_missing_one(self):
        self.assertEqual(self.fetch([{"category": "/language:python"}], []), [])


class ShellcheckModeTest(unittest.TestCase):
    def comments(self, *items):
        return json.dumps({"comments": [{"file": f, "line": 1, "level": lv, "code": code, "message": "m"} for f, lv, code in items]})

    def run_with(self, head, base):
        with tempfile.TemporaryDirectory() as tmp:
            head_file, base_file = pathlib.Path(tmp, "head.json"), pathlib.Path(tmp, "base.json")
            head_file.write_text(head, encoding="utf-8")
            if base is not None:
                base_file.write_text(base, encoding="utf-8")
            return sast_gate.main(["shellcheck", "--head", str(head_file), "--base", str(base_file)])

    def test_a_new_warning_fails(self):
        self.assertEqual(self.run_with(self.comments(("a.sh", "warning", 2086)), self.comments()), 1)

    def test_a_known_finding_passes_and_a_second_one_of_the_same_rule_in_the_file_fails(self):
        head = self.comments(("a.sh", "info", 2086), ("a.sh", "info", 2086))
        self.assertEqual(self.run_with(head, self.comments(("a.sh", "info", 2086))), 1)
        self.assertEqual(self.run_with(self.comments(("a.sh", "info", 2086)), self.comments(("a.sh", "info", 2086))), 0)

    def test_a_missing_base_file_means_every_finding_is_new(self):
        self.assertEqual(self.run_with(self.comments(("a.sh", "error", 1000)), None), 1)


if __name__ == "__main__":
    unittest.main()
