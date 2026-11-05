#!/usr/bin/env python3
"""Negative and positive proofs for scripts/check-architecture.py: each rule must fail on a synthetic violation.

Usage: python3 scripts/check_architecture_test.py      (no cargo, no network)
"""
import importlib.util
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_architecture", HERE / "check-architecture.py")
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)

CONFIG = {
    "max_lines": 400,
    "adapter_layer": "L3",
    "pure_layers": ["L0", "L1"],
    "forbidden_in_pure": ["tokio"],
    "layers": {"L0": ["api"], "L1": ["lib"], "L2": ["core"], "L3": ["adapter-a", "adapter-b"], "L4": ["host"]},
    "adapter_edges": [["adapter-b", "adapter-a"]],
    "source_patterns": [],
}


def pkg(name, normal=(), external=()):
    return {"name": name, "dir": pathlib.Path(name), "normal": list(normal), "external": list(external)}


def packages(**overrides):
    base = {
        "api": pkg("api"), "lib": pkg("lib", ["api"]), "core": pkg("core", ["lib"]),
        "adapter-a": pkg("adapter-a", ["core"]), "adapter-b": pkg("adapter-b", ["core", "adapter-a"]),
        "host": pkg("host", ["adapter-a", "adapter-b", "core"]),
    }
    base.update(overrides)
    return list(base.values())


def run(pkgs, baseline=None, sizes=None, counts=None):
    baseline = baseline or {"violations": [], "oversize": {}, "source": {}}
    return ca.evaluate(pkgs, CONFIG, baseline, sizes or {}, counts or {})


class Rules(unittest.TestCase):
    def test_clean_graph_passes(self):
        errors, debt, stale, _ = run(packages())
        self.assertEqual((errors, debt, stale), ([], [], []))

    def test_upward_edge_fails(self):
        errors, _, _, v = run(packages(**{"core": pkg("core", ["host"])}))
        self.assertIn("layer-up core -> host", v)
        self.assertEqual(len(errors), 1)

    def test_core_may_not_depend_on_an_adapter(self):
        errors, _, _, _ = run(packages(**{"core": pkg("core", ["adapter-a"])}))
        self.assertTrue(any("core (L2) depends on adapter-a (L3)" in e for e in errors))

    def test_sideways_adapter_edge_fails_unless_listed(self):
        errors, _, _, v = run(packages(**{"adapter-a": pkg("adapter-a", ["adapter-b"])}))
        self.assertIn("adapter-sideways adapter-a -> adapter-b", v)
        self.assertEqual(len(errors), 1)

    def test_listed_sideways_edge_passes(self):
        self.assertEqual(run(packages())[0], [])

    def test_unassigned_package_fails(self):
        errors, _, _, _ = run(packages(extra=pkg("extra")))
        self.assertTrue(any("extra has no layer" in e for e in errors))

    def test_pure_crate_with_forbidden_dependency_fails(self):
        errors, _, _, v = run(packages(lib=pkg("lib", ["api"], ["tokio"])))
        self.assertIn("forbidden-dep lib tokio", v)
        self.assertEqual(len(errors), 1)

    def test_adapter_may_use_forbidden_dependency(self):
        errors, _, _, _ = run(packages(**{"adapter-a": pkg("adapter-a", ["core"], ["tokio"])}))
        self.assertEqual(errors, [])

    def test_baselined_violation_is_debt_not_error(self):
        baseline = {"violations": ["layer-up core -> host"], "oversize": {}, "source": {}}
        errors, debt, _, _ = run(packages(**{"core": pkg("core", ["host"])}), baseline)
        self.assertEqual(errors, [])
        self.assertEqual(debt, ["layer-up core -> host"])

    def test_fixed_violation_is_reported_stale(self):
        baseline = {"violations": ["layer-up core -> host"], "oversize": {}, "source": {}}
        errors, _, stale, _ = run(packages(), baseline)
        self.assertEqual(errors, [])
        self.assertEqual(len(stale), 1)

    def test_new_large_file_fails(self):
        errors, _, _, _ = run(packages(), sizes={"crates/x/src/big.rs": 401})
        self.assertEqual(len(errors), 1)

    def test_file_at_the_limit_passes(self):
        self.assertEqual(run(packages(), sizes={"a.rs": 400})[0], [])

    def test_baselined_large_file_may_not_grow(self):
        baseline = {"violations": [], "oversize": {"big.rs": 900}, "source": {}}
        self.assertEqual(run(packages(), baseline, {"big.rs": 900})[0], [])
        self.assertEqual(len(run(packages(), baseline, {"big.rs": 901})[0]), 1)

    def test_shrunk_large_file_is_stale(self):
        baseline = {"violations": [], "oversize": {"big.rs": 900}, "source": {}}
        errors, _, stale, _ = run(packages(), baseline, {"big.rs": 700})
        self.assertEqual(errors, [])
        self.assertEqual(len(stale), 1)

    def test_ratchet_may_only_fall(self):
        baseline = {"violations": [], "oversize": {}, "source": {"env-read:host": 10}}
        self.assertEqual(run(packages(), baseline, counts={"env-read:host": 10})[0], [])
        self.assertEqual(len(run(packages(), baseline, counts={"env-read:host": 11})[0]), 1)
        self.assertEqual(len(run(packages(), baseline, counts={"env-read:host": 9})[2]), 1)

    def test_new_ratchet_key_starts_at_zero(self):
        self.assertEqual(len(run(packages(), counts={"env-read:host": 1})[0]), 1)

    def test_baseline_update_refuses_increase(self):
        old = {"violations": [], "oversize": {"a.rs": 500}, "source": {"env-read:host": 3}}
        higher = {"violations": ["layer-up a -> b"], "oversize": {"a.rs": 501}, "source": {"env-read:host": 4}}
        self.assertEqual(len(ca.raised(old, higher)), 3)
        moved = {"violations": [], "oversize": {"a.rs": 500}, "source": {"env-read:other": 3}}
        self.assertEqual(ca.raised(old, moved), [])  # same total, different crate: the code moved
        lower = {"violations": [], "oversize": {"a.rs": 450}, "source": {"env-read:host": 2}}
        self.assertEqual(ca.raised(old, lower), [])

    def test_baseline_update_accepts_a_moved_file_but_not_a_new_large_one(self):
        old = {"violations": [], "oversize": {"src/a.rs": 500}, "source": {}}
        moved = {"violations": [], "oversize": {"src/sub/a.rs": 500}, "source": {}}
        self.assertEqual(ca.raised(old, moved), [])
        grown = {"violations": [], "oversize": {"src/sub/a.rs": 501}, "source": {}}
        self.assertEqual(len(ca.raised(old, grown)), 1)
        fresh = {"violations": [], "oversize": {"src/a.rs": 500, "src/b.rs": 450}, "source": {}}
        self.assertEqual(len(ca.raised(old, fresh)), 1)

    def test_baseline_update_accepts_a_split_into_a_same_stem_directory(self):
        old = {"violations": [], "oversize": {"src/big.rs": 1000}, "source": {}}
        split = {"violations": [], "oversize": {"src/big.rs": 500, "src/big/part.rs": 480}, "source": {}}
        self.assertEqual(ca.raised(old, split), [])
        bloated = {"violations": [], "oversize": {"src/big.rs": 600, "src/big/part.rs": 480}, "source": {}}
        self.assertEqual(len(ca.raised(old, bloated)), 1)

    def test_pattern_counter_stops_at_cfg_test_and_skips_comments(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "src"
            src.mkdir()
            (src / "lib.rs").write_text("let a = std::env::var(\"A\");\n// env::var(\"B\")\n#[cfg(test)]\nmod t { fn f() { env::var(\"C\"); } }\n")
            counts = ca.count_patterns(pathlib.Path(tmp), [{"name": "p", "dir": pathlib.Path(tmp)}],
                                       [{"id": "env-read", "regex": r"\benv::var(_os)?\("}])
            self.assertEqual(counts, {"env-read:p": 1})


if __name__ == "__main__":
    unittest.main()
