#!/usr/bin/env python3
"""Tests of capture.py (STRA-251). CPU-only, stdlib only, Python >= 3.9, Windows and Linux:

    python -m unittest discover -s scripts/e2e/evidence -p "test_capture.py" -v

Every fixture is built here in a temporary directory (nothing is committed, no weights, no captured requests, no credentials). capture.py runs as a
real subprocess; analyze_session.py runs through it for real (the wrap is part of what is tested)."""
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE = os.path.join(HERE, "capture.py")
VALIDATE = os.path.join(HERE, "validate.py")
ANALYZE = os.path.normpath(os.path.join(HERE, "..", "analyze_session.py"))

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
PROFILE = "f467e6a6af8f3bc29f37fe326d5dd922ebcf260e69561d160a1637fe8cd04dd0"
THRESH = "0bf18d635f3bbcd7a832ffb3470087a916f07374bc88b9064667f5b7de86c558"
PROMPTS = [43000, 86500, 130000, 172500, 215000]
CACHED = [0, 43700, 87200, 130700, 173200]
CPU_LINES = [
    "leleka-serve cpu: logical 0-15 (16): Sample CPU 16-Core; AVX2/FMA/F16C: yes; AVX-512 F/BW/VL/DQ/VBMI/VNNI: all; kernel family on this core: AVX-512",
    "leleka-serve cpu: process kernel family AVX-512 (IQ rows: 512-bit on, 256-bit on; IQ4_NL on)",
]
GPU_LINES = [
    "leleka-serve gpu: CUDA driver 12.8, 1 device(s), sm_86 companions in this build: yes, chain kernels: default",
    "leleka-serve gpu 0: Sample GPU 16GB, cc 8.6, 48 SMs, 16.0 GiB; kernels: sm_86 companion; MMQ launch: x",
]
FACT_LINES = [
    "leleka-serve build: commit=%s target=x86_64-unknown-linux-gnu features=cuda,native-cpu-expert profile_sha256=%s" % (COMMIT, PROFILE),
    "leleka-serve model: digest=sample-model-digest mapping=sample-digest-mapping-ref",
    "leleka-serve config: context_tokens=262144 kv=sample-kv slots=1 batch=512 speculation=off",
    "leleka-serve cache: state=WARM-OS/EMPTY-ENGINE metric=model_file_resident_fraction value=0.97 unit=fraction",
]


def read_raw(path):
    with open(path, "rb") as f:
        return f.read()


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def power_text(limits=("130.0", "130.0"), header_extra=True, comma=False):
    """The watchdog samples.tsv shape (tab) or an nvidia-smi sampler shape (comma)."""
    lines = ["# watchdog_sample_series v1", "# thresholds_source=BOOTSTRAP", "# thresholds_sha256=" + THRESH, "# power_limit_source=enforced.power.limit"]
    if header_extra:
        lines += ["# power_max_limit_w=150.0", "# driver_version=571.96"]
    if comma:
        lines = [l for l in lines if "watchdog" not in l]
        lines.append("timestamp, power.draw [W], enforced.power.limit [W]")
        for i in range(4):
            lim = limits[0] if i < 2 else limits[1]
            lines.append("2026/10/28 12:00:%02d.000, %s, %s" % (i, 118.0 + i, lim))
        return "\n".join(lines) + "\n"
    cols = ["phase", "t_s", "utc", "ok", "why", "pstate", "sm_mhz", "mem_mhz", "power_w", "throttle", "limit_w", "temp_c", "util", "vram_mib"]
    lines.append("\t".join(cols))
    for i in range(4):
        lim = limits[0] if i < 2 else limits[1]
        lines.append("\t".join(["run", str(i), str(1790000000 + i), "1", "", "P0", "1800", "7000", str(118.0 + i), "0x0", lim, "70", "99", "9000"]))
    return "\n".join(lines) + "\n"


class Run:
    """A finished run in a temporary directory plus the means to call capture.py on it."""

    def __init__(self, test, inference_extra=(), facts=True, cpu=True, nl="\n", power=None, replay_edit=None, meta_edit=None, engine_edit=None):
        self.dir = tempfile.mkdtemp(prefix="cap-test-")
        test.addCleanup(self._cleanup)
        d = self.dir
        self.meta = {"arm": "ours", "series_id": "series-test", "block": 1, "pair_id": "pair-test", "position": 2, "predecessor": "vanilla_default",
                     "schedule_hash": sha("schedule"), "h0_id": "h0-test", "machine": "unit-test-machine",
                     "ours_build_id": {"commit": COMMIT, "target_triple": "x86_64-unknown-linux-gnu", "cargo_features": ["cuda", "native-cpu-expert"],
                                       "profile_value_sha256": PROFILE}, "synthetic": True}
        if meta_edit:
            meta_edit(self.meta)
        turns, wall = [], 0.0
        for k in range(5):
            ttft, lat = 20.0 + 5 * k, 27.0 + 5 * k
            wall += lat
            turns.append({"turn": k + 1, "prompt_sha256": sha("prompt%d" % k), "reply_sha256": sha("reply%d" % k), "prompt_tokens": PROMPTS[k],
                          "cached_tokens": CACHED[k], "output_tokens": 700, "n_k": 700, "ttft_s": ttft, "latency_s": lat, "decode_time_s": lat - ttft,
                          "length_unmatched": False, "reply_matches_h0": True, "status": "completed"})
        self.replay = {"mode": "replay", "h0_id": "h0-test", "context_tokens": 262144, "target_tokens": 245000, "status": "ok", "turns": turns,
                       "wall": wall, "wall_norm": wall, "ttft_sum": 125.0}
        if replay_edit:
            replay_edit(self.replay)
        strata, inf = [], []
        gpu_lines = list(GPU_LINES)
        inf += (CPU_LINES if cpu else []) + gpu_lines + (FACT_LINES if facts else []) + list(inference_extra)
        t = 1790000000000
        for k in range(5):
            p, c = PROMPTS[k], CACHED[k]
            strata.append("generation start: t_unix_ms=%d prompt_tokens=%d max_new=700" % (t, p))
            inf.append("prefill_phase start n=%d resume=%d" % (p, c))
            inf.append("PREFILL-PROFILE first=%d tokens=%d total_ms=%.1f" % (c, p - c, (p - c) / 2.0))
            inf.append("leleka-serve request outcome=completed produced=700 rounds=300 reused=%d" % c)
            inf.append("expert tier: 12 layer groups, entries vram %d hit, pcie %d hit, cpu %d hit, 3 adaptations, %d swaps" % (80 * (k + 1), 15 * (k + 1), 5 * (k + 1), k))
            t += 27000 + 5000 * k
            strata.append("generation done: t_unix_ms=%d finish=Stop prompt_tokens=%d reused=%d generated=700 prompt_ms=%d decode_ms=7000 disconnected=false"
                          % (t, p, c, (20 + 5 * k) * 1000))
            t += 1000
        if engine_edit:
            strata, inf = engine_edit(strata, inf)
        self.paths = {}
        for name, body in (("strata-next.log", "\n".join(strata) + "\n"), ("inference.log", "\n".join(inf) + "\n")):
            self._write(name, body.replace("\n", nl))
        self._write("meta.json", json.dumps(self.meta))
        self._write("replay.json", json.dumps(self.replay))
        self._write("power.csv", power if power is not None else power_text())
        self.out = os.path.join(d, "out", "rec.json")

    def _write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        self.paths[name] = path

    def _cleanup(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def argv(self, arm="ours", extra=()):
        return [sys.executable, CAPTURE, "--arm", arm, "--meta", self.paths["meta.json"], "--replay-output", self.paths["replay.json"],
                "--engine-log", self.paths["strata-next.log"], "--inference-log", self.paths["inference.log"], "--power-series", self.paths["power.csv"],
                "--out", self.out] + list(extra)

    def run(self, path_dir=None, extra=(), arm="ours", env_extra=None):
        env = dict(os.environ)
        empty = os.path.join(self.dir, "no-tools")
        os.makedirs(empty, exist_ok=True)
        env["PATH"] = path_dir or empty  # no nvidia-smi on the PATH unless a test provides a shim
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.update(env_extra or {})
        return subprocess.run(self.argv(arm, extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, universal_newlines=True)

    def record(self):
        with open(self.out, encoding="utf-8") as f:
            return json.load(f)


def validate(path):
    return subprocess.run([sys.executable, VALIDATE, path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)


def make_smi_shim(test, driver="571.96", max_limit="150.00", name="Shim GPU"):
    """An nvidia-smi on a private PATH directory that answers the three --query-gpu fields capture.py asks for."""
    d = tempfile.mkdtemp(prefix="cap-smi-")
    import shutil
    test.addCleanup(lambda: shutil.rmtree(d, ignore_errors=True))
    py = os.path.join(d, "smi.py")
    with open(py, "w") as f:
        f.write("import sys\nq = sys.argv[1].split('=')[1]\n"
                "print({'driver_version': %r, 'power.max_limit': %r, 'name': %r}.get(q, 'N/A'))\n" % (driver, max_limit, name))
    if os.name == "nt":
        with open(os.path.join(d, "nvidia-smi.cmd"), "w") as f:
            f.write('@echo off\r\n"%s" "%s" %%*\r\n' % (sys.executable, py))
    else:
        exe = os.path.join(d, "nvidia-smi")
        with open(exe, "w") as f:
            f.write('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, py))
        os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
    return d


class TestCapture(unittest.TestCase):
    def ok(self, r):
        self.assertEqual(r.returncode, 0, "stdout=%r stderr=%r" % (r.stdout, r.stderr))

    def test_ours_record_is_written_and_validates(self):  # AC2
        run = Run(self)
        r = run.run()
        self.ok(r)
        v = validate(run.out)
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
        self.assertTrue(v.stdout.startswith("OK ours"), v.stdout)
        rec = run.record()
        ai = rec["arm_identity"]
        self.assertEqual((ai["arm"], ai["series_id"], ai["block"], ai["position"], ai["predecessor_arm"], ai["pair_id"], ai["h0_id"]),
                         ("ours", "series-test", 1, 2, "vanilla_default", "pair-test", "h0-test"))
        self.assertEqual(ai["schedule_sha256"], sha("schedule"))
        self.assertEqual(rec["kernel_lines"], CPU_LINES + [GPU_LINES[0]])  # verbatim, with the prefix; the per-device `gpu 0:` line has another shape
        self.assertEqual(rec["hardware"]["cpu_model"], "Sample CPU 16-Core")
        self.assertEqual(rec["hardware"]["gpu_name"], "Sample GPU 16GB")
        self.assertEqual(rec["hardware"]["machine_role"], "unit-test-machine")
        self.assertEqual(rec["software"]["cuda_version"], "12.8")
        self.assertEqual(rec["software"]["driver_version"], "571.96")
        self.assertRegex(rec["software"]["strata_upstream_commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(rec["model"], {"digest": "sample-model-digest", "digest_mapping": "sample-digest-mapping-ref"})
        self.assertEqual(rec["configuration"]["context_tokens"], 262144)
        self.assertEqual(rec["cache"]["state"], "WARM-OS/EMPTY-ENGINE")
        self.assertEqual(rec["cache"]["page_cache_residency_before"]["value"], 0.97)
        self.assertEqual([t["prompt_sha256"] for t in rec["metrics"]["turns"]], [sha("prompt%d" % k) for k in range(5)])
        self.assertEqual([t["reply_sha256"] for t in rec["metrics"]["turns"]], [sha("reply%d" % k) for k in range(5)])
        self.assertEqual(rec["workload"]["turn1_tokens"], PROMPTS[0])
        self.assertEqual(rec["thresholds_source"], "BOOTSTRAP")
        self.assertEqual(rec["power_sample_summary"]["series_sha256"], hashlib.sha256(read_raw(run.paths["power.csv"])).hexdigest())
        self.assertFalse(rec["power_sample_summary"]["power_limit_changed"])
        self.assertEqual(rec["power_sample_summary"]["gap_count"], 0)
        # the engine's own prefill rate (PREFILL-PROFILE through analyze_session.py --csv) is used: 2 ms per token -> 2000 tok/s for the first turn
        self.assertAlmostEqual(rec["metrics"]["turns"][0]["prefill_tok_s"], 2000.0, places=0)
        self.assertAlmostEqual(rec["metrics"]["turns"][0]["decode_tok_s"], 100.0, places=6)  # 700 tokens / 7 s
        self.assertEqual(rec["metrics"]["wall_s"], run.replay["wall"])
        self.assertIsNotNone(rec["metrics"]["expert_cache_hit"])

    def test_power_limit_change_is_recorded_not_hidden(self):  # AC3
        run = Run(self, power=power_text(limits=("130.0", "125.0")))
        self.ok(run.run())
        rec = run.record()
        ps = rec["power_sample_summary"]
        self.assertIs(ps["power_limit_changed"], True)
        self.assertEqual((rec["hardware"]["enforced_power_limit_w_start"], rec["hardware"]["enforced_power_limit_w_end"]), (130, 125))
        self.assertEqual(ps["series_sha256"], hashlib.sha256(read_raw(run.paths["power.csv"])).hexdigest())
        v = validate(run.out)
        self.assertEqual(v.returncode, 0, v.stdout)

    def test_na_enforced_limit_exits_4(self):  # AC3
        for bad in ("N/A", "[N/A]", "", "NA", "0"):
            with self.subTest(bad=bad):
                run = Run(self, power=power_text(limits=("130.0", bad)))
                r = run.run()
                self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
                self.assertIn("fail closed", r.stderr)
                self.assertFalse(os.path.exists(run.out))
        run = Run(self, power=power_text(limits=("130.0", "N/A"), comma=True))
        self.assertEqual(run.run().returncode, 4)

    def test_missing_cpu_lines_exits_2(self):  # AC4
        run = Run(self, cpu=False)
        r = run.run()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("missing leleka-serve cpu: lines", r.stderr)
        self.assertFalse(os.path.exists(run.out))
        # a bare `cpu:` line (the vanilla shape, no engine prefix) does not count either
        run = Run(self, cpu=False, inference_extra=["cpu: logical 0-15 (16): Sample CPU; AVX2/FMA/F16C: yes"])
        self.assertEqual(run.run().returncode, 2)

    def test_build_id_mismatch(self):  # AC5
        def edit(meta):
            meta["ours_build_id"] = dict(meta["ours_build_id"], commit=OTHER_COMMIT)
        run = Run(self, meta_edit=edit)
        r = run.run()
        self.ok(r)
        rec = run.record()
        self.assertEqual(rec["ours_build_id_observed"]["commit"], COMMIT)
        self.assertEqual(rec["ours_build_id_frozen"]["commit"], OTHER_COMMIT)
        self.assertNotEqual(rec["ours_build_id_observed"], rec["ours_build_id_frozen"])
        self.assertEqual(rec["ours_build_id_observed"]["cargo_features"], ["cuda", "native-cpu-expert"])
        # capture.py derives neither: the placeholders are the neutral values the schema needs, with no reason added for the mismatch
        self.assertIs(rec["countable"], False)
        self.assertEqual(rec["invalid_reasons"], [])
        self.assertEqual(validate(run.out).returncode, 0)

    def test_crlf_logs_give_the_same_record(self):
        lf, crlf = Run(self), Run(self, nl="\r\n")
        self.ok(lf.run())
        self.ok(crlf.run())
        a, b = lf.record(), crlf.record()
        self.assertEqual(a["kernel_lines"], b["kernel_lines"])
        self.assertFalse(any("\r" in l for l in b["kernel_lines"]))
        self.assertEqual(a["metrics"], b["metrics"])
        self.assertEqual(a["ours_build_id_observed"], b["ours_build_id_observed"])

    def test_secrets_in_the_logs_never_reach_the_record(self):
        secret = "sk-test-0123456789SECRET"
        run = Run(self, inference_extra=["E2E_API_KEY=" + secret, "leleka-serve cpu: logical 0 (1): Sample; note E2E_API_KEY is not printed"])
        r = run.run(env_extra={"E2E_API_KEY": secret})
        self.ok(r)
        with open(run.out, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn(secret, text)
        self.assertNotIn("E2E_API_KEY=", text)

    def test_missing_run_facts_exit_3_and_name_the_line(self):
        run = Run(self, facts=False)
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("leleka-serve build:", r.stderr)
        self.assertFalse(os.path.exists(run.out))

    def test_disagreeing_build_lines_exit_3(self):
        other = FACT_LINES[0].replace(COMMIT, OTHER_COMMIT)
        run = Run(self, inference_extra=[other])
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("disagree", r.stderr)

    def test_analyze_session_is_wrapped_never_imported(self):  # AC6 (grep part) and the column-drift guard
        with open(CAPTURE, encoding="utf-8") as f:
            text = f.read()
        self.assertIsNone(re.search(r"import analyze_session|from analyze_session", text))
        self.assertIsNone(re.search(r"importlib|__import__|runpy", text))
        fake = tempfile.mkdtemp(prefix="cap-fake-")
        self.addCleanup(lambda: __import__("shutil").rmtree(fake, ignore_errors=True))
        script = os.path.join(fake, "analyze_session.py")
        with open(script, "w") as f:
            f.write("import sys\nopen(sys.argv[sys.argv.index('--csv') + 1], 'w').write('idx,prompt_tokens\\n0,43000\\n')\n")
        run = Run(self)
        r = run.run(extra=["--analyze-session", script])
        self.assertEqual(r.returncode, 5, r.stderr)
        self.assertIn("drifted", r.stderr)
        self.assertIn("engine_prefill_tok_s", r.stderr)
        with open(script, "w") as f:
            f.write("import sys\nsys.exit(7)\n")
        r = run.run(extra=["--analyze-session", script])
        self.assertEqual(r.returncode, 5, r.stderr)
        self.assertIn("exited 7", r.stderr)

    def test_engine_log_that_disagrees_with_the_replay_output_exits_3(self):
        def edit(replay):
            replay["turns"][2]["prompt_tokens"] = 130500
        run = Run(self, replay_edit=edit)
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("turn 3", r.stderr)
        run = Run(self, engine_edit=lambda s, i: (s[:-2], i))  # one generation fewer in the engine log
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("4 generations", r.stderr)

    def test_replay_that_is_not_ok_or_for_another_h0_exits_3(self):
        run = Run(self, replay_edit=lambda rep: rep.update({"status": "failed", "error": "turn 4: HTTP 500"}))
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("not ok", r.stderr)
        run = Run(self, replay_edit=lambda rep: rep.update({"h0_id": "another-h0"}))
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("h0_id", r.stderr)

    def test_vanilla_arms_are_refused_here(self):
        run = Run(self)
        for arm in ("vanilla_default", "vanilla_noskip"):
            r = run.run(arm=arm)
            self.assertEqual(r.returncode, 64, r.stderr)
            self.assertIn("STRA-315", r.stderr)
        self.assertFalse(os.path.exists(run.out))

    def test_usage_error_is_64_not_2(self):
        r = subprocess.run([sys.executable, CAPTURE, "--arm", "ours"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(r.returncode, 64)

    def test_an_existing_record_is_never_overwritten(self):
        run = Run(self)
        self.ok(run.run())
        before = read_raw(run.out)
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertEqual(read_raw(run.out), before)

    def test_sampler_csv_and_machine_facts_from_nvidia_smi(self):
        # server shape: comma separated nvidia-smi sampler, no driver / max-limit in it; they come from nvidia-smi on the PATH (shim)
        run = Run(self, power=power_text(header_extra=False, comma=True))
        shim = make_smi_shim(self, driver="570.123", max_limit="575.00")
        r = run.run(path_dir=shim)
        self.ok(r)
        rec = run.record()
        self.assertEqual(rec["software"]["driver_version"], "570.123")
        self.assertEqual(rec["power_sample_summary"]["power_max_limit_w"], 575)
        self.assertEqual(rec["power_sample_summary"]["gap_count"], 0)
        # D251-1: min / max / mean are the ENFORCED LIMIT series (130 W), not the draw (118..121 W in this fixture)
        self.assertEqual((rec["power_sample_summary"]["min_w"], rec["power_sample_summary"]["max_w"], rec["power_sample_summary"]["mean_w"]), (130, 130, 130))
        self.assertEqual(validate(run.out).returncode, 0)

    def test_unreadable_machine_facts_exit_3(self):
        run = Run(self, power=power_text(header_extra=False))  # no header values and no nvidia-smi on the PATH
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("power_max_limit_w", r.stderr)

    def test_power_gaps_are_counted(self):
        text = power_text()
        lines = text.split("\n")
        # move the last two samples 60 s later: one gap; mark one more sample as failed (ok=0): a second gap
        for i in (-3, -2):
            f = lines[i].split("\t")
            f[2] = str(int(f[2]) + 60)
            lines[i] = "\t".join(f)
        f = lines[-5].split("\t")
        f[3] = "0"
        lines[-5] = "\t".join(f)
        run = Run(self, power="\n".join(lines))
        self.ok(run.run())
        self.assertEqual(run.record()["power_sample_summary"]["gap_count"], 2)

    def test_missing_thresholds_header_exits_3(self):
        text = "\n".join(l for l in power_text().split("\n") if not l.startswith("# thresholds_sha256"))
        run = Run(self, power=text)
        r = run.run()
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("thresholds_sha256", r.stderr)

    def test_power_summary_is_the_enforced_limit_not_the_draw(self):  # D251-1, both sampler shapes
        for comma in (False, True):
            with self.subTest(comma=comma):
                # constant 130 W limit; draw 118..121 W (from power_text) and, in the second run, a wide 60..120 W draw
                text = power_text(comma=comma, header_extra=not comma)
                text = text.replace("118.0", "60.0").replace("121.0", "120.0")
                run = Run(self, power=text)
                r = run.run(path_dir=make_smi_shim(self) if comma else None)
                self.ok(r)
                ps = run.record()["power_sample_summary"]
                self.assertEqual((ps["min_w"], ps["max_w"], ps["mean_w"]), (130, 130, 130))
                self.assertEqual(ps["power_limit_source"], "enforced.power.limit")
                self.assertIs(ps["power_limit_changed"], False)
                self.assertNotIn("draw", " ".join(ps))  # schema v1 has no draw field; the draw is not stored in the record
                self.assertIn("power draw (informational, not in the record) min 60", r.stdout)
                self.assertEqual(validate(run.out).returncode, 0)

    def test_power_summary_follows_a_moving_limit(self):  # D251-1: min / max / mean of the limit samples
        run = Run(self, power=power_text(limits=("130.0", "110.0")))  # two samples at 130, two at 110
        self.ok(run.run())
        ps = run.record()["power_sample_summary"]
        self.assertEqual((ps["min_w"], ps["max_w"], ps["mean_w"]), (110, 130, 120))
        self.assertIs(ps["power_limit_changed"], True)
        self.assertEqual(validate(run.out).returncode, 0)

    def test_owner_attestation_is_carried_through_when_supplied(self):  # D251-4
        att = {"present": True, "identifier": "owner-turbo-unlocked-20261028", "time_utc": "2026-10-28T12:00:00Z"}
        run = Run(self, meta_edit=lambda m: m.update({"owner_attestation": att}))
        r = run.run()
        self.ok(r)
        self.assertEqual(run.record()["hardware"]["owner_attestation"], att)
        self.assertNotIn("no owner_attestation", r.stderr)
        self.assertEqual(validate(run.out).returncode, 0)

    def test_owner_attestation_absent_is_not_invented_and_not_required(self):  # D251-4: a server record needs none
        run = Run(self)
        r = run.run()
        self.ok(r)
        self.assertEqual(run.record()["hardware"]["owner_attestation"], {"present": False, "identifier": None, "time_utc": None})
        self.assertIn("no owner_attestation", r.stderr)
        self.assertEqual(validate(run.out).returncode, 0)

    def test_owner_attestation_with_a_wrong_shape_exits_3(self):
        bad = ({"present": True, "identifier": None, "time_utc": None}, {"present": False, "identifier": "x", "time_utc": None}, {"present": "yes"},
               {"present": True, "identifier": "x", "time_utc": "2026-10-28T12:00:00Z", "extra": 1}, "owner")
        for att in bad:
            with self.subTest(att=att):
                run = Run(self, meta_edit=lambda m, a=att: m.update({"owner_attestation": a}))
                r = run.run()
                self.assertEqual(r.returncode, 3, r.stderr)
                self.assertIn("owner_attestation", r.stderr)
                self.assertFalse(os.path.exists(run.out))

    def test_countable_and_invalid_reasons_are_the_pending_placeholders(self):  # D251-2: documented seam, schema v1 allows no null
        run = Run(self)
        self.ok(run.run())
        rec = run.record()
        self.assertIs(rec["countable"], False)
        self.assertEqual(rec["invalid_reasons"], [])
        with open(CAPTURE, encoding="utf-8") as f:
            doc = f.read().split('"""')[1]
        self.assertIn("pending", doc)
        self.assertIn("STRA-316", doc)


GOLDEN_META = os.path.join(HERE, "golden", "engine_meta_sample.txt")
RUNNER_CACHE = FACT_LINES[3]


def golden_meta_lines():
    with open(GOLDEN_META, encoding="utf-8") as f:
        return [l for l in f.read().split("\n") if l.startswith("leleka-serve meta: ")]


class TestEngineMetaLines(unittest.TestCase):
    """STRA-325: the engine's own `leleka-serve meta:` start-up lines (golden sample shared with the Rust unit test) are read by capture.py."""

    def run_with(self, lines, **kw):
        run = Run(self, facts=False, inference_extra=lines, **kw)
        return run, run.run()

    def test_the_golden_sample_gives_a_valid_record(self):
        run, r = self.run_with(golden_meta_lines() + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rec = run.record()
        self.assertEqual(rec["ours_build_id_observed"], {"commit": COMMIT, "target_triple": "x86_64-unknown-linux-gnu", "cargo_features": ["sm86"],
                                                         "profile_value_sha256": "b5ebb652ad9b091e0e045e44d8adeb49fa7319c2f365c2ad150a3d567221e0cb"})
        self.assertEqual(rec["software"]["leleka_commit"], COMMIT)
        self.assertEqual(rec["model"]["digest"], "sha256:80d5e3333801cedbca81a5c19c24ed6bb48fd56977acd190318f66b23a1766a3")
        self.assertEqual(rec["model"]["digest_mapping"], "pinned-constant:sha256(shard0.raw32||shard1.raw32)")
        self.assertEqual(rec["configuration"], {"context_tokens": 262144, "kv": "int8", "slots": 1, "batch": 8192, "speculation": "mtp"})
        self.assertEqual(rec["cache"]["state"], "WARM-OS/EMPTY-ENGINE")
        self.assertEqual(validate(run.out).returncode, 0)

    def test_without_a_profile_file_hash_the_values_hash_is_used_with_a_warning(self):
        lines = [l.replace("profile_sha256=b5ebb652ad9b091e0e045e44d8adeb49fa7319c2f365c2ad150a3d567221e0cb", "profile_sha256=unset") for l in golden_meta_lines()]
        run, r = self.run_with(lines + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(run.record()["ours_build_id_observed"]["profile_value_sha256"], "bb24cca4017d13bb4c6a906ec4893a7ed76ccfdb064b0f0d1a8978e46f4739fb")
        self.assertIn("values_sha256", r.stderr)

    def test_a_dirty_build_is_warned_about(self):
        lines = [l.replace(" dirty=0 ", " dirty=1 ") for l in golden_meta_lines()]
        run, r = self.run_with(lines + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("dirty=1", r.stderr)

    def test_unknown_commit_and_future_versions_exit_3(self):
        lines = [l.replace(COMMIT, "unknown") for l in golden_meta_lines()]
        run, r = self.run_with(lines + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("not a hex commit", r.stderr)
        lines = [l.replace("config v=1", "config v=2") for l in golden_meta_lines()]
        run, r = self.run_with(lines + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("v=2", r.stderr)

    def test_a_missing_section_exits_3_and_names_both_forms(self):
        lines = [l for l in golden_meta_lines() if " model " not in l]
        run, r = self.run_with(lines + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("leleka-serve model:", r.stderr)
        self.assertIn("leleka-serve meta: model", r.stderr)

    def test_the_engine_cache_line_must_not_contradict_the_runner_state(self):
        lines = [l.replace("engine_state=EMPTY prefix_cache=on prefix_entries=0", "engine_state=WARM prefix_cache=on prefix_entries=4") for l in golden_meta_lines()]
        run, r = self.run_with(lines + [RUNNER_CACHE])
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("engine_state=WARM", r.stderr)

    def test_legacy_and_meta_lines_must_agree(self):
        run, r = self.run_with(golden_meta_lines() + FACT_LINES)  # legacy build line carries another commit/profile/target values
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("disagree", r.stderr)

    def test_the_engine_prints_no_cache_state_the_runner_must(self):
        run, r = self.run_with(golden_meta_lines())  # no runner cache line: the OS page cache is not the engine's to know
        self.assertEqual(r.returncode, 3, r.stderr)
        self.assertIn("leleka-serve cache:", r.stderr)


if __name__ == "__main__":
    unittest.main()
