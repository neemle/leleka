#!/usr/bin/env python3
"""Analysis of a laptop-pair series. Stdlib only, Python >= 3.9.

  laptop-pair-analyze.py SERIES_DIR [--csv OUT.csv] [--smoke]

Run directories: s<size>-b<block>p<pos>-<arm> (arm = ours | v1 | v2), each with guard/ (guard_summary.json), wd/ (samples.tsv,
watchdog_summary.json), arm/ (arm.json, client/session.json, progress.tsv, env.txt, ours-logs/*.log or engine.log), pre-state.json,
post-state.json. The ideas are those of scripts/e2e/decode/baseline-analyze.py (validity per run, block-paired deltas, order effects,
machine state next to every number), adapted to the laptop: the GPU state comes from the watchdog's 1 Hz series, the power plan and AC
from state.ps1 before and after the arm.

Per run: request 1 (cold prefill of about N tokens + 300 tokens of decode at depth N) and request 2 (prefix reuse + 2k-token delta +
300 tokens of decode): TTFT, client prefill rate (input - cached) / TTFT, decode tok/s, output tokens; engine-side ms/round and
tokens/round (ours: "leleka-serve request outcome ... rounds=R" and the client decode time; vanilla: "G generated in X ms, drafts
accepted A of D", rounds = G - A); load to ready; GPU: SM / memory clock, power, limit (min / max / spread), temperature max, P0 share
and SW-power-cap share of the busy samples (util >= 50 %), VRAM peak; engine working set / private peak, minimum available RAM.
VALID needs: guard and arm completed, both requests answered, Turbo + AC before and after, AC on in every 30 s sample, enforced limit
>= 100 W with a spread <= 20 W, P0 in >= 90 % of the busy samples, the arm's switches visible in its log (v1: tail skip ON; v2: tail
skip and CPU share off; ours: outcome lines), and the request bodies identical to the other arms of the size.
Then per size: arm table and block-paired deltas (ours - v1, ours - v2, v1 - v2; a pair also needs the two arms' mean limits within
10 W), order effects, and a projection of the next size's arm time from the measured load time and prefill rate.
"""
import glob
import json
import math
import os
import re
import statistics as st
import sys

ARGS = sys.argv[1:]
if not ARGS:
    print(__doc__)
    sys.exit(2)
ROOT = ARGS[0]
CSV = ARGS[ARGS.index("--csv") + 1] if "--csv" in ARGS else None
SMOKE = "--smoke" in ARGS
LIMIT_FLOOR, LIMIT_SPREAD, PAIR_LIMIT_DIFF, P0_SHARE = 100.0, 20.0, 10.0, 0.90
BUSY_UTIL = 50.0
NEXT_SIZE = {8192: 32768, 32768: 65536, 65536: 98304, 98304: 131072, 131072: 229376}


def rj(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception:
        return None


def num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except Exception:
        return None


def mean(v):
    v = [x for x in v if x is not None]
    return st.mean(v) if v else None


def fmt(v, p=1):
    return "-" if v is None else ("%." + str(p) + "f") % v


def samples(path):
    out = []
    if not os.path.exists(path):
        return out
    for ln in open(path, encoding="utf-8", errors="replace"):
        if ln.startswith("#") or ln.startswith("phase"):
            continue
        f = ln.rstrip("\n").split("\t")
        if len(f) < 14 or f[3] != "1":
            continue
        thr = f[9]
        out.append({"phase": f[0], "utc": num(f[2]), "pstate": f[5], "sm": num(f[6]), "mem": num(f[7]), "power": num(f[8]),
                    "throttle": int(thr, 16) if thr.startswith("0x") else None, "limit": num(f[10]), "temp": num(f[11]), "util": num(f[12]), "vram": num(f[13])})
    return out


def read_logs(d):
    txt = ""
    for p in sorted(glob.glob(os.path.join(d, "arm", "ours-logs", "*.log*"))) + [os.path.join(d, "arm", "engine.log")]:
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                txt += f.read() + "\n"
    return txt


def parse_run(d):
    name = os.path.basename(d)
    m = re.match(r"s(\d+)-b(\d+)p(\d+)-(\w+)$", name) or re.match(r"s(\d+)-(smoke)-(\w+)$", name)
    if not m:
        return None
    if m.group(2) == "smoke":
        r = {"name": name, "size": int(m.group(1)), "block": 0, "pos": 1, "arm": m.group(3)}
    else:
        r = {"name": name, "size": int(m.group(1)), "block": int(m.group(2)), "pos": int(m.group(3)), "arm": m.group(4)}
    why = []
    g = rj(os.path.join(d, "guard", "guard_summary.json")) or {}
    w = rj(os.path.join(d, "wd", "watchdog_summary.json")) or {}
    a = rj(os.path.join(d, "arm", "arm.json")) or {}
    s = rj(os.path.join(d, "arm", "client", "session.json")) or {}
    r.update({"guard_exit": g.get("guard_exit_code"), "guard_outcome": g.get("outcome"), "containment": g.get("containment"), "wd_outcome": w.get("outcome"),
              "wd_reason": w.get("reason"), "samples_good": w.get("samples_good"), "samples_missing": w.get("samples_missing"),
              "thresholds_source": w.get("thresholds_source"), "arm_outcome": a.get("outcome"), "arm_reason": a.get("reason"),
              "ready_s": a.get("ready_s"), "stop_s": a.get("stop_s"), "peak_ws_gib": a.get("peak_engine_ws_gib"), "peak_private_gib": a.get("peak_engine_private_gib"),
              "min_avail_gib": a.get("min_avail_gib"), "ac_all_on": a.get("ac_all_on")})
    if r["guard_exit"] != 0:
        why.append("guard exit %s (%s)" % (r["guard_exit"], r["guard_outcome"]))
    if r["arm_outcome"] != "COMPLETED":
        why.append("arm %s: %s" % (r["arm_outcome"], (r["arm_reason"] or "")[:160]))
    reqs = s.get("requests") or []
    r["requests"] = reqs
    for i, q in enumerate(reqs[:2], 1):
        k = "r%d_" % i
        r[k + "in"] = q.get("input_tokens")
        r[k + "cached"] = q.get("cached_tokens")
        r[k + "out"] = q.get("output_tokens")
        r[k + "ttft"] = q.get("ttft_s")
        r[k + "dec"] = q.get("decode_tok_s")
        r[k + "dec_s"] = q.get("decode_s")
        r[k + "wall"] = q.get("wall_s")
        r[k + "sha"] = q.get("request_body_sha256")
        fresh = (q.get("input_tokens") or 0) - (q.get("cached_tokens") or 0)
        r[k + "pf"] = fresh / q["ttft_s"] if q.get("ttft_s") and fresh > 0 else None
        if "error" in q:
            why.append("request %d error %s" % (i, q.get("error")))
    want = 1 if SMOKE else 2
    if len([q for q in reqs if "error" not in q and q.get("output_tokens")]) < want:
        why.append("%d of %d requests answered" % (len(reqs), want))
    r["session_wall"] = sum(q.get("wall_s") or 0 for q in reqs[:want]) if reqs else None
    # machine state before / after
    for tag in ("pre", "post"):
        stt = rj(os.path.join(d, tag + "-state.json")) or {}
        se = stt.get("settings") or {}
        r[tag + "_scheme"] = se.get("power_scheme_name")
        r[tag + "_ac"] = (se.get("ac_status") or {}).get("state")
        r[tag + "_limit"] = se.get("enforced_power_limit")
        if r[tag + "_scheme"] != "Turbo" or r[tag + "_ac"] != "on_ac":
            why.append("%s-state: scheme %s, %s" % (tag, r[tag + "_scheme"], r[tag + "_ac"]))
    if r["ac_all_on"] is False:
        why.append("AC lost during the run")
    # GPU series
    sm = [x for x in samples(os.path.join(d, "wd", "samples.tsv")) if x["phase"] == "run"]
    busy = [x for x in sm if x["util"] is not None and x["util"] >= BUSY_UTIL]
    lim = [x["limit"] for x in sm if x["limit"] is not None]
    r["n_samples"], r["n_busy"] = len(sm), len(busy)
    r["limit_min"], r["limit_max"], r["limit_mean"] = (min(lim), max(lim), st.mean(lim)) if lim else (None, None, None)
    r["limit_spread"] = (r["limit_max"] - r["limit_min"]) if lim else None
    r["sm_mhz"], r["mem_mhz"] = mean([x["sm"] for x in busy]), mean([x["mem"] for x in busy])
    r["power_mean"] = mean([x["power"] for x in busy])
    r["power_max"] = max([x["power"] for x in sm if x["power"] is not None], default=None)
    r["temp_max"] = max([x["temp"] for x in sm if x["temp"] is not None], default=None)
    r["vram_peak"] = max([x["vram"] for x in sm if x["vram"] is not None], default=None)
    r["p0_share"] = (sum(1 for x in busy if x["pstate"] == "P0") / len(busy)) if busy else None
    r["pcap_share"] = (sum(1 for x in busy if x["throttle"] is not None and x["throttle"] & 4) / len(busy)) if busy else None
    r["pstates"] = ",".join(sorted(set(x["pstate"] for x in busy)))
    if not lim or r["limit_min"] < LIMIT_FLOOR:
        why.append("enforced limit min %s W < %d" % (fmt(r["limit_min"]), LIMIT_FLOOR))
    elif r["limit_spread"] > LIMIT_SPREAD:
        why.append("limit spread %.1f W > %d" % (r["limit_spread"], LIMIT_SPREAD))
    if r["p0_share"] is None or r["p0_share"] < P0_SHARE:
        why.append("P0 in %s of the busy samples (< %.0f %%; states %s)" % (fmt(None if r["p0_share"] is None else 100 * r["p0_share"], 0) + " %", 100 * P0_SHARE, r["pstates"]))
    # engine lines
    log = read_logs(d)
    r["log_bytes"] = len(log)
    tok_rd, ms_rd, eng_pf = [], [], []
    if r["arm"] == "ours":
        outs = re.findall(r"leleka-serve request outcome=completed produced=(\d+) rounds=(\d+) reused=(\d+)", log)
        if len(outs) < want:
            why.append("ours: %d request outcome lines (trace env missing?)" % len(outs))
        for (prod, rd, _reu), q in zip(outs[-want:], reqs[:want]):
            prod, rd = int(prod), int(rd)
            if rd:
                tok_rd.append(prod / rd)
                if q.get("decode_s"):
                    ms_rd.append(1000.0 * q["decode_s"] / rd)
        # PREFILL-PROFILE lines of request 1 (before the first outcome line)
        first = log.find("leleka-serve request outcome")
        pp = re.findall(r"PREFILL-PROFILE first=\d+ tokens=(\d+) total_ms=([\d.]+)", log[: first if first > 0 else len(log)])
        if pp:
            t = sum(int(a_) for a_, _ in pp)
            ms = sum(float(b_) for _, b_ in pp)
            eng_pf.append(1000.0 * t / ms if ms else None)
        r["engine_ok"] = len(outs) >= want
    else:
        skip_on = re.search(r"LELEKA_ROUTE_TAIL_SKIP=\d+ is ON", log) is not None
        share_on = "the CPU share is ON by default" in log
        r["tail_skip_on"], r["cpu_share_on"] = skip_on, share_on
        if not log:
            why.append("no vanilla engine log copied")
        elif r["arm"] == "v1" and not skip_on:
            why.append("v1 but the tail skip is not ON in the engine log")
        elif r["arm"] == "v2" and (skip_on or share_on):
            why.append("v2 but tail skip on=%s / cpu share on=%s in the engine log" % (skip_on, share_on))
        lines = re.findall(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in (\d+) ms .*?(\d+) generated in (\d+) ms .*?drafts accepted (\d+) of (\d+)", log)
        for (n, reu, rd_n, rd_ms, gen, dms, acc, _dn) in lines[-want:]:
            gen, acc = int(gen), int(acc)
            rounds = gen - acc
            if rounds > 0 and gen > 1:
                tok_rd.append(gen / rounds)
                ms_rd.append(int(dms) / rounds)
        if lines:
            n, reu, rd_n, rd_ms = lines[-want][:4]
            eng_pf.append(1000.0 * int(rd_n) / int(rd_ms) if int(rd_ms) else None)
        if len(lines) < want and log:
            why.append("vanilla: %d request lines" % len(lines))
    r["tok_round"], r["ms_round"] = mean(tok_rd), mean(ms_rd)
    r["ms_round_r1"] = ms_rd[0] if ms_rd else None
    r["ms_round_r2"] = ms_rd[1] if len(ms_rd) > 1 else None
    r["engine_prefill_tok_s"] = eng_pf[0] if eng_pf else None
    r["why"] = why
    r["valid"] = not why
    return r


runs = []
for d in sorted(glob.glob(os.path.join(ROOT, "s*-*"))):
    if os.path.isdir(d):
        x = parse_run(d)
        if x:
            runs.append(x)
if not runs:
    print("no run directories under", ROOT)
    sys.exit(0)

# prompt identity across the arms of one size (same frozen prompt file -> same request bytes)
for size in sorted(set(r["size"] for r in runs)):
    for k in ("r1_sha", "r2_sha"):
        shas = set(r.get(k) for r in runs if r["size"] == size and r.get(k))
        if len(shas) > 1:
            for r in runs:
                if r["size"] == size:
                    r["why"].append("%s differs between arms of size %d" % (k, size))
                    r["valid"] = False

if SMOKE:
    for r in runs:
        print("SMOKE %s (thresholds %s, containment %s)" % (r["name"], r["thresholds_source"], r["containment"]))
        checks = [
            ("guard exit 0 and outcome COMPLETED", r["guard_exit"] == 0 and r["guard_outcome"] == "COMPLETED", "%s %s" % (r["guard_exit"], r["guard_outcome"])),
            ("watchdog COMPLETED, no missing sample", r["wd_outcome"] == "COMPLETED" and (r["samples_missing"] or 0) == 0, "%s, good %s, missing %s" % (r["wd_outcome"], r["samples_good"], r["samples_missing"])),
            ("1 Hz series covers the run", r["n_samples"] >= 0.9 * (r["samples_good"] or 1), "%d run rows" % r["n_samples"]),
            ("engine ready, request answered", r["arm_outcome"] == "COMPLETED", "ready %s s, R1 in %s cached %s out %s TTFT %s s decode %s tok/s" % (r["ready_s"], r.get("r1_in"), r.get("r1_cached"), r.get("r1_out"), r.get("r1_ttft"), r.get("r1_dec"))),
            ("under load in P0", (r["p0_share"] or 0) >= P0_SHARE, "P0 share %s of %d busy samples (%s)" % (fmt(r["p0_share"], 2), r["n_busy"], r["pstates"])),
            ("enforced limit >= 100 W throughout", r["limit_min"] is not None and r["limit_min"] >= LIMIT_FLOOR, "%s..%s W" % (fmt(r["limit_min"]), fmt(r["limit_max"]))),
            ("no SW power cap under load", (r["pcap_share"] or 0) < 0.05, "cap share %s" % fmt(r["pcap_share"], 2)),
            ("temperature below 85 C", r["temp_max"] is not None and r["temp_max"] < 85, "max %s C, power max %s W, SM %s MHz, mem %s MHz" % (fmt(r["temp_max"], 0), fmt(r["power_max"], 0), fmt(r["sm_mhz"], 0), fmt(r["mem_mhz"], 0))),
            ("Turbo + AC before and after", not any(w.startswith(("pre-state", "post-state", "AC lost")) for w in r["why"]), "%s/%s -> %s/%s" % (r["pre_scheme"], r["pre_ac"], r["post_scheme"], r["post_ac"])),
            ("engine stopped, nothing left", "left after the stop" not in (r["arm_reason"] or ""), "stop %s s" % r["stop_s"]),
        ]
        for label, ok, detail in checks:
            print("  %s  %-40s %s" % ("PASS" if ok else "FAIL", label, detail))
        print("  VRAM peak %s MiB, engine working set peak %s GiB, min available RAM %s GiB" % (fmt(r["vram_peak"], 0), r["peak_ws_gib"], r["min_avail_gib"]))
    sys.exit(0)

print("== per run (R1 = cold prompt, R2 = reuse + 2k delta; prefill tok/s = (input - cached) / TTFT) ==")
print("run                 valid  R1 in   TTFT1  pf1    dec1   R2 cached TTFT2  dec2   ms/rd  tok/rd ready  wall   SM MHz  W(mean/max) limit W      maxC P0    VRAM  WS GiB")
for r in sorted(runs, key=lambda r: (r["size"], r["block"], r["pos"])):
    print("%-19s %-6s %-7s %-6s %-6s %-6s %-9s %-6s %-6s %-6s %-6s %-6s %-6s %-7s %-11s %-12s %-4s %-5s %-5s %s" % (
        r["name"], "yes" if r["valid"] else "NO", r.get("r1_in", "-"), fmt(r.get("r1_ttft")), fmt(r.get("r1_pf"), 0), fmt(r.get("r1_dec"), 2), r.get("r2_cached", "-"), fmt(r.get("r2_ttft")),
        fmt(r.get("r2_dec"), 2), fmt(r["ms_round"]), fmt(r["tok_round"], 2), fmt(r["ready_s"], 0), fmt(r["session_wall"], 0), fmt(r["sm_mhz"], 0),
        "%s/%s" % (fmt(r["power_mean"], 0), fmt(r["power_max"], 0)), "%s-%s" % (fmt(r["limit_min"], 0), fmt(r["limit_max"], 0)), fmt(r["temp_max"], 0),
        fmt(r["p0_share"], 2), fmt(r["vram_peak"], 0), r["peak_ws_gib"]))
    if not r["valid"]:
        print("    not valid: " + "; ".join(r["why"]))

METRICS = [("r1_ttft", "R1 TTFT s", False), ("r1_pf", "R1 prefill tok/s", True), ("r1_dec", "R1 decode tok/s", True), ("r2_ttft", "R2 TTFT s", False),
           ("r2_dec", "R2 decode tok/s", True), ("session_wall", "R1+R2 wall s", False), ("ms_round", "ms/round", False), ("tok_round", "tokens/round", True),
           ("engine_prefill_tok_s", "engine prefill tok/s (R1)", True), ("ready_s", "load to ready s", False)]
valid = [r for r in runs if r["valid"]]
for size in sorted(set(r["size"] for r in runs)):
    vs = [r for r in valid if r["size"] == size]
    print("\n== size %d: %d valid of %d runs ==" % (size, len(vs), len([r for r in runs if r["size"] == size])))
    by = {a: [r for r in vs if r["arm"] == a] for a in ("ours", "v1", "v2")}
    for key, label, _hi in METRICS:
        row = []
        for a in ("ours", "v1", "v2"):
            v = [r[key] for r in by[a] if r.get(key) is not None]
            row.append("%s n=%d %s (sd %s, %s..%s)" % (a, len(v), fmt(st.mean(v) if v else None, 2), fmt(st.stdev(v) if len(v) > 1 else None, 2),
                                                     fmt(min(v) if v else None, 2), fmt(max(v) if v else None, 2)))
        print("  %-26s %s" % (label, " | ".join(row)))
    print("  block-paired deltas (a - b in the same block; %% = a / b - 1; 'better' = faster / shorter; pair needs mean limits within %d W):" % PAIR_LIMIT_DIFF)
    for a, b in (("ours", "v1"), ("ours", "v2"), ("v1", "v2")):
        pairs = []
        for bl in sorted(set(r["block"] for r in vs)):
            ra = [r for r in by[a] if r["block"] == bl]
            rb = [r for r in by[b] if r["block"] == bl]
            if ra and rb:
                if ra[0]["limit_mean"] is not None and rb[0]["limit_mean"] is not None and abs(ra[0]["limit_mean"] - rb[0]["limit_mean"]) <= PAIR_LIMIT_DIFF:
                    pairs.append((bl, ra[0], rb[0]))
                else:
                    print("    %s - %s block %d: pair not valid (mean limits %s / %s W)" % (a, b, bl, fmt(ra[0]["limit_mean"]), fmt(rb[0]["limit_mean"])))
        if not pairs:
            continue
        print("    %s - %s: n=%d pairs (blocks %s)" % (a, b, len(pairs), ",".join(str(p[0]) for p in pairs)))
        for key, label, hi in METRICS:
            dl = [(pa[key], pb[key]) for _, pa, pb in pairs if pa.get(key) is not None and pb.get(key)]
            if not dl:
                continue
            pc = [100.0 * (x / y - 1) for x, y in dl]
            better = sum(1 for x, y in dl if (x > y if hi else x < y))
            sd = st.stdev(pc) if len(pc) > 1 else None
            print("      %-26s %s   mean %+.1f %% (sd %s), %s better in %d of %d" % (label, " ".join("%+.1f%%" % x for x in pc), st.mean(pc), fmt(sd), a, better, len(dl)))
    print("  order: R1+R2 wall by position in the block")
    for a in ("ours", "v1", "v2"):
        print("    %-4s %s" % (a, " | ".join("pos%d %s" % (p, fmt(mean([r["session_wall"] for r in by[a] if r["pos"] == p]), 0)) for p in (1, 2, 3))))
    nxt = NEXT_SIZE.get(size)
    if nxt:
        print("  projection for size %d (arm time = load + (N / R1 prefill tok/s) + 2 x decode time + stop; BOOTSTRAP cap 900 s):" % nxt)
        for a in ("ours", "v1", "v2"):
            rs = by[a]
            if not rs:
                continue
            load = mean([r["ready_s"] for r in rs]); pf = mean([r.get("r1_pf") for r in rs]); dec = mean([(r.get("r1_dec_s") or 0) + (r.get("r2_dec_s") or 0) for r in rs])
            stop = mean([r["stop_s"] for r in rs]) or 15
            if load and pf:
                est = load + nxt / pf + (dec or 0) + 2048 / pf + stop
                print("    %-4s about %.0f s (load %.0f, prefill %.0f tok/s, decode %.0f s)%s" % (a, est, load, pf, dec or 0, "  > 900 s: needs the S3.7 thresholds" if est > 840 else ""))

if CSV:
    cols = ["name", "size", "block", "pos", "arm", "valid", "r1_in", "r1_cached", "r1_out", "r1_ttft", "r1_pf", "r1_dec", "r2_in", "r2_cached", "r2_out", "r2_ttft", "r2_pf", "r2_dec",
            "session_wall", "ms_round", "ms_round_r1", "ms_round_r2", "tok_round", "engine_prefill_tok_s", "ready_s", "stop_s", "sm_mhz", "mem_mhz", "power_mean", "power_max",
            "limit_min", "limit_max", "limit_mean", "temp_max", "p0_share", "pcap_share", "vram_peak", "peak_ws_gib", "peak_private_gib", "min_avail_gib", "pre_scheme", "pre_ac",
            "pre_limit", "post_scheme", "post_ac", "post_limit", "guard_exit", "wd_outcome", "samples_good", "samples_missing", "thresholds_source"]
    with open(CSV, "w", encoding="utf-8") as f:
        f.write(",".join(cols + ["why"]) + "\n")
        for r in runs:
            f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + ',"' + "; ".join(r["why"]).replace('"', "'") + '"\n')
    print("\ncsv:", CSV)
