#!/usr/bin/env python3
"""Per-arm summary of windowpolicy-replay.sh: REPLAY PASS lines (warm-up pass discarded), tokens / decode time / rounds summed over the passes of an arm,
the per-pass tok/s, and the paired difference to the first arm of every repetition.   usage: windowpolicy-replay-summary.py <replay.full>"""
import re, statistics as st, sys

passes = []
for ln in open(sys.argv[1], errors="replace"):
    m = re.match(r"REPLAY PASS (\d+) (\S+) arm=(\S+) requests=(\d+) weighted_decode_tok_s=([\d.]+) \(tokens (\d+) / decode ([\d.]+) s\) rounds=(\d+)", ln)
    if m:
        n, lab, arm, _, tps, tok, sec, rounds = m.groups()
        passes.append(dict(n=int(n), lab=lab, arm=arm, tps=float(tps), tok=int(tok), sec=float(sec), rounds=int(rounds)))
rows = [p for p in passes if p["lab"] != "warm"]
arms = []
for p in rows:
    if p["arm"] not in arms:
        arms.append(p["arm"])
print("passes %d (+%d warm-up), arms %d" % (len(rows), len(passes) - len(rows), len(arms)))
print("%-34s %3s %9s %8s %9s %9s  per-pass tok/s" % ("arm", "n", "tok/s", "sd", "tok/round", "ms/round"))
by = {}
for a in arms:
    v = [p for p in rows if p["arm"] == a]
    by[a] = v
    tps = [p["tps"] for p in v]
    tok, sec, rd = sum(p["tok"] for p in v), sum(p["sec"] for p in v), sum(p["rounds"] for p in v)
    print("%-34s %3d %9.2f %8.2f %9.3f %9.3f  %s" % (a, len(v), tok / sec, st.pstdev(tps) if len(tps) > 1 else 0.0, tok / rd, 1000 * sec / rd, " ".join("%.1f" % x for x in tps)))
ref = arms[0]
print("\npaired against %s (same repetition, same forced text): mean difference tok/s (se), arms better in n of N" % ref)
reps = sorted({p["lab"] for p in rows})
for a in arms[1:]:
    d = []
    for r in reps:
        x = [p for p in by[a] if p["lab"] == r]
        y = [p for p in by[ref] if p["lab"] == r]
        if x and y:
            d.append(x[0]["tps"] - y[0]["tps"])
    if len(d) > 1:
        print("%-34s %+7.2f (se %.2f)  %d of %d   [%s]" % (a, st.mean(d), st.stdev(d) / len(d) ** 0.5, sum(1 for z in d if z > 0), len(d), " ".join("%+.1f" % z for z in d)))
