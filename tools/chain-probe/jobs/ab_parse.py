#!/usr/bin/env python3
"""Parse the log of a chain A/B job (9c5-*): per arm and pass the decode tok/s of the requests of 100+ tokens (decode-parity's metric) and the
greedy ids per corpus request; prints the paired table and whether the ids of the arms of each repetition are identical.
  python3 ab_parse.py JOB.log
"""
import re
import sys
import statistics
import collections

arms = collections.OrderedDict()
cur = None
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"=== port (chain-\w+-\d+):", line)
    if m:
        cur = m.group(1)
        arms[cur] = {"ids": {}, "rate": collections.defaultdict(list), "tok": collections.defaultdict(float), "ms": collections.defaultdict(float)}
        continue
    if cur is None:
        continue
    m = re.search(r"DBG corpus (\d+) output(?: pass=(\d+))? \((\d+) tokens, rounds (\d+)\): (.*)$", line)
    if m:
        arms[cur]["ids"][(int(m.group(1)), int(m.group(2) or 0))] = m.group(5).strip()
        continue
    m = re.search(r"DBG timing corpus (\d+) pass (\d+): prompt ([\d.]+) ms, decode ([\d.]+) ms, produced (\d+), decode ([\d.]+) tok/s", line)
    if m:
        idx, p, dec_ms, produced = int(m.group(1)), int(m.group(2)), float(m.group(4)), int(m.group(5))
        if produced >= 100:
            arms[cur]["tok"][p] += produced
            arms[cur]["ms"][p] += dec_ms
print("%-16s %12s %12s" % ("arm", "pass0 tok/s", "pass1 tok/s"))
res = {}
for a, d in arms.items():
    r = [d["tok"][p] * 1000.0 / d["ms"][p] if d["ms"][p] else float("nan") for p in (0, 1)]
    res[a] = r
    print("%-16s %12.2f %12.2f" % (a, r[0], r[1]))
for tag in sorted({a.split("-")[1] for a in arms}):
    for p in (0, 1):
        v = [res[a][p] for a in arms if a.split("-")[1] == tag]
        if v:
            print("arm %s pass %d: mean %.2f [%.2f..%.2f] n=%d" % (tag, p, statistics.mean(v), min(v), max(v), len(v)))
reps = sorted({a.rsplit("-", 1)[1] for a in arms})
for rep in reps:
    group = [a for a in arms if a.endswith("-" + rep)]
    ids = [arms[a]["ids"] for a in group]
    same = all(i == ids[0] for i in ids[1:]) and bool(ids[0])
    print("repetition %s: ids identical across arms %s (%d requests)" % (rep, same, len(ids[0]) if ids else 0))
