#!/usr/bin/env python3
"""Model quality gate report (docs/quality-gate.md): Original vs port, with the Original's own envelope.

usage: q_analyze.py QUALITY_DIR [--md OUT.md] [--json OUT.json]

QUALITY_DIR (default ~/work/gpu-runs/quality) holds cases/ (token paths), runs/<label>/ written by the 99x-quality-*.sh jobs.
Everything is computed from the logged top-k log-probabilities; nothing here runs a model.
Definitions (per position, generated region = rows that predict a generated token):
  dmax    max over the tokens present in BOTH top-k lists of |lp_a - lp_b|        (nats)
  flip    argmax differs; its Original margin is top1-top2 of the reference engine's row (nats)
"""
import json, os, sys, glob, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_lib import *

def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"

def gen_range(meta, name, total):
    n_prompt = meta[name]["n_prompt"]
    return n_prompt - 1, total - 2          # rows predicting generated tokens: last prompt token .. second to last token

class Q:
    def __init__(self, d):
        self.d = d
        self.cases = os.path.join(d, "cases")
        self.meta = json.load(open(os.path.join(self.cases, "meta.json")))
        self.paths = {n: load_case(self.cases, n) for n in self.meta}
        self.reads = {}                 # run -> {label: (case, keys, rows)}
        for rd in sorted(glob.glob(os.path.join(d, "runs", "*"))):
            if os.path.exists(os.path.join(rd, "logpos")) and os.path.exists(os.path.join(rd, "reqs.txt.names")):
                try: self.reads[os.path.basename(rd)] = orig_reads(rd, self.cases)
                except Exception as e: print("skip", rd, e, file=sys.stderr)
        self.ports = {}                 # run -> parsed runs
        for pl in sorted(glob.glob(os.path.join(d, "runs", "*", "port.log"))):
            self.ports[os.path.basename(os.path.dirname(pl))] = parse_port_log(pl)

    def path_rows(self, run, case, keys=None, k=0):
        """Rows of the k-th read of `case` (with the given key list, [] = no keys) in an Original run."""
        want = [s for s in self.reads.get(run, {}).items() if s[1][0] == case and s[1][1] == (keys or [])]
        return want[k][1][2] if len(want) > k else None

def stats_over(q, ref_run, ref_keys, other_get, cases, region="gen"):
    rows = []
    for c in cases:
        ref = q.path_rows(ref_run, c, ref_keys)
        oth = other_get(c)
        if ref is None or oth is None: continue
        total = len(q.paths[c]); lo, hi = gen_range(q.meta, c, total)
        if region == "gen": rows += [dict(r, case=c) for r in compare(ref, oth, lo, hi)]
        else: rows += [dict(r, case=c) for r in compare(ref, oth, 0, lo - 1)]
    return rows

def row_line(label, s):
    return f"| {label} | {s['n']} | {fmt(s['median'])} | {fmt(s['p90'])} | {fmt(s['p99'])} | {fmt(s['max'])} | {s['flips']} | {', '.join(map(str, s['flip_margins'])) or '-'} | {fmt(s['mean_d_target'], 4)} |"

HEAD = "| arm | rows | median dmax | p90 | p99 | max | flips | Original margin at each flip | mean d(target) |\n|---|---|---|---|---|---|---|---|---|"

def main(argv):
    d = os.path.expanduser(argv[0]) if argv else os.path.expanduser("~/work/gpu-runs/quality")
    md_out = argv[argv.index("--md") + 1] if "--md" in argv else None
    json_out = argv[argv.index("--json") + 1] if "--json" in argv else None
    q = Q(d); out = []; result = {}
    O = [f"O{i}" for i in range(6)]
    ref_run = "R1-static"
    out.append(f"# Quality gate analysis ({d})\n")
    out.append(f"Original runs with reads: {', '.join(q.reads)}; port runs: {', '.join(q.ports)}\n")

    # ---- A. the Original's own envelope on its own paths O0..O5 ------------------------------------------
    out.append("## A. Original vs Original (teacher-forced reads of the Original's own pass-0 paths, generated region)\n")
    out.append(HEAD)
    env = {}
    def arm(label, run, keys, k=0):
        rows = stats_over(q, ref_run, [], lambda c: q.path_rows(run, c, keys, k), O)
        if rows: env[label] = summary(rows); out.append(row_line(label, env[label]))
        return rows
    if ref_run in q.reads:
        arm("R1 repeated in the same process (same config)", ref_run, ["pcie_frac=0.55"])
        arm("R1 with pcie_frac=0 (request key)", ref_run, ["pcie_frac=0"])
    for run, text in [("R2-nearcpu", "expert tier 2 slots/layer (near-CPU experts)"), ("R3-spec2", "verify window --spec 2"),
                      ("R4-adaptive", "adaptive tier, first reads"), ("R6-numbin", "numerics-orig build")]:
        if run in q.reads: arm(f"{run}: {text}", run, [])
    if "R4-adaptive" in q.reads:
        arm("R4-adaptive: repeat 1 of O0..O5", "R4-adaptive", ["pcie_frac=0.55"], 0)
        arm("R4-adaptive: repeat 2 of O0..O5", "R4-adaptive", ["pcie_frac=0.55"], 1)
    out.append("")

    # ---- E. KAR vs GGUF PLE ---------------------------------------------------------------------------
    if "R5-gguf" in q.reads:
        out.append("## E. KAR level-2 PLE vs GGUF PLE in the Original (same reads, static tier)\n")
        out.append(HEAD)
        allc = sorted(q.meta)
        for label, cs in [("O0..O5 (Original paths)", O), ("all 17 paths", allc)]:
            rows = stats_over(q, ref_run, [], lambda c: q.path_rows("R5-gguf", c, []), cs)
            if rows:
                s = summary(rows); out.append(row_line("GGUF PLE vs KAR L2: " + label, s))
                result["kar_vs_gguf_" + label] = s
        nll = {}
        for run in (ref_run, "R5-gguf"):
            v = []
            for c in O:
                rows = q.path_rows(run, c, [])
                if rows is None: continue
                lo, hi = gen_range(q.meta, c, len(q.paths[c]))
                v += [-rows[p].lp_target for p in range(lo, hi + 1) if p in rows]
            nll[run] = (statistics.mean(v), len(v)) if v else None
        out.append(f"\nMean NLL of the Original's own tokens (O0..O5 generated region): KAR L2 {nll.get(ref_run)}, GGUF {nll.get('R5-gguf')} (nats/token, rows).\n")
    open_md = "\n".join(out)
    print(open_md)
    if md_out: open(md_out, "w").write(open_md + "\n")
    if json_out: json.dump({"envelope": env, **result}, open(json_out, "w"), indent=1, default=str)

if __name__ == "__main__":
    main(sys.argv[1:])
