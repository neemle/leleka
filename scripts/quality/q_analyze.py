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
        for f in glob.glob(os.path.join(self.cases, "B*.ids")):      # batched-prompt reads: prompt i + its first generated tokens
            n = os.path.basename(f)[:-4]
            if n[1:].isdigit() and f"O{n[1:]}" in self.meta: self.meta[n] = dict(self.meta[f"O{n[1:]}"], source="batched-prompt read")
        self.paths = {n: load_case(self.cases, n) for n in self.meta}
        self.reads = {}                 # run -> {label: (case, keys, rows)}
        for rd in sorted(glob.glob(os.path.join(d, "runs", "*"))):
            if os.path.exists(os.path.join(rd, "logpos")) and os.path.exists(os.path.join(rd, "reqs.txt.names")):
                try: self.reads[os.path.basename(rd)] = orig_reads(rd, self.cases)
                except Exception as e: print("skip", rd, e, file=sys.stderr)
        self.ports = {}                 # run -> parsed runs
        for pl in sorted(glob.glob(os.path.join(d, "runs", "*", "port.log"))):
            runs = parse_port_log(pl)
            if runs: self.ports[os.path.basename(os.path.dirname(pl))] = runs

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
    f = lambda k, m: fmt(s[k][m])
    return (f"| {label} | {s['n']} | {f('dmax','median')} / {f('dmax','p99')} / {f('dmax','max')} | "
            f"{f('d_top1','median')} / {f('d_top1','p99')} / {f('d_top1','max')} | {f('d_target','p99')} | "
            f"{s['flips']} ({s['flips'] / max(s['n'], 1) * 100:.1f}%) | {', '.join(map(str, s['flip_margins'])) or '-'} |")

HEAD = ("| arm | rows | dmax16 med / p99 / max | d_top1 med / p99 / max | d_target p99 | argmax flips | reference margin at each flip |\n"
        "|---|---|---|---|---|---|---|")


def out_sequences(path):
    """Generated tokens per request of an Original out.txt (T lines up to each DONE) and its stop reason."""
    seqs, cur = [], []
    for line in open(path, errors="replace"):
        if line.startswith("T "): cur.append(int(line.split()[1]))
        elif line.startswith("DONE"): seqs.append((cur, line.split()[5] if len(line.split()) > 5 else "?")); cur = []
    return seqs

def first_diff(a, b):
    n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
    if n is not None: return str(n)
    return "=" if len(a) == len(b) else f"len {len(a)}/{len(b)}"

def free_requests(q, run):
    """{(prompt, rep): tokens} of the free requests of an Original run (labels `free:p:rep`)."""
    names = [n for n in open(os.path.join(q.d, "runs", run, "reqs.txt.names")).read().split(chr(10)) if n]
    seqs = out_sequences(os.path.join(q.d, "runs", run, "out.txt"))
    out = {}
    for n, (toks, why) in zip(names, seqs):
        if n.startswith("free:"):
            _, p, rep = n.split(":"); out[(int(p), int(rep))] = (toks, why)
    return out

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

    # ---- A2. prompt path: batched prompt read vs the windows-read reference ---------------------------------
    brows = []
    for i in range(5):
        run = f"B{i}-batched"
        if run in q.reads and f"B{i}" in q.meta:
            ref = q.path_rows(ref_run, f"O{i}", []); oth = q.path_rows(run, f"B{i}", [])
            if ref and oth:
                lo = q.meta[f"O{i}"]["n_prompt"] - 1
                brows += [dict(r, case=f"O{i}") for r in compare(ref, oth, lo, len(q.paths[f"B{i}"]) - 2)]
    if brows:
        env["prompt read batched vs through windows (prompts 0-4, first <=40 generated tokens)"] = summary(brows)
        out.append(row_line("prompt read batched vs through windows (prompts 0-4, first <=40 generated tokens)", env["prompt read batched vs through windows (prompts 0-4, first <=40 generated tokens)"]))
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

    # ---- S. greedy sequences: first differing token index against the Original's job-809 pass 0 ------------
    base = q.paths and {i: q.paths[f"O{i}"][q.meta[f"O{i}"]["n_prompt"]:] for i in range(6)}
    arms = {}
    for run in sorted(q.reads):
        fr = free_requests(q, run)
        for rep in sorted({k[1] for k in fr}):
            arms[f"{run}" + (f" set {rep}" if rep else "")] = {p: fr[(p, rep)][0] for p in range(6) if (p, rep) in fr}
    oph = os.path.expanduser("~/work/gpu-runs/round-profile")
    for tag in ("orig-ph", "orig-dec-A", "orig-dec-A35", "orig-dec-AD", "orig-dec-AU", "orig-dec-S", "orig-dec-SP"):
        f = os.path.join(d, "external", tag + ".out") if os.path.exists(os.path.join(d, "external", tag + ".out")) else os.path.join(oph, tag, "out.txt")
        if os.path.exists(f):
            s = out_sequences(f)
            arms[tag + " pass 0"] = {p: s[2 * p][0] for p in range(6)}; arms[tag + " pass 1"] = {p: s[2 * p + 1][0] for p in range(6)}
    out.append("## S. Original greedy sequences: first differing token index vs the job-809 pass 0 ('=' identical)" + chr(10))
    out.append("| Original arm | " + " | ".join(f"p{i}" for i in range(6)) + " |" + chr(10) + "|---|" + "---|" * 6)
    for arm, seqs in arms.items():
        out.append(f"| {arm} | " + " | ".join(first_diff(base[p], seqs[p]) if p in seqs else "-" for p in range(6)) + " |")
    out.append("")
    import q_port
    if q.ports:
        per = q_port.port_vs_original(q, out, result, ref_run, HEAD, row_line)
        q_port.per_prompt(q, out, per, row_line, HEAD)
        q_port.port_envelope(q, out, result, HEAD, row_line)
        q_port.batched_reference(q, out, result, HEAD, row_line)
        q_port.divergence(q, out, ref_run)
        q_port.eos_section(q, out, ref_run)
        q_port.verdict(q, out, env, result)
        q_port.pooled(q, out, result, ref_run)
    q_port.long_section(q, out, result)
    q_port.retrieval_section(q, out, result)
    open_md ="\n".join(out)
    print(open_md)
    if md_out: open(md_out, "w").write(open_md + "\n")
    if json_out: json.dump({"envelope": env, **result}, open(json_out, "w"), indent=1, default=str)

if __name__ == "__main__":
    main(sys.argv[1:])
