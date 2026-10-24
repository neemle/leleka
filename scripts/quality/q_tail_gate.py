#!/usr/bin/env python3
"""Agreement gate of the request-end prefix checkpoints (docs/prefix-cache.md, "Request-end checkpoints").

Input: the full log of the replay smoke run with LELEKA_REPLAY_FORCE=1, LELEKA_TRACE_LOGPROBS=16, LELEKA_BRINGUP_TRACE=1 and
LELEKA_REPLAY_ARMS=G=off,P=prompt,R=reply (arm index = "pass" of the corpus markers), and the capture directory the replay read.
Every request of every arm decodes along the same recorded path; arm G (grid nodes only, an exact full read apart from the chunk
cut) is the reference. For each other arm the per-position deviation of the top-16 log-probabilities is summarised and judged
against the Original's own envelope (docs/quality-gate.md section 1). Offline analysis only; no runtime use.

usage: q_tail_gate.py REPLAY_LOG CAPTURE_DIR [--ref 0]
"""
import glob, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q_lib

# tolerance = the largest deviation the Original shows against its own reference (docs/quality-gate.md)
TOL = {"d_top1_p99": 0.22, "d_top1_max": 0.43, "flip_rate": 0.028}


def load_truth(capture_dir):
    truths = []
    for path in sorted(glob.glob(os.path.join(capture_dir, "req-*.json"))):
        doc = json.load(open(path))
        truths.append((doc["prompt_ids"], doc["generated_ids"]))
    return truths


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ref_pass = int(sys.argv[sys.argv.index("--ref") + 1]) if "--ref" in sys.argv else 0
    if "--ref" in sys.argv:
        args.remove(str(ref_pass))
    log, capture = args[0], args[1]
    truths = load_truth(capture)
    runs = q_lib.parse_port_log(log)
    by = {}
    for run in runs:
        if run["forced"]:
            by.setdefault(run["index"], {})[run["pass"]] = run
    passes = sorted({p for d in by.values() for p in d})
    print(f"requests with rows: {len(by)} of {len(truths)}; arms (passes): {passes}; reference pass {ref_pass}")
    verdict = True
    for other in passes:
        if other == ref_pass:
            continue
        rows, bad = [], []
        for n, arms in sorted(by.items()):
            if ref_pass not in arms or other not in arms or n >= len(truths):
                continue
            prompt, generated = truths[n]
            path = list(prompt) + list(generated)
            first = len(prompt) - 1
            ref = q_lib.valid_rows(arms[ref_pass]["windows"], path)
            oth = q_lib.valid_rows(arms[other]["windows"], path)
            res = q_lib.compare(ref, oth, first_pos=first)
            for r in res:
                r["case"] = n
            rows.extend(res)
            worst = max((r["d_top1"] for r in res if not math.isnan(r["d_top1"])), default=0.0)
            if worst > TOL["d_top1_max"]:
                bad.append((n, round(worst, 3), len(res)))
        s = q_lib.summary(rows)
        flip_rate = s["flips"] / s["n"] if s["n"] else float("nan")
        ok = (s["n"] > 0 and s["d_top1"]["p99"] <= TOL["d_top1_p99"] and s["d_top1"]["max"] <= TOL["d_top1_max"] and flip_rate <= TOL["flip_rate"])
        verdict = verdict and ok
        print(f"\narm pass {other} vs reference: rows {s['n']}")
        print(f"  d_top1  median {s['d_top1']['median']:.4f}  p99 {s['d_top1']['p99']:.4f}  max {s['d_top1']['max']:.4f}   (tolerance p99 <= {TOL['d_top1_p99']}, max <= {TOL['d_top1_max']})")
        print(f"  dmax16  median {s['dmax']['median']:.4f}  p99 {s['dmax']['p99']:.4f}  max {s['dmax']['max']:.4f}")
        print(f"  argmax flips {s['flips']} ({100 * flip_rate:.2f}%, tolerance {100 * TOL['flip_rate']:.1f}%); margins at the flips: {s['flip_margins'][:12]}")
        if bad:
            print(f"  requests with d_top1 above the tolerance (request, worst, rows): {bad[:10]}")
        print("  VERDICT:", "PASS" if ok else "FAIL")
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
