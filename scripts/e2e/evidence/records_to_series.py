#!/usr/bin/env python3
"""Turns a directory of END_TO_END records (STRA-246 schema v1) into the series.json that series_eval.py reads (STRA-290).

The validity of every pair (E2) is decided by validity.py (STRA-312) and only imported here; this file derives nothing about validity. It adds
the three aggregates of E7(d) per arm, the arm position / predecessor of E1, and the per-pair build id and cache state that series_eval.py
checks for mixing (E1, E6).

Stdlib only, Python >= 3.9. Offline. Writes nothing unless --out is given (run roots live outside Git).

  records_to_series.py --records <dir> --schedule <schedule.json> --ledger <ledger.jsonl> --machine laptop|server
                       [--n N] [--rows-coincide] [--out series.json]

Metrics per arm (E7 d): wall_norm = metrics.wall_norm_s; ttft_sum = sum of the per-turn ttft_s; decode_tps = total output tokens / total decode
time, decode time of a turn = wall_s - ttft_s (never a mean of per-turn rates).
N defaults to schedule.n_pairs and can be raised with --n (E1: N is raised, never lowered). rows_coincide is true when --rows-coincide is given,
when the schedule says so, or when the schedule's arms have no vanilla_noskip (two-arm blocks, E4 applies once).
Exit codes are those of validity.py: 0 result produced, 2 ledger/manifest refusal, 3 malformed input.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import validity  # noqa: E402  (STRA-312; imported, never re-derived)

Malformed = validity.Malformed


def build_id_string(rec):
    """One comparable string for the frozen build id (commit, target triple, feature set, shipped profile hash)."""
    b = rec.get("ours_build_id_frozen")
    if not isinstance(b, dict):
        return None
    try:
        return "%s|%s|%s|%s" % (b["commit"], b["target_triple"], "+".join(sorted(b["cargo_features"])), b["profile_value_sha256"][:16])
    except (KeyError, TypeError):
        return None


def record_metrics(rec, run_id):
    m = rec.get("metrics")
    if not isinstance(m, dict) or not isinstance(m.get("turns"), list) or not m["turns"]:
        raise Malformed("record %s has no metrics.turns" % run_id)
    try:
        wall_norm = float(m["wall_norm_s"])
        ttft_sum = sum(float(t["ttft_s"]) for t in m["turns"])
        decode_time = sum(float(t["wall_s"]) - float(t["ttft_s"]) for t in m["turns"])
        tokens = sum(int(t["output_tokens"]) for t in m["turns"])
    except (KeyError, TypeError, ValueError) as exc:
        raise Malformed("record %s: metrics incomplete (%s)" % (run_id, exc))
    if wall_norm <= 0 or ttft_sum <= 0 or decode_time <= 0 or tokens <= 0:
        raise Malformed("record %s: wall_norm, TTFT sum, decode time and output tokens must be positive" % run_id)
    return {"wall_norm": wall_norm, "ttft_sum": ttft_sum, "decode_tps": tokens / decode_time}


def build_series(records, sched, last, machine, n_override=None, rows_coincide=False):
    derived = validity.derive_pairs(records, sched, last, machine)
    by_number = {}
    for rid, line in last.items():
        if rid in records:
            by_number.setdefault(validity._pair_number(line), {})[line.get("arm")] = (rid, records[rid])
    n_reg = n_override if n_override is not None else sched.get("n_pairs")
    if not isinstance(n_reg, int) or isinstance(n_reg, bool) or n_reg < 2:
        raise Malformed("N must be an integer >= 2 (schedule.n_pairs or --n)")
    arms = list(sched["arms"])
    coincide = bool(rows_coincide or sched.get("rows_coincide") is True or "vanilla_noskip" not in arms)
    pairs = []
    for p in derived["pairs"]:
        recs = by_number.get(p["pair"], {})
        entry = {"pair": p["pair"], "valid": p["valid"], "reasons": p["reasons"], "event": p["event"]}
        ours = recs.get("ours")
        ids = [build_id_string(r) for _, r in ([ours] if ours else [])]
        if ids and ids[0] is not None:
            entry["ours_build_id"] = ids[0]
        states = sorted(set(str((r.get("cache") or {}).get("state")) for _, r in recs.values()))
        if states:
            entry["cache_state"] = "|".join(states)  # an arm with another state makes the pair a mixed one: series_eval.py refuses it
        arm_ids = [(arm, r.get("arm_identity") or {}) for arm, (_, r) in sorted(recs.items())]
        entry["position"] = dict((a, i["position"]) for a, i in arm_ids if "position" in i)
        entry["predecessor"] = dict((a, (None if i.get("predecessor_arm") in (None, "none") else i["predecessor_arm"]))
                                    for a, i in arm_ids if "predecessor_arm" in i)
        entry["arms"] = {}
        for arm, (rid, rec) in sorted(recs.items()):
            try:
                entry["arms"][arm] = record_metrics(rec, rid)
            except Malformed:
                if p["valid"]:
                    raise
        pairs.append(entry)
    states = sorted(set(e["cache_state"] for e in pairs if "cache_state" in e))
    builds = sorted(set(e["ours_build_id"] for e in pairs if "ours_build_id" in e))
    return {
        "machine": machine,
        "ours_build_id": builds[0] if len(builds) == 1 else None,
        "cache_state": states[0] if len(states) == 1 else None,
        "schedule_hash": validity.schedule_hash(sched),
        "N": n_reg,
        "rows_coincide": coincide,
        "invalid_rate": derived["invalid_rate"],
        "pairs": pairs,
    }


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write("%s: error: %s\n" % (self.prog, message))
        raise SystemExit(3)


def main(argv=None):
    parser = _Parser(prog="records_to_series.py", description="records directory -> series.json (STRA-290)")
    parser.add_argument("--records", required=True)
    parser.add_argument("--schedule", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--machine", required=True, choices=["laptop", "server"])
    parser.add_argument("--n", type=int, default=None, help="N valid pairs of the series (default: schedule n_pairs)")
    parser.add_argument("--rows-coincide", action="store_true")
    parser.add_argument("--out", help="also write series.json here (run roots outside Git)")
    args = parser.parse_args(argv)
    try:
        sched = validity._load_json(args.schedule, "schedule")
        records = validity.read_records(args.records)
        last, _ = validity.read_ledger(args.ledger)
        series = build_series(records, sched, last, args.machine, args.n, args.rows_coincide)
        text = json.dumps(series, indent=2, allow_nan=False) + "\n"
        sys.stdout.write(text)
        if args.out:
            with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        return 0
    except validity.Refusal as exc:
        sys.stderr.write("REFUSED (ledger/manifest): %s\n" % exc)
        sys.stdout.write(json.dumps({"manifest_ok": False, "run_ids": exc.names}) + "\n")
        return 2
    except Malformed as exc:
        sys.stderr.write("MALFORMED INPUT: %s\n" % exc)
        return 3


if __name__ == "__main__":
    sys.exit(main())
