#!/usr/bin/env python3
"""Agent-load report of one arm: decode/prefill speed by context size, prefix reuse, MTP acceptance, time split (offline helper).

    agentic_report.py RUN_DIR [--json OUT.json]

Reads, from RUN_DIR (written by run-q4-agentic.sh and hrms_driver.py):
  inference.log      one `engine request rid= ptok= ctok= otok= rounds= tok_per_round= pf_ms= dec_ms=` line per request, and with
                     LELEKA_SPEC_STATS=1 one `DBG spec-stats ... accepted=A/O` line per request (same order);
  leleka-api.log     one `generation done: t_unix_ms= finish= prompt_tokens= reused= generated= ...` line per request
                     (LELEKA_LOG_LEGACY=1 or stderr in a file) and `generation failed:` lines;
  codex-events.jsonl the Codex JSONL events, each stamped with t_unix_ms by ts_lines.py;
  turns.jsonl        the driver's timeline (one record per `codex exec` call, with the acceptance result after it).
The engine's request lines are joined to the API's by order (the agent sends one request at a time); a pair whose token counts
differ is not joined and is counted. Nothing here is a measurement of the model's quality, only of what the run did.
"""
import json
import os
import re
import sys

BUCKETS = [(0, 8192, "0-8k"), (8192, 16384, "8-16k"), (16384, 32768, "16-32k"), (32768, 65536, "32-64k"),
           (65536, 131072, "64-128k"), (131072, 10 ** 9, "128k+")]
ENGINE = re.compile(r"engine request rid=(\S+) ptok=(\d+) ctok=(\d+) otok=(\d+) rounds=(\d+) tok_per_round=(\S+) pf_ms=([\d.]+) dec_ms=([\d.]+)")
SPEC = re.compile(r"spec-stats .*?rounds=(\d+) tokens=(\d+) .*?accepted=(\d+)/(\d+)")
API = re.compile(r"generation done: t_unix_ms=(\d+) finish=(\w+) prompt_tokens=(\d+) reused=(\d+) generated=(\d+) prompt_ms=([\d.]+) decode_ms=([\d.]+) disconnected=(\w+)")


def read_lines(run, name):
    try:
        with open(os.path.join(run, name), errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def parse_engine(lines):
    reqs, spec = [], []
    for line in lines:
        m = ENGINE.search(line)
        if m:
            reqs.append({"rid": m[1], "ptok": int(m[2]), "ctok": int(m[3]), "otok": int(m[4]), "rounds": int(m[5]),
                         "pf_ms": float(m[7]), "dec_ms": float(m[8])})
            continue
        s = SPEC.search(line)
        if s:
            spec.append({"rounds": int(s[1]), "tokens": int(s[2]), "accepted": int(s[3]), "offered": int(s[4])})
    return reqs, spec


def parse_api(lines):
    done = [{"t_ms": int(m[1]), "finish": m[2], "prompt": int(m[3]), "reused": int(m[4]), "gen": int(m[5]), "disc": m[8] == "true"}
            for m in map(API.search, lines) if m]
    failed = [l.split("generation failed:", 1)[1].strip()[:120] for l in lines if "generation failed:" in l]
    return done, failed


def join(engine, api, spec):
    """Engine records in request order, with the API's finish reason and the spec stats.

    The API writes "generation done" only for a generation that succeeded, the engine also a line for one whose answer the API
    refused afterwards (a tool call that breaks its schema); a generation whose client left may have an API record and no
    engine line. The two lists are matched in order by the prompt size, looking a few API records ahead. `api_joined` says that
    every API record of a client that stayed found its engine record; `unmatched_pairs` counts engine records without one.
    """
    out, unmatched, next_api, matched = [], 0, 0, set()
    use_spec = len(spec) == len(engine)
    for i, e in enumerate(engine):
        r = dict(e)
        found = next((k for k in range(next_api, min(next_api + 4, len(api))) if api[k]["prompt"] == e["ptok"]), None)
        if found is None:
            unmatched += 1
        else:
            r.update(finish=api[found]["finish"], t_ms=api[found]["t_ms"], disc=api[found]["disc"])
            matched.add(found)
            next_api = found + 1
        if use_spec:
            r.update(accepted=spec[i]["accepted"], offered=spec[i]["offered"])
        out.append(r)
    joined = all(k in matched or a["disc"] for k, a in enumerate(api))
    return out, {"api_joined": joined, "spec_joined": use_spec, "unmatched_pairs": unmatched}


def bucket_stats(reqs):
    rows = []
    for lo, hi, name in BUCKETS:
        rs = [r for r in reqs if lo <= r["ptok"] < hi]
        if not rs:
            continue
        fresh = sum(r["ptok"] - r["ctok"] for r in rs)
        pf = sum(r["pf_ms"] for r in rs)
        long_rs = [r for r in rs if r["otok"] >= 16]  # a short answer is dominated by the first token
        dec_tok, dec_ms = sum(r["otok"] for r in long_rs), sum(r["dec_ms"] for r in long_rs)
        offered = sum(r.get("offered", 0) for r in rs)
        row = {"bucket": name, "requests": len(rs), "prompt_tokens": sum(r["ptok"] for r in rs), "reused_tokens": sum(r["ctok"] for r in rs),
               "reuse_pct": round(100 * sum(r["ctok"] for r in rs) / max(1, sum(r["ptok"] for r in rs)), 1),
               "prefill_tok_s": round(fresh * 1000 / pf, 1) if pf > 0 and fresh > 0 else None,
               "decode_tok_s": round(dec_tok * 1000 / dec_ms, 1) if dec_ms > 0 else None, "decode_requests": len(long_rs),
               "tok_per_round": round(sum(r["otok"] for r in rs) / max(1, sum(r["rounds"] for r in rs)), 3)}
        if offered:
            row["accept_rate"] = round(sum(r.get("accepted", 0) for r in rs) / offered, 3)
        rows.append(row)
    return rows


def codex_summary(run):
    kinds, errors, commands, started = {}, [], [], {}
    tool_ms, repeats, last, run_len, max_run = 0, 0, None, 0, 0
    usage = {"input": 0, "cached": 0, "output": 0}
    first_t = last_t = None
    for line in read_lines(run, "codex-events.jsonl"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t, ts = e.get("type", "?"), e.get("t_unix_ms")
        kinds[t] = kinds.get(t, 0) + 1
        if ts:
            first_t, last_t = first_t or ts, ts
        item = e.get("item") or {}
        if t == "turn.completed":
            u = e.get("usage") or {}
            usage["input"] += u.get("input_tokens", 0)
            usage["cached"] += u.get("cached_input_tokens", 0)
            usage["output"] += u.get("output_tokens", 0)
        if t in ("error", "turn.failed"):
            errors.append(json.dumps(e)[:240])
        if item.get("type") == "command_execution":
            if t == "item.started" and ts:
                started[item.get("id")] = ts
            if t == "item.completed":
                cmd = item.get("command", "")
                commands.append({"command": cmd, "exit": item.get("exit_code")})
                if ts and item.get("id") in started:
                    tool_ms += max(0, ts - started[item.get("id")])
                run_len = run_len + 1 if cmd == last else 1
                last, max_run = cmd, max(max_run, run_len)
                if run_len == 3:
                    repeats += 1
    return {"event_kinds": kinds, "usage": usage, "commands": len(commands), "nonzero_exits": sum(1 for c in commands if c["exit"] not in (0, None)),
            "tool_ms": tool_ms, "same_command_loops": repeats, "longest_same_command_run": max_run, "error_events": errors[:10],
            "error_event_count": len(errors), "span_ms": (last_t - first_t) if first_t and last_t else None}


def turns_summary(run):
    turns = []
    for line in read_lines(run, "turns.jsonl"):
        try:
            turns.append(json.loads(line))
        except ValueError:
            pass
    return turns


FAIL_LINE = re.compile(r"leleka-serve request failed: class=(\w+)")
START_LINE = re.compile(r"generation start: t_unix_ms=(\d+) prompt_tokens=(\d+)")
MS_LINE = re.compile(r"api request rid=\S+ .*? ms=(\d+) ")


def failed_requests(run):
    """The engine's failed requests with the API's view of them (prompt tokens, ms until the failure), joined by order.

    The engine log has one outcome per request (an `engine request` line or a `request failed: class=` line) and the API log one
    `generation start` per request, in the same order."""
    outcomes = []
    for line in read_lines(run, "inference.log"):
        if ENGINE.search(line):
            outcomes.append(None)
        else:
            m = FAIL_LINE.search(line)
            if m:
                outcomes.append(m[1])
    starts, last_ms = [], {}
    for line in read_lines(run, "leleka-api.log"):
        m = START_LINE.search(line)
        if m:
            starts.append({"prompt_tokens": int(m[2])})
            continue
        m = MS_LINE.search(line)
        if m and starts:
            starts[-1]["ms"] = int(m[1])
    aligned = len(starts) == len(outcomes)
    out = []
    for n, cls in enumerate(outcomes):
        if cls is not None:
            a = starts[n] if aligned else {}
            out.append({"n": n, "class": cls, "prompt_tokens": a.get("prompt_tokens"), "ms": a.get("ms")})
    return out, len(outcomes), aligned


def failure_summary(run):
    failures, total, aligned = failed_requests(run)
    by_class, by_bucket = {}, {}
    for f in failures:
        by_class[f["class"]] = by_class.get(f["class"], 0) + 1
        for lo, hi, name in BUCKETS:
            if f["prompt_tokens"] is not None and lo <= f["prompt_tokens"] < hi:
                by_bucket[name] = by_bucket.get(name, 0) + 1
    return {"engine_requests_total": total, "engine_failures": len(failures), "by_class": by_class, "by_prompt_bucket": by_bucket,
            "joined_with_api": aligned, "failed_ms": sum(f["ms"] or 0 for f in failures), "first_failures": failures[:5]}


def build(run):
    engine, spec = parse_engine(read_lines(run, "inference.log"))
    api, failed = parse_api(read_lines(run, "leleka-api.log"))
    reqs, joined = join(engine, api, spec)
    codex = codex_summary(run)
    turns = turns_summary(run)
    wall_ms = (turns[-1].get("end_ms", 0) - turns[0].get("start_ms", 0)) if turns else codex["span_ms"]
    pf, dec = sum(r["pf_ms"] for r in reqs), sum(r["dec_ms"] for r in reqs)
    offered, accepted = sum(r.get("offered", 0) for r in reqs), sum(r.get("accepted", 0) for r in reqs)
    fin = {}
    for r in reqs:
        fin[r.get("finish", "?")] = fin.get(r.get("finish", "?"), 0) + 1
    summary = {"requests": len(reqs), "joined": joined, "api_failures": len(failed), "api_failure_causes": failed[:10], "finish_reasons": fin,
               "prompt_tokens": sum(r["ptok"] for r in reqs), "reused_tokens": sum(r["ctok"] for r in reqs),
               "output_tokens": sum(r["otok"] for r in reqs), "max_prompt_tokens": max((r["ptok"] for r in reqs), default=0),
               "rounds": sum(r["rounds"] for r in reqs), "mtp_offered": offered, "mtp_accepted": accepted,
               "mtp_accept_rate": round(accepted / offered, 3) if offered else None,
               "tok_per_round": round(sum(r["otok"] for r in reqs) / max(1, sum(r["rounds"] for r in reqs)), 3),
               "wall_ms": wall_ms, "engine_prefill_ms": round(pf), "engine_decode_ms": round(dec), "tool_ms": codex["tool_ms"],
               "other_ms": (wall_ms - pf - dec - codex["tool_ms"]) if wall_ms else None, "turns": len(turns)}
    return {"summary": summary, "failures": failure_summary(run), "buckets": bucket_stats(reqs), "codex": codex, "turns": turns, "requests": reqs}


def text(rep):
    s, out = rep["summary"], []
    out.append("== Requests: %d (api joined: %s, spec joined: %s, unmatched %d), api failures %d" %
               (s["requests"], s["joined"]["api_joined"], s["joined"]["spec_joined"], s["joined"]["unmatched_pairs"], s["api_failures"]))
    out.append("   finish reasons %s; prompt tokens %d (reused %d), output tokens %d, max prompt %d" %
               (s["finish_reasons"], s["prompt_tokens"], s["reused_tokens"], s["output_tokens"], s["max_prompt_tokens"]))
    out.append("   verify rounds %d, tokens per round %s, MTP accepted %d of %d offered (%s)" %
               (s["rounds"], s["tok_per_round"], s["mtp_accepted"], s["mtp_offered"], s["mtp_accept_rate"]))
    out.append("   wall %s ms = prefill %d + decode %d + tools %d + other %s" % (s["wall_ms"], s["engine_prefill_ms"], s["engine_decode_ms"], s["tool_ms"], s["other_ms"]))
    out.append("== By prompt size (decode over requests with >= 16 output tokens)")
    for b in rep["buckets"]:
        out.append("   %-8s n=%-4d reuse %5.1f%%  prefill %s tok/s  decode %s tok/s (%d req)  tok/round %s  accept %s" %
                   (b["bucket"], b["requests"], b["reuse_pct"], b["prefill_tok_s"], b["decode_tok_s"], b["decode_requests"], b["tok_per_round"], b.get("accept_rate")))
    f = rep["failures"]
    out.append("== Engine failures: %d of %d requests %s, by prompt size %s, %d ms spent in failed requests (api joined: %s)" %
               (f["engine_failures"], f["engine_requests_total"], f["by_class"], f["by_prompt_bucket"], f["failed_ms"], f["joined_with_api"]))
    c = rep["codex"]
    out.append("== Codex: %d commands (%d non-zero exit), %d error events, %d same-command loops (longest run %d), usage %s" %
               (c["commands"], c["nonzero_exits"], c["error_event_count"], c["same_command_loops"], c["longest_same_command_run"], c["usage"]))
    for e in c["error_events"][:5]:
        out.append("   " + e)
    for t in rep["turns"]:
        out.append("== turn %s rc=%s %.0f s milestones %s" % (t.get("turn"), t.get("rc"), (t.get("end_ms", 0) - t.get("start_ms", 0)) / 1000, t.get("acceptance", {}).get("milestones_passed")))
    return "\n".join(out)


def main():
    rep = build(sys.argv[1])
    print(text(rep))
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w") as f:
            json.dump(rep, f)


if __name__ == "__main__":
    main()
