#!/usr/bin/env python3
"""Collect everything needed to reproduce the engine's NonFinite failures of one run (offline helper, not shipped).

    nonfinite_extract.py RUN_DIR OUT_DIR

For every `leleka-serve request failed: class=NonFinite` line of RUN_DIR/inference.log it writes OUT_DIR/failure-N/ with
  summary.json   the API's view of the request (prompt tokens, time to failure in ms, wall time), whether it was the first request
                 after the engine started, the outcomes of the two requests before it (prompt, reused, output tokens, rounds) and the
                 request after it, and the engine log lines around the failure;
  request.json   the byte-for-byte request body from RUN_DIR/bodies (when the run had the recording proxy), replayable with
                 `curl -H 'authorization: Bearer KEY' -d @request.json http://127.0.0.1:8081/v1/responses`.
The engine and API logs both hold one record per request in the same order; the API record is joined to the proxy record by time.
"""
import json
import os
import re
import shutil
import sys

ENGINE_OK = re.compile(r"engine request rid=(\S+) ptok=(\d+) ctok=(\d+) otok=(\d+) rounds=(\d+) .*?pf_ms=([\d.]+) dec_ms=([\d.]+)")
ENGINE_FAIL = re.compile(r"leleka-serve request failed: class=(\w+)")
API_START = re.compile(r"generation start: t_unix_ms=(\d+) prompt_tokens=(\d+)")
API_DONE = re.compile(r"generation done: t_unix_ms=(\d+) finish=(\w+) prompt_tokens=(\d+) reused=(\d+) generated=(\d+) prompt_ms=([\d.]+) decode_ms=([\d.]+)")
API_FAILED = re.compile(r"generation failed: (.*)")
API_LINE = re.compile(r"api request rid=(\S+) .*? ms=(\d+) ")


def lines(path):
    try:
        with open(path, errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def engine_outcomes(run):
    out = []
    for i, line in enumerate(lines(os.path.join(run, "inference.log"))):
        m = ENGINE_OK.search(line)
        if m:
            out.append({"ok": True, "line": i, "rid": m[1], "ptok": int(m[2]), "ctok": int(m[3]), "otok": int(m[4]), "rounds": int(m[5]), "pf_ms": float(m[6]), "dec_ms": float(m[7])})
            continue
        m = ENGINE_FAIL.search(line)
        if m:
            out.append({"ok": False, "line": i, "class": m[1]})
    return out


def api_requests(run):
    reqs, current = [], None
    for line in lines(os.path.join(run, "leleka-api.log")):
        m = API_START.search(line)
        if m:
            current = {"t_start_ms": int(m[1]), "prompt_tokens": int(m[2])}
            reqs.append(current)
            continue
        m = API_DONE.search(line)
        if m and current is not None:
            current.update(done=True, t_end_ms=int(m[1]), reused=int(m[4]), generated=int(m[5]))
            continue
        m = API_FAILED.search(line)
        if m and current is not None:
            current.update(done=False, error=m[1][:200])
            continue
        m = API_LINE.search(line)
        if m and current is not None:
            current["ms"] = int(m[2])
    return reqs


def proxy_records(run):
    return [json.loads(l) for l in lines(os.path.join(run, "bodies", "index.jsonl")) if l.strip()]


def main():
    run, out = sys.argv[1], sys.argv[2]
    eng, api, prox = engine_outcomes(run), api_requests(run), proxy_records(run)
    log = lines(os.path.join(run, "inference.log"))
    os.makedirs(out, exist_ok=True)
    found = 0
    for n, e in enumerate(eng):
        if e["ok"] or e.get("class") != "NonFinite":
            continue
        found += 1
        d = os.path.join(out, f"failure-{found}")
        os.makedirs(d, exist_ok=True)
        a = api[n] if n < len(api) else {}
        rec = next((p for p in prox if a and p["t_start_ms"] - 5 <= a["t_start_ms"] <= p["t_end_ms"] + 5 and p["method"] == "POST"), None)
        summary = {"engine_request_index": n, "first_request_after_engine_start": n == 0, "api": a,
                   "before": [x for x in eng[max(0, n - 2):n]], "after": eng[n + 1:n + 2], "proxy_record": rec,
                   "engine_log_excerpt": log[max(0, e["line"] - 3):e["line"] + 4]}
        with open(os.path.join(d, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        if rec:
            src = os.path.join(run, "bodies", f"req-{rec['n']:06d}.json")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(d, "request.json"))
    print(f"{found} NonFinite failure(s) of {len(eng)} engine requests; written to {out}")


if __name__ == "__main__":
    main()
