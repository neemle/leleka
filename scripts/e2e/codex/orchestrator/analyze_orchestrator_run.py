#!/usr/bin/env python3
"""Analyse one orchestrator sub-agent cell of the Codex smoke job (TEST TOOLING, stdlib only, read-only on the run).

    analyze_orchestrator_run.py RUN_DIR/LEL CELL_NAME [--json OUT.json]

Reads <RUN>/<CELL>/{cell.json, codex-events.jsonl, engine-slice.log, proxy/rounds.jsonl, proxy/rounds/*.resp.sse.gz} and
<RUN>/stack/{requests.log, api.log, log-offsets.txt}. Prints markdown: the cell outcome, the agents and their request counts, one table row per model
request (gateway view from the proxy, queue wait and TTFT from the API log, cached tokens, prefix switch and import cost from the engine log), the
histogram of concurrently open requests, the tool-call integrity check and the Codex command failures.
"""
import argparse
import collections
import gzip
import json
import os
import re
from datetime import datetime, timezone


def jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def utc_ms(text):
    return int(datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp() * 1000)


def load_rounds(cell_dir):
    rounds = [r for r in jsonl(os.path.join(cell_dir, "proxy", "rounds.jsonl")) if r.get("round")]
    return sorted(rounds, key=lambda r: r["t_start_unix_ms"])


def sse_items(path):
    """The output items (output_item.done) of one stored response, plus the terminal event type."""
    if not os.path.exists(path):
        return [], None
    text = gzip.open(path, "rb").read().decode("utf-8", errors="replace")
    items, terminal = [], None
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            d = json.loads(line[5:].strip())
        except ValueError:
            continue
        if d.get("type") == "response.output_item.done":
            items.append(d.get("item") or {})
        elif d.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            terminal = d["type"]
    return items, terminal


def declared_tools(cell_dir):
    """name -> parameter schema of every tool of the first request (namespace tools flattened as namespace.name)."""
    path = os.path.join(cell_dir, "proxy", "rounds", "%04d.req.json.gz" % 1)
    tools = {}
    for t in json.loads(gzip.open(path, "rb").read()).get("tools", []):
        if t.get("type") == "namespace":
            for x in t.get("tools", []):
                tools["%s.%s" % (t["name"], x["name"])] = x.get("parameters") or {}
        elif t.get("name"):
            tools[t["name"]] = t.get("parameters") or {}
    return tools


def check_call(item, tools):
    """-> list of problems of one function_call item (unknown tool, arguments not JSON, missing required, wrong type)."""
    name = ("%s.%s" % (item["namespace"], item["name"])) if item.get("namespace") else item.get("name")
    if name not in tools:
        return ["unknown tool %s" % name]
    try:
        args = json.loads(item.get("arguments") or "")
    except ValueError:
        return ["%s: arguments are not JSON" % name]
    if not isinstance(args, dict):
        return ["%s: arguments are not an object" % name]
    schema = tools[name]
    bad = ["%s: missing %s" % (name, k) for k in schema.get("required", []) if k not in args]
    types = {"string": str, "number": (int, float), "boolean": bool, "array": list, "object": dict}
    for k, v in args.items():
        want = (schema.get("properties", {}).get(k) or {}).get("type")
        if want in types and not isinstance(v, types[want]):
            bad.append("%s: %s is not a %s" % (name, k, want))
    return bad


def integrity(cell_dir, rounds):
    tools = declared_tools(cell_dir)
    calls, problems, terminals = collections.Counter(), [], collections.Counter()
    for r in rounds:
        items, terminal = sse_items(os.path.join(cell_dir, "proxy", "rounds", "%04d.resp.sse.gz" % r["seq"]))
        terminals[terminal or "none"] += 1
        for it in items:
            if it.get("type") == "function_call":
                calls[it.get("name")] += 1
                problems += ["round %d: %s" % (r["round"], p) for p in check_call(it, tools)]
    return {"calls": dict(calls), "problems": problems, "terminals": dict(terminals)}


def roles(rounds, events):
    """thread id -> 'root' or 'child N' (children in the order Codex reported them spawned)."""
    root = rounds[0]["req_headers"].get("thread-id") if rounds else None
    out = {root: "root"}
    for e in events:
        it = e.get("item") or {}
        if it.get("type") == "collab_tool_call" and it.get("tool") == "spawn_agent" and e.get("type") == "item.completed":
            for tid in it.get("receiver_thread_ids") or []:
                out.setdefault(tid, "child %d" % len(out))
    return out


def api_requests(stack_dir, task):
    """requests.log lines written during the cell (byte offsets recorded by the job)."""
    marks = [l.split() for l in open(os.path.join(stack_dir, "log-offsets.txt")) if l.startswith(task + " ")]
    start, end = [int(m[1]) for m in marks if m[-1] == "start"][-1], [int(m[1]) for m in marks if m[-1] == "end"][-1]
    data = open(os.path.join(stack_dir, "requests.log"), "rb").read()[start:end].decode("utf-8", errors="replace")
    return [d for d in (json.loads(l) for l in data.splitlines() if l.startswith("{")) if d.get("ev") == "request"]


def engine_requests(cell_dir):
    """Engine log slice -> {rid: {prefix fields, engine JSON}} (the 'prefix request' line precedes the JSON line of its request)."""
    out, pending = {}, {}
    for line in open(os.path.join(cell_dir, "engine-slice.log"), encoding="utf-8", errors="replace"):
        m = re.match(r"leleka-serve prefix request: n=(\d+) hit=(\w+) resume=(\d+) switched=(\w+) .*?import_ms=([\d.]+)", line)
        if m:
            pending = {"n": int(m[1]), "hit": m[2], "resume": int(m[3]), "switched": m[4] == "true", "import_ms": float(m[5])}
        elif line.startswith("{") and '"ev":"request"' in line:
            d = json.loads(line)
            out[d["rid"]] = {**pending, **d}
            pending = {}
    return out


def join_requests(rounds, api, engine):
    """Attach the API log record (by token counts and nearest end time) and the engine record (by rid) to every proxy round."""
    free = list(api)
    for r in rounds:
        resp = r.get("resp") or {}
        key = (resp.get("input_tokens"), resp.get("output_tokens"))
        cands = [a for a in free if (a.get("ptok"), a.get("otok")) == key]
        a = min(cands, key=lambda x: abs(utc_ms(x["ts"]) - r["t_end_unix_ms"]), default=None)
        if a:
            free.remove(a)
        r["api"], r["eng"] = a, (engine.get(a["rid"]) if a else None)
    return rounds


def concurrency(rounds):
    """Seconds spent with k requests open at the proxy (k = 0 is time between requests inside the span)."""
    marks = sorted([(r["t_start_unix_ms"], 1) for r in rounds] + [(r["t_end_unix_ms"], -1) for r in rounds])
    hist, open_n, last = collections.Counter(), 0, marks[0][0]
    for t, d in marks:
        hist[open_n] += (t - last) / 1000.0
        open_n, last = open_n + d, t
    return dict(sorted(hist.items()))


def command_failures(events):
    done = [(e.get("item") or {}) for e in events if e.get("type") == "item.completed"]
    cmds = [i for i in done if i.get("type") == "command_execution"]
    return len(cmds), [i for i in cmds if i.get("exit_code") not in (0, None)]


def row(r, t0, role):
    a, e = r.get("api") or {}, r.get("eng") or {}
    return "| %d | %s | %.1f | %.1f | %.1f | %s | %s | %s | %s | %s | %s | %s |" % (
        r["round"], role, (r["t_start_unix_ms"] - t0) / 1000, (r["t_end_unix_ms"] - t0) / 1000, (r["t_end_unix_ms"] - r["t_start_unix_ms"]) / 1000,
        a.get("q_ms", "?"), a.get("ttft_ms", "?"), (r.get("resp") or {}).get("input_tokens"), e.get("ctok", "?"), (r.get("resp") or {}).get("output_tokens"),
        "%s/%s" % (e.get("switched", "?"), e.get("import_ms", "?")), ",".join(i.get("name") or i["type"] for i in (r.get("resp") or {}).get("items", [])))


def render(cell_dir, rounds, events, names, integ):
    cj = json.load(open(os.path.join(cell_dir, "cell.json")))
    t0 = rounds[0]["t_start_unix_ms"]
    out = ["cell %s: wall %.1f s, termination %s, accepted %s, codex rc %s" % (cj["task"], cj["wall_s"], cj["termination"], cj["accepted"], cj["codex_rc"]), ""]
    per = collections.Counter(names.get(r["req_headers"].get("thread-id"), "?") for r in rounds)
    out += ["requests per agent: %s" % dict(per), "tool calls: %s" % integ["calls"], "response terminals: %s" % integ["terminals"],
            "tool-call problems: %s" % (integ["problems"] or "none"), "", "concurrently open requests (seconds): %s" % {k: round(v, 1) for k, v in concurrency(rounds).items()}, ""]
    n_cmd, bad = command_failures(events)
    out += ["commands run %d, non-zero exit %d" % (n_cmd, len(bad)), ""]
    out += ["| # | agent | start s | end s | dur s | queue ms | ttft ms | prompt tok | cached | out tok | switched/import ms | output |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [row(r, t0, names.get(r["req_headers"].get("thread-id"), "?")) for r in rounds]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant_dir")
    ap.add_argument("cell")
    ap.add_argument("--json")
    a = ap.parse_args()
    cell_dir = os.path.join(a.variant_dir, a.cell)
    task = json.load(open(os.path.join(cell_dir, "cell.json")))["task"]
    rounds, events = load_rounds(cell_dir), jsonl(os.path.join(cell_dir, "codex-events.jsonl"))
    api = api_requests(os.path.join(a.variant_dir, "stack"), task)
    join_requests(rounds, api, engine_requests(cell_dir))
    integ = integrity(cell_dir, rounds)
    print(render(cell_dir, rounds, events, roles(rounds, events), integ))
    if a.json:
        json.dump({"rounds": rounds, "integrity": integ, "concurrency": concurrency(rounds)}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
