#!/usr/bin/env python3
"""Per-request trace and session analysis of a Codex (or any) run against the stack (offline helper, not shipped).

    analyze_session.py RUN_DIR [--csv trace.csv] [--top 10]

Reads from RUN_DIR (written by run-e2e.sh / run-codex.sh):
  strata-next.log      `generation start:` / `generation done:` lines (t_unix_ms, prompt/reused/generated tokens, prompt_ms = time to first text, decode_ms)
  inference.log        engine stderr with LELEKA_SERVE_PROFILE=1 and LELEKA_BRINGUP_TRACE=1: `prefill_phase start n= resume=`, PREFILL-PROFILE,
                       `DBG window`, `leleka-serve request outcome=`, expert-tier counters, `prefix request:` lines
  codex-events.jsonl   Codex `--json` events stamped with t_unix_ms by ts_lines.py (optional)
  env.tsv              RSS / VRAM / MemAvailable samples (optional)
and writes one CSV row per generation plus a text report: time shares (prefill / decode / idle waiting for the agent and its tools),
context growth, prefill cost against context, reuse effectiveness, decode speed against context, the slowest requests with causes,
and what the prefill would have cost had every turn re-read only its new suffix (the ideal of a perfect prefix cache).
Requests of strata-next and prefill phases of the engine are joined by order; the prompt token counts are compared as a check.
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--csv", default=None)
ap.add_argument("--top", type=int, default=10)
args = ap.parse_args()
RUN = args.run


def lines(name):
    try:
        with open(os.path.join(RUN, name), errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))], 2) if xs else None


# ---- strata-next ----------------------------------------------------------------------------------------------------------
start_re = re.compile(r"generation start: t_unix_ms=(\d+) prompt_tokens=(\d+) max_new=(\d+)")
done_re = re.compile(r"generation done: (?:t_unix_ms=(\d+) )?finish=(\w+) prompt_tokens=(\d+) reused=(\d+) generated=(\d+) prompt_ms=([\d.]+) decode_ms=([\d.]+) disconnected=(\w+)")
starts, reqs, failures = [], [], []
for l in lines("strata-next.log"):
    m = start_re.search(l)
    if m:
        starts.append(int(m[1]))
        continue
    m = done_re.search(l)
    if m:
        reqs.append({"t_done": int(m[1]) if m[1] else None, "finish": m[2], "prompt": int(m[3]), "reused": int(m[4]), "gen": int(m[5]),
                     "ttft_ms": float(m[6]), "decode_ms": float(m[7]), "disc": m[8] == "true"})
        continue
    if "generation failed:" in l:
        failures.append((len(reqs), l.split("generation failed:", 1)[1].strip()[:160]))
n = len(reqs)
for i, r in enumerate(reqs):
    r["i"] = i
    r["t_start"] = starts[i] if i < len(starts) else (r["t_done"] - r["ttft_ms"] - r["decode_ms"] if r["t_done"] else None)
    r["suffix"] = r["prompt"] - r["reused"]

# ---- engine log -------------------------------------------------------------------------------------------------------------
blocks, cur, pending_prefix = [], None, {}
tier_re = re.compile(r"expert tier: (\d+) layer groups, entries vram (\d+) .*? pcie (\d+) .*? cpu (\d+) .*?, (\d+) adaptations, (\d+) swaps")
for l in lines("inference.log"):
    m = re.search(r"prefill_phase start n=(\d+) resume=(\d+)", l)
    if m:
        cur = {"n": int(m[1]), "resume": int(m[2]), "pf_tokens": 0, "pf_ms": 0.0, "pf_chunks": 0, "rounds_win": 0, "win_ms": 0.0, "produced": None, "rounds": None,
               "reused": None, "tier": None, "prefix": {}, "cancelled": False}
        cur["prefix"].update(pending_prefix)
        pending_prefix = {}
        blocks.append(cur)
        continue
    m = re.search(r"prefix request: (.*)", l)
    if m:
        pending_prefix = dict(re.findall(r"(\w+)=(\S+)", m[1]))
        continue
    if cur is None:
        continue
    m = re.search(r"PREFILL-PROFILE first=(\d+) tokens=(\d+) total_ms=([\d.]+)", l)
    if m and int(m[2]) > 16:
        cur["pf_tokens"] += int(m[2]); cur["pf_ms"] += float(m[3]); cur["pf_chunks"] += 1
        continue
    m = re.search(r"DBG window rows=(\d+) total=([\d.]+)", l)
    if m:
        cur["rounds_win"] += 1; cur["win_ms"] += float(m[2])
        continue
    m = re.search(r"leleka-serve request outcome=completed produced=(\d+) rounds=(\d+) reused=(\d+)", l)
    if m:
        cur["produced"], cur["rounds"], cur["reused"] = int(m[1]), int(m[2]), int(m[3])
        continue
    m = tier_re.search(l)
    if m:
        cur["tier"] = tuple(int(x) for x in m.groups())
        continue
    if "serve_request err Cancelled" in l:
        cur["cancelled"] = True
    m = re.search(r"prefix request done: (.*)", l)
    if m:
        cur["prefix"].update(dict(re.findall(r"(\w+)=(\S+)", m[1])))
prev_tier = None
for b in blocks:
    t = b["tier"]
    if t:
        if prev_tier and t[0] >= prev_tier[0]:
            groups = t[0] - prev_tier[0]
            ent = [t[1] - prev_tier[1], t[2] - prev_tier[2], t[3] - prev_tier[3]]
            b["vram_share"] = ent[0] / max(sum(ent), 1)
            b["pcie_share"] = ent[1] / max(sum(ent), 1)
            b["swaps"] = t[5] - prev_tier[5]
        else:
            tot = max(t[1] + t[2] + t[3], 1)
            b["vram_share"], b["pcie_share"], b["swaps"] = t[1] / tot, t[2] / tot, t[5]
        prev_tier = t

# join by order; a mismatch of the prompt size marks the pair
for i, r in enumerate(reqs):
    b = blocks[i] if i < len(blocks) else None
    r["eng"] = b
    r["join_ok"] = bool(b and abs(b["n"] - r["prompt"]) <= 1)

# ---- codex events ---------------------------------------------------------------------------------------------------------------
events = []
for l in lines("codex-events.jsonl"):
    try:
        events.append(json.loads(l))
    except ValueError:
        pass
tool_spans = []
open_items = {}
for e in events:
    it = e.get("item") or {}
    t = e.get("t_unix_ms")
    if e.get("type") == "item.started" and it.get("type") == "command_execution":
        open_items[it.get("id")] = (t, it.get("command", ""))
    elif e.get("type") == "item.completed" and it.get("type") == "command_execution":
        s = open_items.pop(it.get("id"), None)
        if s and t:
            tool_spans.append((s[0], t, s[1], it.get("exit_code")))
turns = [e for e in events if e.get("type") == "turn.completed"]
codex_usage = {k: sum((e.get("usage") or {}).get(k, 0) for e in turns) for k in ("input_tokens", "cached_input_tokens", "output_tokens")}

# ---- env samples ---------------------------------------------------------------------------------------------------------------------
env = []
for l in lines("env.tsv")[1:]:
    f = l.split("\t")
    if len(f) >= 9 and f[1] == "inference":
        env.append({"t": int(f[0]) * 1000, "rss": int(f[2]), "gpu": int(f[7]) if f[7].isdigit() else None, "avail": int(f[8]) if f[8].isdigit() else None, "shm": int(f[5])})


def env_at(t):
    if not env or t is None:
        return {}
    return min(env, key=lambda s: abs(s["t"] - t))


# ---- per-request rows ----------------------------------------------------------------------------------------------------------------
rows = []
for i, r in enumerate(reqs):
    b = r["eng"] or {}
    gap = None
    if i > 0 and r["t_start"] and reqs[i - 1]["t_done"]:
        gap = r["t_start"] - reqs[i - 1]["t_done"]
    tool_ms = 0
    if gap is not None and gap > 0:
        lo, hi = reqs[i - 1]["t_done"], r["t_start"]
        tool_ms = sum(max(0, min(hi, e) - max(lo, s)) for s, e, _, _ in tool_spans)
    pf_rate = (b.get("pf_tokens", 0) / (b["pf_ms"] / 1000)) if b.get("pf_ms") else None
    dec_rate = ((r["gen"] - 1) / (r["decode_ms"] / 1000)) if r["decode_ms"] > 50 and r["gen"] > 4 else None
    e = env_at(r["t_done"])
    row = {
        "idx": i, "t_start_ms": r["t_start"], "t_done_ms": r["t_done"], "finish": r["finish"], "prompt_tokens": r["prompt"], "reused_tokens": r["reused"],
        "reprefilled_tokens": r["suffix"], "ttft_ms": round(r["ttft_ms"], 1), "decode_tokens": r["gen"], "decode_ms": round(r["decode_ms"], 1),
        "decode_tok_s": round(dec_rate, 1) if dec_rate else "", "engine_prefill_tokens": b.get("pf_tokens", ""), "engine_prefill_ms": round(b["pf_ms"], 1) if b.get("pf_ms") else "",
        "engine_prefill_tok_s": round(pf_rate, 1) if pf_rate else "", "rounds": b.get("rounds", ""),
        "tokens_per_round": round(b["produced"] / b["rounds"], 2) if b.get("rounds") else "", "vram_expert_share": round(b["vram_share"], 3) if "vram_share" in b else "",
        "pcie_expert_share": round(b["pcie_share"], 3) if "pcie_share" in b else "", "swaps": b.get("swaps", ""),
        "prefix_hit": b.get("prefix", {}).get("hit", ""), "prefix_resume": b.get("prefix", {}).get("resume", ""), "prefix_import_ms": b.get("prefix", {}).get("import_ms", ""),
        "gap_before_ms": gap if gap is not None else "", "tool_exec_in_gap_ms": tool_ms if gap is not None else "", "queue_wait_ms": 0,
        "inference_rss_mib": e.get("rss", ""), "gpu_mib": e.get("gpu", ""), "mem_available_mib": e.get("avail", ""), "join_ok": r["join_ok"],
    }
    rows.append(row)
if args.csv:
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["idx"])
        w.writeheader()
        w.writerows(rows)

# ---- report ---------------------------------------------------------------------------------------------------------------------------
print(f"== Session {os.path.basename(os.path.abspath(RUN))}: {n} generations in strata-next.log, {len(blocks)} prefill phases in inference.log, {sum(1 for r in reqs if not r['join_ok'])} join mismatches")
if failures:
    print(f"   {len(failures)} failed generations:")
    for at, m in failures[:8]:
        print(f"     after request {at}: {m}")
if not reqs:
    sys.exit(0)
ttft_s = sum(r["ttft_ms"] for r in reqs) / 1000
dec_s = sum(r["decode_ms"] for r in reqs) / 1000
gaps = [x["gap_before_ms"] for x in rows if x["gap_before_ms"] != ""]
idle_s = sum(g for g in gaps if g > 0) / 1000
tool_s = sum(x["tool_exec_in_gap_ms"] for x in rows if x["tool_exec_in_gap_ms"] != "") / 1000
t_first = reqs[0]["t_start"]; t_last = reqs[-1]["t_done"]
wall = (t_last - t_first) / 1000 if t_first and t_last else None
print("\n== Time shares (first request start to last request end" + (f" = {wall:.0f} s)" if wall else ")"))
den = wall or (ttft_s + dec_s + idle_s)
for name, v in (("time to first text (prefill + first token)", ttft_s), ("decode after the first token", dec_s), ("between requests (agent + tools)", idle_s), ("  of which command execution seen in Codex events", tool_s)):
    print(f"   {name:52s} {v:9.1f} s  {100 * v / den:5.1f} %")
print("   queue wait: 0 by construction (one client, one generation at a time; strata-next /metrics queue_used was 0)")

gen_tot = sum(max(r["gen"] - 1, 0) for r in reqs if r["decode_ms"] > 0)
dec_tot = sum(r["decode_ms"] for r in reqs if r["decode_ms"] > 0) / 1000
print("\n== HEADLINE: weighted decode tok/s over the whole session")
print(f"   {gen_tot / max(dec_tot, 1e-9):.1f} tok/s = {gen_tot} tokens after the first / {dec_tot:.1f} s decode time ({n} requests; per-request median {med([x['decode_tok_s'] for x in rows if x['decode_tok_s'] != ''])})")
print("   reference lines (earlier vanilla Strata Codex tic-tac-toe runs, 256K, INT8 K+V, same host): native 115.7 tok/s (about 110 at 180k fill), KAR PLE 150.1-150.3 tok/s (about 160); 98-99 % of CLI input tokens cached")
eng = [r["eng"] for r in reqs if r["eng"] and r["eng"].get("rounds")]
if eng:
    print(f"   engine tokens per verify round (accepted drafts + 1), all requests: {sum(e['produced'] for e in eng) / max(sum(e['rounds'] for e in eng), 1):.2f}")
print("\n== Context growth (prompt tokens per request)")
step = max(1, n // 12)
for b0 in range(0, n, step):
    ch = reqs[b0:b0 + step]
    print(f"   requests {b0 + 1:4d}-{b0 + len(ch):4d}: prompt avg {sum(r['prompt'] for r in ch) // len(ch):7d} max {max(r['prompt'] for r in ch):7d}  reused avg {sum(r['reused'] for r in ch) // len(ch):7d}  re-prefilled avg {sum(r['suffix'] for r in ch) // len(ch):6d}  ttft avg {sum(r['ttft_ms'] for r in ch) / len(ch) / 1000:6.2f}s")
print(f"   context reached: {max(r['prompt'] for r in reqs)} tokens (request {max(range(n), key=lambda k: reqs[k]['prompt']) + 1})")

print("\n== Reuse effectiveness")
tp, tr = sum(r["prompt"] for r in reqs), sum(r["reused"] for r in reqs)
print(f"   prompt tokens {tp}, reused {tr} ({100 * tr / max(tp, 1):.1f} %), re-prefilled {tp - tr}")
full = [r for r in reqs if r["reused"] == 0 and r["prompt"] > 4000]
print(f"   requests with no reuse and a prompt above 4000 tokens: {len(full)} (re-prefilled {sum(r['prompt'] for r in full)} tokens)")
print(f"   codex-side usage: {json.dumps(codex_usage)}")

print("\n== Prefill cost against re-prefilled tokens (engine PREFILL-PROFILE chunks, > 16 tokens per chunk)")
bins = [(0, 64), (64, 512), (512, 2048), (2048, 8192), (8192, 32768), (32768, 10**9)]
for lo, hi in bins:
    sel = [x for x in rows if x["engine_prefill_ms"] != "" and lo <= x["reprefilled_tokens"] < hi]
    if sel:
        rate = sum(x["engine_prefill_tokens"] for x in sel) / (sum(x["engine_prefill_ms"] for x in sel) / 1000)
        print(f"   re-prefilled {lo:6d}-{hi if hi < 10**9 else 'inf'}: {len(sel):4d} requests, engine prefill {rate:7.0f} tok/s, ttft median {med([x['ttft_ms'] for x in sel]) / 1000:.2f}s")
print("\n== Decode speed against context length (requests with > 4 generated tokens)")
for lo, hi in [(0, 4000), (4000, 16000), (16000, 48000), (48000, 96000), (96000, 10**9)]:
    sel = [x["decode_tok_s"] for x in rows if x["decode_tok_s"] != "" and lo <= x["prompt_tokens"] < hi]
    if sel:
        print(f"   context {lo:6d}-{hi if hi < 10**9 else 'inf'}: {len(sel):4d} requests, decode median {med(sel)} tok/s (p10 {pct(sel, .1)}, p90 {pct(sel, .9)})")
tpr = [x["tokens_per_round"] for x in rows if x["tokens_per_round"] != ""]
if tpr:
    print(f"   tokens per verify round (accepted drafts + 1): median {med(tpr)}, p10 {pct(tpr, .1)}, p90 {pct(tpr, .9)}")
vs = [x["vram_expert_share"] for x in rows if x["vram_expert_share"] != ""]
if vs:
    print(f"   expert entries served from VRAM per request: median {100 * med(vs):.1f} %, PCIe {100 * med([x['pcie_expert_share'] for x in rows if x['pcie_expert_share'] != '']):.1f} %")

print(f"\n== Slowest {args.top} requests (time to first text + decode)")
for r in sorted(reqs, key=lambda r: -(r["ttft_ms"] + r["decode_ms"]))[:args.top]:
    why = []
    if r["suffix"] > 2000:
        why.append(f"re-prefilled {r['suffix']} tokens" + (" (no reuse: cache miss)" if r["reused"] == 0 else f" after reusing {r['reused']}"))
    if r["gen"] > 400:
        why.append(f"{r['gen']} generated tokens")
    if r["decode_ms"] > 50 and r["gen"] > 4 and (r["gen"] - 1) / (r["decode_ms"] / 1000) < 30:
        why.append("slow decode " + f"{(r['gen'] - 1) / (r['decode_ms'] / 1000):.0f} tok/s")
    if r["finish"] != "Stop":
        why.append("finish " + r["finish"])
    print(f"   #{r['i'] + 1:4d} prompt {r['prompt']:7d} reused {r['reused']:7d} ttft {r['ttft_ms'] / 1000:7.2f}s decode {r['gen']:5d} tok in {r['decode_ms'] / 1000:6.2f}s  {'; '.join(why) or 'long output / ordinary'}")

print("\n== Ideal against actual (every turn re-reads only its new suffix)")
big = [x for x in rows if x["engine_prefill_ms"] != "" and x["engine_prefill_tokens"] > 1500]
rate = (sum(x["engine_prefill_tokens"] for x in big) / (sum(x["engine_prefill_ms"] for x in big) / 1000)) if big else None
ideal_tokens = 0
for i, r in enumerate(reqs):
    prev = reqs[i - 1] if i else None
    new = r["prompt"] - (prev["prompt"] + prev["gen"]) if prev and r["prompt"] >= prev["prompt"] else r["prompt"]
    ideal_tokens += max(new, 0)
actual_tokens = sum(r["suffix"] for r in reqs)
print(f"   re-prefilled tokens actual {actual_tokens}, ideal (new tokens only; a chain of linear turns) about {ideal_tokens}")
if rate:
    print(f"   at the engine's measured {rate:.0f} tok/s for large chunks: actual prefill about {actual_tokens / rate:.0f} s, ideal about {ideal_tokens / rate:.0f} s; time to first text actually spent {ttft_s:.0f} s")

if env:
    print("\n== Memory (env.tsv, inference process)")
    rss = [s["rss"] for s in env]
    print(f"   samples {len(env)}: RSS MiB first {rss[0]} / max {max(rss)} / last {rss[-1]}; VRAM MiB first {env[0]['gpu']} / max {max(s['gpu'] for s in env if s['gpu'])} / last {env[-1]['gpu']}; MemAvailable MiB first {env[0]['avail']} / min {min(s['avail'] for s in env if s['avail'])} / last {env[-1]['avail']}")

print("\n== Codex events")
kinds = {}
for e in events:
    k = e.get("type", "?") + (("." + (e.get("item") or {}).get("type", "")) if e.get("type", "").startswith("item.") else "")
    kinds[k] = kinds.get(k, 0) + 1
print("   " + json.dumps(kinds, sort_keys=True))
if tool_spans:
    d = [(e - s) / 1000 for s, e, _, _ in tool_spans]
    print(f"   command executions {len(tool_spans)}, exit != 0: {sum(1 for x in tool_spans if x[3] not in (0, None))}, duration median {med(d)} s, max {max(d):.1f} s, total {sum(d):.0f} s")
