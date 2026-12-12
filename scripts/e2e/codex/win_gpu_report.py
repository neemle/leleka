#!/usr/bin/env python3
"""GPU power-cap and expert-residency report of one Windows agent run (offline helper).

    win_gpu_report.py RUN_DIR [--cap-watts 100]

Reads RUN_DIR/gpu.csv (one nvidia-smi sample every 5 s, UTC) and RUN_DIR/inference.log. A sample is "capped" when the enforced
power limit is below --cap-watts. A request is "capped" when any sample inside its prefill-plus-decode interval is capped (the
engine line is stamped at the end of the request). Decode and prefill rates are given by prompt-size bucket, separately for the
full-power and the capped requests. Python 3.9 compatible.
"""
import argparse
import csv
import datetime
import os
import re

BUCKETS = ((8192, "0-8k"), (16384, "8-16k"), (32768, "16-32k"), (65536, "32-64k"), (131072, "64-128k"), (1 << 40, "128k+"))
REQUEST = re.compile(r"^(\S+Z) .*engine request .*?ptok=(\d+) ctok=(\d+) otok=(\d+) .*?pf_ms=([\d.]+) dec_ms=([\d.]+)")
TIER = re.compile(r"expert tier: (\d+) layer groups, entries vram (\d+) \([\d.]+%\) pcie (\d+) \([\d.]+%\) cpu (\d+) "
                  r"\([\d.]+%\), (\d+) adaptations, (\d+) swaps")


def parse_time(text):
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.datetime.strptime(text, fmt).replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            pass
    return None


def bucket_of(tokens):
    for limit, name in BUCKETS:
        if tokens < limit:
            return name
    return BUCKETS[-1][1]


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def read_samples(path):
    samples = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            when = parse_time(row.get("utc") or "")
            limit = number(row.get("enforced_limit_w"))
            if when is None or limit is None:
                continue
            samples.append({"t": when, "limit": limit, "temp": number(row.get("temp_c")), "vram": number(row.get("vram_mib")),
                            "sm": number(row.get("sm_mhz")), "power": number(row.get("power_w"))})
    return samples


def cap_episodes(samples, cap_watts):
    episodes = []
    open_episode = None
    for sample in samples:
        if sample["limit"] < cap_watts:
            if open_episode is None:
                open_episode = {"start": sample["t"], "end": sample["t"], "min_limit": sample["limit"], "max_temp": sample["temp"] or 0}
            open_episode["end"] = sample["t"]
            open_episode["min_limit"] = min(open_episode["min_limit"], sample["limit"])
            open_episode["max_temp"] = max(open_episode["max_temp"], sample["temp"] or 0)
        elif open_episode is not None:
            open_episode["end"] = sample["t"]
            episodes.append(open_episode)
            open_episode = None
    if open_episode is not None:
        episodes.append(open_episode)
    return episodes


def read_requests(lines):
    requests = []
    for line in lines:
        match = REQUEST.match(line)
        if not match:
            continue
        end = parse_time(match.group(1))
        ptok, ctok, otok = (int(match.group(i)) for i in (2, 3, 4))
        pf_ms, dec_ms = float(match.group(5)), float(match.group(6))
        requests.append({"end": end, "start": end - (pf_ms + dec_ms) / 1000.0, "ptok": ptok, "ctok": ctok, "otok": otok,
                         "pf_ms": pf_ms, "dec_ms": dec_ms})
    return requests


def mark_capped(requests, samples, cap_watts):
    capped_times = [s["t"] for s in samples if s["limit"] < cap_watts]
    for request in requests:
        # a sample every 5 s: a request shorter than that takes the nearest sample within 5 s
        request["capped"] = any(request["start"] - 5 <= t <= request["end"] for t in capped_times)
    return requests


def rates(requests):
    table = {}
    for request in requests:
        row = table.setdefault((bucket_of(request["ptok"]), request["capped"]),
                               {"n": 0, "dec_tok": 0, "dec_ms": 0.0, "pf_tok": 0, "pf_ms": 0.0})
        row["n"] += 1
        if request["otok"] >= 16:
            row["dec_tok"] += request["otok"]
            row["dec_ms"] += request["dec_ms"]
        row["pf_tok"] += request["ptok"] - request["ctok"]
        row["pf_ms"] += request["pf_ms"]
    return table


def tier_totals(lines):
    """The engine's counters run over the whole serve, so the last line holds the totals."""
    total = {"groups": 0, "vram": 0, "pcie": 0, "cpu": 0, "adaptations": 0, "swaps": 0}
    for line in lines:
        match = TIER.search(line)
        if match:
            total = {key: int(value) for key, value in zip(("groups", "vram", "pcie", "cpu", "adaptations", "swaps"), match.groups())}
    return total


def rate(tokens, ms):
    return "%.1f" % (tokens / (ms / 1000.0)) if ms else "-"


def render(samples, requests, lines, cap_watts):
    out = []
    capped = [s for s in samples if s["limit"] < cap_watts]
    full = [s for s in samples if s["limit"] >= cap_watts]
    span = (samples[-1]["t"] - samples[0]["t"]) if samples else 0
    share = (len(capped) / len(samples)) if samples else 0
    out.append("== GPU samples: %d over %.0f s; capped (< %.0f W) %d samples, about %.0f s (%.1f%%); full power %d samples" % (
        len(samples), span, cap_watts, len(capped), share * span, 100 * share, len(full)))
    for name, group in (("full power", full), ("capped", capped)):
        if not group:
            continue
        temps = [s["temp"] for s in group if s["temp"] is not None]
        clocks = [s["sm"] for s in group if s["sm"] is not None]
        power = [s["power"] for s in group if s["power"] is not None]
        vram = [s["vram"] for s in group if s["vram"] is not None]
        out.append("   %-10s temp %.0f-%.0f C, mean SM clock %.0f MHz, mean draw %.0f W, max VRAM %.0f MiB" % (
            name, min(temps or [0]), max(temps or [0]), sum(clocks) / max(len(clocks), 1), sum(power) / max(len(power), 1),
            max(vram or [0])))
    episodes = cap_episodes(samples, cap_watts)
    out.append("== Cap episodes: %d" % len(episodes))
    for episode in episodes:
        out.append("   %s to %s (%.0f s), lowest limit %.0f W, max temp %.0f C" % (
            datetime.datetime.fromtimestamp(episode["start"], datetime.timezone.utc).strftime("%H:%M:%S"),
            datetime.datetime.fromtimestamp(episode["end"], datetime.timezone.utc).strftime("%H:%M:%S"),
            episode["end"] - episode["start"], episode["min_limit"], episode["max_temp"]))
    table = rates(requests)
    out.append("== Rates by prompt size: full power | capped (requests, decode tok/s, prefill tok/s of the new tokens)")
    for _, name in BUCKETS:
        parts = []
        for flag in (False, True):
            row = table.get((name, flag))
            parts.append("%4d %7s %7s" % (row["n"], rate(row["dec_tok"], row["dec_ms"]), rate(row["pf_tok"], row["pf_ms"]))
                         if row else "   0       -       -")
        out.append("   %-8s %s | %s" % (name, parts[0], parts[1]))
    tier = tier_totals(lines)
    entries = tier["vram"] + tier["pcie"] + tier["cpu"]
    if entries:
        out.append("== Expert tier over %d layer groups: VRAM hit %.1f%%, PCIe %.1f%%, CPU %.1f%%; %d adaptations, %d swaps" % (
            tier["groups"], 100 * tier["vram"] / entries, 100 * tier["pcie"] / entries, 100 * tier["cpu"] / entries,
            tier["adaptations"], tier["swaps"]))
    for line in lines:
        if "expert placement: KV" in line or "kv placement:" in line:
            out.append("   " + line.strip()[:400])
    warnings = sum(1 for line in lines if "gpu_power_limit_capped" in line)
    out.append("== engine gpu_power_limit_capped warnings: %d" % warnings)
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--cap-watts", type=float, default=100.0)
    args = parser.parse_args()
    samples = read_samples(os.path.join(args.run_dir, "gpu.csv"))
    with open(os.path.join(args.run_dir, "inference.log"), errors="replace") as handle:
        lines = handle.read().splitlines()
    requests = mark_capped(read_requests(lines), samples, args.cap_watts)
    print(render(samples, requests, lines, args.cap_watts))


if __name__ == "__main__":
    main()
