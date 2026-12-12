#!/usr/bin/env python3
"""Compare two agentic_report.py outputs (arm A: MTP on, arm B: target-only).

Usage: agentic_compare.py REPORT_A.json REPORT_B.json [--label-a A --label-b B]

Prints, in order: totals, the per-prompt-bucket decode and prefill rates side by
side with the MTP speedup of the first report over the second, failure counts by
class with the time spent in failed requests, the wall-time split, tool-call
failures, and the milestones reached at equal wall time (the end of each Codex
turn is a sample point). Python 3.9 compatible.
"""
import argparse
import json
import sys


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def ratio(a, b):
    if a is None or b is None or not b:
        return None
    return a / b


def fmt(value, digits=1, suffix=""):
    if value is None:
        return "-"
    return ("%." + str(digits) + "f%s") % (value, suffix)


def bucket_rows(report_a, report_b):
    by_a = {row["bucket"]: row for row in report_a.get("buckets", [])}
    by_b = {row["bucket"]: row for row in report_b.get("buckets", [])}
    order = []
    for row in report_a.get("buckets", []) + report_b.get("buckets", []):
        if row["bucket"] not in order:
            order.append(row["bucket"])
    rows = []
    for name in order:
        row_a = by_a.get(name)
        row_b = by_b.get(name)
        rows.append({
            "bucket": name,
            "requests_a": row_a["requests"] if row_a else 0,
            "requests_b": row_b["requests"] if row_b else 0,
            "decode_a": row_a.get("decode_tok_s") if row_a else None,
            "decode_b": row_b.get("decode_tok_s") if row_b else None,
            "prefill_a": row_a.get("prefill_tok_s") if row_a else None,
            "prefill_b": row_b.get("prefill_tok_s") if row_b else None,
            "reuse_a": row_a.get("reuse_pct") if row_a else None,
            "reuse_b": row_b.get("reuse_pct") if row_b else None,
            "tok_round_a": row_a.get("tok_per_round") if row_a else None,
            "accept_a": row_a.get("accept_rate") if row_a else None,
            "speedup": ratio(
                row_a.get("decode_tok_s") if row_a else None,
                row_b.get("decode_tok_s") if row_b else None,
            ),
        })
    return rows


def milestones_at(report, wall_ms):
    """Best milestones_passed and checks_passed among turns that ended within wall_ms."""
    turns = report.get("turns", [])
    if not turns:
        return (0, 0)
    start = min(turn["start_ms"] for turn in turns)
    best_milestones = 0
    best_checks = 0
    for turn in turns:
        if turn["end_ms"] - start > wall_ms:
            continue
        acceptance = turn.get("acceptance") or {}
        best_milestones = max(best_milestones, acceptance.get("milestones_passed", 0))
        best_checks = max(best_checks, acceptance.get("checks_passed", 0))
    return (best_milestones, best_checks)


def session_ms(report):
    turns = report.get("turns", [])
    if not turns:
        return 0
    return max(turn["end_ms"] for turn in turns) - min(turn["start_ms"] for turn in turns)


def failure_line(report):
    failures = report.get("failures") or {}
    classes = failures.get("by_class") or {}
    total = failures.get("engine_requests_total", 0)
    count = failures.get("engine_failures", 0)
    text = ", ".join("%s %d" % (name, n) for name, n in sorted(classes.items())) or "none"
    percent = (100.0 * count / total) if total else 0.0
    return "%d of %d engine requests (%.1f%%): %s; %.0f s in failed requests" % (
        count, total, percent, text, failures.get("failed_ms", 0) / 1000.0)


def render(report_a, report_b, label_a, label_b):
    lines = []
    sum_a = report_a["summary"]
    sum_b = report_b["summary"]
    lines.append("== Totals (%s vs %s)" % (label_a, label_b))
    for key, title in (
        ("requests", "successful engine requests"),
        ("prompt_tokens", "prompt tokens"),
        ("reused_tokens", "reused prompt tokens"),
        ("output_tokens", "output tokens"),
        ("max_prompt_tokens", "max prompt tokens"),
        ("turns", "codex turns"),
    ):
        lines.append("   %-28s %12s %12s" % (title, sum_a.get(key, "-"), sum_b.get(key, "-")))
    lines.append("   %-28s %12s %12s" % (
        "tokens per verify round", fmt(sum_a.get("tok_per_round"), 3), fmt(sum_b.get("tok_per_round"), 3)))
    lines.append("   %-28s %12s %12s" % (
        "MTP accept rate", fmt(sum_a.get("mtp_accept_rate"), 3), fmt(sum_b.get("mtp_accept_rate"), 3)))
    lines.append("   MTP accepted/offered         %s/%s vs %s/%s" % (
        sum_a.get("mtp_accepted"), sum_a.get("mtp_offered"),
        sum_b.get("mtp_accepted"), sum_b.get("mtp_offered")))
    lines.append("")
    lines.append("== By prompt size: decode / prefill tok/s, reuse, speedup of %s over %s" % (label_a, label_b))
    lines.append("   %-8s %6s %6s  %9s %9s %8s  %9s %9s  %7s %7s" % (
        "bucket", "n " + label_a, "n " + label_b, "dec " + label_a, "dec " + label_b, "speedup",
        "pf " + label_a, "pf " + label_b, "tok/rnd", "accept"))
    for row in bucket_rows(report_a, report_b):
        lines.append("   %-8s %6d %6d  %9s %9s %8s  %9s %9s  %7s %7s" % (
            row["bucket"], row["requests_a"], row["requests_b"],
            fmt(row["decode_a"]), fmt(row["decode_b"]), fmt(row["speedup"], 2, "x"),
            fmt(row["prefill_a"], 0), fmt(row["prefill_b"], 0),
            fmt(row["tok_round_a"], 2), fmt(row["accept_a"], 3)))
    total_decode_a = sum_a.get("engine_decode_ms")
    total_decode_b = sum_b.get("engine_decode_ms")
    if total_decode_a and total_decode_b and sum_a.get("output_tokens") and sum_b.get("output_tokens"):
        rate_a = sum_a["output_tokens"] / (total_decode_a / 1000.0)
        rate_b = sum_b["output_tokens"] / (total_decode_b / 1000.0)
        lines.append("   overall decode tok/s: %s %.1f, %s %.1f, speedup %.2fx (mixed context sizes; "
                     "compare buckets, not this line, when the workloads differ)" % (
                         label_a, rate_a, label_b, rate_b, rate_a / rate_b))
    lines.append("")
    lines.append("== Failures by class")
    lines.append("   %s: %s" % (label_a, failure_line(report_a)))
    lines.append("   %s: %s" % (label_b, failure_line(report_b)))
    lines.append("")
    lines.append("== Wall time split (s): prefill / decode / tools / other / total")
    for label, summary in ((label_a, sum_a), (label_b, sum_b)):
        lines.append("   %s: %.0f / %.0f / %.0f / %.0f / %.0f" % (
            label, summary.get("engine_prefill_ms", 0) / 1000.0, summary.get("engine_decode_ms", 0) / 1000.0,
            summary.get("tool_ms", 0) / 1000.0, summary.get("other_ms", 0) / 1000.0,
            summary.get("wall_ms", 0) / 1000.0))
    lines.append("")
    lines.append("== Tool-call and API failures")
    for label, report in ((label_a, report_a), (label_b, report_b)):
        codex = report.get("codex", {})
        causes = report["summary"].get("api_failure_causes", [])
        counts = {}
        for cause in causes:
            counts[cause] = counts.get(cause, 0) + 1
        lines.append("   %s: api failures %d %s; codex commands %s, non-zero exits %s, error events %d, "
                     "same-command loops %s" % (
                         label, report["summary"].get("api_failures", 0), json.dumps(counts, sort_keys=True),
                         codex.get("commands"), codex.get("nonzero_exits"),
                         len(codex.get("error_events", [])), codex.get("same_command_loops")))
    lines.append("")
    equal = min(session_ms(report_a), session_ms(report_b))
    lines.append("== Milestones at equal wall time (first %.0f s of each session)" % (equal / 1000.0))
    for label, report in ((label_a, report_a), (label_b, report_b)):
        milestones, checks = milestones_at(report, equal)
        total_ms, total_checks = milestones_at(report, session_ms(report))
        lines.append("   %s: %d milestones, %d checks at that point; %d milestones, %d checks at the end (%.0f s)" % (
            label, milestones, checks, total_ms, total_checks, session_ms(report) / 1000.0))
    return "\n".join(lines)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("report_a")
    parser.add_argument("report_b")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    args = parser.parse_args(argv)
    print(render(load(args.report_a), load(args.report_b), args.label_a, args.label_b))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
