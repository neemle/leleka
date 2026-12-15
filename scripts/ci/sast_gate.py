#!/usr/bin/env python3
"""Fails a job when static analysis reports a blocking finding that the baseline does not have (STRA-443).

A finding is a (rule, path) pair. The head holds a NEW finding when it has more blocking findings of one pair than the baseline.
Line numbers are ignored on purpose: an edit above a known finding must not make it new.

Usage:
  sast_gate.py alerts --repo OWNER/NAME --base-ref refs/heads/main --sarif FILE_OR_DIR --category CATEGORY [--min-band high] [--levels error]
      head = the SARIF file, or the *.sarif files of the directory, of this run, baseline = the code-scanning alerts of --base-ref
      (open and dismissed) of the same tool and category. A base ref without an analysis of that tool and category passes with a warning:
      the gate arms itself once the first such analysis exists.
  sast_gate.py shellcheck --head HEAD.json --base BASE.json
      head and baseline = ShellCheck json1 output of the head checkout and of the base checkout; every comment counts, the caller
      selects the security-relevant rules.

Blocking: a finding with a CVSS-style security severity at or above --min-band (low, medium, high, critical), or, when the rule
carries none, a finding whose level is in --levels. Exit 1 when a new blocking finding exists, 2 on a usage or data error.
"""
import argparse
import collections
import json
import os
import pathlib
import subprocess
import sys

BANDS = ("low", "medium", "high", "critical")
BAND_FLOORS = ((9.0, "critical"), (7.0, "high"), (4.0, "medium"), (0.0, "low"))
BASELINE_STATES = ("open", "dismissed")
NO_ANALYSIS = "no analysis found"

Finding = collections.namedtuple("Finding", "rule path")


class GateError(Exception):
    """A usage or data error: the gate cannot decide, so it fails closed."""


def band_of_score(score):
    for floor, name in BAND_FLOORS:
        if score >= floor:
            return name
    return "low"


def is_blocking(band, level, min_band, levels):
    if band is not None:
        return BANDS.index(band) >= BANDS.index(min_band)
    return level in levels


def rule_table(run):
    tool = run.get("tool", {})
    rules = {}
    for component in [tool.get("driver", {})] + tool.get("extensions", []):
        for rule in component.get("rules", []):
            rules[rule.get("id")] = rule
    return rules


def result_band_and_level(result, rule):
    score = (rule.get("properties") or {}).get("security-severity")
    band = band_of_score(float(score)) if score is not None else None
    default = (rule.get("defaultConfiguration") or {}).get("level", "warning")
    return band, result.get("level", default)


def result_path(result):
    locations = result.get("locations") or [{}]
    return locations[0].get("physicalLocation", {}).get("artifactLocation", {}).get("uri", "")


def sarif_findings(document, min_band, levels):
    findings = collections.defaultdict(list)
    for run in document.get("runs", []):
        rules = rule_table(run)
        tool = run.get("tool", {}).get("driver", {}).get("name", "")
        for result in run.get("results", []):
            if result.get("suppressions"):
                continue
            rule_id = result.get("ruleId") or result.get("rule", {}).get("id", "")
            band, level = result_band_and_level(result, rules.get(rule_id, {}))
            if is_blocking(band, level, min_band, levels):
                findings[tool].append(Finding(rule_id, result_path(result)))
    return findings


def load_sarif_dir(location, min_band, levels):
    path = pathlib.Path(location)
    files = [path] if path.is_file() else sorted(path.glob("*.sarif"))
    if not files:
        raise GateError(f"no SARIF file at {location}")
    merged = collections.defaultdict(list)
    for sarif in files:
        for tool, found in sarif_findings(json.loads(sarif.read_text(encoding="utf-8")), min_band, levels).items():
            merged[tool].extend(found)
    return merged


def alert_findings(alerts, min_band, levels):
    found = []
    for alert in alerts:
        if alert.get("state") not in BASELINE_STATES:
            continue
        rule = alert.get("rule", {})
        band = rule.get("security_severity_level")
        if is_blocking(band, rule.get("severity", "warning"), min_band, levels):
            location = alert.get("most_recent_instance", {}).get("location", {})
            found.append(Finding(rule.get("id", ""), location.get("path", "")))
    return found


def normalized(category):
    return (category or "").strip("/")


def gh_api_list(endpoint):
    done = subprocess.run(["gh", "api", "--paginate", "--slurp", endpoint], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        if NO_ANALYSIS in (done.stderr + done.stdout).lower():
            return []
        raise GateError(f"gh api {endpoint} failed: {done.stderr.strip() or done.stdout.strip()}")
    return [item for page in json.loads(done.stdout) for item in page]


def fetch_baseline(repo, ref, tool, category):
    query = f"ref={ref}&tool_name={tool}&per_page=100"
    analyses = gh_api_list(f"repos/{repo}/code-scanning/analyses?{query}")
    if category not in {normalized(analysis.get("category")) for analysis in analyses}:
        return None
    alerts = gh_api_list(f"repos/{repo}/code-scanning/alerts?{query}")
    return [a for a in alerts if normalized(a.get("most_recent_instance", {}).get("category")) == category]


def new_findings(head, baseline):
    return sorted((collections.Counter(head) - collections.Counter(baseline)).elements())


def report(title, fresh, known, summary_path):
    lines = [f"{title}: {len(fresh)} new blocking finding(s), {known} known blocking finding(s) in the baseline"]
    lines += [f"  NEW {finding.rule} {finding.path}" for finding in fresh]
    print("\n".join(lines))
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(f"- {line.strip()}" for line in lines) + "\n")


def run_alerts(args):
    levels = set(args.levels.split(","))
    failed = False
    for tool, head in sorted(load_sarif_dir(args.sarif, args.min_band, levels).items()):
        alerts = fetch_baseline(args.repo, args.base_ref, tool, normalized(args.category))
        if alerts is None:
            print(f"::warning::{tool} {args.category}: {args.base_ref} has no analysis yet, so there is no baseline; the gate arms after the first one")
            continue
        base = alert_findings(alerts, args.min_band, levels)
        fresh = new_findings(head, base)
        report(tool, fresh, len(base), os.environ.get("GITHUB_STEP_SUMMARY"))
        failed = failed or bool(fresh)
    return 1 if failed else 0


def shellcheck_findings(path):
    file = pathlib.Path(path)
    if not file.is_file():
        return []
    comments = json.loads(file.read_text(encoding="utf-8") or "{}").get("comments", [])
    return [Finding(f"SC{c['code']}", c["file"]) for c in comments]


def run_shellcheck(args):
    head, base = shellcheck_findings(args.head), shellcheck_findings(args.base)
    fresh = new_findings(head, base)
    report("ShellCheck", fresh, len(base), os.environ.get("GITHUB_STEP_SUMMARY"))
    return 1 if fresh else 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    alerts = sub.add_parser("alerts")
    alerts.add_argument("--repo", required=True)
    alerts.add_argument("--base-ref", required=True)
    alerts.add_argument("--sarif", required=True)
    alerts.add_argument("--category", required=True)
    alerts.add_argument("--min-band", choices=BANDS, default="high")
    alerts.add_argument("--levels", default="error")
    alerts.set_defaults(run=run_alerts)
    shell = sub.add_parser("shellcheck")
    shell.add_argument("--head", required=True)
    shell.add_argument("--base", required=True)
    shell.set_defaults(run=run_shellcheck)
    return parser


def main(argv):
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except GateError as error:
        print(f"::error::{error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
