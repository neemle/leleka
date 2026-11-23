#!/usr/bin/env python3
"""Checks for STRA-256 (S3.1): the laptop thresholds schema, its BOOTSTRAP instance, the safety-protocol page.

Offline tool, Python 3.9, standard library only (production serving never runs this).
Reads files only: no GPU, no nvidia-smi, no powercfg, no setting is ever changed.

  check_bootstrap.py                       validate the BOOTSTRAP file against the schema
  check_bootstrap.py --validate FILE       validate FILE against the schema (STRA-292 uses this)
  check_bootstrap.py --rules               one line per stop / resume rule of SC3, marked field or numeric
  check_bootstrap.py --criteria            one row per floor of monitor.sh / lap_run.sh, each found by grep
  check_bootstrap.py --self-test           mutated BOOTSTRAP files must be rejected
  check_bootstrap.py --bootstrap-fields    the START-UP fields of the BOOTSTRAP file
  options: --scripts-dir DIR  (default <repo>/scripts/laptop), --schema FILE, --bootstrap FILE, --page FILE

Exit codes: 0 ok, 1 check failed, 2 usage or unreadable input.
"""
import argparse
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEM = "2026-10-28-s3-1-"
DEFAULT_SCHEMA = os.path.join(HERE, STEM + "laptop-thresholds.schema.json")
DEFAULT_BOOTSTRAP = os.path.join(HERE, STEM + "laptop-thresholds.bootstrap.json")
DEFAULT_PAGE = os.path.join(HERE, STEM + "laptop-safety-protocol.md")
DEFAULT_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts", "laptop")


# ---------------------------------------------------------------- minimal JSON Schema interpreter

def _type_ok(value, name):
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "null":
        return value is None
    raise ValueError("unsupported type in schema: %r" % (name,))


def validate(value, schema, path="$"):
    """Return a list of error strings (empty = valid). Supports the keywords the schema file uses."""
    errors = []
    if "const" in schema and not (value == schema["const"] and type(value) == type(schema["const"])):
        errors.append("%s: must be %r, got %r" % (path, schema["const"], value))
    if "enum" in schema and value not in schema["enum"]:
        errors.append("%s: %r is not one of %r" % (path, value, schema["enum"]))
    if "type" in schema and not _type_ok(value, schema["type"]):
        errors.append("%s: expected %s, got %s" % (path, schema["type"], type(value).__name__))
        return errors
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append("%s: %r is below the floor %r" % (path, value, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errors.append("%s: %r is above the ceiling %r" % (path, value, schema["maximum"]))
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append("%s: %r must be above %r" % (path, value, schema["exclusiveMinimum"]))
    if isinstance(value, str) and "minLength" in schema and len(value) < schema["minLength"]:
        errors.append("%s: shorter than %d" % (path, schema["minLength"]))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append("%s: fewer than %d items" % (path, schema["minItems"]))
        if "items" in schema:
            for i, item in enumerate(value):
                errors.extend(validate(item, schema["items"], "%s[%d]" % (path, i)))
        for needed in schema.get("x-mustContain", []):
            if needed not in value:
                errors.append("%s: must contain %r" % (path, needed))
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append("%s: missing required field %r" % (path, key))
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errors.append("%s: unknown field %r" % (path, key))
        for key, sub in props.items():
            if key in value:
                errors.extend(validate(value[key], sub, "%s.%s" % (path, key)))
    for branch in schema.get("allOf", []):
        if "if" in branch:
            if not validate(value, branch["if"], path):
                errors.extend(validate(value, branch.get("then", {}), path))
            elif "else" in branch:
                errors.extend(validate(value, branch["else"], path))
        else:
            errors.extend(validate(value, branch, path))
    return errors


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        print("cannot read %s: %s" % (path, exc), file=sys.stderr)
        sys.exit(2)


def dig(obj, dotted):
    """Value at a dotted path, or raise KeyError."""
    for part in dotted.split("."):
        obj = obj[part]
    return obj


def schema_has(schema, dotted):
    node = schema
    for part in dotted.split("."):
        node = node.get("properties", {}).get(part)
        if node is None:
            return False
    return True


# ---------------------------------------------------------------- SC3 stop / resume rules

# (id, marker, schema field, exact sentence that must appear on the page)
# field   = the rule is a schema field (machine-checked by validate()).
# numeric = the rule is an exact numeric sentence on the page (checked by text here).
RULES = [
    ("R01", "numeric", "retry.max_reruns_per_arm_slot", "At most one re-run per arm slot."),
    ("R02", "numeric", "retry.consecutive_invalid_pairs_end_block", "Two consecutive invalid pairs end the block."),
    ("R03", "field", "cooldown.between_arms_s", "Cool-down 120 s between arms."),
    ("R04", "field", "cooldown.after_abort_s", "Cool-down 600 s after any abort."),
    ("R05", "field", "halt.on_events", "The first BSOD, unexpected reboot or STALL stops all laptop GPU work."),
    ("R06", "field", "resume.requires_orchestrator_recorded_owner_inspection",
     "Nothing resumes until the orchestrator records that the owner inspected the machine."),
    ("R07", "field", "resume.source", "Resume is from the pair ledger."),
    ("R08", "field", "resume.interrupted_pair_invalid", "A pair interrupted by a crash is invalid."),
    ("R09", "field", "lock.one_gpu_job_at_a_time", "One laptop GPU job at a time (lock file)."),
    ("R10", "field", "preconditions.on_unmet",
     "If a precondition is not met the agent stops without changing anything and records 'owner precondition not met'."),
    ("R11", "numeric", "under_load.stall_gap_s", "A gap of more than 10 s between two samples is a STALL and aborts the run."),
    ("R12", "numeric", "run.cap_minutes", "Under BOOTSTRAP a run is capped at 15 minutes."),
]


def cmd_rules(args):
    schema = load_json(args.schema)
    boot = load_json(args.bootstrap)
    try:
        with open(args.page, "r", encoding="utf-8") as handle:
            page = handle.read()
    except OSError as exc:
        print("cannot read %s: %s" % (args.page, exc), file=sys.stderr)
        return 2
    flat = " ".join(page.split())
    bad = 0
    for rid, marker, field, sentence in RULES:
        problems = []
        if marker not in ("field", "numeric"):
            problems.append("unmarked")
        if " ".join(sentence.split()) not in flat:
            problems.append("sentence missing on page")
        if not schema_has(schema, field):
            problems.append("schema field missing")
        else:
            try:
                dig(boot, field)
            except KeyError:
                problems.append("bootstrap value missing")
        status = "ok" if not problems else "FAIL " + ", ".join(problems)
        if problems:
            bad += 1
        print("%s %-7s %-60s %s | %s" % (rid, marker, field, status, sentence))
    print("rules: %d, failing: %d" % (len(RULES), bad))
    return 1 if bad else 0


# ---------------------------------------------------------------- floors of the two scripts

def _gt(path, number):
    return lambda b: dig(b, path) <= number


def _ge(path, number):
    return lambda b: dig(b, path) >= number


# (id, criterion, [(script file, regex)], schema field, bootstrap check)
CRITERIA = [
    ("C01", "STALL > 10 s", [("monitor.sh", r"now - prev\)\) -gt 10")], "under_load.stall_gap_s", _gt("under_load.stall_gap_s", 10)),
    ("C02", "limit < 100 W", [("monitor.sh", r"l\+0 > 0 && l\+0 < 100")], "under_load.power_limit_floor_w", _ge("under_load.power_limit_floor_w", 100)),
    ("C03", "temperature > 90 C", [("monitor.sh", r'"\$\{temp:-0\}" -gt 90')], "under_load.temperature_ceiling_c", _gt("under_load.temperature_ceiling_c", 90)),
    ("C04", "P5 with memory clock < 2000 MHz and throttle 0x4/0x20",
     [("monitor.sh", r'= P5 \] && \[ "\$\{memc:-0\}" -lt 2000 \].*& 0x24')], "under_load.oem_profile",
     lambda b: b["under_load"]["oem_profile"]["pstate"] == "P5" and b["under_load"]["oem_profile"]["memory_clock_mhz_below"] >= 2000
     and 4 in b["under_load"]["oem_profile"]["throttle_reason_bits"] and 32 in b["under_load"]["oem_profile"]["throttle_reason_bits"]),
    ("C05", "preflight limit >= 100 W", [("lap_run.sh", r"l\+0 >= 100")], "idle_preflight.limit_min_w", _ge("idle_preflight.limit_min_w", 100)),
    ("C06", "SW power cap or SW thermal slowdown active at idle refuses",
     [("lap_run.sh", r"grep -E \"SW Power Cap\|SW Thermal Slowdown\""), ("lap_run.sh", r"REFUSED: SW power cap / thermal slowdown active at idle")],
     "idle_preflight.sw_power_cap_active_refuses",
     lambda b: b["idle_preflight"]["sw_power_cap_active_refuses"] is True and b["idle_preflight"]["sw_thermal_slowdown_active_refuses"] is True),
    ("C07", "P5 at idle refuses", [("lap_run.sh", r"REFUSED: performance state P5")], "idle_preflight.p5_refuses",
     lambda b: b["idle_preflight"]["p5_refuses"] is True),
    ("C08", "COOLDOWN 120 s", [("lap_run.sh", r"COOLDOWN:-120")], "cooldown.between_arms_s", _ge("cooldown.between_arms_s", 120)),
    ("C09", "RUN_TIMEOUT 900 s replaced by a caller parameter", [("lap_run.sh", r"RUN_TIMEOUT:-900")], "run.timeout_source",
     lambda b: b["run"]["timeout_source"] == "caller_parameter"),
    ("C10", "lock mkdir", [("lap_run.sh", r'mkdir "\$HOME/LAPTOP_GPU\.lock"')], "lock.method",
     lambda b: b["lock"]["method"] in ("mkdir", "exclusive_create") and b["lock"]["one_gpu_job_at_a_time"] is True),
    ("C11", "scripts read power.limit (N/A on this GPU); schema reads enforced.power.limit",
     [("monitor.sh", r"power\.limit,temperature\.gpu"), ("lap_run.sh", r"Current Power Limit")], "power_limit_source",
     lambda b: b["power_limit_source"] == "enforced.power.limit"),
]


def cmd_criteria(args):
    boot = load_json(args.bootstrap)
    schema = load_json(args.schema)
    if not os.path.isdir(args.scripts_dir):
        print("scripts directory not found: %s (use --scripts-dir)" % args.scripts_dir, file=sys.stderr)
        return 2
    cache = {}
    bad = 0
    print("id  | criterion | script:line | schema field | bootstrap | result")
    for cid, text, greps, field, check in CRITERIA:
        where = []
        problems = []
        for fname, regex in greps:
            if fname not in cache:
                try:
                    with open(os.path.join(args.scripts_dir, fname), "r", encoding="utf-8") as handle:
                        cache[fname] = handle.read().splitlines()
                except OSError as exc:
                    print("cannot read %s: %s" % (fname, exc), file=sys.stderr)
                    return 2
            hits = [i + 1 for i, line in enumerate(cache[fname]) if re.search(regex, line)]
            if hits:
                where.append("%s:%d" % (fname, hits[0]))
            else:
                problems.append("not found in %s: %s" % (fname, regex))
        if not schema_has(schema, field):
            problems.append("schema field %s missing" % field)
        try:
            ok = bool(check(boot))
        except (KeyError, TypeError):
            ok = False
        if not ok:
            problems.append("bootstrap does not satisfy the floor")
        try:
            shown = json.dumps(dig(boot, field))
        except KeyError:
            shown = "-"
        if problems:
            bad += 1
        print("%s | %s | %s | %s | %s | %s" % (cid, text, ", ".join(where) or "-", field, shown, "ok" if not problems else "FAIL " + "; ".join(problems)))
    print("criteria: %d, failing: %d" % (len(CRITERIA), bad))
    return 1 if bad else 0


# ---------------------------------------------------------------- the other modes

def cmd_validate(args, target):
    schema = load_json(args.schema)
    data = load_json(target)
    errors = validate(data, schema)
    if errors:
        for err in errors:
            print("INVALID: " + err)
        return 1
    return 0


def cmd_bootstrap(args):
    code = cmd_validate(args, args.bootstrap)
    if code == 0:
        print("bootstrap valid against schema")
    return code


MUTATIONS = [
    ("floor removed: under_load.power_limit_floor_w", lambda d: d["under_load"].pop("power_limit_floor_w")),
    ("floor lowered: power_limit_floor_w = 90", lambda d: d["under_load"].__setitem__("power_limit_floor_w", 90)),
    ("ceiling raised: temperature_ceiling_c = 95", lambda d: d["under_load"].__setitem__("temperature_ceiling_c", 95)),
    ("stall gap widened: stall_gap_s = 30", lambda d: d["under_load"].__setitem__("stall_gap_s", 30)),
    ("dead reading source: power.limit", lambda d: d.__setitem__("power_limit_source", "power.limit")),
    ("fail-open run: unreadable.run = IGNORE", lambda d: d["unreadable"].__setitem__("run", "IGNORE")),
    ("confirm_samples = 0", lambda d: d["sampling"].__setitem__("confirm_samples", 0)),
    ("nvidia-smi timeout 30 s", lambda d: d["sampling"].__setitem__("nvidia_smi_timeout_s", 30)),
    ("cool-down after abort 60 s", lambda d: d["cooldown"].__setitem__("after_abort_s", 60)),
    ("OEM profile bits lose 0x20", lambda d: d["under_load"]["oem_profile"].__setitem__("throttle_reason_bits", [4, 1])),
    ("preflight floor 50 W", lambda d: d["idle_preflight"].__setitem__("limit_min_w", 50)),
    ("BOOTSTRAP without run cap", lambda d: d["run"].pop("cap_minutes")),
    ("BOOTSTRAP countable", lambda d: d["records"].__setitem__("countable_under_bootstrap", True)),
    ("unknown field", lambda d: d.__setitem__("extra", 1)),
    ("validity band widened: spread 50 W", lambda d: d["validity_band"].__setitem__("spread_within_arm_w", 50)),
    ("agent may change settings", lambda d: d["preconditions"].__setitem__("agent_may_change_settings", True)),
]


def cmd_self_test(args):
    schema = load_json(args.schema)
    boot = load_json(args.bootstrap)
    if validate(boot, schema):
        print("self-test: the unmutated bootstrap is already invalid", file=sys.stderr)
        return 1
    survived = 0
    for name, mutate in MUTATIONS:
        mutated = copy.deepcopy(boot)
        mutate(mutated)
        errors = validate(mutated, schema)
        if errors:
            print("rejected: %s -> %s" % (name, errors[0]))
        else:
            survived += 1
            print("NOT REJECTED: %s" % name)
    print("self-test: %d mutations, %d survived" % (len(MUTATIONS), survived))
    return 1 if survived else 0


def cmd_bootstrap_fields(args):
    boot = load_json(args.bootstrap)
    try:
        line = "thresholds_source=%s run_cap_minutes=%s confirm_samples=%s nvidia_smi_timeout_s=%s band=%s/%s/%s" % (
            boot["thresholds_source"], boot["run"]["cap_minutes"], boot["sampling"]["confirm_samples"],
            boot["sampling"]["nvidia_smi_timeout_s"], boot["validity_band"]["limit_floor_w"],
            boot["validity_band"]["arms_mean_limit_within_w"], boot["validity_band"]["spread_within_arm_w"])
    except KeyError as exc:
        print("bootstrap lacks field %s" % exc, file=sys.stderr)
        return 1
    print(line)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="STRA-256 S3.1 checks (offline, stdlib only)")
    parser.add_argument("--validate", metavar="FILE")
    parser.add_argument("--rules", action="store_true")
    parser.add_argument("--criteria", action="store_true")
    parser.add_argument("--self-test", dest="self_test", action="store_true")
    parser.add_argument("--bootstrap-fields", dest="bootstrap_fields", action="store_true")
    parser.add_argument("--schema", default=DEFAULT_SCHEMA)
    parser.add_argument("--bootstrap", default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--page", default=DEFAULT_PAGE)
    parser.add_argument("--scripts-dir", dest="scripts_dir", default=DEFAULT_SCRIPTS)
    args = parser.parse_args(argv)
    if args.validate:
        code = cmd_validate(args, args.validate)
        if code == 0:
            print("%s valid against schema" % args.validate)
        return code
    if args.rules:
        return cmd_rules(args)
    if args.criteria:
        return cmd_criteria(args)
    if args.self_test:
        return cmd_self_test(args)
    if args.bootstrap_fields:
        return cmd_bootstrap_fields(args)
    return cmd_bootstrap(args)


if __name__ == "__main__":
    sys.exit(main())
