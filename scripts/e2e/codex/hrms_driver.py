#!/usr/bin/env python3
"""Drive one Codex agent session for the HRMS task under a wall-time cap (test tooling, runs next to the stack).

    hrms_driver.py --codex BIN --workspace WS --out OUT --prompt FILE --acceptance SCRIPT --cap-s N [--max-turns K]

Turn 1 is `codex exec` with the seed prompt. When the agent ends its turn the acceptance script (never shown to the agent) is run;
if a milestone is still unfinished and the cap is not reached, the session is continued with `codex exec resume --last` and ONE fixed
continuation text that only names the unfinished milestones (the same text for every arm). The loop ends when every acceptance check
passes, when the model has made `--max-turns` consecutive turns without a new passing check, or at the cap (the running Codex process
is then stopped and the turn is recorded as capped). Every Codex JSONL line is stamped with the wall time it was read (ts_lines.py
style) into OUT/codex-events.jsonl, one record per turn goes to OUT/turns.jsonl (times in unix ms), the acceptance output of each turn
to OUT/acceptance-turnN.log.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

CONTINUE = ("The work is not finished: the following milestones of the task are not complete yet: {todo}. "
            "Continue from the current state of the files, run the tests, and do not stop until every milestone is finished.")


def now_ms():
    return int(time.time() * 1000)


def stamp(line):
    try:
        d = json.loads(line)
        d = d if isinstance(d, dict) else {"value": d}
    except ValueError:
        d = {"raw": line}
    d["t_unix_ms"] = now_ms()
    return json.dumps(d, separators=(",", ":")) + "\n"


def run_codex(cmd, cwd, events, err, deadline):
    """Run one codex process; copy its stdout (JSONL) stamped into `events`; stop it at the deadline. Returns (rc, capped)."""
    proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True, start_new_session=True)
    capped = threading.Event()

    def watchdog():
        while proc.poll() is None:
            if time.time() >= deadline:
                capped.set()
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    return
                time.sleep(10)
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                return
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    for line in proc.stdout:
        events.write(stamp(line.rstrip("\n")))
        events.flush()
    return proc.wait(), capped.is_set()


def acceptance(script, ws, out, turn, phase):
    """Run the acceptance script for `phase` (1: M1..M10, 2: M1..M16)."""
    log = os.path.join(out, f"acceptance-turn{turn}.log")
    res = os.path.join(out, f"acceptance-turn{turn}.json")
    last = 10 if phase == 1 else 16
    with open(log, "w") as f:
        p = subprocess.run([sys.executable, script, ws, "--json", res, "--phase", str(phase)], stdout=f, stderr=subprocess.STDOUT, timeout=900)
    try:
        with open(res) as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {"checks_passed": 0, "checks_total": 0, "milestones": {}}
    todo = sorted((m for m, (ok, n) in data["milestones"].items() if ok < n), key=lambda s: int(s[1:]))
    # a milestone that never produced a check (the server did not start) is unfinished too
    todo = sorted(set(todo) | {f"M{i}" for i in range(1, last + 1) if f"M{i}" not in data["milestones"]}, key=lambda s: int(s[1:]))
    data.update(exit=p.returncode, todo=todo, milestones_passed=last - len(todo), phase=phase)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codex", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--prompt2", help="the phase-2 prompt, sent when phase 1 passes every check")
    ap.add_argument("--acceptance", required=True)
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--stale-turns", type=int, default=3, help="stop after this many turns in a row without a new passing check")
    a = ap.parse_args()
    ws, out = os.path.abspath(a.workspace), os.path.abspath(a.out)
    os.makedirs(ws, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    start = time.time()
    deadline = start + a.cap_s
    with open(a.prompt) as f:
        seed = f.read()
    seed2 = None
    if a.prompt2:
        with open(a.prompt2) as f:
            seed2 = f.read()
    best, stale, turn, phase = -1, 0, 0, 1
    next_text = ""  # what the next resume says: the continuation text, or the phase-2 prompt
    with open(os.path.join(out, "codex-events.jsonl"), "a") as events, open(os.path.join(out, "codex.err"), "a") as err, \
            open(os.path.join(out, "turns.jsonl"), "a") as turns:
        while True:
            turn += 1
            if turn == 1:
                cmd = [a.codex, "exec", "--json", "--skip-git-repo-check", "-C", ws, seed]
            else:
                cmd = [a.codex, "exec", "resume", "--last", "--json", "--skip-git-repo-check", next_text]
            t0 = now_ms()
            rc, capped = run_codex(cmd, ws, events, err, deadline)
            t1 = now_ms()
            acc = acceptance(a.acceptance, ws, out, turn, phase)
            rec = {"turn": turn, "phase": phase, "start_ms": t0, "end_ms": t1, "rc": rc, "capped": capped, "acceptance": {k: acc[k] for k in
                   ("checks_passed", "checks_total", "milestones_passed", "todo", "exit")}, "continuation": next_text[:300]}
            turns.write(json.dumps(rec) + "\n")
            turns.flush()
            print(f"turn {turn} (phase {phase}): rc={rc} capped={capped} {(t1 - t0) / 1000:.0f} s, checks {acc['checks_passed']}/{acc['checks_total']}, unfinished {acc['todo']}", flush=True)
            if capped or time.time() >= deadline or turn >= a.max_turns:
                break
            if acc["exit"] == 0:
                if phase == 1 and seed2:
                    phase, best, stale, next_text = 2, -1, 0, seed2
                    print("phase 1 finished: sending the phase-2 prompt", flush=True)
                    continue
                break
            stale = stale + 1 if acc["checks_passed"] <= best else 0
            best = max(best, acc["checks_passed"])
            if stale >= a.stale_turns:
                print("no progress for %d turns: stopping" % stale, flush=True)
                break
            next_text = CONTINUE.format(todo=", ".join(acc["todo"]) or "none reported (the acceptance run itself failed)")
    print(f"session ended after {time.time() - start:.0f} s, {turn} turn(s)", flush=True)


if __name__ == "__main__":
    main()
