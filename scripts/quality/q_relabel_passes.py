#!/usr/bin/env python3
"""Put the arms of a replay process back where q_pair.py and q_tail_gate.py expect to find them.

A replay process serves several arms (`LELEKA_REPLAY_ARMS`) and marks every request with the ARM INDEX as the pass
(`DBG corpus N pass=<arm index> begin forced=true`). Those numbers are local to the process: q_pair.py cannot pair arm 1
of one process with arm 1 of another, and q_tail_gate.py cannot see the four runs of two processes as four passes.
STRA-267 renumbered the passes by hand and recorded it as a deviation; this is that relabelling, written down.

  q_relabel_passes.py [--merge LOG] [--split DIR] LOG ...

--merge: every log appended, its pass numbers shifted so that they are unique over the whole output, in the order of the
         arguments. q_tail_gate.py reads this with --ref naming the reference pass.
--split: one file per arm (DIR/<arm label>.full), each with its corpus markers renumbered to pass 0, which is the shape
         q_pair.py pairs directly. An arm label is the `label=` of its `REPLAY-ARM start` line; a log that prints no arm
         marker is one arm named after the file. A duplicate label is refused rather than silently overwritten.

Only the `DBG corpus ... pass=` lines are rewritten; every other line is copied verbatim. Offline analysis only.

  q_relabel_passes.py --self-test
"""
import argparse
import os
import re
import sys
import tempfile

ARM = re.compile(r"^REPLAY-ARM start label=(\S+)")
PASS = re.compile(r"^(DBG corpus \d+(?: output)? pass=)(\d+)(.*)$")


def read_lines(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read().splitlines()


def pass_values(lines):
    """The distinct pass numbers of these lines, ascending."""
    return sorted({int(PASS.match(line).group(2)) for line in lines if PASS.match(line)})


def rewrite(lines, mapping):
    """The same lines with each pass number replaced by mapping[old]."""
    out = []
    for line in lines:
        match = PASS.match(line)
        out.append("%s%d%s" % (match.group(1), mapping[int(match.group(2))], match.group(3)) if match else line)
    return out


def arms_of(lines):
    """[(arm label, lines)] split at the REPLAY-ARM markers; one arm when the log prints none."""
    arms, current, label = [], [], None
    for line in lines:
        match = ARM.match(line)
        if match:
            if current:
                arms.append((label or "arm%d" % len(arms), current))
            label, current = match.group(1), [line]
            continue
        current.append(line)
    if current:
        arms.append((label or "arm0", current))
    return arms


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")


def merge(paths, out_path):
    """Every log appended once, its passes renumbered to a global sequence. Returns the mapping applied per log."""
    lines, next_pass, plan = [], 0, []
    for path in paths:
        source = read_lines(path)
        values = pass_values(source)
        mapping = {old: next_pass + index for index, old in enumerate(values)}
        next_pass += len(values)
        lines.extend(rewrite(source, mapping))
        plan.append((path, mapping))
    write_lines(out_path, lines)
    return plan


def split(paths, out_dir):
    """One file per arm, each with its corpus markers at pass 0. Returns the file names written."""
    os.makedirs(out_dir, exist_ok=True)
    written, names = {}, []
    for path in paths:
        for label, arm_lines in arms_of(read_lines(path)):
            if label in written:
                raise SystemExit("arm label %r in %s and %s: name the arms uniquely" % (label, written[label], path))
            target = os.path.join(out_dir, label + ".full")
            write_lines(target, rewrite(arm_lines, {old: 0 for old in pass_values(arm_lines)}))
            written[label] = path
            names.append(target)
    return names


def self_test():
    def log(labels):
        lines = []
        for index, label in enumerate(labels):
            lines += ["REPLAY-ARM start label=%s mode=off capacity=2048 block=0" % label,
                      "DBG corpus 0 pass=%d begin forced=true" % index,
                      "DBG logprobs window position=1 inputs=[1] argmax_ids=[2]",
                      "1\t2\t-0.1\t2\t-0.1\t1",
                      "DBG corpus 0 output pass=%d (1 tokens, rounds 1): 2" % index]
        return lines

    root = tempfile.mkdtemp(prefix="q_relabel_selftest_")
    first, second = os.path.join(root, "p1.full"), os.path.join(root, "p2.full")
    write_lines(first, log(["A", "B"]))
    write_lines(second, log(["C", "D"]))
    merged = os.path.join(root, "merged.full")
    merge([first, second], merged)
    assert pass_values(read_lines(merged)) == [0, 1, 2, 3], read_lines(merged)
    arms_dir = os.path.join(root, "arms")
    names = sorted(os.path.basename(name) for name in split([first, second], arms_dir))
    assert names == ["A.full", "B.full", "C.full", "D.full"], names
    for name in names:
        assert pass_values(read_lines(os.path.join(arms_dir, name))) == [0], name
    print("self-test ok")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge")
    parser.add_argument("--split")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("logs", nargs="*")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.logs or not (args.merge or args.split):
        print(__doc__)
        return 2
    if args.merge:
        for path, mapping in merge(args.logs, args.merge):
            print("merge %s: %s" % (path, ", ".join("%d->%d" % item for item in sorted(mapping.items()))))
    if args.split:
        for name in split(args.logs, args.split):
            print("split %s" % name)
    return 0


if __name__ == "__main__":
    sys.exit(main())