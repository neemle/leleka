#!/usr/bin/env python3
"""The per-chunk residual hashes of prefill runs, and what they can and cannot be compared against.

With `LELEKA_TRACE_PREFILL_R=1` the engine prints one line per prefill chunk (crates/engine-qwen35-cuda/src/qwen_forward/
executor/original_prompt/original_prompt_executor/chunk_run/prompt_chunk_forward/forward_final.rs):

  PREFILL-R first=<first row> rows=<count> fnv1a64=<the chunk> first_row=<hash of row first> last_row=<hash of row first+rows-1>

A replay process prints one `REPLAY-ARM start label=... capacity=...` line per arm, so the chunks are attributed to the run
that computed them; a `REPLAY-MARKS #n` line closes request n of that run.

  q_prefill_r.py [--pair A B]... [--table] [--self-test] LOG ...

Two runs of the SAME chunk are compared chunk for chunk, in order: their sequences must be equal line for line. That is
STRA-429's per-chunk identity, and it is the only comparison this tool gives a verdict for (exit 0 only when every such
pair is identical).

Two runs of DIFFERENT chunk sizes share no chunk, so nothing here verdicts them. What they do share is the chunk EDGE rows:
the residual of row `first` and of row `first+rows-1` is one specific row of the prompt, computed under that run's chunking.
Those are matched by (request, row) and counted, which says where two chunkings first disagree on a single row. Reading a
row-level disagreement as a quality result is q_pair.py and q_tail_gate.py's job, not this tool's.

Run labels are the arm labels of the logs (`--pair R1a R2a`); a log with no arm marker is one run named after the file.
"""
import argparse
import os
import re
import sys

RUN = re.compile(r"^REPLAY-ARM start label=(\S+) mode=(\S+) capacity=(\d+) block=(\S+)")
CHUNK = re.compile(r"^PREFILL-R first=(\d+) rows=(\d+) fnv1a64=([0-9a-f]+) first_row=([0-9a-f]+) last_row=([0-9a-f]+)")
MARKS = re.compile(r"^REPLAY-MARKS #(\d+) ")
SERVED = re.compile(r"^REPLAY #(\d+) ")


def runs_of(path):
    """[(label, run)] of one log: run = {capacity, block, chunks: [(request, first, rows, fnv1a64, first_row, last_row)]}."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    closes_on = MARKS if any(line.startswith("REPLAY-MARKS ") for line in lines) else SERVED
    runs, current, request = [], None, 0
    for line in lines:
        match = RUN.match(line)
        if match:
            current = {"label": match.group(1), "capacity": int(match.group(3)), "block": match.group(4), "chunks": [],
                       "log": path}
            runs.append(current)
            request = 0
            continue
        match = CHUNK.match(line)
        if match:
            if current is None:
                current = {"label": os.path.splitext(os.path.basename(path))[0], "capacity": None, "block": None,
                           "chunks": [], "log": path}
                runs.append(current)
            current["chunks"].append((request, int(match.group(1)), int(match.group(2)), match.group(3), match.group(4),
                                      match.group(5)))
            continue
        match = closes_on.match(line)
        if match:
            request = int(match.group(1)) + 1
    return runs


def edge_rows(run):
    """{(request, row): hash} for the first and the last row of every chunk of the run."""
    out = {}
    for request, first, rows, _, first_row, last_row in run["chunks"]:
        out[(request, first)] = first_row
        out[(request, first + rows - 1)] = last_row
    return out


def table(run):
    print("%s: capacity %s block %s, %d chunks (%s)" % (run["label"], run["capacity"], run["block"], len(run["chunks"]),
                                                        os.path.basename(run["log"])))
    for request, first, rows, fnv, first_row, last_row in run["chunks"]:
        print("  req %d first=%-7d rows=%-5d fnv1a64=%s first_row=%s last_row=%s" % (request, first, rows, fnv, first_row,
                                                                                    last_row))


def compare_chunks(a, b):
    """Chunk-for-chunk: (ok, message). Only meaningful for two runs of the same chunk size."""
    if len(a["chunks"]) != len(b["chunks"]):
        return False, "%s has %d chunks, %s has %d" % (a["label"], len(a["chunks"]), b["label"], len(b["chunks"]))
    for index, (left, right) in enumerate(zip(a["chunks"], b["chunks"])):
        if left[:5] != right[:5]:
            return False, ("chunk %d differs: %s %s against %s %s" % (index, a["label"], left[:4], b["label"], right[:4]))
    return True, "%d chunks identical" % len(a["chunks"])


def compare_edges(a, b, limit=8):
    """The chunk edge rows the two runs share: (common, differing, note)."""
    left, right = edge_rows(a), edge_rows(b)
    common = sorted(set(left) & set(right))
    differs = [key for key in common if left[key] != right[key]]
    where = ", ".join("req %d row %d" % key for key in differs[:limit])
    return len(common), len(differs), ("identical on all %d shared edge rows" % len(common) if not differs else where)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=2, action="append", default=[])
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("logs", nargs="*")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    runs = {}
    for path in args.logs:
        for run in runs_of(path):
            if run["label"] in runs:
                raise SystemExit("run label %r twice (in %s and %s): name the arms uniquely"
                                 % (run["label"], runs[run["label"]]["log"], path))
            runs[run["label"]] = run
    if not runs:
        print(__doc__)
        return 2
    for run in runs.values():
        if args.table:
            table(run)
    labels = sorted(runs)
    pairs = args.pair or [(labels[x], labels[y]) for x in range(len(labels)) for y in range(x + 1, len(labels))]
    verdict, compared = True, 0
    for first, second in pairs:
        a, b = runs.get(first), runs.get(second)
        if a is None or b is None:
            raise SystemExit("unknown run label in --pair %s %s (runs: %s)" % (first, second, ", ".join(sorted(runs))))
        if a["capacity"] is not None and a["capacity"] == b["capacity"]:
            ok, message = compare_chunks(a, b)
            print("%s against %s (chunk %s): %s" % (second, first, a["capacity"], message))
            verdict, compared = verdict and ok, compared + 1
        else:
            common, differs, note = compare_edges(a, b)
            print("%s against %s (chunk %s against %s): %d shared edge rows, %d differ; %s"
                  % (second, first, a["capacity"], b["capacity"], common, differs, note))
    if not compared:
        print("VERDICT: NO COMPARISON MADE (no same-chunk pair was checked; name the pairs with --pair)")
        return 2
    print("VERDICT:", "IDENTICAL at every same-chunk pair (%d compared)" % compared if verdict
          else "DIFFERENT at a same-chunk pair (%d compared)" % compared)
    return 0 if verdict else 1


def self_test():
    """Two runs of one chunk size that agree, a third that differs from the second chunk on, and a fourth of another chunk size."""
    import tempfile

    def log(label, chunk_size, chunks):
        """chunks: [(rows, fnv1a64, first_row, last_row)] per request, one chunk per request."""
        lines = ["REPLAY-ARM start label=%s mode=off capacity=%d block=%d" % (label, chunk_size, chunk_size)]
        for request, (rows, fnv, first_row, last_row) in enumerate(chunks):
            lines += ["DBG corpus %d pass=0 begin forced=true" % request,
                      "PREFILL-R first=0 rows=%d fnv1a64=%s first_row=%s last_row=%s" % (rows, fnv, first_row, last_row),
                      "REPLAY-MARKS #%d prompt=%d reprefill=%d ttft_ms=1.0" % (request, rows, rows)]
        return "\n".join(lines) + "\n"

    root = tempfile.mkdtemp(prefix="q_prefill_r_selftest_")

    def write(name, text):
        path = os.path.join(root, name + ".full")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    a = write("a", log("A", 2048, [(2048, "aa01", "e1", "e2"), (2048, "aa02", "e1", "e2")]))
    b = write("b", log("B", 2048, [(2048, "aa01", "e1", "e2"), (2048, "aa02", "e1", "e2")]))
    c = write("c", log("C", 2048, [(2048, "aa01", "e1", "e2"), (2048, "aa09", "e1", "e9")]))
    d = write("d", log("D", 8192, [(4096, "aa03", "e1", "e3")]))
    runs = {run["label"]: run for path in (a, b, c, d) for run in runs_of(path)}
    assert sorted(runs) == ["A", "B", "C", "D"], sorted(runs)
    assert compare_chunks(runs["A"], runs["B"])[0]
    ok, message = compare_chunks(runs["A"], runs["C"])
    assert not ok and "chunk 1 differs" in message, message
    assert edge_rows(runs["A"]) == {(0, 0): "e1", (0, 2047): "e2", (1, 0): "e1", (1, 2047): "e2"}, edge_rows(runs["A"])
    common, differs, _ = compare_edges(runs["A"], runs["C"])
    assert (common, differs) == (4, 1) and _ == "req 1 row 2047", (common, differs, _)
    assert compare_edges(runs["A"], runs["D"])[0] == 1, compare_edges(runs["A"], runs["D"])
    print("self-test ok")
    return 0

if __name__ == "__main__":
    sys.exit(main())