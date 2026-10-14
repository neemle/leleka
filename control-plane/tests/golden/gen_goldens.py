"""Offline golden generator for the control-plane serving surface (Python is allowed for fixtures only).

Runs the REAL Python handlers of the pinned Strata (`engine/strata/serve/*.py`, mock engine, no GPU) over tables
of inputs and records what they answer. The Rust tests in `control-plane/tests/golden_*.rs` and the unit tests of
`crates/serving-policy` compare against these files.

    python3 -I control-plane/tests/golden/gen_goldens.py [section ...]

Needs the packages in engine/strata/requirements.txt (jinja2, jsonschema, regex). The scratchpad venv has them.
Sections: gen_lines, shared, props_slots, cors, ...
"""
import json
import os
import queue
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ENGINE = os.path.join(REPO, "engine", "strata")
sys.path.insert(0, ENGINE)
sys.path.insert(0, os.path.join(ENGINE, "tools"))

OUT_CONTROL = os.path.join(HERE, "..", "fixtures", "golden")
OUT_POLICY = os.path.join(REPO, "crates", "serving-policy", "tests", "fixtures")


def write(name, obj, dest="control"):
    out = OUT_POLICY if dest == "policy" else OUT_CONTROL
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, sort_keys=False)
        f.write("\n")
    print("wrote", os.path.relpath(path, REPO), file=sys.stderr)


# ------------------------------------------------------------------------------------------------ gen_lines
def gen_lines():
    from serve.server import StrataEngine

    class Pipe:
        def __init__(self):
            self.sent = []

        def write(self, text):
            self.sent.append(text)

        def flush(self):
            pass

    def capture(ids, max_new, sampling, embeddings=None):
        eng = object.__new__(StrataEngine)
        eng.proc = type("P", (), {"stdin": Pipe()})()
        eng.lines = queue.Queue()
        eng.lines.put("DONE 1 1 1.0 1.0 stop\n")
        eng.can_stop = False
        eng.progress = None
        eng.prefill_tok_s_mean = None
        eng.last = {}
        list(eng.generate(ids, max_new, sampling, threading.Event(), embeddings=embeddings))
        return "".join(eng.proc.stdin.sent)

    cases = []
    sampling_tables = [
        {},
        {"temperature": 0.0},
        {"temperature": 0.7},
        {"temperature": 0.7, "top_p": 0.9},
        {"temperature": 1, "top_p": 1.0},
        {"temperature": 0.8, "top_k": 40, "min_p": 0.05},
        {"temperature": 0.8, "top_k": 0},
        {"temperature": 0.8, "top_k": 1000},
        {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        {"repetition_penalty": 1.1},
        {"repetition_penalty": 1.1, "penalty_last_n": 256},
        {"presence_penalty": 0.5, "frequency_penalty": 0.25},
        {"presence_penalty": -0.5},
        {"frequency_penalty": 1.5, "penalty_last_n": 0},
        {"temperature": 0.7, "seed": 42},
        {"temperature": 0.7, "seed": 0},
        {"temperature": 0.7, "seed": 18446744073709551615},
        {"temperature": 0.9, "top_p": 0.8, "top_k": 33, "min_p": 0.02, "repetition_penalty": 1.05,
         "presence_penalty": 0.1, "frequency_penalty": 0.2, "penalty_last_n": 128, "seed": 7},
        {"strata_tune": {"pcie_frac": 0.0}},
        {"strata_tune": {"pcie_frac": 0.35, "spec_min_p": 0.2}},
        {"strata_tune": {"spec_min_p": 1.0}},
        {"experimental_speed_projection": True},
        {"experimental_speed_projection": False},
        {"temperature": 0.5, "strata_tune": {"pcie_frac": 0.5}, "experimental_speed_projection": False},
    ]
    for ids, max_new, emb in (([1, 2, 3], 16, None), ([248045, 872, 198, 9707], 4096, None),
                              ([5, 248056, 248056, 6], 32, "/tmp/req-abc123.sve")):
        for sampling in sampling_tables:
            cases.append({"token_ids": ids, "max_new": max_new, "embeddings": emb, "sampling": sampling,
                          "line": capture(ids, max_new, sampling, emb)})
    write("gen_lines", {"source": "serve/server.py StrataEngine.generate (real code, fake pipe)", "cases": cases})


# ------------------------------------------------------------------------------------------------ shared
def shared():
    from serve.server import clean_shared_defaults, sampling_defaults_from_config

    clean_cases = [
        None, {}, [], "x", 5,
        {"temperature": 0.7}, {"temperature": 1}, {"temperature": 0}, {"temperature": 2}, {"temperature": 2.5},
        {"temperature": -0.1}, {"temperature": True}, {"temperature": "0.5"},
        {"top_p": 0.9}, {"top_p": 1}, {"top_p": 0}, {"top_p": 1.5}, {"top_p": False},
        {"top_k": 40}, {"top_k": 40.0}, {"top_k": 40.5}, {"top_k": 0}, {"top_k": 64}, {"top_k": 65}, {"top_k": "40"},
        {"seed": 7}, {"seed": 7.0}, {"seed": 0}, {"seed": -3}, {"seed": 1.5}, {"seed": 18446744073709551615},
        {"max_tokens": 512}, {"max_tokens": 0}, {"max_tokens": "10"},
        {"reasoning_effort": "none"}, {"reasoning_effort": "low"}, {"reasoning_effort": "medium"},
        {"reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}, {"reasoning_effort": 3},
        {"experimental_speed_projection": True}, {"experimental_speed_projection": False},
        {"experimental_speed_projection": 1},
        {"temperature": None, "top_p": "", "top_k": None}, {"unknown": 1}, {"unknown": None}, {"min_p": 0.1},
        {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 11, "max_tokens": 100,
         "reasoning_effort": "medium", "experimental_speed_projection": False},
    ]
    clean = []
    for case in clean_cases:
        try:
            clean.append({"input": case, "ok": clean_shared_defaults(case)})
        except ValueError as e:
            clean.append({"input": case, "error": str(e)})

    config_cases = [
        None, {}, {"temperature": 0.7}, {"temperature": 0}, {"temperature": -1}, {"temperature": True},
        {"top_p": 0.95}, {"top_p": 0}, {"top_p": 1.01}, {"min_p": 0.05}, {"min_p": 0}, {"min_p": 2},
        {"top_k": 40}, {"top_k": 0}, {"top_k": 65}, {"top_k": 20.0}, {"top_k": 1.5},
        {"presence_penalty": 0.5}, {"presence_penalty": -0.5}, {"frequency_penalty": 0.25},
        {"frequency_penalty": -1}, {"repetition_penalty": 1.1}, {"repetition_penalty": 0},
        {"penalty_last_n": 128}, {"penalty_last_n": 0}, {"penalty_last_n": -2}, {"penalty_last_n": 1.5},
        {"seed": 5}, {"seed": 0}, {"seed": 5.5}, {"seed": "5"},
        {"experimental_speed_projection": True}, {"experimental_speed_projection": "yes"},
        {"temperature": None, "top_p": None}, {"nonsense": 3}, {"temperature": 0.6, "nonsense": 3},
        {"temperature": 0.6, "top_p": 0.9, "top_k": 30, "min_p": 0.02, "presence_penalty": 0.1,
         "frequency_penalty": 0.1, "repetition_penalty": 1.05, "penalty_last_n": 64, "seed": 9},
    ]
    import contextlib
    import io
    config = []
    for case in config_cases:
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                ok = sampling_defaults_from_config({"sampling": case} if case is not None else {})
            config.append({"input": case, "ok": ok, "ignored": [ln for ln in out.getvalue().splitlines()
                                                                if "unknown key" in ln]})
        except SystemExit as e:
            config.append({"input": case, "error": str(e)})
    write("shared", {"source": "serve/server.py clean_shared_defaults / sampling_defaults_from_config (real code)",
                     "clean": clean, "config": config}, dest="policy")


# ------------------------------------------------------------------------------------------------ reasoning
def reasoning():
    import random
    from serve.frontend import OutputParser
    from serve.server import Detokenizer, Service, ByteTokenizer

    class BytesTok:
        """Token i's bytes are the table's entry; what Detokenizer needs from the real tokenizer."""
        def __init__(self, table):
            self.table = table

        def token_bytes(self, t):
            return self.table[t]

    pieces = [b"a", b"b", b" so ", b"think", b"</", b"/think>", b"</think>", b"</thi", b"nk>", b"<", b"/", b"\n",
              b"\xc3", b"\xa9", "\u65e5".encode()[:1], "\u65e5".encode()[1:], b"\xff", b"\xe2\x82", b"\xac", b"<t",
              b"hink>", b"x"]
    rng = random.Random(1234)
    seqs = [[0, 1, 2, 3], [4, 5], [6, 0, 1], [0, 4, 0, 1], [11, 12, 0, 0, 0], [13, 14, 0, 0], [16, 0, 0], [17, 18, 0],
            [3, 4, 5, 3, 3], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    for _ in range(120):
        seqs.append([rng.randrange(len(pieces)) for _ in range(rng.randrange(1, 14))])
    cases = []
    for seq in seqs:
        row = {"pieces_hex": [pieces[i].hex() for i in seq], "wrap_at": {}}
        for budget in (1, 2, 3, 5, 8):
            parser = OutputParser(thinking=True, tools=None, stream_tools=True)
            detok = Detokenizer(BytesTok(pieces))
            thought, wrap_at = 0, None
            for i, t in enumerate(seq):
                parser.feed(detok.push(t))
                if parser.state == "reasoning":
                    thought += 1
                    if thought >= budget and not parser.buf and not detok.pending():
                        wrap_at = i
                        break
            row["wrap_at"][str(budget)] = wrap_at
        cases.append(row)

    parse = []
    svc = Service.__new__(Service)
    for req, default in [(None, 0), ({}, 0), ({"reasoning_budget_tokens": 20}, 0), ({"reasoning_budget_tokens": 20.0}, 0),
                         ({"reasoning_budget_tokens": 0}, 50), ({"reasoning_budget_tokens": -1}, 50),
                         ({}, 50), ({"reasoning_budget_tokens": None}, 50), ({"reasoning_budget_tokens": True}, 0),
                         ({"reasoning_budget_tokens": "5"}, 0), ({"reasoning_budget_tokens": 2.5}, 0),
                         ({"reasoning_budget_tokens": [1]}, 0), ({"reasoning_budget_tokens": 10000}, 0)]:
        svc.reasoning_budget_tokens = default
        try:
            parse.append({"request": req, "default": default, "ok": svc.reasoning_budget(req)})
        except ValueError as e:
            parse.append({"request": req, "default": default, "error": str(e)})
    from serve.server import REASONING_WRAP_UP
    write("reasoning", {"source": "serve/server.py Service.reasoning_budget + Service.run budget branch (real "
                                  "Detokenizer/OutputParser)", "wrap_up": REASONING_WRAP_UP, "cases": cases,
                        "parse": parse}, dest="policy")


SECTIONS = {"gen_lines": gen_lines, "shared": shared, "reasoning": reasoning}


def main(argv):
    names = argv or list(SECTIONS)
    for name in names:
        SECTIONS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
