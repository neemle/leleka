#!/usr/bin/env python3
"""Client of the 3080 laptop pair series. Stdlib only, Python >= 3.9, offline.

Two modes:

  prompts  --corpus DIR --out DIR [--sizes 8192,32768,65536,98304] [--delta 2048] [--chars-per-token 3.3]
           Builds the frozen request texts once (install time): for every size N, prompt-N.json holds the text of request 1
           (about N tokens of real Rust source from the corpus, files in sorted path order, then a question) and the text of the
           delta that request 2 appends (about --delta tokens of the next source files, then a second question). Both arms send
           these exact bytes, so the prompts are identical by construction; the token count is an estimate (3.3 characters per
           token, the ratio long_session.py measured on this corpus) and the real count is what the engines report.

  session  --prompt FILE --base-url URL --out DIR [--key-file FILE] [--max-output 300] [--temperature 0] [--r1-only]
           [--timeout-s 3600]
           Request 1 = [user: r1_text] (cold prefill of about N tokens, then decode at depth N).
           Request 2 = [user: r1_text, user: delta] (the prefix of request 1 is reusable: agent-like delta of about 2k tokens,
           then decode at depth N + delta). The model's reply is NOT put into the history, so request 2 is the same bytes on
           every arm. Both are streamed /v1/responses requests with temperature 0 and max_output_tokens = --max-output.
           Output: DIR/session.json (per request: send time, TTFT, decode tok/s, token counts, status, request-body sha256,
           reply sha256 prefix; never the prompt or reply text) and DIR/progress.json (rewritten on every stream event: phase
           prefill|decode|done, events, bytes, monotonic and wall time), which the arm driver reads for its log-stall rule.
           The API key is read from --key-file (never printed); without it no Authorization header is sent (vanilla, --access local).

Exit codes: 0 ok, 1 a request failed or returned an error status, 2 usage / missing input.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

Q1 = "Which function in the code above is the most complex, and why? Answer in at most six sentences."
Q2 = "Given the additional code just above, list the three places where memory pressure is decided, and what each decides. Be brief."


def collect(src):
    files = []
    for root, _dirs, names in os.walk(src):
        for name in sorted(names):
            if name.endswith(".rs"):
                path = os.path.join(root, name)
                if os.path.getsize(path) > 1500:
                    files.append(path)
    files.sort()
    return files


def take(files, base, start, chars):
    parts, used, i = [], 0, start
    while i < len(files) and used < chars:
        with open(files[i], "rb") as f:
            text = f.read().decode("utf-8", "replace").replace("\r\n", "\n")[: chars - used]
        parts.append("// ==== " + os.path.relpath(files[i], base).replace("\\", "/") + "\n" + text)
        used += len(text)
        i += 1
    return "\n".join(parts), i, used


def cmd_prompts(a):
    files = collect(a.corpus)
    if not files:
        print("laptop-pair-client: --corpus %s holds no .rs file larger than 1500 bytes" % a.corpus, file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    manifest = []
    for n in [int(x) for x in a.sizes.split(",") if x.strip()]:
        r1, pos, used1 = take(files, a.corpus, 0, int(n * a.chars_per_token))
        if used1 < int(n * a.chars_per_token) * 0.98:
            print("laptop-pair-client: the corpus is too short for %d tokens (%d chars)" % (n, used1), file=sys.stderr)
            return 2
        delta, _pos2, used2 = take(files, a.corpus, pos, int(a.delta * a.chars_per_token))
        doc = {"size_tokens_target": n, "delta_tokens_target": a.delta, "chars_per_token_estimate": a.chars_per_token,
               "r1_text": r1 + "\n\n" + Q1, "r2_delta_text": delta + "\n\n" + Q2}
        path = os.path.join(a.out, "prompt-%d.json" % n)
        data = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode("utf-8")
        with open(path, "wb") as f:
            f.write(data)
        manifest.append("%s  %s  r1_chars=%d delta_chars=%d" % (hashlib.sha256(data).hexdigest(), os.path.basename(path), used1, used2))
    with open(os.path.join(a.out, "PROMPTS.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print("\n".join(manifest))
    return 0


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class Progress:
    def __init__(self, path):
        self.path = path
        self.state = {"phase": "idle", "request": 0, "events": 0, "bytes": 0, "t_mono": time.monotonic(), "t_wall": time.time()}
        self.last_write = 0.0
        self.flush(force=True)

    def update(self, force=False, **kw):
        self.state.update(kw)
        self.state["t_mono"] = time.monotonic()
        self.state["t_wall"] = time.time()
        self.flush(force)

    def flush(self, force=False):
        now = time.monotonic()
        if force or now - self.last_write >= 1.0:
            try:
                write_json(self.path, self.state)
            except OSError:
                pass
            self.last_write = now


def stream(base, key, model, items, max_out, temperature, timeout_s, prog, req_no):
    body = {"model": model, "input": items, "max_output_tokens": max_out, "temperature": temperature, "stream": True}
    raw_body = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + "/v1/responses", raw_body, headers)
    info = {"request": req_no, "request_body_sha256": hashlib.sha256(raw_body).hexdigest(), "t_send_wall": time.time()}
    t0 = time.monotonic()
    first = last = None
    deltas = 0
    nbytes = 0
    text = []
    usage = {}
    status = None
    prog.update(force=True, phase="prefill", request=req_no, events=0, bytes=0)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            for line_raw in r:
                nbytes += len(line_raw)
                line = line_raw.decode("utf8", "replace").strip()
                if not line.startswith("data:"):
                    prog.update(bytes=nbytes)
                    continue
                try:
                    d = json.loads(line[5:])
                except ValueError:
                    continue
                ty = d.get("type", "")
                if ty.endswith("output_text.delta") or ty.endswith("reasoning_text.delta"):
                    now = time.monotonic()
                    first = first or now
                    last = now
                    deltas += 1
                    if ty.endswith("output_text.delta"):
                        text.append(d.get("delta", ""))
                    prog.update(phase="decode", events=deltas, bytes=nbytes)
                elif ty in ("response.completed", "response.incomplete", "response.failed"):
                    resp = d.get("response", {})
                    usage = resp.get("usage") or {}
                    status = resp.get("status")
                else:
                    prog.update(bytes=nbytes)
    except urllib.error.HTTPError as e:
        info.update({"error": e.code, "body": e.read()[:300].decode("utf8", "replace"), "wall_s": round(time.monotonic() - t0, 3)})
        return info
    except Exception as e:  # connection reset, timeout: recorded, the arm is invalid
        info.update({"error": type(e).__name__, "body": str(e)[:300], "wall_s": round(time.monotonic() - t0, 3)})
        return info
    end = time.monotonic()
    out = usage.get("output_tokens") or deltas
    reply = "".join(text)
    info.update({
        "wall_s": round(end - t0, 3),
        "ttft_s": round(first - t0, 3) if first else None,
        "decode_s": round(last - first, 3) if first and last else None,
        "decode_tok_s": round((out - 1) / (last - first), 3) if first and last and last > first and out > 1 else None,
        "input_tokens": usage.get("input_tokens"),
        "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "stream_deltas": deltas,
        "status": status,
        "reply_sha256": hashlib.sha256(reply.encode()).hexdigest()[:16],
        "t_first_wall": info["t_send_wall"] + (first - t0) if first else None,
        "t_end_wall": info["t_send_wall"] + (end - t0),
    })
    return info


def cmd_session(a):
    with open(a.prompt, "rb") as f:
        pdata = f.read()
    doc = json.loads(pdata.decode("utf-8"))
    key = ""
    if a.key_file:
        with open(a.key_file, encoding="utf-8") as f:
            key = f.read().strip()
    os.makedirs(a.out, exist_ok=True)
    prog = Progress(os.path.join(a.out, "progress.json"))
    try:
        with urllib.request.urlopen(urllib.request.Request(a.base_url + "/v1/models", headers={"Authorization": "Bearer " + key} if key else {}), timeout=30) as r:
            model = json.loads(r.read().decode("utf-8"))["data"][0]["id"]
    except Exception as e:
        print("laptop-pair-client: GET /v1/models failed: %s" % type(e).__name__, file=sys.stderr)
        return 1
    res = {"prompt_file": os.path.basename(a.prompt), "prompt_sha256": hashlib.sha256(pdata).hexdigest(), "model": model,
           "max_output": a.max_output, "temperature": a.temperature, "python": sys.version.split()[0], "requests": []}
    u1 = {"role": "user", "content": [{"type": "input_text", "text": doc["r1_text"]}]}
    u2 = {"role": "user", "content": [{"type": "input_text", "text": doc["r2_delta_text"]}]}
    plan = [[u1]] if a.r1_only else [[u1], [u1, u2]]
    rc = 0
    for i, items in enumerate(plan, 1):
        info = stream(a.base_url, key, model, items, a.max_output, a.temperature, a.timeout_s, prog, i)
        res["requests"].append(info)
        print(json.dumps({k: v for k, v in info.items() if k != "body"}), flush=True)
        write_json(os.path.join(a.out, "session.json"), res)
        if "error" in info or info.get("status") == "failed":
            rc = 1
            break
    prog.update(force=True, phase="done")
    return rc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("prompts")
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", default="8192,32768,65536,98304,131072,229376")
    p.add_argument("--delta", type=int, default=2048)
    p.add_argument("--chars-per-token", type=float, default=3.3)
    s = sub.add_parser("session")
    s.add_argument("--prompt", required=True)
    s.add_argument("--base-url", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--key-file", default="")
    s.add_argument("--max-output", type=int, default=300)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--r1-only", action="store_true")
    s.add_argument("--timeout-s", type=float, default=3600)
    a = ap.parse_args()
    if a.cmd == "prompts":
        return cmd_prompts(a)
    if a.cmd == "session":
        return cmd_session(a)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
