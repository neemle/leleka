#!/usr/bin/env python3
"""Replay recorded Responses request bodies, in order, against leleka-api (test tooling, STRA-414).

    replay_bodies.py --bodies DIR --key-file FILE --seq 1-16,18 [--url URL] [--out FILE.jsonl] [--stop-on-failure]
                     [--retry-failed N] [--pause-ms MS]

The bodies are the byte-for-byte files of `record_proxy.py` (`req-NNNNNN.json`). Each one is sent as it was recorded and its stream is read
to the end; the line written per request has the wall time, the HTTP status, whether the stream carried `response.failed` / `error`, and
the usage of a completed one. Requests are sent one at a time, as the Codex CLI does, so the engine's conversation cache sees the same chain.
`--seq` takes numbers and ranges (`1-16,18`). Exit status 0 when every request completed, 1 when one failed.
"""
import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse


def parse_seq(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def send(url, key, body, timeout):
    parts = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    started = time.time()
    conn.request("POST", parts.path, body=body, headers={"authorization": f"Bearer {key}", "content-type": "application/json"})
    resp = conn.getresponse()
    data = b""
    while True:
        chunk = resp.read1(65536)
        if not chunk:
            break
        data += chunk
    conn.close()
    text = data.decode("utf-8", "replace")
    failed = "event: response.failed" in text or "event: error" in text or resp.status >= 400
    usage = None
    for block in text.split("\n\n"):
        if block.startswith("event: response.completed"):
            payload = json.loads(block.split("data: ", 1)[1])
            usage = payload.get("response", {}).get("usage")
    return {"status": resp.status, "failed": failed, "ms": int((time.time() - started) * 1000), "usage": usage,
            "tail": text[-300:] if failed else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bodies", required=True)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8081/v1/responses")
    ap.add_argument("--out")
    ap.add_argument("--stop-on-failure", action="store_true")
    ap.add_argument("--retry-failed", type=int, default=0)
    ap.add_argument("--pause-ms", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--pattern", default="req-{:06d}.json")
    a = ap.parse_args()
    key = open(a.key_file).read().strip()
    out = open(a.out, "a") if a.out else None
    any_failed = False
    for n in parse_seq(a.seq):
        path = os.path.join(a.bodies, a.pattern.format(n))
        body = open(path, "rb").read()
        for attempt in range(a.retry_failed + 1):
            r = send(a.url, key, body, a.timeout)
            r.update({"n": n, "attempt": attempt, "bytes": len(body), "t_unix_ms": int(time.time() * 1000)})
            line = json.dumps(r)
            print(line, flush=True)
            if out:
                out.write(line + "\n")
                out.flush()
            if not r["failed"]:
                break
            any_failed = True
            if a.stop_on_failure:
                return 1
        if a.pause_ms:
            time.sleep(a.pause_ms / 1000)
    return 1 if any_failed else 0


sys.exit(main())
