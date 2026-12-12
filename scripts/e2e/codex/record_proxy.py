#!/usr/bin/env python3
"""A recording pass-through proxy between the Codex CLI and leleka-api (test tooling, no model, no GPU).

    record_proxy.py LISTEN_PORT UPSTREAM_PORT DIR

Every POST body is written to DIR/req-NNNNNN.json exactly as received (so a failed request can be replayed byte for byte with
curl against leleka-api), and one line per request goes to DIR/index.jsonl: request number, start and end wall time (unix ms), the
HTTP status, bytes in and out, whether the response stream carried a `response.failed` or `error` event, and the tail of the stream
(last 600 bytes) for the failures. The Authorization header is forwarded and never written down. The response is streamed to the
client chunk by chunk and the connection is closed at its end (HTTP/1.0 style).
"""
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LISTEN, UPSTREAM, DIR = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
LOCK = threading.Lock()
COUNT = [0]
SKIP_REQUEST = {"host", "content-length", "connection", "accept-encoding"}
SKIP_RESPONSE = {"transfer-encoding", "connection", "content-length"}


def now_ms():
    return int(time.time() * 1000)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def forward(self, method):
        started = now_ms()
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length) if length else b""
        with LOCK:
            COUNT[0] += 1
            number = COUNT[0]
        if method == "POST":
            with open(os.path.join(DIR, f"req-{number:06d}.json"), "wb") as f:
                f.write(body)
        conn = http.client.HTTPConnection("127.0.0.1", UPSTREAM, timeout=3600)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in SKIP_REQUEST}
        sent, tail, failed = 0, b"", False
        try:
            conn.request(method, self.path, body=body or None, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in SKIP_RESPONSE:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                sent += len(chunk)
                tail = (tail + chunk)[-600:]
                failed = failed or b"response.failed" in chunk or b"event: error" in chunk
                self.wfile.write(chunk)
                self.wfile.flush()
            status = resp.status
        except (OSError, http.client.HTTPException) as e:
            status = f"proxy-error: {e}"
        finally:
            conn.close()
        record = {"n": number, "method": method, "path": self.path, "t_start_ms": started, "t_end_ms": now_ms(), "status": status,
                  "bytes_in": len(body), "bytes_out": sent, "failed_event": failed}
        if failed or not isinstance(status, int) or status >= 400:
            record["tail"] = tail.decode("utf-8", "replace")
        with LOCK, open(os.path.join(DIR, "index.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")

    def do_POST(self):
        self.forward("POST")

    def do_GET(self):
        self.forward("GET")


if __name__ == "__main__":
    os.makedirs(DIR, exist_ok=True)
    ThreadingHTTPServer(("127.0.0.1", LISTEN), Handler).serve_forever()
