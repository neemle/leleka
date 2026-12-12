#!/usr/bin/env python3
"""Recording stub of /v1/responses (STRA-414 tooling, no model, no GPU).

    mock_fail.py PORT DIR [fail|ok]

Writes every POST body byte for byte to DIR/req-NNNNNN.json. `fail`: sends response.created and closes the stream (the Codex CLI
reads it as `stream disconnected before completion`, like the engine failure); `ok`: a one-line assistant message.
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, DIR = int(sys.argv[1]), sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "fail"
LOCK = threading.Lock()
COUNT = [0]


def sse(name, data, seq):
    return f"event: {name}\ndata: {json.dumps({'type': name, 'sequence_number': seq, **data})}\n\n".encode()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        raw = self.rfile.read(n)
        with LOCK:
            COUNT[0] += 1
            k = COUNT[0]
        with open(os.path.join(DIR, f"req-{k:06d}.json"), "wb") as f:
            f.write(raw)
        resp = {"id": f"resp_mock{k}", "object": "response", "status": "in_progress", "model": "qwen4-35b", "output": []}
        out = sse("response.created", {"response": resp}, 0)
        if MODE == "ok":
            item = {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "OK", "annotations": []}]}
            done = {**resp, "status": "completed", "output": [item],
                    "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 2,
                              "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 12}}
            out += sse("response.output_item.added", {"output_index": 0, "item": {**item, "status": "in_progress", "content": []}}, 1)
            out += sse("response.output_item.done", {"output_index": 0, "item": item}, 2)
            out += sse("response.completed", {"response": done}, 3)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write(out)
        self.wfile.flush()
        self.close_connection = True

    def do_GET(self):
        self.send_response(404)
        self.send_header("content-length", "0")
        self.end_headers()


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
