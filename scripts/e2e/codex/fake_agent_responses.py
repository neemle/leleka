#!/usr/bin/env python3
"""A scripted /v1/responses server that makes the Codex CLI run shell commands (TEST TOOLING for the harness, no model, no GPU).

    fake_agent_responses.py PORT [--steps N] [--delay S]

Every user message starts a round: the server answers with N shell tool calls, one per request (a `touch` and an `echo` into
files of the workspace), then a final text message. It lets hrms_driver.py, ts_lines-style stamping and agentic_report.py be run
end to end without the model; it says nothing about the model. The shell tool is taken from the tool list of the request.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
STEPS = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 2
STATE = {"step": 0, "n": 0}


def shell_call(tools, step):
    names = [t.get("name") or t.get("type") for t in tools]
    command = f"echo step{step} >> agent.log && wc -l agent.log"
    for name in ("shell_command", "shell", "exec_command", "local_shell"):
        if name in names:
            args = {"shell_command": {"command": command}, "shell": {"command": ["bash", "-lc", command]},
                    "exec_command": {"cmd": command}, "local_shell": {"command": ["bash", "-lc", command]}}[name]
            return name, args
    raise SystemExit("no shell tool in the request: " + ",".join(map(str, names)))


def sse(events):
    out = b""
    for i, (name, data) in enumerate(events):
        out += f"event: {name}\ndata: {json.dumps({'type': name, 'sequence_number': i, **data})}\n\n".encode()
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        STATE["n"] += 1
        items = body.get("input") or []
        last = items[-1] if items else {}
        if last.get("type") == "function_call_output":
            STATE["step"] += 1
        else:
            STATE["step"] = 0
        rid = f"resp_{STATE['n']}"
        resp = {"id": rid, "object": "response", "status": "completed", "model": body.get("model", "m"),
                "usage": {"input_tokens": 100 * STATE["n"], "input_tokens_details": {"cached_tokens": 100 * (STATE["n"] - 1)},
                          "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 100 * STATE["n"] + 20}}
        if STATE["step"] < STEPS:
            name, args = shell_call(body.get("tools") or [], STATE["step"])
            item = {"id": f"fc_{STATE['n']}", "type": "function_call", "status": "completed", "name": name, "arguments": json.dumps(args),
                    "call_id": f"call_{STATE['n']}"}
        else:
            item = {"id": f"msg_{STATE['n']}", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "round finished", "annotations": []}]}
        events = [("response.created", {"response": {**resp, "status": "in_progress", "output": []}}),
                  ("response.output_item.added", {"output_index": 0, "item": {**item, "status": "in_progress"}}),
                  ("response.output_item.done", {"output_index": 0, "item": item}),
                  ("response.completed", {"response": {**resp, "output": [item]}})]
        data = sse(events)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send_response(404)
        self.send_header("content-length", "0")
        self.end_headers()


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
