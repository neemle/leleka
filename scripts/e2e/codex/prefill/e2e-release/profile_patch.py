#!/usr/bin/env python3
"""stdin: leleka profile JSON; env PROF_OFF / PROF_SET (space separated keys / KEY=VALUE); argv[1]: output file."""
import json, os, sys
p = json.load(sys.stdin)
e = p["engine_env"]
for k in os.environ.get("PROF_OFF", "").split():
    e.pop(k, None)
for kv in os.environ.get("PROF_SET", "").split():
    k, v = kv.split("=", 1)
    e[k] = v
json.dump(p, open(sys.argv[1], "w"), indent=1)
