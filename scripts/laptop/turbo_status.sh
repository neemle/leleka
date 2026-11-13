#!/usr/bin/env bash
# Reads the status file of scripts/laptop/turbo-watchdog.ps1 (written once a minute when the owner registered that task) and prints one word:
#   ok       fresh (checked_utc < 3 min old) and ok:true
#   BAD      fresh and ok:false (the power cap is back: hard stop for any GPU stretch), followed by the reasons
#   stale    the file is older than 3 min, absent or unreadable: not an answer, the caller keeps its own nvidia-smi checks
file="${LAP_TURBO_STATUS:-/mnt/c/Users/pavel/work/leleka/.git/laptop-turbo-status.json}"
[ -r "$file" ] || { echo stale; exit 0; }
python3 -I - "$file" <<'PY' 2>/dev/null || echo stale
import json, sys, datetime
d = json.load(open(sys.argv[1], encoding="utf-8-sig"))
t = datetime.datetime.fromisoformat(str(d["checked_utc"]).replace("Z", "+00:00"))
if t.tzinfo is None:
    t = t.replace(tzinfo=datetime.timezone.utc)
age = (datetime.datetime.now(datetime.timezone.utc) - t).total_seconds()
if age > 180:
    print("stale")
elif d.get("ok") is False:
    print("BAD", d.get("reasons"))
else:
    print("ok")
PY
