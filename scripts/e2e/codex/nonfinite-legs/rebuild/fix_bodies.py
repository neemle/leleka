"""Put the paths of the probeA run into the stub-captured bodies and compare their input items with the probeA rollout (STRA-414)."""
import glob
import json
import sys

B = "/dev/shm/q4-nf"
SRC = "/dev/shm/q4-agentic/runs/probeA"
SUBS = [("/dev/shm/q4-nf/ws", f"{SRC}/workspace"), ("/dev/shm/q4-nf/home", f"{SRC}/codex-home"), ("/dev/shm/q4-nf/tmp", f"{SRC}/tmp")]


def fix(name_in, name_out):
    raw = open(name_in, "rb").read().decode()
    for a, b in SUBS:
        raw = raw.replace(a, b)
    open(name_out, "w").write(raw)
    return json.loads(raw)


t1 = fix(f"{B}/cap1/req-000001.json", f"{B}/body-turn1.json")
t2 = fix(f"{B}/cap/req-000004.json", f"{B}/body-turn2.json")


def text_of(item):
    return "".join(c.get("text", "") for c in item.get("content", []))


rollout = glob.glob(f"{SRC}/codex-home/sessions/*/*/*/rollout-*.jsonl")[0]
recorded = []
for line in open(rollout):
    d = json.loads(line)
    if d.get("type") == "response_item":
        p = d["payload"]
        if p.get("type") == "message":
            recorded.append((p["role"], text_of(p)))
print("rollout messages:", [(r, len(t)) for r, t in recorded][:6])
for name, body in (("turn1", t1), ("turn2", t2)):
    items = [(i.get("role"), text_of(i)) for i in body["input"] if i.get("type") == "message"]
    print(name, "input messages:", [(r, len(t)) for r, t in items])
    for k, (r, t) in enumerate(items):
        same = any(r == rr and t == tt for rr, tt in recorded)
        print("   item", k, r, "found verbatim in the probeA rollout:", same)
