"""Write the user texts the driver sent to Codex in probeA: turn 1 (the seed) and turn 2 (the continuation), taken from the rollout."""
import glob
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
rollout = glob.glob(f"{src}/codex-home/sessions/*/*/*/rollout-*.jsonl")[0]
users = []
for line in open(rollout):
    d = json.loads(line)
    if d.get("type") == "event_msg" and d["payload"].get("type") == "item_completed":
        item = d["payload"]["item"]
        if item.get("type") == "UserMessage":
            users.append("".join(c.get("text", "") for c in item["content"]))
print("user messages in the rollout:", len(users), [len(u) for u in users])
open(f"{dst}/prompt1.txt", "w").write(users[0])
open(f"{dst}/prompt2.txt", "w").write(users[1])
