set -uo pipefail
# Quality gate job: the Original's logits for the first generated tokens of corpus prompts 2 and 0 (the Original diverges from itself at token 4 / 6 there) with the prompt read by the BATCHED path
# (the path of a real request; the other reads put the whole path through the verify windows). Per prompt one process:
# path = prompt + up to 40 of the Original's pass-0 tokens, --turn-token = the prompt's last token (absent from those 40), so the prompt
# is read batched up to its last token and the generated part goes through the windows (--short-read 40), where STRATA_LOGPOS logs it.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
for i in 2 0; do
  T=$(python3 - $Q $i <<'PY'
import sys, json
q, i = sys.argv[1], int(sys.argv[2])
meta = json.load(open(f"{q}/cases/meta.json"))[f"O{i}"]
ids = [int(x) for x in open(f"{q}/cases/O{i}.ids").read().split(",")]
n = meta["n_prompt"]; t = ids[n - 1]; gen = ids[n:]
k = min(40, next((j for j, x in enumerate(gen) if x == t), 40))
open(f"{q}/cases/B{i}.ids", "w").write(",".join(map(str, ids[: n + k])))
print(t)
PY
)
  orig_run B$i-batched B$i 0 "" --prefill 2048 --max-context 4096 --short-read 40 --turn-token $T --prompt-cache 1 --prompt-cache-root 0 --prompt-cache-every 0 $(kar_args) --expert-cache 2048 --expert-cache-per-layer --adapt-every 0
done
date -u +%FT%TZ
