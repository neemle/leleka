set -uo pipefail
# Quality gate: long-context retrieval (needle: "the secret passcode is 4817-QX") at 100k and 180k tokens on the unmodified Original, same token ids
# as jobs 915/916 (long-180k/prompt{100000,180000}.ids). Phase 1: free greedy answer of 600 tokens per prompt (batched prefill chunk 8192, int8 KV
# streamed, tier static). Phase 2 (new process): teacher-forced read of prompt + the first K<=100 answer tokens, the batched prompt then the answer
# through the verify windows (--turn-token = the prompt's last token), top-16 logprobs per row. Also writes long-force/answer<N>.ids for the port.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
L=$G/long-180k; F=$Q/long-force; mkdir -p $F
T=$(python3 -c "print(open('$L/prompt100000.ids').read().strip().split(',')[-1])")
python3 - $L $Q/ret1.txt <<'PY'
import sys
L, out = sys.argv[1:3]
open(out, "w").write("".join(f"GEN 600 {open(f'{L}/prompt{n}.ids').read().strip()}\n" for n in (100000, 180000)) + "QUIT\n")
PY
COMMON="--prefill 8192 --max-context 262144 --kv-resident 20480 --prompt-cache 1 --prompt-cache-root 0 --prompt-cache-every 0 --turn-token $T --short-read 128 --expert-cache 2048 --expert-cache-per-layer --adapt-every 0"
orig_serve RET-orig-free $Q/ret1.txt $COMMON $(kar_args)
python3 - $L $Q/runs/RET-orig-free/out.txt $T $F $Q/ret2.txt <<'PY'
import sys
L, out, T, F, req = sys.argv[1:6]; T = int(T)
seqs, cur = [], []
for line in open(out):
    if line.startswith("T "): cur.append(int(line.split()[1]))
    elif line.startswith("DONE"): seqs.append(cur); cur = []
lines = []
for n, ans in zip((100000, 180000), seqs):
    k = min(100, len(ans), next((j for j, x in enumerate(ans) if x == T), 10**9))
    open(f"{F}/answer{n}.ids", "w").write(",".join(map(str, ans[:k])))
    open(f"{F}/answer{n}.full", "w").write(",".join(map(str, ans)))
    print(n, "answer tokens", len(ans), "forced K", k)
    lines.append("GEN 1 " + open(f"{L}/prompt{n}.ids").read().strip() + "," + ",".join(map(str, ans[:k])))
open(req, "w").write("\n".join(lines) + "\nQUIT\n")
PY
orig_serve RET-orig-read $Q/ret2.txt $COMMON $(kar_args)
date -u +%FT%TZ
