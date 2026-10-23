set -uo pipefail
# Quality gate: phase 2 of the retrieval check (job 9964 gave the Original's answers: 83 tokens at 100k, 63 at 180k; the port's differ from token 61 / 30).
# Per prompt two requests in one process: (1) the bare prompt (batched prefill chunk 8192; --turn-token = its last token, so a checkpoint is kept at
# the last prompt token), (2) prompt + the Original's whole answer (<=120 tokens): it resumes from that checkpoint and the answer goes through the verify
# windows (--short-read 128), where STRATA_LOGPOS logs top-16 per row. Writes long-force/answer<N>.ids (the whole answer) for the port's forced run.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header
L=$G/long-180k; F=$Q/long-force
T=$(python3 -c "print(open('$L/prompt100000.ids').read().strip().split(',')[-1])")
python3 - $L $Q/runs/RET-orig-free/out.txt $F $Q/ret3.txt <<'PY'
import sys
L, out, F, req = sys.argv[1:5]
seqs, cur = [], []
for line in open(out):
    if line.startswith("T "): cur.append(int(line.split()[1]))
    elif line.startswith("DONE"): seqs.append(cur); cur = []
lines = []
for n, ans in zip((100000, 180000), seqs):
    ans = ans[:120]
    open(f"{F}/answer{n}.ids", "w").write(",".join(map(str, ans)))
    ids = open(f"{L}/prompt{n}.ids").read().strip()
    lines += [f"GEN 1 {ids}", f"GEN 1 {ids}," + ",".join(map(str, ans))]
    print(n, "answer tokens forced", len(ans))
open(req, "w").write("\n".join(lines) + "\nQUIT\n")
PY
orig_serve RET-orig-read $Q/ret3.txt --prefill 8192 --max-context 262144 --kv-resident 20480 --prompt-cache 2 --prompt-cache-root 0 --prompt-cache-every 0 --turn-token $T --short-read 128 --expert-cache 2048 --expert-cache-per-layer --adapt-every 0 $(kar_args)
grep -E "^RESUME|^REUSED" $Q/runs/RET-orig-read/out.txt | tr "\n" " "
date -u +%FT%TZ
