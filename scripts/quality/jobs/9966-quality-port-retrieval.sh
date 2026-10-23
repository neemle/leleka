set -uo pipefail
# Quality gate: the port's long-context retrieval at 100k and 180k (same prompts as jobs 915/916), 600 new tokens, integrated defaults
# (adaptive tier + prompt-routing seed), chunk 8192, windows traced (top-16). Then, if its first K tokens differ from the Original's (job 9964),
# a second process teacher-forced along the Original's first K answer tokens.
source ~/work/gpu-runs/quality/q-common.sh
mem_ok 60 || { echo "abort: MemAvailable < 60 GiB"; exit 3; }
header; sha256sum $BIN
LONGENV="LELEKA_ORIGINAL_SERVE_LONG_TOKENS=100000,180000 LELEKA_ORIGINAL_SERVE_LONG_MAX_NEW=600 LELEKA_ORIGINAL_SERVE_MAX_CONTEXT=262144 LELEKA_ORIGINAL_SERVE_CAPACITY=8192"
port_long RET-port-free $PORT_TIER $LONGENV
python3 - $Q/runs/RET-port-free/port.log $Q/long-force > $Q/ret-port-diff.txt <<'PY'
import re, sys
log, F = sys.argv[1:3]
outs = [[int(x) for x in m[1].split(",") if x] for m in (re.match(r"long-smoke output ids \(\d+\): ([0-9,]*)", l) for l in open(log, errors="replace")) if m]
differ = False
for n, o in zip((100000, 180000), outs):
    try: a = [int(x) for x in open(f"{F}/answer{n}.ids").read().split(",")]
    except OSError: print(n, "no Original answer yet"); differ = True; continue
    same = o[: len(a)] == a
    print(n, "port tokens", len(o), "first K", len(a), "identical" if same else "DIFFERENT"); differ |= not same
print("FORCE" if differ else "SKIP")
PY
cat $Q/ret-port-diff.txt
if tail -1 $Q/ret-port-diff.txt | grep -q FORCE; then
  port_long RET-port-forced $PORT_TIER $LONGENV LELEKA_ORIGINAL_SERVE_LONG_FORCE_DIR=$Q/long-force
fi
date -u +%FT%TZ
