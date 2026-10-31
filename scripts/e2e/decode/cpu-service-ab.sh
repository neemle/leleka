#!/usr/bin/env bash
# claude/cpu-service: paired, interleaved 5-turn ~245k session (seed OFF, frozen corpus, upstream ranked profile, auto expert slots). ONE binary (dt/$BINDIR, default bin-cpuservice), arms by
# environment only:
#   cs-base   LELEKA_IQ_SINGLE=legacy LELEKA_SINK_SCAN=legacy: the generic single-token IQ3 tree and the element-wise finiteness scan (= main)
#   cs-new    defaults of the branch: register-built single-token IQ3_S/IQ3_XXS dot (bitwise the generic tree) and the vectorized scan
#   cs-oc     cs-new + LELEKA_OPEN_CACHE=on (existing opt-in: an admitted expert's validated spans reused, no per-use source scope)
#   cs-p35    cs-new + LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.35 (the other arms run the harness default 0.55 of run-e2e.sh, NOT the product's 0.45) (vanilla's PcieAuto settles there at 44 us per CPU expert; PLACEMENT class: changes which device computes a missed
#             expert, so it needs the relative placement gate before any default change)
# HOLDER JOB (rnr5090). Install: cp scripts/e2e/decode/cpu-service-ab.sh /data/leleka-e2e/decode/dt/jobs/ ; stub ~/work/gpu-runs/holder2/jobs/cpu-service-ab.sh
#   (#!/usr/bin/env bash / exec bash /data/leleka-e2e/decode/dt/jobs/cpu-service-ab.sh). gpu.lock per arm, ~4-5 min an arm.
#   ARMS default: 5 blocks of the four arms, order rotated (block k = runs 4k-3..4k) = 20 runs, ~100 min.
# Validity per run: no turn failed, 5 turns, final-turn input tokens >= 200000, turn-5 mean window.ple < 5 ms. An INVALID run is never used.
# Reported: decode tok/s per turn, tokens/round, ms/round, and per window (windows 20+ of turns 3-5) the CPU-pool time, its join, the GPU wait, CPU/PCIe experts.
set -uo pipefail
D=/data/leleka-e2e/decode/dt
LOCK=/data/leleka-e2e/gpu.lock
OUTR=/data/leleka-e2e/runs/cpu-service-ab
CORPUS=/data/leleka-e2e/decode/corpus/src/crates
UP=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin   # ranked upstream profile; run-e2e.sh refuses any other digest
RUN_TAG=${RUN_TAG:-}   # suffix of the run directories (a rerun next to earlier ones)
ARMS=${ARMS:-"cs-base cs-new cs-oc cs-p35 cs-new cs-oc cs-p35 cs-base cs-oc cs-p35 cs-base cs-new cs-p35 cs-base cs-new cs-oc cs-base cs-new cs-oc cs-p35"}
BINDIR=${BINDIR:-bin-cpuservice}
SESSION_ARGS="--turns 5 --target-tokens 245000 --max-output 300 --min-final-tokens 200000"
for f in "$UP" "$D/tools/long-session.py" "$D/scripts/e2e/run-e2e.sh" "$D/$BINDIR/leleka-inference" "$CORPUS/backend-api/src/lib.rs"; do
  [ -r "$f" ] || { echo "missing $f" >&2; exit 3; }
done

ours() {  # $1 tag, $2 arm
  local tag=$1 arm=$2
  ( export E2E_BIN=$D/$BINDIR E2E_OUT=$OUTR/$tag
    mkdir -p "$E2E_OUT"
    export LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1
    export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=${GPU_BUDGET:-32819404800}
    export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p 0"
    export E2E_SAMPLE_S=10 LELEKA_CHAIN=all
    export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$UP
    unset LELEKA_FOOTPRINT_LEGACY LELEKA_ORIGINAL_SERVE_SEED_MAX_ROWS LELEKA_SM120_ATTN_DAILY LELEKA_SM120_GU_SWIGLU LELEKA_SM120_SIDE_MIXER LELEKA_SM120_PERF LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB LELEKA_IQ_SINGLE LELEKA_SINK_SCAN LELEKA_OPEN_CACHE LELEKA_ORIGINAL_SERVE_PCIE_FRAC
    export LELEKA_ORIGINAL_SERVE_SEED=off
    case $arm in
      cs-base) export LELEKA_IQ_SINGLE=legacy LELEKA_SINK_SCAN=legacy ;;
      cs-new) ;;
      cs-oc) export LELEKA_OPEN_CACHE=on ;;
      cs-p35) export LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.35 ;;
      *) echo "unknown ours arm $arm" >&2; exit 2 ;;
    esac
    { echo "arm=$arm tag=$tag"; date -u +%FT%TZ; free -g | sed -n 2p; uptime; sha256sum "$UP" "$E2E_BIN"/leleka-inference "$E2E_BIN"/leleka-daemon "$E2E_BIN"/leleka-cli "$E2E_BIN"/strata-next
      cat "$E2E_BIN/COMMIT.txt" 2>/dev/null; head -1 /data/leleka-e2e/decode/corpus/MANIFEST.txt
      env | grep -E '^(LELEKA_|STRATA_|E2E_)' | sort; } >"$E2E_OUT/env-arm.txt"
    export E2E_RUN_CMD="python3 -I $D/tools/long-session.py --src $CORPUS $SESSION_ARGS"
    ( while sleep 5; do echo "$(date +%T) $(grep -E "SwapFree|MemAvailable|^Cached|Shmem:|Dirty" /proc/meminfo | tr -s " " | tr "
" " ") $(head -1 /proc/pressure/io) $(head -1 /proc/pressure/memory) $(awk "/pswpin|pgmajfault/{printf \"%s=%s \",\$1,\$2}" /proc/vmstat)"; done > "$E2E_OUT/memsample.txt" 2>/dev/null ) & SAMP=$!
    bash "$D/scripts/e2e/run-e2e.sh" 2>&1 | grep -a -E "^\{|expert cache|request outcome|ready after|rc=|refus|error|Error|long_session|client exit" | cut -c1-300
    kill $SAMP 2>/dev/null
    echo "run-e2e done $tag $(date -u +%FT%TZ)" )
}

validity() {  # $1 run dir
  python3 -I - "$1" <<'PY'
import json, os, re, sys
d = sys.argv[1]
f = os.path.join(d, "long-session.json")
verdict = "INVALID: no long-session.json"
if os.path.exists(f):
    t = json.load(open(f))
    final = (t[-1].get("input_tokens") or 0) if t else 0
    if any("error" in r for r in t):
        verdict = "INVALID: a turn failed"
    elif len(t) < 5 or final < 200000:
        verdict = "INVALID: %d turns, final-turn input tokens %d < 200000 (short corpus?)" % (len(t), final)
    else:
        verdict = "VALID: 5 turns, final-turn input tokens %d" % final
        wins, last = [], []
        for ln in open(os.path.join(d, "inference.log"), errors="replace"):
            if ln.startswith("DBG window "):
                last.append(dict((k, float(v)) for k, v in re.findall(r"(\w+)=([-\d.]+)", ln)))
            elif "leleka-serve request outcome" in ln:
                wins.append(last); last = []
        w = wins[-1] if wins else []
        ple = sum(x.get("ple", 0) for x in w) / max(len(w), 1)
        verdict += "; turn-5 window.ple mean %.2f ms over %d windows" % (ple, len(w))
        if not w:
            verdict = "INVALID: no turn-5 window lines (trace env missing?)"
        elif ple >= 5:
            verdict = "INVALID: turn-5 window.ple mean %.2f ms >= 5 ms (PLE scan back?)" % ple
open(os.path.join(d, "VALIDITY.txt"), "w").write(verdict + "\n")
print(os.path.basename(d), verdict)
PY
}

n=0
for arm in $ARMS; do
  n=$((n + 1)); tag="$arm-r$n$RUN_TAG"
  got=0
  for _ in $(seq 1 1080); do
    if mkdir "$LOCK" 2>/dev/null; then echo "cpu-service-ab $tag $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
  echo "=== $tag $(date -u +%FT%TZ)"; free -g | sed -n 2p
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU busy, skipping $tag"; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; continue
  fi
  case $arm in
    cs-base|cs-new|cs-oc|cs-p35) ours "$tag" "$arm" ;;
    *) echo "unknown arm $arm" >&2; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; exit 2 ;;
  esac
  validity "$OUTR/$tag"
  echo "arm done $tag $(date -u +%FT%TZ)"
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
  sleep 15
done

# summary: per run, per arm, per block (block k = runs 4k-3..4k, one run of each arm) the candidate against the base of its block, and the window decomposition
python3 -I - "$OUTR" <<'PY'
import glob, json, os, re, statistics, sys
root = sys.argv[1]
def run_number(path):
    tail = re.sub(r"\D+$", "", path.rsplit("-r", 1)[-1])
    return int(tail) if tail.isdigit() else 0
def load(d):
    sess = json.load(open(os.path.join(d, "long-session.json")))
    reqs, prof, wins, cur = [], None, [], []
    for ln in open(os.path.join(d, "inference.log"), errors="replace"):
        if ln.startswith("DBG profile request:"):
            prof = {m[0]: float(m[1].split("/")[0]) for m in re.findall(r"(\S+?)=([\d.]+/\d+)", ln)}
        elif ln.startswith("DBG window "):
            cur.append(dict((k, float(v)) for k, v in re.findall(r"(\w+)=([-\d.]+)", ln)))
        elif "leleka-serve request outcome" in ln:
            m = re.search(r"produced=(\d+) rounds=(\d+)", ln)
            reqs.append((int(m.group(1)), int(m.group(2)), prof)); prof = None; wins.append(cur); cur = []
    rows = []
    for i, t in enumerate(sess):
        produced, rounds, p = reqs[i] if i < len(reqs) else (0, 0, None)
        tps = t.get("decode_tok_s") or 0.0
        out = t.get("output_tokens") or produced
        span = lambda k: (p.get(k, 0.0) / rounds) if p and rounds else float("nan")
        rows.append(dict(tps=tps, tok_round=(produced / rounds if rounds else float("nan")),
                         ms_round=(1000.0 * out / tps / rounds if rounds and tps else float("nan")),
                         compute=span("cpu.compute"), sink=span("cpu.sink"), open=span("cpu.open"), pool=span("pool.cpu"), bell=span("drv.doorbell_wait"), verifier=span("window.verifier")))
    late = [w for ws in wins[2:5] for w in ws[20:]]
    keys = ("total", "pool", "join", "gpu_wait_and_head", "experts", "entries", "pcie_experts", "rows")
    wavg = {k: statistics.mean(w.get(k, 0.0) for w in late) for k in keys} if late else {}
    return rows, wavg
def arm(n): return re.sub(r"-r\d+.*$", "", n)
runs = {}
for d in sorted(glob.glob(os.path.join(root, "*-r[0-9]*")), key=run_number):
    name = os.path.basename(d)
    v = os.path.join(d, "VALIDITY.txt")
    if not os.path.exists(v) or not open(v).read().startswith("VALID"):
        print(name, "not used:", open(v).read().strip() if os.path.exists(v) else "no VALIDITY.txt"); continue
    runs[name] = load(d)
for n, (rows, w) in runs.items():
    print("%-16s tok/s %s | tok/round %s | ms/round %s | turns 3-5 per round: compute %.2f sink %.2f open %.2f pool %.2f bell %.2f verifier %.2f" % ((n,
          " ".join("%.1f" % r["tps"] for r in rows), " ".join("%.2f" % r["tok_round"] for r in rows), " ".join("%.2f" % r["ms_round"] for r in rows)) +
          tuple(statistics.mean(r[k] for r in rows[2:]) for k in ("compute", "sink", "open", "pool", "bell", "verifier"))))
    if w:
        print("   windows 20+ of turns 3-5: total %.2f pool %.2f join %.2f gpu_wait %.2f | cpu experts %.1f entries %.1f pcie %.1f rows %.2f" % tuple(w[k] for k in ("total", "pool", "join", "gpu_wait_and_head", "experts", "entries", "pcie_experts", "rows")))
by = {}
for n in runs: by.setdefault(arm(n), []).append(n)
for a, ns in sorted(by.items()):
    allrows = [runs[n][0] for n in ns]
    mean = lambda f: [statistics.mean(f(r[t]) for r in allrows) for t in range(5)]
    alltps = [statistics.mean(x["tps"] for x in r) for r in allrows]
    print("ARM %s (%d runs): tok/s per turn %s all-turn %.1f (runs %.1f..%.1f, sd %.2f %%) | tokens/round %s | ms/round %s mean %.2f" % (a, len(ns),
          " ".join("%.1f" % x for x in mean(lambda r: r["tps"])), statistics.mean(alltps), min(alltps), max(alltps), 100 * statistics.pstdev(alltps) / statistics.mean(alltps),
          " ".join("%.2f" % x for x in mean(lambda r: r["tok_round"])), " ".join("%.2f" % x for x in mean(lambda r: r["ms_round"])), statistics.mean(mean(lambda r: r["ms_round"]))))
for cand, ref in (("cs-new", "cs-base"), ("cs-oc", "cs-base"), ("cs-p35", "cs-base"), ("cs-oc", "cs-new"), ("cs-p35", "cs-new")):
    diffs, msd = [], []
    for k in range(1, 40):
        blk = [n for n in runs if (run_number(n) + 3) // 4 == k]
        b = [n for n in blk if arm(n) == ref]; c = [n for n in blk if arm(n) == cand]
        if len(b) == 1 and len(c) == 1:
            rb, rc = runs[b[0]][0], runs[c[0]][0]
            mb, mc = statistics.mean(x["tps"] for x in rb), statistics.mean(x["tps"] for x in rc)
            ab, ac = statistics.mean(x["ms_round"] for x in rb), statistics.mean(x["ms_round"] for x in rc)
            diffs.append(100 * (mc / mb - 1)); msd.append(ac - ab)
            print("block %d %s vs %s: all-turn tok/s %.1f vs %.1f (%+.2f %%), ms/round %.2f vs %.2f (%+.2f)" % (k, cand, ref, mc, mb, diffs[-1], ac, ab, msd[-1]))
    if diffs:
        print("%s over %s: %d blocks, tok/s mean %+.2f %% (min %+.2f max %+.2f, %d/%d positive); ms/round mean %+.2f (min %+.2f max %+.2f)" % (cand, ref, len(diffs), statistics.mean(diffs), min(diffs), max(diffs),
              sum(d > 0 for d in diffs), len(diffs), statistics.mean(msd), min(msd), max(msd)))
PY
