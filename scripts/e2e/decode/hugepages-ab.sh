#!/usr/bin/env bash
# claude/hugepages: paired, interleaved A/B of ours with and without huge pages for the resident expert banks, 5-turn ~245k session (the harness of baseline-pair-ab.sh),
# with the machine-state record (baseline-sampler.py: pre.jsonl / state.jsonl / post.jsonl incl. /proc/buddyinfo, meminfo AnonHugePages, the GPU process smaps_rollup).
# ONE binary (/data/leleka-e2e/hugepages/$BINDIR, default bin-hugepages = claude/hugepages), arms by environment only:
#   hpoff  shipped defaults (heap copies of the banks, 4 KiB pages)
#   hpon   LELEKA_HUGEPAGES=on (2 MiB-aligned mappings, MADV_HUGEPAGE + MADV_POPULATE_WRITE, MADV_COLLAPSE of fallbacks before the banks are page-locked; hugetlbfs only if free pages exist)
# Both arms: seed off, upstream ranked profile, auto slots, prefix cache auto, spec-min-p 0, PCIe share 0.45 = the PRODUCT default (set explicitly; run-e2e.sh would export 0.55).
# Order: SEQ (default 8 pairs, ABBA-balanced: off on | on off | off on | on off ...): pair k = runs 2k-1, 2k; every arm follows each arm equally often, so "after off" (memory left
# fragmented by a 4 KiB run) and "after on" are both covered for both arms.
# Warm-up discipline as baseline-pair: no GPU process, load1 < 0.5, GPU <= 48 C (or 150 s); nothing dropped, compacted or pre-touched; the state is recorded, not normalised.
# PRE_ARM_HOOK (optional, e.g. an owner-run compaction script) runs before the settle, as in baseline-pair-ab.sh.
# HOLDER JOB (rnr5090): tools frozen in /data/leleka-e2e/hugepages/tools (MANIFEST.sha256 verified at start); stub ~/work/gpu-runs/holder2/jobs/hp-ab.sh = exec bash this file.
# Validity per run: no turn failed, 5 turns, final-turn input tokens >= 200000, turn-5 mean window.ple < 5 ms; hpon also needs its "leleka-hugepages:" coverage line.
set -uo pipefail
HP=/data/leleka-e2e/hugepages
D=/data/leleka-e2e/decode/dt
LOCK=/data/leleka-e2e/gpu.lock
OUTR=${OUTR:-/data/leleka-e2e/runs/hugepages-ab}
CORPUS=/data/leleka-e2e/decode/corpus/src/crates
UP=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
BINDIR=${BINDIR:-bin-hugepages}
SEQ=${SEQ:-"hpoff hpon hpon hpoff hpoff hpon hpon hpoff hpoff hpon hpon hpoff hpoff hpon hpon hpoff"}
RUN_TAG=${RUN_TAG:-}
SESSION_ARGS="--turns 5 --target-tokens 245000 --max-output 300 --min-final-tokens 200000"
mkdir -p "$OUTR"
( cd / && sha256sum --quiet -c "$HP/MANIFEST.sha256" ) || { echo "hugepages: MANIFEST.sha256 check failed" >&2; exit 3; }
for f in "$UP" "$CORPUS/backend-api/src/lib.rs" "$HP/$BINDIR/leleka-inference" "$HP/tools/baseline-sampler.py" "$HP/tools/ts-wrap.sh"; do
  [ -r "$f" ] || { echo "missing $f" >&2; exit 3; }
done

settle() {  # $1 run dir
  local n=0 t l
  while [ $n -lt 30 ]; do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
    [ "${t:-99}" -le 48 ] && break
    sleep 5; n=$((n + 1))
  done
  echo "gpu_temp_c=$t cooled_after_s=$((n * 5))" >"$1/settle.txt"
  n=0
  while [ $n -lt 24 ]; do
    l=$(cut -d" " -f1 /proc/loadavg)
    awk -v l="$l" 'BEGIN{exit !(l < 0.5)}' && break
    sleep 5; n=$((n + 1))
  done
  echo "load1=$l quiet_after_s=$((n * 5))" >>"$1/settle.txt"
  python3 -I "$HP/tools/baseline-sampler.py" "$1/pre.jsonl" --once
}
start_sampler() { taskset -c 31 python3 -I "$HP/tools/baseline-sampler.py" "$1/state.jsonl" --full-s 15 --fast-s 2 >/dev/null 2>&1 & SAMP=$!; }
stop_sampler() { kill -TERM "$SAMP" 2>/dev/null; wait "$SAMP" 2>/dev/null; python3 -I "$HP/tools/baseline-sampler.py" "$1/post.jsonl" --once; }

ours() {  # $1 tag, $2 run dir, $3 arm
  local tag=$1 R=$2 arm=$3
  ( export E2E_BIN=$HP/$BINDIR E2E_OUT=$R
    export LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1
    export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=${GPU_BUDGET:-32819404800}
    export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p 0"
    export E2E_SAMPLE_S=10 LELEKA_CHAIN=all
    export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$UP
    unset LELEKA_FOOTPRINT_LEGACY LELEKA_ORIGINAL_SERVE_SEED_MAX_ROWS LELEKA_SM120_ATTN_DAILY LELEKA_SM120_GU_SWIGLU LELEKA_SM120_SIDE_MIXER LELEKA_SM120_PERF LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB LELEKA_ROUTE_TAIL_SKIP LELEKA_IQ_SINGLE LELEKA_SINK_SCAN LELEKA_OPEN_CACHE LELEKA_HUGEPAGES LELEKA_BANK_THP
    export LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_PCIE_FRAC=${PCIE_FRAC:-0.45}
    case $arm in
      hpoff) ;;
      hpon) export LELEKA_HUGEPAGES=on ;;
      *) echo "unknown arm $arm" >&2; exit 2 ;;
    esac
    { echo "arm=$arm tag=$tag"; date -u +%FT%TZ; free -g | sed -n 2p; uptime; sha256sum "$UP" "$E2E_BIN"/leleka-inference "$E2E_BIN"/leleka-daemon "$E2E_BIN"/leleka-cli "$E2E_BIN"/strata-next
      cat "$E2E_BIN/COMMIT.txt" 2>/dev/null; head -1 /data/leleka-e2e/decode/corpus/MANIFEST.txt
      env | grep -E '^(LELEKA_|STRATA_|E2E_)' | sort; } >"$R/env-arm.txt"
    export E2E_RUN_CMD="bash $HP/tools/ts-wrap.sh $R/client.ts.log python3 -I $D/tools/long-session.py --src $CORPUS $SESSION_ARGS"
    bash "$D/scripts/e2e/run-e2e.sh" 2>&1 | grep -a -E "^\{|expert cache|request outcome|ready after|rc=|refus|error|Error|long_session|client exit|leleka-hugepages" | cut -c1-300
    echo "run-e2e done $tag $(date -u +%FT%TZ)" )
}

validity() {  # $1 run dir, $2 arm
  python3 -I - "$1" "$2" <<'PY'
import json, os, re, sys
d, arm = sys.argv[1], sys.argv[2]
f = os.path.join(d, "long-session.json")
verdict = "INVALID: no long-session.json"
if os.path.exists(f):
    t = json.load(open(f))
    final = (t[-1].get("input_tokens") or 0) if t else 0
    log = open(os.path.join(d, "inference.log"), errors="replace").read() if os.path.exists(os.path.join(d, "inference.log")) else ""
    if any("error" in r for r in t):
        verdict = "INVALID: a turn failed"
    elif len(t) < 5 or final < 200000:
        verdict = "INVALID: %d turns, final-turn input tokens %d < 200000 (short corpus?)" % (len(t), final)
    else:
        verdict = "VALID: 5 turns, final-turn input tokens %d" % final
        wins, last = [], []
        for ln in log.splitlines():
            if ln.startswith("DBG window "):
                last.append(dict((k, float(v)) for k, v in re.findall(r"(\w+)=([-\d.]+)", ln)))
            elif "leleka-serve request outcome" in ln:
                wins.append(last); last = []
        w = wins[-1] if wins else []
        ple = sum(x.get("ple", 0) for x in w) / max(len(w), 1)
        verdict += "; turn-5 window.ple mean %.2f ms over %d windows" % (ple, len(w))
        hp = [ln for ln in log.splitlines() if ln.startswith("leleka-hugepages:")]
        if not w:
            verdict = "INVALID: no turn-5 window lines (trace env missing?)"
        elif ple >= 5:
            verdict = "INVALID: turn-5 window.ple mean %.2f ms >= 5 ms" % ple
        elif arm == "hpon" and not hp:
            verdict = "INVALID: hpon without a leleka-hugepages coverage line (flag not applied?)"
        elif arm == "hpoff" and hp:
            verdict = "INVALID: hpoff printed a leleka-hugepages line (flag leaked?)"
        else:
            verdict += "; " + (" | ".join(hp) if hp else "no huge-page placement")
open(os.path.join(d, "VALIDITY.txt"), "w").write(verdict + "\n")
print(os.path.basename(d), verdict)
PY
}

i=0
for arm in $SEQ; do
  i=$((i + 1)); pair=$(( (i + 1) / 2 )); pos=$(( (i - 1) % 2 + 1 ))
  tag=$(printf "p%02d%s-%s%s" "$pair" "$( [ $pos = 1 ] && echo a || echo b )" "$arm" "$RUN_TAG"); R=$OUTR/$tag
  [ -e "$HP/STOP" ] && { echo "STOP file present, ending before $tag"; exit 0; }
  got=0
  for _ in $(seq 1 1080); do
    if mkdir "$LOCK" 2>/dev/null; then echo "hugepages-ab $tag $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
  echo "=== $tag $(date -u +%FT%TZ)"
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU busy, skipping $tag"; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; continue
  fi
  mkdir -p "$R"; echo "pair=$pair pos=$pos arm=$arm seq_index=$i" >"$R/ARM.txt"
  [ -n "${PRE_ARM_HOOK:-}" ] && { bash "$PRE_ARM_HOOK" "$arm" >"$R/hook.txt" 2>&1; echo "hook_rc=$?" >>"$R/hook.txt"; }
  settle "$R"
  start_sampler "$R"
  ours "$tag" "$R" "$arm"
  stop_sampler "$R"
  grep -a -E "leleka-hugepages|leleka-load-time|leleka-memory: budget|expert cache|pcie_frac|PCIe probe" "$R/inference.log" 2>/dev/null | head -60 | cut -c1-300 >"$R/startup.txt"
  validity "$R" "$arm"
  echo "arm done $tag $(date -u +%FT%TZ)"
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
  sleep 15
done
[ -r "$HP/tools/hugepages-analyze.py" ] && python3 -I "$HP/tools/hugepages-analyze.py" "$OUTR" > "$OUTR/ANALYSIS.$(date -u +%Y%m%dT%H%M%SZ).txt" 2>&1
echo "hugepages-ab job done $(date -u +%FT%TZ)"
