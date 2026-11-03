#!/usr/bin/env bash
# window-policy: paired ours-vs-ours A/B on the RTX 5090 at ~245k context (copy of draftround-ab.sh with three arms and its own manifest). HOLDER JOB (rnr5090).
# Install: scripts/e2e/decode/windowpolicy-install.sh (copies the tools and scripts/e2e to /data/leleka-e2e/window-policy, read-only, MANIFEST.sha256 of every input);
# stub ~/work/gpu-runs/holder2/jobs/<job>.sh = `#!/usr/bin/env bash` + env lines + `exec bash /data/leleka-e2e/window-policy/tools/windowpolicy-ab.sh`.
#
# Arms "a", "b" and (optional) "c" are configurations of ours: A_BIN/B_BIN/C_BIN (a directory under dt/, may be the same) and A_ENV/B_ENV/C_ENV (extra KEY=VALUE words).
# BLOCKS: with two arms odd blocks run a b and even blocks b a; with C_BIN set every block is a rotation of a b c (block 1 a b c, 2 b c a, 3 c a b, 4 a c b, 5 c b a, 6 b a c, ...).
# Everything else is the shipped shape of baseline-pair-ab.sh `ours45`: seed off, upstream ranked profile, auto expert slots, budget 32819404800, spec-min-p 0,
# prefix cache auto, PCIe share pinned (PCIE_FRAC, default 0.45), 5 turns to ~245k, --max-output 300, final-turn input >= 200k tokens, no vanilla lossy switch.
# BLOCKS="1 2 3 4 5": odd block runs a then b, even block b then a (alternating order). A block is the unit of pairing.
# PROFILE=1: every run also loads the CUPTI tracer and writes one 20 s window over turn 5 (dir <run>/win-turn5.lct); the window perturbs the run slightly, profile runs are not A/B data.
set -uo pipefail
DR=/data/leleka-e2e/window-policy
DRT=/data/leleka-e2e/draft-round
D=/data/leleka-e2e/decode/dt
LOCK=/data/leleka-e2e/gpu.lock
OUTR=${OUTR:?OUTR}
CORPUS=/data/leleka-e2e/decode/corpus/src/crates
UP=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
BLOCKS=${BLOCKS:-"1 2 3 4 5"}
RUN_TAG=${RUN_TAG:-}
PCIE_FRAC=${PCIE_FRAC:-0.45}
SPEC_MIN_P=${SPEC_MIN_P:-0}     # the request's draft confidence floor (the product profile: 0 with the adaptive window)
A_BIN=${A_BIN:?A_BIN}; B_BIN=${B_BIN:-$A_BIN}; C_BIN=${C_BIN:-}; A_ENV=${A_ENV:-}; B_ENV=${B_ENV:-}; C_ENV=${C_ENV:-}
SESSION_ARGS="--turns 5 --target-tokens 245000 --max-output 300 --min-final-tokens 200000"
WIN_S=${WIN_S:-20}
LIB=$DRT/tools/libleleka_cupti_trace.so
mkdir -p "$OUTR"

( cd / && sha256sum --quiet -c "$DR/MANIFEST.sha256" ) || { echo "window-policy: MANIFEST.sha256 check failed" >&2; exit 3; }
for f in "$UP" "$CORPUS/backend-api/src/lib.rs" "$D/$A_BIN/leleka-inference" "$D/$B_BIN/leleka-inference" "$DRT/tools/ts-wrap.sh"; do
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
  { date -u +%FT%TZ; uptime; free -m | sed -n 2p; nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate --format=csv,noheader
    echo "top processes by cpu (other agents' work shows here):"; ps -eo pid,etime,pcpu,cmd --sort=-pcpu | sed -n 2,6p | cut -c1-200; } >>"$1/settle.txt"
}

watch_and_trigger() {  # $1 client log, $2 trigger file, $3 out dir
  for _ in $(seq 1 15000); do
    if grep -q '"turn": 4' "$1" 2>/dev/null; then
      printf '{"seconds": %s, "out": "%s/win-turn5", "label": "turn5"}\n' "$WIN_S" "$3" >"$2.tmp" && mv "$2.tmp" "$2"
      echo "$(date +%s.%N) trigger written" >>"$3/trigger.log"; return 0
    fi
    sleep 0.2
  done
}

ours() {  # $1 tag, $2 run dir, $3 bin dir, $4 extra env words
  local tag=$1 R=$2 bin=$3 xenv=$4
  ( export E2E_BIN=$D/$bin E2E_OUT=$R
    export LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1
    export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=${GPU_BUDGET:-32819404800}
    export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p ${SPEC_MIN_P:-0}"
    export E2E_SAMPLE_S=10 LELEKA_CHAIN=all
    export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$UP
    unset LELEKA_FOOTPRINT_LEGACY LELEKA_ORIGINAL_SERVE_SEED_MAX_ROWS LELEKA_SM120_ATTN_DAILY LELEKA_SM120_GU_SWIGLU LELEKA_SM120_SIDE_MIXER LELEKA_SM120_PERF LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_ORIGINAL_SERVE_DECODE_RESERVE_MIB LELEKA_ROUTE_TAIL_SKIP
    unset LELEKA_HUGEPAGES LELEKA_BANK_THP LELEKA_DRAFT_FUSED_COMMIT LELEKA_DRAFT_ROUND LELEKA_SM120_ATTN_DAILY_MTP LELEKA_SPEC LELEKA_SPEC_ADAPTIVE LELEKA_SPEC_POLICY LELEKA_SPEC_EXPLORE LELEKA_SPEC_DRAFT_STEP_MS LELEKA_SPEC_MARGIN LELEKA_SPEC_MIN_P_LO LELEKA_SPEC_COST_ALPHA LELEKA_SPEC_DECAY LELEKA_SPEC_BIAS_RATE
    export LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_PCIE_FRAC=$PCIE_FRAC
    for kv in $xenv; do export "$kv"; done
    { echo "tag=$tag bin=$bin extra=[$xenv]"; date -u +%FT%TZ; free -g | sed -n 2p; uptime; sha256sum "$UP" "$E2E_BIN"/leleka-inference "$E2E_BIN"/leleka-daemon "$E2E_BIN"/leleka-cli "$E2E_BIN"/strata-next
      cat "$E2E_BIN/COMMIT.txt" 2>/dev/null; head -1 /data/leleka-e2e/decode/corpus/MANIFEST.txt
      env | grep -E '^(LELEKA_|STRATA_|E2E_)' | sort; } >"$R/env-arm.txt"
    export E2E_RUN_CMD="bash $DRT/tools/ts-wrap.sh $R/client.ts.log python3 -I $D/tools/long-session.py --src $CORPUS $SESSION_ARGS"
    if [ "${PROFILE:-0}" = 1 ]; then
      export LELEKA_CUPTI_LIB=$LIB LELEKA_CUPTI_TRIGGER=$R/cupti.trigger LCT_MAX_SECONDS=60 LD_LIBRARY_PATH=$DRT/cupti/lib:${LD_LIBRARY_PATH:-}
      watch_and_trigger "$R/client.ts.log" "$R/cupti.trigger" "$R" &
      W=$!
    fi
    bash "$DR/scripts/e2e/run-e2e.sh" 2>&1 | grep -a -E "^\{|expert cache|request outcome|ready after|rc=|refus|error|Error|long_session|client exit|\[lct\]" | cut -c1-300
    if [ "${PROFILE:-0}" = 1 ]; then for _ in $(seq 1 60); do [ -e "$R/cupti.trigger.done" ] && break; sleep 1; done; kill $W 2>/dev/null; fi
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

LIST=""
if [ -n "${ENTRIES:-}" ]; then LIST="$ENTRIES"
else
  for b in $BLOCKS; do
    if [ -n "$C_BIN" ]; then
      case $(( (b - 1) % 6 )) in
        0) o="a b c" ;; 1) o="b c a" ;; 2) o="c a b" ;; 3) o="a c b" ;; 4) o="c b a" ;; 5) o="b a c" ;;
      esac
      set -- $o; LIST="$LIST $b:1:$1 $b:2:$2 $b:3:$3"
    elif [ $((b % 2)) = 1 ]; then LIST="$LIST $b:1:a $b:2:b"; else LIST="$LIST $b:1:b $b:2:a"; fi
  done
fi
for ent in $LIST; do
  bn=${ent%%:*}; rest=${ent#*:}; pos=${rest%%:*}; arm=${rest#*:}
  tag=$(printf "b%02dp%d-%s%s" "$bn" "$pos" "$arm" "$RUN_TAG"); R=$OUTR/$tag
  [ -e "$DR/STOP" ] && { echo "STOP file present, ending before $tag"; exit 0; }
  got=0
  for _ in $(seq 1 1080); do
    if mkdir "$LOCK" 2>/dev/null; then echo "window-policy $tag $(date -u +%FT%TZ)" >"$LOCK/owner"; got=1; break; fi
    sleep 5
  done
  [ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
  echo "=== $tag $(date -u +%FT%TZ)"
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU busy, skipping $tag"; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; continue
  fi
  mkdir -p "$R"; echo "block=$bn pos=$pos arm=$arm" >"$R/ARM.txt"
  settle "$R"
  case $arm in
    a) ours "$tag" "$R" "$A_BIN" "$A_ENV" ;;
    b) ours "$tag" "$R" "$B_BIN" "$B_ENV" ;;
    c) ours "$tag" "$R" "$C_BIN" "$C_ENV" ;;
  esac
  for lg in "$R/inference.log"; do [ -r "$lg" ] && grep -a -E "arena|huge|PCIe probe|pcie_frac|CPU pool|pool workers|expert cache|memory guard|Cpus|pinned|affin" "$lg" | head -60 | cut -c1-300; done >"$R/startup.txt"
  { echo "after the run: $(date -u +%FT%TZ) $(cat /proc/loadavg)"; ps -eo pid,etime,pcpu,cmd --sort=-pcpu | sed -n 2,4p | cut -c1-200; } >>"$R/settle.txt"
  validity "$R"
  echo "arm done $tag $(date -u +%FT%TZ)"
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null
  sleep 15
done
[ -r "$DR/tools/windowpolicy-analyze.py" ] && python3 -I "$DR/tools/windowpolicy-analyze.py" "$OUTR" > "$OUTR/ANALYSIS.$(date -u +%Y%m%dT%H%M%SZ).txt" 2>&1
echo "window-policy job done $(date -u +%FT%TZ)"
