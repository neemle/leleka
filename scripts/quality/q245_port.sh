#!/usr/bin/env bash
# 245k equivalence test, port side: teacher-forced replay of a q245_prep capture dir by the port's replay smoke, production shape, top-16 logprobs of every row.
# HOLDER JOB payload (the stub in ~/work/gpu-runs/holder2/jobs/<name>.sh only sets the knobs and execs this; the holder passes the sealed KAR descriptor).
# Copy of the shape of windowpolicy-id.sh (docs/experiments/window-policy-5090.md): shipped `rtx5090-32g` engine environment, adaptive window, adaptive tier,
# upstream ranked expert profile, seed OFF, PCIe share 0.45, prefix cache 6144 MiB with the tail mode of the arm.
#   Q_LABEL      run name (output $Q/runs/$Q_LABEL/port.full)                 (required)
#   Q_CAP        capture dir name under $Q/inputs/$Q_DATA (cap-<name>)        (required)
#   Q_DATA       data dir under $Q/inputs (default data; data-s3 = the Codex rounds)   Q_MANIFEST  its manifest (default $Q/inputs/MANIFEST.sha256)
#   Q_ARMS       LELEKA_REPLAY_ARMS, label=mode,...; the literal @PF@ expands to the production arm flags   (required)
#   Q_PREFIX_MIB prefix cache budget (default 6144; `none`: no prefix cache, every request prefills cold)
#   Q_ENV        extra KEY=VALUE words for the process (override the defaults below)
#   Q_BIN        test executable (default $Q/bin/rt-q245)
#   Q_MAX_NEW    cap on the forced tokens per request (default: the whole recorded reply)
# Every input is checked against $Q/inputs/MANIFEST.sha256 first.
set -uo pipefail
Q=/data/leleka-e2e/quality-245k
LOCK=/data/leleka-e2e/gpu.lock
LABEL=${Q_LABEL:?Q_LABEL}; CAP=${Q_CAP:?Q_CAP}; ARMS=${Q_ARMS:?Q_ARMS}
BIN=${Q_BIN:-$Q/bin/rt-q245}
PREFIX=${Q_PREFIX_MIB:-6144}
O=$Q/runs/$LABEL
mkdir -p "$O"
( cd / && sha256sum --quiet -c "${Q_MANIFEST:-$Q/inputs/MANIFEST.sha256}" ) || { echo "q245: MANIFEST.sha256 check failed" >&2; exit 3; }
[ -x "$BIN" ] || { echo "missing $BIN" >&2; exit 3; }
PF='!orig!fast!nocluster!store!qpf!gpool!mspan'
ARMS=${ARMS//@PF@/$PF}
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=$HOME/leleka-gates/assets
G=$HOME/work/gpu-runs
unset LELEKA_SPEC LELEKA_SPEC_ADAPTIVE LELEKA_SPEC_SUFFIX LELEKA_SPEC_POLICY LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB \
  LELEKA_FOOTPRINT_LEGACY LELEKA_SM120_ATTN_DAILY LELEKA_DRAFT_FUSED_COMMIT LELEKA_DRAFT_ROUND LELEKA_ROUTE_TAIL_SKIP
DEFAULTS=(
  LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
  LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
  LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
  LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.45
  LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
  LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=/data/leleka-e2e/decode/assets/expert-profile-upstream.bin
  LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt
  LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto LELEKA_CHAIN=all
  LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=4 LELEKA_ORIGINAL_SERVE_SEED=off
  LELEKA_SM120_ATTN_DAILY_MTP=1
  LELEKA_SPEC_STATS=1 LELEKA_SPEC_TRACE=1 LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1 LELEKA_TRACE_PREFILL_R=1 LELEKA_TRACE_LOGPROBS=16
  LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_REPLAY_DIR=$Q/inputs/${Q_DATA:-data}/cap-$CAP LELEKA_REPLAY_FORCE=1 "LELEKA_REPLAY_ARMS=$ARMS"
)
[ "$PREFIX" = none ] || DEFAULTS+=(LELEKA_REPLAY_PREFIX_MIB=$PREFIX)
[ -z "${Q_MAX_NEW:-}" ] || DEFAULTS+=(LELEKA_REPLAY_MAX_NEW=$Q_MAX_NEW)
got=0
for _ in $(seq 1 4320); do
  if mkdir $LOCK 2>/dev/null; then echo "quality-245k $LABEL $(date -u +%FT%TZ)" >$LOCK/owner; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
trap 'rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null' EXIT
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "=== $LABEL arms=[$ARMS] cap=$CAP prefix=$PREFIX extra=[${Q_ENV:-}] MemAvailable GiB: $avail"
if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; exit 4; fi
{ date -u +%FT%TZ; uname -r; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv,noheader; sha256sum "$BIN"; cat $Q/inputs/MANIFEST.sha256 | wc -l
  printf '%s\n' "${DEFAULTS[@]}" ${Q_ENV:-} | sed 's/^/ENV /'; } > $O/header.txt
echo "start $(date -u +%FT%TZ)"
env "${DEFAULTS[@]}" ${Q_ENV:-} nice -n 5 "$BIN" --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke > $O/port.full 2>&1
echo "rc=$? label=$LABEL"; date -u +%FT%TZ
grep -a -E "^REPLAY #|REPLAY PASS|test result|panicked|FAILED|expert cache [0-9]+ slots|REPLAY-ARM" $O/port.full | cut -c1-230 | tail -60
sha256sum $O/port.full
