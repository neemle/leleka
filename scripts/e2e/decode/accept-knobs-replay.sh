#!/usr/bin/env bash
# Stage 6d (tokens per round): teacher-forced replay of the REAL Codex session capture cap-s3 (33 requests of a 177k-232k session, recorded replies capped at 400 tokens)
# in ONE test-binary process with several speculation policies as LELEKA_SPEC_ARMS, in the shipped decode shape: the engine_env of the release profile rtx5090-32g
# (read from the frozen profile json, so the arm cannot drift from the release), auto expert slots, upstream ranked profile, MTP draft vocabulary subset (rt dir).
# Every arm decodes exactly the recorded text (LELEKA_REPLAY_FORCE=1), so the arms differ only in how they speculate: tokens per round, ms per round and decode tok/s of
# all arms come from identical work, arm order rotated over the repetitions. HOLDER JOB (needs the sealed KAR memfd of the holder). Test tooling, never in serving.
#   ARMS    LELEKA_SPEC_ARMS list (required); arm 0 also runs the warm-up pass (discarded). `adaptive@P` = adaptive window with request floor P, `~key=value` = per-arm policy
#           constants (explore margin min_p_lo step alpha decay bias ceil rowq smooth measured), `fixedN@P` = the Original's `--spec N` window with floor P (fixed4@0.5 = vanilla)
#   REPS    repetitions of the arm list (default 5)     MAX_NEW  forced tokens per request (default 400, the capture's cap)
#   ENVX    extra KEY=VALUE words for the whole process (process-level knobs: LELEKA_DRAFT_VOCAB=en, LELEKA_SPEC_SUFFIX=4, ...)
#   OUT     output directory (required)                 BIN  test binary under $T/dt (default rt-main)
# Inputs live in the task directory $T and are checked against its MANIFEST.sha256 before the GPU is taken.
set -uo pipefail
T=${ACCEPT_ROOT:-/data/leleka-e2e/prefill-latency/accept-knobs}
LOCK=/data/leleka-e2e/gpu.lock
ARMS=${ARMS:?ARMS}; O=${OUT:?OUT}; REPS=${REPS:-5}; MAX_NEW=${MAX_NEW:-400}; BIN=${BIN:-rt-main}
( cd "$T" && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "accept-knobs inputs do not match MANIFEST.sha256" >&2; exit 3; }
mkdir -p "$O"
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
A=$HOME/leleka-gates/assets
G=$HOME/work/gpu-runs
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30
export LELEKA_SMOKE_PROMPT_CACHE=0 LELEKA_SERVE_PROFILE=1 LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$T/assets/expert-profile-upstream.bin
export LELEKA_ORIGINAL_SERVE_RT_DIR=$A/data/mtp-rt LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto
# the release profile's engine_env, verbatim (tier layout, PCIe share, seed, sm_120 kernels, graph reuse, ...)
eval "$(python3 -I -c 'import json,shlex,sys; [print("export %s=%s" % (k, shlex.quote(str(v)))) for k, v in json.load(open(sys.argv[1]))["engine_env"].items()]' "$T/profile-rtx5090-32g.json")"
unset LELEKA_SPEC LELEKA_SPEC_ADAPTIVE LELEKA_SPEC_SUFFIX LELEKA_ORIGINAL_SERVE_ADAPT_EVERY LELEKA_SERVE_DRAFT_AFTER_COMMIT LELEKA_PROMPT_EMBED_ALIAS LELEKA_VRAM_LEDGER LELEKA_DENSE_SLAB LELEKA_FOOTPRINT_LEGACY LELEKA_DRAFT_VOCAB
CAPDIR=$T/capture/cap-s3
shape="reply@8192/8192!orig!fast!nocluster!store!qpf!gpool!mspan"
# the holder's memfd may be the sparse PLE-only one: the test binary verifies the extents instead of the whole archive
unset LELEKA_KAR_SPARSE_EXTENTS_SHA256
if [ -n "${LELEKA_STRA169_KAR_FD:-}" ] && [ -e "/proc/self/fd/$LELEKA_STRA169_KAR_FD" ]; then
  read -r kar_size kar_blocks < <(stat -L -c '%s %b' "/proc/self/fd/$LELEKA_STRA169_KAR_FD")
  if [ $((kar_blocks * 512)) -lt $((kar_size / 2)) ]; then export LELEKA_KAR_SPARSE_EXTENTS_SHA256=${EXTENTS_SHA256:-7568b1211419a7c10a9b39a86230f75b7fa9c02839e36c9b5f2494ec7af72143}; fi
fi
echo "arms=$ARMS reps=$REPS max_new=$MAX_NEW envx=[${ENVX:-}] bin=$BIN" | tee "$O/args.txt"
env | grep -E '^(LELEKA|STRATA)_' | grep -v -E 'KAR_(FD|PROVENANCE)' | sort >"$O/env.txt"
got=0
for _ in $(seq 1 2160); do
  if mkdir $LOCK 2>/dev/null; then echo "accept-knobs replay $(date -u +%FT%TZ) $O" >$LOCK/owner; got=1; break; fi
  sleep 5
done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "MemAvailable GiB: $avail"
if [ "$avail" -lt 60 ]; then echo "abort: less than 60 GiB available"; rm -f $LOCK/owner; rmdir $LOCK; exit 4; fi
date -u +%FT%TZ
env ${ENVX:-LELEKA_X=1} LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_BRINGUP_TRACE=1 LELEKA_REPLAY_DIR=$CAPDIR LELEKA_PREFIX_TRACE=1 LELEKA_REPLAY_PREFIX_MIB=6000 \
  LELEKA_REPLAY_MAX_NEW=$MAX_NEW LELEKA_REPLAY_FORCE=1 LELEKA_REPLAY_ARMS="W=$shape" LELEKA_REPLAY_REPS=$REPS LELEKA_REPLAY_SPEC_MIN_P=0 \
  LELEKA_SPEC_ARMS="$ARMS" LELEKA_SPEC_STATS=1 \
  "$T/dt/$BIN" --ignored --exact --test-threads=1 --nocapture backend::original_serve_replay::original_serve_replay_smoke >"$O/replay.full" 2>&1
echo "rc=$?"; date -u +%FT%TZ
grep -a -E "^REPLAY PASS|test result|panicked|FAILED|expert cache [0-9]+ slots|draft-vocab|draft head over" "$O/replay.full" | cut -c1-240 | tail -60
rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null
python3 -I "$T/tools/accept-knobs-summary.py" "$O/replay.full" | tee "$O/SUMMARY.txt"
