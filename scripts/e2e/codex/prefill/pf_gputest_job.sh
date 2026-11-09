#!/usr/bin/env bash
# GPU-ignored unit tests of the driver crate (`cargo test -p leleka-cuda-driver --features cuda-driver --lib`), run from the release test binary of a package.
# HOLDER JOB (same GPU lock and holder checks as pf_ab_job.sh). Test tooling, never in serving.
#   PF_TEST_BIN      the test binary (built with `cargo test --release --no-run`; sha256 is recorded in the log)
#   PF_TEST_FILTERS  space separated test name filters; each runs as `BIN --ignored --test-threads=1 --nocapture FILTER`
#   PF_OUT           result directory (one <filter>.log per filter and a summary.txt)
set -uo pipefail
RUN=${PF_OUT:?}
BIN=${PF_TEST_BIN:?}
FILTERS=${PF_TEST_FILTERS:?}
LOCK=/data/leleka-e2e/gpu.lock
G=$HOME/work/gpu-runs
CUBLAS=$HOME/cuda-toolkits/cublas-12.9.1.4/lib
FD=${LELEKA_STRA169_KAR_FD:-}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job-$(date -u +%H%M%S).log") 2>&1
log() { echo "[pf $(date -u +%T)] $*"; }
readlink "/proc/self/fd/$FD" 2>/dev/null | grep -q '^/memfd:' || { echo "needs the holder's sealed memfd"; exit 3; }
[ -d "$G/MODEL.lock" ] || { echo "MODEL.lock is not held"; exit 3; }
[ -x "$BIN" ] || { echo "no test binary $BIN"; exit 3; }
got=0; for _ in $(seq 1 4320); do if mkdir "$LOCK" 2>/dev/null; then echo "prefill-latency $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi; sleep 5; done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; exit 3; }
cleanup() { rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; }
trap cleanup EXIT
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "something uses the GPU"; exit 3; }
export LD_LIBRARY_PATH=$CUBLAS:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
log "binary $(sha256sum "$BIN" | cut -c1-16) filters [$FILTERS]"
: > "$RUN/summary.txt"
for f in $FILTERS; do
  nice -n 5 "$BIN" --ignored --test-threads=1 --nocapture "$f" > "$RUN/$f.log" 2>&1; rc=$?
  echo "$f rc=$rc $(grep -a -E '^test result' "$RUN/$f.log" | tail -1)" | tee -a "$RUN/summary.txt"
done
log done
