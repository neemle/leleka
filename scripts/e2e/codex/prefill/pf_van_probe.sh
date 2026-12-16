#!/usr/bin/env bash
# Prefill fixed-latency program (step ledger A1-A3): vanilla Strata 0.2.6 answering the empty-request probe (pf_probe.py) instead of the replay; a copy of spd-gap/tools/spd_van_job2.sh without
# the engine-side profile. Holder-free window payload (started by spd_window.sh). Test tooling, never in serving.
set -uo pipefail
SPD=/data/leleka-e2e/spd-gap
PL=/data/leleka-e2e/prefill-latency
CMP=/data/leleka-e2e/codex-compare
A=/home/para/work/leleka/models/leleka-gates/assets
G=$HOME/work/gpu-runs
LOCK=/data/leleka-e2e/gpu.lock
LOSSY=${SPD_LOSSY:-0}
RUN=${SPD_RUN:-$PL/runs/probe/VANL}
CELLS=${SPD_CELLS:-"$CMP/runs/main/VANL/nestng-crm-r2"}
MAXR=${SPD_MAX:-30}
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job.log") 2>&1
log() { echo "[spd-van $(date -u +%T)] $*"; }
mkdir "$G/MODEL.lock" 2>/dev/null || { echo "MODEL.lock is held (holder still up?)"; exit 3; }
got=0; for _ in $(seq 1 4320); do if mkdir "$LOCK" 2>/dev/null; then echo "spd-gap vanilla $(date -u +%FT%TZ) $RUN" >"$LOCK/owner"; got=1; break; fi; sleep 5; done
[ $got = 1 ] || { echo "GPU lock held by: $(cat $LOCK/owner 2>/dev/null)"; rmdir "$G/MODEL.lock"; exit 3; }
S=$HOME/work/vanilla-strata/control/bin/strata
cleanup() { ( cd "$HOME/work/vanilla-strata/control" && "$S" launch --stop >/dev/null 2>&1 ); sleep 5; rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; rmdir "$G/MODEL.lock" 2>/dev/null; }
trap cleanup EXIT
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "something uses the GPU"; exit 3; }
export XDG_CONFIG_HOME=$RUN/xdg-config XDG_STATE_HOME=$RUN/xdg-state
mkdir -p "$XDG_CONFIG_HOME/strata" "$XDG_STATE_HOME"; cp ~/.config/strata/settings.json "$XDG_CONFIG_HOME/strata/"
if [ "$LOSSY" = 1 ]; then unset LELEKA_ROUTE_TAIL_SKIP LELEKA_PREFILL_CPU_SHARE; else export LELEKA_ROUTE_TAIL_SKIP=0 LELEKA_PREFILL_CPU_SHARE=0; fi
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
cd "$HOME/work/vanilla-strata/control"
t0=$(date +%s)
timeout 2400 "$S" launch --model iq3_s --family qwen --model-path "$A/model" --context 256k --kv int8 --vision off --parallel 1 --tune skip --access local --port 8090 --no-api-key --no-tui --yes >"$RUN/launch.out" 2>&1
log "launch rc=$? ready after $(( $(date +%s) - t0 )) s"
curl -fs http://127.0.0.1:8090/v1/models >"$RUN/models.json" || { log "vanilla did not become ready"; exit 4; }
MODEL=$(python3 -c "import json;print(json.load(open('$RUN/models.json'))['data'][0]['id'])")
args=(); for c in $CELLS; do args+=(--cell "$c"); done
python3 -I "$PL/tools/pf_probe.py" "${args[@]}" --url http://127.0.0.1:8090 --model "$MODEL" --out "$RUN/replay.jsonl" --max-requests "$MAXR" >"$RUN/replay.out" 2>&1
log "replay rc=$? $(wc -l <"$RUN/replay.jsonl") requests"
cp "$XDG_STATE_HOME/strata/launch/iq3_s-256k.engine.log" "$RUN/engine.log" 2>/dev/null
log "done"
