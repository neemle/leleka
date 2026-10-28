set -uo pipefail
# claude/upstream-rest idle-gap steps (a) QSA prefix-copy overlap, (b) GDN state pool, (c) MoE span cache: PAIRED before/after on the real stack, the 5-turn ~245k long session
# (chunk 8192, grid 8192), one binary (bin-e2e4). after = the branch defaults (the three switches on); before = the same binary with LELEKA_PREFILL_QSA_PREFETCH=0 LELEKA_PREFILL_GDN_POOL=0 LELEKA_PREFILL_MOE_SPAN_CACHE=0.
# order before1 after1 after2 before2. Identity gate: rest-qpf-id2 (945-codex-crm, 108 chunks) and rest-qpf-256k(-b) (night5, 34 chunks), all arms identical.
export E2E_BIN=$HOME/work/leleka-rest/bin-e2e4
sha256sum $E2E_BIN/*
for arm in before1 after1 after2 before2; do
  ( export E2E_OUT=$HOME/work/leleka-e2e/runs/rest-gap-$arm
    export LELEKA_BRINGUP_TRACE=1 LELEKA_PREFIX_TRACE=1
    export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto E2E_GPU_BUDGET=32212254720
    export E2E_ENGINE_ARGS="--prefix-cache-mib auto --prefix-cache-tail reply --original-prefill-capacity 8192 --prefix-cache-block 8192 --spec-min-p 0"
    export E2E_SAMPLE_S=10 LELEKA_CHAIN=all
    export LELEKA_CAPTURE_DIR=$HOME/work/codex-e2e/capture/rest-gap-$arm
    export E2E_STATUS_FILE=$HOME/work/codex-e2e/STATUS.txt
    export E2E_RUN_CMD="python3 -I $HOME/work/codex-e2e/long-session.py --src $HOME/work/leleka-head/src/crates --turns 5 --target-tokens 245000 --max-output 300"
    case $arm in before*) export LELEKA_PREFILL_QSA_PREFETCH=0 LELEKA_PREFILL_GDN_POOL=0 LELEKA_PREFILL_MOE_SPAN_CACHE=0;; esac
    rm -rf $E2E_OUT $LELEKA_CAPTURE_DIR
    echo "=== $arm $(date -u +%FT%TZ)"
    bash $HOME/work/leleka-e2e/scripts/e2e/run-e2e.sh 2>&1 | grep -a -E "^\{|expert cache|PREFILL-PROFILE|request outcome|ready after|rc=|refus|error|Error" | cut -c1-400
    echo "run-e2e done $arm $(date -u +%FT%TZ)" )
done
