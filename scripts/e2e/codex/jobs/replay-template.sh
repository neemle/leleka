set -uo pipefail
# Template of a holder job that replays captured Codex traffic (copy to ~/work/gpu-runs/holder2/jobs/NNN-name.sh and edit).
# Captures: ~/work/codex-e2e/capture/<run>/req-NNNNNN.json (+ prompts.ids / generated.ids, one comma-separated line per request),
# written by leleka-inference when LELEKA_CAPTURE_DIR is set (the Codex jobs 943 / 945 do). PRIVATE data, never in Git.
# The replay runs the real Original serve stack in one process (no HTTP): greedy, recorded output length as the budget,
# prints one `REPLAY #n ...` line per request and `REPLAY SUMMARY ... weighted_decode_tok_s=...`.
source ~/work/gpu-runs/holder2/dec-common.sh 2>/dev/null || true   # LD_LIBRARY_PATH, asset paths, expert-tier environment
A=/home/para/work/leleka/models/leleka-gates/assets; G=$HOME/work/gpu-runs
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$G/baseline/profile.bin LELEKA_GRAPH_EXEC_REUSE=off
export LELEKA_ORIGINAL_SERVE_REPLAY=yes
export LELEKA_REPLAY_DIR=${LELEKA_REPLAY_DIR:-$HOME/work/codex-e2e/capture/943-codex-ttt}
# knobs: LELEKA_REPLAY_FIRST / _COUNT (window), LELEKA_REPLAY_SPEC_MIN_P, LELEKA_REPLAY_CAPACITY, LELEKA_REPLAY_PREFIX_MIB=auto
date -u +%FT%TZ; sha256sum $HOME/work/leleka-e2e/bin-sm120/leleka-runtime-tests
$HOME/work/leleka-e2e/bin-sm120/leleka-runtime-tests --ignored --test-threads=1 --nocapture original_serve_replay_smoke 2>&1 | grep -E '^REPLAY|test result|panicked|FAILED'
date -u +%FT%TZ
