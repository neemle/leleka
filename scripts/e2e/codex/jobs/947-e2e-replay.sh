set -uo pipefail
# claude/e2e: offline replay of the captured real Codex sessions (943b tic-tac-toe: conversation cache; 945 CRM: prefix cache auto)
# through the Original serve stack in one process each: greedy, recorded output length as the budget. Reports weighted decode tok/s.
A=/home/para/work/leleka/models/leleka-gates/assets; G=$HOME/work/gpu-runs
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=2048 LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$G/baseline/profile.bin LELEKA_GRAPH_EXEC_REUSE=off LELEKA_SERVE_PROFILE=1
export LELEKA_ORIGINAL_SERVE_REPLAY=yes
BIN=$HOME/work/leleka-e2e/bin-sm120/leleka-runtime-tests
mkdir -p $HOME/work/leleka-e2e/runs/947-replay
date -u +%FT%TZ; sha256sum $BIN
echo "=== replay 943b-codex-ttt (conversation cache)"
LELEKA_REPLAY_DIR=$HOME/work/codex-e2e/capture/943b-codex-ttt $BIN --ignored --test-threads=1 --nocapture original_serve_replay_smoke > $HOME/work/leleka-e2e/runs/947-replay/ttt.log 2>&1
grep -E '^REPLAY (SUMMARY|config)|test result|panicked' $HOME/work/leleka-e2e/runs/947-replay/ttt.log
echo "=== replay 945-codex-crm (prefix cache auto)"
LELEKA_REPLAY_PREFIX_MIB=auto LELEKA_REPLAY_DIR=$HOME/work/codex-e2e/capture/945-codex-crm $BIN --ignored --test-threads=1 --nocapture original_serve_replay_smoke > $HOME/work/leleka-e2e/runs/947-replay/crm.log 2>&1
grep -E '^REPLAY (SUMMARY|config)|test result|panicked' $HOME/work/leleka-e2e/runs/947-replay/crm.log
date -u +%FT%TZ
