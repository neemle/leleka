# claude/chain-kernels: effect of the MTP draft vocabulary on acceptance and decode speed in agent traffic (coordinator request): the first 30 requests of the
# two captured Codex sessions (943b tic-tac-toe, conversation cache; 945 CRM, prefix cache auto) replayed through the port with the reference configuration
# (auto per-layer expert slots, spec_min_p 0.5, LELEKA_CHAIN=0 so only the vocabulary differs), three draft vocabularies:
#   V0 = none (full 248,320-row head), V1 = the Original's shipped subset (106,299 ids, English/code + CJK), V3 = V1 + every Cyrillic token (124,737 ids).
# Trimmed on the coordinator's decision: ONLY the CRM session (3 arms) plus one 6-prompt corpus arm with V3 (the Ukrainian prompt 3 tokens per round with the Cyrillic
# union; the none / shipped numbers of the same corpus are in ledger job 9004, port-corpus-b / port-corpus-rt). Model job, 4 arms of ~7 min.
set -uo pipefail
A=/home/para/work/leleka/models/leleka-gates/assets; G=$HOME/work/gpu-runs
export LD_LIBRARY_PATH=$HOME/cuda-toolkits/cublas-12.9.1.4/lib:$HOME/cuda-toolkits/13.2.2/lib64:${LD_LIBRARY_PATH:-}
export LELEKA_STRA169_KAR_PROVENANCE=$A/qwen-iq3-s-l2-v4.kar.provenance.json
export LELEKA_STRA169_IQ3S_SHARD0=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export LELEKA_STRA169_IQ3S_SHARD1=$A/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
export LELEKA_STRA169_MTP_PACK=$A/data/mtp-rt LELEKA_STRA169_MTP_STAGING=$G/mtp-staging-own
export LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=yes LELEKA_ORIGINAL_SERVE_PCIE_FRAC=0.55 LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=auto
export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE=$G/baseline/profile.bin LELEKA_GRAPH_EXEC_REUSE=off LELEKA_SERVE_PROFILE=1
export LELEKA_ORIGINAL_SERVE_REPLAY=yes LELEKA_ORIGINAL_SERVE_BUDGET_GIB=30 LELEKA_REPLAY_COUNT=30 LELEKA_REPLAY_SPEC_MIN_P=0.5 LELEKA_CHAIN=0
BIN=${BIN:-$HOME/work/chain-bin/rt-t2}
OUT=$HOME/work/chain-bin/runs/9c7-vocab; mkdir -p $OUT
# V3 staging: the MTP pack's heavy files by symlink, the draft vocabulary replaced
V3=$HOME/work/chain-bin/rt-v3; mkdir -p $V3
for f in dense.bin dense.txt experts.bin; do ln -sf $A/data/mtp-rt/$f $V3/$f; done
cp $HOME/work/chain-bin/draft_vocab_plus_cyr.bin $V3/draft_vocab.bin
date -u +%FT%TZ; sha256sum $BIN $A/data/mtp-rt/draft_vocab.bin $V3/draft_vocab.bin
arm() { # name session rt_dir_or_none prefix_mib
  echo "=== arm $1: session=$2 rt=$3"; date -u +%FT%TZ
  local env_rt=()
  [ "$3" != none ] && env_rt=(LELEKA_ORIGINAL_SERVE_RT_DIR=$3)
  env "${env_rt[@]}" LELEKA_REPLAY_DIR=$HOME/work/codex-e2e/capture/$2 ${4:+LELEKA_REPLAY_PREFIX_MIB=$4} $BIN --ignored --test-threads=1 --nocapture original_serve_replay_smoke > $OUT/$1.log 2>&1
  grep -E '^REPLAY (SUMMARY|config)|test result|panicked' $OUT/$1.log | cut -c1-400
  awk '/^REPLAY #[0-9]+ file/{for(i=1;i<=NF;i++){split($i,k,"="); if(k[1]=="produced")p+=k[2]; if(k[1]=="rounds")r+=k[2]}} END{if(r>0) printf "tokens_per_round=%.3f (%d tokens / %d rounds)\n", p/r, p, r}' $OUT/$1.log
}
arm crm-V1 945-codex-crm $A/data/mtp-rt auto
arm crm-V0 945-codex-crm none auto
arm crm-V3 945-codex-crm $V3 auto
# the 6-prompt corpus with V3 (configuration of ledger job 9004 port-corpus-rt: static 2048 slots, standard profile)
( source ~/work/ledger/ledger-common.sh; export BIN
  port_corpus chain-vocab-corpus-V3 0 0 LELEKA_ORIGINAL_SERVE_RT_DIR=$V3 LELEKA_CHAIN=0
  grep -E "DBG corpus [0-9]+ output" $OUT/chain-vocab-corpus-V3.full | cut -c1-120 ) 2>&1 | tee $OUT/corpus-V3.log
date -u +%FT%TZ
