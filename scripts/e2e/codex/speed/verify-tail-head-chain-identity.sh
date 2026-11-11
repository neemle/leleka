#!/usr/bin/env bash
# identity gate (teacher forced, test binary rt-tail) of LELEKA_SM120_HEAD_CHAIN_BATCH (ledger R8); reference = idP1.full of verify-new-switches-identity, SKIP_P1=1
# P2 HEAD_CHAIN_BATCH alone, P3 the final 5090 profile set (SIDE_*, prelude, fused commit, combine vec4, down sub16, hits in combine) + HEAD_CHAIN_BATCH; each process has the A/A pair I1/I2
export D=/data/leleka-e2e/spd-gap/dt ID_BIN=rt-tail ID_OUT=/data/leleka-e2e/spd-gap/runs/verify-tail-head-chain-identity MAX_NEW=240 ADAPT=4 SKIP_P1=1
mkdir -p "$ID_OUT"; [ -f "$ID_OUT/idP1.full" ] || cp -p /data/leleka-e2e/spd-gap/runs/verify-s11-s9-u5a-identity/idP1.full "$ID_OUT/idP1.full"
B="LELEKA_SM120_ATTN_DAILY_MTP=1 LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1"
export P1_ENV="$B"
export P2_ENV="$B LELEKA_SM120_HEAD_CHAIN_BATCH=1"
export P3_ENV="$B LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_COMBINE_VEC4=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1 LELEKA_SM120_HEAD_CHAIN_BATCH=1"
exec bash /data/leleka-e2e/spd-gap/tools/verify-switches-identity.sh
