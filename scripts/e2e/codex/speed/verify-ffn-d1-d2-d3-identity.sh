#!/usr/bin/env bash
# identity gate (teacher forced, one test binary rt-ffn-switches) of the three FFN-phase verify switches; reference = idP1.full of verify-new-switches-identity (lever 1 + MTP attention, switches off), SKIP_P1=1
# P2 DOWN_SUB16 (D1), P3 HITS_IN_COMBINE (D2), P4 WAIT_M_ROWS (D3), P5 the 5090 profile set (SIDE_MIXER/QSA/SHARED, QSA prelude, fused commit) + all three; each process has the A/A pair I1/I2
export D=/data/leleka-e2e/spd-gap/dt ID_BIN=rt-ffn-switches ID_OUT=/data/leleka-e2e/spd-gap/runs/verify-ffn-d1-d2-d3-identity MAX_NEW=240 ADAPT=4 SKIP_P1=1
mkdir -p "$ID_OUT"; [ -f "$ID_OUT/idP1.full" ] || cp -p /data/leleka-e2e/spd-gap/runs/verify-s11-s9-u5a-identity/idP1.full "$ID_OUT/idP1.full"
B="LELEKA_SM120_ATTN_DAILY_MTP=1 LELEKA_SM120_ATTN_DAILY=1 LELEKA_SM120_GU_SWIGLU=1"
export P1_ENV="$B"
export P2_ENV="$B LELEKA_SM120_DOWN_SUB16=1"
export P3_ENV="$B LELEKA_SM120_HITS_IN_COMBINE=1"
export P4_ENV="$B LELEKA_SM120_WAIT_M_ROWS=1"
export P5_ENV="$B LELEKA_SM120_SIDE_MIXER=1 LELEKA_SM120_SIDE_QSA=1 LELEKA_SM120_SIDE_SHARED=1 LELEKA_SM120_FUSED_QSA_PRELUDE=1 LELEKA_DRAFT_FUSED_COMMIT=1 LELEKA_SM120_DOWN_SUB16=1 LELEKA_SM120_HITS_IN_COMBINE=1 LELEKA_SM120_WAIT_M_ROWS=1"
exec bash /data/leleka-e2e/spd-gap/tools/verify-switches-identity.sh
