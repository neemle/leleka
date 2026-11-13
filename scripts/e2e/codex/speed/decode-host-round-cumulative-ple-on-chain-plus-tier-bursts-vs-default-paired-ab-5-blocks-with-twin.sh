#!/usr/bin/env bash
# HOLDER JOB. Plan 6c, the cumulative paired A/B of the host-round candidates against the owner default, no profile in any arm:
#   D   the default of this build (adapt every 4 rounds, up to 96 swaps; PLE rows gathered after the draft)     DT  its A/A twin (the noise floor of the pairs D.k / DT.k)
#   C   LELEKA_PLE_ON_CHAIN=on + LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2 + _ADAPT_SWAPS=48 (placement class: needs the control gate before any default)
# 67k replay (nestng-crm-r2, 30 requests), ONE build (71354841ede0), five blocks, orders rotated. Report: ab_report.py RUN D C ; ab_report.py RUN D DT (A/A) ; host_round_spans.py needs a profile and is not used.
unset PF_VARIANTS PF_CELLS PF_OUT PF_MAX PF_CLIENT PF_RELEASE_TAG PF_STATE PF_PREFIX PF_PKG PF_TARBALL HR_TRIG_LINES
export PF_PKG=/data/leleka-e2e/prefill-latency/host-round/pkg-71354841ede0 PF_RELEASE_TAG=71354841ede0
export PF_TARBALL=/data/leleka-e2e/prefill-latency/host-round/release/leleka-0.1.0-71354841ede0-linux-x86_64.tar.xz
export PF_STATE=/data/leleka-e2e/prefill-latency/host-round/state-71354841ede0 PF_PREFIX=/data/leleka-e2e/prefill-latency/host-round/prefix-71354841ede0
export PF_VARIANTS="D.1 C.1 DT.1 C.2 D.2 DT.2 DT.3 D.3 C.3 C.4 DT.4 D.4 D.5 DT.5 C.5" PF_MAX=30
export PF_CELLS=/data/leleka-e2e/codex-compare/runs/main/VANL/nestng-crm-r2
export PF_OUT=/data/leleka-e2e/prefill-latency/runs/decode-host-round-cumulative-ple-on-chain-plus-tier-bursts-vs-default-paired-ab-5-blocks-with-twin
exec bash /data/leleka-e2e/prefill-latency/tools/host_round_ab_job.sh
