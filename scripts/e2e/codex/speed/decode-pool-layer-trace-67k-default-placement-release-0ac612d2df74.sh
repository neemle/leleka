#!/usr/bin/env bash
# HOLDER JOB. Plan 6b: host timers of the CPU-expert pool per layer-window (hex-finish, release 0ac612d2df74 = 83bdd85bb482 + only the trace,
# LELEKA_POOL_TIMING=layers -> `leleka-serve pool-layer {layer, tok, experts, entries, workers, wall, stages, ph[...]}` lines in engine.log).
# Only the OLD placement (arm TP: EXPERT_PER_LAYER=yes, PCIe share 0.45), 67k replay (nestng-crm-r2, 30 requests), arm profile, no CUPTI, no step
# profile, n=2. The candidate placement (quota=no + PCIe 0.65) with the same trace is hex-finish's block D.1/PT.1/PT.2 (same package, same cell), not repeated here. The package is read through the layout ours-pkg-0ac612d2df74 (symlink to the
# read-only prefill-latency/pkg-0ac612d2df74); state and prefix are prepared by `up --mode none` (SPD_PREPARE=1) in our own ours-state/prefix-0ac612d2df74.
unset SPD_VARIANTS SPD_CELLS SPD_OUT SPD_MAX SPD_TUNES SPD_BIN SPD_TAG SPD_TRIG_LINES SPD_ARM_PROFILE SPD_PREPARE
CMP=/data/leleka-e2e/codex-compare
[ -e $CMP/ours-pkg-0ac612d2df74 ] || ln -s /data/leleka-e2e/prefill-latency/pkg-0ac612d2df74 $CMP/ours-pkg-0ac612d2df74
export SPD_TAG=0ac612d2df74 SPD_ARM_PROFILE=1 SPD_PREPARE=1 SPD_MAX=30
export SPD_VARIANTS="TP.1 TP.2"
export SPD_CELLS=$CMP/runs/main/VANL/nestng-crm-r2
export SPD_OUT=/data/leleka-e2e/spd-gap/runs/decode-pool-layer-trace-67k-default-placement-release-0ac612d2df74
exec bash /data/leleka-e2e/spd-gap/tools/spd_ab_job_z.sh
