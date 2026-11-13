#!/usr/bin/env bash
# Queue stub of the orchestrator sub-agent smoke (docs/experiments/orchestrator-subagents-smoke.md): the real Codex CLI 0.163.0 told to act as an orchestrator on the
# nestng-crm task (spawn a backend and a frontend sub-agent), release 83bdd85bb482 (owner default), 1 repetition, orchestrator cell wall limit 1500 s, then the
# single-agent control cell (unchanged nestng-crm, wall limit 900 s). The job refuses to start when an input differs from INPUTS.sha256 or the PROVENANCE commit is not 83bdd85bb482.
unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF CMP_OURS_TAG CMP_CONTROL CMP_WALL_ORCH CMP_WALL_CONTROL
export CMP_OURS_TAG=83bdd85bb482 CMP_CONTROL=1 CMP_WALL_ORCH=1500 CMP_WALL_CONTROL=900 CMP_ROUNDS=400
J=/data/leleka-e2e/prefill-latency/orchestrator-subagents-smoke/tools/orchestrator_smoke_job.sh
[ "$(sha256sum $J | cut -c1-64)" = "9a3590bbb5c1fbb9b2f02809f8f4203abf7d2e5d502754137ba853b998a45772" ] || { echo "job script differs from the reviewed one"; exit 3; }
exec bash $J
