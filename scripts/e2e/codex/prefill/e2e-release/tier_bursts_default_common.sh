#!/usr/bin/env bash
# Sourced by the stubs of the confirmation series of the DEFAULT 5090 profile with the lossy route tail skip ON (owner decision 2026-11-13, docs/deploy.md section 4,
# step-ledger H9) and the tier swap bursts ON (owner decision 2026-11-13, step-ledger 6c paragraph). Everything comes from the profile keys of the package ONLY: the stub unsets every
# route/placement/adapt variable of the shell, so a pass proves the profile alone delivers `LELEKA_ROUTE_TAIL_SKIP=7`, `..._MAX_CACHED=100`, `LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2`, `..._ADAPT_SWAPS=48`, pcie_frac=0.65 and expert_per_layer=0.
TBD_TOOLS=/data/leleka-e2e/prefill-latency/tools
TBD_TAG=26647522b115
TBD_RUN=/data/leleka-e2e/prefill-latency/runs/e2e-codex-ttt-and-crm-release-$TBD_TAG-owner-default-tail-skip-and-tier-bursts
TBD_TARBALL=/data/leleka-e2e/prefill-latency/release-tier-bursts-default/leleka-0.1.0-$TBD_TAG-linux-x86_64.tar.xz
TBD_TARBALL_SHA256=d38a8abf21f8e560719ee5eab00aebe8d9c5338d72f4c0201814c8b60f14e9ba
TBD_STATE=/data/leleka-e2e/codex-compare/ours-state-$TBD_TAG

# $1 repetition: the proof lines of the block after the warm-up cell: tail skip announced, the tail skip and adapt keys in the `up` engine environment line, the placement in the meta config
tbd_proof_lines() {
  local rep=$1 stack=$TBD_RUN/LEL/stack-r$1
  grep -a -m1 "EXPERIMENTAL route tail skip is ON (LELEKA_ROUTE_TAIL_SKIP=7" "$TBD_STATE/logs/engine.log" || return 1
  grep -a -m1 "engine environment:" "$stack/up-foreground.txt" | grep -q "LELEKA_ROUTE_TAIL_SKIP=7 .*LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100\|LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED=100 .*LELEKA_ROUTE_TAIL_SKIP=7" || return 2
  grep -a -m1 "engine environment:" "$stack/up-foreground.txt" | grep -qE "LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=2( |$)" || return 4
  grep -a -m1 "engine environment:" "$stack/up-foreground.txt" | grep -qE "LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS=48( |$)" || return 5
  grep -a "leleka-serve meta: config" "$TBD_STATE/logs/engine.log" | tail -1 | grep -q "expert_per_layer=0 .*pcie_frac=0.65" || return 3
}

# $1 repetition, $2 job pid: writes tier-bursts-default-proof-r$1.txt, or ABORT-tier-bursts-default-r$1.txt with the failing check (no kill: a human decides)
tbd_watch_proof() {
  local rep=$1 job_pid=$2 smoke=$TBD_RUN/LEL/smoke-mini-r10$1/cell.json rc
  until [ -f "$smoke" ]; do kill -0 "$job_pid" 2>/dev/null || return 0; sleep 20; done
  if tbd_proof_lines >"$TBD_RUN/tier-bursts-default-proof-r$rep.txt"; then
    grep -a -m1 "engine environment:" "$TBD_RUN/LEL/stack-r$rep/up-foreground.txt" >>"$TBD_RUN/tier-bursts-default-proof-r$rep.txt"
    grep -a "leleka-serve meta: config" "$TBD_STATE/logs/engine.log" | tail -1 >>"$TBD_RUN/tier-bursts-default-proof-r$rep.txt"
  else
    rc=$?; echo "proof check $rc failed after the warm-up cell of repetition $rep ($(date -u +%FT%TZ)): 1 = no ON line, 2 = tail skip keys not in the engine environment line, 3 = placement, 4 = ADAPT_EVERY not 2, 5 = ADAPT_SWAPS not 48" >"$TBD_RUN/ABORT-tier-bursts-default-r$rep.txt"
  fi
}

# $1 repetition: guards, a clean environment, the watcher, then the job (exec)
tbd_run() {
  unset CMP_ARM CMP_TASKS CMP_OPTIONAL CMP_REPS CMP_VANILLA_LOSSY CMP_WALL CMP_ROUNDS CMP_RUN CMP_TARBALL CMP_ARM_PROFILE_SET CMP_ARM_PROFILE_OFF CMP_OURS_TAG
  unset LELEKA_ORIGINAL_SERVE_ADAPT_EVERY LELEKA_ORIGINAL_SERVE_ADAPT_SWAPS LELEKA_ROUTE_TAIL_SKIP LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED LELEKA_ORIGINAL_SERVE_PCIE_FRAC LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER STRATA_ROUTE_TAIL_SKIP
  local rep=$1 got
  got=$(sha256sum "$TBD_TARBALL" | cut -d' ' -f1)
  [ "$got" = "$TBD_TARBALL_SHA256" ] || { echo "tarball sha256 $got differs from $TBD_TARBALL_SHA256: stop"; exit 5; }
  mkdir -p "$TBD_RUN"
  for v in VAN VANL; do [ -e "$TBD_RUN/$v" ] || ln -s /data/leleka-e2e/codex-compare/runs/main/$v "$TBD_RUN/$v"; done
  export CMP_ARM=ours CMP_TASKS="ttt nestng-crm" CMP_REPS="$rep" CMP_RUN=$TBD_RUN CMP_OURS_TAG=$TBD_TAG CMP_TARBALL=$TBD_TARBALL
  echo "tail skip and tier bursts default series rep $rep: tarball sha256 $got, no route/placement variable exported" >>"$TBD_RUN/series-start.txt"
  ( tbd_watch_proof "$rep" "$$" ) </dev/null >/dev/null 2>&1 &
  exec bash "$TBD_TOOLS/cmp_codex_job_profile.sh"
}
