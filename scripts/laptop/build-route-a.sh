#!/usr/bin/env bash
# Linux release binaries for route A (the WSL2 bridge) of the 3080 laptop, built inside WSL for sm_86.
#
#   wsl -d Ubuntu -- bash /mnt/c/Users/pavel/work/leleka/.git/wt/<worktree>/scripts/laptop/build-route-a.sh
#
# The target directory is inside the worktree (AGENTS.md: keep WSL builds in the work folder); the result is
# <worktree>/target/release/{leleka,leleka-inference,leleka-daemon,leleka-cli,leleka-seal-exec,leleka-api}.
# Check first that no other build runs (`pgrep -a cargo`) and never start it during a GPU run.
set -euo pipefail
# shellcheck disable=SC1090
source "$HOME/.cargo/env"
worktree=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$worktree"
export CARGO_TARGET_DIR="$worktree/target"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-10}"
cargo build --release --locked -p leleka-engine-host --features sm86 \
  --bin leleka-inference --bin leleka-daemon --bin leleka-cli --bin leleka-seal-exec
cargo build --release --locked -p leleka-control-plane --bin leleka-api
cargo build --release --locked -p leleka-deploy --bin leleka
echo BUILD-DONE
