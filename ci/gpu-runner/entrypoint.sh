#!/usr/bin/env bash
# Registers an ephemeral runner, runs exactly one job, exits. The registration token arrives on stdin only, so it is
# in no file, no container environment and no `docker inspect` output.
set -euo pipefail

: "${RUNNER_REPO_URL:?}" "${RUNNER_NAME:?}" "${RUNNER_LABELS:?}" "${RUNNER_MAX_SECONDS:?}"

IFS= read -r registration_token
registration_token="${registration_token//[^A-Za-z0-9]/}"
[[ -n "$registration_token" ]] || { echo 'no registration token on stdin' >&2; exit 2; }

cd /home/runner/actions-runner
./config.sh --unattended --ephemeral --disableupdate --replace \
  --url "$RUNNER_REPO_URL" --token "$registration_token" \
  --name "$RUNNER_NAME" --labels "$RUNNER_LABELS" --work /home/runner/_work
unset registration_token

# Bounds the whole wait plus job, so a forgotten supervisor cannot leave a runner listening.
exec timeout --signal=INT --kill-after=60 "$RUNNER_MAX_SECONDS" ./run.sh
