#!/usr/bin/env bash
# Refuses GPU work unless the card is readable, cool, uncapped and idle. Reads only; changes no setting.
#   gpu-preflight            before GPU work (all checks)
#   gpu-preflight --after    after GPU work (the power cap must not have dropped during the job)
set -euo pipefail

max_start_temperature_c=65
min_power_limit_w=100
max_idle_memory_mib=1024

nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,memory.used,memory.total \
  --format=csv
read -r temperature power_limit memory_used < <(nvidia-smi \
  --query-gpu=temperature.gpu,enforced.power.limit,memory.used --format=csv,noheader,nounits | tr -d ',')

fail() { echo "preflight failed: $*" >&2; exit 1; }
number='^[0-9]+(\.[0-9]+)?$'
[[ "$temperature" =~ $number ]] || fail "temperature is not readable: $temperature"
[[ "$power_limit" =~ $number ]] || fail "enforced power limit is not readable: $power_limit"
(( ${power_limit%.*} >= min_power_limit_w )) || fail "power limit ${power_limit} W is below ${min_power_limit_w} W"

[[ "${1:-}" != --after ]] || exit 0
(( ${temperature%.*} <= max_start_temperature_c )) || fail "GPU is at ${temperature} C, start at ${max_start_temperature_c} C or less"
(( memory_used <= max_idle_memory_mib )) || fail "${memory_used} MiB of GPU memory is already in use"
