#!/usr/bin/env bash
# Read-only sanity check of the GPU host before the bring-up session.  Changes NOTHING, kills NOTHING.
#
#   ssh rnr5090 'bash -s' < scripts/gpu-bringup/host_sanity.sh        # from the Mac, no sync needed
#   scripts/gpu-bringup/host_sanity.sh                                # on the host
#
# Exit status: 0 = no FAIL (WARNs need a human look), 1 = at least one FAIL.
# shellcheck disable=SC2015,SC1091,SC2009,SC2012  # `A && pass || fail` is deliberate: pass/warn/fail cannot fail
set -uo pipefail

fails=0; warns=0
pass() { printf '[PASS] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*"; warns=$((warns + 1)); }
fail() { printf '[FAIL] %s\n' "$*"; fails=$((fails + 1)); }
info() { printf '[info] %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # ver_ge A B  => A >= B

echo "== identity"
info "host $(hostname)  user $(id -un)  $(uname -srm)"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] && pass "Linux x86_64" || fail "not Linux x86_64"
[ "$(id -u)" != 0 ] && pass "not root" || warn "running as root; the plan assumes user para"
[ -r /etc/os-release ] && info "$(. /etc/os-release; echo "$PRETTY_NAME")"

echo "== GPU and driver"
if have nvidia-smi; then
  q="$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,pstate,power.limit,temperature.gpu,persistence_mode --format=csv,noheader 2>&1)"
  info "$q"
  name="$(printf '%s' "$q" | head -1 | cut -d, -f1)"
  drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')"
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')"
  case "$name" in *5090*) pass "GPU is $name" ;; *) warn "GPU is '$name', not an RTX 5090 (sm_120 PTX needs Blackwell)" ;; esac
  if ver_ge "$drv" 580.65; then pass "driver $drv >= 580.65 (CUDA 13.0 minimum)"; else fail "driver $drv < 580.65: PTX from the 13.0 toolkit will not load"; fi
  n_gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  [ "$n_gpu" = 1 ] && pass "one GPU (tests use ordinal 0)" || warn "$n_gpu GPUs: smokes use ordinal 0 only"
  if [ "${used:-0}" -gt 1024 ]; then warn "${used} MiB VRAM already in use"; else pass "VRAM idle (${used} MiB used)"; fi
  apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)"
  if [ -n "${apps//[[:space:]]/}" ]; then warn "compute processes hold the GPU (do NOT kill them):"; printf '       %s\n' "$apps"; else pass "no compute processes on the GPU"; fi
else
  fail "nvidia-smi not found: no NVIDIA driver on PATH"
fi
[ -e /dev/nvidia0 ] && pass "/dev/nvidia0 present" || fail "/dev/nvidia0 missing"
ldconfig -p 2>/dev/null | grep -q 'libcuda.so.1' && pass "libcuda.so.1 resolvable (Driver::load needs it)" || fail "libcuda.so.1 not in the loader cache"

echo "== stray strata / leleka processes and services (inventory only; never touched)"
procs="$(ps -eo pid,user,etime,args 2>/dev/null | grep -Ei 'strata|leleka|llama-server' | grep -v -E 'grep|host_sanity' | cut -c1-200 || true)"
if [ -n "$procs" ]; then warn "found running processes; they may be the live service. Leave them alone:"; printf '       %s\n' "$procs"; else pass "no strata/leleka processes"; fi
if have systemctl; then
  units="$( { systemctl list-units --all --no-legend --plain 'strata*' 'leleka*' 2>/dev/null; systemctl --user list-units --all --no-legend --plain 'strata*' 'leleka*' 2>/dev/null; } | grep -v '^$' || true)"
  [ -n "$units" ] && { info "units (do not stop/restart):"; printf '       %s\n' "$units"; } || pass "no strata/leleka units"
fi
if have ss; then
  ports="$(ss -ltnH 2>/dev/null | awk '{print $4}' | grep -E ':(180[0-9][0-9]|8080|11434)$' || true)"
  [ -n "$ports" ] && info "listening on: $(echo "$ports" | tr '\n' ' ')(tunnels/services live here)" || pass "no strata-range listeners"
fi
for d in "$HOME/.cache/strata-next" "$HOME/.strata-next" "$HOME/.local/bin"; do [ -e "$d" ] && info "existing, DO NOT TOUCH: $d"; done

echo "== disk and memory"
free_gib="$(df -Pk "$HOME" | awk 'NR==2 {printf "%d", $4/1048576}')"
info "$(df -hP "$HOME" | awk 'NR==2 {print $1" "$4" free on "$6}')"
[ "$free_gib" -ge 40 ] && pass "${free_gib} GiB free in \$HOME" || { [ "$free_gib" -ge 20 ] && warn "only ${free_gib} GiB free (toolkit ~3 GB + cargo target ~10 GB)" || fail "only ${free_gib} GiB free; the toolkit bootstrap gate wants 12 GiB plus builds"; }
mem_gib="$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)"
[ "$mem_gib" -ge 16 ] && pass "${mem_gib} GiB RAM" || { [ "$mem_gib" -ge 6 ] && warn "${mem_gib} GiB RAM (bootstrap gate is 6)" || fail "${mem_gib} GiB RAM < 6 GiB"; }
info "$(nproc) CPUs; $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
grep -q avx512f /proc/cpuinfo && info "CPU has AVX-512 (native-cpu-expert fast paths are compile-time cfg!, see doc)" || info "CPU has no AVX-512"

echo "== toolchains"
if have python3; then
  pv="$(python3 -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])')"
  ver_ge "$pv" 3.11 && pass "python3 $pv (bootstrap-cuda-toolkit.py needs >= 3.11)" || fail "python3 $pv < 3.11 (hashlib.file_digest)"
else fail "python3 missing"; fi
for t in gcc g++ cc make rsync tar xz; do have "$t" && pass "$t present" || { case "$t" in g++|gcc|cc) fail "$t missing: apt install build-essential (nvcc needs a host compiler)" ;; *) warn "$t missing" ;; esac; }; done
have gcc && info "gcc $(gcc -dumpfullversion 2>/dev/null)  (CUDA 13.0 supports gcc up to 14.x)"
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
if have cargo; then pass "cargo: $(cargo --version 2>&1 | head -1)"; else warn "cargo not installed (scripts/install-pinned-rustup.sh)"; fi
if have nvcc; then info "nvcc on PATH: $(nvcc --version | tail -1)"; else info "no nvcc on PATH (expected; the pinned toolkit is bootstrapped separately)"; fi
ls -d /usr/local/cuda* 2>/dev/null | sed 's/^/[info] system CUDA: /'
have docker && info "docker: $(docker --version 2>&1)  (fallback toolchain image only)" || info "docker not installed"

echo "== network (needed for toolkit bootstrap and cargo fetch)"
for u in https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.1.json https://index.crates.io/config.json https://static.rust-lang.org/dist/channel-rust-stable.toml; do
  if have curl && curl -fsI --max-time 10 "$u" >/dev/null 2>&1; then pass "reachable: ${u%%/*}//$(echo "$u" | cut -d/ -f3)"; else warn "cannot reach $u"; fi
done

echo
echo "summary: ${fails} FAIL, ${warns} WARN"
[ "$fails" -eq 0 ]
