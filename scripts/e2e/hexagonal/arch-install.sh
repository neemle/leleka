#!/usr/bin/env bash
# Install the measurement tree of the hexagonal-architecture task (STRA-338) on rnr5090 and freeze it.
#
#   bash arch-install.sh BASE_DIR CAND_DIR BASE_RT CAND_RT
#     BASE_DIR / CAND_DIR  directories that hold leleka-inference leleka-daemon leleka-cli strata-next (main and the branch)
#     BASE_RT / CAND_RT    the release test binaries of leleka-runtime (cargo test --no-run --release --lib, with -p leleka-runtime on a tree before STRA-338 S22 and -p leleka-engine-qwen35-cuda after it)
#
# Result under /data/leleka-e2e/hexagonal (the task's own directory; nothing outside it is written):
#   tools/            draftround-id.sh draftround-ab.sh draftround-idcmp.py ts-wrap.sh  (DR=...)
#   dt/tools, dt/scripts   copies of the shared helpers (q_pair.py q_tail_gate.py q_lib.py long-session.py, run-e2e.sh, ...) (D=...)
#   dt/bin-main, dt/bin-cand, dt/rt-main, dt/rt-cand
#   MANIFEST.sha256   digest of every input a run depends on; the jobs refuse to start on a mismatch
# Use: DR=/data/leleka-e2e/hexagonal D=/data/leleka-e2e/hexagonal/dt bash /data/leleka-e2e/hexagonal/tools/draftround-id.sh
set -euo pipefail
HX=/data/leleka-e2e/hexagonal
SRC=$(cd "$(dirname "$0")/.." && pwd)
OLD=/data/leleka-e2e/decode/dt
DRO=/data/leleka-e2e/draft-round
CAP=/data/leleka-e2e/sm120/capture/night5-long-256k
BASE=${1:?BASE_DIR}; CAND=${2:?CAND_DIR}; BASE_RT=${3:?BASE_RT}; CAND_RT=${4:?CAND_RT}

place() { # $1 source, $2 destination (file), mode 0555 for programs and 0444 for data
  install -D -m "${3:-0444}" "$1" "$2"
}

install_tools() { # the shared helpers and scripts, installed once
  mkdir -p "$HX/tools" "$HX/dt/tools" "$HX/dt/scripts/e2e"
  for f in draftround-id.sh draftround-ab.sh draftround-idcmp.py; do place "$SRC/decode/$f" "$HX/tools/$f" 0555; done
  place "$DRO/tools/ts-wrap.sh" "$HX/tools/ts-wrap.sh" 0555
  for f in q_pair.py q_tail_gate.py q_lib.py long-session.py memsample.sh; do place "$OLD/tools/$f" "$HX/dt/tools/$f" 0555; done
  for f in run-e2e.sh sample_env.sh e2e_client.py status_writer.sh long_session.py cupti_trigger.sh; do
    place "$OLD/scripts/e2e/$f" "$HX/dt/scripts/e2e/$f" 0555
  done
}

install_binaries() { # $1 = main or cand
  local kind=$1 dir rt x
  dir=$([ "$kind" = main ] && echo "$BASE" || echo "$CAND"); rt=$([ "$kind" = main ] && echo "$BASE_RT" || echo "$CAND_RT")
  for x in leleka-inference leleka-daemon leleka-cli strata-next; do place "$dir/$x" "$HX/dt/bin-$kind/$x" 0555; done
  place "$rt" "$HX/dt/rt-$kind" 0555
}

# ONLY_CAND=1 (with CAND_NAME=<name>, default cand) installs/replaces one candidate only (the reference and the helpers stay byte for byte, so a running job is not disturbed)
if [[ "${ONLY_CAND:-0}" == 1 ]]; then
  N=${CAND_NAME:-cand}   # CAND_NAME=c3 installs dt/bin-c3 and dt/rt-c3 beside the running candidate (jobs queued on dt/bin-cand are not disturbed)
  chmod u+w "$HX/dt" "$HX/dt/bin-$N" 2>/dev/null || true
  chmod u+w "$HX/dt"/bin-$N/* "$HX/dt/rt-$N" 2>/dev/null || true
  install_binaries "$N"
else
  chmod -R u+w "$HX" 2>/dev/null || true
  install_tools
  install_binaries main
  install_binaries cand
fi
{
  find "$HX/tools" "$HX/dt" -type f ! -name '*.pyc' | sort | xargs sha256sum
  sha256sum /data/leleka-e2e/decode/assets/expert-profile-upstream.bin /data/leleka-e2e/decode/corpus/MANIFEST.txt
  (cd "$CAP" && find . -type f | sort | xargs sha256sum | sed "s# \./# $CAP/#")
} >"$HX/MANIFEST.sha256.new"
mv "$HX/MANIFEST.sha256.new" "$HX/MANIFEST.sha256"
chmod -R a-w "$HX/tools" "$HX/dt"
echo "installed: $(wc -l <"$HX/MANIFEST.sha256") inputs in $HX/MANIFEST.sha256"
