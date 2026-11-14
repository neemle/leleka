#!/usr/bin/env bash
# Build the four stack binaries of THIS worktree in WSL (never on the server) and print their sha256.
#   scripts/decode-sm120/build_stack.sh TAG           run from Git Bash in the worktree; needs WSL distro "Ubuntu"
# Result: WSL ~/sm120-stack/TAG/{leleka-inference,leleka-daemon,leleka-cli,leleka-api}; copy to rnr5090:/data/leleka-e2e/sm120/stack-TAG/.
set -euo pipefail
tag=${1:?tag}
root=$(git rev-parse --show-toplevel)
tar_win="$root/../wt-sm120-stack.tar"
git -C "$root" -c core.autocrlf=false ls-files -co --exclude-standard -z | tar --force-local -C "$root" --null -T - -cf "$tar_win"
w=$(cygpath -m "$tar_win"); tar_wsl="/mnt/c${w#C:}"
wsl -d Ubuntu -e bash -lc "
set -e
source ~/.cargo/env
export PATH=\$HOME/cuda-toolkits/13.2.2/bin:\$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin
rm -rf ~/sm120-src && mkdir -p ~/sm120-src ~/sm120-stack/$tag && tar -xf '$tar_wsl' -C ~/sm120-src
cd ~/sm120-src
export CARGO_TARGET_DIR=\$HOME/sm120-target-rel
nice -n 10 cargo build --release --locked -p leleka-engine-host --bin leleka-inference --bin leleka-daemon --bin leleka-cli -p leleka-control-plane --bin leleka-api > ~/sm120-stack/build-$tag.log 2>&1
for b in leleka-inference leleka-daemon leleka-cli leleka-api; do cp \$CARGO_TARGET_DIR/release/\$b ~/sm120-stack/$tag/\$b; done
sha256sum ~/sm120-stack/$tag/* | tee ~/sm120-stack/$tag/SHA256SUMS
git -C ~/sm120-src log -1 --format=%H 2>/dev/null || true
"
rm -f "$tar_win"
