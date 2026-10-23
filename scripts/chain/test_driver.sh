#!/usr/bin/env bash
# Run the non-GPU unit tests of leleka-cuda-driver matching FILTER in WSL (never on the server).
#   scripts/chain/test_driver.sh FILTER [extra test-binary args]
set -euo pipefail
filter=${1:?filter}
shift || true
root=$(git rev-parse --show-toplevel)
tar_win="$root/../wt-chain-test.tar"
git -C "$root" -c core.autocrlf=false ls-files -co --exclude-standard -z | tar --force-local -C "$root" --null -T - -cf "$tar_win"
wsl -d Ubuntu -e bash -lc "
set -e
source ~/.cargo/env
export PATH=\$HOME/cuda-toolkits/13.2.2/bin:\$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin
rm -rf ~/chain-src-test && mkdir -p ~/chain-src-test && tar -xf /mnt/c/Users/pavel/work/wt-chain-test.tar -C ~/chain-src-test
cd ~/chain-src-test
export CARGO_TARGET_DIR=\$HOME/chain-target-test
nice -n 10 cargo test --locked --release -p leleka-cuda-driver --features cuda-driver --lib -- '$filter' $* 2>&1 | grep -v '^warning\|^ *|\|^ *=\|^ *-->\|^$' | tail -40
"
rm -f "$tar_win"
