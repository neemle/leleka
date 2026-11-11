#!/bin/sh
# Host (macOS) test runner for the pure, dependency-free modules of leleka-cuda-driver that the forward-leaves
# port added. leleka-cuda-driver itself only builds with the Linux cfg set, so a throw-away crate #[path]-includes
# each pure file and runs its unit tests; on Linux the same tests run inside the real crate.
# Pure-module list: one name per line in pure_modules.txt (file under crates/cuda-driver/src, no `crate::` imports
# except `crate::Error`-free ones).  Extra args are passed to `cargo test`.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
work=${TMPDIR:-/tmp}/leleka_forward_leaves_host.$$
mkdir -p "$work/src"
cat > "$work/Cargo.toml" <<TOML
[package]
name = "forward-leaves-host"
version = "0.0.0"
edition = "2024"
[dependencies]
[dev-dependencies]
serde_json = "1"
[workspace]
TOML
{
  echo '#![allow(dead_code)]'
  while read -r name; do
    case "$name" in ''|'#'*) continue;; esac
    case "$name" in
      runtime:*) n=${name#runtime:}; echo "#[path = \"$root/crates/engine-qwen35-cuda/src/$n.rs\"]"; echo "pub mod $n;";;
      *)         echo "#[path = \"$root/crates/cuda-driver/src/$name.rs\"]"; echo "pub mod $name;";;
    esac
  done < "$here/pure_modules.txt"
} > "$work/src/lib.rs"
toolchain=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$root/rust-toolchain.toml")
set +e
RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-$toolchain} cargo test --offline --manifest-path "$work/Cargo.toml" --target-dir "${CARGO_TARGET_DIR:-$work/target}" "$@"
status=$?
rm -rf "$work"
exit $status
