#!/usr/bin/env bash
# Runs INSIDE the linux-tests container (see mocks-inside.sh). Compile-refusal gates of leleka-cuda-driver: every program
# below must FAIL to compile, and with the message named for it, so that FFI ownership (threads, lifetimes, aliasing)
# cannot escape the typed handles. A program that compiles, or fails for another reason, fails the gate.
set -euo pipefail
cd /src
work="$(mktemp -d /tmp/leleka-refuse.XXXXXX)"
trap 'rm -rf "$work"' EXIT
cargo build --locked -p leleka-cuda-driver --features cuda-driver
deps="${CARGO_TARGET_DIR:-/target}/debug/deps"
rlib="$(ls -t "$deps"/libleleka_cuda_driver-*.rlib | head -1)"
[[ -n "$rlib" ]]

refuse() {
  local name="$1" pattern="$2" source="$3"
  printf '%s\n' "$source" > "$work/reject.rs"
  if rustc --edition=2024 --extern "leleka_cuda_driver=$rlib" -L "dependency=$deps" \
    "$work/reject.rs" -o "$work/reject" 2> "$work/reject.log"; then
    echo "compile refusal missing: $name compiled" >&2
    exit 1
  fi
  if ! grep -Eq "$pattern" "$work/reject.log"; then
    echo "compile refusal $name failed for another reason:" >&2
    cat "$work/reject.log" >&2
    exit 1
  fi
  echo "compile refusal $name: PASS"
}

for typename in 'Driver' "Device<'static>" "Context<'static>" "DeviceBuffer<'static>"; do
  for trait in Send Sync; do
    refuse "$typename $trait" 'cannot be (sent|shared).*safely' \
      "use leleka_cuda_driver::*;fn require<T:$trait>(){}fn main(){require::<$typename>();}"
  done
done

context='let driver=Driver::load().unwrap();let context=driver.device(0).unwrap().create_context(16).unwrap();'
refuse 'driver outlives context' 'cannot move out of.*driver.*because it is borrowed' \
  "use leleka_cuda_driver::Driver;fn main(){${context}drop(driver);context.synchronize().unwrap();}"
refuse 'buffer outlives context' 'cannot move out of.*context.*because it is borrowed' \
  "use leleka_cuda_driver::Driver;fn main(){${context}let buffer=context.allocate(8).unwrap();context.close().unwrap();buffer.copy_to(&mut [0;8]).unwrap();}"
refuse 'vector output alias' 'cannot borrow.*buffer.*as mutable because it is also borrowed as immutable' \
  "use leleka_cuda_driver::Driver;fn main(){${context}let mut buffer=context.allocate(4).unwrap();context.vector_add_f32(&buffer,&buffer,&mut buffer).unwrap();}"
refuse 'matvec output alias' 'cannot borrow.*buffer.*as mutable because it is also borrowed as immutable' \
  "use leleka_cuda_driver::{Driver,MatvecDims};fn main(){${context}let mut buffer=context.allocate(4).unwrap();context.matvec_f32(&buffer,&buffer,&mut buffer,MatvecDims{rows:1,columns:1}).unwrap();}"
refuse 'Q5 output alias' 'cannot borrow.*w.*as mutable because it is also borrowed as immutable' \
  "use leleka_cuda_driver::{Driver,Q5KProjectionShape};fn main(){${context}let mut w=context.allocate(176).unwrap();let x=context.allocate(1024).unwrap();context.q5_k_q8_1(&w,&x,&mut w,Q5KProjectionShape{rows:1,columns:256}).unwrap();}"
