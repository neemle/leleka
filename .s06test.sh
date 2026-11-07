export PATH=$HOME/.cargo/bin:$PATH
cd /mnt/c/Users/pavel/work/leleka/.git/wt/size3-cd6
export CARGO_TARGET_DIR=$PWD/target/wsl
flock /tmp/leleka-test.lock nice -n 10 cargo test --locked -j4 -p leleka-cuda-driver --features cuda-driver --lib 2>&1 | grep -E "^test result|FAILED|failed|panicked|error" | head -20
echo TEST_END
