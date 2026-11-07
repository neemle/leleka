export PATH=$HOME/.cargo/bin:$PATH
cd /mnt/c/Users/pavel/work/leleka/.git/wt/size3-cd6
export CARGO_TARGET_DIR=$PWD/target/wsl
nice -n 10 cargo fmt -p leleka-cuda-driver 2>&1 | tail -5
nice -n 10 cargo check --locked -j2 -p leleka-cuda-driver --features cuda-driver --all-targets --message-format short 2>&1 | grep -v "warning" | tail -40; echo CHECK_END
