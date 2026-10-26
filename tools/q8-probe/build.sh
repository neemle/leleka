#!/bin/bash
# Build q8_probe on the server (Linux, CUDA 13.2.2 at ~/cuda-toolkits/13.2.2; links libcuda only):  bash tools/q8-probe/build.sh [OUT]
# Run: q8_probe OLD.ptx NEW.ptx head|tail|iq|chain [ENTRY_SUFFIX]   (scripts/q8/probe_all.sh runs every sealed quantizer asset)
set -e
cd "$(dirname "$0")"
TK=${TK:-$HOME/cuda-toolkits/13.2.2}
g++ -std=c++17 -O2 -I$TK/include q8_probe.cpp -o "${1:-q8_probe}" -L$TK/lib64/stubs -lcuda
