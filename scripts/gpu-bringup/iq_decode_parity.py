#!/usr/bin/env python3
"""Build and run iq_decode_parity.cpp: the CUDA i-quant decoders, on the CPU, against ggml's unquantization.

usage: iq_decode_parity.py --toolkit CUDA_DIR --headers LELEKA_DIR --ggml-lib libggml-base.a --work DIR

The decoder text is cut out of the kernel source by its own section comments, so what is checked is what nvcc
compiles.  Needs a Linux g++; writes only under --work.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "crates/cuda-driver/src/mtp_original_full_head_iq.cu"
RULE = "// ---------------------------------------------------------------- "
# (first line of the piece, first line after it)
PIECES = [
    (RULE + "llama.cpp helpers", "template<int TY>\n__global__ void __launch_bounds__(128) mmvq_kernel"),
    (RULE + "decode once", "// mmvq_kernel with the columns taken NC at a time"),
    (RULE + "dequant (dequantize.cuh)", "// flat: superblock i"),
]


def piece(text: str, start: str, end: str) -> str:
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"section markers are not unique: {start!r} / {end!r}")
    return text[text.index(start):text.index(end)]


def decoders() -> str:
    text = SOURCE.read_bytes().decode("utf-8").replace("\r\n", "\n")
    body = "".join(piece(text, start, end) for start, end in PIECES)
    return "namespace strata::kernels {\n" + body + "}  // namespace strata::kernels\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toolkit", required=True)
    ap.add_argument("--headers", required=True, help="the Strata header tree (include/, third_party/ggml/)")
    ap.add_argument("--ggml-lib", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "kernel_decoders.inc").write_bytes(decoders().encode("utf-8"))
    headers = Path(args.headers).resolve()
    includes = [work, Path(args.toolkit) / "include", headers / "include", headers / "third_party/ggml"]
    binary = work / "iq_decode_parity"
    command = ["g++", "-std=c++17", "-O2", "-fopenmp", "-fno-strict-aliasing", "-Wno-unknown-pragmas",
               *[f"-I{path}" for path in includes], str(HERE / "iq_decode_parity.cpp"),
               str(Path(args.ggml_lib).resolve()), "-lm", "-lpthread", "-o", str(binary)]
    env = dict(os.environ, TMPDIR=str(work))
    built = subprocess.run(command, env=env)
    if built.returncode:
        return built.returncode
    return subprocess.run([str(binary)], env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
