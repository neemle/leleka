# S0.7c Vanilla predicate dump (STRA-307): outcome BLOCKED, build unavailable

Date: 2026-10-28. Item: STRA-307, part of STRA-245. Branch `claude/stra-307`, created from `claude/merge-opt` (2457d81d).
Evidence level: COMPONENT, item (d) of the `vanilla_cpu_family` block (ARCHITECT comment 395f0394, section 2).

## Outcome

The predicate dump was **not produced**. The server has no `cmake`, so the tool `iq_avx2_parity` could not be configured or built.
Per the leaf's precondition this is a recorded outcome, not a failure: the leaf stopped before changing anything on the server
(no package installed, no file written there, no job started). AC1 and AC2 are marked **unavailable** below.

Consequence for the vanilla record: the kernel family of vanilla stays "determined by negative line + control only"
(STRA-247 states that). Item (d) adds nothing until a toolchain exists.

## Limit of this evidence (fixed wording)

Had it run, the dump proves the predicate of the pin's source, not the release binary. The pin is app 0.2.5 / engine 0.1.50, the
comparator is called release 0.2.6 / engine 0.1.50 (`docs/laptop-vs-vanilla.md` header); STRA-247 records the printed version and
digest of the installed vanilla build.

## Pin and source location (read, not built)

| Field | Value |
| --- | --- |
| Pin read from `docs/upstream.md` (this branch) | `41cf05a06a25dd29103b7b27a2279a3f60c21876` (engine 0.1.50, app 0.2.5), short `41cf05a0` |
| engine/strata path that would be built | `C:\Users\pavel\work\leleka\.git\wt\stra-307\engine\strata` (branch worktree, `.git/wt/stra-307`, checked out from `claude/merge-opt`); never the main checkout, which is at the old pin `d9ab8435` (ARCHITECT A9) |
| Tool | `iq_avx2_parity`, target defined at `engine/strata/CMakeLists.txt` lines 1871-1872, source `engine/strata/src/kernels/cpu/iq_avx2_parity.cpp` |
| Predicate print (the lines that would be quoted) | `iq_avx2_parity.cpp` lines 556-557 (`iq_avx2_parity: %s (avx2 %d, avx512 %d), CPU %d, core type %02Xh`) and 558 (`STRATA_IQ256_GATHER %s, STRATA_NO_AVXVNNI %s, STRATA_IQ_MT_MIN %s, STRATA_IQ_PREFETCH %s`) |
| Not in `scripts/build-cpu.sh` fixed list | confirmed: the list ends in `nvfp4_avx512_parity`; `iq_avx2_parity` would be added with `cmake --build <dir> --target iq_avx2_parity` |
| Configure command that would be used | as `scripts/build-cpu.sh`: `-DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_CONVERSATION_TESTS=ON`, out-of-tree build directory in the run root, llama.cpp `3cf03257f` through FetchContent or `-DSTRATA_GGML_DIR` |

## Server probe (read-only, `ssh rnr5090`, 2026-10-28T18:46:55Z)

Commands run, output verbatim:

```
$ command -v cmake || echo NOT-FOUND
NOT-FOUND
$ command -v ninja || echo NOT-FOUND
NOT-FOUND
$ g++ --version | head -1
g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
$ df -h / /data
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p6  260G  244G  2.5G 100% /
/dev/nvme0n1p7  458G  233G  225G  51% /data
$ git ls-remote https://github.com/ggml-org/llama.cpp.git HEAD   # network reachability only
c3df4b7e22a1ac38da663552d19e649dd97ca936	HEAD
```

Also checked: a `find` for an executable named `cmake` (root filesystem to depth 6, `/data` and `~` to depth 6) found none, and
there is no `cmake` python module (`pip` is absent). No ggml checkout pinned at `3cf03257f` was verified (an old reference build
directory exists under `~/leleka-gates/stra169-ladder`, not checked against that commit). The only `CMAKE_COMMAND` recorded on the server (`/usr/bin/cmake`, in
`~/leleka-gates/stra169-ladder/build/CMakeCache.txt`) belongs to a build made elsewhere (source dir `/src`); that path does not exist
on this host. A GPU query showed 0 percent utilisation, 2 MiB used; no job was running or disturbed.

## Acceptance state

| AC | State | Reason |
| --- | --- | --- |
| AC1 build `cmake --build <build-dir> --target iq_avx2_parity` exits 0, cmake cache flags, compiler id, target triple, GGML_NATIVE / STRATA_PORTABLE | **unavailable** | `cmake` is not installed on the server (blocker 1); no CMake cache exists, so none of those values can be recorded. Compiler present but unrecorded in a cache: `g++ 15.2.0`. |
| AC2 `<tool>` with STRATA_* scrubbed, and `STRATA_FORCE_AVX2=1 <tool>`; avx512 flag and IQ env state quoted | **unavailable** | no binary was built, so there is no printed output to quote; nothing is inferred or invented here. |
| AC3 sentence present once, forbidden phrases 0 | met | see the fixed wording above. |
| AC4 one changed path | met | this page only. |
| AC5 blocker named | met | below. |

## Blockers (named)

1. **cmake missing** on the server. The engine requires CMake 3.24 or newer (`scripts/build-cpu.sh`). Installing it needs either a
   system package or a downloaded binary; the leaf forbids improvising, and installing software is a machine change the leaf did not
   authorise.
2. **Root filesystem at 100 percent** (2.5 GB free of 260 GB on `/`). SC11 refuses a run root below 20 GB free. `/data` has 225 GB
   free, but the server run root named by SC11 is `~/work/leleka-e2e/runs/...`, on `/`. The orchestrator must name an allowed run root
   on `/data` (or free space) before the build is retried.
3. Not a blocker, recorded for the retry: network reaches GitHub (so FetchContent of llama.cpp `3cf03257f` should work); the
   engine/strata source of the branch worktree lives on the laptop and must be copied to the server (for example
   `git -c core.autocrlf=false archive` of `engine/strata` at the branch commit) because no checkout of this branch exists there.

## What the retry needs

cmake >= 3.24 on the server (owner or orchestrator decision), a run root with at least 20 GB free, then: copy `engine/strata` of the
branch worktree, configure as above, build `iq_avx2_parity`, run it twice without a model (all STRATA_* scrubbed, then
`STRATA_FORCE_AVX2=1`), quote both outputs verbatim here, replace the two "unavailable" rows.

## Not verified

No build, no run of `iq_avx2_parity`, no value of `cpu_avx512_ok()` for the pin on this server. The CPU of the server is not
re-read here. Nothing was run at 256k.
