#!/usr/bin/env bash
# LAPTOP identity gate (bitwise, base against new, on the RTX 3080 laptop; inside WSL2). One command verifies a refactor:
#
#   bash scripts/laptop/identity-gate.sh [--base REF=23bdbb308] [--new REF=main] [--out DIR] [--steps prepare,run,compare] [--four]
#
# What it compares: the evidence lines of the laptop bench (`original_serve_laptop_bench`, the Original serve stack in the laptop form: mapped experts, KAR file,
# MTP depth 4) for two fixed agent-style prompts of 2,048 and 3,072 tokens (below the context where the sm_86 prefill fault of STRA-235 shows), greedy, 96 new
# tokens each, every prompt served twice in one process (pass 0, pass 1), tier placement frozen (3,000 slots from the profile, no adaptive swaps, seed off, global
# fill, 7 CPU workers, no prefix cache). Evidence per request, bit for bit: the residual hash of every prompt chunk (PREFILL-R), the top-16 log-probability rows
# and argmax ids of every verify window, the draft trace with the IEEE bits of the probabilities, and the output token ids.
#
# Processes (one engine load each, ~10 GPU-minutes, every one under the laptop safety protocol: flag, build/memory gates, lock, 15 s guard, power-limit
# preflight): P1 base, P2 new, P3 base again; with --four also P4 new again. The A/A floor comes first and must be ZERO differences: pass 1 against pass 0 inside P1
# and P2, and P3 against P1 across processes. Only then are `P2 against P1` (new against base) and, with --four, `P4 against P2` read. VERDICT IDENTICAL means
# every pair is identical and every evidence category was present. A DIFFERENT floor means the gate cannot judge the refactor on this machine (run-to-run
# nondeterminism); say so rather than reading new against base.
#
# Inputs are frozen under OUT/inputs (corpus from the base tree's docs, the two prompt files, MANIFEST.sha256) and refused when a digest differs. The two engine test
# binaries are built from exported source trees (`git archive`, no worktree metadata) under OUT/src-<label>-<sha9>, target dirs inside OUT. OUT defaults to
# C:\Users\pavel\work\leleka\.git\laptop-identity (untracked). Re-running `run` repeats the processes; `prepare` is idempotent.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=${LAP_REPO:-/mnt/c/Users/pavel/work/leleka}
base=23bdbb308; new=main; out="$REPO/.git/laptop-identity"; steps=prepare,run,compare; four=0
while [ $# -gt 0 ]; do case "$1" in
  --base) base=$2; shift 2;; --new) new=$2; shift 2;; --out) out=$2; shift 2;; --steps) steps=$2; shift 2;; --four) four=1; shift;;
  *) echo "unknown argument $1" >&2; exit 2;; esac; done
source "$here/lap_lib.sh"
# shellcheck disable=SC1090
source "$HOME/.cargo/env"
git_in_repo() { git -c safe.directory='*' -C "$REPO" "$@"; }
sha_of() { git_in_repo rev-parse --verify "$1^{commit}"; }
bin_of() { echo "$out/bin/rt-$1-${2:0:9}"; }
mkdir -p "$out/bin" "$out/inputs" "$out/runs" "$out/mtp-staging"; chmod 700 "$out/mtp-staging"
base_sha=$(sha_of "$base") || { echo "unknown ref $base" >&2; exit 2; }
new_sha=$(sha_of "$new") || { echo "unknown ref $new" >&2; exit 2; }

export_tree() { # label sha: the source tree of a commit, exported once
  local dir="$out/src-$1-${2:0:9}"
  [ -d "$dir/crates" ] || { mkdir -p "$dir" && git_in_repo archive "$2" | tar -x -C "$dir"; }
  echo "$dir"
}

build_test_binary() { # label sha
  local dir bin log
  dir=$(export_tree "$1" "$2"); bin=$(bin_of "$1" "$2"); log="$out/build-$1-${2:0:9}.log"
  [ -x "$bin" ] && { echo "binary present: $bin"; return 0; }
  while [ -e "$LAP_LOCK" ]; do echo "a GPU stretch holds the lock: the build waits"; sleep 30; done
  ( cd "$dir" && CARGO_TARGET_DIR="$dir/target" CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-8} \
    cargo test --release --locked -p leleka-engine-qwen35-cuda --features sm86 --lib --no-run --message-format=json > "$log" 2> "$log.err" ) || { tail -5 "$log.err"; return 1; }
  local exe; exe=$(grep -o '"executable":"[^"]*leleka_engine_qwen35_cuda-[^"]*"' "$log" | tail -1 | cut -d'"' -f4)
  [ -n "$exe" ] && cp "$exe" "$bin" && sha256sum "$bin" | tee -a "$out/binaries.sha256"
}

make_inputs() { # frozen corpus and the two prompts, from the BASE tree
  [ -s "$out/inputs/MANIFEST.sha256" ] && return 0
  local dir tok; dir=$(export_tree base "$base_sha"); tok="$HOME/leleka-assets/tokenizer-assets/tokenizer"
  # the corpus is prose of the BASE tree: the four docs pages when that tree still has them (older base commits), else the repository READMEs
  if [ -f "$dir/docs/laptop-profile.md" ]; then
    cat "$dir"/docs/laptop-profile.md "$dir"/docs/windows.md "$dir"/docs/deploy.md "$dir"/docs/laptop-vs-vanilla.md > "$out/inputs/corpus.txt"
  else
    cat "$dir"/README.md "$dir"/deploy/README.md "$dir"/PROJECT_CHARTER.md "$dir"/benchmarks/README.md > "$out/inputs/corpus.txt"
  fi
  ( cd "$dir" && CARGO_TARGET_DIR="$dir/target" cargo run --release --locked -q -p leleka-tokenizer --example long_prompts -- "$tok" "$out/inputs/corpus.txt" "$out/inputs" 2048 3072 ) || return 1
  cat "$out/inputs/prompt-2048.ids" "$out/inputs/prompt-3072.ids" > "$out/inputs/prompts.ids"
  ( cd "$out/inputs" && sha256sum corpus.txt prompt-2048.ids prompt-3072.ids prompts.ids > MANIFEST.sha256 && chmod a-w ./* )
}

bench_env() { # the frozen configuration of every process
  local m="$HOME/leleka-assets"
  export LELEKA_LAPTOP_BENCH=yes LELEKA_LAPTOP_KAR_FILE="$m/qwen-iq3-s-l2-v4.kar" LELEKA_STRA169_KAR_PROVENANCE="$m/qwen-iq3-s-l2-v4.kar.provenance.json"
  export LELEKA_STRA169_IQ3S_SHARD0="$m/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" LELEKA_STRA169_IQ3S_SHARD1="$m/model/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
  export LELEKA_STRA169_MTP_PACK="$m/data/mtp-rt" LELEKA_STRA169_MTP_STAGING="$out/mtp-staging" LELEKA_ORIGINAL_SERVE_RT_DIR="$m/data/mtp-rt"
  export LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE="$m/data/expert-profile.bin" LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS=3000 LELEKA_ORIGINAL_SERVE_BUDGET_GIB=15
  export LELEKA_ORIGINAL_SERVE_ADAPT_EVERY=0 LELEKA_ORIGINAL_SERVE_SEED=off LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER=no LELEKA_LAPTOP_CPU_WORKERS=7
  export LELEKA_LAPTOP_PROMPT_IDS="$out/inputs/prompts.ids" LELEKA_LAPTOP_PROMPT_CACHE=0 LELEKA_LAPTOP_MAX_NEW=96 LELEKA_LAPTOP_REPEAT=2
  export LELEKA_BRINGUP_TRACE=1 LELEKA_TRACE_LOGPROBS=16 LELEKA_TRACE_DRAFT=1 LELEKA_TRACE_PREFILL_R=1
  export LD_LIBRARY_PATH="$(ls -d "$HOME"/cublas-12.9.1.4/x/*/lib 2>/dev/null | head -1):${LD_LIBRARY_PATH:-}"
}

run_process() { # n label sha
  local n="$1" label="$2" bin res
  bin=$(bin_of "$label" "$3"); res="$out/runs/$n-$label"; mkdir -p "$res"
  [ -x "$bin" ] || { echo "missing binary $bin (run the prepare step)" >&2; return 3; }
  ( cd "$out/inputs" && sha256sum --quiet -c MANIFEST.sha256 ) || { echo "inputs differ from MANIFEST.sha256" >&2; return 3; }
  printf '#!/usr/bin/env bash\npkill -TERM -f "%s/bin/rt-" 2>/dev/null\n' "$out" > "$out/stop-bench.sh"
  lap_wait_and_lock "identity $n $label"
  lap_preflight "$res" || { echo "REFUSED: $n $label (preflight)"; lap_done; return 4; }
  bash "$here/lap_guard.sh" "$res/guard.tsv" "$res/run.log" "$out/stop-bench.sh" 15 2> "$res/guard.err" &
  bench_env
  timeout -s TERM -k 30 1800 "$bin" --ignored --exact backend::original_serve_laptop::original_serve_laptop_bench --nocapture --test-threads 1 > "$res/run.out" 2> "$res/run.log"
  local rc=$?; touch "$res/guard.tsv.done"; lap_done; [ -e "$res/guard.tsv.abort" ] && echo "GUARD ABORT: $(head -1 "$res/guard.tsv.abort")"
  echo "process $n $label rc=$rc log $(wc -l < "$res/run.log") lines"; [ "$rc" = 0 ] || return 5
  [ -e "$res/guard.tsv.abort" ] && { echo "GUARD ABORT: $(head -1 "$res/guard.tsv.abort")"; return 5; }
  return 0
}

compare_all() {
  local r="$out/runs"; local args=(--prompts 2 "base1=$r/1-base/run.log" "new1=$r/2-new/run.log" "base2=$r/3-base/run.log" --pair base1 base1 --pair new1 new1 --pair base1 base2 --pair base1 new1)
  [ -s "$r/4-new/run.log" ] && args+=("new2=$r/4-new/run.log" --pair new1 new2)
  echo "base $base ($base_sha) against new $new ($new_sha)"; python3 -I "$here/identity_compare.py" "${args[@]}" | tee "$out/verdict.txt"
}

case ",$steps," in *,prepare,*) build_test_binary base "$base_sha" && build_test_binary new "$new_sha" && make_inputs || exit 1;; esac
case ",$steps," in *,run,*)
  trap 'lap_done' EXIT
  run_process 1 base "$base_sha" && run_process 2 new "$new_sha" && run_process 3 base "$base_sha" || { echo "a process did not complete: no verdict" >&2; exit 4; }
  [ "$four" = 1 ] && { run_process 4 new "$new_sha" || exit 4; };; esac
case ",$steps," in *,compare,*) compare_all;; esac
