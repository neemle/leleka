namespace Leleka.Tools.ChunkIdentity;

internal static class Usage
{
    public const string Text = """
        STRA-435: the shipped prefill chunk against 2048, teacher-forced, with the run-to-run floors read first.

          dotnet run --project tools/chunk-identity -- [options]

          --steps LIST           smoke,run,compare (default all)
          --shape MODE           off | prompt | reply (default off: grid nodes only, the exact full read)
          --chunk N              the shipped chunk (default: prefill_capacity of --profile)
          --base N               the baseline chunk (default 2048)
          --grid N               the prefix grid (default: the arm's own chunk, as shipped)
          --max-new N            forced tokens per request (default 256; the capture's own max_new caps it)
          --count N --first N    the window of requests (a short run on the laptop: --count 1)
          --laptop               the owner's laptop protocol (flag, build/memory gates, lock, preflight) instead of the server gpu.lock
          --bin PATH             the engine test binary (cargo test --release --locked -p leleka-engine-qwen35-cuda --lib --no-run)
          --cap DIR              the directory that holds the capture      --capture NAME  the capture (default night5-long-256k)
          --out DIR              where the logs and the tables go (default <cap>/chunk-identity)
          --profile PATH         the shipped profile (default deploy/rust-runtime/profiles/rtx5090-32g.json)
          --no-profile-env       leave the profile's engine_env alone
          --gguf-ple             LELEKA_REPLAY_GGUF_PLE=1: no sealed KAR memfd, the PLE rows come from the GGUF shard (the Windows route)
          --python PATH          the python that runs q_tail_gate.py and q_pair.py (default: python3 or python on PATH)
          --gpu-lock PATH        the server lock directory (default /data/leleka-e2e/gpu.lock)
          --min-ram-gib N        refuse a server run below this much available RAM (default 60)
          --lock-wait-seconds N  wait for the GPU this long (default 2160; 0 waits as long as it takes)
          --dry-run              print the arms, the environment and the commands; start nothing
          --self-test            the merge, the table and the verdict rules on synthetic logs

        Environment defaults (the names of the first attempt, so a recorded command still means the same run):
          QC_BIN QC_CAP QC_CAPTURE QC_OUT QC_PROFILE QC_BASE_CHUNK QC_MAX_NEW QC_FIRST QC_COUNT QC_STEPS QC_LAPTOP
          QC_GPU_LOCK QC_MIN_RAM_GIB QC_LOCK_WAIT_SECONDS QC_PREFIX_MIB QC_GRID QC_EXPERT_PROFILE QC_EXPERT_SLOTS
          QC_BUDGET_GIB QC_MAX_CONTEXT QC_PROFILE_ENV QC_PYTHON; the laptop protocol: LAP_REPO LAP_LOCK LAP_FLAG LAP_AGENT LAP_TURBO_STATUS

        exit: 0 the run-to-run floors are identical; 2 usage; 3 a missing input; 4 a run did not complete or the preflight refused;
              5 the smoke did not pass; 6 a run-to-run floor is not identical (then nothing may be read as a chunk difference)

        """;
}