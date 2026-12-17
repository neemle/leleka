using System.Security.Cryptography;
using System.Text;

namespace Leleka.Tools.ChunkIdentity;

/// The whole procedure: the arms, the replay processes, the logs, the passes, the table and the verdicts.
///
/// Four runs of the SAME capture, binary and configuration, two arms per process (a second stack in one process can fail to open):
///
///   p1: R1a = <shape>@<base>/<base>!tail0      R1b = <shape>@<shipped>/<shipped>!tail0    the shipped chunk against the baseline
///   p2: R2a = <shape>@<shipped>/<shipped>!tail0  R2b = <shape>@<base>/<base>!tail0         the order reversed
///
/// which gives every pair the acceptance criterion asks for: the shipped chunk against the baseline twice, the baseline against
/// itself once and the shipped chunk against itself once (the two run-to-run floors). The chunk is set per ARM, so nothing is
/// reconfigured between the runs and one model load serves two arms.
internal sealed class Runner
{
    private readonly Options _options;
    private ProfileFile _profile = null!;
    private ArmPlan _plan = null!;
    private string _out = "";
    private string _captureDir = "";
    private int _chunk;
    private string _prefixMib = "";
    private int _budgetGib;

    public Runner(Options options)
    {
        _options = options;
    }

    public int Run()
    {
        Prepare();
        if (Wants("smoke") && !RunStep("smoke", $"S={_plan.Arm(_chunk)}", new Dictionary<string, string>
            {
                ["LELEKA_REPLAY_COUNT"] = "1",
                ["LELEKA_REPLAY_MAX_NEW"] = "4",
            }, "smoke"))
        {
            return 5;
        }

        if (Wants("run"))
        {
            if (!RunStep("p1", _plan.ProcessOne, new Dictionary<string, string>(), "read"))
            {
                return 4;
            }

            if (!RunStep("p2", _plan.ProcessTwo, new Dictionary<string, string>(), "read"))
            {
                return 4;
            }
        }

        return Wants("compare") ? Compare() : 0;
    }

    private bool Wants(string step)
    {
        return _options.Steps.Contains(step);
    }

    private void Prepare()
    {
        var profilePath = _options.Profile ?? Path.Combine(_options.RepoRoot, "deploy", "rust-runtime", "profiles", "rtx5090-32g.json");
        _profile = ProfileFile.Load(profilePath);
        _chunk = _options.Chunk ?? _profile.PrefillCapacity ?? throw new UsageException($"no prefill_capacity in {profilePath} and no --chunk");
        var prefix = _options.PrefixMib ?? _profile.PrefixCacheMib;
        _prefixMib = prefix is null or "" or "auto" or "0" or "off" ? "6000" : prefix;
        _budgetGib = _options.BudgetGib ?? (int)((_profile.GpuBudgetBytes ?? 32212254720L) / 1073741824L);
        _plan = new ArmPlan(_options.Shape, _options.BaseChunk, _chunk, _options.Grid);
        if (_options.Cap is not { } cap)
        {
            throw new UsageException("--cap: the directory that holds the capture (QC_CAP)");
        }

        if ((Wants("smoke") || Wants("run")) && _options.Bin is not { } binary)
        {
            throw new UsageException("--bin: the engine test binary (QC_BIN)");
        }

        _captureDir = Path.Combine(cap, _options.Capture);
        _out = _options.Out ?? Path.Combine(cap, "chunk-identity");
        if (!Directory.Exists(_captureDir))
        {
            throw new UsageException($"no capture: {_captureDir}");
        }

        if ((Wants("smoke") || Wants("run")) && !_options.DryRun && _options.Bin is { } toRun && !File.Exists(toRun))
        {
            throw new UsageException($"no binary: {toRun}");
        }

        Directory.CreateDirectory(_out);
        Header();
    }

    private void Header()
    {
        Console.WriteLine($"== STRA-435 chunk identity: shipped {_chunk} against {_plan.BaseChunk}, shape {_plan.Shape}, " +
                          $"grid {(_options.Grid is null ? "= chunk" : _options.Grid.ToString())}, capture {_options.Capture}, " +
                          $"prefix {_prefixMib} MiB, budget {_budgetGib} GiB, max_new {_options.MaxNew}, " +
                          $"requests first {_options.First} count {(_options.Count == 0 ? "all" : _options.Count.ToString())}");
        Console.WriteLine($"== binary {(_options.Bin is null ? "(none)" : Sha256(_options.Bin))}  profile {_profile.Name}  " +
                          $"host {(OperatingSystem.IsWindows() ? "windows" : "linux")}  repo {Commit()}");
        Console.WriteLine($"== GPU: {Gpu().Description}");
        Console.WriteLine($"== the profile names the ranked expert profile {_profile.ExpertProfile}: pass its path in --expert-profile " +
                          "(the replay reads LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE)");
        Console.WriteLine(_options.ProfileEnv
            ? $"== engine_env of the profile is applied ({_profile.EngineEnvApplied().Count} keys); the lossy route tail skip is left off and every arm forces !tail0"
            : "== engine_env of the profile is NOT applied (--no-profile-env)");
        foreach (var pair in _profile.EngineEnvLeftOff())
        {
            Console.WriteLine($"# left off (lossy): {pair.Key}={pair.Value}");
        }

        CaptureManifest();
    }

    private bool RunStep(string name, string arms, IReadOnlyDictionary<string, string> overrides, string what)
    {
        var logPath = Path.Combine(_out, $"{name}.full");
        var environment = EngineEnvironment(arms, overrides);
        if (_options.DryRun)
        {
            Console.WriteLine($"== {name}: nothing started (--dry-run); the command and the environment it would use");
            Console.WriteLine($"   {ReplayRun.CommandLine(_options.Bin!, arms)}");
            foreach (var (key, value) in environment.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                Console.WriteLine($"   {key}={value}");
            }

            Console.WriteLine("   LELEKA_SPEC_ARMS is removed from the environment of the process; every other variable is inherited");
            return true;
        }

        var available = Memory.AvailableBytes();
        Console.WriteLine($"== {name} ({what}): {Stamp.Iso()}, available {Memory.Gib(available)} GiB, arms {arms}");
        if (!_options.Laptop && available >= 0 && available < (long)_options.MinRamGib * 1073741824L)
        {
            Console.Error.WriteLine($"abort: less than {_options.MinRamGib} GiB available");
            return false;
        }

        var gpu = Gpu();
        if (!gpu.Acquire($"STRA-435 chunk identity {name}"))
        {
            return false;
        }

        try
        {
            File.WriteAllText(Path.Combine(_out, $"{name}.start"), $"{Stamp.Iso()}{Environment.NewLine}");
            if (!gpu.Preflight(_out))
            {
                Console.Error.WriteLine($"{name} refused by the laptop preflight: no verdict");
                return false;
            }

            var code = ReplayRun.Start(_options.Bin!, arms, environment, _options.RepoRoot, logPath);
            File.AppendAllText(Path.Combine(_out, $"{name}.start"), $"{Stamp.Iso()}{Environment.NewLine}");
            Console.WriteLine(Summarize(name, code, logPath));
            if (code != 0)
            {
                Console.Error.WriteLine($"{name} did not complete (rc {code}): no verdict ({logPath})");
                return false;
            }

            if (!File.ReadLines(logPath).Any(line => line.Contains("test result: ok", StringComparison.Ordinal)))
            {
                Console.Error.WriteLine($"{name} did not pass: {logPath}");
                return false;
            }

            return true;
        }
        finally
        {
            gpu.Release();
        }
    }

    private Dictionary<string, string> EngineEnvironment(string arms, IReadOnlyDictionary<string, string> overrides)
    {
        var environment = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["LELEKA_ORIGINAL_SERVE_REPLAY"] = "yes",
            ["LELEKA_REPLAY_DIR"] = _captureDir,
            ["LELEKA_REPLAY_FORCE"] = "1",
            ["LELEKA_REPLAY_MAX_NEW"] = _options.MaxNew.ToString(),
            ["LELEKA_REPLAY_MAX_CONTEXT"] = _options.MaxContext.ToString(),
            ["LELEKA_REPLAY_PREFIX_MIB"] = _prefixMib,
            ["LELEKA_REPLAY_FIRST"] = _options.First.ToString(),
            ["LELEKA_REPLAY_ARMS"] = arms,
            ["LELEKA_TRACE_LOGPROBS"] = "16",
            ["LELEKA_TRACE_PREFILL_R"] = "1",
            ["LELEKA_BRINGUP_TRACE"] = "1",
            ["LELEKA_PREFIX_TRACE"] = "1",
            ["LELEKA_ORIGINAL_SERVE_BUDGET_GIB"] = _budgetGib.ToString(),
            ["LELEKA_ORIGINAL_SERVE_EXPERT_SLOTS"] = _options.ExpertSlots,
        };
        if (_options.Count != 0)
        {
            environment["LELEKA_REPLAY_COUNT"] = _options.Count.ToString();
        }

        if (_options.ExpertProfile is not null)
        {
            environment["LELEKA_ORIGINAL_SERVE_EXPERT_PROFILE"] = _options.ExpertProfile;
        }

        if (_options.GgufPle)
        {
            environment["LELEKA_REPLAY_GGUF_PLE"] = "1";
        }

        if (_options.ProfileEnv)
        {
            foreach (var pair in _profile.EngineEnvApplied())
            {
                environment[pair.Key] = pair.Value;
            }
        }

        foreach (var (key, value) in overrides)
        {
            environment[key] = value;
        }

        return environment;
    }

    private static string Summarize(string name, int code, string logPath)
    {
        var chunks = 0;
        var windows = 0;
        var markers = new List<string>();
        foreach (var line in File.ReadLines(logPath))
        {
            if (line.StartsWith("PREFILL-R", StringComparison.Ordinal))
            {
                chunks += 1;
            }
            else if (line.StartsWith("DBG logprobs window", StringComparison.Ordinal))
            {
                windows += 1;
            }
            else if (line.StartsWith("REPLAY-ARM", StringComparison.Ordinal) || line.StartsWith("REPLAY PASS", StringComparison.Ordinal)
                     || line.StartsWith("test result", StringComparison.Ordinal) || line.Contains("panicked", StringComparison.Ordinal)
                     || line.Contains("FAILED", StringComparison.Ordinal))
            {
                markers.Add(line.Length > 220 ? line[..220] : line);
                if (markers.Count > 10)
                {
                    markers.RemoveAt(0);
                }
            }
        }

        return $"rc={code} {name}: PREFILL-R {chunks} chunks, logprob windows {windows}\n{string.Join('\n', markers)}";
    }

    private int Compare()
    {
        if (_options.DryRun)
        {
            Console.WriteLine("== compare: not run (--dry-run)");
            return 0;
        }

        var p1 = Path.Combine(_out, "p1.full");
        var p2 = Path.Combine(_out, "p2.full");
        if (!File.Exists(p1) || !File.Exists(p2))
        {
            throw new UsageException($"no run logs to compare ({p1}, {p2}): run --steps run first");
        }

        var merged = Path.Combine(_out, "merged.full");
        foreach (var (path, mapping) in PassRelabel.Merge(new[] { p1, p2 }, merged))
        {
            Console.WriteLine($"merge {path}: {string.Join(", ", mapping.Select(pair => $"{pair.Key}->{pair.Value}").OrderBy(text => text, StringComparer.Ordinal))}");
        }

        foreach (var name in PassRelabel.Split(new[] { p1, p2 }, Path.Combine(_out, "arms")))
        {
            Console.WriteLine($"split {name}");
        }

        var runs = RunsOf(p1, p2);
        var table = PrefillR.Table(runs.Values.OrderBy(run => run.Label, StringComparer.Ordinal));
        File.WriteAllText(Path.Combine(_out, "prefill-r.table.txt"), table);
        Console.WriteLine($"== the per-chunk residual hashes (STRA-429); the full table is in {Path.Combine(_out, "prefill-r.table.txt")}");
        Console.Write(table);

        var results = new List<PairResult>();
        var labels = runs.Keys.OrderBy(label => label, StringComparer.Ordinal).ToList();
        for (var first = 0; first < labels.Count; first += 1)
        {
            for (var second = first + 1; second < labels.Count; second += 1)
            {
                results.Add(PrefillR.Compare(runs[labels[first]], runs[labels[second]]));
            }
        }

        var report = PrefillR.Report(results);
        File.WriteAllText(Path.Combine(_out, "prefill-r.txt"), report);
        Console.Write(report);

        var readings = new List<FloorReading>();
        var gates = new GateTools(_options);
        if (gates.Available)
        {
            Console.WriteLine($"== q_tail_gate --ref 0 (pass 1 and 2: the shipped chunk against {_plan.BaseChunk}; pass 3: {_plan.BaseChunk} against itself)");
            WriteGate(gates.TailGate(merged, _captureDir, 0), Path.Combine(_out, "gate-ref0.txt"), 22);
            Console.WriteLine("== q_tail_gate --ref 1 (pass 2 against pass 1: the shipped chunk against itself)");
            WriteGate(gates.TailGate(merged, _captureDir, 1), Path.Combine(_out, "gate-ref1.txt"), 22);
            Console.WriteLine("== q_pair, bit for bit");
            foreach (var (first, second, note, floor) in Pairs())
            {
                var armsDir = Path.Combine(_out, "arms");
                var (code, output) = gates.Pair(Path.Combine(armsDir, $"{first}.full"), Path.Combine(armsDir, $"{second}.full"));
                var file = Path.Combine(_out, $"pair-{first}-vs-{second}.txt");
                File.WriteAllText(file, output);
                foreach (var line in output.Split('\n'))
                {
                    if (line.Length > 0)
                    {
                        Console.WriteLine($"[{note}] {line}");
                    }
                }

                if (floor)
                {
                    readings.Add(new FloorReading($"{first} against {second}", "q_pair.py, the top-16 rows bit for bit",
                        output.Contains("VERDICT: IDENTICAL", StringComparison.Ordinal)));
                }
            }
        }
        else
        {
            Console.WriteLine($"== {gates.MissingReason}");
        }

        foreach (var (first, second, note) in _plan.Floors())
        {
            var identical = runs.TryGetValue(first, out var a) && runs.TryGetValue(second, out var b) && a.Chunks.Count > 0 && b.Chunks.Count > 0
                ? PrefillR.CompareChunks(a, b).Identical
                : (bool?)null;
            readings.Add(new FloorReading($"{first} against {second} ({note})", "PREFILL-R residual hashes", identical));
        }

        var verdict = Verdicts.Render(readings);
        File.WriteAllText(Path.Combine(_out, "floors.txt"), verdict);
        Console.Write(verdict);
        foreach (var log in new[] { p1, p2, merged })
        {
            Console.WriteLine($"{Sha256(log)}  {Path.GetFileName(log)}");
        }

        return Verdicts.ExitCode(readings);
    }

    private IEnumerable<(string First, string Second, string Note, bool Floor)> Pairs()
    {
        return _plan.ChunkAgainstBase().Select(pair => (pair.First, pair.Second, pair.Note, false))
            .Concat(_plan.Floors().Select(pair => (pair.First, pair.Second, pair.Note, true)));
    }

    private static void WriteGate((int ExitCode, string Output) gate, string file, int tailLines)
    {
        File.WriteAllText(file, gate.Output);
        var lines = gate.Output.Split('\n').Where(line => line.Length > 0).ToList();
        foreach (var line in lines.Skip(Math.Max(0, lines.Count - tailLines)))
        {
            Console.WriteLine(line);
        }

        Console.WriteLine($"   rc={gate.ExitCode}, the whole output is in {file}");
    }

    private static Dictionary<string, PrefillR.Run> RunsOf(string p1, string p2)
    {
        var runs = new Dictionary<string, PrefillR.Run>(StringComparer.Ordinal);
        foreach (var run in PrefillR.RunsOf(p1).Concat(PrefillR.RunsOf(p2)))
        {
            if (runs.TryGetValue(run.Label, out var previous))
            {
                throw new UsageException($"run label {run.Label} twice (in {previous.Log} and {run.Log}): name the arms uniquely");
            }

            runs[run.Label] = run;
        }

        return runs;
    }

    private void CaptureManifest()
    {
        var lines = Directory.GetFiles(_captureDir, "req-*.json").OrderBy(path => path, StringComparer.Ordinal)
            .Select(path => $"{Sha256(path)}  {Path.GetFileName(path)}")
            .ToList();
        var manifest = Path.Combine(_out, "capture.sha256");
        File.WriteAllText(manifest, lines.Count == 0 ? string.Empty : string.Join('\n', lines) + "\n");
        Console.WriteLine($"== capture: {lines.Count} requests, {Sha256(manifest)[..16]}");
    }

    private IGpuAccess Gpu()
    {
        return _options.Laptop
            ? LaptopGpuProtocol.FromEnvironment(_options.RepoRoot, _options.LockWaitSeconds)
            : new ServerGpuLock(_options.GpuLock ?? "/data/leleka-e2e/gpu.lock", _options.LockWaitSeconds);
    }

    private string Commit()
    {
        if (ProcessTools.Which("git") is not { } git)
        {
            return "(no git)";
        }

        var (code, output) = ProcessTools.RunCapture(git, new[] { "rev-parse", "--short", "HEAD" }, _options.RepoRoot);
        return code == 0 ? output.Trim() : "(unknown)";
    }

    /// A file that is not there hashes to a word, not to an exception: the header is provenance, and a missing binary is
    /// a thing the operator must be able to see in the log of a --dry-run.
    private static string Sha256(string path)
    {
        return File.Exists(path) ? Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant() : "(absent)";
    }
}