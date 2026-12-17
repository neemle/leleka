namespace Leleka.Tools.ChunkIdentity;

/// The merge, the table and the verdict rules, exercised on synthetic logs. No GPU, no capture, no python: this is what
/// proves the reading half of the procedure on a machine that cannot run the measuring half.
internal static class SelfTest
{
    private static readonly List<string> Failures = new();
    private static int _checks;

    public static int Run()
    {
        var root = Path.Combine(Path.GetTempPath(), "chunk-identity-selftest-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            Arms();
            Profile(root);
            Relabel(root);
            Residuals(root);
            Floors();
        }
        finally
        {
            try
            {
                Directory.Delete(root, true);
            }
            catch (IOException)
            {
            }
        }

        foreach (var failure in Failures)
        {
            Console.Error.WriteLine($"FAIL: {failure}");
        }

        Console.WriteLine(Failures.Count == 0 ? $"self-test ok ({_checks} checks)" : $"self-test FAILED ({Failures.Count} of {_checks} checks)");
        return Failures.Count == 0 ? 0 : 1;
    }

    private static void Arms()
    {
        var plan = new ArmPlan("off", 2048, 8192, null);
        Check(plan.ProcessOne == "R1a=off@2048/2048!tail0,R1b=off@8192/8192!tail0", $"p1 arms: {plan.ProcessOne}");
        Check(plan.ProcessTwo == "R2a=off@8192/8192!tail0,R2b=off@2048/2048!tail0", $"p2 arms: {plan.ProcessTwo}");
        Check(new ArmPlan("prompt", 2048, 6144, 4096).Arm(6144) == "prompt@6144/4096!tail0", "the grid is the arm's chunk unless --grid says otherwise");
        Check(plan.Floors().Count == 2 && plan.ChunkAgainstBase().Count == 2, "two floors and two chunk-against-base pairs");
    }

    private static void Profile(string root)
    {
        var path = Path.Combine(root, "probe.json");
        File.WriteAllText(path, """
            {"name": "probe", "prefill_capacity": 6144, "gpu_budget_bytes": 16106127360, "expert_profile": "data/expert-profile.bin",
             "memory": {"prefix_cache_mib": "auto"},
             "engine_env": {"LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER": "no", "LELEKA_ROUTE_TAIL_SKIP": "7", "LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED": "100"}}
            """);
        var profile = ProfileFile.Load(path);
        Check(profile.PrefillCapacity == 6144, "the shipped chunk comes from prefill_capacity");
        Check(profile.PrefixCacheMib == "auto", "the prefix cache size comes from the memory block");
        Check(profile.GpuBudgetBytes == 16106127360, "the GPU budget comes from gpu_budget_bytes");
        Check(profile.EngineEnvApplied().Count == 1 && profile.EngineEnvApplied()[0].Key == "LELEKA_ORIGINAL_SERVE_EXPERT_PER_LAYER",
            "the profile engine_env is applied verbatim except for the lossy keys");
        Check(profile.EngineEnvLeftOff().Count == 2, "both lossy route tail skip keys are left off and reported");
    }

    private static void Relabel(string root)
    {
        var p1 = Path.Combine(root, "p1.full");
        var p2 = Path.Combine(root, "p2.full");
        PassRelabel.WriteLines(p1, Process("R1a", 2048, Chunks(2048, "aa01", "aa02"), "R1b", 8192, Chunks(4096, "bb01", "bb02")));
        PassRelabel.WriteLines(p2, Process("R2a", 8192, Chunks(4096, "bb01", "bb02"), "R2b", 2048, Chunks(2048, "aa01", "aa02")));

        var merged = Path.Combine(root, "merged.full");
        var plan = PassRelabel.Merge(new[] { p1, p2 }, merged);
        var passes = PassRelabel.PassValues(PassRelabel.ReadLines(merged));
        Check(passes.SequenceEqual(new[] { 0, 1, 2, 3 }), $"the four arms become passes 0..3: {string.Join(",", passes)}");
        Check(plan.Count == 2 && plan[0].Mapping[1] == 1 && plan[1].Mapping[0] == 2, "the passes of the second process continue the sequence of the first");

        var armsDir = Path.Combine(root, "arms");
        var armFiles = PassRelabel.Split(new[] { p1, p2 }, armsDir);
        var names = armFiles.Select(path => System.IO.Path.GetFileName(path)).OrderBy(name => name, StringComparer.Ordinal).ToList();
        Check(names.SequenceEqual(new[] { "R1a.full", "R1b.full", "R2a.full", "R2b.full" }), $"one file per arm: {string.Join(",", names)}");
        Check(armFiles.All(path => PassRelabel.PassValues(PassRelabel.ReadLines(path)).SequenceEqual(new[] { 0 })),
            "every arm file carries its corpus markers at pass 0, which is the shape q_pair.py pairs");

        var rewritten = PassRelabel.Rewrite(new[] { "DBG corpus 0 output pass=1 (1 tokens, rounds 1): 2", "DBG logprobs window position=1 pass=9" },
            new Dictionary<int, int> { [1] = 0 });
        Check(rewritten[0] == "DBG corpus 0 output pass=0 (1 tokens, rounds 1): 2", "the output marker is renumbered too");
        Check(rewritten[1] == "DBG logprobs window position=1 pass=9", "only the DBG corpus lines are rewritten");
    }

    private static void Residuals(string root)
    {
        var p1 = Path.Combine(root, "p1.full");
        var p2 = Path.Combine(root, "p2.full");
        var runs = new Dictionary<string, PrefillR.Run>(StringComparer.Ordinal);
        foreach (var run in PrefillR.RunsOf(p1).Concat(PrefillR.RunsOf(p2)))
        {
            runs[run.Label] = run;
        }

        Check(runs.Keys.OrderBy(label => label, StringComparer.Ordinal).SequenceEqual(new[] { "R1a", "R1b", "R2a", "R2b" }),
            $"the chunks are attributed to the arm that computed them: {string.Join(",", runs.Keys)}");
        Check(runs["R1a"].Capacity == 2048 && runs["R1b"].Capacity == 8192, "the arm marker carries the chunk of the run");
        Check(runs["R1a"].Chunks.Count == 2 && runs["R1a"].Chunks[1].Request == 1, "REPLAY-MARKS closes a request, so chunks are numbered by request");

        var table = PrefillR.Table(runs.Values.OrderBy(run => run.Label, StringComparer.Ordinal));
        Check(table.Contains("req 1 first=0", StringComparison.Ordinal) && table.Contains("fnv1a64=aa02", StringComparison.Ordinal), "the table prints every chunk");

        Check(PrefillR.Compare(runs["R1a"], runs["R2b"]).Identical == true, "the baseline against itself is identical chunk for chunk");
        Check(PrefillR.Compare(runs["R1b"], runs["R2a"]).Identical == true, "the shipped chunk against itself is identical chunk for chunk");
        var cross = PrefillR.Compare(runs["R1a"], runs["R1b"]);
        Check(cross.SameChunk == false && cross.Identical is null, "two different chunk sizes get no verdict");
        Check(cross.Message.Contains("2 shared edge rows, 0 differ", StringComparison.Ordinal), $"the shared chunk-edge rows are counted: {cross.Message}");

        var differing = new PrefillR.Run { Label = "R2b", Capacity = 2048, Block = "2048", Log = p2 };
        differing.Chunks.Add(new ChunkLine(0, 0, 2048, "aa01", "e1", "e2"));
        differing.Chunks.Add(new ChunkLine(1, 0, 2048, "aa09", "e1", "e9"));
        var floor = PrefillR.Compare(runs["R1a"], differing);
        Check(floor.Identical == false && floor.Message.Contains("chunk 1 differs", StringComparison.Ordinal), $"a differing chunk is named: {floor.Message}");
        Check(PrefillR.CompareEdges(runs["R1a"], differing).Differing == 1, "the edge rows name the row where the two runs first disagree");
    }

    private static void Floors()
    {
        var identical = new[]
        {
            new FloorReading("R1a against R2b", "PREFILL-R residual hashes", true),
            new FloorReading("R1b against R2a", "PREFILL-R residual hashes", true),
            new FloorReading("R1a against R2b", "q_pair.py, the top-16 rows bit for bit", true),
        };
        Check(Verdicts.ExitCode(identical) == 0 && Verdicts.Render(identical).Contains("VERDICT: FLOORS IDENTICAL", StringComparison.Ordinal),
            "identical floors let the chunk verdict stand");

        var broken = identical.Concat(new[] { new FloorReading("R1b against R2a", "q_pair.py, the top-16 rows bit for bit", false) }).ToList();
        Check(Verdicts.ExitCode(broken) == 6 && Verdicts.Render(broken).Contains("A FLOOR IS NOT IDENTICAL", StringComparison.Ordinal),
            "a floor that is not identical refuses the verdict (exit 6)");

        var unmeasured = new[] { new FloorReading("R1a against R2b", "PREFILL-R residual hashes", null) };
        Check(Verdicts.ExitCode(unmeasured) == 6 && Verdicts.Render(unmeasured).Contains("NO FLOOR MEASURED", StringComparison.Ordinal),
            "a floor that could not be measured says the same thing as a broken one");
    }

    private static List<string> Process(string firstLabel, int firstChunk, List<(int Rows, string Fnv, string FirstRow, string LastRow)> firstChunks,
        string secondLabel, int secondChunk, List<(int Rows, string Fnv, string FirstRow, string LastRow)> secondChunks)
    {
        var lines = ArmLines(0, firstLabel, firstChunk, firstChunks);
        lines.AddRange(ArmLines(1, secondLabel, secondChunk, secondChunks));
        return lines;
    }

    private static List<(int Rows, string Fnv, string FirstRow, string LastRow)> Chunks(int rows, string first, string second)
    {
        return new List<(int, string, string, string)> { (rows, first, "e1", "e2"), (rows, second, "e1", "e2") };
    }

    private static List<string> ArmLines(int pass, string label, int chunk, IEnumerable<(int Rows, string Fnv, string FirstRow, string LastRow)> chunks)
    {
        var lines = new List<string> { $"REPLAY-ARM start label={label} mode=off capacity={chunk} block={chunk}" };
        var request = 0;
        foreach (var (rows, fnv, firstRow, lastRow) in chunks)
        {
            lines.Add($"DBG corpus {request} pass={pass} begin forced=true");
            lines.Add("DBG logprobs window position=1 inputs=[1] argmax_ids=[2]");
            lines.Add("1\t2\t-0.1\t2\t-0.1\t1");
            lines.Add($"PREFILL-R first=0 rows={rows} fnv1a64={fnv} first_row={firstRow} last_row={lastRow}");
            lines.Add($"REPLAY-MARKS #{request} prompt={rows} reprefill={rows} ttft_ms=1.0");
            request += 1;
        }

        lines.Add("test result: ok. 1 passed; 0 failed");
        return lines;
    }

    private static void Check(bool condition, string what)
    {
        _checks += 1;
        if (!condition)
        {
            Failures.Add(what);
        }
    }
}