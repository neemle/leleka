using System.Globalization;

namespace Leleka.Tools.ChunkIdentity;

internal sealed class UsageException : Exception
{
    public UsageException(string message) : base(message)
    {
    }
}

/// What the operator asked for. Every setting has an environment default under the QC_ names of the first attempt.
internal sealed class Options
{
    private static readonly string[] KnownSteps = { "smoke", "run", "compare" };

    public List<string> Steps { get; private set; } = new() { "smoke", "run", "compare" };
    public string Shape { get; private set; } = "off";
    public int BaseChunk { get; private set; } = 2048;
    public int? Chunk { get; private set; }
    public int MaxNew { get; private set; } = 256;
    public int First { get; private set; }
    public int Count { get; private set; }
    public bool Laptop { get; private set; }
    public string? Bin { get; private set; }
    public string? Cap { get; private set; }
    public string Capture { get; private set; } = "night5-long-256k";
    public string? Out { get; private set; }
    public string? Profile { get; private set; }
    public string? PrefixMib { get; private set; }
    public int? Grid { get; private set; }
    public string? ExpertProfile { get; private set; }
    public string ExpertSlots { get; private set; } = "auto";
    public int? BudgetGib { get; private set; }
    public int MaxContext { get; private set; } = 262144;
    public bool ProfileEnv { get; private set; } = true;
    public string? GpuLock { get; private set; }
    public int MinRamGib { get; private set; } = 60;
    public int LockWaitSeconds { get; private set; } = 2160;
    public string? Python { get; private set; }
    public bool GgufPle { get; private set; }
    public bool DryRun { get; private set; }
    public bool SelfTest { get; private set; }
    public string RepoRoot { get; private set; } = "";

    public static Options Parse(string[] arguments)
    {
        var options = new Options { RepoRoot = RepoPaths.Find() };
        options.FromEnvironment();
        for (var index = 0; index < arguments.Length; index += 1)
        {
            var flag = arguments[index];
            switch (flag)
            {
                case "--steps": options.Steps = ParseSteps(Value(arguments, ref index, flag)); break;
                case "--shape": options.Shape = Value(arguments, ref index, flag); break;
                case "--chunk": options.Chunk = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--base": options.BaseChunk = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--grid": options.Grid = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--max-new": options.MaxNew = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--count": options.Count = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--first": options.First = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--bin": options.Bin = Value(arguments, ref index, flag); break;
                case "--cap": options.Cap = Value(arguments, ref index, flag); break;
                case "--capture": options.Capture = Value(arguments, ref index, flag); break;
                case "--out": options.Out = Value(arguments, ref index, flag); break;
                case "--profile": options.Profile = Value(arguments, ref index, flag); break;
                case "--prefix-mib": options.PrefixMib = Value(arguments, ref index, flag); break;
                case "--expert-profile": options.ExpertProfile = Value(arguments, ref index, flag); break;
                case "--expert-slots": options.ExpertSlots = Value(arguments, ref index, flag); break;
                case "--budget-gib": options.BudgetGib = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--max-context": options.MaxContext = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--gpu-lock": options.GpuLock = Value(arguments, ref index, flag); break;
                case "--min-ram-gib": options.MinRamGib = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--lock-wait-seconds": options.LockWaitSeconds = ParseNumber(flag, Value(arguments, ref index, flag)); break;
                case "--python": options.Python = Value(arguments, ref index, flag); break;
                case "--repo": options.RepoRoot = Value(arguments, ref index, flag); break;
                case "--laptop": options.Laptop = true; break;
                case "--no-profile-env": options.ProfileEnv = false; break;
                case "--gguf-ple": options.GgufPle = true; break;
                case "--dry-run": options.DryRun = true; break;
                case "--self-test": options.SelfTest = true; break;
                default: throw new UsageException($"unknown argument {flag}");
            }
        }

        if (options.Shape is not ("off" or "prompt" or "reply"))
        {
            throw new UsageException($"--shape must be off, prompt or reply, not {options.Shape}");
        }

        return options;
    }

    private void FromEnvironment()
    {
        Bin = Text("QC_BIN");
        Cap = Text("QC_CAP");
        Capture = Text("QC_CAPTURE") ?? Capture;
        Out = Text("QC_OUT");
        Profile = Text("QC_PROFILE");
        BaseChunk = Number("QC_BASE_CHUNK", BaseChunk);
        MaxNew = Number("QC_MAX_NEW", MaxNew);
        First = Number("QC_FIRST", First);
        Count = Number("QC_COUNT", Count);
        Laptop = Number("QC_LAPTOP", 0) != 0;
        GpuLock = Text("QC_GPU_LOCK");
        MinRamGib = Number("QC_MIN_RAM_GIB", MinRamGib);
        LockWaitSeconds = Number("QC_LOCK_WAIT_SECONDS", LockWaitSeconds);
        PrefixMib = Text("QC_PREFIX_MIB");
        Grid = OptionalNumber("QC_GRID");
        ExpertProfile = Text("QC_EXPERT_PROFILE");
        ExpertSlots = Text("QC_EXPERT_SLOTS") ?? ExpertSlots;
        BudgetGib = OptionalNumber("QC_BUDGET_GIB");
        MaxContext = Number("QC_MAX_CONTEXT", MaxContext);
        ProfileEnv = Number("QC_PROFILE_ENV", 1) != 0;
        Python = Text("QC_PYTHON");
        if (Text("QC_STEPS") is { Length: > 0 } steps)
        {
            Steps = ParseSteps(steps);
        }
    }

    private static List<string> ParseSteps(string text)
    {
        var steps = text.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Distinct().ToList();
        if (steps.Count == 0 || steps.Any(step => !KnownSteps.Contains(step)))
        {
            throw new UsageException($"steps must be a comma-separated list of {string.Join(", ", KnownSteps)}, not {text}");
        }

        return steps;
    }

    private static string Value(string[] arguments, ref int index, string flag)
    {
        if (index + 1 >= arguments.Length)
        {
            throw new UsageException($"{flag} needs a value");
        }

        index += 1;
        return arguments[index];
    }

    private static string? Text(string name)
    {
        return Environment.GetEnvironmentVariable(name) is { Length: > 0 } value ? value : null;
    }

    private static int Number(string name, int fallback)
    {
        return Text(name) is { } value ? ParseNumber(name, value) : fallback;
    }

    private static int? OptionalNumber(string name)
    {
        return Text(name) is { } value ? ParseNumber(name, value) : null;
    }

    private static int ParseNumber(string name, string value)
    {
        if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed))
        {
            throw new UsageException($"{name} must be a whole number, not {value}");
        }

        return parsed;
    }
}