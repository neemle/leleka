namespace Leleka.Tools.ChunkIdentity;

/// The two existing gate tools, called only when a python is found. They are not ported: q_tail_gate.py and q_pair.py
/// read the top-16 log-probability rows, which is a yardstick this tool deliberately does not reimplement.
internal sealed class GateTools
{
    private static readonly string[] Candidates = { "python3", "python", "py" };

    public GateTools(Options options)
    {
        QualityDir = Path.Combine(options.RepoRoot, "scripts", "quality");
        Python = Resolve(options.Python);
    }

    public string? Python { get; }
    public string QualityDir { get; }

    public bool Available => Python is not null;

    public string MissingReason =>
        $"no python found ({string.Join(", ", Candidates)} on PATH): q_tail_gate.py and q_pair.py were NOT run, " +
        "so the bit-for-bit reading of the top-16 rows and the Original envelope are not available for this run";

    public (int ExitCode, string Output) TailGate(string mergedLog, string captureDir, int referencePass)
    {
        return Run("q_tail_gate.py", new[] { mergedLog, captureDir, "--ref", referencePass.ToString() });
    }

    public (int ExitCode, string Output) Pair(string logA, string logB)
    {
        return Run("q_pair.py", new[] { logA, logB });
    }

    private (int ExitCode, string Output) Run(string script, IEnumerable<string> arguments)
    {
        var argv = new List<string> { "-I", Path.Combine(QualityDir, script) };
        argv.AddRange(arguments);
        return ProcessTools.RunCapture(Python!, argv);
    }

    private static string? Resolve(string? requested)
    {
        if (requested is null)
        {
            return Candidates.Select(ProcessTools.Which).FirstOrDefault(candidate => candidate is not null);
        }

        if (File.Exists(requested))
        {
            return requested;
        }

        throw new UsageException($"no python at {requested}");
    }
}