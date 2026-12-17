using System.Diagnostics;
using System.Text;

namespace Leleka.Tools.ChunkIdentity;

/// Starts the replay process and collects its log. stdout and stderr are merged in arrival order into one file, which is
/// what the readers of the log expect: the PREFILL-R lines and the corpus markers have to stay in the order they were printed.
internal static class ReplayRun
{
    /// The engine test that serves the capture. It is #[ignore]: it needs the model inputs and a GPU, exactly like the shell procedure ran it.
    private static readonly string[] TestArguments =
    {
        "--ignored", "--exact", "--test-threads=1", "--nocapture",
        "backend::original_serve_replay::original_serve_replay_smoke",
    };

    public static int Start(string binary, string arms, IReadOnlyDictionary<string, string> environment, string workingDirectory, string logPath)
    {
        var start = new ProcessStartInfo(binary)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            WorkingDirectory = workingDirectory,
        };
        foreach (var argument in TestArguments)
        {
            start.ArgumentList.Add(argument);
        }

        foreach (var (key, value) in environment)
        {
            start.Environment[key] = value;
        }

        // With spec arms the harness adds a warm-up pass, which doubles the prefill and moves the chunk boundaries of the measured pass.
        start.Environment.Remove("LELEKA_SPEC_ARMS");
        return Pump(ProcessTools.Start(start), logPath);
    }

    public static string CommandLine(string binary, string arms)
    {
        return $"LELEKA_REPLAY_ARMS=\"{arms}\" {binary} {string.Join(' ', TestArguments)}";
    }

    private static int Pump(Process process, string logPath)
    {
        using var log = new StreamWriter(new FileStream(logPath, FileMode.Create, FileAccess.Write, FileShare.None),
            new UTF8Encoding(false))
        {
            NewLine = "\n",
        };
        var gate = new object();
        var pumping = new[] { PumpStream(process.StandardOutput, log, gate), PumpStream(process.StandardError, log, gate) };
        process.WaitForExit();
        Task.WaitAll(pumping);
        return process.ExitCode;
    }

    private static Task PumpStream(StreamReader reader, StreamWriter log, object gate)
    {
        return Task.Run(() =>
        {
            while (reader.ReadLine() is { } line)
            {
                lock (gate)
                {
                    log.WriteLine(line);
                }
            }
        });
    }
}