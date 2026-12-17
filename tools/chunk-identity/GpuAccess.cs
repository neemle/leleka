using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace Leleka.Tools.ChunkIdentity;

/// How the tool takes the GPU. Two protocols, the same two the shell procedures used: the server lock directory,
/// and the owner's laptop protocol (the fairness flag, the build and memory gates, the lock file, the power preflight).
internal interface IGpuAccess
{
    string Description { get; }

    /// False refuses the run (the laptop preflight). Called while the lock is held, before the engine starts.
    bool Preflight(string outDir);

    bool Acquire(string label);

    void Release();
}

/// The server convention: the directory /data/leleka-e2e/gpu.lock exists while a job holds the GPU, with an `owner` file inside.
internal sealed class ServerGpuLock : IGpuAccess
{
    private const int PollSeconds = 10;
    private readonly string _lockDir;
    private readonly int _waitSeconds;
    private bool _held;

    public ServerGpuLock(string lockDir, int waitSeconds)
    {
        _lockDir = lockDir;
        _waitSeconds = waitSeconds;
    }

    public string Description => $"the server GPU lock {_lockDir}";

    public bool Preflight(string outDir)
    {
        return true;
    }

    public bool Acquire(string label)
    {
        for (var waited = 0; _waitSeconds <= 0 || waited <= _waitSeconds; waited += PollSeconds)
        {
            if (TryCreateExclusive())
            {
                File.WriteAllText(Path.Combine(_lockDir, "owner"), $"{label} {Stamp.Iso()}{Environment.NewLine}");
                _held = true;
                return true;
            }

            if (waited % 60 == 0)
            {
                Console.WriteLine($"   waiting for {_lockDir}: held by {Owner()}");
            }

            Thread.Sleep(PollSeconds * 1000);
        }

        Console.Error.WriteLine($"the GPU lock is held by: {Owner()}");
        return false;
    }

    public void Release()
    {
        if (!_held)
        {
            return;
        }

        TryDelete(Path.Combine(_lockDir, "owner"));
        try
        {
            Directory.Delete(_lockDir);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }

        _held = false;
    }

    /// mkdir is the exclusive operation the other jobs use; Directory.CreateDirectory is not, so a temporary directory is renamed in.
    private static bool TryCreateDirectoryExclusive(string path)
    {
        var temporary = $"{path}.tmp-{Guid.NewGuid():N}";
        Directory.CreateDirectory(temporary);
        try
        {
            Directory.Move(temporary, path);
            return true;
        }
        catch (IOException)
        {
            TryDeleteDirectory(temporary);
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            TryDeleteDirectory(temporary);
            return false;
        }
    }

    private bool TryCreateExclusive()
    {
        try
        {
            return TryCreateDirectoryExclusive(_lockDir);
        }
        catch (DirectoryNotFoundException error)
        {
            Console.Error.WriteLine($"cannot take {_lockDir}: {error.Message}");
            return false;
        }
    }

    private string Owner()
    {
        var owner = Path.Combine(_lockDir, "owner");
        return File.Exists(owner) ? File.ReadAllText(owner).Trim() : "(no owner file)";
    }

    private static void TryDeleteDirectory(string path)
    {
        try
        {
            Directory.Delete(path, true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    internal static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}

/// The owner's laptop safety protocol of 2026-11-13, the same gates as scripts/laptop/lap_lib.sh, read and written natively.
internal sealed class LaptopGpuProtocol : IGpuAccess
{
    private const int PollSeconds = 120;
    private const long MinimumWindowsAvailableBytes = 8L * 1024 * 1024 * 1024;
    private const long MinimumLinuxAvailableBytes = 31L * 1024 * 1024 * 1024;
    private static readonly string[] BuildProcesses = { "cargo", "rustc", "link", "lld-link", "ld", "cc1plus" };

    private readonly string _lockFile;
    private readonly string _flagFile;
    private readonly string _agent;
    private readonly string _turboStatusFile;
    private readonly int _waitSeconds;
    private bool _held;

    private LaptopGpuProtocol(string lockFile, string flagFile, string agent, string turboStatusFile, int waitSeconds)
    {
        _lockFile = lockFile;
        _flagFile = flagFile;
        _agent = agent;
        _turboStatusFile = turboStatusFile;
        _waitSeconds = waitSeconds;
    }

    public static LaptopGpuProtocol FromEnvironment(string repoRoot, int waitSeconds)
    {
        var git = RepoPaths.GitCommonDir(repoRoot);
        return new LaptopGpuProtocol(
            Environment.GetEnvironmentVariable("LAP_LOCK") ?? Path.Combine(git, "laptop-gpu-run.lock"),
            Environment.GetEnvironmentVariable("LAP_FLAG") ?? Path.Combine(git, "laptop-gpu-wanted.flag"),
            Environment.GetEnvironmentVariable("LAP_AGENT") ?? "laptop-3080-live",
            Environment.GetEnvironmentVariable("LAP_TURBO_STATUS") ?? Path.Combine(git, "laptop-turbo-status.json"),
            waitSeconds);
    }

    public string Description => $"the laptop GPU lock {_lockFile}";

    public bool Acquire(string label)
    {
        for (var waited = 0; _waitSeconds <= 0 || waited <= _waitSeconds; waited += PollSeconds)
        {
            if (!File.Exists(_lockFile) && !BuildsRunning() && MemoryGatesPass())
            {
                File.WriteAllText(_flagFile, $"{_agent} {Stamp.Iso()} {label}{Environment.NewLine}");
                if (TryCreateFileExclusive(_lockFile, $"{_agent} {Stamp.Iso()} {label}{Environment.NewLine}"))
                {
                    ServerGpuLock.TryDelete(_flagFile);
                    _held = true;
                    return true;
                }

                ServerGpuLock.TryDelete(_flagFile);
            }

            if (waited % 600 == 0)
            {
                Console.WriteLine($"   waiting for the laptop GPU lock ({_lockFile}): {GateSummary()}");
            }

            Thread.Sleep(PollSeconds * 1000);
        }

        Console.Error.WriteLine($"the laptop GPU lock was not taken: {_lockFile}");
        return false;
    }

    public bool Preflight(string outDir)
    {
        var smi = NvidiaSmi.Find();
        var query = NvidiaSmi.Query(smi);
        var limit = NvidiaSmi.PowerLimitWatts(query);
        var turbo = TurboWatchdog.Read(_turboStatusFile);
        var available = Memory.AvailableBytes();
        var minimum = OperatingSystem.IsWindows() ? MinimumWindowsAvailableBytes : MinimumLinuxAvailableBytes;
        var line = $"preflight: limit={(limit is null ? "?" : limit.Value.ToString(CultureInfo.InvariantCulture))} W " +
                   $"state={NvidiaSmi.PerformanceState(query)} turbo={turbo.State} available={Memory.Gib(available)} GB " +
                   $"lock={_lockFile} nvidia-smi={smi ?? "not found"}";
        Console.WriteLine(line);
        File.WriteAllText(Path.Combine(outDir, "preflight.txt"), line + Environment.NewLine);

        var problems = new List<string>();
        if (smi is null)
        {
            problems.Add("nvidia-smi is not on PATH: the power-limit preflight cannot be made");
        }
        else if (limit is null or < 100)
        {
            problems.Add($"the power limit is {limit?.ToString(CultureInfo.InvariantCulture) ?? "?"} W (a GPU stretch needs at least 100 W)");
        }

        if (NvidiaSmi.EventActive(query, "SW Power Cap"))
        {
            problems.Add("SW Power Cap is Active");
        }

        if (NvidiaSmi.EventActive(query, "SW Thermal Slowdown"))
        {
            problems.Add("SW Thermal Slowdown is Active");
        }

        if (NvidiaSmi.PerformanceState(query) == "P5")
        {
            problems.Add("the GPU sits in performance state P5");
        }

        if (turbo.State == "BAD")
        {
            problems.Add($"the turbo watchdog says the power cap is back: {turbo.Reasons}");
        }

        if (available >= 0 && available < minimum)
        {
            problems.Add($"only {Memory.Gib(available)} GiB are available ({minimum / 1073741824} GiB are needed)");
        }

        foreach (var problem in problems)
        {
            Console.Error.WriteLine($"REFUSED: {problem}");
        }

        return problems.Count == 0;
    }

    public void Release()
    {
        if (!_held)
        {
            return;
        }

        ServerGpuLock.TryDelete(_lockFile);
        ServerGpuLock.TryDelete(_flagFile);
        _held = false;
    }

    private static bool BuildsRunning()
    {
        return Process.GetProcesses().Any(process =>
        {
            try
            {
                return BuildProcesses.Contains(process.ProcessName, StringComparer.OrdinalIgnoreCase);
            }
            catch (InvalidOperationException)
            {
                return false;
            }
        });
    }

    private bool MemoryGatesPass()
    {
        var available = Memory.AvailableBytes();
        var minimum = OperatingSystem.IsWindows() ? MinimumWindowsAvailableBytes : MinimumLinuxAvailableBytes;
        return available < 0 || available >= minimum;
    }

    private string GateSummary()
    {
        if (File.Exists(_lockFile))
        {
            return "another stretch holds the lock";
        }

        if (BuildsRunning())
        {
            return "a build is running";
        }

        return $"available RAM {Memory.Gib(Memory.AvailableBytes())} GiB";
    }

    private static bool TryCreateFileExclusive(string path, string contents)
    {
        try
        {
            using var created = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
            using var writer = new StreamWriter(created);
            writer.Write(contents);
            return true;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }
}

/// scripts/laptop/turbo-watchdog.ps1 writes this status file once a minute when the owner registered that task.
/// ok: fresh and ok; BAD: fresh and not ok (a hard stop); stale: older than three minutes, absent or unreadable (not an answer).
internal static class TurboWatchdog
{
    public static (string State, string Reasons) Read(string file)
    {
        if (!File.Exists(file))
        {
            return ("stale", string.Empty);
        }

        try
        {
            using var document = JsonDocument.Parse(File.ReadAllText(file));
            var root = document.RootElement;
            if (!TryCheckedUtc(root, out var checkedAt) || DateTime.UtcNow - checkedAt > TimeSpan.FromMinutes(3))
            {
                return ("stale", string.Empty);
            }

            if (root.TryGetProperty("ok", out var ok) && ok.ValueKind == JsonValueKind.False)
            {
                var reasons = root.TryGetProperty("reasons", out var value) ? value.GetRawText() : string.Empty;
                return ("BAD", reasons);
            }

            return ("ok", string.Empty);
        }
        catch (JsonException)
        {
            return ("stale", string.Empty);
        }
    }

    private static bool TryCheckedUtc(JsonElement root, out DateTime checkedAt)
    {
        checkedAt = default;
        return root.TryGetProperty("checked_utc", out var stamp)
            && DateTime.TryParse(stamp.ToString(), CultureInfo.InvariantCulture,
                DateTimeStyles.AdjustToUniversal | DateTimeStyles.AssumeUniversal, out checkedAt);
    }
}