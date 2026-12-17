using System.Globalization;

namespace Leleka.Tools.ChunkIdentity;

/// nvidia-smi read directly (a program and its argument list, never a shell): the power limit and the clock event reasons.
internal static class NvidiaSmi
{
    public static string? Find()
    {
        if (ProcessTools.Which("nvidia-smi") is { } onPath)
        {
            return onPath;
        }

        if (OperatingSystem.IsWindows())
        {
            var candidate = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), "nvidia-smi.exe");
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    public static string Query(string? binary)
    {
        return binary is null ? string.Empty : ProcessTools.RunCapture(binary, new[] { "-q", "-d", "PERFORMANCE,POWER" }).Output;
    }

    public static int? PowerLimitWatts(string query)
    {
        foreach (var name in new[] { "Current Power Limit", "Requested Power Limit", "Power Limit" })
        {
            foreach (var value in Values(query, name))
            {
                if (double.TryParse(value.Split(' ')[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var watts))
                {
                    return (int)Math.Round(watts);
                }
            }
        }

        return null;
    }

    public static bool EventActive(string query, string name)
    {
        return Values(query, name).Any(value => value.Equals("Active", StringComparison.OrdinalIgnoreCase));
    }

    public static string PerformanceState(string query)
    {
        return Values(query, "Performance State").FirstOrDefault() ?? string.Empty;
    }

    private static IEnumerable<string> Values(string query, string name)
    {
        foreach (var line in query.Split('\n'))
        {
            var separator = line.IndexOf(':');
            if (separator <= 0 || line[..separator].Trim() != name)
            {
                continue;
            }

            var value = line[(separator + 1)..].Trim();
            if (!value.StartsWith("N/A", StringComparison.OrdinalIgnoreCase))
            {
                yield return value;
            }
        }
    }
}