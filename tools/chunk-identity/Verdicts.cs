using System.Text;

namespace Leleka.Tools.ChunkIdentity;

/// One pair of runs that was compared. Identical is null when the pair cannot be given a verdict (two different chunk sizes).
internal readonly record struct PairResult(string First, string Second, bool SameChunk, bool? Identical, string Message);

/// One run-to-run floor as measured by one yardstick. A floor that is not identical means the machine cannot judge the chunk
/// change, so no chunk verdict may be trusted; a floor that could not be measured at all says the same thing.
internal readonly record struct FloorReading(string Pair, string Yardstick, bool? Identical);

internal static class Verdicts
{
    public static string Render(IReadOnlyList<FloorReading> readings)
    {
        var text = new StringBuilder();
        text.AppendLine("== run-to-run floors (a floor that is not identical means this machine cannot judge the chunk change)");
        foreach (var reading in readings)
        {
            text.AppendLine($"   {reading.Pair} [{reading.Yardstick}]: {State(reading.Identical)}");
        }

        var measured = readings.Where(reading => reading.Identical is not null).ToList();
        if (measured.Count == 0)
        {
            text.AppendLine("VERDICT: NO FLOOR MEASURED (no yardstick was available; nothing may be read as a chunk difference)");
        }
        else if (measured.All(reading => reading.Identical == true))
        {
            text.AppendLine($"VERDICT: FLOORS IDENTICAL ({measured.Count} measured)");
        }
        else
        {
            text.AppendLine($"VERDICT: A FLOOR IS NOT IDENTICAL ({measured.Count - measured.Count(reading => reading.Identical == true)} of {measured.Count} differ)");
        }

        return text.ToString();
    }

    public static int ExitCode(IReadOnlyList<FloorReading> readings)
    {
        var measured = readings.Where(reading => reading.Identical is not null).ToList();
        return measured.Count > 0 && measured.All(reading => reading.Identical == true) ? 0 : 6;
    }

    private static string State(bool? identical)
    {
        return identical switch
        {
            true => "IDENTICAL",
            false => "DIFFERENT",
            null => "NOT MEASURED",
        };
    }
}