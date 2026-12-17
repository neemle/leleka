using System.Text;
using System.Text.RegularExpressions;

namespace Leleka.Tools.ChunkIdentity;

/// The per-chunk residual hashes of the prefill runs, and what they can and cannot be compared against.
///
/// With `LELEKA_TRACE_PREFILL_R=1` the engine prints one line per prefill chunk (crates/engine-qwen35-cuda/src/qwen_forward/
/// executor/original_prompt/original_prompt_executor/chunk_run/prompt_chunk_forward/forward_final.rs):
///
///   PREFILL-R first=<first row> rows=<count> fnv1a64=<the chunk> first_row=<hash of row first> last_row=<hash of row first+rows-1>
///
/// A replay process prints one `REPLAY-ARM start label=... capacity=...` line per arm, so the chunks are attributed to the run that
/// computed them; a `REPLAY-MARKS #n` line closes request n of that run.
///
/// Two runs of the SAME chunk are compared chunk for chunk, in order: their sequences must be equal line for line. That is
/// STRA-429's per-chunk identity, and it is the only comparison given a verdict here. Two runs of DIFFERENT chunk sizes share no
/// chunk, so nothing verdicts them; what they share are the chunk EDGE rows, the residual of row `first` and of row
/// `first+rows-1`, matched by (request, row): that says where two chunkings first disagree on a single row. Reading a row-level
/// disagreement as a quality result is q_pair.py and q_tail_gate.py's job, not this tool's.
internal static class PrefillR
{
    private static readonly Regex RunMarker = new(@"^REPLAY-ARM start label=(\S+) mode=(\S+) capacity=(\d+) block=(\S+)", RegexOptions.Compiled);
    private static readonly Regex ChunkLineMarker = new(@"^PREFILL-R first=(\d+) rows=(\d+) fnv1a64=([0-9a-f]+) first_row=([0-9a-f]+) last_row=([0-9a-f]+)", RegexOptions.Compiled);
    private static readonly Regex Marks = new(@"^REPLAY-MARKS #(\d+) ", RegexOptions.Compiled);
    private static readonly Regex Served = new(@"^REPLAY #(\d+) ", RegexOptions.Compiled);

    /// One run of one arm of one log.
    internal sealed class Run
    {
        public required string Label { get; init; }
        public int? Capacity { get; init; }
        public string? Block { get; init; }
        public required string Log { get; init; }
        public List<ChunkLine> Chunks { get; } = new();
    }

    /// The chunks of one log, grouped by the arm marker and numbered by the request they belong to.
    public static List<Run> RunsOf(string path)
    {
        var closesOn = PassRelabel.ReadLines(path).Any(line => line.StartsWith("REPLAY-MARKS ", StringComparison.Ordinal)) ? Marks : Served;
        var runs = new List<Run>();
        Run? current = null;
        var request = 0;
        foreach (var line in PassRelabel.ReadLines(path))
        {
            if (RunMarker.Match(line) is { Success: true } run)
            {
                current = new Run
                {
                    Label = run.Groups[1].Value,
                    Capacity = int.Parse(run.Groups[3].Value),
                    Block = run.Groups[4].Value,
                    Log = path,
                };
                runs.Add(current);
                request = 0;
                continue;
            }

            if (ChunkLineMarker.Match(line) is { Success: true } chunk)
            {
                current ??= NewUnnamedRun(path, runs);
                current.Chunks.Add(new ChunkLine(request, int.Parse(chunk.Groups[1].Value), int.Parse(chunk.Groups[2].Value),
                    chunk.Groups[3].Value, chunk.Groups[4].Value, chunk.Groups[5].Value));
                continue;
            }

            if (closesOn.Match(line) is { Success: true } mark)
            {
                request = int.Parse(mark.Groups[1].Value) + 1;
            }
        }

        return runs;
    }

    /// {(request, row): hash} for the first and the last row of every chunk of the run.
    public static Dictionary<(int Request, int Row), string> EdgeRows(Run run)
    {
        var rows = new Dictionary<(int, int), string>();
        foreach (var chunk in run.Chunks)
        {
            rows[(chunk.Request, chunk.First)] = chunk.FirstRow;
            rows[(chunk.Request, chunk.First + chunk.Rows - 1)] = chunk.LastRow;
        }

        return rows;
    }

    /// Chunk for chunk: only meaningful for two runs of the same chunk size.
    public static (bool Identical, string Message) CompareChunks(Run first, Run second)
    {
        if (first.Chunks.Count != second.Chunks.Count)
        {
            return (false, $"{first.Label} has {first.Chunks.Count} chunks, {second.Label} has {second.Chunks.Count}");
        }

        for (var index = 0; index < first.Chunks.Count; index += 1)
        {
            if (!first.Chunks[index].Equals(second.Chunks[index]))
            {
                return (false, $"chunk {index} differs: {first.Label} {first.Chunks[index]} against {second.Label} {second.Chunks[index]}");
            }
        }

        return (true, $"{first.Chunks.Count} chunks identical");
    }

    /// The chunk edge rows the two runs share: how many, how many differ, and where.
    public static (int Common, int Differing, string Where) CompareEdges(Run first, Run second, int limit = 8)
    {
        var left = EdgeRows(first);
        var right = EdgeRows(second);
        var common = left.Keys.Where(key => right.ContainsKey(key)).OrderBy(key => key.Request).ThenBy(key => key.Row).ToList();
        var differs = common.Where(key => left[key] != right[key]).ToList();
        var where = differs.Count == 0
            ? $"identical on all {common.Count} shared edge rows"
            : string.Join(", ", differs.Take(limit).Select(key => $"req {key.Request} row {key.Row}"));
        return (common.Count, differs.Count, where);
    }

    /// One pair of runs: a verdict when the chunk size is the same, an edge-row report when it is not.
    public static PairResult Compare(Run first, Run second)
    {
        if (first.Capacity is not null && first.Capacity == second.Capacity)
        {
            var (identical, message) = CompareChunks(first, second);
            return new PairResult(first.Label, second.Label, true, identical,
                $"{second.Label} against {first.Label} (chunk {first.Capacity}): {message}");
        }

        var (common, differing, where) = CompareEdges(first, second);
        return new PairResult(first.Label, second.Label, false, null,
            $"{second.Label} against {first.Label} (chunk {first.Capacity} against {second.Capacity}): {common} shared edge rows, {differing} differ; {where}");
    }

    public static string Table(IEnumerable<Run> runs)
    {
        var text = new StringBuilder();
        foreach (var run in runs)
        {
            text.AppendLine($"{run.Label}: capacity {run.Capacity} block {run.Block}, {run.Chunks.Count} chunks ({System.IO.Path.GetFileName(run.Log)})");
            foreach (var chunk in run.Chunks)
            {
                text.AppendLine($"  req {chunk.Request} first={chunk.First,-7} rows={chunk.Rows,-5} fnv1a64={chunk.Fnv} first_row={chunk.FirstRow} last_row={chunk.LastRow}");
            }
        }

        return text.ToString();
    }

    public static string Report(IReadOnlyList<PairResult> results)
    {
        var text = new StringBuilder();
        foreach (var result in results)
        {
            text.AppendLine(result.Message);
        }

        var sameChunk = results.Where(result => result.SameChunk).ToList();
        if (sameChunk.Count == 0)
        {
            text.AppendLine("VERDICT: NO COMPARISON MADE (no same-chunk pair was checked)");
        }
        else
        {
            text.AppendLine(sameChunk.All(result => result.Identical == true)
                ? $"VERDICT: IDENTICAL at every same-chunk pair ({sameChunk.Count} compared)"
                : $"VERDICT: DIFFERENT at a same-chunk pair ({sameChunk.Count} compared)");
        }

        return text.ToString();
    }

    /// A log with no arm marker is one run named after the file.
    private static Run NewUnnamedRun(string path, List<Run> runs)
    {
        var run = new Run { Label = System.IO.Path.GetFileNameWithoutExtension(path), Log = path };
        runs.Add(run);
        return run;
    }
}