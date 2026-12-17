using System.Text;
using System.Text.RegularExpressions;

namespace Leleka.Tools.ChunkIdentity;

/// Put the arms of a replay process back where q_pair.py and q_tail_gate.py expect to find them.
///
/// A replay process serves several arms and marks every request with the ARM INDEX as the pass (`DBG corpus N pass=<arm index>`).
/// Those numbers are local to the process: q_pair.py cannot pair arm 1 of one process with arm 1 of another, and q_tail_gate.py
/// cannot see the four runs of two processes as four passes. STRA-267 renumbered the passes by hand and recorded it as a
/// deviation; this is that relabelling, written down. Only the `DBG corpus ... pass=` lines are rewritten, every other line is
/// copied verbatim, and the files are written with LF on every platform.
internal static class PassRelabel
{
    private static readonly Regex ArmMarker = new(@"^REPLAY-ARM start label=(\S+)", RegexOptions.Compiled);
    private static readonly Regex PassMarker = new(@"^(DBG corpus \d+(?: output)? pass=)(\d+)(.*)$", RegexOptions.Compiled);

    public static List<string> ReadLines(string path)
    {
        using var reader = new StreamReader(path, Encoding.UTF8);
        var lines = new List<string>();
        while (reader.ReadLine() is { } line)
        {
            lines.Add(line);
        }

        return lines;
    }

    public static void WriteLines(string path, IEnumerable<string> lines)
    {
        using var writer = new StreamWriter(new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None), new UTF8Encoding(false)) { NewLine = "\n" };
        foreach (var line in lines)
        {
            writer.WriteLine(line);
        }
    }

    /// The distinct pass numbers of these lines, ascending.
    public static List<int> PassValues(IEnumerable<string> lines)
    {
        return lines.Select(line => PassMarker.Match(line))
            .Where(match => match.Success)
            .Select(match => int.Parse(match.Groups[2].Value))
            .Distinct()
            .OrderBy(value => value)
            .ToList();
    }

    /// The same lines with each pass number replaced by mapping[old].
    public static List<string> Rewrite(IEnumerable<string> lines, IReadOnlyDictionary<int, int> mapping)
    {
        var rewritten = new List<string>();
        foreach (var line in lines)
        {
            var match = PassMarker.Match(line);
            rewritten.Add(match.Success ? $"{match.Groups[1].Value}{mapping[int.Parse(match.Groups[2].Value)]}{match.Groups[3].Value}" : line);
        }

        return rewritten;
    }

    /// Every log appended once, its passes renumbered to one global sequence. Returns the mapping applied per log.
    public static List<(string Path, Dictionary<int, int> Mapping)> Merge(IEnumerable<string> paths, string outPath)
    {
        var lines = new List<string>();
        var plan = new List<(string, Dictionary<int, int>)>();
        var nextPass = 0;
        foreach (var path in paths)
        {
            var source = ReadLines(path);
            var values = PassValues(source);
            var mapping = new Dictionary<int, int>();
            for (var index = 0; index < values.Count; index += 1)
            {
                mapping[values[index]] = nextPass + index;
            }

            nextPass += values.Count;
            lines.AddRange(Rewrite(source, mapping));
            plan.Add((path, mapping));
        }

        WriteLines(outPath, lines);
        return plan;
    }

    /// One file per arm, each with its corpus markers at pass 0, which is the shape q_pair.py pairs directly.
    public static List<string> Split(IEnumerable<string> paths, string outDir)
    {
        Directory.CreateDirectory(outDir);
        var written = new Dictionary<string, string>();
        var names = new List<string>();
        foreach (var path in paths)
        {
            foreach (var (label, armLines) in ArmsOf(ReadLines(path)))
            {
                if (written.TryGetValue(label, out var previous))
                {
                    throw new UsageException($"arm label {label} in {previous} and {path}: name the arms uniquely");
                }

                var target = Path.Combine(outDir, label + ".full");
                WriteLines(target, Rewrite(armLines, PassValues(armLines).ToDictionary(value => value, _ => 0)));
                written[label] = path;
                names.Add(target);
            }
        }

        return names;
    }

    /// Split at the REPLAY-ARM markers; one arm when the log prints none, named after the file.
    public static List<(string Label, List<string> Lines)> ArmsOf(IEnumerable<string> lines)
    {
        var arms = new List<(string, List<string>)>();
        var current = new List<string>();
        string? label = null;
        foreach (var line in lines)
        {
            var match = ArmMarker.Match(line);
            if (match.Success)
            {
                if (current.Count > 0)
                {
                    arms.Add((label ?? $"arm{arms.Count}", current));
                }

                label = match.Groups[1].Value;
                current = new List<string>();
            }

            current.Add(line);
        }

        if (current.Count > 0)
        {
            arms.Add((label ?? "arm0", current));
        }

        return arms;
    }
}