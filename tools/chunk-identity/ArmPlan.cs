namespace Leleka.Tools.ChunkIdentity;

/// The four arms: the shipped chunk against the baseline twice, and each chunk against itself once (the two run-to-run floors).
/// Two arms per process: a second stack in one process can fail to open, and one model load then serves both arms.
internal sealed class ArmPlan
{
    public const string BaseFirst = "R1a";
    public const string ShippedFirst = "R1b";
    public const string ShippedSecond = "R2a";
    public const string BaseSecond = "R2b";

    public ArmPlan(string shape, int baseChunk, int shippedChunk, int? grid)
    {
        Shape = shape;
        BaseChunk = baseChunk;
        ShippedChunk = shippedChunk;
        Grid = grid;
    }

    public string Shape { get; }
    public int BaseChunk { get; }
    public int ShippedChunk { get; }
    public int? Grid { get; }

    /// `mode@CAP[/BLOCK][!flag...]`: the chunk is set per ARM, so nothing is reconfigured between the runs.
    /// `!tail0` forces the LOSSY route tail skip off for this arm: a lossy mode would be read as a chunk difference.
    public string Arm(int chunk)
    {
        return $"{Shape}@{chunk}/{Grid ?? chunk}!tail0";
    }

    public string ProcessOne => $"{BaseFirst}={Arm(BaseChunk)},{ShippedFirst}={Arm(ShippedChunk)}";

    public string ProcessTwo => $"{ShippedSecond}={Arm(ShippedChunk)},{BaseSecond}={Arm(BaseChunk)}";

    /// The pair that reads the shipped chunk against the baseline, and the same pair with the order of the processes reversed.
    public IReadOnlyList<(string First, string Second, string Note)> ChunkAgainstBase()
    {
        return new[]
        {
            (BaseFirst, ShippedFirst, $"the shipped chunk against {BaseChunk}, first time"),
            (BaseSecond, ShippedSecond, $"the shipped chunk against {BaseChunk}, second time"),
        };
    }

    /// The run-to-run floors: the same chunk twice on two processes. A floor that is not identical means the machine cannot judge the chunk.
    public IReadOnlyList<(string First, string Second, string Note)> Floors()
    {
        return new[]
        {
            (BaseFirst, BaseSecond, $"{BaseChunk} against itself, the run-to-run floor"),
            (ShippedFirst, ShippedSecond, $"the shipped chunk against itself, the floor at {ShippedChunk}"),
        };
    }
}