using System.Globalization;

namespace Leleka.Tools.ChunkIdentity;

/// The timestamps the run records carry: UTC ISO-8601, the same shape the other GPU jobs write.
internal static class Stamp
{
    public static string Iso()
    {
        return DateTime.UtcNow.ToString("yyyy-MM-dd'T'HH:mm:ss'Z'", CultureInfo.InvariantCulture);
    }
}