using System.Globalization;

namespace Leleka.Tools.ChunkIdentity;

/// Numbers read out of text that is not always a number (a profile field, an environment default).
internal static class Parse
{
    public static int? OptionalInteger(string? text)
    {
        return int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed) ? parsed : null;
    }

    public static long? OptionalLong(string? text)
    {
        return long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out var parsed) ? parsed : null;
    }
}