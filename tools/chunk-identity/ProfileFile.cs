using System.Text.Json;

namespace Leleka.Tools.ChunkIdentity;

/// One serve profile (deploy/rust-runtime/profiles/*.json): the shipped chunk, the prefix cache, the GPU budget and the engine_env.
internal sealed class ProfileFile
{
    /// The keys of the LOSSY route tail skip. They change what the model computes for a reason that has nothing to do with the chunk
    /// under study, so they are never applied; every one dropped is reported, so the reader of the run log sees what was not applied.
    private static readonly string[] Lossy = { "LELEKA_ROUTE_TAIL_SKIP", "LELEKA_ROUTE_TAIL_SKIP_MAX_CACHED" };

    private ProfileFile(string path, JsonElement root)
    {
        Path = path;
        Name = Text(root, "name") ?? System.IO.Path.GetFileNameWithoutExtension(path);
        PrefillCapacity = Parse.OptionalInteger(Text(root, "prefill_capacity"));
        PrefixCacheMib = Text(root.TryGetProperty("memory", out var memory) ? memory : root, "prefix_cache_mib");
        GpuBudgetBytes = Parse.OptionalLong(Text(root, "gpu_budget_bytes"));
        ExpertProfile = Text(root, "expert_profile");
        EngineEnv = root.TryGetProperty("engine_env", out var engineEnv) && engineEnv.ValueKind == JsonValueKind.Object
            ? engineEnv.EnumerateObject().Select(member => new KeyValuePair<string, string>(member.Name, Value(member.Value))).ToList()
            : new List<KeyValuePair<string, string>>();
    }

    public string Path { get; }
    public string Name { get; }
    public int? PrefillCapacity { get; }
    public string? PrefixCacheMib { get; }
    public long? GpuBudgetBytes { get; }
    public string? ExpertProfile { get; }
    public IReadOnlyList<KeyValuePair<string, string>> EngineEnv { get; }

    public static ProfileFile Load(string path)
    {
        if (!File.Exists(path))
        {
            throw new UsageException($"no profile: {path}");
        }

        using var document = JsonDocument.Parse(File.ReadAllText(path));
        return new ProfileFile(path, document.RootElement);
    }

    public IReadOnlyList<KeyValuePair<string, string>> EngineEnvApplied()
    {
        return EngineEnv.Where(pair => !Lossy.Contains(pair.Key)).ToList();
    }

    public IReadOnlyList<KeyValuePair<string, string>> EngineEnvLeftOff()
    {
        return EngineEnv.Where(pair => Lossy.Contains(pair.Key)).ToList();
    }

    private static string Value(JsonElement element)
    {
        return element.ValueKind == JsonValueKind.String ? element.GetString() ?? "" : element.GetRawText();
    }

    private static string? Text(JsonElement parent, string name)
    {
        if (!parent.TryGetProperty(name, out var value))
        {
            return null;
        }

        return value.ValueKind switch
        {
            JsonValueKind.String => value.GetString(),
            JsonValueKind.Null => null,
            JsonValueKind.Object or JsonValueKind.Array => null,
            _ => value.GetRawText(),
        };
    }
}