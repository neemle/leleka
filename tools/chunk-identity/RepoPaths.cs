namespace Leleka.Tools.ChunkIdentity;

/// Where the repository is and where its shared .git directory is (a linked worktree keeps its own gitdir under it).
internal static class RepoPaths
{
    public static string Find()
    {
        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            if (WalkUp(start) is { } found)
            {
                return found;
            }
        }

        return Directory.GetCurrentDirectory();
    }

    /// The .git directory every worktree shares: the laptop lock and the turbo status live there, as in scripts/laptop/lap_lib.sh.
    public static string GitCommonDir(string repoRoot)
    {
        var dotGit = Path.Combine(repoRoot, ".git");
        if (Directory.Exists(dotGit))
        {
            return dotGit;
        }

        if (File.Exists(dotGit))
        {
            foreach (var line in File.ReadAllLines(dotGit))
            {
                if (!line.StartsWith("gitdir:", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                var gitDir = Path.GetFullPath(line["gitdir:".Length..].Trim(), repoRoot);
                for (var directory = new DirectoryInfo(gitDir); directory is not null; directory = directory.Parent)
                {
                    if (directory.Name == ".git")
                    {
                        return directory.FullName;
                    }
                }

                return gitDir;
            }
        }

        return dotGit;
    }

    private static string? WalkUp(string start)
    {
        for (var directory = new DirectoryInfo(start); directory is not null; directory = directory.Parent)
        {
            var candidate = directory.FullName;
            if (File.Exists(Path.Combine(candidate, "Cargo.toml")) && Directory.Exists(Path.Combine(candidate, "crates")))
            {
                return candidate;
            }
        }

        return null;
    }
}