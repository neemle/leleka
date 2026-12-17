using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;

namespace Leleka.Tools.ChunkIdentity;

/// Starting a program by name and argument list. Nothing here goes through a shell.
internal static class ProcessTools
{
    /// The first executable with this name on PATH. A zero-length hit is a Windows app-execution alias, not a program.
    public static string? Which(string name)
    {
        var names = new List<string> { name };
        if (OperatingSystem.IsWindows() && !name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
        {
            names.Add(name + ".exe");
        }

        foreach (var directory in (Environment.GetEnvironmentVariable("PATH") ?? string.Empty)
                     .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            foreach (var candidate in names)
            {
                var full = Path.Combine(directory.Trim(), candidate);
                if (File.Exists(full) && new FileInfo(full).Length > 0)
                {
                    return full;
                }
            }
        }

        return null;
    }

    /// Run a program to completion and return its exit code with stdout and stderr joined.
    public static (int ExitCode, string Output) RunCapture(string file, IEnumerable<string> arguments, string? workingDirectory = null)
    {
        var start = new ProcessStartInfo(file)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        if (workingDirectory is not null)
        {
            start.WorkingDirectory = workingDirectory;
        }

        foreach (var argument in arguments)
        {
            start.ArgumentList.Add(argument);
        }

        using var process = Start(start);
        var errors = Task.Run(() => process.StandardError.ReadToEnd());
        var output = process.StandardOutput.ReadToEnd();
        var errorText = errors.GetAwaiter().GetResult();
        process.WaitForExit();
        return (process.ExitCode, output + errorText);
    }

    public static Process Start(ProcessStartInfo start)
    {
        return Process.Start(start) ?? throw new UsageException($"cannot start {start.FileName}");
    }
}

/// Available physical memory, the same question on both platforms. -1 when the platform cannot answer it.
internal static class Memory
{
    public static long AvailableBytes()
    {
        if (OperatingSystem.IsWindows())
        {
            return WindowsAvailableBytes();
        }

        var meminfo = Path.Combine("/proc", "meminfo");
        if (!File.Exists(meminfo))
        {
            return -1;
        }

        foreach (var line in File.ReadAllLines(meminfo))
        {
            var fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (fields.Length >= 2 && fields[0] == "MemAvailable:" && long.TryParse(fields[1], out var kib))
            {
                return kib * 1024;
            }
        }

        return -1;
    }

    public static string Gib(long bytes)
    {
        return bytes < 0 ? "?" : (bytes / 1073741824).ToString(CultureInfo.InvariantCulture);
    }

    private static long WindowsAvailableBytes()
    {
        var status = new MemoryStatusEx();
        status.dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>();
        return GlobalMemoryStatusEx(ref status) ? unchecked((long)status.ullAvailPhys) : -1;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);
}