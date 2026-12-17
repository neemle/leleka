namespace Leleka.Tools.ChunkIdentity;

/// STRA-435: is the shipped prefill chunk bit-identical to 2048? One tool, one procedure, Windows and Linux.
internal static class Program
{
    private static int Main(string[] arguments)
    {
        if (arguments.Any(argument => argument is "-h" or "--help"))
        {
            Console.Write(Usage.Text);
            return 0;
        }

        Options options;
        try
        {
            options = Options.Parse(arguments);
        }
        catch (UsageException error)
        {
            Console.Error.WriteLine($"chunk-identity: {error.Message}");
            Console.Error.Write(Usage.Text);
            return 2;
        }

        if (options.SelfTest)
        {
            return SelfTest.Run();
        }

        try
        {
            return new Runner(options).Run();
        }
        catch (UsageException error)
        {
            Console.Error.WriteLine($"chunk-identity: {error.Message}");
            return 3;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"chunk-identity: {error.Message}");
            return 3;
        }
    }
}