using System.Diagnostics;

namespace ModelSmoke;

internal static class Program
{
    private const string Usage = """
        model-smoke - local speech/text model checks

        usage: dotnet run --project tools/ModelSmoke -- [options]

          --manifest <path>   case list (default: manifest.json next to the tool)
          --models <dir>      model root (default: %SHARPMIND_MODELS% or ~/SharpMind/Models)
          --audio <dir>       clip root  (default: %SHARPMIND_AUDIO%  or ~/SharpMind/Samples)
          --artifacts <dir>   synthesized wav output (default: %TEMP%/sharpmind-model-smoke)
          --filter <text>     only cases whose name or kind contains text (repeatable)
          --json <path>       write per-case timings and RTF as JSON
          --bench             write JSON to <artifacts>/smoke-results.json
          --list              list cases and exit
          --verbose           print intermediate transcripts and word spans
          --help              show this text
        """;

    public static async Task<int> Main(string[] args)
    {
        var filters = new List<string>();
        string? manifestPath = null;
        string? models = null;
        string? audio = null;
        string? artifacts = null;
        string? json = null;
        bool bench = false;
        bool list = false;
        bool verbose = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg)
            {
                case "--help" or "-h":
                    Console.WriteLine(Usage);
                    return 0;
                case "--list":
                    list = true;
                    break;
                case "--bench":
                    bench = true;
                    break;
                case "--verbose":
                    verbose = true;
                    break;
                case "--manifest":
                    manifestPath = Value(args, ref i, arg);
                    break;
                case "--models":
                    models = Value(args, ref i, arg);
                    break;
                case "--audio":
                    audio = Value(args, ref i, arg);
                    break;
                case "--artifacts":
                    artifacts = Value(args, ref i, arg);
                    break;
                case "--json":
                    json = Value(args, ref i, arg);
                    break;
                case "--filter":
                    filters.Add(Value(args, ref i, arg));
                    break;
                default:
                    Console.Error.WriteLine($"unknown option: {arg}");
                    Console.Error.WriteLine(Usage);
                    return 2;
            }
        }

        string path = manifestPath ?? FindManifest();
        SmokeManifest manifest;
        try
        {
            manifest = SmokeManifest.Load(path);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"failed to read manifest {path}: {ex.Message}");
            return 2;
        }

        List<SmokeCase> cases = manifest.Cases;
        if (filters.Count > 0)
        {
            cases = cases.Where(c => filters.Any(f =>
                c.Name.Contains(f, StringComparison.OrdinalIgnoreCase) ||
                c.Kind.Contains(f, StringComparison.OrdinalIgnoreCase))).ToList();
        }

        if (cases.Count == 0)
        {
            Console.Error.WriteLine("no cases matched");
            return 2;
        }

        if (list)
        {
            Console.WriteLine($"manifest: {path}");
            foreach (SmokeCase test in cases)
                Console.WriteLine($"  {test.Kind,-13} {test.Name,-26} {test.Model}");
            return 0;
        }

        var paths = new SmokePaths(models, audio, artifacts);
        Console.WriteLine($"model-smoke  manifest={path}");
        Console.WriteLine($"  models={paths.Models}");
        Console.WriteLine($"  audio ={paths.Audio}");
        Console.WriteLine($"  out   ={paths.Artifacts}");

        var runner = new SmokeRunner(paths, verbose);
        var elapsed = Stopwatch.StartNew();
        await runner.RunAsync(cases);
        elapsed.Stop();
        runner.PrintSummary(elapsed.Elapsed);

        if (json is not null)
            runner.WriteJson(json);
        else if (bench)
            runner.WriteJson(Path.Combine(paths.Artifacts, "smoke-results.json"));

        return runner.ExitCode;
    }

    private static string Value(string[] args, ref int index, string option)
    {
        if (index + 1 >= args.Length)
            throw new ArgumentException($"{option} needs a value");
        return args[++index];
    }

    private static string FindManifest()
    {
        string local = Path.Combine(AppContext.BaseDirectory, "manifest.json");
        if (File.Exists(local)) return local;

        string? directory = AppContext.BaseDirectory;
        while (!string.IsNullOrEmpty(directory))
        {
            string candidate = Path.Combine(directory, "tools", "ModelSmoke", "manifest.json");
            if (File.Exists(candidate)) return candidate;
            directory = Path.GetDirectoryName(directory.TrimEnd(Path.DirectorySeparatorChar));
        }

        return local;
    }
}
