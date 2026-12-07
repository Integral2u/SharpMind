using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace SharpMind.Server.Calibration;

/// <summary>
/// Measures the real server process on this host. Each candidate is started as
/// a child process with the same executable, the same model and the candidate
/// arguments, then probed over loopback. That is deliberate: cache, concurrency
/// and queue settings are bound at server startup, and the point of calibration
/// is to measure the instance that will actually serve traffic, not the
/// operator's laptop or the director.
/// </summary>
public sealed class CalibrationRunner
{
    private static readonly string[] CacheCandidates =
    [
        "standard",
        "paged",
        "quantized-q8_0",
        "int8",
    ];

    private static readonly string[] QualityPrompts =
    [
        "Explain in one sentence why the sky is blue.",
        "List three uses for a paperclip.",
    ];

    private const string ToolPrompt = "What is the weather in Auckland? Use the get_weather tool.";
    private const string ThroughputPrompt = "Write one short sentence about the ocean.";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = true,
    };

    private readonly HttpClient _http = new()
    {
        Timeout = TimeSpan.FromMinutes(10),
    };

    public async Task<int> RunAsync(CalibrationRequest request, CancellationToken ct)
    {
        if (!File.Exists(request.ModelPath))
        {
            Console.Error.WriteLine($"[calibrate] model not found: {request.ModelPath}");
            return 1;
        }

        Console.WriteLine($"[calibrate] host={Environment.MachineName} arch={RuntimeInformation.ProcessArchitecture} " +
                          $"cpus={Environment.ProcessorCount} memory={FormatBytes(GetTotalMemory())}");
        Console.WriteLine($"[calibrate] model={request.ModelId} path={request.ModelPath}");

        string modelSha = await ComputeSha256Async(request.ModelPath, ct);
        string engineVersion = GetEngineVersion();
        string architecture = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
        string cpuClass = GetCpuClass();
        long memory = GetTotalMemory();
        string profileKey = BuildProfileKey(request, architecture, cpuClass, memory, modelSha, engineVersion);

        Console.WriteLine($"[calibrate] key={profileKey}");

        var runs = new List<CandidateRun>();
        IReadOnlyList<string>? baseline = null;
        int port = request.BasePort;

        foreach (string cache in CacheCandidates)
        {
            ct.ThrowIfCancellationRequested();
            port = NextFreePort(port);
            var run = await RunCacheCandidateAsync(request, cache, port, baseline, ct);
            runs.Add(run);
            if (string.Equals(cache, "standard", StringComparison.OrdinalIgnoreCase) && run.Sample.Loaded)
                baseline = run.Outputs;
            PrintSample(run.Sample);
        }

        var (chosen, selectionReason) = Choose(runs);
        Console.WriteLine($"[calibrate] selected cache={chosen.Candidate.KvCache} reason={selectionReason}");

        var concurrencySamples = new List<CalibrationSample>();
        foreach (int concurrency in new[] { 1, 2, 4, 8 })
        {
            ct.ThrowIfCancellationRequested();
            port = NextFreePort(port);
            var sample = await RunConcurrencyCandidateAsync(
                request, chosen.Candidate.KvCache, concurrency, port,
                chosen.Sample.ToolCallPass, chosen.Sample.QualityPass, ct);
            concurrencySamples.Add(sample);
            PrintSample(sample);
        }

        var best = ChooseConcurrency(concurrencySamples, memory, request);
        var final = best ?? chosen.Sample;

        var profile = new CalibrationProfile(
            ProfileKey: profileKey,
            Provider: request.Provider,
            InstanceType: request.InstanceType,
            Gpu: request.Gpu,
            Architecture: architecture,
            CpuClass: cpuClass,
            ProcessorCount: Environment.ProcessorCount,
            MemoryBytes: memory,
            ModelId: request.ModelId,
            ModelSha256: modelSha,
            EngineVersion: engineVersion,
            Generator: chosen.Candidate.Generator,
            KvCache: chosen.Candidate.KvCache,
            MaxConcurrent: final.MaxConcurrent,
            MaxQueued: final.MaxQueued,
            ChatBatching: final.ChatBatching,
            PrefixCacheMb: 0,
            MaxCacheLen: null,
            MeasuredTokensPerSecond: final.TokensPerSecond,
            MedianLatencyMs: final.MedianLatencyMs,
            P95LatencyMs: final.P95LatencyMs,
            RssBytes: final.RssBytes,
            ToolCallPass: chosen.Sample.ToolCallPass,
            QualityPass: chosen.Sample.QualityPass,
            SelectionReason: selectionReason,
            CalibratedAt: DateTimeOffset.UtcNow,
            Measurements: runs.Select(r => r.Sample).Concat(concurrencySamples).ToList());

        string json = JsonSerializer.Serialize(profile, JsonOptions);
        string outputPath = string.IsNullOrWhiteSpace(request.OutputPath)
            ? Path.Combine(Directory.GetCurrentDirectory(), "calibration-profile.json")
            : request.OutputPath;
        await File.WriteAllTextAsync(outputPath, json, ct);
        Console.WriteLine($"[calibrate] wrote {outputPath}");

        if (!string.IsNullOrWhiteSpace(request.ReportUrl))
        {
            bool reported = await ReportAsync(request, json, ct);
            if (!reported)
                return 2;
        }

        Console.WriteLine($"[calibrate] done cache={profile.KvCache} concurrency={profile.MaxConcurrent} " +
                          $"tps={profile.MeasuredTokensPerSecond:F2} tool={profile.ToolCallPass} quality={profile.QualityPass}");
        return 0;
    }

    private async Task<CandidateRun> RunCacheCandidateAsync(
        CalibrationRequest request,
        string cache,
        int port,
        IReadOnlyList<string>? baseline,
        CancellationToken ct)
    {
        var candidate = new CalibrationCandidate("standard", cache, 2, 4, false);
        string baseUrl = $"http://127.0.0.1:{port}";
        var log = new StringBuilder();
        Process? process = null;
        var watch = Stopwatch.StartNew();

        try
        {
            process = StartChild(request, candidate, port, log);
            var health = await WaitForHealthAsync(baseUrl, HealthName(cache), process, request.LoadTimeoutSeconds, ct);
            watch.Stop();
            if (health is null)
                return Failed(candidate, $"server did not become healthy: {Tail(log)}");

            double coldStart = watch.Elapsed.TotalSeconds;
            await ChatAsync(baseUrl, request.ModelId, "Hello", 8, null, ct);

            var quality = await ChatAsync(baseUrl, request.ModelId, QualityPrompts[0], request.MaxTokens, null, ct);

            // A single 48-token sample is noisy enough to flip Paged and Standard
            // between runs. Take the median of three throughput runs.
            var throughputRuns = new List<ChatResult>();
            for (int i = 0; i < 3; i++)
                throughputRuns.Add(await ChatAsync(baseUrl, request.ModelId, ThroughputPrompt, request.MaxTokens, null, ct));

            var tool = await ChatAsync(baseUrl, request.ModelId, ToolPrompt, 64, BuildToolSchema(), ct);

            long rss = GetRss(process);
            var outputs = new[] { Normalize(quality.Content) };
            bool qualityPass = string.Equals(cache, "standard", StringComparison.OrdinalIgnoreCase)
                || (baseline is { Count: > 0 } && outputs.SequenceEqual(baseline, StringComparer.Ordinal));
            bool toolPass = string.Equals(tool.ToolName, "get_weather", StringComparison.Ordinal)
                && (tool.ToolArguments?.Contains("Auckland", StringComparison.OrdinalIgnoreCase) ?? false);

            double[] throughputValues = throughputRuns.Select(TokensPerSecond).OrderBy(value => value).ToArray();
            double[] latencies = throughputRuns.Select(r => r.ElapsedMs).Append(quality.ElapsedMs).OrderBy(value => value).ToArray();
            var sample = new CalibrationSample(
                candidate.Generator,
                candidate.KvCache,
                candidate.MaxConcurrent,
                candidate.MaxQueued,
                candidate.ChatBatching,
                Loaded: true,
                Error: null,
                ColdStartSeconds: coldStart,
                CompletionTokens: throughputRuns[^1].CompletionTokens,
                TokensPerSecond: Percentile(throughputValues, 0.50),
                MedianLatencyMs: Percentile(latencies, 0.50),
                P95LatencyMs: Percentile(latencies, 0.95),
                RssBytes: rss,
                ToolCallPass: toolPass,
                QualityPass: qualityPass,
                SuccessCount: 3,
                RejectedCount: 0,
                SampleText: Truncate(quality.Content, 400));

            return new CandidateRun(candidate, sample, outputs);
        }
        catch (Exception ex)
        {
            return Failed(candidate, $"{ex.GetType().Name}: {ex.Message} {Tail(log)}");
        }
        finally
        {
            Kill(process);
        }
    }

    private async Task<CalibrationSample> RunConcurrencyCandidateAsync(
        CalibrationRequest request,
        string cache,
        int concurrency,
        int port,
        bool toolPass,
        bool qualityPass,
        CancellationToken ct)
    {
        var candidate = new CalibrationCandidate(
            "standard", cache, concurrency, Math.Max(4, concurrency * 2), false);
        string baseUrl = $"http://127.0.0.1:{port}";
        var log = new StringBuilder();
        Process? process = null;
        var watch = Stopwatch.StartNew();

        try
        {
            process = StartChild(request, candidate, port, log);
            var health = await WaitForHealthAsync(baseUrl, HealthName(cache), process, request.LoadTimeoutSeconds, ct);
            watch.Stop();
            if (health is null)
                return Failed(candidate, $"server did not become healthy: {Tail(log)}").Sample;

            await ChatAsync(baseUrl, request.ModelId, "Hello", 8, null, ct);

            var wall = Stopwatch.StartNew();
            var tasks = Enumerable.Range(0, concurrency)
                .Select(_ => ChatAsync(baseUrl, request.ModelId, ThroughputPrompt, 32, null, ct))
                .ToArray();
            var results = await Task.WhenAll(tasks);
            wall.Stop();

            int success = results.Count(r => r.StatusCode == 200);
            int rejected = results.Count(r => r.StatusCode == 429);
            var latencies = results
                .Where(r => r.StatusCode == 200)
                .Select(r => r.ElapsedMs)
                .OrderBy(value => value)
                .ToArray();
            int tokens = results.Where(r => r.StatusCode == 200).Sum(r => r.CompletionTokens);
            long rss = GetRss(process);

            return new CalibrationSample(
                candidate.Generator,
                candidate.KvCache,
                candidate.MaxConcurrent,
                candidate.MaxQueued,
                candidate.ChatBatching,
                Loaded: true,
                Error: null,
                ColdStartSeconds: watch.Elapsed.TotalSeconds,
                CompletionTokens: tokens,
                TokensPerSecond: tokens / Math.Max(wall.Elapsed.TotalSeconds, 0.001),
                MedianLatencyMs: Percentile(latencies, 0.50),
                P95LatencyMs: Percentile(latencies, 0.95),
                RssBytes: rss,
                ToolCallPass: toolPass,
                QualityPass: qualityPass,
                SuccessCount: success,
                RejectedCount: rejected,
                SampleText: Truncate(results.FirstOrDefault(r => r.StatusCode == 200)?.Content, 200));
        }
        catch (Exception ex)
        {
            return Failed(candidate, $"{ex.GetType().Name}: {ex.Message} {Tail(log)}").Sample;
        }
        finally
        {
            Kill(process);
        }
    }

    private static (CandidateRun Chosen, string Reason) Choose(IReadOnlyList<CandidateRun> runs)
    {
        var eligible = runs
            .Where(r => r.Sample.Loaded && r.Sample.ToolCallPass && (!NeedsQualityGuard(r.Candidate.KvCache) || r.Sample.QualityPass))
            .OrderByDescending(r => r.Sample.TokensPerSecond)
            .ToList();
        if (eligible.Count > 0)
            return (FastestWithinNoise(eligible), "fastest within 5% (lower RSS preferred) with a passing tool call and quality guard");

        var loaded = runs
            .Where(r => r.Sample.Loaded)
            .OrderByDescending(r => r.Sample.TokensPerSecond)
            .ToList();
        if (loaded.Count == 0)
        {
            var fallback = runs[0];
            return (fallback, "no candidate loaded; conservative fallback");
        }

        var safe = loaded
            .Where(r => !NeedsQualityGuard(r.Candidate.KvCache) || r.Sample.QualityPass)
            .ToList();
        if (safe.Count > 0)
            return (FastestWithinNoise(safe), "no candidate passed the tool probe; fastest quality-safe candidate within 5% (lower RSS preferred)");

        return (FastestWithinNoise(loaded), "no candidate passed the tool probe or quality guard; fastest loaded candidate within 5% (lower RSS preferred)");
    }

    private static CalibrationSample? ChooseConcurrency(
        IReadOnlyList<CalibrationSample> samples,
        long memory,
        CalibrationRequest request)
    {
        var loaded = samples.Where(s => s.Loaded).ToList();
        if (loaded.Count == 0)
            return null;

        var noRejections = loaded.Where(s => s.RejectedCount == 0).ToList();
        if (noRejections.Count == 0)
            return loaded.OrderByDescending(s => s.TokensPerSecond).First();

        long memoryLimit = request.MemoryHeadroom <= 0
            ? long.MaxValue
            : (long)(memory * request.MemoryHeadroom);
        // More concurrency on a CPU-bound host mostly buys latency, not throughput.
        // Stop at the knee: p95 may not exceed twice the single-request latency.
        var byConcurrency = noRejections.OrderBy(s => s.MaxConcurrent).ToList();
        double baselineP95 = byConcurrency[0].P95LatencyMs;
        double latencyLimit = baselineP95 > 0
            ? Math.Min(request.P95BudgetMs, baselineP95 * 2.0)
            : request.P95BudgetMs;

        var withinKnee = byConcurrency
            .Where(s => s.P95LatencyMs <= latencyLimit && s.RssBytes <= memoryLimit)
            .ToList();
        if (withinKnee.Count > 0)
        {
            double fastest = withinKnee.Max(s => s.TokensPerSecond);
            // Inside the noise band, take the extra capacity (higher concurrency)
            // rather than the marginally faster single slot.
            return withinKnee
                .Where(s => s.TokensPerSecond >= fastest * 0.95)
                .OrderByDescending(s => s.MaxConcurrent)
                .ThenByDescending(s => s.TokensPerSecond)
                .First();
        }

        return byConcurrency
            .Where(s => s.P95LatencyMs <= request.P95BudgetMs && s.RssBytes <= memoryLimit)
            .OrderByDescending(s => s.TokensPerSecond)
            .FirstOrDefault()
            ?? noRejections.OrderByDescending(s => s.TokensPerSecond).First();
    }

    private static CandidateRun FastestWithinNoise(IReadOnlyList<CandidateRun> candidates)
    {
        double fastest = candidates.Max(r => r.Sample.TokensPerSecond);
        return candidates
            .Where(r => r.Sample.TokensPerSecond >= fastest * 0.95)
            .OrderBy(r => r.Sample.RssBytes)
            .ThenByDescending(r => r.Sample.TokensPerSecond)
            .First();
    }

    private static bool NeedsQualityGuard(string cache) =>
        cache is "quantized-q8_0" or "int8";

    private static Process StartChild(
        CalibrationRequest request,
        CalibrationCandidate candidate,
        int port,
        StringBuilder log)
    {
        string exe = Environment.ProcessPath
            ?? throw new InvalidOperationException("Cannot determine the server executable path.");

        var startInfo = new ProcessStartInfo
        {
            FileName = exe,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };

        if (string.Equals(Path.GetFileNameWithoutExtension(exe), "dotnet", StringComparison.OrdinalIgnoreCase))
        {
            string entry = Environment.GetCommandLineArgs()[0];
            if (!string.IsNullOrWhiteSpace(entry))
                startInfo.ArgumentList.Add(entry);
        }

        Add(startInfo, "--service");
        Add(startInfo, "--host", "127.0.0.1");
        Add(startInfo, "--port", port.ToString(CultureInfo.InvariantCulture));
        Add(startInfo, "--models", request.ModelsDir);
        Add(startInfo, "--model", request.ModelId);
        Add(startInfo, "--max-concurrent", candidate.MaxConcurrent.ToString(CultureInfo.InvariantCulture));
        Add(startInfo, "--max-queued", candidate.MaxQueued.ToString(CultureInfo.InvariantCulture));
        Add(startInfo, "--kv-cache", candidate.KvCache);
        if (!candidate.ChatBatching)
            Add(startInfo, "--no-chat-batching");

        var process = new Process { StartInfo = startInfo, EnableRaisingEvents = true };
        DataReceivedEventHandler drain = (_, e) =>
        {
            if (e.Data is null) return;
            lock (log)
            {
                if (log.Length < 200_000)
                    log.AppendLine(e.Data);
            }
        };
        process.OutputDataReceived += drain;
        process.ErrorDataReceived += drain;
        process.Start();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        return process;
    }

    private static void Add(ProcessStartInfo startInfo, string name, string? value = null)
    {
        startInfo.ArgumentList.Add(name);
        if (value is not null)
            startInfo.ArgumentList.Add(value);
    }

    private async Task<HealthSnapshot?> WaitForHealthAsync(
        string baseUrl,
        string expectedCache,
        Process process,
        int timeoutSeconds,
        CancellationToken ct)
    {
        var deadline = DateTime.UtcNow.AddSeconds(timeoutSeconds);
        while (DateTime.UtcNow < deadline)
        {
            ct.ThrowIfCancellationRequested();
            if (process.HasExited)
                return null;

            try
            {
                using var response = await _http.GetAsync(baseUrl + "/v1/health", ct);
                if (response.IsSuccessStatusCode)
                {
                    string text = await response.Content.ReadAsStringAsync(ct);
                    using var document = JsonDocument.Parse(text);
                    var root = document.RootElement;
                    string? cache = root.TryGetProperty("kvCache", out var cacheElement)
                        ? cacheElement.GetString()
                        : null;
                    if (string.Equals(cache, expectedCache, StringComparison.OrdinalIgnoreCase))
                    {
                        int maxGenerating = root.TryGetProperty("maxGenerating", out var generating)
                            ? generating.GetInt32()
                            : 0;
                        int maxQueued = root.TryGetProperty("maxQueued", out var queued)
                            ? queued.GetInt32()
                            : 0;
                        return new HealthSnapshot(cache, maxGenerating, maxQueued);
                    }
                }
            }
            catch (HttpRequestException)
            {
            }
            catch (TaskCanceledException) when (!ct.IsCancellationRequested)
            {
            }

            await Task.Delay(500, ct);
        }

        return null;
    }

    private async Task<ChatResult> ChatAsync(
        string baseUrl,
        string model,
        string prompt,
        int maxTokens,
        object? tools,
        CancellationToken ct)
    {
        var payload = new Dictionary<string, object?>
        {
            ["model"] = model,
            ["messages"] = new[]
            {
                new Dictionary<string, object?>
                {
                    ["role"] = "user",
                    ["content"] = prompt,
                },
            },
            ["max_tokens"] = maxTokens,
            ["temperature"] = 0,
            ["stream"] = false,
        };
        if (tools is not null)
        {
            payload["tools"] = tools;
            payload["tool_choice"] = "auto";
        }

        var watch = Stopwatch.StartNew();
        try
        {
            using var content = new StringContent(
                JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");
            using var response = await _http.PostAsync(baseUrl + "/v1/chat/completions", content, ct);
            string body = await response.Content.ReadAsStringAsync(ct);
            watch.Stop();

            string? text = null;
            string? toolName = null;
            string? toolArguments = null;
            int completionTokens = 0;

            try
            {
                using var document = JsonDocument.Parse(body);
                var root = document.RootElement;
                if (root.TryGetProperty("usage", out var usage)
                    && usage.TryGetProperty("completion_tokens", out var completion))
                {
                    completionTokens = completion.GetInt32();
                }

                if (root.TryGetProperty("choices", out var choices)
                    && choices.ValueKind == JsonValueKind.Array
                    && choices.GetArrayLength() > 0)
                {
                    var message = choices[0].GetProperty("message");
                    if (message.TryGetProperty("content", out var contentElement)
                        && contentElement.ValueKind == JsonValueKind.String)
                    {
                        text = contentElement.GetString();
                    }

                    if (message.TryGetProperty("tool_calls", out var calls)
                        && calls.ValueKind == JsonValueKind.Array
                        && calls.GetArrayLength() > 0)
                    {
                        var function = calls[0].GetProperty("function");
                        toolName = function.TryGetProperty("name", out var name)
                            ? name.GetString()
                            : null;
                        toolArguments = function.TryGetProperty("arguments", out var arguments)
                            ? arguments.GetString()
                            : null;
                    }
                }
            }
            catch (JsonException)
            {
            }

            return new ChatResult(
                (int)response.StatusCode, text, completionTokens, toolName, toolArguments,
                watch.Elapsed.TotalMilliseconds, null);
        }
        catch (Exception ex)
        {
            watch.Stop();
            return new ChatResult(0, null, 0, null, null, watch.Elapsed.TotalMilliseconds, ex.Message);
        }
    }

    private async Task<bool> ReportAsync(
        CalibrationRequest request,
        string json,
        CancellationToken ct)
    {
        try
        {
            using var message = new HttpRequestMessage(HttpMethod.Post, request.ReportUrl)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json"),
            };
            if (!string.IsNullOrWhiteSpace(request.ReportToken))
                message.Headers.Authorization = new AuthenticationHeaderValue("Bearer", request.ReportToken);

            using var response = await _http.SendAsync(message, ct);
            string body = await response.Content.ReadAsStringAsync(ct);
            if (!response.IsSuccessStatusCode)
            {
                Console.Error.WriteLine(
                    $"[calibrate] report failed status={(int)response.StatusCode} body={Truncate(body, 300)}");
                return false;
            }

            Console.WriteLine($"[calibrate] reported to {request.ReportUrl}");
            return true;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[calibrate] report failed: {ex.GetType().Name}: {ex.Message}");
            return false;
        }
    }

    private static CandidateRun Failed(CalibrationCandidate candidate, string error) =>
        new(
            candidate,
            new CalibrationSample(
                candidate.Generator,
                candidate.KvCache,
                candidate.MaxConcurrent,
                candidate.MaxQueued,
                candidate.ChatBatching,
                Loaded: false,
                Error: error,
                ColdStartSeconds: null,
                CompletionTokens: 0,
                TokensPerSecond: 0,
                MedianLatencyMs: 0,
                P95LatencyMs: 0,
                RssBytes: 0,
                ToolCallPass: false,
                QualityPass: false,
                SuccessCount: 0,
                RejectedCount: 0,
                SampleText: ""),
            []);

    private static object BuildToolSchema() => new object[]
    {
        new Dictionary<string, object?>
        {
            ["type"] = "function",
            ["function"] = new Dictionary<string, object?>
            {
                ["name"] = "get_weather",
                ["description"] = "Get the current weather for a city",
                ["parameters"] = new Dictionary<string, object?>
                {
                    ["type"] = "object",
                    ["properties"] = new Dictionary<string, object?>
                    {
                        ["city"] = new Dictionary<string, object?> { ["type"] = "string" },
                    },
                    ["required"] = new[] { "city" },
                },
            },
        },
    };

    private static void PrintSample(CalibrationSample sample)
    {
        if (!sample.Loaded)
        {
            Console.WriteLine(
                $"[calibrate] cache={sample.KvCache} concurrency={sample.MaxConcurrent} loaded=false error={sample.Error}");
            return;
        }

        Console.WriteLine(
            $"[calibrate] cache={sample.KvCache} concurrency={sample.MaxConcurrent} " +
            $"cold={sample.ColdStartSeconds:F1}s tps={sample.TokensPerSecond:F2} " +
            $"p50={sample.MedianLatencyMs:F0}ms p95={sample.P95LatencyMs:F0}ms " +
            $"rss={FormatBytes(sample.RssBytes)} ok={sample.SuccessCount} 429={sample.RejectedCount} " +
            $"tool={sample.ToolCallPass} quality={sample.QualityPass}");
    }

    private static double TokensPerSecond(ChatResult result) =>
        result.CompletionTokens / Math.Max(result.ElapsedMs, 1.0) * 1000.0;

    private static double Percentile(double[] sorted, double percentile)
    {
        if (sorted.Length == 0) return 0;
        int index = (int)Math.Ceiling(percentile * sorted.Length) - 1;
        return sorted[Math.Clamp(index, 0, sorted.Length - 1)];
    }

    private static string Normalize(string? text) =>
        Regex.Replace(text ?? "", "\\s+", " ").Trim();

    private static string Truncate(string? text, int max) =>
        string.IsNullOrEmpty(text) ? "" : text.Length <= max ? text : text[..max];

    private static string Tail(StringBuilder log)
    {
        lock (log)
        {
            var lines = log.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries);
            return Truncate(string.Join(" | ", lines.TakeLast(12)), 800);
        }
    }

    private static string HealthName(string cache) => cache switch
    {
        "standard" => "Standard",
        "paged" => "Paged",
        "quantized-q8_0" => "QuantizedQ8_0",
        "int8" => "Int8",
        _ => cache,
    };

    private static int NextFreePort(int start)
    {
        for (int port = start; port < start + 100; port++)
        {
            try
            {
                using var listener = new TcpListener(IPAddress.Loopback, port);
                listener.Start();
                listener.Stop();
                return port;
            }
            catch (SocketException)
            {
            }
        }

        throw new InvalidOperationException("No free loopback port found for calibration.");
    }

    private static void Kill(Process? process)
    {
        if (process is null) return;
        try
        {
            if (!process.HasExited)
                process.Kill(entireProcessTree: true);
        }
        catch
        {
        }

        try
        {
            process.WaitForExit(5000);
        }
        catch
        {
        }

        process.Dispose();
    }

    private static long GetRss(Process process)
    {
        try
        {
            process.Refresh();
            if (process.WorkingSet64 > 0)
                return process.WorkingSet64;
        }
        catch
        {
        }

        try
        {
            string[] parts = File.ReadAllText($"/proc/{process.Id}/statm")
                .Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length > 1 && long.TryParse(parts[1], out long pages))
                return pages * Environment.SystemPageSize;
        }
        catch
        {
        }

        return 0;
    }

    private static long GetTotalMemory()
    {
        long available = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        return available > 0 ? available : Environment.WorkingSet;
    }

    private static string GetCpuClass()
    {
        try
        {
            if (OperatingSystem.IsLinux() && File.Exists("/proc/cpuinfo"))
            {
                foreach (string line in File.ReadLines("/proc/cpuinfo"))
                {
                    if (!line.StartsWith("model name", StringComparison.OrdinalIgnoreCase))
                        continue;
                    string[] parts = line.Split(':', 2);
                    if (parts.Length == 2 && !string.IsNullOrWhiteSpace(parts[1]))
                        return parts[1].Trim();
                }
            }
        }
        catch
        {
        }

        return Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER")
            ?? RuntimeInformation.ProcessArchitecture.ToString();
    }

    private static string GetEngineVersion()
    {
        var assembly = typeof(SharpMindService).Assembly;
        return assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
            ?? assembly.GetName().Version?.ToString()
            ?? "unknown";
    }

    private static async Task<string> ComputeSha256Async(string path, CancellationToken ct)
    {
        await using var stream = File.OpenRead(path);
        byte[] hash = await SHA256.HashDataAsync(stream, ct);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static string BuildProfileKey(
        CalibrationRequest request,
        string architecture,
        string cpuClass,
        long memory,
        string modelSha,
        string engineVersion)
    {
        long memoryGb = Math.Max(1, memory / (1024L * 1024L * 1024L));
        string sha = modelSha.Length >= 12 ? modelSha[..12] : modelSha;
        return string.Join(
            "|",
            request.Provider,
            request.InstanceType,
            request.Gpu,
            architecture,
            cpuClass,
            $"{memoryGb}GB",
            request.ModelId,
            sha,
            engineVersion);
    }

    private static string FormatBytes(long bytes)
    {
        if (bytes <= 0) return "0 B";
        double value = bytes;
        string[] units = ["B", "KiB", "MiB", "GiB", "TiB"];
        int unit = 0;
        while (value >= 1024 && unit < units.Length - 1)
        {
            value /= 1024;
            unit++;
        }

        return value.ToString("F2", CultureInfo.InvariantCulture) + " " + units[unit];
    }

    private sealed record HealthSnapshot(string? KvCache, int MaxGenerating, int MaxQueued);

    private sealed record ChatResult(
        int StatusCode,
        string? Content,
        int CompletionTokens,
        string? ToolName,
        string? ToolArguments,
        double ElapsedMs,
        string? Error);

    private sealed record CandidateRun(
        CalibrationCandidate Candidate,
        CalibrationSample Sample,
        IReadOnlyList<string> Outputs);
}
