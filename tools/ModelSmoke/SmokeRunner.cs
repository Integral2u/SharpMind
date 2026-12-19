using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Inference;
using SharpMind.Inference.Chat;
using SharpMind.Inference.Chat.PromptFormatters;
using SharpMind.Model;
using SharpMind.Model.Asr;
using SharpMind.Model.Audio;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Speech;
using SharpMind.Tokenization;

namespace ModelSmoke;

internal sealed record SmokeReport(
    string Name,
    string Kind,
    bool Passed,
    double Seconds,
    double? AudioSeconds,
    double? RealtimeFactor,
    double WorkingSetMb,
    string Text,
    string Detail);

/// <summary>Runs the manifest cases against the local model files.</summary>
internal sealed class SmokeRunner
{
    private readonly SmokePaths _paths;
    private readonly bool _verbose;
    private readonly List<SmokeReport> _reports = [];

    public SmokeRunner(SmokePaths paths, bool verbose)
    {
        _paths = paths;
        _verbose = verbose;
    }

    public IReadOnlyList<SmokeReport> Reports => _reports;

    public async Task RunAsync(IReadOnlyList<SmokeCase> cases)
    {
        int index = 0;
        foreach (SmokeCase test in cases)
        {
            index++;
            Console.Write($"[{index,2}/{cases.Count}] {test.Kind,-13} {test.Name,-26} ");
            SmokeReport report;
            long before = Process.GetCurrentProcess().PeakWorkingSet64;
            try
            {
                report = await RunCaseAsync(test);
            }
            catch (Exception ex)
            {
                report = new SmokeReport(test.Name, test.Kind, false, 0, null, null,
                    Process.GetCurrentProcess().WorkingSet64 / 1048576.0, "",
                    ex.GetType().Name + ": " + ex.Message);
            }

            _reports.Add(report);
            Console.WriteLine(
                $"{(report.Passed ? "PASS" : "FAIL")}  {report.Seconds,6:F1}s  " +
                $"{(report.RealtimeFactor is double rtf ? $"{rtf,6:F2}x" : "     -")}  " +
                $"{report.WorkingSetMb,4:F0}MB  {(report.Passed ? "" : report.Detail)}");
            if (_verbose && report.Text.Length > 0)
                Console.WriteLine($"               text: {report.Text}");
            _ = before;
        }
    }

    private async Task<SmokeReport> RunCaseAsync(SmokeCase test)
    {
        var watch = Stopwatch.StartNew();
        string text;
        int? audioSamples = null;
        int? audioRate = null;
        string detail = "";
        bool passed = true;

        switch (test.KindValue)
        {
            case SmokeKind.Asr:
                (text, audioSamples, audioRate, detail, passed) = RunAsr(test);
                break;
            case SmokeKind.AsrStream:
                (text, audioSamples, audioRate, detail, passed) = RunAsrStream(test);
                break;
            case SmokeKind.AsrLlm:
                (text, audioSamples, audioRate, detail, passed) = RunAsrLlm(test);
                break;
            case SmokeKind.Tts:
                (text, audioSamples, audioRate, detail, passed) = RunTts(test);
                break;
            case SmokeKind.TtsRoundTrip:
                (text, audioSamples, audioRate, detail, passed) = RunTtsRoundTrip(test);
                break;
            case SmokeKind.Text:
                (text, passed, detail) = await RunTextAsync(test);
                break;
            case SmokeKind.Vad:
                (text, audioSamples, audioRate, detail, passed) = RunVad(test);
                break;
            case SmokeKind.AsrQwen3:
                (text, audioSamples, audioRate, detail, passed) = RunAsrQwen3(test);
                break;
            default:
                throw new InvalidOperationException($"case kind {test.Kind}");
        }
        watch.Stop();

        if (passed && !TextScoring.ContainsAll(text, test.Expect))
        {
            passed = false;
            detail = $"expected [{string.Join(", ", test.Expect)}]";
        }

        double? audioSeconds = audioSamples is int samples && audioRate is int rate && rate > 0
            ? samples / (double)rate
            : null;
        double? realtime = audioSeconds is double seconds && seconds > 0 && watch.Elapsed.TotalSeconds > 0
            ? seconds / watch.Elapsed.TotalSeconds
            : null;

        return new SmokeReport(
            test.Name,
            test.Kind,
            passed,
            watch.Elapsed.TotalSeconds,
            audioSeconds,
            realtime,
            Process.GetCurrentProcess().WorkingSet64 / 1048576.0,
            text,
            detail);
    }

    // ------------------------------------------------------------------ ASR

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunAsr(SmokeCase test)
    {
        string modelPath = _paths.Model(test.Model);
        using var runtime = new ConformerAsrRuntime(modelPath);
        if (string.Equals(test.Decode, "ctc", StringComparison.OrdinalIgnoreCase))
            runtime.DecodeMode = AsrDecodeMode.Ctc;

        float[] pcm = ReadClip(test, runtime.SampleRate);
        var watch = Stopwatch.StartNew();
        string text;
        string detail = "";
        bool passed = true;

        if (test.Words)
        {
            (text, IReadOnlyList<AsrWord> words) = runtime.TranscribeWithWords(
                pcm, test.Language, test.MaxTokens);
            if (words.Count == 0)
            {
                passed = false;
                detail = "no word spans";
            }
            else if (_verbose)
            {
                Console.WriteLine();
                Console.WriteLine("               words: " +
                    string.Join(" ", words.Select(w => $"{w.Text}@{w.StartSeconds:F2}")));
            }
        }
        else
        {
            text = runtime.Transcribe(pcm, test.Language, test.MaxTokens);
        }

        _ = watch;
        return (text, pcm.Length, runtime.SampleRate, detail, passed);
    }

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunAsrStream(SmokeCase test)
    {
        string modelPath = _paths.Model(test.Model);
        using var runtime = new ConformerAsrRuntime(modelPath);
        float[] pcm = ReadClip(test, runtime.SampleRate);

        using var session = runtime.StartStreaming(test.Language, 1);
        int step = Math.Max(1, runtime.SampleRate / 10);
        string last = "";
        for (int offset = 0; offset < pcm.Length; offset += step)
        {
            int count = Math.Min(step, pcm.Length - offset);
            string update = session.Accept(pcm.AsSpan(offset, count));
            if (_verbose && update != last)
                Console.WriteLine($"\n               {(offset + count) / (double)runtime.SampleRate,6:F2}s  {update}");
            last = update;
        }

        string text = session.Complete();
        string detail = session.Words.Count == 0 ? "no committed words" : "";
        bool passed = session.Words.Count > 0;
        return (text, pcm.Length, runtime.SampleRate, detail, passed);
    }

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunAsrLlm(SmokeCase test)
    {
        string modelPath = _paths.Model(test.Model);
        string projectorPath = _paths.Model(test.Projector
            ?? throw new InvalidDataException($"case '{test.Name}' needs a projector"));

        using var loaded = LoadBackbone(modelPath);
        using var runtime = new Lfm3AudioRuntime(
            loaded.Model, loaded.Tokenizer, loaded.Config, projectorPath);

        float[] pcm = ReadClip(test, Lfm3AudioRuntime.InputSampleRate);
        string text = runtime.Transcribe(pcm, test.Language, test.MaxTokens);
        return (text, pcm.Length, Lfm3AudioRuntime.InputSampleRate, "", true);
    }

    // ------------------------------------------------------------------ TTS

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunTts(SmokeCase test)
    {
        (string text, float[] audio, int rate) = Synthesize(test);
        if (audio.Length == 0)
            return (text, 0, rate, "no audio produced", false);

        double seconds = audio.Length / (double)rate;
        if (seconds < test.MinAudioSeconds)
            return (text, audio.Length, rate,
                $"audio {seconds:F2}s is under {test.MinAudioSeconds:F2}s", false);

        return (text, audio.Length, rate, "", true);
    }

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunTtsRoundTrip(SmokeCase test)
    {
        (string text, float[] audio, int rate) = Synthesize(test);
        if (audio.Length == 0)
            return (text, 0, rate, "no audio produced", false);

        string asrPath = _paths.Model(test.AsrModel
            ?? throw new InvalidDataException($"case '{test.Name}' needs an asrModel"));
        string wavPath = Path.Combine(_paths.Artifacts, test.Name + ".wav");
        WavFile.Write(wavPath, audio, rate);

        using var asr = new ConformerAsrRuntime(asrPath);
        string transcript = asr.TranscribeWav(wavPath);
        if (_verbose)
            Console.WriteLine($"\n               round-trip: {transcript}");
        return (transcript, audio.Length, rate, "", true);
    }

    private (string Text, float[] Audio, int Rate) Synthesize(SmokeCase test)
    {
        string modelPath = _paths.Model(test.Model);
        string projectorPath = _paths.Model(test.Projector
            ?? throw new InvalidDataException($"case '{test.Name}' needs a projector"));
        string prompt = test.Text ?? throw new InvalidDataException($"case '{test.Name}' needs text");

        using var loaded = LoadBackbone(modelPath);
        ITtsRuntime runtime;
        if (Zonos3TtsRuntime.IsTtsProjector(projectorPath))
        {
            runtime = new Zonos3TtsRuntime(loaded.Model, loaded.Tokenizer, loaded.Config, projectorPath)
            {
                MaxFrames = test.MaxFrames,
                Seed = test.Seed,
            };
        }
        else if (Lfm3TtsRuntime.IsTtsProjector(projectorPath))
        {
            runtime = new Lfm3TtsRuntime(loaded.Model, loaded.Tokenizer, loaded.Config, projectorPath)
            {
                MaxFrames = test.MaxFrames,
            };
        }
        else
        {
            throw new NotSupportedException($"no TTS runtime accepts projector {projectorPath}");
        }

        using (runtime)
        {
            if (test.Voice is { Length: > 0 }) runtime.Voice = test.Voice;
            if (test.Language is { Length: > 0 } && runtime is Lfm3TtsRuntime lfm)
                lfm.Language = test.Language;

            float[] audio = runtime.Synthesize(prompt);
            string wavPath = Path.Combine(_paths.Artifacts, test.Name + ".wav");
            if (audio.Length > 0) WavFile.Write(wavPath, audio, runtime.SampleRate);
            return (prompt, audio, runtime.SampleRate);
        }
    }

    // ------------------------------------------------------------------ Qwen3 ASR

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunAsrQwen3(SmokeCase test)
    {
        string projector = _paths.Model(test.Projector
            ?? throw new InvalidDataException($"case '{test.Name}' needs a projector"));
        using SpeechModel speech = SpeechModel.Open(
            _paths.Model(test.Model), projector,
            new SpeechOpenOptions { QuantizedResident = true });

        float[] pcm = ReadClip(test, speech.SampleRate);
        TranscriptionResult result = speech.Transcribe(pcm, new AsrOptions
        {
            Language = test.Language,
            Vad = false,
            WordTimestamps = false,
            MaxNewTokens = test.MaxTokens,
        });

        return (result.Text, pcm.Length, speech.SampleRate,
            result.IsSpeech ? "" : "no speech", result.IsSpeech);
    }

    // ------------------------------------------------------------------ VAD

    private (string Text, int? Samples, int? Rate, string Detail, bool Passed) RunVad(SmokeCase test)
    {
        using var vad = new SileroVad(_paths.Model(test.Model));
        float[] pcm = ReadClip(test, vad.SampleRate);
        IReadOnlyList<VadSegment> segments = vad.DetectSpeech(pcm);
        bool hasSpeech = segments.Count > 0;

        string spans = string.Join(" ", segments.Select(s => $"{s.StartSeconds:F2}-{s.EndSeconds:F2}"));
        if (hasSpeech != test.ExpectSpeech)
            return (spans, pcm.Length, vad.SampleRate,
                $"expected speech={test.ExpectSpeech}", false);
        return (spans, pcm.Length, vad.SampleRate, "", true);
    }

    // ------------------------------------------------------------------ text

    private async Task<(string Text, bool Passed, string Detail)> RunTextAsync(SmokeCase test)
    {
        string modelPath = _paths.Model(test.Model);
        using var loaded = LoadBackbone(modelPath, quantizedResident: true);
        string prompt = test.Text ?? throw new InvalidDataException($"case '{test.Name}' needs text");
        bool addBos = ModelMetaData.ResolveAddBos(loaded.Meta, loaded.Tokenizer.UseSentencePieceMerge);

        IChatPromptFormatter? formatter = test.Chat
            ? ChatPromptFormatterFactory.Create(loaded.Meta, loaded.Tokenizer)
            : null;
        if (formatter is not null)
            prompt = formatter.Format([ChatMessage.User(prompt)], loaded.Tokenizer, addBos);

        var generator = new StandardGenerator<KVCacherBuilder>(
            loaded.Model, loaded.Tokenizer,
            addBos: formatter is null && addBos,
            addEos: false,
            seed: test.Seed ?? 1234, maxCacheLen: 2048);

        var output = new StringBuilder();
        var generation = new GenerationConfig
        {
            MaxNewTokens = test.MaxTokens,
            StopTokenIds = loaded.Tokenizer.GetEndOfGenerationIds(),
            StopStrings = formatter?.DefaultStopStrings ?? [],
            RepetitionPenalty = 1.0f,
            Stream = false,
        };
        await foreach (string piece in generator.GenerateAsync(prompt, SamplingConfig.Greedy, generation))
            output.Append(piece);

        string text = output.ToString().Trim();
        bool passed = text.Length > 0;
        return (text, passed, passed ? "" : "no tokens generated");
    }

    // ------------------------------------------------------------------ plumbing

    private float[] ReadClip(SmokeCase test, int sampleRate)
    {
        string path = _paths.Clip(test.Audio);
        float[] pcm = WavFile.ReadMono(path, sampleRate);
        if (test.MaxSeconds > 0)
        {
            int limit = (int)(test.MaxSeconds * sampleRate);
            if (limit > 0 && limit < pcm.Length) Array.Resize(ref pcm, limit);
        }
        return pcm;
    }

    private static LoadedModel LoadBackbone(string path, bool quantizedResident = false)
    {
        var helper = ModelFormatHelpers.GetModelMetaHelperFor(ModelFormat.Gguf);
        helper.Load(path, null, out ModelMetaData meta, out ModelConfig config, out Tokenizer? tokenizer);
        if (tokenizer is null) throw new InvalidOperationException($"no tokenizer in {path}");

        SharpMindConfig sharp = config.ForModel();
        Dictionary<string, string> mapping = sharp.ToJigSawMapping();
        TransformerWeights weights = ModelFactory.CreateWeights(
            config, sharp, QuantizationFactory.Create(mapping), path,
            LoadMode.Full, quantizedResident, maxParallelLoadDegree: 1);
        try
        {
            weights.InitializeWeights();
            Transformer model = ModelFactory.CreateTransformer(weights, sharp, mapping);
            return new LoadedModel(weights, model, tokenizer, config, meta);
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    private sealed class LoadedModel : IDisposable
    {
        private readonly TransformerWeights _weights;

        public LoadedModel(TransformerWeights weights, Transformer model, Tokenizer tokenizer, ModelConfig config, ModelMetaData meta)
        {
            _weights = weights;
            Model = model;
            Tokenizer = tokenizer;
            Config = config;
            Meta = meta;
        }

        public Transformer Model { get; }
        public Tokenizer Tokenizer { get; }
        public ModelConfig Config { get; }
        public ModelMetaData Meta { get; }

        public void Dispose()
        {
            Model.Dispose();
            _weights.Dispose();
        }
    }

    // ------------------------------------------------------------------ output

    public void PrintSummary(TimeSpan elapsed)
    {
        int passed = _reports.Count(r => r.Passed);
        int failed = _reports.Count - passed;
        Console.WriteLine();
        Console.WriteLine(
            $"{passed} passed, {failed} failed in {elapsed.TotalSeconds:F1}s " +
            $"(peak {Process.GetCurrentProcess().PeakWorkingSet64 / 1048576.0:F0}MB)");
        foreach (SmokeReport report in _reports.Where(r => !r.Passed))
            Console.WriteLine($"  FAIL {report.Name}: {report.Detail}");
    }

    public void WriteJson(string path)
    {
        var payload = new
        {
            generatedAt = DateTimeOffset.Now,
            machine = Environment.MachineName,
            cores = Environment.ProcessorCount,
            totalSeconds = _reports.Sum(r => r.Seconds),
            cases = _reports.Select(r => new
            {
                r.Name,
                r.Kind,
                r.Passed,
                seconds = Math.Round(r.Seconds, 3),
                audioSeconds = r.AudioSeconds is double a ? Math.Round(a, 3) : (double?)null,
                realtimeFactor = r.RealtimeFactor is double f ? Math.Round(f, 3) : (double?)null,
                workingSetMb = Math.Round(r.WorkingSetMb, 1),
                r.Text,
                r.Detail,
            }),
        };

        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        };
        string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(directory)) Directory.CreateDirectory(directory);
        File.WriteAllText(path, JsonSerializer.Serialize(payload, options));
        Console.WriteLine($"results: {Path.GetFullPath(path)}");
    }

    public int ExitCode => _reports.Any(r => !r.Passed) ? 1 : 0;
}
