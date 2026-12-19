using System.Text.Json;
using System.Text.Json.Serialization;

namespace ModelSmoke;

internal enum SmokeKind
{
    Asr,
    AsrStream,
    AsrLlm,
    Tts,
    TtsRoundTrip,
    Text,
    Vad,
    AsrQwen3,
}

/// <summary>One local-model check from <c>manifest.json</c>.</summary>
internal sealed class SmokeCase
{
    public string Name { get; set; } = "";
    public string Kind { get; set; } = "asr";
    public string Model { get; set; } = "";
    public string? Projector { get; set; }
    public string? Audio { get; set; }

    /// <summary>TTS input text, or the chat prompt for a text case.</summary>
    public string? Text { get; set; }

    /// <summary>For a text case, render <see cref="Text"/> through the model's chat template.</summary>
    public bool Chat { get; set; }

    /// <summary>Language phrase passed to the runtime (ASR locale or TTS language).</summary>
    public string Language { get; set; } = "en-US";

    /// <summary>Sampling seed for TTS; omitted means the runtime default.</summary>
    public int? Seed { get; set; }

    public int MaxTokens { get; set; } = 256;
    public int MaxFrames { get; set; } = 256;
    public string? Voice { get; set; }

    /// <summary><c>tdt</c> (default) or <c>ctc</c> for hybrid Parakeet checkpoints.</summary>
    public string Decode { get; set; } = "tdt";

    /// <summary>Emit a words check in addition to the transcript.</summary>
    public bool Words { get; set; }

    /// <summary>Keep only this many seconds of the clip.</summary>
    public double MaxSeconds { get; set; }

    /// <summary>ASR model used to verify synthesized audio in a round-trip case.</summary>
    public string? AsrModel { get; set; }

    /// <summary>Phrases that must all appear in the normalized output.</summary>
    public string[] Expect { get; set; } = [];

    /// <summary>For a VAD case, whether speech is expected in the clip.</summary>
    public bool ExpectSpeech { get; set; } = true;

    /// <summary>Minimum synthesized duration, if the case should produce speech.</summary>
    public double MinAudioSeconds { get; set; }

    public SmokeKind KindValue => Kind.ToLowerInvariant() switch
    {
        "asr" => SmokeKind.Asr,
        "asr-stream" => SmokeKind.AsrStream,
        "asr-llm" => SmokeKind.AsrLlm,
        "tts" => SmokeKind.Tts,
        "tts-roundtrip" => SmokeKind.TtsRoundTrip,
        "text" => SmokeKind.Text,
        "vad" => SmokeKind.Vad,
        "asr-qwen3" => SmokeKind.AsrQwen3,
        _ => throw new InvalidDataException($"unknown case kind '{Kind}' in '{Name}'"),
    };
}

internal sealed class SmokeManifest
{
    public List<SmokeCase> Cases { get; set; } = [];

    public static SmokeManifest Load(string path)
    {
        var options = new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true,
            ReadCommentHandling = JsonCommentHandling.Skip,
            AllowTrailingCommas = true,
        };
        options.Converters.Add(new JsonStringEnumConverter());
        SmokeManifest manifest = JsonSerializer.Deserialize<SmokeManifest>(File.ReadAllText(path), options)
            ?? throw new InvalidDataException($"empty smoke manifest: {path}");
        foreach (SmokeCase smoke in manifest.Cases)
        {
            if (string.IsNullOrWhiteSpace(smoke.Name))
                throw new InvalidDataException($"a case in {path} has no name");
            if (string.IsNullOrWhiteSpace(smoke.Model))
                throw new InvalidDataException($"case '{smoke.Name}' has no model");
            _ = smoke.KindValue;
        }
        return manifest;
    }
}

/// <summary>Resolves manifest-relative paths against the local model and audio roots.</summary>
internal sealed class SmokePaths
{
    public string Models { get; }
    public string Audio { get; }
    public string Artifacts { get; }

    public SmokePaths(string? models, string? audio, string? artifacts)
    {
        string? home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string defaultModels = Path.Combine(home, "SharpMind", "Models");
        string defaultAudio = Path.Combine(home, "SharpMind", "Samples");

        Models = Path.GetFullPath(models
            ?? Environment.GetEnvironmentVariable("SHARPMIND_MODELS")
            ?? defaultModels);
        Audio = Path.GetFullPath(audio
            ?? Environment.GetEnvironmentVariable("SHARPMIND_AUDIO")
            ?? defaultAudio);
        Artifacts = Path.GetFullPath(artifacts
            ?? Path.Combine(Path.GetTempPath(), "sharpmind-model-smoke"));
        Directory.CreateDirectory(Artifacts);
    }

    public string Model(string path)
    {
        string full = Path.IsPathRooted(path) ? path : Path.Combine(Models, path);
        return File.Exists(full)
            ? full
            : throw new FileNotFoundException($"model not found: {full}", full);
    }

    public string Clip(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new InvalidDataException("case needs an audio clip");

        if (Path.IsPathRooted(path))
            return File.Exists(path) ? path : throw new FileNotFoundException($"clip not found: {path}", path);

        foreach (string root in new[] { Audio, Models })
        {
            string full = Path.Combine(root, path);
            if (File.Exists(full)) return full;
        }

        throw new FileNotFoundException(
            $"clip '{path}' not found under {Audio} or {Models}", path);
    }
}
