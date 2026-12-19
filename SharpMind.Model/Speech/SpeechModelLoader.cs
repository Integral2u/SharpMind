using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Model.Asr;
using SharpMind.Model.Audio;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Tokenization;

namespace SharpMind.Model.Speech;

/// <summary>
/// Metadata sniffing and runtime construction for <see cref="SpeechModel"/>.
/// All GGUF parsing and weight loading stays here in <c>SharpMind.Model</c>; the
/// facade only exposes it.
/// </summary>
public static class SpeechModelLoader
{
    /// <summary>
    /// Reads the header/metadata only and reports what the file can do. Does not
    /// load tensor weights, so this is cheap enough for a model picker.
    /// </summary>
    public static SpeechCapabilities Inspect(string modelPath, string? projectorPath = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"speech model not found: {modelPath}", modelPath);

        return Describe(modelPath, projectorPath).ToCapabilities();
    }

    internal static SpeechDescriptor Describe(string modelPath, string? projectorPath)
    {
        ModelMetaData meta = GgufLoader.LoadMeta(modelPath);
        string architecture = meta.GetString("general.architecture");

        if (IsConformerArchitecture(architecture))
        {
            ConformerAsrConfig config = ConformerAsrConfig.Load(meta);
            string[] languages = config.PromptIds.Keys
                .OrderBy(key => key, StringComparer.OrdinalIgnoreCase)
                .ToArray();
            bool detectsLanguage = languages.Contains("auto", StringComparer.OrdinalIgnoreCase);
            return new SpeechDescriptor(
                SpeechModelKind.Asr,
                config.SampleRate,
                languages,
                Streaming: config.CacheSupported && config.ContextStyle == AsrContextStyle.ChunkedLimited,
                WordTimestamps: true,
                LanguageDetection: detectsLanguage,
                ContextBiasing: false,
                Voices: [],
                modelPath,
                ProjectorPath: null,
                ZonosTts: false);
        }

        string resolvedProjector = ResolveProjector(modelPath, projectorPath);
        if (Lfm3AudioRuntime.IsAudioProjector(resolvedProjector))
        {
            return new SpeechDescriptor(
                SpeechModelKind.AudioLlmAsr,
                Lfm3AudioRuntime.InputSampleRate,
                Languages: [],
                Streaming: false,
                WordTimestamps: false,
                LanguageDetection: false,
                ContextBiasing: false,
                Voices: [],
                modelPath,
                resolvedProjector,
                ZonosTts: false);
        }

        if (Qwen3AsrEncoder.IsQwen3AsrProjector(resolvedProjector))
        {
            return new SpeechDescriptor(
                SpeechModelKind.AudioLlmAsr,
                16_000,
                Languages: Qwen3AsrRuntime.SupportedLanguages,
                Streaming: false,
                WordTimestamps: false,
                LanguageDetection: true,
                ContextBiasing: true,
                Voices: [],
                modelPath,
                resolvedProjector,
                ZonosTts: false,
                Qwen3Asr: true);
        }

        if (Zonos3TtsRuntime.IsTtsProjector(resolvedProjector))
        {
            return new SpeechDescriptor(
                SpeechModelKind.Tts,
                Zonos3TtsRuntime.SampleRate,
                Languages: [],
                Streaming: false,
                WordTimestamps: false,
                LanguageDetection: false,
                ContextBiasing: false,
                Voices: Zonos3TtsRuntime.ListVoices(resolvedProjector),
                modelPath,
                resolvedProjector,
                ZonosTts: true);
        }

        if (Lfm3TtsRuntime.IsTtsProjector(resolvedProjector))
        {
            return new SpeechDescriptor(
                SpeechModelKind.Tts,
                Lfm3TtsRuntime.SampleRate,
                Languages: [],
                Streaming: false,
                WordTimestamps: false,
                LanguageDetection: false,
                ContextBiasing: false,
                Voices: ["female", "male"],
                modelPath,
                resolvedProjector,
                ZonosTts: false);
        }

        throw new NotSupportedException(
            $"'{Path.GetFileName(modelPath)}' + '{Path.GetFileName(resolvedProjector)}' is not a speech model: " +
            "no known ASR or TTS tensors were found in the projector.");
    }

    /// <summary>
    /// Builds the runtime(s) for a descriptor. The returned model owns the
    /// loaded backbone and weights, so disposing it releases everything.
    /// </summary>
    internal static SpeechModel Open(SpeechDescriptor descriptor, SpeechOpenOptions options)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(options);

        if (descriptor.Kind == SpeechModelKind.Asr)
        {
            var runtime = new ConformerAsrRuntime(descriptor.ModelPath);
            return new SpeechModel(descriptor.ToCapabilities(), runtime, tts: null, model: null, weights: null);
        }

        LoadedBackbone backbone = LoadBackbone(descriptor.ModelPath, options);
        try
        {
            if (descriptor.Kind == SpeechModelKind.AudioLlmAsr && descriptor.Qwen3Asr)
            {
                var runtime = new Qwen3AsrRuntime(
                    backbone.Model, backbone.Tokenizer, backbone.Config, descriptor.ProjectorPath!);
                return new SpeechModel(descriptor.ToCapabilities(), runtime, tts: null,
                    backbone.Model, backbone.Weights);
            }

            if (descriptor.Kind == SpeechModelKind.AudioLlmAsr)
            {
                var runtime = new Lfm3AudioRuntime(
                    backbone.Model, backbone.Tokenizer, backbone.Config, descriptor.ProjectorPath!);
                return new SpeechModel(descriptor.ToCapabilities(), runtime, tts: null,
                    backbone.Model, backbone.Weights);
            }

            ITtsRuntime tts = descriptor.ZonosTts
                ? new Zonos3TtsRuntime(
                    backbone.Model, backbone.Tokenizer, backbone.Config, descriptor.ProjectorPath!)
                : new Lfm3TtsRuntime(
                    backbone.Model, backbone.Tokenizer, backbone.Config, descriptor.ProjectorPath!);
            return new SpeechModel(descriptor.ToCapabilities(), asr: null, tts,
                backbone.Model, backbone.Weights);
        }
        catch
        {
            backbone.Model.Dispose();
            backbone.Weights.Dispose();
            throw;
        }
    }

    private static LoadedBackbone LoadBackbone(string path, SpeechOpenOptions options)
    {
        var helper = ModelFormatHelpers.GetModelMetaHelperFor(ModelFormat.Gguf);
        helper.Load(path, null, out _, out ModelConfig config, out Tokenizer? tokenizer);
        if (tokenizer is null) throw new InvalidOperationException($"no tokenizer in {path}");

        SharpMindConfig sharp = config.ForModel();
        Dictionary<string, string> mapping = sharp.ToJigSawMapping();
        TransformerWeights weights = ModelFactory.CreateWeights(
            config, sharp, QuantizationFactory.Create(mapping), path,
            LoadMode.Full, quantizedResident: options.QuantizedResident,
            maxParallelLoadDegree: options.MaxParallelLoadDegree);
        try
        {
            weights.InitializeWeights();
            Transformer model = ModelFactory.CreateTransformer(weights, sharp, mapping);
            return new LoadedBackbone(weights, model, tokenizer, config);
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    private static bool IsConformerArchitecture(string architecture) =>
        architecture.Equals("asr", StringComparison.OrdinalIgnoreCase) ||
        architecture.Equals("parakeet", StringComparison.OrdinalIgnoreCase);

    private static string ResolveProjector(string modelPath, string? projectorPath)
    {
        if (!string.IsNullOrWhiteSpace(projectorPath))
        {
            if (!File.Exists(projectorPath))
                throw new FileNotFoundException($"speech projector not found: {projectorPath}", projectorPath);
            return Path.GetFullPath(projectorPath);
        }

        string? found = FindProjector(modelPath);
        if (found is not null) return found;

        throw new FileNotFoundException(
            $"no mmproj-*.gguf found next to {Path.GetFileName(modelPath)}; pass the projector path explicitly.");
    }

    /// <summary>
    /// Looks for a projector beside the backbone: audio first (LFM3-Audio), then
    /// a TTS projector (ZONOS3 or LFM3-Audio speech output).
    /// </summary>
    public static string? FindProjector(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        string? directory = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        if (string.IsNullOrEmpty(directory) || !Directory.Exists(directory)) return null;

        string? audio = Lfm3AudioRuntime.FindProjector(modelPath);
        if (audio is not null) return audio;

        string? qwen = FindQwen3Projector(modelPath);
        if (qwen is not null) return qwen;

        var candidates = new List<string>();
        candidates.AddRange(Directory.EnumerateFiles(directory, "mmproj-*.gguf", SearchOption.TopDirectoryOnly));
        foreach (string child in Directory.EnumerateDirectories(directory))
            candidates.AddRange(Directory.EnumerateFiles(child, "mmproj-*.gguf", SearchOption.TopDirectoryOnly));

        return candidates
            .Where(path => Zonos3TtsRuntime.IsTtsProjector(path) || Lfm3TtsRuntime.IsTtsProjector(path))
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();
    }

    private static string? FindQwen3Projector(string modelPath)
    {
        string? directory = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        if (string.IsNullOrEmpty(directory) || !Directory.Exists(directory)) return null;

        var candidates = new List<string>();
        candidates.AddRange(Directory.EnumerateFiles(directory, "mmproj-*.gguf", SearchOption.TopDirectoryOnly));
        foreach (string child in Directory.EnumerateDirectories(directory))
            candidates.AddRange(Directory.EnumerateFiles(child, "mmproj-*.gguf", SearchOption.TopDirectoryOnly));

        return candidates
            .Where(Qwen3AsrEncoder.IsQwen3AsrProjector)
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();
    }

    private sealed record LoadedBackbone(
        TransformerWeights Weights, Transformer Model, Tokenizer Tokenizer, ModelConfig Config);
}

/// <summary>Everything needed to build a <see cref="SpeechModel"/>.</summary>
internal sealed record SpeechDescriptor(
    SpeechModelKind Kind,
    int SampleRate,
    IReadOnlyList<string> Languages,
    bool Streaming,
    bool WordTimestamps,
    bool LanguageDetection,
    bool ContextBiasing,
    IReadOnlyList<string> Voices,
    string ModelPath,
    string? ProjectorPath,
    bool ZonosTts,
    bool Qwen3Asr = false)
{
    public SpeechCapabilities ToCapabilities() => new()
    {
        Kind = Kind,
        SampleRate = SampleRate,
        Languages = Languages,
        Streaming = Streaming,
        WordTimestamps = WordTimestamps,
        LanguageDetection = LanguageDetection,
        ContextBiasing = ContextBiasing,
        Voices = Voices,
        ModelPath = ModelPath,
        ProjectorPath = ProjectorPath,
    };
}
