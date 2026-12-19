using System.Text;
using SharpMind.Core.Tensors;
using SharpMind.Model.Audio;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Speech;
using SharpMind.Tokenization;

namespace SharpMind.Model.Asr;

/// <summary>
/// Qwen3-ASR: a Qwen3 text decoder with a Qwen3-ASR audio encoder in the
/// <c>mmproj</c>. The encoder frames are injected into the decoder embedding at
/// the <c>&lt;|audio_pad|&gt;</c> positions, then the model generates the
/// transcript (optionally prefixed with a requested language).
/// </summary>
public sealed class Qwen3AsrRuntime : IAsrRuntime
{
    /// <summary>BCP-47 codes the checkpoint recognises.</summary>
    public static readonly IReadOnlyList<string> SupportedLanguages =
    [
        "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it",
        "ko", "ru", "th", "vi", "ja", "tr", "hi", "ms", "nl", "sv",
        "da", "fi", "pl", "cs", "fil", "fa", "el", "ro", "hu", "mk",
    ];

    private static readonly Dictionary<string, string> LanguageNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ["zh"] = "Chinese", ["en"] = "English", ["yue"] = "Cantonese", ["ar"] = "Arabic",
        ["de"] = "German", ["fr"] = "French", ["es"] = "Spanish", ["pt"] = "Portuguese",
        ["id"] = "Indonesian", ["it"] = "Italian", ["ko"] = "Korean", ["ru"] = "Russian",
        ["th"] = "Thai", ["vi"] = "Vietnamese", ["ja"] = "Japanese", ["tr"] = "Turkish",
        ["hi"] = "Hindi", ["ms"] = "Malay", ["nl"] = "Dutch", ["sv"] = "Swedish",
        ["da"] = "Danish", ["fi"] = "Finnish", ["pl"] = "Polish", ["cs"] = "Czech",
        ["fil"] = "Filipino", ["fa"] = "Persian", ["el"] = "Greek", ["ro"] = "Romanian",
        ["hu"] = "Hungarian", ["mk"] = "Macedonian",
    };

    private readonly Transformer _model;
    private readonly Tokenizer _tokenizer;
    private readonly ModelConfig _config;
    private readonly Qwen3AsrEncoder _encoder;
    private readonly bool _ownsModel;
    private readonly int _imEndId;
    private readonly int _audioPadId;
    private readonly int _audioEndId;
    private readonly int _asrTextId;
    private SileroVad? _vad;
    private bool _disposed;

    public Qwen3AsrRuntime(
        Transformer model,
        Tokenizer tokenizer,
        ModelConfig config,
        string projectorPath,
        bool ownsModel = false)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentException.ThrowIfNullOrWhiteSpace(projectorPath);

        _model = model;
        _tokenizer = tokenizer;
        _config = config;
        _ownsModel = ownsModel;
        _encoder = new Qwen3AsrEncoder(projectorPath);

        _imEndId = RequireToken("<|im_end|>");
        _audioPadId = RequireToken("<|audio_pad|>");
        _audioEndId = RequireToken("<|audio_end|>");
        _asrTextId = RequireToken("<asr_text>");
        _vad = SileroVad.TryOpenNextTo(projectorPath);
    }

    public int SampleRate => 16_000;

    /// <summary>Optional VAD used by the structured result path.</summary>
    public SileroVad? Vad
    {
        get => _vad;
        set
        {
            if (ReferenceEquals(_vad, value)) return;
            _vad?.Dispose();
            _vad = value;
        }
    }

    public string Transcribe(
        ReadOnlySpan<float> samples,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
        => TranscribeCore(samples, language, context: null, maxNewTokens, cancellationToken);

    private string TranscribeCore(
        ReadOnlySpan<float> samples,
        string language,
        string? context,
        int maxNewTokens,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (samples.Length == 0) return "";

        float[] mel = WhisperMel.Compute(samples);
        int melFrames = mel.Length / WhisperMel.NumMels;
        if (melFrames == 0) return "";

        float[] audio = _encoder.EncodeMel(mel, melFrames, cancellationToken);
        int audioCount = audio.Length / _encoder.OutputDim;
        if (audioCount == 0) return "";

        BuildPrompt(language, context, audioCount, out int[] prefix, out int[] suffix);
        var ids = new List<int>(prefix.Length + audioCount + suffix.Length);
        ids.AddRange(prefix);
        for (int i = 0; i < audioCount; i++) ids.Add(_audioPadId);
        ids.AddRange(suffix);

        var idTensor = new Tensor<int>(1, ids.Count);
        for (int i = 0; i < ids.Count; i++) idTensor.Data[i] = ids[i];
        using Tensor<float> embeddings = _model.ForwardEmbedding(idTensor);
        idTensor.Dispose();

        int hidden = _encoder.OutputDim;
        for (int t = 0; t < audioCount; t++)
            audio.AsSpan(t * hidden, hidden)
                .CopyTo(embeddings.Data.Slice((prefix.Length + t) * hidden, hidden));

        IKVCache[] caches = CreateCaches(Math.Max(2048, ids.Count + maxNewTokens + 8));
        try
        {
            var generated = new List<int>(maxNewTokens);
            Tensor<float> logits = _model.ForwardLastLogitsEmbedding(embeddings, caches, 0);
            int position = ids.Count;
            int next = ArgMax(logits.Data[.._config.VocabSize]);
            logits.Dispose();

            while (generated.Count < maxNewTokens && next != _imEndId)
            {
                cancellationToken.ThrowIfCancellationRequested();
                generated.Add(next);
                var token = new Tensor<int>(1, 1);
                token.Data[0] = next;
                logits = _model.ForwardLastLogits(token, caches, position++);
                token.Dispose();
                next = ArgMax(logits.Data[.._config.VocabSize]);
                logits.Dispose();
            }

            return CleanTranscript(_tokenizer.Decode(generated.ToArray(), skipSpecials: true));
        }
        finally
        {
            foreach (IKVCache cache in caches)
                if (cache is IDisposable disposable) disposable.Dispose();
        }
    }

    public string TranscribeWav(
        string path,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
        => Transcribe(WavFile.ReadMono(path, SampleRate), language, maxNewTokens, cancellationToken);

    public string TranscribeWav(
        ReadOnlySpan<byte> wav,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
    {
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        return Transcribe(WavFile.ReadMono(stream, SampleRate), language, maxNewTokens, cancellationToken);
    }

    public TranscriptionResult Transcribe(ReadOnlySpan<float> samples, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        double duration = samples.Length / (double)SampleRate;

        if (!options.Vad || _vad is null)
        {
            string text = TranscribeCore(samples, options.Language, options.Context, options.MaxNewTokens, default);
            return TranscriptionResult.FromText(text, options.Language, duration);
        }

        using SileroVad vad = _vad.Fork();
        IReadOnlyList<VadSegment> speech = vad.DetectSpeech(samples, options.VadOptions);
        if (speech.Count == 0)
            return new TranscriptionResult
            {
                Text = "",
                Language = options.Language,
                IsSpeech = false,
            };

        int pad = SampleRate / 10;
        int start = Math.Max(0, (int)(speech[0].StartSeconds * SampleRate) - pad);
        int end = Math.Min(samples.Length, (int)(speech[^1].EndSeconds * SampleRate) + pad);
        if (end <= start) return TranscriptionResult.Empty;

        string transcript = TranscribeCore(
            samples.Slice(start, end - start), options.Language, options.Context, options.MaxNewTokens, default);
        if (string.IsNullOrWhiteSpace(transcript)) return TranscriptionResult.Empty;

        return new TranscriptionResult
        {
            Text = transcript,
            Segments = [new AsrSegment(transcript.Trim(), start / (double)SampleRate,
                end / (double)SampleRate)],
            Language = options.Language,
            IsSpeech = true,
        };
    }

    public TranscriptionResult TranscribeWav(string path, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return Transcribe(WavFile.ReadMono(path, SampleRate), options);
    }

    public TranscriptionResult TranscribeWav(ReadOnlySpan<byte> wav, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        return Transcribe(WavFile.ReadMono(stream, SampleRate), options);
    }

    private void BuildPrompt(
        string language, string? context, int audioCount, out int[] prefix, out int[] suffix)
    {
        string system = context ?? "";
        string start = $"<|im_start|>system\n{system}<|im_end|>\n" +
                       "<|im_start|>user\n<|audio_start|>";
        prefix = _tokenizer.Encode(start, addBos: false, addEos: false);

        var tail = new StringBuilder("<|audio_end|><|im_end|>\n<|im_start|>assistant\n");
        string? name = ResolveLanguageName(language);
        if (name is not null)
            tail.Append($"language {name}");
        suffix = _tokenizer.Encode(tail.ToString(), addBos: false, addEos: false);
        if (name is not null)
            suffix = [.. suffix, _asrTextId];
    }

    private static string? ResolveLanguageName(string? language)
    {
        if (string.IsNullOrWhiteSpace(language) ||
            language.Equals("auto", StringComparison.OrdinalIgnoreCase))
            return null;

        if (LanguageNames.TryGetValue(language, out string? name)) return name;

        // Locale forms map to the base language ("en-US" -> English).
        int dash = language.IndexOf('-');
        if (dash > 0 && LanguageNames.TryGetValue(language[..dash], out name)) return name;

        // Already a publisher name ("English", "German").
        foreach (string value in LanguageNames.Values)
            if (value.Equals(language, StringComparison.OrdinalIgnoreCase)) return value;
        return language;
    }

    private static string CleanTranscript(string text)
    {
        text = text.Trim();
        // Auto-language runs can start with "language X"; drop the tag.
        if (text.StartsWith("language ", StringComparison.OrdinalIgnoreCase))
        {
            int newline = text.IndexOf('\n');
            if (newline > 0) text = text[(newline + 1)..].Trim();
        }
        return text;
    }

    private int RequireToken(string piece)
    {
        int id = _tokenizer.TokenToId(piece);
        if (id == _tokenizer.UnkId || id < 0)
            throw new NotSupportedException($"tokenizer has no {piece} token");
        return id;
    }

    private IKVCache[] CreateCaches(int maxSeq)
    {
        var builder = new KVCacherBuilder();
        var caches = new IKVCache[_config.NumLayers];
        for (int layer = 0; layer < _config.NumLayers; layer++)
        {
            caches[layer] = _config.IsShortConvLayer(layer)
                ? new ShortConvCache(_config.ShortConvCacheLength - 1, _config.HiddenDim, 1, maxSeq)
                : _config.IsRecurrentLayer(layer)
                    ? new DeltaNetCache(_config.SsmConvKernel, _config.SsmConvDim,
                        _config.SsmTimeStepRank, _config.SsmStateSize, _config.SsmValueHeadDim, 1, maxSeq)
                    : builder.CreateKVCache(1, _config.NumKvHeads, maxSeq, _config.HeadDimForLayer(layer));
        }
        return caches;
    }

    private static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        float bestValue = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestValue)
            {
                bestValue = values[i];
                best = i;
            }
        }
        return best;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _vad?.Dispose();
        _vad = null;
        _encoder.Dispose();
        if (_ownsModel) _model.Dispose();
    }
}
