using System.Text;
using SharpMind.Core.Tensors;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Speech;
using SharpMind.Tokenization;

namespace SharpMind.Model.Audio;

/// <summary>
/// End-to-end LFM3-Audio speech-to-text runtime. It pairs an already-loaded
/// LFM3-Audio text backbone with the audio projector (mmproj) and turns 16 kHz
/// samples into a transcript.
///
/// The runtime does not own the transformer by default: Studio keeps the model
/// in its host and disposes it separately. It does own the projector reader and
/// the speech encoder.
/// </summary>
public sealed class Lfm3AudioRuntime : IAsrRuntime
{
    /// <summary>Sample rate expected by <see cref="Transcribe"/>.</summary>
    public const int InputSampleRate = 16_000;

    private const int DefaultAudioTokenId = 125031;

    private readonly Transformer _model;
    private readonly Tokenizer _tokenizer;
    private readonly ModelConfig _config;
    private readonly GgufTensorReader _reader;
    private readonly Lfm3AudioEncoder _encoder;
    private readonly bool _ownsModel;
    private readonly int _audioTokenId;
    private SileroVad? _vad;
    private bool _disposed;

    public Lfm3AudioRuntime(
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
        if (!config.Architecture.StartsWith("lfm3", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException(
                $"Audio input needs an LFM3 model; this model is '{config.Architecture}'.");

        _model = model;
        _tokenizer = tokenizer;
        _config = config;
        _reader = new GgufTensorReader(projectorPath);
        _encoder = new Lfm3AudioEncoder(_reader);
        _ownsModel = ownsModel;
        _audioTokenId = ResolveAudioTokenId(tokenizer);
        _vad = SileroVad.TryOpenNextTo(projectorPath);
    }

    /// <summary>
    /// Optional VAD attached to the structured transcription path. The
    /// constructor attaches one found beside the projector (or its parent
    /// folder, or <c>SHARPMIND_VAD</c>); set to null to disable the default.
    /// </summary>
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

    /// <summary>
    /// Seconds per transcription window. Audio longer than this is transcribed in overlapping
    /// windows (the text decoder is recency-biased on long single-shot prompts). Short clips use
    /// one window.
    /// </summary>
    public int ChunkSeconds { get; init; } = 4;

    /// <summary>Seconds of overlap between transcription windows.</summary>
    public int OverlapSeconds { get; init; } = 2;

    int IAsrRuntime.SampleRate => InputSampleRate;

    /// <summary>True when the projector exposes the LFM3-Audio encoder tensors.</summary>
    public static bool IsAudioProjector(string path)
    {
        try
        {
            using var reader = new GgufTensorReader(path);
            return reader.TryGetInfo("a.blk.0.conv_dw.weight", out _) ||
                   reader.TryGetInfo("a.pre_encode.out.weight", out _);
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Finds the audio projector next to a backbone. It looks in the backbone's
    /// folder and in sibling folders whose name starts with the backbone stem.
    /// </summary>
    public static string? FindProjector(string backbonePath)
    {
        string? directory = Path.GetDirectoryName(backbonePath);
        if (string.IsNullOrEmpty(directory) || !Directory.Exists(directory)) return null;

        string stem = Path.GetFileNameWithoutExtension(backbonePath);
        foreach (string suffix in new[] { "-Q8_0", "-Q4_K_M", "-Q4_0", "-F16", "-BF16", "-Q6_K", "-Q5_K_M" })
        {
            if (stem.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
            {
                stem = stem[..^suffix.Length];
                break;
            }
        }

        var candidates = new List<string>();
        candidates.AddRange(Directory.EnumerateFiles(directory, "mmproj-*.gguf", SearchOption.TopDirectoryOnly));
        foreach (string child in Directory.EnumerateDirectories(directory))
        {
            if (!Path.GetFileName(child).StartsWith(stem, StringComparison.OrdinalIgnoreCase)) continue;
            candidates.AddRange(Directory.EnumerateFiles(child, "mmproj-*.gguf", SearchOption.TopDirectoryOnly));
        }
        if (candidates.Count == 0)
            candidates.AddRange(Directory.EnumerateFiles(directory, "mmproj-*.gguf", SearchOption.AllDirectories));

        return candidates
            .Where(IsAudioProjector)
            .OrderByDescending(path => Path.GetFileName(path).Contains(stem, StringComparison.OrdinalIgnoreCase))
            .ThenBy(path => path, StringComparer.OrdinalIgnoreCase)
            .FirstOrDefault();
    }

    /// <summary>Transcribes a WAV file; audio is resampled to 16 kHz mono.</summary>
    public string TranscribeWav(
        string path,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
    {
        float[] samples = WavFile.ReadMono(path, InputSampleRate);
        return Transcribe(samples, language, maxNewTokens, cancellationToken);
    }

    /// <summary>Transcribes WAV bytes; audio is resampled to 16 kHz mono.</summary>
    public string TranscribeWav(
        ReadOnlySpan<byte> wav,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
    {
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        float[] samples = WavFile.ReadMono(stream, InputSampleRate);
        return Transcribe(samples, language, maxNewTokens, cancellationToken);
    }

    /// <summary>Transcribes 16 kHz mono samples.</summary>
    public string Transcribe(
        ReadOnlySpan<float> samples,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (samples.Length == 0) return "";
        if (ChunkSeconds <= 0) throw new InvalidOperationException("ChunkSeconds must be positive.");
        if (OverlapSeconds < 0 || OverlapSeconds >= ChunkSeconds)
            throw new InvalidOperationException("OverlapSeconds must be between 0 and ChunkSeconds.");

        const int rate = InputSampleRate;
        int window = ChunkSeconds * rate;
        if (samples.Length <= window)
            return TranscribeWindow(samples, language, maxNewTokens, cancellationToken);

        int hop = (ChunkSeconds - OverlapSeconds) * rate;
        var parts = new List<string>();
        for (int start = 0; start < samples.Length; start += hop)
        {
            int count = Math.Min(window, samples.Length - start);
            // A sub-250 ms tail is covered by the overlap of the previous window.
            if (count < rate / 4) break;
            parts.Add(TranscribeWindow(samples.Slice(start, count), language, maxNewTokens, cancellationToken));
            if (start + count >= samples.Length) break;
        }

        return MergeTranscripts(parts);
    }

    /// <summary>
    /// Transcribes with the structured result. The audio-LLM decoder does not
    /// expose frame alignments, so <see cref="TranscriptionResult.Words"/> is
    /// empty and one segment spans the input.
    /// </summary>
    public TranscriptionResult Transcribe(ReadOnlySpan<float> samples, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Vad && _vad is not null)
            return TranscribeWithVad(samples, options);

        string text = Transcribe(samples, options.Language, options.MaxNewTokens);
        return TranscriptionResult.FromText(
            text, options.Language, samples.Length / (double)InputSampleRate);
    }

    private TranscriptionResult TranscribeWithVad(ReadOnlySpan<float> samples, AsrOptions options)
    {
        using SileroVad vad = _vad!.Fork();
        IReadOnlyList<VadSegment> speech = vad.DetectSpeech(samples, options.VadOptions);
        if (speech.Count == 0)
            return new TranscriptionResult
            {
                Text = "",
                Language = options.Language,
                IsSpeech = false,
            };

        int pad = InputSampleRate / 10;
        int start = Math.Max(0, (int)(speech[0].StartSeconds * InputSampleRate) - pad);
        int end = Math.Min(samples.Length, (int)(speech[^1].EndSeconds * InputSampleRate) + pad);
        if (end <= start) return TranscriptionResult.Empty;

        string text = Transcribe(
            samples.Slice(start, end - start), options.Language, options.MaxNewTokens);
        if (string.IsNullOrWhiteSpace(text)) return TranscriptionResult.Empty;

        return new TranscriptionResult
        {
            Text = text,
            Segments = [new AsrSegment(text.Trim(), start / (double)InputSampleRate,
                end / (double)InputSampleRate)],
            Language = options.Language,
            IsSpeech = true,
        };
    }

    public TranscriptionResult TranscribeWav(string path, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        float[] samples = WavFile.ReadMono(path, InputSampleRate);
        return Transcribe(samples, options);
    }

    public TranscriptionResult TranscribeWav(ReadOnlySpan<byte> wav, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        float[] samples = WavFile.ReadMono(stream, InputSampleRate);
        return Transcribe(samples, options);
    }

    /// <summary>
    /// Joins window transcripts, dropping the longest word overlap between the accumulated text
    /// and the next part so a one-second overlap does not repeat the boundary words.
    /// </summary>
    public static string MergeTranscripts(IReadOnlyList<string> parts)
    {
        var merged = new StringBuilder();
        var current = new List<string>();
        foreach (string raw in parts)
        {
            string[] words = raw.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (words.Length == 0) continue;
            if (current.Count == 0)
            {
                current.AddRange(words);
                continue;
            }

            int max = Math.Min(12, Math.Min(current.Count, words.Length));
            int overlap = 0;
            for (int n = max; n >= 1; n--)
            {
                bool match = true;
                for (int i = 0; i < n; i++)
                {
                    if (!string.Equals(NormalizeWord(current[current.Count - n + i]), NormalizeWord(words[i]),
                            StringComparison.OrdinalIgnoreCase))
                    {
                        match = false;
                        break;
                    }
                }
                if (match) { overlap = n; break; }
            }

            for (int i = overlap; i < words.Length; i++) current.Add(words[i]);
        }

        foreach (string word in current)
        {
            if (merged.Length > 0) merged.Append(' ');
            merged.Append(word);
        }

        string text = JoinLowercaseContinuations(merged.ToString());
        return DeduplicateSentences(text);
    }

    /// <summary>
    /// "ask. not what" is one sentence split by a window boundary, not two: when a
    /// terminator is followed by a lowercase word, keep the boundary as a space.
    /// </summary>
    private static string JoinLowercaseContinuations(string text)
    {
        var result = new StringBuilder(text.Length);
        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (c is '.' or '!' or '?' && i + 2 < text.Length && text[i + 1] == ' ' && char.IsLower(text[i + 2]))
            {
                result.Append(' ');
                i++; // skip the space after the terminator
                continue;
            }
            result.Append(c);
        }
        return result.ToString();
    }

    /// <summary>
    /// Overlapping windows often transcribe the same sentence twice, once truncated and
    /// once complete. Keep the longer sentence and drop the contained copy.
    /// </summary>
    private static string DeduplicateSentences(string text)
    {
        var sentences = new List<string>();
        int start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            if (text[i] is not ('.' or '!' or '?')) continue;
            AddSentence(sentences, text[start..(i + 1)]);
            start = i + 1;
        }
        if (start < text.Length) AddSentence(sentences, text[start..]);
        return string.Join(' ', sentences);
    }

    private static void AddSentence(List<string> sentences, string raw)
    {
        string sentence = raw.Trim();
        if (sentence.Length == 0) return;
        List<string> words = NormalizedWords(sentence);
        if (words.Count == 0) return;
        if (sentences.Count == 0)
        {
            sentences.Add(sentence);
            return;
        }

        List<string> previous = NormalizedWords(sentences[^1]);
        if (ContainsWords(words, previous))
        {
            // The new sentence repeats and extends the previous one; keep the longer.
            sentences[^1] = sentence;
            return;
        }
        if (ContainsWords(previous, words)) return; // already covered
        sentences.Add(sentence);
    }

    private static List<string> NormalizedWords(string text) =>
        [.. text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(NormalizeWord)];

    private static bool ContainsWords(List<string> haystack, List<string> needle)
    {
        if (needle.Count == 0) return false;
        for (int start = 0; start + needle.Count <= haystack.Count; start++)
        {
            bool match = true;
            for (int i = 0; i < needle.Count; i++)
            {
                if (!string.Equals(haystack[start + i], needle[i], StringComparison.OrdinalIgnoreCase))
                {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    }

    private static string NormalizeWord(string word)
    {
        int end = word.Length;
        while (end > 0 && word[end - 1] is '.' or ',' or ';' or ':' or '!' or '?') end--;
        return word[..end];
    }

    private string TranscribeWindow(
        ReadOnlySpan<float> samples,
        string language,
        int maxNewTokens,
        CancellationToken cancellationToken)
    {
        float[,] mel = LogMelSpectrogram.Compute(samples);
        float[,] audio = _encoder.Encode(mel);
        int audioCount = audio.GetLength(0);

        string prefix = $"<|im_start|>system\nPerform ASR in {language}.<|im_end|>\n<|im_start|>user\n";
        string suffix = "<|im_end|>\n<|im_start|>assistant\n";
        int[] prefixIds = _tokenizer.Encode(prefix, addBos: true, addEos: false);
        int[] suffixIds = _tokenizer.Encode(suffix, addBos: false, addEos: false);

        var ids = new List<int>(prefixIds.Length + audioCount + suffixIds.Length);
        ids.AddRange(prefixIds);
        for (int i = 0; i < audioCount; i++) ids.Add(_audioTokenId);
        ids.AddRange(suffixIds);

        var idTensor = new Tensor<int>(1, ids.Count);
        for (int i = 0; i < ids.Count; i++) idTensor.Data[i] = ids[i];
        Tensor<float> embeddings = _model.ForwardEmbedding(idTensor);
        idTensor.Dispose();

        int hidden = embeddings.Shape[2];
        int audioStart = prefixIds.Length;
        for (int t = 0; t < audioCount; t++)
            for (int d = 0; d < hidden; d++)
                embeddings.Data[(audioStart + t) * hidden + d] = audio[t, d];

        IKVCache[] caches = CreateCaches(Math.Max(2048, ids.Count + maxNewTokens + 8));
        var generated = new List<int>(maxNewTokens);
        Tensor<float> logits = _model.ForwardLastLogitsEmbedding(embeddings, caches, 0);
        int position = ids.Count;
        int next = ArgMax(logits.Data[.._config.VocabSize]);
        logits.Dispose();

        while (generated.Count < maxNewTokens && next != _tokenizer.EosId)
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

        foreach (IKVCache cache in caches)
            if (cache is IDisposable disposable) disposable.Dispose();

        return _tokenizer.Decode(generated.ToArray()).Trim();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _vad?.Dispose();
        _vad = null;
        _encoder.Dispose();
        _reader.Dispose();
        if (_ownsModel) _model.Dispose();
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
                    ? new DeltaNetCache(_config.SsmConvKernel, _config.SsmConvDim, _config.SsmTimeStepRank,
                        _config.SsmStateSize, _config.SsmValueHeadDim, 1, maxSeq)
                    : builder.CreateKVCache(1, _config.NumKvHeads, maxSeq, _config.HeadDimForLayer(layer));
        }
        return caches;
    }

    private static int ResolveAudioTokenId(Tokenizer tokenizer)
    {
        try
        {
            int id = tokenizer.TokenToId("<|audio|>");
            if (id >= 0) return id;
        }
        catch
        {
            // The vocabulary may not carry the placeholder; the LFM3-Audio config does.
        }
        return DefaultAudioTokenId;
    }

    private static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }
}
