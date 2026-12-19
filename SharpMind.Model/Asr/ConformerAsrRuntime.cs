using System.Numerics;
using System.Text;
using SharpMind.Model.Audio;
using SharpMind.Model.Format;
using SharpMind.Model.Speech;

namespace SharpMind.Model.Asr;

/// <summary>
/// Native CPU runtime for NVIDIA's cache-aware FastConformer-RNNT (Nemotron 3.5
/// ASR). The frontend uses the checkpoint's own mel filterbank; the encoder is
/// 24 conformer blocks with the chunked-limited attention context stored in the
/// file (56 left / 3 right frames) and causal pre-encode/depthwise convolutions;
/// the decoder is a 2-layer LSTM predictor plus a 640-wide joint network. The
/// model's language prompt is a 128-way one-hot fed through the prompt_kernel
/// MLP before the RNNT joint.
/// <para>
/// Audio longer than the positional table is transcribed in overlapping 240 s
/// windows and merged. Silence is not gated, so a long silent stretch can
/// produce spurious words — the same behaviour as the reference model.
/// </para>
/// </summary>
public sealed class ConformerAsrRuntime : IAsrRuntime
{
    private const float LayerNormEps = 1e-5f;

    private readonly GgufTensorReader _reader;
    private readonly ConformerAsrConfig _cfg;
    private readonly float[] _melFilterbank;
    private readonly float[] _posTable;
    private readonly PreEncodeWeights _pre;
    private readonly BlockWeights[] _blocks;
    private readonly PromptWeights _prompt;
    private readonly DecoderWeights? _decoder;
    private readonly AsrWeight? _ctcW;
    private readonly float[]? _ctcB;
    private SileroVad? _vad;

    /// <summary>
    /// Optional VAD attached to the structured transcription path. The
    /// constructor attaches one found beside the model (or at
    /// <c>SHARPMIND_VAD</c>); set to null to disable the default.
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

    public ConformerAsrRuntime(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        _reader = new GgufTensorReader(modelPath);
        try
        {
            _cfg = ConformerAsrConfig.Load(_reader.Meta);
            if (!_cfg.IsAsrGguf(_reader.Meta))
                throw new NotSupportedException("Not a conformer ASR GGUF (general.architecture is not asr/parakeet).");
            if (_cfg.DModel % _cfg.NumHeads != 0)
                throw new NotSupportedException(
                    $"d_model {_cfg.DModel} is not divisible by {_cfg.NumHeads} heads.");

            _melFilterbank = _reader.TryGetInfo("preprocessor.fb", out _)
                ? _reader.ReadFloat32("preprocessor.fb")
                : BuildMelFilterbank(_cfg);
            _posTable = _reader.TryGetInfo("encoder.pos_enc.pe", out _)
                ? _reader.ReadFloat32("encoder.pos_enc.pe")
                : BuildPositionTable(_cfg);
            _pre = PreEncodeWeights.Load(_reader, _cfg);
            _blocks = new BlockWeights[_cfg.NumLayers];
            for (int i = 0; i < _blocks.Length; i++) _blocks[i] = BlockWeights.Load(_reader, _cfg, i);
            _prompt = _cfg.HasPrompt ? PromptWeights.Load(_reader) : null;
            if (_cfg.HeadType == AsrHeadType.Ctc)
            {
                AsrTensorNames names = _cfg.Names;
                _ctcW = AsrWeight.Load(_reader, names.CtcWeight);
                _ctcB = _reader.ReadFloat32(names.CtcBias);
                CheckWeight(_ctcW, _cfg.DModel, _ctcW.OutDim, "ctc");
            }
            else
            {
                _decoder = DecoderWeights.Load(_reader, _cfg);

                Check(_decoder.Embed, (long)_cfg.VocabSize * _cfg.PredEmbedDim, "decoder embed");
                CheckWeight(_decoder.JointEncW, _cfg.DModel, _cfg.JointDim, "joint enc");
                CheckWeight(_decoder.JointPredW, _cfg.PredHidden, _cfg.JointDim, "joint pred");
                CheckWeight(_decoder.JointOutW, _cfg.JointDim, _cfg.JointOutputs, "joint out");
                CheckWeight(_decoder.Wih[0], _cfg.PredEmbedDim, 4 * _cfg.PredHidden, "lstm0 ih");
                CheckWeight(_decoder.Whh[0], _cfg.PredHidden, 4 * _cfg.PredHidden, "lstm0 hh");
                for (int l = 1; l < _decoder.Wih.Length; l++)
                {
                    CheckWeight(_decoder.Wih[l], _cfg.PredHidden, 4 * _cfg.PredHidden, $"lstm{l} ih");
                    CheckWeight(_decoder.Whh[l], _cfg.PredHidden, 4 * _cfg.PredHidden, $"lstm{l} hh");
                }
                if (_decoder.CtcW is not null)
                    CheckWeight(_decoder.CtcW, _cfg.DModel, _decoder.CtcW.OutDim, "ctc");
            }
            CheckWeight(_pre.OutW, _cfg.SubsamplingChannels * PreEncodeBins(_cfg), _cfg.DModel, "pre_encode out");

            _vad = SileroVad.TryOpenNextTo(modelPath);
        }
        catch
        {
            _vad?.Dispose();
            _reader.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Reads only the GGUF header/metadata. Use this to route a model to the
    /// ASR runtime without paying for the (large) tensor load.
    /// </summary>
    public static ConformerAsrConfig ReadConfig(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        return ConformerAsrConfig.Load(GgufLoader.LoadMeta(modelPath));
    }

    public int SampleRate => _cfg.SampleRate;

    /// <summary>Geometry read from the GGUF; handy for smoke probes and docs.</summary>
    public ConformerAsrConfig Config => _cfg;

    /// <summary>
    /// True when this host has a Q8_0 block kernel, so the checkpoint stays in
    /// its block form (about 0.65 GB) instead of a 2.4 GB float copy.
    /// </summary>
    public static bool QuantizedWeightsSupported => AsrWeight.SupportsQ8;

    /// <summary>
    /// Starts a cache-aware streaming session. <paramref name="groupChunks"/>
    /// sets how many 320 ms chunks are encoded per step (1-4): 1 gives the
    /// lowest latency, larger values amortise the per-step weight reads.
    /// </summary>
    public AsrStreamingSession StartStreaming(string language = "English", int groupChunks = 1)
    {
        if (_cfg.HeadType == AsrHeadType.Ctc)
            throw new NotSupportedException("A CTC-only checkpoint has no streaming decoder; use Transcribe.");
        if (!_cfg.CacheSupported || _cfg.ContextStyle != AsrContextStyle.ChunkedLimited)
            throw new NotSupportedException(
                "This checkpoint is an offline conformer (full attention); use Transcribe instead of streaming.");
        return new AsrStreamingSession(this, language, groupChunks);
    }

    internal PreEncodeWeights PreEncodeWeightsCore => _pre;
    internal BlockWeights[] BlockWeightsCore => _blocks;
    internal DecoderWeights DecoderWeightsCore => _decoder
        ?? throw new NotSupportedException("This checkpoint is CTC-only; there is no predictor decoder.");
    internal float[] PosTableCore => _posTable;
    internal float[] MelFilterbank => _melFilterbank;

    /// <summary>Window for long audio: cache-aware models tolerate minutes, offline attention does not.</summary>
    public int LongFormWindowSeconds => _cfg.ContextStyle == AsrContextStyle.Regular ? 30 : 240;

    /// <summary>Overlap between long-form windows, merged back into one transcript.</summary>
    public int LongFormOverlapSeconds => _cfg.ContextStyle == AsrContextStyle.Regular ? 2 : 5;

    public string Transcribe(ReadOnlySpan<float> samples, string language = "English",
        int maxNewTokens = 256, CancellationToken cancellationToken = default)
    {
        if (samples.Length == 0) return "";

        int window = LongFormWindowSeconds * _cfg.SampleRate;
        int overlap = LongFormOverlapSeconds * _cfg.SampleRate;
        if (samples.Length <= window)
            return TranscribeWindow(samples, language, maxNewTokens, cancellationToken);

        var parts = new List<string>();
        foreach ((int start, int length) in PlanWindows(samples.Length, window, overlap))
        {
            cancellationToken.ThrowIfCancellationRequested();
            parts.Add(TranscribeWindow(
                samples.Slice(start, length), language, maxNewTokens, cancellationToken));
        }
        return Lfm3AudioRuntime.MergeTranscripts(parts);
    }

    /// <summary>
    /// Windows that cover <paramref name="sampleCount"/> samples with
    /// <paramref name="overlap"/> samples of shared context. The last window is
    /// truncated at the tail, so the ranges always reach the final sample.
    /// </summary>
    internal static List<(int Start, int Length)> PlanWindows(int sampleCount, int window, int overlap)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(window);
        ArgumentOutOfRangeException.ThrowIfNegative(overlap);
        if (overlap >= window)
            throw new ArgumentOutOfRangeException(nameof(overlap), "Overlap must be shorter than the window.");

        var ranges = new List<(int Start, int Length)>();
        if (sampleCount <= 0) return ranges;
        if (sampleCount <= window)
        {
            ranges.Add((0, sampleCount));
            return ranges;
        }

        int step = window - overlap;
        for (int start = 0; ; start += step)
        {
            int length = Math.Min(window, sampleCount - start);
            ranges.Add((start, length));
            if (start + length >= sampleCount) break;
        }
        return ranges;
    }

    private string TranscribeWindow(ReadOnlySpan<float> samples, string language,
        int maxNewTokens, CancellationToken cancellationToken)
    {
        (float[] prompted, int frames) = Prepare(samples, language, cancellationToken);
        if (frames == 0) return "";
        int[] tokens = DecodeFrames(prompted, frames, maxNewTokens, cancellationToken, null);
        return Detokenize(tokens);
    }

    /// <summary>
    /// Transcribes with per-word spans. Windows of long audio are offset into
    /// stream time and their overlapping words are de-duplicated.
    /// </summary>
    public (string Text, IReadOnlyList<AsrWord> Words) TranscribeWithWords(
        ReadOnlySpan<float> samples, string language = "English", int maxNewTokens = 256,
        CancellationToken cancellationToken = default)
    {
        if (samples.Length == 0) return ("", []);

        int window = LongFormWindowSeconds * _cfg.SampleRate;
        if (samples.Length <= window)
            return DecodeWindowWithWords(samples, language, maxNewTokens, cancellationToken, 0);

        var words = new List<AsrWord>();
        var parts = new List<string>();
        foreach ((int start, int length) in PlanWindows(samples.Length, window, LongFormOverlapSeconds * _cfg.SampleRate))
        {
            cancellationToken.ThrowIfCancellationRequested();
            (string text, IReadOnlyList<AsrWord> windowWords) = DecodeWindowWithWords(
                samples.Slice(start, length), language, maxNewTokens, cancellationToken,
                start / (double)_cfg.SampleRate);
            parts.Add(text);
            foreach (AsrWord word in windowWords)
            {
                // The same speech in the overlap is decoded twice; keep the
                // first copy when the text and time agree.
                if (words.Count > 0)
                {
                    AsrWord previous = words[^1];
                    if (string.Equals(previous.Text, word.Text, StringComparison.OrdinalIgnoreCase) &&
                        Math.Abs(previous.StartSeconds - word.StartSeconds) < 0.5)
                        continue;
                }
                words.Add(word);
            }
        }
        return (Lfm3AudioRuntime.MergeTranscripts(parts), words);
    }

    private (string Text, IReadOnlyList<AsrWord> Words) DecodeWindowWithWords(
        ReadOnlySpan<float> samples, string language, int maxNewTokens,
        CancellationToken cancellationToken, double offsetSeconds)
    {
        (float[] prompted, int frames) = Prepare(samples, language, cancellationToken);
        if (frames == 0) return ("", []);

        var tokenFrames = new List<int>();
        int[] tokens = DecodeFrames(prompted, frames, maxNewTokens, cancellationToken, tokenFrames);
        List<AsrWord> words = AsrWordBuilder.Build(
            tokens, tokenFrames, _cfg.Vocab, SecondsPerFrame);
        if (offsetSeconds > 0)
            for (int i = 0; i < words.Count; i++)
            {
                AsrWord word = words[i];
                words[i] = new AsrWord(
                    word.Text, word.StartSeconds + offsetSeconds, word.EndSeconds + offsetSeconds);
            }
        return (Detokenize(tokens), words);
    }

    private (float[] Prompted, int Frames) Prepare(ReadOnlySpan<float> samples, string language,
        CancellationToken cancellationToken)
    {
        float[] mel = AsrMel.Compute(samples, _cfg.MelOptions, _melFilterbank);
        if (mel.Length == 0) return ([], 0);
        int melFrames = mel.Length / _cfg.NumMels;

        float[] encoded = Encode(mel, melFrames, cancellationToken);
        int encFrames = encoded.Length / _cfg.DModel;
        if (encFrames == 0) return ([], 0);

        return (ApplyPrompt(encoded, encFrames, _cfg.ResolvePrompt(language)), encFrames);
    }

    internal float[] ApplyPrompt(float[] encoded, int frames, int promptId)
        => _prompt is null || promptId < 0 ? encoded : ApplyPromptCore(encoded, frames, promptId);

    /// <summary>Audio seconds represented by one encoder frame (80 ms here).</summary>
    public double SecondsPerFrame => _cfg.HopLength * _cfg.SubsamplingFactor / (double)_cfg.SampleRate;

    /// <summary>
    /// Head used by the transcript methods. Defaults to the checkpoint's primary
    /// transducer; <see cref="AsrDecodeMode.Ctc"/> selects the auxiliary CTC head
    /// on hybrid checkpoints.
    /// </summary>
    public AsrDecodeMode DecodeMode { get; set; } = AsrDecodeMode.Default;

    private int[] DecodeFrames(float[] prompted, int frames, int maxNewTokens,
        CancellationToken cancellationToken, List<int>? tokenFrames)
        => DecodeMode == AsrDecodeMode.Ctc || _cfg.HeadType == AsrHeadType.Ctc
            ? DecodeCtc(prompted, frames, cancellationToken, tokenFrames)
            : Decode(prompted, frames, maxNewTokens, cancellationToken, tokenFrames);

    private int[] DecodeCtc(float[] enc, int frames, CancellationToken cancellationToken,
        List<int>? tokenFrames)
    {
        AsrWeight weight = _ctcW ?? _decoder?.CtcW
            ?? throw new NotSupportedException("This checkpoint has no CTC head.");
        float[]? bias = _ctcB ?? _decoder?.CtcB;
        var logits = new float[weight.OutDim];
        var tokens = new List<int>();
        int previous = -1;
        for (int t = 0; t < frames; t++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            LinearAt(weight, enc, t * _cfg.DModel, bias, logits);
            int best = ArgMax(logits, 0, logits.Length);
            if (best != _cfg.BlankId && best != previous)
            {
                tokens.Add(best);
                tokenFrames?.Add(t);
            }
            previous = best;
        }
        return [.. tokens];
    }

    public string TranscribeWav(string path, string language = "English",
        int maxNewTokens = 256, CancellationToken cancellationToken = default)
        => Transcribe(WavFile.ReadMono(path, _cfg.SampleRate), language, maxNewTokens, cancellationToken);

    public string TranscribeWav(ReadOnlySpan<byte> wav, string language = "English",
        int maxNewTokens = 256, CancellationToken cancellationToken = default)
    {
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        return Transcribe(WavFile.ReadMono(stream, _cfg.SampleRate), language, maxNewTokens, cancellationToken);
    }

    /// <summary>
    /// Transcribes with the structured result. Word spans come from the same
    /// decode as <see cref="TranscribeWithWords"/>; segments split at pauses of
    /// 0.6 s or more.
    /// </summary>
    public TranscriptionResult Transcribe(ReadOnlySpan<float> samples, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.Vad && _vad is not null)
            return TranscribeWithVad(samples, options);

        double seconds = samples.Length / (double)_cfg.SampleRate;

        if (!options.WordTimestamps)
            return TranscriptionResult.FromText(
                Transcribe(samples, options.Language, options.MaxNewTokens), options.Language, seconds);

        (string text, IReadOnlyList<AsrWord> words) = TranscribeWithWords(
            samples, options.Language, options.MaxNewTokens);
        return TranscriptionResult.FromWords(text, words, options.Language, seconds);
    }

    /// <summary>
    /// Structured transcription with the VAD pass: leading/trailing silence is
    /// dropped, only windows that overlap detected speech are decoded, and a
    /// silent clip returns an empty, speechless result instead of hallucinated
    /// words.
    /// </summary>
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

        int rate = _cfg.SampleRate;
        double duration = samples.Length / (double)rate;
        int window = LongFormWindowSeconds * rate;
        int overlap = LongFormOverlapSeconds * rate;
        int pad = (int)(0.1 * rate);
        int spanStart = Math.Max(0, (int)(speech[0].StartSeconds * rate) - pad);
        int spanEnd = Math.Min(samples.Length, (int)(speech[^1].EndSeconds * rate) + pad);
        int spanLength = spanEnd - spanStart;
        if (spanLength <= 0) return TranscriptionResult.Empty;

        var parts = new List<string>();
        var words = new List<AsrWord>();
        foreach ((int relativeStart, int length) in PlanWindows(spanLength, window, overlap))
        {
            int start = spanStart + relativeStart;
            double startSeconds = start / (double)rate;
            double endSeconds = (start + length) / (double)rate;

            bool hasSpeech = false;
            foreach (VadSegment segment in speech)
            {
                if (segment.EndSeconds <= startSeconds || segment.StartSeconds >= endSeconds) continue;
                hasSpeech = true;
                break;
            }
            if (!hasSpeech) continue;

            if (options.WordTimestamps)
            {
                (string text, IReadOnlyList<AsrWord> windowWords) = TranscribeWithWords(
                    samples.Slice(start, length), options.Language, options.MaxNewTokens);
                parts.Add(text);
                foreach (AsrWord word in windowWords)
                {
                    var shifted = new AsrWord(
                        word.Text, word.StartSeconds + startSeconds, word.EndSeconds + startSeconds);
                    // The overlap decodes the same speech twice; keep the first copy.
                    if (words.Count > 0)
                    {
                        AsrWord previous = words[^1];
                        if (string.Equals(previous.Text, shifted.Text, StringComparison.OrdinalIgnoreCase) &&
                            Math.Abs(previous.StartSeconds - shifted.StartSeconds) < 0.5)
                            continue;
                    }
                    words.Add(shifted);
                }
            }
            else
            {
                parts.Add(TranscribeWindow(
                    samples.Slice(start, length), options.Language, options.MaxNewTokens, default));
            }
        }

        string transcript = Lfm3AudioRuntime.MergeTranscripts(parts);
        return options.WordTimestamps
            ? TranscriptionResult.FromWords(transcript, words, options.Language, duration)
            : TranscriptionResult.FromText(transcript, options.Language, duration);
    }

    public TranscriptionResult TranscribeWav(string path, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return Transcribe(WavFile.ReadMono(path, _cfg.SampleRate), options);
    }

    public TranscriptionResult TranscribeWav(ReadOnlySpan<byte> wav, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        return Transcribe(WavFile.ReadMono(stream, _cfg.SampleRate), options);
    }

    public void Dispose()
    {
        _vad?.Dispose();
        _vad = null;
        _reader.Dispose();
        foreach (AsrWeight weight in EnumerateWeights())
            weight.Dispose();
    }

    private IEnumerable<AsrWeight> EnumerateWeights()
    {
        yield return _pre.OutW;
        foreach (BlockWeights block in _blocks)
        {
            yield return block.Ff1W1;
            yield return block.Ff1W2;
            yield return block.QW;
            yield return block.KW;
            yield return block.VW;
            yield return block.OutW;
            yield return block.PosW;
            yield return block.ConvPw1W;
            yield return block.ConvPw2W;
            yield return block.Ff2W1;
            yield return block.Ff2W2;
        }
        if (_prompt is not null)
        {
            yield return _prompt.W0;
            yield return _prompt.W2;
        }
        if (_ctcW is not null) yield return _ctcW;
        if (_decoder is null) yield break;
        foreach (AsrWeight weight in _decoder.Wih) yield return weight;
        foreach (AsrWeight weight in _decoder.Whh) yield return weight;
        yield return _decoder.JointEncW;
        yield return _decoder.JointPredW;
        yield return _decoder.JointOutW;
        if (_decoder.CtcW is not null) yield return _decoder.CtcW;
    }

    // ------------------------------------------------------------------
    // Pre-encode + conformer encoder
    // ------------------------------------------------------------------

    internal float[] Encode(float[] mel, int melFrames, CancellationToken cancellationToken)
    {
        float[] encoded = PreEncode(mel, melFrames);
        int h = encoded.Length / _cfg.DModel;

        for (int i = 0; i < _blocks.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            encoded = ConformerBlock(encoded, h, _blocks[i]);
        }

        return encoded;
    }

    /// <summary>
    /// Causal 8x conv pre-encode + input projection. <paramref name="mel"/> is
    /// time-major [frames, mels]; the result is [frames / 8 + 1, d_model].
    /// </summary>
    internal float[] PreEncode(float[] mel, int melFrames)
    {
        int f = _cfg.NumMels, h = melFrames;
        // [f, h] -> NHWC-ish [F,H,1]
        var x = new float[f * h];
        for (int t = 0; t < h; t++)
            for (int m = 0; m < f; m++)
                x[m * h + t] = mel[t * f + m];

        int c = 1;
        int pad = _cfg.CausalPreEncode ? 2 : 1;
        bool causal = _cfg.CausalPreEncode;
        (x, f, h) = Conv2D(x, f, h, c, _pre.Conv0W, _cfg.SubsamplingChannels, 3, 2, pad, _pre.Conv0B, true, causal);
        (x, f, h) = DepthwiseConv2D(x, f, h, c = _cfg.SubsamplingChannels, _pre.Conv2W, 3, 2, pad, _pre.Conv2B, false, causal);
        (x, f, h) = Conv2D(x, f, h, c, _pre.Conv3W, _cfg.SubsamplingChannels, 1, 1, 0, _pre.Conv3B, true, causal);
        (x, f, h) = DepthwiseConv2D(x, f, h, c, _pre.Conv5W, 3, 2, pad, _pre.Conv5B, false, causal);
        (x, f, h) = Conv2D(x, f, h, c, _pre.Conv6W, _cfg.SubsamplingChannels, 1, 1, 0, _pre.Conv6B, true, causal);

        // Flatten (C slow, F fast) per time frame.
        int flatDim = c * f;
        var flat = new float[h * flatDim];
        for (int t = 0; t < h; t++)
            for (int cc = 0; cc < c; cc++)
                for (int ff = 0; ff < f; ff++)
                    flat[t * flatDim + cc * f + ff] = x[(ff * h + t) * c + cc];

        var encoded = new float[h * _cfg.DModel];
        Linear(_pre.OutW, flat, h, _pre.OutB, encoded);
        return encoded;
    }

    private float[] ConformerBlock(float[] x, int t, BlockWeights b)
    {
        int d = _cfg.DModel;
        var tmp = new float[t * d];

        // FF1 (half residual).
        LayerNorm(x, t, d, b.NormFf1W, b.NormFf1B, tmp);
        var ffn = new float[t * _cfg.FfnDim];
        Linear(b.Ff1W1, tmp, t, b.Ff1B1, ffn);
        for (int i = 0; i < ffn.Length; i++) ffn[i] = Silu(ffn[i]);
        var ffn2 = new float[t * d];
        Linear(b.Ff1W2, ffn, t, b.Ff1B2, ffn2);
        for (int i = 0; i < x.Length; i++) x[i] += 0.5f * ffn2[i];

        // Relative-position self-attention with chunked-limited mask.
        LayerNorm(x, t, d, b.NormAttnW, b.NormAttnB, tmp);
        var attn = Attention(tmp, t, b);
        for (int i = 0; i < x.Length; i++) x[i] += attn[i];

        // Convolution module.
        LayerNorm(x, t, d, b.NormConvW, b.NormConvB, tmp);
        var conv = ConvModule(tmp, t, b);
        for (int i = 0; i < x.Length; i++) x[i] += conv[i];

        // FF2 (half residual).
        LayerNorm(x, t, d, b.NormFf2W, b.NormFf2B, tmp);
        Linear(b.Ff2W1, tmp, t, b.Ff2B1, ffn);
        for (int i = 0; i < ffn.Length; i++) ffn[i] = Silu(ffn[i]);
        Linear(b.Ff2W2, ffn, t, b.Ff2B2, ffn2);
        for (int i = 0; i < x.Length; i++) x[i] += 0.5f * ffn2[i];

        // Final block norm.
        LayerNorm(x, t, d, b.NormOutW, b.NormOutB, tmp);
        return tmp;
    }

    private float[] Attention(float[] x, int t, BlockWeights b)
    {
        int d = _cfg.DModel, heads = _cfg.NumHeads, hd = d / heads;
        var q = new float[t * d];
        var k = new float[t * d];
        var v = new float[t * d];
        Linear(b.QW, x, t, b.QB, q);
        Linear(b.KW, x, t, b.KB, k);
        Linear(b.VW, x, t, b.VB, v);

        int posLen = 2 * t - 1;
        int tableRows = _posTable.Length / d;
        int center = tableRows / 2;
        int start = center - (t - 1);
        if (start < 0 || start + posLen > tableRows)
            throw new InvalidOperationException(
                $"Encoder length {t} exceeds the {tableRows}-row positional table.");
        var pos = new float[posLen * d];
        for (int i = 0; i < posLen; i++)
            Array.Copy(_posTable, (long)(start + i) * d, pos, (long)i * d, d);
        var p = new float[posLen * d];
        Linear(b.PosW, pos, posLen, null, p);

        float scale = 1f / MathF.Sqrt(hd);
        bool full = _cfg.LeftContext < 0;
        int chunk = full ? 1 : _cfg.RightContext + 1;
        int leftChunks = full ? 0 : _cfg.LeftContext / chunk;
        var output = new float[t * d];
        var scores = new float[t];
        var weights = new float[t];
        var qv = new float[hd];
        var qu = new float[hd];

        for (int h = 0; h < heads; h++)
        {
            int hOff = h * hd;
            for (int ti = 0; ti < t; ti++)
            {
                for (int di = 0; di < hd; di++)
                {
                    qu[di] = q[ti * d + hOff + di] + b.PosBiasU[hOff + di];
                    qv[di] = q[ti * d + hOff + di] + b.PosBiasV[hOff + di];
                }

                int qChunk = ti / chunk;
                float max = float.NegativeInfinity;
                for (int si = 0; si < t; si++)
                {
                    if (!full)
                    {
                        int kChunk = si / chunk;
                        if (kChunk > qChunk || kChunk < qChunk - leftChunks)
                        {
                            scores[si] = float.NegativeInfinity;
                            continue;
                        }
                    }

                    double dot = 0;
                    for (int di = 0; di < hd; di++)
                        dot += (double)qu[di] * k[si * d + hOff + di];
                    int rel = t - 1 + si - ti;
                    for (int di = 0; di < hd; di++)
                        dot += (double)qv[di] * p[(long)rel * d + hOff + di];
                    float s = (float)dot * scale;
                    scores[si] = s;
                    if (s > max) max = s;
                }

                double sum = 0;
                for (int si = 0; si < t; si++)
                {
                    if (scores[si] == float.NegativeInfinity) { weights[si] = 0; continue; }
                    float e = MathF.Exp(scores[si] - max);
                    weights[si] = e;
                    sum += e;
                }
                if (sum <= 0) continue;
                float inv = (float)(1.0 / sum);
                for (int si = 0; si < t; si++)
                {
                    float w = weights[si] * inv;
                    if (w == 0) continue;
                    for (int di = 0; di < hd; di++)
                        output[ti * d + hOff + di] += w * v[si * d + hOff + di];
                }
            }
        }

        var projected = new float[t * d];
        Linear(b.OutW, output, t, b.OutB, projected);
        return projected;
    }

    private float[] ConvModule(float[] x, int t, BlockWeights b)
    {
        int d = _cfg.DModel;
        var pw1 = new float[t * 2 * d];
        Linear(b.ConvPw1W, x, t, b.ConvPw1B, pw1);
        var glu = new float[t * d];
        for (int ti = 0; ti < t; ti++)
            for (int di = 0; di < d; di++)
                glu[ti * d + di] = pw1[ti * 2 * d + di] * Sigmoid(pw1[ti * 2 * d + d + di]);

        int kernel = _cfg.ConvKernel;
        int padLeft = _cfg.CausalBlockConv ? kernel - 1 : (kernel - 1) / 2;
        int padRight = _cfg.CausalBlockConv ? 0 : (kernel - 1) / 2;
        var dw = new float[t * d];
        for (int ti = 0; ti < t; ti++)
            for (int di = 0; di < d; di++)
            {
                double sum = b.ConvDwB is null ? 0 : b.ConvDwB[di];
                for (int ki = 0; ki < kernel; ki++)
                {
                    int src = ti - padLeft + ki;
                    if (src < 0 || src >= t) continue;
                    sum += (double)glu[src * d + di] * b.ConvDwW[di * kernel + ki];
                }
                dw[ti * d + di] = (float)sum;
            }

        var norm = new float[t * d];
        if (_cfg.ConvNorm == AsrConvNormType.LayerNorm)
        {
            LayerNorm(dw, t, d, b.ConvNormW, b.ConvNormB, norm);
        }
        else
        {
            // NeMo's eval BatchNorm is fused into a per-channel affine.
            for (int i = 0; i < dw.Length; i++)
                norm[i] = dw[i] * b.ConvNormW[i % d] + b.ConvNormB[i % d];
        }
        for (int i = 0; i < norm.Length; i++) norm[i] = Silu(norm[i]);
        var pw2 = new float[t * d];
        Linear(b.ConvPw2W, norm, t, b.ConvPw2B, pw2);
        return pw2;
    }

    private float[] ApplyPromptCore(float[] enc, int t, int promptId)
    {
        int d = _cfg.DModel, p = _cfg.NumPrompts;
        if (promptId < 0 || promptId >= p)
            throw new NotSupportedException($"Prompt id {promptId} is outside 0..{p - 1}.");

        var cat = new float[t * (d + p)];
        for (int ti = 0; ti < t; ti++)
        {
            Array.Copy(enc, ti * d, cat, ti * (d + p), d);
            cat[ti * (d + p) + d + promptId] = 1f;
        }

        var hidden = new float[t * _prompt!.W0.OutDim];
        Linear(_prompt!.W0, cat, t, _prompt.B0, hidden);
        for (int i = 0; i < hidden.Length; i++) hidden[i] = MathF.Max(0f, hidden[i]);
        var output = new float[t * d];
        Linear(_prompt!.W2, hidden, t, _prompt.B2, output);
        return output;
    }

    // ------------------------------------------------------------------
    // RNNT decoder
    // ------------------------------------------------------------------

    internal int[] DecodeForDiagnostics(float[] enc, int frames, int maxTokens) => Decode(enc, frames, maxTokens, default);

    private int[] Decode(float[] enc, int frameCount, int maxNewTokens, CancellationToken cancellationToken, List<int>? tokenFrames = null)
    {
        int d = _cfg.DModel;
        var state = new PredictorState(_cfg, _decoder);
        state.Step(-1);

        var tokens = new List<int>();
        var logits = new float[_cfg.JointOutputs];
        var encProj = new float[_cfg.JointDim];
        var predProj = new float[_cfg.JointDim];
        var joined = new float[_cfg.JointDim];
        int maxIterations = 16 * frameCount + 1024;
        int iterations = 0;

        if (_cfg.IsTdt)
        {
            int step = 0;
            int newSymbols = 0;
            while (step < frameCount && tokens.Count < maxNewTokens && iterations++ < maxIterations)
            {
                cancellationToken.ThrowIfCancellationRequested();
                LinearAt(_decoder.JointEncW, enc, step * d, _decoder.JointEncB, encProj);
                Linear(_decoder.JointPredW, state.Hidden, 1, _decoder.JointPredB, predProj);
                for (int i = 0; i < joined.Length; i++)
                    joined[i] = MathF.Max(0f, encProj[i] + predProj[i]);
                Linear(_decoder.JointOutW, joined, 1, _decoder.JointOutB, logits);

                int best = ArgMax(logits, 0, _cfg.VocabSize);
                int durationIndex = ArgMax(logits, _cfg.VocabSize, _cfg.Durations.Length) - _cfg.VocabSize;
                int duration = _cfg.Durations[durationIndex];
                if (best != _cfg.BlankId)
                {
                    tokens.Add(best);
                    tokenFrames?.Add(step);
                    state.Step(best);
                }

                // TDT advances by the predicted duration; a repeated
                // blank-with-zero-duration is forced forward at max_symbols.
                step += duration;
                newSymbols += 1;
                if (duration != 0) newSymbols = 0;
                else if (_cfg.MaxSymbolsPerStep > 0 && newSymbols >= _cfg.MaxSymbolsPerStep)
                {
                    step += 1;
                    newSymbols = 0;
                }
            }
            return [.. tokens];
        }

        for (int ti = 0; ti < frameCount && tokens.Count < maxNewTokens; ti++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            LinearAt(_decoder.JointEncW, enc, ti * d, _decoder.JointEncB, encProj);
            for (int step = 0; step < _cfg.MaxSymbolsPerStep && tokens.Count < maxNewTokens; step++)
            {
                Linear(_decoder.JointPredW, state.Hidden, 1, _decoder.JointPredB, predProj);
                for (int i = 0; i < joined.Length; i++)
                    joined[i] = MathF.Max(0f, encProj[i] + predProj[i]);
                Linear(_decoder.JointOutW, joined, 1, _decoder.JointOutB, logits);

                int best = ArgMax(logits, 0, _cfg.VocabSize);
                if (best == _cfg.BlankId) break;
                tokens.Add(best);
                tokenFrames?.Add(ti);
                state.Step(best);
            }
        }

        return [.. tokens];
    }

    private static int ArgMax(float[] values, int offset, int count)
    {
        int best = offset;
        float bestValue = values[offset];
        for (int i = 1; i < count; i++)
        {
            float value = values[offset + i];
            if (value > bestValue)
            {
                bestValue = value;
                best = offset + i;
            }
        }
        return best;
    }

    private string Detokenize(IReadOnlyList<int> tokens) => Detokenize(tokens, _cfg.Vocab);

    /// <summary>
    /// Joins SentencePiece pieces: U+2581 becomes a space, special &lt;...&gt;
    /// entries are dropped, and the result is trimmed.
    /// </summary>
    public static string Detokenize(IReadOnlyList<int> tokens, IReadOnlyList<string> vocab)
    {
        var text = new StringBuilder();
        foreach (int id in tokens)
        {
            if (id < 0 || id >= vocab.Count) continue;
            string piece = vocab[id];
            if (piece.Length >= 2 && piece[0] == '<' && piece[^1] == '>') continue;
            text.Append(piece.Replace('\u2581', ' '));
        }
        return text.ToString().Trim();
    }

    internal sealed class PredictorState
    {
        private readonly ConformerAsrConfig _cfg;
        private readonly DecoderWeights _w;
        private readonly float[][] _h, _c;
        private readonly float[] _emb, _gates, _recurrent;
        public float[] Hidden => _h[^1];

        public PredictorState(ConformerAsrConfig cfg, DecoderWeights w)
        {
            _cfg = cfg;
            _w = w;
            int p = cfg.PredHidden;
            int layers = w.Wih.Length;
            _h = new float[layers][];
            _c = new float[layers][];
            for (int l = 0; l < layers; l++)
            {
                _h[l] = new float[p];
                _c[l] = new float[p];
            }
            _emb = new float[cfg.PredEmbedDim];
            _gates = new float[4 * p];
            _recurrent = new float[4 * p];
        }

        /// <summary>Clears the recurrent state; the next <see cref="Step"/> starts a fresh phrase.</summary>
        public void Reset()
        {
            for (int layer = 0; layer < _h.Length; layer++)
            {
                Array.Clear(_h[layer]);
                Array.Clear(_c[layer]);
            }
            Array.Clear(_emb);
        }

        public void Step(int token)
        {
            int e = _cfg.PredEmbedDim;
            if (token < 0)
            {
                // NeMo's start state feeds a zero embedding, not the blank token.
                Array.Clear(_emb, 0, e);
            }
            else
            {
                if (token >= _cfg.VocabSize) token = _cfg.BlankId;
                Array.Copy(_w.Embed, (long)token * e, _emb, 0, e);
            }

            float[] input = _emb;
            for (int layer = 0; layer < _h.Length; layer++)
            {
                LstmLayer(input, _h[layer], _c[layer], layer);
                input = _h[layer];
            }
        }

        private void LstmLayer(float[] input, float[] h, float[] c, int layer)
        {
            int p = _cfg.PredHidden, four = 4 * p;
            AsrWeight wih = _w.Wih[layer];
            AsrWeight whh = _w.Whh[layer];
            float[] bih = _w.Bih[layer];
            float[] bhh = _w.Bhh[layer];

            wih.Multiply(input, 0, 1, bih, _gates);
            whh.Multiply(h, 0, 1, bhh, _recurrent);
            for (int o = 0; o < four; o++) _gates[o] += _recurrent[o];

            for (int i = 0; i < p; i++)
            {
                float ing = Sigmoid(_gates[i]);
                float fg = Sigmoid(_gates[p + i]);
                float gg = MathF.Tanh(_gates[2 * p + i]);
                float og = Sigmoid(_gates[3 * p + i]);
                c[i] = fg * c[i] + ing * gg;
                h[i] = og * MathF.Tanh(c[i]);
            }
        }
    }

    // ------------------------------------------------------------------
    // Small float helpers
    // ------------------------------------------------------------------

    internal static void Linear(AsrWeight w, float[] x, int rows, float[]? bias, float[] y)
        => w.Multiply(x, 0, rows, bias, y);

    internal static void LinearAt(AsrWeight w, float[] x, int xOffset, float[]? bias, float[] y)
        => w.Multiply(x, xOffset, 1, bias, y);

    internal static void LayerNorm(float[] x, int rows, int d, float[] w, float[] b, float[] y)
    {
        int width = Vector<float>.Count;
        for (int r = 0; r < rows; r++)
        {
            int off = r * d;
            var vSum = Vector<float>.Zero;
            var vSquare = Vector<float>.Zero;
            int i = 0;
            for (; i <= d - width; i += width)
            {
                var v = new Vector<float>(x, off + i);
                vSum += v;
                vSquare += v * v;
            }

            float sum = Vector.Dot(vSum, Vector<float>.One);
            float square = Vector.Dot(vSquare, Vector<float>.One);
            for (; i < d; i++)
            {
                float v = x[off + i];
                sum += v;
                square += v * v;
            }

            float mean = sum / d;
            float variance = square / d - mean * mean;
            if (variance < 0f) variance = 0f;
            float inv = 1f / MathF.Sqrt(variance + LayerNormEps);

            var vMean = new Vector<float>(mean);
            var vInv = new Vector<float>(inv);
            i = 0;
            for (; i <= d - width; i += width)
            {
                var v = new Vector<float>(x, off + i);
                var gamma = new Vector<float>(w, i);
                var beta = new Vector<float>(b, i);
                ((v - vMean) * vInv * gamma + beta).CopyTo(y, off + i);
            }
            for (; i < d; i++)
                y[off + i] = (x[off + i] - mean) * inv * w[i] + b[i];
        }
    }

    private static (float[] Data, int F, int H) Conv2D(float[] input, int inF, int inH, int inC,
        float[] w, int outC, int kernel, int stride, int pad, float[] bias, bool relu, bool causal)
    {
        int outF = stride == 2 ? (causal ? inF / 2 + 1 : (inF - 1) / 2 + 1) : inF;
        int outH = stride == 2 ? (causal ? inH / 2 + 1 : (inH - 1) / 2 + 1) : inH;

        // Pointwise 1x1 stages are plain per-pixel matmuls; route them through
        // the vectorised kernel (input is already [position, channel]).
        if (kernel == 1 && stride == 1 && pad == 0)
        {
            var pointwise = new float[outF * outH * outC];
            AsrWeight pointwiseWeight = AsrWeight.FromValues(w, inC, outC);
            pointwiseWeight.Multiply(input, 0, outF * outH, bias, pointwise);
            if (relu)
                for (int i = 0; i < pointwise.Length; i++)
                    if (pointwise[i] < 0f) pointwise[i] = 0f;
            return (pointwise, outF, outH);
        }

        var output = new float[outF * outH * outC];
        for (int of = 0; of < outF; of++)
            for (int oh = 0; oh < outH; oh++)
            {
                int f0 = of * stride - pad;
                int h0 = oh * stride - pad;
                for (int oc = 0; oc < outC; oc++)
                {
                    double sum = bias[oc];
                    for (int ic = 0; ic < inC; ic++)
                        for (int kh = 0; kh < kernel; kh++)
                        {
                            int ih = h0 + kh;
                            if (ih < 0 || ih >= inH) continue;
                            for (int kw = 0; kw < kernel; kw++)
                            {
                                int iff = f0 + kw;
                                if (iff < 0 || iff >= inF) continue;
                                int wi = ((oc * inC + ic) * kernel + kh) * kernel + kw;
                                sum += (double)w[wi] * input[(iff * inH + ih) * inC + ic];
                            }
                        }
                    output[(of * outH + oh) * outC + oc] = relu ? MathF.Max(0f, (float)sum) : (float)sum;
                }
            }
        return (output, outF, outH);
    }

    private static (float[] Data, int F, int H) DepthwiseConv2D(float[] input, int inF, int inH,
        int channels, float[] w, int kernel, int stride, int pad, float[] bias, bool relu, bool causal)
    {
        int outF = stride == 2 ? (causal ? inF / 2 + 1 : (inF - 1) / 2 + 1) : inF;
        int outH = stride == 2 ? (causal ? inH / 2 + 1 : (inH - 1) / 2 + 1) : inH;
        var output = new float[outF * outH * channels];
        for (int of = 0; of < outF; of++)
            for (int oh = 0; oh < outH; oh++)
            {
                int f0 = of * stride - pad;
                int h0 = oh * stride - pad;
                for (int c = 0; c < channels; c++)
                {
                    double sum = bias[c];
                    for (int kh = 0; kh < kernel; kh++)
                    {
                        int ih = h0 + kh;
                        if (ih < 0 || ih >= inH) continue;
                        for (int kw = 0; kw < kernel; kw++)
                        {
                            int iff = f0 + kw;
                            if (iff < 0 || iff >= inF) continue;
                            sum += (double)w[c * kernel * kernel + kh * kernel + kw]
                                * input[(iff * inH + ih) * channels + c];
                        }
                    }
                    output[(of * outH + oh) * channels + c] = relu ? MathF.Max(0f, (float)sum) : (float)sum;
                }
            }
        return (output, outF, outH);
    }

    internal static float Silu(float x) => x / (1f + MathF.Exp(-x));
    internal static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    private static float[] BuildMelFilterbank(ConformerAsrConfig cfg)
    {
        int freq = cfg.NFft / 2 + 1;
        double[][] filters = LogMelSpectrogram.BuildSlaneyFilters(new LogMelOptions
        {
            SampleRate = cfg.SampleRate,
            MelBins = cfg.NumMels,
            NFft = cfg.NFft,
            FMin = 0,
            FMax = 0,
        });
        var flat = new float[cfg.NumMels * freq];
        for (int m = 0; m < cfg.NumMels; m++)
            for (int f = 0; f < freq; f++)
                flat[m * freq + f] = (float)filters[m][f];
        return flat;
    }

    private static float[] BuildPositionTable(ConformerAsrConfig cfg)
    {
        int d = cfg.DModel;
        int rows = 2 * cfg.PosEmbMaxLen - 1;
        int center = cfg.PosEmbMaxLen - 1;
        var table = new float[(long)rows * d];
        var divisors = new double[d / 2];
        double ln10000 = Math.Log(10000.0);
        for (int k = 0; k < divisors.Length; k++)
            divisors[k] = Math.Exp(2 * k * (-ln10000 / d));

        for (int i = 0; i < rows; i++)
        {
            double position = center - i;
            long offset = (long)i * d;
            for (int k = 0; k < divisors.Length; k++)
            {
                double angle = position * divisors[k];
                table[offset + 2 * k] = (float)Math.Sin(angle);
                table[offset + 2 * k + 1] = (float)Math.Cos(angle);
            }
        }
        return table;
    }

    internal static int PreEncodeBins(ConformerAsrConfig cfg)
    {
        int bins = cfg.FeatIn;
        for (int i = 0; i < 3; i++)
            bins = cfg.CausalPreEncode ? bins / 2 + 1 : (bins - 1) / 2 + 1;
        return bins;
    }

    private static void Check(float[] data, long expected, string name)
    {
        if (data.Length != expected)
            throw new InvalidDataException($"{name} holds {data.Length} floats, expected {expected}.");
    }

    private static void CheckWeight(AsrWeight weight, int inDim, int outDim, string name)
    {
        if (weight.InDim != inDim || weight.OutDim != outDim)
            throw new InvalidDataException(
                $"{name} is [out {weight.OutDim}, in {weight.InDim}], expected [out {outDim}, in {inDim}].");
    }

    // ------------------------------------------------------------------
    // Weights
    // ------------------------------------------------------------------

    internal sealed record PreEncodeWeights(
        float[] Conv0W, float[] Conv0B, float[] Conv2W, float[] Conv2B,
        float[] Conv3W, float[] Conv3B, float[] Conv5W, float[] Conv5B,
        float[] Conv6W, float[] Conv6B, AsrWeight OutW, float[] OutB)
    {
        public static PreEncodeWeights Load(GgufTensorReader r, ConformerAsrConfig cfg)
        {
            string p = cfg.Names.PrePrefix;
            return new(
                r.ReadFloat32(p + ".conv.0.weight"), r.ReadFloat32(p + ".conv.0.bias"),
                r.ReadFloat32(p + ".conv.2.weight"), r.ReadFloat32(p + ".conv.2.bias"),
                r.ReadFloat32(p + ".conv.3.weight"), r.ReadFloat32(p + ".conv.3.bias"),
                r.ReadFloat32(p + ".conv.5.weight"), r.ReadFloat32(p + ".conv.5.bias"),
                r.ReadFloat32(p + ".conv.6.weight"), r.ReadFloat32(p + ".conv.6.bias"),
                AsrWeight.Load(r, p + ".out.weight"), r.ReadFloat32(p + ".out.bias"));
        }
    }

    internal sealed class BlockWeights
    {
        public required float[] NormFf1W { get; init; }
        public required float[] NormFf1B { get; init; }
        public required AsrWeight Ff1W1 { get; init; }
        public required AsrWeight Ff1W2 { get; init; }
        public float[]? Ff1B1 { get; init; }
        public float[]? Ff1B2 { get; init; }
        public required float[] NormAttnW { get; init; }
        public required float[] NormAttnB { get; init; }
        public required AsrWeight QW { get; init; }
        public required AsrWeight KW { get; init; }
        public required AsrWeight VW { get; init; }
        public required AsrWeight OutW { get; init; }
        public required AsrWeight PosW { get; init; }
        public float[]? QB { get; init; }
        public float[]? KB { get; init; }
        public float[]? VB { get; init; }
        public float[]? OutB { get; init; }
        public required float[] PosBiasU { get; init; }
        public required float[] PosBiasV { get; init; }
        public required float[] NormConvW { get; init; }
        public required float[] NormConvB { get; init; }
        public required AsrWeight ConvPw1W { get; init; }
        public float[]? ConvPw1B { get; init; }
        public required float[] ConvDwW { get; init; }
        public float[]? ConvDwB { get; init; }
        public required float[] ConvNormW { get; init; }
        public required float[] ConvNormB { get; init; }
        public required AsrWeight ConvPw2W { get; init; }
        public float[]? ConvPw2B { get; init; }
        public required float[] NormFf2W { get; init; }
        public required float[] NormFf2B { get; init; }
        public required AsrWeight Ff2W1 { get; init; }
        public required AsrWeight Ff2W2 { get; init; }
        public float[]? Ff2B1 { get; init; }
        public float[]? Ff2B2 { get; init; }
        public required float[] NormOutW { get; init; }
        public required float[] NormOutB { get; init; }

        public static BlockWeights Load(GgufTensorReader r, ConformerAsrConfig cfg, int i)
        {
            AsrTensorNames n = cfg.Names;
            string p = n.LayerRoot(i);

            // The conv module's norm tensors are named batch_norm either way;
            // for the batch_norm variant the running stats must be fused into a
            // per-channel affine (NeMo eval mode) before the runtime multiplies.
            float[] convNormW = r.ReadFloat32(p + n.ConvNorm + ".weight");
            float[] convNormB = r.ReadFloat32(p + n.ConvNorm + ".bias");
            if (r.TryGetInfo(p + n.ConvNorm + ".running_mean", out _))
            {
                float[] mean = r.ReadFloat32(p + n.ConvNorm + ".running_mean");
                float[] variance = r.ReadFloat32(p + n.ConvNorm + ".running_var");
                for (int c = 0; c < convNormW.Length; c++)
                {
                    convNormW[c] /= MathF.Sqrt(variance[c] + 1e-5f);
                    convNormB[c] -= mean[c] * convNormW[c];
                }
            }

            return new BlockWeights
            {
                NormFf1W = r.ReadFloat32(p + n.NormFf1 + ".weight"),
                NormFf1B = r.ReadFloat32(p + n.NormFf1 + ".bias"),
                Ff1W1 = AsrWeight.Load(r, p + n.Ff1 + ".linear1.weight"),
                Ff1W2 = AsrWeight.Load(r, p + n.Ff1 + ".linear2.weight"),
                Ff1B1 = ReadBias(r, p + n.Ff1 + ".linear1.bias"),
                Ff1B2 = ReadBias(r, p + n.Ff1 + ".linear2.bias"),
                NormAttnW = r.ReadFloat32(p + n.NormAttn + ".weight"),
                NormAttnB = r.ReadFloat32(p + n.NormAttn + ".bias"),
                QW = AsrWeight.Load(r, p + n.AttnQ + ".weight"),
                KW = AsrWeight.Load(r, p + n.AttnK + ".weight"),
                VW = AsrWeight.Load(r, p + n.AttnV + ".weight"),
                OutW = AsrWeight.Load(r, p + n.AttnOut + ".weight"),
                PosW = AsrWeight.Load(r, p + n.AttnPos + ".weight"),
                QB = ReadBias(r, p + n.AttnQ + ".bias"),
                KB = ReadBias(r, p + n.AttnK + ".bias"),
                VB = ReadBias(r, p + n.AttnV + ".bias"),
                OutB = ReadBias(r, p + n.AttnOut + ".bias"),
                PosBiasU = r.ReadFloat32(p + n.PosBiasU),
                PosBiasV = r.ReadFloat32(p + n.PosBiasV),
                NormConvW = r.ReadFloat32(p + n.NormConv + ".weight"),
                NormConvB = r.ReadFloat32(p + n.NormConv + ".bias"),
                ConvPw1W = AsrWeight.Load(r, p + n.ConvPw1 + ".weight"),
                ConvPw1B = ReadBias(r, p + n.ConvPw1 + ".bias"),
                ConvDwW = r.ReadFloat32(p + n.ConvDepthwise + ".weight"),
                ConvDwB = ReadBias(r, p + n.ConvDepthwise + ".bias"),
                ConvNormW = convNormW,
                ConvNormB = convNormB,
                ConvPw2W = AsrWeight.Load(r, p + n.ConvPw2 + ".weight"),
                ConvPw2B = ReadBias(r, p + n.ConvPw2 + ".bias"),
                NormFf2W = r.ReadFloat32(p + n.NormFf2 + ".weight"),
                NormFf2B = r.ReadFloat32(p + n.NormFf2 + ".bias"),
                Ff2W1 = AsrWeight.Load(r, p + n.Ff2 + ".linear1.weight"),
                Ff2W2 = AsrWeight.Load(r, p + n.Ff2 + ".linear2.weight"),
                Ff2B1 = ReadBias(r, p + n.Ff2 + ".linear1.bias"),
                Ff2B2 = ReadBias(r, p + n.Ff2 + ".linear2.bias"),
                NormOutW = r.ReadFloat32(p + n.NormOut + ".weight"),
                NormOutB = r.ReadFloat32(p + n.NormOut + ".bias"),
            };
        }

        private static float[]? ReadBias(GgufTensorReader r, string name) =>
            r.TryGetInfo(name, out _) ? r.ReadFloat32(name) : null;
    }

    internal sealed record PromptWeights(AsrWeight W0, float[] B0, AsrWeight W2, float[] B2)
    {
        public static PromptWeights Load(GgufTensorReader r) => new(
            AsrWeight.Load(r, "prompt_kernel.0.weight"), r.ReadFloat32("prompt_kernel.0.bias"),
            AsrWeight.Load(r, "prompt_kernel.2.weight"), r.ReadFloat32("prompt_kernel.2.bias"));
    }

    internal sealed class DecoderWeights
    {
        public required float[] Embed { get; init; }
        public required AsrWeight[] Wih { get; init; }
        public required AsrWeight[] Whh { get; init; }
        public required float[][] Bih { get; init; }
        public required float[][] Bhh { get; init; }
        public required AsrWeight JointEncW { get; init; }
        public required float[] JointEncB { get; init; }
        public required AsrWeight JointPredW { get; init; }
        public required float[] JointPredB { get; init; }
        public required AsrWeight JointOutW { get; init; }
        public required float[] JointOutB { get; init; }
        public AsrWeight? CtcW { get; init; }
        public float[]? CtcB { get; init; }

        public static DecoderWeights Load(GgufTensorReader r, ConformerAsrConfig cfg)
        {
            AsrTensorNames n = cfg.Names;
            int layers = Math.Max(1, cfg.PredLayers);
            var wih = new AsrWeight[layers];
            var whh = new AsrWeight[layers];
            var bih = new float[layers][];
            var bhh = new float[layers][];
            for (int l = 0; l < layers; l++)
            {
                wih[l] = AsrWeight.Load(r, n.LstmWih(l));
                whh[l] = AsrWeight.Load(r, n.LstmWhh(l));
                if (n.SingleLstmBias)
                {
                    bih[l] = r.ReadFloat32(n.LstmSingleBias(l));
                    bhh[l] = new float[4 * cfg.PredHidden];
                }
                else
                {
                    bih[l] = r.ReadFloat32(n.LstmBih(l));
                    bhh[l] = r.ReadFloat32(n.LstmBhh(l));
                }
            }

            return new DecoderWeights
            {
                Embed = r.ReadFloat32(n.Embed),
                Wih = wih,
                Whh = whh,
                Bih = bih,
                Bhh = bhh,
                JointEncW = AsrWeight.Load(r, n.JointEncWeight),
                JointEncB = r.ReadFloat32(n.JointEncBias),
                JointPredW = AsrWeight.Load(r, n.JointPredWeight),
                JointPredB = r.ReadFloat32(n.JointPredBias),
                JointOutW = AsrWeight.Load(r, n.JointOutWeight),
                JointOutB = r.ReadFloat32(n.JointOutBias),
                CtcW = cfg.HasCtc && cfg.HeadType != AsrHeadType.Ctc
                    ? AsrWeight.Load(r, n.CtcWeight) : null,
                CtcB = cfg.HasCtc && cfg.HeadType != AsrHeadType.Ctc
                    ? r.ReadFloat32(n.CtcBias) : null,
            };
        }
    }
}

