using System.Numerics;
using System.Text;
using SharpMind.Model.Audio;
using SharpMind.Model.Format;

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
    private readonly DecoderWeights _decoder;

    public ConformerAsrRuntime(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        _reader = new GgufTensorReader(modelPath);
        try
        {
            _cfg = ConformerAsrConfig.Load(_reader.Meta);
            if (!_cfg.IsAsrGguf(_reader.Meta))
                throw new NotSupportedException("Not a conformer ASR GGUF (general.architecture != asr).");
            if (_cfg.DModel != 1024 || _cfg.NumHeads != 8 || _cfg.ConvKernel != 9)
                throw new NotSupportedException(
                    $"Unsupported conformer geometry d_model={_cfg.DModel}, heads={_cfg.NumHeads}, conv={_cfg.ConvKernel}.");

            _melFilterbank = _reader.ReadFloat32("preprocessor.fb");
            _posTable = _reader.ReadFloat32("encoder.pos_enc.pe");
            _pre = PreEncodeWeights.Load(_reader);
            _blocks = new BlockWeights[_cfg.NumLayers];
            for (int i = 0; i < _blocks.Length; i++) _blocks[i] = BlockWeights.Load(_reader, i);
            _prompt = _cfg.HasPrompt ? PromptWeights.Load(_reader) : null;
            _decoder = DecoderWeights.Load(_reader, _cfg);

            Check(_decoder.Embed, (long)_cfg.VocabSize * _cfg.PredEmbedDim, "decoder embed");
            CheckWeight(_decoder.JointEncW, _cfg.DModel, _cfg.JointDim, "joint enc");
            CheckWeight(_decoder.JointPredW, _cfg.PredHidden, _cfg.JointDim, "joint pred");
            CheckWeight(_decoder.JointOutW, _cfg.JointDim, _cfg.JointOutputs, "joint out");
            CheckWeight(_decoder.Lstm0Wih, _cfg.PredEmbedDim, 4 * _cfg.PredHidden, "lstm0 ih");
            CheckWeight(_decoder.Lstm0Whh, _cfg.PredHidden, 4 * _cfg.PredHidden, "lstm0 hh");
            CheckWeight(_decoder.Lstm1Wih, _cfg.PredHidden, 4 * _cfg.PredHidden, "lstm1 ih");
            CheckWeight(_decoder.Lstm1Whh, _cfg.PredHidden, 4 * _cfg.PredHidden, "lstm1 hh");
            CheckWeight(_pre.OutW, _cfg.SubsamplingChannels * PreEncodeBins(_cfg), _cfg.DModel, "pre_encode out");
        }
        catch
        {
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
        if (!_cfg.CacheSupported || _cfg.ContextStyle != AsrContextStyle.ChunkedLimited)
            throw new NotSupportedException(
                "This checkpoint is an offline conformer (full attention); use Transcribe instead of streaming.");
        return new AsrStreamingSession(this, language, groupChunks);
    }

    internal PreEncodeWeights PreEncodeWeightsCore => _pre;
    internal BlockWeights[] BlockWeightsCore => _blocks;
    internal DecoderWeights DecoderWeightsCore => _decoder;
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
        int[] tokens = Decode(prompted, frames, maxNewTokens, cancellationToken);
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
        int[] tokens = Decode(prompted, frames, maxNewTokens, cancellationToken, tokenFrames);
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

    public string TranscribeWav(string path, string language = "English",
        int maxNewTokens = 256, CancellationToken cancellationToken = default)
        => Transcribe(WavFile.ReadMono(path, _cfg.SampleRate), language, maxNewTokens, cancellationToken);

    public string TranscribeWav(ReadOnlySpan<byte> wav, string language = "English",
        int maxNewTokens = 256, CancellationToken cancellationToken = default)
    {
        using var stream = new MemoryStream(wav.ToArray(), writable: false);
        return Transcribe(WavFile.ReadMono(stream, _cfg.SampleRate), language, maxNewTokens, cancellationToken);
    }

    public void Dispose()
    {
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
        yield return _decoder.Lstm0Wih;
        yield return _decoder.Lstm0Whh;
        yield return _decoder.Lstm1Wih;
        yield return _decoder.Lstm1Whh;
        yield return _decoder.JointEncW;
        yield return _decoder.JointPredW;
        yield return _decoder.JointOutW;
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
        (x, f, h) = Conv2D(x, f, h, c, _pre.Conv0W, 256, 3, 2, pad, _pre.Conv0B, true, causal);
        (x, f, h) = DepthwiseConv2D(x, f, h, c = 256, _pre.Conv2W, 3, 2, pad, _pre.Conv2B, false, causal);
        (x, f, h) = Conv2D(x, f, h, c, _pre.Conv3W, 256, 1, 1, 0, _pre.Conv3B, true, causal);
        (x, f, h) = DepthwiseConv2D(x, f, h, c, _pre.Conv5W, 3, 2, pad, _pre.Conv5B, false, causal);
        (x, f, h) = Conv2D(x, f, h, c, _pre.Conv6W, 256, 1, 1, 0, _pre.Conv6B, true, causal);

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
        Linear(b.Ff1W1, tmp, t, null, ffn);
        for (int i = 0; i < ffn.Length; i++) ffn[i] = Silu(ffn[i]);
        var ffn2 = new float[t * d];
        Linear(b.Ff1W2, ffn, t, null, ffn2);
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
        Linear(b.Ff2W1, tmp, t, null, ffn);
        for (int i = 0; i < ffn.Length; i++) ffn[i] = Silu(ffn[i]);
        Linear(b.Ff2W2, ffn, t, null, ffn2);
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
        Linear(b.QW, x, t, null, q);
        Linear(b.KW, x, t, null, k);
        Linear(b.VW, x, t, null, v);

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
        Linear(b.OutW, output, t, null, projected);
        return projected;
    }

    private float[] ConvModule(float[] x, int t, BlockWeights b)
    {
        int d = _cfg.DModel;
        var pw1 = new float[t * 2 * d];
        Linear(b.ConvPw1W, x, t, null, pw1);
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
                double sum = 0;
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
        Linear(b.ConvPw2W, norm, t, null, pw2);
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

        var hidden = new float[t * 2048];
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
        private readonly float[] _h0, _c0, _h1, _c1;
        private readonly float[] _emb, _gates, _recurrent;
        public float[] Hidden => _h1;

        public PredictorState(ConformerAsrConfig cfg, DecoderWeights w)
        {
            _cfg = cfg;
            _w = w;
            int p = cfg.PredHidden;
            _h0 = new float[p]; _c0 = new float[p];
            _h1 = new float[p]; _c1 = new float[p];
            _emb = new float[cfg.PredEmbedDim];
            _gates = new float[4 * p];
            _recurrent = new float[4 * p];
        }

        public void Step(int token)
        {
            int e = _cfg.PredEmbedDim, p = _cfg.PredHidden;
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

            LstmLayer(_emb, _h0, _c0, 0);
            LstmLayer(_h0, _h1, _c1, 1);
        }

        private void LstmLayer(float[] input, float[] h, float[] c, int layer)
        {
            int p = _cfg.PredHidden, four = 4 * p;
            AsrWeight wih = layer == 0 ? _w.Lstm0Wih : _w.Lstm1Wih;
            AsrWeight whh = layer == 0 ? _w.Lstm0Whh : _w.Lstm1Whh;
            float[] bih = layer == 0 ? _w.Lstm0Bih : _w.Lstm1Bih;
            float[] bhh = layer == 0 ? _w.Lstm0Bhh : _w.Lstm1Bhh;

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
        public static PreEncodeWeights Load(GgufTensorReader r) => new(
            r.ReadFloat32("encoder.pre_encode.conv.0.weight"), r.ReadFloat32("encoder.pre_encode.conv.0.bias"),
            r.ReadFloat32("encoder.pre_encode.conv.2.weight"), r.ReadFloat32("encoder.pre_encode.conv.2.bias"),
            r.ReadFloat32("encoder.pre_encode.conv.3.weight"), r.ReadFloat32("encoder.pre_encode.conv.3.bias"),
            r.ReadFloat32("encoder.pre_encode.conv.5.weight"), r.ReadFloat32("encoder.pre_encode.conv.5.bias"),
            r.ReadFloat32("encoder.pre_encode.conv.6.weight"), r.ReadFloat32("encoder.pre_encode.conv.6.bias"),
            AsrWeight.Load(r, "encoder.pre_encode.out.weight"), r.ReadFloat32("encoder.pre_encode.out.bias"));
    }

    internal sealed record BlockWeights(
        float[] NormFf1W, float[] NormFf1B, AsrWeight Ff1W1, AsrWeight Ff1W2,
        float[] NormAttnW, float[] NormAttnB, AsrWeight QW, AsrWeight KW, AsrWeight VW,
        AsrWeight OutW, AsrWeight PosW, float[] PosBiasU, float[] PosBiasV,
        float[] NormConvW, float[] NormConvB, AsrWeight ConvPw1W, float[] ConvDwW,
        float[] ConvNormW, float[] ConvNormB, AsrWeight ConvPw2W,
        float[] NormFf2W, float[] NormFf2B, AsrWeight Ff2W1, AsrWeight Ff2W2,
        float[] NormOutW, float[] NormOutB)
    {
        public static BlockWeights Load(GgufTensorReader r, int i)
        {
            string p = $"encoder.layers.{i}.";
            // The conv module's norm tensors are named batch_norm either way;
            // for the batch_norm variant the running stats must be fused into a
            // per-channel affine (NeMo eval mode) before the runtime multiplies.
            float[] convNormW = r.ReadFloat32(p + "conv.batch_norm.weight");
            float[] convNormB = r.ReadFloat32(p + "conv.batch_norm.bias");
            if (r.TryGetInfo(p + "conv.batch_norm.running_mean", out _))
            {
                float[] mean = r.ReadFloat32(p + "conv.batch_norm.running_mean");
                float[] variance = r.ReadFloat32(p + "conv.batch_norm.running_var");
                for (int c = 0; c < convNormW.Length; c++)
                {
                    convNormW[c] /= MathF.Sqrt(variance[c] + 1e-5f);
                    convNormB[c] -= mean[c] * convNormW[c];
                }
            }
            return new BlockWeights(
                r.ReadFloat32(p + "norm_feed_forward1.weight"), r.ReadFloat32(p + "norm_feed_forward1.bias"),
                AsrWeight.Load(r, p + "feed_forward1.linear1.weight"),
                AsrWeight.Load(r, p + "feed_forward1.linear2.weight"),
                r.ReadFloat32(p + "norm_self_att.weight"), r.ReadFloat32(p + "norm_self_att.bias"),
                AsrWeight.Load(r, p + "self_attn.linear_q.weight"),
                AsrWeight.Load(r, p + "self_attn.linear_k.weight"),
                AsrWeight.Load(r, p + "self_attn.linear_v.weight"),
                AsrWeight.Load(r, p + "self_attn.linear_out.weight"),
                AsrWeight.Load(r, p + "self_attn.linear_pos.weight"),
                r.ReadFloat32(p + "self_attn.pos_bias_u"), r.ReadFloat32(p + "self_attn.pos_bias_v"),
                r.ReadFloat32(p + "norm_conv.weight"), r.ReadFloat32(p + "norm_conv.bias"),
                AsrWeight.Load(r, p + "conv.pointwise_conv1.weight"),
                r.ReadFloat32(p + "conv.depthwise_conv.weight"),
                convNormW, convNormB,
                AsrWeight.Load(r, p + "conv.pointwise_conv2.weight"),
                r.ReadFloat32(p + "norm_feed_forward2.weight"), r.ReadFloat32(p + "norm_feed_forward2.bias"),
                AsrWeight.Load(r, p + "feed_forward2.linear1.weight"),
                AsrWeight.Load(r, p + "feed_forward2.linear2.weight"),
                r.ReadFloat32(p + "norm_out.weight"), r.ReadFloat32(p + "norm_out.bias"));
        }
    }

    internal sealed record PromptWeights(AsrWeight W0, float[] B0, AsrWeight W2, float[] B2)
    {
        public static PromptWeights Load(GgufTensorReader r) => new(
            AsrWeight.Load(r, "prompt_kernel.0.weight"), r.ReadFloat32("prompt_kernel.0.bias"),
            AsrWeight.Load(r, "prompt_kernel.2.weight"), r.ReadFloat32("prompt_kernel.2.bias"));
    }

    internal sealed record DecoderWeights(
        float[] Embed,
        AsrWeight Lstm0Wih, AsrWeight Lstm0Whh, float[] Lstm0Bih, float[] Lstm0Bhh,
        AsrWeight Lstm1Wih, AsrWeight Lstm1Whh, float[] Lstm1Bih, float[] Lstm1Bhh,
        AsrWeight JointEncW, float[] JointEncB, AsrWeight JointPredW, float[] JointPredB,
        AsrWeight JointOutW, float[] JointOutB)
    {
        public static DecoderWeights Load(GgufTensorReader r, ConformerAsrConfig cfg) => new(
            r.ReadFloat32("decoder.prediction.embed.weight"),
            AsrWeight.Load(r, "decoder.prediction.dec_rnn.lstm.ih_l0.weight"),
            AsrWeight.Load(r, "decoder.prediction.dec_rnn.lstm.hh_l0.weight"),
            r.ReadFloat32("decoder.prediction.dec_rnn.lstm.ih_l0.bias"),
            r.ReadFloat32("decoder.prediction.dec_rnn.lstm.hh_l0.bias"),
            AsrWeight.Load(r, "decoder.prediction.dec_rnn.lstm.ih_l1.weight"),
            AsrWeight.Load(r, "decoder.prediction.dec_rnn.lstm.hh_l1.weight"),
            r.ReadFloat32("decoder.prediction.dec_rnn.lstm.ih_l1.bias"),
            r.ReadFloat32("decoder.prediction.dec_rnn.lstm.hh_l1.bias"),
            AsrWeight.Load(r, "joint.enc.weight"), r.ReadFloat32("joint.enc.bias"),
            AsrWeight.Load(r, "joint.pred.weight"), r.ReadFloat32("joint.pred.bias"),
            AsrWeight.Load(r, "joint.joint_net.2.weight"), r.ReadFloat32("joint.joint_net.2.bias"));
    }
}

