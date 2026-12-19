using System.Numerics;
using SharpMind.Model.Audio;

namespace SharpMind.Model.Asr;

/// <summary>
/// Cache-aware streaming session for <see cref="ConformerAsrRuntime"/>. Audio is
/// fed incrementally; each step encodes one or more 320 ms chunks (4 encoder
/// frames each) against the previous 56 frames held in per-layer K/V caches and
/// carries the RNNT predictor state, so cost and memory stay bounded regardless
/// of how long the stream runs.
/// <para>
/// This is the checkpoint's native mode. The offline path uses the same
/// [56, 3] attention window and the chunk grid is aligned to it, so streamed
/// and single-shot transcripts agree apart from small numerical drift; the
/// tail is replayed with the model's trained right-context silence at
/// <see cref="Complete"/> so the last words are not lost. The session is not
/// thread-safe: feed one stream from one thread.
/// </para>
/// </summary>
public sealed class AsrStreamingSession : IDisposable
{
    /// <summary>Mel frames consumed per 320 ms chunk (8x subsampling x 4 frames).</summary>
    private const int MelFramesPerChunk = 32;

    /// <summary>Mel frames prepended as pre-encode history (NeMo's cache size).</summary>
    private const int PreEncodeCacheFrames = 9;

    /// <summary>Pre-encoded frames regenerated from the history and discarded.</summary>
    private const int DropExtraPreEncoded = 2;

    private readonly ConformerAsrRuntime _runtime;
    private readonly ConformerAsrConfig _cfg;
    private readonly int _promptId;
    private readonly int _advanceMel;
    private readonly int _rightEdgeMargin;
    private readonly int _leftContext;
    private readonly int _layerCount;

    private readonly StreamLayerCache[] _layers;
    private readonly Dictionary<int, float[][]> _posProjection = [];
    private readonly Scratch _scratch;

    private readonly List<int> _tokens = [];
    private readonly List<int> _tokenFrames = [];
    private List<AsrWord>? _words;
    private int _wordsTokenCount = -1;
    private readonly ConformerAsrRuntime.PredictorState _predictor;
    private readonly float[] _encProj;
    private readonly float[] _predProj;
    private readonly float[] _joined;
    private readonly float[] _logits;

    private float[] _pcm = new float[1 << 15];
    private int _pcmLength;
    private long _pcmStartSample;
    private long _melConsumed;
    private int _channelLength;
    private bool _firstChunk = true;
    private bool _completed;
    private bool _disposed;

    private readonly float[] _vadFrame = new float[SileroVad.FrameSamples];
    private int _vadFill;
    private bool _hadSpeech;
    private bool _inLongSilence;
    private double _silenceSeconds;
    private SileroVad? _vad;
    private bool _ownsVad;

    internal AsrStreamingSession(ConformerAsrRuntime runtime, string language, int groupChunks)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        ArgumentOutOfRangeException.ThrowIfLessThan(groupChunks, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(groupChunks, 4);

        _runtime = runtime;
        _cfg = runtime.Config;
        _promptId = _cfg.ResolvePrompt(language);
        Language = language;
        GroupChunks = groupChunks;
        _advanceMel = MelFramesPerChunk * groupChunks;
        _rightEdgeMargin = (_cfg.NFft / 2 + _cfg.HopLength - 1) / _cfg.HopLength;
        _leftContext = _cfg.LeftContext;
        _layerCount = _cfg.NumLayers;

        if (_cfg.ConvNorm != AsrConvNormType.LayerNorm || !_cfg.CausalBlockConv)
            throw new NotSupportedException(
                "Streaming supports the causal layer-norm convolution variant only.");

        int tMax = 4 * groupChunks + 8;
        _layers = new StreamLayerCache[_layerCount];
        for (int i = 0; i < _layerCount; i++)
            _layers[i] = new StreamLayerCache(_leftContext, _cfg.ConvKernel - 1, _cfg.DModel);
        _scratch = new Scratch(tMax, _leftContext + tMax, _cfg.DModel, _cfg.FfnDim, _cfg.DModel / _cfg.NumHeads);

        _predictor = new ConformerAsrRuntime.PredictorState(_cfg, runtime.DecoderWeightsCore);
        _predictor.Step(-1);

        _encProj = new float[_cfg.JointDim];
        _predProj = new float[_cfg.JointDim];
        _joined = new float[_cfg.JointDim];
        _logits = new float[_cfg.VocabSize];
        if (runtime.Vad is not null)
        {
            // Each stream scores independently; the runtime's VAD may serve
            // another stream or a batch call at the same time.
            _vad = runtime.Vad.Fork();
            _ownsVad = true;
        }
    }

    /// <summary>Language hint this session was started with.</summary>
    public string Language { get; }

    /// <summary>
    /// VAD used to gate silent chunks. Starts as a fork of the runtime's VAD
    /// (attached from a Silero GGUF beside the model); null disables gating.
    /// </summary>
    public SileroVad? Vad
    {
        get => _vad;
        set
        {
            if (ReferenceEquals(_vad, value)) return;
            if (_ownsVad) _vad?.Dispose();
            _vad = value;
            _ownsVad = false;
        }
    }

    /// <summary>Gate decoding on silence and reset the predictor after a long pause.</summary>
    public bool VadEnabled { get; set; } = true;

    /// <summary>Threshold and timing knobs for the streaming VAD pass.</summary>
    public VadOptions VadOptions { get; set; } = new();

    /// <summary>Silence after which the predictor is reset so it cannot carry context across a pause.</summary>
    public double SilenceResetSeconds { get; set; } = 2.0;

    /// <summary>True when the whole stream held no detected speech.</summary>
    public bool NoSpeech => VadEnabled && Vad is not null && !_hadSpeech;

    /// <summary>320 ms chunks encoded per step (1 = lowest latency).</summary>
    public int GroupChunks { get; }

    /// <summary>Encoder frames emitted per step once past the first chunk.</summary>
    public int FramesPerStep => 4 * GroupChunks;

    /// <summary>Transcript of everything decoded so far.</summary>
    public string Text => ConformerAsrRuntime.Detokenize(_tokens, _cfg.Vocab);

    /// <summary>Tokens decoded so far.</summary>
    public IReadOnlyList<int> Tokens => _tokens;

    /// <summary>
    /// Decoded words with their audio spans. Greedy RNNT emission is final, so
    /// this list only ever grows: a host can commit every word it has seen.
    /// </summary>
    public IReadOnlyList<AsrWord> Words
    {
        get
        {
            if (_words is null || _wordsTokenCount != _tokens.Count)
            {
                _words = AsrWordBuilder.Build(_tokens, _tokenFrames, _cfg.Vocab, SecondsPerFrame);
                _wordsTokenCount = _tokens.Count;
            }
            return _words;
        }
    }

    /// <summary>Seconds of audio the encoder has consumed.</summary>
    public double CommittedSeconds => _melConsumed * _cfg.HopLength / (double)_cfg.SampleRate;

    /// <summary>Audio seconds represented by one encoder frame (80 ms here).</summary>
    public double SecondsPerFrame => _cfg.HopLength * _cfg.SubsamplingFactor / (double)_cfg.SampleRate;

    /// <summary>Encoder frames the stream has advanced through.</summary>
    public int EncodedFrames { get; private set; }

    /// <summary>Most recent chunk's encoder output, [frames, d_model] (diagnostics).</summary>
    internal float[]? LastEncoding { get; private set; }

    /// <summary>When set, each chunk clones its encoder output into <see cref="LastEncoding"/>.</summary>
    internal bool CaptureEncoding { get; set; }

    /// <summary>When set, accumulates time per chunk phase (pre-encode, blocks, prompt, decode).</summary>
    internal bool Profile { get; set; }

    /// <summary>Phase totals in seconds when <see cref="Profile"/> is set.</summary>
    internal double[] ProfileSeconds { get; } = new double[8];

    /// <summary>Frame count of <see cref="LastEncoding"/>.</summary>
    internal int LastEncodingFrames { get; private set; }

    /// <summary>
    /// Appends 16 kHz mono samples and encodes every chunk that now has enough
    /// audio. Returns <see cref="Text"/>, which may be unchanged.
    /// </summary>
    public string Accept(ReadOnlySpan<float> samples)
    {
        ThrowIfCompleted();
        if (samples.Length > 0)
        {
            TrackVad(samples);
            EnsurePcmCapacity(_pcmLength + samples.Length);
            samples.CopyTo(_pcm.AsSpan(_pcmLength));
            _pcmLength += samples.Length;
        }
        Pump(final: false);
        return Text;
    }

    /// <summary>
    /// Flushes the tail (including a partial chunk) and closes the session.
    /// </summary>
    public string Complete()
    {
        ThrowIfCompleted();
        Pump(final: true);
        _completed = true;
        if (NoSpeech)
        {
            // The stream only ever held silence; drop anything the joint emitted.
            _tokens.Clear();
            _tokenFrames.Clear();
            _words = null;
            _wordsTokenCount = -1;
        }
        return Text;
    }

    public void Dispose()
    {
        _disposed = true;
        _completed = true;
        if (_ownsVad)
        {
            _vad?.Dispose();
            _ownsVad = false;
        }
        _vad = null;
    }

    private void ThrowIfCompleted()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_completed)
            throw new InvalidOperationException("The streaming session has already been completed.");
    }

    private void EnsurePcmCapacity(int required)
    {
        if (required <= _pcm.Length) return;
        int size = _pcm.Length;
        while (size < required) size *= 2;
        Array.Resize(ref _pcm, size);
    }

    private void Pump(bool final)
    {
        if (_pcmLength == 0) return;

        float[] mel = AsrMel.Compute(_pcm.AsSpan(0, _pcmLength), _cfg.MelOptions, _runtime.MelFilterbank);
        int melFrames = mel.Length / _cfg.NumMels;
        long startFrame = _pcmStartSample / _cfg.HopLength;
        long available = startFrame + melFrames;

        if (final)
        {
            // The checkpoint emits its last tokens in the lookahead frame, so
            // render the tail with the trained right context (silence) and stop
            // at the frame count the offline encoder would produce.
            long expected = CausalFrameCount((int)available);
            int needed = (int)(expected - EncodedFrames);
            long remaining = available - _melConsumed;
            if (needed > 0 && remaining >= 0)
            {
                bool first = _firstChunk;
                int prepend = first ? 0 : PreEncodeCacheFrames;
                int drop = first ? 0 : DropExtraPreEncoded;
                EmitChunk(mel, startFrame, available, prepend,
                    (int)remaining + 2 * MelFramesPerChunk, drop, trimTail: 0, limit: needed + _cfg.RightContext);
                _melConsumed += remaining;
                _firstChunk = false;
            }
            TrimPcm();
            return;
        }

        while (true)
        {
            long remaining = available - _melConsumed;
            if (remaining < _advanceMel + _rightEdgeMargin) break;

            bool first = _firstChunk;
            int prepend = first ? 0 : PreEncodeCacheFrames;
            int drop = first ? 0 : DropExtraPreEncoded;
            // The first pre-encode carries one extra edge frame; drop it so the
            // chunk grid matches the offline [0..3], [4..7], ... grid.
            EmitChunk(mel, startFrame, available, prepend, _advanceMel, drop,
                trimTail: first ? 1 : 0, limit: 0);
            _melConsumed += _advanceMel;
            _firstChunk = false;
        }

        TrimPcm();
    }

    internal static int CausalFrameCount(int melFrames)
    {
        int frames = melFrames;
        for (int i = 0; i < 3; i++) frames = frames / 2 + 1;
        return frames;
    }

    private void EmitChunk(float[] mel, long startFrame, long available, int prepend, int take,
        int drop, int trimTail, int limit)
    {
        int mels = _cfg.NumMels;
        int fed = prepend + take;
        var chunk = new float[fed * mels];
        for (int m = 0; m < mels; m++)
        {
            for (int h = 0; h < prepend; h++)
            {
                long absolute = _melConsumed - prepend + h;
                chunk[h * mels + m] = absolute < 0 || absolute >= available
                    ? 0f
                    : mel[(int)(absolute - startFrame) * mels + m];
            }
            for (int n = 0; n < take; n++)
            {
                long absolute = _melConsumed + n;
                chunk[(prepend + n) * mels + m] = absolute >= available
                    ? 0f
                    : mel[(int)(absolute - startFrame) * mels + m];
            }
        }

        ProcessChunk(chunk, fed, drop, trimTail, limit);
    }

    private void ProcessChunk(float[] melChunk, int melFrames, int drop, int trimTail, int limit)
    {
        int d = _cfg.DModel;
        long t0 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        float[] pre = _runtime.PreEncode(melChunk, melFrames);
        long t1 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        int t = pre.Length / d - drop - trimTail;
        if (limit > 0 && t > limit) t = limit;
        if (t <= 0) return;
        if (t > _scratch.MaxFrames)
            throw new InvalidOperationException(
                $"Streaming chunk of {t} frames exceeds the {_scratch.MaxFrames}-frame scratch.");

        var x = new float[t * d];
        Array.Copy(pre, (long)drop * d, x, 0, x.Length);

        int tVirtual = _leftContext + t;
        float[][] pos = GetPositionProjection(t, tVirtual);
        for (int i = 0; i < _layerCount; i++)
            x = StreamBlock(x, t, _runtime.BlockWeightsCore[i], _layers[i], pos[i], tVirtual);

        if (CaptureEncoding)
        {
            LastEncoding = (float[])x.Clone();
            LastEncodingFrames = t;
        }

        long t2 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        float[] prompted = _runtime.ApplyPrompt(x, t, _promptId);
        long t3 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        if (!VadSaysSilence())
            DecodeFrames(prompted, t);
        if (Profile)
        {
            long t4 = System.Diagnostics.Stopwatch.GetTimestamp();
            ProfileSeconds[0] += System.Diagnostics.Stopwatch.GetElapsedTime(t0, t1).TotalSeconds;
            ProfileSeconds[1] += System.Diagnostics.Stopwatch.GetElapsedTime(t1, t2).TotalSeconds;
            ProfileSeconds[2] += System.Diagnostics.Stopwatch.GetElapsedTime(t2, t3).TotalSeconds;
            ProfileSeconds[3] += System.Diagnostics.Stopwatch.GetElapsedTime(t3, t4).TotalSeconds;
        }

        _channelLength = Math.Min(_leftContext, _channelLength + t);
        EncodedFrames += t;
    }

    /// <summary>
    /// Scores the newly accepted audio in 512-sample VAD frames. Silence is
    /// tracked separately from the encoder so the decoder can be gated without
    /// disturbing the cache-aware chunk grid.
    /// </summary>
    private void TrackVad(ReadOnlySpan<float> samples)
    {
        SileroVad? vad = Vad;
        if (!VadEnabled || vad is null) return;

        int offset = 0;
        while (offset < samples.Length)
        {
            int take = Math.Min(SileroVad.FrameSamples - _vadFill, samples.Length - offset);
            samples.Slice(offset, take).CopyTo(_vadFrame.AsSpan(_vadFill));
            _vadFill += take;
            offset += take;
            if (_vadFill < SileroVad.FrameSamples) break;

            float probability = vad.ScoreFrame(_vadFrame);
            _vadFill = 0;
            if (probability >= VadOptions.Threshold)
            {
                _hadSpeech = true;
                _inLongSilence = false;
                _silenceSeconds = 0;
            }
            else if (_hadSpeech)
            {
                _silenceSeconds += SileroVad.FrameSamples / (double)vad.SampleRate;
                if (!_inLongSilence && _silenceSeconds >= SilenceResetSeconds)
                {
                    // Do not let the predictor carry the last phrase across a pause.
                    _inLongSilence = true;
                    _predictor.Reset();
                    _predictor.Step(-1);
                }
            }
        }
    }

    private bool VadSaysSilence() =>
        VadEnabled && Vad is not null &&
        (!_hadSpeech || _inLongSilence || _silenceSeconds >= 0.5);

    /// <summary>
    /// Relative-position projection for a chunk geometry, memoised per pos_len
    /// like the reference (<c>ensure_pos_proj_cache</c>): two or three
    /// geometries per stream, never per chunk.
    /// </summary>
    private float[][] GetPositionProjection(int t, int tVirtual)
    {
        int d = _cfg.DModel;
        int posLen = tVirtual + t - 1;
        if (_posProjection.TryGetValue(posLen, out float[][]? cached)) return cached;

        float[] table = _runtime.PosTableCore;
        int tableRows = table.Length / d;
        int center = tableRows / 2;
        int startRow = center - (tVirtual - 1);
        if (startRow < 0 || startRow + posLen > tableRows)
            throw new InvalidOperationException(
                $"Streaming geometry needs {posLen} position rows outside the {tableRows}-row table.");

        var rows = new float[posLen * d];
        Array.Copy(table, (long)startRow * d, rows, 0, rows.Length);

        var projected = new float[_layerCount][];
        for (int i = 0; i < _layerCount; i++)
        {
            projected[i] = new float[posLen * d];
            ConformerAsrRuntime.Linear(_runtime.BlockWeightsCore[i].PosW, rows, posLen, null, projected[i]);
        }

        _posProjection[posLen] = projected;
        return projected;
    }

    private float[] StreamBlock(float[] x, int t, ConformerAsrRuntime.BlockWeights b,
        StreamLayerCache cache, float[] pos, int tVirtual)
    {
        int d = _cfg.DModel;
        Scratch s = _scratch;
        int length = t * d;

        long b0 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        // FF1 (half residual).
        ConformerAsrRuntime.LayerNorm(x, t, d, b.NormFf1W, b.NormFf1B, s.Norm);
        ConformerAsrRuntime.Linear(b.Ff1W1, s.Norm, t, null, s.Ffn);
        for (int i = 0; i < t * _cfg.FfnDim; i++) s.Ffn[i] = ConformerAsrRuntime.Silu(s.Ffn[i]);
        ConformerAsrRuntime.Linear(b.Ff1W2, s.Ffn, t, null, s.Proj);
        for (int i = 0; i < length; i++) x[i] += 0.5f * s.Proj[i];
        long b1 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        // Relative-position attention over the cached window plus this chunk.
        ConformerAsrRuntime.LayerNorm(x, t, d, b.NormAttnW, b.NormAttnB, s.Norm);
        ConformerAsrRuntime.Linear(b.QW, s.Norm, t, null, s.Q);
        ConformerAsrRuntime.Linear(b.KW, s.Norm, t, null, s.KeyNew);
        ConformerAsrRuntime.Linear(b.VW, s.Norm, t, null, s.ValueNew);

        Array.Copy(cache.Key, 0, s.Keys, 0, _leftContext * d);
        Array.Copy(s.KeyNew, 0, s.Keys, _leftContext * d, length);
        Array.Copy(cache.Value, 0, s.Values, 0, _leftContext * d);
        Array.Copy(s.ValueNew, 0, s.Values, _leftContext * d, length);

        Attention(s.Q, t, b, s.Keys, s.Values, tVirtual, pos, s.Attn);

        ConformerAsrRuntime.Linear(b.OutW, s.Attn, t, null, s.Proj);
        for (int i = 0; i < length; i++) x[i] += s.Proj[i];

        Rotate(cache.Key, s.KeyNew, t, d);
        Rotate(cache.Value, s.ValueNew, t, d);
        long b2 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        // Convolution module with the last (kernel-1) post-GLU frames cached.
        ConformerAsrRuntime.LayerNorm(x, t, d, b.NormConvW, b.NormConvB, s.Norm);
        ConformerAsrRuntime.Linear(b.ConvPw1W, s.Norm, t, null, s.Pw1);
        for (int ti = 0; ti < t; ti++)
            for (int di = 0; di < d; di++)
                s.Glu[ti * d + di] = s.Pw1[ti * 2 * d + di]
                    * ConformerAsrRuntime.Sigmoid(s.Pw1[ti * 2 * d + d + di]);

        ConvModule(s.Glu, t, b, cache.Conv);
        for (int i = 0; i < length; i++) x[i] += s.Conv[i];
        long b3 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        // FF2 (half residual) and the block norm.
        ConformerAsrRuntime.LayerNorm(x, t, d, b.NormFf2W, b.NormFf2B, s.Norm);
        ConformerAsrRuntime.Linear(b.Ff2W1, s.Norm, t, null, s.Ffn);
        for (int i = 0; i < t * _cfg.FfnDim; i++) s.Ffn[i] = ConformerAsrRuntime.Silu(s.Ffn[i]);
        ConformerAsrRuntime.Linear(b.Ff2W2, s.Ffn, t, null, s.Proj);
        for (int i = 0; i < length; i++) x[i] += 0.5f * s.Proj[i];

        ConformerAsrRuntime.LayerNorm(x, t, d, b.NormOutW, b.NormOutB, s.Norm);
        Array.Copy(s.Norm, x, length);
        if (Profile)
        {
            long b4 = System.Diagnostics.Stopwatch.GetTimestamp();
            ProfileSeconds[4] += System.Diagnostics.Stopwatch.GetElapsedTime(b0, b1).TotalSeconds;
            ProfileSeconds[5] += System.Diagnostics.Stopwatch.GetElapsedTime(b1, b2).TotalSeconds;
            ProfileSeconds[6] += System.Diagnostics.Stopwatch.GetElapsedTime(b2, b3).TotalSeconds;
            ProfileSeconds[7] += System.Diagnostics.Stopwatch.GetElapsedTime(b3, b4).TotalSeconds;
        }
        return x;
    }

    private void Attention(float[] q, int t, ConformerAsrRuntime.BlockWeights b,
        float[] keys, float[] values, int tVirtual, float[] pos, float[] output)
    {
        int d = _cfg.DModel;
        int heads = _cfg.NumHeads;
        int headDim = d / heads;
        int chunk = _cfg.RightContext + 1;
        int leftChunks = _leftContext / chunk;
        int unfilled = _leftContext - _channelLength;
        float scale = 1f / MathF.Sqrt(headDim);

        Array.Clear(output, 0, t * d);
        Scratch s = _scratch;
        float[] scores = s.Scores;
        float[] weights = s.Weights;
        float[] qu = s.QueryU;
        float[] qv = s.QueryV;

        for (int h = 0; h < heads; h++)
        {
            int offset = h * headDim;
            for (int qi = 0; qi < t; qi++)
            {
                int virtualQuery = _leftContext + qi;
                int queryChunk = virtualQuery / chunk;
                int firstKey = Math.Max(0, queryChunk - leftChunks) * chunk;
                int lastKey = (queryChunk + 1) * chunk;

                for (int di = 0; di < headDim; di++)
                {
                    float value = q[qi * d + offset + di];
                    qu[di] = value + b.PosBiasU[offset + di];
                    qv[di] = value + b.PosBiasV[offset + di];
                }

                float max = float.NegativeInfinity;
                for (int k = 0; k < tVirtual; k++)
                {
                    if (k < firstKey || k >= lastKey || k < unfilled)
                    {
                        scores[k] = float.NegativeInfinity;
                        continue;
                    }

                    int row = k - qi + t - 1;
                    float score = (Dot(qu, keys, k * d + offset, headDim)
                                 + Dot(qv, pos, row * d + offset, headDim)) * scale;
                    scores[k] = score;
                    if (score > max) max = score;
                }

                double sum = 0;
                for (int k = 0; k < tVirtual; k++)
                {
                    if (scores[k] == float.NegativeInfinity) { weights[k] = 0f; continue; }
                    float weight = MathF.Exp(scores[k] - max);
                    weights[k] = weight;
                    sum += weight;
                }
                if (sum <= 0) continue;

                float inverse = (float)(1.0 / sum);
                for (int k = 0; k < tVirtual; k++)
                {
                    float weight = weights[k] * inverse;
                    if (weight == 0f) continue;
                    int valueOffset = k * d + offset;
                    for (int di = 0; di < headDim; di++)
                        output[qi * d + offset + di] += weight * values[valueOffset + di];
                }
            }
        }
    }

    private void ConvModule(float[] glu, int t, ConformerAsrRuntime.BlockWeights b, float[] convCache)
    {
        int d = _cfg.DModel;
        int kernel = _cfg.ConvKernel;
        int cacheFrames = kernel - 1;
        Scratch s = _scratch;

        // out[i] = sum_k cat[i + k] * w[k], cat = [cache; glu].
        for (int ti = 0; ti < t; ti++)
            for (int di = 0; di < d; di++)
            {
                double sum = 0;
                for (int ki = 0; ki < kernel; ki++)
                {
                    int index = ti + ki;
                    float value = index < cacheFrames
                        ? convCache[index * d + di]
                        : glu[(index - cacheFrames) * d + di];
                    sum += value * b.ConvDwW[di * kernel + ki];
                }
                s.Depthwise[ti * d + di] = (float)sum;
            }

        ConformerAsrRuntime.LayerNorm(s.Depthwise, t, d, b.ConvNormW, b.ConvNormB, s.Norm);
        for (int i = 0; i < t * d; i++) s.Norm[i] = ConformerAsrRuntime.Silu(s.Norm[i]);
        ConformerAsrRuntime.Linear(b.ConvPw2W, s.Norm, t, null, s.Conv);

        if (t >= cacheFrames)
        {
            Array.Copy(glu, (t - cacheFrames) * d, convCache, 0, cacheFrames * d);
        }
        else
        {
            Array.Copy(convCache, t * d, convCache, 0, (cacheFrames - t) * d);
            Array.Copy(glu, 0, convCache, (cacheFrames - t) * d, t * d);
        }
    }

    private void Rotate(float[] cache, float[] fresh, int t, int d)
    {
        int left = _leftContext;
        if (t >= left)
        {
            Array.Copy(fresh, (t - left) * d, cache, 0, left * d);
        }
        else
        {
            Array.Copy(cache, t * d, cache, 0, (left - t) * d);
            Array.Copy(fresh, 0, cache, (left - t) * d, t * d);
        }
    }

    private void DecodeFrames(float[] prompted, int t)
    {
        int d = _cfg.DModel;
        ConformerAsrRuntime.DecoderWeights decoder = _runtime.DecoderWeightsCore;
        for (int ti = 0; ti < t; ti++)
        {
            ConformerAsrRuntime.LinearAt(decoder.JointEncW, prompted, ti * d, decoder.JointEncB, _encProj);
            for (int step = 0; step < _cfg.MaxSymbolsPerStep; step++)
            {
                ConformerAsrRuntime.Linear(decoder.JointPredW, _predictor.Hidden, 1, decoder.JointPredB, _predProj);
                for (int i = 0; i < _joined.Length; i++)
                    _joined[i] = MathF.Max(0f, _encProj[i] + _predProj[i]);
                ConformerAsrRuntime.Linear(decoder.JointOutW, _joined, 1, decoder.JointOutB, _logits);

                int best = 0;
                float bestValue = _logits[0];
                for (int i = 1; i < _logits.Length; i++)
                    if (_logits[i] > bestValue) { bestValue = _logits[i]; best = i; }

                if (best == _cfg.BlankId) break;
                _tokens.Add(best);
                _tokenFrames.Add(EncodedFrames + ti);
                _predictor.Step(best);
            }
        }
    }

    private void TrimPcm()
    {
        int prepend = _firstChunk ? 0 : PreEncodeCacheFrames;
        long earliestFrame = _melConsumed - prepend;
        long earliestSample = earliestFrame * _cfg.HopLength - _cfg.NFft / 2;
        long excess = earliestSample - _pcmStartSample;
        if (excess <= 0) return;

        long drop = excess / _cfg.HopLength * _cfg.HopLength;
        if (drop <= 0 || drop > _pcmLength) return;

        Array.Copy(_pcm, (int)drop, _pcm, 0, _pcmLength - (int)drop);
        _pcmLength -= (int)drop;
        _pcmStartSample += drop;
    }

    private static float Dot(float[] a, float[] b, int bOffset, int count)
    {
        int width = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int i = 0;
        for (; i <= count - width; i += width)
            acc += new Vector<float>(a, i) * new Vector<float>(b, bOffset + i);

        float sum = Vector.Dot(acc, Vector<float>.One);
        for (; i < count; i++) sum += a[i] * b[bOffset + i];
        return sum;
    }

    private sealed class StreamLayerCache
    {
        public readonly float[] Key;
        public readonly float[] Value;
        public readonly float[] Conv;

        public StreamLayerCache(int leftContext, int convCacheFrames, int dModel)
        {
            Key = new float[leftContext * dModel];
            Value = new float[leftContext * dModel];
            Conv = new float[convCacheFrames * dModel];
        }
    }

    private sealed class Scratch
    {
        public readonly int MaxFrames;
        public readonly float[] Norm;
        public readonly float[] Ffn;
        public readonly float[] Proj;
        public readonly float[] Q;
        public readonly float[] KeyNew;
        public readonly float[] ValueNew;
        public readonly float[] Attn;
        public readonly float[] Keys;
        public readonly float[] Values;
        public readonly float[] Pw1;
        public readonly float[] Glu;
        public readonly float[] Depthwise;
        public readonly float[] Conv;
        public readonly float[] Scores;
        public readonly float[] Weights;
        public readonly float[] QueryU;
        public readonly float[] QueryV;

        public Scratch(int maxFrames, int maxVirtual, int dModel, int ffnDim, int headDim)
        {
            MaxFrames = maxFrames;
            Norm = new float[maxFrames * dModel];
            Ffn = new float[maxFrames * ffnDim];
            Proj = new float[maxFrames * dModel];
            Q = new float[maxFrames * dModel];
            KeyNew = new float[maxFrames * dModel];
            ValueNew = new float[maxFrames * dModel];
            Attn = new float[maxFrames * dModel];
            Keys = new float[maxVirtual * dModel];
            Values = new float[maxVirtual * dModel];
            Pw1 = new float[maxFrames * 2 * dModel];
            Glu = new float[maxFrames * dModel];
            Depthwise = new float[maxFrames * dModel];
            Conv = new float[maxFrames * dModel];
            Scores = new float[maxVirtual];
            Weights = new float[maxVirtual];
            QueryU = new float[headDim];
            QueryV = new float[headDim];
        }
    }
}
