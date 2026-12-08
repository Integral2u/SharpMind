using SharpMind.Model.Format;

namespace SharpMind.Model.Audio;

/// <summary>
/// Native Silero VAD v6.2 (and the compatible v5 layout) running straight from
/// its GGUF: an STFT frontend, four conv encoder blocks, one LSTM cell and a
/// sigmoid head, producing one speech probability per 32 ms frame.
/// <para>
/// The geometry and weight names follow whisper.cpp's Silero conversion, which
/// the <c>silero-vad-v6.2-F32.gguf</c> asset uses. The instance keeps the
/// recurrent state and the 64-sample context between frames, so feed frames in
/// order; <see cref="Reset"/> starts a new stream.
/// </para>
/// </summary>
public sealed class SileroVad : IDisposable
{
    /// <summary>Samples per scored frame (32 ms at 16 kHz).</summary>
    public const int FrameSamples = 512;

    private const float Hysteresis = 0.15f;

    private readonly GgufTensorReader _reader;
    private readonly string _path;
    private readonly float[] _basis;        // [2 * n_bins][n_fft]
    private readonly float[][] _convW;      // [OC][IC][K]
    private readonly float[][] _convB;      // [OC]
    private readonly int[] _channels;       // [n_bins, c1, c2, c3, c4]
    private readonly int[] _strides;        // per encoder layer
    private readonly int[] _timeSteps;      // entering each layer
    private readonly float[] _lstmWih;      // [4H][H]
    private readonly float[] _lstmWhh;      // [4H][H]
    private readonly float[] _lstmB;        // [4H] = bias_ih + bias_hh
    private readonly float[] _headW;        // [H]
    private readonly float _headB;

    private readonly int _sampleRate;
    private readonly int _nFft;
    private readonly int _hop;
    private readonly int _contextSamples;
    private readonly int _reflectPad;
    private readonly int _hidden;
    private readonly int _nBins;
    private readonly int _nBinsPad;
    private readonly int _chunk;
    private readonly int _padded;

    // Stream state and scratch, reused per frame.
    private readonly float[] _context;
    private readonly float[] _chunkBuffer;
    private readonly float[] _window;
    private readonly float[] _magnitude;
    private readonly float[] _gates;
    private readonly float[] _hiddenState;
    private readonly float[] _cellState;
    private float[] _layerA = [];
    private float[] _layerB = [];

    private bool _disposed;

    public SileroVad(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        _path = Path.GetFullPath(modelPath);
        _reader = new GgufTensorReader(modelPath);
        try
        {
            ModelMetaData meta = _reader.Meta;
            string architecture = meta.GetString("general.architecture");
            if (!architecture.Equals("silero_vad", StringComparison.OrdinalIgnoreCase))
                throw new NotSupportedException(
                    $"not a Silero VAD GGUF (general.architecture is '{architecture}')");

            _sampleRate = (int)meta.GetLong("stt.frontend.sample_rate", 16_000);
            _nFft = (int)meta.GetLong("stt.frontend.n_fft", 256);
            _hop = (int)meta.GetLong("stt.frontend.hop_length", 128);
            int frameSamples = (int)meta.GetLong("stt.vad.frame_samples", FrameSamples);
            _contextSamples = (int)meta.GetLong("stt.silero_vad.context_samples", 64);
            _reflectPad = (int)meta.GetLong("stt.silero_vad.reflect_pad", 64);
            _hidden = (int)meta.GetLong("stt.silero_vad.lstm_hidden", 128);
            _channels = ReadInts(meta, "stt.silero_vad.encoder_channels");
            _strides = ReadInts(meta, "stt.silero_vad.encoder_strides");

            if (_sampleRate != 16_000)
                throw new NotSupportedException($"Silero VAD expects 16 kHz audio, not {_sampleRate} Hz.");
            if (frameSamples != FrameSamples)
                throw new NotSupportedException($"unexpected Silero frame size {frameSamples}.");
            if (_channels.Length != _strides.Length + 1)
                throw new InvalidDataException("encoder_channels and encoder_strides disagree.");

            _nBins = _nFft / 2 + 1;
            _nBinsPad = (_nBins + 7) / 8 * 8;
            _chunk = _contextSamples + frameSamples;
            _padded = _chunk + _reflectPad;

            _timeSteps = new int[_channels.Length];
            _timeSteps[0] = (_padded - _nFft) / _hop + 1;
            for (int i = 0; i < _strides.Length; i++)
                _timeSteps[i + 1] = (_timeSteps[i] + 2 - 3) / _strides[i] + 1;
            if (_timeSteps[^1] != 1)
                throw new InvalidDataException("Silero VAD encoder must end on one time step.");

            _basis = _reader.ReadFloat32("frontend.stft_basis");
            if (_basis.Length != 2 * _nBins * _nFft)
                throw new InvalidDataException("unexpected STFT basis shape.");

            _convW = new float[_strides.Length][];
            _convB = new float[_strides.Length][];
            for (int i = 0; i < _strides.Length; i++)
            {
                _convW[i] = _reader.ReadFloat32($"enc.{i}.conv.weight");
                _convB[i] = _reader.ReadFloat32($"enc.{i}.conv.bias");
                int outChannels = _channels[i + 1];
                if (_convW[i].Length != 3 * _channels[i] * outChannels)
                    throw new InvalidDataException($"unexpected enc.{i} conv shape.");
            }

            _lstmWih = _reader.ReadFloat32("lstm.weight_ih");
            _lstmWhh = _reader.ReadFloat32("lstm.weight_hh");
            float[] biasIh = _reader.ReadFloat32("lstm.bias_ih");
            float[] biasHh = _reader.ReadFloat32("lstm.bias_hh");
            _headW = _reader.ReadFloat32("head.weight");
            _headB = _reader.ReadFloat32("head.bias")[0];
            if (_lstmWih.Length != 4 * _hidden * _hidden ||
                _lstmWhh.Length != 4 * _hidden * _hidden ||
                biasIh.Length != 4 * _hidden || biasHh.Length != 4 * _hidden ||
                _headW.Length != _hidden)
                throw new InvalidDataException("unexpected Silero VAD decoder shape.");

            _lstmB = new float[biasIh.Length];
            for (int i = 0; i < _lstmB.Length; i++) _lstmB[i] = biasIh[i] + biasHh[i];

            int scratch = Math.Max(1, _timeSteps[0] * _nBinsPad);
            _context = new float[_contextSamples];
            _chunkBuffer = new float[_padded];
            _window = new float[_nFft];
            _magnitude = new float[scratch];
            _gates = new float[4 * _hidden];
            _hiddenState = new float[_hidden];
            _cellState = new float[_hidden];
            _layerA = new float[scratch];
            _layerB = new float[scratch];
        }
        catch
        {
            _reader.Dispose();
            throw;
        }
    }

    /// <summary>Input rate; always 16 kHz.</summary>
    public int SampleRate => _sampleRate;

    /// <summary>Samples consumed per probability.</summary>
    public int FrameSize => _sampleRate * 32 / 1000;

    /// <summary>Seconds represented by one probability.</summary>
    public double SecondsPerFrame => FrameSize / (double)_sampleRate;

    /// <summary>True when the file carries the Silero VAD tensors.</summary>
    public static bool IsVadGguf(string path)
    {
        try
        {
            using var reader = new GgufTensorReader(path);
            return reader.Meta.GetString("general.architecture")
                       .Equals("silero_vad", StringComparison.OrdinalIgnoreCase) &&
                   reader.TryGetInfo("frontend.stft_basis", out _);
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Looks for a Silero GGUF next to <paramref name="speechModelPath"/>, then
    /// at <c>SHARPMIND_VAD</c>. Returns null when nothing is installed.
    /// </summary>
    public static string? FindModel(string speechModelPath)
    {
        string? explicitPath = Environment.GetEnvironmentVariable("SHARPMIND_VAD");
        if (!string.IsNullOrWhiteSpace(explicitPath) && File.Exists(explicitPath))
            return Path.GetFullPath(explicitPath);

        string? directory = Path.GetDirectoryName(Path.GetFullPath(speechModelPath));
        if (string.IsNullOrEmpty(directory) || !Directory.Exists(directory)) return null;

        var roots = new List<string> { directory };
        string? parent = Path.GetDirectoryName(directory.TrimEnd(Path.DirectorySeparatorChar));
        if (!string.IsNullOrEmpty(parent) && !string.Equals(parent, directory, StringComparison.OrdinalIgnoreCase))
            roots.Add(parent);

        foreach (string root in roots)
        {
            string? found = Directory.EnumerateFiles(root, "silero-vad*.gguf", SearchOption.TopDirectoryOnly)
                .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
                .FirstOrDefault();
            if (found is not null) return found;
        }
        return null;
    }

    /// <summary>Opens the VAD beside a speech model; null when not installed.</summary>
    public static SileroVad? TryOpenNextTo(string speechModelPath)
    {
        string? path = FindModel(speechModelPath);
        if (path is null) return null;
        try
        {
            return new SileroVad(path);
        }
        catch (Exception ex) when (ex is NotSupportedException or InvalidDataException or IOException)
        {
            return null;
        }
    }

    /// <summary>A second instance over the same file, with independent stream state.</summary>
    public SileroVad Fork() => new(_path);

    /// <summary>Clears the recurrent state and the frame context.</summary>
    public void Reset()
    {
        Array.Clear(_hiddenState);
        Array.Clear(_cellState);
        Array.Clear(_context);
    }

    /// <summary>
    /// Scores consecutive 512-sample frames. The last partial frame is zero
    /// padded. Advances the stream state; call <see cref="Reset"/> first for a
    /// new stream.
    /// </summary>
    public float[] Score(ReadOnlySpan<float> samples)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (samples.Length == 0) return [];

        int frames = (samples.Length + FrameSize - 1) / FrameSize;
        var probabilities = new float[frames];
        var frame = new float[FrameSize];
        for (int f = 0; f < frames; f++)
        {
            int offset = f * FrameSize;
            int count = Math.Min(FrameSize, samples.Length - offset);
            samples.Slice(offset, count).CopyTo(frame);
            if (count < FrameSize) Array.Clear(frame, count, FrameSize - count);
            probabilities[f] = ScoreFrame(frame);
        }
        return probabilities;
    }

    /// <summary>
    /// Runs voice-activity detection over the samples and returns speech runs.
    /// Resets the recurrent state first, so the result does not depend on prior
    /// calls.
    /// </summary>
    public IReadOnlyList<VadSegment> DetectSpeech(ReadOnlySpan<float> samples, VadOptions? options = null)
    {
        options ??= new VadOptions();
        Reset();

        float[] probabilities = Score(samples);
        if (probabilities.Length == 0) return [];

        double frameSeconds = SecondsPerFrame;
        int minSpeech = Math.Max(1, (int)Math.Ceiling(options.MinSpeechMs / 1000.0 / frameSeconds));
        int minSilence = Math.Max(1, (int)Math.Ceiling(options.MinSilenceMs / 1000.0 / frameSeconds));
        int pad = Math.Max(0, (int)Math.Round(options.SpeechPadMs / 1000.0 / frameSeconds));

        var runs = new List<(int Start, int End)>();
        int start = -1;
        int silence = 0;
        for (int i = 0; i < probabilities.Length; i++)
        {
            float probability = probabilities[i];
            if (start < 0)
            {
                if (probability >= options.Threshold)
                {
                    start = i;
                    silence = 0;
                }
                continue;
            }

            if (probability < options.Threshold - Hysteresis)
            {
                silence++;
                if (silence >= minSilence)
                {
                    int end = i - silence + 1;
                    if (end - start >= minSpeech) runs.Add((start, end));
                    start = -1;
                    silence = 0;
                }
            }
            else
            {
                silence = 0;
            }
        }
        if (start >= 0 && probabilities.Length - start >= minSpeech)
            runs.Add((start, probabilities.Length));

        if (runs.Count == 0) return [];

        var merged = new List<(int Start, int End)>();
        foreach ((int runStart, int runEnd) in runs)
        {
            int paddedStart = Math.Max(0, runStart - pad);
            int paddedEnd = Math.Min(probabilities.Length, runEnd + pad);
            if (merged.Count > 0 && paddedStart <= merged[^1].End)
            {
                (int previousStart, int previousEnd) = merged[^1];
                merged[^1] = (previousStart, Math.Max(previousEnd, paddedEnd));
            }
            else
            {
                merged.Add((paddedStart, paddedEnd));
            }
        }

        double audioSeconds = samples.Length / (double)_sampleRate;
        var segments = new List<VadSegment>(merged.Count);
        foreach ((int runStart, int runEnd) in merged)
        {
            double startSeconds = runStart * frameSeconds;
            double endSeconds = Math.Min(audioSeconds, runEnd * frameSeconds);
            if (endSeconds > startSeconds)
                segments.Add(new VadSegment(startSeconds, endSeconds));
        }
        return segments;
    }

    /// <summary>
    /// Scores one frame of exactly <see cref="FrameSamples"/> samples and
    /// advances the recurrent state.
    /// </summary>
    public float ScoreFrame(ReadOnlySpan<float> frame)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (frame.Length != FrameSize)
            throw new ArgumentException($"a VAD frame is {FrameSize} samples", nameof(frame));

        BuildWindows(frame);
        ComputeMagnitudes();
        Span<float> encoded = _layerB.AsSpan(0, _channels[^1]);
        Encode(encoded);
        return Decode(encoded);
    }

    private void BuildWindows(ReadOnlySpan<float> frame)
    {
        // chunk = [context | frame], then torch-style right reflect padding.
        _context.CopyTo(_chunkBuffer.AsSpan(0, _contextSamples));
        frame.CopyTo(_chunkBuffer.AsSpan(_contextSamples, FrameSize));
        for (int j = 0; j < _reflectPad; j++)
            _chunkBuffer[_chunk + j] = _chunkBuffer[_chunk - 2 - j];
        frame.Slice(FrameSize - _contextSamples, _contextSamples)
            .CopyTo(_context);
    }

    private void ComputeMagnitudes()
    {
        int nFft = _nFft;
        int half = _nBins;
        for (int t = 0; t < _timeSteps[0]; t++)
        {
            _chunkBuffer.AsSpan(t * _hop, nFft).CopyTo(_window);
            int rowBase = t * _nBinsPad;
            for (int k = 0; k < half; k++)
            {
                float re = Dot(_basis.AsSpan(k * nFft, nFft), _window);
                float im = Dot(_basis.AsSpan((half + k) * nFft, nFft), _window);
                _magnitude[rowBase + k] = MathF.Sqrt(re * re + im * im);
            }
            // The padding bins stay zero; layer 0 never reads them.
            for (int k = half; k < _nBinsPad; k++) _magnitude[rowBase + k] = 0;
        }
    }

    private void Encode(Span<float> output)
    {
        // Layer 0 reads the padded magnitude; later layers read the previous
        // layer's [t][C] buffer. Alternate the two layer buffers.
        float[] input = _layerA;
        float[] next = _layerB;
        input.AsSpan(0, _timeSteps[0] * _nBinsPad).Clear();
        _magnitude.AsSpan(0, _timeSteps[0] * _nBinsPad).CopyTo(input);

        for (int layer = 0; layer < _strides.Length; layer++)
        {
            int inChannels = _channels[layer];
            int inPad = layer == 0 ? _nBinsPad : inChannels;
            int outChannels = _channels[layer + 1];
            int tIn = _timeSteps[layer];
            int tOut = _timeSteps[layer + 1];
            int stride = _strides[layer];
            float[] weights = _convW[layer];
            float[] bias = _convB[layer];

            next.AsSpan(0, tOut * outChannels).Clear();
            for (int to = 0; to < tOut; to++)
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    float sum = bias[oc];
                    for (int k = 0; k < 3; k++)
                    {
                        int ti = to * stride + k - 1;
                        if (ti < 0 || ti >= tIn) continue;
                        int inputBase = ti * inPad;
                        int weightBase = (oc * inChannels) * 3 + k;
                        for (int ic = 0; ic < inChannels; ic++)
                            sum += input[inputBase + ic] * weights[weightBase + ic * 3];
                    }
                    next[to * outChannels + oc] = sum > 0 ? sum : 0;
                }
            }

            (input, next) = (next, input);
        }

        input.AsSpan(0, _channels[^1]).CopyTo(output);
    }

    private float Decode(ReadOnlySpan<float> encoded)
    {
        int hidden = _hidden;
        int gates = 4 * hidden;

        for (int g = 0; g < gates; g++)
        {
            float sum = _lstmB[g];
            int row = g * hidden;
            for (int j = 0; j < hidden; j++)
                sum += _lstmWih[row + j] * encoded[j] + _lstmWhh[row + j] * _hiddenState[j];
            _gates[g] = sum;
        }

        float logit = _headB;
        for (int j = 0; j < hidden; j++)
        {
            float inputGate = Sigmoid(_gates[j]);
            float forgetGate = Sigmoid(_gates[hidden + j]);
            float cellGate = MathF.Tanh(_gates[2 * hidden + j]);
            float outputGate = Sigmoid(_gates[3 * hidden + j]);
            _cellState[j] = forgetGate * _cellState[j] + inputGate * cellGate;
            _hiddenState[j] = outputGate * MathF.Tanh(_cellState[j]);
            float relu = _hiddenState[j] > 0 ? _hiddenState[j] : 0;
            logit += _headW[j] * relu;
        }
        return Sigmoid(logit);
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static int[] ReadInts(ModelMetaData meta, string key)
    {
        KvPair? pair = meta.KvPairs.FirstOrDefault(p => p.Key == key);
        return pair?.Value as int[]
            ?? throw new InvalidDataException($"Silero VAD metadata is missing an int array: {key}");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _reader.Dispose();
    }
}
