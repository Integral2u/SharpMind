using SharpMind.Model.Format;

namespace SharpMind.Model.Asr;

/// <summary>
/// Qwen3-ASR audio encoder from the model's <c>mmproj</c>: three stride-2
/// Conv2d layers, a flatten+linear projection, sinusoidal positions, 18
/// bidirectional self-attention blocks, then the two-layer projector that maps
/// 896-wide encoder states to the 1024-wide decoder space.
/// </summary>
internal sealed class Qwen3AsrEncoder : IDisposable
{
    private const int Kernel = 3;

    private readonly GgufTensorReader _reader;
    private readonly Conv _conv1;
    private readonly Conv _conv2;
    private readonly Conv _conv3;
    private readonly float[] _convOut;      // [dModel][downsampleHidden * freqOut]
    private readonly float[] _position;     // [maxPositions][dModel]
    private readonly Block[] _blocks;
    private readonly float[] _postLnW;
    private readonly float[] _postLnB;
    private readonly float[] _mlp1W;
    private readonly float[] _mlp1B;
    private readonly float[] _mlp2W;
    private readonly float[] _mlp2B;

    public Qwen3AsrEncoder(string projectorPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(projectorPath);
        _reader = new GgufTensorReader(projectorPath);
        try
        {
            ModelMetaData meta = _reader.Meta;
            string projector = meta.GetString("clip.audio.projector_type");
            if (!projector.Equals("qwen3a", StringComparison.OrdinalIgnoreCase))
                throw new NotSupportedException(
                    $"not a Qwen3-ASR projector (projector_type is '{projector}')");

            NumMelBins = (int)meta.GetLong("clip.audio.num_mel_bins", WhisperMel.NumMels);
            DModel = (int)meta.GetLong("clip.audio.embedding_length", 896);
            NumLayers = (int)meta.GetLong("clip.audio.block_count", 18);
            NumHeads = (int)meta.GetLong("clip.audio.attention.head_count", 14);
            FfnDim = (int)meta.GetLong("clip.audio.feed_forward_length", 3584);
            OutputDim = (int)meta.GetLong("clip.audio.projection_dim", 1024);
            LayerNormEps = meta.GetFloat("clip.audio.attention.layer_norm_epsilon", 1e-5f);
            DownsampleHidden = 480;
            NWindow = (int)meta.GetLong("clip.audio.n_window", 50);
            if (NWindow <= 0) NWindow = 50;

            if (NumMelBins != WhisperMel.NumMels)
                throw new NotSupportedException(
                    $"Qwen3-ASR expects {WhisperMel.NumMels} mel bins, projector says {NumMelBins}.");
            if (DModel % NumHeads != 0)
                throw new InvalidDataException("encoder d_model is not divisible by its head count.");
            HeadDim = DModel / NumHeads;

            _conv1 = ReadConv("a.conv2d.1.weight", "a.conv2d.1.bias", 1, DownsampleHidden);
            _conv2 = ReadConv("a.conv2d.2.weight", "a.conv2d.2.bias", DownsampleHidden, DownsampleHidden);
            _conv3 = ReadConv("a.conv2d.3.weight", "a.conv2d.3.bias", DownsampleHidden, DownsampleHidden);

            int convOutIn = DownsampleHidden * (NumMelBins / 2 / 2 / 2);
            _convOut = ReadMatrix("a.conv_out.weight", DModel, convOutIn);
            _position = _reader.ReadFloat32("a.position_embd.weight");
            if (_position.Length % DModel != 0)
                throw new InvalidDataException("unexpected encoder position table shape.");
            MaxPositions = _position.Length / DModel;

            _blocks = new Block[NumLayers];
            for (int i = 0; i < NumLayers; i++)
                _blocks[i] = ReadBlock(i);

            _postLnW = _reader.ReadFloat32("a.post_ln.weight");
            _postLnB = _reader.ReadFloat32("a.post_ln.bias");
            _mlp1W = ReadMatrix("mm.a.mlp.1.weight", DModel, DModel);
            _mlp1B = _reader.ReadFloat32("mm.a.mlp.1.bias");
            _mlp2W = ReadMatrix("mm.a.mlp.2.weight", OutputDim, DModel);
            _mlp2B = _reader.ReadFloat32("mm.a.mlp.2.bias");
        }
        catch
        {
            _reader.Dispose();
            throw;
        }
    }

    public int NumMelBins { get; }
    public int DModel { get; }
    public int NumLayers { get; }
    public int NumHeads { get; }
    public int HeadDim { get; }
    public int FfnDim { get; }
    public int OutputDim { get; }
    public int DownsampleHidden { get; }
    public int NWindow { get; }
    public int MelPerChunk => NWindow * 2;
    public int FramesPerChunk => AfterCnn(MelPerChunk);
    public int MaxPositions { get; }
    public float LayerNormEps { get; }

    public static bool IsQwen3AsrProjector(string path)
    {
        try
        {
            using var reader = new GgufTensorReader(path);
            return reader.Meta.GetString("clip.audio.projector_type")
                       .Equals("qwen3a", StringComparison.OrdinalIgnoreCase) &&
                   reader.TryGetInfo("a.conv2d.1.weight", out _);
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Encoder frames per mel frame count (three stride-2 convs).</summary>
    public static int AfterCnn(int melFrames) => (melFrames + 7) / 8;

    /// <summary>Mel length after STFT for the given sample count.</summary>
    public static int MelFramesForSamples(int sampleCount) => WhisperMel.FrameCount(sampleCount);

    /// <summary>Encoder rows the decoder prompt will consume for this clip.</summary>
    public int EncodeFramesForSamples(int sampleCount) =>
        EncodedFrames(MelFramesForSamples(sampleCount));

    public int EncodedFrames(int melFrames)
    {
        if (melFrames <= 0) return 0;
        int chunks = (melFrames + MelPerChunk - 1) / MelPerChunk;
        int last = melFrames - (chunks - 1) * MelPerChunk;
        if (last == 0) last = MelPerChunk;
        return (chunks - 1) * FramesPerChunk + AfterCnn(last);
    }

    /// <summary>Runs the encoder over 16 kHz mono samples; returns [rows, OutputDim].</summary>
    public float[] Encode(ReadOnlySpan<float> samples, CancellationToken cancellationToken = default)
    {
        float[] mel = WhisperMel.Compute(samples);
        int melFrames = mel.Length / NumMelBins;
        return EncodeMel(mel, melFrames, cancellationToken);
    }

    public float[] EncodeMel(float[] mel, int melFrames, CancellationToken cancellationToken = default)
    {
        if (melFrames <= 0) return [];

        int chunks = (melFrames + MelPerChunk - 1) / MelPerChunk;
        int lastReal = melFrames - (chunks - 1) * MelPerChunk;
        if (lastReal == 0) lastReal = MelPerChunk;

        int rows = (chunks - 1) * FramesPerChunk + AfterCnn(lastReal);
        var x = new float[(long)rows * DModel];
        int height1 = (NumMelBins + 1) / 2, width1 = (MelPerChunk + 1) / 2;
        int height2 = (height1 + 1) / 2, width2 = (width1 + 1) / 2;
        int height3 = (height2 + 1) / 2, width3 = (width2 + 1) / 2;
        if (width3 != FramesPerChunk)
            throw new InvalidDataException("encoder geometry does not match the window metadata.");
        int freqOut = height3;

        var chunkInput = new float[NumMelBins * MelPerChunk];
        var conv1Out = new float[DownsampleHidden * height1 * width1];
        var conv2Out = new float[DownsampleHidden * height2 * width2];
        var conv3Out = new float[DownsampleHidden * height3 * width3];
        var flat = new float[FramesPerChunk * DownsampleHidden * freqOut];
        var projected = new float[FramesPerChunk * DModel];

        int writeRow = 0;
        for (int chunk = 0; chunk < chunks; chunk++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int real = chunk == chunks - 1 ? lastReal : MelPerChunk;
            Array.Clear(chunkInput);
            for (int t = 0; t < real; t++)
            {
                int source = (chunk * MelPerChunk + t) * NumMelBins;
                for (int m = 0; m < NumMelBins; m++)
                    chunkInput[m * MelPerChunk + t] = mel[source + m];
            }

            ConvForward(_conv1, chunkInput, NumMelBins, MelPerChunk, conv1Out);
            ConvForward(_conv2, conv1Out, height1, width1, conv2Out);
            ConvForward(_conv3, conv2Out, height2, width2, conv3Out);

            for (int t = 0; t < FramesPerChunk; t++)
            {
                for (int c = 0; c < DownsampleHidden; c++)
                    for (int f = 0; f < freqOut; f++)
                        flat[t * (DownsampleHidden * freqOut) + c * freqOut + f] =
                            conv3Out[(c * freqOut + f) * FramesPerChunk + t];
            }

            int inDim = DownsampleHidden * freqOut;
            Parallel.For(0, FramesPerChunk, t =>
            {
                int rowBase = t * DModel;
                for (int o = 0; o < DModel; o++)
                {
                    float sum = 0;
                    int weightBase = o * inDim;
                    int inputBase = t * inDim;
                    for (int i = 0; i < inDim; i++)
                        sum += _convOut[weightBase + i] * flat[inputBase + i];
                    projected[rowBase + o] = sum + _position[rowBase + o];
                }
            });

            int take = Math.Min(FramesPerChunk, rows - writeRow);
            Array.Copy(projected, 0, x, (long)writeRow * DModel, (long)take * DModel);
            writeRow += take;
        }

        RunBlocks(x, rows, cancellationToken);

        var output = new float[(long)rows * OutputDim];
        var hidden = new float[DModel];
        var mlp = new float[DModel];
        for (int r = 0; r < rows; r++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int rowBase = r * DModel;
            Array.Copy(x, rowBase, hidden, 0, DModel);
            LayerNorm(hidden, _postLnW, _postLnB, DModel, LayerNormEps);

            Linear(hidden, 0, _mlp1W, _mlp1B, mlp, 0, DModel, DModel);
            Gelu(mlp);
            Linear(mlp, 0, _mlp2W, _mlp2B, output, r * OutputDim, DModel, OutputDim);
        }

        return output;
    }

    private void RunBlocks(float[] x, int rows, CancellationToken cancellationToken)
    {
        int size = rows * DModel;
        var norm = new float[size];
        var q = new float[size];
        var k = new float[size];
        var v = new float[size];
        var attn = new float[size];
        var ffnUp = new float[rows * FfnDim];
        var scores = new float[(long)NumHeads * rows * rows];

        foreach (Block block in _blocks)
        {
            cancellationToken.ThrowIfCancellationRequested();

            for (int r = 0; r < rows; r++)
            {
                int baseIndex = r * DModel;
                Array.Copy(x, baseIndex, norm, baseIndex, DModel);
                LayerNorm(norm.AsSpan(baseIndex, DModel), block.Ln1W, block.Ln1B, DModel, LayerNormEps);
                Linear(norm, baseIndex, block.QW, block.QB, q, baseIndex, DModel, DModel);
                Linear(norm, baseIndex, block.KW, block.KB, k, baseIndex, DModel, DModel);
                Linear(norm, baseIndex, block.VW, block.VB, v, baseIndex, DModel, DModel);
            }

            float scale = 1f / MathF.Sqrt(HeadDim);
            Parallel.For(0, NumHeads, head =>
            {
                int headBase = head * HeadDim;
                int scoreHead = head * rows * rows;
                var headOut = new float[HeadDim];
                for (int i = 0; i < rows; i++)
                {
                    int scoreBase = scoreHead + i * rows;
                    float max = float.MinValue;
                    for (int j = 0; j < rows; j++)
                    {
                        float sum = 0;
                        int left = i * DModel + headBase;
                        int right = j * DModel + headBase;
                        for (int d = 0; d < HeadDim; d++)
                            sum += q[left + d] * k[right + d];
                        sum *= scale;
                        scores[scoreBase + j] = sum;
                        if (sum > max) max = sum;
                    }

                    float total = 0;
                    for (int j = 0; j < rows; j++)
                    {
                        float value = MathF.Exp(scores[scoreBase + j] - max);
                        scores[scoreBase + j] = value;
                        total += value;
                    }
                    float inverse = 1f / total;

                    int outBase = i * DModel + headBase;
                    Array.Clear(headOut);
                    for (int j = 0; j < rows; j++)
                    {
                        float weight = scores[scoreBase + j] * inverse;
                        int valueBase = j * DModel + headBase;
                        for (int d = 0; d < HeadDim; d++)
                            headOut[d] += weight * v[valueBase + d];
                    }
                    for (int d = 0; d < HeadDim; d++)
                        attn[outBase + d] = headOut[d];
                }
            });

            for (int r = 0; r < rows; r++)
            {
                int baseIndex = r * DModel;
                Linear(attn, baseIndex, block.OutW, block.OutB, norm, baseIndex, DModel, DModel);
                for (int i = 0; i < DModel; i++)
                    x[baseIndex + i] += norm[baseIndex + i];

                Array.Copy(x, baseIndex, norm, baseIndex, DModel);
                LayerNorm(norm.AsSpan(baseIndex, DModel), block.Ln2W, block.Ln2B, DModel, LayerNormEps);
                Linear(norm, baseIndex, block.UpW, block.UpB, ffnUp, r * FfnDim, DModel, FfnDim);
            }

            Gelu(ffnUp);

            for (int r = 0; r < rows; r++)
            {
                int baseIndex = r * DModel;
                Linear(ffnUp, r * FfnDim, block.DownW, block.DownB, norm, baseIndex, FfnDim, DModel);
                for (int i = 0; i < DModel; i++)
                    x[baseIndex + i] += norm[baseIndex + i];
            }
        }
    }

    private static void ConvForward(Conv conv, float[] input, int height, int width, float[] output)
    {
        int outHeight = (height + 2 - Kernel) / 2 + 1;
        int outWidth = (width + 2 - Kernel) / 2 + 1;
        int inChannels = conv.InChannels;
        int outChannels = conv.OutChannels;

        Parallel.For(0, outChannels, oc =>
        {
            float bias = conv.Bias[oc];
            int weightBase = oc * inChannels * Kernel * Kernel;
            for (int oh = 0; oh < outHeight; oh++)
            {
                for (int ow = 0; ow < outWidth; ow++)
                {
                    float sum = bias;
                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        int wb = weightBase + ic * Kernel * Kernel;
                        for (int kh = 0; kh < Kernel; kh++)
                        {
                            int ih = oh * 2 + kh - 1;
                            if (ih < 0 || ih >= height) continue;
                            for (int kw = 0; kw < Kernel; kw++)
                            {
                                int iw = ow * 2 + kw - 1;
                                if (iw < 0 || iw >= width) continue;
                                sum += conv.Weights[wb + kh * Kernel + kw] *
                                       input[(ic * height + ih) * width + iw];
                            }
                        }
                    }
                    output[(oc * outHeight + oh) * outWidth + ow] = GeluScalar(sum);
                }
            }
        });
    }

    private static void Linear(
        float[] input, int inputOffset, float[] weight, float[]? bias,
        float[] output, int outputOffset, int inDim, int outDim)
    {
        Parallel.For(0, outDim, o =>
        {
            float sum = bias is null ? 0 : bias[o];
            int rowBase = o * inDim;
            sum += Dot(weight, rowBase, input, inputOffset, inDim);
            output[outputOffset + o] = sum;
        });
    }

    private static float Dot(float[] a, int aOffset, float[] b, int bOffset, int count)
    {
        int width = System.Numerics.Vector<float>.Count;
        var accumulator = System.Numerics.Vector<float>.Zero;
        int i = 0;
        for (; i <= count - width; i += width)
            accumulator += new System.Numerics.Vector<float>(a, aOffset + i) *
                           new System.Numerics.Vector<float>(b, bOffset + i);

        float sum = System.Numerics.Vector.Dot(accumulator, System.Numerics.Vector<float>.One);
        for (; i < count; i++) sum += a[aOffset + i] * b[bOffset + i];
        return sum;
    }

    private static void LayerNorm(Span<float> x, float[] gamma, float[] beta, int size, float eps)
    {
        float mean = 0;
        for (int i = 0; i < size; i++) mean += x[i];
        mean /= size;

        float variance = 0;
        for (int i = 0; i < size; i++)
        {
            float delta = x[i] - mean;
            variance += delta * delta;
        }
        float inverse = 1f / MathF.Sqrt(variance / size + eps);
        for (int i = 0; i < size; i++)
            x[i] = (x[i] - mean) * inverse * gamma[i] + beta[i];
    }

    private static void Gelu(float[] values)
    {
        for (int i = 0; i < values.Length; i++) values[i] = GeluScalar(values[i]);
    }

    private static float GeluScalar(float value) =>
        0.5f * value * (1f + Erf(value * 0.70710678f));

    // Abramowitz-Stegun 7.1.26; |error| < 1.5e-7, well inside float precision.
    private static float Erf(float x)
    {
        float sign = x < 0 ? -1f : 1f;
        float a = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * a);
        float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                       - 0.284496736f) * t + 0.254829592f) * t;
        return sign * (1f - poly * MathF.Exp(-a * a));
    }

    private Conv ReadConv(string weightName, string biasName, int inChannels, int outChannels)
    {
        float[] weights = _reader.ReadFloat32(weightName);
        float[] bias = _reader.ReadFloat32(biasName);
        if (weights.Length != (long)outChannels * inChannels * Kernel * Kernel)
            throw new InvalidDataException($"unexpected conv shape for {weightName}.");
        if (bias.Length != outChannels)
            throw new InvalidDataException($"unexpected conv bias shape for {biasName}.");
        return new Conv(weights, bias, inChannels, outChannels);
    }

    private float[] ReadMatrix(string name, int rows, int columns)
    {
        float[] data = _reader.ReadFloat32(name);
        if (data.Length != (long)rows * columns)
            throw new InvalidDataException($"unexpected matrix shape for {name}.");
        return data;
    }

    private Block ReadBlock(int index)
    {
        string prefix = $"a.blk.{index}.";
        return new Block(
            _reader.ReadFloat32(prefix + "ln1.weight"),
            _reader.ReadFloat32(prefix + "ln1.bias"),
            ReadMatrix(prefix + "attn_q.weight", DModel, DModel),
            _reader.ReadFloat32(prefix + "attn_q.bias"),
            ReadMatrix(prefix + "attn_k.weight", DModel, DModel),
            _reader.ReadFloat32(prefix + "attn_k.bias"),
            ReadMatrix(prefix + "attn_v.weight", DModel, DModel),
            _reader.ReadFloat32(prefix + "attn_v.bias"),
            ReadMatrix(prefix + "attn_out.weight", DModel, DModel),
            _reader.ReadFloat32(prefix + "attn_out.bias"),
            _reader.ReadFloat32(prefix + "ln2.weight"),
            _reader.ReadFloat32(prefix + "ln2.bias"),
            ReadMatrix(prefix + "ffn_up.weight", FfnDim, DModel),
            _reader.ReadFloat32(prefix + "ffn_up.bias"),
            ReadMatrix(prefix + "ffn_down.weight", DModel, FfnDim),
            _reader.ReadFloat32(prefix + "ffn_down.bias"));
    }

    public void Dispose() => _reader.Dispose();

    private sealed record Conv(float[] Weights, float[] Bias, int InChannels, int OutChannels);

    private sealed record Block(
        float[] Ln1W, float[] Ln1B,
        float[] QW, float[] QB,
        float[] KW, float[] KB,
        float[] VW, float[] VB,
        float[] OutW, float[] OutB,
        float[] Ln2W, float[] Ln2B,
        float[] UpW, float[] UpB,
        float[] DownW, float[] DownB);
}
