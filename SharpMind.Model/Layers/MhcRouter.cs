using SharpMind.Core.Tensors;
using SharpMind.Model.Config;

namespace SharpMind.Model.Layers;

/// <summary>
/// SenseNova-Loop mHC (manifold-constrained hyper-connection) router.
///
/// A router reads the flattened residual streams [streams, hidden], RMS-normalises
/// them over streams*hidden, and produces:
/// <list type="bullet">
/// <item>pre  = sigmoid(logits[:streams]) - branch read weights,</item>
/// <item>post = 2 * sigmoid(logits[streams:2*streams]) - branch write weights,</item>
/// <item>mix  = sinkhorn(logits[2*streams:], iterations) - a doubly-stochastic
/// stream mixing matrix (or the identity when fixed_identity is set).</item>
/// </list>
/// All router arithmetic is FP32, matching the reference implementation's
/// <c>_keep_in_fp32_modules = ["mhc_attn", "mhc_ffn"]</c>.
/// </summary>
internal sealed class MhcRouter
{
    private readonly int _streams;
    private readonly int _hidden;
    private readonly int _inSize;
    private readonly int _outSize;
    private readonly int _iterations;
    private readonly bool _fixedIdentity;
    private readonly float _preScale;
    private readonly float[] _weights; // output-major: [_outSize, _inSize]
    private readonly float[] _bias;    // [_outSize]

    public MhcRouter(ModelConfig config, Tensor<float>? weight, Tensor<float>? bias, string label)
    {
        ArgumentNullException.ThrowIfNull(config);
        _streams = config.MhcStreams;
        _hidden = config.HiddenDim;
        _inSize = config.MhcInputDim;
        _outSize = config.MhcOutputDim;
        _iterations = config.MhcIterations;
        _fixedIdentity = config.MhcFixedIdentity;
        _preScale = config.MhcPreScale;

        if (weight is null || bias is null)
            throw new InvalidOperationException($"mHC router '{label}' is missing its weight or bias tensor.");
        if (weight.Shape.Rank != 2 || weight.Shape[0] != _inSize || weight.Shape[1] != _outSize)
            throw new InvalidOperationException(
                $"mHC router '{label}' weight shape is [{weight.Shape[0]}, {weight.Shape[1]}], expected [{_inSize}, {_outSize}].");
        if (bias.ElementCount != _outSize)
            throw new InvalidOperationException(
                $"mHC router '{label}' bias has {bias.ElementCount} values, expected {_outSize}.");

        // Block weights are stored [in, out]; transpose once to contiguous
        // output-major rows so each logit is a single contiguous dot product.
        _weights = new float[_outSize * _inSize];
        var w = weight.Data;
        for (int i = 0; i < _inSize; i++)
            for (int o = 0; o < _outSize; o++)
                _weights[o * _inSize + i] = w[i * _outSize + o];
        _bias = new float[_outSize];
        bias.Data.CopyTo(_bias);
    }

    /// <summary>
    /// Routes every row of <paramref name="residual"/> (layout [row, stream,
    /// hidden]) into <paramref name="branchOut"/> (layout [row, hidden]) plus
    /// per-row <paramref name="postOut"/> and <paramref name="mixOut"/> arrays.
    /// </summary>
    public void Route(
        ReadOnlySpan<float> residual,
        int rows,
        Span<float> branchOut,
        Span<float> postOut,
        Span<float> mixOut)
    {
        int streams = _streams;
        int hidden = _hidden;
        int inSize = _inSize;
        int outSize = _outSize;
        int mixSize = streams * streams;
        var pre = new float[streams];
        var logits = new float[outSize];
        var mixMatrix = new float[mixSize];

        for (int r = 0; r < rows; r++)
        {
            var flat = residual.Slice(r * inSize, inSize);
            float sumSq = 0f;
            for (int i = 0; i < inSize; i++) sumSq += flat[i] * flat[i];
            float invRms = 1f / MathF.Sqrt(sumSq / inSize + 1e-6f);

            for (int o = 0; o < outSize; o++)
            {
                var wRow = _weights.AsSpan(o * inSize, inSize);
                float dot = 0f;
                for (int i = 0; i < inSize; i++) dot += wRow[i] * flat[i];
                logits[o] = _bias[o] + dot * invRms;
            }

            for (int s = 0; s < streams; s++)
            {
                pre[s] = Sigmoid(logits[s]);
                postOut[r * streams + s] = 2f * Sigmoid(logits[streams + s]);
            }

            var branchRow = branchOut.Slice(r * hidden, hidden);
            branchRow.Clear();
            for (int d = 0; d < hidden; d++)
            {
                float acc = 0f;
                for (int s = 0; s < streams; s++)
                    acc += pre[s] * flat[s * hidden + d];
                branchRow[d] = _preScale == 1f ? acc : acc * _preScale;
            }

            var mixRow = mixOut.Slice(r * mixSize, mixSize);
            if (_fixedIdentity)
            {
                mixRow.Clear();
                for (int s = 0; s < streams; s++)
                    mixRow[s * streams + s] = 1f;
            }
            else
            {
                int baseLogit = 2 * streams;
                for (int a = 0; a < streams; a++)
                    for (int b = 0; b < streams; b++)
                        mixMatrix[a * streams + b] = logits[baseLogit + a * streams + b];
                Sinkhorn(mixMatrix, streams, _iterations);
                for (int i = 0; i < mixSize; i++)
                    mixRow[i] = MathF.Exp(mixMatrix[i]);
            }
        }
    }

    private static void Sinkhorn(float[] matrix, int streams, int iterations)
    {
        for (int iter = 0; iter < iterations; iter++)
        {
            for (int a = 0; a < streams; a++)
            {
                float max = float.NegativeInfinity;
                for (int b = 0; b < streams; b++)
                    max = MathF.Max(max, matrix[a * streams + b]);
                float sum = 0f;
                for (int b = 0; b < streams; b++)
                    sum += MathF.Exp(matrix[a * streams + b] - max);
                float lse = max + MathF.Log(sum);
                for (int b = 0; b < streams; b++)
                    matrix[a * streams + b] -= lse;
            }
            for (int b = 0; b < streams; b++)
            {
                float max = float.NegativeInfinity;
                for (int a = 0; a < streams; a++)
                    max = MathF.Max(max, matrix[a * streams + b]);
                float sum = 0f;
                for (int a = 0; a < streams; a++)
                    sum += MathF.Exp(matrix[a * streams + b] - max);
                float lse = max + MathF.Log(sum);
                for (int a = 0; a < streams; a++)
                    matrix[a * streams + b] -= lse;
            }
        }
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));
}
