using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using SharpMind.Core.Quantization;
using SharpMind.Model.Format;

namespace SharpMind.Model.Asr;

/// <summary>
/// A linear-layer weight, kept in its GGUF Q8_0 blocks when the host has a
/// block kernel. Dequantising the whole 0.6B checkpoint to float costs about
/// 2.4 GB; the block form is about 0.65 GB and streams straight into the same
/// vectorised kernels the text engine uses. Other dtypes (F32/F16) and hosts
/// without an AVX2+FMA/NEON kernel fall back to a float copy.
/// </summary>
internal sealed class AsrWeight
{
    private readonly float[]? _values;
    private readonly byte[]? _blocks;
    private readonly Q8_0WideWeights? _wide;

    private AsrWeight(int inDim, int outDim, float[]? values, byte[]? blocks, Q8_0WideWeights? wide)
    {
        InDim = inDim;
        OutDim = outDim;
        _values = values;
        _blocks = blocks;
        _wide = wide;
    }

    public int InDim { get; }
    public int OutDim { get; }
    public bool IsQuantized => _blocks is not null || _wide is not null;

    /// <summary>Bytes actually retained (float copy, Q8_0 blocks, or the wide repack).</summary>
    public long ByteSize => _values is not null ? _values.Length * 4L : _blocks?.Length ?? RepackBytes;

    private long RepackBytes => _wide is null ? 0 : (long)(OutDim / Q8_0WideWeights.RowsPerGroup) * (InDim / 32) * 272;

    private static bool IsArm64 => RuntimeInformation.ProcessArchitecture == Architecture.Arm64;

    /// <summary>True when this host has a Q8_0 vec-dot kernel worth keeping blocks for.</summary>
    public static bool SupportsQ8 { get; } = IsArm64 || (Avx2.IsSupported && Fma.IsSupported);

    public static AsrWeight Load(GgufTensorReader reader, string name)
    {
        ArgumentNullException.ThrowIfNull(reader);
        byte[] raw = reader.ReadRaw(name, out TensorInfo info);
        int inDim, outDim;
        if (info.Shape.Length == 2)
        {
            inDim = info.Shape[0];
            outDim = info.Shape[1];
        }
        else if (info.Shape.Length == 3 && info.Shape[0] == 1)
        {
            // CTC heads are sometimes saved as [1, in, out].
            inDim = info.Shape[1];
            outDim = info.Shape[2];
        }
        else
        {
            throw new InvalidDataException(
                $"Weight '{name}' must be 2-D, got [{string.Join(",", info.Shape)}].");
        }
        if (SupportsQ8 && info.Dtype == QuantDType.Q8_0)
        {
            // The wide integer layout keeps every chunk from re-dequantising
            // the weights; it needs whole 8-row groups, so a tail keeps raw.
            if (outDim % Q8_0WideWeights.RowsPerGroup == 0 &&
                Q8_0WideWeights.IsSupported(inDim, outDim))
            {
                Q8_0WideWeights? wide = Q8_0WideWeights.TryCreate(raw, inDim, outDim, keepSource: false);
                if (wide is not null) return new AsrWeight(inDim, outDim, null, null, wide);
            }
            return new AsrWeight(inDim, outDim, null, raw, null);
        }

        return new AsrWeight(inDim, outDim, reader.Dequantize(raw, info), null, null);
    }

    /// <summary>Test/fallback construction from a row-major [outDim, inDim] float copy.</summary>
    public static AsrWeight FromValues(float[] values, int inDim, int outDim)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (values.Length != (long)inDim * outDim)
            throw new ArgumentException($"Expected {inDim * (long)outDim} values, got {values.Length}.", nameof(values));
        return new AsrWeight(inDim, outDim, values, null, null);
    }

    /// <summary>Test construction from raw Q8_0 blocks (34 bytes per 32 values).</summary>
    public static AsrWeight FromQ8Blocks(byte[] blocks, int inDim, int outDim)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        if (inDim % 32 != 0)
            throw new ArgumentException($"Q8_0 needs inDim to be a multiple of 32, got {inDim}.", nameof(inDim));
        long expected = (long)outDim * (inDim / 32) * 34;
        if (blocks.Length != expected)
            throw new ArgumentException($"Expected {expected} block bytes, got {blocks.Length}.", nameof(blocks));
        return new AsrWeight(inDim, outDim, null, blocks, null);
    }

    /// <summary>y[r, o] = bias[o] + sum_i x[xOffset + r*InDim + i] * W[o, i].</summary>
    public void Multiply(float[] x, int xOffset, int rows, float[]? bias, float[] y)
    {
        if (rows <= 0) return;
        if (_wide is not null)
        {
            unsafe
            {
                fixed (float* px = x)
                fixed (float* py = y)
                    _wide.MatMul(px + xOffset, py, rows);
            }
            AddBias(y, rows, OutDim, bias);
            return;
        }
        if (_blocks is not null)
        {
            unsafe
            {
                fixed (float* px = x)
                fixed (float* py = y)
                fixed (byte* pw = _blocks)
                    MatMulQ8(px + xOffset, pw, py, rows, InDim, OutDim);
            }
            AddBias(y, rows, OutDim, bias);
            return;
        }

        MultiplyFloat(_values!, x, xOffset, rows, InDim, OutDim, bias, y);
    }

    /// <summary>Releases a wide repack's budget reservation (no-op for float/raw weights).</summary>
    public void Dispose() => _wide?.Dispose();

    private static void AddBias(float[] y, int rows, int outDim, float[]? bias)
    {
        if (bias is null) return;
        for (int r = 0; r < rows; r++)
        {
            int yo = r * outDim;
            for (int o = 0; o < outDim; o++)
                y[yo + o] += bias[o];
        }
    }

    private static void MultiplyFloat(float[] w, float[] x, int xOffset, int rows, int inDim,
        int outDim, float[]? bias, float[] y)
    {
        // Parallelise over output rows: each thread walks one weight row once,
        // so the matrix is streamed exactly once instead of once per frame.
        if ((long)rows * inDim * outDim >= 1 << 19 && outDim >= 32)
        {
            Parallel.For(0, outDim, o =>
            {
                int wo = o * inDim;
                float b = bias is null ? 0f : bias[o];
                for (int r = 0; r < rows; r++)
                    y[r * outDim + o] = b + Dot(w, wo, x, xOffset + r * inDim, inDim);
            });
            return;
        }

        for (int r = 0; r < rows; r++)
        {
            int xo = xOffset + r * inDim;
            int yo = r * outDim;
            for (int o = 0; o < outDim; o++)
            {
                float b = bias is null ? 0f : bias[o];
                y[yo + o] = b + Dot(w, o * inDim, x, xo, inDim);
            }
        }
    }

    private static float Dot(float[] a, int ao, float[] b, int bo, int n)
    {
        int width = Vector<float>.Count;
        var acc = Vector<float>.Zero;
        int i = 0;
        for (; i <= n - width; i += width)
            acc += new Vector<float>(a, ao + i) * new Vector<float>(b, bo + i);

        float sum = Vector.Dot(acc, Vector<float>.One);
        for (; i < n; i++) sum += a[ao + i] * b[bo + i];
        return sum;
    }

    private static unsafe void MatMulQ8(float* input, byte* weights, float* output,
        int m, int k, int n)
    {
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            // M > 1 dequantises each column once and reuses it for every row.
            QuantizationKernels.QuantizedMatMulQ8_0_Parallel_FMA(input, weights, output, m, k, n);
            return;
        }

        if (IsArm64)
        {
            MatMulQ8ByColumn(input, weights, output, m, k, n,
                &QuantizationKernels.VecDotQ8_0_Arm64);
            return;
        }

        throw new PlatformNotSupportedException("No Q8_0 block kernel on this host.");
    }

    /// <summary>
    /// Column-split Q8_0 matmul: every column is streamed once per worker and
    /// reused for all rows, which keeps prefill from re-reading the weights once
    /// per frame. Used on Arm64, whose Core matmul parallelises rows instead.
    /// </summary>
    private static unsafe void MatMulQ8ByColumn(float* input, byte* weights, float* output,
        int m, int k, int n, delegate*<float*, byte*, int, int, float> dot)
    {
        int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, n / 64));
        int chunk = (n + workers - 1) / workers;
        chunk = (chunk + 15) & ~15;
        workers = (n + chunk - 1) / chunk;

        long inputAddr = (long)input, weightsAddr = (long)weights, outputAddr = (long)output;
        Parallel.For(0, workers, worker =>
        {
            int start = worker * chunk;
            int end = Math.Min(start + chunk, n);
            for (int col = start; col < end; col++)
                for (int r = 0; r < m; r++)
                    ((float*)outputAddr)[(long)r * n + col] =
                        dot((float*)inputAddr + (long)r * k, (byte*)weightsAddr, col, k);
        });
    }
}
