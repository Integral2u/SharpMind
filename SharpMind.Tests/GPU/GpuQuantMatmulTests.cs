using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.GPU;
using Xunit;

namespace SharpMind.Tests.GPU;

/// <summary>
/// On-device Q8_0 dequant matmul/gather oracle tests. The contract is that the OpenCL/CPU
/// accelerator (gfx902 here, ILGPU CPU in CI) reproduces the CPU scalar semantics on identical
/// raw GGUF Q8_0 bytes — <see cref="VecDotQ8_0_Scalar"/> for the fused matmul, a block decode
/// for the embedding gather. These are the kernels <see cref="GpuInferenceEngine"/> uses to run
/// a real quantized-resident model (e.g. qwen2-0.5b-q8_0), where the block linears, the
/// embedding gather, and the weight-tied LM head all read the same [N, K] Q8_0 layout.
/// </summary>
[Collection("GPU")]
public sealed class GpuQuantMatmulTests
{
    private const int BlockBytes = 34;   // Q8_0: f16 scale + 32 sbyteds
    private const int QK = 32;

    private static GpuDevice Dev => GpuTestDevice.Device;

    /// <summary>Reference decode of one [row, cols] Q8_0 cell, mirroring VecDotQ8_0_Scalar's layout:
    /// raw[row][block over cols], block = f16 LE scale + 32 sbyte values.</summary>
    private static float DecodeCell(byte[] raw, int row, int col, int cols)
    {
        int nBlocks = (cols + QK - 1) / QK;
        int baseIdx = row * nBlocks * BlockBytes + (col / QK) * BlockBytes;
        float scale = HalfToFloat((ushort)(raw[baseIdx] | (raw[baseIdx + 1] << 8)));
        byte v = raw[baseIdx + 2 + (col % QK)];
        return (v < 128 ? (int)v : v - 256) * scale;
    }

    private static float HalfToFloat(ushort half)
    {
        int exp5 = (half >> 10) & 0x1F;
        float sign = (half & 0x8000) != 0 ? -1f : 1f;
        if (exp5 == 0) return sign * (((half & 0x3FF) == 0) ? 0f : (float)(half & 0x3FF) * 5.960464477539063e-8f);
        return sign * (1.0f + (float)(half & 0x3FF) / 1024.0f) * MathF.Pow(2f, exp5 - 15);
    }

    [Fact]
    public void Q8_0Matmul_AgreesWithVecDotScalar()
    {
        int M = 4, K = 128, N = 96;   // K and N multiples of 32 (TensorQuantizer block layout)
        var rnd = new Random(7);

        // Weight matrix [N, K] (row = output, col = input contract), matching VecDot's col arg.
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(w, [N, K], QuantDType.Q8_0);

        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        // CPU oracle: y[i,o] = VecDotQ8_0_Scalar(x[i], raw, o, K).
        var want = new float[M * N];
        unsafe
        {
            fixed (float* px = x)
            fixed (byte* praw = raw)
                for (int i = 0; i < M; i++)
                    for (int o = 0; o < N; o++)
                        want[i * N + o] = QuantizationKernels.VecDotQ8_0_Scalar(px + i * K, praw, o, K);
        }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.Q8_0Matmul(yb.Tensor, xb.Tensor, wb, K, N);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "Q8_0Matmul vs VecDotQ8_0_Scalar");
    }

    [Fact]
    public void EmbedGatherQ8_0_AgreesWithBlockDecode()
    {
        int V = 64, K = 128;   // [V, K] embedding, K multiple of 32
        var rnd = new Random(11);
        var emb = new float[V * K];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(emb, [V, K], QuantDType.Q8_0);

        var ids = new int[] { 3, 40, 9, 1, 63 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
                want[i * K + d] = DecodeCell(raw, ids[i], d, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.EmbedGatherQ8_0(xb.Tensor, tb, idsDev.View, K);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "EmbedGatherQ8_0 vs block decode");
    }

    /// <summary>
    /// The real-model shapes: a decode row through a Q8_0 LM head (and a two-row
    /// prefill) with N far larger than the small unit-test matrices. A tiling or
    /// row-stride bug that only appears at model scale fails here even though the
    /// 96-wide theory passes.
    /// </summary>
    [Theory]
    [InlineData(1, 896, 4864)]
    [InlineData(2, 896, 4864)]
    [InlineData(1, 896, 151936)]
    public void Q8_0Matmul_ModelScale_AgreesWithVecDotScalar(int M, int K, int N)
    {
        var rnd = new Random(1000 + N + M);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.05f;
        byte[] raw = TensorQuantizer.Quantize(w, [N, K], QuantDType.Q8_0);

        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        unsafe
        {
            fixed (float* px = x)
            fixed (byte* praw = raw)
                for (int i = 0; i < M; i++)
                    for (int o = 0; o < N; o++)
                        want[i * N + o] = QuantizationKernels.VecDotQ8_0_Scalar(px + i * K, praw, o, K);
        }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.Q8_0Matmul(yb.Tensor, xb.Tensor, wb, K, N);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, $"Q8_0Matmul model-scale M={M} K={K} N={N}");
    }

    /// <summary>
    /// The mixed Q4_K_M file is mostly Q5_0 block linears; check that path at the
    /// model's K/N as well, not just the 128/96 theory shape.
    /// </summary>
    [Theory]
    [InlineData(1, 896, 4864)]
    [InlineData(1, 896, 151936)]
    public void Q5_0Matmul_ModelScale_AgreesWithVecDotScalar(int M, int K, int N)
    {
        var rnd = new Random(2000 + N + M);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.05f;
        byte[] raw = QuantizeMatrix(w, N, K, QuantDType.Q5_0);

        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        unsafe
        {
            fixed (float* px = x)
            fixed (byte* praw = raw)
                for (int i = 0; i < M; i++)
                    for (int o = 0; o < N; o++)
                        want[i * N + o] = QuantizationKernels.VecDotQ5_0_Scalar(px + i * K, praw, o, K);
        }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, QuantDType.Q5_0);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, $"Q5_0Matmul model-scale M={M} K={K} N={N}");
    }

    /// <summary>
    /// Q4_K_M's FFN-down tensors are Q4_K/Q6_K with K=4864 (a whole number of
    /// 256-value super-blocks), N=896. The existing K theory uses K=512/N=96.
    /// </summary>
    [Theory]
    [InlineData(QuantDType.Q4_K)]
    [InlineData(QuantDType.Q6_K)]
    public void KQuantMatmul_ModelScale_AgreesWithVecDotScalar(QuantDType q)
    {
        int M = 1, K = 4864, N = 896;
        var rnd = new Random(3000 + (int)q);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.05f;
        byte[] raw = TensorQuantizer.Quantize(w, [N, K], q);

        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        unsafe
        {
            fixed (float* px = x)
            fixed (byte* praw = raw)
                for (int i = 0; i < M; i++)
                    for (int o = 0; o < N; o++)
                        want[i * N + o] = VecDotForK(px + i * K, praw, o, K, q);
        }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, q);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} model-scale K={K} N={N}");
    }

    /// <summary>
    /// The Q4_K_M embedding is Q5_0 with V=151936, K=896. The gather kernel's row
    /// addressing at that V is what a large-vocabulary model exercises first.
    /// </summary>
    [Fact]
    public void Q5_0Gather_ModelScale_MatchesCpuBlockDecode()
    {
        int V = 151936, K = 896;
        int blocksPerRow = K / QK;
        int blockBytes = BlockBytesOf(QuantDType.Q5_0);
        var raw = new byte[(long)V * blocksPerRow * blockBytes + 64];

        int[] ids = [3, 40, 1000, 151935];
        int M = ids.Length;
        var rnd = new Random(4001);
        var source = new float[M * K];
        for (int i = 0; i < source.Length; i++) source[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.05f;
        for (int i = 0; i < M; i++)
            for (int b = 0; b < blocksPerRow; b++)
                EncodeBlock(raw, (ids[i] * blocksPerRow + b) * blockBytes,
                    source.AsSpan(i * K + b * QK, QK), QuantDType.Q5_0);

        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
                want[i * K + d] = CpuDecodeCell(QuantDType.Q5_0, raw, ids[i], d, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, QuantDType.Q5_0);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "Q5_0 gather model-scale");
    }

    [Fact]
    public void Q8_0Matmul_ShapeMismatch_IsRejected()
    {
        var w = new float[32 * 32];
        using var wb = new DeviceByteBuffer(Dev.Accelerator, TensorQuantizer.Quantize(w, [32, 32], QuantDType.Q8_0));
        using var xb = new DeviceBuffer(Dev, 2, 32);
        using var yb = new DeviceBuffer(Dev, 2, 32);
        // x cols (32) != K (16) -> rejected before any kernel launch.
        Assert.Throws<ArgumentException>(() => Dev.Kernels.Q8_0Matmul(yb.Tensor, xb.Tensor, wb, K: 16, N: 32));
    }

    private static int BlockBytesOf(QuantDType q) => q switch
    {
        QuantDType.Q8_0 => 34, QuantDType.Q4_0 => 18, QuantDType.Q4_1 => 20, QuantDType.Q5_0 => 22, QuantDType.Q5_1 => 24,
        _ => throw new InvalidOperationException(),
    };

    /// <summary>Encodes one 32-float block to the target quant's raw bytes. The oracle
    /// <c>VecDot*_Scalar</c> and the device kernel read the exact same bytes, so agreement validates
    /// the kernel against the CPU source of truth on identical input — the quantization itself only
    /// needs to be internal-consistent (the CPU half converter is reused so f16 matches exactly).</summary>
    private static void EncodeBlock(byte[] raw, int blockStart, ReadOnlySpan<float> w, QuantDType q)
    {
        static void PutHalf(byte[] r, int o, float v) { var h = QuantizationKernels.FloatToHalf_F16C(v); r[o] = (byte)h; r[o + 1] = (byte)(h >> 8); }

        if (q == QuantDType.Q8_0)
        {
            float amax8 = 0; for (int i = 0; i < 32; i++) amax8 = Math.Max(amax8, Math.Abs(w[i]));
            float d8 = amax8 > 0 ? amax8 / 127f : 1f;
            PutHalf(raw, blockStart, d8);
            for (int i = 0; i < 32; i++)
            {
                int qi = (int)Math.Round(w[i] / d8, MidpointRounding.AwayFromZero);
                qi = Math.Clamp(qi, sbyte.MinValue, sbyte.MaxValue);
                raw[blockStart + 2 + i] = unchecked((byte)(sbyte)qi);
            }
            return;
        }

        bool isQ5 = q is QuantDType.Q5_0 or QuantDType.Q5_1;
        bool hasMin = q is QuantDType.Q4_1 or QuantDType.Q5_1;
        float wmax = float.MinValue, wmin = float.MaxValue, amax = 0;
        for (int i = 0; i < 32; i++) { wmax = Math.Max(wmax, w[i]); wmin = Math.Min(wmin, w[i]); amax = Math.Max(amax, Math.Abs(w[i])); }
        int maxQ = isQ5 ? 31 : 15;
        int center = q is QuantDType.Q4_0 ? 8 : isQ5 ? 16 : 0;
        float d = hasMin ? (wmax - wmin) / maxQ : amax / (isQ5 ? 16f : 7f);
        if (d <= 0) d = 1f;
        float m = wmin;

        int off = 0;
        PutHalf(raw, blockStart + off, d); off += 2;
        if (hasMin) { PutHalf(raw, blockStart + off, m); off += 2; }
        int nibOff = q is QuantDType.Q5_0 ? 6 : q is QuantDType.Q5_1 ? 8 : off;

        var qs = new int[32];
        for (int i = 0; i < 32; i++)
        {
            int qi = hasMin ? (int)Math.Round((w[i] - m) / d, MidpointRounding.AwayFromZero)
                            : (int)Math.Round(w[i] / d, MidpointRounding.AwayFromZero) + center;
            qs[i] = Math.Clamp(qi, 0, maxQ);
        }

        if (isQ5)
        {
            int qhOff = hasMin ? 4 : 2;
            uint qh = 0;
            for (int i = 0; i < 32; i++) if ((qs[i] & 16) != 0) qh |= 1u << i;
            raw[blockStart + qhOff] = (byte)qh; raw[blockStart + qhOff + 1] = (byte)(qh >> 8);
            raw[blockStart + qhOff + 2] = (byte)(qh >> 16); raw[blockStart + qhOff + 3] = (byte)(qh >> 24);
        }
        for (int i = 0; i < 32; i++)
        {
            int nib = qs[i] & 0x0F;
            int slot = i < 16 ? i : i - 16;
            int b = blockStart + nibOff + slot;
            if (i < 16) raw[b] = (byte)((raw[b] & 0xF0) | nib);
            else raw[b] = (byte)((raw[b] & 0x0F) | (nib << 4));
        }
    }

    private static byte[] QuantizeMatrix(float[] w, int n, int k, QuantDType q)
    {
        int blocksPerRow = k / QK;
        var raw = new byte[n * blocksPerRow * BlockBytesOf(q)];
        for (int row = 0; row < n; row++)
            for (int b = 0; b < blocksPerRow; b++)
                EncodeBlock(raw, (row * blocksPerRow + b) * BlockBytesOf(q), w.AsSpan(row * k + b * QK, QK), q);
        return raw;
    }

    /// <summary>The on-device dequant matmul must reproduce the matching <see cref="VecDot*_Scalar"/>
    /// on identical raw bytes for every block quant the engine claims to support (not just Q8_0).</summary>
    [Theory]
    [InlineData(QuantDType.Q4_0)]
    [InlineData(QuantDType.Q4_1)]
    [InlineData(QuantDType.Q5_0)]
    [InlineData(QuantDType.Q5_1)]
    [InlineData(QuantDType.Q8_0)]
    public void DequantMatmul_AgreesWithVecDotScalar(QuantDType q)
    {
        int M = 4, K = 128, N = 96;
        var rnd = new Random(7 + (int)q);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 2f;
        byte[] raw = QuantizeMatrix(w, N, K, q);

        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        unsafe
        {
            fixed (float* px = x)
            fixed (byte* praw = raw)
                for (int i = 0; i < M; i++)
                    for (int o = 0; o < N; o++)
                        want[i * N + o] = VecDotFor(px + i * K, praw, o, K, q);
        }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, q);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} DequantMatmul vs VecDot*_Scalar");
    }

    /// <summary>The on-device DequantGather reproduces the CPU per-cell block decode of the embedding
    /// table rows (the same VecDot*_Scalar layout the weight-tied LM head matmul consumes).
    /// Kernel-row selection is validated independently by the matmul theory; this checks the gather's
    /// row addressing and per-block decode agree with the CPU reference on the identical raw bytes.</summary>
    [Theory]
    [InlineData(QuantDType.Q4_0)]
    [InlineData(QuantDType.Q4_1)]
    [InlineData(QuantDType.Q5_0)]
    [InlineData(QuantDType.Q5_1)]
    [InlineData(QuantDType.Q8_0)]
    public void DequantGather_MatchesCpuBlockDecode(QuantDType q)
    {
        int V = 64, K = 128;
        var rnd = new Random(11 + (int)q);
        var emb = new float[V * K];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = QuantizeMatrix(emb, V, K, q);

        var ids = new int[] { 3, 40, 9, 1, 63 };
        int M = ids.Length;

        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
                want[i * K + d] = CpuDecodeCell(q, raw, ids[i], d, K);

        using var gxb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(gxb.Tensor, tb, idsDev.View, K, q);
        var got = gxb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} DequantGather vs CPU block decode");
    }

    /// <summary>CPU per-cell decode of the raw [N, K] block layout for any supported quant, mirroring
    /// the VecDot*_Scalar byte access so it can serve as the independent gather oracle.</summary>
    private static float CpuDecodeCell(QuantDType q, byte[] raw, int row, int col, int cols)
    {
        int bb = BlockBytesOf(q);
        int nb = (cols + QK - 1) / QK;
        int bs = row * nb * bb + (col / QK) * bb;
        float d = HalfToFloat((ushort)(raw[bs] | (raw[bs + 1] << 8)));
        int qt = col % QK;
        if (q == QuantDType.Q8_0)
        {
            int v = raw[bs + 2 + qt];
            return (v < 128 ? v : v - 256) * d;
        }
        int nibOff = q is QuantDType.Q4_0 ? 2 : q is QuantDType.Q4_1 ? 4 : q is QuantDType.Q5_0 ? 6 : 8;
        int nib = qt < 16 ? raw[bs + nibOff + qt] & 0x0F : raw[bs + nibOff + qt - 16] >> 4;
        if (q is QuantDType.Q5_0 or QuantDType.Q5_1)
        {
            int qhOff = q == QuantDType.Q5_0 ? 2 : 4;
            int qh = raw[bs + qhOff] | (raw[bs + qhOff + 1] << 8) | (raw[bs + qhOff + 2] << 16) | (raw[bs + qhOff + 3] << 24);
            if ((qh >> qt & 1) != 0) nib |= 16;
        }
        int off = q is QuantDType.Q4_0 ? 8 : q is QuantDType.Q5_0 ? 16 : 0;
        float mthalf = q is QuantDType.Q4_1 or QuantDType.Q5_1 ? HalfToFloat((ushort)(raw[bs + 2] | (raw[bs + 3] << 8))) : 0f;
        return (nib - off) * d + mthalf;
    }

    private static unsafe float VecDotFor(float* input, byte* raw, int col, int features, QuantDType q)
        => q switch
        {
            QuantDType.Q4_0 => QuantizationKernels.VecDotQ4_0_Scalar(input, raw, col, features),
            QuantDType.Q4_1 => QuantizationKernels.VecDotQ4_1_Scalar(input, raw, col, features),
            QuantDType.Q5_0 => QuantizationKernels.VecDotQ5_0_Scalar(input, raw, col, features),
            QuantDType.Q5_1 => QuantizationKernels.VecDotQ5_1_Scalar(input, raw, col, features),
            QuantDType.Q8_0 => QuantizationKernels.VecDotQ8_0_Scalar(input, raw, col, features),
            _ => throw new InvalidOperationException(),
        };

    // ---- K-quant oracle tests (Q2_K..Q6_K, 256-element super-blocks) ----

    private const int QK_K = 256;

    private static int BlockBytesKOf(QuantDType q) => q switch
    {
        QuantDType.Q2_K => 84, QuantDType.Q3_K => 110, QuantDType.Q4_K => 144, QuantDType.Q5_K => 176, QuantDType.Q6_K => 210,
        _ => throw new InvalidOperationException(),
    };

    /// <summary>Direct port of <see cref="Gpu.Kernels.QuantMatmulKernels.KValue"/> (and the byte
    /// helpers it reads) for the CPU-side gather oracle: one 256-super-block at <paramref name="bs"/>,
    /// element <paramref name="pos"/>. Valid for the aligned geometry of the tests (K a multiple of
    /// QK_K, so every output column starts a super-block), which is exactly the real GGUF geometry.</summary>
    private static float CpuKValue(QuantDType q, byte[] raw, int bs, int pos)
    {
        if (q == QuantDType.Q2_K)
        {
            float dS = HalfToFloat((ushort)(raw[bs + 80] | (raw[bs + 81] << 8)));
            float mS = HalfToFloat((ushort)(raw[bs + 82] | (raw[bs + 83] << 8)));
            int g = pos >> 4;
            int s0 = raw[bs + g] & 0x0F;
            int m0 = raw[bs + g] >> 4;
            int qsByte = (pos >> 7) * 32 + (pos & 31);
            int v = (raw[bs + 16 + qsByte] >> (((pos & 127) >> 5) << 1)) & 3;
            return (float)s0 * v * dS - (float)m0 * mS;
        }
        if (q == QuantDType.Q3_K)
        {
            float dAll = HalfToFloat((ushort)(raw[bs + 108] | (raw[bs + 109] << 8)));
            int g = pos >> 4;
            int sc = K3ScaleC(raw, bs, g) - 32;
            int qsByte = (pos >> 7) * 32 + (pos & 31);
            int s2 = (raw[bs + 32 + qsByte] >> (((pos & 127) >> 5) << 1)) & 3;
            int hBit = (raw[bs + (pos & 31)] >> (pos >> 5)) & 1;
            int actual = s2 - (hBit == 0 ? 4 : 0);
            return dAll * sc * actual;
        }
        if (q == QuantDType.Q4_K)
        {
            float dS = HalfToFloat((ushort)(raw[bs] | (raw[bs + 1] << 8)));
            float mS = HalfToFloat((ushort)(raw[bs + 2] | (raw[bs + 3] << 8)));
            int j = pos >> 5;
            int s = KScaleC(raw, bs + 4, j);
            int m = KMinC(raw, bs + 4, j);
            int qsByte = (pos >> 6) * 32 + (pos & 31);
            int v = (raw[bs + 16 + qsByte] >> (((pos & 63) >> 5) << 2)) & 0x0F;
            return (float)s * v * dS - (float)m * mS;
        }
        if (q == QuantDType.Q5_K)
        {
            float d = HalfToFloat((ushort)(raw[bs] | (raw[bs + 1] << 8)));
            float min = HalfToFloat((ushort)(raw[bs + 2] | (raw[bs + 3] << 8)));
            int j = pos >> 5;
            int sc = KScaleC(raw, bs + 4, j);
            int mn = KMinC(raw, bs + 4, j);
            int idx32 = pos & 31, group64 = pos >> 6, half = (pos & 63) >> 5;
            int bitPos = group64 * 2 + half;
            int hAdd = (raw[bs + 16 + idx32] & (1 << bitPos)) != 0 ? 16 : 0;
            int q5 = half == 0 ? raw[bs + 48 + group64 * 32 + idx32] & 0x0F : raw[bs + 48 + group64 * 32 + idx32] >> 4;
            q5 |= hAdd;
            return (float)sc * q5 * d - (float)mn * min;
        }
        // Q6_K
        float dAll6 = HalfToFloat((ushort)(raw[bs + 208] | (raw[bs + 209] << 8)));
        int nOff = (pos >> 7) << 7;
        int l = pos & 31;
        int col = (pos - nOff) >> 5;
        int qlOff = nOff == 0 ? 0 : 64;
        int qhOff = nOff == 0 ? 0 : 32;
        int qlIdx = (col & 1) == 0 ? l : l + 32;
        int nib = (raw[bs + qlOff + qlIdx] >> ((col & 2) != 0 ? 4 : 0)) & 0x0F;
        int hi = (raw[bs + 128 + qhOff + l] >> (col << 1)) & 0x03;
        int qq = nib | (hi << 4);
        int scaleOff = 192 + (nOff == 0 ? 0 : 8) + (l >> 4) + (col << 1);
        int sc8 = raw[bs + scaleOff] < 128 ? raw[bs + scaleOff] : raw[bs + scaleOff] - 256;
        return dAll6 * sc8 * (qq - 32);
    }

    /// <summary>Port of <see cref="Gpu.Kernels.QuantMatmulKernels.K3Scale"/>: byte-level unwinding
    /// of the Q3_K 12-byte scale block (the CPU scalar's uint shuffle, algebraically equal).</summary>
    private static int K3ScaleC(byte[] raw, int bs, int g)
    {
        int high, low;
        if (g < 4) { low = raw[bs + 96 + g] & 0x0F; high = raw[bs + 104 + g] & 0x03; }
        else if (g < 8) { low = raw[bs + 100 + g - 4] & 0x0F; high = (raw[bs + 104 + g - 4] >> 2) & 0x03; }
        else if (g < 12) { low = (raw[bs + 96 + g - 8] >> 4) & 0x0F; high = (raw[bs + 104 + g - 8] >> 4) & 0x03; }
        else { low = (raw[bs + 100 + g - 12] >> 4) & 0x0F; high = (raw[bs + 104 + g - 12] >> 6) & 0x03; }
        int sc8 = low | (high << 4);
        return sc8 >= 128 ? sc8 - 256 : sc8;
    }

    /// <summary>Port of <see cref="Gpu.Kernels.QuantMatmulKernels.KScale"/> (GetScaleMinK4_Scale_Scalar).</summary>
    private static int KScaleC(byte[] raw, int scales, int j)
        => j < 4 ? raw[scales + j] & 0x3F : (raw[scales + j + 4] & 0x0F) | ((raw[scales + j - 4] >> 6) << 4);

    /// <summary>Port of <see cref="Gpu.Kernels.QuantMatmulKernels.KMin"/> (GetScaleMinK4_Min_Scalar).</summary>
    private static int KMinC(byte[] raw, int scales, int j)
        => j < 4 ? raw[scales + j + 4] & 0x3F : (raw[scales + j + 4] >> 4) | ((raw[scales + j] >> 6) << 4);

    private static unsafe float VecDotForK(float* input, byte* raw, int col, int features, QuantDType q)
        => q switch
        {
            QuantDType.Q2_K => QuantizationKernels.VecDotQ2K_Scalar(input, raw, col, features),
            QuantDType.Q3_K => QuantizationKernels.VecDotQ3K_Scalar(input, raw, col, features),
            QuantDType.Q4_K => QuantizationKernels.VecDotQ4K_Scalar(input, raw, col, features),
            QuantDType.Q5_K => QuantizationKernels.VecDotQ5K_Scalar(input, raw, col, features),
            QuantDType.Q6_K => QuantizationKernels.VecDotQ6K_Scalar(input, raw, col, features),
            _ => throw new InvalidOperationException(),
        };

    /// <summary>The on-device K-quant dequant matmul must reproduce the matching <see cref="VecDot*K_Scalar"/>
    /// on identical raw bytes for every K-quant the engine claims to support. K must be a multiple of
    /// 256: the K-quant super-block layout then lines every output column up on a block boundary (the
    /// real GGUF geometry), which is the geometry <see cref="Gpu.Kernels.QuantMatmulKernels.KValue"/>
    /// addresses by absolute super-block position.</summary>
    [Theory]
    [InlineData(QuantDType.Q2_K)]
    [InlineData(QuantDType.Q3_K)]
    [InlineData(QuantDType.Q4_K)]
    [InlineData(QuantDType.Q5_K)]
    [InlineData(QuantDType.Q6_K)]
    public void DequantMatmulK_AgreesWithVecDotScalar(QuantDType q)
    {
        int M = 2, K = 512, N = 96;
        var rnd = new Random(7 + (int)q);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(w, [N, K], q);

        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        unsafe
        {
            fixed (float* px = x)
            fixed (byte* praw = raw)
                for (int i = 0; i < M; i++)
                    for (int o = 0; o < N; o++)
                        want[i * N + o] = VecDotForK(px + i * K, praw, o, K, q);
        }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, q);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} DequantMatmulK vs VecDot*K_Scalar");
    }

    /// <summary>The on-device DequantGatherK reproduces the CPU block decode of the K-quant embedding
    /// table rows (the same super-block layout the weight-tied LM head matmul consumes). The matmul
    /// theory validates the per-super-block decode; this checks the gather's row addressing.</summary>
    [Theory]
    [InlineData(QuantDType.Q2_K)]
    [InlineData(QuantDType.Q3_K)]
    [InlineData(QuantDType.Q4_K)]
    [InlineData(QuantDType.Q5_K)]
    [InlineData(QuantDType.Q6_K)]
    public void DequantGatherK_MatchesCpuBlockDecode(QuantDType q)
    {
        int V = 64, K = 512;
        var rnd = new Random(11 + (int)q);
        var emb = new float[V * K];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(emb, [V, K], q);

        var ids = new int[] { 3, 40, 9, 1, 63 };
        int M = ids.Length;

        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
            {
                long qd = (long)ids[i] * K + d;
                want[i * K + d] = CpuKValue(q, raw, (int)(qd / QK_K) * BlockBytesKOf(q), (int)(qd % QK_K));
            }

        using var gxb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(gxb.Tensor, tb, idsDev.View, K, q);
        var got = gxb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} DequantGatherK vs CPU block decode");
    }

    private static byte[] ToBF16(ReadOnlySpan<float> values)
    {
        var raw = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
        {
            ushort bf = (ushort)(BitConverter.SingleToInt32Bits(values[i]) >> 16);
            raw[i * 2] = (byte)bf;
            raw[i * 2 + 1] = (byte)(bf >> 8);
        }
        return raw;
    }

    [Fact]
    public unsafe void BF16Matmul_AgreesWithVecDotScalar()
    {
        int M = 4, K = 128, N = 96;
        var rnd = new Random(31);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = ToBF16(w);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = QuantizationKernels.VecDotBF16_Scalar(px + i * K, praw, o, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, QuantDType.BF16);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "BF16Matmul vs VecDotBF16_Scalar");
    }

    [Fact]
    public void BF16Gather_AgreesWithBlockDecode()
    {
        int V = 64, K = 128;
        var rnd = new Random(32);
        var emb = new float[V * K];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = ToBF16(emb);

        var ids = new int[] { 3, 40, 9, 1, 63 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
            {
                long g = (long)ids[i] * K + d;
                ushort bits = (ushort)(raw[g * 2] | (raw[g * 2 + 1] << 8));
                want[i * K + d] = QuantizationKernels.Bf16ToFloat(bits);
            }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, QuantDType.BF16);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "BF16Gather vs BF16 block decode");
    }

    [Fact]
    public void BF16_IsReportedAsOnDevice()
    {
        Assert.Contains(QuantDType.BF16, GpuInferenceEngine.SupportedDtypes);
    }

    [Fact]
    public unsafe void Q8KMatmul_AgreesWithVecDotScalar()
    {
        int M = 4, K = 256, N = 96;
        var rnd = new Random(41);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(w, [N, K], QuantDType.Q8_K);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = QuantizationKernels.VecDotQ8K_Scalar(px + i * K, praw, o, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, QuantDType.Q8_K);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "Q8_KMatmul vs VecDotQ8K_Scalar");
    }

    [Fact]
    public void Q8KGather_AgreesWithBlockDecode()
    {
        int V = 64, K = 256;
        var rnd = new Random(42);
        var emb = new float[V * K];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(emb, [V, K], QuantDType.Q8_K);

        var ids = new int[] { 3, 40, 9, 1, 63 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
            {
                long g = (long)ids[i] * K + d;
                int block = (int)(g / QK_K);
                int pos = (int)(g % QK_K);
                float scale = BitConverter.ToSingle(raw, block * 292);
                int q = unchecked((sbyte)raw[block * 292 + 4 + pos]);
                want[i * K + d] = q * scale;
            }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, QuantDType.Q8_K);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "Q8_KGather vs Q8_K block decode");
    }

    [Fact]
    public void Q8K_IsReportedAsOnDevice()
    {
        Assert.Contains(QuantDType.Q8_K, GpuInferenceEngine.SupportedDtypes);
    }

    private static byte[] RandomMXFP4(int rows, int cols, Random rng)
    {
        int nBlocks = (cols + QK - 1) / QK;
        var raw = new byte[rows * nBlocks * 17];
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < nBlocks; b++)
            {
                int o = (r * nBlocks + b) * 17;
                raw[o] = (byte)rng.Next(120, 135);   // 2^-7 .. 2^7
                for (int j = 0; j < 16; j++) raw[o + 1 + j] = (byte)rng.Next(0, 256);
            }
        return raw;
    }

    private static float Mxfp4Value(int nib) => nib switch
    {
        0 => 0f, 1 => 0.5f, 2 => 1f, 3 => 1.5f,
        4 => 2f, 5 => 3f, 6 => 4f, 7 => 6f,
        8 => 0f, 9 => -0.5f, 10 => -1f, 11 => -1.5f,
        12 => -2f, 13 => -3f, 14 => -4f, _ => -6f,
    };

    [Fact]
    public unsafe void MXFP4Matmul_AgreesWithVecDotScalar()
    {
        int M = 4, K = 64, N = 32;
        var rnd = new Random(51);
        byte[] raw = RandomMXFP4(N, K, rnd);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = QuantizationKernels.VecDotMXFP4_Scalar(px + i * K, praw, o, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, QuantDType.MXFP4);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "MXFP4Matmul vs VecDotMXFP4_Scalar");
    }

    [Fact]
    public void MXFP4Gather_AgreesWithBlockDecode()
    {
        int V = 16, K = 64;
        var rnd = new Random(52);
        byte[] raw = RandomMXFP4(V, K, rnd);
        var ids = new int[] { 3, 11, 0, 7 };
        int M = ids.Length;
        int nBlocks = (K + QK - 1) / QK;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
            {
                int block = (ids[i] * nBlocks + d / QK) * 17;
                float scale = QuantizationKernels.E8M0ToFloat_Scalar(raw[block]);
                int t = d % QK;
                int nib = t < QK / 2
                    ? (raw[block + 1 + t] & 0x0F)
                    : (raw[block + 1 + t - QK / 2] >> 4);
                want[i * K + d] = scale * Mxfp4Value(nib);
            }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, QuantDType.MXFP4);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "MXFP4Gather vs MXFP4 block decode");
    }

    [Fact]
    public void MXFP4_IsReportedAsOnDevice()
    {
        Assert.Contains(QuantDType.MXFP4, GpuInferenceEngine.SupportedDtypes);
    }

    private static byte[] RandomIQ4XS(int rows, int cols, Random rng)
    {
        int blocks = rows * cols / QK_K;
        var raw = new byte[blocks * 136];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * 136;
            raw[o] = 0x00;
            raw[o + 1] = 0x3C;   // fp16 1.0
            raw[o + 2] = (byte)rng.Next(0, 256);
            raw[o + 3] = (byte)rng.Next(0, 256);
            for (int j = 4; j < 136; j++) raw[o + j] = (byte)rng.Next(0, 256);
        }
        return raw;
    }

    [Fact]
    public unsafe void IQ4XSMatmul_AgreesWithVecDotScalar()
    {
        int M = 4, K = 256, N = 32;
        var rnd = new Random(61);
        byte[] raw = RandomIQ4XS(N, K, rnd);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = QuantizationKernels.VecDotIQ4_XS_Scalar(px + i * K, praw, o, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, QuantDType.IQ4_XS);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "IQ4_XSMatmul vs VecDotIQ4_XS_Scalar");
    }

    [Fact]
    public void IQ4XSGather_AgreesWithBlockDecode()
    {
        int V = 8, K = 256;
        var rnd = new Random(62);
        byte[] raw = RandomIQ4XS(V, K, rnd);
        var decoded = new float[V * K];
        using (var ms = new MemoryStream(raw))
        using (var reader = new BinaryReader(ms))
            QuantizationKernels.ReadIQ4_XS_Scalar(reader, decoded, decoded.Length);

        var ids = new int[] { 3, 7, 0, 5 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
                want[i * K + d] = decoded[ids[i] * K + d];

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, QuantDType.IQ4_XS);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "IQ4_XSGather vs IQ4_XS block decode");
    }

    [Fact]
    public void IQ4XS_IsReportedAsOnDevice()
    {
        Assert.Contains(QuantDType.IQ4_XS, GpuInferenceEngine.SupportedDtypes);
    }

    [Fact]
    public unsafe void F16Matmul_AgreesWithVecDotScalar()
    {
        int M = 4, K = 128, N = 96;
        var rnd = new Random(71);
        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(w, [N, K], QuantDType.F16);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = QuantizationKernels.VecDotF16_Scalar(px + i * K, praw, o, K);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, QuantDType.F16);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "F16Matmul vs VecDotF16_Scalar");
    }

    [Fact]
    public void F16Gather_AgreesWithBlockDecode()
    {
        int V = 64, K = 128;
        var rnd = new Random(72);
        var emb = new float[V * K];
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = TensorQuantizer.Quantize(emb, [V, K], QuantDType.F16);

        var ids = new int[] { 3, 40, 9, 1, 63 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
            {
                int o = (ids[i] * K + d) * 2;
                want[i * K + d] = QuantizationKernels.HalfToFloat_Scalar(
                    (ushort)(raw[o] | (raw[o + 1] << 8)));
            }

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, QuantDType.F16);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "F16Gather vs F16 block decode");
    }

    [Fact]
    public void F16_IsReportedAsOnDevice()
    {
        Assert.Contains(QuantDType.F16, GpuInferenceEngine.SupportedDtypes);
    }

    private static int IQ23BlockBytes(QuantDType q) => q switch
    {
        QuantDType.IQ2_XXS => 66,
        QuantDType.IQ2_XS => 74,
        QuantDType.IQ3_XXS => 98,
        QuantDType.IQ2_S => 82,
        QuantDType.IQ3_S => 110,
        _ => throw new InvalidOperationException($"not an IQ2/IQ3 format: {q}"),
    };

    private static byte[] RandomIQ23(QuantDType q, int rows, int cols, Random rng)
    {
        int blockBytes = IQ23BlockBytes(q);
        int blocks = rows * cols / QK_K;
        var raw = new byte[blocks * blockBytes];
        for (int b = 0; b < blocks; b++)
        {
            int o = b * blockBytes;
            raw[o] = 0x00;
            raw[o + 1] = 0x3C;   // fp16 1.0 super-scale
            for (int j = 2; j < blockBytes; j++) raw[o + j] = (byte)rng.Next(0, 256);
        }
        return raw;
    }

    [Theory]
    [InlineData(QuantDType.IQ2_XXS)]
    [InlineData(QuantDType.IQ2_XS)]
    [InlineData(QuantDType.IQ3_XXS)]
    [InlineData(QuantDType.IQ2_S)]
    [InlineData(QuantDType.IQ3_S)]
    public unsafe void IQ23Matmul_AgreesWithVecDotScalar(QuantDType q)
    {
        int M = 4, K = 256, N = 32;
        var rnd = new Random(81 + (int)q);
        byte[] raw = RandomIQ23(q, N, K, rnd);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = q switch
                    {
                        QuantDType.IQ2_XXS => QuantizationKernels.VecDotIQ2_XXS_Scalar(px + i * K, praw, o, K),
                        QuantDType.IQ2_XS => QuantizationKernels.VecDotIQ2_XS_Scalar(px + i * K, praw, o, K),
                        QuantDType.IQ3_XXS => QuantizationKernels.VecDotIQ3_XXS_Scalar(px + i * K, praw, o, K),
                        QuantDType.IQ2_S => QuantizationKernels.VecDotIQ2_S_Scalar(px + i * K, praw, o, K),
                        _ => QuantizationKernels.VecDotIQ3_S_Scalar(px + i * K, praw, o, K),
                    };

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, q);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-4, $"{q} matmul vs CPU scalar");
    }

    [Theory]
    [InlineData(QuantDType.IQ2_XXS)]
    [InlineData(QuantDType.IQ2_XS)]
    [InlineData(QuantDType.IQ3_XXS)]
    [InlineData(QuantDType.IQ2_S)]
    [InlineData(QuantDType.IQ3_S)]
    public void IQ23Gather_AgreesWithReadScalar(QuantDType q)
    {
        int V = 8, K = 256;
        var rnd = new Random(91 + (int)q);
        byte[] raw = RandomIQ23(q, V, K, rnd);

        var decoded = new float[V * K];
        using (var ms = new MemoryStream(raw))
        using (var reader = new BinaryReader(ms))
        {
            switch (q)
            {
                case QuantDType.IQ2_XXS: QuantizationKernels.ReadIQ2_XXS_Scalar(reader, decoded, decoded.Length); break;
                case QuantDType.IQ2_XS: QuantizationKernels.ReadIQ2_XS_Scalar(reader, decoded, decoded.Length); break;
                case QuantDType.IQ3_XXS: QuantizationKernels.ReadIQ3_XXS_Scalar(reader, decoded, decoded.Length); break;
                case QuantDType.IQ2_S: QuantizationKernels.ReadIQ2_S_Scalar(reader, decoded, decoded.Length); break;
                default: QuantizationKernels.ReadIQ3_S_Scalar(reader, decoded, decoded.Length); break;
            }
        }

        var ids = new int[] { 3, 7, 0, 5 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
                want[i * K + d] = decoded[ids[i] * K + d];

        using var xb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(xb.Tensor, tb, idsDev.View, K, q);
        var got = xb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-4, $"{q} gather vs CPU read");
    }

    [Theory]
    [InlineData(QuantDType.IQ2_XXS)]
    [InlineData(QuantDType.IQ2_XS)]
    [InlineData(QuantDType.IQ3_XXS)]
    [InlineData(QuantDType.IQ2_S)]
    [InlineData(QuantDType.IQ3_S)]
    public void IQ23_IsReportedAsOnDevice(QuantDType q)
    {
        Assert.Contains(q, GpuInferenceEngine.SupportedDtypes);
    }

    private static int OneBitQKOf(QuantDType q) => q switch
    {
        QuantDType.Q1_0 or QuantDType.PTQ1_0 => 128,
        QuantDType.Q2_0 => 64,
        _ => 256,
    };

    private static int OneBitBlockBytesOf(QuantDType q) => q switch
    {
        QuantDType.Q1_0 => 18,
        QuantDType.Q2_0 => 18,
        QuantDType.PTQ1_0 => 28,
        QuantDType.IQ1_S => 50,
        QuantDType.IQ1_M => 56,
        QuantDType.TQ1_0 => 54,
        QuantDType.TQ2_0 => 66,
        _ => throw new InvalidOperationException($"not a 1-bit/ternary format: {q}"),
    };

    private static void PutHalfOne(byte[] raw, int offset)
    {
        raw[offset] = 0x00;
        raw[offset + 1] = 0x3C; // fp16 1.0
    }

    private static byte[] RandomOneBit(QuantDType q, int rows, int cols, Random rng)
    {
        int qk = OneBitQKOf(q);
        int blockBytes = OneBitBlockBytesOf(q);
        int nBlocks = (cols + qk - 1) / qk;
        var raw = new byte[rows * nBlocks * blockBytes];
        rng.NextBytes(raw);
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < nBlocks; b++)
            {
                int o = (r * nBlocks + b) * blockBytes;
                if (q == QuantDType.IQ1_M)
                {
                    // Distribute the four top nibbles so the assembled fp16 scale is
                    // 0x3C00 (1.0), leaving the low 12 scale/delta bits random.
                    int sc0 = ((raw[o + 48] | (raw[o + 49] << 8)) & 0x0FFF) | (0x0 << 12);
                    int sc1 = ((raw[o + 50] | (raw[o + 51] << 8)) & 0x0FFF) | (0x0 << 12);
                    int sc2 = ((raw[o + 52] | (raw[o + 53] << 8)) & 0x0FFF) | (0xC << 12);
                    int sc3 = ((raw[o + 54] | (raw[o + 55] << 8)) & 0x0FFF) | (0x3 << 12);
                    raw[o + 48] = (byte)sc0; raw[o + 49] = (byte)(sc0 >> 8);
                    raw[o + 50] = (byte)sc1; raw[o + 51] = (byte)(sc1 >> 8);
                    raw[o + 52] = (byte)sc2; raw[o + 53] = (byte)(sc2 >> 8);
                    raw[o + 54] = (byte)sc3; raw[o + 55] = (byte)(sc3 >> 8);
                }
                else
                {
                    PutHalfOne(raw, o + q switch
                    {
                        QuantDType.Q1_0 or QuantDType.Q2_0 or QuantDType.IQ1_S => 0,
                        QuantDType.PTQ1_0 => 26,
                        QuantDType.TQ1_0 => 52,
                        QuantDType.TQ2_0 => 64,
                        _ => 0,
                    });
                }
            }
        }
        return raw;
    }

    private static unsafe float VecDotForOneBit(float* input, byte* raw, int col, int features, QuantDType q)
        => q switch
        {
            QuantDType.Q1_0 => QuantizationKernels.VecDotQ1_0_Scalar(input, raw, col, features),
            QuantDType.Q2_0 => QuantizationKernels.VecDotQ2_0_Scalar(input, raw, col, features),
            QuantDType.PTQ1_0 => QuantizationKernels.VecDotPTQ1_0_Scalar(input, raw, col, features),
            QuantDType.IQ1_S => QuantizationKernels.VecDotIQ1_S_Scalar(input, raw, col, features),
            QuantDType.IQ1_M => QuantizationKernels.VecDotIQ1_M_Scalar(input, raw, col, features),
            QuantDType.TQ1_0 => QuantizationKernels.VecDotTQ1_0_Scalar(input, raw, col, features),
            _ => QuantizationKernels.VecDotTQ2_0_Scalar(input, raw, col, features),
        };

    private static void ReadOneBit(QuantDType q, byte[] raw, float[] decoded)
    {
        using var ms = new MemoryStream(raw);
        using var reader = new BinaryReader(ms);
        switch (q)
        {
            case QuantDType.Q1_0: QuantizationKernels.ReadQ1_0_Scalar(reader, decoded, decoded.Length); break;
            case QuantDType.Q2_0: QuantizationKernels.ReadQ2_0_Scalar(reader, decoded, decoded.Length); break;
            case QuantDType.PTQ1_0: QuantizationKernels.ReadPTQ1_0_Scalar(reader, decoded, decoded.Length); break;
            case QuantDType.IQ1_S: QuantizationKernels.ReadIQ1_S_Scalar(reader, decoded, decoded.Length); break;
            case QuantDType.IQ1_M: QuantizationKernels.ReadIQ1_M_Scalar(reader, decoded, decoded.Length); break;
            case QuantDType.TQ1_0: QuantizationKernels.ReadTQ1_0_Scalar(reader, decoded, decoded.Length); break;
            default: QuantizationKernels.ReadTQ2_0_Scalar(reader, decoded, decoded.Length); break;
        }
    }

    [Theory]
    [InlineData(QuantDType.Q1_0)]
    [InlineData(QuantDType.Q2_0)]
    [InlineData(QuantDType.PTQ1_0)]
    [InlineData(QuantDType.IQ1_S)]
    [InlineData(QuantDType.IQ1_M)]
    [InlineData(QuantDType.TQ1_0)]
    [InlineData(QuantDType.TQ2_0)]
    public unsafe void OneBitMatmul_AgreesWithVecDotScalar(QuantDType q)
    {
        int M = 4, K = 512, N = 32;
        var rnd = new Random(107 + (int)q);
        byte[] raw = RandomOneBit(q, N, K, rnd);
        var x = new float[M * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        var want = new float[M * N];
        fixed (float* px = x)
        fixed (byte* praw = raw)
            for (int i = 0; i < M; i++)
                for (int o = 0; o < N; o++)
                    want[i * N + o] = VecDotForOneBit(px + i * K, praw, o, K, q);

        using var xb = new DeviceBuffer(Dev, M, K);
        using var yb = new DeviceBuffer(Dev, M, N);
        using var wb = new DeviceByteBuffer(Dev.Accelerator, raw);
        xb.Tensor.Upload(x);
        Dev.Kernels.DequantMatmul(yb.Tensor, xb.Tensor, wb, K, N, q);
        var got = yb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} DequantMatmul1Bit vs VecDot*_Scalar");
    }

    [Theory]
    [InlineData(QuantDType.Q1_0)]
    [InlineData(QuantDType.Q2_0)]
    [InlineData(QuantDType.PTQ1_0)]
    [InlineData(QuantDType.IQ1_S)]
    [InlineData(QuantDType.IQ1_M)]
    [InlineData(QuantDType.TQ1_0)]
    [InlineData(QuantDType.TQ2_0)]
    public void OneBitGather_MatchesCpuRead(QuantDType q)
    {
        int V = 8, K = 512;
        var rnd = new Random(109 + (int)q);
        byte[] raw = RandomOneBit(q, V, K, rnd);
        var decoded = new float[V * K];
        ReadOneBit(q, raw, decoded);

        var ids = new int[] { 3, 7, 0, 5 };
        int M = ids.Length;
        var want = new float[M * K];
        for (int i = 0; i < M; i++)
            for (int d = 0; d < K; d++)
                want[i * K + d] = decoded[ids[i] * K + d];

        using var gxb = new DeviceBuffer(Dev, M, K);
        using var tb = new DeviceByteBuffer(Dev.Accelerator, raw);
        using var idsDev = Dev.UploadInts(ids);
        Dev.Kernels.DequantGather(gxb.Tensor, tb, idsDev.View, K, q);
        var got = gxb.Tensor.ToArray();

        GpuTestDevice.AssertClose(want, got, 2e-5, $"{q} DequantGather1Bit vs CPU read");
    }

    [Theory]
    [InlineData(QuantDType.Q1_0)]
    [InlineData(QuantDType.Q2_0)]
    [InlineData(QuantDType.PTQ1_0)]
    [InlineData(QuantDType.IQ1_S)]
    [InlineData(QuantDType.IQ1_M)]
    [InlineData(QuantDType.TQ1_0)]
    [InlineData(QuantDType.TQ2_0)]
    public void OneBit_IsReportedAsOnDevice(QuantDType q)
    {
        Assert.Contains(q, GpuInferenceEngine.SupportedDtypes);
    }
}
