using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Model.Layers;
using Xunit;

namespace SharpMind.Tests.Quantization;

/// <summary>
/// Fused Q/K/V wide matmul: one quantized activation row and one parallel dispatch
/// produce all three projections. Each projection must match its standalone wide
/// kernel bit-for-bit, for both decode (m = 1) and the parallel row-quantize path
/// (m &gt;= 16), across every wide layout.
/// </summary>
public class FusedQkvWideTests
{
    [Theory]
    [InlineData("q8_0")]
    [InlineData("q4_k")]
    [InlineData("q6_k")]
    [InlineData("widebyte")]
    public unsafe void MatchesSeparateProjections(string kind)
    {
        switch (kind)
        {
            case "q8_0": RunQ8_0(); break;
            case "q4_k": RunQ4K(); break;
            case "q6_k": RunQ6K(); break;
            case "widebyte": RunWideByte(); break;
            default: throw new ArgumentOutOfRangeException(nameof(kind));
        }
    }

    [Fact]
    public void TryCreateRejectsMismatchedShapes()
    {
        const int k = 32;
        if (!Q8_0WideWeights.IsSupported(k, 8) || !Q8_0WideWeights.IsSupported(k * 2, 8)) return;
        var rng = new Random(101);
        using var q = Q8_0WideWeights.TryCreate(RandomQ8(k, 8, rng), k, 8)!;
        using var kMismatch = Q8_0WideWeights.TryCreate(RandomQ8(k * 2, 8, rng), k * 2, 8)!;
        Assert.Null(FusedQkvWide.TryCreate(
            WideQkvPart.ForQ8_0(q), WideQkvPart.ForQ8_0(kMismatch), WideQkvPart.ForQ8_0(q)));
    }

    [Fact]
    public unsafe void FusedPairMixedKindsMatchesSeparateProjections()
    {
        const int k = 256, nA = 24, nB = 16;
        if (!Q6KWideWeights.IsSupported(k, nA) || !Q4KWideWeights.IsSupported(k, nB)) return;

        var rng = new Random(303);
        using var a = Q6KWideWeights.TryCreate(RandomQ6K(k, nA, rng), k, nA)!;
        using var b = Q4KWideWeights.TryCreate(RandomQ4K(k, nB, rng), k, nB)!;
        var fused = FusedWidePair.TryCreate(WideQkvPart.ForQ6K(a), WideQkvPart.ForQ4K(b));
        Assert.NotNull(fused);

        foreach (int m in new[] { 1, 5, 17 })
        {
            var input = RandomInput(m * k, rng);
            var aRef = RunSingle(a, input, m, nA);
            var bRef = RunSingle(b, input, m, nB);
            var aGot = new float[m * nA];
            var bGot = new float[m * nB];
            fixed (float* pIn = input)
            fixed (float* pA = aGot)
            fixed (float* pB = bGot)
                fused!.MatMul(pIn, pA, pB, m);
            AssertExact(aRef, aGot);
            AssertExact(bRef, bGot);
        }
    }

    [Fact]
    public unsafe void LayerFusionPartsMatchLayerForward()
    {
        const int k = 64, nq = 24, nk = 16, nv = 32, seqLen = 2;
        if (!Q8_0WideWeights.IsSupported(k, nq) ||
            !Q8_0WideWeights.IsSupported(k, nk) ||
            !Q8_0WideWeights.IsSupported(k, nv)) return;

        var mapping = SharpMindConfig.Gpt.ToJigSawMapping(parallel: true);
        var rng = new Random(202);
        using var q = (InferenceLinearLayer)LinearLayerFactory.Create(
            "q", k, nq, true, null, null, QuantDType.Q8_0, mapping);
        using var kk = (InferenceLinearLayer)LinearLayerFactory.Create(
            "k", k, nk, true, null, null, QuantDType.Q8_0, mapping);
        using var v = (InferenceLinearLayer)LinearLayerFactory.Create(
            "v", k, nv, true, null, null, QuantDType.Q8_0, mapping);

        q.SetRawWeight(RandomQ8(k, nq, rng));
        kk.SetRawWeight(RandomQ8(k, nk, rng));
        v.SetRawWeight(RandomQ8(k, nv, rng));
        var bq = RandomInput(nq, rng);
        var bk = RandomInput(nk, rng);
        var bv = RandomInput(nv, rng);
        q.LoadBias(bq);
        kk.LoadBias(bk);
        v.LoadBias(bv);

        Assert.True(q.TryPrepareWideFusion(out WideQkvPart qp));
        Assert.True(kk.TryPrepareWideFusion(out WideQkvPart kp));
        Assert.True(v.TryPrepareWideFusion(out WideQkvPart vp));
        var fused = FusedQkvWide.TryCreate(qp, kp, vp);
        Assert.NotNull(fused);

        using var input = new Tensor<float>(1, seqLen, k);
        var inputData = RandomInput(seqLen * k, rng);
        inputData.CopyTo(input.Data);

        using var qRef = q.Forward(input);
        using var kRef = kk.Forward(input);
        using var vRef = v.Forward(input);

        var qFused = new float[seqLen * nq];
        var kFused = new float[seqLen * nk];
        var vFused = new float[seqLen * nv];
        fixed (float* pIn = inputData)
        fixed (float* pQ = qFused)
        fixed (float* pK = kFused)
        fixed (float* pV = vFused)
            fused!.MatMul(pIn, pQ, pK, pV, seqLen);

        for (int i = 0; i < nq * seqLen; i++)
        {
            int row = i / nq, col = i % nq;
            Assert.Equal(qRef.Data[row * nq + col], qFused[i] + bq[col]);
        }
        for (int i = 0; i < nk * seqLen; i++)
        {
            int row = i / nk, col = i % nk;
            Assert.Equal(kRef.Data[row * nk + col], kFused[i] + bk[col]);
        }
        for (int i = 0; i < nv * seqLen; i++)
        {
            int row = i / nv, col = i % nv;
            Assert.Equal(vRef.Data[row * nv + col], vFused[i] + bv[col]);
        }
    }

    private static unsafe void RunQ8_0()
    {
        const int k = 96, nq = 24, nk = 16, nv = 32;
        if (!Q8_0WideWeights.IsSupported(k, nq) ||
            !Q8_0WideWeights.IsSupported(k, nk) ||
            !Q8_0WideWeights.IsSupported(k, nv)) return;

        var rng = new Random(11);
        using var q = Q8_0WideWeights.TryCreate(RandomQ8(k, nq, rng), k, nq)!;
        using var kk = Q8_0WideWeights.TryCreate(RandomQ8(k, nk, rng), k, nk)!;
        using var v = Q8_0WideWeights.TryCreate(RandomQ8(k, nv, rng), k, nv)!;
        var fused = FusedQkvWide.TryCreate(
            WideQkvPart.ForQ8_0(q), WideQkvPart.ForQ8_0(kk), WideQkvPart.ForQ8_0(v));
        Assert.NotNull(fused);

        foreach (int m in new[] { 1, 5, 17 })
        {
            var input = RandomInput(m * k, rng);
            var qRef = RunSingle(q, input, m, nq);
            var kRef = RunSingle(kk, input, m, nk);
            var vRef = RunSingle(v, input, m, nv);
            var qGot = new float[m * nq];
            var kGot = new float[m * nk];
            var vGot = new float[m * nv];
            fixed (float* pIn = input)
            fixed (float* pQ = qGot)
            fixed (float* pK = kGot)
            fixed (float* pV = vGot)
                fused!.MatMul(pIn, pQ, pK, pV, m);
            AssertExact(qRef, qGot);
            AssertExact(kRef, kGot);
            AssertExact(vRef, vGot);
        }
    }

    private static unsafe void RunQ4K()
    {
        const int k = 256, nq = 8, nk = 16, nv = 24;
        if (!Q4KWideWeights.IsSupported(k, nq) ||
            !Q4KWideWeights.IsSupported(k, nk) ||
            !Q4KWideWeights.IsSupported(k, nv)) return;

        var rng = new Random(22);
        using var q = Q4KWideWeights.TryCreate(RandomQ4K(k, nq, rng), k, nq)!;
        using var kk = Q4KWideWeights.TryCreate(RandomQ4K(k, nk, rng), k, nk)!;
        using var v = Q4KWideWeights.TryCreate(RandomQ4K(k, nv, rng), k, nv)!;
        var fused = FusedQkvWide.TryCreate(
            WideQkvPart.ForQ4K(q), WideQkvPart.ForQ4K(kk), WideQkvPart.ForQ4K(v));
        Assert.NotNull(fused);

        foreach (int m in new[] { 1, 5, 17 })
        {
            var input = RandomInput(m * k, rng);
            var qRef = RunSingle(q, input, m, nq);
            var kRef = RunSingle(kk, input, m, nk);
            var vRef = RunSingle(v, input, m, nv);
            var qGot = new float[m * nq];
            var kGot = new float[m * nk];
            var vGot = new float[m * nv];
            fixed (float* pIn = input)
            fixed (float* pQ = qGot)
            fixed (float* pK = kGot)
            fixed (float* pV = vGot)
                fused!.MatMul(pIn, pQ, pK, pV, m);
            AssertExact(qRef, qGot);
            AssertExact(kRef, kGot);
            AssertExact(vRef, vGot);
        }
    }

    private static unsafe void RunQ6K()
    {
        const int k = 256, nq = 8, nk = 16, nv = 24;
        if (!Q6KWideWeights.IsSupported(k, nq) ||
            !Q6KWideWeights.IsSupported(k, nk) ||
            !Q6KWideWeights.IsSupported(k, nv)) return;

        var rng = new Random(33);
        using var q = Q6KWideWeights.TryCreate(RandomQ6K(k, nq, rng), k, nq)!;
        using var kk = Q6KWideWeights.TryCreate(RandomQ6K(k, nk, rng), k, nk)!;
        using var v = Q6KWideWeights.TryCreate(RandomQ6K(k, nv, rng), k, nv)!;
        var fused = FusedQkvWide.TryCreate(
            WideQkvPart.ForQ6K(q), WideQkvPart.ForQ6K(kk), WideQkvPart.ForQ6K(v));
        Assert.NotNull(fused);

        foreach (int m in new[] { 1, 5, 17 })
        {
            var input = RandomInput(m * k, rng);
            var qRef = RunSingle(q, input, m, nq);
            var kRef = RunSingle(kk, input, m, nk);
            var vRef = RunSingle(v, input, m, nv);
            var qGot = new float[m * nq];
            var kGot = new float[m * nk];
            var vGot = new float[m * nv];
            fixed (float* pIn = input)
            fixed (float* pQ = qGot)
            fixed (float* pK = kGot)
            fixed (float* pV = vGot)
                fused!.MatMul(pIn, pQ, pK, pV, m);
            AssertExact(qRef, qGot);
            AssertExact(kRef, kGot);
            AssertExact(vRef, vGot);
        }
    }

    private static unsafe void RunWideByte()
    {
        const int k = 32, nq = 8, nk = 16, nv = 24;
        var rng = new Random(44);
        using var q = WideByteWeights.TryCreate(RandomWideByte(k, nq, rng), k, nq, QuantDType.Q4_0)!;
        using var kk = WideByteWeights.TryCreate(RandomWideByte(k, nk, rng), k, nk, QuantDType.Q4_0)!;
        using var v = WideByteWeights.TryCreate(RandomWideByte(k, nv, rng), k, nv, QuantDType.Q4_0)!;
        var fused = FusedQkvWide.TryCreate(
            WideQkvPart.ForWideByte(q), WideQkvPart.ForWideByte(kk), WideQkvPart.ForWideByte(v));
        Assert.NotNull(fused);

        foreach (int m in new[] { 1, 5, 17 })
        {
            var input = RandomInput(m * k, rng);
            var qRef = RunSingle(q, input, m, nq);
            var kRef = RunSingle(kk, input, m, nk);
            var vRef = RunSingle(v, input, m, nv);
            var qGot = new float[m * nq];
            var kGot = new float[m * nk];
            var vGot = new float[m * nv];
            fixed (float* pIn = input)
            fixed (float* pQ = qGot)
            fixed (float* pK = kGot)
            fixed (float* pV = vGot)
                fused!.MatMul(pIn, pQ, pK, pV, m);
            AssertExact(qRef, qGot);
            AssertExact(kRef, kGot);
            AssertExact(vRef, vGot);
        }
    }

    private static unsafe float[] RunSingle(Q8_0WideWeights wide, float[] input, int m, int n)
    {
        var output = new float[m * n];
        fixed (float* pIn = input)
        fixed (float* pOut = output)
            wide.MatMul(pIn, pOut, m);
        return output;
    }

    private static unsafe float[] RunSingle(Q4KWideWeights wide, float[] input, int m, int n)
    {
        var output = new float[m * n];
        fixed (float* pIn = input)
        fixed (float* pOut = output)
            wide.MatMul(pIn, pOut, m);
        return output;
    }

    private static unsafe float[] RunSingle(Q6KWideWeights wide, float[] input, int m, int n)
    {
        var output = new float[m * n];
        fixed (float* pIn = input)
        fixed (float* pOut = output)
            wide.MatMul(pIn, pOut, m);
        return output;
    }

    private static unsafe float[] RunSingle(WideByteWeights wide, float[] input, int m, int n)
    {
        var output = new float[m * n];
        fixed (float* pIn = input)
        fixed (float* pOut = output)
            wide.MatMul(pIn, pOut, m);
        return output;
    }

    private static void AssertExact(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i] == actual[i], $"index {i}: expected {expected[i]}, got {actual[i]}");
    }

    private static byte[] RandomQ8(int k, int n, Random rng)
    {
        var raw = new byte[(long)n * (k / 32) * 34];
        rng.NextBytes(raw);
        for (int off = 0; off < raw.Length; off += 34)
        {
            ushort half = BitConverter.HalfToUInt16Bits((Half)(0.25 + rng.NextDouble()));
            raw[off] = (byte)half;
            raw[off + 1] = (byte)(half >> 8);
        }
        return raw;
    }

    private static byte[] RandomQ4K(int k, int n, Random rng)
    {
        var raw = new byte[(long)n * (k / 256) * 144];
        rng.NextBytes(raw);
        for (int off = 0; off < raw.Length; off += 144)
        {
            ushort d = BitConverter.HalfToUInt16Bits((Half)(0.25 + rng.NextDouble()));
            ushort dmin = BitConverter.HalfToUInt16Bits((Half)(0.05 + rng.NextDouble() * 0.1));
            raw[off] = (byte)d;
            raw[off + 1] = (byte)(d >> 8);
            raw[off + 2] = (byte)dmin;
            raw[off + 3] = (byte)(dmin >> 8);
        }
        return raw;
    }

    private static byte[] RandomQ6K(int k, int n, Random rng)
    {
        var raw = new byte[(long)n * (k / 256) * 210];
        rng.NextBytes(raw);
        for (int off = 0; off < raw.Length; off += 210)
        {
            ushort d = BitConverter.HalfToUInt16Bits((Half)(0.25 + rng.NextDouble()));
            raw[off + 208] = (byte)d;
            raw[off + 209] = (byte)(d >> 8);
        }
        return raw;
    }

    private static byte[] RandomWideByte(int k, int n, Random rng)
    {
        var raw = new byte[(long)n * (k / 32) * 18];
        rng.NextBytes(raw);
        for (int off = 0; off < raw.Length; off += 18)
        {
            ushort d = BitConverter.HalfToUInt16Bits((Half)(0.1 + rng.NextDouble()));
            raw[off] = (byte)d;
            raw[off + 1] = (byte)(d >> 8);
        }
        return raw;
    }

    private static float[] RandomInput(int length, Random rng)
    {
        var x = new float[length];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4 - 2);
        return x;
    }
}
