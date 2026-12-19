using System.Runtime.Intrinsics.X86;
using SharpMind.Core;
using SharpMind.Core.Quantization;
using Xunit;

namespace SharpMind.Tests.Quantization;

/// <summary>
/// Canonical GGML block layouts for the 1/2-bit formats and their SIMD kernels.
/// The dequantization checks are hand-computed fixtures so they do not depend on
/// the reference-data generator; the cross-tier checks exercise the AVX2/FMA
/// implementations against the scalar kernels and the decoded float weights.
/// </summary>
public class SubOneBitFormatTests
{
    private const byte HalfOneLo = 0x00;
    private const byte HalfOneHi = 0x3C; // 0x3C00 = 1.0 in IEEE-754 binary16

    [Fact]
    public void CanonicalBlockSizesMatchGgmlLayouts()
    {
        Assert.Equal(128, QuantizationOps.GetBlockSize(QuantDType.Q1_0));
        Assert.Equal(64, QuantizationOps.GetBlockSize(QuantDType.Q2_0));
        Assert.Equal(256, QuantizationOps.GetBlockSize(QuantDType.IQ1_S));
        Assert.Equal(256, QuantizationOps.GetBlockSize(QuantDType.IQ1_M));
        Assert.Equal(256, QuantizationOps.GetBlockSize(QuantDType.TQ1_0));
        Assert.Equal(256, QuantizationOps.GetBlockSize(QuantDType.TQ2_0));
        Assert.Equal(128, QuantizationOps.GetBlockSize(QuantDType.PTQ1_0));

        Assert.Equal(54, QuantizationOps.GetRawTensorByteCount([128, 3], QuantDType.Q1_0));
        Assert.Equal(54, QuantizationOps.GetRawTensorByteCount([64, 3], QuantDType.Q2_0));
        Assert.Equal(50, QuantizationOps.GetRawTensorByteCount([256, 1], QuantDType.IQ1_S));
        Assert.Equal(56, QuantizationOps.GetRawTensorByteCount([256, 1], QuantDType.IQ1_M));
        Assert.Equal(54, QuantizationOps.GetRawTensorByteCount([256, 1], QuantDType.TQ1_0));
        Assert.Equal(66, QuantizationOps.GetRawTensorByteCount([256, 1], QuantDType.TQ2_0));
        Assert.Equal(56, QuantizationOps.GetRawTensorByteCount([128, 2], QuantDType.PTQ1_0));

        // Row padding rounds each row up to a whole block.
        Assert.Equal(72, QuantizationOps.GetRawTensorByteCount([65, 2], QuantDType.Q2_0));
        Assert.Equal(72, QuantizationOps.GetRawTensorByteCount([129, 2], QuantDType.Q1_0));
        Assert.Equal(112, QuantizationOps.GetRawTensorByteCount([129, 2], QuantDType.PTQ1_0));
    }

    [Fact]
    public void Q1_0_ReadsSignBitsFromThe128ElementBlock()
    {
        // d=1.0 at [0..1], qs[0]=0x01 -> first value +1, remaining seven -1.
        var block = new byte[18];
        block[0] = HalfOneLo; block[1] = HalfOneHi;
        block[2] = 0x01;
        var array = ReadBlock(QuantDType.Q1_0, block, 128);

        Assert.Equal(1f, array[0]);
        for (int i = 1; i < 8; i++) Assert.Equal(-1f, array[i]);
        Assert.Equal(-1f, array[127]);
    }

    [Fact]
    public void Q2_0_ReadsFourTwoBitValuesPerByte()
    {
        // qs[0]=0xE4: bits 00,01,10,11 -> multipliers -1, 0, +1, +2.
        var block = new byte[18];
        block[0] = HalfOneLo; block[1] = HalfOneHi;
        block[2] = 0xE4;
        var array = ReadBlock(QuantDType.Q2_0, block, 64);

        Assert.Equal(-1f, array[0]);
        Assert.Equal(0f, array[1]);
        Assert.Equal(1f, array[2]);
        Assert.Equal(2f, array[3]);
        Assert.Equal(-1f, array[63]);
    }

    [Fact]
    public void TQ1_0_DecodesBase3StagesAndByteWrappedDigits()
    {
        var minus = new byte[54];
        minus[52] = HalfOneLo; minus[53] = HalfOneHi;
        var minusValues = ReadBlock(QuantDType.TQ1_0, minus, 256);
        Assert.All(minusValues, v => Assert.Equal(-1f, v));

        var plus = new byte[54];
        Array.Fill(plus, (byte)0xFF);
        plus[52] = HalfOneLo; plus[53] = HalfOneHi;
        var plusValues = ReadBlock(QuantDType.TQ1_0, plus, 256);
        Assert.All(plusValues, v => Assert.Equal(1f, v));
    }

    [Fact]
    public void TQ2_0_DecodesPlanesWithScaleAtTheEnd()
    {
        // qs[0..63]=0xAA has every 2-bit field == 2 -> +d.
        var plus = new byte[66];
        for (int i = 0; i < 64; i++) plus[i] = 0xAA;
        plus[64] = HalfOneLo; plus[65] = HalfOneHi;
        var plusValues = ReadBlock(QuantDType.TQ2_0, plus, 256);
        Assert.All(plusValues, v => Assert.Equal(1f, v));

        // 0xFF maps q=3 to +2*d; zero maps q=0 to -d.
        var doublePlus = new byte[66];
        Array.Fill(doublePlus, (byte)0xFF, 0, 64);
        doublePlus[64] = HalfOneLo; doublePlus[65] = HalfOneHi;
        Assert.All(ReadBlock(QuantDType.TQ2_0, doublePlus, 256), v => Assert.Equal(2f, v));

        var minus = new byte[66];
        minus[64] = HalfOneLo; minus[65] = HalfOneHi;
        Assert.All(ReadBlock(QuantDType.TQ2_0, minus, 256), v => Assert.Equal(-1f, v));
    }

    [Fact]
    public void PTQ1_0_DecodesGroup128TernaryBlock()
    {
        var minus = new byte[28];
        minus[26] = HalfOneLo; minus[27] = HalfOneHi;
        Assert.All(ReadBlock(QuantDType.PTQ1_0, minus, 128), v => Assert.Equal(-1f, v));

        var plus = new byte[28];
        Array.Fill(plus, (byte)0xFF);
        plus[26] = HalfOneLo; plus[27] = HalfOneHi;
        Assert.All(ReadBlock(QuantDType.PTQ1_0, plus, 128), v => Assert.Equal(1f, v));
    }

    [Fact]
    public void IQ1S_And_IQ1M_UseTheGridCodebookAndDelta()
    {
        // d=1, grid index 0 = all -1, delta +0.125 -> -0.875.
        var iq1s = new byte[50];
        iq1s[0] = HalfOneLo; iq1s[1] = HalfOneHi;
        Assert.All(ReadBlock(QuantDType.IQ1_S, iq1s, 256), v => Assert.Equal(-0.875f, v, 6));

        // IQ1_M scale bits are assembled from the top nibbles of sc[0..3].
        // 0,0,0xC000,0x3000 assemble half 0x3C00 = 1.0.
        var iq1m = new byte[56];
        iq1m[52] = 0x00; iq1m[53] = 0xC0; // sc[2] = 0xC000
        iq1m[54] = 0x00; iq1m[55] = 0x30; // sc[3] = 0x3000
        Assert.All(ReadBlock(QuantDType.IQ1_M, iq1m, 256), v => Assert.Equal(-0.875f, v, 6));
    }

    [Theory]
    [InlineData(QuantDType.Q1_0)]
    [InlineData(QuantDType.Q2_0)]
    [InlineData(QuantDType.IQ1_S)]
    [InlineData(QuantDType.IQ1_M)]
    [InlineData(QuantDType.TQ1_0)]
    [InlineData(QuantDType.TQ2_0)]
    [InlineData(QuantDType.PTQ1_0)]
    public unsafe void VecDot_AllTiersMatchDecodedFloatDot(QuantDType dtype)
    {
        int qk = QuantizationOps.GetBlockSize(dtype);
        int blockBytes = (int)QuantizationOps.GetRawTensorByteCount([qk, 1], dtype);
        const int nBlocks = 4;
        int features = qk * nBlocks;
        var rng = new Random(1234);
        var raw = new byte[blockBytes * nBlocks];
        rng.NextBytes(raw);
        var input = new float[features];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2 - 1);

        var scalarOps = QuantizationFactory.Create(HardwareTier.Scalar);
        float[] decoded = new float[features];
        using (var ms = new MemoryStream(raw, writable: false))
        using (var reader = new BinaryReader(ms))
            scalarOps.ReadFor(dtype, reader, decoded, features);

        double expected = 0;
        for (int i = 0; i < features; i++) expected += input[i] * decoded[i];
        double tolerance = 1e-4 * Math.Max(1, Math.Abs(expected));

        var tiers = new List<HardwareTier> { HardwareTier.Scalar };
        if (Avx2.IsSupported) tiers.Add(HardwareTier.AVX2);
        if (Fma.IsSupported) tiers.Add(HardwareTier.FMA);
        fixed (float* pInput = input)
        fixed (byte* pRaw = raw)
        {
            foreach (var tier in tiers)
            {
                var ops = QuantizationFactory.Create(tier);
                float actual = ops.VecDotOpFor(dtype)(pInput, pRaw, 0, features);
                Assert.InRange(Math.Abs(actual - expected), 0, tolerance);
            }
        }
    }

    private static float[] ReadBlock(QuantDType dtype, byte[] block, int n)
    {
        var ops = QuantizationFactory.Create(HardwareTier.Scalar);
        var result = new float[n];
        using var ms = new MemoryStream(block, writable: false);
        using var reader = new BinaryReader(ms);
        ops.ReadFor(dtype, reader, result, n);
        return result;
    }
}
