using SharpMind.Core;
using SharpMind.Core.Quantization;
using System.IO;

namespace SharpMind.Tests.Quantization;

/// <summary>
/// Round-trip validation for the practical I-quant encoders in
/// <see cref="TensorQuantizer"/>: IQ4_NL, IQ4_XS, IQ3_XXS and IQ3_S. Each test
/// quantizes deterministic floats and reads them back with the existing
/// SharpMind decoders, checking the emitted block sizes and recovered weight
/// accuracy.
/// </summary>
public class IqEncoderTests
{
    public static IEnumerable<object[]> QuantLevels()
    {
        yield return [QuantDType.IQ4_NL];
        yield return [QuantDType.IQ4_XS];
        yield return [QuantDType.IQ3_XXS];
        yield return [QuantDType.IQ3_S];
    }

    private static int BlockSizeFor(QuantDType dtype) => dtype switch
    {
        QuantDType.IQ4_NL => 32,
        QuantDType.IQ4_XS => 256,
        QuantDType.IQ3_XXS => 256,
        QuantDType.IQ3_S => 256,
        _ => throw new ArgumentOutOfRangeException(nameof(dtype)),
    };

    private static int BlockBytesFor(QuantDType dtype) => dtype switch
    {
        QuantDType.IQ4_NL => 18,
        QuantDType.IQ4_XS => 136,
        QuantDType.IQ3_XXS => 98,
        QuantDType.IQ3_S => 110,
        _ => throw new ArgumentOutOfRangeException(nameof(dtype)),
    };

    private static float MaxRelError(QuantDType dtype) => dtype switch
    {
        QuantDType.IQ4_NL => 0.090f,
        QuantDType.IQ4_XS => 0.090f,
        QuantDType.IQ3_S => 0.160f,
        QuantDType.IQ3_XXS => 0.220f,
        _ => throw new ArgumentOutOfRangeException(nameof(dtype)),
    };

    [Theory]
    [MemberData(nameof(QuantLevels))]
    public void RoundTrip_WeightFidelityWithinTolerance(QuantDType dtype)
    {
        int blockSize = BlockSizeFor(dtype);
        const int nBlocks = 4;
        const int nCols = 3;
        int inF = nBlocks * blockSize;
        int blockBytes = BlockBytesFor(dtype);

        var rng = new Random(1234);
        var weights = new float[nCols * inF];
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)rng.NextDouble() * 2f - 1f;

        var raw = TensorQuantizer.Quantize(weights, [nCols * nBlocks, blockSize], dtype);
        Assert.Equal(nCols * nBlocks * blockBytes, raw.Length);

        for (int c = 0; c < nCols; c++)
        {
            int sliceBytes = blockBytes * nBlocks;
            var slice = new byte[sliceBytes];
            Array.Copy(raw, c * sliceBytes, slice, 0, sliceBytes);
            using var ms = new MemoryStream(slice);
            using var reader = new BinaryReader(ms);
            var roundTripped = new float[inF];
            var qOps = QuantizationFactory.Create(HardwareTier.Scalar);
            qOps.ReadFor(dtype, reader, roundTripped, inF);

            double errSq = 0, sigSq = 0;
            for (int i = 0; i < inF; i++)
            {
                float e = weights[c * inF + i] - roundTripped[i];
                errSq += e * e;
                float s = weights[c * inF + i];
                sigSq += s * s;
            }
            double rel = Math.Sqrt(errSq / Math.Max(1e-30, sigSq));
            Assert.True(rel < MaxRelError(dtype),
                $"{dtype} col {c}: relative weight RMS error {rel:P3} exceeds tolerance");
        }
    }

    [Theory]
    [MemberData(nameof(QuantLevels))]
    public void RoundTrip_ExtremeAndStructuredValues(QuantDType dtype)
    {
        int blockSize = BlockSizeFor(dtype);
        int inF = blockSize * 2;
        var values = new float[inF];
        for (int i = 0; i < inF; i++)
        {
            values[i] = i switch
            {
                0 => 0f,
                1 => 1f,
                2 => -1f,
                3 => 0.001f,
                4 => -0.001f,
                _ => MathF.Sin(i * 0.37f) * ((i % 11 == 0) ? 4f : 1f),
            };
        }

        var raw = TensorQuantizer.Quantize(values, [inF], dtype);
        Assert.Equal(BlockBytesFor(dtype) * 2, raw.Length);

        using var ms = new MemoryStream(raw);
        using var reader = new BinaryReader(ms);
        var read = new float[inF];
        QuantizationFactory.Create(HardwareTier.Scalar).ReadFor(dtype, reader, read, inF);
        Assert.All(read, v => Assert.True(float.IsFinite(v), $"{dtype} produced a non-finite value"));
        Assert.True(read[1] > 0f && read[2] < 0f, $"{dtype} lost sign polarity on +/-1");
    }

    [Theory]
    [MemberData(nameof(QuantLevels))]
    public void ZeroBlock_EncodesToZeroLayout(QuantDType dtype)
    {
        int blockSize = BlockSizeFor(dtype);
        var values = new float[blockSize];
        var raw = TensorQuantizer.Quantize(values, [blockSize], dtype);
        Assert.Equal(BlockBytesFor(dtype), raw.Length);
        Assert.All(raw, b => Assert.Equal(0, b));

        using var ms = new MemoryStream(raw);
        using var reader = new BinaryReader(ms);
        var read = new float[blockSize];
        QuantizationFactory.Create(HardwareTier.Scalar).ReadFor(dtype, reader, read, blockSize);
        Assert.All(read, v => Assert.Equal(0f, v));
    }

    [Theory]
    [MemberData(nameof(QuantLevels))]
    public void Encode_RejectsPartialFinalBlock(QuantDType dtype)
    {
        int blockSize = BlockSizeFor(dtype);
        var values = new float[blockSize + blockSize / 2];
        Assert.Throws<InvalidOperationException>(() => TensorQuantizer.Quantize(values, [values.Length], dtype));
    }

    [Fact]
    public void IsSupportedTarget_IncludesPracticalIqEncoders()
    {
        foreach (var dtype in new[] { QuantDType.IQ4_NL, QuantDType.IQ4_XS, QuantDType.IQ3_XXS, QuantDType.IQ3_S })
            Assert.True(TensorQuantizer.IsSupportedTarget(dtype), $"{dtype} should be an encoder target");
    }
}
