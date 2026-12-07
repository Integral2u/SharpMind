using SharpMind.Core.Quantization;
using SharpMind.Model.Asr;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class NemotronWeightTests
{
    [Fact]
    public void FloatWeight_MultiplyMatchesTheDefinition()
    {
        // [out=2, in=4]
        float[] values = [1, 2, 3, 4, -1, 0.5f, 0, 2];
        var weight = NemotronWeight.FromValues(values, inDim: 4, outDim: 2);
        float[] x = [1, 0, -1, 2, 0.5f, 1, 1, -1];
        float[] bias = [0.25f, -0.25f];
        var y = new float[2 * 2];

        weight.Multiply(x, 0, rows: 2, bias, y);

        Assert.Equal(6.25f, y[0], 4);
        Assert.Equal(2.75f, y[1], 4);
        Assert.Equal(1.75f, y[2], 4);
        Assert.Equal(-2.25f, y[3], 4);
    }

    [Fact]
    public void Q8Weight_AgreesWithTheDequantizedFloatPath()
    {
        if (!NemotronWeight.SupportsQ8) return;   // no block kernel on this host

        const int inDim = 64, outDim = 32, rows = 2;
        var random = new Random(1234);
        var values = new float[outDim * inDim];
        for (int i = 0; i < values.Length; i++) values[i] = random.Next(3) - 1;

        // Q8_0 stores {-1, 0, 1} exactly up to the fp16 block scale.
        byte[] blocks = TensorQuantizer.Quantize(values, [inDim, outDim], QuantDType.Q8_0);
        NemotronWeight quantized = NemotronWeight.FromQ8Blocks(blocks, inDim, outDim);
        NemotronWeight exact = NemotronWeight.FromValues(values, inDim, outDim);

        var x = new float[rows * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = random.Next(3) - 1;
        var bias = new float[outDim];
        for (int i = 0; i < bias.Length; i++) bias[i] = (i % 2 == 0 ? 0.5f : -0.5f);

        var q8 = new float[rows * outDim];
        var reference = new float[rows * outDim];
        quantized.Multiply(x, 0, rows, bias, q8);
        exact.Multiply(x, 0, rows, bias, reference);

        Assert.True(quantized.IsQuantized);
        for (int i = 0; i < q8.Length; i++)
            Assert.Equal(reference[i], q8[i], 2);
    }

    [Fact]
    public void Multiply_HonoursTheRowOffset()
    {
        var weight = NemotronWeight.FromValues([1, 1, 1, 2], inDim: 2, outDim: 2);
        float[] x = [99, 99, 1, 2, 3, 4];
        var y = new float[2];

        weight.Multiply(x, xOffset: 2, rows: 1, bias: null, y);

        Assert.Equal(3f, y[0], 4);
        Assert.Equal(5f, y[1], 4);
    }

    [Fact]
    public void FromValues_RejectsAMismatchedBuffer()
    {
        Assert.Throws<ArgumentException>(() => NemotronWeight.FromValues(new float[7], 4, 2));
    }

    [Fact]
    public void FromQ8Blocks_RejectsMismatchedSizes()
    {
        Assert.Throws<ArgumentException>(() => NemotronWeight.FromQ8Blocks(new byte[34], 32, 2));
        Assert.Throws<ArgumentException>(() => NemotronWeight.FromQ8Blocks(new byte[34], 48, 1));
    }
}
