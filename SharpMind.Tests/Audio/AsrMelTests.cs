using SharpMind.Model.Asr;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class AsrMelTests
{
    private static AsrMelOptions ToneOptions => new()
    {
        NumMels = 1,
        NFft = 8,
        HopLength = 4,
        WinLength = 8,
        Preemphasis = 0f,
    };

    [Fact]
    public void FrameCount_IsSampleCountOverHop()
    {
        var options = new AsrMelOptions { HopLength = 160 };

        Assert.Equal(0, options.FrameCount(159));
        Assert.Equal(1, options.FrameCount(160));
        Assert.Equal(100, options.FrameCount(16_000));
    }

    [Fact]
    public void Silence_SitsOnTheLogFloor()
    {
        var filterbank = new float[5];
        filterbank[0] = 1f;

        float[] mel = AsrMel.Compute(new float[64], ToneOptions, filterbank);

        Assert.Equal(16, mel.Length);   // 64 samples / hop 4
        float floor = MathF.Log(5.9604644775390625e-08f);   // 2^-24
        Assert.All(mel, value => Assert.Equal(floor, value, 5));
    }

    [Fact]
    public void Tone_MatchesAHandComputedDftBin()
    {
        var filterbank = new float[5];
        filterbank[3] = 1f;   // keep FFT bin 3 only

        // Frame 1 is the centred window over pcm[0..8): a full period of bin 3.
        var pcm = new float[8];
        for (int n = 0; n < pcm.Length; n++)
            pcm[n] = MathF.Cos(2f * MathF.PI * 3f * n / 8f);

        float[] mel = AsrMel.Compute(pcm, ToneOptions, filterbank);
        Assert.Equal(2, mel.Length);   // 8 samples / hop 4

        // Independent reference: Hann-window the frame, then one DTFT bin.
        static double Hann(int n) => 0.5 - 0.5 * Math.Cos(2 * Math.PI * n / 7.0);
        double real = 0, imaginary = 0;
        for (int n = 0; n < 8; n++)
        {
            double windowed = Hann(n) * pcm[n];
            real += windowed * Math.Cos(2 * Math.PI * 3 * n / 8.0);
            imaginary -= windowed * Math.Sin(2 * Math.PI * 3 * n / 8.0);
        }

        float expected = (float)Math.Log(real * real + imaginary * imaginary + 5.9604644775390625e-08);
        Assert.Equal(expected, mel[1], 5);
    }

    [Fact]
    public void Preemphasis_SuppressesTheSteadyStateOfAConstantSignal()
    {
        var filterbank = new float[5];
        filterbank[0] = 1f;
        var pcm = new float[64];
        Array.Fill(pcm, 0.5f);

        var noEmphasis = ToneOptions with { Preemphasis = 0f };
        var withEmphasis = ToneOptions with { Preemphasis = 0.97f };

        float[] flat = AsrMel.Compute(pcm, noEmphasis, filterbank);
        float[] emphasised = AsrMel.Compute(pcm, withEmphasis, filterbank);

        // Steady-state frames of a DC signal collapse to 0.03 * 0.5 after
        // x[n] - 0.97 * x[n-1], so their log energy is strictly lower.
        Assert.True(emphasised[^1] < flat[^1]);
    }

    [Fact]
    public void Filterbank_TooSmall_FailsLoudly()
    {
        var filterbank = new float[4];   // needs 1 * 5

        Assert.Throws<InvalidDataException>(() =>
            AsrMel.Compute(new float[64], ToneOptions, filterbank));
    }

    [Fact]
    public void PerFeatureNormalization_ProducesZeroMeanUnitDeviation()
    {
        var options = new AsrMelOptions
        {
            NumMels = 2,
            NFft = 8,
            HopLength = 4,
            WinLength = 8,
            Preemphasis = 0f,
            NormalizePerFeature = true,
        };
        var filterbank = new float[2 * 5];
        filterbank[0] = 1f;   // select FFT bin 0
        filterbank[5] = 1f;   // select FFT bin 1

        var pcm = new float[160];
        for (int i = 0; i < pcm.Length; i++)
            pcm[i] = 0.5f * MathF.Sin(2f * MathF.PI * 3f * i / 8f) + 0.01f * i;

        float[] mel = AsrMel.Compute(pcm, options, filterbank);
        int frames = mel.Length / 2;
        Assert.True(frames > 2);

        for (int m = 0; m < 2; m++)
        {
            double sum = 0;
            for (int t = 0; t < frames; t++) sum += mel[t * 2 + m];
            double mean = sum / frames;
            Assert.Equal(0.0, mean, 3);

            double squares = 0;
            for (int t = 0; t < frames; t++)
            {
                double delta = mel[t * 2 + m] - mean;
                squares += delta * delta;
            }
            Assert.InRange(Math.Sqrt(squares / (frames - 1)), 0.99, 1.0);
        }
    }

    [Fact]
    public void EmptyAudio_ProducesNoFrames()
    {
        Assert.Empty(AsrMel.Compute([], ToneOptions, new float[5]));
        Assert.Empty(AsrMel.Compute(new float[3], ToneOptions, new float[5]));
    }
}
