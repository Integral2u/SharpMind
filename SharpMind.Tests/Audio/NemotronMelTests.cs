using SharpMind.Model.Asr;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class NemotronMelTests
{
    private static NemotronMelOptions ToneOptions => new()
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
        var options = new NemotronMelOptions { HopLength = 160 };

        Assert.Equal(0, options.FrameCount(159));
        Assert.Equal(1, options.FrameCount(160));
        Assert.Equal(100, options.FrameCount(16_000));
    }

    [Fact]
    public void Silence_SitsOnTheLogFloor()
    {
        var filterbank = new float[5];
        filterbank[0] = 1f;

        float[] mel = NemotronMel.Compute(new float[64], ToneOptions, filterbank);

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

        float[] mel = NemotronMel.Compute(pcm, ToneOptions, filterbank);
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

        float[] flat = NemotronMel.Compute(pcm, noEmphasis, filterbank);
        float[] emphasised = NemotronMel.Compute(pcm, withEmphasis, filterbank);

        // Steady-state frames of a DC signal collapse to 0.03 * 0.5 after
        // x[n] - 0.97 * x[n-1], so their log energy is strictly lower.
        Assert.True(emphasised[^1] < flat[^1]);
    }

    [Fact]
    public void Filterbank_TooSmall_FailsLoudly()
    {
        var filterbank = new float[4];   // needs 1 * 5

        Assert.Throws<InvalidDataException>(() =>
            NemotronMel.Compute(new float[64], ToneOptions, filterbank));
    }

    [Fact]
    public void EmptyAudio_ProducesNoFrames()
    {
        Assert.Empty(NemotronMel.Compute([], ToneOptions, new float[5]));
        Assert.Empty(NemotronMel.Compute(new float[3], ToneOptions, new float[5]));
    }
}
