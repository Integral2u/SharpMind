using SharpMind.Model.Audio;

namespace SharpMind.Model.Asr;

/// <summary>
/// Whisper-style log-mel frontend used by Qwen3-ASR: 16 kHz, 128 bins, n_fft
/// 400, hop 160, periodic Hann window, reflect padding, slaney mel filters,
/// per-utterance log clamp. Returns time-major [frames * mels].
/// </summary>
internal static class WhisperMel
{
    public const int SampleRate = 16_000;
    public const int NumMels = 128;
    public const int NFft = 400;
    public const int HopLength = 160;

    private const double FMin = 0.0;
    private const double FMax = 8_000.0;
    private const double LogClamp = 8.0;

    private static readonly float[] Window = BuildWindow();
    private static readonly float[] Filterbank = BuildFilterbank();

    /// <summary>Number of mel frames for a clip (Whisper drops the trailing STFT frame).</summary>
    public static int FrameCount(int sampleCount) => sampleCount / HopLength;

    public static float[] Compute(ReadOnlySpan<float> pcm)
    {
        int frames = FrameCount(pcm.Length);
        if (frames <= 0) return [];

        int pad = NFft / 2;
        float[] padded = ReflectPad(pcm, pad);
        var mel = new float[frames * NumMels];
        var fftFrame = new float[NFft];
        var power = new float[NFft / 2 + 1];

        for (int t = 0; t < frames; t++)
        {
            int start = t * HopLength;
            for (int n = 0; n < NFft; n++)
                fftFrame[n] = padded[start + n] * Window[n];

            Fft.PowerSpectrum(fftFrame, power);

            for (int m = 0; m < NumMels; m++)
            {
                long row = (long)m * power.Length;
                double sum = 0;
                for (int f = 0; f < power.Length; f++)
                    sum += Filterbank[row + f] * power[f];
                mel[t * NumMels + m] = (float)Math.Log10(Math.Max(sum, 1e-10));
            }
        }

        NormalizePerUtterance(mel, frames);
        return mel;
    }

    private static void NormalizePerUtterance(float[] mel, int frames)
    {
        float max = float.MinValue;
        for (int i = 0; i < mel.Length; i++)
            if (mel[i] > max) max = mel[i];

        float floor = max - (float)LogClamp;
        for (int i = 0; i < mel.Length; i++)
        {
            float value = MathF.Max(mel[i], floor);
            mel[i] = (value + 4f) / 4f;
        }
    }

    private static float[] ReflectPad(ReadOnlySpan<float> pcm, int pad)
    {
        int length = pcm.Length;
        if (length == 0) return new float[2 * pad];

        // numpy "reflect" needs the signal longer than the pad; short clips are
        // zero-extended first, which only affects the first/last few frames.
        if (length <= pad)
        {
            var extended = new float[pad + 1];
            pcm.CopyTo(extended);
            pcm = extended;
            length = extended.Length;
        }

        var padded = new float[length + 2 * pad];
        for (int i = 0; i < pad; i++)
            padded[i] = pcm[pad - i];
        pcm.CopyTo(padded.AsSpan(pad, length));
        for (int j = 0; j < pad; j++)
            padded[pad + length + j] = pcm[length - 2 - j];
        return padded;
    }

    private static float[] BuildWindow()
    {
        var window = new float[NFft];
        for (int i = 0; i < NFft; i++)
            window[i] = (float)(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / NFft));
        return window;
    }

    private static float[] BuildFilterbank()
    {
        int nFreq = NFft / 2 + 1;
        double[] melPoints = MelFrequencies(NumMels + 2, FMin, FMax);
        var filterbank = new float[NumMels * nFreq];

        for (int m = 0; m < NumMels; m++)
        {
            double lower = melPoints[m];
            double center = melPoints[m + 1];
            double upper = melPoints[m + 2];
            double enorm = 2.0 / (upper - lower);

            for (int f = 0; f < nFreq; f++)
            {
                double frequency = f * (SampleRate / 2.0) / (nFreq - 1);
                double lowerSlope = (frequency - lower) / (center - lower);
                double upperSlope = (upper - frequency) / (upper - center);
                double weight = Math.Max(0.0, Math.Min(lowerSlope, upperSlope)) * enorm;
                filterbank[m * nFreq + f] = (float)weight;
            }
        }
        return filterbank;
    }

    private static double[] MelFrequencies(int count, double fMin, double fMax)
    {
        double minMel = HzToMel(fMin);
        double maxMel = HzToMel(fMax);
        var frequencies = new double[count];
        for (int i = 0; i < count; i++)
            frequencies[i] = MelToHz(minMel + (maxMel - minMel) * i / (count - 1));
        return frequencies;
    }

    // Slaney's auditory toolbox scale (librosa norm="slaney", htk=False).
    private static double HzToMel(double frequency)
    {
        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = 15.0;
        double logStep = Math.Log(6.4) / 27.0;
        return frequency < minLogHz
            ? frequency / fSp
            : minLogMel + Math.Log(frequency / minLogHz) / logStep;
    }

    private static double MelToHz(double mel)
    {
        const double fSp = 200.0 / 3.0;
        const double minLogHz = 1000.0;
        const double minLogMel = 15.0;
        double logStep = Math.Log(6.4) / 27.0;
        return mel < minLogMel
            ? mel * fSp
            : minLogHz * Math.Exp(logStep * (mel - minLogMel));
    }
}
