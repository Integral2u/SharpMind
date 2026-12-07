using SharpMind.Model.Audio;

namespace SharpMind.Model.Asr;

/// <summary>
/// Frontend geometry for the Nemotron mel extractor. Defaults are the values the
/// checkpoint ships (16 kHz, 25 ms / 10 ms, n_fft 512, 128 mels).
/// </summary>
public sealed record AsrMelOptions
{
    public int NumMels { get; init; } = 128;
    public int NFft { get; init; } = 512;
    public int HopLength { get; init; } = 160;
    public int WinLength { get; init; } = 400;
    public float Preemphasis { get; init; } = 0.97f;

    /// <summary>NeMo per-feature normalize: zero-mean/unit-variance per mel bin.</summary>
    public bool NormalizePerFeature { get; init; }

    /// <summary>
    /// NeMo's <c>waveforms_lens / hop_length</c> frame count. The centred trailing
    /// frame is dropped (the checkpoint sets <c>mask_invalid_frames</c>), which is
    /// why this is a plain division rather than <c>+ 1</c>.
    /// </summary>
    public int FrameCount(int sampleCount) => sampleCount / HopLength;
}

/// <summary>
/// The model's own mel frontend: 16 kHz, symmetric Hann window centred in an
/// n_fft buffer, constant (zero) padding, the checkpoint's filterbank, power
/// spectrum, and NeMo's unnormalised <c>log(x + 2^-24)</c>. Dither is a
/// training-only step and is skipped.
/// </summary>
public static class AsrMel
{
    private const float LogEps = 5.9604644775390625e-08f;   // 2^-24

    public static float[] Compute(ReadOnlySpan<float> pcm, AsrMelOptions? options, float[] filterbank)
    {
        ArgumentNullException.ThrowIfNull(filterbank);
        options ??= new AsrMelOptions();

        int nFrames = options.FrameCount(pcm.Length);
        if (nFrames <= 0) return [];

        int nFft = options.NFft;
        int nFreq = nFft / 2 + 1;
        int pad = nFft / 2;
        if (options.WinLength > nFft)
            throw new ArgumentException($"win_length {options.WinLength} exceeds n_fft {nFft}.", nameof(options));
        if (filterbank.Length < (long)options.NumMels * nFreq)
            throw new InvalidDataException(
                $"preprocessor.fb holds {filterbank.Length} floats, need {options.NumMels * nFreq}.");

        // Symmetric Hann of win_length, centred inside the n_fft frame.
        var window = new float[nFft];
        int winLeft = (nFft - options.WinLength) / 2;
        for (int i = 0; i < options.WinLength; i++)
            window[winLeft + i] = 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / (options.WinLength - 1));

        // Pre-emphasis into a constant-padded buffer.
        var padded = new float[pcm.Length + 2 * pad];
        padded[pad] = pcm[0];
        for (int i = 1; i < pcm.Length; i++)
            padded[pad + i] = pcm[i] - options.Preemphasis * pcm[i - 1];

        var output = new float[nFrames * options.NumMels];
        var frame = new float[nFft];
        var power = new float[nFreq];
        for (int t = 0; t < nFrames; t++)
        {
            int start = t * options.HopLength;
            for (int n = 0; n < nFft; n++)
                frame[n] = padded[start + n] * window[n];

            Fft.PowerSpectrum(frame, power);

            for (int m = 0; m < options.NumMels; m++)
            {
                long row = (long)m * nFreq;
                double sum = 0;
                for (int f = 0; f < nFreq; f++)
                    sum += (double)filterbank[row + f] * power[f];
                output[t * options.NumMels + m] = (float)Math.Log(sum + LogEps);
            }
        }

        if (options.NormalizePerFeature && nFrames > 1)
            NormalizePerFeature(output, nFrames, options.NumMels);

        return output;
    }

    /// <summary>
    /// NeMo's normalize_batch: per mel bin, subtract the time mean and divide by
    /// (std + 1e-5), with Bessel's correction over frames.
    /// </summary>
    private static void NormalizePerFeature(float[] mel, int frames, int mels)
    {
        for (int m = 0; m < mels; m++)
        {
            double sum = 0;
            for (int t = 0; t < frames; t++) sum += mel[t * mels + m];
            double mean = sum / frames;

            double squares = 0;
            for (int t = 0; t < frames; t++)
            {
                double delta = mel[t * mels + m] - mean;
                squares += delta * delta;
            }

            double deviation = Math.Sqrt(squares / (frames - 1));
            float inverse = (float)(1.0 / (deviation + 1e-5));
            for (int t = 0; t < frames; t++)
                mel[t * mels + m] = (float)((mel[t * mels + m] - mean) * inverse);
        }
    }
}
