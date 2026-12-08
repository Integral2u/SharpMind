namespace SharpMind.Model.Audio;

/// <summary>
/// Tunables for <see cref="SileroVad"/>. Defaults follow the upstream Silero
/// <c>get_speech_timestamps</c> values.
/// </summary>
public sealed record VadOptions
{
    /// <summary>Speech probability above which a frame opens a speech run.</summary>
    public float Threshold { get; init; } = 0.5f;

    /// <summary>Runs shorter than this are noise and are dropped.</summary>
    public int MinSpeechMs { get; init; } = 250;

    /// <summary>Consecutive silence needed to close a speech run.</summary>
    public int MinSilenceMs { get; init; } = 100;

    /// <summary>Padding added to each side of a detected run.</summary>
    public int SpeechPadMs { get; init; } = 30;
}

/// <summary>A speech run in seconds from the start of the stream.</summary>
public readonly record struct VadSegment(double StartSeconds, double EndSeconds)
{
    public double Duration => EndSeconds - StartSeconds;
}
