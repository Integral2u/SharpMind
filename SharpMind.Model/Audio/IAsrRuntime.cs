namespace SharpMind.Model.Audio;

/// <summary>
/// Common surface of the native speech-to-text runtimes so a host can hold
/// either LFM3-Audio or a future ASR backend behind one field and keep the same
/// transcript contract.
/// </summary>
public interface IAsrRuntime : IDisposable
{
    /// <summary>Sample rate expected by <see cref="Transcribe"/>.</summary>
    int SampleRate { get; }

    /// <summary>Transcribes 16 kHz mono samples.</summary>
    string Transcribe(
        ReadOnlySpan<float> samples,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default);

    /// <summary>Transcribes a WAV file; audio is resampled to <see cref="SampleRate"/>.</summary>
    string TranscribeWav(
        string path,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default);

    /// <summary>Transcribes WAV bytes; audio is resampled to <see cref="SampleRate"/>.</summary>
    string TranscribeWav(
        ReadOnlySpan<byte> wav,
        string language = "English",
        int maxNewTokens = 256,
        CancellationToken cancellationToken = default);
}
