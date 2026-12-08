using SharpMind.Model.Speech;

namespace SharpMind.Model.Audio;

/// <summary>
/// Common surface of the native speech-to-text runtimes so a host can hold
/// either LFM3-Audio or a future ASR backend behind one field and keep the same
/// transcript contract.
/// <para>
/// The <c>string</c> methods are the original API and stay unchanged. The
/// <see cref="TranscriptionResult"/> overloads take <see cref="AsrOptions"/>
/// (they cannot differ only by return type), default to a text-only result and
/// are overridden by runtimes that can fill words and segments.
/// </para>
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

    /// <summary>
    /// Transcribes 16 kHz mono samples and returns words/segments when the
    /// runtime supports them.
    /// </summary>
    TranscriptionResult Transcribe(ReadOnlySpan<float> samples, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return TranscriptionResult.FromText(
            Transcribe(samples, options.Language, options.MaxNewTokens), options.Language);
    }

    /// <summary>Transcribes a WAV file and returns words/segments when supported.</summary>
    TranscriptionResult TranscribeWav(string path, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return TranscriptionResult.FromText(
            TranscribeWav(path, options.Language, options.MaxNewTokens), options.Language);
    }

    /// <summary>Transcribes WAV bytes and returns words/segments when supported.</summary>
    TranscriptionResult TranscribeWav(ReadOnlySpan<byte> wav, AsrOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        return TranscriptionResult.FromText(
            TranscribeWav(wav, options.Language, options.MaxNewTokens), options.Language);
    }
}
