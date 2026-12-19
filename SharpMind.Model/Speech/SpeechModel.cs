using SharpMind.Model.Asr;
using SharpMind.Model.Audio;

namespace SharpMind.Model.Speech;

/// <summary>
/// One entry point for the native speech runtimes. It sniffs the GGUF metadata,
/// builds the right runtime (conformer ASR, audio-LLM ASR or TTS) and exposes
/// capabilities, transcription results and streaming behind one type. Model
/// loading itself stays in <see cref="SpeechModelLoader"/>.
/// <para>
/// The existing <c>string</c> APIs on the runtimes are untouched; the result
/// methods here add words, segments and a no-speech signal.
/// </para>
/// </summary>
public sealed class SpeechModel : IDisposable
{
    private readonly IAsrRuntime? _asr;
    private readonly ITtsRuntime? _tts;
    private readonly IDisposable? _model;
    private readonly IDisposable? _weights;
    private bool _disposed;

    internal SpeechModel(
        SpeechCapabilities capabilities,
        IAsrRuntime? asr,
        ITtsRuntime? tts,
        IDisposable? model,
        IDisposable? weights)
    {
        Capabilities = capabilities;
        _asr = asr;
        _tts = tts;
        _model = model;
        _weights = weights;
    }

    /// <summary>Reads metadata only; no weights are loaded.</summary>
    public static SpeechCapabilities Inspect(string modelPath, string? projectorPath = null) =>
        SpeechModelLoader.Inspect(modelPath, projectorPath);

    /// <summary>Opens the model and loads the weights for the runtime it needs.</summary>
    public static SpeechModel Open(
        string modelPath, string? projectorPath = null, SpeechOpenOptions? options = null)
    {
        SpeechDescriptor descriptor = SpeechModelLoader.Describe(modelPath, projectorPath);
        return SpeechModelLoader.Open(descriptor, options ?? new SpeechOpenOptions());
    }

    public SpeechCapabilities Capabilities { get; }

    /// <summary>Sample rate of transcription input or synthesized output.</summary>
    public int SampleRate => Capabilities.SampleRate;

    /// <summary>The speech-to-text runtime. Throws when this is a TTS model.</summary>
    public IAsrRuntime Asr => _asr ?? throw new InvalidOperationException(
        $"this is a {Capabilities.Kind} model; speech-to-text is not available");

    /// <summary>The text-to-speech runtime. Throws when this is a recognizer.</summary>
    public ITtsRuntime Tts => _tts ?? throw new InvalidOperationException(
        $"this is a {Capabilities.Kind} model; text-to-speech is not available");

    /// <summary>Transcribes 16 kHz mono samples with structure in the result.</summary>
    public TranscriptionResult Transcribe(ReadOnlySpan<float> samples, AsrOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Asr.Transcribe(samples, options ?? new AsrOptions());
    }

    /// <summary>Transcribes a WAV file with structure in the result.</summary>
    public TranscriptionResult TranscribeWav(string path, AsrOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Asr.TranscribeWav(path, options ?? new AsrOptions());
    }

    /// <summary>Transcribes WAV bytes with structure in the result.</summary>
    public TranscriptionResult TranscribeWav(ReadOnlySpan<byte> wav, AsrOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Asr.TranscribeWav(wav, options ?? new AsrOptions());
    }

    /// <summary>Starts a cache-aware streaming session; requires a streaming checkpoint.</summary>
    public AsrStreamingSession StartStreaming(string? language = null, int groupChunks = 1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_asr is not ConformerAsrRuntime conformer || !Capabilities.Streaming)
            throw new NotSupportedException(
                "this model is not a cache-aware conformer; use Transcribe instead of streaming");
        return conformer.StartStreaming(language ?? "English", groupChunks);
    }

    /// <summary>Synthesizes speech; throws when this is a recognizer.</summary>
    public float[] Synthesize(string text, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Tts.Synthesize(text, cancellationToken);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        // The runtime borrows the transformer, so it goes first and the loaded
        // backbone/weights go last.
        _tts?.Dispose();
        _asr?.Dispose();
        _model?.Dispose();
        _weights?.Dispose();
    }
}
