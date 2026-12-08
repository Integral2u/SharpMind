namespace SharpMind.Model.Speech;

/// <summary>
/// What a speech model supports, resolved from its GGUF metadata without loading
/// the tensor weights. <see cref="SpeechModel.Inspect"/> returns one of these so a
/// host can route or grey out UI before paying for a load.
/// </summary>
public sealed record SpeechCapabilities
{
    public required SpeechModelKind Kind { get; init; }

    /// <summary>Sample rate of <see cref="SpeechModel.Transcribe"/> input or TTS output.</summary>
    public required int SampleRate { get; init; }

    /// <summary>Languages the model advertises; empty when the checkpoint does not list them.</summary>
    public IReadOnlyList<string> Languages { get; init; } = [];

    /// <summary>True when <see cref="SpeechModel.StartStreaming"/> can run this model.</summary>
    public bool Streaming { get; init; }

    /// <summary>True when transcription results carry per-word spans.</summary>
    public bool WordTimestamps { get; init; }

    /// <summary>True when the model picks the language itself (an <c>auto</c> prompt).</summary>
    public bool LanguageDetection { get; init; }

    /// <summary>True when a context/bias string can steer recognition.</summary>
    public bool ContextBiasing { get; init; }

    /// <summary>Voices a TTS model exposes; empty for recognizers.</summary>
    public IReadOnlyList<string> Voices { get; init; } = [];

    /// <summary>Backbone GGUF the capabilities were read from.</summary>
    public required string ModelPath { get; init; }

    /// <summary>Projector GGUF, when the model needs one.</summary>
    public string? ProjectorPath { get; init; }
}
