using SharpMind.Model.Audio;

namespace SharpMind.Model.Speech;

/// <summary>
/// Options for the <see cref="TranscriptionResult"/>-returning transcription
/// methods. The existing <c>string</c> methods keep their own parameters and are
/// unaffected.
/// </summary>
public sealed record AsrOptions
{
    /// <summary>
    /// Language phrase: a locale the checkpoint lists (for example <c>en-US</c>)
    /// or <c>auto</c> when the model can detect it. <c>English</c> maps to
    /// <c>en-US</c> for conformer checkpoints.
    /// </summary>
    public string Language { get; init; } = "English";

    /// <summary>
    /// Optional bias text (names, jargon). Models without context support ignore
    /// it; check <see cref="SpeechCapabilities.ContextBiasing"/> first.
    /// </summary>
    public string? Context { get; init; }

    /// <summary>
    /// Run the voice-activity pass: trim silence, split long audio at pauses and
    /// report "no speech" instead of hallucinating on silence.
    /// </summary>
    public bool Vad { get; init; } = true;

    /// <summary>Threshold and timing knobs for the VAD pass.</summary>
    public VadOptions VadOptions { get; init; } = new();

    /// <summary>Fill <see cref="TranscriptionResult.Words"/> when the runtime can.</summary>
    public bool WordTimestamps { get; init; } = true;

    /// <summary>Upper bound on generated tokens for the whole clip.</summary>
    public int MaxNewTokens { get; init; } = 256;
}
