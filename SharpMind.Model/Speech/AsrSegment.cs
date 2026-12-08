namespace SharpMind.Model.Speech;

/// <summary>
/// A run of continuous speech in stream time. Windows and VAD splits produce
/// these; <see cref="TranscriptionResult.Words"/> covers the same audio more
/// finely when the model exposes word timings.
/// </summary>
public readonly record struct AsrSegment(string Text, double StartSeconds, double EndSeconds);
