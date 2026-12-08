using System.Text;
using SharpMind.Model.Asr;

namespace SharpMind.Model.Speech;

/// <summary>
/// Transcript plus the structure the <c>string</c>-only methods cannot carry:
/// word spans, coarse speech segments, the resolved language and whether any
/// speech was found at all.
/// </summary>
public sealed record TranscriptionResult
{
    /// <summary>Plain transcript, identical to what the <c>string</c> method returns.</summary>
    public required string Text { get; init; }

    /// <summary>Per-word spans in stream seconds; empty when the model has none.</summary>
    public IReadOnlyList<AsrWord> Words { get; init; } = [];

    /// <summary>Coarse speech runs derived from word gaps or the audio duration.</summary>
    public IReadOnlyList<AsrSegment> Segments { get; init; } = [];

    /// <summary>Language the runtime used or detected, when known.</summary>
    public string? Language { get; init; }

    /// <summary>False when the input held no speech (silence-only or empty audio).</summary>
    public bool IsSpeech { get; init; }

    /// <summary>An empty, speechless result.</summary>
    public static TranscriptionResult Empty { get; } = new() { Text = "", IsSpeech = false };

    /// <summary>A text-only result for runtimes without word timings.</summary>
    public static TranscriptionResult FromText(string text, string? language = null, double audioSeconds = 0)
    {
        text ??= "";
        double duration = audioSeconds > 0 ? audioSeconds : 0;
        IReadOnlyList<AsrSegment> segments = duration > 0 && text.Trim().Length > 0
            ? [new AsrSegment(text.Trim(), 0, duration)]
            : [];
        return new TranscriptionResult
        {
            Text = text,
            Segments = segments,
            Language = language,
            IsSpeech = !string.IsNullOrWhiteSpace(text),
        };
    }

    /// <summary>A result with word spans, split into segments at natural pauses.</summary>
    public static TranscriptionResult FromWords(
        string text, IReadOnlyList<AsrWord> words, string? language = null, double audioSeconds = 0)
    {
        if (words.Count == 0) return FromText(text, language, audioSeconds);

        const double PauseSeconds = 0.6;
        var segments = new List<AsrSegment>();
        var builder = new StringBuilder();
        double start = words[0].StartSeconds;
        double end = words[0].EndSeconds;

        void Flush()
        {
            if (builder.Length == 0) return;
            segments.Add(new AsrSegment(builder.ToString(), start, end));
            builder.Clear();
        }

        foreach (AsrWord word in words)
        {
            if (builder.Length > 0 && word.StartSeconds - end > PauseSeconds)
            {
                Flush();
                start = word.StartSeconds;
            }
            if (builder.Length > 0) builder.Append(' ');
            builder.Append(word.Text);
            end = word.EndSeconds;
        }
        Flush();

        return new TranscriptionResult
        {
            Text = text,
            Words = words,
            Segments = segments,
            Language = language,
            IsSpeech = words.Count > 0 || !string.IsNullOrWhiteSpace(text),
        };
    }
}
