namespace SharpMind.Model.Speech;

/// <summary>Optional knobs for <see cref="SpeechModel.Open"/>.</summary>
public sealed record SpeechOpenOptions
{
    /// <summary>
    /// Keep quantized speech weights in their block form instead of expanding
    /// them to floats. Roughly halves resident memory and load time; the
    /// runtimes read the raw blocks directly.
    /// </summary>
    public bool QuantizedResident { get; init; } = true;

    /// <summary>Threads the full load may fan out over; 1 keeps the file order.</summary>
    public int MaxParallelLoadDegree { get; init; } = 1;
}
