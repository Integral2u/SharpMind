using SharpMind.Model.Asr;
using SharpMind.Model.Audio;
using SharpMind.Model.Speech;

namespace SharpMind.Tests.Speech;

public sealed class TranscriptionResultTests
{
    [Fact]
    public void FromText_Empty_HasNoSpeech()
    {
        TranscriptionResult result = TranscriptionResult.FromText("", "en-US");

        Assert.False(result.IsSpeech);
        Assert.Empty(result.Segments);
        Assert.Empty(result.Words);
    }

    [Fact]
    public void FromText_WithDuration_SegmentsSpanTheAudio()
    {
        TranscriptionResult result = TranscriptionResult.FromText("hello world", "en-US", 2.5);

        AsrSegment segment = Assert.Single(result.Segments);
        Assert.Equal("hello world", segment.Text);
        Assert.Equal(0, segment.StartSeconds);
        Assert.Equal(2.5, segment.EndSeconds);
        Assert.True(result.IsSpeech);
    }

    [Fact]
    public void FromText_WithoutDuration_HasNoSegment()
    {
        TranscriptionResult result = TranscriptionResult.FromText("hello");

        Assert.True(result.IsSpeech);
        Assert.Empty(result.Segments);
    }

    [Fact]
    public void FromWords_SplitsAtPauses()
    {
        AsrWord[] words =
        [
            new("one", 0.0, 0.4),
            new("two", 0.5, 0.9),
            new("three", 2.0, 2.4),
        ];

        TranscriptionResult result = TranscriptionResult.FromWords("one two three", words, "en-US", 3);

        Assert.Equal(2, result.Segments.Count);
        Assert.Equal("one two", result.Segments[0].Text);
        Assert.Equal(0.0, result.Segments[0].StartSeconds);
        Assert.Equal(0.9, result.Segments[0].EndSeconds);
        Assert.Equal("three", result.Segments[1].Text);
        Assert.Equal(2.0, result.Segments[1].StartSeconds);
        Assert.True(result.IsSpeech);
    }

    [Fact]
    public void FromWords_Empty_FallsBackToText()
    {
        TranscriptionResult result = TranscriptionResult.FromWords("hello", [], "en-US", 1.5);

        Assert.Single(result.Segments);
        Assert.Empty(result.Words);
    }

    [Fact]
    public void AsrOptions_Defaults_EnableVadAndWords()
    {
        var options = new AsrOptions();

        Assert.Equal("English", options.Language);
        Assert.True(options.Vad);
        Assert.True(options.WordTimestamps);
        Assert.Equal(256, options.MaxNewTokens);
        Assert.Null(options.Context);
    }
}

public sealed class AsrRuntimeOverloadTests
{
    [Fact]
    public void DefaultResultOverload_WrapsStringTranscript()
    {
        using IAsrRuntime runtime = new FakeAsrRuntime();
        var samples = new float[16_000];

        TranscriptionResult result = runtime.Transcribe(samples, new AsrOptions { Language = "en-US" });

        Assert.Equal("fake transcript", result.Text);
        Assert.Equal("en-US", result.Language);
        Assert.True(result.IsSpeech);
    }

    [Fact]
    public void DefaultWavOverloads_UseTheStringMethods()
    {
        using IAsrRuntime runtime = new FakeAsrRuntime();
        var options = new AsrOptions { Language = "en-US" };

        Assert.Equal("fake transcript", runtime.TranscribeWav("clip.wav", options).Text);
        Assert.Equal("fake transcript", runtime.TranscribeWav(new byte[] { 1, 2 }, options).Text);
    }

    [Fact]
    public void ExistingStringOverload_StillResolvesWithoutOptions()
    {
        using IAsrRuntime runtime = new FakeAsrRuntime();

        // This is the overload shape every current caller uses.
        string text = runtime.Transcribe(new float[16_000]);

        Assert.Equal("fake transcript", text);
    }

    private sealed class FakeAsrRuntime : IAsrRuntime
    {
        public int SampleRate => 16_000;

        public string Transcribe(
            ReadOnlySpan<float> samples,
            string language = "English",
            int maxNewTokens = 256,
            CancellationToken cancellationToken = default) => "fake transcript";

        public string TranscribeWav(
            string path,
            string language = "English",
            int maxNewTokens = 256,
            CancellationToken cancellationToken = default) => "fake transcript";

        public string TranscribeWav(
            ReadOnlySpan<byte> wav,
            string language = "English",
            int maxNewTokens = 256,
            CancellationToken cancellationToken = default) => "fake transcript";

        public void Dispose()
        {
        }
    }
}
