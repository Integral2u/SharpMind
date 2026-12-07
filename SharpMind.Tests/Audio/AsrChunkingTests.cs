using SharpMind.Model.Asr;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class AsrChunkingTests
{
    [Fact]
    public void ShortAudio_IsOneWindow()
    {
        var ranges = ConformerAsrRuntime.PlanWindows(1_600, 16_000, 1_000);

        Assert.Equal([(0, 1_600)], ranges);
    }

    [Fact]
    public void EmptyAudio_HasNoWindows()
    {
        Assert.Empty(ConformerAsrRuntime.PlanWindows(0, 100, 10));
        Assert.Empty(ConformerAsrRuntime.PlanWindows(-5, 100, 10));
    }

    [Fact]
    public void LongAudio_OverlapsAndEndsExactlyAtTheTail()
    {
        var ranges = ConformerAsrRuntime.PlanWindows(250, window: 100, overlap: 10);

        Assert.Equal([(0, 100), (90, 100), (180, 70)], ranges);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(99)]
    [InlineData(100)]
    [InlineData(101)]
    [InlineData(250)]
    [InlineData(999)]
    public void Windows_CoverEverySampleWithoutGaps(int sampleCount)
    {
        const int window = 100, overlap = 10;
        var ranges = ConformerAsrRuntime.PlanWindows(sampleCount, window, overlap);

        Assert.NotEmpty(ranges);
        Assert.Equal(0, ranges[0].Start);
        foreach (var (start, length) in ranges)
        {
            Assert.InRange(length, 1, window);
            Assert.True(start >= 0 && start + length <= sampleCount);
        }

        Assert.Equal(sampleCount, ranges[^1].Start + ranges[^1].Length);
        for (int i = 1; i < ranges.Count; i++)
            Assert.Equal(ranges[i - 1].Start + window - overlap, ranges[i].Start);
    }

    [Fact]
    public void OverlapThatIsNotShorterThanTheWindow_Throws()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            ConformerAsrRuntime.PlanWindows(500, window: 100, overlap: 100));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            ConformerAsrRuntime.PlanWindows(500, window: 0, overlap: 0));
    }
}
