using SharpMind.Model.Asr;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class NemotronStreamingTests
{
    [Theory]
    [InlineData(0, 1)]
    [InlineData(8, 2)]
    [InlineData(32, 5)]
    [InlineData(100, 14)]
    [InlineData(220, 29)]
    [InlineData(500, 64)]
    public void CausalFrameCount_MatchesThePreEncodeStages(int melFrames, int expected)
    {
        Assert.Equal(expected, NemotronStreamingSession.CausalFrameCount(melFrames));
    }
}
