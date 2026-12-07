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

    [Fact]
    public void Words_GroupPiecesAndMapFramesToSeconds()
    {
        string[] vocab = ["<blank>", "▁The", "▁old", "▁light", "house", ".", "▁stairs"];
        int[] tokens = [1, 2, 3, 4, 5, 6];
        int[] frames = [1, 3, 5, 6, 7, 9];

        List<NemotronWord> words = NemotronWordBuilder.Build(tokens, frames, vocab, 0.08);

        Assert.Equal(4, words.Count);

        Assert.Equal("The", words[0].Text);
        Assert.Equal(0.08, words[0].StartSeconds, 3);
        Assert.Equal(0.16, words[0].EndSeconds, 3);

        Assert.Equal("old", words[1].Text);
        Assert.Equal(0.24, words[1].StartSeconds, 3);

        Assert.Equal("lighthouse.", words[2].Text);
        Assert.Equal(0.40, words[2].StartSeconds, 3);
        Assert.Equal(0.64, words[2].EndSeconds, 3);

        Assert.Equal("stairs", words[3].Text);
        Assert.Equal(0.72, words[3].StartSeconds, 3);
        Assert.Equal(0.80, words[3].EndSeconds, 3);
    }

    [Fact]
    public void Words_SkipSpecialAndUnknownIds()
    {
        List<NemotronWord> words = NemotronWordBuilder.Build([0, 1, 9], [0, 1, 2], ["<blank>", "▁hi"], 0.08);

        Assert.Single(words);
        Assert.Equal("hi", words[0].Text);
    }

    [Fact]
    public void Words_TreatAStandaloneMarkerAsAWordBoundary()
    {
        // The model can emit U+2581 as its own token: "▁the" "▁" "ne" "w".
        List<NemotronWord> words = NemotronWordBuilder.Build(
            [0, 1, 2, 3], [1, 2, 3, 4], ["▁the", "▁", "ne", "w"], 0.08);

        Assert.Equal(2, words.Count);
        Assert.Equal("the", words[0].Text);
        Assert.Equal(0.08, words[0].StartSeconds, 3);
        Assert.Equal(0.16, words[0].EndSeconds, 3);
        Assert.Equal("new", words[1].Text);
        Assert.Equal(0.16, words[1].StartSeconds, 3);
        Assert.Equal(0.40, words[1].EndSeconds, 3);
    }

    [Fact]
    public void Words_PunctuationAttachesToTheCurrentWord()
    {
        List<NemotronWord> words = NemotronWordBuilder.Build(
            [0, 1, 2], [4, 5, 6], ["▁Hello", "▁World", "."], 0.08);

        Assert.Equal(2, words.Count);
        Assert.Equal("Hello", words[0].Text);
        Assert.Equal("World.", words[1].Text);
    }
}
