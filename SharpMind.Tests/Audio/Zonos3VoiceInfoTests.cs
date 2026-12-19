using SharpMind.Model.Audio;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class Zonos3VoiceInfoTests
{
    [Theory]
    [InlineData("Savannah_en-American_F_1", "Savannah", "en", "American", 'F', 1)]
    [InlineData("Haoran_zh-energetic_M_1", "Haoran", "zh", "energetic", 'M', 1)]
    [InlineData("Morgana_en-witch_F_1", "Morgana", "en", "witch", 'F', 1)]
    [InlineData("Thaddeus_en-announcervoice_M_1", "Thaddeus", "en", "announcervoice", 'M', 1)]
    [InlineData("name_with_underscores_en-GB_F_2", "name_with_underscores", "en", "GB", 'F', 2)]
    public void Parse_ReadsNameLanguageVariantGenderAndIndex(
        string raw, string name, string language, string variant, char gender, int index)
    {
        Zonos3VoiceInfo info = Zonos3VoiceInfo.Parse(raw);

        Assert.Equal(name, info.Name);
        Assert.Equal(language, info.Language);
        Assert.Equal(variant, info.Variant);
        Assert.Equal((char?)gender, info.Gender);
        Assert.Equal((int?)index, info.Index);
    }

    [Fact]
    public void Parse_AllowsAVoiceWithoutAVariant()
    {
        Zonos3VoiceInfo info = Zonos3VoiceInfo.Parse("Ximena_es_F_1");

        Assert.Equal("Ximena", info.Name);
        Assert.Equal("es", info.Language);
        Assert.Null(info.Variant);
        Assert.Equal((char?)'F', info.Gender);
        Assert.Equal((int?)1, info.Index);
    }

    [Theory]
    [InlineData("female")]
    [InlineData("no_underscores_here")]
    public void Parse_KeepsUnknownShapesAsTheName(string raw)
    {
        Zonos3VoiceInfo info = Zonos3VoiceInfo.Parse(raw);

        Assert.Equal(raw, info.Name);
        Assert.Null(info.Language);
        Assert.Null(info.Variant);
        Assert.Null(info.Gender);
        Assert.Null(info.Index);
    }

    [Fact]
    public void Parse_LeavesAnUnknownGenderNull()
    {
        Zonos3VoiceInfo info = Zonos3VoiceInfo.Parse("Savannah_en-American_X_1");

        Assert.Equal("Savannah", info.Name);
        Assert.Equal("en", info.Language);
        Assert.Null(info.Gender);
        Assert.Equal((int?)1, info.Index);
    }
}
