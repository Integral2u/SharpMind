using SharpMind.Model.Asr;
using SharpMind.Model.Format;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class NemotronAsrConfigTests
{
    private static ModelMetaData CreateMeta(string architecture = "asr", string[]? prompts = null) => new()
    {
        KvPairs =
        [
            new KvPair { Key = "general.architecture", Value = architecture },
            new KvPair { Key = "asr.encoder.d_model", Value = 1024L },
            new KvPair { Key = "asr.encoder.n_layers", Value = 24L },
            new KvPair { Key = "asr.encoder.n_heads", Value = 8L },
            new KvPair { Key = "asr.encoder.d_ff", Value = 4096L },
            new KvPair { Key = "asr.encoder.conv_kernel_size", Value = 9L },
            new KvPair { Key = "asr.encoder.subsampling_factor", Value = 8L },
            new KvPair { Key = "asr.encoder.subsampling_conv_channels", Value = 256L },
            new KvPair { Key = "asr.encoder.feat_in", Value = 128L },
            new KvPair { Key = "asr.encoder.pos_emb_max_len", Value = 5000L },
            new KvPair { Key = "asr.encoder.offline_left_ctx", Value = 56L },
            new KvPair { Key = "asr.encoder.offline_right_ctx", Value = 3L },
            new KvPair { Key = "asr.preprocessor.sample_rate", Value = 16_000L },
            new KvPair { Key = "asr.preprocessor.features", Value = 128L },
            new KvPair { Key = "asr.preprocessor.n_fft", Value = 512L },
            new KvPair { Key = "asr.preprocessor.window_size", Value = 0.025f },
            new KvPair { Key = "asr.preprocessor.window_stride", Value = 0.01f },
            new KvPair { Key = "asr.preprocessor.preemph", Value = 0.97f },
            new KvPair { Key = "asr.rnnt.vocab_size", Value = 13_088L },
            new KvPair { Key = "asr.rnnt.blank_id", Value = 13_087L },
            new KvPair { Key = "asr.rnnt.num_prompts", Value = 128L },
            new KvPair { Key = "asr.tokenizer.vocab", Value = new[] { "<blank>", "▁Hello", "▁World", "." } },
            new KvPair { Key = "asr.rnnt.prompt_dictionary", Value = prompts ?? new[] { "en-US:0", "de-DE:5", "auto:101" } },
        ],
    };

    [Fact]
    public void Load_ReadsTheEncoderAndFrontendGeometry()
    {
        var config = NemotronAsrConfig.Load(CreateMeta());

        Assert.Equal(1024, config.DModel);
        Assert.Equal(24, config.NumLayers);
        Assert.Equal(8, config.NumHeads);
        Assert.Equal(4096, config.FfnDim);
        Assert.Equal(9, config.ConvKernel);
        Assert.Equal(8, config.SubsamplingFactor);
        Assert.Equal(256, config.SubsamplingChannels);
        Assert.Equal(56, config.LeftContext);
        Assert.Equal(3, config.RightContext);
        Assert.Equal(16_000, config.SampleRate);
        Assert.Equal(128, config.NumMels);
        Assert.Equal(512, config.NFft);
        Assert.Equal(400, config.WinLength);
        Assert.Equal(160, config.HopLength);
    }

    [Fact]
    public void MelOptions_MirrorTheConfig()
    {
        NemotronMelOptions options = NemotronAsrConfig.Load(CreateMeta()).MelOptions;

        Assert.Equal(128, options.NumMels);
        Assert.Equal(512, options.NFft);
        Assert.Equal(400, options.WinLength);
        Assert.Equal(160, options.HopLength);
        Assert.Equal(0.97f, options.Preemphasis);
    }

    [Fact]
    public void Load_ReadsTheVocabularyAndPromptDictionary()
    {
        var config = NemotronAsrConfig.Load(CreateMeta());

        Assert.Equal(["<blank>", "▁Hello", "▁World", "."], config.Vocab);
        Assert.Equal(13_088, config.VocabSize);
        Assert.Equal(13_087, config.BlankId);
        Assert.Equal(3, config.PromptIds.Count);
        Assert.Equal(101, config.AutoPromptId);
    }

    [Fact]
    public void ResolvePrompt_AcceptsLocalesAndTheAutoSlot()
    {
        var config = NemotronAsrConfig.Load(CreateMeta());

        Assert.Equal(0, config.ResolvePrompt("en-US"));
        Assert.Equal(5, config.ResolvePrompt("de-DE"));
        Assert.Equal(101, config.ResolvePrompt("auto"));
        Assert.Equal(101, config.ResolvePrompt(null));
        Assert.Equal(101, config.ResolvePrompt("  "));
    }

    [Fact]
    public void ResolvePrompt_MapsTheSharedEnglishLabel()
    {
        var config = NemotronAsrConfig.Load(CreateMeta());

        Assert.Equal(0, config.ResolvePrompt("English"));
    }

    [Fact]
    public void ResolvePrompt_UnknownLanguage_Throws()
    {
        var config = NemotronAsrConfig.Load(CreateMeta());

        Assert.Throws<NotSupportedException>(() => config.ResolvePrompt("xx-XX"));
    }

    [Fact]
    public void ResolvePrompt_WithoutAnAutoEntry_FallsBackToTheFirstEntry()
    {
        var config = NemotronAsrConfig.Load(CreateMeta(prompts: ["en-GB:1", "de-DE:5"]));

        Assert.Equal(1, config.AutoPromptId);
        Assert.Equal(1, config.ResolvePrompt(null));
    }

    [Fact]
    public void Load_DeclaredPromptsWithoutADictionary_FailsLoudly()
    {
        ModelMetaData meta = CreateMeta(prompts: []);

        Assert.Throws<InvalidDataException>(() => NemotronAsrConfig.Load(meta));
    }

    [Fact]
    public void IsAsrGguf_DependsOnTheArchitecture()
    {
        Assert.True(NemotronAsrConfig.Load(CreateMeta()).IsAsrGguf(CreateMeta()));
        Assert.False(NemotronAsrConfig.Load(CreateMeta()).IsAsrGguf(CreateMeta("llama")));
    }

    [Fact]
    public void Detokenize_JoinsPiecesAndDropsSpecialTokens()
    {
        string[] vocab =
        [
            "<unk>", "▁The", "▁old", "▁light", "house", "▁keeper",
            "▁climbed", "▁the", "▁spiral", "▁stairs", ".",
        ];

        string text = NemotronAsrRuntime.Detokenize([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], vocab);

        Assert.Equal("The old lighthouse keeper climbed the spiral stairs.", text);
    }

    [Fact]
    public void Detokenize_IgnoresIdsOutsideTheVocabulary()
    {
        Assert.Equal("hi", NemotronAsrRuntime.Detokenize([0, -3, 99], ["▁hi"]));
    }
}
