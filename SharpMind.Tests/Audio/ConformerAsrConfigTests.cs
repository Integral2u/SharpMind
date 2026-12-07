using SharpMind.Model.Asr;
using SharpMind.Model.Format;
using Xunit;

namespace SharpMind.Tests.Audio;

public sealed class ConformerAsrConfigTests
{
    private static ModelMetaData CreateTdtMeta() => new()
    {
        KvPairs =
        [
            new KvPair { Key = "general.architecture", Value = "asr" },
            new KvPair { Key = "asr.head_type", Value = "tdt" },
            new KvPair { Key = "asr.tdt.durations", Value = new[] { 0, 1, 2, 3, 4 } },
            new KvPair { Key = "asr.encoder.d_model", Value = 1024L },
            new KvPair { Key = "asr.encoder.n_layers", Value = 24L },
            new KvPair { Key = "asr.encoder.n_heads", Value = 8L },
            new KvPair { Key = "asr.encoder.d_ff", Value = 4096L },
            new KvPair { Key = "asr.encoder.conv_kernel_size", Value = 9L },
            new KvPair { Key = "asr.encoder.subsampling_factor", Value = 8L },
            new KvPair { Key = "asr.encoder.subsampling_conv_channels", Value = 256L },
            new KvPair { Key = "asr.encoder.feat_in", Value = 128L },
            new KvPair { Key = "asr.encoder.offline_left_ctx", Value = -1L },
            new KvPair { Key = "asr.encoder.offline_right_ctx", Value = -1L },
            new KvPair { Key = "asr.encoder.att_context_style", Value = "regular" },
            new KvPair { Key = "asr.encoder.conv_context", Value = "None" },
            new KvPair { Key = "asr.encoder.conv_norm", Value = "batch_norm" },
            new KvPair { Key = "asr.encoder.cache_supported", Value = false },
            new KvPair { Key = "asr.preprocessor.normalize", Value = "per_feature" },
            new KvPair { Key = "asr.preprocessor.sample_rate", Value = 16_000L },
            new KvPair { Key = "asr.preprocessor.features", Value = 128L },
            new KvPair { Key = "asr.preprocessor.n_fft", Value = 512L },
            new KvPair { Key = "asr.preprocessor.window_size", Value = 0.025f },
            new KvPair { Key = "asr.preprocessor.window_stride", Value = 0.01f },
            new KvPair { Key = "asr.preprocessor.preemph", Value = 0.97f },
            new KvPair { Key = "asr.rnnt.vocab_size", Value = 8193L },
            new KvPair { Key = "asr.rnnt.blank_id", Value = 8192L },
            new KvPair { Key = "asr.rnnt.num_prompts", Value = 0L },
            new KvPair { Key = "asr.rnnt.joint_dim", Value = 640L },
            new KvPair { Key = "asr.tokenizer.vocab", Value = new[] { "<unk>", "▁Hello" } },
        ],
    };

    [Fact]
    public void Load_ReadsTheTdtHeadAndOfflineEncoder()
    {
        var config = ConformerAsrConfig.Load(CreateTdtMeta());

        Assert.True(config.IsTdt);
        Assert.Equal([0, 1, 2, 3, 4], config.Durations);
        Assert.Equal(8193 + 5, config.JointOutputs);
        Assert.Equal(AsrContextStyle.Regular, config.ContextStyle);
        Assert.Equal(-1, config.LeftContext);
        Assert.Equal(-1, config.RightContext);
        Assert.False(config.CausalPreEncode);
        Assert.Equal(AsrConvNormType.BatchNorm, config.ConvNorm);
        Assert.Equal(AsrMelNormalization.PerFeature, config.MelNormalization);
        Assert.True(config.MelOptions.NormalizePerFeature);
        Assert.False(config.CacheSupported);
        Assert.False(config.HasPrompt);
        Assert.Equal(-1, config.ResolvePrompt("en-US"));
    }

    [Fact]
    public void Load_ReadsTheParakeetTdtCtcConvention()
    {
        var config = ConformerAsrConfig.Load(CreateParakeetMeta(cstr: false));

        Assert.Equal(AsrTensorLayout.ParakeetHandy, config.Layout);
        Assert.Equal(512, config.DModel);
        Assert.Equal(17, config.NumLayers);
        Assert.Equal(80, config.NumMels);
        Assert.True(config.IsTdt);
        Assert.Equal(1024, config.BlankId);
        Assert.Equal(1025, config.VocabSize);
        Assert.Equal(1030, config.JointOutputs);
        Assert.Equal(AsrContextStyle.Regular, config.ContextStyle);
        Assert.Equal(-1, config.LeftContext);
        Assert.Equal(AsrConvNormType.BatchNorm, config.ConvNorm);
        Assert.Equal(AsrMelNormalization.PerFeature, config.MelNormalization);
        Assert.False(config.CacheSupported);
        Assert.False(config.HasCtc);
        Assert.True(config.Names.SingleLstmBias);
        Assert.Equal("pred.lstm.0.Wx", config.Names.LstmWih(0));
    }

    [Fact]
    public void Load_ReadsTheCrispAsrConventionWithCtc()
    {
        var config = ConformerAsrConfig.Load(CreateParakeetMeta(cstr: true));

        Assert.Equal(AsrTensorLayout.ParakeetCstr, config.Layout);
        Assert.Equal(512, config.DModel);
        Assert.Equal(1025, config.VocabSize);          // pieces + blank
        Assert.Equal(1030, config.JointOutputs);
        Assert.True(config.HasCtc);
        Assert.False(config.Names.SingleLstmBias);
        Assert.Equal("decoder.lstm.1.w_ih", config.Names.LstmWih(1));
        Assert.Equal("attn.q", config.Names.AttnQ);
    }

    [Fact]
    public void TensorNames_MapEachConvention()
    {
        AsrTensorNames nvidia = AsrTensorNames.For(AsrTensorLayout.Nvidia);
        AsrTensorNames handy = AsrTensorNames.For(AsrTensorLayout.ParakeetHandy);
        AsrTensorNames cstr = AsrTensorNames.For(AsrTensorLayout.ParakeetCstr);

        Assert.Equal("encoder.layers.3.", nvidia.LayerRoot(3));
        Assert.Equal("enc.blocks.3.", handy.LayerRoot(3));
        Assert.Equal("encoder.layers.3.", cstr.LayerRoot(3));

        Assert.Equal("self_attn.linear_q", nvidia.AttnQ);
        Assert.Equal("attn.linear_q", handy.AttnQ);
        Assert.Equal("attn.q", cstr.AttnQ);

        Assert.Equal("conv.pointwise_conv1", nvidia.ConvPw1);
        Assert.Equal("conv.pointwise1", handy.ConvPw1);
        Assert.Equal("conv.pw1", cstr.ConvPw1);

        Assert.Equal("decoder.prediction.dec_rnn.lstm.ih_l1.weight", nvidia.LstmWih(1));
        Assert.Equal("pred.lstm.1.Wx", handy.LstmWih(1));
        Assert.Equal("decoder.lstm.1.w_ih", cstr.LstmWih(1));

        Assert.Equal("joint.joint_net.2.weight", nvidia.JointOutWeight);
        Assert.Equal("joint.out.weight", handy.JointOutWeight);
    }

    private static ModelMetaData CreateParakeetMeta(bool cstr) => new()
    {
        KvPairs = cstr
            ? [
                new KvPair { Key = "general.architecture", Value = "parakeet" },
                new KvPair { Key = "parakeet.d_model", Value = 512L },
                new KvPair { Key = "parakeet.n_layers", Value = 17L },
                new KvPair { Key = "parakeet.n_heads", Value = 8L },
                new KvPair { Key = "parakeet.ff_dim", Value = 2048L },
                new KvPair { Key = "parakeet.conv_kernel", Value = 9L },
                new KvPair { Key = "parakeet.subsampling_factor", Value = 8L },
                new KvPair { Key = "parakeet.subsampling_channels", Value = 256L },
                new KvPair { Key = "parakeet.n_mels", Value = 80L },
                new KvPair { Key = "parakeet.n_fft", Value = 512L },
                new KvPair { Key = "parakeet.win_length", Value = 400L },
                new KvPair { Key = "parakeet.hop_length", Value = 160L },
                new KvPair { Key = "parakeet.sample_rate", Value = 16000L },
                new KvPair { Key = "parakeet.pred_hidden", Value = 640L },
                new KvPair { Key = "parakeet.pred_layers", Value = 1L },
                new KvPair { Key = "parakeet.joint_hidden", Value = 640L },
                new KvPair { Key = "parakeet.vocab_size", Value = 1024L },
                new KvPair { Key = "parakeet.blank_id", Value = 1024L },
                new KvPair { Key = "parakeet.n_tdt_durations", Value = 5L },
                new KvPair { Key = "parakeet.tdt_durations", Value = new[] { 0, 1, 2, 3, 4 } },
                new KvPair { Key = "tokenizer.ggml.tokens", Value = new string[1024] },
                new KvPair { Key = "tokenizer.ggml.blank_token_id", Value = 1024L },
            ]
            : [
                new KvPair { Key = "general.architecture", Value = "parakeet" },
                new KvPair { Key = "stt.parakeet.encoder.d_model", Value = 512L },
                new KvPair { Key = "stt.parakeet.encoder.n_layers", Value = 17L },
                new KvPair { Key = "stt.parakeet.encoder.n_heads", Value = 8L },
                new KvPair { Key = "stt.parakeet.encoder.d_ff", Value = 2048L },
                new KvPair { Key = "stt.parakeet.encoder.conv_kernel", Value = 9L },
                new KvPair { Key = "stt.parakeet.encoder.subsampling_factor", Value = 8L },
                new KvPair { Key = "stt.parakeet.encoder.subsampling_channels", Value = 256L },
                new KvPair { Key = "stt.parakeet.encoder.conv_norm_type", Value = "batch_norm" },
                new KvPair { Key = "stt.parakeet.encoder.att_context_style", Value = "regular" },
                new KvPair { Key = "stt.parakeet.predictor.hidden", Value = 640L },
                new KvPair { Key = "stt.parakeet.predictor.n_layers", Value = 1L },
                new KvPair { Key = "stt.parakeet.predictor.vocab", Value = 1025L },
                new KvPair { Key = "stt.parakeet.joint.hidden", Value = 640L },
                new KvPair { Key = "stt.parakeet.tdt.durations", Value = new[] { 0, 1, 2, 3, 4 } },
                new KvPair { Key = "stt.frontend.num_mels", Value = 80L },
                new KvPair { Key = "stt.frontend.n_fft", Value = 512L },
                new KvPair { Key = "stt.frontend.win_length", Value = 400L },
                new KvPair { Key = "stt.frontend.hop_length", Value = 160L },
                new KvPair { Key = "stt.frontend.sample_rate", Value = 16000L },
                new KvPair { Key = "stt.frontend.normalize", Value = "per_feature" },
                new KvPair { Key = "tokenizer.ggml.tokens", Value = new string[1025] },
                new KvPair { Key = "tokenizer.ggml.blank_token_id", Value = 1024L },
            ],
        Tensors = cstr
            ? [new TensorInfo { Name = "encoder.pre.out.weight", Dtype = SharpMind.Core.Quantization.QuantDType.Q8_0, Shape = [2560, 512], Offset = 0 },
               new TensorInfo { Name = "ctc.weight", Dtype = SharpMind.Core.Quantization.QuantDType.F16, Shape = [1, 512, 1025], Offset = 0 }]
            : [new TensorInfo { Name = "enc.pre_encode.out.weight", Dtype = SharpMind.Core.Quantization.QuantDType.Q8_0, Shape = [2560, 512], Offset = 0 }],
    };

    [Fact]
    public void Load_RnntIsTheDefaultHead()
    {
        var config = ConformerAsrConfig.Load(CreateMeta());

        Assert.False(config.IsTdt);
        Assert.Empty(config.Durations);
        Assert.Equal(13_088, config.JointOutputs);
        Assert.Equal(AsrContextStyle.ChunkedLimited, config.ContextStyle);
        Assert.True(config.CausalPreEncode);
        Assert.Equal(AsrConvNormType.LayerNorm, config.ConvNorm);
        Assert.Equal(AsrMelNormalization.None, config.MelNormalization);
    }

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
        var config = ConformerAsrConfig.Load(CreateMeta());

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
        AsrMelOptions options = ConformerAsrConfig.Load(CreateMeta()).MelOptions;

        Assert.Equal(128, options.NumMels);
        Assert.Equal(512, options.NFft);
        Assert.Equal(400, options.WinLength);
        Assert.Equal(160, options.HopLength);
        Assert.Equal(0.97f, options.Preemphasis);
    }

    [Fact]
    public void Load_ReadsTheVocabularyAndPromptDictionary()
    {
        var config = ConformerAsrConfig.Load(CreateMeta());

        Assert.Equal(["<blank>", "▁Hello", "▁World", "."], config.Vocab);
        Assert.Equal(13_088, config.VocabSize);
        Assert.Equal(13_087, config.BlankId);
        Assert.Equal(3, config.PromptIds.Count);
        Assert.Equal(101, config.AutoPromptId);
    }

    [Fact]
    public void ResolvePrompt_AcceptsLocalesAndTheAutoSlot()
    {
        var config = ConformerAsrConfig.Load(CreateMeta());

        Assert.Equal(0, config.ResolvePrompt("en-US"));
        Assert.Equal(5, config.ResolvePrompt("de-DE"));
        Assert.Equal(101, config.ResolvePrompt("auto"));
        Assert.Equal(101, config.ResolvePrompt(null));
        Assert.Equal(101, config.ResolvePrompt("  "));
    }

    [Fact]
    public void ResolvePrompt_MapsTheSharedEnglishLabel()
    {
        var config = ConformerAsrConfig.Load(CreateMeta());

        Assert.Equal(0, config.ResolvePrompt("English"));
    }

    [Fact]
    public void ResolvePrompt_UnknownLanguage_Throws()
    {
        var config = ConformerAsrConfig.Load(CreateMeta());

        Assert.Throws<NotSupportedException>(() => config.ResolvePrompt("xx-XX"));
    }

    [Fact]
    public void ResolvePrompt_WithoutAnAutoEntry_FallsBackToTheFirstEntry()
    {
        var config = ConformerAsrConfig.Load(CreateMeta(prompts: ["en-GB:1", "de-DE:5"]));

        Assert.Equal(1, config.AutoPromptId);
        Assert.Equal(1, config.ResolvePrompt(null));
    }

    [Fact]
    public void Load_DeclaredPromptsWithoutADictionary_FailsLoudly()
    {
        ModelMetaData meta = CreateMeta(prompts: []);

        Assert.Throws<InvalidDataException>(() => ConformerAsrConfig.Load(meta));
    }

    [Fact]
    public void IsAsrGguf_DependsOnTheArchitecture()
    {
        Assert.True(ConformerAsrConfig.Load(CreateMeta()).IsAsrGguf(CreateMeta()));
        Assert.False(ConformerAsrConfig.Load(CreateMeta()).IsAsrGguf(CreateMeta("llama")));
    }

    [Fact]
    public void Detokenize_JoinsPiecesAndDropsSpecialTokens()
    {
        string[] vocab =
        [
            "<unk>", "▁The", "▁old", "▁light", "house", "▁keeper",
            "▁climbed", "▁the", "▁spiral", "▁stairs", ".",
        ];

        string text = ConformerAsrRuntime.Detokenize([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], vocab);

        Assert.Equal("The old lighthouse keeper climbed the spiral stairs.", text);
    }

    [Fact]
    public void Detokenize_IgnoresIdsOutsideTheVocabulary()
    {
        Assert.Equal("hi", ConformerAsrRuntime.Detokenize([0, -3, 99], ["▁hi"]));
    }
}
