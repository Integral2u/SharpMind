using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Inference;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Format.Conversion;
using SharpMind.Tokenization;
using SharpMind.Training;
using Xunit;

namespace SharpMind.Tests.Model;

/// <summary>
/// Direct GGUF -> SMM conversion coverage for looped models (the existing
/// looped SMM test starts from a training export and reaches GGUF only through
/// SMM -> GGUF). SenseNova-Loop metadata/fused-tensor layouts are included so
/// the partial-loop/mHC path is checked without loading a multi-GB file.
/// </summary>
public class LoopedSmmConversionTests : IDisposable
{
    private readonly TempDirectory _temp = new();

    public void Dispose() => _temp.Dispose();

    [Theory]
    [InlineData("ouro", 4, false)]
    [InlineData("nanbeige", 2, true)]
    public async Task GgufToSmm_WholeStackLoopedModel_PreservesConfigAndLogits(
        string architecture, int loops, bool skipLoopFinalNorm)
    {
        var config = new ModelConfig
        {
            Architecture = architecture,
            VocabSize = 64,
            HiddenDim = 32,
            NumLayers = 2,
            NumLoops = loops,
            SkipLoopFinalNorm = skipLoopFinalNorm,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 64,
            MaxSeqLen = 64,
        };
        config.Validate();
        var sharp = config.ForModel(HardwareTier.Scalar);
        using var weights = ModelFactory.CreateForTraining(config, sharp);
        WeightInitializer.InitializeRandomly(weights, seed: 77);

        var tokens = BuildSimpleTokens(config.VocabSize);
        var tokenizer = Tokenizer.FromGguf(tokens, merges: null, tokenTypes: null,
            bosId: 1, eosId: 2, architecture: architecture, preTokenizer: null, tokenizerModel: "gpt2");

        string gguf = Path.Combine(_temp.Path, "looped.gguf");
        WriteLoopedGguf(gguf, config, weights, tokenizer, "{{ messages }}");

        // Direct GGUF -> SMM (the path Studio's converter uses).
        string smm = Path.Combine(_temp.Path, "looped.smm");
        GgufToSmmConverter.Convert(gguf, smm, new SmmWriteOptions { Source = "gguf" });

        var ggufMeta = GgufLoader.LoadMeta(gguf);
        var ggufConfig = GgufLoader.LoadConfig(ggufMeta)!;
        var smmMeta = SmmLoader.LoadMeta(smm);
        var smmConfig = SmmLoader.LoadConfig(smmMeta)!;
        Assert.Equal(architecture, smmConfig.Architecture);
        Assert.Equal(loops, smmConfig.NumLoops);
        Assert.Equal(skipLoopFinalNorm, smmConfig.SkipLoopFinalNorm);
        Assert.Equal(config.NumLogicalLayers, smmConfig.NumLogicalLayers);
        Assert.Equal(ggufConfig.LoopStart, smmConfig.LoopStart);
        Assert.Equal(ggufConfig.LoopEnd, smmConfig.LoopEnd);
        Assert.Equal(ggufConfig.MaxSeqLen, smmConfig.MaxSeqLen);
        Assert.Equal(ggufMeta.GetChatTemplate(), smmMeta.GetChatTemplate());
        Assert.Equal(
            GgufLoader.LoadTokenizerFromMeta(ggufMeta, ggufConfig.VocabSize)!.ToJson(),
            SmmLoader.LoadTokenizerFromMeta(smmMeta)!.ToJson());
        AssertSameTensorIndex(ggufMeta, smm);

        int[] ids = [1, 3, 5, 7, 9];
        float[] expected = ComputeLogits(gguf, ggufConfig, ids);
        float[] actual = ComputeLogits(smm, smmConfig, ids);
        AssertClose(expected, actual, "GGUF->SMM logits");

        // Whole-stack Ouro/Nanbeige must still round-trip SMM -> GGUF.
        string roundTrip = Path.Combine(_temp.Path, "looped-roundtrip.gguf");
        SmmToGufConverter.Convert(smm, roundTrip);
        var roundTripConfig = GgufLoader.LoadConfig(GgufLoader.LoadMeta(roundTrip))!;
        Assert.Equal(loops, roundTripConfig.NumLoops);
        Assert.Equal(skipLoopFinalNorm, roundTripConfig.SkipLoopFinalNorm);
        float[] roundTripLogits = ComputeLogits(roundTrip, roundTripConfig, ids);
        AssertClose(expected, roundTripLogits, "GGUF->SMM->GGUF logits");

        // Loop flags must actually survive rechaining into a runnable transformer.
        int generatedCount = await GenerateCountAsync(roundTrip, roundTripConfig, tokenizer, ids);
        Assert.Equal(4, generatedCount);
    }

    [Fact]
    public void GgufToSmm_SenseNovaPartialLoopMhc_PreservesMetadataAndSmmToGufRefuses()
    {
        var config = new ModelConfig
        {
            Architecture = "sensenova_loop",
            VocabSize = 32,
            HiddenDim = 16,
            NumLayers = 4,
            NumLoops = 2,
            LoopStart = 1,
            LoopEnd = 3,
            SkipLoopFinalNorm = true,
            MhcStart = 1,
            MhcEnd = 3,
            MhcStreams = 2,
            MhcIterations = 20,
            MhcFixedIdentity = false,
            MhcPreScale = 1f,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 32,
            MaxSeqLen = 64,
            SsmConvKernel = 4,
            SsmInnerSize = 8,
            SsmStateSize = 4,
            SsmGroupCount = 2,
            SsmTimeStepRank = 2,
            FullAttentionInterval = 4,
        };
        config.Validate();

        string gguf = Path.Combine(_temp.Path, "sensenova.gguf");
        WriteSenseNovaMetadataGguf(gguf, config);
        string smm = Path.Combine(_temp.Path, "sensenova.smm");
        GgufToSmmConverter.Convert(gguf, smm, new SmmWriteOptions { Source = "gguf" });

        var smmMeta = SmmLoader.LoadMeta(smm);
        var smmConfig = SmmLoader.LoadConfig(smmMeta)!;
        config.Validate();
        // GGUF block_count includes the post-loop slots (and an ignored MTP slot),
        // so the loaded physical NumLayers is reconstructed from the loop plan.
        Assert.Equal("sensenova_loop", smmConfig.Architecture);
        Assert.Equal(2, smmConfig.NumLoops);
        Assert.Equal(1, smmConfig.LoopStart);
        Assert.Equal(3, smmConfig.LoopEnd);
        Assert.True(smmConfig.HasPartialLoop);
        Assert.True(smmConfig.SkipLoopFinalNorm);
        Assert.Equal(6, smmConfig.NumLogicalLayers);
        Assert.Equal(1, smmConfig.MhcStart);
        Assert.Equal(3, smmConfig.MhcEnd);
        Assert.Equal(2, smmConfig.MhcStreams);
        Assert.Equal(20, smmConfig.MhcIterations);
        Assert.False(smmConfig.MhcFixedIdentity);
        Assert.Equal(1f, smmConfig.MhcPreScale);
        Assert.Equal(0, smmConfig.NextnPredictLayers);
        Assert.NotNull(SmmLoader.LoadTokenizerFromMeta(smmMeta));

        string rejected = Path.Combine(_temp.Path, "sensenova-rejected.gguf");
        var ex = Assert.Throws<NotSupportedException>(() => SmmToGufConverter.Convert(smm, rejected));
        Assert.Contains("partial-loop or mHC", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.False(File.Exists(rejected));
        Assert.False(File.Exists(rejected + ".tmp"));
    }

    private static void WriteLoopedGguf(
        string path, ModelConfig config, TransformerWeights weights, Tokenizer tokenizer, string chatTemplate)
    {
        string arch = config.Architecture!;
        var kv = new List<GgufKvPair>();
        void Add(string key, object value) => kv.Add(new GgufKvPair { Key = key, Value = value });

        Add("general.architecture", arch);
        Add($"{arch}.embedding_length", (uint)config.HiddenDim);
        Add($"{arch}.block_count", (uint)config.NumLayers);
        Add($"{arch}.feed_forward_length", (uint)config.FfnDim);
        Add($"{arch}.context_length", (uint)config.MaxSeqLen);
        Add($"{arch}.attention.head_count", (uint)config.NumHeads);
        Add($"{arch}.attention.head_count_kv", (uint)config.NumKvHeads);
        Add($"{arch}.attention.layer_norm_rms_epsilon", config.NormEps);
        Add($"{arch}.rope.freq_base", config.RopeTheta);
        Add($"{arch}.vocab_size", (uint)config.VocabSize);
        if (config.NumLoops > 1) Add($"{arch}.num_loops", (uint)config.NumLoops);
        if (config.SkipLoopFinalNorm) Add($"{arch}.skip_loop_final_norm", true);

        Add("tokenizer.ggml.model", "gpt2");
        Add("tokenizer.ggml.tokens", tokenizer.Vocab.AllTokens.ToArray());
        Add("tokenizer.ggml.bos_token_id", (uint)tokenizer.BosId);
        Add("tokenizer.ggml.eos_token_id", (uint)tokenizer.EosId);
        Add("tokenizer.chat_template", chatTemplate);

        var tensors = SmmTrainingExporter.EnumerateTensors(weights).Select(t => new GgufTensor
        {
            Name = t.Name,
            Shape = t.Shape,
            Dtype = t.Dtype,
            GetBytes = t.GetBytes,
        }).ToList();
        GgufWriter.Write(path, kv, tensors);
    }

    private static void WriteSenseNovaMetadataGguf(string path, ModelConfig config)
    {
        const string arch = "sensenova_loop";
        var kv = new List<GgufKvPair>();
        void Add(string key, object value) => kv.Add(new GgufKvPair { Key = key, Value = value });

        Add("general.architecture", arch);
        // 1 pre-loop + 2 loop layers repeated twice + 1 post-loop = 6 slots
        // plus one ignored MTP slot; block_count is 7, nextn_predict_layers is 1.
        Add($"{arch}.block_count", 7);
        Add($"{arch}.nextn_predict_layers", 1);
        Add($"{arch}.loop.start", 1);
        Add($"{arch}.loop.end", 3);
        Add($"{arch}.loop.count", 2);
        Add($"{arch}.mhc.start", 1);
        Add($"{arch}.mhc.end", 3);
        Add($"{arch}.mhc.streams", 2);
        Add($"{arch}.mhc.iterations", 20);
        Add($"{arch}.mhc.fixed_identity", false);
        Add($"{arch}.mhc.pre_scale", 1f);
        Add($"{arch}.embedding_length", 16);
        Add($"{arch}.feed_forward_length", 32);
        Add($"{arch}.context_length", 64);
        Add($"{arch}.attention.head_count", 4);
        Add($"{arch}.attention.head_count_kv", 2);
        Add($"{arch}.attention.key_length", 4);
        Add($"{arch}.attention.value_length", 4);
        Add($"{arch}.attention.layer_norm_rms_epsilon", 1e-5f);
        Add($"{arch}.rope.freq_base", 10_000f);
        Add($"{arch}.ssm.conv_kernel", 4);
        Add($"{arch}.ssm.inner_size", 8);
        Add($"{arch}.ssm.state_size", 4);
        Add($"{arch}.ssm.group_count", 2);
        Add($"{arch}.ssm.time_step_rank", 2);
        Add($"{arch}.full_attention_interval", 4);
        Add($"{arch}.vocab_size", 32);

        var tokens = BuildSimpleTokens(32);
        Add("tokenizer.ggml.model", "gpt2");
        Add("tokenizer.ggml.tokens", tokens);
        Add("tokenizer.ggml.bos_token_id", 1u);
        Add("tokenizer.ggml.eos_token_id", 2u);
        Add("tokenizer.chat_template", "{{ messages }}");

        // One token-embedding tensor is enough for GgufToSmmConverter; the test
        // verifies metadata/config preservation and the export guard, not inference.
        byte[] embedding = new byte[config.VocabSize * config.HiddenDim * sizeof(float)];
        GgufWriter.Write(path, kv,
        [
            new GgufTensor
            {
                Name = "token_embd.weight",
                Shape = [config.HiddenDim, config.VocabSize],
                Dtype = QuantDType.F32,
                GetBytes = () => embedding,
            },
        ]);
    }

    private static string[] BuildSimpleTokens(int vocab)
    {
        var tokens = new List<string> { "<unk>", "<s>", "</s>" };
        for (int i = 3; i < vocab; i++) tokens.Add($"t{i}");
        return [.. tokens];
    }

    private static void AssertSameTensorIndex(ModelMetaData gguf, string smmPath)
    {
        var smm = SmmLoader.ReadTensorIndex(smmPath);
        Assert.Equal(gguf.Tensors.Count, smm.Count);
        for (int i = 0; i < smm.Count; i++)
        {
            Assert.Equal(gguf.Tensors[i].Name, smm[i].Name);
            Assert.Equal(gguf.Tensors[i].Shape, smm[i].Shape);
            Assert.Equal(gguf.Tensors[i].Dtype, smm[i].Dtype);
        }
    }

    private static float[] ComputeLogits(string path, ModelConfig config, int[] ids)
    {
        var sharp = config.ForModel(HardwareTier.Scalar);
        var mapping = sharp.ToJigSawMapping();
        using var weights = ModelFactory.CreateWeights(
            config, sharp, QuantizationFactory.Create(mapping), path,
            LoadMode.Full, quantizedResident: false, maxParallelLoadDegree: 1);
        weights.InitializeWeights();
        using var model = ModelFactory.CreateTransformer(weights, sharp, mapping, optimizeMemory: false);
        var caches = Enumerable.Range(0, config.NumLogicalLayers).Select(i =>
            (IKVCache)new KVCache(1, config.NumKvHeads, 64, config.HeadDimForLayer(config.PhysicalLayerIndex(i)))).ToArray();
        try
        {
            using var input = Tensor<int>.From(ids, 1, ids.Length);
            using var logits = model.ForwardLastLogits(input, caches, 0);
            return logits.Data.ToArray();
        }
        finally
        {
            foreach (var cache in caches) cache.Dispose();
        }
    }

    private static async Task<int> GenerateCountAsync(string path, ModelConfig config, Tokenizer tokenizer, int[] ids)
    {
        var sharp = config.ForModel(HardwareTier.Scalar);
        var mapping = sharp.ToJigSawMapping();
        using var weights = ModelFactory.CreateWeights(
            config, sharp, QuantizationFactory.Create(mapping), path,
            LoadMode.Full, quantizedResident: false, maxParallelLoadDegree: 1);
        weights.InitializeWeights();
        using var model = ModelFactory.CreateTransformer(weights, sharp, mapping, optimizeMemory: false);
        var generator = new StandardGenerator<KVCacherBuilder>(model, tokenizer, addBos: false, addEos: false, seed: 1);
        await foreach (var _ in generator.GenerateFromTokensAsync(
            ids, generation: new GenerationConfig { MaxNewTokens = 4, Stream = true }))
        {
        }
        return generator.CurrentGeneratedIds?.Count ?? 0;
    }

    private static void AssertClose(float[] expected, float[] actual, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        float max = 0f;
        for (int i = 0; i < expected.Length; i++)
            max = MathF.Max(max, MathF.Abs(expected[i] - actual[i]));
        Assert.True(max < 1e-5f, $"{label}: max abs diff {max}");
    }
}
