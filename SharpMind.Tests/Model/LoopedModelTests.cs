using SharpMind.Core;
using SharpMind.Core.Memory;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Inference;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Format.Conversion;
using SharpMind.Tokenization;
using SharpMind.Tokenization.Vocab;
using SharpMind.Training;
using Xunit;

namespace SharpMind.Tests.Model;

/// <summary>
/// Looped decoder metadata (Ouro / Nanbeige): physical block count is the
/// weight stack, logical layers multiply by num_loops and map back with modulo.
/// </summary>
public class LoopedModelTests
{
    [Fact]
    public void LogicalLayersAndPhysicalMappingRepeatTheStack()
    {
        var config = new ModelConfig
        {
            Architecture = "ouro",
            VocabSize = 128,
            HiddenDim = 64,
            NumLayers = 2,
            NumLoops = 4,
            NumHeads = 4,
            NumKvHeads = 4,
            FfnDim = 128,
            MaxSeqLen = 128,
        };

        config.Validate();
        Assert.True(config.IsLooped);
        Assert.Equal(8, config.NumLogicalLayers);
        Assert.Equal([0, 1, 0, 1, 0, 1, 0, 1],
            Enumerable.Range(0, 8).Select(config.PhysicalLayerIndex).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => config.PhysicalLayerIndex(8));
        Assert.Throws<ArgumentOutOfRangeException>(() => config.PhysicalLayerIndex(-1));
    }

    [Fact]
    public void NonLoopedModelKeepsLogicalCountEqualPhysicalCount()
    {
        var config = ModelConfig.Tiny;
        config.Validate();
        Assert.False(config.IsLooped);
        Assert.Equal(config.NumLayers, config.NumLogicalLayers);
        Assert.Equal(1, config.PhysicalLayerIndex(1));
    }

    [Fact]
    public void InvalidLoopCountsAndLoopedMtpAreRejected()
    {
        var zero = ModelConfig.Tiny with { NumLoops = 0 };
        Assert.Throws<InvalidOperationException>(() => zero.Validate());

        var overflow = ModelConfig.Tiny with { NumLoops = int.MaxValue };
        Assert.Throws<InvalidOperationException>(() => overflow.Validate());

        var loopedMtp = ModelConfig.Tiny with { NumLoops = 2, NextnPredictLayers = 1 };
        Assert.Throws<InvalidOperationException>(() => loopedMtp.Validate());
    }

    [Fact]
    public void GgufLoader_ReadsOuroLoopMetadata()
    {
        var meta = BuildMeta("ouro", extraKv: [("ouro.num_loops", 4)]);
        var config = GgufLoader.LoadConfig(meta);
        Assert.NotNull(config);
        Assert.Equal("ouro", config!.Architecture);
        Assert.Equal(2, config.NumLayers);
        Assert.Equal(4, config.NumLoops);
        Assert.False(config.SkipLoopFinalNorm);
        Assert.Equal(8, config.NumLogicalLayers);
    }

    [Fact]
    public void GgufLoader_ReadsNanbeigeSkipLoopFinalNormFlag()
    {
        var meta = BuildMeta("nanbeige", extraKv:
        [
            ("nanbeige.num_loops", 2),
            ("nanbeige.skip_loop_final_norm", true),
        ]);
        var config = GgufLoader.LoadConfig(meta);
        Assert.NotNull(config);
        Assert.Equal(2, config!.NumLoops);
        Assert.True(config.SkipLoopFinalNorm);
    }

    [Fact]
    public void GgufLoader_RejectsLoopMetadataOnUnsupportedArchitecture()
    {
        var meta = BuildMeta("llama", extraKv: [("llama.num_loops", 2)]);
        var ex = Assert.Throws<NotSupportedException>(() => GgufLoader.LoadConfig(meta));
        Assert.Contains("llama.num_loops", ex.Message);
    }

    [Fact]
    public void GgufLoader_RejectsNonPositiveLoopCount()
    {
        var meta = BuildMeta("ouro", extraKv: [("ouro.num_loops", 0)]);
        Assert.Throws<InvalidDataException>(() => GgufLoader.LoadConfig(meta));
    }

    private static ModelConfig TinyLoopConfig => new()
    {
        Architecture = "ouro",
        VocabSize = 64,
        HiddenDim = 32,
        NumLayers = 2,
        NumLoops = 4,
        NumHeads = 4,
        NumKvHeads = 2,
        FfnDim = 64,
        MaxSeqLen = 64,
    };

    private static Transformer BuildTinyLoopModel(ModelConfig config)
    {
        var sharp = config.ForModel(HardwareTier.Scalar);
        var weights = ModelFactory.CreateForTraining(config, sharp);
        WeightInitializer.InitializeRandomly(weights, seed: 4242);
        return ModelFactory.CreateTransformer(weights, sharp, optimizeMemory: false);
    }

    private static IKVCache[] BuildLoopCaches(ModelConfig config, int capacity) =>
        [.. Enumerable.Range(0, config.NumLogicalLayers).Select(i =>
            (IKVCache)new KVCache(1, config.NumKvHeads, capacity,
                config.HeadDimForLayer(config.PhysicalLayerIndex(i))))];

    [Fact]
    public void LoopedForward_ReusesWorkspaceScratchAcrossLoops()
    {
        var config = TinyLoopConfig;
        using var model = BuildTinyLoopModel(config);
        int[] ids = [3, 5, 7, 9, 11, 13, 15, 17];
        using var input = Tensor<int>.From(ids, 1, ids.Length);

        var refCaches = BuildLoopCaches(config, capacity: 32);
        var caches = BuildLoopCaches(config, capacity: 32);
        try
        {
            using var expected = model.ForwardLastLogits(input, refCaches, 0, workspace: null);

            // Enough for one block's scratch plus the residual stream and logits,
            // but far less than all 8 logical layers would consume without rewinding.
            using var workspace = new Workspace(128 * 1024);
            using var actual = model.ForwardLastLogits(input, caches, 0, workspace);

            Assert.Equal(config.VocabSize, actual.Shape[^1]);
            for (int i = 0; i < config.VocabSize; i++)
                Assert.True(MathF.Abs(expected.Data[i] - actual.Data[i]) < 1e-3f,
                    $"logit[{i}] workspace={actual.Data[i]} reference={expected.Data[i]}");
        }
        finally
        {
            foreach (var c in refCaches) c.Dispose();
            foreach (var c in caches) c.Dispose();
        }
    }

    [Fact]
    public void LoopedOuroWorkspaceBudgetFitsUnderIntMax()
    {
        // Ouro-1.4B: 2048 hidden, 5632 FFN, 49152 vocab, 24 physical x 4 loops.
        // Since DecoderArch rewinds scratch per logical layer, the generator
        // budgets one layer, keeping the workspace far below BigWorkspace's
        // int.MaxValue ceiling instead of 2.5 GB.
        long bytes = Workspace.CalculateRequiredSize(2048, 5632, 49152, 1, 65536);
        Assert.InRange(bytes, 0, int.MaxValue);
    }

    [Fact]
    public async Task StandardGenerator_LoopedModel_GeneratesOnCpu()
    {
        var config = TinyLoopConfig;
        using var model = BuildTinyLoopModel(config);
        var tokens = new List<string> { "[UNK]", "[BOS]", "[EOS]" };
        for (int b = 0; b < 256; b++) tokens.Add(Vocabulary.ByteTokenString(b));
        var tokenizer = Tokenizer.FromGguf([.. tokens], merges: null, tokenTypes: null, bosId: -1, eosId: -1);

        using var generator = new StandardGenerator<KVCacherBuilder>(
            model, tokenizer, addBos: false, addEos: false, seed: 1);
        int fragments = 0;
        await foreach (var fragment in generator.GenerateFromTokensAsync(
            [1, 2, 3, 4], generation: new GenerationConfig { MaxNewTokens = 4 }))
        {
            if (fragment.Length > 0) fragments++;
        }
        Assert.True(fragments > 0);
    }

    [Fact]
    public async Task LoopedModel_GeneratorVariants_GenerateOnCpu()
    {
        var config = TinyLoopConfig;
        using var model = BuildTinyLoopModel(config);
        var tokens = new List<string> { "[UNK]", "[BOS]", "[EOS]" };
        for (int b = 0; b < 256; b++) tokens.Add(Vocabulary.ByteTokenString(b));
        var tokenizer = Tokenizer.FromGguf([.. tokens], merges: null, tokenTypes: null, bosId: -1, eosId: -1);
        var generation = new GenerationConfig { MaxNewTokens = 4 };

        using (var speculative = new SpeculativeGenerator<KVCacherBuilder>(
            model, tokenizer, addBos: false, addEos: false, seed: 1))
        {
            int fragments = 0;
            await foreach (var fragment in speculative.GenerateFromTokensAsync([1, 2, 3, 4], generation: generation))
                if (fragment.Length > 0) fragments++;
            Assert.True(fragments > 0);
        }

        using (var medusa = new MedusaGeneratorBuilder<KVCacherBuilder>().CreateGenerator(
            model, tokenizer, addBos: false, addEos: false, caches: null, seed: 1))
        {
            int fragments = 0;
            await foreach (var fragment in medusa.GenerateFromTokensAsync([1, 2, 3, 4], generation: generation))
                if (fragment.Length > 0) fragments++;
            Assert.True(fragments > 0);
        }
    }

    [Fact]
    public async Task LoopedConfig_RoundTripsThroughSmmAndGgufConversion()
    {
        var config = TinyLoopConfig with { SkipLoopFinalNorm = true };
        var sharp = config.ForModel(HardwareTier.Scalar);
        var weights = ModelFactory.CreateForTraining(config, sharp);
        WeightInitializer.InitializeRandomly(weights, seed: 77);
        var tokens = new List<string>();
        for (int b = 0; b < config.VocabSize; b++) tokens.Add(Vocabulary.ByteTokenString(b));
        var tokenizer = Tokenizer.FromGguf([.. tokens], merges: null, tokenTypes: null, bosId: -1, eosId: -1);

        string root = Path.Combine(Path.GetTempPath(), "sharpmind_looped_smm_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            string smm = Path.Combine(root, "looped.smm");
            string gguf = Path.Combine(root, "looped.gguf");
            string smmAgain = Path.Combine(root, "looped-again.smm");
            SmmTrainingExporter.Export(weights, tokenizer, smm, new SmmWriteOptions { Source = "test" });

            var smmCfg = SmmLoader.LoadConfig(SmmLoader.LoadMeta(smm));
            Assert.NotNull(smmCfg);
            Assert.Equal(4, smmCfg!.NumLoops);
            Assert.True(smmCfg.SkipLoopFinalNorm);

            SmmToGufConverter.Convert(smm, gguf);
            var ggufCfg = GgufLoader.LoadConfig(GgufLoader.LoadMeta(gguf));
            Assert.NotNull(ggufCfg);
            Assert.Equal("ouro", ggufCfg!.Architecture);
            Assert.Equal(4, ggufCfg.NumLoops);
            Assert.True(ggufCfg.SkipLoopFinalNorm);

            GgufToSmmConverter.Convert(gguf, smmAgain);
            var loadedMeta = SmmLoader.LoadMeta(smmAgain);
            var roundTrip = SmmLoader.LoadConfig(loadedMeta);
            Assert.NotNull(roundTrip);
            Assert.Equal(4, roundTrip!.NumLoops);
            Assert.True(roundTrip.SkipLoopFinalNorm);

            // The reloaded SMM config must drive a real looped transformer, not
            // just deserialize: load its weights and generate with logical caches.
            var loadedTokenizer = SmmLoader.LoadTokenizerFromMeta(loadedMeta)
                ?? throw new InvalidOperationException("SMM tokenizer missing");
            var loadedSharp = roundTrip.ForModel(HardwareTier.Scalar);
            var loadedMapping = loadedSharp.ToJigSawMapping();
            using var loadedWeights = ModelFactory.CreateWeights(
                roundTrip, loadedSharp, QuantizationFactory.Create(loadedMapping), smmAgain,
                LoadMode.Full, quantizedResident: true, maxParallelLoadDegree: 1);
            loadedWeights.InitializeWeights();
            using var loadedModel = ModelFactory.CreateTransformer(loadedWeights, loadedSharp, loadedMapping);
            using var loadedGenerator = new StandardGenerator<KVCacherBuilder>(
                loadedModel, loadedTokenizer, addBos: false, addEos: false, seed: 1);
            int fragments = 0;
            await foreach (var fragment in loadedGenerator.GenerateFromTokensAsync(
                [1, 2, 3, 4], generation: new GenerationConfig { MaxNewTokens = 4 }))
                if (fragment.Length > 0) fragments++;
            Assert.True(fragments > 0);
        }
        finally
        {
            try { Directory.Delete(root, true); } catch (IOException) { }
        }
    }

    private static ModelMetaData BuildMeta(string arch, (string Key, object Value)[] extraKv)
    {
        var meta = new ModelMetaData();
        void Add(string key, object value) => meta.KvPairs.Add(new KvPair { Key = key, Value = value });

        Add("general.architecture", arch);
        Add($"{arch}.block_count", 2);
        Add($"{arch}.embedding_length", 64);
        Add($"{arch}.feed_forward_length", 128);
        Add($"{arch}.context_length", 128);
        Add($"{arch}.attention.head_count", 4);
        Add($"{arch}.attention.head_count_kv", 4);
        Add($"{arch}.attention.layer_norm_rms_epsilon", 1e-5f);
        Add($"{arch}.attention.key_length", 16);
        Add($"{arch}.attention.value_length", 16);
        Add($"{arch}.rope.freq_base", 10_000f);
        foreach (var (key, value) in extraKv)
            Add(key, value);

        meta.Tensors.Add(new TensorInfo
        {
            Name = "token_embd.weight",
            Shape = [64, 128],
            Dtype = SharpMind.Core.Quantization.QuantDType.F32,
            Offset = 0,
        });
        return meta;
    }
}
