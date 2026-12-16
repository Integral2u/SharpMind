using SharpMind.Model.Config;
using SharpMind.Model.Format;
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
