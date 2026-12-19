using System.Buffers.Binary;
using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Layers;
using SharpMind.Training;
using SharpMind.Training.LoRA;
using Xunit;

namespace SharpMind.Tests.Model;

/// <summary>
/// SenseNova-Loop (sensenova_loop): partial loop interval, execution-slot
/// tensor naming, fused GDN tensor splitting and two-stream mHC routing.
/// </summary>
public class SenseNovaLoopTests
{
    [Fact]
    public void PartialLoopExecutionPlanMapsLogicalSlotsAndStoredTensors()
    {
        var config = new ModelConfig
        {
            Architecture = "sensenova_loop",
            VocabSize = 64,
            HiddenDim = 32,
            NumLayers = 8,
            NumLoops = 2,
            LoopStart = 2,
            LoopEnd = 6,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 64,
            MaxSeqLen = 64,
        };
        config.Validate();

        Assert.True(config.IsLooped);
        Assert.True(config.HasPartialLoop);
        Assert.Equal(12, config.NumLogicalLayers);
        Assert.Equal([0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7],
            Enumerable.Range(0, config.NumLogicalLayers).Select(config.PhysicalLayerIndex).ToArray());
        Assert.Throws<ArgumentOutOfRangeException>(() => config.PhysicalLayerIndex(12));

        // Stored tensors for pre/loop-first-pass keep their indices; post-loop
        // tensors are named by their execution slot (10/11 -> physical 6/7);
        // the repeated pass has no stored tensors.
        Assert.Equal(0, config.MapStoredLayerIndexToPhysical(0));
        Assert.Equal(5, config.MapStoredLayerIndexToPhysical(5));
        Assert.Equal(6, config.MapStoredLayerIndexToPhysical(10));
        Assert.Equal(7, config.MapStoredLayerIndexToPhysical(11));
        Assert.Equal(-1, config.MapStoredLayerIndexToPhysical(6));
        Assert.Equal(-1, config.MapStoredLayerIndexToPhysical(12));
    }

    [Fact]
    public void WholeStackLoopKeepsLegacyModuloPlan()
    {
        var config = new ModelConfig
        {
            Architecture = "ouro",
            VocabSize = 64,
            HiddenDim = 32,
            NumLayers = 2,
            NumLoops = 3,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 64,
            MaxSeqLen = 64,
        };
        config.Validate();
        Assert.True(config.IsWholeStackLoop);
        Assert.False(config.HasPartialLoop);
        Assert.Equal(6, config.NumLogicalLayers);
        Assert.Equal([0, 1, 0, 1, 0, 1],
            Enumerable.Range(0, 6).Select(config.PhysicalLayerIndex).ToArray());
        Assert.Equal(3, config.MapStoredLayerIndexToPhysical(3));
    }

    [Fact]
    public void GgufLoader_ReadsSenseNovaLoopAndMhcMetadata()
    {
        var meta = new ModelMetaData();
        void Add(string key, object value) => meta.KvPairs.Add(new KvPair { Key = key, Value = value });
        string arch = "sensenova_loop";
        Add("general.architecture", arch);
        Add($"{arch}.block_count", 13); // 2 + 4*2 + 2 execution slots + 1 MTP
        Add($"{arch}.nextn_predict_layers", 1);
        Add($"{arch}.loop.start", 2);
        Add($"{arch}.loop.end", 6);
        Add($"{arch}.loop.count", 2);
        Add($"{arch}.mhc.start", 2);
        Add($"{arch}.mhc.end", 6);
        Add($"{arch}.mhc.streams", 2);
        Add($"{arch}.mhc.iterations", 20);
        Add($"{arch}.mhc.fixed_identity", false);
        Add($"{arch}.mhc.pre_scale", 1.0f);
        Add($"{arch}.embedding_length", 64);
        Add($"{arch}.feed_forward_length", 128);
        Add($"{arch}.context_length", 128);
        Add($"{arch}.attention.head_count", 4);
        Add($"{arch}.attention.head_count_kv", 2);
        Add($"{arch}.attention.key_length", 16);
        Add($"{arch}.attention.value_length", 16);
        Add($"{arch}.attention.layer_norm_rms_epsilon", 1e-5f);
        Add($"{arch}.rope.freq_base", 10_000f);
        Add($"{arch}.ssm.conv_kernel", 4);
        Add($"{arch}.ssm.state_size", 8);
        Add($"{arch}.ssm.group_count", 2);
        Add($"{arch}.ssm.time_step_rank", 4);
        Add($"{arch}.ssm.inner_size", 16);
        Add($"{arch}.full_attention_interval", 4);
        meta.Tensors.Add(new TensorInfo
        {
            Name = "token_embd.weight",
            Shape = [64, 128],
            Dtype = QuantDType.F32,
            Offset = 0,
        });
        Add($"{arch}.vocab_size", 128);

        var config = GgufLoader.LoadConfig(meta);
        Assert.NotNull(config);
        config!.Validate();
        Assert.Equal(8, config.NumLayers); // physical = 6 + 2 post-loop
        Assert.Equal(2, config.NumLoops);
        Assert.Equal(2, config.LoopStart);
        Assert.Equal(6, config.LoopEnd);
        Assert.Equal(12, config.NumLogicalLayers);
        Assert.True(config.SkipLoopFinalNorm);
        Assert.Equal(0, config.NextnPredictLayers); // looped MTP slot ignored
        Assert.True(config.IsQwen35);
        Assert.True(config.GatedAttentionOutput);
        Assert.True(config.HasDeltaNet);
        Assert.True(config.HasMhc);
        Assert.Equal(2, config.MhcStart);
        Assert.Equal(6, config.MhcEnd);
        Assert.Equal(2, config.MhcStreams);
        Assert.Equal(20, config.MhcIterations);
        Assert.False(config.MhcFixedIdentity);
        Assert.Equal(1f, config.MhcPreScale);
        Assert.Equal(128, config.MhcInputDim); // 2 streams * hidden 64
        Assert.Equal(8, config.MhcOutputDim);
    }

    [Fact]
    public void MhcConfigValidation_RejectsCrossingLoopBoundary()
    {
        var bad = new ModelConfig
        {
            Architecture = "sensenova_loop",
            VocabSize = 64,
            HiddenDim = 32,
            NumLayers = 8,
            NumLoops = 2,
            LoopStart = 2,
            LoopEnd = 6,
            MhcStart = 4,
            MhcEnd = 7,
            MhcStreams = 2,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 64,
            MaxSeqLen = 64,
        };
        Assert.Throws<InvalidOperationException>(() => bad.Validate());
    }

    [Fact]
    public void LoopedFeatureGates_RejectStreamingTrainingLoraAndMtp()
    {
        var config = new ModelConfig
        {
            Architecture = "sensenova_loop",
            VocabSize = 64,
            HiddenDim = 32,
            NumLayers = 4,
            NumLoops = 2,
            LoopStart = 1,
            LoopEnd = 3,
            MhcStart = 1,
            MhcEnd = 3,
            MhcStreams = 2,
            MhcIterations = 20,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 64,
            MaxSeqLen = 64,
        };
        config.Validate();
        var sharp = config.ForModel(HardwareTier.Scalar);
        var qOps = QuantizationFactory.Create(sharp.ToJigSawMapping());

        Assert.Throws<NotSupportedException>(() => ModelFactory.CreateWeights(
            config, sharp, qOps, "ignored.gguf", LoadMode.Streaming, maxParallelLoadDegree: 1));

        var weights = ModelFactory.CreateForTraining(config, sharp);
        Assert.Throws<NotSupportedException>(() => ModelFactory.CreateTrainingTransformer(weights, sharp));

        using var model = ModelFactory.CreateTransformer(weights, sharp, optimizeMemory: false);
        Assert.Throws<NotSupportedException>(() => new LoRAModel(model, new LoRAConfig { Rank = 2 }));

        var withMtp = config with { NextnPredictLayers = 1 };
        Assert.Throws<InvalidOperationException>(() => withMtp.Validate());
    }

    [Fact]
    public void MhcRouter_FixedIdentityAndStreamMathMatchReference()
    {
        var config = new ModelConfig
        {
            Architecture = "sensenova_loop",
            HiddenDim = 2,
            MhcStart = 0,
            MhcEnd = 1,
            MhcStreams = 2,
            MhcFixedIdentity = true,
            MhcIterations = 20,
            MhcPreScale = 1f,
        };
        // Router output width = 2*streams = 4 (pre[2], post[2]).
        var weight = new Tensor<float>(4, 4); // [in=streams*hidden, out]
        var bias = new Tensor<float>(4);
        bias.Data[0] = 0f;
        bias.Data[1] = 1f;
        bias.Data[2] = -1f;
        bias.Data[3] = 0f;
        var router = new MhcRouter(config, weight, bias, "test");

        // Two streams: stream0 = [1, 3], stream1 = [5, 7].
        float[] residual = [1f, 3f, 5f, 7f];
        float[] branch = new float[2];
        float[] post = new float[2];
        float[] mix = new float[4];
        router.Route(residual, rows: 1, branch, post, mix);

        float pre0 = 1f / (1f + MathF.Exp(0f));
        float pre1 = 1f / (1f + MathF.Exp(-1f));
        Assert.Equal(pre0 * 1f + pre1 * 5f, branch[0], 5);
        Assert.Equal(pre0 * 3f + pre1 * 7f, branch[1], 5);
        Assert.Equal(2f * (1f / (1f + MathF.Exp(1f))), post[0], 5);
        Assert.Equal(1f, post[1], 5);
        Assert.Equal([1f, 0f, 0f, 1f], mix);
    }

    [Fact]
    public void MhcRouter_TransposesWeightsAndSinkhornNormalizesStreams()
    {
        var config = new ModelConfig
        {
            Architecture = "sensenova_loop",
            HiddenDim = 2,
            MhcStart = 0,
            MhcEnd = 1,
            MhcStreams = 2,
            MhcFixedIdentity = false,
            MhcIterations = 20,
            MhcPreScale = 0.5f,
        };
        var weight = new Tensor<float>(4, 8);
        // Tensor stores [in,out]: input 2 -> output 0 has weight 10.
        weight.Data[2 * 8 + 0] = 10f;
        var bias = new Tensor<float>(8);
        // Mix-logit block [[1,0],[0,1]] plus zero entries for pre/post.
        bias.Data[4] = 1f; bias.Data[5] = 0f;
        bias.Data[6] = 0f; bias.Data[7] = 1f;
        var router = new MhcRouter(config, weight, bias, "test");

        float[] residual = [1f, 3f, 5f, 7f];
        float[] branch = new float[2];
        float[] post = new float[2];
        float[] mix = new float[4];
        router.Route(residual, rows: 1, branch, post, mix);

        float invRms = 1f / MathF.Sqrt((1f + 9f + 25f + 49f) / 4f + 1e-6f);
        float logit0 = 10f * 5f * invRms;
        float pre0 = 1f / (1f + MathF.Exp(-logit0));
        float pre1 = 0.5f;
        Assert.Equal((pre0 * 1f + pre1 * 5f) * 0.5f, branch[0], 4);
        Assert.Equal((pre0 * 3f + pre1 * 7f) * 0.5f, branch[1], 4);

        Assert.Equal(1f, post[0], 5);
        Assert.Equal(1f, post[1], 5);
        Assert.Equal(1f, mix[0] + mix[1], 5);
        Assert.Equal(1f, mix[2] + mix[3], 5);
        Assert.Equal(1f, mix[0] + mix[2], 5);
        Assert.Equal(1f, mix[1] + mix[3], 5);
        Assert.True(mix[0] > mix[1], "row 0 should favor its own stream");
        Assert.True(mix[3] > mix[2], "row 1 should favor its own stream");
    }

    [Fact]
    public void TinyMhcPartialLoop_ForwardRunsAndReusesWorkspace()
    {
        var config = new ModelConfig
        {
            Architecture = "sensenova_loop",
            VocabSize = 64,
            HiddenDim = 32,
            NumLayers = 4,
            NumLoops = 2,
            LoopStart = 1,
            LoopEnd = 3,
            MhcStart = 1,
            MhcEnd = 3,
            MhcStreams = 2,
            MhcIterations = 20,
            NumHeads = 4,
            NumKvHeads = 2,
            FfnDim = 64,
            MaxSeqLen = 64,
        };
        config.Validate();
        Assert.Equal(6, config.NumLogicalLayers);
        var sharp = config.ForModel(HardwareTier.Scalar);
        var weights = ModelFactory.CreateForTraining(config, sharp);
        WeightInitializer.InitializeRandomly(weights, seed: 5150);
        using var model = ModelFactory.CreateTransformer(weights, sharp, optimizeMemory: false);

        int[] ids = [3, 5, 7, 9];
        using var input = Tensor<int>.From(ids, 1, ids.Length);
        IKVCache[] BuildCaches() => [.. Enumerable.Range(0, config.NumLogicalLayers).Select(i =>
            (IKVCache)new KVCache(1, config.NumKvHeads, 32,
                config.HeadDimForLayer(config.PhysicalLayerIndex(i))))];

        var refCaches = BuildCaches();
        var caches = BuildCaches();
        try
        {
            using var expected = model.ForwardLastLogits(input, refCaches, 0);
            using var workspace = new SharpMind.Core.Memory.Workspace(512 * 1024);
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
    public void FusedGdnTensorLoading_SplitsQkvGateAndBetaAlpha()
    {
        const int hidden = 16;
        const int keyDim = 8;      // group_count 2 * state_size 4
        const int valueDim = 16;
        const int convDim = 2 * keyDim + valueDim;
        const int rank = 4;
        string path = Path.Combine(Path.GetTempPath(), $"sensenova_fused_{Guid.NewGuid():N}.gguf");
        try
        {
            var qkvGate = new GgufTensor
            {
                Name = "blk.0.attn_qkv_gate.weight",
                Shape = [hidden, convDim + valueDim],
                Dtype = QuantDType.F32,
                GetBytes = () => MakeRows(hidden, convDim + valueDim),
            };
            var betaAlpha = new GgufTensor
            {
                Name = "blk.0.ssm_beta_alpha.weight",
                Shape = [hidden, 2 * rank],
                Dtype = QuantDType.F32,
                GetBytes = () => MakeRows(hidden, 2 * rank),
            };
            GgufWriter.Write(path, [new GgufKvPair { Key = "general.architecture", Value = "sensenova_loop" }],
                [qkvGate, betaAlpha]);

            var config = new ModelConfig
            {
                Architecture = "sensenova_loop",
                VocabSize = 64,
                HiddenDim = hidden,
                NumLayers = 1,
                NumLoops = 1,
                NumHeads = 2,
                NumKvHeads = 1,
                FfnDim = 32,
                MaxSeqLen = 32,
                SsmConvKernel = 4,
                SsmInnerSize = valueDim,
                SsmStateSize = 4,
                SsmGroupCount = 2,
                SsmTimeStepRank = rank,
                FullAttentionInterval = 4,
                GatedAttentionOutput = true,
            };
            config.Validate();
            var sharp = config.ForModel(HardwareTier.Scalar);
            var qOps = QuantizationFactory.Create(sharp.ToJigSawMapping());
            using var weights = ModelFactory.CreateWeights(
                config, sharp, qOps, path, LoadMode.Full,
                quantizedResident: false, maxParallelLoadDegree: 1);
            weights.InitializeWeights();

            var block = weights.Blocks[0];
            Assert.NotNull(block.Wqkv);
            Assert.NotNull(block.WGate);
            Assert.NotNull(block.WBeta);
            Assert.NotNull(block.WAlpha);
            Assert.Equal(hidden * convDim * 4, block.RawWqkvFull!.Length);
            Assert.Equal(hidden * valueDim * 4, block.RawWGate!.Length);
            Assert.Equal(hidden * rank * 4, block.RawWBeta!.Length);
            Assert.Equal(hidden * rank * 4, block.RawWAlpha!.Length);

            for (int i = 0; i < hidden; i++)
            {
                for (int o = 0; o < convDim; o++)
                    Assert.Equal((float)(o * 1000 + i), block.Wqkv!.Data[i * convDim + o]);
                for (int o = 0; o < valueDim; o++)
                    Assert.Equal((float)((convDim + o) * 1000 + i), block.WGate!.Data[i * valueDim + o]);
                for (int o = 0; o < rank; o++)
                {
                    Assert.Equal((float)(o * 1000 + i), block.WBeta!.Data[i * rank + o]);
                    Assert.Equal((float)((rank + o) * 1000 + i), block.WAlpha!.Data[i * rank + o]);
                }
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static byte[] MakeRows(int inputDim, int outputDim)
    {
        var bytes = new byte[inputDim * outputDim * 4];
        for (int o = 0; o < outputDim; o++)
            for (int i = 0; i < inputDim; i++)
                BinaryPrimitives.WriteSingleLittleEndian(
                    bytes.AsSpan((o * inputDim + i) * 4), o * 1000 + i);
        return bytes;
    }
}
