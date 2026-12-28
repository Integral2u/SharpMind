using SharpMind.Core;
using SharpMind.Inference;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Tokenization;
using SharpMind.Tokenization.Vocab;
using SharpMind.Training;
using Xunit;

namespace SharpMind.Tests.Inference;

/// <summary>
/// Hybrid Qwen3.5-style models mix recurrent Gated DeltaNet layers with full-attention
/// layers. The continuous batcher must keep per-row conv/delta state alongside the
/// per-row attention caches, including when rows are moved as sequences finish.
/// </summary>
public sealed class HybridBatchedGeneratorTests
{
    private static ModelConfig Cfg => new()
    {
        Architecture = "qwen35",
        VocabSize = 64,
        HiddenDim = 32,
        NumLayers = 4, // 3 DeltaNet layers + 1 full-attention layer
        NumHeads = 4,
        NumKvHeads = 2,
        FfnDim = 64,
        MaxSeqLen = 64,
        SsmConvKernel = 4,
        SsmInnerSize = 16,
        SsmStateSize = 4,
        SsmGroupCount = 2,
        SsmTimeStepRank = 2,
        FullAttentionInterval = 4,
        GatedAttentionOutput = true,
    };

    private static Transformer BuildModel() => BuildModel(Cfg, 7711);

    private static Transformer BuildModel(ModelConfig cfg, int seed)
    {
        var sharpConfig = SharpMindConfig.ForModel(cfg.NumHeads, cfg.NumKvHeads, cfg.Architecture, HardwareTier.Scalar);
        var weights = ModelFactory.CreateForTraining(cfg, sharpConfig);
        WeightInitializer.InitializeRandomly(weights, seed);
        return ModelFactory.CreateTrainingTransformer(weights, sharpConfig);
    }

    private static ModelConfig ShortConvCfg => new()
    {
        Architecture = "lfm2",
        VocabSize = 64,
        HiddenDim = 32,
        NumLayers = 4,
        NumHeads = 4,
        NumKvHeads = 2,
        LayerKvHeads = [2, 0, 2, 0],
        FfnDim = 64,
        ShortConvCacheLength = 3,
        MaxSeqLen = 64,
    };

    private static Tokenizer BuildTokenizer()
    {
        var tokens = new List<string> { "[UNK]", "[BOS]", "[EOS]" };
        for (int b = 0; b < 256; b++) tokens.Add(Vocabulary.ByteTokenString(b));
        return Tokenizer.FromGguf([.. tokens], merges: null, tokenTypes: null, bosId: -1, eosId: -1);
    }

    private static int[] Prompt(int length, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, length).Select(_ => rng.Next(Cfg.VocabSize))];
    }

    private static GenerationConfig Gen(int maxNew) => new()
    {
        MaxNewTokens = maxNew,
        RepetitionPenalty = 1f,
        Stream = false,
    };

    private static async Task<int[]> ReferenceAsync(Transformer model, Tokenizer tokenizer, int[] prompt, int maxNew)
    {
        using var gen = new StandardGenerator<KVCacherBuilder>(model, tokenizer, addBos: false, addEos: false, seed: 1);
        var ids = new List<int>();
        gen.OnTokenGenerated += ids.Add;
        await foreach (var _ in gen.GenerateFromTokensAsync(prompt, SamplingConfig.Greedy, Gen(maxNew))) { }
        return [.. ids];
    }

    [Fact]
    public async Task HybridBatched_MatchesPerSequenceGreedyAnswers()
    {
        const int maxNew = 6;
        int[][] prompts = [.. new[] { 5, 8, 3, 6, 4 }.Select((len, i) => Prompt(len, 880 + i))];

        using var model = BuildModel();
        var tokenizer = BuildTokenizer();

        var expected = new int[prompts.Length][];
        for (int i = 0; i < prompts.Length; i++)
            expected[i] = await ReferenceAsync(model, tokenizer, prompts[i], maxNew);

        await using var batch = new BatchedGenerator(model, tokenizer, new BatchedGeneratorOptions
        {
            MaxBatch = 3,
            MaxSeqLen = Cfg.MaxSeqLen,
        });

        var handles = new List<BatchedSequence>();
        foreach (int[] prompt in prompts)
            handles.Add(await batch.EnqueueTokensAsync(prompt, SamplingConfig.Greedy, Gen(maxNew)));

        await Task.WhenAll(handles.Select(h => h.WhenCompleted)).WaitAsync(TimeSpan.FromMinutes(2));

        for (int i = 0; i < prompts.Length; i++)
        {
            Assert.Equal(expected[i], handles[i].GeneratedIds);
            Assert.Equal(BatchFinishReason.MaxTokens, handles[i].FinishReason);
        }
        Assert.True(batch.Stats.AverageBatchSize > 1.0,
            $"expected hybrid rows to share decode steps, got {batch.Stats.AverageBatchSize:0.00}");
    }

    [Fact]
    public async Task HybridBatched_PromptLookupIsDisabledButOutputStillMatches()
    {
        const int maxNew = 5;
        int[] prompt = Prompt(7, 991);
        using var model = BuildModel();
        var tokenizer = BuildTokenizer();
        int[] expected = await ReferenceAsync(model, tokenizer, prompt, maxNew);

        await using var batch = new BatchedGenerator(model, tokenizer, new BatchedGeneratorOptions
        {
            MaxBatch = 2,
            MaxSeqLen = Cfg.MaxSeqLen,
        });
        var seq = await batch.EnqueueTokensAsync(prompt, SamplingConfig.Greedy,
            Gen(maxNew) with { PromptLookupDraft = 6 });
        await seq.WhenCompleted.WaitAsync(TimeSpan.FromMinutes(2));

        Assert.Equal(expected, seq.GeneratedIds);
        Assert.Equal(new PromptLookupStats(), seq.PromptLookupStats);
    }

    [Fact]
    public async Task ShortConvBatched_MatchesPerSequenceGreedyAnswers()
    {
        const int maxNew = 6;
        var cfg = ShortConvCfg;
        int[][] prompts = [.. new[] { 5, 8, 3, 6, 4 }.Select((len, i) => Prompt(len, 950 + i))];

        using var model = BuildModel(cfg, 5511);
        var tokenizer = BuildTokenizer();

        var expected = new int[prompts.Length][];
        for (int i = 0; i < prompts.Length; i++)
            expected[i] = await ReferenceAsync(model, tokenizer, prompts[i], maxNew);

        await using var batch = new BatchedGenerator(model, tokenizer, new BatchedGeneratorOptions
        {
            MaxBatch = 3,
            MaxSeqLen = cfg.MaxSeqLen,
        });
        var handles = new List<BatchedSequence>();
        foreach (int[] prompt in prompts)
            handles.Add(await batch.EnqueueTokensAsync(prompt, SamplingConfig.Greedy, Gen(maxNew)));

        await Task.WhenAll(handles.Select(h => h.WhenCompleted)).WaitAsync(TimeSpan.FromMinutes(2));

        for (int i = 0; i < prompts.Length; i++)
        {
            Assert.Equal(expected[i], handles[i].GeneratedIds);
            Assert.Equal(BatchFinishReason.MaxTokens, handles[i].FinishReason);
        }
    }
}
