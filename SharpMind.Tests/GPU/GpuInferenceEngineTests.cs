using SharpMind.Core;
using SharpMind.Core.Memory;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.GPU;
using SharpMind.GPU.Kernels;
using SharpMind.Inference;
using SharpMind.Inference.Chat;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Model.Layers;
using SharpMind.Tokenization;
using SharpMind.Tokenization.Vocab;
using SharpMind.Training;
using Xunit;

namespace SharpMind.Tests.GPU;

/// <summary>
/// The GPU inference engine: the whole forward — first prefill, continued prefill, and
/// KV-cache-efficient single-token decode — runs on the device against a persistent device
/// K/V cache. The load-bearing assertion is that an <see cref="EngineGenerator{T}"/> backed by
/// the engine generates the SAME greedy token sequence as a pure-CPU <see cref="StandardGenerator{T}"/>
/// on the same model — the GPU path (including decode, which previous versions proxied on the
/// CPU) must never change what the model says. Runs on <see cref="GpuTestDevice.Device"/>,
/// which is ILGPU's CPU accelerator when no GPU is present, so no real hardware is needed.
/// </summary>
[Collection("GPU")]
public sealed class GpuInferenceEngineTests : IClassFixture<GpuInferenceEngineTests.ModelFixture>
{
    // qwen2 makes AttentionLayer.UsesNeoxRope true (RoPE required by ValidateSupported's
    // "RoPE or NoPE" rule) and the Llama preset gives SiLU/SwiGLU gated FFN + RMSNorm — the
    // exact shape GpuInferenceEngine.ValidateSupported accepts.
    private static ModelConfig Cfg => new()
    {
        VocabSize = 256, HiddenDim = 64, NumLayers = 2, NumHeads = 4, NumKvHeads = 2, FfnDim = 128, MaxSeqLen = 64,
        Architecture = "qwen2",
    };

    private static ModelConfig GptCfg => new()
    {
        VocabSize = 256, HiddenDim = 64, NumLayers = 2, NumHeads = 4, NumKvHeads = 4, FfnDim = 128, MaxSeqLen = 64,
        Architecture = "gpt2",
    };
    private const int MaxCacheLength = 64;

    private readonly Transformer _model;
    private readonly Tokenizer _tokenizer;
    private readonly SharpMindConfig _config;

    public GpuInferenceEngineTests(ModelFixture fixture)
    {
        _model = fixture.Model;
        _tokenizer = fixture.Tokenizer;
        _config = fixture.Config;
    }

    public sealed class ModelFixture : IDisposable
    {
        public Transformer Model { get; }
        public Tokenizer Tokenizer { get; }
        public SharpMindConfig Config { get; }

        public ModelFixture()
        {
            Config = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
            var weights = ModelFactory.CreateForTraining(Cfg, Config);
            WeightInitializer.InitializeRandomly(weights, 9001);
            Model = ModelFactory.CreateTrainingTransformer(weights, Config);
            Tokenizer = BuildTokenizer();
        }

        public void Dispose() => Model.Dispose();
    }

    private static Tokenizer BuildTokenizer()
    {
        var tokens = new List<string> { "[UNK]", "[BOS]", "[EOS]" };
        for (int b = 0; b < 256; b++) tokens.Add(Vocabulary.ByteTokenString(b));
        return Tokenizer.FromGguf([.. tokens], merges: null, tokenTypes: null, bosId: 1, eosId: 2);
    }

    private GpuInferenceEngine BuildEngine() =>
        new(GpuTestDevice.Device, _model, _config, MaxCacheLength, maxPromptTokens: 32);

    [Fact]
    public void Description_SurfacesTheBackingDevice()
    {
        // The engine-usage display contract: the engine names the accelerator it actually runs on,
        // so the CUI can show OpenCL / ILGPU-CUDA / cuBLAS / CPU to the user.
        using var engine = BuildEngine();
        var dev = GpuTestDevice.Device;
        Assert.Equal(dev.IsCpuFallback ? "CPU" : dev.Description, engine.Description);
        Assert.False(string.IsNullOrWhiteSpace(engine.Description));
    }

    /// <summary>A small, printable-ASCII prompt that decodes cleanly and stays under maxPromptTokens.</summary>
    private static int[] Prompt() => [65, 66, 67, 32, 68, 69]; // "ABC DE"

    [Theory]
    [InlineData(-1)]
    [InlineData(256)]
    public void Prefill_RejectsTokenOutsideVocabulary(int tokenId)
    {
        using var engine = BuildEngine();

        Assert.Throws<ArgumentOutOfRangeException>(() => engine.Prefill([tokenId]));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(256)]
    public void DecodeStep_RejectsTokenOutsideVocabulary(int tokenId)
    {
        using var engine = BuildEngine();

        Assert.Throws<ArgumentOutOfRangeException>(() => engine.DecodeStep(tokenId));
    }

    private static async Task<List<int>> GreedyIds(IGenerator<KVCacherBuilder> gen, int[] prompt, int maxNew)
    {
        // Greedy + no repetition penalty. The generated token ids are read from the interface's
        // CurrentGeneratedIds after the (non-streamed) turn completes — identical on both paths.
        await foreach (var _ in gen.GenerateFromTokensAsync(prompt, sampling: SamplingConfig.Greedy,
            generation: new GenerationConfig { MaxNewTokens = maxNew, Stream = false }))
        {
        }
        return gen.CurrentGeneratedIds?.ToList() ?? new List<int>();
    }

    /// <summary>
    /// An engine-backed generator must reproduce a pure-CPU generator's greedy decode one-for-one.
    /// This exercises GPU first-prefill (empty cache) → CPU decode (DecodeStep against the
    /// materialised host cache) for a whole turn.
    /// </summary>
    [Fact]
    public async Task EngineGenerator_MatchesCpuGenerator_OnFirstTurn()
    {
        using var engine = BuildEngine();
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        var engineIds = await GreedyIds(engineGen, Prompt(), maxNew: 12);
        var cpuIds = await GreedyIds(cpuGen, Prompt(), maxNew: 12);

        Assert.NotEmpty(engineIds);
        Assert.Equal(cpuIds, engineIds);

        // The engine's cache must have advanced: prompt + generated tokens resident (contiguous).
        Assert.Equal(Prompt().Length + engineIds.Count, engine.CachedLength);
    }

    /// <summary>
    /// Trimming keeps only the last cache rows, but RoPE must keep counting the
    /// absolute conversation position. After a trim the query slot and its
    /// rotation offset diverge; this compares the next GPU decode against an
    /// independent CPU cache trimmed the same way and forwarded at the same
    /// absolute startPosition.
    /// </summary>
    [Fact]
    public void DecodeAfterTrim_UsesAbsolutePosition_MatchesCpuOracle()
    {
        const int decodeSteps = 10, keep = 8;
        using var engine = BuildEngine();
        using var workspace = WorkspaceFor(_model);
        IKVCache[] cpuCaches = CachesFor(_model, MaxCacheLength);
        try
        {
            int[] prompt = Prompt();
            float[] gpuPrefill = engine.Prefill(prompt).ToArray();
            float[] cpuPrefill = LastLogits(_model, cpuCaches, prompt, workspace);
            Assert.True(MaxAbsDiff(gpuPrefill, cpuPrefill) <= 1e-4f);

            int token = ArgMax(cpuPrefill);
            for (int step = 0; step < decodeSteps; step++)
            {
                var gpu = engine.DecodeStep(token);
                float[] cpu = LastLogits(_model, cpuCaches, [token], workspace);
                Assert.True(MaxAbsDiff(gpu.Span, cpu) <= 1e-4f);
                token = ArgMax(cpu);
            }

            int position = prompt.Length + decodeSteps;
            Assert.Equal(position, engine.Position);

            engine.TrimToLast(keep);
            foreach (var cache in cpuCaches) cache.TrimToLast(keep);

            Assert.Equal(keep, engine.CachedLength);
            Assert.Equal(position, engine.Position);

            var gpuAfterTrim = engine.DecodeStep(token);
            using var cpuAfterTrim = Prefill.ForwardLastLogitsChunked(
                _model, cpuCaches, [token], workspace, startPosition: position);

            Assert.True(MaxAbsDiff(gpuAfterTrim.Span, cpuAfterTrim.Data) <= 1e-4f,
                $"post-trim decode deviates by {MaxAbsDiff(gpuAfterTrim.Span, cpuAfterTrim.Data):G2}");
            Assert.Equal(position + 1, engine.Position);
        }
        finally
        {
            foreach (var cache in cpuCaches) cache.Dispose();
        }
    }

    /// <summary>
    /// A second turn with a warm cache must continue from the first turn's decoder state, exactly
    /// like the CPU generator does. The engine's continued prefill runs GPU continued prefill
    /// (PrefillGpuContinued) against the materialised device cache — never recomputing the
    /// first-turn prefix.
    /// </summary>
    [Fact]
    public async Task EngineGenerator_MatchesCpuGenerator_OnSecondTurn()
    {
        int[] turn1 = Prompt();
        int[] turn2 = [70, 71, 32, 72]; // "FG H"

        using var engine = BuildEngine();
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        // First turn both ways.
        await GreedyIds(engineGen, turn1, maxNew: 6);
        await GreedyIds(cpuGen, turn1, maxNew: 6);

        var engineTurn2 = await GreedyIds(engineGen, turn2, maxNew: 6);
        var cpuTurn2 = await GreedyIds(cpuGen, turn2, maxNew: 6);

        Assert.NotEmpty(engineTurn2);
        Assert.Equal(cpuTurn2, engineTurn2);
    }

    /// <summary>
    /// The split-K decode path — active once the cache spans <see cref="FlashChunkedAttentionKernels.MinChunksForSplit"/>
    /// chunks (kvLen ≥ 385 at <see cref="FlashChunkedAttentionKernels.ChunkSize"/> 128) — must still
    /// produce the same greedy text as the CPU transformer, and so must the split continued-prefill
    /// branch that appends to a warm split-length cache. A generator is not the driver here (its
    /// greedy decode could stop at EOS before the threshold is crossed): the engine's DecodeStep is
    /// driven by a fixed greedy schedule for enough steps to guarantee the split path runs, each
    /// step's greedy choice checked against the CPU oracle. The oracle is the transformer's own
    /// chunked-prefill helper (<see cref="Prefill.ForwardLastLogitsChunked"/>) over an independent
    /// host cache, so the GPU path shares no state with it.
    /// </summary>
    [Fact]
    public void DecodeAndContinuedPrefill_SplitPath_MatchesCpuOracle_Greedy()
    {
        const int cacheCap = 520, decodeStop = 460;   // 460 > 384 (4 chunks); continued prefill to kvLen 520 (5 chunks)

        // The class fixture's model is capped at MaxSeqLen 64 (RoPE tables size 64), so decode cannot
        // pass position ~64; the split path needs ~385. Build a same-shape model with the cache cap.
        var cfg = new ModelConfig
        {
            VocabSize = Cfg.VocabSize, HiddenDim = Cfg.HiddenDim, NumLayers = Cfg.NumLayers,
            NumHeads = Cfg.NumHeads, NumKvHeads = Cfg.NumKvHeads, FfnDim = Cfg.FfnDim, MaxSeqLen = cacheCap,
            Architecture = Cfg.Architecture,
        };
        var weights = ModelFactory.CreateForTraining(cfg, _config);
        WeightInitializer.InitializeRandomly(weights, 9001);
        using var model = ModelFactory.CreateTrainingTransformer(weights, _config);

        using var engine = new GpuInferenceEngine(GpuTestDevice.Device, model, _config, cacheCap, maxPromptTokens: 64);

        int numKvHeads = cfg.NumKvHeads, headDim = cfg.HiddenDim / cfg.NumHeads;
        var cpuCaches = new IKVCache[cfg.NumLayers];
        var builder = new KVCacherBuilder();
        for (int l = 0; l < cfg.NumLayers; l++) cpuCaches[l] = builder.CreateKVCache(1, numKvHeads, cacheCap, headDim);
        using var workspace = MemoryHelpers.CreateWorkspace(Workspace.CalculateRequiredSize(cfg.HiddenDim, cfg.FfnDim, cfg.VocabSize, cfg.NumLayers, cfg.MaxSeqLen));
        try
        {
            int[] prompt = Prompt();
            var gpuPrefill = engine.Prefill(prompt);
            using var cpuPrefill = Prefill.ForwardLastLogitsChunked(model, cpuCaches, prompt, workspace);
            int token = ArgMax(cpuPrefill.Data);
            Assert.Equal(token, ArgMax(gpuPrefill.Span));
            Assert.Equal(prompt.Length, engine.CachedLength);

            // Drive greedy decodes until the cache is well past the split threshold.
            for (int step = 0; step < decodeStop - prompt.Length; step++)
            {
                var gpu = engine.DecodeStep(token);
                using var cpu = Prefill.ForwardLastLogitsChunked(model, cpuCaches, new[] { token }, workspace);
                token = ArgMax(cpu.Data);
                Assert.Equal(token, ArgMax(gpu.Span));
            }
            Assert.True(engine.CachedLength >= FlashChunkedAttentionKernels.MinChunksForSplit * FlashChunkedAttentionKernels.ChunkSize - FlashChunkedAttentionKernels.ChunkSize + 1,
                $"the cache {engine.CachedLength} never spanned the {FlashChunkedAttentionKernels.MinChunksForSplit} chunks the split path needs.");

            // A continued prefill on top of the warm split-length cache exercises the split branch.
            var turn2 = new int[60];
            for (int t = 0; t < turn2.Length; t++) turn2[t] = 10 + (t * 31) % 200;   // valid ids, never BOS/EOS
            var gpuCont = engine.Prefill(turn2);
            using var cpuCont = Prefill.ForwardLastLogitsChunked(model, cpuCaches, turn2, workspace);
            Assert.Equal(ArgMax(cpuCont.Data), ArgMax(gpuCont.Span));
            Assert.Equal(decodeStop + turn2.Length, engine.CachedLength);
        }
        finally
        {
            foreach (var c in cpuCaches) c.Dispose();
        }
    }

    /// <summary>
    /// CARD/issue: an untied model (separate output.weight) must produce logits from that head, not
    /// from the weight-tied embedding the engine used to assume — on the GPU path the head was never
    /// uploaded, so "the gadgets said what the wrong matrix says", silently, for exactly the
    /// larger checkpoints whose linear head is not token_embd. The F32 variant exercises the
    /// separate-head GEMM; the Q8_0 variant exercises the raw-bytes DequantMatmul branch.
    /// Both check against the CPU oracle over an independent cache, and both also decode.
    /// </summary>
    [Fact]
    public void UntiedLmHead_F32_LogitsMatchCpuOracle()
    {
        const int maxCache = 64, maxPrompt = 32;
        int[] ids = Prompt();
        var (untied, engineCfg) = BuildModelWithHead(9001, w => w.SetLmHead(DistinctHead()));
        using var engine = new GpuInferenceEngine(GpuTestDevice.Device, untied, engineCfg, maxCache, maxPrompt);
        using var workspace = WorkspaceFor(untied);
        IKVCache[] caches = CachesFor(untied, maxCache);
        var (tied, _) = BuildModelWithHead(9001, null);
        using var tiedWorkspace = WorkspaceFor(tied);
        IKVCache[] tiedCaches = CachesFor(tied, maxCache);
        try
        {
            float[] untiedLogits = LastLogits(untied, caches, ids, workspace);
            float[] tiedLogits = LastLogits(tied, tiedCaches, ids, tiedWorkspace);

            // The head must actually move the answer, or a degenerate test model could pass the
            // GPU-vs-CPU checks vacuously while the head still goes unread.
            Assert.True(MaxAbsDiff(untiedLogits, tiedLogits) > 1e-3f,
                "the separate head must change the logits vs a tied model — the test model is degenerate.");

            float[] gpu = engine.Prefill(ids).ToArray();
            Assert.True(MaxAbsDiff(gpu, untiedLogits) <= 1e-4f,
                $"F32 untied head: GPU prefill deviates from CPU oracle by {MaxAbsDiff(gpu, untiedLogits):G2}.");

            int token = ArgMax(untiedLogits);
            var gpuDec = engine.DecodeStep(token);
            using var cpuDec = Prefill.ForwardLastLogitsChunked(untied, caches, new[] { token }, workspace);
            Assert.True(MaxAbsDiff(gpuDec.Span, cpuDec.Data) <= 1e-4f,
                $"F32 untied head: GPU decode deviates from CPU oracle by {MaxAbsDiff(gpuDec.Span, cpuDec.Data):G2}.");
        }
        finally
        {
            foreach (var c in caches) c.Dispose();
            foreach (var c in tiedCaches) c.Dispose();
        }
    }

    [Fact]
    public void UntiedLmHead_Q8_0_LogitsMatchCpuOracle()
    {
        const int maxCache = 64, maxPrompt = 32;
        int[] ids = Prompt();
        var (untied, engineCfg) = BuildModelWithHead(9001, w =>
        {
            using var head = DistinctHead();
            // GGUF-compatible raw bytes + dtype: the engine must take the DequantMatmul branch
            // (upload the raw head), not the F32 copy, which fails the test if anything reads it.
            w.RawLmHead = TensorQuantizer.Quantize(head.Data, [Cfg.VocabSize, Cfg.HiddenDim], QuantDType.Q8_0);
            w.RawLmHeadDtype = QuantDType.Q8_0;
            w.SetLazyLmHead(() => throw new InvalidOperationException("The F32 copy of a Q8_0 head was read."));
        });
        using var engine = new GpuInferenceEngine(GpuTestDevice.Device, untied, engineCfg, maxCache, maxPrompt);
        using var workspace = WorkspaceFor(untied);
        IKVCache[] caches = CachesFor(untied, maxCache);
        try
        {
            float[] oracle = LastLogits(untied, caches, ids, workspace);
            Assert.NotEqual(0f, MaxAbsDiff(oracle, new float[oracle.Length]));   // non-degenerate head

            float[] gpu = engine.Prefill(ids).ToArray();
            Assert.True(MaxAbsDiff(gpu, oracle) <= 1e-3f,
                $"Q8_0 untied head: GPU prefill deviates from CPU oracle by {MaxAbsDiff(gpu, oracle):G2}.");

            int token = ArgMax(oracle);
            var gpuDec = engine.DecodeStep(token);
            using var cpuDec = Prefill.ForwardLastLogitsChunked(untied, caches, new[] { token }, workspace);
            Assert.True(MaxAbsDiff(gpuDec.Span, cpuDec.Data) <= 1e-3f,
                $"Q8_0 untied head: GPU decode deviates from CPU oracle by {MaxAbsDiff(gpuDec.Span, cpuDec.Data):G2}.");
        }
        finally
        {
            foreach (var c in caches) c.Dispose();
        }
    }

    /// <summary>Builds the fixture-shaped qwen2 model, optionally mutating its weights before the
    /// transformer is constructed (SetLmHead / RawLmHead land on fields the transformer reads).
    /// Deterministic: same seed → same embeddings and blocks.</summary>
    private static (Transformer Model, SharpMindConfig Config) BuildModelWithHead(int seed, Action<TransformerWeights>? mutate)
    {
        var config = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
        var weights = ModelFactory.CreateForTraining(Cfg, config);
        WeightInitializer.InitializeRandomly(weights, seed);
        mutate?.Invoke(weights);
        return (ModelFactory.CreateTrainingTransformer(weights, config), config);
    }

    /// <summary>A separate-head tensor whose coefficients are deliberately unrelated to the
    /// embedding (an i·1e-3 ladder would not be: the ladder's rows are parallel to the embedding's
    /// rows only by luck of the seed).</summary>
    private static Tensor<float> DistinctHead()
    {
        var head = new Tensor<float>(Cfg.VocabSize, Cfg.HiddenDim);
        for (int i = 0; i < head.Data.Length; i++) head.Data[i] = ((i * 31) % 4096) / 4096f - 0.5f;
        return head;
    }

    private static IWorkspace WorkspaceFor(Transformer model)
        => MemoryHelpers.CreateWorkspace(Workspace.CalculateRequiredSize(model.Config.HiddenDim, model.Config.FfnDim, model.Config.VocabSize, model.Config.NumLayers, model.Config.MaxSeqLen));

    private static IKVCache[] CachesFor(Transformer model, int maxCache)
    {
        var builder = new KVCacherBuilder();
        var caches = new IKVCache[model.Config.NumLayers];
        for (int l = 0; l < caches.Length; l++) caches[l] = builder.CreateKVCache(1, model.Config.NumKvHeads, maxCache, model.Config.HeadDim);
        return caches;
    }

    private static float[] LastLogits(Transformer model, IKVCache[] caches, int[] ids, IWorkspace workspace)
    {
        using var r = Prefill.ForwardLastLogitsChunked(model, caches, ids, workspace);
        return r.Data.ToArray();
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (d > max) max = d; }
        return max;
    }

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    /// <summary>
    /// A first prompt larger than maxPromptTokens must route through the CPU path rather than
    /// throwing — the engine degrades gracefully instead of failing an over-long first turn.
    /// </summary>
    [Fact]
    public async Task OverLongFirstPrompt_RoutesCpu_AndStillMatches()
    {
        var longPrompt = new int[40]; // > maxPromptTokens (32), < MaxCacheLength (64)
        for (int i = 0; i < longPrompt.Length; i++) longPrompt[i] = 65 + (i % 60);

        using var engine = BuildEngine();
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        var engineIds = await GreedyIds(engineGen, longPrompt, maxNew: 8);
        var cpuIds = await GreedyIds(cpuGen, longPrompt, maxNew: 8);

        Assert.NotEmpty(engineIds);
        Assert.Equal(cpuIds, engineIds);
    }

    /// <summary>A longer generation forces many single-token GPU decode steps against a device cache
    /// that grows each step — exercising the positioned KV-cache-efficient attention on every token
    /// beyond the first. The generated sequence must still match the pure-CPU generator one-for-one.</summary>
    [Fact]
    public async Task EngineGenerator_LongDecode_MatchesCpuGenerator()
    {
        using var engine = BuildEngine();
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        var engineIds = await GreedyIds(engineGen, Prompt(), maxNew: 20);
        var cpuIds = await GreedyIds(cpuGen, Prompt(), maxNew: 20);

        Assert.NotEmpty(engineIds);
        Assert.Equal(cpuIds, engineIds);

        // Every decoded token advanced the engine's cache (prompt + generated) on device.
        Assert.Equal(Prompt().Length + engineIds.Count, engine.CachedLength);
    }

    /// <summary>A third turn runs GPU continued prefill on top of an already GPU-decoded cache and
    /// must still track the CPU generator, which continues from its own matching state.</summary>
    [Fact]
    public async Task ThirdTurn_GpuContinuedPrefill_StillMatchesCpuGenerator()
    {
        int[] turn1 = Prompt();
        int[] turn3 = [73, 74, 75]; // "IJK"

        using var engine = BuildEngine();
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        await GreedyIds(engineGen, turn1, maxNew: 5);
        await GreedyIds(cpuGen, turn1, maxNew: 5);

        var engineTurn3 = await GreedyIds(engineGen, turn3, maxNew: 6);
        var cpuTurn3 = await GreedyIds(cpuGen, turn3, maxNew: 6);

        Assert.NotEmpty(engineTurn3);
        Assert.Equal(cpuTurn3, engineTurn3);
    }

    /// <summary>
    /// The continued-prefill gate must be governed by the arena bound (the new tokens this one call
    /// processes) plus the device-cache cap, not by the total context length. A conversation whose
    /// cache already exceeds maxPromptTokens (32) — but is still under MaxCacheLength (64) — must
    /// keep running continued prefill on the GPU rather than silently dropping every later turn to
    /// the CPU path while decode stays on the device. The greedy output must still match the pure-CPU
    /// generator one-for-one (it is the same forward, just on the device).
    /// </summary>
    [Fact]
    public async Task ContinuedPrefill_PastMaxPromptTokens_StillMatchesCpuGenerator()
    {
        int[] turn1 = Prompt();              // 6 tokens
        int[] turn2 = [70, 71, 32, 72];      // "FG H" — small continuation

        using var engine = BuildEngine();    // maxPromptTokens = 32, MaxCacheLength = 64
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        // Warm both caches past maxPromptTokens (32) but below MaxCacheLength (64) via decode only.
        await GreedyIds(engineGen, turn1, maxNew: 30);
        await GreedyIds(cpuGen, turn1, maxNew: 30);
        Assert.True(engine.CachedLength > 32);
        Assert.True(engine.CachedLength + turn2.Length <= 64);

        var engineTurn2 = await GreedyIds(engineGen, turn2, maxNew: 6);
        var cpuTurn2 = await GreedyIds(cpuGen, turn2, maxNew: 6);

        Assert.NotEmpty(engineTurn2);
        Assert.Equal(cpuTurn2, engineTurn2);
    }

    /// <summary>Import restores a saved cache into a fresh engine; the next turn (GPU continued
    /// prefill + decode against the re-synced device cache) must produce the same greedy output a
    /// CPU generator produces from the same prompt — proving the device cache is rewritten from the
    /// imported host cache before the GPU attention reads it.</summary>
    [Fact]
    public async Task ImportedCache_GpuContinuedPrefill_MatchesCpuGenerator()
    {
        var prompt = Prompt();

        using var source = BuildEngine();
        source.Prefill(prompt);
        var snapshot = source.ExportCache([.. prompt]);

        using var engine = BuildEngine();
        engine.ImportCache(snapshot);
        Assert.Equal(source.CachedLength, engine.CachedLength);

        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);
        using var cpuGen = new StandardGenerator<KVCacherBuilder>(_model, _tokenizer, addBos: false, addEos: false, seed: 1);

        var engineIds = await GreedyIds(engineGen, prompt, maxNew: 5);
        var cpuIds = await GreedyIds(cpuGen, prompt, maxNew: 5);

        Assert.NotEmpty(engineIds);
        Assert.Equal(cpuIds, engineIds);
    }

    /// <summary>Reset empties the cache so a fresh conversation starts its own GPU prefill cleanly.</summary>
    [Fact]
    public async Task Reset_ClearsCache_AndEnablesFreshGpuPrefill()
    {
        using var engine = BuildEngine();
        using var engineGen = new EngineGenerator<KVCacherBuilder>(engine, _tokenizer, addBos: false, addEos: false, numLayers: Cfg.NumLayers, seed: 1);

        await GreedyIds(engineGen, Prompt(), maxNew: 4);
        Assert.True(engine.CachedLength > 0);

        // Cache-control surface the host also calls, on a non-empty cache.
        engine.TrimToLast(1);
        Assert.Equal(1, engine.CachedLength);
        Assert.False(engine.IsCacheFull);

        engineGen.ResetCache();
        Assert.Equal(0, engine.CachedLength);
        Assert.False(engine.IsCacheFull);
    }

    /// <summary>Export/Import round-trips the whole cache through the host blob format a session save uses.</summary>
    [Fact]
    public void ExportImport_RoundTrips_MatchingLayers()
    {
        using var engine = BuildEngine();
        var prompt = Prompt();

        engine.Prefill(prompt);
        var snapshot = engine.ExportCache([.. prompt]);

        Assert.Equal(prompt.Length, snapshot.PromptTokenCount);
        Assert.Equal(Cfg.NumLayers, snapshot.Layers.Count);

        using var engine2 = BuildEngine();
        engine2.ImportCache(snapshot);
        Assert.Equal(engine.CachedLength, engine2.CachedLength);
    }

    /// <summary>Import of a snapshot with the wrong layer count is rejected, not silently truncated.</summary>
    [Fact]
    public void ImportCache_RejectsForeignLayerCount()
    {
        using var engine = BuildEngine();
        var snapshot = engine.ExportCache([.. Prompt()]);
        snapshot.Layers.RemoveAt(snapshot.Layers.Count - 1);

        Assert.Throws<ArgumentException>(() => engine.ImportCache(snapshot));
    }

    [Fact]
    public void ValidateSupported_RejectsWhatItDoesNotImplement()
    {
        void Reject(SharpMindConfig sc, string needle)
        {
            sc = sc with { Hardware = HardwareTier.Scalar };
            var weights = ModelFactory.CreateForTraining(Cfg, sc);
            using var model = ModelFactory.CreateTrainingTransformer(weights, sc);
            var ex = Assert.Throws<NotSupportedException>(() => GpuInferenceEngine.ValidateSupported(model, sc));
            Assert.Contains(needle, ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        Reject(SharpMindConfig.Llama with { Gate = GateKind.None, Ffn = FfnKind.Dense, Activation = ActivationKind.ReLU }, "dense FFN activation");
        Reject(SharpMindConfig.ForModel(4, 4, "mixtral") with { Ffn = FfnKind.MoE }, "MoE");
    }

    /// <summary>GPT-2/BERT-style LayerNorm + dense GELU FFN is now supported on the device.</summary>
    [Fact]
    public void ValidateSupported_AcceptsLayerNormAndDenseGeluFfn()
    {
        var sc = SharpMindConfig.Gpt with { Hardware = HardwareTier.Scalar };
        var cfg = GptCfg;
        var weights = ModelFactory.CreateForTraining(cfg, sc);
        using var model = ModelFactory.CreateTrainingTransformer(weights, sc);

        GpuInferenceEngine.ValidateSupported(model, sc);   // must not throw
        Assert.True(GpuInferenceEngine.CheckSupported(
            new ModelMetaData(), cfg, sc, out string? reason), reason);
    }

    /// <summary>The device forward for LayerNorm + dense GELU must match the CPU transformer.</summary>
    [Fact]
    public void LayerNormDenseGelu_MatchesCpu()
    {
        var sc = SharpMindConfig.Gpt with { Hardware = HardwareTier.Scalar };
        var weights = ModelFactory.CreateForTraining(GptCfg, sc);
        WeightInitializer.InitializeRandomly(weights, 4242);
        using var model = ModelFactory.CreateTrainingTransformer(weights, sc);
        using var engine = new GpuInferenceEngine(
            GpuTestDevice.Device, model, sc, MaxCacheLength, maxPromptTokens: 32);
        using var workspace = WorkspaceFor(model);
        IKVCache[] caches = CachesFor(model, MaxCacheLength);
        try
        {
            int[] prompt = Prompt();
            float[] gpu = engine.Prefill(prompt).ToArray();
            float[] cpu = LastLogits(model, caches, prompt, workspace);
            Assert.True(MaxAbsDiff(gpu, cpu) <= 1e-4f,
                $"prefill diff {MaxAbsDiff(gpu, cpu):G2}");

            int token = ArgMax(cpu);
            var gpuNext = engine.DecodeStep(token);
            float[] cpuNext = LastLogits(model, caches, [token], workspace);
            Assert.True(MaxAbsDiff(gpuNext.Span, cpuNext) <= 1e-4f,
                $"decode diff {MaxAbsDiff(gpuNext.Span, cpuNext):G2}");
        }
        finally
        {
            foreach (IKVCache cache in caches) cache.Dispose();
        }
    }

    /// <summary>The GPU engine does not yet implement the per-head Q/K RMS norm Qwen3-style
    /// checkpoints wire via attn_q_norm/attn_k_norm (the ILGPU forward projects Q/K and RoPEs them
    /// directly, so such models would run with unmatchable logits), so ValidateSupported refuses them
    /// and they stay on the CPU transformer, which does apply the norm.</summary>
    [Fact]
    public void ValidateSupported_RejectsPerHeadQKNorms()
    {
        var sc = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
        var weights = ModelFactory.CreateForTraining(Cfg, sc);
        weights.Blocks[0].QNormW = new Tensor<float>(Cfg.HeadDim);

        using var model = ModelFactory.CreateTrainingTransformer(weights, sc);
        var ex = Assert.Throws<NotSupportedException>(() => GpuInferenceEngine.ValidateSupported(model, sc));
        Assert.Contains("per-head Q/K", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>A model built for the standard chat loader (CreateTransformer) wires
    /// InferenceLinearLayer whose "weight" only backs RawQuantizedData — running the GPU F32 GEMMs on
    /// it used to read far past the tensor ("B holds N floats, GEMM needs M"). The engine now
    /// accepts it: dtypes with a device kernel run their quantized matmul on-device, any other quant
    /// (e.g. IQ4_NL) is host-routed per tensor, and a F32-resident layer (raw null) is an ordinary
    /// float GEMM — so a quantized-resident model in any quant the CPU transformer runs is runnable,
    /// never a refusal.</summary>
    [Fact]
    public void ValidateSupported_AcceptsQuantizedResidentModel()
    {
        var sc = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
        var weights = ModelFactory.CreateForTraining(Cfg, sc);
        using var inference = ModelFactory.CreateTransformer(weights, sc, optimizeMemory: false);

        GpuInferenceEngine.ValidateSupported(inference, sc);   // must not throw
    }

    /// <summary>A quant with no on-device kernel - IQ4_NL - is host-routed by <see cref="GpuLinear"/>:
    /// download x, run the layer's own CPU quantized matmul, upload y. The result must match running
    /// the same layer's forward directly on the host (same raw bytes, same kernel function), modulo
    /// the device round-trip.</summary>
    [Fact]
    public void HostRoutedLinear_MatchesHostForward()
    {
        const int m = 4, inF = 512, outF = 256;
        var rnd = new Random(11);
        var w = new float[outF * inF];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;
        byte[] raw = new byte[outF * (inF / 32) * 18];   // IQ4_NL: 18 bytes per 32-value block

        var b = new float[outF];
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.1f;

        using var biasTensor = Tensor<float>.From(b, outF);
        using var layer = LinearLayerFactory.Create(
            "host_route", inF, outF, bias: true, weight: null, biasTensor: biasTensor,
            QuantDType.IQ4_NL, SharpMindConfig.Gpt.ToJigSawMapping(parallel: false));
        layer.SetRawWeight(raw);

        var x = new float[m * inF];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rnd.NextDouble() * 2 - 1) * 0.5f;

        // Host oracle: the exact forward the CPU transformer runs on the same raw bytes.
        using var xt = Tensor<float>.From(x, m, inF);
        using var yt = layer.Forward(xt);
        var want = yt.Data.ToArray();

        using var gl = new GpuLinear(GpuTestDevice.Device, layer, null, null);
        using var arena = new DeviceArena(GpuTestDevice.Device, 1_000_000);
        var xDev = arena.Rent(m, inF);
        var yDev = arena.Rent(m, outF);
        xDev.Upload(x);
        gl.Forward(yDev, xDev, arena);
        var got = yDev.ToArray();

        GpuTestDevice.AssertClose(want, got, 1e-5, "host-routed IQ4_NL linear vs host forward");
    }

    private static ModelMetaData Meta(params (string Name, QuantDType Dtype)[] tensors) => new()
    {
        Tensors = [.. tensors.Select(t => new TensorInfo { Name = t.Name, Dtype = t.Dtype, Shape = [8, 8], Offset = 0 })],
    };

    /// <summary>The metadata-only, pre-weight-load gate accepts everything the CPU transformer can run:
    /// F32, the on-device block quants (Q8_0/Q4_0/…), and quants with no device kernel — IQ4_NL here —
    /// which fall back to the host per tensor. <see cref="GpuInferenceEngine.DescribeCpuFallback"/>
    /// reports which quants actually land on block linears, so the host can consent before loading
    /// any weights.</summary>
    [Fact]
    public void CheckSupported_AcceptsF32AndQ8_0FromMetadata()
    {
        var sc = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
        var meta = Meta(("token_embd.weight", QuantDType.Q8_0), ("blk.0.ffn_down.weight", QuantDType.Q8_0), ("output_norm.weight", QuantDType.F32));

        Assert.True(GpuInferenceEngine.CheckSupported(meta, Cfg, sc, out var reason), reason);
        Assert.Null(GpuInferenceEngine.DescribeCpuFallback(meta, Cfg, sc));
    }

    /// <summary>A quant the engine has no kernel for — IQ4_NL here — never refuses the pre-load gate:
    /// it is a per-tensor host fallback, so the metadata gate must not make the host reject a file it
    /// can run. The fallback description still names it for the consent dialog.</summary>
    [Fact]
    public void CheckSupported_AcceptsMetadataWithUnsupportedQuant()
    {
        var sc = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
        var meta = Meta(("blk.0.attn_wq.weight", QuantDType.IQ4_NL));

        Assert.True(GpuInferenceEngine.CheckSupported(meta, Cfg, sc, out var reason), reason);

        var description = GpuInferenceEngine.DescribeCpuFallback(meta, Cfg, sc);
        Assert.NotNull(description);
        Assert.Contains("IQ4_NL", description, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("CPU", description, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The plugin factory forwards the metadata gate so the host can consent before loading
    /// weights: CheckSupported clears for any runnable quant, while DescribeCpuFallback describes the
    /// per-tensor host work (null when nothing falls back).</summary>
    [Fact]
    public void Factory_CheckSupported_AcceptsUnsupportedQuantMeta()
    {
        var factory = new GpuInferenceEngineFactory();
        var sc = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };

        Assert.Null(factory.CheckSupported(Meta(("blk.0.attn_wq.weight", QuantDType.Q8_0)), Cfg, sc));
        Assert.Null(factory.DescribeCpuFallback(Meta(("blk.0.attn_wq.weight", QuantDType.Q8_0)), Cfg, sc));

        var iq4nl = Meta(("blk.0.attn_wq.weight", QuantDType.IQ4_NL));
        Assert.Null(factory.CheckSupported(iq4nl, Cfg, sc));   // accepted, not refused
        var description = factory.DescribeCpuFallback(iq4nl, Cfg, sc);
        Assert.NotNull(description);
        Assert.Contains("IQ4_NL", description, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The 1-bit/ternary/low-bit formats now have on-device dequant kernels, so a
    /// non-looped model whose block linears use one of them has no per-tensor CPU fallback.</summary>
    [Theory]
    [InlineData(QuantDType.Q1_0)]
    [InlineData(QuantDType.Q2_0)]
    [InlineData(QuantDType.PTQ1_0)]
    [InlineData(QuantDType.IQ1_S)]
    [InlineData(QuantDType.IQ1_M)]
    [InlineData(QuantDType.TQ1_0)]
    [InlineData(QuantDType.TQ2_0)]
    public void OneBitFormats_AreNotReportedAsCpuFallback(QuantDType q)
    {
        var sc = SharpMindConfig.Llama with { Hardware = HardwareTier.Scalar };
        var meta = Meta(("blk.0.attn_wq.weight", q));
        Assert.True(GpuInferenceEngine.CheckSupported(meta, Cfg, sc, out var reason), reason);
        Assert.Null(GpuInferenceEngine.DescribeCpuFallback(meta, Cfg, sc));
    }
}
